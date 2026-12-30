"""Scores the scene network against today's ACC tracker on held-out clips, over time as ACC would use it.

usage: python tools/scene_net/evaluate.py <model.pt> <holdout_dir> [--sweep]
Truth is ego's own later path: in lane within 1.5 m of it, next lane 3 to 6 m off it.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from core.road_layout.scene_lookahead import D  # noqa: E402
from core.scene_net import locks as K  # noqa: E402
from core.scene_net.inputs import NV  # noqa: E402
from tools.scene_net import train as T  # noqa: E402

BANDS = ((0, 15), (15, 30), (30, 999))


def load(ds):
    parts = [np.load(p) for p in sorted(Path(ds).glob("part*.npz"))]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}


def predict(model, d, nomap):
    ck = torch.load(model, weights_only=True)
    net = T.Net(ck["d"], ck["depth"], k=ck["k"]).to(T.DEV).eval()
    net.load_state_dict(ck["state"])
    out = [[], [], [], []]
    with torch.no_grad():
        for i in range(0, len(d["Y"]), 4096):
            b = {k: torch.tensor(d[k][i:i + 4096], device=T.DEV).float() for k in T.BLOCKS + ("ref", "own_ref")}
            if nomap:
                b = T.drop_map(b, torch.ones(len(b["ego"]), dtype=torch.bool, device=T.DEV))
            p, w, lane, vp = net(b)
            top = p[torch.arange(len(p)), w.argmax(1)]
            for o, x in zip(out, (top, lane[..., 0], lane[..., 1] * T.SCALE, vp)):
                o.append(x.float().cpu().numpy())
    return [np.concatenate(o) for o in out]


class Tracks:
    """Every vehicle's rows in time order as one padded block, so a score runs over all of them at once."""

    def __init__(self, d):
        n = len(d["Y"])
        row, col = np.nonzero(d["ids"] >= 0)
        key = np.lexsort((row, d["ids"][row, col], d["clip"][row]))
        row, col = row[key], col[key]
        same = np.r_[False, (d["clip"][row][1:] == d["clip"][row][:-1]) & (d["ids"][row, col][1:] == d["ids"][row, col][:-1])
                     & (np.diff(d["meta"][row, 0]) < 1.0)]
        track = np.cumsum(~same) - 1
        start = np.flatnonzero(~same)
        pos = np.arange(len(row)) - start[track]
        self.shape, self.row, self.col, self.track, self.pos = (track[-1] + 1, pos.max() + 1), row, col, track, pos
        dt = np.where(same, np.r_[0.0, np.diff(d["meta"][row, 0])], 0.0)
        self.dt, self.n = self.pack(dt), n
        # Seconds each vehicle has been tracked: speeds read 0 and scores start at 0 on its first frames.
        self.age = np.zeros((n, NV), np.float32)
        self.age[row, col] = np.cumsum(self.dt, 1)[track, pos]

    def pack(self, v, fill=0.0):
        out = np.full(self.shape, fill, np.float32)
        out[self.track, self.pos] = v
        return out

    def score(self, rate):
        """Integrates a per-row rate (n, NV) into a clamped score (n, NV), starting at zero."""
        r = self.pack(rate[self.row, self.col])
        s = np.zeros(self.shape[0], np.float32)
        out = np.zeros(self.shape, np.float32)
        for j in range(self.shape[1]):
            s = np.clip(s + r[:, j] * np.minimum(self.dt[:, j], 0.3), K.SCORE_MIN, K.SCORE_MAX)
            out[:, j] = s
        full = np.full((self.n, NV), K.SCORE_MIN, np.float32)
        full[self.row, self.col] = out[self.track, self.pos]
        return full


def boot(num, den, clips, rng, n=400):
    """Ratio with a clip-level 95 % interval."""
    u, inv = np.unique(clips, return_inverse=True)
    a, b = np.bincount(inv, num, len(u)), np.bincount(inv, den, len(u))
    k = rng.integers(0, len(u), (n, len(u)))
    r = 100 * a[k].sum(1) / np.maximum(b[k].sum(1), 1e-9)
    return 100 * a.sum() / max(b.sum(), 1e-9), *np.quantile(r, [0.025, 0.975])


def masks(d):
    lat, bend = d["VL"][..., 0], d["VL"][..., 2]
    ok = ~np.isnan(lat) & (d["age"] >= 0.5)
    a = np.abs(np.nan_to_num(lat, nan=99.0))
    moving = np.abs(d["veh"][..., 7].astype(np.float32) * 20.0) >= 1.0
    return ok, a, bend, moving, np.repeat(d["clip"][:, None], NV, 1)


def lead_errors(d, on):
    """Per frame: a phantom lead (nearest published body really in the next lane, nothing nearer) or a missed one."""
    ok, a, _, moving, _ = masks(d)
    s = np.where(ok, d["VL"][..., 1], np.inf)
    mine = np.where(on & ok, s, np.inf)
    j = mine.argmin(1)
    r = np.arange(len(j))
    has = np.isfinite(mine[r, j])
    truth = np.where(ok & (a <= 1.5) & moving, s, np.inf).min(1)
    phantom = has & (a[r, j] >= 2.5) & (truth > mine[r, j])
    missed = np.isfinite(truth) & (truth < 100.0) & (mine[r, j] > truth + 1.0)
    bend = np.where(np.isfinite(np.minimum(truth, mine[r, j])), d["VL"][r, np.where(ok & (a <= 1.5), s, np.inf).argmin(1), 2], np.nan)
    return phantom, missed, np.isfinite(truth) & (truth < 100.0), np.nan_to_num(bend)


def report(d, sel, systems, rng):
    ok, a, bend, moving, clip = masks(d)
    ok = ok & sel[:, None]
    for name, on in systems.items():
        line = [f"{name:>16}"]
        for lo, hi in BANDS:
            b = ok & (bend >= lo) & (bend < hi)
            i, x = b & moving & (a <= 1.5), b & moving & (a >= 3.0) & (a <= 6.0)
            r1, r2 = (boot(on[m], np.ones(m.sum()), clip[m], rng) for m in (i, x))
            line.append(f"{lo}+: in {r1[0]:5.1f} [{r1[1]:.0f},{r1[2]:.0f}] next {r2[0]:5.2f} [{r2[1]:.2f},{r2[2]:.2f}]")
        st = ok & ~moving & (a <= 1.5)
        sx = ok & ~moving & (a >= 3.0) & (a <= 6.0)
        line.append(f"stopped in {100 * on[st].mean():.1f} next {100 * on[sx].mean():.1f}")
        ph, mi, has, _ = lead_errors(d, on)
        sharp = sel & (np.where(ok, bend, 0.0).max(1) >= 30.0)
        for what, g in (("lead", sel), ("lead in 30+", sharp)):
            p, q = boot(ph[g], np.ones(g.sum()), d["clip"][g], rng), boot(mi[g & has], np.ones((g & has).sum()), d["clip"][g & has], rng)
            line.append(f"| {what} phantom {p[0]:.2f} [{p[1]:.1f},{p[2]:.1f}] missed {q[0]:.1f} [{q[1]:.0f},{q[2]:.0f}]")
        print(" ".join(line))
    print("   counts", [(int((ok & moving & (bend >= lo) & (bend < hi) & (a <= 1.5)).sum()),
                         int((ok & moving & (bend >= lo) & (bend < hi) & (a >= 3) & (a <= 6)).sum())) for lo, hi in BANDS],
          "clips", len(np.unique(d["clip"][sel])))


def lock_times(tracks, d, on):
    """Seconds from a settled cut-in to its lock and from a settled cut-out to its release; 9 is never.

    Settled: a second or more in the next lane (or beyond), then a second or more in ego's (or the reverse).
    """
    ok, a, _, moving, _ = masks(d)
    near = ok & moving & (d["VL"][..., 1] < 100.0)
    lab = np.where(near, np.where(a <= 1.5, 1, np.where(a >= 2.5, -1, 0)), 0)
    lane = tracks.pack(lab[tracks.row, tracks.col])
    pub = tracks.pack(on[tracks.row, tracks.col].astype(float)) > 0
    t = np.cumsum(tracks.dt, 1)
    out = {"lock": [], "release": []}
    for want, key, state in ((1, "lock", True), (-1, "release", False)):
        for k in np.flatnonzero((lane == want).any(1) & (lane == -want).any(1)):
            old, new = np.flatnonzero(lane[k] == -want), np.flatnonzero(lane[k] == want)
            j0 = new[new > old[0]]
            if not len(j0):
                continue
            j0 = j0[0]
            before, after = old[old < j0], new[new >= j0]
            after = after[t[k, after] <= t[k, j0] + 1.0]
            if t[k, before[-1]] - t[k, before[0]] < 1.0 or t[k, after[-1]] - t[k, j0] < 0.8:
                continue
            hit = np.flatnonzero(pub[k, j0:] == state)
            out[key].append(min(t[k, j0 + hit[0]] - t[k, j0], 9.0) if len(hit) else 9.0)
    return {k: (len(v), round(float(np.median(v)), 2), round(float(np.quantile(v, 0.9)), 2),
                round(float(np.mean(np.array(v) >= 9.0)), 2)) for k, v in out.items() if v}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model")
    ap.add_argument("ds")
    ap.add_argument("--gain", type=float, default=K.GAIN)
    ap.add_argument("--cut", type=float, default=K.CUT)
    ap.add_argument("--bend_cut", type=float, default=K.BEND_CUT_MAP, help="with a map")
    ap.add_argument("--bend_cut_nomap", type=float, default=K.BEND_CUT_NO_MAP)
    ap.add_argument("--stop_cut", type=float, default=K.STOP_CUT)
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    d, rng = load(a.ds), np.random.default_rng(0)
    tracks = Tracks(d)
    d["age"] = tracks.age
    has_map = d["meta"][:, 2] > 0
    for nomap in (True, False):
        sel = np.ones(len(has_map), bool) if nomap else has_map
        paths, logit, lat, vp = predict(a.model, d, nomap)
        print("NO MAP" if nomap else "MAP")
        m = d["M"] > 0
        y = d["Y"]
        kk = [D.index(x) for x in (30.0, 60.0, 100.0)]
        h = np.diff(np.concatenate([np.zeros((len(y), 1, 2)), y], 1), axis=1)
        n = np.hypot(h[..., 0], h[..., 1]) + 1e-6
        off = np.abs((paths - y)[..., 0] * -h[..., 1] / n + (paths - y)[..., 1] * h[..., 0] / n)
        base = np.abs(d["path_err"][:, 0 if nomap else 1])
        for q in kk:
            r = sel & m[:, q] & ~np.isnan(base[:, q])
            print(f"  path >1.75 m off at {D[q]:.0f} m: today {100 * (base[r, q] > 1.75).mean():.1f}  net {100 * (off[r, q] > 1.75).mean():.1f}")
        bend = K.path_bend(paths, K.vehicle_range(d["veh"]))
        still = K.is_stopped(d["veh"])
        today = d["track"][:, 0 if nomap else 1, :, 1] > 0.0
        if a.sweep:
            for g in (2.0, 4.0):
                for c in (0.0, 0.5, 1.0):
                    for bc in (0.0, 1.0, 2.0, 3.0):
                        on = tracks.score(K.score_rate(logit, bend, still, bc, g, c)) > 0
                        ok, ab, tb, mv, _ = masks(d)
                        ok = ok & sel[:, None] & mv
                        ph, mi, hs, _ = lead_errors(d, on)
                        print(g, c, bc, " ".join(f"{100 * on[ok & (tb >= lo) & (tb < hi) & (ab <= 1.5)].mean():.1f}/"
                                                 f"{100 * on[ok & (tb >= lo) & (tb < hi) & (ab >= 3) & (ab <= 6)].mean():.2f}"
                                                 for lo, hi in BANDS),
                              f"phantom {100 * ph[sel].mean():.2f} missed {100 * mi[sel & hs].mean():.1f}", lock_times(tracks, d, on))
        rescue = d["track"][:, 0 if nomap else 1, :, 2] > 0.0 if d["track"].shape[-1] > 2 else np.zeros_like(today)
        on = tracks.score(K.score_rate(logit, bend, still, a.bend_cut_nomap if nomap else a.bend_cut, a.gain, a.cut, a.stop_cut)) > 0
        report(d, sel, {"today": today, "net": on, "net + failsafe": on | rescue, "failsafe": rescue}, rng)
        if nomap or has_map.all():
            print("   lock/release s (n, p50, p90, never): today", lock_times(tracks, d, today), "net", lock_times(tracks, d, on | rescue))


if __name__ == "__main__":
    main()
