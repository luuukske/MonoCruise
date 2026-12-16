"""Scene lookahead: where a vehicle drives next, from its motion, the lanes around it and nearby traffic.

A small attention network (iteration 4 of the learned lookahead) trained offline on recorded
drives (``tools/learned_lookahead``). Subject frame: x forward, y right, origin at the subject
(ego: its path origin). The model gives ``K`` candidate paths as offsets from a reference (the
map path where it reaches, else the subject's own arc) at the distances in ``D``, each with a
probability. Runs in plain numpy. See core/road_layout/README.md, "Scene lookahead".
"""

from __future__ import annotations

import bisect
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).with_name("scene_lookahead_model.npz")

D = (5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 80.0, 100.0, 125.0, 150.0)
ND = len(D)
KINDS = ("road", "prefab")
SLOTS = ("ca", "la", "ra", "lb", "rb")
LAGS = (0.5, 1.0, 1.5, 2.0, 2.5)
ALT_D = D[:8]
N_ALT = 3
N_SET = 8
N_BASE = 93
N_FEAT = N_BASE + 5 + 2 + N_ALT * (1 + len(ALT_D)) + len(LAGS) * 7 + N_SET * 7 + 1
_SLOT0 = 68
_ALT0 = N_BASE + 7
_HIST0 = _ALT0 + N_ALT * (1 + len(ALT_D))
_SET0 = _HIST0 + len(LAGS) * 7

# Traffic seen within this range, and no further behind, joins a subject's scene.
SCENE_RANGE_M = 150.0
SCENE_BEHIND_M = 40.0
# Track samples kept: the longest lag plus its tolerance.
TRACK_KEEP_S = 2.8
_LAG_TOL_S = 0.15
_RATE_S = 0.5


def arc_point(k: float, s: float) -> tuple[float, float]:
    """Point at arc length s on a constant-curvature arc leaving the origin along +x."""
    if abs(k) < 1e-6:
        return s, 0.0
    return math.sin(k * s) / k, -(1.0 - math.cos(k * s)) / k


def _heading(mp, d: float) -> float:
    a = mp.point_at(max(0.0, d - 1.0))
    b = mp.point_at(min(mp.reach_m, d + 1.0))
    return math.atan2(b[1] - a[1], b[0] - a[0])


def reference(mp, k: float, d: float) -> tuple[float, float, float]:
    """Reference point and heading at arc length d: the map path where it reaches, else the arc."""
    if mp is not None and d <= mp.reach_m:
        x, y = mp.point_at(d)
        return x, y, _heading(mp, d)
    x, y = arc_point(k, d)
    return x, y, -k * d


def to_frame(ox: float, oz: float, fx: float, fz: float, wx: float, wz: float) -> tuple[float, float]:
    dx, dz = wx - ox, wz - oz
    return dx * fx + dz * fz, dx * (-fz) + dz * fx


def to_world(frame, pts: np.ndarray) -> np.ndarray:
    ox, oz, fx, fz = frame
    return np.stack([ox + pts[:, 0] * fx - pts[:, 1] * fz, oz + pts[:, 0] * fz + pts[:, 1] * fx], -1)


def point_at(pts, d: float):
    """World point at arc length d along a polyline, or None past its end."""
    acc = 0.0
    for a, b in zip(pts, pts[1:]):
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        if acc + seg >= d and seg > 1e-6:
            u = (d - acc) / seg
            return a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])
        acc += seg
    return None


def slots(traffic, v_subject: float) -> dict:
    """traffic: (s along the reference, offset right, speed) per vehicle; nearest per lane slot."""
    best: dict = {}
    for s_, off, vs in traffic:
        lane = "c" if abs(off) < 1.75 else "l" if -5.5 < off <= -1.75 else "r" if 1.75 <= off < 5.5 else None
        if lane is None:
            continue
        key = lane + ("a" if s_ > 0 else "b")
        if key == "cb":
            continue
        d = abs(s_)
        if key not in best or d < best[key][0]:
            best[key] = (d, vs - v_subject, off, abs(vs) < 1.0)
    return best


def alt_block(route_pts, alts, frame) -> list[float]:
    """Per alternative route: how far it lies right of the subject's route at each distance."""
    rows = []
    for alt in alts:
        devs = []
        for d in ALT_D:
            p, q = point_at(route_pts, d), point_at(alt, d)
            if p is None or q is None:
                devs.append(None)
                continue
            a = point_at(route_pts, max(0.0, d - 1.0))
            b = point_at(route_pts, d + 1.0) or p
            hx, hz = b[0] - a[0], b[1] - a[1]
            n = math.hypot(hx, hz) or 1.0
            devs.append(((q[0] - p[0]) * (-hz) + (q[1] - p[1]) * hx) / n)
        known = [x for x in devs if x is not None]
        if known:
            rows.append((sum(known[2:5]) / max(len(known[2:5]), 1) if len(known) > 2 else known[-1], devs))
    rows.sort(key=lambda r: r[0])
    out: list[float] = []
    for i in range(N_ALT):
        if i < len(rows):
            last = 0.0
            vals = []
            for x in rows[i][1]:
                last = x if x is not None else last
                vals.append(max(-20.0, min(20.0, last)) / 5.0)
            out += [1.0] + vals
        else:
            out += [0.0] * (1 + len(ALT_D))
    return out


def features(s: dict) -> list[float]:
    """One subject's model input; ``s`` holds its state, route summary, reference shape and traffic."""
    out = [s["v"] / 30.0, s["acc"] / 3.0, s["yaw_rate"] * 3.0, s["kappa"] * 50.0,
           float(s["is_ego"]), float(s["is_tmp"]), float(not s["is_ego"] and not s["is_tmp"]),
           float(s["is_truck"]), min(s["length"], 25.0) / 20.0]
    if s["is_ego"]:
        out += [s["steer"] * 5.0, s["steer_rate"] * 5.0, s["k_aeb"] * 50.0, float(s["bl"]), float(s["br"]),
                1.0 if s["blink_age"] >= 0 else 0.0, max(s["blink_age"], 0.0) / 5.0]
    else:
        out += [0.0] * 7
    r = s.get("route")
    out += [1.0 if r else 0.0]
    if r:
        out += [r["off"] / 2.0, r["off_rate"], r["head"] * 5.0, min(r["lane_count"], 6) / 6.0,
                *[1.0 if r["kind"] == k else 0.0 for k in KINDS], r["branch"] / 300.0, r["merge"] / 300.0,
                min(r["n_alt"], 4) / 4.0, r["reach"] / 200.0, float(r["switched"])]
    else:
        out += [0.0] * 11
    for x, y, w, dev in s["shape"]:
        out += [x / 100.0, y / 20.0, w, max(-20.0, min(20.0, dev)) / 5.0]
    for key in SLOTS:
        sl = s["slots"].get(key)
        if sl is None:
            out += [0.0, 1.5, 0.0, 0.0, 0.0]
        else:
            d, dv, off, stopped = sl
            out += [1.0, d / 100.0, dv / 10.0, off / 3.0, float(stopped)]
    if s["is_ego"]:
        out += [s["gas"], s["brake"], min(s["trailers"], 3) / 3.0, min(s["mass"], 60000.0) / 40000.0,
                float(s["tmp_session"])]
    else:
        out += [0.0, 0.0, 0.0, 0.0, float(s["is_tmp"])]
    if r:
        li, lc = r["lane_index"], max(r["lane_count"], 1)
        out += [min(li, 5) / 5.0, min(max(lc - 1 - li, 0), 5) / 5.0]
        out += alt_block(r["pts"], r["alts"], s["frame"])
    else:
        out += [0.0, 0.0] + [0.0] * (N_ALT * (1 + len(ALT_D)))
    for h in s["hist"]:
        if h is None:
            out += [0.0] * 7
        else:
            x, y, dh, v, steer, off = h
            out += [1.0, x / 20.0, y / 5.0, dh * 3.0, v / 30.0, steer * 5.0,
                    0.0 if off is None else max(-6.0, min(6.0, off)) / 2.0]
    for i in range(N_SET):
        if i < len(s["tset"]):
            x, y, dh, vx, vy, length = s["tset"][i]
            out += [1.0, x / 100.0, y / 20.0, dh, vx / 10.0, vy / 10.0, min(length, 25.0) / 20.0]
        else:
            out += [0.0] * 7
    out.append(float(s["drive"]))
    return out


def scene(frame, kappa_ref: float, mp, v0: float, yaw0: float, others) -> dict:
    """Reference shape, lane slots and traffic set around a subject (``others``: x, z, speed, yaw)."""
    ox, oz, fx, fz = frame
    shape = []
    for d in D:
        rx, ry, rh = reference(mp, kappa_ref, d)
        ax, ay = arc_point(kappa_ref, d)
        dev = (ry - ay) * math.cos(rh) - (rx - ax) * math.sin(rh)
        w = mp.trust_at(d) if (mp is not None and d <= mp.reach_m) else 0.0
        shape.append((rx, ry, w, dev))
    placed = []
    tset = []
    for vx, vz, vs, vyaw in others:
        px, py = to_frame(ox, oz, fx, fz, vx, vz)
        if math.hypot(px, py) > SCENE_RANGE_M or px < -SCENE_BEHIND_M:
            continue
        c = mp.coords(px, py) if (mp is not None and px > 0) else None
        placed.append((c[0], c[1], vs) if c is not None else (px, py, vs))
        dh = (vyaw - yaw0 + math.pi) % (2 * math.pi) - math.pi
        tset.append((math.hypot(px, py), (px, py, dh, vs * math.cos(dh) - v0, vs * math.sin(-dh), 0.0)))
    tset.sort(key=lambda p: p[0])
    return dict(shape=shape, slots=slots(placed, v0), tset=[p for _, p in tset[:N_SET]])


class MotionTrack:
    """Recent samples of one vehicle: time, position, yaw (unwrapped too), speed and steering."""

    __slots__ = ("t", "x", "z", "yaw", "uyaw", "v", "steer")

    def __init__(self) -> None:
        self.t: list[float] = []
        self.x: list[float] = []
        self.z: list[float] = []
        self.yaw: list[float] = []
        self.uyaw: list[float] = []
        self.v: list[float] = []
        self.steer: list[float] = []

    def push(self, t: float, x: float, z: float, yaw: float, v: float, steer: float = 0.0) -> None:
        if self.t and t <= self.t[-1]:
            return
        u = 0.0
        if self.t:
            u = self.uyaw[-1] + (yaw - self.yaw[-1] + math.pi) % (2 * math.pi) - math.pi
        for lst, val in ((self.t, t), (self.x, x), (self.z, z), (self.yaw, yaw), (self.uyaw, u),
                         (self.v, v), (self.steer, steer)):
            lst.append(val)
        cut = bisect.bisect_left(self.t, t - TRACK_KEEP_S)
        if cut > 0:
            for lst in (self.t, self.x, self.z, self.yaw, self.uyaw, self.v, self.steer):
                del lst[:cut]

    def rate(self, series: list[float], back: float = _RATE_S) -> float:
        """Rate of ``series`` over the last ``back`` seconds."""
        j = len(self.t) - 1
        if j < 1:
            return 0.0
        t1 = self.t[j]
        i = j
        while i > 0 and t1 - self.t[i - 1] <= back:
            i -= 1
        return (series[j] - series[i]) / (t1 - self.t[i]) if t1 - self.t[i] > 1e-3 else 0.0

    def history(self, offsets=None) -> list:
        """The past at each lag in the frame now: (x, y, heading change, speed, steer, route offset)."""
        j = len(self.t) - 1
        x0, z0, y0 = self.x[j], self.z[j], self.yaw[j]
        fx, fz = -math.sin(y0), -math.cos(y0)
        out = []
        for lag in LAGS:
            tt = self.t[j] - lag
            i = bisect.bisect_left(self.t, tt, 0, j + 1)
            cand = [c for c in (i - 1, i) if 0 <= c <= j]
            if not cand:
                out.append(None)
                continue
            i = min(cand, key=lambda c: abs(self.t[c] - tt))
            if abs(self.t[i] - tt) > _LAG_TOL_S:
                out.append(None)
                continue
            px, py = to_frame(x0, z0, fx, fz, self.x[i], self.z[i])
            dh = (self.yaw[i] - y0 + math.pi) % (2 * math.pi) - math.pi
            off = None
            if offsets:
                ts = [p[0] for p in offsets]
                m = bisect.bisect_left(ts, self.t[i])
                near = [c for c in (m - 1, m) if 0 <= c < len(offsets)]
                if near:
                    c = min(near, key=lambda c: abs(offsets[c][0] - self.t[i]))
                    off = offsets[c][1] if abs(offsets[c][0] - self.t[i]) <= _LAG_TOL_S else None
            out.append((px, py, dh, self.v[i], self.steer[i], off))
        return out


def route_summary(route, offsets, t: float) -> dict:
    """Route features plus the offset rate and whether the route switched lanes in the last 1.5 s."""
    oh = [p for p in offsets if p[0] <= t and t - p[0] <= 2.0] or [(t, route.offset_m)]
    j = len(oh) - 1
    while j > 0 and t - oh[j - 1][0] <= 0.5:
        j -= 1
    rate = (route.offset_m - oh[j][1]) / (t - oh[j][0]) if t - oh[j][0] > 1e-3 else 0.0
    switched = any(t - ta <= 1.5 and abs(ob - oa) > 2.0 for (ta, oa), (tb, ob) in zip(oh, oh[1:]))
    return dict(off=route.offset_m, off_rate=max(-3.0, min(3.0, rate)), head=route.heading_err_rad,
                lane_count=route.lane_count, kind=route.kind,
                branch=min(route.branch_s, 300.0) if route.branch_s is not None else 300.0,
                merge=min(route.merge_s, 300.0) if route.merge_s is not None else 300.0,
                n_alt=len(route.alternatives), reach=route.reach_m, switched=switched,
                lane_index=route.lane_index, pts=route.pts, alts=route.alternatives)


def drive_side(window, x: float, z: float, yaw: float) -> int:
    """+1 right-hand traffic, -1 left-hand, 0 unknown: which side the oncoming lanes lie on."""
    fx, fz = -math.sin(yaw), -math.cos(yaw)
    co, onc = [], []
    for ln in getattr(window, "lanes", ()):
        if ln.kind != "road" or not ln.travel or len(ln.pts) < 2:
            continue
        if x < ln.min_x - 30 or x > ln.max_x + 30 or z < ln.min_z - 30 or z > ln.max_z + 30:
            continue
        i = min(range(len(ln.pts)), key=lambda i: (ln.pts[i][0] - x) ** 2 + (ln.pts[i][1] - z) ** 2)
        px, pz = ln.pts[i]
        if math.hypot(px - x, pz - z) > 30.0:
            continue
        a, b = (ln.pts[i], ln.pts[i + 1]) if i + 1 < len(ln.pts) else (ln.pts[i - 1], ln.pts[i])
        dx, dz = (b[0] - a[0]) * ln.travel, (b[1] - a[1]) * ln.travel
        nn = math.hypot(dx, dz) or 1.0
        dot = (dx * fx + dz * fz) / nn
        lat = (px - x) * (-fz) + (pz - z) * fx
        if dot > 0.8:
            co.append(lat)
        elif dot < -0.8:
            onc.append(lat)
    if not co or not onc:
        return 0
    return -1 if sum(onc) / len(onc) > sum(co) / len(co) else 1


_ERF_P = 0.3275911
_ERF_A = (0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429)


def _gelu(x: np.ndarray) -> np.ndarray:
    # erf by Abramowitz-Stegun 7.1.26 (error under 1.5e-7): a per-element math.erf is far too slow.
    a = np.abs(x * 0.7071067811865476)
    t = 1.0 / (1.0 + _ERF_P * a)
    y = 1.0 - (((((_ERF_A[4] * t + _ERF_A[3]) * t) + _ERF_A[2]) * t + _ERF_A[1]) * t + _ERF_A[0]) * t * np.exp(-a * a)
    return 0.5 * x * (1.0 + np.sign(x) * y)


def _ln(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + 1e-5) * w + b


_GROUPS = (("slot", _SLOT0, len(SLOTS), 5), ("veh", _SET0, N_SET, 7), ("alt", _ALT0, N_ALT, 1 + len(ALT_D)),
           ("hist", _HIST0, len(LAGS), 7))
_SELF_COLS = np.array(list(range(0, _SLOT0)) + list(range(N_BASE, N_BASE + 7)) + [N_FEAT - 1])


class SceneModel:
    """The network's forward pass in numpy; weights stored as float16, run as float32."""

    def __init__(self, path: Path = MODEL_PATH) -> None:
        w = np.load(path)
        self.w = {k: w[k].astype(np.float32) for k in w.files if k not in ("K", "heads", "depth")}
        self.K, self.heads, self.depth = int(w["K"]), int(w["heads"]), int(w["depth"])

    def _mlp2(self, x: np.ndarray, p: str) -> np.ndarray:
        w = self.w
        return _gelu(x @ w[p + ".0.weight"].T + w[p + ".0.bias"]) @ w[p + ".2.weight"].T + w[p + ".2.bias"]

    def __call__(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """X (n, N_FEAT) float32 -> offsets (n, K, ND, 2) from the reference and probabilities (n, K)."""
        w, n = self.w, len(X)
        s = self._mlp2(X[:, _SELF_COLS], "self_in")
        toks, pads = [s[:, None]], [np.zeros((n, 1), bool)]
        for g, c0, k, wd in _GROUPS:
            blk = X[:, c0:c0 + k * wd].reshape(n, k, wd)
            toks.append(self._mlp2(blk, f"tok_in.{g}") + w[f"pos.{g}"][None])
            pads.append(blk[:, :, 0] < 0.5)
        h = np.concatenate(toks, 1)
        mask = np.where(np.concatenate(pads, 1), -1e9, 0.0).astype(np.float32)[:, None, None, :]
        d = h.shape[-1]
        hd = d // self.heads
        T = h.shape[1]
        for i in range(self.depth):
            p = f"enc.layers.{i}."
            x = _ln(h, w[p + "norm1.weight"], w[p + "norm1.bias"])
            qkv = x @ w[p + "self_attn.in_proj_weight"].T + w[p + "self_attn.in_proj_bias"]
            q, k_, v = (a.reshape(n, T, self.heads, hd).transpose(0, 2, 1, 3) for a in np.split(qkv, 3, -1))
            a = q @ k_.transpose(0, 1, 3, 2) / math.sqrt(hd) + mask
            a = np.exp(a - a.max(-1, keepdims=True))
            a /= a.sum(-1, keepdims=True)
            o = (a @ v).transpose(0, 2, 1, 3).reshape(n, T, d)
            h = h + o @ w[p + "self_attn.out_proj.weight"].T + w[p + "self_attn.out_proj.bias"]
            x = _ln(h, w[p + "norm2.weight"], w[p + "norm2.bias"])
            h = h + _gelu(x @ w[p + "linear1.weight"].T + w[p + "linear1.bias"]) @ w[p + "linear2.weight"].T \
                + w[p + "linear2.bias"]
        z = _ln(np.concatenate([h[:, 0], s], 1), w["head.0.weight"], w["head.0.bias"])
        out = _gelu(z @ w["head.1.weight"].T + w["head.1.bias"]) @ w["head.3.weight"].T + w["head.3.bias"]
        K = self.K
        prof = out[:, :K * ND * 2].reshape(n, K, ND, 2) * 3.0
        lg = out[:, K * ND * 2:]
        e = np.exp(lg - lg.max(1, keepdims=True))
        return prof, e / e.sum(1, keepdims=True)


# Candidates closer than this (mean over 5 to 45 m) are one path.
MERGE_M = 1.5
_NEAR = slice(0, 5)


def clusters(paths: np.ndarray, prob: np.ndarray) -> list[tuple[np.ndarray, float]]:
    """Merge near-identical candidate paths: [(path, summed probability)], most likely first."""
    reps: list[np.ndarray] = []
    ps: list[float] = []
    for c in np.argsort(-prob):
        for n, r in enumerate(reps):
            if np.mean(np.hypot(*(paths[c, _NEAR] - r[_NEAR]).T)) < MERGE_M:
                ps[n] += float(prob[c])
                break
        else:
            reps.append(paths[c])
            ps.append(float(prob[c]))
    order = np.argsort(-np.array(ps))
    return [(reps[i], ps[i]) for i in order]


def resample(poly: np.ndarray, dists) -> np.ndarray:
    """Points at the given arc lengths along a polyline from the origin, extended straight past its end."""
    seg = np.hypot(*np.diff(poly, axis=0).T)
    cum = np.r_[0.0, np.cumsum(seg)]
    out = []
    for d in dists:
        if d <= cum[-1]:
            i = max(1, int(np.searchsorted(cum, d)))
            u = (d - cum[i - 1]) / max(cum[i] - cum[i - 1], 1e-6)
            out.append(poly[i - 1] + u * (poly[i] - poly[i - 1]))
        else:
            dirv = poly[-1] - poly[-2]
            dirv = dirv / max(float(np.hypot(*dirv)), 1e-6)
            out.append(poly[-1] + (d - cum[-1]) * dirv)
    return np.array(out)


def local_points(frame, world: np.ndarray) -> np.ndarray | None:
    """A world path (first point at the subject) seen from ``frame``, resampled at ``D``."""
    ox, oz, fx, fz = frame
    dx, dz = world[:, 0] - ox, world[:, 1] - oz
    pl = np.stack([dx * fx + dz * fz, dx * (-fz) + dz * fx], -1)
    j = int(np.argmin(np.hypot(pl[:, 0], pl[:, 1])))
    poly = np.vstack([[0.0, 0.0], pl[j:] if pl[j, 0] > 0 else pl[j + 1:]])
    return resample(poly, D) if len(poly) >= 2 else None


class PathSmoother:
    """Tracks each candidate across runs with a smoothed probability, keeps the chosen one until another
    is clearly more likely, and eases the published path toward the chosen candidate's shape."""

    TAU_P = 0.4
    TAU_S = 0.15
    MATCH_M = 2.5
    MARGIN = 0.10

    def __init__(self) -> None:
        self.tracks: list[list] = []      # [world points (ND + 1, 2), smoothed probability]
        self.chosen: int | None = None
        self.world: np.ndarray | None = None
        self.prob = 0.0
        self.t = -math.inf

    def step(self, frame, cands: list[tuple[np.ndarray, float]], dt: float, now: float) -> None:
        ap = 1.0 - math.exp(-max(dt, 0.0) / self.TAU_P)
        first = not self.tracks
        prev = [(local_points(frame, w), p) for w, p in self.tracks]
        new_tracks, chosen_new, used = [], None, set()
        origin = np.zeros((1, 2))
        for c, (path, pr) in enumerate(cands):
            best, bd = None, self.MATCH_M
            for n, (lp, _) in enumerate(prev):
                if lp is None or n in used:
                    continue
                d = float(np.mean(np.hypot(*(path[_NEAR] - lp[_NEAR]).T)))
                if d < bd:
                    best, bd = n, d
            if best is not None:
                used.add(best)
                pf = prev[best][1] + ap * (pr - prev[best][1])
                if best == self.chosen:
                    chosen_new = c
            else:
                pf = pr if first else ap * pr
            new_tracks.append([to_world(frame, np.vstack([origin, path])), pf])
        pfs = [p for _, p in new_tracks]
        top = int(np.argmax(pfs))
        if chosen_new is None or pfs[chosen_new] < pfs[top] - self.MARGIN:
            chosen_new = top
        self.tracks, self.chosen = new_tracks, chosen_new
        target = cands[chosen_new][0]
        prev_out = local_points(frame, self.world) if self.world is not None else None
        out = target if prev_out is None else prev_out + (1.0 - math.exp(-max(dt, 0.0) / self.TAU_S)) * (target - prev_out)
        self.world = to_world(frame, np.vstack([origin, out]))
        self.prob = float(pfs[chosen_new])
        self.t = now


@dataclass(frozen=True)
class EgoPrediction:
    """Ego's smoothed most likely path as one thread publishes it for another (ACC reads AEB's)."""

    t: float               # radar frame time it was predicted on
    world: np.ndarray      # (ND + 1, 2) world x, z from ego's path origin; read only
    prob: float


# Curvature breakpoints of a predicted path, this far apart.
PROFILE_STEP_M = 5.0
_DENSE_M = 1.0
# Curvature eases from one step's value to the next over twice this.
_EDGE_M = 0.25


def _cr(p0, p1, p2, p3, n: int) -> list:
    """Centripetal Catmull-Rom from p1 to p2, n samples (p1 included, p2 not)."""
    def tj(ti, a, b):
        return ti + max(math.hypot(b[0] - a[0], b[1] - a[1]), 1e-6) ** 0.5
    t0 = 0.0
    t1 = tj(t0, p0, p1)
    t2 = tj(t1, p1, p2)
    t3 = tj(t2, p2, p3)

    def lerp(a, b, ta, tb, t):
        w = (t - ta) / (tb - ta)
        return a[0] + w * (b[0] - a[0]), a[1] + w * (b[1] - a[1])
    out = []
    for k in range(n):
        t = t1 + (t2 - t1) * k / n
        a1, a2, a3 = lerp(p0, p1, t0, t1, t), lerp(p1, p2, t1, t2, t), lerp(p2, p3, t2, t3, t)
        b1, b2 = lerp(a1, a2, t0, t2, t), lerp(a2, a3, t1, t3, t)
        out.append(lerp(b1, b2, t1, t2, t))
    return out


def curvature_profile(points, kappa0: float, length: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Curvature breakpoints (arc length, curvature; positive turns left) of the path through ``points``.

    ``points`` are (x forward, y right) at increasing distance from the origin, which the path
    leaves along +x on ``kappa0``: the subject's own curvature.
    """
    knots = [(0.0, 0.0)] + [(float(x), float(y)) for x, y in points]
    first = max(math.hypot(*knots[1]), 1.0)
    ext = [(-first, 0.0)] + knots + [(2 * knots[-1][0] - knots[-2][0], 2 * knots[-1][1] - knots[-2][1])]
    raw = []
    for i in range(1, len(ext) - 2):
        seg = math.hypot(ext[i + 1][0] - ext[i][0], ext[i + 1][1] - ext[i][1])
        raw += _cr(ext[i - 1], ext[i], ext[i + 1], ext[i + 2], max(2, int(seg / _DENSE_M)))
    raw.append(knots[-1])
    # Heading (left positive) along the dense curve, by arc length.
    ss, hs = [0.0], [0.0]
    acc = 0.0
    for a, b in zip(raw, raw[1:]):
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        if seg < 1e-6:
            continue
        h = math.atan2(-(b[1] - a[1]), b[0] - a[0])
        h = hs[-1] + (h - hs[-1] + math.pi) % (2 * math.pi) - math.pi
        acc += seg
        ss.append(acc - seg / 2.0)
        hs.append(h)
        if acc > length + 2 * PROFILE_STEP_M:
            break
    # Constant curvature per step, so the heading at every step matches the curve's: a central
    # difference missed the turn-in of the first metres and the error grew along the path.
    ss_out, ks_out = [0.0], [kappa0]
    s_prev, h_prev = 0.0, 0.0
    end = min(acc, length + PROFILE_STEP_M)
    steps = [i * PROFILE_STEP_M for i in range(1, int((end + 1e-6) / PROFILE_STEP_M) + 1)]
    for s, h in zip(steps, np.interp(steps, ss, hs).tolist()):
        k = (h - h_prev) / PROFILE_STEP_M
        ss_out += [s_prev + _EDGE_M, s - _EDGE_M]
        ks_out += [k, k]
        s_prev, h_prev = s, h
    return tuple(ss_out), tuple(ks_out)
