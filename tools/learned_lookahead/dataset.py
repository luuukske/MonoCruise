"""Scene lookahead dataset: ego and every other moving vehicle in a clip as subjects, any speed, any distance.

Excluded: trucks over 120 km/h and cars over 150 km/h anywhere in the sample's window (reckless),
reversing, and windows with a position or heading jump (lag catch-ups, teleports).
Writes npz parts: X features, Y (dx, dy) to the true point per distance, M mask, B baseline
laterals (map path, ACC-style fused, own arc), META per sample. Ego-frame numbers only.
usage: python tools/learned_lookahead/dataset.py <meta.json> <out_dir> [workers] [ids.json]
"""
import sys
import os
import json
import math
import bisect
SCR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(SCR)))
sys.path.insert(0, SCR)
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import features as F

EGO_EVERY = 3
OTHER_EVERY = 16
TMP_EVERY = 8
ROUTE_EVERY = 2
MAX_OTHERS = 8
MIN_V = 0.5
TRUCK_MAX = 120 / 3.6
CAR_MAX = 150 / 3.6
PREDICT_ONLY = False   # prediction at runtime: no future truth needed
META_COLS = ("is_ego", "is_tmp", "has_route", "lc", "dpsi", "slow_ahead", "signed", "branch", "v", "switched", "truck",
             "drive")


def _init():
    import logging
    logging.disable(logging.CRITICAL)


class Track:
    def __init__(self):
        self.k, self.t, self.x, self.z, self.yaw, self.v = [], [], [], [], [], []

    def add(self, k, t, x, z, yaw, v):
        for series, val in ((self.k, k), (self.t, t), (self.x, x), (self.z, z), (self.yaw, yaw), (self.v, v)):
            series.append(val)


def _rate(ts, vs, j, back):
    t1 = ts[j]
    i = j
    while i > 0 and t1 - ts[i - 1] <= back:
        i -= 1
    return (vs[j] - vs[i]) / (t1 - ts[i]) if t1 - ts[i] > 1e-3 else 0.0


def _unwrap(yaws):
    out, acc = [], 0.0
    for i, y in enumerate(yaws):
        if i:
            acc += (y - yaws[i - 1] + math.pi) % (2 * math.pi) - math.pi
        out.append(acc)
    return out


def sample(tr, j, origin, kappa_ref, route, mp, is_ego, extra, others, max_v):
    """One sample for the subject whose track is tr, at track index j. None when excluded."""
    x0, z0, yaw0, v0 = tr.x[j], tr.z[j], tr.yaw[j], tr.v[j]
    if v0 < MIN_V:
        return None
    fx, fz = -math.sin(yaw0), -math.cos(yaw0)
    ox, oz = x0 + origin * fx, z0 + origin * fz
    # Truth along the later track; the window ends at 150 m or the clip's end.
    pts = [(ox, oz)]
    length = 0.0
    end = j
    for i in range(j + 1, len(tr.x)):
        dt = tr.t[i] - tr.t[i - 1]
        step = math.hypot(tr.x[i] - tr.x[i - 1], tr.z[i] - tr.z[i - 1])
        dyaw = abs((tr.yaw[i] - tr.yaw[i - 1] + math.pi) % (2 * math.pi) - math.pi)
        if dt > 0 and (step / dt > 60.0 or dyaw > math.radians(45)) or tr.v[i] < -0.5:
            if PREDICT_ONLY:
                break
            return None
        if tr.v[i] > max_v:
            if PREDICT_ONLY:
                break
            return None
        yi = tr.yaw[i]
        px, pz = tr.x[i] - origin * math.sin(yi), tr.z[i] - origin * math.cos(yi)
        step_pt = math.hypot(px - pts[-1][0], pz - pts[-1][1])
        if step_pt >= 0.5:
            pts.append((px, pz))
            length += step_pt
        end = i
        if length >= F.D[-1] + 1.0:
            break
    for i in range(max(0, j - 6), j + 1):
        if tr.v[i] > max_v:
            return None
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    yv = np.zeros((F.ND, 2), np.float32)
    mv = np.zeros(F.ND, np.float32)
    bv = np.full((F.ND, 3), np.nan, np.float32)
    shape = []
    truth_lat = []
    from core.acc.road_model import arc_coords
    for di, d in enumerate(F.D):
        rx, ry, rh = F.reference(mp, kappa_ref, d)
        ax, ay = F.arc_point(kappa_ref, d)
        dev = (ry - ay) * math.cos(rh) - (rx - ax) * math.sin(rh)
        w = mp.trust_at(d) if (mp is not None and d <= mp.reach_m) else 0.0
        shape.append((rx, ry, w, dev))
        if cum[-1] < d:
            truth_lat.append(None)
            continue
        i = bisect.bisect_left(cum, d)
        a, b = pts[i - 1], pts[i]
        u = (d - cum[i - 1]) / max(cum[i] - cum[i - 1], 1e-6)
        wx, wz = a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])
        dx, dz = wx - ox, wz - oz
        px, py = dx * fx + dz * fz, dx * (-fz) + dz * fx
        yv[di] = (px - rx, py - ry)
        mv[di] = 1.0
        arc_lat = arc_coords(kappa_ref, px, py)[1]
        c = mp.coords(px, py) if mp is not None else None
        mp_lat = c[1] if c is not None else np.nan
        fused = arc_lat if c is None else w * mp_lat + (1.0 - w) * arc_lat
        bv[di] = (mp_lat, fused, arc_lat)
        truth_lat.append((py - ry))
    if mv.sum() == 0 and not PREDICT_ONLY:
        return None
    # Traffic around the subject, placed against its reference path.
    tl = []
    tset = []
    for vx, vz, vs, vyaw in others:
        dx, dz = vx - ox, vz - oz
        px, py = dx * fx + dz * fz, dx * (-fz) + dz * fx
        if math.hypot(px, py) > 150.0 or px < -40.0:
            continue
        c = mp.coords(px, py) if (mp is not None and px > 0) else None
        tl.append((c[0], c[1], vs) if c is not None else (px, py, vs))
        dh = (vyaw - yaw0 + math.pi) % (2 * math.pi) - math.pi
        tset.append((math.hypot(px, py), (px, py, dh, vs * math.cos(dh) - v0, vs * math.sin(-dh), 0.0)))
    tset = [p for _, p in sorted(tset)[:F.N_SET]]
    sl = F.slots(tl, v0)
    tsl = [(s_, off, vs) for s_, off, vs in tl if 0 < s_ < 60 and abs(off) < 1.75 and (abs(vs) < 2.0 or vs - v0 < -3.0)]
    s = dict(extra, v=v0, slots=sl, shape=shape, route=route, tset=tset, frame=(ox, oz, fx, fz))
    feats = F.features(s)
    lc = 0.0
    if route is not None:
        lc = float(any(t is not None and abs(t) > 1.75 for t in truth_lat))
    ends = [tr.yaw[end] - yaw0]
    dpsi = abs(math.degrees((ends[0] + math.pi) % (2 * math.pi) - math.pi))
    meta = (float(is_ego), float(extra["is_tmp"]), float(route is not None), lc, dpsi, float(bool(tsl)),
            float(F.evidence(s)), (route["branch"] if route else 300.0), v0,
            float(route["switched"]) if route else 0.0, float(extra["is_truck"]), float(extra["drive"]))
    return feats, yv, mv, bv, meta


def _hist(tr, j, steer_by_k=None, offs=None):
    """Subject's past at each lag, in its frame at j: (x, y, heading change, speed, steer, route offset)."""
    x0, z0, y0 = tr.x[j], tr.z[j], tr.yaw[j]
    fx, fz = -math.sin(y0), -math.cos(y0)
    out = []
    for lag in F.LAGS:
        tt = tr.t[j] - lag
        i = bisect.bisect_left(tr.t, tt, 0, j + 1)
        cand = [c for c in (i - 1, i) if 0 <= c <= j]
        if not cand:
            out.append(None)
            continue
        i = min(cand, key=lambda c: abs(tr.t[c] - tt))
        if abs(tr.t[i] - tt) > 0.15:
            out.append(None)
            continue
        px, py = F.to_frame(x0, z0, fx, fz, tr.x[i], tr.z[i])
        dh = (tr.yaw[i] - y0 + math.pi) % (2 * math.pi) - math.pi
        steer = steer_by_k[tr.k[i]] if steer_by_k is not None else 0.0
        off = None
        if offs:
            ts = [p[0] for p in offs]
            m = bisect.bisect_left(ts, tr.t[i])
            near = [c for c in (m - 1, m) if 0 <= c < len(offs)]
            if near:
                c = min(near, key=lambda c: abs(offs[c][0] - tr.t[i]))
                off = offs[c][1] if abs(offs[c][0] - tr.t[i]) <= 0.15 else None
        out.append((px, py, dh, tr.v[i], steer, off))
    return out


def _drive_side(window, ego):
    """+1 right-hand traffic, -1 left-hand (UK), 0 unknown: which side oncoming lanes lie on."""
    votes = 0
    n = len(ego.x)
    for j in sorted({0, n // 2, n - 1}):
        x, z, yaw = ego.x[j], ego.z[j], ego.yaw[j]
        fx, fz = -math.sin(yaw), -math.cos(yaw)
        co, onc = [], []
        for ln in window.lanes:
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
        if co and onc:
            votes += 1 if sum(onc) / len(onc) > sum(co) / len(co) else -1
    return 0 if votes == 0 else (-1 if votes > 0 else 1)


def _length(pts):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


def _route_dict(route, off_hist, t):
    """Route summary plus the offset rate and whether the route switched lanes in the last 1.5 s."""
    j = len(off_hist) - 1
    while j > 0 and t - off_hist[j - 1][0] <= 0.5:
        j -= 1
    rate = (route.offset_m - off_hist[j][1]) / (t - off_hist[j][0]) if t - off_hist[j][0] > 1e-3 else 0.0
    switched = any(t - ta <= 1.5 and abs(ob - oa) > 2.0
                   for (ta, oa), (tb, ob) in zip(off_hist, off_hist[1:]))
    return dict(off=route.offset_m, off_rate=max(-3.0, min(3.0, rate)), head=route.heading_err_rad,
                lane_count=route.lane_count, kind=route.kind,
                branch=min(route.branch_s, 300.0) if route.branch_s is not None else 300.0,
                merge=min(route.merge_s, 300.0) if route.merge_s is not None else 300.0,
                n_alt=len(route.alternatives), reach=route.reach_m, switched=switched,
                lane_index=route.lane_index, pts=route.pts, alts=route.alternatives)


def run(path_str, cut_at):
    from core.acc.ego_path import blend_curvature
    from core.aeb.calibration import DEFAULT as CAL, ego_path_params
    from core.aeb.clip_replay import ego_path_replay
    from core.aeb.clip_store import deserialize_clip
    from core.aeb.clip_timebase import replay_frames
    from core.radar.ego_geometry import calibration_geometry
    from core.radar.ego_path import EGO_POSITION_HISTORY_LEN, ego_curvature_from_history
    from core.radar.ego_path_model import EgoPathModel
    from core.radar.reader import TrafficReader
    from core.road_layout.ego_route import EgoRouter
    from core.road_layout.map_path import PathParams, build_map_path
    from tools.map_replay import match_clip
    from pathlib import Path

    clip = deserialize_clip(Path(path_str).read_bytes())
    meta = clip.metadata
    cid = meta.clip_id[:8]
    test = meta.captured_at >= cut_at
    frames = [f for f in replay_frames(clip) if not f.ego.paused]
    if len(frames) < 30:
        return dict(id=cid, error="short")
    game, window = match_clip(clip)
    tkin_by_t, warm = ego_path_replay(clip, frames=frames)
    geo = frames[0].ego.geometry() or calibration_geometry(CAL.ego_half_length, CAL.ego_half_width, CAL.arc_start_pctg)
    origin = geo.path_origin_m
    model = EgoPathModel(params=ego_path_params(CAL), gain=warm)
    reader = TrafficReader()
    prm = PathParams()
    ego_router = EgoRouter()
    routers = {}
    ego = Track()
    ego_x = []           # per ego index: steer, k_aeb, k_acc, k_hist, bl, br
    ego_routes = []
    ego_off = []
    hist = []
    veh = {}             # vid -> Track
    vinfo = {}           # vid -> (is_tmp, length, truck)
    vroutes = {}         # (vid, frame k) -> route
    voff = {}            # vid -> [(t, offset)]
    frame_traffic = []   # per frame: [(vid, x, z, v)]
    for k, f in enumerate(frames):
        e = f.ego
        yaw = e.rotationX * 2.0 * math.pi
        fx, fz = -math.sin(yaw), -math.cos(yaw)
        t = f.t_wall
        tk = tkin_by_t.get(f.t_mono, 0.0)
        st = model.step(tk, yaw, e.speed, e.userSteer) if tk > 0.0 else model.state
        hist.append((f.t_mono, e.coordinateX, e.coordinateZ))
        if len(hist) > EGO_POSITION_HISTORY_LEN:
            del hist[0]
        k_hist = ego_curvature_from_history(hist) or 0.0
        k_acc = blend_curvature(e.userSteer, k_hist, e.speed)
        ego.add(k, t, e.coordinateX, e.coordinateZ, yaw, e.speed)
        ego_x.append((e.userSteer, st.kappa_path, k_acc, k_hist, bool(getattr(e, "blinkerLeft", False)),
                      bool(getattr(e, "blinkerRight", False))))
        r = ego_router.step(window, e.coordinateX, e.coordinateY, e.coordinateZ, fx, fz) if window is not None else None
        ego_routes.append(r)
        if r is not None:
            ego_off.append((t, r.offset_m))
        dec = reader.replay_frame(f.traffic_buf, f.parked_buf, e.coordinateX, e.coordinateY, e.coordinateZ,
                                  e.speed, t) if f.traffic_buf is not None else None
        fr = []
        for v in (dec[0] + dec[1]) if dec is not None else []:
            vy = v._smooth_yaw if v._smooth_yaw is not None else math.radians(v.rotation.euler()[1])
            veh.setdefault(v.id, Track()).add(k, t, v.position.x, v.position.z, vy, v.speed)
            if v.id not in vinfo:
                L = v.size.length + sum(tr_.size.length for tr_ in v.trailers)
                vinfo[v.id] = (bool(v.is_tmp), L, L > 7.0 or bool(v.trailers))
            fr.append((v.id, v.position.x, v.position.z, v.speed, vy))
            if (window is not None and k % ROUTE_EVERY == 0 and abs(v.speed) >= MIN_V and not v.is_parked
                    and math.hypot(v.position.x - e.coordinateX, v.position.z - e.coordinateZ) < 250.0):
                rt = routers.setdefault(v.id, EgoRouter(divergence=True))
                route = rt.step(window, v.position.x, v.position.y, v.position.z, -math.sin(vy), -math.cos(vy))
                vroutes[(v.id, k)] = route
                if route is not None:
                    voff.setdefault(v.id, []).append((t, route.offset_m))
        frame_traffic.append(fr)
    tick_t = [a.t_mono for a in clip.aeb_ticks]
    pedals = [(float(a.consumed.gasval), float(a.consumed.brakeval)) for a in clip.aeb_ticks]
    tmp_sess = "tmp" in str(meta.session_kind).lower()
    drive = _drive_side(window, ego) if window is not None else 0
    rows = []
    ego_unwrap = _unwrap(ego.yaw)
    last_on = None
    blink_age = []
    for k in range(len(frames)):
        bl, br = ego_x[k][4], ego_x[k][5]
        last_on = (ego.t[k] if last_on is None else last_on) if (bl or br) else None
        blink_age.append(min(ego.t[k] - last_on, 5.0) if last_on is not None else -1.0)
    # Ego subjects.
    steer_s = [p[0] for p in ego_x]
    for j in range(0, len(frames), EGO_EVERY):
        steer, k_aeb, k_acc, k_hist, bl, br = ego_x[j]
        r = ego_routes[j]
        t = ego.t[j]
        rd = None
        mp = None
        if r is not None:
            oh = [p for p in ego_off if p[0] <= t and t - p[0] <= 2.0]
            rd = _route_dict(r, oh or [(t, r.offset_m)], t)
            fx, fz = -math.sin(ego.yaw[j]), -math.cos(ego.yaw[j])
            mp = build_map_path(r, ego.x[j], ego.z[j], fx, fz, k_acc, ego.v[j], prm, origin_m=origin)
        pi_ = bisect.bisect_right(tick_t, frames[j].t_mono) - 1
        gas, brk = pedals[pi_] if pi_ >= 0 else (0.0, 0.0)
        e = frames[j].ego
        extra = dict(acc=_rate(ego.t, ego.v, j, 0.5), yaw_rate=_rate(ego.t, ego_unwrap, j, 0.5), kappa=k_acc,
                     is_ego=True, is_tmp=False, is_truck=True, length=16.0, steer=steer,
                     steer_rate=_rate(ego.t, steer_s, j, 0.5), k_aeb=k_aeb, bl=bl, br=br, blink_age=blink_age[j],
                     gas=gas, brake=brk, trailers=float(getattr(e, "trailer_count", 0) or 0),
                     mass=float(getattr(e, "estimated_total_mass_kg", 0.0) or 0.0), tmp_session=tmp_sess,
                     hist=_hist(ego, j, steer_s, ego_off), drive=drive)
        others = [(x, z, v, yw) for vid, x, z, v, yw in frame_traffic[j]]
        out = sample(ego, j, origin, k_acc, rd, mp, True, extra, others, TRUCK_MAX)
        if out is not None:
            rows.append(out)
    # Other vehicles.
    for vid, tr in veh.items():
        is_tmp, L, truck = vinfo[vid]
        unwrap = _unwrap(tr.yaw)
        picked = 0
        for j in range(len(tr.k)):
            k = tr.k[j]
            if k % (TMP_EVERY if is_tmp else OTHER_EVERY):
                continue
            if window is not None and (vid, k) not in vroutes:
                continue
            if window is None and math.hypot(tr.x[j] - ego.x[k], tr.z[j] - ego.z[k]) > 250.0:
                continue
            if tr.v[j] < MIN_V:
                continue
            # Nearest subjects first is not needed: the per-frame cap keeps clips balanced.
            yr = _rate(tr.t, unwrap, j, 0.5)
            kap = yr / max(tr.v[j], 1.0)
            r = vroutes.get((vid, k))
            rd = mp = None
            if r is not None:
                oh = [p for p in voff.get(vid, []) if p[0] <= tr.t[j] and tr.t[j] - p[0] <= 2.0]
                rd = _route_dict(r, oh or [(tr.t[j], r.offset_m)], tr.t[j])
                mp = build_map_path(r, tr.x[j], tr.z[j], -math.sin(tr.yaw[j]), -math.cos(tr.yaw[j]), kap, tr.v[j], prm)
            extra = dict(acc=_rate(tr.t, tr.v, j, 0.5), yaw_rate=yr, kappa=kap, is_ego=False, is_tmp=is_tmp,
                         is_truck=truck, length=L, hist=_hist(tr, j, None, voff.get(vid)), drive=drive)
            others = [(x, z, v, yw) for oid, x, z, v, yw in frame_traffic[k] if oid != vid]
            others.append((ego.x[k], ego.z[k], ego.v[k], ego.yaw[k]))
            out = sample(tr, j, 0.0, kap, rd, mp, False, extra, others, TRUCK_MAX if truck else CAR_MAX)
            if out is not None:
                rows.append(out)
                picked += 1
    if not rows:
        return dict(id=cid, error="no samples")
    X = np.array([r[0] for r in rows], np.float16)
    Y = np.stack([r[1] for r in rows])
    M = np.stack([r[2] for r in rows])
    B = np.stack([r[3] for r in rows])
    META = np.array([r[4] for r in rows], np.float32)
    return dict(id=cid, test=test, game=game, X=X, Y=Y, M=M, B=B, META=META)


def main():
    meta = json.load(open(sys.argv[1]))
    out_dir = sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    ids = set(json.load(open(sys.argv[4]))) if len(sys.argv) > 4 else None
    os.makedirs(out_dir, exist_ok=True)
    from core.aeb.clip_store import default_clip_root
    base = default_clip_root().parent
    rows = [r for r in meta if ids is None or r["id"] in ids]
    ats = sorted(r["at"] for r in meta)
    cut = ats[int(0.8 * len(ats))]
    print("clips", len(rows), "test from", cut, flush=True)
    buf, part, done, errs = [], 0, 0, {}

    def flush():
        nonlocal buf, part
        if not buf:
            return
        def cat(k):
            return np.concatenate([b[k] for b in buf])
        clip_idx = np.concatenate([np.full(len(b["X"]), int(b["id"], 16), np.int64) for b in buf])
        test = np.concatenate([np.full(len(b["X"]), b["test"], bool) for b in buf])
        np.savez(os.path.join(out_dir, f"part{part:03d}.npz"), X=cat("X"), Y=cat("Y"), M=cat("M"), B=cat("B"),
                 META=cat("META"), clip=clip_idx, test=test, ids=np.array([b["id"] for b in buf]))
        part, buf = part + 1, []

    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        futs = {ex.submit(run, str(base / r["file"]), cut): r["id"] for r in rows}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as exc:
                r = dict(id=futs[f], error=f"{type(exc).__name__}: {exc}"[:80])
            done += 1
            if "error" in r:
                errs[r["error"]] = errs.get(r["error"], 0) + 1
            else:
                buf.append(r)
            if len(buf) >= 1500:
                flush()
            if done % 1000 == 0:
                print(done, flush=True)
    flush()
    print("done", done, "errors", errs, flush=True)


if __name__ == "__main__":
    main()
