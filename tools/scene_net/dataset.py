"""Scene network samples from the clip store: one row per ego frame, truth from what was driven later.

usage: python tools/scene_net/dataset.py <out_dir> [--workers N] [--limit N] [--skip N] [--holdout] [--from D] [--to D]
``--holdout`` keeps every third frame in order and adds what today's ACC tracker says on it.
Numbers relative to ego only: no world position, map or player identity is written.
"""
import argparse
import bisect
import json
import logging
import math
import os
import random
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from core.road_layout.scene_lookahead import D, ND, drive_side  # noqa: E402
from core.scene_net.inputs import NV, NVD, VD, EgoState, SceneInputs, vehicle_yaw  # noqa: E402
from core.scene_net.truth import lane_truth, turn_evidence, unforeseen  # noqa: E402

TRUCK_MAX_MS = 120 / 3.6
CAR_MAX_MS = 150 / 3.6
_NAME = re.compile(r"(\d{8}T\d{6}Z)_.+_([0-9a-f]{8})\.json\.gz$")
META = ("t", "speed", "has_map", "avoid", "turn_deg", "evidence", "drive", "tmp")


def clip_rows() -> list[dict]:
    from core.aeb.clip_store import default_clip_root
    base = default_clip_root().parent
    rows = []
    for store in ("aeb_clips", "aeb_clips_contributed"):
        if (base / store).is_dir():
            for e in os.scandir(base / store):
                m = _NAME.match(e.name)
                if m:
                    rows.append(dict(id=m[2], at=m[1], path=e.path))
    return sorted(rows, key=lambda r: (r["at"], r["id"]))


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _future(track, j, max_v, origin, frame, reach):
    """The later drive of a track in a frame, 0.5 m apart, cut at a jump, reversing or reckless speed."""
    ox, oz, fx, fz = frame
    pts, yaws, length = [(0.0, 0.0)], [track[3][j]], 0.0
    ts, xs, zs, ys, vs = track
    for i in range(j + 1, len(ts)):
        dt = ts[i] - ts[i - 1]
        step = math.hypot(xs[i] - xs[i - 1], zs[i] - zs[i - 1])
        if dt > 0 and step / dt > 60.0 or abs(_wrap(ys[i] - ys[i - 1])) > math.radians(45) or not -0.5 <= vs[i] <= max_v:
            break
        wx, wz = xs[i] - origin * math.sin(ys[i]) - ox, zs[i] - origin * math.cos(ys[i]) - oz
        p = (wx * fx + wz * fz, -wx * fz + wz * fx)
        d = math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1])
        if d >= 0.5:
            pts.append(p)
            yaws.append(ys[i])
            length += d
        if length > reach + 1.0:
            break
    return np.asarray(pts), yaws


def _at(pts, dists):
    cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))] if len(pts) > 1 else np.zeros(1)
    dists = np.asarray(dists)
    return np.stack([np.interp(dists, cum, pts[:, 0]), np.interp(dists, cum, pts[:, 1])], -1), dists <= cum[-1]


def run(row: dict, holdout: bool):
    from core.aeb.calibration import DEFAULT as CAL, ego_path_params
    from core.aeb.clip_replay import ego_path_replay
    from core.aeb.clip_store import deserialize_clip
    from core.aeb.clip_timebase import replay_frames
    from core.radar.ego_geometry import calibration_geometry
    from core.radar.ego_path import EGO_POSITION_HISTORY_LEN, ego_curvature_from_history
    from core.radar.ego_path_model import EgoPathModel
    from core.radar.elevation import EgoElevationTrack, ElevationGate, build_surface
    from core.radar.reader import TrafficReader
    from tools.map_replay import ClipMap

    clip = deserialize_clip(Path(row["path"]).read_bytes())
    frames = [f for f in replay_frames(clip) if not f.ego.paused]
    if len(frames) < 30:
        return "short"
    cm = ClipMap(clip)
    kin, gain = ego_path_replay(clip, frames=frames)
    geo = frames[0].ego.geometry() or calibration_geometry(CAL.ego_half_length, CAL.ego_half_width, CAL.arc_start_pctg)
    origin = geo.path_origin_m
    model = EgoPathModel(params=ego_path_params(CAL), gain=gain)
    reader, elev, gate = TrafficReader(), EgoElevationTrack(), ElevationGate()
    tick_t = [a.t_mono for a in clip.aeb_ticks]
    pedals = [(float(a.consumed.gasval), float(a.consumed.brakeval)) for a in clip.aeb_ticks]
    tmp = "tmp" in str(clip.metadata.session_kind).lower()
    inputs, ego_tr, veh_tr, kept, drive = SceneInputs(), ([], [], [], [], []), {}, [], 0
    base = _Tracker(CAL, cm.window is not None) if holdout else None
    hist, last_t = [], 0.0
    for k, f in enumerate(frames):
        e, t = f.ego, f.t_wall
        yaw = e.rotationX * 2 * math.pi
        if ego_tr[0] and t <= ego_tr[0][-1]:
            continue
        tk = kin.get(f.t_mono, 0.0)
        st = model.step(tk, yaw, e.speed, e.userSteer) if tk > 0 else model.state
        dec = reader.replay_frame(f.traffic_buf, f.parked_buf, e.coordinateX, e.coordinateY, e.coordinateZ, e.speed,
                                  t) if f.traffic_buf is not None else None
        for series, val in zip(ego_tr, (t, e.coordinateX, e.coordinateZ, yaw, e.speed)):
            series.append(val)
        elev.push(e.coordinateX, e.coordinateZ, e.coordinateY)
        if dec is None:
            continue
        everyone = dec[0] + dec[1]
        pitch = (e.rotationY + 0.5) % 1.0 - 0.5
        off = gate.step(everyone, build_surface(e.coordinateY, -pitch * 2 * math.pi, elev), e.coordinateX,
                        e.coordinateZ, yaw)
        vehicles = [v for v in everyone if v.id not in off]
        for v in vehicles:
            if not v.is_parked:
                for series, val in zip(veh_tr.setdefault(v.id, ([], [], [], [], [])),
                                       (t, v.position.x, v.position.z, vehicle_yaw(v), v.speed)):
                    series.append(val)
        every = 3 if holdout else 6 if e.speed >= 0.5 else 18
        due = k % every == 0
        snap = cm(e, vehicles if due else ()) if cm.window is not None else None
        route = snap.route if snap is not None else None
        i = bisect.bisect_right(tick_t, f.t_mono) - 1
        gas, brake = pedals[i] if i >= 0 else (0.0, 0.0)
        ego = EgoState(t, e.coordinateX, e.coordinateZ, yaw, e.speed, e.userSteer, st.kappa_path, origin,
                       bool(getattr(e, "blinkerLeft", False)), bool(getattr(e, "blinkerRight", False)), gas, brake,
                       int(getattr(e, "trailer_count", 0) or 0),
                       float(getattr(e, "estimated_total_mass_kg", 0.0) or 0.0), tmp)
        inputs.push(ego, vehicles, route)
        if base is not None:
            hist.append((t, e.coordinateX, e.coordinateZ))
            del hist[:-EGO_POSITION_HISTORY_LEN]
            dt = max(1e-3, min(f.t_mono - last_t if last_t else 1 / 30, 0.2))
            last_t = f.t_mono
            base.step(f.t_mono, dt, everyone, vehicles, ego, ego_curvature_from_history(hist), off, e.geometry(), snap)
        if not due or not -0.5 <= e.speed <= TRUCK_MAX_MS:
            continue
        if cm.window is not None and drive == 0:
            drive = drive_side(cm.window, e.coordinateX, e.coordinateZ, yaw)
        tok = inputs.tokens(ego, vehicles, route, snap.target_routes if snap is not None else None, drive)
        by_id = {v.id: v for v in vehicles}
        kept.append((len(ego_tr[0]) - 1, tok, [(by_id[i], len(veh_tr[i][0]) - 1 if i in veh_tr and not by_id[i].is_parked
                                                else -1, by_id[i].is_trailer, by_id[i].size.length) for i in tok.ids],
                     base.read(tok, ego) if base is not None else None))
    cols = {n: [] for n in ("ego", "alt", "hist", "trail", "veh", "own", "ref", "own_ref", "Y", "M", "VL", "VY", "VM",
                            "meta", "ids")}
    extra = {n: [] for n in ("track", "path_err")} if holdout else {}
    for j, tok, vs, said in kept:
        pts, yaws = _future(ego_tr, j, TRUCK_MAX_MS, origin, tok.frame, D[-1])
        y, m = _at(pts, D)
        evidence = turn_evidence(tok)
        vl = np.full((NV, 3), np.nan, np.float32)
        vy, vm = np.zeros((NV, NVD, 2), np.float32), np.zeros((NV, NVD), np.float32)
        avoid = False
        for n, (v, jv, is_trailer, length) in enumerate(vs):
            px, py = float(tok.veh[n, 1]) * 50.0, float(tok.veh[n, 2]) * 10.0
            lane = None if jv < 0 or is_trailer else lane_truth(pts, px, py)
            if lane is not None:
                if not unforeseen(tok, n, lane[0]):
                    vl[n] = lane
                elif abs(float(tok.veh[n, 18])) < 0.3 and tok.veh[n, 5] < -0.15:
                    avoid = True
            if jv >= 0 and abs(veh_tr[v.id][4][jv]) >= 0.5:
                tr = veh_tr[v.id]
                yw = tr[3][jv]
                fut, _ = _future(tr, jv, TRUCK_MAX_MS if length > 7.0 else CAR_MAX_MS, 0.0,
                                 (tr[1][jv], tr[2][jv], -math.sin(yw), -math.cos(yw)), VD[-1])
                vy[n], vm[n] = _at(fut, VD)
        if not m.any() and np.isnan(vl[:, 0]).all() and not vm.any():
            continue
        ids = np.full(NV, -1, np.int64)
        ids[:len(tok.ids)] = tok.ids
        meta = (ego_tr[0][j] - ego_tr[0][0], ego_tr[4][j], tok.has_map, avoid, abs(math.degrees(_wrap(yaws[-1] - yaws[0]))),
                evidence, drive, tmp)
        for name, val in dict(ego=tok.ego, alt=tok.alt, hist=tok.hist, trail=tok.trail, veh=tok.veh, own=tok.own,
                              ref=tok.ref, own_ref=tok.own_ref, Y=y, M=m, VL=vl, VY=vy, VM=vm, meta=meta).items():
            half = name in ("ego", "alt", "hist", "trail", "veh", "own")
            cols[name].append(np.asarray(val, np.float16 if half else np.float32))
        cols["ids"].append(ids)
        if holdout:
            track, err = base.score(said, y, tok, m)
            extra["track"].append(track)
            extra["path_err"].append(err)
    if not cols["Y"]:
        return "no samples"
    return int(row["id"], 16), {k: np.stack(v) for k, v in {**cols, **extra}.items()}


class _Tracker:
    """Today's ACC tracker on the same frames: [0] without a map, [1] with map and learned lookahead."""

    def __init__(self, cal, has_map: bool) -> None:
        from core.acc.tracker import ACCTracker
        from core.aeb.learned_paths import LearnedPaths
        self.cal, self.has_map = cal, has_map
        self.trackers = [ACCTracker(), ACCTracker()]
        self.trackers[1].use_learned_path = True
        self.learned = LearnedPaths()

    def step(self, t, dt, everyone, vehicles, ego, k_hist, off, geometry, snap) -> None:
        if self.has_map:
            self.learned.step(t, snap, (t, ego.x, ego.z, ego.yaw, ego.speed, ego.steer, ego.kappa_aeb, ego.origin_m),
                              vehicles, (ego.blinker_left, ego.blinker_right, ego.gas, ego.brake, ego.trailers,
                                         ego.mass_kg, ego.tmp), self.cal)
        for i, tr in enumerate(self.trackers):
            if i and not self.has_map:
                continue
            tr.update(now_mono=t, dt=dt, vehicles=everyone, ego_x=ego.x, ego_z=ego.z, ego_yaw_rad=ego.yaw,
                      ego_speed_ms=ego.speed, ego_steer=ego.steer, ego_history_kappa=k_hist,
                      blinker_left=ego.blinker_left, blinker_right=ego.blinker_right, off_surface_ids=off,
                      ego_geometry=geometry, map_snapshot=snap if i else None,
                      ego_prediction=self.learned.ego_prediction if i else None)

    def read(self, tok, ego):
        from core.acc.tracker import effective_score
        track = np.zeros((2, NV, 3), np.float32)
        for i, tr in enumerate(self.trackers):
            for n, vid in enumerate(tok.ids):
                st = tr.tracks.get(vid)
                if st is not None and st.last_seen_this_frame:
                    track[i, n] = st.in_path, effective_score(st), st.failsafe_score
        return track, [(tr.last_road_model, tr.last_map_ctx) for tr in self.trackers], ego.origin_m

    def score(self, said, y, tok, m):
        """Lateral error of the tracker's own idea of ego's path at each distance ego later reached."""
        from core.scene_net.inputs import arc_coords
        track, roads, origin = said
        ox, oz, fx, fz = tok.frame
        kappa = float(tok.ego[3]) / 50.0
        err = np.full((2, ND), np.nan, np.float32)
        for i, (road, ctx) in enumerate(roads):
            if i and not self.has_map:
                continue
            for n in range(ND):
                if m[n]:
                    x, yy = float(y[n, 0]), float(y[n, 1])
                    s, side = road.road_coords(x + origin, yy)
                    w = road.trust_at(s)
                    lat = w * side + (1 - w) * arc_coords(kappa, x, yy)[1]
                    if ctx is not None:
                        lat = ctx.blend(ox + x * fx - yy * fz, oz + x * fz + yy * fx, lat)[0]
                    err[i, n] = lat
        return track, err


def _quiet():
    logging.disable(logging.CRITICAL)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0, help="leave out the first N of the shuffled clips, an earlier --limit")
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--from", dest="start", default="")
    ap.add_argument("--to", dest="end", default="9")
    a = ap.parse_args()
    rows = [r for r in clip_rows() if a.start <= r["at"] < a.end]
    random.Random(5).shuffle(rows)
    rows = rows[a.skip:][:a.limit or None]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    buf, part, errors, t0, n = [], 0, {}, time.time(), 0

    def flush():
        nonlocal part
        if buf:
            data = {k: np.concatenate([b[1][k] for b in buf]) for k in buf[0][1]}
            clip = np.concatenate([np.full(len(b[1]["Y"]), b[0], np.int64) for b in buf])
            np.savez(out / f"part{part:03d}.npz", clip=clip, **data)
            part += 1
            buf.clear()

    with ProcessPoolExecutor(a.workers, initializer=_quiet) as ex:
        for f in as_completed([ex.submit(run, r, a.holdout) for r in rows]):
            n += 1
            try:
                r = f.result()
            except Exception as exc:  # one odd clip must not end the build
                r = f"{type(exc).__name__}: {exc}"[:90]
            if isinstance(r, str):
                errors[r] = errors.get(r, 0) + 1
            else:
                buf.append(r)
            if len(buf) >= 1500:
                flush()
            if n % 1000 == 0:
                print(n, round(time.time() - t0), flush=True)
    flush()
    (out / "info.json").write_text(json.dumps(dict(clips=n, errors=errors, start=a.start, end=a.end, holdout=a.holdout)))
    print("clips", n, "parts", part, "errors", errors, "s", round(time.time() - t0))


if __name__ == "__main__":
    main()
