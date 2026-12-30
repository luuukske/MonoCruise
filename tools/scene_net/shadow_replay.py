"""Recorded clips through the live scene thread, its process and its shadow log, beside the real ACC thread.

usage: python tools/scene_net/shadow_replay.py <out_dir> [--from D] [--to D] [--skip N] [--limit N] [--workers N]
       [--no-map] [--tracker]
Read the result with ``shadow_report.py <out_dir>/*/scene_shadow.csv``. ``--tracker`` keeps ACC on its own
tracker, for a comparison. Prints how steady the closest lead was.
"""
import argparse
import math
import os
import random
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

_RIG = None


class _Rig:
    """Stub siblings in the registry around the real scene and ACC threads, stepped by hand."""

    def __init__(self, out: Path, tracker_only: bool) -> None:
        import core.map_thread.thread as map_thread
        import core.scene_net.thread as scene
        from core.acc.thread import ACCThread
        from core.scene_net.shadow_log import ShadowLog
        from core.thread_management.registry import registry
        self.map = None
        map_thread.map_snapshot = scene.map_snapshot = lambda *a: self.map
        lock = threading.Lock
        self.radar = SimpleNamespace(_lock=lock(), t_mono=0.0, paused=False)
        self.tel = SimpleNamespace(_lock=lock())
        self.pedal = SimpleNamespace(_lock=lock(), gasval=0.0, brakeval=0.0)
        self.aeb = SimpleNamespace(_lock=lock(), snapshot=SimpleNamespace(ego_arc=SimpleNamespace(curvature=0.0)))
        self.aeb_thread = SimpleNamespace(name="aeb_thread", data=self.aeb, is_alive=lambda: True, ego_prediction=None)
        self.acc, self.scene = ACCThread(), scene.SceneThread()
        acc = SimpleNamespace(name="acc_thread", data=self.acc.data, is_alive=lambda: True)
        for t in (SimpleNamespace(name="radar_thread", data=self.radar, is_alive=lambda: True),
                  SimpleNamespace(name="telemetry_thread", data=self.tel, is_alive=lambda: True),
                  SimpleNamespace(name="main_pedal_thread", data=self.pedal, is_alive=lambda: True), self.aeb_thread, acc,
                  SimpleNamespace(name="scene_thread", data=self.scene.data, is_alive=lambda: not tracker_only)):
            registry._threads[t.name] = t
        out.mkdir(parents=True, exist_ok=True)
        self.scene._log = ShadowLog(out)
        self.acc.running = self.scene.running = True
        self.acc.setup()
        self.scene.setup()
        self.clock = 0.0


class _Steady:
    """How the closest published lead behaved over one clip."""

    def __init__(self) -> None:
        self.n = dict(s=0.0, lead_s=0.0, scene_s=0.0, changes=0, dropouts=0)
        self._last, self._gone, self._t = None, {}, None

    def step(self, t: float, acc) -> None:
        dt, self._t = 0.0 if self._t is None else t - self._t, t
        now = acc.lead_id if acc.has_lead else None
        self.n["s"] += dt
        self.n["lead_s"] += dt * (now is not None)
        self.n["scene_s"] += dt * acc.scene_leads
        if now != self._last:
            self.n["changes"] += 1
            if self._last is not None:
                self._gone[self._last] = t
            # Back within 1.5 s: the lead was never really gone.
            self.n["dropouts"] += now is not None and t - self._gone.get(now, -9.0) < 1.5
            self._last = now


def _start(out: str, tracker_only: bool) -> None:
    import logging
    logging.disable(logging.CRITICAL)
    global _RIG
    _RIG = _Rig(Path(out) / f"w{os.getpid()}", tracker_only)


def run(row: dict, with_map: bool) -> str | dict:
    from core.acc.tracker import ACCTracker
    from core.aeb.calibration import DEFAULT as CAL, ego_path_params
    from core.aeb.clip_replay import ego_path_replay
    from core.aeb.clip_store import deserialize_clip
    from core.aeb.clip_timebase import replay_frames
    from core.aeb.learned_paths import LearnedPaths
    from core.radar.ego_path import EGO_POSITION_HISTORY_LEN, ego_curvature_from_history
    from core.radar.ego_path_model import EgoPathModel
    from core.radar.elevation import EgoElevationTrack, ElevationGate, build_surface
    from core.radar.reader import TrafficReader
    from core.sending_thread.debug_csv import drain_debug_csv
    from tools.map_replay import ClipMap
    rig = _RIG
    clip = deserialize_clip(Path(row["path"]).read_bytes())
    frames = [f for f in replay_frames(clip) if not f.ego.paused and f.traffic_buf is not None]
    if len(frames) < 30:
        return "short"
    cm = ClipMap(clip) if with_map else None
    kin, gain = ego_path_replay(clip, frames=frames)
    model, learned = EgoPathModel(params=ego_path_params(CAL), gain=gain), LearnedPaths()
    reader, elev, gate = TrafficReader(), EgoElevationTrack(), ElevationGate()
    tmp = "tmp" in str(clip.metadata.session_kind).lower()
    rig.acc._tracker = ACCTracker()
    # A clip starts ten seconds after the last one on both clocks, as a reload would.
    shift = rig.clock + 10.0 - frames[0].t_wall
    shift_mono = rig.clock + 10.0 - frames[0].t_mono
    hist, r, steady = [], rig.radar, _Steady()
    for k, f in enumerate(frames):
        e, t = f.ego, f.t_wall + shift
        if hist and t <= hist[-1][0]:
            continue
        yaw = e.rotationX * 2 * math.pi
        tk = kin.get(f.t_mono, 0.0)
        st = model.step(tk, yaw, e.speed, e.userSteer) if tk > 0 else model.state
        dec = reader.replay_frame(f.traffic_buf, f.parked_buf, e.coordinateX, e.coordinateY, e.coordinateZ, e.speed,
                                  f.t_wall)
        elev.push(e.coordinateX, e.coordinateZ, e.coordinateY)
        if dec is None:
            continue
        everyone = dec[0] + dec[1]
        pitch = (e.rotationY + 0.5) % 1.0 - 0.5
        off = gate.step(everyone, build_surface(e.coordinateY, -pitch * 2 * math.pi, elev), e.coordinateX,
                        e.coordinateZ, yaw)
        rig.map = cm(e, [v for v in everyone if v.id not in off]) if cm is not None and cm.window is not None else None
        hist.append((t, e.coordinateX, e.coordinateZ))
        del hist[:-EGO_POSITION_HISTORY_LEN]
        geometry = e.geometry()
        r.vehicles, r.trailer_vehicles, r.off_surface_ids = dec[0], dec[1], off
        r.ego_x, r.ego_y, r.ego_z, r.ego_yaw_rad = e.coordinateX, e.coordinateY, e.coordinateZ, yaw
        r.ego_speed, r.ego_steer, r.ego_curvature = e.speed, e.userSteer, ego_curvature_from_history(hist) or 0.0
        r.ego_geometry, r.tmp_session, r.ego_t_kin, r.t_mono = geometry, tmp, t, f.t_mono + shift_mono
        rig.tel.blinkerLeft, rig.tel.blinkerRight = bool(e.blinkerLeft), bool(e.blinkerRight)
        rig.tel.trailer_count = getattr(e, "trailer_count", 0)
        rig.tel.estimated_total_mass_kg = getattr(e, "estimated_total_mass_kg", 0.0)
        rig.aeb.snapshot.ego_arc.curvature = st.kappa_path
        if rig.map is not None and geometry is not None:
            learned.step(t, rig.map, (t, e.coordinateX, e.coordinateZ, yaw, e.speed, e.userSteer, st.kappa_path,
                                      geometry.path_origin_m), everyone,
                         (rig.tel.blinkerLeft, rig.tel.blinkerRight, 0.0, 0.0, rig.tel.trailer_count or 0,
                          rig.tel.estimated_total_mass_kg or 0.0, tmp), CAL)
            rig.aeb_thread.ego_prediction = learned.ego_prediction
        else:
            rig.aeb_thread.ego_prediction = None
        rig.acc.loop()
        steady.step(t, rig.acc.data)
        while not rig.scene._worker._k and rig.scene._worker.alive and not rig.scene._worker.busy and k == 0:
            if rig.scene._worker._pipe.poll(10.0):
                break
        rig.scene.loop()
    rig.clock = max(t, r.t_mono)
    rig.scene._log.reset()
    drain_debug_csv()
    return steady.n


def main() -> None:
    from tools.scene_net.dataset import clip_rows
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--from", dest="start", default="")
    ap.add_argument("--to", dest="end", default="9")
    ap.add_argument("--no-map", action="store_true")
    ap.add_argument("--tracker", action="store_true")
    a = ap.parse_args()
    rows = [r for r in clip_rows() if a.start <= r["at"] < a.end]
    random.Random(5).shuffle(rows)
    rows = rows[a.skip:][:a.limit or None]
    t0, said, steady = time.time(), {}, {}
    with ProcessPoolExecutor(a.workers, initializer=_start, initargs=(a.out, a.tracker)) as ex:
        for f in [ex.submit(run, r, not a.no_map) for r in rows]:
            try:
                r = f.result()
            except Exception as exc:  # one odd clip must not end the replay
                r = f"{type(exc).__name__}: {exc}"[:90]
            if isinstance(r, dict):
                steady = {k: steady.get(k, 0) + v for k, v in r.items()}
                r = "ok"
            said[r] = said.get(r, 0) + 1
    print(said, round(time.time() - t0), "s")
    if steady:
        minutes = steady["s"] / 60.0
        print(f"{minutes:.1f} min, lead {100 * steady['lead_s'] / steady['s']:.1f} %, "
              f"picked by the network {100 * steady['scene_s'] / steady['s']:.1f} %, per minute: "
              f"{steady['changes'] / minutes:.2f} lead changes, {steady['dropouts'] / minutes:.2f} dropouts under 1.5 s")


if __name__ == "__main__":
    main()
