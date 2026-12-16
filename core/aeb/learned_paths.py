"""Learned paths for AEB: ego's road path and lane-changing targets' path shape (README, Learned paths).

The scene lookahead's most likely path for ego, smoothed over time, takes the road path's slot:
the same rules read it, so it only adds targets that sit in ego's lane along it. A few vehicles
moving across their lane alongside ego (a lane change) get the predicted path's shape in place of
their arc's; how far they get along it stays their arc's own speed and acceleration.
Map only: without a route nothing runs and every arc stays as it was.
"""

from __future__ import annotations

import logging
import math

import numpy as np

from core.acc.ego_path import blend_curvature
from core.radar.bent_path import bend_arc
from core.radar.ego_path import EGO_POSITION_HISTORY_LEN, ego_curvature_from_history
from core.radar.traffic import ArcPath
from core.road_layout.map_path import PathParams, build_map_path
from core.road_layout.scene_lookahead import (
    EgoPrediction, MotionTrack, PathSmoother, SceneModel, clusters, curvature_profile, drive_side, features,
    local_points, route_summary, scene,
)
from core.road_layout.scene_worker import SceneWorker

logger = logging.getLogger(__name__)

# The network runs at most this often; between runs the last paths ride along with the vehicles.
RUN_EVERY_S = 0.05
# A path older than this is not used.
_STALE_S = 0.3
_MIN_SPEED_MS = 3.0
# Vehicles tracked for their motion history, and dropped once unseen this long.
_TRACK_RANGE_M = 150.0
_UNSEEN_S = 1.0
_OFFSETS_KEEP_S = 3.0
_DRIVE_EVERY_S = 5.0
_EGO_LENGTH_M = 16.0
_PARAMS = PathParams()


class LearnedPaths:
    """Per-thread state: motion histories, the model, and one path smoother per subject."""

    def __init__(self, worker: SceneWorker | None = None) -> None:
        self._worker = worker
        self._model: SceneModel | None = None
        self._failed = False
        self._ego = MotionTrack()
        self._ego_pos: list[tuple[float, float, float]] = []
        self._ego_off: list[tuple[float, float]] = []
        self._blink_on: float | None = None
        self._veh: dict[int, MotionTrack] = {}
        self._veh_seen: dict[int, float] = {}
        self._veh_off: dict[int, list[tuple[float, float]]] = {}
        self._smooth: dict = {}
        self._drive = 0
        self._drive_t = -math.inf
        self._last_run = -math.inf
        # vid -> last time its lane-change gate passed.
        self._gate_t: dict[int, float] = {}
        self.target_ids: frozenset[int] = frozenset()
        # Ego's path for ACC (core/road_layout/learned_path.py); replaced whole, never changed in place.
        self.ego_prediction: EgoPrediction | None = None

    def _net(self) -> SceneModel | SceneWorker | None:
        if self._worker is not None:
            return self._worker
        if self._model is None and not self._failed:
            try:
                self._model = SceneModel()
            except Exception:
                self._failed = True
                logger.warning("learned path model unavailable; AEB keeps the map road path")
        return self._model

    def clear(self) -> None:
        self.__init__(self._worker)

    def step(self, now: float, snap, ego: tuple, vehicles, inputs: tuple, cal) -> None:
        """Record this frame and, when due, predict ego's path and the lane changers' shapes.

        ``ego``: (frame time, x, z, yaw, speed, steer, AEB curvature, path origin), placement coords.
        ``inputs``: (blinker left, blinker right, gas, brake, trailers, mass, TruckersMP session).
        """
        t, x, z, yaw, speed, steer, k_aeb, origin = ego
        route = getattr(snap, "route", None)
        self._ego.push(t, x, z, yaw, speed, steer)
        if not self._ego_pos or t > self._ego_pos[-1][0]:
            self._ego_pos.append((t, x, z))
            del self._ego_pos[:-EGO_POSITION_HISTORY_LEN]
        bl, br = bool(inputs[0]), bool(inputs[1])
        self._blink_on = (t if self._blink_on is None else self._blink_on) if (bl or br) else None
        if route is not None and (not self._ego_off or t > self._ego_off[-1][0]):
            self._ego_off.append((t, route.offset_m))
        self._ego_off = [p for p in self._ego_off if t - p[0] <= _OFFSETS_KEEP_S]
        routes = getattr(snap, "target_routes", None) or {}
        others = []
        for v in vehicles:
            vyaw = v._smooth_yaw if v._smooth_yaw is not None else math.radians(v.rotation.euler()[1])
            others.append((v.id, v.position.x, v.position.z, v.speed, vyaw))
            if not cal.learned_target_paths or math.hypot(v.position.x - x, v.position.z - z) > _TRACK_RANGE_M:
                continue
            if v.id not in self._veh:
                self._veh[v.id] = MotionTrack()
            self._veh[v.id].push(t, v.position.x, v.position.z, vyaw, v.speed)
            self._veh_seen[v.id] = now
            r = routes.get(v.id)
            if r is not None:
                offs = self._veh_off.setdefault(v.id, [])
                if not offs or t > offs[-1][0]:
                    offs.append((t, r.offset_m))
                self._veh_off[v.id] = [p for p in offs if t - p[0] <= _OFFSETS_KEEP_S]
        for vid in [k for k, seen in self._veh_seen.items() if now - seen > _UNSEEN_S]:
            for d in (self._veh, self._veh_seen, self._veh_off, self._smooth, self._gate_t):
                d.pop(vid, None)
        window = getattr(snap, "window", None)
        if window is not None and (now - self._drive_t >= _DRIVE_EVERY_S or self._drive == 0):
            side = drive_side(window, x, z, yaw)
            self._drive = side or self._drive
            self._drive_t = now
        if route is None or now - self._last_run < RUN_EVERY_S:
            return
        net = self._net()
        if net is None:
            return
        dt = now - self._last_run if math.isfinite(self._last_run) else 0.0
        self._last_run = now
        rows, refs, frames, keys = [], [], [], []
        if speed >= _MIN_SPEED_MS:
            fx, fz = -math.sin(yaw), -math.cos(yaw)
            frame = (x + origin * fx, z + origin * fz, fx, fz)
            k_hist = ego_curvature_from_history(self._ego_pos) or 0.0
            k_ref = blend_curvature(steer, k_hist, speed)
            mp = build_map_path(route, x, z, fx, fz, k_ref, speed, _PARAMS, origin_m=origin)
            sc = scene(frame, k_ref, mp, speed, yaw, [(ox, oz, ov, oy) for _, ox, oz, ov, oy in others])
            blink_age = min(t - self._blink_on, 5.0) if self._blink_on is not None else -1.0
            s = dict(sc, v=speed, acc=self._ego.rate(self._ego.v), yaw_rate=self._ego.rate(self._ego.uyaw),
                     kappa=k_ref, is_ego=True, is_tmp=False, is_truck=True, length=_EGO_LENGTH_M, steer=steer,
                     steer_rate=self._ego.rate(self._ego.steer), k_aeb=k_aeb, bl=bl, br=br, blink_age=blink_age,
                     gas=float(inputs[2]), brake=float(inputs[3]), trailers=float(inputs[4] or 0),
                     mass=float(inputs[5] or 0.0), tmp_session=bool(inputs[6]),
                     route=route_summary(route, self._ego_off, t), frame=frame,
                     hist=self._ego.history(self._ego_off), drive=self._drive)
            rows.append(features(s))
            refs.append(sc["shape"])
            frames.append(frame)
            keys.append("ego")
        picked = self._pick_targets(now, t, x, z, yaw, vehicles, routes, cal) if cal.learned_target_paths else []
        for v in picked:
            track = self._veh[v.id]
            vx, vz, vyaw, vs = v.position.x, v.position.z, track.yaw[-1], v.speed
            fx, fz = -math.sin(vyaw), -math.cos(vyaw)
            frame = (vx, vz, fx, fz)
            kap = track.rate(track.uyaw) / max(vs, 1.0)
            r = routes[v.id]
            mp = build_map_path(r, vx, vz, fx, fz, kap, vs, _PARAMS)
            near = [(ox, oz, ov, oy) for oid, ox, oz, ov, oy in others if oid != v.id]
            near.append((x, z, speed, yaw))
            sc = scene(frame, kap, mp, vs, vyaw, near)
            length = v.size.length + sum(tr.size.length for tr in v.trailers)
            s = dict(sc, v=vs, acc=track.rate(track.v), yaw_rate=track.rate(track.uyaw), kappa=kap, is_ego=False,
                     is_tmp=bool(v.is_tmp), is_truck=length > 7.0 or bool(v.trailers), length=length,
                     route=route_summary(r, self._veh_off.get(v.id, ()), t), frame=frame,
                     hist=track.history(self._veh_off.get(v.id)), drive=self._drive)
            rows.append(features(s))
            refs.append(sc["shape"])
            frames.append(frame)
            keys.append(v.id)
        self.target_ids = frozenset(k for k in keys if k != "ego")
        if not rows:
            return
        prediction = net(np.asarray(rows, np.float32))
        if prediction is None:
            self.target_ids = frozenset()
            return
        prof, prob = prediction
        for i, key in enumerate(keys):
            ref = np.array([(rx, ry) for rx, ry, _, _ in refs[i]], np.float32)
            cands = clusters(ref[None] + prof[i], prob[i])
            sm = self._smooth.get(key)
            if sm is None or now - sm.t > _STALE_S:
                sm = self._smooth[key] = PathSmoother()
            sm.step(frames[i], cands, dt if sm.tracks else 0.0, now)
            if key == "ego" and sm.world is not None:
                world = sm.world.copy()
                world.setflags(write=False)
                self.ego_prediction = EgoPrediction(t, world, sm.prob)

    def _pick_targets(self, now: float, t: float, x: float, z: float, yaw: float, vehicles, routes, cal) -> list:
        """Movers alongside ego and with it, moving across their own lane (README, Learned paths)."""
        fx, fz = -math.sin(yaw), -math.cos(yaw)
        cos_max = math.cos(math.radians(cal.learned_target_max_angle_deg))
        out = []
        for v in vehicles:
            if getattr(v, "is_trailer", False) or getattr(v, "is_parked", False) or v.speed < _MIN_SPEED_MS:
                continue
            track = self._veh.get(v.id)
            r = routes.get(v.id)
            if track is None or r is None or len(track.t) < 3:
                continue
            dx, dz = v.position.x - x, v.position.z - z
            ahead = dx * fx + dz * fz
            if not (-cal.learned_target_behind_m <= ahead <= cal.learned_target_ahead_m):
                continue
            if abs(dx * -fz + dz * fx) > cal.learned_target_side_m:
                continue
            vyaw = track.yaw[-1]
            if -math.sin(vyaw) * fx - math.cos(vyaw) * fz < cos_max:
                continue
            rate = route_summary(r, self._veh_off.get(v.id, ()), t)["off_rate"]
            # A mover heading for ego's side faster than this is a cut-in: its plain arc stands. Its
            # heading against the lane says so at once; the offset rate lags by its window.
            (ax, az), (bx, bz) = r.pts[0], r.pts[1]
            n = math.hypot(bx - ax, bz - az) or 1.0
            rx_, rz_ = -(bz - az) / n, (bx - ax) / n
            lat = v.speed * (-math.sin(vyaw) * rx_ - math.cos(vyaw) * rz_)
            ego_right = (x - ax) * rx_ + (z - az) * rz_
            if any(u * ego_right > 0.0 and abs(u) > cal.learned_target_toward_max_ms for u in (rate, lat)):
                self._gate_t.pop(v.id, None)
                continue
            if abs(rate) >= cal.learned_target_lat_ms:
                self._gate_t[v.id] = now
            if now - self._gate_t.get(v.id, -math.inf) <= cal.learned_target_hold_s:
                out.append((dx * dx + dz * dz, v))
        out.sort(key=lambda p: p[0])
        return [v for _, v in out[:cal.learned_target_max]]

    def _profile(self, key, arc: ArcPath, now: float):
        sm = self._smooth.get(key)
        if sm is None or sm.world is None or now - sm.t > _STALE_S or arc.speed < 1e-3:
            return None
        pts = local_points((arc.start_x, arc.start_z, arc.fwd_x, arc.fwd_z), sm.world)
        if pts is None:
            return None
        return curvature_profile(pts, arc.curvature, arc.arc_length)

    def ego_arc(self, arc: ArcPath, now: float) -> ArcPath | None:
        """Ego's arc bent along its predicted path, or None (the map road path stands)."""
        if arc.speed < _MIN_SPEED_MS:
            return None
        prof = self._profile("ego", arc, now)
        return None if prof is None else bend_arc(arc, prof[0], prof[1], keep_flat=True)

    def target_arcs(self, vid: int, arcs: list[ArcPath], now: float) -> list[ArcPath] | None:
        """A lane changer's arcs (tractor, trailers) along its predicted path's shape, or None."""
        if vid not in self.target_ids or not arcs:
            return None
        prof = self._profile(vid, arcs[0], now)
        if prof is None:
            return None
        return [bend_arc(a, prof[0], prof[1], keep_flat=True) for a in arcs]
