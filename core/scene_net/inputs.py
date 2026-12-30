"""Inputs of the shared scene network, built one frame at a time (README, Inputs).

Training (``tools/scene_net/dataset.py``) and the app step this same class, so the two cannot drift
apart. Ego frame: x forward, y right, origin at ego's path origin. Never mutates a ``Vehicle``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from core.acc.ego_path import blend_curvature
from core.radar.ego_path import EGO_POSITION_HISTORY_LEN, ego_curvature_from_history
from core.road_layout.map_path import PathParams, build_map_path
from core.road_layout.scene_lookahead import (
    ALT_D, D, KINDS, LAGS, N_ALT, ND, MotionTrack, alt_block, arc_point, reference, route_summary, to_frame,
)

# Vehicles per scene, and how far back along each trail it is sampled (metres).
NV = 20
TRAIL_D = (0.0, 3.0, 6.0, 10.0, 15.0, 20.0, 26.0, 32.0, 38.0)
EGO_TRAIL_D = (5.0, 10.0, 20.0, 30.0, 45.0, 60.0)
# Another vehicle's path is predicted at these distances along its own travel.
VD = (5.0, 10.0, 20.0, 30.0, 45.0, 60.0)
NVD = len(VD)
_OWN_TRAIL_D = (3.0, 6.0, 10.0, 20.0)

NE = 9 + 7 + 5 + 1 + 13 + 4 * ND + 1
N_ALT_W = 1 + len(ALT_D)
N_HIST_W = 7
N_EGO_TRAIL = 3 * len(EGO_TRAIL_D)
VF = 20
NVW = VF + 3 * len(TRAIL_D)
NOWN = 6 + 2 * NVD + 2 * len(_OWN_TRAIL_D)

RANGE_M = 170.0
BEHIND_M = 60.0
# Selection handicap (metres) for bodies that say little about the lanes ahead.
_PARKED_PENALTY_M = 60.0
_BEHIND_PENALTY_M = 30.0
_UNSEEN_S = 1.0
_OFFSETS_KEEP_S = 3.0
_MIN_ROUTE_SPEED_MS = 0.5
_PARAMS = PathParams()


@dataclass(frozen=True)
class EgoState:
    """Ego on one radar frame; position is the placement, ``origin_m`` the path origin ahead of it."""

    t: float
    x: float
    z: float
    yaw: float
    speed: float
    steer: float
    kappa_aeb: float
    origin_m: float
    blinker_left: bool = False
    blinker_right: bool = False
    gas: float = 0.0
    brake: float = 0.0
    trailers: int = 0
    mass_kg: float = 0.0
    tmp: bool = False


@dataclass
class SceneTokens:
    """One scene for the network, plus the frames its outputs are read back in."""

    ego: np.ndarray          # (NE,)
    alt: np.ndarray          # (N_ALT, N_ALT_W)
    hist: np.ndarray         # (len(LAGS), N_HIST_W)
    trail: np.ndarray        # (N_EGO_TRAIL,)
    veh: np.ndarray          # (NV, NVW)
    own: np.ndarray          # (NV, NOWN)
    ref: np.ndarray          # (ND, 2) reference path of ego
    own_ref: np.ndarray      # (NV, NVD, 2) reference path of each vehicle, in its own frame
    frame: tuple[float, float, float, float]
    ids: list[int] = field(default_factory=list)
    has_map: bool = False


def arc_coords(kappa: float, x: float, y: float) -> tuple[float, float]:
    """``(s, metres right)`` of a point against a constant-curvature arc; positive kappa turns left."""
    if abs(kappa) < 1e-6:
        return x, y
    r = 1.0 / kappa
    dy = y + r
    side = 1.0 if kappa > 0.0 else -1.0
    dist = math.hypot(x, dy)
    return math.atan2(x, side * dy) * abs(r), (dist - abs(r)) * side


def back_along(pts: np.ndarray, dists) -> tuple[np.ndarray, np.ndarray]:
    """Points at arc lengths back along a newest-first polyline, and which of them it reaches."""
    dists = np.asarray(dists)
    if len(pts) < 2:
        return np.zeros((len(dists), 2)), np.zeros(len(dists), bool)
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    out = np.stack([np.interp(dists, cum, pts[:, 0]), np.interp(dists, cum, pts[:, 1])], -1)
    return out, dists <= cum[-1] + 0.5


def vehicle_yaw(v) -> float:
    return v._smooth_yaw if v._smooth_yaw is not None else math.radians(v.rotation.euler()[1])


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clip(v: float, lim: float) -> float:
    return max(-lim, min(lim, v))


class SceneInputs:
    """Motion histories of ego and traffic, and the token builder that reads them."""

    def __init__(self) -> None:
        self._ego = MotionTrack()
        self._ego_pos: list[tuple[float, float, float]] = []
        self._ego_path: list[tuple[float, float]] = []
        self._ego_off: list[tuple[float, float]] = []
        self._blink_on: float | None = None
        self._veh: dict[int, MotionTrack] = {}

    def push(self, e: EgoState, vehicles, route) -> None:
        """Record one radar frame. Call on every frame, also those no prediction is made on."""
        if self._ego.t and e.t <= self._ego.t[-1]:
            return
        self._ego.push(e.t, e.x, e.z, e.yaw, e.speed, e.steer)
        self._ego_pos.append((e.t, e.x, e.z))
        del self._ego_pos[:-EGO_POSITION_HISTORY_LEN]
        p = (e.x - e.origin_m * math.sin(e.yaw), e.z - e.origin_m * math.cos(e.yaw))
        if not self._ego_path or math.hypot(p[0] - self._ego_path[-1][0], p[1] - self._ego_path[-1][1]) >= 1.0:
            self._ego_path.append(p)
            del self._ego_path[:-70]
        on = e.blinker_left or e.blinker_right
        self._blink_on = (e.t if self._blink_on is None else self._blink_on) if on else None
        if route is not None:
            self._ego_off.append((e.t, route.offset_m))
        self._ego_off = [q for q in self._ego_off if e.t - q[0] <= _OFFSETS_KEEP_S]
        for v in vehicles:
            if v.is_parked:
                continue
            track = self._veh.get(v.id)
            if track is None:
                track = self._veh[v.id] = MotionTrack()
            track.push(e.t, v.position.x, v.position.z, vehicle_yaw(v), v.speed)
        for vid in [k for k, tr in self._veh.items() if e.t - tr.t[-1] > _UNSEEN_S]:
            del self._veh[vid]

    def tokens(self, e: EgoState, vehicles, route, target_routes, drive: int, others: bool = True) -> SceneTokens:
        """The scene on the frame last pushed. ``route`` None builds the scene without a map.

        ``others`` False leaves out what only the other vehicles' own paths need, most of the work.
        """
        fx, fz = -math.sin(e.yaw), -math.cos(e.yaw)
        frame = (e.x + e.origin_m * fx, e.z + e.origin_m * fz, fx, fz)
        k_ref = blend_curvature(e.steer, ego_curvature_from_history(self._ego_pos) or 0.0, e.speed)
        mp = build_map_path(route, e.x, e.z, fx, fz, k_ref, e.speed, _PARAMS, origin_m=e.origin_m)
        if mp is None:
            route = None
        summary = route_summary(route, self._ego_off, e.t) if route is not None else None
        ego, ref = self._ego_token(e, k_ref, mp, summary, drive if route is not None else 0)
        alt = np.zeros((N_ALT, N_ALT_W), np.float32)
        if summary is not None:
            alt[:] = np.reshape(alt_block(summary["pts"], summary["alts"], frame), alt.shape)
        hist = np.zeros((len(LAGS), N_HIST_W), np.float32)
        for i, h in enumerate(self._ego.history(self._ego_off if route is not None else None)):
            if h is not None:
                x, y, dh, v, steer, off = h
                hist[i] = (1.0, x / 20.0, y / 5.0, dh * 3.0, v / 30.0, steer * 5.0,
                           0.0 if off is None else _clip(off, 6.0) / 2.0)
        trail = self._trail_block(frame, [(frame[0], frame[1])] + self._ego_path[::-1], EGO_TRAIL_D)
        out = SceneTokens(ego, alt, hist, trail, np.zeros((NV, NVW), np.float32), np.zeros((NV, NOWN), np.float32),
                          ref, np.zeros((NV, NVD, 2), np.float32), frame, has_map=route is not None)
        for i, (px, py, v) in enumerate(self._select(frame, vehicles)):
            out.ids.append(v.id)
            self._vehicle_token(out, i, px, py, v, e, k_ref, mp, (target_routes or {}).get(v.id) if route else None,
                                others)
        return out

    def _ego_token(self, e: EgoState, k_ref: float, mp, r, drive: int) -> tuple[np.ndarray, np.ndarray]:
        tr = self._ego
        age = min(e.t - self._blink_on, 5.0) if self._blink_on is not None else 0.0
        out = [e.speed / 30.0, tr.rate(tr.v) / 3.0, tr.rate(tr.uyaw) * 3.0, k_ref * 50.0, e.kappa_aeb * 50.0,
               e.steer * 5.0, tr.rate(tr.steer) * 5.0, float(e.speed < 0.5), float(e.tmp),
               float(e.blinker_left), float(e.blinker_right), float(self._blink_on is not None), age / 5.0,
               e.gas, e.brake, min(e.trailers, 3) / 3.0, min(e.mass_kg, 60000.0) / 40000.0]
        out += [0.0] * (21 - len(out))
        out.append(float(r is not None))
        if r is not None:
            li, lc = r["lane_index"], max(r["lane_count"], 1)
            out += [r["off"] / 2.0, r["off_rate"], r["head"] * 5.0, min(r["lane_count"], 6) / 6.0,
                    *[float(r["kind"] == k) for k in KINDS], r["branch"] / 300.0, r["merge"] / 300.0,
                    min(r["n_alt"], 4) / 4.0, r["reach"] / 200.0, float(r["switched"]),
                    min(li, 5) / 5.0, min(max(lc - 1 - li, 0), 5) / 5.0]
        else:
            out += [0.0] * 13
        ref = np.zeros((ND, 2), np.float32)
        for i, d in enumerate(D):
            rx, ry, rh = reference(mp, k_ref, d)
            ax, ay = arc_point(k_ref, d)
            dev = (ry - ay) * math.cos(rh) - (rx - ax) * math.sin(rh)
            ref[i] = rx, ry
            out += [rx / 100.0, ry / 20.0, mp.trust_at(d) if mp is not None else 0.0, _clip(dev, 20.0) / 5.0]
        out.append(float(drive))
        return np.asarray(out, np.float32), ref

    @staticmethod
    def _trail_block(frame, world, dists) -> np.ndarray:
        """``(present, x / 50, y / 10)`` per distance back along a newest-first world polyline."""
        ox, oz, fx, fz = frame
        w = np.asarray(world, np.float64).reshape(-1, 2) - (ox, oz)
        pts, has = back_along(np.stack([w[:, 0] * fx + w[:, 1] * fz, -w[:, 0] * fz + w[:, 1] * fx], -1), dists)
        return (np.stack([np.ones(len(pts)), pts[:, 0] / 50.0, pts[:, 1] / 10.0], -1) * has[:, None]).ravel()

    @staticmethod
    def _select(frame, vehicles) -> list:
        """The ``NV`` vehicles that say most: near, ahead, and driving rather than parked."""
        found = []
        for v in vehicles:
            px, py = to_frame(*frame, v.position.x, v.position.z)
            d = math.hypot(px, py)
            if v.id < 0 or d > RANGE_M or px < -BEHIND_M:
                continue
            d += _PARKED_PENALTY_M if v.is_parked else 0.0
            found.append((d + (_BEHIND_PENALTY_M if px < 0.0 else 0.0), v.id, px, py, v))
        found.sort(key=lambda c: c[:2])
        return [c[2:] for c in found[:NV]]

    def _vehicle_token(self, out: SceneTokens, i: int, px: float, py: float, v, e: EgoState, k_ref: float,
                       mp, route, others: bool) -> None:
        yaw = vehicle_yaw(v)
        dh = _wrap(yaw - e.yaw)
        cs, co = arc_coords(k_ref, px, py)
        hit = mp.coords(px, py) if mp is not None else None
        row = [1.0, px / 50.0, py / 10.0, math.sin(dh), math.cos(dh), (v.speed * math.cos(dh) - e.speed) / 20.0,
               -v.speed * math.sin(dh) / 10.0, v.speed / 20.0, _clip(v.acc_accel, 9.0) / 3.0,
               min(v.size.length, 25.0) / 15.0, v.size.width / 3.0, float(v.is_tmp), float(v.is_parked),
               float(v.is_trailer), _clip(cs, 200.0) / 100.0, _clip(co, 30.0) / 10.0]
        row += [1.0, hit[0] / 100.0, _clip(hit[1], 20.0) / 5.0, mp.trust_at(hit[0])] if hit is not None else [0.0] * 4
        world = [(p[1], p[2]) for p in reversed(v._trail_history or [])]
        out.veh[i, :VF] = row
        out.veh[i, VF:] = self._trail_block(out.frame, world, TRAIL_D)
        if others:
            self._own_block(out, i, v, yaw, world, route)

    def _own_block(self, out: SceneTokens, i: int, v, yaw: float, world, route) -> None:
        """A vehicle's own motion and lane in its own frame, read by the vehicle path head alone."""
        track = self._veh.get(v.id)
        rate = track.rate(track.uyaw) if track is not None and len(track.t) > 1 else 0.0
        acc = track.rate(track.v) if track is not None and len(track.t) > 1 else 0.0
        kappa = _clip(rate / max(v.speed, 1.0), 0.2)
        fx, fz = -math.sin(yaw), -math.cos(yaw)
        x, z = v.position.x, v.position.z
        mp = build_map_path(route, x, z, fx, fz, kappa, v.speed, _PARAMS) if v.speed >= _MIN_ROUTE_SPEED_MS else None
        length = v.size.length + sum(tr.size.length for tr in v.trailers)
        row = [kappa * 50.0, v.speed / 30.0, _clip(acc, 9.0) / 3.0, float(v.is_tmp), min(length, 25.0) / 20.0,
               float(mp is not None)]
        for j, d in enumerate(VD):
            rx, ry, rh = reference(mp, kappa, d)
            ax, ay = arc_point(kappa, d)
            out.own_ref[i, j] = rx, ry
            row += [_clip((ry - ay) * math.cos(rh) - (rx - ax) * math.sin(rh), 20.0) / 5.0,
                    mp.trust_at(d) if mp is not None else 0.0]
        back = self._trail_block((x, z, fx, fz), world, _OWN_TRAIL_D).reshape(-1, 3)
        row += np.stack([back[:, 0], back[:, 2] * 5.0], -1).ravel().tolist()
        out.own[i] = row


def mirror_signs() -> dict[str, np.ndarray]:
    """Sign per column that turns each block into its left-right mirror image."""
    s = {"ego": np.ones(NE), "alt": np.ones(N_ALT_W), "hist": np.ones(N_HIST_W), "trail": np.ones(N_EGO_TRAIL),
         "veh": np.ones(NVW), "own": np.ones(NOWN)}
    s["ego"][[2, 3, 4, 5, 6, 22, 23, 24, NE - 1]] = -1.0
    for i in range(ND):
        s["ego"][[35 + 4 * i + 1, 35 + 4 * i + 3]] = -1.0
    s["alt"][1:] = -1.0
    s["hist"][[2, 3, 5, 6]] = -1.0
    s["trail"][2::3] = -1.0
    s["veh"][[2, 3, 6, 15, 18]] = -1.0
    s["veh"][VF + 2::3] = -1.0
    s["own"][0] = -1.0
    s["own"][6:6 + 2 * NVD:2] = -1.0
    s["own"][6 + 2 * NVD + 1::2] = -1.0
    return {k: v.astype(np.float32) for k, v in s.items()}


# Ego columns that swap sides in the mirror image: blinkers, and lanes to the left and right.
MIRROR_SWAPS = ((9, 10), (33, 34))
