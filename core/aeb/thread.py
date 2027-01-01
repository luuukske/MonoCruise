"""AEB thread: arc collision, filter pipeline, continuous decel. Registry: aeb_thread. See core/aeb/README.md."""

from __future__ import annotations

import copy
import enum
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from functools import cache, partial

from core.thread_management.base_thread import BaseThread, ThreadData
from core.thread_management.registry import registry
from core.feature_needs import acc_on, pace
from core.settings import Settings

from core.radar.traffic import (
    Vehicle,
    ArcPath, build_arc, arc_arc_collision, _accel_to_arc_params,
    capsule_extents, pair_body_dist_sq,
)
from core.radar.elevation import MAX_EGO_GRADE
from core.radar.ego_geometry import EgoGeometry, calibration_geometry
from core.radar.ego_path_model import EgoPathModel, EgoPathState
from core.aeb.lane_join import LaneJoinTracker, lane_join_frame, lane_join_sight
from core.aeb.learned_paths import LearnedPaths
from core.road_layout.scene_worker import SceneWorker
from core.aeb.road_paths import RoadPaths
from core.radar.bent_path import BentPath, bend_arc, offset_curvature
from core.radar.tmp_state import ego_box
from core.acc.trailer_lock import resolve_tractor
from core.aeb.calibration import AEBCalibration, DEFAULT as _CAL_DEFAULT, ego_path_params
from core.aeb.confirm import OccupancyConfirm
from core.aeb.clearance import ClearanceResult, clearance_required, stop_buffer_m
from core.aeb.lane_frame import project_to_ego_arc, classify, Lane, road_ahead_in_lane, shares_bend
from core.aeb.capture import get_recorder, note_intervention
from core.aeb.clip_schema import AEBTickRecord, AEBWarmState, ConsumedContext, LiveAEB
from core.aeb.warning_player import WarningPlayer
from core.aeb.avoidability import lane_track_dead, measured_stationary
from core.aeb.overlap_ghosts import OverlapGhostHold
from core.aeb.trapped_crosser import trapped_crosser
from core.aeb.lane_track import (
    LaneTrackHold, clear_of_ego_track, keeps_own_lane, lane_change_clear, lane_drivable, lane_sight,
    on_ego_track,
)
from core.aeb.filters import (
    FilterContext, FilterResult,
    _build_vehicle_collision_data, _world_to_ego_forward, _cross_zone_padding,
    _apply_cross_zone, _earliest_hit, _is_approaching, _dampen_turning_curvature,
    _any_body_in_ego_lane, _vehicle_curvature_blend, VehicleCurvatureBlender,
    build_pipeline, lane_track_held, oncoming_closing_into, travel_sign,
)

logger = logging.getLogger(__name__)


def _live_map_snapshot():
    """Fresh map worker snapshot, or None (missing or stale worker reads as no map)."""
    from core.map_thread.thread import map_snapshot
    return map_snapshot()


# Constants

_INF: float = 1e9
# Half a map lane: a road-ahead target's centre must sit inside ego's lane edges.
_MAP_LANE_HALF_M: float = 2.25
# Unavoidable-geometry demand. Saturates every threshold without polluting logs
# and clip records with an infinity the schema cannot round-trip.
_REQUIRED_CEIL_MS2: float = 1000.0
_GRAVITY_MS2: float = 9.81

# Brake-capacity floor used when sending_thread has not yet published an
# estimate. Slope-corrected per tick before use; never read as a flat ceiling.
_FULL_BRAKE_DECEL_FALLBACK: float = 7.8
# Physical-pedal deadzone only. OPD and mapper_command_brake silence warn at
# any value above zero: they are already a commanded brake.
_USER_BRAKE_LATCH_THRESHOLD: float = 0.03


def _user_braking_from_sources(
    brakeval: float = 0.0,
    opdbrakeval: float = 0.0,
    program_brake: float = 0.0,
) -> bool:
    """True when a non-AEB brake source should silence the warn cue."""
    if brakeval > _USER_BRAKE_LATCH_THRESHOLD:
        return True
    return opdbrakeval > 0.0 or program_brake > 0.0


def _addressing_brake_from_sources(
    brakeval: float = 0.0,
    program_brake: float = 0.0,
) -> bool:
    """Shadow sampler: physical or mapper above the deadzone."""
    return (
        brakeval > _USER_BRAKE_LATCH_THRESHOLD
        or program_brake > _USER_BRAKE_LATCH_THRESHOLD
    )


_STOP_BUFFER_FIXED: float = 1.6
_ARC_START_PCTG: float = 0.2
_RISK_CONFIRM_DURATION: float = 0.05
_RISK_CONFIRM_DURATION_ONCOMING: float = _RISK_CONFIRM_DURATION * 2.0

_REAR_DOT_THRESHOLD: float = -0.5
_OVERTAKE_SPEED_MARGIN: float = 2.0

_CROSS_SAFE_ZONE_BASE: float = 2.0
_CROSS_SAFE_ZONE_SPEED: float = 0.3

_EVASION_G_THRESHOLD: float = 0.08 * 9.81
_LATERAL_LANE_SEPARATION: float = 3.9
# fwd_dot for lateral-gap activation; looser than head_on (-0.7). See README head-on lateral-gap.
_NEAR_HEAD_ON_DOT: float = -0.5
_TURNING_DIVERGE_CURVATURE: float = 0.007
_EVASION_G_THRESHOLD_ONCOMING: float = 0.13 * 9.81
_EVASION_FILTER_MAX_DELTA_KAPPA: float = 0.008
# Oncoming own-lane lateral offset scales evasion delta_kappa (cross product lat).
_OPPOSITE_LANE_OFFSET: float = 2.0
_OPPOSITE_LANE_KAPPA_SCALE: float = 2.0
# Same-curve shared road compresses cross-product lat; lower own-lane threshold then.
_SAME_CURVE_OWN_LANE_LAT: float = 1.0
_CO_DIR_DIVERGE_LOOKAHEAD_S: float = 0.25
# Co-dir same-turn extended lookahead fraction (README CoDirectionalDivergeFilter).
_CO_SAME_TURN_LOOKAHEAD_SCALE: float = 0.5
# Sweep-pass suppression: stationary cross-traffic ego turns through.
_SWEEP_PASS_MAX_TARGET_SPEED: float = 1.0    # m/s

# Legacy module-level mirrors of cal fields (loop uses AEBCalibration); kept for local refs.
_NEAR_HEAD_ON_CROSS_SCALE: float = 0.3
_NEAR_HEAD_ON_LATERAL_MIN: float = 3.0
_SHARED_TURN_MAX_KAPPA: float = 0.05
_TURN_COMPLETE_CURVATURE_SCALE: float = 3.0

_TRAILER_SWAP_SPEED_THRESHOLD_MS: float = 0.5

# Debug shadow_near TN sampler; not in AEBCalibration (recorder rate-limits).
_SHADOW_MIN_SPEED_MS: float = 2.0
_SHADOW_MAX_RANGE_M: float = 80.0
_SHADOW_TN_FILTER_REASONS: frozenset[str] = frozenset({
    "OppositeLaneFilter",
    "OppositeLaneFilterMirrored",
    "EgoEvasionFilter",
    "CornerEntryStationaryFilter",
    "CornerEntryStationaryFilterMirrored",
    "CoDirectionalDivergeFilter",
    "TurningCrossTrafficFilter",
    "TmpCrossTrafficFilter",
    "SweepPassFilter",
})

# Debug auto_crash capture (main_pedal speed-drop mirror); not in cal.
_CRASH_MIN_SPEED_KMH: float = 40.0
_CRASH_SPEED_DROP_KMH: float = 5.0

# Sustained-brake popup: fires once per continuous AEB_brake span, after it
# has held this long, so a single-frame flicker never pops up a notice, and
# only once ego_speed shows the brake actually stopped the truck.
_BRAKE_POPUP_MIN_DURATION_S: float = 0.5
_BRAKE_POPUP_STOPPED_SPEED_MS: float = 5

# The published HMI cue outlives a sounding cue by this much, so the 100 ms UI
# poll cannot miss a pulse the sound already started on (README section 7).
_HMI_CUE_OFF_DELAY_S: float = 0.2
# An AEB event that has stopped the truck goes quiet; the intervention popup
# covers the standstill hold. Standstill telemetry jitters by about 0.15 m/s.
_HMI_STOPPED_SPEED_MS: float = 0.5


def _swap_trailer_kinematics(vehicles: list[Vehicle], cache: dict[int, int]) -> list[Vehicle]:
    """Shallow-copy TMP trailer kinematics from its locked tractor; see README TMP trailer swap."""
    # Every TMP trailer keeps its lock warm, so a slowing trailer swaps from a lock held through the bend.
    tractors: dict[int, Vehicle | None] = {
        v.id: resolve_tractor(v, vehicles, cache) for v in vehicles if v.is_tmp and v.is_trailer
    }
    for vid in [k for k in cache if k not in tractors]:
        del cache[vid]
    out: list[Vehicle] = []
    for v in vehicles:
        if v.id in tractors and abs(v.speed) < _TRAILER_SWAP_SPEED_THRESHOLD_MS:
            tractor = tractors[v.id]
            if tractor is not None:
                eff = copy.copy(v)
                eff.speed = tractor.speed
                eff.acceleration = tractor.acceleration
                eff._debug_kinematics_swapped = True
                out.append(eff)
                continue
        out.append(v)
    return out


def _ghost_vehicle_dict(v: Vehicle) -> dict:
    """Debug-window record for a ghost (zone or deep overlap): drawn, never evaluated."""
    yaw = v._smooth_yaw if v._smooth_yaw is not None else math.radians(v.rotation.euler()[1])
    trailers = [
        {
            "x": tr.position.x, "z": tr.position.z,
            "yaw": math.radians(tr.rotation.euler()[1]),
            "half_w": tr.size.width / 2.0, "length": tr.size.length,
            "is_tmp": tr.is_tmp, "speed_kmh": abs(v.speed) * 3.6,
        }
        for tr in v.trailers
    ]
    return {
        "vid": v.id,
        "x": v.position.x, "z": v.position.z,
        "yaw": yaw,
        "half_w": v.size.width / 2.0,
        "length": v.size.length,
        "is_tmp": v.is_tmp,
        "is_trailer": getattr(v, "is_trailer", False),
        "kinematics_swapped": getattr(v, "_debug_kinematics_swapped", False),
        "speed_kmh": abs(v.speed) * 3.6,
        "trailers": trailers,
        "ghost": True,
    }


class AEBState(enum.IntEnum):
    STANDBY = 0
    WARN = 1
    BRAKE = 2


@dataclass
class AEBSnapshot:
    ego_x: float = 0.0
    ego_z: float = 0.0
    ego_yaw: float = 0.0
    ego_speed: float = 0.0
    ego_half_w: float = 1.265
    ego_half_l: float = 3.333
    # Body ends from the placement origin; asymmetric once the SDK wheels are read.
    ego_front_m: float = 3.333
    ego_rear_m: float = 3.333
    ego_arc: ArcPath | None = None
    ego_braked_arc: ArcPath | None = None
    # Ego's path leaned along its lane, evaluated for targets only the road puts in its lane.
    ego_road_arc: ArcPath | None = None
    ego_has_trailer: bool = False

    vehicles: list = field(default_factory=list)
    vehicle_arcs: dict = field(default_factory=dict)
    colliding_ids: set = field(default_factory=set)
    suppressed_ids: set = field(default_factory=set)
    braking_worsens_ids: set = field(default_factory=set)
    evasion_filtered_ids: set = field(default_factory=set)
    oncoming_evasion_filtered_ids: set = field(default_factory=set)
    # Targets whose measured LOS drift vetoed engagement entry this tick
    # (debug/eval visibility; they still warn and still show as colliding).
    los_vetoed_ids: set = field(default_factory=set)
    # Targets under the closing-speed comfort floor (README closing-speed floor).
    closing_floor_ids: set = field(default_factory=set)
    # Superset: LOS veto plus the extrapolation vetoes (README engagement vetoes).
    engage_vetoed_ids: set = field(default_factory=set)
    # Engage entry with the demand bar taken out, and the ids it may engage on.
    # Never gates a brake: corpus scoring reads it (README corpus scoring).
    geom_engage: bool = False
    engage_eligible_ids: set = field(default_factory=set)
    # Zone and overlap ghosts: drawn by the debug window, never evaluated (README §4).
    ghost_ids: set = field(default_factory=set)

    # Clearance model: what the binding target demands, the speed ego could pass
    # its conflict at, and the ids whose occupancy ends inside the window.
    clearance_required_ms2: float = 0.0
    clearance_v_pass_ms: float = 0.0
    clearance_t_bind_s: float = 0.0
    clearance_clears_ids: set = field(default_factory=set)

    aeb_state: AEBState = AEBState.STANDBY
    time_to_collision: float = _INF
    time_to_brake: float = _INF
    hit_x: float = 0.0
    hit_z: float = 0.0

    evasion_left_arc: ArcPath | None = None
    evasion_right_arc: ArcPath | None = None

    # Ego path model readout (debug window only, never recorded in a clip).
    ego_kappa_steer: float = 0.0
    ego_kappa_meas: float | None = None
    ego_steer_gain: float = 0.0
    ego_path_saturated: bool = False

    suppression_reasons: dict = field(default_factory=dict)
    tmp_traffic_session: bool = False


def _vehicle_in_ego_trajectory(
    snap: AEBSnapshot, x: float, z: float, v_hw: float,
) -> bool:
    """True when (x, z) lies ahead inside ego's predicted corridor."""
    arc = snap.ego_arc
    if arc is None:
        return False
    s, d_abs = project_to_ego_arc(arc, x, z)
    if s < 0.0 or s > arc.arc_length:
        return False
    corridor = arc.half_width + v_hw + _CAL_DEFAULT.corridor_margin
    return d_abs <= corridor


def _should_sample_shadow_tn(snap: AEBSnapshot) -> bool:
    """True when a nearby vehicle was rejected by a spatial AEB filter stage."""
    filtered_ids = (
        snap.suppressed_ids
        | snap.evasion_filtered_ids
        | snap.oncoming_evasion_filtered_ids
    )
    if not filtered_ids:
        return False

    veh_by_id = {v["vid"]: v for v in snap.vehicles if "vid" in v}
    max_r_sq = _SHADOW_MAX_RANGE_M * _SHADOW_MAX_RANGE_M

    for vid in filtered_ids:
        reasons = snap.suppression_reasons.get(vid, [])
        if not any(r.reason in _SHADOW_TN_FILTER_REASONS for r in reasons):
            continue
        veh = veh_by_id.get(vid)
        if veh is None:
            continue
        x = float(veh["x"])
        z = float(veh["z"])
        v_hw = float(veh.get("half_w", 0.0))
        dx = x - snap.ego_x
        dz = z - snap.ego_z
        if dx * dx + dz * dz > max_r_sq:
            continue
        if _vehicle_in_ego_trajectory(snap, x, z, v_hw):
            return True
    return False


@dataclass
class AEBData(ThreadData):
    AEB_warn: bool = False
    AEB_brake: bool = False
    # The sound's cue (warn or brake, quiet once stopped). Every AEB visual reads this.
    AEB_cue: bool = False
    time_to_brake: float = _INF
    em_stop_requested: bool = False
    AEB_target_decel_ms2: float = 0.0
    AEB_ff_decel_ms2: float = 0.0
    AEB_required_decel_ms2: float = 0.0
    AEB_effective_max_decel_ms2: float = 0.0
    AEB_realized_decel_ms2: float = 0.0
    snapshot: AEBSnapshot = field(default_factory=AEBSnapshot)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)


def _plain_flags(ctx: FilterContext, pipeline, cal: AEBCalibration, ego_arc: ArcPath) -> bool:
    """Would today's arcs flag this target: no stage suppresses it and its corridor is hit."""
    for stage in pipeline:
        if stage.apply(ctx).suppressed:
            return False
    for group in (ctx.precomputed_cross_arcs or [[a] for a in ctx.all_target_arcs]):
        if _earliest_hit(ego_arc, group, cal.corridor_margin, cal.collision_samples,
                         ctx.lateral_gap) is not None:
            return True
    return False


def _earliest_hit(
    ego_arc: ArcPath,
    check_arcs: list[ArcPath],
    margin: float,
    n_samples: int,
    min_lateral_gap: float = 0.0,
) -> tuple[float, float, float] | None:
    best: tuple[float, float, float] | None = None
    for ca in check_arcs:
        h = arc_arc_collision(ego_arc, ca, margin, n_samples, min_lateral_gap)
        if h is not None and (best is None or h[0] < best[0]):
            best = h
    return best


def _world_to_ego_forward(dx: float, dz: float, ego_yaw_rad: float) -> float:
    """Ego-space forward component: rz > 0 = in front of ego."""
    return dx * math.sin(ego_yaw_rad) + dz * math.cos(ego_yaw_rad)


def _response_dist(
    v: float, cal, response_s: float | None = None,
    dist_m: float | None = None,
) -> float:
    """Build-up reserve. `dist_m` is the value latched at engagement (README §7)."""
    if dist_m is not None:
        return max(0.0, dist_m)
    if response_s is None:
        response_s = cal.stop_buffer_response_s
    return abs(v) * response_s


def _response_s_for_load(cal, has_trailer: bool) -> float:
    """Brake build-up pad for the current load class (trailer air brakes are slower)."""
    return (
        cal.stop_buffer_response_trailer_s if has_trailer
        else cal.stop_buffer_response_s
    )


def _codir_required_cap(
    target_arc: ArcPath,
    fwd_dot: float,
    unbraked_ttc: float,
    ego_travel: float,
    v_closing: float,
    ego_speed: float,
    cal,
    response_s: float | None = None,
    response_dist_m: float | None = None,
    buffer_m: float | None = None,
) -> float:
    """Co-directional required decel cap (moving vs stopped lead); min with relative frame."""
    if fwd_dot < cal.co_directional_dot:
        return _INF
    abs_ego = abs(ego_speed)
    gap_est = max(ego_travel - target_arc._dist_at_time(unbraked_ttc), 0.0)
    a_t = target_arc.decel if target_arc.decel > 1e-3 else 0.0
    reserve = _response_dist(v_closing, cal, response_s, response_dist_m)
    buffer = stop_buffer_m(v_closing, cal) if buffer_m is None else buffer_m
    d_move = max(gap_est - buffer - reserve, 1e-3)
    r_move = a_t + (v_closing * v_closing) / (2.0 * d_move)
    r_stop = 0.0
    if a_t > 0.0 and target_arc.speed > 1e-3:
        s_stop = (target_arc.speed * target_arc.speed) / (2.0 * a_t)
        d_stop = max(
            gap_est + s_stop - buffer
            - _response_dist(abs_ego, cal, response_s, response_dist_m),
            1e-3,
        )
        r_stop = (abs_ego * abs_ego) / (2.0 * d_stop)
    return max(r_move, r_stop)


def _required_decel_two_frame(
    closing_distance: float,
    v_closing: float,
    ego_travel: float,
    ego_speed: float,
    cal,
    codir_cap: float = _INF,
    response_s: float | None = None,
    response_dist_m: float | None = None,
    buffer_m: float | None = None,
) -> float:
    """Required decel: relative frame or ego fallback; optional co-dir cap (README continuous-decel)."""
    buffer = stop_buffer_m(v_closing, cal) if buffer_m is None else buffer_m
    d_rel = (
        closing_distance - buffer
        - _response_dist(v_closing, cal, response_s, response_dist_m)
    )
    abs_ego = abs(ego_speed)
    if d_rel > 1e-3:
        required = (v_closing * v_closing) / (2.0 * d_rel)
    else:
        d_ego = max(
            ego_travel - buffer
            - _response_dist(abs_ego, cal, response_s, response_dist_m),
            1e-3,
        )
        required = (abs_ego * abs_ego) / (2.0 * d_ego)
    return min(required, codir_cap)


def _is_approaching(a: ArcPath, b: ArcPath, t: float, dt: float = 0.1) -> bool:
    ax0, az0 = a.position_at_time(t)
    bx0, bz0 = b.position_at_time(t)
    ax1, az1 = a.position_at_time(t + dt)
    bx1, bz1 = b.position_at_time(t + dt)
    d0_sq = (ax0 - bx0) ** 2 + (az0 - bz0) ** 2
    d1_sq = (ax1 - bx1) ** 2 + (az1 - bz1) ** 2
    return d1_sq < d0_sq


def _los_predicted_miss(
    track, now_mono: float, cal: AEBCalibration,
) -> float | None:
    """CBDR miss distance from LOS track; None fails open (README LOS veto)."""
    cutoff = now_mono - cal.los_veto_window_s
    ts: list[float] = []
    rng: list[float] = []
    brg: list[float] = []
    for t_s, vx, vz, ex, ez in track:
        if t_s < cutoff:
            continue
        dx = vx - ex
        dz = vz - ez
        ts.append(t_s)
        rng.append(math.hypot(dx, dz))
        b = math.atan2(dz, dx)
        if brg:
            prev = brg[-1]
            while b - prev > math.pi:
                b -= 2.0 * math.pi
            while b - prev < -math.pi:
                b += 2.0 * math.pi
        brg.append(b)
    if len(ts) < cal.los_veto_min_samples:
        return None
    t_mean = sum(ts) / len(ts)
    denom = sum((t_s - t_mean) ** 2 for t_s in ts)
    if denom < 1e-9:
        return None
    r_mean = sum(rng) / len(rng)
    b_mean = sum(brg) / len(brg)
    r_dot = sum((t_s - t_mean) * (r - r_mean) for t_s, r in zip(ts, rng)) / denom
    omega = sum((t_s - t_mean) * (b - b_mean) for t_s, b in zip(ts, brg)) / denom
    r_now = rng[-1]
    v_rel = math.hypot(r_dot, r_now * omega)
    if v_rel < 0.5:
        return None
    return abs(omega) * r_now * r_now / v_rel


def _turn_offset(kappa: float, s: float, fx: float, fz: float) -> tuple[float, float]:
    """Where a constant-curvature path sits after ``s`` metres, against its tangent line."""
    ks = kappa * s
    if abs(ks) < 1e-4:
        along, side = 0.0, 0.5 * kappa * s * s
    else:
        along, side = math.sin(ks) / kappa - s, (1.0 - math.cos(ks)) / kappa
    # Positive curvature turns toward (fz, -fx), as ArcPath places its centre.
    return along * fx + side * fz, along * fz - side * fx


def _los_bend_shift(
    track, now_mono: float, cal: AEBCalibration, ego: tuple, target: tuple,
) -> float | None:
    """How far both vehicles' turns move the LOS track's closest approach (README, bend miss).

    ``ego`` and ``target`` are (speed, curvature, travel fwd x, fwd z). None fails open.
    """
    cutoff = now_mono - cal.los_veto_window_s
    pts = [(t_s, vx - ex, vz - ez) for t_s, vx, vz, ex, ez in track if t_s >= cutoff]
    if len(pts) < cal.los_veto_min_samples:
        return None
    n = len(pts)
    t_mean = sum(p[0] for p in pts) / n
    denom = sum((p[0] - t_mean) ** 2 for p in pts)
    if denom < 1e-9:
        return None
    x_mean = sum(p[1] for p in pts) / n
    z_mean = sum(p[2] for p in pts) / n
    vx = sum((p[0] - t_mean) * (p[1] - x_mean) for p in pts) / denom
    vz = sum((p[0] - t_mean) * (p[2] - z_mean) for p in pts) / denom
    e_v, e_k, e_fx, e_fz = ego
    t_v, t_k, t_fx, t_fz = target
    # The fit reads the velocity at the window's middle; turning moves it on to now.
    lag = pts[-1][0] - t_mean
    bx = vx + lag * (t_v * t_v * t_k * t_fz - e_v * e_v * e_k * e_fz)
    bz = vz + lag * (-t_v * t_v * t_k * t_fx + e_v * e_v * e_k * e_fx)
    v_rel = math.hypot(vx, vz)
    if v_rel < 0.5 or math.hypot(bx, bz) < 0.5:
        return None
    rx, rz = pts[-1][1], pts[-1][2]
    straight = bent = math.hypot(rx, rz)
    horizon = min(cal.los_bend_horizon_s, 1.5 * straight / v_rel)
    steps = max(int(horizon / 0.05), 1)
    for i in range(1, steps + 1):
        tau = horizon * i / steps
        straight = min(straight, math.hypot(rx + vx * tau, rz + vz * tau))
        tdx, tdz = _turn_offset(t_k, t_v * tau, t_fx, t_fz)
        edx, edz = _turn_offset(e_k, e_v * tau, e_fx, e_fz)
        bent = min(bent, math.hypot(rx + bx * tau + tdx - edx, rz + bz * tau + tdz - edz))
    return bent - straight


def _steady_kappa(hist: dict, key: int, now: float, kappa: float, cal: AEBCalibration) -> bool:
    """Record ``kappa`` and say whether it held within ``los_bend_steady_kappa`` over the LOS window."""
    h = hist.get(key)
    if h is None:
        h = hist[key] = deque()
    h.append((now, kappa))
    while h and h[0][0] < now - cal.los_veto_window_s:
        h.popleft()
    ks = [k for _, k in h]
    return (now - h[0][0] >= 0.5 * cal.los_veto_window_s
            and max(ks) - min(ks) <= cal.los_bend_steady_kappa)


def _los_ground_speed(track) -> float | None:
    """Target ground speed from first and last raw position in the LOS window."""
    if len(track) < 2:
        return None
    t0, x0, z0, _, _ = track[0]
    t1, x1, z1, _, _ = track[-1]
    if t1 - t0 < 0.2:
        return None
    return math.hypot(x1 - x0, z1 - z0) / (t1 - t0)


def _los_veto_bar(
    fwd_dot: float,
    abs_v_speed: float,
    v_curvature: float,
    cal: AEBCalibration,
) -> tuple[float, float]:
    """(min_range_m, miss_threshold_m) for the CBDR veto; see README LOS veto."""
    if fwd_dot > cal.head_on_dot:
        return cal.los_veto_min_range_m, cal.los_veto_miss_dist_m
    manoeuvring = (
        abs_v_speed >= cal.los_veto_headon_min_speed_ms
        and abs(v_curvature) >= cal.los_veto_headon_max_kappa
    )
    if manoeuvring:
        return cal.los_veto_min_range_m, cal.los_veto_miss_dist_m
    return cal.los_veto_headon_min_range_m, cal.los_veto_headon_miss_dist_m


def _extrapolation_veto(
    ctx,
    unbraked_ttc: float,
    v_target_along_ego: float,
    in_lane_body: bool,
    cal: AEBCalibration,
    d_miss: float | None = None,
) -> bool:
    """Engagement-entry veto for extrapolation-fragile hits (README engagement vetoes)."""
    if not cal.extrap_veto_enabled:
        return False
    if ctx.lane == Lane.EGO or in_lane_body:
        return False
    if ctx.co_directional:
        # Matched-speed neighbour: any contact is lateral, and brakes do not steer.
        # A faster target is an overtaker, a separate class owned by braking_worsens.
        axial = ctx.ego_speed - v_target_along_ego
        if not 0.0 <= axial < cal.codir_adjacent_veto_axial_ms:
            return False
        # Measurably converging tracks are a real side contact, not lane-keeping.
        return d_miss is not None and d_miss >= cal.codir_adjacent_veto_miss_m
    # Crossing/oncoming reached only by holding the current steer: real turns are
    # transient, so a far hit off a bent ego arc is extrapolation, not evidence.
    # Turn-into-path closing (shrinking miss + collapsed |lat|) is the exception.
    if oncoming_closing_into(ctx, cal):
        return False
    return (abs(ctx.ego_curvature) >= cal.turn_veto_min_kappa
            and unbraked_ttc >= cal.turn_veto_min_ttc_s)


def _dampen_turning_curvature(
    v_curvature: float,
    fwd_dot: float,
    ego_fwd_x: float, ego_fwd_z: float,
    veh_fwd_x: float, veh_fwd_z: float,
    abs_v_speed: float,
    arc_length: float,
    cal: AEBCalibration = _CAL_DEFAULT,
) -> float:
    """Fix D: dampen arc_curvature when constant-curvature would over-rotate past alignment."""
    if (abs(v_curvature) <= cal.turning_diverge_kappa
            or abs_v_speed <= 0.5
            or fwd_dot <= cal.near_head_on_dot
            or fwd_dot >= cal.co_directional_dot):
        return v_curvature
    theta_max = abs(v_curvature) * arc_length
    theta_to_anti = math.acos(max(-1.0, min(1.0, -fwd_dot)))
    if theta_max <= theta_to_anti:
        return v_curvature
    # Fix D direction guard: dampen only when rotating toward anti-parallel.
    cross = veh_fwd_x * (-ego_fwd_z) - veh_fwd_z * (-ego_fwd_x)
    if cross * v_curvature >= 0.0:
        return v_curvature  # rotating away: genuine cross-arc threat
    return v_curvature / cal.turn_complete_curvature_scale


def _evasion_kappas(
    ego_curvature: float, ego_speed: float, cal,
    cap: float | None = None, cap_weight: float = 0.0,
) -> tuple[float, float]:
    """Curvature of the two escape arcs: steer out of the turn, or tighten it.

    ``cap`` is the grip ceiling, set only while saturation is confirmed, and it
    spends on one side: the arc that turns tighter than the line ego already
    holds gets whatever grip is left over, so a truck at the ceiling has no
    tighter escape route. Unwinding asks for less curvature than the path, so
    that arc is never limited, and in the linear regime neither is.

    The allowance fades with the model's sat_weight rather than switching, the
    way the path itself takes the cap: clamped outright on the arming frame the
    corridor edge stepped 1.8 times as far as the path under it.
    """
    delta_kappa = min(cal.evasion_g / (ego_speed * ego_speed), cal.evasion_max_dkappa)
    tighten = delta_kappa
    if cap is not None and cap_weight > 0.0:
        headroom = max(0.0, cap - abs(ego_curvature))
        tighten = ((1.0 - cap_weight) * delta_kappa
                   + cap_weight * min(delta_kappa, headroom))
    turning_left = ego_curvature >= 0.0
    left_kappa = ego_curvature + (tighten if turning_left else delta_kappa)
    if ego_curvature < 0 and left_kappa < 0:
        left_kappa = left_kappa / 1.3
    right_kappa = ego_curvature - (delta_kappa if turning_left else tighten)
    if ego_curvature > 0 and right_kappa > 0:
        right_kappa = right_kappa / 1.3
    return left_kappa, right_kappa


def _ls_slope(samples, idx: int) -> float:
    """LS slope of samples[i][idx] vs time; robust to TMP jitter."""
    n = len(samples)
    if n < 2:
        return 0.0
    t_mean = sum(s[0] for s in samples) / n
    v_mean = sum(s[idx] for s in samples) / n
    num = 0.0
    den = 0.0
    for s in samples:
        dt = s[0] - t_mean
        num += dt * (s[idx] - v_mean)
        den += dt * dt
    return num / den if den > 1e-9 else 0.0


def _follow_threat_arc_decel(
    vehicle_id: int,
    follow_tracks: dict[int, deque],
    follow_threat_ids: set[int],
    cal: AEBCalibration,
) -> float | None:
    """Estimated lead braking decel for follow-threat collision arcs."""
    if vehicle_id not in follow_threat_ids:
        return None
    trk = follow_tracks.get(vehicle_id)
    if not trk or len(trk) < 2:
        return None
    own_decel = -_ls_slope(trk, 2)
    if own_decel < cal.follow_threat_min_decel_ms2:
        return None
    return own_decel


def _build_vehicle_collision_data(
    v: Vehicle,
    dynamic_horizon: float,
    ego_yaw_rad: float,
    ego_fwd_x: float,
    ego_fwd_z: float,
    cal: AEBCalibration = _CAL_DEFAULT,
    blender: VehicleCurvatureBlender | None = None,
    now: float | None = None,
    follow_decel_ms2: float | None = None,
) -> tuple[list[ArcPath], float, list[list[ArcPath]],
           float, float, float, float, float]:
    """Collision arcs + geometry tuple for one vehicle (filters harness + thread)."""
    v_hw = v.size.width / 2.0
    v_hw_coll = max(v_hw - 0.1, 0.3)
    abs_v_speed = abs(v.speed)
    v_curvature = _vehicle_curvature_blend(v, abs_v_speed, cal, blender, now)
    v_yaw_rad = v._smooth_yaw if v._smooth_yaw is not None else math.radians(v.rotation.euler()[1])
    veh_fwd_x = -math.sin(v_yaw_rad)
    veh_fwd_z = -math.cos(v_yaw_rad)
    sign = travel_sign(v.speed, cal)
    fwd_dot = sign * (ego_fwd_x * veh_fwd_x + ego_fwd_z * veh_fwd_z)
    # Only a forward oncoming driver is assumed to brake; a reversing one looks away.
    head_on = sign > 0.0 and fwd_dot < cal.near_head_on_dot
    target_override_decel = cal.full_brake_decel if head_on else 0.0
    arc_decel = target_override_decel
    if follow_decel_ms2 is not None and follow_decel_ms2 > 0.0:
        arc_decel = max(arc_decel, follow_decel_ms2)
    # Fix D on arc_curvature only; v_curvature unchanged for filters.
    arc_curvature = _dampen_turning_curvature(
        v_curvature, fwd_dot,
        ego_fwd_x, ego_fwd_z, sign * veh_fwd_x, sign * veh_fwd_z,
        abs_v_speed, abs_v_speed * dynamic_horizon,
        cal,
    )
    # For trailer arcs built with build_arc() directly. get_arc() calls
    # _accel_to_arc_params internally so veh_arc_coll only needs arc_decel.
    target_decel, target_accel = _accel_to_arc_params(v.accel_for_arc(), arc_decel)
    veh_arc_coll = v.get_arc(
        dynamic_horizon,
        half_width=v_hw_coll,
        decel=arc_decel,
        arc_start_pctg=cal.arc_start_pctg,
        curvature_override=arc_curvature,
        body_capsule=True,
    )
    tr_hw_colls: list[float] = []
    trailer_arcs_coll: list[ArcPath] = []
    for tr in v.trailers:
        tr_hw = tr.size.width / 2.0
        tr_hw_colls.append(max(tr_hw - 0.1, 0.3))
        tr_pos = tr.position
        _, tr_yaw_deg, _ = tr.rotation.euler()
        tr_yaw_rad = math.radians(tr_yaw_deg)
        tr_is_rev_c = v.speed < -1e-3
        tr_effective_p_c = (
            (1.0 - cal.arc_start_pctg) if tr_is_rev_c else cal.arc_start_pctg
        )
        tr_fwd_x_c = -math.sin(tr_yaw_rad)
        tr_fwd_z_c = -math.cos(tr_yaw_rad)
        tr_body_offset_c = (tr_effective_p_c - 0.5) * tr.size.length
        tr_half_l_c = tr.size.length * 0.5
        tr_cap_fwd_c, tr_cap_back_c = capsule_extents(
            tr_half_l_c, tr_half_l_c, tr_body_offset_c,
        )
        trailer_arcs_coll.append(
            build_arc(
                tr_pos.x + tr_body_offset_c * tr_fwd_x_c,
                tr_pos.z + tr_body_offset_c * tr_fwd_z_c,
                tr_yaw_rad,
                v.speed,
                arc_curvature,
                tr_hw_colls[-1],
                dynamic_horizon,
                decel=target_decel,
                accel=target_accel,
                fwd_len=tr_cap_fwd_c,
                back_len=tr_cap_back_c,
            )
        )
    all_target_arcs = [veh_arc_coll] + trailer_arcs_coll
    cross_padding = _cross_zone_padding(ego_yaw_rad, v_yaw_rad, abs_v_speed, cal)
    cross_arcs_list = [
        _apply_cross_zone(bt, cross_padding, cal) for bt in all_target_arcs
    ]
    return (all_target_arcs, cross_padding, cross_arcs_list,
            v_yaw_rad, abs_v_speed, veh_fwd_x, veh_fwd_z, v_curvature)


def release_hold_end(now: float, engaged_since: float | None, cal) -> float:
    """When the brake hold after a disengage at ``now`` ends; inf keeps the fixed state hold.

    An engagement of unknown length (a warm clip start) keeps the full hold (README release hold).
    """
    if cal.aeb_release_hold_ratio is None or engaged_since is None:
        return _INF
    span = max(0.0, now - engaged_since)
    return now + max(cal.aeb_release_hold_min_s, cal.aeb_release_hold_ratio * span)


def _hmi_sound_step(warn: bool, brake: bool, prev: bool) -> tuple[str, bool]:
    """Gate AEB sound to two consecutive cue ticks; soft-stop on any end."""
    # Brake is part of the cue: a latched engagement keeps braking after the
    # threat metric collapses, and warn does not follow the latch (README §7).
    if warn or brake:
        return ("start" if prev else "none", True)
    return ("stop", False)


def _path_offset(ctx: FilterContext) -> float | None:
    """Larger of the ego-arc offset and the measured CBDR miss; None without a track."""
    if ctx.d_miss is None:
        return None
    _, d_abs = project_to_ego_arc(ctx.ego_arc, ctx.v.position.x, ctx.v.position.z)
    return max(abs(ctx.d_miss), d_abs)


def _hmi_stopped_step(cue: bool, speed_ms: float, stopped: bool, resume_ms: float) -> bool:
    """Latch set when the cue holds at standstill; cleared when the cue ends or ego moves off."""
    speed = abs(speed_ms)
    if not cue or speed >= resume_ms:
        return False
    return stopped or speed <= _HMI_STOPPED_SPEED_MS


def _hmi_cue_until(action: str, now: float, until: float) -> float:
    """Deadline of the published visual cue: refreshed on every tick the sound runs."""
    return now + _HMI_CUE_OFF_DELAY_S if action == "start" else until


class AEBThread(BaseThread):
    loop_interval = 1 / 30
    max_restarts = 3

    def __init__(self) -> None:
        super().__init__(name="aeb_thread")
        self.data = AEBData()
        self._radar_visualizer = None
        self._radar_vis_last_vehicle_time: float = -1.0
        self._sound_handler = WarningPlayer()
        self._cal: AEBCalibration = _CAL_DEFAULT
        # Ego path: steer-led, gain learned from the driven line, grip capped.
        self._ego_path = EgoPathModel(params=ego_path_params(self._cal))
        self._ego_path_cal: AEBCalibration = self._cal
        self._ego_path_t_kin: float | None = None
        # Map worker snapshot; replay swaps this the way it swaps the radar read.
        self._read_map_snapshot = _live_map_snapshot
        # Scene lookahead paths in the road path's slot and for lane changers (README learned paths).
        self._scene_worker: SceneWorker | None = None
        self._learned = LearnedPaths()
        self._learned_failed = False
        # Rate-limit for gap/collision box debug (Settings.debug only).
        self._gap_debug_last_mono: float = 0.0
        self._gap_debug_was_engaged: bool = False
        # Clip replay overrides _now, readers, and _aeb_active_fn (clip_eval).
        self._now = time.monotonic
        self._aeb_active_fn = None
        # Collision checks at rest: AEB is off (README, With AEB off).
        self._standing_down: bool = False
        self._reset_targets()

    def _reset_targets(self) -> None:
        """Forget every target, latch, confirm window and engagement, as after a restart."""
        self._prev_state: AEBState = AEBState.STANDBY
        self._state_hold_until: float = 0.0
        # Engagement length sets how long the brake hold outlives it (README release hold).
        self._was_engaged: bool = False
        self._engaged_since: float | None = None
        self._brake_release_until: float = _INF
        # Two-stage entry: the brake is capped soft until this time (README two-stage entry).
        self._soft_until: float = -_INF
        # Sustained AEB_brake span tracking, for the intervention popup.
        self._brake_span_start_mono: float | None = None
        self._brake_popup_fired: bool = False
        # Separate edge tracker for clip-capture triggers (debug only).
        self._capture_prev_state: AEBState = AEBState.STANDBY
        self._prev_ego_speed_capture_ms: float | None = None
        self._last_snapshot: AEBSnapshot | None = None
        # Per-target OccupancyConfirm for risk aggregates (README confirm windows).
        self._risk_confirm: dict[int, OccupancyConfirm] = {}
        self._hmi_sound_prev = False
        self._hmi_cue_until = float("-inf")
        self._hmi_stopped = False
        self._pipeline = build_pipeline(self._cal)
        # One-Euro per target kappa; stepped once per vehicle per frame (README).
        self._curvature_blender = VehicleCurvatureBlender(self._cal)
        # TMP trailer id -> locked tractor id for the kinematic swap (core/acc/trailer_lock.py).
        self._trailer_to_tractor: dict[int, int] = {}
        # Road-bent arcs for ego and targets (README road-bent trajectories).
        self._road_paths = RoadPaths()
        # LOS tracks for engagement-entry CBDR veto (README LOS veto).
        self._los_tracks: dict[int, deque] = {}
        # Per-target (t, d_miss) for turn-into-path closing rate (README).
        self._d_miss_hist: dict[int, deque] = {}
        # Ego's (t, curvature) over the LOS window under key -1, for the bend miss (README).
        self._bend_kappa_hist: dict[int, deque] = {}
        # Follow-threat tracks + hold; see README follow-threat section.
        self._follow_tracks: dict[int, deque] = {}
        self._follow_hold_until: dict[int, float] = {}
        self._follow_threat_ids: set[int] = set()
        # Continuous-decel state
        self._engaged: bool = False
        # Build-up reserve latched at engagement (m); None = compute from speed.
        self._engage_pad_dist_m: float | None = None
        self._engage_pad_at_mono: float = 0.0
        # Stop buffer latched on the closing speed at engagement (README, clearance demand).
        self._engage_buffer_m: float | None = None
        # Since when ego has been at standstill while engaged (README standstill release).
        self._standstill_since: float | None = None
        # Engage confirm: geometry-graded window_s each frame (README tiered entry).
        self._engage_confirm = OccupancyConfirm(
            self._cal.aeb_confirm_occupancy,
            self._cal.aeb_confirm_max_gap_frames,
            self._cal.aeb_engage_confirm_oblique_s,
        )
        # Same confirm on the geometry-only entry test (snapshot geom_engage).
        self._geom_confirm = OccupancyConfirm(
            self._cal.aeb_confirm_occupancy,
            self._cal.aeb_confirm_max_gap_frames,
            self._cal.aeb_engage_confirm_oblique_s,
        )
        # Oblique warn occupancy; shorter window than oblique engage (README).
        self._warn_confirm = OccupancyConfirm(
            self._cal.aeb_confirm_occupancy,
            self._cal.aeb_confirm_max_gap_frames,
            self._cal.aeb_warn_confirm_oblique_s,
        )
        # Longer warn occupancy for fully engage-vetoed out-of-lane sets (README).
        self._warn_vetoed_confirm = OccupancyConfirm(
            self._cal.aeb_confirm_occupancy,
            self._cal.aeb_confirm_max_gap_frames,
            self._cal.aeb_warn_confirm_vetoed_s,
        )
        # Evidence-class warn occupancy: all-oncoming and all-wide-lateral sets.
        self._warn_oncoming_confirm = OccupancyConfirm(
            self._cal.aeb_confirm_occupancy,
            self._cal.aeb_confirm_max_gap_frames,
            self._cal.aeb_warn_confirm_oncoming_s,
        )
        self._warn_wide_lat_confirm = OccupancyConfirm(
            self._cal.aeb_confirm_occupancy,
            self._cal.aeb_confirm_max_gap_frames,
            self._cal.aeb_warn_confirm_wide_lat_s,
        )
        # Raw-warn floor under the certain-geometry instant bypass.
        self._warn_instant_confirm = OccupancyConfirm(
            self._cal.aeb_confirm_occupancy,
            self._cal.aeb_confirm_max_gap_frames,
            self._cal.aeb_warn_instant_min_s,
        )
        # vid -> last mono time the target sat a full lane off the ego arc.
        self._warn_wide_seen: dict[int, float] = {}
        self._clear_since: dict[int, float] = {}
        self._near_since: dict[int, float] = {}
        self._published_target_ms2: float = 0.0
        self._last_target_change_mono: float = 0.0
        self._prev_loop_mono: float | None = None
        # Latched threats: filter bypass + instant re-engage, never a brake hold (README).
        self._latched_threat_ids: set[int] = set()
        # Scope stamp per latched id; out-of-scope grace before release.
        self._latched_scope_ok_mono: dict[int, float] = {}
        # Last tick each latched id was colliding; the latch expires latched_max_s later.
        self._latched_hit_mono: dict[int, float] = {}
        self._overlap_ghosts = OverlapGhostHold()
        self._lane_track = LaneTrackHold()
        self._lane_clear = LaneTrackHold()
        self._target_follow = LaneTrackHold()
        self._lane_join = LaneJoinTracker()
        self._lane_join_last: tuple[float, dict] = (-1e9, {})

    def _read_user_braking(self) -> bool:
        """Suppress warn when user/CC already braking unless near-full AEB demand."""
        brakeval, _, opdbrakeval = self._read_pedals_for_capture()
        program_brake = self._read_program_brake_for_capture()
        return _user_braking_from_sources(brakeval, opdbrakeval, program_brake)

    def _read_addressing_brake(self) -> bool:
        """Shadow sampler's brake test. OPD coast-down is excluded."""
        brakeval, _, _ = self._read_pedals_for_capture()
        program_brake = self._read_program_brake_for_capture()
        return _addressing_brake_from_sources(brakeval, program_brake)

    def _update_follow_threats(
        self,
        vehicles_eff: list,
        ego_arc,
        ego_x: float,
        ego_z: float,
        ego_fwd_x: float,
        ego_fwd_z: float,
        now_mono: float,
        cal: AEBCalibration,
    ) -> None:
        """Follow-threat ids: kinematic hold + lane/converge gate (README follow-threat)."""
        active: set[int] = set()
        for v in vehicles_eff:
            dx = v.position.x - ego_x
            dz = v.position.z - ego_z
            dist = math.hypot(dx, dz)
            if dist > cal.follow_threat_max_range_m:
                continue
            _, d_abs = project_to_ego_arc(
                ego_arc, v.position.x, v.position.z,
            )
            trk = self._follow_tracks.get(v.id)
            if trk is None:
                trk = self._follow_tracks[v.id] = deque()
            trk.append((now_mono, dist, abs(v.speed), d_abs))
            cutoff = now_mono - cal.follow_threat_window_s
            while trk and trk[0][0] < cutoff:
                trk.popleft()
            if (len(trk) >= cal.follow_threat_min_samples
                    and trk[-1][0] - trk[0][0] >= cal.follow_threat_min_span_s):
                v_yaw = (
                    v._smooth_yaw
                    if v._smooth_yaw is not None
                    else math.radians(v.rotation.euler()[1])
                )
                fwd_dot = travel_sign(v.speed, cal) * (
                    ego_fwd_x * -math.sin(v_yaw) + ego_fwd_z * -math.cos(v_yaw))
                if fwd_dot >= cal.co_directional_dot:
                    closing = -_ls_slope(trk, 1)
                    own_decel = -_ls_slope(trk, 2)
                    if (closing >= cal.follow_threat_min_closing_ms
                            and own_decel >= cal.follow_threat_min_decel_ms2):
                        self._follow_hold_until[v.id] = (
                            now_mono + cal.follow_threat_hold_s
                        )
            hold = self._follow_hold_until.get(v.id)
            if hold is not None and hold > now_mono:
                in_ego = classify(d_abs, cal) == Lane.EGO
                lat_converge = -_ls_slope(trk, 3)
                cut_in = (
                    cal.follow_threat_min_lat_converge_ms
                    <= lat_converge
                    <= cal.follow_threat_max_lat_converge_ms
                )
                if in_ego or cut_in:
                    active.add(v.id)
        self._follow_threat_ids = active

    def _lane_track_los(self, ctx, dist: float, cal) -> bool:
        """The map holds the body dead in ego's lane, near and with ego calm in it (README lane track)."""
        return (cal.lane_track_los and dist <= cal.lane_track_los_range_m
                and lane_track_dead(ctx, cal)
                and abs(self._road_paths.lane_drift_right) <= cal.lane_track_los_max_drift_ms
                and abs(self._road_paths.lane_ego_right) <= cal.lane_track_los_max_offset_m)

    def _read_acc_lead_id(self) -> int | None:
        """ACC lead id for debug visualizer only; never raises."""
        try:
            acc = registry.get_thread("acc_thread")
            if acc is None or not acc.is_alive():
                return None
            with acc.data._lock:
                if not bool(getattr(acc.data, "has_lead", False)):
                    return None
                return int(getattr(acc.data, "lead_id", -1))
        except (KeyError, AttributeError):
            return None

    def _released_reserve_m(self, now_mono: float, cal) -> float | None:
        """Engaged build-up reserve, released to the standoff (README §7).

        None while disengaged, which leaves the live `v_closing * response_s`
        term the entry decision needs. `aeb_reserve_release_s` 0 holds it for
        the event; a positive value bleeds it off over the brake build-up.
        """
        latched = self._engage_pad_dist_m
        if not self._engaged or latched is None:
            return None
        span = cal.aeb_reserve_release_s
        if span <= 0.0:
            return latched
        done = max(0.0, min(1.0, (now_mono - self._engage_pad_at_mono) / span))
        return latched * (1.0 - done)

    def _read_ego_geometry(self) -> EgoGeometry | None:
        """SDK wheel-layout body from the radar snapshot; None means the calibration body."""
        try:
            rt = registry.get_thread("radar_thread")
            if rt is None or not rt.is_alive():
                return None
            with rt.data._lock:
                geometry = getattr(rt.data, "ego_geometry", None)
            return geometry if isinstance(geometry, EgoGeometry) else None
        except (KeyError, AttributeError):
            return None

    def _read_max_brake_ms2(self) -> float:
        """Physical AEB capacity from sending_thread; fallback if unavailable."""
        try:
            st = registry.get_thread("sending_thread")
            if st is not None and st.is_alive():
                with st.data._lock:
                    aeb_v = float(getattr(st.data, "aeb_max_brake_ms2", 0.0) or 0.0)
                    v = float(st.data.max_brake_ms2)
                if aeb_v > 1.0:
                    return aeb_v
                if v > 1.0:
                    return v
        except (KeyError, AttributeError):
            pass
        return _FULL_BRAKE_DECEL_FALLBACK

    def _read_pedals_for_capture(self) -> tuple[float, float, float]:
        """(brakeval, gasval, opdbrakeval) for the consumed context. Never raises."""
        try:
            pt = registry.get_thread("main_pedal_thread")
            if pt is None or not pt.is_alive():
                return 0.0, 0.0, 0.0
            with pt.data._lock:
                return (
                    float(getattr(pt.data, "brakeval", 0.0)),
                    float(getattr(pt.data, "gasval", 0.0)),
                    float(getattr(pt.data, "opdbrakeval", 0.0)),
                )
        except (KeyError, AttributeError):
            return 0.0, 0.0, 0.0

    def _read_program_brake_for_capture(self) -> float:
        """Mapper brake command for the consumed context. Never raises."""
        try:
            st = registry.get_thread("sending_thread")
            if st is None or not st.is_alive():
                return 0.0
            with st.data._lock:
                return float(getattr(st.data, "mapper_command_brake", 0.0))
        except (KeyError, AttributeError):
            return 0.0

    def _build_warm_state(self) -> AEBWarmState:
        """Snapshot the discrete engagement state for the clip window start (plan 5)."""
        warn_hold = None
        brake_hold = None
        if self._prev_state == AEBState.BRAKE:
            brake_hold = self._state_hold_until
        elif self._prev_state == AEBState.WARN:
            warn_hold = self._state_hold_until
        return AEBWarmState(
            engaged=bool(self._engaged),
            latched_threat_ids=sorted(self._latched_threat_ids),
            latched_scope_ok_mono=dict(self._latched_scope_ok_mono),
            latched_hit_mono=dict(self._latched_hit_mono),
            warn_hold_until_mono=warn_hold,
            brake_hold_until_mono=brake_hold,
            target_decel_ms2=float(self._published_target_ms2),
        )

    def _capture_aeb_tick(
        self, now_mono: float, radar_t_mono: float, aeb_active: bool,
        snap: "AEBSnapshot", max_brake_ms2: float, required_decel: float,
        effective_max_decel: float, target_published: float, ff_decel: float,
        aeb_warn: bool, aeb_brake: bool, new_state: "AEBState",
        tmp_traffic_session: bool,
    ) -> None:
        """Debug capture tick + engagement trigger; never raises into the loop."""
        recorder = get_recorder()
        if recorder is None:
            return
        try:
            # Nothing competes with the road during the event that caused the
            # clip, so upload notifications are held until it ends.
            note_intervention(bool(aeb_warn) or bool(aeb_brake) or bool(self._engaged))
            brakeval, gasval, opdbrakeval = self._read_pedals_for_capture()
            reasons = {
                str(vid): [r.reason for r in results if getattr(r, "reason", None)]
                for vid, results in snap.suppression_reasons.items()
                if results
            }
            tick = AEBTickRecord(
                t_mono=now_mono,
                radar_t_mono=radar_t_mono,
                consumed=ConsumedContext(
                    max_brake_ms2=float(max_brake_ms2),
                    brakeval=brakeval,
                    gasval=gasval,
                    opdbrakeval=opdbrakeval,
                    program_brake=self._read_program_brake_for_capture(),
                    aeb_enabled=bool(aeb_active),
                ),
                live_aeb=LiveAEB(
                    aeb_warn=bool(aeb_warn),
                    aeb_brake=bool(aeb_brake),
                    engaged=bool(self._engaged),
                    target_decel_ms2=float(target_published),
                    ff_decel_ms2=float(ff_decel),
                    required_decel_ms2=float(required_decel),
                    effective_max_decel_ms2=float(effective_max_decel),
                    time_to_brake=float(snap.time_to_brake),
                    time_to_collision=float(snap.time_to_collision),
                    colliding_ids=sorted(snap.colliding_ids),
                    suppressed_ids=sorted(snap.suppressed_ids),
                    braking_worsens_ids=sorted(snap.braking_worsens_ids),
                    suppression_reasons=reasons,
                ),
            )
            recorder.push_aeb_tick(tick, self._build_warm_state())

            # Auto trigger on WARN/BRAKE entry; a WARN to BRAKE escalation re-fires
            # so brake_reached is tagged (folds into the same clip window, plan 3.1).
            prev = self._capture_prev_state
            entered = new_state != AEBState.STANDBY and prev == AEBState.STANDBY
            escalated = new_state == AEBState.BRAKE and prev == AEBState.WARN
            if entered or escalated:
                recorder.trigger(
                    "auto_engagement",
                    session_kind="TMP" if tmp_traffic_session else "SP",
                    brake_reached=(new_state == AEBState.BRAKE),
                    calibration=self._cal,
                )

            # shadow_near TN sampler when filters reject a candidate (debug; recorder throttles).
            if (aeb_active
                    and new_state == AEBState.STANDBY
                    and not self._engaged
                    and not self._read_addressing_brake()
                    and snap.ego_speed > _SHADOW_MIN_SPEED_MS
                    and _should_sample_shadow_tn(snap)):
                recorder.trigger(
                    "shadow_near",
                    session_kind="TMP" if tmp_traffic_session else "SP",
                    calibration=self._cal,
                )

            # Crash capture: sudden ego speed drop while above the minimum
            # speed floor (debug clip corpus only; leaves labels untagged).
            prev_capture_ms = self._prev_ego_speed_capture_ms
            if (aeb_active
                    and prev_capture_ms is not None
                    and prev_capture_ms * 3.6 >= _CRASH_MIN_SPEED_KMH
                    and (prev_capture_ms - snap.ego_speed) * 3.6
                    >= _CRASH_SPEED_DROP_KMH):
                recorder.trigger(
                    "auto_crash",
                    session_kind="TMP" if tmp_traffic_session else "SP",
                    calibration=self._cal,
                )
            self._prev_ego_speed_capture_ms = snap.ego_speed

            self._capture_prev_state = new_state
        except Exception:
            logger.debug("AEB clip capture failed", exc_info=True)

    def setup(self) -> None:
        # Only live AEB spawns a worker. Offline replay runs the same model without a deadline.
        self._scene_worker = SceneWorker()
        self._learned = LearnedPaths(self._scene_worker)
        if self._lookahead_needed():
            self._scene_worker.start()
        if Settings.debug:
            self._try_start_radar_visualizer()
        logger.debug("AEB setup complete")

    def _lookahead_needed(self) -> bool:
        """AEB or ACC reads the predicted ego path."""
        return bool(Settings.map_data_enabled
                    and (Settings.AEB_enabled or acc_on())
                    and (self._cal.learned_path_enabled or Settings.acc_scene_lookahead))

    def _stand_down(self) -> None:
        """AEB was switched off: let go of brake, warning and every target at once."""
        self._standing_down = True
        self._reset_targets()
        self._sound_handler.stop_warning(hard=True)
        self._publish_idle(AEBSnapshot())
        logger.debug("AEB collision checks at rest")

    def _publish_idle(self, snap: AEBSnapshot) -> None:
        with self.data._lock:
            self.data.AEB_warn = False
            self.data.AEB_brake = False
            self.data.AEB_cue = False
            self.data.time_to_brake = _INF
            self.data.em_stop_requested = False
            self.data.AEB_target_decel_ms2 = 0.0
            self.data.AEB_ff_decel_ms2 = 0.0
            self.data.AEB_required_decel_ms2 = 0.0
            self.data.AEB_realized_decel_ms2 = 0.0
            self.data.snapshot = snap
        self._last_snapshot = snap

    def _try_start_radar_visualizer(self) -> None:
        """Start the Flask/SocketIO radar visualizer (debug-only)."""
        if self._radar_visualizer is not None:
            return
        try:
            # Lazy import so missing optional deps (flask/socketio) don't kill AEB.
            from .radar_visualizer import RadarVisualizer  # type: ignore
        except Exception as exc:
            logger.warning("RadarVisualizer import failed: %s", exc)
            return

        try:
            visualizer = RadarVisualizer(port=5000)
        except Exception as exc:
            logger.warning("RadarVisualizer init failed: %s", exc)
            return

        self._radar_visualizer = visualizer

        def _run() -> None:
            try:
                visualizer.start()
            except Exception as exc:
                logger.warning("RadarVisualizer failed to start: %s", exc)

        threading.Thread(target=_run, daemon=True).start()
        logger.info("RadarVisualizer running on http://127.0.0.1:5000")

    def _read_lookahead_inputs(self) -> tuple[bool, bool, float, float, int, float]:
        """(blinker left, blinker right, gas, brake, trailers, mass) for the learned paths. Never raises."""
        bl = br = False
        trailers, mass = 0, 0.0
        try:
            tel = registry.get_thread("telemetry_thread")
            if tel is not None and tel.is_alive():
                with tel.data._lock:
                    bl = bool(getattr(tel.data, "blinkerLeft", False))
                    br = bool(getattr(tel.data, "blinkerRight", False))
                    trailers = int(getattr(tel.data, "trailer_count", 0) or 0)
                    mass = float(getattr(tel.data, "estimated_total_mass_kg", 0.0) or 0.0)
        except (KeyError, AttributeError):
            pass
        brake, gas, _ = self._read_pedals_for_capture()
        return bl, br, gas, brake, trailers, mass

    @property
    def ego_prediction(self):
        """Ego's predicted path for ACC's lookahead, or None; replaced whole each run, safe to read."""
        return self._learned.ego_prediction

    def _step_learned(self, cal: AEBCalibration, now: float, frame_t: float, x: float, z: float, yaw: float,
                      speed: float, steer: float, kappa: float, origin: float, vehicles, tmp: bool,
                      ego_arc: ArcPath) -> ArcPath | None:
        """Step the learned paths on this frame; ego's arc along its predicted path, or None."""
        try:
            inputs = self._read_lookahead_inputs()
            self._learned.step(now, self._road_paths.snapshot, (frame_t, x, z, yaw, speed, steer, kappa, origin),
                               vehicles, (*inputs, tmp), cal)
            return self._learned.ego_arc(ego_arc, now)
        except Exception:
            if not self._learned_failed:
                logger.warning("learned path failed; AEB keeps the map road path", exc_info=True)
            self._learned_failed = True
            self._learned.clear()
            return None

    def _bind_road_paths(self, cal: AEBCalibration) -> None:
        """Bind this frame's map snapshot; a failing read leaves every arc plain."""
        try:
            snap = self._read_map_snapshot()
        except Exception:
            logger.debug("map snapshot unavailable this frame", exc_info=True)
            snap = None
        self._road_paths.frame(snap, cal, self._now())

    def loop(self) -> None:
        if not self.running:
            return

        aeb_active = (
            self._aeb_active_fn() if self._aeb_active_fn is not None
            else Settings.AEB_enabled
        )
        cal = self._cal

        # Live with AEB off only ACC's share runs: ego's path and its prediction (README, With AEB off).
        ego_only = not aeb_active and self._aeb_active_fn is None and not Settings.debug
        if ego_only and not self._standing_down:
            self._stand_down()
        self._standing_down = ego_only
        resting = ego_only and not acc_on()
        pace(self, resting=resting)
        if resting:
            return
        if self._scene_worker is not None and self._lookahead_needed():
            self._scene_worker.start_soon()

        snapshot = self._read_radar_snapshot()
        if snapshot is None:
            return
        (vehicles, ego_x, ego_y, ego_z, ego_yaw_rad, ego_speed, ego_pitch_deg,
         steer, ego_has_trailer, _ego_curvature_from_history, tmp_traffic_session,
         paused, radar_t_mono, off_surface_ids, ego_t_kin, ncz_ids) = snapshot

        # No player in a no-collision zone can be hit, so a zone ghost also ends the latch
        # (README §4). The elevation gate (§15) never drops a latched target.
        for vid in ncz_ids & self._latched_threat_ids:
            self._release_latched(vid)
        off_surface_ids = off_surface_ids - self._latched_threat_ids

        vehicles_eff = _swap_trailer_kinematics(vehicles, self._trailer_to_tractor)

        # Brake build-up pad, keyed on load: a trailer's air brakes take about
        # three times longer to reach full decel than a solo tractor.
        load_response_s = _response_s_for_load(cal, ego_has_trailer)

        if paused and self._last_snapshot is not None:
            with self.data._lock:
                self.data.snapshot = self._last_snapshot
            return

        now_mono = self._now()
        engaged_pad_m = self._released_reserve_m(now_mono, cal)
        engaged_buffer_m = self._engage_buffer_m if self._engaged else None

        # Ego path: steer-led with a learned gain, capped at what the vehicle is
        # measured to hold. See core/aeb/README.md §1. Never RadarData.ego_curvature.
        ego_path = self._step_ego_path(ego_t_kin, ego_yaw_rad, ego_speed, steer)
        ego_curvature = ego_path.kappa_path
        ego_bend_steady = _steady_kappa(self._bend_kappa_hist, -1, now_mono, ego_curvature, cal)
        # Grip ceiling for the escape arcs, set only while saturation is
        # confirmed (README §1): unarmed it is the line ego is already on.
        ego_kappa_cap = ego_path.kappa_cap
        ego_cap_weight = ego_path.sat_weight

        geometry = self._read_ego_geometry() or calibration_geometry(
            cal.ego_half_length, cal.ego_half_width, cal.arc_start_pctg,
        )
        ego_hw: float = geometry.half_width_m
        ego_half_l: float = geometry.half_length_m

        # Bodies deep inside ego are ghosts, skipped and drawn like zone ghosts (README §4).
        # Latched or not: a latched body this deep ends its latch, as a zone ghost does.
        overlap_ghost_ids = frozenset() if ego_only else self._overlap_ghosts.step(
            ego_box(ego_x, ego_z, ego_yaw_rad, geometry), vehicles, now_mono, cal,
        )
        for vid in overlap_ghost_ids & self._latched_threat_ids:
            self._release_latched(vid)
            logger.info("AEB released a latched threat that is now inside ego: a ghost")
        off_surface_ids = off_surface_ids | overlap_ghost_ids
        ghost_skip_ids = ncz_ids | overlap_ghost_ids

        _max_brake_live = self._read_max_brake_ms2()
        effective_decel = cal.ego_decel_frac * _max_brake_live

        t_stop = ego_speed / effective_decel
        dynamic_horizon = min(max(cal.arc_horizon_min, t_stop * 2.0), cal.arc_horizon_max)

        _ego_fwd_x = -math.sin(ego_yaw_rad)
        _ego_fwd_z = -math.cos(ego_yaw_rad)
        # Arc starts at the path origin (rear-wheel mean, README §17); the body
        # ends are measured from the placement origin, so the capsule is asymmetric.
        _ego_body_offset = geometry.path_origin_m
        ego_front_x = ego_x + _ego_body_offset * _ego_fwd_x
        ego_front_z = ego_z + _ego_body_offset * _ego_fwd_z
        ego_cap_fwd, ego_cap_back = capsule_extents(
            geometry.front_m, geometry.rear_m, _ego_body_offset,
        )

        ego_arc = build_arc(
            ego_front_x, ego_front_z, ego_yaw_rad, ego_speed,
            ego_curvature, ego_hw, dynamic_horizon,
            fwd_len=ego_cap_fwd, back_len=ego_cap_back,
            parallel_margin_scale=cal.capsule_parallel_margin_scale,
        )

        run_collision = aeb_active

        ego_braked_arc: ArcPath | None = None
        if run_collision:
            ego_braked_arc = build_arc(
                ego_front_x, ego_front_z, ego_yaw_rad, ego_speed,
                ego_curvature, ego_hw, dynamic_horizon,
                decel=effective_decel,
                fwd_len=ego_cap_fwd, back_len=ego_cap_back,
                parallel_margin_scale=cal.capsule_parallel_margin_scale,
            )

        ego_evasion_left: ArcPath | None = None
        ego_evasion_right: ArcPath | None = None
        left_kappa = right_kappa = ego_curvature
        if run_collision and ego_speed > 1.0:
            left_kappa, right_kappa = _evasion_kappas(
                ego_curvature, ego_speed, cal, ego_kappa_cap, ego_cap_weight,
            )
            ego_evasion_left = build_arc(
                ego_front_x, ego_front_z, ego_yaw_rad, ego_speed,
                left_kappa, ego_hw, dynamic_horizon,
                fwd_len=ego_cap_fwd, back_len=ego_cap_back,
            )
            ego_evasion_right = build_arc(
                ego_front_x, ego_front_z, ego_yaw_rad, ego_speed,
                right_kappa, ego_hw, dynamic_horizon,
                fwd_len=ego_cap_fwd, back_len=ego_cap_back,
            )
        plain_set = (ego_arc, ego_braked_arc, ego_evasion_left, ego_evasion_right)

        # Ego's path leaned along its lane, for targets only the road puts in ego's lane
        # (README road-bent). Every other target is evaluated on the plain arcs as before.
        self._bind_road_paths(cal)
        road_arc: BentPath | None = None
        if self._road_paths.active:
            bent = self._road_paths.bend_ego([ego_arc], ego_curvature)[0]
            if isinstance(bent, BentPath):
                road_arc = bent
            # One prediction serves AEB's road path and ACC's lookahead (core/road_layout/learned_path.py).
            if cal.learned_path_enabled or bool(getattr(Settings, "acc_scene_lookahead", False)):
                learned = self._step_learned(
                    cal, now_mono, radar_t_mono, ego_x, ego_z, ego_yaw_rad, ego_speed, steer,
                    ego_curvature, geometry.path_origin_m, vehicles, tmp_traffic_session, ego_arc,
                )
                if cal.learned_path_enabled and isinstance(learned, BentPath):
                    road_arc = learned
        if ego_only:
            self._publish_idle(AEBSnapshot(
                ego_x=ego_x, ego_z=ego_z, ego_yaw=ego_yaw_rad, ego_speed=ego_speed,
                ego_half_w=ego_hw, ego_half_l=ego_half_l, ego_front_m=geometry.front_m, ego_rear_m=geometry.rear_m,
                ego_arc=ego_arc, ego_has_trailer=ego_has_trailer, tmp_traffic_session=tmp_traffic_session,
            ))
            return
        # Ego along every lane it could take, for target follow's verdict (README); built on
        # first use, so a frame with no body reaching that stage pays nothing.
        ego_follow_fn = (cache(partial(self._road_paths.follow_ego, ego_arc, cal))
                         if cal.target_follow_enabled and self._road_paths.active else None)
        # Ego's place on its map lane, by position: the stages' second opinion (README lane track).
        lane_bound = run_collision and self._road_paths.bind_ego_lane(
            ego_x, ego_z, cal, ego_speed * _ego_fwd_x, ego_speed * _ego_fwd_z, ego_curvature,
        )
        # A lane change under way carries on while only the route lags ego onto its new lane (README).
        lane_change = (cal.lane_change_clear
                       and (lane_bound or (run_collision and self._road_paths.settling))
                       and self._road_paths.bind_lane_change(ego_x, ego_z, cal, carry_only=not lane_bound))
        # Movers heading for the lane beside ego's, by their own track against it (README lane join).
        lane_join_s: dict[int, float] = {}
        join = (lane_join_frame(self._road_paths, ego_x, ego_z, cal)
                if cal.lane_join_enabled and run_collision else None)
        for v in (vehicles_eff if join is not None else ()):
            if getattr(v, "is_trailer", False):
                continue
            yaw = v._smooth_yaw if v._smooth_yaw is not None else math.radians(v.rotation.euler()[1])
            tsign = travel_sign(v.speed, cal)
            sight = lane_join_sight(self._road_paths, join, v, yaw, tsign, ego_hw, cal)
            lane_join_s[v.id] = self._lane_join.step(v.id, sight, abs(v.speed), now_mono, cal,
                                                     accel=tsign * getattr(v, "acceleration", 0.0))
        # A lane frame lost for a few frames (ego's lane handing over, ffb1688a) keeps the verdicts.
        if join is not None:
            self._lane_join_last = (now_mono, lane_join_s)
        elif (cal.lane_join_enabled and self._road_paths.keep_lane is None
              and 0.0 <= now_mono - self._lane_join_last[0] <= cal.lane_join_gap_s):
            lane_join_s = self._lane_join_last[1]

        ego_fwd_x = ego_arc.fwd_x
        ego_fwd_z = ego_arc.fwd_z

        if self._radar_visualizer is not None:
            lead_id = self._read_acc_lead_id()
            lead_v = None
            if lead_id is not None and lead_id >= 0:
                for v in vehicles:
                    if v.id == lead_id:
                        lead_v = v
                        break
            is_tracked = lead_v is not None
            if lead_v is None and vehicles:
                lead_v = min(
                    vehicles,
                    key=lambda v: (v.position.x - ego_x) ** 2 + (v.position.z - ego_z) ** 2,
                )
            if lead_v is not None:
                if lead_v.time != self._radar_vis_last_vehicle_time:
                    self._radar_vis_last_vehicle_time = lead_v.time
                    r_spd, c_spd, e_spd, a_spd, f_acc = lead_v.radar_speed_accel()
                    self._radar_visualizer.push_data(
                        r_spd, c_spd, e_spd, a_spd, f_acc, is_tracked=is_tracked,
                    )
            else:
                self._radar_vis_last_vehicle_time = -1.0
                self._radar_visualizer.clear()

        colliding_ids: set[int] = set()
        suppressed_ids: set[int] = set()
        braking_worsens_ids: set[int] = set()
        evasion_filtered_ids: set[int] = set()
        oncoming_evasion_filtered_ids: set[int] = set()
        suppression_reasons: dict[int, list[FilterResult]] = {}
        best_ttb: float = _INF
        best_unbraked_ttc: float = _INF
        best_hit_x: float = 0.0
        best_hit_z: float = 0.0
        best_closing_distance: float = _INF
        best_v_closing: float = 0.0
        best_ego_travel: float = _INF
        best_codir_cap: float = _INF
        best_threat_vid: int | None = None
        best_hit_dist: float = _INF
        # Engage aggregates exclude LOS-vetoed ids; warn/disarm use full set (README).
        best_ttb_engage: float = _INF
        best_closing_distance_engage: float = _INF
        best_v_closing_engage: float = 0.0
        best_ego_travel_engage: float = _INF
        best_codir_cap_engage: float = _INF
        # Required decel is per target and aggregated by max, so the most
        # demanding threat drives the command even if it is not the soonest.
        best_required: float = 0.0
        best_required_lead: float = 0.0
        best_required_other: float = 0.0
        best_required_engage: float = 0.0
        best_required_pad_rate: float = 0.0
        best_required_vid: int | None = None
        best_clearance: ClearanceResult | None = None
        clearance_memo: dict[int, ClearanceResult | None] = {}
        lead_memo: dict[int, ClearanceResult | None] = {}
        clearance_clears_ids: set[int] = set()
        # fwd_len is already the bumper: the capsule's segment is inset by hw and its cap
        # lands on it. Adding hw again stopped every AEB stop 1.27 m short (README).
        ego_front_to_surface = ego_cap_fwd
        # certain_geom / nearcertain_geom drive tiered confirm (README tiered entry).
        certain_geom_ids: set[int] = set()
        nearcertain_geom_ids: set[int] = set()
        # Released TMP crossers on a line deep inside ego (README TMP crossing scope).
        crossing_released_ids: set[int] = set()
        trapped_ids: set[int] = set()
        # Colliding ids whose pose sits in ego's lane band, for the warn gate.
        ego_lane_colliding_ids: set[int] = set()
        # Warn-gate evidence classes: oncoming, and a full lane off the ego arc.
        oncoming_colliding_ids: set[int] = set()
        wide_lat_colliding_ids: set[int] = set()
        clear_since: dict[int, float] = {}
        near_since: dict[int, float] = {}
        crosser_colliding_ids: set[int] = set()
        wide_lat_checked_ids: set[int] = set()
        nearest_colliding_range: float = _INF
        los_vetoed_ids: set[int] = set()
        closing_floor_ids: set[int] = set()
        # Superset of los_vetoed_ids: every target barred from engagement entry.
        engage_vetoed_ids: set[int] = set()
        # Confirmed hits that feed the engage aggregates: not vetoed, braking helps.
        engage_eligible_ids: set[int] = set()
        los_veto_memo: dict[int, bool] = {}
        los_miss_memo: dict[int, float | None] = {}

        def los_miss(veh: Vehicle) -> float | None:
            """Measured CBDR miss for one vehicle, computed once per frame."""
            if veh.id not in los_miss_memo:
                los_miss_memo[veh.id] = _los_predicted_miss(
                    self._los_tracks.get(veh.id, ()), now_mono, cal,
                )
            return los_miss_memo[veh.id]

        def los_miss_rate(veh: Vehicle) -> float | None:
            """d(d_miss)/dt over the LOS window; None until span >= 0.2 s."""
            dm = los_miss(veh)
            if dm is None:
                return None
            hist = self._d_miss_hist.get(veh.id)
            if hist is None:
                hist = self._d_miss_hist[veh.id] = deque()
            hist.append((now_mono, dm))
            cutoff = now_mono - cal.los_veto_window_s
            while hist and hist[0][0] < cutoff:
                hist.popleft()
            if len(hist) < 2:
                return None
            t0, m0 = hist[0]
            t1, m1 = hist[-1]
            dt = t1 - t0
            if dt < 0.2:
                return None
            return (m1 - m0) / dt
        vehicle_dicts: list[dict] = []
        ghost_ids: set[int] = set()
        vehicle_arcs: dict[int, list[ArcPath]] = {}
        newly_risky: set[int] = set()

        ego_pitch_rad = math.radians(ego_pitch_deg)
        # ego_pitch_rad is the NEGATED grade and gravity has nothing to cancel
        # against; a pose past the bound is a wreck, not a road (README slope term).
        road_grade = math.tan(-ego_pitch_rad) if math.isfinite(ego_pitch_rad) else 0.0
        if not math.isfinite(road_grade) or abs(road_grade) > MAX_EGO_GRADE:
            road_grade = 0.0
        slope_accel = _GRAVITY_MS2 * math.sin(math.atan(road_grade))
        downhill_offset = max(-slope_accel, 0.0)
        # Demand at which AEB engaging now just stops: the engage test at
        # fraction 1 (README avoidability gate).
        brake_deadline_ms2 = max(0.1, _max_brake_live - downhill_offset) - downhill_offset

        def clearance_of(arcs: list[ArcPath]) -> ClearanceResult | None:
            """Clearance demand against ``arcs`` with this frame's lag and pad."""
            return clearance_required(
                ego_arc, arcs, ego_speed, cal,
                lag_s=(0.0 if engaged_pad_m is not None else load_response_s),
                pad_m=(engaged_pad_m or 0.0),
                front_to_surface=ego_front_to_surface,
                near_horizon_s=dynamic_horizon,
                buffer_m=engaged_buffer_m,
            )

        # Follow-threat flags must be current before the precompute below sizes
        # a braking lead's arc decel from them.
        if run_collision:
            self._update_follow_threats(
                vehicles_eff, ego_arc, ego_x, ego_z,
                ego_fwd_x, ego_fwd_z, now_mono, cal,
            )

        # Precompute per-vehicle collision arcs for vehicles passing range and the skip set.
        # Use vehicles_eff so TMP trailer-as-vehicles inherit tractor speed/acceleration.
        vehicle_collision_data: dict[int, tuple] = {}
        # vid -> (bent target arcs, cross arcs) for targets evaluated on road_set.
        road_ahead: dict[int, tuple] = {}
        max_range_sq = cal.max_range ** 2
        if run_collision:
            for v in vehicles_eff:
                vx, vz = v.position.x, v.position.z
                dx = vx - ego_x
                dz = vz - ego_z
                if dx * dx + dz * dz > max_range_sq:
                    continue
                if v.id in off_surface_ids:
                    continue
                follow_decel = _follow_threat_arc_decel(
                    v.id, self._follow_tracks, self._follow_threat_ids, cal,
                )
                (all_t, cross_pad, cross_list,
                 pc_yaw, pc_aspd, pc_fx, pc_fz, pc_curv,
                 ) = _build_vehicle_collision_data(
                    v, dynamic_horizon, ego_yaw_rad, ego_fwd_x, ego_fwd_z, cal,
                    self._curvature_blender, now_mono,
                    follow_decel_ms2=follow_decel,
                )
                # A mover changing lanes alongside ego runs along its predicted path's shape (README).
                if (v.id in self._learned.target_ids and v.id not in self._latched_threat_ids
                        and not getattr(v, "crash_confirmed", False) and self._road_paths.active
                        and cal.learned_path_enabled and cal.learned_target_paths):
                    shaped = self._learned.target_arcs(v.id, all_t, now_mono)
                    if shaped is not None:
                        all_t = shaped
                        cross_list = [_apply_cross_zone(bt, cross_pad, cal) for bt in all_t]
                # Ahead in ego's lane twice over: along its road path and on the map lane itself,
                # so a car on the shoulder of a bend stays with the plain arcs.
                if road_arc is not None and all_t and road_ahead_in_lane(
                        road_arc, ego_arc, all_t, cal.lane_half_width
                ) and self._road_paths.in_ego_lane(vx, vz, _MAP_LANE_HALF_M):
                    bent_t = self._road_paths.bend_target(
                        v.id, all_t, all_t[0].curvature,
                        (ego_x, ego_z, ego_fwd_x, ego_fwd_z),
                    )
                    road_ahead[v.id] = (
                        bent_t, [_apply_cross_zone(bt, cross_pad, cal) for bt in bent_t],
                    )
                dist_sq = dx * dx + dz * dz
                vehicle_collision_data[v.id] = (
                    all_t, cross_pad, cross_list,
                    dx, dz, dist_sq,
                    pc_yaw, pc_aspd, pc_fx, pc_fz, pc_curv,
                )

        # The road path's braked and escape arcs, built only for a frame that needs them.
        road_set = None
        if road_ahead:
            road_set = (
                road_arc,
                bend_arc(ego_braked_arc, road_arc.kappa_s, road_arc.kappa_k, keep_flat=True)
                if ego_braked_arc is not None else None,
                offset_curvature(road_arc, left_kappa - ego_curvature, parallel_margin_scale=1.0)
                if ego_evasion_left is not None else None,
                offset_curvature(road_arc, right_kappa - ego_curvature, parallel_margin_scale=1.0)
                if ego_evasion_right is not None else None,
            )

        for v in vehicles_eff:
            vx, vz = v.position.x, v.position.z

            # Feed the LOS track regardless of pipeline outcome so veto
            # evidence exists before a target ever produces a hit.
            trk = self._los_tracks.get(v.id)
            if trk is None:
                trk = self._los_tracks[v.id] = deque()
            trk.append((now_mono, vx, vz, ego_x, ego_z))
            los_cutoff = now_mono - cal.los_veto_window_s
            while trk and trk[0][0] < los_cutoff:
                trk.popleft()

            ego_arc, ego_braked_arc, ego_evasion_left, ego_evasion_right = plain_set
            pc = vehicle_collision_data.get(v.id)
            if pc is not None:
                (all_target_arcs, cross_padding, precomputed_cross_arcs,
                 dx, dz, dist_sq,
                 v_yaw_rad, abs_v_speed, veh_fwd_x, veh_fwd_z, v_curvature) = pc
                dist = math.sqrt(dist_sq)
                v_hw = v.size.width / 2.0
                arc_curvature = (
                    all_target_arcs[0].curvature if all_target_arcs else v_curvature
                )
            else:
                dx = vx - ego_x
                dz = vz - ego_z
                dist_sq = dx * dx + dz * dz
                if dist_sq > max_range_sq:
                    continue
                if v.id in off_surface_ids:
                    if v.id in ghost_skip_ids:
                        vehicle_dicts.append(_ghost_vehicle_dict(v))
                        ghost_ids.add(v.id)
                    continue
                dist = math.sqrt(dist_sq)
                v_yaw_rad = (
                    v._smooth_yaw
                    if v._smooth_yaw is not None
                    else math.radians(v.rotation.euler()[1])
                )
                v_hw = v.size.width / 2.0
                abs_v_speed = abs(v.speed)
                v_curvature = _vehicle_curvature_blend(
                    v, abs_v_speed, cal, self._curvature_blender, now_mono,
                )
                veh_fwd_x = -math.sin(v_yaw_rad)
                veh_fwd_z = -math.cos(v_yaw_rad)
                sign = travel_sign(v.speed, cal)
                fwd_dot = sign * (ego_fwd_x * veh_fwd_x + ego_fwd_z * veh_fwd_z)
                arc_curvature = _dampen_turning_curvature(
                    v_curvature, fwd_dot,
                    ego_fwd_x, ego_fwd_z, sign * veh_fwd_x, sign * veh_fwd_z,
                    abs_v_speed, abs_v_speed * dynamic_horizon,
                    cal,
                )
                precomputed_cross_arcs = None
                all_target_arcs = []
                cross_padding = 0.0

            veh_arc = v.get_arc(
                dynamic_horizon,
                arc_start_pctg=cal.arc_start_pctg,
                curvature_override=arc_curvature,
            )
            # get_arc() maps accel_for_arc() internally; build_arc() below does not,
            # so trailers need the same params explicitly or they draw flat.
            dbg_decel, dbg_accel = _accel_to_arc_params(v.accel_for_arc())
            trailer_dicts = []
            trailer_arcs: list[ArcPath] = []
            for tr in v.trailers:
                tr_arc_pos = tr.position
                tr_dict_pos = tr.position
                _, tr_yaw_deg, _ = tr.rotation.euler()
                tr_yaw_rad = math.radians(tr_yaw_deg)
                tr_hw = tr.size.width / 2.0
                tr_is_rev = v.speed < -1e-3
                tr_effective_p = (1.0 - cal.arc_start_pctg) if tr_is_rev else cal.arc_start_pctg
                tr_fwd_x_l = -math.sin(tr_yaw_rad)
                tr_fwd_z_l = -math.cos(tr_yaw_rad)
                tr_body_offset = (tr_effective_p - 0.5) * tr.size.length
                tr_arc = build_arc(
                    tr_arc_pos.x + tr_body_offset * tr_fwd_x_l,
                    tr_arc_pos.z + tr_body_offset * tr_fwd_z_l,
                    tr_yaw_rad,
                    v.speed, arc_curvature, tr_hw, dynamic_horizon,
                    decel=dbg_decel,
                    accel=dbg_accel,
                )
                trailer_arcs.append(tr_arc)
                trailer_dicts.append({
                    "x": tr_dict_pos.x, "z": tr_dict_pos.z,
                    "yaw": tr_yaw_rad,
                    "half_w": tr_hw,
                    "length": tr.size.length,
                    "is_tmp": tr.is_tmp,
                    "speed_kmh": abs(v.speed) * 3.6,
                })

            veh_dict = {
                "vid": v.id,
                "x": vx, "z": vz,
                "yaw": v_yaw_rad,
                "half_w": v_hw,
                "length": v.size.length,
                "is_tmp": v.is_tmp,
                "is_trailer": getattr(v, "is_trailer", False),
                "kinematics_swapped": getattr(v, "_debug_kinematics_swapped", False),
                "speed_kmh": abs(v.speed) * 3.6,
                "trailers": trailer_dicts,
            }

            vehicle_arcs[v.id] = [veh_arc] + trailer_arcs
            if pc is not None and all_target_arcs and isinstance(all_target_arcs[0], BentPath):
                # Draw what AEB evaluates: the bent collision arcs.
                vehicle_arcs[v.id] = list(all_target_arcs)

            if not run_collision:
                vehicle_dicts.append(veh_dict)
                continue

            sight = (lane_sight(self._road_paths, v, v_yaw_rad, travel_sign(v.speed, cal))
                     if lane_bound else None)
            lane_track_s = self._lane_track.step(
                v.id,
                on_ego_track(sight, abs_v_speed >= cal.sweep_pass_max_target_speed,
                             ego_hw + v_hw, cal),
                now_mono,
            )
            lane_clear_s = self._lane_clear.step(
                v.id,
                cal.lane_clear_stationary and abs_v_speed < cal.sweep_pass_max_target_speed
                and ((clear_of_ego_track(
                    sight, ego_hw + v_hw, self._road_paths.lane_ego_right,
                    self._road_paths.lane_drift_right, abs(ego_speed), cal)
                    and lane_drivable(self._road_paths, sight.ahead, abs(ego_speed), cal))
                    or (lane_change and lane_change_clear(
                        self._road_paths, v, v_yaw_rad, ego_hw, abs(ego_speed), cal))),
                now_mono,
            )

            lane_keep_fn = None
            if (cal.lane_keep_enabled and self._road_paths.keep_frame is not None
                    and abs_v_speed >= cal.sweep_pass_max_target_speed):
                lane_keep_fn = partial(
                    keeps_own_lane, self._road_paths, v, v_yaw_rad, travel_sign(v.speed, cal),
                    v_curvature, abs(ego_speed), ego_hw + v_hw, cal)
            follow_fn, follow_s = None, 0.0
            if (cal.target_follow_enabled and self._road_paths.active and all_target_arcs
                    and abs_v_speed >= cal.sweep_pass_max_target_speed):
                following = self._road_paths.target_following(
                    v.id, vx, vz, all_target_arcs[0].curvature, abs_v_speed, cal)
                follow_s = self._target_follow.step(v.id, following, now_mono)
                # Ego on a known lane, not moving across toward the body and not pushed off
                # centre away from it, as a driver evading it is (README target follow).
                keep = self._road_paths.keep_frame
                side = 1.0 if (-dx * ego_fwd_z + dz * ego_fwd_x) > 0.0 else -1.0
                on_lane = (keep is not None and abs(keep[0]) <= cal.lane_track_max_offset_m
                           and abs(keep[3]) <= math.radians(cal.lane_keep_max_ego_heading_deg))
                # A body the map puts in ego's own lane is not one keeping to another.
                in_lane = False
                if on_lane:
                    ksight = lane_sight(self._road_paths, v, v_yaw_rad, travel_sign(v.speed, cal),
                                        keep=True)
                    in_lane = ksight is not None and ksight.reach < cal.lane_half_width
                if (following and on_lane and not in_lane
                        and side * keep[1] <= cal.target_follow_max_ego_drift_ms
                        and -side * keep[0] <= cal.target_follow_max_ego_away_m):
                    follow_fn = partial(self._road_paths.follow_target, v.id, all_target_arcs, cal,
                                        (ego_x, ego_z))

            # On a shared road bend the measured line is bent by both turns (README, bend miss).
            d_miss_bend = None
            v_sign = travel_sign(v.speed, cal)
            if (cal.los_bend_miss_enabled and ego_speed > 1.0 and trk and ego_bend_steady
                    and v_sign * (ego_fwd_x * veh_fwd_x + ego_fwd_z * veh_fwd_z)
                    < cal.near_head_on_dot
                    and cal.los_bend_min_kappa <= min(abs(ego_curvature), abs(v_curvature))
                    and max(abs(ego_curvature), abs(v_curvature)) <= cal.los_bend_max_kappa
                    and shares_bend(ego_curvature, v_curvature, cal)):
                straight = los_miss(v)
                shift = None if straight is None else _los_bend_shift(
                    trk, now_mono, cal, (ego_speed, ego_curvature, ego_fwd_x, ego_fwd_z),
                    (abs_v_speed, v_curvature, v_sign * veh_fwd_x, v_sign * veh_fwd_z))
                if shift is not None:
                    d_miss_bend = max(straight + shift, 0.0)

            # Build FilterContext and run pipeline
            ctx = FilterContext(
                v=v,
                ego_arc=ego_arc,
                ego_braked_arc=ego_braked_arc,
                ego_evasion_left=ego_evasion_left,
                ego_evasion_right=ego_evasion_right,
                ego_x=ego_x, ego_y=ego_y, ego_z=ego_z,
                ego_yaw_rad=ego_yaw_rad,
                ego_speed=ego_speed,
                ego_pitch_rad=ego_pitch_rad,
                ego_curvature=ego_curvature,
                ego_fwd_x=ego_fwd_x,
                ego_fwd_z=ego_fwd_z,
                ego_hw=ego_hw,
                dynamic_horizon=dynamic_horizon,
                cal=cal,
                dx=dx, dz=dz,
                dist_sq=dist_sq, dist=dist,
                v_yaw_rad=v_yaw_rad,
                abs_v_speed=abs_v_speed,
                veh_fwd_x=veh_fwd_x,
                veh_fwd_z=veh_fwd_z,
                v_curvature=v_curvature,
                all_target_arcs=all_target_arcs,
                precomputed_cross_arcs=precomputed_cross_arcs,
                cross_padding=cross_padding,
                latched_threat_ids=self._latched_threat_ids,
                follow_threat_ids=self._follow_threat_ids,
                frame_vehicles=vehicles_eff,
                off_surface_ids=off_surface_ids,
                d_miss=los_miss(v),
                d_miss_rate=los_miss_rate(v),
                d_miss_bend=d_miss_bend,
                v_ground_meas=_los_ground_speed(trk),
                brake_deadline_ms2=brake_deadline_ms2,
                clearance_fn=clearance_of,
                lane_sight=sight,
                lane_track_s=lane_track_s,
                lane_clear_s=lane_clear_s,
                lane_keep_fn=lane_keep_fn,
                follow_fn=follow_fn,
                follow_s=follow_s,
                ego_road_arc=road_arc,
                ego_follow_fn=ego_follow_fn,
                lane_join_s=lane_join_s.get(self._trailer_to_tractor.get(v.id, v.id), 0.0),
            )
            # A road-ahead target keeps today's evaluation whenever today, without the map lane
            # rules, would flag it; the road path only judges what today lets go (README).
            if v.id in road_ahead and not _plain_flags(
                    replace(ctx, lane_track_s=0.0, lane_clear_s=0.0, lane_keep_fn=None,
                            follow_fn=None, lane_join_s=0.0),
                    self._pipeline, cal, plain_set[0]):
                ego_arc, ego_braked_arc, ego_evasion_left, ego_evasion_right = road_set
                all_target_arcs, precomputed_cross_arcs = road_ahead[v.id]
                vehicle_arcs[v.id] = list(all_target_arcs)
                ctx = replace(
                    ctx, ego_arc=ego_arc, ego_braked_arc=ego_braked_arc,
                    ego_evasion_left=ego_evasion_left, ego_evasion_right=ego_evasion_right,
                    all_target_arcs=all_target_arcs, precomputed_cross_arcs=precomputed_cross_arcs,
                )

            suppression_reasons[v.id] = []
            for stage in self._pipeline:
                res = stage.apply(ctx)
                if res.suppressed:
                    suppression_reasons[v.id].append(res)
                    reason = res.reason or ""
                    if reason in ("OppositeLaneFilter", "EgoEvasionFilter",
                                  "OppositeLaneFilterMirrored"):
                        if ctx.head_on:
                            oncoming_evasion_filtered_ids.add(v.id)
                        else:
                            evasion_filtered_ids.add(v.id)
                    elif reason in ("CornerEntryStationaryFilter",
                                  "CornerEntryStationaryFilterMirrored"):
                        oncoming_evasion_filtered_ids.add(v.id)
                    else:
                        suppressed_ids.add(v.id)
                    vehicle_dicts.append(veh_dict)
                    break
            else:
                # No stage suppressed: evaluate collision
                if not all_target_arcs:
                    vehicle_dicts.append(veh_dict)
                    continue

                fwd_dot = ctx.fwd_dot
                head_on = ctx.head_on
                near_head_on = ctx.near_head_on
                lateral_gap = ctx.lateral_gap
                # Clear threat: held dead ahead, driving ego's way or stopped. The hold runs
                # before the collision horizon reaches it (README warn classes).
                stopped = measured_stationary(ctx, cal)
                offset = (_path_offset(ctx) if cal.aeb_warn_clear_class
                          and (ctx.co_directional or stopped) else None)
                if offset is not None and offset <= cal.aeb_warn_clear_band_m:
                    clear_since[v.id] = self._clear_since.get(v.id, now_mono)
                if (offset is not None and offset <= cal.aeb_warn_near_band_m and stopped
                        and (ctx.co_directional or head_on or near_head_on)
                        and not ctx.v.is_tmp and ctx.dist <= cal.aeb_warn_near_max_range_m
                        and abs(ctx.ego_curvature) <= cal.aeb_warn_near_max_kappa):
                    near_since[v.id] = self._near_since.get(v.id, now_mono)
                since = clear_since.get(v.id)
                clear_threat = since is not None and now_mono - since >= cal.aeb_warn_clear_hold_s
                since = near_since.get(v.id)
                near_threat = since is not None and now_mono - since >= cal.aeb_warn_near_hold_s
                warn_lead_s = (cal.aeb_warn_lead_s if clear_threat
                               else cal.aeb_warn_near_lead_s if near_threat else 0.0)

                # Re-derive cross_arcs respecting Fix A via lane classification
                own_lane_for_fix_a = ctx.lane in (Lane.OPPOSITE_OR_OUTER, Lane.OFF_ROAD)
                fix_a_active = ctx.near_head_on and own_lane_for_fix_a
                if fix_a_active:
                    effective_cross_padding = cross_padding * cal.near_head_on_cross_scale
                else:
                    effective_cross_padding = cross_padding

                cross_groups: list[list[ArcPath]] = []
                for arc_idx, base_target_arc in enumerate(all_target_arcs):
                    if fix_a_active or precomputed_cross_arcs is None:
                        group = _apply_cross_zone(
                            base_target_arc, effective_cross_padding, cal,
                        )
                    else:
                        group = precomputed_cross_arcs[arc_idx]
                    cross_groups.append(group)
                padded_target_arcs = [a for g in cross_groups for a in g]

                found_hit = False
                for arc_idx, base_target_arc in enumerate(all_target_arcs):
                    cross_arcs = cross_groups[arc_idx]

                    unbraked_hit = _earliest_hit(
                        ego_arc, cross_arcs, cal.corridor_margin, cal.collision_samples,
                        lateral_gap,
                    )
                    if unbraked_hit is None:
                        continue

                    unbraked_ttc = unbraked_hit[0]
                    colliding_ids.add(v.id)
                    if ctx.lane == Lane.EGO:
                        ego_lane_colliding_ids.add(v.id)
                    aligned = abs(ctx.fwd_dot) >= cal.aeb_certain_fwd_dot
                    # Pose fixes a lane only inside the range an unseen bend
                    # cannot span (README lane confidence range).
                    d_miss_v = ctx.d_miss
                    on_track = cal.lane_track_certain and lane_track_held(ctx, cal)
                    lane_trusted = (
                        ctx.co_directional or dist <= cal.lane_confidence_range_m or on_track
                    )
                    if (ctx.lane == Lane.EGO or on_track) and aligned and lane_trusted:
                        certain_geom_ids.add(v.id)
                    elif head_on and oncoming_closing_into(ctx, cal):
                        # Turn-into-path: shrinking CBDR miss while ego turns.
                        certain_geom_ids.add(v.id)
                    # Co-directional and crash_confirmed skip the oblique window:
                    # neither is the extrapolation-fragile class it exists for.
                    if ((ctx.lane == Lane.EGO or aligned) and lane_trusted
                            or ctx.co_directional
                            or getattr(v, "crash_confirmed", False)
                            or v.id in certain_geom_ids):
                        nearcertain_geom_ids.add(v.id)
                    if (cal.tmp_cross_gate_confirm_s is not None
                            and getattr(ctx, "crossing_released", False)
                            and d_miss_v is not None and d_miss_v <= cal.tmp_cross_gate_confirm_miss_m):
                        crossing_released_ids.add(v.id)
                    if trapped_crosser(ctx, cal):
                        trapped_ids.add(v.id)
                    # Warn classes add latency only (README warn classes). A clear threat
                    # is never oncoming traffic.
                    if (head_on or near_head_on) and not (clear_threat or near_threat):
                        oncoming_colliding_ids.add(v.id)
                    if (cal.aeb_warn_crossers_with_brake and not stopped
                            and abs(ctx.fwd_dot) < cal.aeb_warn_crosser_dot):
                        crosser_colliding_ids.add(v.id)
                    if v.id not in wide_lat_checked_ids:
                        wide_lat_checked_ids.add(v.id)
                        _, warn_d_abs = project_to_ego_arc(
                            ego_arc, ego_x + dx, ego_z + dz,
                        )
                        if warn_d_abs > cal.aeb_warn_wide_lat_m:
                            self._warn_wide_seen[v.id] = now_mono
                        # Sticky: closing across the bar must not hand back the
                        # instant warn this gate was already refusing.
                        seen = self._warn_wide_seen.get(v.id)
                        if (seen is not None
                                and now_mono - seen <= cal.aeb_warn_wide_lat_sticky_s):
                            wide_lat_colliding_ids.add(v.id)
                    nearest_colliding_range = min(nearest_colliding_range, dist)
                    newly_risky.add(v.id)
                    rc = self._risk_confirm.get(v.id)
                    if rc is None:
                        rc = OccupancyConfirm(
                            cal.aeb_confirm_occupancy,
                            cal.aeb_confirm_max_gap_frames,
                            cal.risk_confirm_s,
                        )
                        self._risk_confirm[v.id] = rc
                    rc.window_s = (
                        cal.risk_confirm_oncoming_s if head_on else cal.risk_confirm_s
                    )
                    rc.observe(now_mono, True)
                    if not rc.confirmed(now_mono):
                        continue

                    if unbraked_ttc < best_unbraked_ttc:
                        best_unbraked_ttc = unbraked_ttc
                        best_hit_x = unbraked_hit[1]
                        best_hit_z = unbraked_hit[2]

                    braked_hit = _earliest_hit(
                        ego_braked_arc, cross_arcs,
                        cal.corridor_margin,
                        cal.collision_samples,
                        lateral_gap,
                    )

                    # Closing-speed comparison: vector magnitude of the
                    # closing_speed = world-frame |v_ego - v_target| (README braking_worsens).
                    v_ego_x = ego_speed * ego_fwd_x
                    v_ego_z = ego_speed * ego_fwd_z
                    v_t_x = v.speed * veh_fwd_x
                    v_t_z = v.speed * veh_fwd_z
                    closing_unbraked = math.hypot(v_ego_x - v_t_x, v_ego_z - v_t_z)
                    v_target_along_ego = v_t_x * ego_fwd_x + v_t_z * ego_fwd_z

                    braking_worsens = False
                    if braked_hit is not None:
                        # Faster along ego axis: braking worsens imminent rear-end.
                        if v_target_along_ego > ego_speed:
                            braking_worsens = True
                        else:
                            t_braked = braked_hit[0]
                            v_ego_braked = max(0.0, ego_speed - effective_decel * t_braked)
                            v_egb_x = v_ego_braked * ego_fwd_x
                            v_egb_z = v_ego_braked * ego_fwd_z
                            closing_braked = math.hypot(v_egb_x - v_t_x, v_egb_z - v_t_z)
                            if closing_braked > closing_unbraked + cal.brake_worsens_hysteresis_ms:
                                braking_worsens = True
                    elif (v_target_along_ego > ego_speed
                            and dx * ego_fwd_x + dz * ego_fwd_z < 0.0):
                        # Rear overtaker with no braked hit: adjacent pass, not frontal threat.
                        braking_worsens = True

                    if braking_worsens:
                        braking_worsens_ids.add(v.id)
                        found_hit = True
                        continue

                    ttb = unbraked_ttc

                    # required_decel gap: min(v_rel*ttc, ego travel to hit); see README.
                    hit_dist = math.hypot(
                        unbraked_hit[1] - ego_front_x,
                        unbraked_hit[2] - ego_front_z,
                    )
                    closing_distance_t = min(
                        closing_unbraked * unbraked_ttc, hit_dist,
                    )
                    ego_travel_t = max(hit_dist - ego_front_to_surface, 0.0)
                    codir_cap_t = _codir_required_cap(
                        base_target_arc, fwd_dot, unbraked_ttc,
                        ego_travel_t, closing_unbraked, ego_speed, cal,
                        response_s=load_response_s,
                        response_dist_m=engaged_pad_m,
                        buffer_m=engaged_buffer_m,
                    )

                    # Clearance demand, once per vehicle across its arcs: the
                    # min decel that keeps ego behind every body it occupies with.
                    if cal.clearance_required_enabled:
                        if v.id in clearance_memo:
                            cres = clearance_memo[v.id]
                        else:
                            cres = clearance_of(padded_target_arcs)
                            clearance_memo[v.id] = cres
                            if cres is not None and cres.clears:
                                clearance_clears_ids.add(v.id)
                    else:
                        cres = None

                    if cres is not None:
                        required_t = min(cres.required_ms2, _REQUIRED_CEIL_MS2)
                        pad_rate_t = cres.pad_rate_ms
                    else:
                        # Fail closed: no usable occupancy, keep the old frame.
                        required_t = _required_decel_two_frame(
                            closing_distance_t, closing_unbraked, ego_travel_t,
                            ego_speed, cal, codir_cap_t,
                            response_s=load_response_s,
                            response_dist_m=engaged_pad_m,
                            buffer_m=engaged_buffer_m,
                        )
                        pad_rate_t = closing_unbraked

                    lead_s = warn_lead_s
                    if lead_s <= 0.0 and v.id not in crosser_colliding_ids:
                        lead_s = cal.aeb_warn_other_lead_s
                    if (lead_s > 0.0 and not self._engaged
                            and cal.clearance_required_enabled):
                        if v.id not in lead_memo:
                            lead_memo[v.id] = clearance_required(
                                ego_arc, padded_target_arcs, ego_speed, cal,
                                lag_s=load_response_s + lead_s, pad_m=0.0,
                                front_to_surface=ego_front_to_surface,
                                near_horizon_s=dynamic_horizon,
                            )
                        ahead = lead_memo[v.id]
                        if ahead is not None:
                            ahead_t = min(ahead.required_ms2, _REQUIRED_CEIL_MS2)
                            if warn_lead_s > 0.0:
                                best_required_lead = max(best_required_lead, ahead_t)
                            else:
                                best_required_other = max(best_required_other, ahead_t)
                    if required_t > best_required:
                        best_required = required_t
                        best_required_pad_rate = pad_rate_t
                        best_required_vid = v.id
                        best_clearance = cres
                    if ttb < best_ttb:
                        best_ttb = ttb
                        best_threat_vid = v.id
                        best_hit_x = unbraked_hit[1]
                        best_hit_z = unbraked_hit[2]
                        best_hit_dist = hit_dist
                        best_closing_distance = closing_distance_t
                        best_v_closing = closing_unbraked
                        best_ego_travel = ego_travel_t
                        best_codir_cap = codir_cap_t

                    # LOS-rate veto (engagement entry only): once per vehicle
                    # per frame, memoized across its arcs.
                    vetoed = los_veto_memo.get(v.id)
                    if vetoed is None:
                        vetoed = False
                        # Reversing is manoeuvring: never the head-on bar (README travel frame).
                        min_range, miss_bar = _los_veto_bar(
                            fwd_dot if not ctx.reversing else 0.0,
                            abs_v_speed, ctx.v_curvature, cal,
                        )
                        # crash_confirmed skips LOS veto (README LOS veto).
                        # Turn-into-path: CBDR miss is still large while closing.
                        if (cal.los_veto_enabled
                                and dist >= min_range
                                and not getattr(v, "crash_confirmed", False)
                                and not oncoming_closing_into(ctx, cal)
                                and not self._lane_track_los(ctx, dist, cal)):
                            vetoed = d_miss_v is not None and d_miss_v > miss_bar
                        los_veto_memo[v.id] = vetoed
                        if vetoed:
                            los_vetoed_ids.add(v.id)
                    if not vetoed and _extrapolation_veto(
                            ctx, unbraked_ttc, v_target_along_ego,
                            _any_body_in_ego_lane(
                                ego_arc, all_target_arcs, cal.lane_half_width),
                            cal, d_miss_v):
                        vetoed = True
                    # Comfort floor: below this relative speed the contact is a
                    # nudge and the jolt costs more (README closing-speed floor).
                    if not vetoed and closing_unbraked < cal.aeb_min_closing_ms:
                        vetoed = True
                        closing_floor_ids.add(v.id)
                    if vetoed:
                        engage_vetoed_ids.add(v.id)
                    if not vetoed:
                        engage_eligible_ids.add(v.id)
                        if required_t > best_required_engage:
                            best_required_engage = required_t
                        if ttb < best_ttb_engage:
                            best_ttb_engage = ttb
                            best_closing_distance_engage = closing_distance_t
                            best_v_closing_engage = closing_unbraked
                            best_ego_travel_engage = ego_travel_t
                            best_codir_cap_engage = codir_cap_t
                    found_hit = True

                vehicle_dicts.append(veh_dict)
        ego_arc, ego_braked_arc, ego_evasion_left, ego_evasion_right = plain_set

        for vid in list(self._risk_confirm.keys()):
            if vid in newly_risky:
                continue
            rc = self._risk_confirm[vid]
            rc.observe(now_mono, False)
            if not rc.tracking:
                del self._risk_confirm[vid]
        _active_vids = {v.id for v in vehicles_eff}
        self._curvature_blender.prune(_active_vids)
        self._lane_track.prune(_active_vids)
        self._lane_clear.prune(_active_vids)
        self._target_follow.prune(_active_vids)
        self._lane_join.prune(_active_vids)
        for vid in list(self._los_tracks.keys()):
            if vid not in _active_vids:
                del self._los_tracks[vid]
        for vid in list(self._d_miss_hist.keys()):
            if vid not in _active_vids:
                del self._d_miss_hist[vid]
        for vid in list(self._follow_tracks.keys()):
            if vid not in _active_vids:
                del self._follow_tracks[vid]
                self._follow_hold_until.pop(vid, None)

        time_to_brake = best_ttb if (run_collision and best_ttb < _INF) else _INF
        display_ttc = best_unbraked_ttc

        capacity_estimate = _max_brake_live
        effective_max_decel = max(
            0.1, cal.ego_decel_frac * capacity_estimate - downhill_offset,
        )
        # Entry base: ego_decel_frac is a margin on the command, and folding it
        # in here hedged twice (README engagement thresholds).
        capability_decel = max(0.1, capacity_estimate - downhill_offset)

        # Per-target demands are aggregated by max in the collision loop, so the
        # most demanding threat drives the command, not the soonest one.
        required_decel = best_required if run_collision else 0.0

        # Slope modifies a threat-derived demand, it never sources one: gravity
        # alone must not warn or feed FF (README warn/FF contract).
        threat_present = required_decel > 0.0
        effective_required = required_decel + downhill_offset

        # The engage fraction is a hedge against uncertain geometry. Aligned
        # in-lane traffic needs no hedge (README geometry-graded engage).
        certain_engage = any(
            vid in certain_geom_ids and vid not in engage_vetoed_ids
            for vid in colliding_ids
        )
        engage_threshold = capability_decel * (
            cal.aeb_engage_frac_certain if certain_engage else cal.aeb_engage_frac
        )
        disarm_threshold = cal.aeb_disarm_frac * effective_max_decel
        warn_threshold = cal.aeb_warn_frac * effective_max_decel

        ego_kmh_abs = abs(ego_speed) * 3.6
        aeb_speed_ok = ego_kmh_abs >= cal.aeb_min_engage_speed_kmh
        # Warn/FF and new engagements require ego above the speed floor so
        # cross-traffic driving into a stopped truck does not trigger AEB.
        # An event already latched while moving may continue to completion.
        aeb_outputs_ok = aeb_speed_ok or self._engaged

        # brake_ttb + response window: TTB slam headroom for actuator lag (README).
        brake_ttb_active = (
            run_collision
            and time_to_brake < cal.brake_ttb + cal.brake_response_window_s
        )

        # Geometry latch while colliding unbraked ttc inside disarm_hold_ttc_s.
        geom_threat_latched = (
            run_collision
            and best_unbraked_ttc < cal.disarm_hold_ttc_s
            and bool(colliding_ids)
        )

        # Latch lifetime (README latched-threat): a hit refreshes it; otherwise it lasts
        # while the target can still steer into ego's lane, and never past latched_max_s.
        active_veh = {v.id: v for v in vehicles_eff}
        for vid in list(self._latched_threat_ids):
            pc = vehicle_collision_data.get(vid) if vid in active_veh else None
            if pc is None:
                self._release_latched(vid)
                continue
            if vid in colliding_ids:
                self._latched_hit_mono[vid] = now_mono
                self._latched_scope_ok_mono[vid] = now_mono
                continue
            last_hit = self._latched_hit_mono.setdefault(vid, now_mono)
            if now_mono - last_hit > cal.latched_max_s:
                self._release_latched(vid)
                continue
            s_along, d_abs = project_to_ego_arc(
                ego_arc, ego_x + pc[3], ego_z + pc[4],
            )
            if s_along > 0.0 and d_abs <= cal.latched_steer_in_half_width_m:
                self._latched_scope_ok_mono[vid] = now_mono
            else:
                last_ok = self._latched_scope_ok_mono.setdefault(vid, now_mono)
                if now_mono - last_ok > cal.latched_scope_release_s:
                    self._release_latched(vid)

        # Engagement entry evaluates only LOS-eligible targets. When no veto
        # fired this frame these equal the full aggregates and behaviour is
        # identical to the unvetoed pipeline.
        required_decel_engage = best_required_engage if run_collision else 0.0
        effective_required_engage = required_decel_engage + downhill_offset
        brake_ttb_engage_active = (
            run_collision
            and best_ttb_engage < cal.brake_ttb + cal.brake_response_window_s
        )
        # Tiered engage confirm window and the instant paths: TTB slam, certain
        # geometry, latched (README tiered entry).
        if any(vid in nearcertain_geom_ids for vid in colliding_ids):
            confirm_window_s = cal.aeb_engage_confirm_s
        elif any(vid in crossing_released_ids for vid in colliding_ids):
            confirm_window_s = cal.tmp_cross_gate_confirm_s
        elif any(vid in trapped_ids for vid in colliding_ids):
            confirm_window_s = cal.trapped_crosser_confirm_s
        else:
            confirm_window_s = cal.aeb_engage_confirm_oblique_s
        instant_engage = (
            brake_ttb_engage_active
            or any(vid in certain_geom_ids and vid not in engage_vetoed_ids
                   for vid in colliding_ids)
            or any(vid in self._latched_threat_ids for vid in colliding_ids)
        )

        # A stopped ego cannot be saved by braking, so a geometry or TTB hold at standstill
        # (bodies alongside, t=0 capsule hits) is released after a short dwell (README).
        if self._engaged and ego_kmh_abs < cal.aeb_standstill_release_kmh:
            if self._standstill_since is None:
                self._standstill_since = now_mono
        else:
            self._standstill_since = None
        standstill_release = (
            self._engaged
            and self._standstill_since is not None
            and now_mono - self._standstill_since >= cal.aeb_standstill_release_s
        )

        if self._engaged:
            if standstill_release:
                logger.info("AEB released: ego is at a standstill")
                self._engaged = False
                self._engage_pad_dist_m = None
                self._engage_buffer_m = None
                self._standstill_since = None
                for vid in list(self._latched_threat_ids):
                    self._release_latched(vid)
            elif (effective_required < disarm_threshold
                    and not brake_ttb_active
                    and not geom_threat_latched):
                self._engaged = False
                self._engage_pad_dist_m = None
                self._engage_buffer_m = None
            self._engage_confirm.reset()
        else:
            # New engagements are gated by |ego_speed|: below the threshold
            # the truck is essentially crawling, the user has authority
            qualified = (run_collision
                         and aeb_speed_ok
                         and ((required_decel_engage > 0.0
                               and effective_required_engage >= engage_threshold)
                              or brake_ttb_engage_active))
            self._engage_confirm.window_s = confirm_window_s
            self._engage_confirm.observe(now_mono, qualified)
            if qualified:
                if instant_engage or self._engage_confirm.confirmed(now_mono):
                    self._engaged = True
                    # Certain in-lane geometry, a latched or a crashed target brakes in full at once.
                    sure = (certain_engage
                            or any(vid in self._latched_threat_ids for vid in colliding_ids)
                            or any(getattr(active_veh.get(vid), "crash_confirmed", False)
                                   for vid in colliding_ids))
                    self._soft_until = now_mono + (0.0 if sure else cal.aeb_soft_stage_s)
                    # Latch the build-up reserve on the rate the binding
                    # constraint actually closes at (README section 7).
                    pad_rate = (best_required_pad_rate if best_required_vid is not None
                                else best_v_closing)
                    if 0.0 < pad_rate < _INF:
                        self._engage_pad_dist_m = _response_dist(
                            pad_rate, cal, load_response_s,
                        )
                        self._engage_pad_at_mono = now_mono
                    self._engage_buffer_m = (stop_buffer_m(pad_rate, cal)
                                             if 0.0 <= pad_rate < _INF else None)

        # The entry test with the demand bar taken out: filtering alone would let AEB
        # brake here. Gates the FF assist only, never engagement; corpus scoring reads it (README).
        geom_qualified = run_collision and aeb_speed_ok and bool(engage_eligible_ids)
        self._geom_confirm.window_s = confirm_window_s
        self._geom_confirm.observe(now_mono, geom_qualified)
        geom_engage = geom_qualified and (
            instant_engage or self._geom_confirm.confirmed(now_mono)
        )

        # Promote every currently-colliding target into the latched set so later
        # frames keep it in the pipeline; its lifetime starts at this hit.
        if self._engaged and run_collision and colliding_ids:
            self._latched_threat_ids.update(colliding_ids)
            for vid in colliding_ids:
                self._latched_scope_ok_mono.setdefault(vid, now_mono)
                self._latched_hit_mono[vid] = now_mono

        # The soft stage clips the published target, FF floor and demand alike (the pedal controller
        # brakes in full on any of them); the internal target runs on unclipped (README two-stage entry).
        soft_stage = self._engaged and now_mono < self._soft_until
        soft_cap = cal.aeb_soft_stage_frac * capability_decel
        if self._engaged:
            if brake_ttb_active:
                target_raw = effective_max_decel
            else:
                target_raw = max(0.0, min(effective_required, effective_max_decel))
        else:
            target_raw = 0.0

        if self._prev_loop_mono is None:
            dt_loop = self.loop_interval
        else:
            dt_loop = max(1e-3, min(0.5, now_mono - self._prev_loop_mono))
        self._prev_loop_mono = now_mono

        delta = target_raw - self._published_target_ms2
        time_since_change = now_mono - self._last_target_change_mono
        if self._published_target_ms2 <= 1e-6 and target_raw > 0.0:
            # Engagement edge: step straight to the requirement. Ramping from zero
            # costs the whole build-up window and leaves metres of gap unspent.
            target_published = target_raw
            self._last_target_change_mono = now_mono
        elif (abs(delta) < cal.aeb_target_deadband_ms2
                and time_since_change < cal.aeb_target_refresh_min_s):
            target_published = self._published_target_ms2
        else:
            rate = (
                cal.aeb_target_rate_engaged_ms3 if self._engaged
                else cal.aeb_target_rate_ms3
            )
            slew_limit = rate * dt_loop
            step = max(-slew_limit, min(slew_limit, delta))
            target_published = self._published_target_ms2 + step
            target_published = max(0.0, target_published)
            if abs(target_published - self._published_target_ms2) > 1e-6:
                self._last_target_change_mono = now_mono
        self._published_target_ms2 = target_published
        target_out = min(target_published, soft_cap) if soft_stage else target_published

        aeb_ff_decel = 0.0
        if run_collision and effective_max_decel > 0.1 and aeb_outputs_ok:
            if self._engaged:
                if brake_ttb_active:
                    aeb_ff_decel = effective_max_decel
                elif threat_present:
                    aeb_ff_decel = min(effective_required, effective_max_decel)
            elif geom_engage:
                # Not engaged: only what engagement's own filters confirm, and only a
                # demand worth assisting (README pedal authority).
                if brake_ttb_engage_active:
                    aeb_ff_decel = effective_max_decel
                elif (required_decel_engage > 0.0
                        and effective_required_engage
                        >= cal.aeb_ff_min_frac * effective_max_decel):
                    aeb_ff_decel = min(effective_required_engage, effective_max_decel)
        if soft_stage:
            aeb_ff_decel = min(aeb_ff_decel, soft_cap)

        warn_by_decel = (
            run_collision
            and aeb_outputs_ok
            and threat_present
            and effective_required >= warn_threshold
        )
        warn_by_ttb = (
            run_collision and aeb_outputs_ok and time_to_brake < cal.warn_ttb
        )
        # AEB would have to brake for a clear in-lane threat within aeb_warn_lead_s.
        warn_by_lead = (
            run_collision
            and aeb_outputs_ok
            and threat_present
            and best_required_lead + downhill_offset >= engage_threshold
        )
        # Complicated scenes: the same test with a shorter lead and the usual windows.
        warn_by_other = (
            run_collision
            and aeb_outputs_ok
            and threat_present
            and best_required_other + downhill_offset >= engage_threshold
        )
        warn_raw = bool(warn_by_decel or warn_by_ttb or warn_by_lead or warn_by_other)
        # A beep about something this far out is not actionable, only noise.
        if (warn_raw and not warn_by_lead
                and nearest_colliding_range > cal.aeb_warn_max_range_m):
            warn_raw = False

        # Oblique warn occupancy gate; instant paths unchanged (README warn persistence).
        # Windows are refreshed per frame so a candidate calibration can move them.
        self._warn_confirm.window_s = cal.aeb_warn_confirm_oblique_s
        self._warn_confirm.observe(now_mono, warn_raw)

        # Every colliding target vetoed out of engagement and out of ego's lane
        # is the extrapolation-phantom class: warn waits on a longer window.
        warn_vetoed_only = bool(colliding_ids) and all(
            vid in engage_vetoed_ids and vid not in ego_lane_colliding_ids
            for vid in colliding_ids
        )
        self._warn_vetoed_confirm.window_s = cal.aeb_warn_confirm_vetoed_s
        self._warn_vetoed_confirm.observe(now_mono, warn_raw and warn_vetoed_only)

        # Two more phantom-beep classes: every colliding target oncoming, or
        # every one a full lane off the ego arc. Both gate latency, not silence.
        self._clear_since = clear_since
        self._near_since = near_since
        warn_oncoming_only = bool(colliding_ids) and colliding_ids <= oncoming_colliding_ids
        self._warn_oncoming_confirm.window_s = cal.aeb_warn_confirm_oncoming_s
        self._warn_oncoming_confirm.observe(now_mono, warn_raw and warn_oncoming_only)

        warn_wide_lat_only = bool(colliding_ids) and colliding_ids <= wide_lat_colliding_ids
        self._warn_wide_lat_confirm.window_s = cal.aeb_warn_confirm_wide_lat_s
        self._warn_wide_lat_confirm.observe(now_mono, warn_raw and warn_wide_lat_only)

        self._warn_instant_confirm.window_s = cal.aeb_warn_instant_min_s
        self._warn_instant_confirm.observe(now_mono, warn_raw)
        for _vid, _seen in list(self._warn_wide_seen.items()):
            if now_mono - _seen > cal.aeb_warn_wide_lat_sticky_s:
                del self._warn_wide_seen[_vid]

        if warn_raw:
            warn_latched = any(
                vid in self._latched_threat_ids for vid in colliding_ids
            )
            # The TTB slam assumes an in-path target; off-arc sets lose it.
            warn_ttb_hard = brake_ttb_active and not (
                cal.aeb_warn_ttb_needs_narrow and warn_wide_lat_only
            )
            warn_hard = bool(self._engaged or warn_ttb_hard or warn_latched)
            warn_instant = warn_hard or (
                (warn_by_lead or any(vid in nearcertain_geom_ids for vid in colliding_ids))
                and self._warn_instant_confirm.confirmed(now_mono)
            )
            aeb_warn = warn_instant or self._warn_confirm.confirmed(now_mono)
            if aeb_warn and not warn_hard:
                if warn_vetoed_only and not self._warn_vetoed_confirm.confirmed(now_mono):
                    aeb_warn = False
                if (aeb_warn and warn_oncoming_only
                        and not self._warn_oncoming_confirm.confirmed(now_mono)):
                    aeb_warn = False
                if (aeb_warn and warn_wide_lat_only
                        and not self._warn_wide_lat_confirm.confirmed(now_mono)):
                    aeb_warn = False
                # Moving crossers turn at the last second: their cue starts with the brake.
                if aeb_warn and colliding_ids and colliding_ids <= crosser_colliding_ids:
                    aeb_warn = False
        else:
            aeb_warn = False


        user_braking_now = self._read_user_braking()
        # Shares the engage base so any engagement still warns while the driver
        # brakes: aeb_warn_near_full_frac must stay equal to it (TUNING.md).
        near_full_target = (
            capability_decel > 0.1
            and effective_required >= cal.aeb_warn_near_full_frac * capability_decel
        )
        # Suppression must outlive the state hold below, which re-asserts warn
        # on a held WARN/BRAKE and would otherwise undo it for up to 0.3 s.
        warn_suppressed = bool(user_braking_now and not near_full_target)
        if warn_suppressed:
            aeb_warn = False

        aeb_brake = bool(self._engaged and target_out > 0.0)

        if aeb_brake:
            new_state = AEBState.BRAKE
        elif aeb_warn:
            new_state = AEBState.WARN
        else:
            new_state = AEBState.STANDBY

        if self._engaged and not self._was_engaged:
            self._engaged_since = now_mono
            self._brake_release_until = _INF
        elif self._was_engaged and not self._engaged:
            self._brake_release_until = release_hold_end(now_mono, self._engaged_since, cal)
            self._engaged_since = None
        self._was_engaged = self._engaged
        brake_released = (self._prev_state == AEBState.BRAKE
                          and now_mono >= self._brake_release_until)

        if (self._prev_state.value > new_state.value and now_mono < self._state_hold_until
                and not brake_released):
            new_state = self._prev_state
            if new_state == AEBState.BRAKE:
                aeb_brake = True
                aeb_warn = not warn_suppressed
            elif new_state == AEBState.WARN:
                aeb_warn = not warn_suppressed
        if new_state != self._prev_state:
            self._state_hold_until = now_mono + 0.3

        self._prev_state = new_state

        if aeb_brake:
            if self._brake_span_start_mono is None:
                self._brake_span_start_mono = now_mono
            elif (not self._brake_popup_fired
                    and now_mono - self._brake_span_start_mono >= _BRAKE_POPUP_MIN_DURATION_S
                    and abs(ego_speed) <= _BRAKE_POPUP_STOPPED_SPEED_MS):
                # Imported lazily: keeps this module (and the AEB tests) Qt-free.
                from ui.popup.popup_window import PopupWindow
                PopupWindow.emit(
                    "AEB intervention",
                    "Automatic Emergency Braking intervention",
                    "n",
                )
                self._brake_popup_fired = True
        else:
            self._brake_span_start_mono = None
            self._brake_popup_fired = False

        realized_decel = 0.0
        try:
            st = registry.get_thread("sending_thread")
            if st is not None and st.is_alive():
                with st.data._lock:
                    realized_decel = float(
                        getattr(st.data, "decel_measured_lead_ms2",
                                st.data.decel_measured_ms2)
                    )
        except (KeyError, AttributeError):
            pass

        snap = AEBSnapshot(
            ego_x=ego_x, ego_z=ego_z, ego_yaw=ego_yaw_rad,
            ego_speed=ego_speed, ego_half_w=ego_hw, ego_half_l=ego_half_l,
            ego_front_m=geometry.front_m, ego_rear_m=geometry.rear_m,
            ego_arc=ego_arc, ego_braked_arc=ego_braked_arc,
            ego_road_arc=road_arc,
            ego_has_trailer=ego_has_trailer,
            vehicles=vehicle_dicts, vehicle_arcs=vehicle_arcs,
            colliding_ids=colliding_ids, suppressed_ids=suppressed_ids,
            braking_worsens_ids=braking_worsens_ids,
            evasion_filtered_ids=evasion_filtered_ids,
            oncoming_evasion_filtered_ids=oncoming_evasion_filtered_ids,
            los_vetoed_ids=los_vetoed_ids,
            closing_floor_ids=closing_floor_ids,
            engage_vetoed_ids=engage_vetoed_ids,
            geom_engage=geom_engage,
            engage_eligible_ids=engage_eligible_ids,
            ghost_ids=ghost_ids,
            clearance_required_ms2=(
                min(best_clearance.required_ms2, _REQUIRED_CEIL_MS2)
                if best_clearance is not None else 0.0),
            clearance_v_pass_ms=(
                best_clearance.v_pass_ms if best_clearance is not None else 0.0),
            clearance_t_bind_s=(
                best_clearance.t_bind_s if best_clearance is not None else 0.0),
            clearance_clears_ids=clearance_clears_ids,
            aeb_state=new_state, time_to_collision=display_ttc,
            time_to_brake=time_to_brake,
            hit_x=best_hit_x, hit_z=best_hit_z,
            evasion_left_arc=ego_evasion_left,
            evasion_right_arc=ego_evasion_right,
            suppression_reasons=suppression_reasons,
            tmp_traffic_session=tmp_traffic_session,
            ego_kappa_steer=ego_path.kappa_steer,
            ego_kappa_meas=ego_path.kappa_meas,
            ego_steer_gain=ego_path.gain,
            ego_path_saturated=ego_path.saturated,
        )

        self._hmi_stopped = _hmi_stopped_step(
            aeb_warn or aeb_brake, ego_speed, self._hmi_stopped,
            cal.aeb_min_engage_speed_kmh / 3.6,
        )
        hmi_live = not self._hmi_stopped
        action, self._hmi_sound_prev = _hmi_sound_step(
            aeb_warn and hmi_live, aeb_brake and hmi_live, self._hmi_sound_prev,
        )
        if action == "start":
            self._sound_handler.start_warning(braking=aeb_brake)
        elif action == "stop":
            self._sound_handler.stop_warning()
        self._hmi_cue_until = _hmi_cue_until(action, now_mono, self._hmi_cue_until)

        with self.data._lock:
            self.data.AEB_warn = aeb_warn
            self.data.AEB_brake = aeb_brake
            self.data.AEB_cue = now_mono < self._hmi_cue_until
            self.data.time_to_brake = time_to_brake
            self.data.em_stop_requested = aeb_brake
            self.data.AEB_target_decel_ms2 = target_out
            self.data.AEB_ff_decel_ms2 = aeb_ff_decel
            self.data.AEB_required_decel_ms2 = (
                min(effective_required, soft_cap) if soft_stage else effective_required)
            self.data.AEB_effective_max_decel_ms2 = effective_max_decel
            self.data.AEB_realized_decel_ms2 = realized_decel
            self.data.snapshot = snap
        self._last_snapshot = snap

        self._capture_aeb_tick(
            now_mono, radar_t_mono, aeb_active, snap,
            _max_brake_live, effective_required, effective_max_decel,
            target_out, aeb_ff_decel, aeb_warn, aeb_brake, new_state,
            tmp_traffic_session,
        )

        if Settings.debug and run_collision and (
            self._engaged or bool(colliding_ids) or required_decel > 0.5
        ):
            self._log_gap_debug(
                now_mono=now_mono,
                cal=cal,
                ego_x=ego_x,
                ego_z=ego_z,
                ego_yaw_rad=ego_yaw_rad,
                ego_speed=ego_speed,
                ego_hw=ego_hw,
                ego_half_l=ego_half_l,
                ego_front_m=geometry.front_m,
                ego_rear_m=geometry.rear_m,
                ego_cap_fwd=ego_cap_fwd,
                ego_cap_back=ego_cap_back,
                ego_front_to_surface=ego_front_to_surface,
                ego_arc=ego_arc,
                vehicles_eff=vehicles_eff,
                vehicle_collision_data=vehicle_collision_data,
                best_threat_vid=best_threat_vid,
                best_ttb=best_ttb,
                best_unbraked_ttc=best_unbraked_ttc,
                best_closing_distance=best_closing_distance,
                best_v_closing=best_v_closing,
                best_ego_travel=best_ego_travel,
                best_hit_dist=best_hit_dist,
                best_codir_cap=best_codir_cap,
                required_decel=required_decel,
                required_decel_engage=required_decel_engage,
                effective_required=effective_required,
                effective_required_engage=effective_required_engage,
                engage_threshold=engage_threshold,
                effective_max_decel=effective_max_decel,
                brake_ttb_active=brake_ttb_active,
                brake_ttb_engage_active=brake_ttb_engage_active,
                certain_engage=certain_engage,
                geom_threat_latched=geom_threat_latched,
                target_raw=target_raw,
                target_published=target_out,
                colliding_ids=colliding_ids,
                response_s=load_response_s,
                clearance=best_clearance,
                clearance_vid=best_required_vid,
            )

    def _release_latched(self, vid: int) -> None:
        self._latched_threat_ids.discard(vid)
        self._latched_scope_ok_mono.pop(vid, None)
        self._latched_hit_mono.pop(vid, None)

    def _log_gap_debug(self, **kwargs) -> None:
        """Guarded wrapper: a debug dump must never kill the AEB loop."""
        try:
            self._log_gap_debug_impl(**kwargs)
        except Exception:
            logger.exception("gap debug dump failed (debug output only)")

    def _log_gap_debug_impl(
        self,
        *,
        now_mono: float,
        cal: AEBCalibration,
        ego_x: float,
        ego_z: float,
        ego_yaw_rad: float,
        ego_speed: float,
        ego_hw: float,
        ego_half_l: float,
        ego_cap_fwd: float,
        ego_cap_back: float,
        ego_front_to_surface: float,
        ego_front_m: float | None = None,
        ego_rear_m: float | None = None,
        ego_arc: ArcPath,
        vehicles_eff: list[Vehicle],
        vehicle_collision_data: dict,
        best_threat_vid: int | None,
        best_ttb: float,
        best_unbraked_ttc: float,
        best_closing_distance: float,
        best_v_closing: float,
        best_ego_travel: float,
        best_hit_dist: float,
        best_codir_cap: float,
        required_decel: float,
        required_decel_engage: float,
        effective_required: float,
        effective_required_engage: float,
        engage_threshold: float,
        effective_max_decel: float,
        brake_ttb_active: bool,
        brake_ttb_engage_active: bool,
        certain_engage: bool,
        geom_threat_latched: bool,
        target_raw: float,
        target_published: float,
        colliding_ids: set[int],
        response_s: float,
        clearance: ClearanceResult | None = None,
        clearance_vid: int | None = None,
    ) -> None:
        """INFO dump of why AEB thinks a stop gap remains (debug mode only)."""
        engage_edge = self._engaged and not self._gap_debug_was_engaged
        self._gap_debug_was_engaged = self._engaged
        if not engage_edge and (now_mono - self._gap_debug_last_mono) < 0.5:
            return
        self._gap_debug_last_mono = now_mono

        abs_v = abs(ego_speed)
        resp = abs(best_v_closing) * response_s
        buffer = stop_buffer_m(abs(best_v_closing), cal)
        d_rel = best_closing_distance - buffer - resp
        d_ego = best_ego_travel - buffer - abs_v * response_s
        ttb_slam_s = cal.brake_ttb + cal.brake_response_window_s
        slam_ttb_reach_m = abs_v * ttb_slam_s

        body_lines: list[str] = []
        if best_threat_vid is not None:
            threat = next((v for v in vehicles_eff if v.id == best_threat_vid), None)
            arcs = None
            pc = vehicle_collision_data.get(best_threat_vid)
            if pc is not None:
                arcs = pc[0]
            if threat is not None and arcs:
                # OBB face gap in ego frame (+rz ahead, +rx left); same as debug radar.
                c, s = math.cos(-ego_yaw_rad), math.sin(-ego_yaw_rad)

                def _w2e(wx: float, wz: float) -> tuple[float, float]:
                    dx = wx - ego_x
                    dz = wz - ego_z
                    return (-dx) * c - dz * s, (-dx) * s + dz * c

                corners = [_w2e(cx, cz) for cx, cz in threat.get_corners()]
                min_rz = min(rz for _, rz in corners)
                max_rz = max(rz for _, rz in corners)
                min_rx = min(rx for rx, _ in corners)
                max_rx = max(rx for rx, _ in corners)
                face_ahead = min_rz - (ego_front_m if ego_front_m is not None else ego_half_l)
                face_behind = -max_rz - (ego_rear_m if ego_rear_m is not None else ego_half_l)
                # Right-of-ego face: negative rx in this frame.
                face_right = -max_rx - ego_hw if max_rx < 0.0 else None

                tgt = arcs[0]
                dsq = pair_body_dist_sq(ego_arc, tgt, 0.0)
                body_sep = math.sqrt(max(dsq, 0.0))
                cosd = abs(
                    ego_arc.fwd_x * tgt.fwd_x + ego_arc.fwd_z * tgt.fwd_z
                )
                sind = math.sqrt(max(0.0, 1.0 - cosd * cosd))
                pms = min(
                    getattr(ego_arc, "parallel_margin_scale", 1.0),
                    getattr(tgt, "parallel_margin_scale", 1.0),
                )
                hw_sum = ego_arc.half_width + tgt.half_width
                thr = hw_sum + cal.corridor_margin * (pms + (1.0 - pms) * sind)
                body_clearance = body_sep - thr
                body_lines = [
                    f"threat id={best_threat_vid} L={threat.size.length:.2f} "
                    f"W={threat.size.width:.2f} trailer={threat.is_trailer} "
                    f"parked={threat.is_parked}",
                    f"obb face_ahead(bumper gap est)={face_ahead:+.3f}m "
                    f"face_behind={face_behind:+.3f}m "
                    f"rx=[{min_rx:+.2f},{max_rx:+.2f}] "
                    f"rz=[{min_rz:+.2f},{max_rz:+.2f}]",
                    (
                        f"obb face_right={face_right:+.3f}m"
                        if face_right is not None else "obb face_right=n/a"
                    ),
                    f"capsule t=0 body_sep={body_sep:.3f}m thr={thr:.3f}m "
                    f"(hw_sum={hw_sum:.3f} margin={cal.corridor_margin:.3f} "
                    f"pms={pms:.2f} sind={sind:.2f}) clearance={body_clearance:+.3f}m "
                    f"(<0 = already overlapping corridor)",
                    f"ego capsule fwd/back={ego_cap_fwd:.3f}/{ego_cap_back:.3f} "
                    f"_cap={ego_arc._cap_fwd:.3f}/{ego_arc._cap_back:.3f} "
                    f"hw={ego_arc.half_width:.3f}",
                    f"tgt capsule fwd/back={tgt.fwd_len:.3f}/{tgt.back_len:.3f} "
                    f"_cap={tgt._cap_fwd:.3f}/{tgt._cap_back:.3f} "
                    f"hw={tgt.half_width:.3f}",
                ]

        engage_why = []
        if brake_ttb_engage_active:
            engage_why.append("brake_ttb_slam")
        if effective_required_engage >= engage_threshold:
            engage_why.append("required_decel")
        if geom_threat_latched:
            engage_why.append("geom_latch")
        if not engage_why:
            engage_why.append("none")

        logger.info(
            "AEB gap debug: engaged=%s edge=%s speed=%.1fkm/h colliding=%s\n"
            "  cal stop_buffer=%.3f response_s=%.3f corridor_margin=%.3f "
            "parallel_scale=%.2f slam_ttb=%.2fs reach@v slam=%.2fm\n"
            "  closing_dist=%.3f hit_dist=%.3f ego_travel=%.3f "
            "ego_front_to_surface=%.3f (cap_fwd) v_close=%.2f\n"
            "  d_rel=%.3f d_ego=%.3f resp_term=%.3f codir_cap=%.2f\n"
            "  clearance vid=%s req=%.2f s_bind=%.2f t_bind=%.2f "
            "v_pass=%.2f clears=%s n=%d\n"
            "  ttc=%.3f ttb=%.3f req=%.2f req_engage=%.2f "
            "eff_req=%.2f thr_engage=%.2f max=%.2f\n"
            "  flags slam=%s slam_eng=%s certain=%s "
            "why=%s raw=%.2f pub=%.2f\n"
            "  %s",
            self._engaged,
            engage_edge,
            abs_v * 3.6,
            sorted(colliding_ids)[:8],
            cal.stop_buffer,
            response_s,
            cal.corridor_margin,
            cal.capsule_parallel_margin_scale,
            ttb_slam_s,
            slam_ttb_reach_m,
            best_closing_distance if best_closing_distance < _INF else -1.0,
            best_hit_dist if best_hit_dist < _INF else -1.0,
            best_ego_travel if best_ego_travel < _INF else -1.0,
            ego_front_to_surface,
            best_v_closing,
            d_rel,
            d_ego,
            resp,
            best_codir_cap if best_codir_cap < _INF else -1.0,
            clearance_vid if clearance_vid is not None else -1,
            min(clearance.required_ms2, _REQUIRED_CEIL_MS2) if clearance else -1.0,
            clearance.s_bind_m if clearance else -1.0,
            clearance.t_bind_s if clearance else -1.0,
            clearance.v_pass_ms if clearance else -1.0,
            clearance.clears if clearance else False,
            clearance.n_samples if clearance else 0,
            best_unbraked_ttc if best_unbraked_ttc < _INF else -1.0,
            best_ttb if best_ttb < _INF else -1.0,
            required_decel,
            required_decel_engage,
            effective_required,
            engage_threshold,
            effective_max_decel,
            brake_ttb_active,
            brake_ttb_engage_active,
            certain_engage,
            "+".join(engage_why),
            target_raw,
            target_published,
            ("\n  ".join(body_lines) if body_lines else "threat body: n/a"),
        )

    def teardown(self) -> None:
        if self._scene_worker is not None:
            self._scene_worker.close()
            self._scene_worker = None
        self._hmi_sound_prev = False
        self._hmi_cue_until = float("-inf")
        self._hmi_stopped = False
        self._sound_handler.cleanup()
        if self._radar_visualizer is not None:
            try:
                self._radar_visualizer.stop()
            except Exception:
                pass
        self._engaged = False
        self._engage_pad_dist_m = None
        self._engage_buffer_m = None
        self._standstill_since = None
        self._engage_confirm.reset()
        self._warn_confirm.reset()
        self._warn_vetoed_confirm.reset()
        self._warn_oncoming_confirm.reset()
        self._warn_wide_lat_confirm.reset()
        self._warn_instant_confirm.reset()
        self._warn_wide_seen.clear()
        self._clear_since.clear()
        self._near_since.clear()
        self._risk_confirm.clear()
        self._published_target_ms2 = 0.0
        self._last_target_change_mono = 0.0
        self._prev_loop_mono = None
        self._latched_threat_ids.clear()
        self._latched_scope_ok_mono.clear()
        self._latched_hit_mono.clear()
        self._overlap_ghosts.clear()
        self._gap_debug_last_mono = 0.0
        self._gap_debug_was_engaged = False
        self._follow_tracks.clear()
        self._follow_hold_until.clear()
        self._follow_threat_ids = set()
        self._capture_prev_state = AEBState.STANDBY
        self._prev_ego_speed_capture_ms = None
        self._brake_span_start_mono = None
        self._brake_popup_fired = False
        self._was_engaged = False
        self._engaged_since = None
        self._brake_release_until = _INF
        self._soft_until = -_INF
        self._curvature_blender.prune(set())
        self._trailer_to_tractor.clear()
        self._lane_join.clear()
        self._lane_join_last = (-1e9, {})
        self._los_tracks.clear()
        self._d_miss_hist.clear()
        self._bend_kappa_hist.clear()
        with self.data._lock:
            self.data.AEB_warn = False
            self.data.AEB_brake = False
            self.data.AEB_cue = False
            self.data.time_to_brake = _INF
            self.data.em_stop_requested = False
            self.data.AEB_target_decel_ms2 = 0.0
            self.data.AEB_ff_decel_ms2 = 0.0
            self.data.AEB_required_decel_ms2 = 0.0
            self.data.AEB_effective_max_decel_ms2 = 0.0
            self.data.AEB_realized_decel_ms2 = 0.0
            self.data.snapshot = AEBSnapshot()
        logger.debug("AEB teardown complete")

    def _read_radar_snapshot(
        self,
    ) -> tuple[list[Vehicle], float, float, float, float, float, float, float,
               bool, float | None, bool, bool, float, frozenset, float, frozenset] | None:
        """Radar snapshot tuple under lock; None if radar thread missing."""
        try:
            rt = registry.get_thread("radar_thread")
        except KeyError:
            return None
        if rt is None or not rt.is_alive():
            return None
        try:
            with rt.data._lock:
                vehicles = list(rt.data.vehicles)
                return (
                    vehicles,
                    float(rt.data.ego_x),
                    float(rt.data.ego_y),
                    float(rt.data.ego_z),
                    float(rt.data.ego_yaw_rad),
                    float(rt.data.ego_speed),
                    float(rt.data.ego_pitch_deg),
                    float(rt.data.ego_steer),
                    bool(rt.data.ego_has_trailer),
                    rt.data.ego_curvature,
                    bool(rt.data.tmp_session),
                    bool(rt.data.paused),
                    float(rt.data.t_mono),
                    # Ids AEB cannot hit: off ego's road (README §15) or no-collision zone ghosts (§18).
                    frozenset(getattr(rt.data, "off_surface_ids", frozenset()))
                    | frozenset(getattr(rt.data, "ncz_ids", frozenset())),
                    float(getattr(rt.data, "ego_t_kin", 0.0) or 0.0),
                    frozenset(getattr(rt.data, "ncz_ids", frozenset())),
                )
        except AttributeError:
            return None

    def _step_ego_path(
        self, t_kin: float, ego_yaw_rad: float, ego_speed: float, steer: float,
    ) -> EgoPathState:
        """Advance the ego path model once per new radar frame.

        The AEB loop and the radar both run at 30 Hz but are not locked, so a
        frame can be read twice; the model's own clock check makes that a no-op.
        """
        if self._ego_path_cal is not self._cal:
            # Calibration swapped under us (A/B replay, tuning). Follow the
            # tunables but keep the gain: it describes the vehicle, not the tuning.
            self._ego_path_cal = self._cal
            self._ego_path.params = ego_path_params(self._cal)
        if t_kin <= 0.0:
            # No simulated clock: fall back to the steer term alone rather than
            # timing curvature on t_mono, which is 15.6 ms granular on Windows.
            return EgoPathState(
                kappa_path=self._ego_path.gain * steer if ego_speed > 0.5 else 0.0,
                kappa_steer=self._ego_path.gain * steer if ego_speed > 0.5 else 0.0,
                gain=self._ego_path.gain,
            )
        if self._ego_path_t_kin is not None and t_kin < self._ego_path_t_kin - 1.0:
            # Simulated clock restarted (new session, teleport): history is void.
            self._ego_path.reset(keep_gain=True)
            self._ego_path_t_kin = None
        if self._ego_path_t_kin is not None and t_kin <= self._ego_path_t_kin:
            return self._ego_path.state
        self._ego_path_t_kin = t_kin
        self._ego_path.note_vehicle(self._read_vehicle_key())
        return self._ego_path.step(t_kin, ego_yaw_rad, ego_speed, steer)

    @staticmethod
    def _read_vehicle_key() -> str | None:
        """SDK truck id, so a vehicle swap drops a gain learned on the old one."""
        try:
            tel = registry.get_thread("telemetry_thread")
        except KeyError:
            return None
        if tel is None:
            return None
        try:
            with tel.data._lock:
                return str(getattr(tel.data, "truck_id", "") or "") or None
        except AttributeError:
            return None

