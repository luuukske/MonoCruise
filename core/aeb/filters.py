"""Named AEB filter pipeline: one class per suppression stage."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from core.radar.bent_path import offset_curvature
from core.radar.traffic import (
    ArcPath, Vehicle,
    build_arc, arc_arc_collision, _accel_to_arc_params,
    capsule_extents, pair_body_dist_sq,
)
from core.radar.ego_path import ego_curvature_from_history
from core.aeb.calibration import AEBCalibration
from core.aeb.cross_zone import _apply_cross_zone, _cross_zone_padding
from core.aeb.one_euro import OneEuroFilter
from core.aeb.mover_scan import far_lane_mover, oncoming_pose_clear, scan_arcs
from core.aeb.lane_frame import (
    Lane, project_to_ego_arc, classify, in_lane_closing, shares_bend,
    _any_body_in_ego_lane, _any_body_ahead_in_ego_lane, _body_centreline_d_abs,
)


class VehicleCurvatureBlender:
    """Per-vehicle One-Euro on blended kappa; prune stale ids each frame."""

    def __init__(self, cal: AEBCalibration) -> None:
        self._cal = cal
        self._filters: dict[int, OneEuroFilter] = {}

    def _get(self, vid: int) -> OneEuroFilter:
        f = self._filters.get(vid)
        if f is None:
            f = OneEuroFilter(
                self._cal.aeb_kappa_one_euro_min_cutoff,
                self._cal.aeb_kappa_one_euro_beta,
                self._cal.aeb_kappa_one_euro_d_cutoff,
                self._cal.aeb_kappa_one_euro_beta_turn_scale,
            )
            self._filters[vid] = f
        return f

    def step(self, vid: int, raw_kappa: float, now: float) -> float:
        return self._get(vid).step(raw_kappa, now)

    def prune(self, active_vids: set[int]) -> None:
        for vid in list(self._filters.keys()):
            if vid not in active_vids:
                del self._filters[vid]


def _vehicle_curvature_blend(
    v: Vehicle,
    abs_v_speed: float,
    cal: AEBCalibration,
    blender: VehicleCurvatureBlender | None = None,
    now: float | None = None,
) -> float:
    """Target kappa: pos slice + yaw rate blend; optional One-Euro (README target curvature)."""
    pos_hist = list(v._position_history)[-cal.aeb_pos_history_len:]
    pos_kappa = ego_curvature_from_history(pos_hist) if len(pos_hist) >= 3 else None
    yaw_kappa = math.radians(v.angular_velocity) / abs_v_speed if abs_v_speed > 0.5 else None
    if pos_kappa is not None and yaw_kappa is not None:
        raw = cal.aeb_yaw_blend * yaw_kappa + (1.0 - cal.aeb_yaw_blend) * pos_kappa
    elif pos_kappa is not None:
        raw = pos_kappa
    elif yaw_kappa is not None:
        raw = yaw_kappa
    else:
        return 0.0
    if blender is None:
        return raw
    return blender.step(v.id, raw, now if now is not None else time.monotonic())

if TYPE_CHECKING:
    pass


@dataclass
class FilterResult:
    suppressed: bool
    reason: str | None = None


_PASS = FilterResult(suppressed=False)


def _pass(reason: str | None = None) -> FilterResult:
    return FilterResult(suppressed=False, reason=reason)


def _suppress(reason: str) -> FilterResult:
    return FilterResult(suppressed=True, reason=reason)


def travel_sign(speed: float, cal: AEBCalibration) -> float:
    """-1 for a target reversing faster than ``reversing_speed_ms``, else +1 (README travel frame)."""
    return -1.0 if speed < -cal.reversing_speed_ms else 1.0


# ---- helpers moved from thread.py ----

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
    return dx * math.sin(ego_yaw_rad) + dz * math.cos(ego_yaw_rad)


def _is_approaching(a: ArcPath, b: ArcPath, t: float, dt: float = 0.1,
                    dip_samples: int = 1, dip_active: bool = False) -> bool:
    """Convergence across [t, t+dt]; optional in-lane body-overlap dip (README dip check)."""
    d0_sq = pair_body_dist_sq(a, b, t)
    contact_sq = (a.half_width + b.half_width) ** 2
    di_sq = d0_sq
    for i in range(1, dip_samples + 1):
        ti = t + dt * i / dip_samples
        di_sq = pair_body_dist_sq(a, b, ti)
        if dip_active and di_sq < contact_sq:
            return True
    return di_sq < d0_sq


def _latched_body_in_lane(ctx: "FilterContext", cal: AEBCalibration) -> bool:
    """A target AEB is braking for, body still in ego's lane ahead (README latched-threat hold)."""
    if ctx.v.id not in ctx.latched_threat_ids:
        return False
    # Below the engage floor the driver has authority, so the filter keeps its say.
    if abs(ctx.ego_speed) * 3.6 < cal.aeb_min_engage_speed_kmh:
        return False
    return _any_body_ahead_in_ego_lane(ctx.ego_arc, ctx.all_target_arcs, cal.lane_half_width)


def _stationary_adjacent_straddle(
    ego_arc: ArcPath, target_arcs: list[ArcPath], cal: AEBCalibration,
) -> bool:
    """Parked body only grazes ego lane; far end sits in adjacent (82acb8e8).

    ``min`` must sit in (graze_min, graze_max]: deep occupation stays a threat,
    and a high min with a far max is a long angled body (5bca), not next-lane.
    ``max`` capped at ``lane_separation`` so far-field samples do not qualify.
    """
    ds = _body_centreline_d_abs(ego_arc, target_arcs)
    if not ds:
        return False
    d_min = min(ds)
    d_max = max(ds)
    if d_min <= cal.stationary_ool_graze_min_m:
        return False
    if d_min > cal.stationary_ool_graze_max_m:
        return False
    if d_max > cal.lane_separation:
        return False
    return d_max >= cal.lane_half_width * cal.stationary_ool_span_scale


def _dampen_turning_curvature(
    v_curvature: float,
    fwd_dot: float,
    ego_fwd_x: float, ego_fwd_z: float,
    veh_fwd_x: float, veh_fwd_z: float,
    abs_v_speed: float,
    arc_length: float,
    cal: AEBCalibration,
) -> float:
    if (abs(v_curvature) <= cal.turning_diverge_kappa
            or abs_v_speed <= 0.5
            or fwd_dot <= -0.5
            or fwd_dot >= 0.7):
        return v_curvature
    theta_max = abs(v_curvature) * arc_length
    theta_to_anti = math.acos(max(-1.0, min(1.0, -fwd_dot)))
    if theta_max <= theta_to_anti:
        return v_curvature
    cross = veh_fwd_x * (-ego_fwd_z) - veh_fwd_z * (-ego_fwd_x)
    if cross * v_curvature >= 0.0:
        return v_curvature
    return v_curvature / cal.turn_complete_curvature_scale


def _build_vehicle_collision_data(
    v: Vehicle,
    dynamic_horizon: float,
    ego_yaw_rad: float,
    ego_fwd_x: float,
    ego_fwd_z: float,
    cal: AEBCalibration,
    blender: VehicleCurvatureBlender | None = None,
    now: float | None = None,
) -> tuple[list[ArcPath], float, list[list[ArcPath]],
           float, float, float, float, float]:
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
    head_on = sign > 0.0 and fwd_dot < -0.5
    target_override_decel = cal.full_brake_decel if head_on else 0.0
    arc_curvature = _dampen_turning_curvature(
        v_curvature, fwd_dot,
        ego_fwd_x, ego_fwd_z, sign * veh_fwd_x, sign * veh_fwd_z,
        abs_v_speed, abs_v_speed * dynamic_horizon,
        cal,
    )
    target_decel, target_accel = _accel_to_arc_params(v.accel_for_arc(), target_override_decel)
    veh_arc_coll = v.get_arc(
        dynamic_horizon,
        half_width=v_hw_coll,
        decel=target_override_decel,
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
        tr_effective_p_c = (1.0 - cal.arc_start_pctg) if tr_is_rev_c else cal.arc_start_pctg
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


# ---- FilterContext ----

@dataclass
class FilterContext:
    v: Vehicle
    ego_arc: ArcPath
    ego_braked_arc: ArcPath | None
    ego_evasion_left: ArcPath | None
    ego_evasion_right: ArcPath | None
    ego_x: float
    ego_y: float
    ego_z: float
    ego_yaw_rad: float
    ego_speed: float
    ego_pitch_rad: float
    ego_curvature: float
    ego_fwd_x: float
    ego_fwd_z: float
    ego_hw: float
    dynamic_horizon: float
    cal: AEBCalibration

    # Fields populated lazily by pipeline stages
    dx: float = 0.0
    dz: float = 0.0
    dist_sq: float = 0.0
    dist: float = 0.0
    v_yaw_rad: float = 0.0
    abs_v_speed: float = 0.0
    veh_fwd_x: float = 0.0
    veh_fwd_z: float = 0.0
    v_curvature: float = 0.0
    fwd_dot: float = 0.0
    head_on: bool = False
    near_head_on: bool = False
    co_directional: bool = False
    cross_padding: float = 0.0
    all_target_arcs: list = field(default_factory=list)
    precomputed_cross_arcs: list | None = None
    # Every vehicle in the radar frame, for stages that read the scene.
    frame_vehicles: list = field(default_factory=list)
    lane: Lane = Lane.EGO

    # Measured CBDR miss for this vehicle this frame; None when the track is
    # too short. Filters must fail open on None (README oncoming clearance).
    d_miss: float | None = None
    # d(d_miss)/dt over the LOS window; None until the track spans enough time.
    d_miss_rate: float | None = None
    # The same line bent by both turns on a shared road bend, else None (README, bend miss).
    d_miss_bend: float | None = None
    # Ground speed from the target's raw positions over the LOS window, so a
    # TMP speed field stuck at 0 cannot pass for a parked body. None: too short.
    v_ground_meas: float | None = None

    # Latched ids bypass the spatial drop filters (README).
    latched_threat_ids: set = field(default_factory=set)

    # Ids the shared radar elevation gate placed off ego's road surface,
    # already minus the latched set (core/radar/README.md §15).
    off_surface_ids: frozenset = frozenset()

    # follow_threat_ids: behavioral slowing lead (README follow-threat).
    follow_threat_ids: set = field(default_factory=set)

    # Populated during collision evaluation (set by the pipeline caller)
    unbraked_hit: tuple | None = None
    lateral_gap: float = 0.0

    # Avoidability gate inputs: the demand at which AEB engaging now just stops,
    # and the thread's clearance demand for a list of target arcs.
    brake_deadline_ms2: float = 0.0
    clearance_fn: object | None = None
    deadline_passed: bool | None = None
    deadline_released: bool = False
    # The TMP crossing scope released this drop (README avoidability gate, TMP crossing scope).
    crossing_released: bool = False

    # Map second opinion (README lane track): the body in ego's lane frame, and how long
    # it has sat on ego's own track. None and 0 without a map.
    lane_sight: object | None = None
    lane_track_s: float = 0.0
    # Seconds the map has held the body clear of ego's track, ego's drift included.
    lane_clear_s: float = 0.0
    # () -> bool: this mover keeps its own map lane clear of ego's track. None without one.
    lane_keep_fn: object | None = None
    # () -> branch arc lists: the mover predicted along its own lane (README target follow),
    # and how long it has followed that lane. None and 0 without a map.
    follow_fn: object | None = None
    follow_s: float = 0.0
    # Ego's road path this frame, or None, and () -> ego along every lane it could take
    # (README target follow): a map-predicted body is judged against them too.
    ego_road_arc: object | None = None
    ego_follow_fn: object | None = None
    # Seconds it (a TMP trailer: its tractor) could settle beside ego's lane (README lane join).
    lane_join_s: float = 0.0

    @property
    def reversing(self) -> bool:
        """Travelling against its heading: a manoeuvre, never oncoming road traffic."""
        return travel_sign(self.v.speed, self.cal) < 0.0

    @property
    def v_travel_speed(self) -> float:
        """Target speed along its travel direction; pairs with the travel-frame fwd_dot."""
        return self.v.speed * travel_sign(self.v.speed, self.cal)


# ---- Filter stages ----

def lane_track_held(ctx: "FilterContext", cal: AEBCalibration) -> bool:
    """The map has held the body on ego's own track for the hold time (README lane track)."""
    return cal.lane_track_enabled and getattr(ctx, "lane_track_s", 0.0) >= cal.lane_track_hold_s


def lane_clear_held(ctx: "FilterContext", cal: AEBCalibration) -> bool:
    """The map has held a parked body clear of ego's track for the hold time (README lane clear)."""
    return (cal.lane_track_enabled and cal.lane_clear_stationary
            and getattr(ctx, "lane_clear_s", 0.0) >= cal.lane_clear_hold_s
            and ctx.v.id not in ctx.latched_threat_ids
            and not getattr(ctx.v, "crash_confirmed", False))


def bend_miss(ctx: "FilterContext") -> float | None:
    """The wider of the straight and the bent measured line; the straight one without a bend reading."""
    bend = getattr(ctx, "d_miss_bend", None)
    return ctx.d_miss if ctx.d_miss is None or bend is None else max(ctx.d_miss, bend)


def oncoming_closing_into(
    ctx: "FilterContext",
    cal: AEBCalibration,
    d_abs: float | None = None,
) -> bool:
    """Ego turning into oncoming with shrinking CBDR miss and collapsed |lat|.

    Optional ``d_abs`` inflation guard: adjacent head-on with honest arc offset
    (d_abs/|lat| low) must not skip body-sep; turn-into with inflated d_abs can.
    """
    if abs(ctx.ego_curvature) < cal.turning_diverge_kappa:
        return False
    rate = getattr(ctx, "d_miss_rate", None)
    if rate is None or rate > cal.oncoming_closing_dmiss_rate_mps:
        return False
    # Mid-bend, |lat| sweeps the nose on every oncoming pass (README shared bend).
    if shares_bend(ctx.ego_curvature, ctx.v_curvature, cal):
        return False
    lat = abs(-ctx.dx * ctx.ego_fwd_z + ctx.dz * ctx.ego_fwd_x)
    if lat >= cal.oncoming_closing_lat_m:
        return False
    if d_abs is not None and lat > 1e-3:
        if d_abs < lat * cal.oncoming_closing_dabs_lat_ratio:
            return False
    return True


def _required_evasion_lat_ms2(
    ctx: "FilterContext", clear_bar: float,
) -> float | None:
    """Lateral accel (m/s2) to hold body clearance by closest approach; None if unknown."""
    rate = getattr(ctx, "d_miss_rate", None)
    if rate is None:
        return None
    lat = abs(-ctx.dx * ctx.ego_fwd_z + ctx.dz * ctx.ego_fwd_x)
    axial = ctx.dx * ctx.ego_fwd_x + ctx.dz * ctx.ego_fwd_z
    if axial <= 1.0:
        return None
    closing = max(ctx.ego_speed, 0.5)
    if ctx.head_on:
        closing += max(ctx.abs_v_speed, 0.0)
    else:
        closing = max(ctx.ego_speed - ctx.v_travel_speed * ctx.fwd_dot, 0.5)
    t_close = axial / max(closing, 0.5)
    if t_close < 0.15:
        return 1e6
    # clear_bar - |lat| - lat_rate * t_close (rate < 0 = miss collapsing).
    needed = clear_bar - lat - rate * t_close
    if needed <= 0.0:
        return 0.0
    return 2.0 * needed / (t_close * t_close)


def _max_evasion_blocks_suppress(
    ctx: "FilterContext", cal: AEBCalibration, clear_bar: float,
    d_abs: float | None = None,
    min_lat_m: float | None = None,
) -> bool:
    """True: refuse filter suppress (closing needs more than truck max lat-g).

    Pre-collapse only: straight-frame |lat| still at/above the stage arm so
    soft/mid adjacent keeps body-sep; wide closing miss (e09) can refuse.
    OppositeLane uses max_evasion_min_lat_m (or opp_fast when caller passes
    it); TmpCross uses max_evasion_min_lat_m_tmp_cross (cca never hits Opp).
    ``d_abs`` reserved for callers; inflation is not required here.
    """
    del d_abs  # API symmetry with body-sep callers; unused for now.
    if cal.max_evasion_lat_g <= 0.0:
        return False
    lat = abs(-ctx.dx * ctx.ego_fwd_z + ctx.dz * ctx.ego_fwd_x)
    floor = float(cal.max_evasion_min_lat_m if min_lat_m is None else min_lat_m)
    arm = max(floor, clear_bar)
    if lat < arm:
        return False
    a_lat = _required_evasion_lat_ms2(ctx, clear_bar)
    if a_lat is None:
        return False
    return a_lat > cal.max_evasion_lat_g


class RangeFilter:
    name = "RangeFilter"

    def __init__(self, cal: AEBCalibration) -> None:
        self._max_range_sq = cal.max_range ** 2

    def apply(self, ctx: FilterContext) -> FilterResult:
        vx, vz = ctx.v.position.x, ctx.v.position.z
        ctx.dx = vx - ctx.ego_x
        ctx.dz = vz - ctx.ego_z
        ctx.dist_sq = ctx.dx * ctx.dx + ctx.dz * ctx.dz
        if ctx.dist_sq > self._max_range_sq:
            return _suppress("RangeFilter")
        ctx.dist = math.sqrt(ctx.dist_sq)
        return _PASS


class ElevationFilter:
    """Off ego's road surface per the shared radar gate (core/radar/README.md §15)."""

    name = "ElevationFilter"

    def __init__(self, cal: AEBCalibration | None = None) -> None:
        pass

    def apply(self, ctx: FilterContext) -> FilterResult:
        if ctx.v.id in ctx.off_surface_ids:
            return _suppress("ElevationFilter")
        return _PASS


class LowSpeedTrailerFilter:
    """Trailers behind ego at manoeuvring speed: coupling drives under one.

    Backing on to a fifth wheel and pulling out from under a dropped trailer
    are the same geometry at walking pace, and the trailer body is inside the
    ego capsule on purpose. Both put the trailer behind the cab, so the stage
    never touches a trailer ahead of it: stop-and-go traffic queueing behind a
    parked trailer keeps full AEB (README).
    """

    name = "LowSpeedTrailerFilter"

    def __init__(self, cal: AEBCalibration) -> None:
        self._floor_kmh = cal.trailer_ignore_below_kmh

    def apply(self, ctx: FilterContext) -> FilterResult:
        if not ctx.v.is_trailer:
            return _PASS
        if ctx.v.id in ctx.latched_threat_ids:
            return _PASS
        if abs(ctx.ego_speed) * 3.6 >= self._floor_kmh:
            return _PASS
        # Body frame, not ctx.ego_fwd_*: that pair flips with travel direction,
        # and backing under a trailer would then read as "ahead".
        fwd = -ctx.dx * math.sin(ctx.ego_yaw_rad) - ctx.dz * math.cos(ctx.ego_yaw_rad)
        if fwd > 0.0:
            return _PASS
        return _suppress("LowSpeedTrailerFilter")


class LaneClassifier:
    """Sets ctx.lane and populates arc geometry fields; not a suppression stage."""
    name = "LaneClassifier"

    def __init__(self, cal: AEBCalibration) -> None:
        self._cal = cal

    def apply(self, ctx: FilterContext) -> FilterResult:
        cal = self._cal
        # ctx geometry from upstream; do not re-blend kappa (double-steps One-Euro).
        # Travel frame, and a reversing target is never oncoming (README travel frame).
        ctx.fwd_dot = travel_sign(ctx.v.speed, cal) * (
            ctx.ego_fwd_x * ctx.veh_fwd_x + ctx.ego_fwd_z * ctx.veh_fwd_z)
        ctx.head_on = ctx.fwd_dot < cal.head_on_dot and not ctx.reversing
        ctx.near_head_on = ctx.fwd_dot < cal.near_head_on_dot and not ctx.reversing
        ctx.co_directional = ctx.fwd_dot > cal.co_directional_dot

        # Lane classification via arc projection
        _, d_abs = project_to_ego_arc(ctx.ego_arc, ctx.v.position.x, ctx.v.position.z)
        ctx.lane = classify(d_abs, cal)

        ctx.lateral_gap = cal.lane_separation if ctx.near_head_on else 0.0
        return _PASS


def _target_evasion_arc(base: ArcPath, dk: float, speed: float, decel: float) -> ArcPath:
    """The target's arc turned by ``dk`` everywhere; a road-bent arc keeps its bend."""
    return offset_curvature(base, dk, speed=speed, decel=decel, accel=0.0, parallel_margin_scale=1.0)


def _in_lane_closing_on_bent_path(ctx: "FilterContext", cal: AEBCalibration) -> bool:
    """``in_lane_closing`` measured along a road-bent ego path instead of the straight axis."""
    arc = ctx.ego_arc
    if not getattr(arc, "bent", False):
        return False
    s, side = arc.project(ctx.v.position.x, ctx.v.position.z)
    if s <= 0.0 or s > arc.arc_length or abs(side) > cal.lane_half_width:
        return False
    h = arc.heading_at_dist(s)
    along = travel_sign(ctx.v.speed, cal) * (-math.sin(h) * ctx.veh_fwd_x - math.cos(h) * ctx.veh_fwd_z)
    closing = ctx.ego_speed - ctx.v_travel_speed * max(along, 0.0)
    return closing > cal.aeb_min_closing_ms


class OppositeLaneFilter:
    """Oncoming in own lane: body separation or evasion arcs (README OppositeLaneFilter)."""
    name = "OppositeLaneFilter"

    def __init__(self, cal: AEBCalibration) -> None:
        self._cal = cal

    def apply(self, ctx: FilterContext) -> FilterResult:
        if ctx.abs_v_speed <= 1.0 or _latched_body_in_lane(ctx, self._cal):
            return _PASS
        # Body-sep for near_head_on (6a35 collide before fd crosses head_on_dot);
        # full oncoming evasion arcs stay head_on-only.
        if not ctx.head_on and not ctx.near_head_on:
            return _PASS
        cal = self._cal
        # Oncoming on ego's own track along the lane is not keeping to its lane (README).
        if cal.lane_track_oncoming and lane_track_held(ctx, cal):
            return _pass("lane_track")

        # Determine own_lane using arc-projected lane instead of cross-product.
        # OPPOSITE_OR_OUTER = vehicle is in its own lane (or outer), not in ego's lane.
        own_lane = ctx.lane in (Lane.OPPOSITE_OR_OUTER, Lane.OFF_ROAD)

        closing_into = False
        v_hw_coll = max(ctx.v.size.width / 2.0 - 0.1, 0.3)
        _, d_abs = project_to_ego_arc(ctx.ego_arc, ctx.v.position.x, ctx.v.position.z)
        clear_bar = ctx.ego_hw + v_hw_coll
        closing_into = oncoming_closing_into(ctx, cal, d_abs=d_abs)
        measured_clear = (
            ctx.d_miss is None or oncoming_pose_clear(ctx, cal)
            or bend_miss(ctx) >= clear_bar * cal.oncoming_body_sep_miss_scale
        )
        soft = cal.oncoming_body_sep_soft_m
        pose_clear = d_abs >= (clear_bar - soft)
        # Fast oncoming: lower max-evasion arm (0af8 ~82 km/h vs f959 ~48).
        opp_min_lat = cal.max_evasion_min_lat_m
        if ctx.abs_v_speed * 3.6 >= cal.max_evasion_opp_fast_kmh:
            opp_min_lat = cal.max_evasion_min_lat_m_opp_fast
        # Soft bar also when arc lane reads EGO (corner-pull adjacent, 280/887).
        if (pose_clear and measured_clear and not closing_into
                and (own_lane or soft > 0.0)
                and not _max_evasion_blocks_suppress(
                    ctx, cal, clear_bar, d_abs=d_abs, min_lat_m=opp_min_lat)):
            return _suppress("OppositeLaneFilter")

        if not ctx.head_on:
            return _PASS

        for arc_idx, base_target_arc in enumerate(ctx.all_target_arcs):
            # Determine effective cross padding (Fix A equivalent)
            if (ctx.near_head_on and own_lane):
                effective_padding = ctx.cross_padding * cal.near_head_on_cross_scale
                cross_arcs = _apply_cross_zone(base_target_arc, effective_padding, cal)
            else:
                cross_arcs = (ctx.precomputed_cross_arcs[arc_idx]
                              if ctx.precomputed_cross_arcs else
                              _apply_cross_zone(base_target_arc, ctx.cross_padding, cal))

            unbraked_hit = _earliest_hit(
                ctx.ego_arc, cross_arcs, cal.corridor_margin, cal.collision_samples,
                ctx.lateral_gap,
            )
            if unbraked_hit is None:
                continue

            # Oncoming evasion filter logic (Fix B equivalent)
            delta_kappa_t = min(
                cal.evasion_g_oncoming / (ctx.abs_v_speed * ctx.abs_v_speed),
                cal.evasion_max_dkappa,
            )
            if own_lane:
                delta_kappa_t = min(
                    delta_kappa_t * cal.opposite_lane_kappa_scale,
                    cal.evasion_max_dkappa * cal.opposite_lane_kappa_scale,
                )
            # Fix B: road-following expansion (skipped while miss is closing).
            if (own_lane and not closing_into
                    and abs(ctx.ego_curvature) >= cal.turning_diverge_kappa):
                delta_kappa_t = max(
                    delta_kappa_t,
                    min(abs(ctx.ego_curvature), cal.shared_turn_max_kappa),
                )
            evasion_decel = 0.0 if own_lane else base_target_arc.decel
            tgt_left = _target_evasion_arc(base_target_arc, delta_kappa_t, ctx.v.speed, evasion_decel)
            tgt_right = _target_evasion_arc(base_target_arc, -delta_kappa_t, ctx.v.speed, evasion_decel)
            left_clears = arc_arc_collision(
                ctx.ego_arc, tgt_left, cal.corridor_margin, cal.collision_samples,
            ) is None
            right_clears = arc_arc_collision(
                ctx.ego_arc, tgt_right, cal.corridor_margin, cal.collision_samples,
            ) is None
            if left_clears or right_clears:
                return _suppress("OppositeLaneFilter")
        return _PASS


class OppositeLaneFilterMirrored:
    """Ego mid-corner, oncoming straight approach: Fix B evasion when lane reads EGO."""
    name = "OppositeLaneFilterMirrored"

    def __init__(self, cal: AEBCalibration) -> None:
        self._cal = cal

    def apply(self, ctx: FilterContext) -> FilterResult:
        if not ctx.head_on or ctx.abs_v_speed <= 1.0:
            return _PASS
        cal = self._cal
        # Own-lane oncoming is OppositeLaneFilter's job; this stage only covers
        # the mirrored case where arc lane still reads EGO mid-corner.
        if ctx.lane != Lane.EGO:
            return _PASS
        if abs(ctx.ego_curvature) < cal.turning_diverge_kappa:
            return _PASS
        if abs(ctx.v_curvature) >= cal.turning_diverge_kappa:
            return _PASS
        if cal.lane_track_oncoming and lane_track_held(ctx, cal):
            return _pass("lane_track")

        delta_kappa_t = min(abs(ctx.ego_curvature), cal.shared_turn_max_kappa)

        for arc_idx, base_target_arc in enumerate(ctx.all_target_arcs):
            cross_arcs = (ctx.precomputed_cross_arcs[arc_idx]
                          if ctx.precomputed_cross_arcs else
                          _apply_cross_zone(base_target_arc, ctx.cross_padding, cal))
            unbraked_hit = _earliest_hit(
                ctx.ego_arc, cross_arcs, cal.corridor_margin, cal.collision_samples,
                ctx.lateral_gap,
            )
            if unbraked_hit is None:
                continue

            tgt_left = _target_evasion_arc(base_target_arc, delta_kappa_t, ctx.v.speed, 0.0)
            tgt_right = _target_evasion_arc(base_target_arc, -delta_kappa_t, ctx.v.speed, 0.0)
            left_clears = arc_arc_collision(
                ctx.ego_arc, tgt_left, cal.corridor_margin, cal.collision_samples,
            ) is None
            right_clears = arc_arc_collision(
                ctx.ego_arc, tgt_right, cal.corridor_margin, cal.collision_samples,
            ) is None
            if left_clears or right_clears:
                return _suppress("OppositeLaneFilterMirrored")
        return _PASS


class CoDirectionalDivergeFilter:
    """Suppress co-directional vehicles already diverging from ego (Fix C)."""
    name = "CoDirectionalDivergeFilter"

    def __init__(self, cal: AEBCalibration) -> None:
        self._cal = cal

    def apply(self, ctx: FilterContext) -> FilterResult:
        if not ctx.co_directional or _latched_body_in_lane(ctx, self._cal):
            return _PASS
        # Follow-threat exempt: diverge reads arc extrapolation; jitter can call a
        # braking in-lane lead "diverging" moments before contact.
        if ctx.v.id in ctx.follow_threat_ids:
            return _PASS
        cal = self._cal
        # Trailer-in-lane rescue: drop extended same-turn lookahead (README).
        in_lane_body = _any_body_in_ego_lane(
            ctx.ego_arc, ctx.all_target_arcs, cal.lane_half_width)
        # Suppress only when every rig body diverges (trailer may still close).
        any_hit = False
        for arc_idx, base_target_arc in enumerate(ctx.all_target_arcs):
            if base_target_arc.speed <= 0.5:
                continue
            cross_arcs = (ctx.precomputed_cross_arcs[arc_idx]
                          if ctx.precomputed_cross_arcs else
                          _apply_cross_zone(base_target_arc, ctx.cross_padding, cal))
            unbraked_hit = _earliest_hit(
                ctx.ego_arc, cross_arcs, cal.corridor_margin, cal.collision_samples,
                ctx.lateral_gap,
            )
            if unbraked_hit is None:
                continue
            any_hit = True

            # Fix C: outer-lane same-turn extended lookahead
            co_diverge_dt = cal.co_dir_diverge_lookahead_s
            g_lat = ctx.lane in (Lane.ADJACENT, Lane.OPPOSITE_OR_OUTER)
            g_ego_k = abs(ctx.ego_curvature) >= cal.turning_diverge_kappa
            g_veh_k = abs(ctx.v_curvature) >= cal.turning_diverge_kappa
            g_sign = ctx.ego_curvature * ctx.v_curvature > 0
            if g_lat and g_ego_k and g_veh_k and g_sign and not in_lane_body:
                co_diverge_dt = ctx.dynamic_horizon * cal.co_same_turn_lookahead_scale
            if _is_approaching(ctx.ego_arc, base_target_arc,
                               unbraked_hit[0], dt=co_diverge_dt,
                               dip_samples=cal.diverge_dip_samples,
                               dip_active=ctx.lane == Lane.EGO or in_lane_body):
                return _PASS
        if any_hit:
            return _suppress("CoDirectionalDivergeFilter")
        return _PASS


class TurningCrossTrafficFilter:
    """Suppress cross-traffic whose arc is diverging at the hit point (Fix D absorbed)."""
    name = "TurningCrossTrafficFilter"

    def __init__(self, cal: AEBCalibration) -> None:
        self._cal = cal

    def apply(self, ctx: FilterContext) -> FilterResult:
        if ctx.head_on or ctx.co_directional or _latched_body_in_lane(ctx, self._cal):
            return _PASS
        cal = self._cal
        for arc_idx, base_target_arc in enumerate(ctx.all_target_arcs):
            if base_target_arc.speed <= 0.5:
                continue
            cross_arcs = (ctx.precomputed_cross_arcs[arc_idx]
                          if ctx.precomputed_cross_arcs else
                          _apply_cross_zone(base_target_arc, ctx.cross_padding, cal))
            unbraked_hit = _earliest_hit(
                ctx.ego_arc, cross_arcs, cal.corridor_margin, cal.collision_samples,
                ctx.lateral_gap,
            )
            if unbraked_hit is None:
                continue
            g_veh_k = abs(base_target_arc.curvature) > cal.turning_diverge_kappa
            if g_veh_k and not _is_approaching(ctx.ego_arc, base_target_arc, unbraked_hit[0],
                                               dip_samples=cal.diverge_dip_samples,
                                               dip_active=ctx.lane == Lane.EGO):
                return _suppress("TurningCrossTrafficFilter")
            if g_veh_k and _earliest_hit(
                    ctx.ego_arc, [base_target_arc], cal.corridor_margin,
                    cal.collision_samples, ctx.lateral_gap) is None:
                return _suppress("TurningCrossTrafficFilter")
        return _PASS


class TmpCrossTrafficFilter:
    """TMP cross-traffic phantom suppression; straight center-miss vs turning endpoint. README."""
    name = "TmpCrossTrafficFilter"

    def __init__(self, cal: AEBCalibration) -> None:
        self._cal = cal

    def apply(self, ctx: FilterContext) -> FilterResult:
        if not ctx.v.is_tmp:
            return _PASS
        # Models a TMP driver sweeping through a junction; reversing is a manoeuvre.
        if ctx.co_directional or ctx.reversing or _latched_body_in_lane(ctx, self._cal):
            return _PASS
        if ctx.abs_v_speed < 1.0:
            return _PASS
        cal = self._cal
        # A head-on car the map holds on ego's own track is no junction sweep (README lane track).
        if cal.lane_track_oncoming and ctx.near_head_on and lane_track_held(ctx, cal):
            return _pass("lane_track")
        # In-corridor closer: body already in ego lane band; do not graze-suppress.
        # Require closing miss (or unknown rate) so completing side-road sweeps stay suppressed.
        if cal.tmp_cross_in_corridor_pass:
            lat = abs(-ctx.dx * ctx.ego_fwd_z + ctx.dz * ctx.ego_fwd_x)
            axial = ctx.dx * ctx.ego_fwd_x + ctx.dz * ctx.ego_fwd_z
            rate = getattr(ctx, "d_miss_rate", None)
            closing = rate is None or rate <= cal.oncoming_closing_dmiss_rate_mps
            if lat <= cal.lane_half_width and axial > 0.0 and closing:
                return _PASS
        straight = abs(ctx.v_curvature) < cal.turning_diverge_kappa
        miss, rate = getattr(ctx, "d_miss", None), getattr(ctx, "d_miss_rate", None)
        keep_m = cal.tmp_cross_los_keep_straight_m if straight else cal.tmp_cross_los_keep_m
        if (miss is not None and rate is not None and miss < keep_m
                and rate <= cal.oncoming_closing_dmiss_rate_mps
                and ctx.dist <= cal.tmp_cross_los_keep_range_m
                and ctx.fwd_dot >= cal.tmp_cross_los_keep_min_fwd_dot
                and ctx.abs_v_speed >= cal.tmp_cross_los_keep_min_speed_ms):
            return _PASS
        v_hw_coll = max(ctx.v.size.width / 2.0 - 0.1, 0.3)
        clear_bar = ctx.ego_hw + v_hw_coll
        _, d_abs = project_to_ego_arc(ctx.ego_arc, ctx.v.position.x, ctx.v.position.z)
        if _max_evasion_blocks_suppress(
                ctx, cal, clear_bar, d_abs=d_abs,
                min_lat_m=cal.max_evasion_min_lat_m_tmp_cross):
            return _PASS
        any_hit = False
        for arc_idx, base_target_arc in enumerate(ctx.all_target_arcs):
            cross_arcs = (ctx.precomputed_cross_arcs[arc_idx]
                          if ctx.precomputed_cross_arcs else
                          _apply_cross_zone(base_target_arc, ctx.cross_padding, cal))
            ghost_hit = _earliest_hit(
                ctx.ego_arc, cross_arcs, cal.corridor_margin, cal.collision_samples,
                ctx.lateral_gap,
            )
            if ghost_hit is None:
                continue
            any_hit = True
            # ArcPath stores |speed|: the sign keeps a reversing sweep on its travel side.
            sweep_arc = build_arc(
                base_target_arc.start_x, base_target_arc.start_z,
                base_target_arc.yaw_rad, math.copysign(base_target_arc.speed, ctx.v.speed),
                ctx.v_curvature, base_target_arc.half_width,
                base_target_arc.horizon, decel=0.0,
            )
            if straight:
                # Straight TMP cross: centre meet = T-bone; centre miss = graze suppress.
                if self._center_min_dist(ctx.ego_arc, sweep_arc) <= cal.tmp_cross_center_hit_dist:
                    return _PASS
            else:
                # Jitter-prone turning snapshot: the endpoint-lane heuristic
                # decides whether the swept arc clears ego's lane.
                end_x, end_z = sweep_arc.position_at_time(sweep_arc.horizon)
                _, end_d_abs = project_to_ego_arc(ctx.ego_arc, end_x, end_z)
                if classify(end_d_abs, cal) == Lane.EGO:
                    return _PASS
        if any_hit:
            return _suppress("TmpCrossTrafficFilter")
        return _PASS

    def _center_min_dist(self, ego_arc: ArcPath, target_arc: ArcPath) -> float:
        """Closest approach of the two reference centres over the shared horizon."""
        horizon = min(ego_arc.horizon, target_arc.horizon)
        n = self._cal.collision_samples
        best = float("inf")
        for k in range(n + 1):
            t = horizon * k / n
            ex, ez = ego_arc.position_at_time(t)
            tx, tz = target_arc.position_at_time(t)
            d = math.hypot(ex - tx, ez - tz)
            if d < best:
                best = d
        return best


class OutOfLaneParallelFilter:
    """Adjacent/roadside traffic whose centre never enters ego lane over horizon (README)."""
    name = "OutOfLaneParallelFilter"

    def __init__(self, cal: AEBCalibration) -> None:
        self._cal = cal

    def apply(self, ctx: FilterContext) -> FilterResult:
        if ctx.head_on:
            return _PASS
        cal = self._cal
        stationary = ctx.abs_v_speed < cal.sweep_pass_max_target_speed
        if not (ctx.co_directional or stationary):
            return _PASS
        if ctx.v.id in ctx.latched_threat_ids:
            return _PASS
        # Parked clear of ego's track by the map: a sweep of ego's arc does not put it in the lane.
        # A stopped body cuts nothing in, so the map may outrank the follow flag (README lane clear).
        if (stationary and lane_clear_held(ctx, cal)
                and (cal.lane_clear_over_follow or ctx.v.id not in ctx.follow_threat_ids)):
            return _suppress("OutOfLaneParallelFilter")
        if ctx.v.id in ctx.follow_threat_ids and not far_lane_mover(ctx, cal, "follow"):
            return _PASS
        miss, rate = getattr(ctx, "d_miss", None), getattr(ctx, "d_miss_rate", None)
        if (miss is not None and rate is not None and miss < cal.out_of_lane_los_keep_m
                and not far_lane_mover(ctx, cal, "los") and rate <= cal.out_of_lane_los_keep_rate_mps
                and ctx.dist <= cal.out_of_lane_los_keep_range_m
                and abs(-ctx.dx * ctx.ego_fwd_z + ctx.dz * ctx.ego_fwd_x)
                >= cal.out_of_lane_los_keep_min_lat_m):
            return _PASS
        # Angled parked body: shallow ego-lane graze with far end adjacent.
        if (stationary and _stationary_adjacent_straddle(
                ctx.ego_arc, ctx.all_target_arcs, cal)):
            return _suppress("OutOfLaneParallelFilter")
        if ctx.lane == Lane.EGO:
            return _PASS
        if _any_body_in_ego_lane(ctx.ego_arc, ctx.all_target_arcs, cal.lane_half_width):
            return _PASS
        # Rear overtaker early suppress before centre scan (README OutOfLaneParallelFilter).
        if (ctx.co_directional and not stationary
                and (ctx.v_travel_speed * ctx.fwd_dot) > ctx.ego_speed
                and ctx.dx * ctx.ego_fwd_x + ctx.dz * ctx.ego_fwd_z < 0.0):
            return _suppress("OutOfLaneParallelFilter")
        # Predicted center must stay out of ego's lane across the horizon.
        # Stationary: use pose (arc.start is body-offset and can fake an in-lane centre).
        n = max(1, cal.out_of_lane_scan_samples)
        for base_target_arc, horizon in scan_arcs(ctx, cal, stationary):
            for k in range(n + 1):
                if stationary:
                    px, pz = ctx.v.position.x, ctx.v.position.z
                else:
                    t = horizon * k / n
                    px, pz = base_target_arc.position_at_time(t)
                _, d_abs = project_to_ego_arc(ctx.ego_arc, px, pz)
                if d_abs <= cal.lane_half_width:
                    return _PASS
                if stationary:
                    break
        return _suppress("OutOfLaneParallelFilter")


class SweepPassFilter:
    """Suppress stationary cross-traffic ego turns through."""
    name = "SweepPassFilter"

    def __init__(self, cal: AEBCalibration) -> None:
        self._cal = cal

    def apply(self, ctx: FilterContext) -> FilterResult:
        cal = self._cal
        if ctx.abs_v_speed >= cal.sweep_pass_max_target_speed:
            return _PASS
        if abs(ctx.ego_curvature) <= cal.turning_diverge_kappa:
            return _PASS

        vx, vz = ctx.v.position.x, ctx.v.position.z
        for arc_idx, base_target_arc in enumerate(ctx.all_target_arcs):
            cross_arcs = (ctx.precomputed_cross_arcs[arc_idx]
                          if ctx.precomputed_cross_arcs else
                          _apply_cross_zone(base_target_arc, ctx.cross_padding, cal))
            unbraked_hit = _earliest_hit(
                ctx.ego_arc, cross_arcs, cal.corridor_margin, cal.collision_samples,
                ctx.lateral_gap,
            )
            if unbraked_hit is None:
                continue
            sp_dist = ctx.ego_arc._dist_at_time(unbraked_hit[0])
            sp_ex, sp_ez = ctx.ego_arc.position_at_dist(sp_dist)
            sp_yaw = ctx.ego_arc.heading_at_dist(sp_dist)
            sp_fwd_x = -math.sin(sp_yaw)
            sp_fwd_z = -math.cos(sp_yaw)
            if (vx - sp_ex) * sp_fwd_x + (vz - sp_ez) * sp_fwd_z <= 0.0:
                return _suppress("SweepPassFilter")
        return _PASS


class CornerEntryStationaryFilter:
    """Suppress stationary vehicles whose pose implies a curved road continuation at corner entry."""
    name = "CornerEntryStationaryFilter"

    def __init__(self, cal: AEBCalibration) -> None:
        self._cal = cal

    def apply(self, ctx: FilterContext) -> FilterResult:
        # Mode B only: Mode A is the out-of-lane queue, not a latched lead.
        if ctx.v.id in ctx.latched_threat_ids and ctx.lane == Lane.EGO:
            return _PASS
        cal = self._cal
        if ctx.abs_v_speed >= cal.sweep_pass_max_target_speed:
            return _PASS
        if abs(ctx.ego_curvature) >= cal.turning_diverge_kappa:
            return _PASS
        if ctx.dist <= cal.corner_entry_min_distance:
            return _PASS

        # Symmetric: abs(fwd_dot) folds oncoming and co-directional into [0, π/2].
        road_bend = math.acos(max(0.0, min(1.0, abs(ctx.fwd_dot))))
        if road_bend < cal.corner_entry_min_road_bend:
            return _PASS

        implied_kappa = road_bend / ctx.dist
        if implied_kappa <= cal.corner_entry_min_implied_kappa:
            return _PASS

        if ctx.lane != Lane.EGO:
            # Lane keys off the reference point: never drop a braked-for body still in ego's lane.
            if _latched_body_in_lane(ctx, cal):
                return _PASS
            return _suppress("CornerEntryStationaryFilter")

        # On ego's road path the map already placed the body in ego's lane round the bend,
        # which is what Mode B guesses against (README road-bent trajectories).
        if getattr(ctx.ego_arc, "bent", False):
            return _PASS

        # In-lane: require geometric consistency with a curved road continuation.
        lat_signed = -ctx.dx * ctx.ego_fwd_z + ctx.dz * ctx.ego_fwd_x
        if abs(lat_signed) < cal.corner_entry_min_lateral:
            return _PASS

        cross = ctx.ego_fwd_x * ctx.veh_fwd_z - ctx.ego_fwd_z * ctx.veh_fwd_x
        if ctx.fwd_dot < 0.0:
            cross = -cross
        if cross * lat_signed <= 0.0:
            return _PASS

        expected_lat = ctx.dist * math.sin(0.5 * road_bend)
        if abs(expected_lat - abs(lat_signed)) > cal.corner_entry_lateral_tol:
            return _PASS
        return _suppress("CornerEntryStationaryFilter")


class CornerEntryStationaryFilterMirrored:
    """Ego mid-corner: stationary target at opposite curve entry (Mode A only; README)."""
    name = "CornerEntryStationaryFilterMirrored"

    def __init__(self, cal: AEBCalibration) -> None:
        self._cal = cal

    def apply(self, ctx: FilterContext) -> FilterResult:
        cal = self._cal
        if ctx.abs_v_speed >= cal.sweep_pass_max_target_speed:
            return _PASS
        if abs(ctx.ego_curvature) < cal.turning_diverge_kappa:
            return _PASS
        if ctx.dist <= cal.corner_entry_min_distance:
            return _PASS

        road_bend = math.acos(max(0.0, min(1.0, abs(ctx.fwd_dot))))
        if road_bend < cal.corner_entry_min_road_bend:
            return _PASS

        implied_kappa = road_bend / ctx.dist
        if implied_kappa <= cal.corner_entry_min_implied_kappa:
            return _PASS

        # Follow-threat: stopped cut-in can sit in OPPO while occupying the
        # corridor (c3c7a529). Latch still has no Mode A seat.
        if ctx.v.id in ctx.follow_threat_ids:
            return _PASS
        if ctx.lane != Lane.EGO:
            if _latched_body_in_lane(ctx, cal):
                return _PASS
            return _suppress("CornerEntryStationaryFilterMirrored")
        return _PASS


class EgoEvasionFilter:
    """Suppress vehicles ego could steer around within 0.1 g (see README bypasses)."""
    name = "EgoEvasionFilter"

    def __init__(self, cal: AEBCalibration) -> None:
        self._cal = cal

    def apply(self, ctx: FilterContext) -> FilterResult:
        if ctx.v.id in ctx.latched_threat_ids:
            return _PASS
        cal = self._cal
        target_moving = any(a.speed > 0.5 for a in ctx.all_target_arcs)
        # Moving oncoming belongs to OppositeLaneFilter; a stationary target
        # facing ego is a parked obstacle, so it runs the check (README).
        if ctx.head_on and target_moving:
            return _PASS
        # In-lane closer: straight |lat|, not Lane.EGO (arc d_abs inflates).
        if (ctx.co_directional or not target_moving) and in_lane_closing(
                ctx.dx, ctx.dz, ctx.ego_fwd_x, ctx.ego_fwd_z, ctx.ego_speed,
                ctx.v_travel_speed, ctx.fwd_dot, cal.lane_half_width,
                cal.aeb_min_closing_ms):
            return _PASS
        # The same rescue along a road-bent ego path: a crashed car in ego's lane
        # round a bend is not something a 0.08 g swerve "clears" (README road-bent).
        if not target_moving and _in_lane_closing_on_bent_path(ctx, cal):
            return _PASS
        # And by position alone: a stopped body the map holds on ego's own track (README).
        if not target_moving and cal.lane_track_stationary and lane_track_held(ctx, cal):
            return _pass("lane_track")
        # Trailer swing: out-of-lane co-dir mover with a body in-lane (README).
        if (ctx.lane != Lane.EGO
                and ctx.co_directional
                and target_moving
                and _any_body_in_ego_lane(
                    ctx.ego_arc, ctx.all_target_arcs, cal.lane_half_width)):
            return _PASS
        # follow_threat is exempt at low ego speed only (README follow-threat flag).
        if (ctx.v.id in ctx.follow_threat_ids
                and ctx.ego_speed * 3.6 <= cal.follow_threat_evasion_exempt_kmh):
            return _PASS
        if ctx.ego_evasion_left is None or ctx.ego_evasion_right is None:
            return _PASS

        for arc_idx, base_target_arc in enumerate(ctx.all_target_arcs):
            # Use Fix A effective padding for near-head-on own-lane vehicles
            if ctx.near_head_on and ctx.lane in (Lane.OPPOSITE_OR_OUTER, Lane.OFF_ROAD):
                effective_padding = ctx.cross_padding * cal.near_head_on_cross_scale
                cross_arcs = _apply_cross_zone(base_target_arc, effective_padding, cal)
            else:
                cross_arcs = (ctx.precomputed_cross_arcs[arc_idx]
                              if ctx.precomputed_cross_arcs else
                              _apply_cross_zone(base_target_arc, ctx.cross_padding, cal))

            unbraked_hit = _earliest_hit(
                ctx.ego_arc, cross_arcs, cal.corridor_margin, cal.collision_samples,
                ctx.lateral_gap,
            )
            if unbraked_hit is None:
                continue

            left_hit = _earliest_hit(
                ctx.ego_evasion_left, cross_arcs, 0.0, cal.collision_samples,
            )
            right_hit = _earliest_hit(
                ctx.ego_evasion_right, cross_arcs, 0.0, cal.collision_samples,
            )
            if left_hit is None or right_hit is None:
                return _suppress("EgoEvasionFilter")
        return _PASS


def build_pipeline(cal: AEBCalibration) -> list:
    """Return the ordered list of filter stage instances."""
    # Local import: the gate module builds on this one (README avoidability gate).
    from core.aeb.avoidability import AvoidabilityGate
    from core.aeb.bend_chain import BendChainFilter
    from core.aeb.bend_pose import BendPoseFilter
    from core.aeb.lane_join import map_lane_stages
    from core.aeb.turn_completion import TightTurnFilter, TurnCompletionFilter

    return [
        RangeFilter(cal),
        ElevationFilter(cal),
        LowSpeedTrailerFilter(cal),
        LaneClassifier(cal),
        AvoidabilityGate(OppositeLaneFilter(cal), cal, oncoming=True),
        OppositeLaneFilterMirrored(cal),
        CoDirectionalDivergeFilter(cal),
        TurningCrossTrafficFilter(cal),
        TurnCompletionFilter(cal),
        AvoidabilityGate(OutOfLaneParallelFilter(cal), cal),
        AvoidabilityGate(TmpCrossTrafficFilter(cal), cal, crossing=True),
        AvoidabilityGate(SweepPassFilter(cal), cal),
        AvoidabilityGate(CornerEntryStationaryFilter(cal), cal),
        AvoidabilityGate(CornerEntryStationaryFilterMirrored(cal), cal),
        AvoidabilityGate(BendChainFilter(cal), cal),
        BendPoseFilter(cal),
        TightTurnFilter(cal),
        EgoEvasionFilter(cal),
        *map_lane_stages(cal),
    ]

