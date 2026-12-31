"""Avoidability gate: a guessed drop of a parked body ends at the braking deadline.

The wrapped stages drop a stationary body on a guess about ego's own path. The
guess stands while AEB could still stop short of the body if it is wrong. See
``core/aeb/README.md``, "Avoidability gate".
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

from core.aeb.calibration import AEBCalibration
from core.aeb.cross_zone import _apply_cross_zone
from core.aeb.filters import (
    _PASS, FilterResult, _earliest_hit, bend_miss, lane_clear_held, lane_track_held,
)
from core.aeb.lane_frame import Lane
from core.aeb.mover_scan import oncoming_pose_clear
from core.radar.traffic import ArcPath

if TYPE_CHECKING:
    from core.aeb.filters import FilterContext


def _cross_arc_groups(ctx: "FilterContext", cal: AEBCalibration) -> list[ArcPath]:
    """The padded target arcs the collision test uses for this vehicle."""
    fix_a = ctx.near_head_on and ctx.lane in (Lane.OPPOSITE_OR_OUTER, Lane.OFF_ROAD)
    out: list[ArcPath] = []
    for idx, base in enumerate(ctx.all_target_arcs):
        if fix_a:
            out.extend(_apply_cross_zone(
                base, ctx.cross_padding * cal.near_head_on_cross_scale, cal))
        elif ctx.precomputed_cross_arcs:
            out.extend(ctx.precomputed_cross_arcs[idx])
        else:
            out.extend(_apply_cross_zone(base, ctx.cross_padding, cal))
    return out


def _braking_deadline_passed(ctx: "FilterContext", cal: AEBCalibration) -> bool:
    clearance_fn = getattr(ctx, "clearance_fn", None)
    deadline = getattr(ctx, "brake_deadline_ms2", 0.0)
    if (clearance_fn is None or deadline <= 0.0 or getattr(ctx, "ego_arc", None) is None
            or not ctx.all_target_arcs):
        return False
    arcs = _cross_arc_groups(ctx, cal)
    hit = _earliest_hit(ctx.ego_arc, arcs, cal.corridor_margin, cal.collision_samples,
                        ctx.lateral_gap)
    # A body ego already overlaps is no prediction: no steer or brake changes it.
    if hit is None or hit[0] <= 0.0:
        return False
    cres = clearance_fn(arcs)
    return cres is not None and cres.required_ms2 >= deadline


def braking_deadline_passed(ctx: "FilterContext", cal: AEBCalibration) -> bool:
    """AEB engaging now could no longer stop ego short of the predicted hit."""
    verdict = getattr(ctx, "deadline_passed", None)
    if verdict is None:
        verdict = _braking_deadline_passed(ctx, cal)
        ctx.deadline_passed = verdict
    return verdict


def _body_corners(ctx: "FilterContext") -> list[tuple[float, float]]:
    """World corners of the target and each trailer, every body symmetric about its centre."""
    v = ctx.v
    bodies = [(v.position.x, v.position.z, ctx.v_yaw_rad, v.size.length, v.size.width)]
    for tr in getattr(v, "trailers", ()):
        bodies.append((tr.position.x, tr.position.z, math.radians(tr.rotation.euler()[1]),
                       tr.size.length, tr.size.width))
    out: list[tuple[float, float]] = []
    for cx, cz, yaw, length, width in bodies:
        fx, fz = -math.sin(yaw), -math.cos(yaw)
        for sl in (-0.5, 0.5):
            for sw in (-0.5, 0.5):
                out.append((cx + sl * length * fx - sw * width * fz,
                            cz + sl * length * fz + sw * width * fx))
    return out


def measured_miss_inside_body(ctx: "FilterContext") -> bool:
    """Measured CBDR line passes through some body, trailers included; no track fails closed."""
    miss = getattr(ctx, "d_miss", None)
    if miss is None:
        return False
    nx, nz = -ctx.ego_fwd_z, ctx.ego_fwd_x
    side = 1.0 if ctx.dx * nx + ctx.dz * nz >= 0.0 else -1.0
    px, pz = ctx.v.position.x, ctx.v.position.z
    toward = min(side * ((cx - px) * nx + (cz - pz) * nz) for cx, cz in _body_corners(ctx))
    return miss + toward <= ctx.ego_hw


def measured_stationary(ctx: "FilterContext", cal: AEBCalibration) -> bool:
    """Speed field and raw position track both say parked; an unknown track says no."""
    ground = getattr(ctx, "v_ground_meas", None)
    if ground is None:
        return False
    return max(ctx.abs_v_speed, ground) < cal.sweep_pass_max_target_speed


def oncoming_drifting_in(ctx: "FilterContext", cal: AEBCalibration) -> bool:
    """Oncoming whose measured miss line already crosses ego's own width and keeps closing."""
    if not cal.avoidability_gate_oncoming or not (ctx.head_on or ctx.near_head_on):
        return False
    if oncoming_pose_clear(ctx, cal):
        return False
    miss = bend_miss(ctx)
    rate = getattr(ctx, "d_miss_rate", None)
    if miss is None or rate is None:
        return False
    if miss <= ctx.ego_hw and rate <= cal.oncoming_gate_dmiss_rate_mps:
        return True
    return (cal.oncoming_gate_wide_m > 0.0 and miss <= cal.oncoming_gate_wide_m
            and rate <= cal.oncoming_gate_wide_rate_mps
            and ctx.ego_speed >= cal.oncoming_gate_wide_min_speed_ms
            and (cal.oncoming_gate_wide_opposite_lane
                 or getattr(ctx, "lane", None) != Lane.OPPOSITE_OR_OUTER)
            and (ctx.dist <= cal.oncoming_gate_wide_range_m
                 or rate <= cal.oncoming_gate_dmiss_rate_mps))


def tmp_crossing_in(ctx: "FilterContext", cal: AEBCalibration) -> bool:
    """TMP car coming at ego on a measured line through ego's own width (README TMP crossing scope)."""
    if not cal.avoidability_gate_tmp_cross or not (ctx.head_on or ctx.near_head_on):
        return False
    miss = bend_miss(ctx)
    if miss is None or miss > ctx.ego_hw:
        return False
    if ctx.fwd_dot >= cal.tmp_cross_gate_min_fwd_dot:
        return True
    # Head on: only a car already on ego's own path; one passing in its lane is the ordinary pass.
    return abs(-ctx.dx * ctx.ego_fwd_z + ctx.dz * ctx.ego_fwd_x) <= cal.tmp_cross_gate_head_on_lat_m


def lane_track_dead(ctx: "FilterContext", cal: AEBCalibration) -> bool:
    """The map holds the body on ego's own track, its centreline within ``lane_track_dead_m`` (README)."""
    sight = getattr(ctx, "lane_sight", None)
    return (sight is not None and sight.reach <= cal.lane_track_dead_m
            and not ctx.head_on and not ctx.reversing and lane_track_held(ctx, cal))


class AvoidabilityGate:
    """Wraps a stage that drops a stationary body (``oncoming``: a drifting-in car, ``crossing``:
    a TMP crosser) on a guess. The drop stands only while braking could still stop short of the body.
    """

    def __init__(self, inner, cal: AEBCalibration, *, oncoming: bool = False,
                 crossing: bool = False) -> None:
        self._inner = inner
        self._cal = cal
        self.name = inner.name
        self._oncoming = oncoming
        self._crossing = crossing

    def _in_scope(self, ctx: FilterContext) -> bool:
        if self._oncoming:
            return oncoming_drifting_in(ctx, self._cal)
        if self._crossing:
            return tmp_crossing_in(ctx, self._cal)
        return measured_stationary(ctx, self._cal)

    def apply(self, ctx: FilterContext) -> FilterResult:
        res = self._inner.apply(ctx)
        cal = self._cal
        if (res.suppressed and self._crossing and cal.avoidability_gate_enabled
                and cal.avoidability_gate_tmp_cross):
            # Local import: the trapped test builds on this module's deadline.
            from core.aeb.trapped_crosser import trapped_crosser
            if trapped_crosser(ctx, cal):
                ctx.deadline_released = True
                return _PASS
        parked = not (self._oncoming or self._crossing)
        # A parked body the map holds on ego's own track is not beside ego's path (README lane track).
        if (res.suppressed and parked and cal.lane_track_stationary
                and ctx.abs_v_speed < cal.sweep_pass_max_target_speed
                and lane_track_held(ctx, cal)):
            return _PASS
        if (res.suppressed and cal.avoidability_gate_enabled
                and not (parked and lane_clear_held(ctx, cal))
                and self._in_scope(ctx)
                and measured_miss_inside_body(ctx)
                and braking_deadline_passed(ctx, cal)):
            ctx.deadline_released = True
            ctx.crossing_released = self._crossing
            return _PASS
        return res
