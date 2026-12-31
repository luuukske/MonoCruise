"""Trapped crosser: a slow TMP body ego hits whatever its driver does with the pedals.

``TmpCrossTrafficFilter`` guesses that a crossing player clears the lane. This is the test
that ends the guess. See ``core/aeb/README.md``, "Trapped crosser".
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

from core.aeb.avoidability import braking_deadline_passed
from core.aeb.calibration import AEBCalibration
from core.radar.traffic import ArcPath, build_arc

if TYPE_CHECKING:
    from core.aeb.filters import FilterContext

_STEP_S = 0.05
_HEADING_PROBE_M = 0.05

# (centre x, centre z, forward x, forward z, front length, back length, half width)
_Rect = tuple[float, float, float, float, float, float, float]


def _overlap(a: _Rect, b: _Rect) -> bool:
    """Separating axis test for two oriented rectangles."""
    rx, rz = b[0] - a[0], b[1] - a[1]
    reach = math.hypot(max(a[4], a[5]), a[6]) + math.hypot(max(b[4], b[5]), b[6])
    if rx * rx + rz * rz > reach * reach:
        return False
    for ax, az in ((a[2], a[3]), (-a[3], a[2]), (b[2], b[3]), (-b[3], b[2])):
        lo_a, hi_a = _span(a, ax, az, 0.0)
        lo_b, hi_b = _span(b, ax, az, rx * ax + rz * az)
        if hi_a < lo_b or hi_b < lo_a:
            return False
    return True


def _span(r: _Rect, ax: float, az: float, centre: float) -> tuple[float, float]:
    along = r[2] * ax + r[3] * az
    side = abs(-r[3] * ax + r[2] * az) * r[6]
    ends = (along * r[4], -along * r[5])
    return centre + min(ends) - side, centre + max(ends) + side


def _pose_at(arc: ArcPath, dist: float) -> tuple[float, float, float, float]:
    """Point and travel direction on the path; near its end the direction is read backwards."""
    ahead = dist + _HEADING_PROBE_M <= arc.arc_length
    lo = dist if ahead else max(arc.arc_length - _HEADING_PROBE_M, 0.0)
    p, a, b = arc.position_at_dist(dist), arc.position_at_dist(lo), arc.position_at_dist(
        lo + _HEADING_PROBE_M)
    span = math.hypot(b[0] - a[0], b[1] - a[1])
    if span < 1e-6:
        return p[0], p[1], arc.fwd_x, arc.fwd_z
    return p[0], p[1], (b[0] - a[0]) / span, (b[1] - a[1]) / span


def _travel(speed: float, accel: float, t: float) -> float:
    """Distance covered at constant accel, standing once stopped."""
    if accel < 0.0:
        t = min(t, -speed / accel)
    return speed * t + 0.5 * accel * t * t


def _hit_on_every_pedal(ctx: "FilterContext", cal: AEBCalibration) -> bool:
    """Ego, unbraked on its own path, hits the body for each pedal and path hypothesis."""
    v = ctx.v
    steps = int(round(cal.trapped_crosser_horizon_s / _STEP_S)) + 1
    ego = ctx.ego_arc
    ego_rects = [
        (*_pose_at(ego, ego.speed * k * _STEP_S), ego.fwd_len, ego.back_len, ctx.ego_hw)
        for k in range(steps)
    ]
    half_len, half_wid = v.size.length / 2.0, v.size.width / 2.0
    speed = abs(v.speed)
    accel = cal.trapped_crosser_accel_ms2
    brake = cal.trapped_crosser_brake_ms2
    reach_m = _travel(speed, accel, cal.trapped_crosser_horizon_s) + 1.0
    # The turn may be yaw jitter or real, so a straight path must hit as well.
    paths = [0.0]
    if abs(ctx.v_curvature) >= cal.turning_diverge_kappa:
        paths.append(ctx.v_curvature)
    for curvature in paths:
        arc = build_arc(v.position.x, v.position.z, ctx.v_yaw_rad,
                        math.copysign(reach_m, v.speed), curvature, half_wid, 1.0)
        for a in (-brake, accel, 0.0, -brake / 2.0, accel / 2.0):
            for k, ego_rect in enumerate(ego_rects):
                pose = _pose_at(arc, _travel(speed, a, k * _STEP_S))
                if _overlap(ego_rect, (*pose, half_len, half_len, half_wid)):
                    # Overlap already: a ghost or a body alongside, nothing to predict.
                    if k == 0:
                        return False
                    break
            else:
                return False
    return True


def trapped_crosser(ctx: "FilterContext", cal: AEBCalibration) -> bool:
    """A slow TMP crosser past ego's braking deadline that no pedal takes out of ego's way."""
    verdict = getattr(ctx, "trapped", None)
    if verdict is None:
        verdict = (
            cal.trapped_crosser_enabled
            and getattr(ctx.v, "is_tmp", False)
            and not (ctx.co_directional or ctx.head_on)
            and ctx.abs_v_speed <= cal.trapped_crosser_max_speed_ms
            and ctx.dist <= cal.trapped_crosser_range_m
            and getattr(ctx, "ego_arc", None) is not None
            and braking_deadline_passed(ctx, cal)
            and _hit_on_every_pedal(ctx, cal)
        )
        ctx.trapped = verdict
    return verdict
