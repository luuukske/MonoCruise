"""Movers beside ego's path that can still straighten up there (README Adjacent settle)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from core.aeb.calibration import AEBCalibration
from core.aeb.filters import _PASS, FilterResult, _suppress, travel_sign

if TYPE_CHECKING:
    from core.aeb.filters import FilterContext
    from core.radar.traffic import ArcPath


def path_frame(arc: "ArcPath", x: float, z: float) -> tuple[float, float, float, float]:
    """``(s, offset right of ego's path, tangent x, tangent z)`` of a point, on the path's own curve."""
    if getattr(arc, "bent", False):
        s, right = arc.project(x, z)
        at = min(max(s, 0.0), max(arc.arc_length - 0.5, 0.0))
        ax, az = arc.position_at_dist(at)
        bx, bz = arc.position_at_dist(at + 0.5)
        n = math.hypot(bx - ax, bz - az)
        if n < 1e-6:
            return s, right, arc.fwd_x, arc.fwd_z
        return s, right, (bx - ax) / n, (bz - az) / n
    dx, dz = x - arc.start_x, z - arc.start_z
    fx, fz = arc.fwd_x, arc.fwd_z
    if arc.is_straight:
        return dx * fx + dz * fz, dz * fx - dx * fz, fx, fz
    ux, uz = x - arc.center_x, z - arc.center_z
    r = math.hypot(ux, uz) or 1e-6
    ux, uz = ux / r, uz / r
    u0x, u0z = (arc.start_x - arc.center_x) / arc.radius, (arc.start_z - arc.center_z) / arc.radius
    s = arc.radius * math.atan2(ux * fx + uz * fz, ux * u0x + uz * u0z)
    # Outward from the centre is ego's right in a left turn and its left in a right turn.
    out = 1.0 if u0z * fx - u0x * fz > 0.0 else -1.0
    return s, out * (r - arc.radius), out * uz, -out * ux


def side_gap_and_rate(ctx: "FilterContext") -> tuple[float, float]:
    """Clear sideways room between ego's path and the whole rig, and how fast it is closing.

    The rate is the rig's heading against the path's tangent: a rate off its position track
    jumps with ego's own curvature estimate. Corners behind ego's rear do not count.
    """
    arc, v = ctx.ego_arc, ctx.v
    _, right, tx, tz = path_frame(arc, v.position.x, v.position.z)
    side = 1.0 if right >= 0.0 else -1.0
    sign = travel_sign(v.speed, ctx.cal)
    vx, vz = sign * ctx.veh_fwd_x, sign * ctx.veh_fwd_z
    rate = -side * ctx.abs_v_speed * (vz * tx - vx * tz)
    gap = math.inf
    for body in ctx.all_target_arcs:
        fx, fz = -math.sin(body.yaw_rad), -math.cos(body.yaw_rad)
        for along in (body.fwd_len, 0.0, -body.back_len):
            for w in (body.half_width, -body.half_width):
                s, off, _, _ = path_frame(
                    arc, body.start_x + along * fx - w * fz, body.start_z + along * fz + w * fx)
                if s >= -arc.back_len:
                    gap = min(gap, side * off - ctx.ego_hw)
    return gap, rate


def near_certain(ctx: "FilterContext", gap: float, rate: float, cal: AEBCalibration) -> bool:
    """A vehicle ego is running up on that crawls, needs a firm steer to stay out of ego's path, or
    is about to be in it on a line that hits."""
    if ctx.ego_speed - ctx.abs_v_speed < cal.adjacent_settle_slower_ms:
        return False
    if (ctx.abs_v_speed < cal.adjacent_settle_crawl_ms
            or (rate > 0.0 and rate * rate >= 2.0 * cal.adjacent_settle_slower_ms2 * gap)):
        return True
    return (rate >= cal.adjacent_settle_min_rate_ms and gap <= rate * cal.adjacent_settle_enter_s
            and (ctx.d_miss is None or ctx.d_miss <= cal.adjacent_settle_miss_m))


class AdjacentSettleFilter:
    name = "AdjacentSettleFilter"

    def __init__(self, cal: AEBCalibration) -> None:
        self._cal = cal

    def apply(self, ctx: "FilterContext") -> FilterResult:
        cal = self._cal
        if (not cal.adjacent_settle_enabled or ctx.fwd_dot < cal.adjacent_settle_min_dot
                or ctx.abs_v_speed < cal.adjacent_settle_min_speed_ms):
            return _PASS
        # A body AEB already brakes for, or one that crashed, is never credited with steering away.
        if ctx.v.id in ctx.latched_threat_ids or getattr(ctx.v, "crash_confirmed", False):
            return _PASS
        gap, rate = side_gap_and_rate(ctx)
        if gap <= 0.0 or (rate > 0.0 and rate * rate >= 2.0 * cal.adjacent_settle_ms2 * gap):
            return _PASS
        return _PASS if near_certain(ctx, gap, rate, cal) else _suppress(self.name)
