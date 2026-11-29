"""Lane-entry scan paths for OutOfLaneParallelFilter (README OutOfLaneParallelFilter, mover scan)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from core.aeb.calibration import AEBCalibration
from core.aeb.lane_frame import project_to_ego_arc
from core.radar.bent_path import offset_curvature

if TYPE_CHECKING:
    from core.aeb.filters import FilterContext
    from core.radar.traffic import ArcPath


def _scan_seconds(ctx: "FilterContext", cal: AEBCalibration) -> float | None:
    """How far ahead the arc of a mover a lane or more over is believed; None for the whole arc."""
    scan_s = cal.out_of_lane_mover_scan_s
    if scan_s is None or ctx.ego_speed * 3.6 < cal.out_of_lane_mover_scan_min_kmh:
        return None
    d_now = project_to_ego_arc(ctx.ego_arc, ctx.v.position.x, ctx.v.position.z)[1]
    if d_now < cal.out_of_lane_mover_scan_min_d_m:
        return None
    if cal.out_of_lane_mover_far_scan_s is not None and d_now >= cal.out_of_lane_mover_far_d_m:
        # A car crossing lanes this fast keeps the near scan: the far one would see a lane of it.
        if _lateral_closing_ms(ctx) < cal.out_of_lane_mover_far_max_closing_ms:
            return cal.out_of_lane_mover_far_scan_s
    return scan_s


def _lateral_closing_ms(ctx: "FilterContext") -> float:
    """Target's own sideways speed toward ego's line, in ego's frame (heading times speed)."""
    lat = -ctx.dx * ctx.ego_fwd_z + ctx.dz * ctx.ego_fwd_x
    v_right = ctx.v_travel_speed * (-ctx.veh_fwd_x * ctx.ego_fwd_z + ctx.veh_fwd_z * ctx.ego_fwd_x)
    return -math.copysign(1.0, lat) * v_right


def far_lane_mover(ctx: "FilterContext", cal: AEBCalibration, bypass: str) -> bool:
    """A co-directional mover a lane off ego's arc by circle and line, when the scan outranks
    the OOLP ``bypass`` ("follow" or "los")."""
    on = cal.out_of_lane_mover_follow_scan if bypass == "follow" else cal.out_of_lane_mover_los_scan
    if (not on or cal.out_of_lane_mover_scan_s is None or not ctx.co_directional
            or ctx.abs_v_speed * 3.6 < max(cal.out_of_lane_mover_bypass_min_kmh, 3.6 * cal.sweep_pass_max_target_speed)
            or ctx.fwd_dot < cal.out_of_lane_mover_bypass_min_dot
            or ctx.ego_speed * 3.6 < cal.out_of_lane_mover_scan_min_kmh):
        return False
    arc, x, z = ctx.ego_arc, ctx.v.position.x, ctx.v.position.z
    if project_to_ego_arc(arc, x, z)[1] < cal.out_of_lane_mover_scan_min_d_m:
        return False
    if getattr(arc, "bent", False) or arc.is_straight:
        return True
    # A lead round a bend sits far off ego's straight line but on its circle.
    return abs(arc.radius - math.hypot(x - arc.center_x, z - arc.center_z)) >= cal.out_of_lane_mover_scan_min_d_m


def scan_arcs(ctx: "FilterContext", cal: AEBCalibration,
              stationary: bool) -> list[tuple["ArcPath", float]]:
    """(arc, horizon) per target body for the predicted-centre lane scan."""
    scan_s = None if stationary else _scan_seconds(ctx, cal)
    if scan_s is None:
        return [(arc, arc.horizon) for arc in ctx.all_target_arcs]
    cap = cal.out_of_lane_mover_max_lat_ms2
    out = []
    for arc in ctx.all_target_arcs:
        sp2 = arc.speed * arc.speed
        # A curvature past a drivable lateral acceleration is a measurement spike, not a path.
        if cap is not None and sp2 > 1.0 and abs(arc.curvature) * sp2 > cap:
            arc = offset_curvature(arc, math.copysign(cap / sp2, arc.curvature) - arc.curvature)
        out.append((arc, min(arc.horizon, scan_s)))
    return out
