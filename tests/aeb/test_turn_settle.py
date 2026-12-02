"""Settle lane, ego settle and the oncoming bend pose: a turn ends in a lane, not across it.

README "TurnCompletionFilter" (settle lane), "EgoSettleFilter" and "OppositeLaneFilter"
(oncoming pose, shared bend).
"""
from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

from core.aeb.calibration import DEFAULT as CAL
from core.aeb.filters import build_pipeline
from core.aeb.lane_frame import Lane
from core.aeb.mover_scan import _bend_lane_clear, oncoming_pose_clear
from core.aeb.turn_completion import EgoSettleFilter, TurnCompletionFilter
from core.radar.traffic import build_arc

_R = 17.0
_V = 9.0
_EGO_V = 10.0
_Z0 = -30.0


def _yaw(fx: float, fz: float) -> float:
    """Yaw whose heading (-sin, -cos) points along (fx, fz)."""
    return math.atan2(-fx, -fz)


def _vehicle(vid, x, z, speed, *, trailers=(), crash=False):
    return SimpleNamespace(
        id=vid, position=SimpleNamespace(x=x, z=z), speed=speed,
        size=SimpleNamespace(length=4.5, width=1.9), trailers=list(trailers), is_trailer=False,
        crash_confirmed=crash,
    )


def _turner(x: float, speed: float = _V, d_miss=None, d_miss_rate=None, **kw):
    """Ego at the origin heading -z; a car 30 m ahead at ``x`` driving +x and turning toward ego."""
    ego_arc = build_arc(0.0, 0.0, 0.0, _EGO_V, 0.0, CAL.ego_half_width, 3.0)
    yaw = _yaw(1.0, 0.0)
    kappa = next(k for k in (1.0 / _R, -1.0 / _R)
                 if build_arc(x, _Z0, yaw, speed, k, 0.9, 3.0).position_at_dist(2.0)[1] > _Z0)
    body = build_arc(x, _Z0, yaw, speed, kappa, 0.9, 3.0, fwd_len=2.25, back_len=2.25)
    return SimpleNamespace(
        v=_vehicle(11, x, _Z0, speed, **kw), v_yaw_rad=yaw, veh_fwd_x=1.0, veh_fwd_z=0.0,
        abs_v_speed=speed, v_curvature=kappa, dx=x, dz=_Z0, ego_fwd_x=0.0, ego_fwd_z=-1.0,
        ego_hw=CAL.ego_half_width, ego_arc=ego_arc, ego_speed=_EGO_V, ego_curvature=0.0,
        all_target_arcs=[body], lane=Lane.OFF_ROAD, dynamic_horizon=3.0, head_on=False,
        near_head_on=False, co_directional=False, reversing=False,
        latched_threat_ids=set(), follow_threat_ids=set(), cal=CAL,
        d_miss=d_miss, d_miss_rate=d_miss_rate,
    )


def _tc(ctx, cal=CAL) -> bool:
    return TurnCompletionFilter(cal).apply(ctx).suppressed


def test_a_turner_ending_inside_the_bar_on_its_own_side_settles_in_its_lane():
    # Its held turn ends 2 m left of ego's line: inside the corridor bar, never across it.
    ctx = _turner(-2.0 - _R)
    assert not _tc(ctx, replace(CAL, turn_settle_lane_m=0.0))
    assert _tc(ctx)


def test_a_turn_that_crosses_ego_line_is_still_kept():
    assert not _tc(_turner(-12.0))


def test_a_crashed_car_spinning_in_front_is_never_settled():
    assert not _tc(_turner(-2.0 - _R, crash=True))


def test_a_turning_rig_settles_only_with_the_rig_switch():
    ctx = _turner(-2.0 - _R, trailers=[object()])
    assert _tc(ctx)
    assert not _tc(ctx, replace(CAL, turn_settle_rigs=False))


def test_a_turner_that_can_finish_its_turn_clear_of_ego_is_dropped():
    # 14 m off at 7 m/s: its held turn crosses ego's line, a turn traffic makes stays clear.
    ctx = _turner(-14.0, speed=7.0)
    assert _tc(ctx)
    assert not _tc(ctx, replace(CAL, turn_settle_tighten_scale=1.0))


def test_a_turner_that_could_only_stay_clear_on_a_harder_turn_than_traffic_makes_is_kept():
    # The same turn at 11 m/s would need more sideways accel than the measured envelope.
    assert not _tc(_turner(-14.0, speed=11.0))


def test_a_tightening_turner_on_a_measured_line_through_ego_is_kept():
    assert not _tc(_turner(-14.0, speed=7.0, d_miss=0.3, d_miss_rate=-2.0))
    assert _tc(_turner(-14.0, speed=7.0, d_miss=0.3, d_miss_rate=0.5))


def test_a_crashed_car_is_never_settled_on_a_tighter_turn():
    assert not _tc(_turner(-14.0, speed=7.0, crash=True))


def _ego_turn(side_m: float, *, against: bool = True, kappa: float = 0.05):
    """Ego turning at ``kappa``; a straight car on the line ego holds after a quarter turn,
    ``side_m`` beyond it (positive: away from the turn centre)."""
    arc = build_arc(0.0, 0.0, 0.0, _EGO_V, kappa, CAL.ego_half_width, 5.0)
    quarter = 0.5 * math.pi / kappa
    ax, az = arc.position_at_dist(quarter)
    bx, bz = arc.position_at_dist(quarter + 0.5)
    dx, dz = (bx - ax) / 0.5, (bz - az) / 0.5
    norm = math.hypot(dx, dz)
    dx, dz = dx / norm, dz / norm
    cx, cz = arc.position_at_dist(quarter - 0.5)
    # Normal pointing away from the centre: the earlier arc lies on the centre side.
    nx, nz = -dz, dx
    if (cx - ax) * nx + (cz - az) * nz > 0.0:
        nx, nz = -nx, -nz
    tx, tz = ax + side_m * nx + 20.0 * dx, az + side_m * nz + 20.0 * dz
    fx, fz = (-dx, -dz) if against else (dx, dz)
    yaw = _yaw(fx, fz)
    body = build_arc(tx, tz, yaw, _V, 0.0, 0.9, 3.0, fwd_len=2.25, back_len=2.25)
    return SimpleNamespace(
        v=_vehicle(21, tx, tz, _V), v_yaw_rad=yaw, veh_fwd_x=fx, veh_fwd_z=fz, abs_v_speed=_V,
        v_curvature=0.0, ego_arc=arc, ego_curvature=kappa, all_target_arcs=[body],
        lane=Lane.OFF_ROAD, co_directional=False, reversing=False, cal=CAL,
        latched_threat_ids=set(), follow_threat_ids=set(),
    )


def test_ego_turning_into_its_own_lane_beside_the_traffic_drops_it():
    assert EgoSettleFilter(CAL).apply(_ego_turn(4.0)).suppressed
    assert not EgoSettleFilter(replace(CAL, ego_settle_lane_m=0.0)).apply(_ego_turn(4.0)).suppressed


def test_ego_turn_that_crosses_the_traffic_line_is_kept():
    assert not EgoSettleFilter(CAL).apply(_ego_turn(-4.0)).suppressed


def test_ego_merging_into_the_traffic_direction_is_kept():
    assert not EgoSettleFilter(CAL).apply(_ego_turn(4.0, against=False)).suppressed


def test_ego_settle_runs_right_after_turn_completion():
    names = [s.name for s in build_pipeline(CAL)]
    assert names.index("EgoSettleFilter") == names.index("TurnCompletionFilter") + 1


def _bend(radial_m: float, off_deg: float = 0.0, kappa: float = 0.01):
    """Ego on a circle of curvature ``kappa``; an oncoming car 40 m round it, ``radial_m``
    outside it, heading against the circle's tangent there turned by ``off_deg``."""
    arc = build_arc(0.0, 0.0, 0.0, 20.0, kappa, CAL.ego_half_width, 4.0)
    ax, az = arc.position_at_dist(40.0)
    bx, bz = arc.position_at_dist(40.5)
    tx, tz = (bx - ax) / 0.5, (bz - az) / 0.5
    ux, uz = ax - arc.center_x, az - arc.center_z
    r = math.hypot(ux, uz)
    px, pz = ax + radial_m * ux / r, az + radial_m * uz / r
    a = math.radians(off_deg)
    fx, fz = -(tx * math.cos(a) - tz * math.sin(a)), -(tx * math.sin(a) + tz * math.cos(a))
    return SimpleNamespace(
        v=_vehicle(31, px, pz, 15.0), veh_fwd_x=fx, veh_fwd_z=fz, abs_v_speed=15.0,
        head_on=True, near_head_on=True, ego_arc=arc, dx=px, dz=pz, ego_fwd_x=arc.fwd_x,
        ego_fwd_z=arc.fwd_z, fwd_dot=fx * arc.fwd_x + fz * arc.fwd_z,
    )


def test_an_oncoming_car_following_ego_bend_a_lane_out_is_clear():
    assert oncoming_pose_clear(_bend(4.8), CAL)
    assert not oncoming_pose_clear(_bend(4.8), replace(CAL, oncoming_pose_bend_deg=0.0))


def test_the_bend_pose_needs_a_lane_of_room_and_a_heading_along_the_bend():
    assert not oncoming_pose_clear(_bend(3.5), CAL)
    for off in (-20.0, 20.0):
        assert not _bend_lane_clear(_bend(4.8, off_deg=off), CAL, CAL.oncoming_pose_led_m)
