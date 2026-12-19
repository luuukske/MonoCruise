"""Cross-traffic filtering and turn completion for vehicles turning beside ego.

A held turn keeps rotating past anti-parallel and curls into ego's lane. See
``core/aeb/README.md``, "TurnCompletionFilter".
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

from core.aeb.calibration import AEBCalibration
from core.aeb.filters import (
    _PASS, FilterResult, _apply_cross_zone, _earliest_hit, _is_approaching,
    _latched_body_in_lane, _suppress, travel_sign,
)
from core.aeb.lane_frame import Lane, _any_body_in_ego_lane, project_to_ego_arc
from core.radar.traffic import build_arc

if TYPE_CHECKING:
    from core.aeb.filters import FilterContext


def turning_cross_traffic(ctx: "FilterContext", cal: AEBCalibration) -> FilterResult:
    if ctx.head_on or ctx.co_directional or _latched_body_in_lane(ctx, cal):
        return _PASS
    opening_rig = (
        not ctx.v.is_tmp and bool(ctx.v.trailers) and not ctx.reversing
        and ctx.v.id not in ctx.latched_threat_ids
        and not getattr(ctx.v, "crash_confirmed", False)
        and abs(ctx.ego_speed) < 3.0
        and ctx.d_miss is not None and ctx.d_miss >= cal.lane_separation
        and ctx.d_miss_rate is not None and ctx.d_miss_rate > 0.0
    )
    halo_only_trailer = False
    for arc_idx, base_target_arc in enumerate(ctx.all_target_arcs):
        if base_target_arc.speed <= 0.5:
            continue
        cross_arcs = (ctx.precomputed_cross_arcs[arc_idx]
                      if ctx.precomputed_cross_arcs else
                      _apply_cross_zone(base_target_arc, ctx.cross_padding, cal))
        unbraked_hit = _earliest_hit(
            ctx.ego_arc, cross_arcs, cal.corridor_margin, cal.collision_samples, ctx.lateral_gap,
        )
        if unbraked_hit is None:
            continue
        turning = abs(base_target_arc.curvature) > cal.turning_diverge_kappa
        if opening_rig and turning and arc_idx > 0 and _earliest_hit(
                ctx.ego_arc, [base_target_arc], 0.0,
                cal.collision_samples, ctx.lateral_gap) is None:
            halo_only_trailer = True
            continue
        opening_rig = False
        if turning and not _is_approaching(
                ctx.ego_arc, base_target_arc, unbraked_hit[0],
                dip_samples=cal.diverge_dip_samples, dip_active=ctx.lane == Lane.EGO):
            return _suppress("TurningCrossTrafficFilter")
        if turning and _earliest_hit(
                ctx.ego_arc, [base_target_arc], cal.corridor_margin,
                cal.collision_samples, ctx.lateral_gap) is None:
            return _suppress("TurningCrossTrafficFilter")
    return _suppress("TurningCrossTrafficFilter") if opening_rig and halo_only_trailer else _PASS


def turn_completed_path(
    ctx: "FilterContext", cal: AEBCalibration, n: int = 24, kappa_scale: float = 1.0,
) -> list[tuple[float, float, float, float]] | None:
    """(x, z, ux, uz) samples of a target that turns until anti-parallel to ego, then holds.

    None when the target is not turning toward anti-parallel.
    """
    v = ctx.v
    kappa = abs(ctx.v_curvature) * kappa_scale
    length = ctx.abs_v_speed * ctx.dynamic_horizon
    if length < 1.0 or kappa < 1e-6:
        return None
    sign = travel_sign(v.speed, cal)
    ux, uz = sign * ctx.veh_fwd_x, sign * ctx.veh_fwd_z
    # Turn direction from the target's own arc, not heading_at_dist (README arc headings).
    probe = build_arc(v.position.x, v.position.z, ctx.v_yaw_rad, v.speed,
                      ctx.v_curvature, 0.5, ctx.dynamic_horizon)
    px, pz = probe.position_at_dist(min(2.0, probe.arc_length))
    turn = ux * (pz - v.position.z) - uz * (px - v.position.x)
    if abs(turn) < 1e-9:
        return None
    rot = math.copysign(kappa, turn)
    ax, az = -ctx.ego_fwd_x, -ctx.ego_fwd_z
    step = length / n
    c, s = math.cos(rot * step), math.sin(rot * step)
    # Rotating toward anti-parallel raises u . (-ego_fwd).
    if (ux * c - uz * s) * ax + (ux * s + uz * c) * az <= ux * ax + uz * az:
        return None
    x, z = v.position.x, v.position.z
    out = [(x, z, ux, uz)]
    turning = True
    for _ in range(n):
        if turning:
            nx, nz = ux * c - uz * s, ux * s + uz * c
            if nx * ax + nz * az < ux * ax + uz * az:
                turning = False
            else:
                ux, uz = nx, nz
        x += ux * step
        z += uz * step
        out.append((x, z, ux, uz))
    return out


class TurnCompletionFilter:
    """Crosser turning into the oncoming lane whose turn-then-hold path misses ego's corridor."""
    name = "TurnCompletionFilter"

    def __init__(self, cal: AEBCalibration) -> None:
        self._cal = cal

    def apply(self, ctx: "FilterContext") -> FilterResult:
        cal = self._cal
        if not cal.turn_complete_enabled:
            return _PASS
        if ctx.head_on or ctx.co_directional or ctx.reversing:
            return _PASS
        if ctx.v.id in ctx.latched_threat_ids or ctx.v.id in ctx.follow_threat_ids:
            return _PASS
        # A rig settling on its own side off-tracks away from ego's line (README settle lane).
        if (ctx.v.is_trailer or ctx.v.trailers) and not cal.turn_settle_rigs:
            return _PASS
        if (ctx.abs_v_speed < cal.turn_complete_min_speed_ms
                or abs(ctx.v_curvature) < cal.turn_complete_min_kappa):
            return _PASS
        if ctx.lane == Lane.EGO or _any_body_in_ego_lane(
                ctx.ego_arc, ctx.all_target_arcs, cal.lane_half_width):
            return _PASS
        path = turn_completed_path(ctx, cal)
        if path is None:
            return _PASS
        bar = (ctx.ego_hw + ctx.v.size.width / 2.0 + cal.corridor_margin
               + cal.turn_complete_clear_m)
        half_len = ctx.v.size.length / 2.0
        arc = ctx.ego_arc
        settle = 0.0 if getattr(ctx.v, "crash_confirmed", False) else cal.turn_settle_lane_m
        side0 = _signed_offset(arc, ctx.v.position.x, ctx.v.position.z) if settle > 0.0 else 0.0
        # A car still a lane or more off settles in the lane on its own side (README settle lane).
        settle = settle if abs(side0) >= settle else 0.0
        rig = ctx.v.is_trailer or bool(ctx.v.trailers)
        if rig and settle <= 0.0:
            return _PASS
        if _reaches_corridor(path, arc, bar, half_len, side0 if settle > 0.0 else 0.0):
            # A turn tightens as it goes: a little more keeps a settler on its side (README).
            if settle <= 0.0 or not _tightened_turn_settles(ctx, cal, arc, bar, half_len):
                return _PASS
        return _suppress("TurnCompletionFilter")


def _reaches_corridor(path, arc, bar: float, half_len: float, side0: float) -> bool:
    """A body sample inside the corridor bar; with ``side0`` set, only one across ego's line."""
    reach = arc.arc_length
    for x, z, ux, uz in path:
        for off in (-half_len, 0.0, half_len):
            px, pz = x + off * ux, z + off * uz
            s, d_abs = project_to_ego_arc(arc, px, pz)
            if not 0.0 <= s <= reach or d_abs >= bar:
                continue
            if side0 == 0.0 or _signed_offset(arc, px, pz) * side0 <= 0.0:
                return True
    return False


def _tightened_turn_settles(ctx: "FilterContext", cal: AEBCalibration, arc, bar: float,
                            half_len: float) -> bool:
    """The tightest turn traffic makes, from the turn it shows, keeps its body out of the corridor."""
    d_miss = getattr(ctx, "d_miss", None)
    rate = getattr(ctx, "d_miss_rate", None)
    # A measured line closing through ego's width outranks the guess.
    if (d_miss is not None and rate is not None and d_miss <= ctx.ego_hw
            and rate <= cal.turn_settle_tighten_keep_rate_mps):
        return False
    kappa = abs(ctx.v_curvature)
    scale = min(cal.turn_settle_tighten_scale,
                cal.turn_settle_tighten_ms2 / max(kappa * ctx.abs_v_speed ** 2, 1e-9),
                cal.turn_settle_tighten_max_kappa / max(kappa, 1e-9))
    if scale <= 1.0:
        return False
    path = turn_completed_path(ctx, cal, kappa_scale=scale)
    return path is not None and not _reaches_corridor(path, arc, bar, half_len, 0.0)


def _signed_offset(arc, x: float, z: float) -> float:
    """Offset of (x, z) from ego's path, positive on the side its own tangent turns left of."""
    s, _ = project_to_ego_arc(arc, x, z)
    s = min(max(s, 0.0), max(arc.arc_length - 0.5, 0.0))
    ax, az = arc.position_at_dist(s)
    bx, bz = arc.position_at_dist(s + 0.5)
    tx, tz = bx - ax, bz - az
    if abs(tx) + abs(tz) < 1e-9:
        tx, tz = getattr(arc, "fwd_x", 0.0), getattr(arc, "fwd_z", 1.0)
    return (tx * (z - az) - tz * (x - ax)) / max(math.hypot(tx, tz), 1e-9)


def _ego_settle_path(ctx: "FilterContext", ux: float, uz: float, step: float = 0.5,
                     tail_m: float = 30.0) -> tuple[list[tuple[float, float]], float] | None:
    """Ego turned at its curvature until parallel to (ux, uz), then held ``tail_m``: the points and
    the end heading's dot with (ux, uz). None when ego does not come parallel within 120 m."""
    arc = ctx.ego_arc
    x, z, fx, fz = arc.start_x, arc.start_z, arc.fwd_x, arc.fwd_z
    px, pz = arc.position_at_dist(min(2.0, arc.arc_length))
    turn = fx * (pz - z) - fz * (px - x)
    if abs(turn) < 1e-9:
        return None
    rot = math.copysign(abs(ctx.ego_curvature), turn) * step
    c, s = math.cos(rot), math.sin(rot)
    pts = [(x, z)]
    for _ in range(min(int(math.pi / max(abs(rot), 1e-6)), int(120.0 / step))):
        nfx, nfz = fx * c - fz * s, fx * s + fz * c
        if (fx * uz - fz * ux) * (nfx * uz - nfz * ux) <= 0.0:
            for _ in range(int(tail_m / step)):
                x += fx * step
                z += fz * step
                pts.append((x, z))
            return pts, nfx * ux + nfz * uz
        fx, fz = nfx, nfz
        x += fx * step
        z += fz * step
        pts.append((x, z))
    return None


def _ego_settle_offset(ctx: "FilterContext") -> float | None:
    """Least offset of ego's turn-then-hold path from a straight target's line; None unless ego
    ends running against the target."""
    sign = travel_sign(ctx.v.speed, ctx.cal)
    ux, uz = ctx.veh_fwd_x * sign, ctx.veh_fwd_z * sign
    got = _ego_settle_path(ctx, ux, uz)
    if got is None or got[1] > 0.0:
        return None
    tx, tz = ctx.v.position.x, ctx.v.position.z
    return min(abs((x - tx) * uz - (z - tz) * ux) for x, z in got[0])


class EgoSettleFilter:
    """Ego turning onto a road settles in its own lane beside the traffic on it (README ego settle)."""
    name = "EgoSettleFilter"

    def __init__(self, cal: AEBCalibration) -> None:
        self._cal = cal

    def apply(self, ctx: "FilterContext") -> FilterResult:
        cal = self._cal
        if cal.ego_settle_lane_m <= 0.0 or abs(ctx.ego_curvature) < cal.ego_settle_min_kappa:
            return _PASS
        if ctx.co_directional or ctx.reversing or ctx.abs_v_speed < cal.turn_complete_min_speed_ms:
            return _PASS
        if abs(ctx.v_curvature) >= cal.turn_complete_min_kappa:
            return _PASS
        if (ctx.v.id in ctx.latched_threat_ids or ctx.v.id in ctx.follow_threat_ids
                or getattr(ctx.v, "crash_confirmed", False)):
            return _PASS
        if ctx.lane == Lane.EGO or _any_body_in_ego_lane(
                ctx.ego_arc, ctx.all_target_arcs, cal.lane_half_width):
            return _PASS
        least = _ego_settle_offset(ctx)
        if least is None or least < cal.ego_settle_lane_m:
            return _PASS
        return _suppress(self.name)


class TightTurnFilter:
    """Walking-pace turn: the arc wraps onto bodies the measured line says ego pulls away from."""
    name = "TightTurnFilter"

    def __init__(self, cal: AEBCalibration) -> None:
        self._cal = cal

    def apply(self, ctx: "FilterContext") -> FilterResult:
        from core.aeb.avoidability import braking_deadline_passed, measured_miss_inside_body
        cal = self._cal
        if not cal.tight_turn_enabled or abs(ctx.ego_curvature) < cal.tight_turn_min_kappa:
            return _PASS
        if ctx.v.id in ctx.latched_threat_ids or ctx.v.id in ctx.follow_threat_ids:
            return _PASS
        rate = getattr(ctx, "d_miss_rate", None)
        if getattr(ctx, "d_miss", None) is None or rate is None or rate < cal.tight_turn_min_rate_mps:
            return _PASS
        # The guess ends where braking could no longer stop short (README avoidability gate).
        if measured_miss_inside_body(ctx) and braking_deadline_passed(ctx, cal):
            ctx.deadline_released = True
            return _PASS
        return _suppress("TightTurnFilter")
