"""A parallel oncoming car a lane off ego's line and circle is judged by its pose, not the measured line.

README "OppositeLaneFilter", oncoming pose: at 4.5 m or more off ego's straight line and its
circle, within about 18 degrees of antiparallel, a measured line through ego no longer keeps
OppositeLaneFilter from dropping it, and the avoidability gate's oncoming scope does not release it.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

import tests.aeb.harness as h
from core.aeb.calibration import DEFAULT as CAL

_OLD = replace(CAL, oncoming_pose_led_m=0.0)


def _drops(monkeypatch, cal, x: float, z: float = 40.0, yaw_deg: float = 0.0,
           ego_kappa: float = 0.0, kappa: float = 0.0) -> bool:
    """One frame, measured line 0.3 m and closing: does OppositeLaneFilter drop vid 1?"""
    orig = h.FilterContext

    def ctx_with(**kw):
        ctx = orig(**kw)
        ctx.d_miss, ctx.d_miss_rate = 0.3, -2.0
        return ctx

    monkeypatch.setattr(h, "FilterContext", ctx_with)
    ego = h.EgoState(x=0.0, y=0.0, z=0.0, yaw_norm=0.5, speed=80.0 / 3.6, kappa=ego_kappa)
    tgt = h.make_vehicle(vid=1, x=x, z=z, yaw_deg=yaw_deg, speed=80.0 / 3.6, curvature=kappa)
    res = h.evaluate_frame(h.Frame(ego=ego, vehicles=[tgt], t=0.0), calibration=cal)
    return any(r.reason == "OppositeLaneFilter" for r in res.suppression_reasons.get(1, []))


@pytest.mark.parametrize("x", [5.0, -5.0])
def test_a_parallel_oncoming_car_a_lane_over_is_judged_by_its_pose(monkeypatch, x):
    assert not _drops(monkeypatch, _OLD, x=x)
    assert _drops(monkeypatch, CAL, x=x)


@pytest.mark.parametrize("kw", [
    dict(x=4.0),                   # inside 4.5 m: the measured line still decides
    dict(x=5.0, yaw_deg=20.0),     # angled toward ego's side: not parallel
    # On ego's circle round a bend, 5 m off its straight line.
    dict(x=5.04, z=44.6, yaw_deg=12.9, ego_kappa=0.005, kappa=0.005),
])
def test_the_measured_line_still_decides_outside_the_scope(monkeypatch, kw):
    assert _drops(monkeypatch, CAL, **kw) == _drops(monkeypatch, _OLD, **kw)


def test_the_avoidability_gate_does_not_release_it():
    from types import SimpleNamespace

    from core.aeb.avoidability import oncoming_drifting_in
    from core.radar.traffic import build_arc

    # Ego at the origin heading -z; a parallel oncoming car 5 m over, 30 m ahead.
    ctx = SimpleNamespace(
        head_on=True, near_head_on=False, abs_v_speed=22.0, fwd_dot=-1.0,
        dx=5.0, dz=-30.0, ego_fwd_x=0.0, ego_fwd_z=-1.0, v=SimpleNamespace(
            position=SimpleNamespace(x=5.0, z=-30.0)),
        ego_arc=build_arc(0.0, 0.0, 0.0, 22.0, 0.0, CAL.ego_half_width, 3.0),
        d_miss=0.3, d_miss_rate=-2.0, ego_hw=CAL.ego_half_width, ego_speed=22.0,
        dist=30.4, lane=None,
    )
    assert oncoming_drifting_in(ctx, _OLD)
    assert not oncoming_drifting_in(ctx, CAL)
