"""The mover lane-entry scan outranks OOLP's follow-flag and line-of-sight bypasses a full lane over.

README "OutOfLaneParallelFilter", mover lane-entry scan, the bypasses: a co-directional mover
at 45 km/h or more, within 23 degrees of ego's heading and a lane off ego's predicted arc (its
circle while ego turns), is judged by the scan even while follow-flagged or on a near LOS line.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

import tests.aeb.harness as h
from core.aeb.calibration import DEFAULT as CAL

_OLD = replace(CAL, out_of_lane_mover_follow_scan=False, out_of_lane_mover_los_scan=False)


def _drops(monkeypatch, cal, x: float, yaw_deg: float = 180.0, kappa: float = 0.0,
           tgt_kmh: float = 82.0, z: float = 20.0, ego_kappa: float = 0.0,
           follow: bool = False, los: bool = False) -> bool:
    """One frame: does OutOfLaneParallelFilter drop vid 1 with the given bypass evidence?"""
    orig = h.FilterContext

    def ctx_with(**kw):
        ctx = orig(**kw)
        if follow:
            ctx.follow_threat_ids = {1}
        if los:
            ctx.d_miss, ctx.d_miss_rate = 1.0, -1.0
        return ctx

    monkeypatch.setattr(h, "FilterContext", ctx_with)
    ego = h.EgoState(x=0.0, y=0.0, z=0.0, yaw_norm=0.5, speed=90.0 / 3.6, kappa=ego_kappa)
    tgt = h.make_vehicle(vid=1, x=x, z=z, yaw_deg=yaw_deg, speed=tgt_kmh / 3.6, curvature=kappa)
    res = h.evaluate_frame(h.Frame(ego=ego, vehicles=[tgt], t=0.0), calibration=cal)
    return any(r.reason == "OutOfLaneParallelFilter" for r in res.suppression_reasons.get(1, []))


@pytest.mark.parametrize("follow, los", [(True, False), (False, True)])
def test_a_flagged_mover_a_lane_over_is_judged_by_the_scan(monkeypatch, follow, los):
    # Drifting in about 2.2 s out, inside the LOS keep's 20 m: the bypass passed it, the scan does not.
    assert not _drops(monkeypatch, _OLD, x=4.5, z=15.0, kappa=-0.0021, follow=follow, los=los)
    assert _drops(monkeypatch, CAL, x=4.5, z=15.0, kappa=-0.0021, follow=follow, los=los)


@pytest.mark.parametrize("kw", [
    dict(tgt_kmh=30.0),                   # slow: junction and merge traffic keeps the bypass
    dict(yaw_deg=205.0),                  # 25 degrees off ego's heading keeps it too
    # A lead on ego's circle round a bend, 5 m off its straight line.
    dict(x=5.04, z=44.6, yaw_deg=192.9, kappa=0.005, ego_kappa=0.005),
])
def test_the_follow_bypass_stands_outside_the_scope(monkeypatch, kw):
    assert not _drops(monkeypatch, CAL, follow=True, **{"x": 4.5, **kw})


def test_a_car_crossing_lanes_fast_keeps_the_near_scan(monkeypatch):
    # 8 m over, 14 degrees toward ego at 82 km/h: 5.5 m/s sideways reaches the lane inside 1.5 s.
    no_guard = replace(CAL, out_of_lane_mover_far_max_closing_ms=99.0)
    assert _drops(monkeypatch, no_guard, x=8.0, yaw_deg=166.0)
    assert not _drops(monkeypatch, CAL, x=8.0, yaw_deg=166.0)
