"""OutOfLaneParallelFilter's lane-entry scan for co-directional movers a lane or more over.

README "OutOfLaneParallelFilter", mover lane-entry scan: past the near half of the next lane
and at road speed, the scan believes the arc for 1.5 s (1.0 s from 7 m), with the target's
curvature capped at a drivable lateral acceleration.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

import tests.aeb.harness as h
from core.aeb.calibration import DEFAULT as CAL

_OLD = replace(CAL, out_of_lane_mover_scan_s=None, out_of_lane_mover_far_scan_s=None,
               out_of_lane_mover_max_lat_ms2=None)


def _oolp_drops(cal, x: float, kappa: float, ego_kmh: float = 90.0, tgt_kmh: float = 82.0,
                z: float = 20.0) -> bool:
    """One frame: does OutOfLaneParallelFilter drop vid 1, a co-directional mover at lateral x?"""
    ego = h.EgoState(x=0.0, y=0.0, z=0.0, yaw_norm=0.5, speed=ego_kmh / 3.6, kappa=0.0)
    tgt = h.make_vehicle(vid=1, x=x, z=z, yaw_deg=180.0, speed=tgt_kmh / 3.6, curvature=kappa)
    res = h.evaluate_frame(h.Frame(ego=ego, vehicles=[tgt], t=0.0), calibration=cal)
    return any(r.reason == "OutOfLaneParallelFilter" for r in res.suppression_reasons.get(1, []))


def test_a_slow_drift_from_a_lane_over_is_not_believed_past_the_short_scan():
    # Negative curvature turns toward ego here; entry about 2.2 s out, not inside 1.5 s.
    assert not _oolp_drops(_OLD, x=4.5, kappa=-0.0021)
    assert _oolp_drops(CAL, x=4.5, kappa=-0.0021)


@pytest.mark.parametrize("x, kappa, ego_kmh", [
    (3.0, -0.0021, 90.0),     # inside the near half of the next lane: full scan
    (4.5, -0.0021, 30.0),     # town speed: full scan
    (4.5, -0.0060, 90.0),     # a cut-in that enters inside 1.5 s
])
def test_the_full_scan_stands_where_the_short_one_does_not_apply(x, kappa, ego_kmh):
    assert _oolp_drops(CAL, x, kappa, ego_kmh=ego_kmh) == _oolp_drops(_OLD, x, kappa, ego_kmh=ego_kmh)
    assert not _oolp_drops(CAL, x, kappa, ego_kmh=ego_kmh)


def test_a_curvature_no_truck_can_drive_is_capped_in_the_scan():
    # 0.012 1/m at 82 km/h is 6.2 m/s^2 sideways; capped it no longer reaches ego's lane.
    no_cap = replace(CAL, out_of_lane_mover_max_lat_ms2=None)
    assert not _oolp_drops(no_cap, x=6.0, kappa=-0.012)
    assert _oolp_drops(CAL, x=6.0, kappa=-0.012)


@pytest.mark.parametrize("x", [2.6, 4.5, 8.0])
def test_stationary_bodies_keep_the_pose_test(x):
    assert _oolp_drops(CAL, x, 0.0, tgt_kmh=0.0) == _oolp_drops(_OLD, x, 0.0, tgt_kmh=0.0)


def test_none_restores_the_old_scan():
    off = replace(CAL, out_of_lane_mover_scan_s=None)
    for x, kappa in ((4.5, -0.0021), (6.0, -0.012), (8.0, -0.004)):
        assert _oolp_drops(off, x, kappa) == _oolp_drops(_OLD, x, kappa)
