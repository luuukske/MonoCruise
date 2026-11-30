"""Lane track LOS: a body the map holds dead in ego's lane is not vetoed by its straight sight line.

README "Lane track", LOS veto. On a bend the straight CBDR miss of a lead in ego's own lane reads
10 to 30 m (81fb90e3); the map rule lifts the veto only near, dead in lane and with ego calm.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from core.aeb.calibration import DEFAULT as CAL
from core.aeb.lane_track import LaneSight
from core.aeb.thread import AEBThread

ON = replace(CAL, lane_track_los=True)


def _lifts(cal=ON, reach=0.1, dist=30.0, drift=0.2, held=1.0, head_on=False, ego_r=0.3) -> bool:
    ctx = SimpleNamespace(lane_sight=LaneSight(ahead=dist, gap=reach, reach=reach, along=1.0),
                          lane_track_s=held, head_on=head_on, reversing=False)
    me = SimpleNamespace(_road_paths=SimpleNamespace(lane_drift_right=drift, lane_ego_right=ego_r))
    return AEBThread._lane_track_los(me, ctx, dist, cal)


def test_a_lead_dead_in_ego_lane_lifts_the_los_veto():
    assert CAL.lane_track_los is True
    assert _lifts()
    assert not _lifts(cal=replace(ON, lane_track_los=False))


def test_it_needs_a_near_body_dead_in_lane_held_and_ego_calm():
    assert not _lifts(dist=60.0)
    assert not _lifts(reach=1.5)
    assert not _lifts(drift=0.7)
    assert not _lifts(ego_r=-1.2)
    assert not _lifts(held=0.1)
    assert not _lifts(head_on=True)


def test_without_a_lane_sight_nothing_changes():
    ctx = SimpleNamespace(lane_sight=None, lane_track_s=1.0, head_on=False, reversing=False)
    me = SimpleNamespace(_road_paths=None)
    assert not AEBThread._lane_track_los(me, ctx, 30.0, ON)
