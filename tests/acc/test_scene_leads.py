"""The scene network picks ACC's leads, and the tracker takes over whenever it is quiet (README §12)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from core.acc import thread as T
from core.acc.scoring import IN_PATH_THRESHOLD
from core.acc.tracker import ACCTracker
from core.settings import Settings

from .harness import make_vehicle

_DT = 1.0 / 30.0
_LEAD, _NEXT = 1, 2


def _vehicles(lead_speed=20.0, next_lat=3.6):
    return [make_vehicle(_LEAD, 0.0, -40.0, lead_speed), make_vehicle(_NEXT, next_lat, -30.0, 20.0)]


def _run(scores, frames=60, vehicles=None, tracker=None, **over):
    tracker, vehicles = tracker or ACCTracker(), vehicles or _vehicles()
    for k in range(frames):
        leads = tracker.update(**{**dict(
            now_mono=100.0 + k * _DT, dt=_DT, vehicles=vehicles, ego_x=0.0, ego_z=0.0, ego_yaw_rad=0.0,
            ego_speed_ms=20.0, ego_steer=0.0, ego_history_kappa=0.0, blinker_left=False, blinker_right=False,
            scene_scores=scores), **over})
    return tracker, leads


def _ids(leads):
    return [lead.vehicle.id for lead in leads]


def test_the_network_picks_the_lead_and_its_distance_stays_the_tracker_s():
    _, own = _run(None)
    assert _ids(own) == [_LEAD]
    _, leads = _run({_LEAD: -5.0, _NEXT: 4.0}, frames=5)
    assert _ids(leads) == [_NEXT] and leads[0].score == 4.0 and 25.0 < leads[0].dist_m < 30.0


def test_the_tracker_s_own_scores_never_change_under_the_network():
    a, _ = _run(None)
    b, _ = _run({_LEAD: -5.0, _NEXT: 4.0})
    for vid in (_LEAD, _NEXT):
        assert a.tracks[vid].score == b.tracks[vid].score
        assert a.tracks[vid].failsafe_score == b.tracks[vid].failsafe_score


def test_a_vehicle_the_network_did_not_judge_keeps_the_tracker_s_word():
    _, leads = _run({_NEXT: -5.0})
    assert _ids(leads) == [_LEAD]


def test_the_failsafe_still_holds_a_lead_the_network_lets_go():
    tracker, leads = _run({_LEAD: -5.0, _NEXT: -5.0}, frames=90,
                          vehicles=[make_vehicle(_LEAD, 0.0, -20.0, 10.0)])
    assert tracker.tracks[_LEAD].failsafe_score > IN_PATH_THRESHOLD
    assert _ids(leads) == [_LEAD]


def test_a_stopped_vehicle_counts_when_either_of_the_two_holds_it():
    """On the drive of 2026-12-29 the network alone missed the tail of a queue the tracker had followed there."""
    far = dict(vehicles=[make_vehicle(_LEAD, 0.0, -90.0, 20.0)], ego_speed_ms=10.0)
    tracker, _ = _run(None, frames=120, **far)
    assert tracker.tracks[_LEAD].score > IN_PATH_THRESHOLD
    stopped = make_vehicle(_LEAD, 0.0, -90.0, 0.0, history_speed=20.0)
    _, leads = _run({_LEAD: -5.0}, frames=1, tracker=tracker, vehicles=[stopped], ego_speed_ms=10.0,
                    now_mono=104.1)
    assert _ids(leads) == [_LEAD]
    _, leads = _run({_LEAD: -5.0}, frames=1, tracker=tracker, ego_speed_ms=10.0, now_mono=104.2,
                    vehicles=[make_vehicle(_LEAD, 0.0, -90.0, 12.0)])
    assert _ids(leads) == []
    _, leads = _run({_LEAD: 3.0}, frames=1, vehicles=[make_vehicle(_LEAD, 0.0, -90.0, 0.0)])
    assert _ids(leads) == [_LEAD]


def test_signalling_keeps_a_target_lane_vehicle_out_of_the_leads():
    """The network counts the target lane as ego's as soon as ego signals; the blinker rule still decides."""
    vehicles = [make_vehicle(_LEAD, 0.0, -40.0, 25.0), make_vehicle(_NEXT, 4.5, -35.0, 25.0)]
    tracker = ACCTracker()
    _run({_LEAD: 5.0, _NEXT: -5.0}, tracker=tracker, vehicles=vehicles, ego_speed_ms=25.0)
    for k in range(60):
        leads = tracker.update(
            now_mono=102.0 + k * _DT, dt=_DT, vehicles=vehicles, ego_x=0.0, ego_z=0.0, ego_yaw_rad=0.0,
            ego_speed_ms=25.0, ego_steer=0.0, ego_history_kappa=0.0, blinker_left=False, blinker_right=True,
            scene_scores={_LEAD: 5.0, _NEXT: 5.0})
    assert tracker.tracks[_NEXT].indicated_candidate
    assert _ids(leads) == [_LEAD]


def _snap(t=10.0, settled=True):
    return SimpleNamespace(t=t, settled=settled, scores={_LEAD: -5.0, _NEXT: 4.0})


@pytest.mark.parametrize("scene", [
    None,
    SimpleNamespace(),
    SimpleNamespace(is_alive=lambda: False, data=SimpleNamespace(_lock=threading.Lock(), snapshot=_snap())),
    SimpleNamespace(is_alive=lambda: True, data=SimpleNamespace(_lock=threading.Lock(), snapshot=None)),
    SimpleNamespace(is_alive=lambda: True, data=SimpleNamespace(_lock=threading.Lock(), snapshot=_snap(t=9.4))),
    SimpleNamespace(is_alive=lambda: True, data=SimpleNamespace(_lock=threading.Lock(), snapshot=_snap(t=99.0))),
    SimpleNamespace(is_alive=lambda: True, data=SimpleNamespace(_lock=threading.Lock(), snapshot=_snap(settled=False))),
], ids=["missing", "broken", "dead", "no answer yet", "stale", "another clock", "just started"])
def test_without_a_fresh_answer_the_tracker_picks(monkeypatch, scene):
    def get(name):
        if scene is None:
            raise KeyError(name)
        return scene
    monkeypatch.setattr(T.registry, "get_thread", get)
    assert T.ACCThread()._read_scene_scores(10.0) is None


def _acc(monkeypatch, scene_snapshot):
    """The real ACC thread over 60 radar frames; ``scene_snapshot(t)`` is what the scene thread last said."""
    monkeypatch.setattr(Settings.instance(), "acc_enabled", True)
    monkeypatch.setattr(Settings.instance(), "cc_mode", "Cruise control")
    radar = SimpleNamespace(_lock=threading.Lock(), paused=False, trailer_vehicles=[], ego_x=0.0, ego_y=0.0,
                            ego_z=0.0, ego_yaw_rad=0.0, ego_speed=20.0, ego_steer=0.0, ego_curvature=0.0,
                            off_surface_ids=frozenset(), ego_geometry=None, vehicles=_vehicles())
    scene = SimpleNamespace(_lock=threading.Lock(), snapshot=None)
    threads = {"radar_thread": radar, "scene_thread": scene}
    monkeypatch.setattr(T.registry, "get_thread",
                        lambda name: SimpleNamespace(is_alive=lambda: True, data=threads[name]))
    monkeypatch.setattr(T.ACCThread, "_read_map", staticmethod(lambda: None))
    acc, seen = T.ACCThread(), []
    acc.running = True
    for k in range(60):
        # Two clocks: only the kinematic one matches the scene thread's.
        radar.t_mono, radar.ego_t_kin = 500.0 + k * _DT, 10.0 + k * _DT
        scene.snapshot = scene_snapshot(radar.ego_t_kin)
        acc.loop()
        seen.append(([(x.vehicle.id, x.score, x.dist_m) for x in acc.data.leads], acc.data.scene_leads))
    return seen


def test_the_thread_follows_the_network_and_falls_back_within_half_a_second(monkeypatch):
    seen = _acc(monkeypatch, lambda t: _snap(min(t, 11.0)))
    on = [scene for _, scene in seen]
    assert all(on[:44]) and not any(on[47:])
    # The failsafe keeps the vehicle dead ahead beside the network's nearer lead.
    assert seen[40][0][0][:2] == (_NEXT, 4.0) and [i for i, *_ in seen[-1][0]] == [_LEAD]


def test_a_quiet_network_leaves_the_leads_exactly_as_they_were(monkeypatch):
    never = _acc(monkeypatch, lambda t: None)
    stale = _acc(monkeypatch, lambda t: _snap(1.0))
    assert never == stale and any(leads for leads, _ in never)
