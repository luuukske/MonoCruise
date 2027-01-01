"""Workers rest while no switched-on feature reads them, and start clean when one does."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import core.aeb.thread as aeb_mod
import core.map_thread.thread as map_mod
from core import feature_needs
from core.acc.thread import ACCThread
from core.aeb.thread import AEBSnapshot, AEBState, AEBThread
from core.radar.scs_pose import ScsPose
from core.radar.thread import RadarThread
from core.settings import Settings

_OFF = dict(debug=False, AEB_enabled=False, acc_enabled=False, cc_mode="Cruise control", ldw_enabled=False,
            lka_enabled=False, la_enabled=False, traffic_light_countdown=False, show_cc_ui=True)


@pytest.fixture
def switch(monkeypatch):
    """Set feature switches; everything starts off."""
    def apply(**values):
        for name, value in values.items():
            monkeypatch.setattr(Settings.instance(), name, value)
    apply(**_OFF)
    return apply


@pytest.mark.parametrize("on, traffic, world, routes", [
    ({}, False, False, False),
    ({"AEB_enabled": True}, True, True, True),
    ({"acc_enabled": True}, True, True, True),
    ({"acc_enabled": True, "cc_mode": "Speed limiter"}, False, False, False),
    ({"ldw_enabled": True}, True, True, False),
    ({"lka_enabled": True}, True, True, False),
    ({"la_enabled": True}, True, True, False),
    ({"debug": True}, True, True, True),
    ({"traffic_light_countdown": True}, False, True, False),
    ({"traffic_light_countdown": True, "show_cc_ui": False}, False, False, False),
])
def test_each_feature_wakes_what_it_reads(switch, on, traffic, world, routes):
    switch(**on)
    assert feature_needs.traffic_needed() is traffic
    assert feature_needs.map_needed() is world
    assert feature_needs.target_routes_needed() is routes


def test_unreadable_settings_keep_every_worker_running(monkeypatch):
    class Broken:
        def __getattr__(self, name):
            raise RuntimeError(name)

    monkeypatch.setattr(feature_needs, "Settings", Broken())
    assert feature_needs.traffic_needed() and feature_needs.map_needed() and feature_needs.target_routes_needed()


def _radar(monkeypatch, *, paused=False):
    rt = RadarThread()
    pose = ScsPose(simulated_time_us=66_667, paused=paused, x=1.0, y=2.0, z=3.0,
                   yaw_norm=0.25, pitch_raw=0.0, speed=20.0, steer=0.05)
    decoded = []
    monkeypatch.setattr(rt, "_read_ego", lambda: (9.0, 9.0, 9.0, 0.5, 5.0, 0.1, False, False, 0.0, 50, 2e4, 6, 1))
    monkeypatch.setattr(rt._pose, "read", lambda: pose)
    monkeypatch.setattr(rt, "_sample_traffic_and_pose", lambda: (decoded.append(1), pose))
    rt.running = True
    return rt, decoded


def test_radar_rests_with_everything_off_and_drops_its_vehicles(monkeypatch, switch):
    rt, decoded = _radar(monkeypatch)
    rt.data.vehicles = [object()]
    rt.data.ncz_ids = frozenset({3})
    rt.loop()
    assert not decoded and rt.data.vehicles == [] and rt.data.ncz_ids == frozenset()
    assert rt.loop_interval == feature_needs.IDLE_INTERVAL_S
    switch(AEB_enabled=True)
    rt.loop()
    assert decoded and rt.loop_interval == RadarThread.loop_interval


def test_radar_keeps_ego_moving_on_the_map_for_the_traffic_light_panel(monkeypatch, switch):
    switch(traffic_light_countdown=True)
    rt, decoded = _radar(monkeypatch)
    rt.loop()
    assert not decoded and (rt.data.ego_x, rt.data.ego_z) == (1.0, 3.0) and rt.data.t_mono > 0.0
    assert rt.loop_interval == RadarThread.loop_interval


def test_the_map_rests_and_reads_as_no_map(monkeypatch, switch):
    monkeypatch.setattr(map_mod, "_enabled", lambda: True)
    monkeypatch.setattr(map_mod, "_running_game", lambda: pytest.fail("a resting map looked for work"))
    thread = map_mod.MapThread()
    thread.running = True
    thread.loop()
    assert thread.data.snapshot.status == "resting" and not thread.data.snapshot.fresh(0.0)
    assert thread.loop_interval == feature_needs.IDLE_INTERVAL_S


def test_acc_switched_off_drops_its_leads_and_rests(monkeypatch, switch):
    acc = ACCThread()
    acc.running = True
    acc.data.has_lead, acc.data.leads, acc.data.close_follow_warn = True, [object()], True
    tracker = acc._tracker
    monkeypatch.setattr(acc, "_read_radar", lambda: pytest.fail("a resting ACC read the radar"))
    acc.loop()
    assert not acc.data.enabled and not acc.data.has_lead and acc.data.leads == []
    assert not acc.data.close_follow_warn and acc._tracker is not tracker
    assert acc.loop_interval == feature_needs.IDLE_INTERVAL_S


def _braking_aeb(monkeypatch):
    aeb = AEBThread()
    sounds = []
    monkeypatch.setattr(aeb, "_sound_handler", SimpleNamespace(
        start_warning=lambda **k: sounds.append("start"), stop_warning=lambda **k: sounds.append("stop"),
        cleanup=lambda: None))
    aeb.running = True
    aeb._engaged, aeb._prev_state, aeb._latched_threat_ids = True, AEBState.BRAKE, {7}
    aeb._last_snapshot = aeb.data.snapshot = AEBSnapshot(aeb_state=AEBState.BRAKE, colliding_ids={7})
    for name in ("AEB_brake", "AEB_warn", "AEB_cue", "em_stop_requested"):
        setattr(aeb.data, name, True)
    aeb.data.AEB_target_decel_ms2 = aeb.data.AEB_ff_decel_ms2 = 8.0
    return aeb, sounds


@pytest.mark.parametrize("acc", [False, True])
def test_switching_aeb_off_mid_brake_lets_go_at_once(monkeypatch, switch, acc):
    """Also while the game is paused: a paused frame returns early and would hold the brake for good."""
    switch(acc_enabled=acc)
    aeb, sounds = _braking_aeb(monkeypatch)
    paused = ([], 0.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, False, None, False, True, 1.0, frozenset(), 0.0, frozenset())
    monkeypatch.setattr(aeb, "_read_radar_snapshot", lambda: paused)
    aeb.loop()
    d = aeb.data
    assert not (d.AEB_brake or d.AEB_warn or d.AEB_cue or d.em_stop_requested)
    assert d.AEB_target_decel_ms2 == d.AEB_ff_decel_ms2 == 0.0 and not d.snapshot.colliding_ids
    assert not aeb._engaged and not aeb._latched_threat_ids and sounds == ["stop"]
    aeb.loop()
    assert sounds == ["stop"] and not d.AEB_brake


def test_acc_alone_still_gets_ego_s_path_from_aeb(monkeypatch, switch):
    switch(acc_enabled=True)
    monkeypatch.setattr(aeb_mod, "_live_map_snapshot", lambda: None)
    aeb = AEBThread()
    aeb.running = True
    live = ([], 1.0, 0.0, 3.0, 0.0, 20.0, 0.0, 0.1, False, None, False, False, 1.0, frozenset(), 1.0, frozenset())
    monkeypatch.setattr(aeb, "_read_radar_snapshot", lambda: live)
    monkeypatch.setattr(aeb, "_read_map_snapshot", lambda: None)
    aeb.loop()
    snap = aeb.data.snapshot
    assert snap.ego_arc is not None and snap.ego_arc.curvature != 0.0 and (snap.ego_x, snap.ego_z) == (1.0, 3.0)
    assert snap.ego_braked_arc is None and not aeb.data.AEB_brake
    assert aeb.loop_interval == AEBThread.loop_interval


def test_aeb_never_rests_while_it_is_on(monkeypatch, switch):
    switch(AEB_enabled=True)
    aeb, _ = _braking_aeb(monkeypatch)
    monkeypatch.setattr(aeb, "_read_radar_snapshot", lambda: None)
    aeb.loop()
    assert aeb._engaged and aeb.data.AEB_brake and aeb.loop_interval == AEBThread.loop_interval
