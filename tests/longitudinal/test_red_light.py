"""ACC's stop at a red light, closed loop. See core/longitudinal/README.md, Red lights."""
from __future__ import annotations

import time

import pytest

from core.longitudinal import acc as acc_module
from core.longitudinal.acc import AdaptiveCruiseController
from core.longitudinal.red_light import RedLight
from core.settings import Settings
from core.traffic_light.match import StopLine
from tests.longitudinal.coast_sim import Clock
from tests.longitudinal.harness import make_ctx
from tests.longitudinal.light_sim import drive

LONG_RED = (True, 60.0)


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(time, "monotonic", c)
    return c


def _crossed(rows):
    return next((r for r in rows if r.gap < 0.0), None)


def _swings(rows):
    signs = [1 if r.bid > 0.25 else -1 for r in rows if abs(r.bid) > 0.25]
    return sum(a != b for a, b in zip(signs, signs[1:]))


@pytest.mark.parametrize(("kmh", "grade", "brake_gain"), [
    (30, 0.0, 0.42), (50, 0.0, 0.42), (60, 0.0, 0.42), (60, 0.0, 1.0), (60, -0.05, 0.42), (60, 0.05, 0.42), (80, 0.0, 0.42),
])
def test_a_red_is_one_gentle_stop_short_of_the_line(clock, kmh, grade, brake_gain):
    rows = drive(clock, 45, LONG_RED, start_kmh=kmh, target_kmh=kmh, grade=grade, brake_gain=brake_gain)
    assert rows[-1].held and rows[-1].kmh == 0.0
    assert 1.0 < rows[-1].gap < 7.0
    assert min(r.accel for r in rows) > -1.7
    assert _swings(rows) <= 1


@pytest.mark.parametrize("light", [(True, 3.0), (True, 12.0), (False, 16.5)])
def test_a_light_that_is_green_when_ego_gets_there_changes_nothing(clock, light):
    rows = drive(clock, 16, light)
    assert not _crossed(rows).red
    assert min(r.kmh for r in rows) > 59.0


def test_a_red_about_to_end_is_rolled_through_without_stopping(clock):
    rows = drive(clock, 25, (True, 16.0))
    assert not _crossed(rows).red
    assert min(r.kmh for r in rows) > 35.0


@pytest.mark.parametrize("left", [3.0, 8.0, 14.0])
def test_a_green_that_ends_first_is_a_red(clock, left):
    rows = drive(clock, 26, (False, left))
    assert rows[-1].held and rows[-1].gap > 1.0


@pytest.mark.parametrize("gap_m", [25.0, 40.0, 60.0, 75.0])
def test_a_red_seen_too_late_is_left_to_the_driver(clock, gap_m):
    rows = drive(clock, 5, LONG_RED, gap_m=gap_m)
    assert all(r.cap is None for r in rows)


def test_it_waits_for_green_and_the_driver(clock):
    waits = drive(clock, 56, (True, 40.0))
    assert waits[-1].held and not waits[-1].red
    early = drive(clock, 56, (True, 40.0), gas=lambda t: 0.2 if 35.0 < t < 35.1 else 0.0)
    assert early[-1].held
    for go in ({"gas": lambda t: 0.2 if 45.0 < t < 45.1 else 0.0}, {"resume": lambda t: 45.0 < t < 45.1}):
        rows = drive(clock, 56, (True, 40.0), **go)
        assert not _crossed(rows).red
        assert rows[-1].kmh > 15.0


def test_gas_while_braking_means_drive_on(clock):
    rows = drive(clock, 20, LONG_RED, gas=lambda t: 0.3 if 10.0 < t < 10.3 else 0.0)
    assert rows[-1].kmh > 50.0


def test_a_lost_light_lets_go_smoothly_and_a_blink_does_not(clock):
    assert drive(clock, 30, LONG_RED, visible=lambda t, gap: not 9.0 < t < 9.8)[-1].held
    rows = drive(clock, 25, LONG_RED, visible=lambda t, gap: gap > 60.0)
    assert rows[-1].kmh > 40.0
    caps = [r.cap for r in rows if r.cap is not None]
    assert max(b - a for a, b in zip(caps, caps[1:])) < 0.05


def test_a_light_lost_in_the_last_metres_still_stops_and_holds(clock):
    assert drive(clock, 80, LONG_RED, visible=lambda t, gap: gap > 8.0)[-1].held


def _at_rest(stop, now, line, **ctx):
    return stop.step(make_ctx(0.0, now=now, **ctx), line, 1.0)


def test_the_hold_outlives_a_reset_and_belongs_to_a_lead_when_there_is_one():
    line = StopLine(("a",), 9.0, True, 20.0, 1.0)
    behind = RedLight()
    behind.step(make_ctx(0.0, now=1.0), line, 1.0, lead_holds=True)
    assert not behind.held
    stop = RedLight()
    assert _at_rest(stop, 1.0, line) == 0.0
    stop.reset()
    assert _at_rest(stop, 9.0, None) == 0.0
    assert _at_rest(stop, 9.1, None, resume=True) != 0.0


@pytest.fixture
def acc(monkeypatch):
    s = Settings.instance()
    monkeypatch.setattr(s, "acc_enabled", True)
    monkeypatch.setattr(s, "cc_mode", "Cruise control")
    monkeypatch.setattr(s, "debug", False)
    child = AdaptiveCruiseController()
    state = {"line": None}
    monkeypatch.setattr(acc_module, "stop_line", lambda: state["line"])
    return child, state


def _run(child, state, line_at, ticks=100):
    out = []
    for i in range(ticks):
        now = 100.0 + 0.02 * i
        state["line"] = line_at(now)
        out.append(child.step(make_ctx(16.0, now=now), 0.4, 0.4).wanted_ms2)
    return out


def test_acc_brakes_for_the_light_with_the_countdown_off(acc, monkeypatch):
    child, state = acc
    monkeypatch.setattr(Settings.instance(), "traffic_light_countdown", False)
    red = _run(child, state, lambda now: StopLine(("a",), 120.0, True, 30.0, now))
    assert red[-1] < -0.8


def test_without_a_light_and_on_a_fault_the_bid_is_untouched(acc, monkeypatch):
    child, state = acc
    free = _run(child, state, lambda now: None)
    child.reset()
    monkeypatch.setattr(acc_module, "stop_line", lambda: 1 / 0)
    assert _run(child, state, lambda now: None) == free


def test_behind_a_stopped_lead_the_light_leaves_the_stop_to_the_lead(acc):
    child, state = acc
    for lead_holds in (True, False):
        child._inner._standstill.held = lead_holds
        child._inner.accel_cap_ms2 = lambda speed, free: 0.0
        state["line"] = StopLine(("a",), 9.0, True, 20.0, 1.0)
        child.step(make_ctx(0.0, now=1.0), 0.4, 0.4)
        assert child._red_light.held is not lead_holds
