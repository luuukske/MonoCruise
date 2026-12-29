"""Coasting: 5 km/h (Efficiency) or 1 km/h (Normal) over the set speed with no pedal. See core/longitudinal/README.md."""
from __future__ import annotations

import math
import time
from dataclasses import replace

import pytest

import core.sending_thread.accel_to_pedals as atp
from core.cruise_control_thread.thread import CruiseControlThread
from core.longitudinal.accel_envelope import EFFICIENCY, NORMAL, SPORT
from core.longitudinal.base import LongOutput
from core.longitudinal.coasting import CoastBand, arbitrate_brake
from core.longitudinal.corner_speed import CornerCommand
from core.map_thread.thread import MapSnapshot
from core.sending_thread.accel_to_pedals import AccelToPedals
from core.settings import Settings
from core.thread_management.registry import registry
from tests.longitudinal.coast_sim import DT, Clock, drive
from tests.longitudinal.harness import Data, FakeThread, bend, pedal_data, sending_data, telemetry_data

SET_KMH = 90.0
TOP_KMH = 95.0


@pytest.fixture
def clock(monkeypatch):
    clk = Clock()
    monkeypatch.setattr(atp.time, "monotonic", clk)
    settings = Settings.instance()
    for key, value in (
        ("global_speed_limit_kmh", None), ("cc_kp", 0.5), ("cc_ki", 0.0), ("cc_kd", 0.2),
        ("cc_accel_min_ms2", -1.0), ("cc_accel_max_ms2", 4.0), ("mapper_rolling_resistance", 0.07),
        ("debug", False), ("cc_accel_profile", "Efficiency"),
    ):
        monkeypatch.setattr(settings, key, value)
    return clk


def _hill(grade, start=10.0, end=70.0):
    return lambda t: 0.0 if t < start or t > end else grade * min(1.0, (t - start) / 3.0, (end - t) / 3.0)


def _starts(rows, pedal):
    on = [getattr(r, pedal) > 0.001 for r in rows]
    return sum(b and not a for a, b in zip(on, on[1:]))


def _peak_jerk(rows):
    window = 10
    return max(abs(b.accel - a.accel) / (window * DT) for a, b in zip(rows, rows[window:]))


def test_how_far_each_profile_coasts():
    assert (EFFICIENCY.coast_over_kmh, NORMAL.coast_over_kmh, SPORT.coast_over_kmh) == (5.0, 1.0, 0.0)


@pytest.mark.parametrize("brake_gain", [0.42, 0.8])
@pytest.mark.parametrize("grade, over", [(-0.03, 0.1), (-0.05, 0.1), (-0.08, 0.2), (-0.12, 1.0)])
def test_a_descent_rolls_to_the_top_and_holds_it_with_one_smooth_brake(clock, grade, over, brake_gain):
    rows = drive(clock, 110.0, _hill(grade), brake_gain=brake_gain)[250:]
    assert TOP_KMH - 0.3 < max(r.kmh for r in rows) < TOP_KMH + over
    assert min(r.kmh for r in rows) > SET_KMH - 0.5
    assert _starts(rows, "brake") <= 1
    assert _peak_jerk(rows) < 1.2
    # A steep hill is braked earlier than a mild one, but never at the set speed.
    assert all(r.brake == 0.0 for r in rows if r.kmh < SET_KMH + (1.5 if grade > -0.06 else 0.5))


@pytest.mark.parametrize("after", [-0.004, 0.035])
def test_after_a_coast_the_gas_comes_back_before_the_truck_drops_under_the_set_speed(clock, after):
    def grade(t):
        return -0.05 * min(1.0, max(0.0, (t - 10.0) / 4.0)) + (after + 0.05) * min(1.0, max(0.0, (t - 45.0) / 6.0))

    # The low-speed gas map, as on the drive of 2026-12-29 that dipped 2 km/h.
    rows = drive(clock, 110.0, grade, start_kmh=62.0, target_kmh=62.0, strength=2.6)
    late = [r for r in rows if r.t > 45.0]
    assert next(r for r in late if r.gas > 0.0).kmh > 62.0
    assert min(r.kmh for r in late) > 61.3
    assert _starts(late, "gas") == 1


def test_normal_rolls_one_kmh_over_and_holds_it(clock, monkeypatch):
    monkeypatch.setattr(Settings.instance(), "cc_accel_profile", "Normal")
    rows = drive(clock, 110.0, _hill(-0.05))[250:]
    assert SET_KMH + 0.9 < max(r.kmh for r in rows) < SET_KMH + 1.8
    assert all(abs(r.kmh - SET_KMH - 1.0) < 0.3 for r in rows if 60.0 < r.t < 66.0)
    assert min(r.kmh for r in rows) > SET_KMH - 0.5
    assert _starts(rows, "brake") <= 1


def test_between_the_two_speeds_neither_pedal_is_used(clock):
    rows = drive(clock, 60.0, _hill(-0.03, end=200.0))
    band = [r for r in rows if r.t > 20.0 and SET_KMH + 1.0 < r.kmh < TOP_KMH - 1.0]
    assert len(band) > 500
    assert all(r.gas == 0.0 and r.brake == 0.0 for r in band)


@pytest.mark.parametrize("extra", [-0.15, 0.15, 0.3])
def test_a_truck_that_rolls_better_or_worse_than_the_model_still_stops_at_the_top(clock, extra):
    rows = drive(clock, 110.0, _hill(-0.07), roll_extra=extra)[250:]
    assert max(r.kmh for r in rows) < TOP_KMH + 1.0
    assert _starts(rows, "brake") <= 1


def test_rolling_hills_brake_at_most_once_per_hill(clock):
    rows = drive(clock, 160.0, lambda t: -0.04 + 0.04 * math.sin(2 * math.pi * t / 40.0))[250:]
    assert max(r.kmh for r in rows) < TOP_KMH + 0.3
    assert _starts(rows, "brake") <= 4
    assert not any(r.gas > 0.0 and r.brake > 0.0 for r in rows)


def test_flat_road_holds_the_set_speed(clock):
    rows = drive(clock, 60.0, lambda t: 0.0)[500:]
    assert all(abs(r.kmh - SET_KMH) < 0.5 and r.brake == 0.0 for r in rows)
    assert _starts(rows, "gas") == 0


def test_a_lowered_set_speed_brakes_down_to_it_before_rolling_again(clock):
    rows = drive(clock, 80.0, lambda t: -0.06, target_at=lambda t: 90.0 if t < 40.0 else 85.0)
    after = [r for r in rows if r.t > 40.5]
    reached = next(i for i, r in enumerate(after) if r.kmh < 86.0)
    assert after[reached].t < 50.0
    assert all(r.brake > 0.0 for r in after[25:reached])
    assert max(r.kmh for r in after[reached:]) < 90.3


@pytest.mark.parametrize("limit", [92.0, 90.0])
def test_no_coasting_above_the_global_limit(clock, monkeypatch, limit):
    # The yardstick is the overshoot of a truck already set to the limit, which has no band.
    monkeypatch.setattr(Settings.instance(), "global_speed_limit_kmh", limit)
    rows = drive(clock, 110.0, _hill(-0.07))
    at_limit = drive(clock, 110.0, _hill(-0.07), start_kmh=limit, target_kmh=limit)
    assert max(r.kmh for r in rows) <= max(r.kmh for r in at_limit)
    if limit == SET_KMH:
        assert all(r.brake_bid == r.bid for r in rows)


def test_sport_never_gets_a_second_bid(clock, monkeypatch):
    monkeypatch.setattr(Settings.instance(), "cc_accel_profile", "Sport")
    assert all(r.brake_bid == r.bid for r in drive(clock, 60.0, _hill(-0.07)))


def test_an_equal_brake_bid_leaves_the_mapper_bit_identical(clock):
    def run(brake_bid):
        clock.t = 1000.0
        mapper, out = AccelToPedals(), []
        for i in range(3000):
            clock.t += DT
            wanted = 0.8 * math.sin(i / 90.0)
            pedals = mapper.step(
                wanted, 0.5 * math.sin(i / 70.0), 24.0, 20_000.0, True, cruise_commanding=True,
                road_pitch=0.01 * math.sin(i / 400.0), gear_dashboard=12, brake_wanted_ms2=brake_bid(wanted),
            )
            out.append((pedals.gas, pedals.brake, pedals.integral_correction))
        return out

    plain = run(lambda w: None)
    assert run(lambda w: w) == plain
    # A brake bid below the command, or one that is not a number, may never change it either.
    assert run(lambda w: w - 1.0) == plain
    assert run(lambda w: math.nan) == plain


def test_acc_takes_over_the_brake_the_moment_it_asks_for_less(clock):
    rows = drive(clock, 60.0, _hill(-0.05, end=200.0), other_bid=lambda t: None if t < 30.0 else max(-1.0, 32.0 - t))
    for r in rows:
        if r.t > 30.0:
            assert r.brake_bid <= max(-1.0, 32.0 - r.t) + 1e-9
    assert max(r.brake for r in rows if 34.0 < r.t < 36.0) > 0.015


def test_the_band_never_asks_for_more_brake_than_the_bid_and_opens_gradually():
    band = CoastBand()
    band.step(-0.1, SET_KMH / 3.6, SET_KMH, 5.0, None, -1.0, 0.02)
    prev = band.step(-0.3, 92.0 / 3.6, SET_KMH, 5.0, None, -1.0, 0.02)
    for bid in (-0.3, -0.35, -0.4):
        wanted = band.step(bid, 92.0 / 3.6, SET_KMH, 5.0, None, -1.0, 0.02)
        assert bid <= wanted <= prev + 0.0201
        prev = wanted


def test_only_ccs_own_bid_is_raised():
    cc = LongOutput(-0.4, True, 0.6)
    off = LongOutput(None, False)
    assert arbitrate_brake(-0.4, cc, off, off) == 0.6
    assert arbitrate_brake(-0.4, cc, LongOutput(0.2, True), off) == 0.2
    assert arbitrate_brake(-0.9, cc, off, LongOutput(-0.9, True)) == -0.9
    assert arbitrate_brake(0.0, off, off, off) == 0.0


@pytest.fixture
def rig(monkeypatch):
    tel = FakeThread("telemetry_thread", telemetry_data(speed=SET_KMH / 3.6))
    worker = FakeThread("map_thread", Data(snapshot=None))
    threads = (tel, worker, FakeThread("main_pedal_thread", pedal_data()), FakeThread("sending_thread", sending_data()))
    for t in threads:
        registry.replace(t)
    settings = Settings.instance()
    for key, value in (
        ("cc_mode", "Cruise control"), ("last_game", 1), ("global_speed_limit_kmh", None),
        ("acc_enabled", False), ("autospeedlimit_variable", False), ("autospeedtarget_variable", False),
        ("cc_kp", 0.5), ("cc_ki", 0.0), ("cc_kd", 0.2), ("cc_accel_min_ms2", -1.0),
        ("cc_accel_profile", "Efficiency"), ("cc_corner_style", "Normal"), ("debug", False),
    ):
        monkeypatch.setattr(settings, key, value)
    now = [time.monotonic()]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    thread = CruiseControlThread()
    thread.running = True
    thread._cc_ctrl.enable()
    thread._cc_ctrl.set_target_kmh(SET_KMH)

    def tick(kmh, n=40, route=None):
        tel.data.set(speed=kmh / 3.6)
        for _ in range(n):
            now[0] += 0.05
            worker.data.set(snapshot=None if route is None else MapSnapshot("ready", route=route, t_mono=now[0]))
            thread.loop()
        return tel.data.commanded_accel_ms2, tel.data.commanded_brake_accel_ms2

    yield thread, settings, tel, tick
    for t in threads:
        registry.unregister(t.name)


def test_the_loop_publishes_both_bids_and_the_road_limit_closes_the_band(rig, monkeypatch):
    _, settings, tel, tick = rig
    tick(SET_KMH)
    bid, brake_bid = tick(92.0)
    assert bid < 0.0 < brake_bid
    monkeypatch.setattr(settings, "autospeedlimit_variable", True)
    tel.data.set(speedLimit=SET_KMH / 3.6)
    bid, brake_bid = tick(92.0)
    assert bid < 0.0
    assert brake_bid == bid


def test_a_bend_brakes_the_same_while_coasting(rig, monkeypatch):
    thread, settings, _, tick = rig
    monkeypatch.setattr(settings, "acc_enabled", True)
    runs = {}
    for name, profile in (("coast", EFFICIENCY), ("plain", replace(EFFICIENCY, coast_over_kmh=0.0))):
        monkeypatch.setattr("core.longitudinal.cc.resolve_profile", lambda _name, p=profile: p)
        thread._acc_ctrl.reset()
        tick(SET_KMH)
        tick(92.0)
        runs[name] = [tick(92.0, n=1, route=bend(60, 65)) for _ in range(40)]
    for coast, plain in zip(runs["coast"], runs["plain"]):
        assert coast == pytest.approx(plain, abs=1e-4)
    assert runs["coast"][-1][1] < -0.5


def test_a_gentle_bend_ahead_closes_the_band_before_it_brakes():
    command = CornerCommand()
    bids = [command.step(demand, -0.3, 0.05, -2.0, 0.6) for demand in (0.8, 0.5, 0.2, -0.1, -0.29)]
    assert bids[0] is None
    assert all(b == pytest.approx(d, abs=1e-9) for b, d in zip(bids[1:], (0.5, 0.2, -0.1, -0.29)))


def test_disengaging_clears_the_brake_bid(rig):
    thread, _, _, tick = rig
    tick(SET_KMH)
    assert tick(92.0)[1] > 0.0
    thread._cc_ctrl.disable()
    assert tick(92.0) == (0.0, 0.0)
