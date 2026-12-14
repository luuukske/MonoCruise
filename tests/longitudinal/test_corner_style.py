"""The cornering style is its own setting: bend speed and planned brake follow it, never the acceleration style."""
import dataclasses
import math
from types import SimpleNamespace

import pytest

from core.longitudinal import acc as acc_module
from core.longitudinal.accel_envelope import EFFICIENCY, NORMAL, PROFILES, SPORT
from core.longitudinal.base import LongCtx
from core.longitudinal.corner_speed import CornerPlanner
from core.longitudinal.corner_style import (
    BUS,
    CORNER_LABELS,
    CORNER_STYLES,
    corner_label,
    resolve_corner_style,
    with_corner_style,
)
from core.settings import Settings
from tests.longitudinal.harness import bend
from tests.longitudinal.test_corner_speed import _WINDING, _drive

_BEND_FIELDS = {"corner_lat_ms2", "corner_brake_share"}


def corner_demand(route, speed_ms, profile):
    return CornerPlanner().accel_cap(route, speed_ms, profile, -1.0, 0.05)


def test_the_dropdown_lists_the_styles_slowest_first():
    assert CORNER_LABELS == ("Bus", "Slow", "Normal", "Sport")
    speeds = [style.lat_ms2 for style in CORNER_STYLES]
    assert speeds == sorted(speeds)


def test_efficiency_is_slow_in_the_corner_dropdown_and_still_reads_from_old_configs():
    assert corner_label("Efficiency") == corner_label("slow") == "Slow"
    assert resolve_corner_style("Efficiency", NORMAL) is resolve_corner_style("Slow", NORMAL)
    assert resolve_corner_style("junk", EFFICIENCY).label == "Slow"
    assert corner_label("ludicrous") is None


@pytest.mark.parametrize("profile", PROFILES)
def test_the_comfort_styles_keep_the_bend_values_the_profiles_had(profile):
    style = resolve_corner_style(profile.label, NORMAL)
    assert (style.lat_ms2, style.brake_share) == (profile.corner_lat_ms2, profile.corner_brake_share)


def test_names_resolve_in_any_case_and_junk_takes_the_fallbacks_own_values():
    assert resolve_corner_style(" bus ", SPORT) is BUS
    for junk in ("ludicrous", "", None, 3):
        style = resolve_corner_style(junk, SPORT)
        assert (style.lat_ms2, style.brake_share) == (SPORT.corner_lat_ms2, SPORT.corner_brake_share)


def test_the_bus_is_gentler_than_every_comfort_style_in_both_numbers():
    for style in CORNER_STYLES:
        if style is not BUS:
            assert BUS.lat_ms2 < style.lat_ms2
            assert BUS.brake_share <= style.brake_share


@pytest.mark.parametrize("accel", PROFILES)
@pytest.mark.parametrize("style", CORNER_STYLES)
def test_a_style_changes_the_bend_values_and_nothing_of_the_acceleration(accel, style):
    mixed = with_corner_style(accel, style)
    assert (mixed.corner_lat_ms2, mixed.corner_brake_share) == (style.lat_ms2, style.brake_share)
    for field in dataclasses.fields(accel):
        if field.name not in _BEND_FIELDS and field.name != "label":
            assert getattr(mixed, field.name) == getattr(accel, field.name)


@pytest.mark.parametrize("accel", PROFILES)
@pytest.mark.parametrize("style", CORNER_STYLES)
@pytest.mark.parametrize("radius", [-100, 100])
def test_the_bend_is_held_at_the_styles_speed_whatever_the_acceleration_style(accel, style, radius):
    speed = math.sqrt(style.lat_ms2 * abs(radius))
    assert corner_demand(bend(0, radius), speed, with_corner_style(accel, style)) == pytest.approx(0, abs=0.02)


def test_a_bus_slows_for_a_bend_the_normal_style_takes_at_speed():
    route = bend(150, 65)
    assert corner_demand(route, 17.0, NORMAL) >= 0.0
    assert corner_demand(route, 17.0, with_corner_style(NORMAL, BUS)) < -0.2


def test_a_bus_drives_a_winding_road_inside_its_own_lateral_limit():
    profile = with_corner_style(NORMAL, BUS)
    commands, lateral, dt, _ = _drive(_WINDING, set_ms=22.0, profile=profile)
    assert max(abs(b - a) for a, b in zip(commands, commands[1:])) / dt <= 1.2 + 1e-6
    assert max(lateral) < 1.1 * BUS.lat_ms2
    assert min(commands) > -1.2


class _SpyPlanner:
    def __init__(self):
        self.profile = None

    def accel_cap(self, route, speed_ms, profile, cruise_min_ms2, dt, age_s=0.0):
        self.profile = profile
        return None

    def reset(self):
        pass


def _tick(monkeypatch, accel, style):
    monkeypatch.setattr(Settings.instance(), "cc_accel_profile", accel)
    monkeypatch.setattr(Settings.instance(), "cc_corner_style", style)
    monkeypatch.setattr(acc_module, "map_snapshot", lambda: SimpleNamespace(route=bend(60, 65), t_mono=1.0))
    ctx = LongCtx(
        now=1.0, dt=0.05, speed_ms=20.0, gear_dashboard=1, retarderBrake=0, motorBrake=False,
        park_brake=False, game_throttle=0.0, game_clutch=0.0, game_brake=0.0, aeb_brake=False,
        connected=True, paused=False, em_stop=False, device_lost=False,
    )
    controller = acc_module.AdaptiveCruiseController()
    spy = _SpyPlanner()
    controller._corner_planner = spy
    controller._corner_cap(ctx, 0.5)
    return spy.profile


def test_the_acc_child_plans_with_the_selected_style_on_top_of_the_acceleration_style(monkeypatch):
    profile = _tick(monkeypatch, "Sport", "Bus")
    assert (profile.corner_lat_ms2, profile.corner_brake_share) == (BUS.lat_ms2, BUS.brake_share)
    assert profile.launch_ms2 == SPORT.launch_ms2 and profile.uncapped


def test_a_junk_style_in_memory_plans_with_the_acceleration_styles_bends(monkeypatch):
    profile = _tick(monkeypatch, "Efficiency", "ludicrous")
    assert profile == EFFICIENCY
