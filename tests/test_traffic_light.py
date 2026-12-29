"""Traffic light countdown: buffer, picking ego's light, merged yellow, worker. See core/traffic_light/README.md."""
from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.road_layout.game_map import pack_lane
from core.road_layout.lanes import LaneLine
from core.settings import Settings
from core.traffic_light import thread as worker
from core.traffic_light.buffer import (
    AMBER_TO_GREEN, AMBER_TO_RED, BUFFER_SIZE, GATE, GREEN, LIGHT, OFF, RED, SLEEP, SLOT, STALE_S,
    TrafficLightReader, decode,
)
from core.traffic_light.match import CONFIRM_S, KEEP_S, LaneStart, LightHold, lane_starts, light_ahead, pick, shown

REPO = Path(__file__).resolve().parents[1]
ROUTE = ((0.0, 0.0), (0.0, -30.0), (0.0, -120.0))


def _slot(x=0.0, z=0.0, *, y=0.0, yaw=0.0, kind=LIGHT, state=RED, number=0, left=5.0, cx=0, cz=0):
    return SLOT.pack(x, y, z, cx, cz, math.cos(yaw / 2), 0.0, math.sin(yaw / 2), 0.0, kind, left, state, number)


def _raw(*slots):
    return b"".join(slots).ljust(BUFFER_SIZE, b"\0")


def _lights(*slots):
    return decode(_raw(*slots))


# Yaw 0 faces -z in the game frame, so this lane runs north and its light faces the same way.
def _start(number=0, x=0.0, z=-50.0):
    return LaneStart(x, 0.0, z, 0.0, -1.0, number)


def _route(*alternatives, pts=ROUTE):
    return SimpleNamespace(pts=pts, alternatives=alternatives)


def test_a_slot_decodes_to_world_metres_and_empty_slots_are_dropped():
    lights = _lights(_slot(10.0, 20.0, cx=-2, cz=1, state=GREEN, number=3), _slot(kind=0), _slot(kind=GATE))
    assert [a.slot for a in lights] == [0, 2]
    assert (lights[0].x, lights[0].z, lights[0].state, lights[0].number) == (10.0 - 1024.0, 20.0 + 512.0, GREEN, 3)


def test_the_lanes_own_light_is_picked_and_not_one_with_another_number_or_facing_away():
    lights = _lights(
        _slot(4.0, -50.0, number=1), _slot(4.0, -52.0, number=0, state=GREEN), _slot(-4.0, -50.0, number=0, yaw=math.pi))
    metres, light = light_ahead(ROUTE, [_start(0)], lights)
    assert metres == pytest.approx(50.0)
    assert light.slot == 1


def test_lanes_that_disagree_show_nothing():
    lights = _lights(_slot(4.0, -50.0, number=0), _slot(4.0, -50.0, number=1))
    assert light_ahead(ROUTE, [_start(0), _start(1)], lights) is None
    assert light_ahead(ROUTE, [_start(0, x=5.0)], lights) is None


def test_two_lights_with_the_same_number_at_one_stop_line_show_nothing():
    assert light_ahead(ROUTE, [_start(0)], _lights(_slot(4.0, -50.0), _slot(-4.0, -50.0))) is None


def test_a_gate_is_never_matched():
    assert light_ahead(ROUTE, [_start(0)], _lights(_slot(4.0, -50.0, kind=GATE, state=1))) is None


def test_a_light_on_a_road_above_is_not_ours():
    assert light_ahead(ROUTE, [_start(0)], _lights(_slot(4.0, -50.0, y=12.0))) is None


def test_a_lane_whose_light_the_game_never_placed_does_not_hide_the_next_light():
    starts = [_start(7, z=-20.0), _start(0, z=-100.0)]
    metres, light = light_ahead(ROUTE, starts, _lights(_slot(4.0, -100.0)))
    assert (metres, light.number) == (pytest.approx(100.0), 0)


def test_a_light_placed_out_of_reach_or_a_full_buffer_still_hides_the_next_one():
    starts = [_start(7, z=-20.0), _start(0, z=-100.0)]
    across_the_junction = _lights(_slot(4.0, -100.0), _slot(4.0, -60.0, number=7))
    assert light_ahead(ROUTE, starts, across_the_junction) is None
    full = _lights(_slot(4.0, -100.0), *[_slot(900.0, 900.0, number=9)] * 39)
    assert len(full) == 40
    assert light_ahead(ROUTE, starts, full) is None


def test_another_way_ego_could_go_with_its_own_light_hides_both():
    left = ((0.0, 0.0), (-4.0, -45.0), (-4.0, -120.0))
    starts = [_start(0), _start(1, x=-4.0)]
    lights = _lights(_slot(3.0, -50.0, number=0), _slot(-7.0, -50.0, number=1))
    assert pick(_route(), starts, lights)[1].number == 0
    assert pick(_route(left), starts, lights) is None
    assert pick(_route(ROUTE), starts, lights)[1].number == 0


def test_without_a_route_or_lights_there_is_nothing_to_pick():
    assert pick(None, [_start()], _lights(_slot(4.0, -50.0))) is None
    assert pick(_route(), [_start()], []) is None


def test_yellow_counts_into_the_green_and_the_red_before_it_so_the_number_never_jumps():
    def said(state, left):
        return shown(_lights(_slot(state=state, left=left))[0])

    assert said(GREEN, 15.0) == ("green", 17.0)
    assert said(GREEN, 0.0) == said(AMBER_TO_RED, 2.0) == ("green", 2.0)
    assert said(AMBER_TO_RED, 0.5) == ("green", 0.5)
    assert said(RED, 0.0) == said(AMBER_TO_GREEN, 2.0) == ("red", 2.0)


@pytest.mark.parametrize("state", [OFF, SLEEP, 16])
def test_a_light_that_is_off_flashing_or_unknown_shows_nothing(state):
    assert shown(_lights(_slot(state=state))[0]) is None
    assert shown(None) is None


def test_a_match_has_to_hold_before_it_shows_and_rides_through_a_short_gap():
    lights = _lights(_slot(4.0, -50.0), _slot(4.0, -90.0, number=1))
    ours, other = lights
    hold = LightHold()
    assert hold.step(ours, lights, 0.0) is None
    assert hold.step(ours, lights, CONFIRM_S) is ours
    assert hold.step(None, lights, CONFIRM_S + KEEP_S) is ours
    assert hold.step(None, lights, CONFIRM_S + KEEP_S + 0.05) is None
    assert hold.step(ours, lights, 2.0) is None
    assert hold.step(ours, lights, 2.05 + CONFIRM_S) is ours
    assert hold.step(other, lights, 2.5) is None, "another light starts over, never the old one's number"


def test_lights_that_stopped_counting_are_dropped():
    reader = TrafficLightReader()
    raw = _raw(_slot(left=5.0))
    assert reader.accept(raw, 10.0)
    assert reader.accept(raw, 10.0 + STALE_S)
    assert reader.accept(raw, 10.1 + STALE_S) == []
    assert reader.accept(_raw(_slot(left=4.9)), 12.0)


def test_the_light_number_survives_from_the_junction_file_to_the_map_window():
    line = LaneLine("prefab", "t", ((0.0, 0.0, 0.0), (0.0, 0.0, -20.0)), 1, 2, 0, 1, 0.0, 1, 3)
    plain = LaneLine("road", "t", ((0.0, 0.0, 0.0), (0.0, 0.0, -20.0)), None, 3, 0, 1, 0.0)
    window = SimpleNamespace(lanes=[pack_lane(line), pack_lane(plain)])
    assert [(s.number, s.dx, s.dz) for s in lane_starts(window)] == [(3, 0.0, -1.0)]


@pytest.fixture
def rig(monkeypatch):
    """The worker on a stubbed map and buffer, with the option on."""
    t = worker.TrafficLightThread()
    line = LaneLine("prefab", "t", ((0.0, 0.0, -50.0), (0.0, 0.0, -80.0)), 1, 2, 0, 1, 0.0, 1, 0)
    snap = SimpleNamespace(window=SimpleNamespace(lanes=[pack_lane(line)]), route=_route(), t_mono=100.0)
    state = SimpleNamespace(snap=snap, lights=_lights(_slot(4.0, -50.0, state=GREEN, left=7.0)), now=100.0)
    t.running = True
    monkeypatch.setattr(worker, "map_snapshot", lambda: state.snap)
    monkeypatch.setattr(worker.time, "monotonic", lambda: state.now)
    monkeypatch.setattr(t._reader, "read", lambda now: state.lights)
    s = Settings.instance()
    keys = ("traffic_light_countdown", "show_cc_ui", "acc_enabled", "cc_mode")
    for key, value in zip(keys, (True, True, False, "Cruise control")):
        monkeypatch.setattr(s, key, value)
    yield t, state, s


def _run(t, state):
    for _ in range(5):
        t.loop()
        state.now += 0.1


def test_the_worker_publishes_the_light_and_clears_it_without_a_map(rig):
    t, state, _s = rig
    _run(t, state)
    assert t.data.light == ("green", 9.0)
    state.snap = None
    t.loop()
    assert t.data.light is None


@pytest.mark.parametrize("key", ["traffic_light_countdown", "show_cc_ui"])
def test_the_worker_is_silent_with_the_option_or_the_panel_off(rig, key):
    t, state, s = rig
    _run(t, state)
    setattr(s, key, False)
    t.loop()
    assert t.data.light is None


def test_acc_gets_the_stop_line_with_the_countdown_and_the_panel_off(rig):
    t, state, s = rig
    _run(t, state)
    assert t.data.stop is None
    s.traffic_light_countdown, s.show_cc_ui, s.acc_enabled = False, False, True
    t.loop()
    assert t.data.light is None
    assert (t.data.stop.metres, t.data.stop.red, t.data.stop.left_s) == (pytest.approx(50.0), False, 9.0)
    s.cc_mode = "Speed limiter"
    t.loop()
    assert t.data.stop is None


def test_the_countdown_is_off_by_default():
    assert Settings.__dataclass_fields__["traffic_light_countdown"].default is False


def test_only_accs_red_light_stop_reads_the_traffic_light():
    readers = set()
    for path in sorted((REPO / "core").rglob("*.py")):
        if path.parent.name == "traffic_light" or "__pycache__" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            named = (
                isinstance(node, ast.ImportFrom) and (node.module or "").startswith("core.traffic_light")
                or isinstance(node, ast.Constant) and node.value == "traffic_light_thread"
            )
            if named:
                readers.add(path.relative_to(REPO).as_posix())
    assert readers == {"core/longitudinal/red_light.py"}
