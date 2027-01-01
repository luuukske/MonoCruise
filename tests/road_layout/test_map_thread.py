"""Map worker states with a stub map: no archives, no game, no registry siblings."""

from __future__ import annotations

import time

import pytest

import core.map_thread.thread as mt
from core.road_layout.ego_lane import LineIndex
from core.road_layout.game_map import LaneWindow, WindowBuild, pack_lane
from core.road_layout.lanes import LaneLine
from core.settings import Settings


@pytest.fixture(autouse=True)
def _aeb_on(monkeypatch):
    """With every feature off the map worker rests (tests/test_feature_needs.py)."""
    monkeypatch.setattr(Settings.instance(), "AEB_enabled", True)


class _StubMap:
    def __init__(self) -> None:
        line = LaneLine("road", "t", tuple((float(x), 0.0, 0.0) for x in range(-300, 701, 10)), None, 1, 0, 1, 0.0)
        lanes = (pack_lane(line),)
        self.window = LaneWindow((line,), (), (-600.0, 600.0, -600.0, 600.0), lanes, LineIndex(lanes))
        self.builds = 0

    def sectors_needed(self, *box):
        return []

    def sector(self, key):
        return None

    def lanes_in_box(self, *box):
        self.builds += 1
        return self.window

    def window_build(self, *box):
        window = self.lanes_in_box(*box)

        def parts():
            yield
            return window

        return WindowBuild(parts())


def _thread(monkeypatch, *, enabled=True, game="ets2", pose=(0.0, 0.0, 0.4, 1.0, 0.0)):
    monkeypatch.setattr(mt, "_enabled", lambda: enabled)
    monkeypatch.setattr(mt, "_running_game", lambda: game)
    monkeypatch.setattr(mt, "_ego_pose", lambda: pose)
    monkeypatch.setattr(mt, "_mod_mounts", lambda game: ())
    thread = mt.MapThread()
    thread.running = True
    thread._game = game
    thread._map = _StubMap()
    return thread


def test_ready_snapshot_carries_ego_route(monkeypatch):
    thread = _thread(monkeypatch)
    thread.loop()
    snap = thread.data.snapshot
    assert snap.status == "ready"
    assert snap.route is not None and abs(snap.route.offset_m - 0.4) < 1e-6
    assert snap.fresh(time.monotonic())


def test_window_is_reused_while_ego_stays_inside(monkeypatch):
    thread = _thread(monkeypatch)
    thread.loop()
    thread.loop()
    assert thread._map.builds == 1


class _SlowMap(_StubMap):
    """A window build that needs ``passes`` loop passes, like a dense window in budget slices."""

    def __init__(self, passes: int) -> None:
        super().__init__()
        self.passes = passes

    def window_build(self, *box):
        self.builds += 1
        line = LaneLine("road", "t", ((box[0], 0.0, box[2]), (box[1], 0.0, box[3])), None, self.builds, 0, 1, 0.0)
        lanes = (pack_lane(line),)
        window = LaneWindow((line,), (), box, lanes, LineIndex(lanes))

        def parts():
            for _ in range(self.passes - 1):
                yield
            return window

        return WindowBuild(parts())


def test_a_build_is_one_slice_per_expired_deadline_and_ends_with_the_window():
    def parts():
        yield
        yield
        return "window"

    build = WindowBuild(parts())
    assert build.step(0.0) is None
    assert build.step(0.0) is None
    assert build.step(0.0) == "window"
    assert build.finish() == "window"


def test_the_old_window_serves_while_the_next_one_builds(monkeypatch):
    pose = {"p": (0.0, 0.0, 0.4, 1.0, 0.0)}
    thread = _thread(monkeypatch)
    # No budget left: every pass runs exactly one slice.
    monkeypatch.setattr(mt, "_BUDGET_S", 0.0)
    monkeypatch.setattr(mt, "_ego_pose", lambda: pose["p"])
    thread._map = _SlowMap(passes=1)
    thread.loop()
    first = thread.data.snapshot.window
    thread._map.passes = 3
    pose["p"] = (350.0, 0.0, 0.4, 1.0, 0.0)
    thread.loop()
    thread.loop()
    snap = thread.data.snapshot
    assert snap.status == "ready" and snap.window is first
    thread.loop()
    assert thread.data.snapshot.window is not first
    assert thread.data.snapshot.window.box == (-250.0, 950.0, -599.6, 600.4)


def test_a_jump_during_a_build_starts_it_over_where_ego_is(monkeypatch):
    pose = {"p": (0.0, 0.0, 0.4, 1.0, 0.0)}
    thread = _thread(monkeypatch)
    monkeypatch.setattr(mt, "_BUDGET_S", 0.0)
    monkeypatch.setattr(mt, "_ego_pose", lambda: pose["p"])
    thread._map = _SlowMap(passes=1)
    thread.loop()
    thread._map.passes = 3
    pose["p"] = (350.0, 0.0, 0.4, 1.0, 0.0)
    thread.loop()
    pose["p"] = (5000.0, 0.0, 0.4, 1.0, 0.0)
    for _ in range(3):
        thread.loop()
    assert thread.data.snapshot.window.box == (4400.0, 5600.0, -599.6, 600.4)


def test_disabled_publishes_off(monkeypatch):
    thread = _thread(monkeypatch, enabled=False)
    thread.loop()
    assert thread.data.snapshot.status == "off"
    assert thread.data.snapshot.route is None


def test_no_game_waits(monkeypatch):
    thread = _thread(monkeypatch, game="")
    thread.loop()
    assert thread.data.snapshot.status == "waiting"


def test_stale_or_missing_snapshot_reads_as_no_map(monkeypatch):
    assert mt.map_snapshot() is None or mt.map_snapshot().status == "ready"
    old = mt.MapSnapshot("ready", t_mono=time.monotonic() - 5.0)
    assert not old.fresh(time.monotonic())


class _OverlayMap(_StubMap):
    def with_overlay(self, archives, mark_added=True):
        self.overlaid = list(archives)
        overlay = _OverlayMap()
        overlay.is_overlay = True
        overlay.mark_added = mark_added
        overlay.layered_on = self
        return overlay


def _tmp_thread(monkeypatch, *, archives=1, enabled=True):
    thread = _thread(monkeypatch)
    thread._map = thread._base_map = _OverlayMap()
    state = {"signal": True, "opened": 0}
    monkeypatch.setattr(mt, "_tmp_signal", lambda: state["signal"])
    monkeypatch.setattr(mt, "_tmp_enabled", lambda: enabled)

    class _Opener:
        def __init__(self, game):
            state["opened"] += 1
            self.archives = [object()] * archives
            self.done = False

        def step(self):
            self.done = True
            return True

    monkeypatch.setattr(mt, "TmpOverlayOpener", _Opener)
    return thread, state


def test_connecting_to_truckersmp_layers_its_map_additions(monkeypatch):
    thread, _ = _tmp_thread(monkeypatch)
    thread.loop()
    assert thread._map is thread._overlay_map and thread._map is not thread._base_map
    assert getattr(thread._map, "is_overlay", False)
    thread.loop()
    snap = thread.data.snapshot
    assert snap.status == "ready" and snap.tmp


def test_no_truckersmp_signal_keeps_the_base_map(monkeypatch):
    thread, state = _tmp_thread(monkeypatch)
    state["signal"] = False
    thread.loop()
    assert thread._map is thread._base_map and not thread.data.snapshot.tmp
    assert state["opened"] == 0


def test_the_overlay_outlives_a_short_gap_then_drops(monkeypatch):
    thread, state = _tmp_thread(monkeypatch)
    thread.loop()
    state["signal"] = False
    thread.loop()
    assert thread._map is thread._overlay_map
    thread._tmp_seen = time.monotonic() - mt._TMP_HOLD_S - 1.0
    thread.loop()
    assert thread._map is thread._base_map and not thread.data.snapshot.tmp


def test_switch_off_in_config_keeps_the_base_map(monkeypatch):
    thread, state = _tmp_thread(monkeypatch, enabled=False)
    thread.loop()
    assert thread._map is thread._base_map and state["opened"] == 0


def test_no_archives_is_tried_once_and_the_base_map_stays(monkeypatch):
    thread, state = _tmp_thread(monkeypatch, archives=0)
    for _ in range(3):
        thread.loop()
    assert thread._map is thread._base_map and state["opened"] == 1
    assert thread.data.snapshot.status == "ready" and not thread.data.snapshot.tmp


class _Pack:
    def listdir(self, key):
        return ([], []) if key == "map/europe" else None


def test_mounted_mods_layer_under_the_truckersmp_map(monkeypatch):
    from pathlib import Path

    thread, _ = _tmp_thread(monkeypatch)
    thread._base_map.map_name = "europe"

    class _ModOpener:
        def __init__(self, game, mounts=None):
            self.archives = [_Pack()]
            self.done = False

        def step(self):
            self.done = True
            return True

    monkeypatch.setattr(mt, "ModOverlayOpener", _ModOpener)
    monkeypatch.setattr(mt, "_mod_mounts", lambda game: (Path("pack.scs"),))
    thread.loop()
    assert thread._mod_map is not None and thread._mod_map.mark_added is False
    assert thread._map.layered_on is thread._mod_map and thread._map.mark_added is True
    assert thread.data.snapshot.status == "ready" and thread.data.snapshot.tmp


def test_clearing_the_mounted_mods_returns_to_the_base_under_truckersmp(monkeypatch):
    from pathlib import Path

    thread, _ = _tmp_thread(monkeypatch)
    thread._base_map.map_name = "europe"
    listed = {"mods": (Path("pack.scs"),)}

    class _ModOpener:
        def __init__(self, game, mounts=None):
            self.archives = [_Pack()] if mounts else []
            self.done = False

        def step(self):
            self.done = True
            return True

    monkeypatch.setattr(mt, "ModOverlayOpener", _ModOpener)
    monkeypatch.setattr(mt, "_mod_mounts", lambda game: listed["mods"])
    thread.loop()
    assert thread._mod_map is not None
    listed["mods"] = ()
    thread._mod_check_at = 0.0
    thread.loop()
    assert thread._mod_map is None
    assert thread._map.layered_on is thread._base_map
    assert thread.data.snapshot.tmp


def test_a_broken_overlay_build_keeps_the_base_map(monkeypatch):
    thread, state = _tmp_thread(monkeypatch)

    def boom(archives):
        raise ValueError("bad archive")

    thread._base_map.with_overlay = boom
    for _ in range(3):
        thread.loop()
    assert thread._map is thread._base_map and state["opened"] == 1
    assert thread.data.snapshot.status == "ready"
