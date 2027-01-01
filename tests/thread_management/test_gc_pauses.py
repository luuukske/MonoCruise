"""Full memory cleanups stay short while driving, and nothing is kept for good (README, "Memory cleanup")."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

import pytest

from core.thread_management import gc_pauses
from core.thread_management.gc_pauses import GcPauses, quiet_moment


class _Loop:
    """An object only the collector can free."""

    def __init__(self) -> None:
        self.me = self


@pytest.fixture
def pauses(monkeypatch):
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(gc_pauses, "time", SimpleNamespace(
        monotonic=lambda: clock.now, perf_counter=lambda: clock.now))
    it = GcPauses()
    it.clock = clock
    it.start()
    yield it
    it.stop()


def test_what_survives_a_full_cleanup_is_not_walked_again(pauses):
    keep = [_Loop() for _ in range(5000)]
    gc.collect()
    assert gc.get_freeze_count() > 5000
    assert len(gc.get_objects(generation=2)) < 1000
    assert keep


def test_a_loop_dropped_after_it_was_set_aside_is_freed_by_the_next_sweep(pauses):
    old = _Loop()
    gone = weakref.ref(old)
    gc.collect()
    del old
    gc.collect()
    assert gone() is not None
    pauses.clock.now += gc_pauses.SWEEP_EVERY_S + 1.0
    assert pauses.poll(quiet=True)
    assert gone() is None


def test_a_sweep_waits_for_a_quiet_moment_but_not_forever(pauses):
    pauses.clock.now += gc_pauses.SWEEP_EVERY_S + 1.0
    assert not pauses.poll(quiet=False)
    assert pauses.poll(quiet=True)
    assert not pauses.poll(quiet=True)
    pauses.clock.now += gc_pauses.SWEEP_AT_LATEST_S + 1.0
    assert pauses.poll(quiet=False)


@pytest.mark.parametrize("connected, paused, speed, quiet", [
    (True, False, 20.0, False), (True, False, -3.0, False), (True, False, 0.0, True),
    (True, True, 20.0, True), (False, False, 20.0, True),
])
def test_quiet_is_no_game_a_pause_or_a_standing_truck(connected, paused, speed, quiet):
    data = SimpleNamespace(is_connected=connected, paused=paused, speed=speed)
    assert quiet_moment(SimpleNamespace(data=data)) is quiet


def test_no_telemetry_thread_is_quiet():
    assert quiet_moment(None)
