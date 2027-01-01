"""Keeps Python's memory cleanup from freezing every thread while driving. See README.md, "Memory cleanup"."""

from __future__ import annotations

import gc
import logging
import time

log = logging.getLogger("main")

# A full sweep waits for a quiet moment, and runs without one after the longer time.
SWEEP_EVERY_S = 300.0
SWEEP_AT_LATEST_S = 3600.0
_STANDING_MS = 0.15


def _keep_survivors(phase: str, info: dict) -> None:
    """Whatever outlives a full cleanup is set aside, so the next one only walks what is new."""
    if phase == "stop" and info.get("generation") == 2:
        gc.freeze()


class GcPauses:
    """``start`` once the app is built, ``poll`` from a slow timer."""

    def __init__(self) -> None:
        self._swept_at = 0.0

    def start(self) -> None:
        if _keep_survivors not in gc.callbacks:
            gc.callbacks.append(_keep_survivors)
        self._sweep()

    def stop(self) -> None:
        if _keep_survivors in gc.callbacks:
            gc.callbacks.remove(_keep_survivors)
        gc.unfreeze()

    def poll(self, quiet: bool) -> bool:
        """Sweep everything when it is due; True when it did."""
        since = time.monotonic() - self._swept_at
        if since < (SWEEP_EVERY_S if quiet else SWEEP_AT_LATEST_S):
            return False
        self._sweep()
        return True

    def _sweep(self) -> None:
        began = time.perf_counter()
        gc.unfreeze()
        found = gc.collect()
        self._swept_at = time.monotonic()
        log.debug("memory sweep: %d freed, %d kept, %.0f ms",
                  found, gc.get_freeze_count(), (time.perf_counter() - began) * 1000.0)


def quiet_moment(telemetry) -> bool:
    """No game, a paused one or a standing truck: nobody notices a few lost ticks."""
    data = getattr(telemetry, "data", None)
    if data is None or not data.is_connected or data.paused:
        return True
    return abs(data.speed) < _STANDING_MS
