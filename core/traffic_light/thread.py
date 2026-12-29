"""Finds ego's next traffic light for the cruise panel's countdown. Display only: nothing that drives
the truck may read this. See core/traffic_light/README.md."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

from core.map_thread.thread import map_snapshot
from core.thread_management.base_thread import BaseThread, ThreadData
from core.traffic_light.buffer import TrafficLightReader
from core.traffic_light.match import LaneStart, LightHold, lane_starts, pick, shown

logger = logging.getLogger(__name__)


@dataclass
class TrafficLightData(ThreadData):
    # ("red" or "green", seconds until it changes); None without a light MonoCruise is sure of.
    light: tuple[str, float] | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)


class TrafficLightThread(BaseThread):
    loop_interval = 0.1
    max_restarts = 3

    def __init__(self) -> None:
        super().__init__(name="traffic_light_thread")
        self.data = TrafficLightData()
        self._reader = TrafficLightReader()
        self._hold = LightHold()
        self._window: object | None = None
        self._starts: list[LaneStart] = []

    def setup(self) -> None:
        logger.debug("traffic light thread setup")

    def loop(self) -> None:
        if not self.running:
            return
        if not _enabled():
            self._reader.close()
            self._window, self._starts = None, []
            self._publish(None)
            return
        now = time.monotonic()
        snap = map_snapshot()
        if snap is None:
            self._hold = LightHold()
            self._publish(None)
            return
        if snap.window is not self._window:
            self._window, self._starts = snap.window, lane_starts(snap.window)
        lights = self._reader.read(now)
        self._publish(shown(self._hold.step(pick(snap.route, self._starts, lights), lights, now)))

    def teardown(self) -> None:
        self._publish(None)
        self._reader.close()

    def _publish(self, light: tuple[str, float] | None) -> None:
        with self.data._lock:
            self.data.light = light


def _enabled() -> bool:
    try:
        from core.settings import Settings
        s = Settings()
        return bool(s.traffic_light_countdown and s.show_cc_ui)
    except Exception:
        logger.debug("settings unreadable, the traffic light countdown stays off")
        return False
