"""Which features are switched on, so a worker rests while nothing reads it (core/thread_management/README.md)."""

from __future__ import annotations

import logging

from core.settings import Settings

logger = logging.getLogger(__name__)

# A resting worker looks this often whether it is needed again.
IDLE_INTERVAL_S = 0.25


def acc_on() -> bool:
    """ACC can pick leads: switched on, and the buttons drive cruise control rather than the limiter."""
    return bool(Settings.acc_enabled) and Settings.cc_mode == "Cruise control"


def _or_yes(read) -> bool:
    """Unreadable settings count as needed: a safety feature must never rest by mistake."""
    try:
        return bool(read())
    except Exception:
        logger.debug("settings unreadable, workers keep running", exc_info=True)
        return True


def traffic_needed() -> bool:
    """Something reads the vehicles around ego."""
    return _or_yes(lambda: Settings.AEB_enabled or acc_on() or Settings.ldw_enabled or Settings.lka_enabled
                   or Settings.la_enabled or Settings.debug)


def map_needed() -> bool:
    """Something reads the map; the panel's traffic light countdown needs it without any other feature."""
    return traffic_needed() or _or_yes(lambda: Settings.traffic_light_countdown and Settings.show_cc_ui)


def target_routes_needed() -> bool:
    """AEB or ACC reads the other vehicles' routes, most of the map's work."""
    return _or_yes(lambda: Settings.AEB_enabled or acc_on() or Settings.debug)


def pace(thread, resting: bool) -> None:
    """Slow a resting worker's loop down. The watchdog and the stall probe read the same interval."""
    wanted = IDLE_INTERVAL_S if resting else type(thread).loop_interval
    if thread.loop_interval != wanted:
        thread.loop_interval = wanted
