"""ACC stops for ego's own red light. It only ever lowers ACC's bid. See core/longitudinal/README.md, Red lights."""

from __future__ import annotations

import logging
import math

from core.radar.ego_geometry import REF_HALF_LENGTH_M
from core.thread_management.registry import registry
from core.traffic_light.match import StopLine

from .base import LongCtx
from .corner_speed import CornerCommand

logger = logging.getLogger(__name__)

# The bumper stops this far short of the junction lane's start, where the light stands.
_SHORT_M = 3.0
# Braking builds up to this decel and then holds what meets the line (m/s2).
_COMFORT_MS2 = 1.0
_ONSET_GAIN = 4.0
# A light that turns green in time is worth easing off earlier for, so ego rolls through instead of stopping.
_ROLL_MS2 = 0.3
# Light braking builds up late: the distance covered meanwhile does not count.
_LEAD_S = 0.6
# Harder than this at the first look is too late to stop gently: left to the driver.
_LATE_MS2 = 1.9
# Past comfort the brake is asked for this much more than the need, or its slow build-up runs ego over the line.
_FIRM_GAIN = 1.5
_FLOOR_MS2 = -3.0
# A red this close to its end still counts as red on arrival (s).
_GREEN_SPARE_S = 0.5
# Once braking for a green about to end, it has to be reachable by this much more to let go.
_MAKE_IT_GAIN = 1.15
_NEAR_M = 0.5
# Past the line by this much there is nothing left to stop for.
_PAST_M = 1.0
# A light that is no longer matched is kept this long, and to the end of its red once ego is nearly stopped.
_KEEP_S = 1.0
_CRAWL_MS = 3.0
_FRESH_S = 0.5
# The last metres at walking pace: stop, do not creep up to the line on the gas.
_SETTLE_MS2 = 0.5
_SETTLE_LEFT_S = 3.0
# At rest this close to the line, ACC stays put until the light is green and the driver says go.
_HOLD_ROOM_M = 10.0
_REST_MS = 0.15
_MOVING_MS = 1.0
_DRIVER_GAS = 0.02
# A light the driver drove on for counts again once it has been out of sight this long.
_DISMISS_S = 5.0


def stop_line() -> StopLine | None:
    """The traffic light worker's stop line, or None without a live worker or a light it is sure of."""
    try:
        worker = registry.get_thread("traffic_light_thread")
        if not worker.is_alive():
            return None
        with worker.data._lock:
            return worker.data.stop
    except (KeyError, AttributeError):
        return None


def ego_front_m() -> float:
    """Ego's bumper ahead of its position, from the radar's wheel layout."""
    try:
        front = float(registry.get_thread("radar_thread").data.ego_geometry.front_m)
    except (KeyError, AttributeError, TypeError, ValueError):
        return REF_HALF_LENGTH_M
    return front if math.isfinite(front) else REF_HALF_LENGTH_M


class RedLight:
    """Brakes for the light ahead at one constant rate, holds there, and waits for the driver to go."""

    def __init__(self) -> None:
        self._command = CornerCommand()
        self._line: StopLine | None = None
        self._room_m = 0.0
        self._left_s = 0.0
        self._seen = -math.inf
        self._braking = False
        self._dismissed: tuple | None = None
        self._dismissed_seen = -math.inf
        self.held = False

    @property
    def binding(self) -> bool:
        return self.held or self._braking

    def reset(self) -> None:
        """Forget the braking. A stop at the line and a light the driver drove on for outlive a pause or CC off."""
        self._command.reset()
        self._line = None
        self._braking = False

    def step(
        self, ctx: LongCtx, line: StopLine | None, bid: float, coast_bid: float | None = None,
        front_m: float = REF_HALF_LENGTH_M, lead_holds: bool = False,
    ) -> float | None:
        """The cap for this tick, or None. *lead_holds*: ego is stopped behind a vehicle, not at the line."""
        self._track(ctx, line, front_m)
        gas = ctx.user_gas > _DRIVER_GAS
        if self.held:
            if ctx.speed_ms > _MOVING_MS:
                self.held = False
                if gas:
                    self._dismiss(ctx.now)
            elif (gas or ctx.resume) and not self._red():
                self._set_held(False, "driver goes")
        elif (ctx.speed_ms < _REST_MS and self._red()
              and -_SHORT_M - _PAST_M < self._room_m < _HOLD_ROOM_M and not lead_holds and not self._is_dismissed(ctx.now)):
            self._set_held(True, "stopped at a red light")
        if self.held:
            self._braking = False
            self._command.hold_at(0.0)
            return 0.0
        if gas and self._braking and ctx.speed_ms > _MOVING_MS:
            self._dismiss(ctx.now)
        demand = None if self._is_dismissed(ctx.now) else self._demand(ctx.speed_ms)
        self._set_braking(demand is not None and demand < min(bid, 0.0), ctx.speed_ms)
        return self._command.step(demand, bid, ctx.dt, _FLOOR_MS2, coast_bid)

    def _track(self, ctx: LongCtx, line: StopLine | None, front_m: float) -> None:
        if line is not None and not 0.0 <= ctx.now - line.t_mono <= _FRESH_S:
            line = None
        travelled = max(0.0, ctx.speed_ms) * ctx.dt
        if line is None or line is self._line:
            self._room_m -= travelled
            self._left_s -= ctx.dt
        else:
            if self._line is None or line.key != self._line.key:
                self._braking = False
            age = ctx.now - line.t_mono
            self._line = line
            self._room_m = line.metres - front_m - _SHORT_M - max(0.0, ctx.speed_ms) * age
            self._left_s = line.left_s - age
        if line is not None:
            self._seen = ctx.now
        elif self._line is not None and ctx.now - self._seen > _KEEP_S:
            nearly_stopped = ctx.speed_ms < _CRAWL_MS and self._line.red and self._room_m < _HOLD_ROOM_M
            if self._left_s <= 0.0 or not nearly_stopped:
                self._line = None

    def _red(self) -> bool:
        return self._line is not None and self._line.red

    def _demand(self, speed_ms: float) -> float | None:
        """Accel that meets the line, or None when nothing binds. Large values mean free road."""
        if self._line is None or speed_ms <= 0.0 or self._room_m < -_SHORT_M - _PAST_M:
            return None
        room = self._room_m - speed_ms * _LEAD_S
        need = speed_ms * speed_ms / (2.0 * max(room, _NEAR_M))
        onset = _COMFORT_MS2
        if self._line.red:
            left = max(0.0, self._left_s) + _GREEN_SPARE_S
            if speed_ms < _CRAWL_MS and self._room_m < _HOLD_ROOM_M and left > _SETTLE_LEFT_S:
                return -min(-_FLOOR_MS2, max(need, _SETTLE_MS2))
            if self._room_m > 0.5 * speed_ms * left:
                # The decel that reaches the line just as it turns green, and the speed ego then has.
                need = 2.0 * (speed_ms * left - self._room_m) / (left * left)
                rolling = min(1.0, max(0.0, 2.0 * (1.0 - need * left / speed_ms)))
                onset += rolling * (_ROLL_MS2 - _COMFORT_MS2)
        else:
            reach = speed_ms * max(0.0, self._left_s) / (_MAKE_IT_GAIN if self._braking else 1.0)
            if reach >= self._room_m + _SHORT_M:
                return None
        if need > _LATE_MS2 and not self._braking:
            return None
        if need > _COMFORT_MS2:
            need = _COMFORT_MS2 + _FIRM_GAIN * (need - _COMFORT_MS2)
        return max(_FLOOR_MS2, _ONSET_GAIN * max(0.0, onset - need) - need)

    def _dismiss(self, now: float) -> None:
        if self._line is not None:
            self._dismissed, self._dismissed_seen = self._line.key, now
            logger.debug("red light: driver drives on")

    def _is_dismissed(self, now: float) -> bool:
        if self._dismissed is None:
            return False
        if self._line is not None and self._line.key == self._dismissed:
            self._dismissed_seen = now
            return True
        if now - self._dismissed_seen > _DISMISS_S:
            self._dismissed = None
        return False

    def _set_held(self, held: bool, why: str) -> None:
        self.held = held
        logger.debug("red light: %s", why)

    def _set_braking(self, braking: bool, speed_ms: float) -> None:
        if braking != self._braking and self._line is not None:
            logger.debug("red light: %s at %.0f km/h, %.0f m to go, %s for %.0f s", "braking" if braking else "let go",
                         speed_ms * 3.6, self._room_m, "red" if self._line.red else "green", self._left_s)
        self._braking = braking
