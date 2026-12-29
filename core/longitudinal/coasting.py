"""Efficiency coasting: how far above the set speed CC lets the truck roll. See core/longitudinal/README.md."""

from __future__ import annotations

import math

from .base import LongOutput

# m/s2 of allowed roll-up per m/s left below the top of the band. This is what fades the brake in.
_TOP_GAIN = 0.25
# The set speed counts as reached this far above it.
_REACHED_KMH = 0.5
# A band narrower than this is no band: set speed at the global limit behaves exactly as without it.
_MIN_BAND_KMH = 0.5
# Low speeds belong to launch, hold and the creep logic.
_MIN_SPEED_MS = 20.0 / 3.6
# How fast the brake target may open and close, m/s3.
_OPEN_JERK_MS3 = 1.0
_CLOSE_JERK_MS3 = 2.5


def arbitrate_brake(command_ms2: float, *outs: LongOutput) -> float:
    """The bid the brake follows: *command_ms2*, or higher when only CC's coasting bid raises it."""
    bids = [
        o.wanted_ms2 if o.brake_ms2 is None else o.brake_ms2
        for o in outs if o.active and o.wanted_ms2 is not None
    ]
    return max(command_ms2, min(bids)) if bids else command_ms2


class CoastBand:
    """Turns the CC bid into a second, higher bid for the brake alone.

    Gas follows the bid, the brake follows this one, and between them neither pedal is used.
    """

    def __init__(self) -> None:
        self._target_kmh: float | None = None
        self._reached: bool = False
        self._prev_ms2: float | None = None

    def disengage(self) -> None:
        self._target_kmh = None
        self._reached = False
        self._prev_ms2 = None

    def restart(self) -> None:
        """Forget the last brake target but keep whether the set speed was reached."""
        self._prev_ms2 = None

    def step(
        self,
        bid_ms2: float,
        speed_ms: float,
        target_kmh: float,
        over_kmh: float,
        limit_kmh: float | None,
        accel_min_ms2: float,
        dt: float,
    ) -> float:
        """Brake bid, never below *bid_ms2*; equal to it whenever coasting does not apply."""
        # A lowered set speed is a request to slow down: roll again only once it is reached.
        if self._target_kmh is None or target_kmh < self._target_kmh:
            self._reached = False
        self._target_kmh = target_kmh
        if speed_ms * 3.6 <= target_kmh + _REACHED_KMH:
            self._reached = True

        top_kmh = target_kmh + max(0.0, over_kmh)
        if limit_kmh is not None:
            top_kmh = min(top_kmh, limit_kmh)
        allowed = (
            self._reached
            and speed_ms >= _MIN_SPEED_MS
            and math.isfinite(speed_ms)
            and top_kmh - target_kmh >= _MIN_BAND_KMH
        )
        wanted = bid_ms2
        if allowed:
            wanted = max(bid_ms2, accel_min_ms2, _TOP_GAIN * (top_kmh / 3.6 - speed_ms))

        prev = self._prev_ms2
        if prev is not None:
            step_s = max(0.0, dt)
            wanted = max(prev - _CLOSE_JERK_MS3 * step_s, min(prev + _OPEN_JERK_MS3 * step_s, wanted))
        wanted = max(wanted, bid_ms2)
        self._prev_ms2 = wanted
        return wanted
