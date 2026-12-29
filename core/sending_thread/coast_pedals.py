"""No gas and no brake between two bids, for Efficiency coasting. See core/sending_thread/README.md."""

from __future__ import annotations

import math

# Once both pedals have been off this long, the measured accel is the truck's own roll.
_SETTLE_S: float = 0.8
_OBSERVE_TAU_S: float = 0.6
_THROTTLE_MAX: float = 0.01
# A light brake gives 40 to 80 % of its curve, so the brake that holds the top corrects this fast, 1/s.
_BRAKE_KI: float = 1.2
_BRAKE_I_MAX_MS2: float = 2.0
# The output filter only decays toward no pedal; below this it is one.
_SNAP_MS2: float = 0.01


def _ema(current: float, target: float, alpha: float) -> float:
    return current + alpha * (target - current)


class CoastPedals:
    """Gas follows the bid, the brake a higher one. Inactive, every method returns its input."""

    def __init__(self) -> None:
        self.brake_wanted_ms2: float = 0.0
        self._active: bool = False
        self._smooth: float | None = None
        self._rolling_s: float = 0.0
        self._pedals_off: bool = False
        self._gas_error: float = 0.0
        self._brake_error: float = 0.0
        self._error: float = 0.0
        self._learn: bool = True
        # Extra brake for a pedal weaker than its curve, never positive.
        self._brake_i: float = 0.0
        # Share of the slow integral measured with no pedal, 0 to 1. The gas map counts that roll itself.
        self._rolled: float = 0.0
        # What the gas gets back, added to the slow integral on the tick gas takes over.
        self.slow_shift: float = 0.0

    def begin(
        self, wanted: float, brake_wanted: float | None, allowed: bool, wanted_smooth: float, alpha: float,
        learn: bool = True,
    ) -> None:
        """Start a tick. *brake_wanted* at or below *wanted*, None or not finite means no coasting."""
        self._pedals_off = False
        self._learn = learn
        self.slow_shift = 0.0
        self.brake_wanted_ms2 = wanted
        if brake_wanted is not None and math.isfinite(brake_wanted):
            self.brake_wanted_ms2 = max(wanted, float(brake_wanted))
        self._active = allowed and self.brake_wanted_ms2 > wanted
        if not self._active:
            self._smooth = None
            self._rolling_s = 0.0
            self._brake_i = 0.0
            return
        target = self.brake_wanted_ms2
        self._smooth = max(wanted_smooth, target if self._smooth is None else _ema(self._smooth, target, alpha))

    def error(self, gas_error: float, raw_ms2: float, prev_effort: float, throttle: float, in_drive: bool,
              dt: float) -> float:
        """Tracking error against the bid of the pedal in use; inside the band there is none."""
        if not self._active:
            return gas_error
        brake_error = self._smooth - raw_ms2
        if not math.isfinite(brake_error):
            brake_error = 0.0
        self._gas_error, self._brake_error, self._error = gas_error, brake_error, gas_error
        rolling = False
        if prev_effort < 0.0:
            self._error = brake_error
            if in_drive and self._learn:
                self._brake_i = max(-_BRAKE_I_MAX_MS2, min(0.0, self._brake_i + _BRAKE_KI * brake_error * dt))
        elif prev_effort == 0.0:
            self._error = max(gas_error, min(0.0, brake_error))
            rolling = in_drive and throttle < _THROTTLE_MAX
        if prev_effort >= 0.0:
            self._brake_i = _ema(self._brake_i, 0.0, 1.0 - math.exp(-dt / _OBSERVE_TAU_S))
        self._rolling_s = self._rolling_s + dt if rolling else 0.0
        return self._error

    def observe(self, slow_i: float, fast_i: float, raw_ms2: float, road_load: float, clamp: float,
                dt: float) -> tuple[float, float]:
        """Move the integrals to the roll measured with no pedal, so the brake starts at the right strength."""
        if not self._active or self._rolling_s < _SETTLE_S:
            return slow_i, fast_i
        alpha = 1.0 - math.exp(-dt / _OBSERVE_TAU_S)
        fast_i = _ema(fast_i, 0.0, alpha)
        slow_i = _ema(slow_i, -(raw_ms2 + road_load) - fast_i, alpha)
        if self._learn:
            self._rolled = _ema(self._rolled, 1.0, alpha)
        return max(-clamp, min(clamp, slow_i)), fast_i

    def select(
        self, ff: float, trim: float, wanted: float, road_load: float, slow_i: float, kp: float, deadband: float,
    ) -> tuple[float, float]:
        """Feed-forward and trim for the gas, the brake, or neither. *road_load* includes *slow_i*."""
        gas_trim = trim + kp * (self._gas_error - self._error) if self._active else trim
        gas_ff = ff
        if self._rolled > 0.0:
            shift = min(self._rolled * deadband, max(0.0, -slow_i))
            gas_ff = wanted + road_load + shift
            if wanted > 0.0:
                gas_ff = max(0.0, gas_ff)
            if gas_ff + gas_trim > deadband:
                if self._learn:
                    self.slow_shift = shift
                    self._rolled = 0.0
                return gas_ff, gas_trim
        elif gas_ff + gas_trim > 0.0:
            return gas_ff, gas_trim
        if not self._active:
            return ff, trim
        brake_ff = self._smooth + road_load
        brake_trim = trim + kp * (self._brake_error - self._error) + self._brake_i
        if brake_ff + brake_trim < 0.0:
            return brake_ff, brake_trim
        self._pedals_off = True
        return 0.0, 0.0

    def settle(self, combined: float) -> float:
        """Snap a decayed output to no pedal at all."""
        return 0.0 if self._pedals_off and abs(combined) < _SNAP_MS2 else combined
