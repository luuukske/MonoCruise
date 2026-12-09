"""AEB's sub-engagement FF assist on the driver's own braking. See README.md, FF assist."""

from __future__ import annotations

from core.aeb.calibration import AEBCalibration, DEFAULT as _AEB_CAL_DEFAULT

# Gas at or above this is the driver's override of every AEB pedal path.
GAS_OVERRIDE: float = 0.8


def assist_weight(driver_pedal: float, cal: AEBCalibration = _AEB_CAL_DEFAULT) -> float:
    """Share of AEB's demand the assist may add, from the driver's pedal after the brake curve."""
    lo = cal.ff_assist_ramp_lo
    span = max(cal.ff_assist_full_pedal - lo, 1e-6)
    return min(max((driver_pedal - lo) / span, 0.0), 1.0)


class FfAssist:
    """Lifts the brake toward AEB's FF pedal by the driver's own braking, rising at a limited rate."""

    def __init__(self, cal: AEBCalibration = _AEB_CAL_DEFAULT) -> None:
        self._cal = cal
        self._lift = 0.0

    @property
    def lift(self) -> float:
        return self._lift

    def reset(self) -> None:
        self._lift = 0.0

    def step(self, b: float, ff_pedal: float, driver_pedal: float, gas: float,
             dt: float) -> float:
        """Brake pedal after the assist: ``b`` plus a lift that never exceeds the weighted shortfall."""
        w = assist_weight(driver_pedal, self._cal)
        if ff_pedal <= b or w <= 0.0 or gas >= GAS_OVERRIDE:
            self._lift = 0.0
            return b
        wanted = (ff_pedal - b) * w
        rise = self._cal.ff_assist_rise_per_s * max(dt, 0.0)
        self._lift = min(wanted, self._lift + rise)
        return b + self._lift
