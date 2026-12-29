"""LongitudinalController base + LongCtx/LongOutput. See core/longitudinal/README.md."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LongCtx:
    """Per-tick input snapshot for longitudinal controllers. See `core/longitudinal/README.md`."""
    now: float                  # monotonic clock
    dt: float                   # seconds since previous tick
    speed_ms: float
    gear_dashboard: int
    retarderBrake: int
    motorBrake: bool
    park_brake: bool
    game_throttle: float
    game_clutch: float
    game_brake: float
    aeb_brake: bool             # event flag (drives CC disarm-on-stop)
    connected: bool
    paused: bool
    em_stop: bool
    device_lost: bool
    # Raw physical brake pedal value (pre-OPD). Distinguishes user-pressed
    # See `core/longitudinal/README.md`.
    user_raw_brake: float = 0.0
    # Maximum brake value sent to the game over the last 0.5 s.
    # See `core/longitudinal/README.md`.
    commanded_brake_recent_max: float = 0.0
    # The driver's own gas, and a set/+ or start button held: both mean "go" at a green light.
    user_gas: float = 0.0
    resume: bool = False


@dataclass(slots=True)
class LongOutput:
    """One controller's bid for a single tick. See `core/longitudinal/README.md`."""
    wanted_ms2: float | None
    active: bool
    # Separate, higher bid for the brake alone; None means the brake follows wanted_ms2.
    brake_ms2: float | None = None


class LongitudinalController:
    """Base class. Children override `step()` and `reset()`."""

    name: str = "base"

    def step(self, ctx: LongCtx) -> LongOutput:
        raise NotImplementedError

    def reset(self) -> None:
        """Clear internal smoothing/integrator state."""
        pass

    @property
    def active(self) -> bool:
        """Is this controller currently bidding? Default False: children override."""
        return False

    # Shared math helpers: lifted from the cruise control PID and mapper.

    @staticmethod
    def _ema_step(current: float, sample: float, alpha: float) -> float:
        return current + alpha * (sample - current)

    @staticmethod
    def _ema_alpha(dt: float, tau_s: float) -> float:
        if tau_s <= 0.0:
            return 1.0
        return 1.0 - math.exp(-dt / max(tau_s, 1e-6))

