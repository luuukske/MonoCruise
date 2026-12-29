"""ACC following-distance, corner speed and red light commands. See core/longitudinal/README.md."""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path

from core.cruise_control_thread.acc_controller import AdaptiveCruiseController as _ACCFollowingDistance
from core.cruise_control_thread.acc_debug import AccDebugLog
from core.map_thread.thread import map_snapshot
from core.settings import Settings

from .accel_envelope import resolve_profile
from .base import LongCtx, LongitudinalController, LongOutput
from .corner_speed import CornerCommand, CornerPlanner
from .corner_style import resolve_corner_style, with_corner_style
from .red_light import RedLight, ego_front_m, stop_line

logger = logging.getLogger(__name__)


def free_road_target_ms2(cruise_bid_ms2: float | None, inner: _ACCFollowingDistance) -> float:
    """ACC's cap with no lead, and what a far lead lifts toward: the cruise bid.

    Bounded one onset dead band above `a_max`, so a lead that starts to bind is met at
    the plain jerk rate instead of a step. See core/longitudinal/README.md.
    """
    cfg = inner.config
    floor = cfg.no_lead_ceiling_ms2
    if cruise_bid_ms2 is None or not math.isfinite(cruise_bid_ms2):
        return floor
    return max(floor, min(cruise_bid_ms2, cfg.a_max_ms2 + cfg.j_onset_dead_ms2))


class AdaptiveCruiseController(LongitudinalController):
    """Apply the most restrictive ACC command to the cruise bid."""

    name = "acc"

    def __init__(self) -> None:
        self._inner = _ACCFollowingDistance()
        self._corner_planner = CornerPlanner()
        self._corner_command = CornerCommand()
        self._red_light = RedLight()
        self._debug_log: AccDebugLog | None = None

    @property
    def active(self) -> bool:
        # ACC is "armed" whenever the user enabled it and we're in cruise mode.
        # See `core/longitudinal/README.md`.
        return bool(Settings.acc_enabled) and Settings.cc_mode == "Cruise control"

    def step(
        self, ctx: LongCtx, cruise_bid_ms2: float | None = None, cruise_brake_ms2: float | None = None,
    ) -> LongOutput:
        if not self.active:
            self.reset()
            return LongOutput(None, False)
        free_road = free_road_target_ms2(cruise_bid_ms2, self._inner)
        cap_ms2 = self._inner.accel_cap_ms2(ctx.speed_ms, free_road)
        corner = self._corner_cap(
            ctx, cap_ms2 if cruise_bid_ms2 is None else min(cruise_bid_ms2, cap_ms2),
            None if cruise_brake_ms2 is None else min(cruise_brake_ms2, cap_ms2),
        )
        if corner is not None:
            cap_ms2 = min(cap_ms2, corner)
        light = self._light_cap(
            ctx, cap_ms2 if cruise_bid_ms2 is None else min(cruise_bid_ms2, cap_ms2),
            None if cruise_brake_ms2 is None else min(cruise_brake_ms2, cap_ms2),
        )
        if light is not None:
            cap_ms2 = min(cap_ms2, light)
        if Settings.debug:
            self._debug_tick(cap_ms2, free_road, ctx.speed_ms)
        return LongOutput(cap_ms2, True)

    def _corner_cap(self, ctx: LongCtx, cruise_bid: float, coast_bid: float | None = None) -> float | None:
        # No map or a stale one clears the profile; the command then lets go at its jerk limit.
        # A fault here must never reach the following cap.
        try:
            snap = map_snapshot()
            if snap is None:
                self._corner_planner.reset()
                demand = None
            else:
                accel = resolve_profile(Settings.cc_accel_profile)
                style = resolve_corner_style(getattr(Settings, "cc_corner_style", None), accel)
                demand = self._corner_planner.accel_cap(
                    snap.route, ctx.speed_ms, with_corner_style(accel, style),
                    Settings.cc_accel_min_ms2, ctx.dt, ctx.now - snap.t_mono,
                )
            return self._corner_command.step(
                demand, cruise_bid, ctx.dt, 2.0 * Settings.cc_accel_min_ms2, coast_bid)
        except Exception:
            self._corner_planner.reset()
            self._corner_command.reset()
            logger.debug("corner speed unavailable", exc_info=True)
            return None

    def _light_cap(self, ctx: LongCtx, bid: float, coast_bid: float | None = None) -> float | None:
        # A fault here must never reach the following cap.
        try:
            return self._red_light.step(ctx, stop_line(), bid, coast_bid, ego_front_m(), self._inner._standstill.held)
        except Exception:
            self._red_light.reset()
            logger.debug("red light stop unavailable", exc_info=True)
            return None

    def _debug_tick(self, cap_ms2: float, free_road: float, speed_ms: float) -> None:
        # Queued to the debug CSV writer thread; a logging fault must never reach the cap.
        try:
            if self._debug_log is None:
                self._debug_log = AccDebugLog(Path(__file__).resolve().parents[2])
            self._debug_log.tick(time.monotonic(), self._inner, cap_ms2, free_road, max(0.0, speed_ms))
        except Exception:
            logger.debug("acc_debug tick failed", exc_info=True)

    @property
    def crawl_follow(self) -> bool:
        """Following a lead measured moving, outside the standstill hold. ACC_ARCHITECTURE §10.3."""
        return self.active and self._inner.crawl_follow and not self._red_light.binding

    def reset(self) -> None:
        self._inner.reset()
        self._red_light.reset()
        self._corner_planner.reset()
        self._corner_command.reset()
