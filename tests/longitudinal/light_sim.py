"""Closed loop for red lights: the real CC, light stop and mapper on the coasting truck, in front of one light."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from core.longitudinal.cc import CruiseController
from core.longitudinal.red_light import RedLight
from core.sending_thread.accel_to_pedals import AccelToPedals
from core.traffic_light.match import StopLine
from tests.longitudinal.coast_sim import (
    DT, GAS_SLOPE_MS2, LIGHT_BRAKE_GAIN, LIGHT_BRAKE_TAU_S, MASS_KG, MAX_BRAKE_MS2, ROLL_EXTRA_MS2, Clock, roll_accel,
)
from tests.longitudinal.harness import make_ctx

FRONT_M = 3.3
GREEN_S, RED_S = 17.0, 25.0


@dataclass
class Row:
    t: float
    kmh: float
    # Bumper to the lane start; negative once past it.
    gap: float
    accel: float
    bid: float
    cap: float | None
    red: bool
    held: bool


def phase(t: float, red: bool, left: float) -> tuple[bool, float]:
    """Colour and seconds left at *t*, for a light that starts *red* with *left* seconds to go."""
    while t >= left:
        t -= left
        red = not red
        left = RED_S if red else GREEN_S
    return red, left - t


def drive(clock: Clock, seconds: float, light, *, start_kmh=60.0, target_kmh=60.0, gap_m=250.0, grade=0.0,
          visible=lambda t, gap: gap > -FRONT_M, gas=lambda t: 0.0, resume=lambda t: False,
          brake_gain=LIGHT_BRAKE_GAIN, hold=True) -> list[Row]:
    """*light*: ``(red, seconds left)`` at the start. *hold* stands in for the hold FSM's capture at walking pace."""
    cc, mapper, stop = CruiseController(), AccelToPedals(), RedLight()
    cc.enable()
    cc.set_target_kmh(target_kmh)
    v = seen_v = track = start_kmh / 3.6
    gas_lag = deque([0.1] * 10, maxlen=10)
    brake, line, rows = 0.0, None, []
    for i in range(int(seconds / DT)):
        t = i * DT
        clock.t += DT
        red, left = phase(t, *light)
        if i % 3 == 0:
            seen_v = v
        if i % 5 == 0:
            line = StopLine(("light",), gap_m + FRONT_M, red, left, clock.t) if visible(t, gap_m) else None
        raw = (seen_v - track) / 0.30
        track += (1.0 - math.exp(-DT / 0.30)) * (seen_v - track)
        ctx = make_ctx(seen_v, dt=DT, now=clock.t, gear_dashboard=6, game_throttle=gas_lag[0],
                       user_gas=gas(t), resume=resume(t))
        out = cc.step(ctx)
        bid, brake_bid = out.wanted_ms2, out.wanted_ms2 if out.brake_ms2 is None else out.brake_ms2
        cap = stop.step(ctx, line, bid, brake_bid, FRONT_M)
        if cap is not None:
            bid, brake_bid = min(bid, cap), min(brake_bid, cap)
        pedals = mapper.step(
            bid, raw, seen_v, MASS_KG, True, max_accel_ms2=GAS_SLOPE_MS2 + ROLL_EXTRA_MS2,
            max_brake_ms2=MAX_BRAKE_MS2, accel_offset_ms2=ROLL_EXTRA_MS2, cruise_commanding=True,
            road_pitch=math.atan(grade) / (2.0 * math.pi), gear_dashboard=6, game_throttle=gas_lag[0],
            brake_wanted_ms2=brake_bid,
        )
        decel = brake_gain * mapper.brake_decel_from_pedal(pedals.brake, MAX_BRAKE_MS2)
        if hold and v < 0.55 and bid <= 0.0:
            decel = max(decel, 1.0)
        brake += (1.0 - math.exp(-DT / LIGHT_BRAKE_TAU_S)) * (decel - brake)
        accel = roll_accel(v, grade) + GAS_SLOPE_MS2 * max(gas_lag[0], gas(t)) - brake
        new_v = max(0.0, v + accel * DT)
        gap_m -= 0.5 * (v + new_v) * DT
        v = new_v
        gas_lag.append(pedals.gas)
        rows.append(Row(t, v * 3.6, gap_m, accel, bid, cap, red, stop.held))
    return rows
