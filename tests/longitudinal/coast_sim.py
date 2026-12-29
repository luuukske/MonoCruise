"""Closed loop for coasting: the real CruiseController and mapper on a truck fitted to the 2026-12 mapper log."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from core.longitudinal.base import LongOutput
from core.longitudinal.cc import CruiseController
from core.sending_thread.accel_to_pedals import AccelToPedals
from tests.longitudinal.harness import make_ctx

DT = 0.02
MASS_KG = 17_500.0
MAX_BRAKE_MS2 = 12.4
GAS_SLOPE_MS2 = 1.2
# With no pedal the truck rolls this much better than the mapper's road load says.
ROLL_EXTRA_MS2 = 0.45
# A light brake gives this share of the mapper's curve, this late (drive of 2026-12-29).
LIGHT_BRAKE_GAIN = 0.42
LIGHT_BRAKE_TAU_S = 0.8


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@dataclass
class Row:
    t: float
    kmh: float
    gas: float
    brake: float
    accel: float
    bid: float
    brake_bid: float


def roll_accel(speed_ms: float, grade: float) -> float:
    """Accel with both pedals off; *grade* is negative downhill."""
    theta = math.atan(grade)
    return ROLL_EXTRA_MS2 - 0.07 * 9.81 * math.cos(theta) - 9.81 * math.sin(theta) - 4.9e-5 * speed_ms ** 2


def drive(clock: Clock, seconds: float, grade, *, start_kmh=90.0, target_kmh=90.0, other_bid=None,
          target_at=None, roll_extra=0.0, brake_gain=LIGHT_BRAKE_GAIN,
          strength=1.0) -> list[Row]:
    """*grade*, *other_bid* and *target_at* are functions of time (s); *other_bid* is an ACC-like cap."""
    cc, mapper = CruiseController(), AccelToPedals()
    mapper._shared.strength.scale = strength
    cc.enable()
    cc.set_target_kmh(target_kmh)
    v = start_kmh / 3.6
    seen_v = track = v
    gas_lag = deque([0.1] * 10, maxlen=10)
    brake = 0.0
    rows = []
    for i in range(int(seconds / DT)):
        t = i * DT
        clock.t += DT
        g = grade(t)
        if target_at is not None and cc.target_speed_kmh != target_at(t):
            cc.set_target_kmh(target_at(t))
        # The game's physics rate is 20 Hz; the control loop is faster.
        if i % 3 == 0:
            seen_v = v
        raw = (seen_v - track) / 0.30
        track += (1.0 - math.exp(-DT / 0.30)) * (seen_v - track)
        out = cc.step(make_ctx(seen_v, dt=DT, now=clock.t, gear_dashboard=12, game_throttle=gas_lag[0]))
        bid = out.wanted_ms2
        brake_bid = bid if out.brake_ms2 is None else out.brake_ms2
        if other_bid is not None and other_bid(t) is not None:
            cap = LongOutput(other_bid(t), True).wanted_ms2
            bid, brake_bid = min(bid, cap), min(brake_bid, cap)
        pedals = mapper.step(
            bid, raw, seen_v, MASS_KG, True, max_accel_ms2=GAS_SLOPE_MS2 + ROLL_EXTRA_MS2,
            max_brake_ms2=MAX_BRAKE_MS2, accel_offset_ms2=ROLL_EXTRA_MS2, cruise_commanding=True,
            road_pitch=math.atan(g) / (2.0 * math.pi), gear_dashboard=12, game_throttle=gas_lag[0],
            brake_wanted_ms2=brake_bid,
        )
        decel = brake_gain * mapper.brake_decel_from_pedal(pedals.brake, MAX_BRAKE_MS2)
        brake += (1.0 - math.exp(-DT / LIGHT_BRAKE_TAU_S)) * (decel - brake)
        accel = roll_accel(v, g) + roll_extra + GAS_SLOPE_MS2 * gas_lag[0] - brake
        v = max(0.0, v + accel * DT)
        gas_lag.append(pedals.gas)
        rows.append(Row(t, v * 3.6, pedals.gas, pedals.brake, accel, bid, brake_bid))
    return rows
