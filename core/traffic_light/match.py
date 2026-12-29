"""Which traffic light is ego's, and what the panel says about it. See README.md."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from core.traffic_light.buffer import AMBER_TO_GREEN, AMBER_TO_RED, GREEN, LIGHT, RED, SLOTS, Light

# A junction lane's light stands this close to the lane's start and faces its traffic this well.
_LIGHT_REACH_M = 15.0
_LIGHT_HEIGHT_M = 10.0
# No light with the lane's number and direction this close: the game placed none (README, Lanes without a light).
_ABSENT_M = 60.0
_ALIGNED = math.cos(math.radians(25.0))
# Ego's route runs through a lane start when it passes this close.
_ON_ROUTE_M = 0.8
# Lane starts on the route within this of the first share its stop line.
_SAME_LINE_M = 3.0
_LOOK_M = 260.0
# Another way ego could be going that meets a different light before this far past ours: not sure.
_RIVAL_PAST_M = 30.0

# Yellow counts into the phase it belongs to (README, Yellow). Its length, the same at every light measured.
YELLOW_S = 2.0
_SHOWN = {
    GREEN: ("green", YELLOW_S), AMBER_TO_RED: ("green", 0.0),
    RED: ("red", YELLOW_S), AMBER_TO_GREEN: ("red", 0.0),
}

# A match has to hold this long before it shows, and may be missing this long before it goes.
CONFIRM_S = 0.3
KEEP_S = 0.4


@dataclass(frozen=True)
class LaneStart:
    """Where a junction lane begins, its direction and the number of the light it obeys."""

    x: float
    y: float
    z: float
    dx: float
    dz: float
    number: int


def lane_starts(window) -> list[LaneStart]:
    """Every junction lane in a map window that obeys a light."""
    out = []
    for lane in getattr(window, "lanes", ()):
        if lane.semaphore_id < 0:
            continue
        (x0, z0), (x1, z1) = lane.pts[0], lane.pts[1]
        length = math.hypot(x1 - x0, z1 - z0)
        if length > 1e-6:
            out.append(LaneStart(x0, lane.ys[0], z0, (x1 - x0) / length, (z1 - z0) / length, lane.semaphore_id))
    return out


def _facing(start: LaneStart, lights: Sequence[Light], reach_m: float) -> list[Light]:
    """Lights with the lane's number that face its traffic."""
    return [
        a for a in lights
        if a.kind == LIGHT and a.number == start.number
        and math.hypot(a.x - start.x, a.z - start.z) < reach_m
        and abs(a.y - start.y) < _LIGHT_HEIGHT_M
        and a.forward[0] * start.dx + a.forward[1] * start.dz > _ALIGNED
    ]


def light_of(start: LaneStart, lights: Sequence[Light]) -> Light | None:
    """The one light with the lane's number at its start, facing its traffic; None when not exactly one."""
    hits = _facing(start, lights, _LIGHT_REACH_M)
    return hits[0] if len(hits) == 1 else None


def light_ahead(pts, starts: Sequence[LaneStart], lights: Sequence[Light]) -> tuple[float, Light] | None:
    """First light on a route as ``(metres, light)``; None without one or when its lanes disagree."""
    met = sorted(((s_m, start) for start in starts if (s_m := _met_at(pts, start)) is not None), key=lambda m: m[0])
    # A full buffer may have dropped a light, so nothing counts as absent.
    if len(lights) < SLOTS:
        met = [(s_m, start) for s_m, start in met if _facing(start, lights, _ABSENT_M)]
    if not met:
        return None
    first = met[0][0]
    found = {light_of(start, lights) for s_m, start in met if s_m <= first + _SAME_LINE_M}
    light = found.pop()
    return None if found or light is None else (first, light)


def _met_at(pts, start: LaneStart) -> float | None:
    """Arc length where a route runs through a lane start along its direction."""
    travelled = 0.0
    for (ax, az), (bx, bz) in zip(pts, pts[1:]):
        vx, vz = bx - ax, bz - az
        length = math.hypot(vx, vz)
        if length < 1e-6:
            continue
        rx, rz = start.x - ax, start.z - az
        along = (rx * vx + rz * vz) / length
        if (
            -0.01 <= along <= length
            and abs(rx * vz - rz * vx) < _ON_ROUTE_M * length
            and start.dx * vx + start.dz * vz > _ALIGNED * length
        ):
            return travelled + max(0.0, along)
        travelled += length
    return None


def pick(route, starts: Sequence[LaneStart], lights: Sequence[Light]) -> Light | None:
    """Ego's next light, or None when there is none or the map leaves room for another."""
    if route is None or len(route.pts) < 2 or not lights:
        return None
    x, z = route.pts[0]
    near = [s for s in starts if abs(s.x - x) < _LOOK_M and abs(s.z - z) < _LOOK_M]
    if not near:
        return None
    hit = light_ahead(route.pts, near, lights)
    if hit is None:
        return None
    metres, light = hit
    for other in route.alternatives:
        rival = light_ahead(other, near, lights)
        if rival is not None and rival[1].key != light.key and rival[0] < metres + _RIVAL_PAST_M:
            return None
    return light


def shown(light: Light | None) -> tuple[str, float] | None:
    """Colour and seconds for the panel; None for a light that is off or flashing."""
    if light is None or light.state not in _SHOWN:
        return None
    color, extra = _SHOWN[light.state]
    return color, max(0.0, light.remaining) + extra


class LightHold:
    """Keeps one matched light steady: confirms a new one, rides through a short gap."""

    def __init__(self) -> None:
        self._key: tuple | None = None
        self._since = 0.0
        self._seen = 0.0
        self._confirmed = False

    def step(self, match: Light | None, lights: Sequence[Light], now: float) -> Light | None:
        if match is not None and match.key == self._key:
            self._seen = now
            self._confirmed = self._confirmed or now - self._since >= CONFIRM_S
            return match if self._confirmed else None
        if match is None and self._confirmed and now - self._seen <= KEEP_S:
            return next((a for a in lights if a.key == self._key), None)
        self._key = match.key if match is not None else None
        self._since = self._seen = now
        self._confirmed = False
        return None
