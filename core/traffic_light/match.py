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


@dataclass(frozen=True)
class StopLine:
    """Where ego's light stops it, for ACC. Yellow counts into the phase before it, as on the panel."""

    key: tuple
    # From ego's position to the lane start along the route, at ``t_mono``.
    metres: float
    red: bool
    left_s: float
    t_mono: float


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
        if a.number == start.number and a.kind == LIGHT
        and math.hypot(a.x - start.x, a.z - start.z) < reach_m
        and abs(a.y - start.y) < _LIGHT_HEIGHT_M
        and a.forward[0] * start.dx + a.forward[1] * start.dz > _ALIGNED
    ]


def light_of(start: LaneStart, lights: Sequence[Light]) -> Light | None:
    """The one light with the lane's number at its start, facing its traffic; None when not exactly one."""
    hits = _facing(start, lights, _LIGHT_REACH_M)
    return hits[0] if len(hits) == 1 else None


def _lit_starts(starts: Sequence[LaneStart], lights: Sequence[Light]) -> list[tuple[LaneStart, Light | None]]:
    """Each lane start with its light, None when unclear; starts whose light the game never placed are dropped."""
    # A full buffer may have dropped a light, so nothing counts as absent.
    full = len(lights) >= SLOTS
    return [
        (start, light_of(start, hits)) for start in starts
        if (hits := _facing(start, lights, _ABSENT_M)) or full
    ]


def light_ahead(pts, starts: Sequence[LaneStart], lights: Sequence[Light]) -> tuple[float, Light] | None:
    """First light on a route as ``(metres, light)``; None without one or when its lanes disagree."""
    return _first_on(pts, _lit_starts(starts, lights))


def _first_on(
    pts, lit: Sequence[tuple[LaneStart, Light | None]], within_m: float = math.inf,
) -> tuple[float, Light] | None:
    """The light of the first stop line where a route runs through a lane start, along its direction."""
    met: list[tuple[float, Light | None]] = []
    travelled, first = 0.0, math.inf
    for (ax, az), (bx, bz) in zip(pts, pts[1:]):
        if travelled > min(within_m, first + _SAME_LINE_M):
            break
        vx, vz = bx - ax, bz - az
        length = math.hypot(vx, vz)
        if length < 1e-6:
            continue
        for start, light in lit:
            rx, rz = start.x - ax, start.z - az
            along = (rx * vx + rz * vz) / length
            if (
                -0.01 <= along <= length
                and abs(rx * vz - rz * vx) < _ON_ROUTE_M * length
                and start.dx * vx + start.dz * vz > _ALIGNED * length
            ):
                at = travelled + max(0.0, along)
                first = min(first, at)
                met.append((at, light))
        travelled += length
    found = {light for at, light in met if at <= first + _SAME_LINE_M}
    if len(found) != 1 or None in found:
        return None
    return first, found.pop()


def pick(route, starts: Sequence[LaneStart], lights: Sequence[Light]) -> tuple[float, Light] | None:
    """Ego's next light as ``(metres, light)``, or None when there is none or the map leaves room for another."""
    if route is None or len(route.pts) < 2 or not lights:
        return None
    x, z = route.pts[0]
    lit = _lit_starts([s for s in starts if abs(s.x - x) < _LOOK_M and abs(s.z - z) < _LOOK_M], lights)
    if not any(light is not None for _, light in lit):
        return None
    hit = _first_on(route.pts, lit)
    if hit is None:
        return None
    metres, light = hit
    limit = metres + _RIVAL_PAST_M
    for other in route.alternatives:
        rival = _first_on(other, lit, limit)
        if rival is not None and rival[1].key != light.key and rival[0] < limit:
            return None
    return hit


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
