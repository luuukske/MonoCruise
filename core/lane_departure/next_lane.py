"""What ego would drift into past each line: an empty lane going ego's way, one with traffic, or anything else.

Pure logic on side_traffic's lane frame. Only a sure answer softens the warning. See README.md, "The next lane".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import edges as edge_kinds

LEFT = -1
RIGHT = 1
SIDES = (LEFT, RIGHT)
# Anything the warning must treat strictly: the road's edge, oncoming, unknown, no map, or a vehicle beside the rig.
STRICT = ""
LANE = "lane"
CLEAR = "clear"


@dataclass(frozen=True)
class NextLaneTuning:
    near_m: float = 2.25
    far_m: float = 6.75
    # Farther off than this a body cannot reach the lane, whatever way it is turned.
    half_body_m: float = 9.0
    beside_m: float = 2.0
    room_m: float = 10.0
    arrive_s: float = 5.0
    look_s: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0)
    map_every_s: float = 0.25
    clear_hold_s: float = 1.0


class NextLane:
    """``update`` returns ``{side: STRICT | LANE | CLEAR}``. Clear has to hold a second; losing it counts at once."""

    def __init__(self, tuning: NextLaneTuning | None = None) -> None:
        self.tune = tuning or NextLaneTuning()
        self.reset()

    def reset(self) -> None:
        self._clear_since: dict[int, float | None] = {s: None for s in SIDES}
        self._same_way: dict[int, bool] = {s: False for s in SIDES}
        self._map_t = -math.inf
        self._map_key: tuple | None = None

    def update(self, t: float, frame, rig, window, lane_index: int, s_ego: float, speed_ms: float, bodies) -> dict:
        """``bodies``: ``(corners, speed, SideTraffic._place)`` of every vehicle body around, parked ones included."""
        key = (id(window), lane_index)
        if key != self._map_key or not 0.0 <= t - self._map_t < self.tune.map_every_s:
            self._map_key, self._map_t = key, t
            self._same_way = {side: self._runs_our_way(window, frame, s_ego, speed_ms, side) for side in SIDES}
        out = {side: CLEAR if self._same_way[side] else STRICT for side in SIDES}
        if any(out.values()):
            for corners, speed, place in bodies:
                self._occupy(out, rig, corners, speed, place, speed_ms)
        for side in SIDES:
            if out[side] != CLEAR:
                self._clear_since[side] = None
                continue
            since = self._clear_since[side]
            if since is None or t < since:
                since = self._clear_since[side] = t
            if t - since < self.tune.clear_hold_s:
                out[side] = LANE
        return out

    def _runs_our_way(self, window, frame, s_ego: float, speed_ms: float, side: int) -> bool:
        """A lane going ego's way lies there now and all along the next seconds."""
        return all(
            edge_kinds.beyond(window, frame.pts, s_ego + look * abs(speed_ms), float(side)) == edge_kinds.LANE
            for look in self.tune.look_s
        )

    def _occupy(self, out: dict, rig, corners, speed: float, place, ego_speed: float) -> None:
        """Lower a side's answer for one body that is in, or reaches into, the lane beside ego's."""
        tn = self.tune
        cx, cz, s_c, d_c, tx, tz = place
        side = RIGHT if d_c > 0.0 else LEFT
        if not out[side] or abs(d_c) > tn.far_m + tn.half_body_m:
            return
        ds = [d_c + (x - cx) * -tz + (z - cz) * tx for x, z in corners]
        inner, outer = (min(ds), max(ds)) if side == RIGHT else (-max(ds), -min(ds))
        if outer <= tn.near_m or inner >= tn.far_m:
            return
        ss = [s_c + (x - cx) * tx + (z - cz) * tz for x, z in corners]
        rear, front = rig[0], rig[1]
        behind, ahead = rear - max(ss), min(ss) - front
        gap = max(behind, ahead)
        if gap <= tn.beside_m:
            out[side] = STRICT
            return
        fx = corners[0][0] + corners[1][0] - corners[2][0] - corners[3][0]
        fz = corners[0][1] + corners[1][1] - corners[2][1] - corners[3][1]
        along = speed * (fx * tx + fz * tz) / (math.hypot(fx, fz) or 1.0)
        closing = along - abs(ego_speed) if behind > ahead else abs(ego_speed) - along
        if gap <= tn.room_m or gap <= closing * tn.arrive_s:
            out[side] = LANE
