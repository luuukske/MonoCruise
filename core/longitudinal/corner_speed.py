"""ACC's speed limit from the curvature of the mapped lane ahead. See core/longitudinal/README.md, Corner speed."""

from __future__ import annotations

import math
from bisect import bisect_right

from core.road_layout.ego_route import LaneRoute

from .accel_envelope import AccelProfile, shape_ceiling_ms2

_STATION_M = 2.5
# Curvature is the least-squares slope of the lane's heading over +-17.5 m of stations.
_ARM_STATIONS = 7
# Drivers cut bends: 0.7 m, well under half the 2 m a 4.5 m lane leaves beside a truck, over windows
# up to +-30 m. Sweepers flatter than _CUT_FROM_KAPPA run at open speed and skip the search.
_CUT_M = 0.7
_CUT_STATIONS = 12
_CUT_FROM_KAPPA = 1.0 / 600.0
_OPEN_MS = 45.0
_EXIT_ACCEL_MIN_MS2 = 0.5
_EXIT_ACCEL_MAX_MS2 = 1.5
_LEAD_S = 0.5
_NEAR_S = 1.0
_NEAR_MIN_M = 7.5
_PREVIEW_S = 2.0
_PREVIEW_MIN_M = 15.0
# A pull between bends starts only when the plan lets ego run this much faster for this long;
# otherwise ego holds its speed. Once started it runs until the plan brakes.
_PULL_MIN_S = 6.0
_PULL_MIN_M = 20.0
_PULL_GAIN_MS = 1.5
_PULL_FALL_MS = 0.3
_BEHIND_M = 150.0
_HOLD_S = 3.0
_POSE_JUMP_M = 30.0
_OFFSET_MAX_M = 3.0
_HEADING_MAX_RAD = 0.35
_COMMAND_TAU_S = 0.3
_COMMAND_JERK_MS3 = 1.2


def _heading_at(mids: list[float], heads: list[float], s: float, i: int) -> tuple[float, int]:
    """Heading at ``s``, linear between segment midpoints, searching on from index ``i``."""
    last = len(mids) - 2
    while i < last and mids[i + 1] < s:
        i += 1
    t = min(1.0, max(0.0, (s - mids[i]) / (mids[i + 1] - mids[i])))
    return heads[i] + t * (heads[i + 1] - heads[i]), i


def _station_curvature(pts, origin_m: float, from_s: float = 0.0) -> tuple[dict[int, float], int | None]:
    """Unsigned curvature at the world stations ``k * _STATION_M`` the polyline covers, its foot at ``origin_m``,
    and the first station whose whole window lies on the polyline.

    The foot segment moves with ego, so headings start at the next segment: every station is
    measured on the map's own vertices and reads the same on every rebuild of the route.
    """
    mids: list[float] = []
    heads: list[float] = []
    along = math.dist(pts[0], pts[1]) if len(pts) > 1 else 0.0
    for a, b in zip(pts[1:], pts[2:]):
        length = math.dist(a, b)
        if length > 1e-3:
            head = math.atan2(b[1] - a[1], b[0] - a[0])
            if heads:
                head = heads[-1] + (head - heads[-1] + math.pi) % (2.0 * math.pi) - math.pi
            mids.append(along + 0.5 * length)
            heads.append(head)
        along += length
    if len(mids) < 2:
        return {}, None
    k_lo = math.ceil((origin_m + mids[0]) / _STATION_M)
    k_hi = math.floor((origin_m + mids[-1]) / _STATION_M)
    arm, cut = _ARM_STATIONS, _CUT_STATIONS
    if k_hi - k_lo < 2 * cut:
        return {}, None
    stations = [k * _STATION_M - origin_m for k in range(k_lo, k_hi + 1)]
    sums = [0.0]
    moments = [0.0]
    thetas = []
    i = 0
    for j, s in enumerate(stations):
        head, i = _heading_at(mids, heads, s, i)
        thetas.append(head)
        sums.append(sums[-1] + head)
        moments.append(moments[-1] + j * head)
    xs, zs = _points_at(pts, stations)
    sum_x, sum_z = [0.0], [0.0]
    for x, z in zip(xs, zs):
        sum_x.append(sum_x[-1] + x)
        sum_z.append(sum_z[-1] + z)
    # Sum of i * heading over the window, over the station spacing times the sum of i squared.
    scale = 1.0 / (_STATION_M * arm * (arm + 1) * (2 * arm + 1) / 3.0)
    reach2 = _CUT_M * _CUT_M
    fitted = []
    for j in range(cut, len(stations) - cut):
        lo, hi = j - arm, j + arm + 1
        kappa = abs((moments[hi] - moments[lo]) - j * (sums[hi] - sums[lo])) * scale
        if kappa > _CUT_FROM_KAPPA:
            # The driver's line is the lane averaged over the widest window whose average stays
            # within the cut of the lane at this station; its curvature is the heading turned over it.
            for m in range(arm, cut + 1):
                n = 2 * m + 1
                dx = (sum_x[j + m + 1] - sum_x[j - m]) / n - xs[j]
                dz = (sum_z[j + m + 1] - sum_z[j - m]) / n - zs[j]
                if dx * dx + dz * dz > reach2:
                    break
                kappa = min(kappa, abs(thetas[j + m] - thetas[j - m]) / (2 * m * _STATION_M))
        fitted.append(kappa)
    # The fit spreads a bend's entry over the window; the widest reading ahead brings it back to
    # the bend's first metre. Forward only, so the exit is read where the bend eases.
    out: dict[int, float] = {}
    for j, _ in enumerate(fitted):
        k = k_lo + cut + j
        if k * _STATION_M - origin_m >= from_s:
            out[k] = max(fitted[j:j + arm + 1])
    return out, k_lo + cut


def _points_at(pts, stations: list[float]) -> tuple[list[float], list[float]]:
    """Polyline points at the ascending distances ``stations`` from its first point."""
    xs: list[float] = []
    zs: list[float] = []
    i, start = 0, 0.0
    length = math.dist(pts[0], pts[1])
    last = len(pts) - 2
    for s in stations:
        while i < last and start + length < s:
            start += length
            i += 1
            length = math.dist(pts[i], pts[i + 1])
        t = min(1.0, max(0.0, (s - start) / length)) if length > 1e-9 else 0.0
        (x0, z0), (x1, z1) = pts[i], pts[i + 1]
        xs.append(x0 + t * (x1 - x0))
        zs.append(z0 + t * (z1 - z0))
    return xs, zs


def _shared_until(route_pts, pts) -> float:
    """Distance along ``pts`` before it leaves ``route_pts``: a branch starts with the route's own vertices."""
    if not pts or not route_pts or pts[0] != route_pts[0]:
        return 0.0
    along = 0.0
    for i in range(1, min(len(route_pts), len(pts))):
        if pts[i] != route_pts[i]:
            break
        along += math.dist(pts[i - 1], pts[i])
    return along


def _finite(pts) -> bool:
    return len(pts) >= 4 and all(math.isfinite(x) and math.isfinite(z) for x, z in pts)


class CornerPlanner:
    """Speed profile of the lane ahead on a world-fixed grid, and the accel that follows it.

    Every branch the map cannot rule out counts, and the most permissive one sets the limit, so
    ACC never brakes for a turn the driver may not take. Stations ego has measured stay for
    the stretch the next routes cannot see, and while a fresh map has no usable route.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._odo = 0.0
        self._kappa: dict[int, float] = {}
        self._keys: list[int] = []
        self._route: LaneRoute | None = None
        self._route_ok = False
        self._idle_s = 0.0
        self._foot: tuple[float, float] | None = None
        self._foot_origin = 0.0
        self._pulling = False

    def accel_cap(self, route: LaneRoute | None, speed_ms: float, profile: AccelProfile,
                  cruise_min_ms2: float, dt: float, age_s: float = 0.0) -> float | None:
        """Accel that keeps ego on the corner speed profile, ``inf`` on an open road, None without data.

        ``route`` None means a fresh map without a route for ego; with no map at all call ``reset``.
        """
        # dt 0 is a tick inside the clock's resolution (15.6 ms on Windows release builds): hold.
        if (not 0.0 <= dt <= 0.5 or not math.isfinite(speed_ms) or speed_ms < 0.0
                or not cruise_min_ms2 < 0.0 or not math.isfinite(age_s)):
            self.reset()
            return None
        self._odo += speed_ms * dt
        if route is not self._route:
            self._route = route
            self._route_ok = self._take(route, self._odo - speed_ms * max(0.0, age_s))
        if self._route_ok:
            self._idle_s = 0.0
        else:
            self._idle_s += dt
            if self._idle_s > _HOLD_S:
                self._kappa.clear()
                self._keys = []
        if not self._keys:
            return None
        return self._follow(speed_ms, profile, cruise_min_ms2)

    def _take(self, route: LaneRoute | None, origin: float) -> bool:
        if route is None or not _finite(route.pts):
            return False
        if not (abs(route.offset_m) <= _OFFSET_MAX_M and abs(route.heading_err_rad) <= _HEADING_MAX_RAD):
            return False
        foot = route.pts[0]
        if self._foot is not None and math.dist(foot, self._foot) > abs(origin - self._foot_origin) + _POSE_JUMP_M:
            self._kappa.clear()
        self._foot, self._foot_origin = foot, origin
        fresh, complete = _station_curvature(route.pts, origin)
        # Branches reach up to 50 m past ego's route; there only they would vote, and the tightest won.
        horizon = max(fresh) if fresh else math.inf
        for pts in route.alternatives:
            if not _finite(pts):
                continue
            shared = _shared_until(route.pts, pts) - (_CUT_STATIONS + _ARM_STATIONS + 1) * _STATION_M
            for k, kappa in _station_curvature(pts, origin, shared)[0].items():
                if k > horizon:
                    continue
                old = fresh.get(k)
                fresh[k] = kappa if old is None else min(old, kappa)
        if not fresh:
            return False
        if complete is None:
            complete = min(fresh) + _ARM_STATIONS
        # Near ego the window is cut short; what ego measured there earlier stands.
        behind = math.floor((self._odo - _BEHIND_M) / _STATION_M)
        kept = {k: v for k, v in self._kappa.items() if behind <= k < complete}
        for k, kappa in fresh.items():
            if k >= complete or k not in kept:
                kept[k] = kappa
        self._kappa = kept
        self._keys = sorted(kept)
        return True

    def _follow(self, speed_ms: float, profile: AccelProfile, cruise_min_ms2: float) -> float:
        lateral = profile.corner_lat_ms2
        open_kappa = lateral / _OPEN_MS ** 2
        keys = self._keys
        kappas = [self._kappa[k] for k in keys]
        if max(kappas) <= open_kappa:
            return math.inf
        xs = [k * _STATION_M for k in keys]
        first = bisect_right(xs, self._odo)
        if first == len(xs):
            return math.inf
        brake = -cruise_min_ms2 * profile.corner_brake_share
        accel = min(_EXIT_ACCEL_MAX_MS2, max(_EXIT_ACCEL_MIN_MS2, shape_ceiling_ms2(speed_ms, profile)))
        # Squared speeds: each limit, then the plan that brakes into it and climbs out of it.
        limits = [_OPEN_MS ** 2 if kappa <= open_kappa else lateral / kappa for kappa in kappas]
        plan = list(limits)
        for i in range(len(plan) - 2, -1, -1):
            plan[i] = min(plan[i], plan[i + 1] + 2.0 * brake * (xs[i + 1] - xs[i]))
        for i in range(1, len(plan)):
            plan[i] = min(plan[i], plan[i - 1] + 2.0 * accel * (xs[i] - xs[i - 1]))

        def at(values: list[float], x: float) -> float:
            i = bisect_right(xs, x)
            if i == 0:
                return min(_OPEN_MS ** 2, values[0] + 2.0 * brake * (xs[0] - x))
            if i == len(xs):
                return min(_OPEN_MS ** 2, values[-1] + 2.0 * accel * (x - xs[-1]))
            t = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
            return values[i - 1] + t * (values[i] - values[i - 1])

        # Distances run from a short lead for brake response. Points within a second of it share
        # one distance, so a small excess near ego cannot stab the brake.
        start = self._odo + speed_ms * _LEAD_S
        near_m = max(_NEAR_MIN_M, speed_ms * _NEAR_S)
        end = start + max(_PREVIEW_MIN_M, speed_ms * _PREVIEW_S)
        v2 = speed_ms * speed_ms
        # Follow the plan: speed up between bends, brake into each at the profile's own decel.
        track = min((at(plan, start) - v2) / (2.0 * near_m), (at(plan, end) - v2) / (2.0 * (end - start)))
        for i in range(bisect_right(xs, start), bisect_right(xs, end)):
            track = min(track, (plan[i] - v2) / (2.0 * max(xs[i] - start, near_m)))
        if track <= 0.0:
            self._pulling = False
        else:
            # Between close bends a short pull and a brake would swing the throttle: hold instead.
            if not self._pulling:
                room = self._pull_room(xs, plan, start, v2, (speed_ms + _PULL_GAIN_MS) ** 2)
                self._pulling = room >= max(_PULL_MIN_M, speed_ms * _PULL_MIN_S)
            if not self._pulling:
                track = 0.0
        # A bend seen too late for that plan gets the constant decel that still meets every limit,
        # no more, so a late bend is one firm brake instead of a hard stab that eases off.
        need = (at(limits, self._odo) - v2) / (2.0 * near_m)
        for i in range(first, len(xs)):
            need = min(need, (limits[i] - v2) / (2.0 * max(xs[i] - start, near_m)))
        return max(2.0 * cruise_min_ms2, max(track, need))


    @staticmethod
    def _pull_room(xs: list[float], plan: list[float], start: float, v2: float, faster2: float) -> float:
        """Length of the first stretch ahead where the plan allows ``faster2``. None when the plan
        falls below ego's speed, or peaks short of it and falls back (a wave between close bends)."""
        begin = None
        peak = v2
        fall = 2.0 * math.sqrt(v2) * _PULL_FALL_MS
        for i in range(bisect_right(xs, start), len(xs)):
            if plan[i] < v2 or (begin is None and plan[i] < peak - fall):
                return 0.0 if begin is None else xs[i] - begin
            peak = max(peak, plan[i])
            if plan[i] >= faster2:
                if begin is None:
                    begin = xs[i]
            elif begin is not None:
                return xs[i] - begin
        # A stretch still running at the horizon goes on: past it the plan only climbs.
        return 0.0 if begin is None else math.inf


class CornerCommand:
    """Smooth the corner demand into a cap. Entry and release both move at the jerk limit.

    It lets go of the brake the same way when the map goes away, never in one tick.
    """

    def __init__(self) -> None:
        self._command: float | None = None

    def reset(self) -> None:
        self._command = None

    def hold_at(self, command: float) -> None:
        """Start the next step from *command*."""
        self._command = command

    def step(
        self, demand: float | None, cruise_bid: float, dt: float, brake_floor: float,
        coast_bid: float | None = None,
    ) -> float | None:
        """*coast_bid*: the higher bid the brake follows while CC coasts, which the bend must cap too."""
        gas_bid = cruise_bid
        if coast_bid is not None and coast_bid > cruise_bid:
            cruise_bid = coast_bid
        if not 0.0 <= dt <= 0.5 or not math.isfinite(cruise_bid):
            self.reset()
            return None
        step = _COMMAND_JERK_MS3 * dt
        releasing = demand is None or not demand < cruise_bid
        if self._command is None:
            if releasing:
                return None
            previous = cruise_bid
        else:
            previous = self._command
        if gas_bid < cruise_bid and not releasing:
            # Braking for a bend starts where it would without coasting, never up in the band.
            previous = min(previous, max(gas_bid, demand))
        if releasing:
            if previous >= cruise_bid - step and (dt > 0.0 or previous >= cruise_bid):
                self.reset()
                return None
            command = previous + step
        else:
            delta = (demand - previous) * -math.expm1(-dt / _COMMAND_TAU_S)
            command = previous + max(-step, min(step, delta))
        command = max(brake_floor, min(command, cruise_bid))
        self._command = command
        return command
