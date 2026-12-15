import math
import random
from bisect import bisect_right
from dataclasses import replace

import pytest

from core.longitudinal.accel_envelope import EFFICIENCY, NORMAL, SPORT, shape_ceiling_ms2
from core.longitudinal.corner_speed import _CUT_M, _HOLD_S, CornerCommand, CornerPlanner, _station_curvature
from core.road_layout.ego_route import LaneRoute
from tests.longitudinal.harness import bend


def corner_demand(route, speed_ms, profile=NORMAL, floor=-1.0):
    return CornerPlanner().accel_cap(route, speed_ms, profile, floor, 0.05)


def bend_speed(radius, profile=NORMAL):
    return math.sqrt(profile.corner_lat_ms2 * abs(radius))


def turn_off(prefix, radius, length=250):
    """``prefix`` points, then a circular turn of ``radius`` (signed, left positive) from its last point."""
    (x0, z0), (x1, z1) = prefix[-2], prefix[-1]
    head = math.atan2(z1 - z0, x1 - x0)
    pts = list(prefix)
    for s in range(1, length - len(prefix) + 2):
        arc = s / radius
        dx, dz = radius * math.sin(arc), radius * (1.0 - math.cos(arc))
        pts.append((x1 + dx * math.cos(head) - dz * math.sin(head), z1 + dx * math.sin(head) + dz * math.cos(head)))
    return tuple(pts)


def junction(route_pts, *alternatives, branch_s=0.0):
    return LaneRoute(route_pts, 0.0, 0.0, 0, "prefab", 1, (), 250.0, branch_s, tuple(alternatives))


@pytest.mark.parametrize("profile", [EFFICIENCY, NORMAL, SPORT])
@pytest.mark.parametrize("radius", [-100, 100])
def test_holds_profile_speed_on_either_turn(profile, radius):
    assert corner_demand(bend(0, radius), bend_speed(radius, profile), profile) == pytest.approx(0, abs=0.02)


def test_plans_one_constant_decel_to_the_bend_and_brakes_harder_only_when_seen_late():
    def demand(distance, floor=-1.0):
        return corner_demand(bend(distance, 65), 25.0, NORMAL, floor)

    assert -2 < demand(165) < demand(200) < 0
    assert demand(60) == -2.0
    assert demand(40, -0.65) == -1.30
    assert corner_demand(bend(0, 300), 12.0) > 0.5


def _short_bend(radius, degrees, before=100.0, after=150.0):
    """Straight, a circular bend turning ``degrees``, straight again, every metre."""
    turn = math.radians(degrees)
    arc = radius * turn
    pts = []
    for s in range(int(before + arc + after) + 1):
        if s <= before:
            pts.append((float(s), 0.0))
        elif s <= before + arc:
            a = (s - before) / radius
            pts.append((before + radius * math.sin(a), radius * (1.0 - math.cos(a))))
        else:
            t = s - before - arc
            pts.append((before + radius * math.sin(turn) + t * math.cos(turn),
                        radius * (1.0 - math.cos(turn)) + t * math.sin(turn)))
    return pts


def _driven_radius(pts):
    return 1.0 / max(_station_curvature(pts, 0.0)[0].values())


@pytest.mark.parametrize(("radius", "degrees", "gain"), [(60, 20, 1.3), (100, 20, 1.0), (60, 10, 3.3), (100, 10, 2.5)])
def test_a_short_bend_is_cut_like_a_driver_but_never_past_the_racing_line(radius, degrees, gain):
    # The racing line from the outer edge to the inner edge at the apex is the widest a cut can be.
    racing = radius + 0.5 * _CUT_M / math.tan(math.radians(degrees) / 4.0) ** 2
    assert gain * radius < _driven_radius(_short_bend(radius, degrees)) < racing


@pytest.mark.parametrize("radius", [30, 60, 150])
def test_a_long_bend_is_driven_at_its_own_radius(radius):
    assert _driven_radius(_short_bend(radius, 120)) == pytest.approx(radius, rel=0.05)


def test_a_ten_degree_kink_does_not_slow_a_truck():
    kink = [(float(s), 0.0) for s in range(101)] + [
        (100.0 + s * math.cos(0.17), s * math.sin(0.17)) for s in range(1, 151)]
    assert _driven_radius(kink) > (100 / 3.6) ** 2 / NORMAL.corner_lat_ms2


def test_no_route_is_no_data_and_an_open_road_is_inf():
    assert corner_demand(None, 25) is None
    for unusable in (replace(bend(90, 50), offset_m=4), replace(bend(90, 50), heading_err_rad=0.4),
                     bend(0, 50, length=15)):
        assert corner_demand(unusable, 25) is None
    straight = tuple((float(s), 0.0) for s in range(251))
    assert corner_demand(replace(bend(0, 50), pts=straight), 25) == math.inf


def test_half_metre_map_kink_on_a_straight_does_not_brake():
    route = bend(250, 65)
    for vertex in (0, 1, 2, 20, 47, 49):
        pts = tuple((5.0 * i, 0.5 if i == vertex else 0.0) for i in range(51))
        assert corner_demand(replace(route, pts=pts), 25, EFFICIENCY) > 0


def test_a_junction_branch_does_not_switch_the_planner_off():
    # Siblings and branches put branch_s at the junction entry; the bend before it still counts.
    route = bend(40, 60)
    sibling = turn_off(route.pts[:41], -15)
    held = replace(route, kind="prefab", branch_s=1.0, alternatives=(sibling,))
    assert corner_demand(held, 25) == pytest.approx(corner_demand(route, 25), abs=1e-9)
    assert corner_demand(held, 25) < -0.5


def test_a_turn_the_driver_may_not_take_never_brakes():
    straight = tuple((float(s), 0.0) for s in range(251))
    right = turn_off(straight[:61], -20)
    left = turn_off(straight[:61], 25)
    for route, others in ((straight, (right, left)), (right, (straight,)), (left, (right, straight))):
        assert corner_demand(junction(route, *others, branch_s=61), 25) == math.inf
    assert corner_demand(junction(right, left, branch_s=61), 25) < -0.5


def test_a_branch_reaching_past_the_route_never_brakes_beyond_its_end():
    # The route stops at 200 m, a branch from a tip runs to 250 m: past the route only it was measured.
    straight = tuple((float(s), 0.0) for s in range(201))
    branch = turn_off(straight[:151], 40)
    assert corner_demand(junction(branch), 25) < -0.5
    assert corner_demand(junction(straight, branch, branch_s=150), 25) == math.inf


def _moving_bend():
    """Rebuild the route foot on fixed, unevenly spaced chords as the truck advances."""
    stations, vertices = [], []
    s = 0.0
    for i in range(90):
        radius = 100.0
        vertices.append((radius * math.cos(s / 100.0), radius * math.sin(s / 100.0)))
        stations.append(s)
        s += (7, 13, 9, 16)[i % 4]
    route = bend(0, 100)
    speed = bend_speed(100)
    for tick in range(500):
        s = 50 + tick * 0.05 * speed
        right = bisect_right(stations, s)
        fraction = (s - stations[right - 1]) / (stations[right] - stations[right - 1])
        foot = tuple(a + fraction * (b - a) for a, b in zip(vertices[right - 1], vertices[right]))
        end = bisect_right(stations, s + 200)
        yield replace(route, pts=(foot, *vertices[right:end]), reach_m=200), speed


def test_demand_holds_while_the_route_is_rebuilt_on_chords():
    planner = CornerPlanner()
    demands = [planner.accel_cap(route, speed, NORMAL, -1, 0.05) for route, speed in _moving_bend()]
    assert max(abs(d) for d in demands) < 0.02


def test_tightening_ahead_still_brakes_inside_a_bend():
    planner = CornerPlanner()
    speed = bend_speed(100)
    route = bend(0, 100)
    assert abs(planner.accel_cap(route, speed, NORMAL, -1, 0.05)) < 0.02
    tight = turn_off(route.pts[:91], 45)
    assert planner.accel_cap(replace(route, pts=tight), speed, NORMAL, -1, 0.05) < -0.5


def test_a_missing_route_keeps_the_measured_profile_for_a_while():
    route = bend(120, 60)
    kept, fed = CornerPlanner(), CornerPlanner()
    for tick in range(40):
        missing = route if tick == 0 else (None, replace(route, offset_m=5.0))[tick % 2]
        held = kept.accel_cap(missing, 24.0, NORMAL, -1, 0.05)
        assert held == pytest.approx(fed.accel_cap(route, 24.0, NORMAL, -1, 0.05))
    assert held < -0.5
    for _ in range(round(_HOLD_S / 0.05)):
        held = kept.accel_cap(None, 24.0, NORMAL, -1, 0.05)
    assert held is None


def test_a_pose_jump_forgets_the_old_road():
    planner = CornerPlanner()
    assert planner.accel_cap(bend(60, 40), 20, NORMAL, -1, 0.05) < -1
    straight = tuple((5000.0 + s, 0.0) for s in range(251))
    assert planner.accel_cap(replace(bend(0, 300), pts=straight), 20, NORMAL, -1, 0.05) == math.inf


@pytest.mark.parametrize("dt", [0.01, 0.05, 0.10])
def test_command_is_jerk_limited_on_entry_release_and_map_loss(dt):
    smoother = CornerCommand()
    previous = cruise = 1.5
    strongest = cruise
    pattern = [-2.0, math.inf, None] * 5 + [-2.0] * round(5 / dt) + [None] + [math.inf] * round(8 / dt)
    for target in pattern:
        cap = smoother.step(target, cruise, dt, -2.0)
        command = cruise if cap is None else cap
        assert abs(command - previous) <= 1.2 * dt + 1e-9
        strongest = min(command, strongest)
        previous = command
    assert -2.0 <= strongest < -1.98
    assert cap is None


def test_a_tick_inside_the_clock_resolution_holds_the_brake():
    planner, smoother = CornerPlanner(), CornerCommand()
    route = bend(40, 50)
    for _ in range(20):
        braking = smoother.step(planner.accel_cap(route, 20.0, NORMAL, -1.0, 0.05), 0.5, 0.05, -2.0)
    assert braking < -0.5
    assert smoother.step(planner.accel_cap(route, 20.0, NORMAL, -1.0, 0.0), 0.5, 0.0, -2.0) == braking
    assert smoother.step(None, 0.5, 0.0, -2.0) == braking


def _road(segments, seed, jitter_m=0.0):
    """Dense ``(s, x, z, curvature, heading)`` along a road built from linear-curvature pieces, and map-like
    vertices moved up to ``jitter_m`` sideways."""
    rnd = random.Random(seed)
    x = z = head = s = 0.0
    dense = [(0.0, 0.0, 0.0, 0.0, 0.0)]
    for length, k0, k1 in segments:
        n = int(length / 0.25)
        for i in range(n):
            k = k0 + (k1 - k0) * (i + 0.5) / n
            head += 0.25 * k
            x += 0.25 * math.cos(head)
            z += 0.25 * math.sin(head)
            s += 0.25
            dense.append((s, x, z, k, head))
    vertices, due = [], 0.0
    for point in dense:
        if point[0] >= due:
            shift = rnd.uniform(-jitter_m, jitter_m)
            vertices.append((point[0], point[1], point[2] + shift, point[3]))
            due = point[0] + rnd.choice((4, 7, 9, 12))
    return dense, vertices


def _route_at(vertices, s_ego):
    i = next(i for i in range(1, len(vertices)) if vertices[i][0] > s_ego)
    a, b = vertices[i - 1], vertices[i]
    t = (s_ego - a[0]) / (b[0] - a[0])
    foot = (a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]))
    ahead = tuple((v[1], v[2]) for v in vertices[i:] if v[0] <= s_ego + 200)
    return LaneRoute((foot, *ahead), 0.0, 0.0, 0, "road", 1, (), 200.0, None)


def _drive(segments, set_ms=25.0, profile=NORMAL, seed=1, hz=60, jitter_m=0.0):
    """Closed loop at the control rate with a 20 Hz map and a 0.35 s truck response."""
    dense, vertices = _road(segments, seed, jitter_m)
    driven = _driven_curvature(dense)
    planner, smoother = CornerPlanner(), CornerCommand()
    dt = 1.0 / hz
    s, v, accel, t, next_map, snap_t, route = 0.0, set_ms, 0.0, 0.0, 0.0, 0.0, None
    commands, lateral, speeds = [], [], []
    while s < dense[-1][0] - 210:
        if t >= next_map:
            route, snap_t, next_map = _route_at(vertices, s), t, next_map + 0.05
        bid = max(-1.0, min(shape_ceiling_ms2(v, profile), 0.5 * (set_ms - v)))
        cap = smoother.step(planner.accel_cap(route, v, profile, -1.0, dt, t - snap_t), bid, dt, -2.0)
        command = bid if cap is None else min(bid, cap)
        accel += (command - accel) * -math.expm1(-dt / 0.35)
        v = max(0.0, v + accel * dt)
        s += v * dt
        t += dt
        commands.append(command)
        lateral.append(v * v * driven[min(len(dense) - 1, int(s / 0.25))])
        speeds.append((s, v))
    return commands, lateral, dt, speeds


def _driven_curvature(dense, cut_m=_CUT_M):
    """Curvature of the line a driver takes at each dense point: the road's own, or the heading turned over
    any window from 35 to 60 m whose averaged position stays within ``cut_m`` of the road there."""
    sum_x, sum_z = [0.0], [0.0]
    for point in dense:
        sum_x.append(sum_x[-1] + point[1])
        sum_z.append(sum_z[-1] + point[2])
    out = []
    for i, (_, x, z, k, _) in enumerate(dense):
        best = abs(k)
        for half in range(70, 121, 10):
            lo, hi = i - half, i + half
            if lo < 0 or hi >= len(dense):
                break
            n = hi - lo + 1
            if math.hypot((sum_x[hi + 1] - sum_x[lo]) / n - x, (sum_z[hi + 1] - sum_z[lo]) / n - z) > cut_m:
                break
            best = min(best, abs(dense[hi][4] - dense[lo][4]) / (2 * half * 0.25))
        out.append(best)
    return out


def _swings(commands, band=0.25):
    """Direction changes of the command by more than ``band``: each is a gas or brake swing."""
    swings, extreme, direction = 0, commands[0], 0
    for c in commands:
        if direction >= 0 and c < extreme - band:
            swings, direction, extreme = swings + (direction != 0), -1, c
        elif direction <= 0 and c > extreme + band:
            swings, direction, extreme = swings + (direction != 0), 1, c
        elif (direction >= 0 and c > extreme) or (direction < 0 and c < extreme):
            extreme = c
    return swings


_WINDING = [(300, 0, 0)] + [
    (45, (1 / 80 if i % 2 else 1 / 140) * (-1) ** (i // 2), (1 / 140 if i % 2 else 1 / 80) * (-1) ** (i // 2))
    for i in range(16)
] + [(400, 0, 0)]
_TIGHTENING = [(300, 0, 0), (40, 0, 1 / 200), (100, 1 / 200, 1 / 200), (30, 1 / 200, 1 / 90), (80, 1 / 90, 1 / 90),
               (30, 1 / 90, 1 / 250), (100, 1 / 250, 1 / 250), (40, 1 / 250, 0), (400, 0, 0)]


@pytest.mark.parametrize(("segments", "jitter_m", "max_swings"),
                         [(_WINDING, 0.0, 2), (_TIGHTENING, 0.0, 2), (_WINDING, 0.2, 6)])
def test_curvature_changes_do_not_swing_the_throttle(segments, jitter_m, max_swings):
    commands, lateral, dt, _ = _drive(segments, jitter_m=jitter_m)
    jerk = max(abs(b - a) for a, b in zip(commands, commands[1:])) / dt
    assert jerk <= 1.2 + 1e-6
    assert _swings(commands) <= max_swings
    assert min(commands) > -1.2
    assert max(lateral) < 1.1 * NORMAL.corner_lat_ms2


def test_a_straight_between_bends_is_driven_faster_than_the_bends():
    # Two 60 degree bends of 80 m radius, 350 m apart.
    arc = 80 * math.pi / 3
    segments = [(300, 0, 0), (arc, 1 / 80, 1 / 80), (350, 0, 0), (arc, 1 / 80, 1 / 80), (500, 0, 0)]
    commands, lateral, _, speeds = _drive(segments)
    first_end = 300 + arc
    between = [v for s, v in speeds if first_end < s < first_end + 350]
    assert max(between) > bend_speed(80) + 3.0
    assert max(lateral) < 1.1 * NORMAL.corner_lat_ms2


@pytest.mark.parametrize("profile", [EFFICIENCY, NORMAL, SPORT])
def test_truck_reaches_entry_speed_from_a_motorway_approach(profile):
    speed = 25.0
    accel = 0.0
    remaining = 225.0
    planner = CornerPlanner()
    smoother = CornerCommand()
    peak_brake = 0.0
    for _ in range(600):
        demand = 0.5 * (25.0 - speed)
        cap = smoother.step(planner.accel_cap(bend(round(remaining), 65), speed, profile, -1.0, 0.05),
                            demand, 0.05, -2.0)
        if cap is not None:
            demand = min(demand, cap)
        peak_brake = min(peak_brake, demand)
        accel += (demand - accel) * (1.0 - math.exp(-0.05 / 0.35))
        speed += accel * 0.05
        remaining -= speed * 0.05
        if remaining <= 0.0:
            break
    assert remaining <= 0.0
    assert -1.5 < peak_brake < -0.5
    assert speed == pytest.approx(bend_speed(65, profile), abs=0.5)
