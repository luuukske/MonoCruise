"""The next lane: a little room past the line toward an empty lane going ego's way, and calm after a lane change."""

from __future__ import annotations

import math

import pytest

from core.lane_departure.detector import SIDE_LEFT, SIDE_RIGHT
from core.lane_departure.next_lane import CLEAR, LANE, STRICT, NextLaneTuning
from core.lane_departure.side_traffic import SideTraffic
from tests.lane_departure.test_detector import DRIFT_START, SPEED, TN, cues, drift, drive, warns
from tests.lane_departure.test_side_traffic import EGO_S, FRONT, REAR, Car, _lane, _window, ego, make_route

HOLD = NextLaneTuning().clear_hold_s
OURS, RIGHT_LANE = _lane(0.0, 1), _lane(4.5, 1)
TWO_LANES = _window(OURS, RIGHT_LANE)


def past(*cars, window=TWO_LANES, skip=frozenset(), traffic=None, start=0.0):
    """What lies past the left and right line once the same scene has held for longer than ``clear_hold_s``."""
    traffic = traffic or SideTraffic()
    route = make_route()
    for i in range(int(HOLD / 0.05) + 3):
        state = traffic.update(start + i * 0.05, ego(), cars, skip, route, window)
    return state.past_left, state.past_right


def test_an_empty_lane_going_our_way_is_clear_and_the_road_edge_is_not():
    assert past() == (STRICT, CLEAR)


@pytest.mark.parametrize("window", [
    None, _window(OURS), _window(OURS, _lane(4.5, -1)), _window(OURS, _lane(4.5, 0)),
])
def test_no_map_the_edge_an_oncoming_or_an_unknown_lane_stay_strict(window):
    assert past(window=window) == (STRICT, STRICT)


def test_a_lane_that_ends_within_three_seconds_stays_strict():
    short = _lane(4.5, 1)
    short.pts = tuple(p for p in short.pts if p[1] > -(EGO_S + 2.0 * SPEED))
    assert past(window=_window(OURS, short)) == (STRICT, STRICT)


@pytest.mark.parametrize(("car", "expected"), [
    (Car(EGO_S, 4.5), STRICT),
    (Car(EGO_S, 4.5, speed=0.0, parked=True), STRICT),
    (Car(EGO_S - REAR - 2.25 - 6.0, 4.5), LANE),
    (Car(EGO_S + FRONT + 2.25 + 6.0, 4.5), LANE),
    (Car(EGO_S - REAR - 2.25 - 40.0, 4.5, speed=SPEED + 10.0), LANE),
    (Car(EGO_S + FRONT + 2.25 + 100.0, 4.5, speed=0.0, parked=True), LANE),
    (Car(EGO_S - REAR - 2.25 - 40.0, 4.5), CLEAR),
    (Car(EGO_S + 20.0, 0.0), CLEAR),
    (Car(EGO_S, 9.0), CLEAR),
    (Car(EGO_S, 7.4), STRICT),
])
def test_a_vehicle_in_or_reaching_into_the_lane_or_about_to_arrive_takes_the_room_away(car, expected):
    assert past(car)[1] == expected


def test_a_ghost_is_no_vehicle():
    assert past(Car(EGO_S, 4.5, vid=7), skip=frozenset({7}))[1] == CLEAR


def test_clear_takes_a_second_and_is_lost_at_once():
    traffic = SideTraffic()
    route = make_route()
    assert traffic.update(0.0, ego(), (), frozenset(), route, TWO_LANES).past_right == LANE
    assert past(traffic=traffic)[1] == CLEAR
    at = HOLD + 0.2
    assert traffic.update(at, ego(), (Car(EGO_S, 4.5),), frozenset(), route, TWO_LANES).past_right == STRICT
    assert traffic.update(at + 0.05, ego(), (), frozenset(), route, TWO_LANES).past_right == LANE
    assert traffic.update(at + 0.1, ego(speed=5.0), (), frozenset(), route, TWO_LANES).past_right == STRICT


def onto(lateral, at=DRIFT_START, seconds=2.0):
    """Ease ``lateral`` metres to the right over ``seconds`` and stay there."""
    def plan(t):
        u = min(1.0, max(0.0, (t - at) / seconds))
        rate = lateral * math.pi / (2.0 * seconds) * math.sin(math.pi * u) if 0.0 < u < 1.0 else 0.0
        return lateral * 0.5 * (1.0 - math.cos(math.pi * u)), math.asin(rate / SPEED), {}
    return plan


def test_resting_on_the_line_beside_an_empty_lane_is_allowed_and_nowhere_else():
    """The tyre sits 0.1 m past the line."""
    on_the_line = onto(1.085)
    assert not any(d.active for d in drive(on_the_line, past_right=CLEAR))
    assert warns(drive(on_the_line, past_right=LANE))
    assert warns(drive(on_the_line))


def test_going_over_the_line_toward_an_empty_lane_still_warns_a_little_later():
    strict, room = warns(drive(drift(0.4))), warns(drive(drift(0.4), past_right=CLEAR))
    assert strict[0].gap_m == pytest.approx(0.1, abs=0.04)
    assert room[0].gap_m == pytest.approx(-0.25, abs=0.04)


def test_the_early_rumble_stays_for_a_fast_run_toward_an_empty_lane():
    slow, fast = drive(drift(0.6), past_right=CLEAR), drive(drift(1.2), past_right=CLEAR)
    assert not cues(slow) and any(d.near_miss == "clear_lane" for d in slow) and warns(slow)
    assert cues(fast)[0].gap_m > 0.0
    assert cues(drive(drift(0.6))), "every other line keeps it"


def test_a_vehicle_arriving_while_we_sit_on_the_line_warns_at_once():
    base = onto(1.085)

    def plan(t):
        lateral, psi, _ = base(t)
        return lateral, psi, {"past_right": CLEAR if t < 8.0 else STRICT}

    started = [i * 0.05 for i, d in enumerate(drive(plan)) if d.started]
    assert started and started[0] == pytest.approx(8.0, abs=0.06)


def deep(side_past):
    """The gate opens (speed) with the truck already 1 m into the next lane, still moving over slowly."""
    return drive(lambda t: (2.0, 0.0, {}), seconds=6.0, past_right=side_past)


def test_no_warning_starts_deep_in_a_lane_going_our_way_but_past_any_other_line_it_does():
    assert not any(d.active for d in deep(CLEAR)) and not any(d.active for d in deep(LANE))
    assert warns(deep(STRICT))


def lane_change(then=lambda t: (0.0, 0.0)):
    """Into the lane on the right: the router moves to it at 5 s, the truck then reads 1.6 m left of its centre."""
    def plan(t):
        if t < 5.0:
            return 0.0, 0.0, {}
        lateral, psi = then(t - 5.0)
        return lateral, psi, {}
    return plan


def test_the_line_just_crossed_is_quiet_while_the_truck_is_still_on_it():
    """Straddling the old line for a while; left there for good, it warns after ``crossed_s``."""
    decisions = drive(lane_change(lambda t: (-1.6, 0.0)), seconds=14.0)
    first = next(i * 0.05 for i, d in enumerate(decisions) if d.active)
    assert first == pytest.approx(5.0 + TN.crossed_s, abs=0.15)
    assert decisions[int(first / 0.05)].side == SIDE_LEFT


def test_once_inside_the_new_lane_the_old_line_warns_again():
    def then(t):
        if t < 1.6:
            return -1.6 + t, 1.0 / SPEED
        back = max(0.0, t - 2.4)
        return -0.5 * back, (-0.5 / SPEED if back else 0.0)

    found = warns(drive(lane_change(then), seconds=12.0))
    assert found and found[0].side == SIDE_LEFT


def test_arriving_in_the_new_lane_gives_no_early_rumble_for_its_far_line_but_the_line_still_warns():
    def then(t):
        return -1.6 + t, 1.0 / SPEED

    decisions = drive(lane_change(then), seconds=9.0)
    assert not cues(decisions) and any(d.near_miss == "lane_change" for d in decisions)
    assert warns(decisions)[0].side == SIDE_RIGHT


def test_a_vehicle_beside_lifts_the_quiet_after_a_lane_change():
    decisions = drive(lane_change(lambda t: (-1.6, 0.0)), seconds=8.0, unsafe_left=True)
    assert warns(decisions)[0].side == SIDE_LEFT
