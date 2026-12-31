"""Trapped crosser: a slow TMP body ego hits whatever its driver does with the pedals.

README "Trapped crosser". ``TmpCrossTrafficFilter`` guesses that a crossing player clears
the lane; for a body no pedal takes out of ego's way that guess ends at the braking deadline.
"""
from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from core.aeb.avoidability import AvoidabilityGate
from core.aeb.calibration import DEFAULT as CAL
from core.aeb.clip_eval import run_headless
from core.aeb.filters import FilterResult
from core.aeb.trapped_crosser import _overlap, _travel, trapped_crosser
from core.radar.traffic import build_arc, capsule_extents
from tests.aeb.test_release_hold import _blip_clip

_EGO_OFFSET = (CAL.arc_start_pctg - 0.5) * (2.0 * CAL.ego_half_length)
_CAP_FWD, _CAP_BACK = capsule_extents(CAL.ego_half_length, CAL.ego_half_length, _EGO_OFFSET)
_OFF = replace(CAL, trapped_crosser_enabled=False)


class _AlwaysDrops:
    name = "AlwaysDrops"

    def apply(self, ctx) -> FilterResult:
        return FilterResult(suppressed=True, reason=self.name)


def _ctx(ahead_m: float, *, x: float = 0.0, speed: float = 1.7, ego_speed: float = 15.0,
         length: float = 6.0, curvature: float = 0.0, deadline: bool = True, is_tmp: bool = True,
         co_directional: bool = False, head_on: bool = False):
    """Ego at the origin heading -z; a truck centred ``ahead_m`` ahead at ``x``, driving to +x."""
    ego_arc = build_arc(
        0.0, 0.0, 0.0, ego_speed, 0.0, CAL.ego_half_width, 3.0,
        fwd_len=_CAP_FWD, back_len=_CAP_BACK,
    )
    v = SimpleNamespace(
        id=69, is_tmp=is_tmp, speed=speed, position=SimpleNamespace(x=x, z=-ahead_m),
        size=SimpleNamespace(length=length, width=2.5), trailers=(),
    )
    return SimpleNamespace(
        v=v, v_yaw_rad=-math.pi / 2.0, v_curvature=curvature, abs_v_speed=abs(speed),
        dist=math.hypot(x, ahead_m), ego_arc=ego_arc, ego_hw=CAL.ego_half_width,
        co_directional=co_directional, head_on=head_on, near_head_on=False,
        deadline_passed=deadline, deadline_released=False, crossing_released=False,
        trapped=None,
    )


def test_a_truck_broadside_in_egos_lane_is_trapped():
    """1c4c050c: broadside at 6 km/h, dropped from 32 m to 14 m."""
    assert trapped_crosser(_ctx(18.0), CAL)


def test_a_truck_that_can_stop_short_of_egos_lane_is_not():
    """Its nose is 3 m from ego's side at 14 km/h: 4 m/s^2 stops it in under 2 m."""
    x = -(CAL.ego_half_width + 3.0 + 3.0)
    assert _travel(3.9, -CAL.trapped_crosser_brake_ms2, 5.0) < 3.0
    assert not trapped_crosser(_ctx(18.0, x=x, speed=3.9), CAL)


def test_a_truck_that_can_drive_clear_is_not():
    """Its tail is still in the lane, and pulling away takes it out before ego arrives."""
    assert not trapped_crosser(_ctx(25.0, x=2.5, speed=4.0), CAL)


def test_a_stopped_truck_across_the_lane_stays_trapped():
    """f5671cd3: the truck stops broadside, and the short confirm must not lapse with it."""
    assert trapped_crosser(_ctx(18.0, speed=0.0), CAL)


@pytest.mark.parametrize("change", [
    dict(is_tmp=False), dict(co_directional=True), dict(head_on=True), dict(deadline=False),
    dict(speed=CAL.trapped_crosser_max_speed_ms + 0.1),
])
def test_only_a_slow_tmp_crosser_past_the_deadline_counts(change):
    # A 20 m body no speed in the test takes out of the lane, so only the scope can refuse.
    assert trapped_crosser(_ctx(18.0, length=20.0), CAL)
    assert not trapped_crosser(_ctx(18.0, length=20.0, **change), CAL)


def test_range_and_the_switch_bound_it():
    assert not trapped_crosser(_ctx(18.0), replace(CAL, trapped_crosser_range_m=17.0))
    assert not trapped_crosser(_ctx(18.0), _OFF)


def test_a_body_already_inside_ego_is_a_ghost_not_a_prediction():
    assert not trapped_crosser(_ctx(1.0), CAL)


def test_a_turn_must_hit_on_the_straight_path_too():
    """The turn may be yaw jitter: a hit on the measured curve alone is no trap."""
    ctx = _ctx(18.0, x=-8.5, speed=5.5, curvature=0.1)
    assert not trapped_crosser(ctx, CAL)
    both = _ctx(18.0, length=12.0, curvature=0.05)
    assert trapped_crosser(both, CAL)


@pytest.mark.parametrize("x", [-6.0, -4.0, -2.0, 0.0, 2.0, 4.0])
@pytest.mark.parametrize("speed", [0.0, 1.5, 3.0, 5.5])
def test_more_pedal_never_makes_a_truck_more_trapped(x, speed):
    weak = replace(CAL, trapped_crosser_brake_ms2=1.0, trapped_crosser_accel_ms2=0.5)
    strong = replace(CAL, trapped_crosser_brake_ms2=6.0, trapped_crosser_accel_ms2=3.0)
    if trapped_crosser(_ctx(18.0, x=x, speed=speed), strong):
        assert trapped_crosser(_ctx(18.0, x=x, speed=speed), weak)


def test_the_gate_ends_the_crossing_drop_and_no_other():
    ctx = _ctx(18.0)
    assert not AvoidabilityGate(_AlwaysDrops(), CAL, crossing=True).apply(ctx).suppressed
    assert ctx.deadline_released and not ctx.crossing_released
    assert AvoidabilityGate(_AlwaysDrops(), _OFF, crossing=True).apply(_ctx(18.0)).suppressed
    bare = replace(CAL, avoidability_gate_tmp_cross=False)
    assert AvoidabilityGate(_AlwaysDrops(), bare, crossing=True).apply(_ctx(18.0)).suppressed
    onc = _ctx(18.0)
    assert AvoidabilityGate(_AlwaysDrops(), CAL, oncoming=True).apply(onc).suppressed
    assert onc.trapped is None


def test_travel_stands_still_once_stopped():
    assert _travel(4.0, -4.0, 1.0) == pytest.approx(2.0)
    assert _travel(4.0, -4.0, 3.0) == pytest.approx(2.0)
    assert _travel(0.0, -4.0, 1.0) == 0.0
    assert _travel(2.0, 2.0, 1.0) == pytest.approx(3.0)


def test_overlap_reads_oriented_rectangles():
    ego = (0.0, 0.0, 0.0, -1.0, 3.0, 3.0, 1.25)
    d = math.sqrt(0.5)
    assert _overlap(ego, (0.0, -4.0, 1.0, 0.0, 3.0, 3.0, 1.25))
    assert not _overlap(ego, (0.0, -4.5, 1.0, 0.0, 3.0, 3.0, 1.25))
    # Diagonal: the boxes' axis-aligned bounds overlap, the bodies do not.
    assert not _overlap(ego, (4.0, -4.8, d, -d, 3.0, 3.0, 1.25))
    assert _overlap(ego, (2.4, -3.4, d, -d, 3.0, 3.0, 1.25))


def _replayed_onset(cal, **kw):
    """Seconds from a crossing truck's appearance (at 2 s) to the brake, through the whole thread."""
    clip = _blip_clip(ego_ms=20.0, on_from=60, on_frames=30, yaw_deg=-90.0,
                      **{"is_tmp": True, "speed": 1.5, "gap_m": 20.0, "x0": -3.0, **kw})
    on = next((t.t_rel for t in run_headless(clip, cal=cal, warm=False) if t.aeb_brake), None)
    return None if on is None else on - 2.0


def test_a_creeping_truck_across_the_lane_brakes_where_it_was_ignored():
    assert _replayed_onset(_OFF) is None
    onset = _replayed_onset(CAL)
    assert onset is not None and onset <= CAL.trapped_crosser_confirm_s + 0.05


def test_a_trapped_truck_no_stage_drops_skips_the_oblique_wait():
    slow = replace(CAL, trapped_crosser_confirm_s=CAL.aeb_engage_confirm_oblique_s)
    kw = dict(gap_m=20.0, x0=-3.0, speed=3.0)
    assert _replayed_onset(CAL, **kw) <= _replayed_onset(slow, **kw) - 0.1


@pytest.mark.parametrize("kw", [dict(is_tmp=False), dict(x0=-9.0, speed=3.0)])
def test_ai_trucks_and_trucks_that_can_wait_are_judged_as_before(kw):
    assert _replayed_onset(CAL, **kw) == _replayed_onset(_OFF, **kw)


def _onset(clip_name: str, cal):
    from core.aeb.clip_store import ClipStore, contributed_clip_root
    path = contributed_clip_root() / clip_name
    if not path.is_file():
        pytest.skip("clip not in the contributed store")
    clip = ClipStore(path.parent).load(path)
    assert clip is not None
    return next((t.t_rel for t in run_headless(clip, cal=cal)
                 if t.aeb_brake and t.t_rel >= clip.metadata.burn_in_s), None)


@pytest.mark.needs_clips
@pytest.mark.parametrize("name, before, after", [
    ("20261230T144442Z_auto_engagement_1c4c050c.json.gz", 4.48, 3.35),
    ("20261230T144550Z_auto_engagement_42d9e585.json.gz", 4.48, 3.87),
    # Only the confirm moves here: the truck could have driven clear until it stopped.
    ("20261230T144331Z_auto_crash_f5671cd3.json.gz", 5.80, 5.46),
])
def test_the_arcade_clips_brake_earlier(name, before, after):
    assert _onset(name, _OFF) == pytest.approx(before, abs=0.05)
    assert _onset(name, CAL) <= after + 0.05
