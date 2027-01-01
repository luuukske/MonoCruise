"""Adjacent settle: a mover beside ego's path is no threat while it can still straighten up there.

README "Adjacent settle". The bypasses are the point: a slower vehicle about to enter ego's
path on a line that hits stays a threat, and so does a crawling one ego closes on.
"""
from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from core.aeb.adjacent_settle import AdjacentSettleFilter, near_certain, path_frame, side_gap_and_rate
from core.aeb.calibration import DEFAULT as CAL
from core.aeb.clip_eval import run_headless
from core.aeb.filters import build_pipeline
from core.radar.bent_path import BentPath
from core.radar.traffic import build_arc

_OFF = replace(CAL, adjacent_settle_enabled=False)


def _ego_arc(curvature: float = 0.0, speed: float = 20.0):
    return build_arc(0.0, 0.0, 0.0, speed, curvature, CAL.ego_half_width, 3.0, fwd_len=3.5, back_len=3.5)


def _ctx(gap: float, rate: float, *, speed: float = 20.0, ego_speed: float = 20.0, ahead: float = 12.0,
         side: float = 1.0, d_miss: float | None = 5.0, vid: int = 7, latched=(), crashed: bool = False,
         arc=None, trailer_gap: float | None = None):
    """A car ``gap`` clear of ego's path on ``side`` (right positive), closing on it at ``rate``."""
    turn = side * math.asin(rate / speed)
    fx, fz = -math.sin(turn), -math.cos(turn)
    x = side * (CAL.ego_half_width + gap)
    v = SimpleNamespace(id=vid, speed=speed, position=SimpleNamespace(x=x, z=-ahead), crash_confirmed=crashed)

    def body(bx, bz):
        return SimpleNamespace(start_x=bx, start_z=bz, yaw_rad=turn, fwd_len=0.0, back_len=0.0, half_width=0.0)

    bodies = [body(x, -ahead)]
    if trailer_gap is not None:
        bodies.append(body(side * (CAL.ego_half_width + trailer_gap), -ahead + 6.0))
    return SimpleNamespace(
        v=v, cal=CAL, ego_arc=arc or _ego_arc(), ego_hw=CAL.ego_half_width, ego_speed=ego_speed,
        abs_v_speed=abs(speed), veh_fwd_x=fx, veh_fwd_z=fz, fwd_dot=math.cos(turn), d_miss=d_miss,
        all_target_arcs=bodies, latched_threat_ids=set(latched),
    )


def _dropped(ctx, cal=CAL) -> bool:
    return AdjacentSettleFilter(cal).apply(ctx).suppressed


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_a_twitch_beside_ego_is_dropped(side):
    """82a142b4: over a metre of room, a short drift, both at about the same speed."""
    ctx = _ctx(1.45, 0.96, side=side)
    assert side_gap_and_rate(ctx) == pytest.approx((1.45, 0.96), abs=1e-6)
    assert _dropped(ctx)
    assert not _dropped(ctx, _OFF)


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_a_car_that_cannot_straighten_up_in_time_is_a_threat(side):
    # 4 m/s^2 takes 2 m to stop 4 m/s across.
    assert not _dropped(_ctx(1.9, 4.0, side=side))
    assert _dropped(_ctx(2.1, 4.0, side=side))


def test_a_body_in_egos_path_is_a_threat_whatever_it_does():
    assert not _dropped(_ctx(-0.1, 0.0))
    assert not _dropped(_ctx(-0.1, -1.0))


def test_one_corner_of_the_trailer_is_enough():
    assert not _dropped(_ctx(2.0, 0.0, trailer_gap=-0.1))
    assert _dropped(_ctx(2.0, 0.0, trailer_gap=0.5))


@pytest.mark.parametrize("change", [dict(latched=(7,)), dict(crashed=True)])
def test_a_latched_or_crashed_body_is_never_dropped(change):
    assert not _dropped(_ctx(1.45, 0.96, **change))


def test_a_slower_car_about_to_enter_on_a_line_that_hits_stays_a_threat():
    """4798e06c, 7f002208, 33d87007: ego runs up on a car drifting in."""
    kw = dict(speed=16.0, ego_speed=20.0, d_miss=1.5)
    assert not _dropped(_ctx(1.5, 1.0, **kw))
    assert _dropped(_ctx(1.5, 0.3, **kw)), "hardly moving across"
    assert _dropped(_ctx(3.0, 1.0, **kw)), "3 s away from ego's path"
    assert _dropped(_ctx(1.5, 1.0, **{**kw, "d_miss": 4.0})), "its measured line misses"
    assert _dropped(_ctx(1.5, 1.0, **{**kw, "speed": 19.0})), "not slower than ego"


def test_a_slower_car_is_credited_with_less_steering():
    """68ca7d28: 5 m/s across toward ego, 3.2 m/s^2 to stay out, its measured line still wide."""
    kw = dict(d_miss=6.0)
    assert not _dropped(_ctx(2.0, 3.7, speed=16.0, **kw))
    assert _dropped(_ctx(2.0, 3.7, speed=20.0, **kw))


def test_an_unknown_line_counts_as_one_that_hits():
    ctx = _ctx(1.5, 1.0, speed=16.0, d_miss=None)
    assert near_certain(ctx, 1.5, 1.0, CAL)
    assert not _dropped(ctx)


def test_a_crawling_car_ego_closes_on_is_judged_as_before():
    """68f3189a, 7e4ac845; one as slow as ego is a neighbour like any other (857854da)."""
    assert not _dropped(_ctx(1.5, 0.1, speed=2.0, ego_speed=8.0))
    assert _dropped(_ctx(1.5, 0.1, speed=2.0, ego_speed=2.5))


@pytest.mark.parametrize("rate", [0.2, 1.0, 3.0])
def test_more_room_never_makes_a_car_a_threat(rate):
    verdicts = [_dropped(_ctx(g, rate)) for g in (0.05, 0.2, 0.5, 1.0, 2.0, 4.0)]
    assert verdicts == sorted(verdicts)


@pytest.mark.parametrize("curvature", [0.01, -0.01])
def test_the_frame_follows_egos_bend(curvature):
    """A car holding its lane beside a bending path neither closes on it nor turns away."""
    arc = _ego_arc(curvature)
    bent = BentPath(yaw_rad=0.0, speed=20.0, curvature=curvature, half_width=CAL.ego_half_width,
                    horizon=3.0, fwd_len=3.5, back_len=3.5,
                    kappa_s=(0.0, 100.0), kappa_k=(curvature, curvature)).build()
    # A point 20 m along, 4 m to the right of the arc, by hand.
    h = curvature * 20.0
    px, pz = arc.position_at_dist(20.0)
    fx, fz = -math.sin(h), -math.cos(h)
    x, z = px - 4.0 * fz, pz + 4.0 * fx
    for path in (arc, bent):
        s, right, tx, tz = path_frame(path, x, z)
        assert (s, right) == pytest.approx((20.0, 4.0), abs=0.1)
        assert (tx, tz) == pytest.approx((fx, fz), abs=0.02)


def test_it_is_the_last_stage():
    assert build_pipeline(CAL)[-1].name == AdjacentSettleFilter.name


def _clip(short: str):
    from core.aeb.clip_store import ClipStore, contributed_clip_root, default_clip_root
    for root in (contributed_clip_root(), default_clip_root()):
        for path in root.rglob(f"*{short}*.json.gz"):
            return ClipStore(path.parent).load(path)
    pytest.skip("clip not in the local store")


def _brakes(short: str, cal=CAL) -> list[float]:
    clip = _clip(short)
    return [t.t_rel for t in run_headless(clip, cal=cal) if t.aeb_brake and t.t_rel >= clip.metadata.burn_in_s]


@pytest.mark.needs_clips
@pytest.mark.parametrize("short", ["82a142b4", "857854da"])
def test_driving_beside_someone_does_not_brake(short):
    assert _brakes(short, _OFF)
    assert not _brakes(short)


@pytest.mark.needs_clips
@pytest.mark.parametrize("short", ["9df6b667", "f9f9b2eb", "32f67b3d", "fc6f1320", "4798e06c", "7f002208",
                                   "68ca7d28"])
def test_the_cut_ins_lukas_wants_braked_still_brake(short):
    """His review of 2026-12-31 (all but the last): genuine losses if the rule takes them."""
    assert _brakes(short)
