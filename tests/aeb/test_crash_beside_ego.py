"""A vehicle crashing ahead of ego, in its lane or the one beside, is judged on the collision alone.

README "Crash beside ego": the out-of-lane and evasion stages guess where a vehicle goes, and a
crash makes that guess worthless (993fdee4: trucks collided ahead and swung across ego's lane).
"""
from __future__ import annotations

from dataclasses import replace

import pytest

import tests.aeb.harness as h
from core.aeb.calibration import DEFAULT as CAL
from core.aeb.clip_eval import run_headless
from tests.aeb.test_adjacent_settle import _clip

_OFF = replace(CAL, crash_keep_range_m=0.0)


def _dropped_by(cal, x: float = 4.8, z: float = 20.0, *, crashed: bool = True, kmh: float = 90.0,
                yaw_deg: float = 180.0, kappa: float = 0.0) -> list[str]:
    ego = h.EgoState(x=0.0, y=0.0, z=0.0, yaw_norm=0.5, speed=70.0 / 3.6, kappa=0.0)
    tgt = h.make_vehicle(vid=1, x=x, z=z, yaw_deg=yaw_deg, speed=kmh / 3.6, curvature=kappa)
    tgt.crash_confirmed = crashed
    res = h.evaluate_frame(h.Frame(ego=ego, vehicles=[tgt], t=0.0), calibration=cal)
    return [r.reason for r in res.suppression_reasons.get(1, [])]


@pytest.mark.parametrize("x", [4.8, -4.8])
def test_a_crash_in_the_next_lane_is_not_dropped_as_out_of_lane(x):
    assert _dropped_by(_OFF, x) == ["OutOfLaneParallelFilter"]
    assert _dropped_by(CAL, x) == []


@pytest.mark.parametrize("kw", [
    dict(crashed=False),    # ordinary traffic beside ego
    dict(x=7.0),            # two lanes over (2a0b71f5, a false brake)
    dict(z=-12.0),          # behind ego
    dict(z=45.0),           # past the range
])
def test_everything_else_is_judged_as_before(kw):
    assert _dropped_by(CAL, **kw) == _dropped_by(_OFF, **kw)


def _brakes(short: str, cal=CAL) -> list[float]:
    clip = _clip(short)
    return [t.t_rel for t in run_headless(clip, cal=cal) if t.aeb_brake and t.t_rel >= clip.metadata.burn_in_s]


@pytest.mark.needs_clips
def test_a_pile_up_swinging_across_ego_brakes():
    """993fdee4, Lukas 2026-12-31: a serious issue if it does not brake."""
    assert not _brakes("993fdee4", _OFF)
    assert _brakes("993fdee4")


@pytest.mark.needs_clips
def test_a_crash_two_lanes_over_does_not_brake():
    assert not _brakes("2a0b71f5")
