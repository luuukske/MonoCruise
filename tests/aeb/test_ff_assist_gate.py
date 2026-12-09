"""FF assist before engagement: confirmed threats only, and only a demand worth assisting.

Before AEB engages, ``AEB_ff_decel_ms2`` follows engagement's own filters (``geom_engage``: the
vetoes and the tiered confirm windows) and needs ``aeb_ff_min_frac`` of ``effective_max``. Once
engaged it is the floor ``AEBDecelController`` tracks, unchanged (README pedal authority).
"""
from __future__ import annotations

from dataclasses import replace

from core.aeb.calibration import DEFAULT as CAL
from core.aeb.clip_eval import run_headless
from tests.aeb.test_release_hold import _blip_clip

_CAPACITY = 10.0
_EFF_MAX = CAL.ego_decel_frac * _CAPACITY


def _idle(ticks):
    return [t for t in ticks if not t.engaged]


def test_ff_never_runs_ahead_of_the_engage_filters():
    """A crosser waits the oblique confirm: its demand alone no longer feeds the assist."""
    clip = _blip_clip(ego_ms=15.0, gap_m=35.0, on_from=30, on_frames=20, x0=-12.0,
                      yaw_deg=-90.0, speed=6.0)
    ticks = run_headless(clip, warm=False)
    floor = CAL.aeb_ff_min_frac * _EFF_MAX
    unconfirmed = [t for t in _idle(ticks) if t.required_decel_ms2 > floor and not t.geom_engage]
    assert len(unconfirmed) >= 5, "the crosser must raise a demand over the floor before confirm"
    for t in _idle(ticks):
        if not t.geom_engage:
            assert t.ff_decel_ms2 == 0.0, f"FF {t.ff_decel_ms2:.2f} at {t.t_rel:.2f} s before confirm"


def test_a_short_crossing_blip_never_feeds_the_assist():
    """Shorter than the oblique confirm, as at a roundabout: no assist at all."""
    clip = _blip_clip(ego_ms=15.0, gap_m=35.0, on_from=30, on_frames=12, x0=-12.0,
                      yaw_deg=-90.0, speed=6.0)
    ticks = run_headless(clip, warm=False)
    floor = CAL.aeb_ff_min_frac * _EFF_MAX
    assert any(t.required_decel_ms2 > floor for t in ticks), "the blip must raise a demand"
    assert all(t.ff_decel_ms2 == 0.0 for t in _idle(ticks))


def test_a_stopped_car_dead_ahead_feeds_the_assist_at_once():
    """Certain in-lane geometry confirms instantly; FF is the demand, below engagement."""
    clip = _blip_clip(ego_ms=20.0, gap_m=40.0, on_from=30, on_frames=40)
    ticks = run_headless(clip, warm=False)
    fed = [t for t in _idle(ticks) if t.ff_decel_ms2 > 0.0]
    assert fed, "a stopped car in lane needing firm braking must feed the assist"
    first = next(t for t in ticks if t.required_decel_ms2 > 0.0)
    assert fed[0].t_rel - first.t_rel < 0.1, "certain geometry must not wait a confirm window"
    for t in fed:
        assert t.ff_decel_ms2 >= CAL.aeb_ff_min_frac * _EFF_MAX - 1e-6
        assert t.ff_decel_ms2 <= _EFF_MAX + 1e-6


def test_a_demand_under_the_floor_does_not_feed_the_assist():
    """A slow approach to a stopped car (about 2 to 3 m/s^2) is under a 0.5 floor, over 0.2."""
    clip = _blip_clip(ego_ms=6.0, gap_m=15.0, on_from=30, on_frames=20)
    high = replace(CAL, aeb_ff_min_frac=0.5)
    ticks = run_headless(clip, cal=high, warm=False)
    low = [t for t in _idle(ticks) if 0.0 < t.required_decel_ms2 < high.aeb_ff_min_frac * _EFF_MAX]
    assert low, "the slow approach must raise a demand under the raised floor"
    assert all(t.ff_decel_ms2 == 0.0 for t in low)
    ticks = run_headless(clip, warm=False)
    assert any(t.ff_decel_ms2 > 0.0 for t in _idle(ticks)), "the default floor lets it through"
