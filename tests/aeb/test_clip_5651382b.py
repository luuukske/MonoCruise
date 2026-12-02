"""Regression: AI truck turning out of a side road into the oncoming lane (5651382b).

README "TurnCompletionFilter", tightened settle. Without a map the held turn at the measured
curvature crossed ego's line and AEB braked 0.5 s at 74 km/h for a truck that passed 5 m left.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from core.aeb.clip_store import ClipStore, contributed_clip_root

CLIP_NAME = "20261202T151350Z_auto_engagement_5651382b.json.gz"


def _clip():
    path = contributed_clip_root() / CLIP_NAME
    if not path.is_file():
        pytest.skip("clip 5651382b unavailable")
    clip = ClipStore().load(path)
    assert clip is not None
    return clip


def _braked(clip, cal) -> bool:
    from core.aeb.clip_eval import run_headless
    return any(e.aeb_brake or e.engaged for e in run_headless(clip, cal=cal))


@pytest.mark.needs_clips
def test_the_turner_settling_in_the_oncoming_lane_is_not_braked_for():
    from core.aeb.calibration import DEFAULT
    clip = _clip()
    assert not _braked(clip, DEFAULT)
    assert _braked(clip, replace(DEFAULT, turn_settle_tighten_scale=1.0))
