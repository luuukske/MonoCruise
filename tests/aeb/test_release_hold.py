"""Release hold: how long the brake outlives a disengage (README release hold).

The fixed 0.3 s state hold (``None``) stretched a one-tick trigger to about 0.3 s of
near-full braking. The hold now follows the engagement's own length, so a blip lets go
at once while a long event is unchanged (it outlives the 0.3 s hold anyway).
"""
from __future__ import annotations

import math
import struct
from dataclasses import replace

import pytest

from core.aeb.calibration import DEFAULT as CAL
from core.aeb.clip_eval import run_headless
from core.aeb.clip_schema import (
    AEBTickRecord, Clip, ClipMetadata, ConsumedContext, EgoTelemetry, LiveAEB,
    RadarFrameRecord,
)
from core.aeb.thread import _INF, release_hold_end
from core.radar.elevation import BODY_DATUM_FRAC
from core.radar.reader import _BUF_SIZE, _TOTAL_FORMAT

_HZ = 30.0
_BODY_H = 3.0
_EMPTY_SLOT = [0.0] * 12 + [0, 0, 0, 0] + [0.0] * 30


_FIXED = replace(CAL, aeb_release_hold_ratio=None)


def test_a_short_engagement_lets_go_at_once_by_default():
    assert release_hold_end(5.0, 4.9, CAL) == pytest.approx(5.0)


def test_off_keeps_the_fixed_hold():
    assert release_hold_end(5.0, 4.9, _FIXED) == _INF


def test_an_engagement_of_unknown_length_keeps_the_fixed_hold():
    cal = replace(CAL, aeb_release_hold_ratio=0.0)
    assert release_hold_end(5.0, None, cal) == _INF


@pytest.mark.parametrize("ratio,floor,span,hold", [
    (0.0, 0.0, 0.1, 0.0),
    (1.0, 0.0, 0.1, 0.1),
    (0.5, 0.0, 0.2, 0.1),
    (0.0, 0.067, 0.1, 0.067),
])
def test_the_hold_follows_the_engagement_length(ratio, floor, span, hold):
    cal = replace(CAL, aeb_release_hold_ratio=ratio, aeb_release_hold_min_s=floor)
    assert release_hold_end(5.0, 5.0 - span, cal) == pytest.approx(5.0 + hold)


def _blip_clip(ego_ms: float, gap_m: float, on_from: int, on_frames: int, n: int = 90,
               x0: float = 0.0, yaw_deg: float = 180.0, speed: float = 0.0,
               is_tmp: bool = False) -> Clip:
    """Ego on +Z; a 6 m body ``gap_m`` ahead of ego's front for ``on_frames`` frames only.

    Yaw 180 drives with ego, 0 faces it, -90 crosses toward +X; it moves along its yaw at ``speed``."""
    dt = 1.0 / _HZ
    frames, ticks = [], []
    z_body = ego_ms * on_from * dt + gap_m + 3.0
    half = math.radians(yaw_deg) / 2.0
    quat = (math.cos(half), 0.0, math.sin(half), 0.0)
    fx, fz = -math.sin(math.radians(yaw_deg)), -math.cos(math.radians(yaw_deg))
    for i in range(n):
        t = i * dt
        if on_from <= i < on_from + on_frames:
            k = (i - on_from) * dt * speed
            flat: list = [x0 + fx * k, BODY_DATUM_FRAC * _BODY_H, z_body + fz * k, *quat,
                          2.5, _BODY_H, 6.0, speed, 0.0]
            flat += [0, 3, int(is_tmp), 0] + [0.0] * 30
        else:
            flat = list(_EMPTY_SLOT)
        for _ in range(39):
            flat += _EMPTY_SLOT
        buf = struct.pack(_TOTAL_FORMAT, *flat)
        assert len(buf) == _BUF_SIZE
        frames.append(RadarFrameRecord(
            t_wall=1000.0 + t, t_mono=t,
            ego=EgoTelemetry(coordinateX=0.0, coordinateZ=ego_ms * t,
                             rotationX=0.5, rotationY=0.0, speed=ego_ms),
            traffic_buf=buf, parked_buf=None,
        ))
        ticks.append(AEBTickRecord(
            t_mono=t, radar_t_mono=t,
            consumed=ConsumedContext(max_brake_ms2=10.0, aeb_enabled=True),
            live_aeb=LiveAEB(),
        ))
    return Clip(metadata=ClipMetadata.create(session_kind="SP"),
                radar_frames=frames, aeb_ticks=ticks)


def _spans(ticks, attr: str) -> list[int]:
    out, run = [], 0
    for tk in ticks:
        if getattr(tk, attr):
            run += 1
        elif run:
            out.append(run)
            run = 0
    if run:
        out.append(run)
    return out


def test_a_blip_trigger_lets_go_at_once_and_a_held_stop_is_unchanged():
    """A body seen for three frames engages AEB; the fixed hold brakes ~0.3 s past it."""
    clip = _blip_clip(ego_ms=20.0, gap_m=12.0, on_from=60, on_frames=3)
    fixed = run_headless(clip, cal=_FIXED, warm=False)
    fast = run_headless(clip, warm=False)
    eng = _spans(fixed, "engaged")
    assert eng and max(eng) <= 4, f"the blip should engage briefly, got {eng}"
    assert _spans(fixed, "engaged") == _spans(fast, "engaged"), "engagement itself must not move"
    held, released = _spans(fixed, "aeb_brake"), _spans(fast, "aeb_brake")
    assert max(held) >= 8, f"fixed hold should brake about 0.3 s, got {held}"
    assert max(released) <= max(eng), f"released brake should end with the engagement, got {released}"


def test_a_long_engagement_releases_exactly_as_before():
    """A body that stays ahead holds the engagement well past 0.3 s: nothing changes."""
    clip = _blip_clip(ego_ms=20.0, gap_m=30.0, on_from=30, on_frames=40)
    fixed = run_headless(clip, cal=_FIXED, warm=False)
    fast = run_headless(clip, warm=False)
    assert max(_spans(fixed, "engaged"), default=0) > 9
    assert [t.aeb_brake for t in fixed] == [t.aeb_brake for t in fast]
