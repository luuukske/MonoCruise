"""FF assist authority on the pedal: small for a light press, all of AEB's demand from a firm one.

The lift toward AEB's FF pedal is weighted by the driver's own pedal after the brake curve (none
below ``ff_assist_ramp_lo``, all from ``ff_assist_full_pedal``), rises at ``ff_assist_rise_per_s``
and lets go at once (core/sending_thread/README.md, FF assist).
"""
from __future__ import annotations

import pytest

from core.aeb.calibration import DEFAULT as CAL
from core.sending_thread.aeb_ff_assist import FfAssist, assist_weight

_DT = 0.01


def _settle(assist: FfAssist, b: float, ff: float, driver: float, gas: float = 0.0,
            seconds: float = 2.0) -> float:
    out = b
    for _ in range(int(seconds / _DT)):
        out = assist.step(b, ff, driver, gas, _DT)
    return out


def test_weight_is_zero_under_the_ramp_and_one_from_a_firm_press():
    assert assist_weight(0.0) == 0.0
    assert assist_weight(CAL.ff_assist_ramp_lo) == 0.0
    assert assist_weight(CAL.ff_assist_full_pedal) == pytest.approx(1.0)
    assert assist_weight(0.9) == 1.0


def test_weight_grows_with_the_press_in_between():
    pedals = [0.05, 0.1, 0.2, 0.3, 0.39]
    weights = [assist_weight(p) for p in pedals]
    assert all(0.0 < w < 1.0 for w in weights)
    assert weights == sorted(weights)


def test_a_light_press_gets_only_a_small_lift():
    """A 6 % press under a near-full demand must not jump to the demand (the startle)."""
    out = _settle(FfAssist(), b=0.06, ff=0.9, driver=0.06)
    assert out - 0.06 <= assist_weight(0.06) * (0.9 - 0.06) + 1e-9
    assert out < 0.15


def test_a_firm_press_gets_the_whole_demand():
    assert _settle(FfAssist(), b=0.45, ff=0.9, driver=0.45) == pytest.approx(0.9)


def test_in_between_presses_get_more_with_more_pedal():
    outs = [_settle(FfAssist(), b=p, ff=0.9, driver=p) - p for p in (0.1, 0.2, 0.3)]
    assert outs == sorted(outs) and outs[0] > 0.0


def test_the_lift_rises_at_a_limited_rate():
    assist = FfAssist()
    first = assist.step(0.5, 1.0, 0.5, 0.0, _DT) - 0.5
    assert first == pytest.approx(CAL.ff_assist_rise_per_s * _DT)
    steps = 1
    while assist.lift < 0.5 - 1e-9:
        assist.step(0.5, 1.0, 0.5, 0.0, _DT)
        steps += 1
    assert steps * _DT == pytest.approx(0.5 / CAL.ff_assist_rise_per_s, abs=2 * _DT)


def test_the_lift_lets_go_at_once():
    assist = FfAssist()
    _settle(assist, b=0.5, ff=1.0, driver=0.5)
    assert assist.step(0.5, 0.0, 0.5, 0.0, _DT) == 0.5
    assert assist.lift == 0.0


def test_lifting_the_foot_drops_the_assist():
    assist = FfAssist()
    _settle(assist, b=0.5, ff=1.0, driver=0.5)
    assert assist.step(0.0, 1.0, 0.0, 0.0, _DT) == 0.0


def test_full_gas_overrides_the_assist():
    assert _settle(FfAssist(), b=0.5, ff=1.0, driver=0.5, gas=0.8) == 0.5


def test_never_lowers_the_brake_or_passes_the_demand():
    assist = FfAssist()
    assert assist.step(0.7, 0.4, 0.7, 0.0, _DT) == 0.7
    for driver in (0.05, 0.2, 0.4, 0.8):
        out = _settle(FfAssist(), b=driver, ff=0.6, driver=driver)
        assert driver <= out <= max(driver, 0.6) + 1e-9
