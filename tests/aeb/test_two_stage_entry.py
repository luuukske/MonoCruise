"""Two-stage entry: an uncertain engagement brakes soft for its first 0.1 s (README two-stage entry).

Certain in-lane geometry, a latched target and a crashed one brake in full at once. Everything
else starts at ``aeb_soft_stage_frac`` of capability for ``aeb_soft_stage_s``, capping the target,
the FF floor and the published demand, then the unclipped target and full demand take over. The stop sim pins the
budget: 0.1 s at 30 % still stops every rig at p90 brake build-up, 0.3 s does not.
"""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from core.aeb.calibration import DEFAULT as CAL
from core.aeb.clearance import stop_buffer_m
from core.aeb.clip_eval import run_headless
from core.sending_thread.thread import _AEB_MEAS_TAU_S, AEBDecelController
from tests.aeb import test_stop_distance_envelope as env
from tests.aeb.test_release_hold import _blip_clip

_OFF = replace(CAL, aeb_soft_stage_s=0.0)


def _brake_ticks(ticks):
    return [t for t in ticks if t.aeb_brake]


def test_certain_in_lane_geometry_brakes_in_full_at_once():
    clip = _blip_clip(ego_ms=20.0, gap_m=12.0, on_from=60, on_frames=20)
    on, off = _brake_ticks(run_headless(clip, warm=False)), _brake_ticks(run_headless(clip, cal=_OFF, warm=False))
    assert on, "the stopped car dead ahead must brake"
    assert [(t.t_rel, t.target_decel_ms2) for t in on] == [(t.t_rel, t.target_decel_ms2) for t in off]


def test_a_crosser_starts_soft_then_brakes_in_full():
    clip = _blip_clip(ego_ms=20.0, gap_m=14.0, on_from=60, on_frames=20, x0=-6.0, yaw_deg=-90.0, speed=6.0)
    on, off = _brake_ticks(run_headless(clip, warm=False)), _brake_ticks(run_headless(clip, cal=_OFF, warm=False))
    assert on and off and on[0].t_rel == off[0].t_rel, "the onset itself must not move"
    cap = off[0].target_decel_ms2 / CAL.ego_decel_frac
    soft = [t for t in on if t.t_rel - on[0].t_rel < CAL.aeb_soft_stage_s - 1e-6]
    assert len(soft) >= 2
    for t in soft:
        assert t.target_decel_ms2 <= CAL.aeb_soft_stage_frac * cap + 1e-6
        assert t.required_decel_ms2 <= CAL.aeb_soft_stage_frac * cap + 1e-6, "demand must be capped too"
    after = [t for t in on if t.t_rel - on[0].t_rel >= CAL.aeb_soft_stage_s - 1e-6]
    assert after and after[0].required_decel_ms2 > cap, "full demand returns after the soft stage"


def _stop(v0_kmh: float, capacity: float, trailer: bool, soft_s: float, tau: float) -> float:
    """Envelope stop with the soft stage on the published outputs; residual gap in metres."""
    pad = CAL.stop_buffer_response_trailer_s if trailer else CAL.stop_buffer_response_s
    plant, ctrl = env._Plant(capacity, tau), AEBDecelController()
    eff_max = CAL.ego_decel_frac * capacity
    v, gap, measured, now = v0_kmh / 3.6, 500.0, 0.0, 0.0
    engaged, t_eng, published, last_change = False, 0.0, 0.0, -1e9
    reserve, buffer = env._Reserve(None, 0.0, engaged=False), None
    while now < 90.0 and gap > 0.0:
        required = env.required_against_stationary(gap, v, CAL, pad, reserve.released(now, CAL), buffer)
        if not engaged and required >= CAL.aeb_engage_frac * capacity:
            engaged, t_eng = True, now
            reserve, buffer = env._Reserve(pad * v, now), stop_buffer_m(v, CAL)
        soft = engaged and now - t_eng < soft_s
        cap = CAL.aeb_soft_stage_frac * capacity if soft else math.inf
        target_raw = max(0.0, min(required, eff_max)) if engaged else 0.0
        if published <= 1e-6 and target_raw > 0.0:
            published, last_change = target_raw, now
        elif not (abs(target_raw - published) < CAL.aeb_target_deadband_ms2
                  and now - last_change < CAL.aeb_target_refresh_min_s):
            slew = CAL.aeb_target_rate_engaged_ms3 * env.DT
            published = max(0.0, published + max(-slew, min(slew, target_raw - published)))
            last_change = now
        ctrl.update_active(engaged)
        pedal = ctrl.step(
            target_decel_ms2=min(published, cap),
            floor_decel_ms2=min(required, eff_max, cap) if engaged else 0.0,
            demand_decel_ms2=min(required, cap) if engaged else 0.0,
            measured_decel_ms2=measured, max_brake_ms2=capacity,
            ff_pedal_fn=env._pedal_from_decel, decel_from_pedal_fn=env._decel_from_pedal,
            has_trailer=trailer, now=now, dt=env.DT,
        )
        ctrl.note_applied_pedal(pedal, now)
        decel = plant.step(pedal, now)
        measured += (1.0 - math.exp(-env.DT / _AEB_MEAS_TAU_S)) * (decel - measured)
        v = max(0.0, v - decel * env.DT)
        gap -= v * env.DT
        now += env.DT
        if v <= 1e-3:
            break
    return gap


@pytest.mark.parametrize("label,capacity,trailer", env.RIGS)
@pytest.mark.parametrize("v0", (30, 50, 80, 100, 120))
def test_a_real_stop_through_the_soft_stage_still_stops_at_p90_build_up(label, capacity, trailer, v0):
    gap = _stop(v0, capacity, trailer, CAL.aeb_soft_stage_s, env.PLANT_TAU_P90)
    assert gap > 0.0, f"{label} at {v0} km/h collided through the soft stage ({gap:.2f} m)"


def test_the_soft_stage_has_no_room_to_grow():
    """0.3 s at 30 % hits the obstacle at p90 build-up: the stage stays near 0.1 s."""
    gaps = [_stop(v0, cap, trl, 0.3, env.PLANT_TAU_P90) for _, cap, trl in env.RIGS for v0 in (30, 50)]
    assert min(gaps) < 0.0
