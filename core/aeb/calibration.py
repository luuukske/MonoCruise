"""AEB calibration: single source of truth for all tunable constants."""

from __future__ import annotations

from dataclasses import dataclass
import math

from core.radar.ego_path_model import EgoPathParams


@dataclass(frozen=True)
class AEBCalibration:
    # Brake / TTB
    full_brake_decel: float = 7.8
    ego_decel_frac: float = 0.9
    warn_ttb: float = 1.3
    brake_ttb: float = 0.2
    brake_release_ttb: float = 0.5
    risk_confirm_s: float = 0.05
    risk_confirm_oncoming_s: float = 0.10
    brake_response_window_s: float = 0.30
    brake_worsens_hysteresis_ms: float = 0.5

    # Geometry / corridor
    # Flush standoff vs parked trailer (2026-08-11 clearance probe).
    ego_half_width: float = 1.265
    ego_half_length: float = 3.333
    corridor_margin: float = 0.5
    # Near-parallel capsule contacts: margin * scale at parallel; see core/aeb/README.md.
    capsule_parallel_margin_scale: float = 0.3
    # Real bumper gap since ego_front_to_surface stopped adding half width (2026-10-04);
    # before that every stop ended ego_half_width + this short (README, clearance demand).
    stop_buffer: float = 0.5
    # Closing at stop_buffer_low_kmh or slower stops this short instead, linear up to
    # stop_buffer at stop_buffer_full_kmh (Lukas, 2026-11-18; README, clearance demand).
    stop_buffer_low_m: float = 0.3
    stop_buffer_low_kmh: float = 10.0
    stop_buffer_full_kmh: float = 60.0
    # Response-lag gap term (v0 * this): AEB slam build-up, the only entry margin (README §7).
    # Slams build in 0.24 s p90; trailer 0.25 touched in the TMP convoy sim (TUNING.md).
    stop_buffer_response_s: float = 0.25
    stop_buffer_response_trailer_s: float = 0.30
    # Reserve release after engagement: 0 holds it, 0.35 bleeds it off over the
    # measured build-up. Measured trade in TUNING.md; held is shipped.
    aeb_reserve_release_s: float = 0.35
    # Rejected 2026-07-19: response distance cap, threat-age tiering, engage 0.9 (README §7).
    elevation_margin: float = 5.0
    max_range: float = 200.0
    # A body this far inside ego's box is a ghost, not an obstacle (README §4).
    overlap_ghost_depth_m: float = 0.3
    # Or one clearly inside (past box slack) this long without AEB latched on it: real contact is a frame.
    overlap_ghost_contact_m: float = 0.2
    overlap_ghost_persist_s: float = 0.3
    # Traffic arcs; ego starts at its SDK rear-wheel mean, or here when unreadable.
    arc_start_pctg: float = 0.2
    collision_samples: int = 36

    # Arc horizon
    arc_horizon_min: float = 2.5
    arc_horizon_max: float = 3.0

    # Lane-frame thresholds
    lane_half_width: float = 1.95
    lane_separation: float = 3.9

    # Yaw / fwd-dot regimes
    head_on_dot: float = -0.7
    near_head_on_dot: float = -0.5
    co_directional_dot: float = 0.7
    # Target reversing faster than this: regimes use travel direction (README travel frame).
    reversing_speed_ms: float = 1.0

    # Curvature / dynamics
    turning_diverge_kappa: float = 0.007
    shared_turn_max_kappa: float = 0.05
    turn_complete_curvature_scale: float = 3.0
    evasion_g: float = 0.08 * 9.81
    evasion_g_oncoming: float = 0.13 * 9.81
    # Low-speed escape cap; 0.008 bound below 10 m/s and hid walking-pace swerves (README).
    evasion_max_dkappa: float = 0.016
    # Dead: kept for clip-metadata compatibility. Ego curvature now comes from
    # EgoPathModel (core/radar/ego_path_model.py), see core/aeb/README.md §1.
    yaw_rate_steer_gain: float = 12.0

    # Ego path: steer-led, gain learned per vehicle, grip capped (README §1).
    # Prior stays the historical value; the learner is what makes it accurate.
    ego_path_gain_prior: float = math.radians(12.0)
    ego_path_gain_learning_enabled: bool = True
    ego_path_cap_enabled: bool = True
    ego_path_meas_window_s: float = 0.13
    ego_path_learn_window_s: float = 0.25
    ego_path_learn_min_steer: float = 0.012
    ego_path_learn_max_lat_ms2: float = 3.5
    ego_path_learn_tau_s: float = 8.0
    ego_path_sat_ratio: float = 0.75
    ego_path_sat_release_ratio: float = 0.85
    ego_path_sat_min_lat_ms2: float = 4.0
    ego_path_sat_enter_s: float = 0.15
    ego_path_sat_exit_s: float = 0.20
    ego_path_sat_cap_margin: float = 0.10

    # Target path: pos slice + yaw rate blend; see core/aeb/README.md (target curvature).
    aeb_pos_history_len: int = 10
    aeb_yaw_blend: float = 0.7

    # One-Euro on blended kappa; knobs in README §7 and target-curvature section.
    aeb_kappa_one_euro_min_cutoff: float = 1.0
    aeb_kappa_one_euro_beta: float = 100.0
    aeb_kappa_one_euro_d_cutoff: float = 0.3
    aeb_kappa_one_euro_beta_turn_scale: float = 20.0

    # Co-directional diverge
    co_dir_diverge_lookahead_s: float = 0.25
    co_same_turn_lookahead_scale: float = 0.5
    # In-lane pass-through dip samples in _is_approaching; CoDirectionalDivergeFilter (README).
    diverge_dip_samples: int = 8

    # Sweep-pass / corner-entry stationary
    sweep_pass_max_target_speed: float = 1.0
    corner_entry_min_distance: float = 1.0
    # Mode B (in-lane geometric consistency): MP queue at corner entry
    corner_entry_min_road_bend: float = 0.10        # rad (~5.7°)
    corner_entry_min_lateral: float = 0.4           # m
    corner_entry_lateral_tol: float = 1.5           # m
    # Implied road curvature (bend / range) both corner-entry stages need (README).
    corner_entry_min_implied_kappa: float = 0.005

    # FF assist authority follows the driver's own pedal after the brake curve: none below
    # ff_assist_ramp_lo, all of AEB's demand from ff_assist_full_pedal (README pedal authority).
    ff_assist_ramp_lo: float = 0.03
    ff_assist_full_pedal: float = 0.40
    # Pedal per second the assist may rise by; letting go is immediate.
    ff_assist_rise_per_s: float = 2.0
    # Before engagement FF assist needs this share of effective_max (README pedal authority).
    aeb_ff_min_frac: float = 0.20

    # TurnCompletionFilter: a crosser turning at least this hard toward anti-parallel is
    # dropped when its turn-then-hold path stays this far outside the hit corridor (README).
    turn_complete_enabled: bool = True
    turn_complete_min_kappa: float = 0.008
    turn_complete_min_speed_ms: float = 2.0
    turn_complete_clear_m: float = 0.0
    # A turner at least this far off settles in the lane on its own side unless its turn
    # crosses ego's line (m, 0 off; README settle lane).
    turn_settle_lane_m: float = 3.9
    turn_settle_rigs: bool = True
    # A settling turner whose held turn crosses ego's line is dropped when a turn traffic makes
    # (up to this many times its own, sideways accel and curvature caps) clears the corridor (README).
    turn_settle_tighten_scale: float = 3.0
    turn_settle_tighten_ms2: float = 7.5
    turn_settle_tighten_max_kappa: float = 0.15
    # Kept while the measured line runs inside ego's half width closing at this rate (m/s).
    turn_settle_tighten_keep_rate_mps: float = -1.0
    # Ego turning at least this hard ends running against a straight target this far (m, 0 off)
    # off its line all the way (README ego settle).
    ego_settle_lane_m: float = 3.0
    ego_settle_min_kappa: float = 0.01
    # TightTurnFilter: ego curving this hard with the measured miss not closing (README).
    tight_turn_enabled: bool = True
    tight_turn_min_kappa: float = 0.1
    tight_turn_min_rate_mps: float = 0.0

    # BendChainFilter: stopped oncoming car whose neighbours bend their lane past ego (README).
    bend_chain_enabled: bool = True
    bend_chain_min_facing: float = 0.7
    bend_chain_min_mates: int = 3
    bend_chain_s_min_m: float = 3.0
    bend_chain_s_max_m: float = 70.0
    bend_chain_k_max: float = 0.05
    bend_chain_k_tol: float = 0.006
    bend_chain_lat_tol_m: float = 1.0
    bend_chain_max_gap_m: float = 40.0
    bend_chain_clear_m: float = 2.6
    bend_chain_max_angle_deg: float = 15.0
    # Crawl bar (m/s, 0 = parked only, deadline-held in the stage) and TMP trailer targets.
    bend_chain_max_speed_ms: float = 3.0
    bend_chain_trailer_targets: bool = True

    # BendPoseFilter: parked body turned with the bend, standing outside ego's lane on it (README).
    bend_pose_enabled: bool = True
    bend_pose_min_deg: float = 4.0
    bend_pose_max_deg: float = 30.0
    bend_pose_min_ahead_m: float = 20.0
    bend_pose_max_ahead_m: float = 100.0
    bend_pose_min_outside_m: float = 3.0
    bend_pose_max_lat_ms2: float = 6.0
    bend_pose_max_toward_ms2: float = 1.5
    bend_pose_body_tol_deg: float = 3.0
    bend_pose_body_tol_frac: float = 0.3
    bend_pose_body_min_frac: float = 0.5
    bend_pose_bend_blend: float = 0.5
    bend_pose_parked_tol_frac: float = 0.3
    bend_pose_mover_min_speed_ms: float = 4.0
    bend_pose_mover_min_ahead_m: float = 10.0
    bend_pose_mover_window_m: float = 40.0
    bend_pose_mover_min_deg: float = 2.0

    # TmpCrossTrafficFilter straight-snapshot center hit threshold (README TmpCrossTrafficFilter).
    tmp_cross_center_hit_dist: float = 2.5

    # Perpendicular halo: |sin(yaw diff)| * (base + speed * this). Radial is separate.
    cross_zone_base: float = 1.0
    cross_zone_speed: float = 0.3
    cross_zone_radial: float = 0.7

    # OutOfLaneParallelFilter horizon lane scan count; see README OutOfLaneParallelFilter.
    out_of_lane_scan_samples: int = 10
    # Mover a lane or more over at road speed: believe its arc only this far ahead (s, None off),
    # shorter from far_d, curvature capped at max_lat (README OutOfLaneParallelFilter, mover scan).
    out_of_lane_mover_scan_s: float | None = 1.5
    out_of_lane_mover_scan_min_d_m: float = 3.9
    out_of_lane_mover_scan_min_kmh: float = 40.0
    out_of_lane_mover_far_scan_s: float | None = 1.0
    out_of_lane_mover_far_d_m: float = 7.0
    out_of_lane_mover_far_max_closing_ms: float = 5.0
    out_of_lane_mover_max_lat_ms2: float | None = 3.0
    # The scan outranks the follow flag and the LOS keep for a fast, aligned mover a lane over.
    out_of_lane_mover_follow_scan: bool = True
    out_of_lane_mover_los_scan: bool = True
    out_of_lane_mover_bypass_min_kmh: float = 30.0
    out_of_lane_mover_bypass_min_dot: float = 0.85
    # A moving co-directional body in a confirmed crash this far ahead (m, 0 off) and to the side
    # (1.5 lanes) is never dropped as out of lane or steerable round (README Crash beside ego).
    crash_keep_range_m: float = 40.0
    crash_keep_lat_m: float = 5.85
    # Keep a body beside ego whose measured miss is under this (m, 0 off), not opening,
    # inside the range (README OutOfLaneParallelFilter, LOS keep).
    out_of_lane_los_keep_m: float = 1.95
    out_of_lane_los_keep_rate_mps: float = 0.0
    out_of_lane_los_keep_range_m: float = 20.0
    out_of_lane_los_keep_min_lat_m: float = 2.2
    # Stationary angled adjacent: shallow graze (min d_abs) with far end out of lane.
    stationary_ool_graze_min_m: float = 0.90
    stationary_ool_graze_max_m: float = 1.50
    stationary_ool_span_scale: float = 1.5

    # Oncoming evasion kappa scaling
    opposite_lane_kappa_scale: float = 2.0
    # OppositeLaneFilter body-separation fast path: the measured miss must also
    # clear this multiple of the body bar. 0 trusts pose alone (README).
    oncoming_body_sep_miss_scale: float = 0.25
    # The measured line bent by both turns joins the oncoming tests (README, bend miss):
    # either line clear agrees with body-sep, both inside are needed to release a drop.
    los_bend_miss_enabled: bool = True
    los_bend_horizon_s: float = 6.0
    los_bend_min_kappa: float = 0.004
    los_bend_max_kappa: float = 0.015
    # Ego's curvature must hold within this over the LOS window: a swerve is no bend.
    los_bend_steady_kappa: float = 0.003
    # Turn-into-path: CBDR miss closing this fast (m/s) with ego turning skips
    # OppositeLane body-sep / Fix B (README turn-into-path). e0fd ~ -5.6 m/s.
    oncoming_closing_dmiss_rate_mps: float = -1.5
    # Straight-frame |lat| must collapse under this (m) with the miss-rate gate.
    # 0.85 recovers e0fd; 7c635440 id162 ~0.72 stays TN via remaining evasion.
    oncoming_closing_lat_m: float = 0.85
    # Closing skip requires arc inflation vs |lat|; kills false closing on
    # adjacent head-on (6a35 engage d_abs/|lat|~9.3) while e0fd (~30) still skips.
    oncoming_closing_dabs_lat_ratio: float = 10.0
    # Shared bend: target kappa this fraction of ego's means it tracks the same
    # road, so |lat| grazing the nose is a pass (7d76 0.73-0.97, e0fd 0.00-0.04).
    oncoming_shared_bend_ratio: float = 0.5
    # Soft pose clearance under clear_bar for OppositeLane body-sep (m).
    # 0.80 locks 887 engage (d_abs 1.58 vs clear ~2.32) and 280 (1.8 vs ~2.31).
    oncoming_body_sep_soft_m: float = 0.80
    # Fail-closed max-g refuse: Opp arm 7 m (opp_fast 4.5 @ ≥60 km/h); TmpCross 3 m.
    # opp_fast is provisional n=1 (0af8); see TUNING.md / cards/0af8aedb_recovery.md.
    max_evasion_lat_g: float = 0.35 * 9.81
    max_evasion_min_lat_m: float = 7.0
    max_evasion_min_lat_m_opp_fast: float = 4.5
    max_evasion_opp_fast_kmh: float = 60.0
    max_evasion_min_lat_m_tmp_cross: float = 3.0
    # TmpCross: pass when body already in ego lane band. Off: +FP without new FN win
    # once max_evasion recovers cca/e09.
    tmp_cross_in_corridor_pass: bool = False
    # TmpCross keeps a real crosser whose measured miss is under this (m, 0 off) and closing
    # at oncoming_closing_dmiss_rate_mps; wider bar for straight snapshots (README, LOS keep).
    tmp_cross_los_keep_m: float = 1.5
    tmp_cross_los_keep_straight_m: float = 2.5
    tmp_cross_los_keep_range_m: float = 28.0
    tmp_cross_los_keep_min_fwd_dot: float = -0.9
    tmp_cross_los_keep_min_speed_ms: float = 6.0

    # Fix A: near-head-on cross-zone reduction
    near_head_on_cross_scale: float = 0.3
    near_head_on_lateral_min: float = 3.0

    # Continuous-decel AEB (rate-limit, deadband, slope-aware engagement)
    aeb_target_deadband_ms2: float = 0.4
    aeb_target_refresh_min_s: float = 0.20
    aeb_target_rate_ms3: float = 8.0
    # While engaged the pedal controller tracks this target, so a slow software ramp
    # only delays the bite; the plant's own 0.15 s lag is the real jerk limit.
    aeb_target_rate_engaged_ms3: float = 30.0
    # Also how hard AEB brakes: demand is tracked to the stop buffer. 0.50 felt slow (README).
    aeb_engage_frac: float = 0.85
    # Graded hedge skip for aligned in-lane traffic; 0.85 in-game trial from
    # 2026-08-11 equals aeb_engage_frac, so grading is flat (README, TUNING.md).
    aeb_engage_frac_certain: float = 0.85
    aeb_disarm_frac: float = 0.45
    # Geometry latch while colliding unbraked ttc inside window (anti-pumping; README).
    disarm_hold_ttc_s: float = 3.0
    # The brake hold after a disengage lasts this times the engagement's length (at least the floor),
    # never past the 0.3 s state hold; None keeps the fixed hold (README release hold).
    aeb_release_hold_ratio: float | None = 0.0
    aeb_release_hold_min_s: float = 0.0
    # Two-stage entry: an engagement not on certain in-lane geometry, a latched or a crashed target
    # brakes at this share of capability for its first aeb_soft_stage_s; 0 s is off (README).
    aeb_soft_stage_s: float = 0.1
    aeb_soft_stage_frac: float = 0.3
    # Engagement ends after this long at standstill: braking cannot change a stopped ego's fate.
    aeb_standstill_release_kmh: float = 0.5
    aeb_standstill_release_s: float = 0.5
    # Must equal aeb_engage_frac (pinned in tests/aeb/test_confirm.py).
    aeb_warn_near_full_frac: float = 0.85
    brake_actuator_lag_s: float = 0.10
    # New engagements only fire when |ego_speed| is above this threshold.
    aeb_min_engage_speed_kmh: float = 5.0
    # Comfort floor on |v_ego - v_target|: a target closing slower than this
    # is barred from engagement entry (README closing-speed floor).
    aeb_min_closing_ms: float = 1.0
    # Trailers are ignored below this |ego_speed|: coupling and uncoupling
    # drive the truck under one on purpose (README low-speed trailer ignore).
    trailer_ignore_below_kmh: float = 20.0
    # Tiered engage confirm windows; brake-TTB slam exempt (README continuous-decel).
    aeb_engage_confirm_s: float = 0.06
    aeb_engage_confirm_oblique_s: float = 0.60
    aeb_certain_fwd_dot: float = 0.94
    # Oblique warn must lead oblique engage by >= 0.1 s (README warn persistence).
    # 0.60 / 0.50 since 2026-11-30: a driver's reaction (README tiered entry).
    aeb_warn_confirm_oblique_s: float = 0.50
    # Fully engage-vetoed out-of-lane sets warn only after this occupancy window.
    # Latency, never silence: a persisting course still warns (README).
    aeb_warn_confirm_vetoed_s: float = 1.00
    # Demand bar for warn_by_decel. 0.50 beeped before drivers start braking for
    # stopped traffic; the measured trade is in TUNING.md.
    aeb_warn_frac: float = 0.60
    # Evidence-class warn windows: oncoming sets and sets a full lane off the
    # ego arc are the two phantom-beep classes (README warn persistence).
    aeb_warn_confirm_oncoming_s: float = 2.00
    # Clear threat (README warn classes): ego arc and measured CBDR line both put it within
    # aeb_warn_clear_band_m of ego's path for aeb_warn_clear_hold_s, driving ego's way or stopped.
    aeb_warn_clear_class: bool = True
    aeb_warn_clear_band_m: float = 1.0
    aeb_warn_clear_hold_s: float = 0.50
    # A clear threat warns once AEB would have to brake this much later; 0 disables.
    # 1.1 leaves a full second after the two-tick warn confirm.
    aeb_warn_lead_s: float = 1.1
    # Near threat (README warn classes): a stopped aligned non-TMP body in a wider band,
    # on a near-straight path within range. 0 band disables.
    aeb_warn_near_band_m: float = 2.5
    aeb_warn_near_hold_s: float = 0.2
    aeb_warn_near_lead_s: float = 0.4
    aeb_warn_near_max_kappa: float = 0.005
    aeb_warn_near_max_range_m: float = 70.0
    # Every other colliding non-crosser warns once AEB would have to brake this much
    # later, through the usual confirm and class windows; 0 disables.
    aeb_warn_other_lead_s: float = 0.4
    # Moving crossers (|fwd_dot| under the dot) warn only with the brake: last-second turns.
    aeb_warn_crossers_with_brake: bool = True
    aeb_warn_crosser_dot: float = 0.5
    aeb_warn_confirm_wide_lat_s: float = 0.60
    aeb_warn_wide_lat_m: float = 4.0
    # Wide class survives this much lapse, so a target closing under the bar
    # cannot buy back the instant warn. Bridges a dropout, not a re-approach.
    aeb_warn_wide_lat_sticky_s: float = 0.20
    # Even certain geometry must show this much raw warn before the instant
    # bypass fires; kills single-frame demand spikes the state hold stretches.
    aeb_warn_instant_min_s: float = 0.05
    # The TTB-slam warn shortcut assumes an in-path target; a set this far off
    # the arc must still clear the wide-lateral window.
    aeb_warn_ttb_needs_narrow: bool = True
    # No genuine corpus warn opens beyond 80 m; a beep that far out is noise.
    aeb_warn_max_range_m: float = 90.0

    # OccupancyConfirm lapse tolerance; shared by risk/engage/warn (README).
    aeb_confirm_occupancy: float = 0.6
    aeb_confirm_max_gap_frames: int = 2

    # CBDR LOS veto on engagement entry only; crash-confirmed ids exempt (README LOS veto).
    los_veto_enabled: bool = True
    los_veto_window_s: float = 0.6
    los_veto_min_samples: int = 12
    los_veto_min_range_m: float = 25.0
    los_veto_miss_dist_m: float = 6.0
    # Head-on branch: antiparallel pairs clear each other on measured lateral
    # gap alone, so the miss bar drops to body clearance (README LOS veto).
    los_veto_headon_miss_dist_m: float = 2.8
    los_veto_headon_min_range_m: float = 20.0
    # Straight-line CBDR is void for a manoeuvring target; kappa is only
    # trustworthy above this speed (kappa = yaw_rate / v blows up near zero).
    los_veto_headon_max_kappa: float = 0.05
    los_veto_headon_min_speed_ms: float = 5.0

    # Engagement-entry vetoes for hits that rest on unsupportable extrapolation
    # (README engagement-entry vetoes). Warn and FF assist are untouched.
    extrap_veto_enabled: bool = True
    turn_veto_min_kappa: float = 0.010
    turn_veto_min_ttc_s: float = 1.2
    # 6 m/s closing must stay unvetoed (test_codir_veto_is_a_band_around_matched_speed).
    codir_adjacent_veto_axial_ms: float = 2.0
    codir_adjacent_veto_miss_m: float = 1.5
    # Range past which an unseen bend moves a non-co-directional target by more
    # than a lane, so its lane stops being evidence (README lane confidence).
    lane_confidence_range_m: float = 30.0

    # A stationary body may be dropped on a guess about ego's path only until
    # braking alone could no longer stop short of it (README avoidability gate).
    avoidability_gate_enabled: bool = True
    # Oncoming drifting in on OppositeLaneFilter (README avoidability gate, oncoming scope).
    avoidability_gate_oncoming: bool = True
    oncoming_gate_dmiss_rate_mps: float = -1.0
    # Wider scope (m, 0 keeps ego's half width) at its own rate inside the range (the base
    # rate past it), ego speed, and (False) a car off the opposite lane (README).
    oncoming_gate_wide_m: float = 2.4
    oncoming_gate_wide_rate_mps: float = -0.25
    oncoming_gate_wide_min_speed_ms: float = 14.0
    oncoming_gate_wide_opposite_lane: bool = False
    oncoming_gate_wide_range_m: float = 45.0
    # A parallel oncoming car (fwd_dot at most -this) this far (m, 0 off) off ego's line and
    # circle: its pose outranks the measured line (README OppositeLaneFilter, oncoming pose).
    oncoming_pose_led_m: float = 4.5
    oncoming_pose_min_dot: float = 0.95
    # On ego's turning circle: against its tangent within this (deg, 0 off; README oncoming pose).
    oncoming_pose_bend_deg: float = 12.0
    oncoming_pose_bend_min_kappa: float = 0.002
    # TMP car coming at ego on TmpCrossTrafficFilter: a crosser down to this fwd_dot, a head-on car
    # only within this many metres of ego's path (README avoidability gate, TMP crossing scope).
    avoidability_gate_tmp_cross: bool = True
    tmp_cross_gate_min_fwd_dot: float = -0.9
    tmp_cross_gate_head_on_lat_m: float = 0.5
    # A released crosser whose measured line is within this of ego's centre engages after this
    # confirm instead of the oblique one (None: oblique; README TMP crossing scope).
    tmp_cross_gate_confirm_s: float | None = 0.20
    tmp_cross_gate_confirm_miss_m: float = 0.3

    # Slow TMP crosser past the braking deadline that ego hits whether it brakes or
    # accelerates this hard: never dropped, and engages after this confirm (README Trapped crosser).
    trapped_crosser_enabled: bool = True
    trapped_crosser_max_speed_ms: float = 6.0
    trapped_crosser_range_m: float = 60.0
    trapped_crosser_brake_ms2: float = 4.0
    trapped_crosser_accel_ms2: float = 2.0
    trapped_crosser_horizon_s: float = 2.5
    trapped_crosser_confirm_s: float = 0.20

    # A mover beside ego's path is no threat while this much sideways accel still keeps it there
    # (README Adjacent settle), unless ego closes on it this fast and it is near certain to hit.
    adjacent_settle_enabled: bool = True
    adjacent_settle_ms2: float = 4.0
    adjacent_settle_min_dot: float = 0.7
    adjacent_settle_min_speed_ms: float = 1.0
    adjacent_settle_slower_ms: float = 1.5
    adjacent_settle_slower_ms2: float = 3.0
    adjacent_settle_crawl_ms: float = 4.0
    adjacent_settle_enter_s: float = 2.5
    adjacent_settle_min_rate_ms: float = 0.6
    adjacent_settle_miss_m: float = 2.7

    # Clearance-based required decel (README continuous-decel). False restores
    # the pre-clearance relative-frame path and is how the corpus is A/B'd.
    clearance_required_enabled: bool = True
    clearance_horizon_s: float = 5.0
    clearance_samples: int = 24
    clearance_far_samples: int = 8
    clearance_refine_steps: int = 4
    # Margin past the frame a crosser vacates the corridor on, so ego does not
    # arrive on its tail. Only applies when occupancy ends inside the window.
    clearance_clear_margin_s: float = 0.30

    # Follow-threat: kinematic hold + lane/converge gate; README follow-threat section.
    follow_threat_window_s: float = 0.6
    follow_threat_min_span_s: float = 0.45
    follow_threat_min_samples: int = 8
    follow_threat_min_decel_ms2: float = 0.8
    follow_threat_min_closing_ms: float = 0.5
    follow_threat_min_lat_converge_ms: float = 0.3
    # Sweep-past on a bend collapses d_abs at 15-25 m/s (8e213c9e); a cut-in stays ~2-7.
    follow_threat_max_lat_converge_ms: float = 10.0
    follow_threat_hold_s: float = 2.0
    follow_threat_max_range_m: float = 80.0
    # At or below this ego speed a flagged lead skips EgoEvasionFilter (README follow-threat).
    follow_threat_evasion_exempt_kmh: float = 50.0

    # Latched ids: filter bypass only, never a brake hold (README latched-threat).
    # Kept while ahead within the steer-in band, for at most latched_max_s past the last hit.
    latched_scope_release_s: float = 0.5
    latched_steer_in_half_width_m: float = 5.5
    latched_max_s: float = 2.0

    # Ego's road path, for targets only the road puts in its lane (README "Road-bent
    # trajectories"). Blends into the lane over ramp_s; corners past max_lat are ignored.
    road_bend_enabled: bool = True
    road_bend_targets: bool = True
    road_bend_share: float = 1.0
    road_bend_ramp_s: float = 1.0
    road_bend_max_lat_ms2: float = 25.0

    # Learned paths (README "Learned paths"): the scene lookahead's ego path in the road path's
    # slot, and its shape for up to learned_target_max movers changing lanes alongside ego.
    learned_path_enabled: bool = True
    # Off: on the map corpus it lost 68ca7d28 and 2d4d8028 (sev 5) for 7 false-brake clips.
    learned_target_paths: bool = False
    learned_target_max: int = 2
    learned_target_lat_ms: float = 0.5
    learned_target_toward_max_ms: float = 1.0
    learned_target_hold_s: float = 1.0
    learned_target_max_angle_deg: float = 30.0
    learned_target_ahead_m: float = 100.0
    learned_target_behind_m: float = 20.0
    learned_target_side_m: float = 12.0

    # Lane track (README): a body held on ego's own track along its map lane is kept where a
    # stage would drop it as oncoming in its lane or parked off ego's path. No map, no effect.
    lane_track_enabled: bool = True
    lane_track_oncoming: bool = True
    lane_track_stationary: bool = True
    lane_track_max_offset_m: float = 2.5
    lane_track_max_heading_deg: float = 20.0
    lane_track_overlap_m: float = 0.3
    lane_track_hold_s: float = 0.25
    lane_track_min_along: float = 0.9
    lane_track_range_m: float = 150.0
    # Body held on ego's track with its centreline this close, near, ego calm: no LOS veto (README).
    lane_track_dead_m: float = 1.0
    lane_track_los: bool = True
    lane_track_los_range_m: float = 50.0
    lane_track_los_max_drift_ms: float = 0.6
    lane_track_los_max_offset_m: float = 1.0
    # Lane clear and lane keep trust ego to follow its lane only through bends that need no
    # more lateral accel than this at ego's speed (README). Must stay under 10 (R 60 at 90 km/h).
    lane_follow_max_lat_ms2: float = 9.9
    # Lane clear (README): a parked body the map holds clear of ego's own track, with ego centred
    # and calm in its lane, stays out-of-lane through a sweep of ego's arc. On since 2026-11-18.
    lane_clear_stationary: bool = True
    lane_clear_max_offset_m: float = 0.8
    lane_clear_max_drift_ms: float = 0.3
    # Drift to the bar (README, on since 2026-11-25): faster drift that leaves ego in the offset bar counts.
    lane_clear_drift_to_arrival: bool = True
    lane_clear_min_free_m: float = 1.3
    lane_clear_arrival_free_m: float = 0.5
    lane_clear_drift_horizon_s: float = 1.5
    lane_clear_hold_s: float = 0.15
    # Lane change clear (README): ego moving across toward a neighbour lane, a parked body clear
    # of both lanes stays out of lane until ego could no longer settle in the new one.
    lane_change_clear: bool = True
    lane_change_min_drift_ms: float = 0.2
    lane_change_max_heading_deg: float = 10.0
    lane_change_settle_ms2: float = 1.0
    lane_change_overshoot_m: float = 0.5
    lane_change_min_free_m: float = 1.0
    lane_change_lane_min_m: float = 2.5
    lane_change_lane_max_m: float = 7.0
    # Frame handover (README): settling in the lane ego moved onto needs no slowing yet.
    lane_change_handover_carry: bool = True
    # Swing-back (README): the lane turning away from the side ego leaves is not ego swinging back.
    lane_change_excuse_lane_turn: bool = True
    # Lane join (README): a mover heading for the lane beside ego's, able to stop on its centre
    # at this lateral decel and moving across slower than this, is not braked for.
    lane_join_enabled: bool = True
    lane_join_max_settle_ms2: float = 2.0
    lane_join_max_rate_ms: float = 3.5
    # Its body must be able to stop this far short of ego's (lane keep's calm room).
    lane_join_clear_m: float = 1.0
    lane_join_hold_s: float = 0.25
    # Only a body whose centre sat beyond the next lane's far edge within this time.
    lane_join_from_s: float = 3.0
    # Ego keeps its own lane below this drift (m/s); above it, the lane its lane change settles in.
    lane_join_change_drift_ms: float = 0.5
    # A body still pushing toward ego is judged where that push leaves it this much later (s, 0 off).
    lane_join_accel_lead_s: float = 0.0
    # Rate and push now from a quadratic fit (True) or the window's mean rate and no push.
    lane_join_rate_now: bool = True
    # Ego's lane change must still settle at this lateral decel, this far past its lane's centre.
    lane_join_ego_settle_ms2: float = 3.0
    lane_join_ego_overshoot_m: float = 1.0
    # Within this of that centre (m) and still pushing toward it past this (m/s^2), ego swerves on.
    lane_join_ego_push_m: float = 1.0
    lane_join_ego_push_ms2: float = 1.5
    # A body crossing steeper than this (speed across over speed along) or braking harder (m/s^2).
    lane_join_max_cross_ratio: float = 0.25
    lane_join_max_brake_ms2: float = 3.0
    # A lane join verdict rides through frames with no lane frame for up to this long (s).
    lane_join_gap_s: float = 0.25
    lane_join_fit_s: float = 0.4
    lane_join_min_speed_ms: float = 5.0
    lane_join_min_along: float = 0.9
    lane_join_range_m: float = 150.0
    # A stopped body cuts nothing in: the map's lane clear outranks the follow-threat flag.
    lane_clear_over_follow: bool = True
    # Lane keep: a mover on its own map lane, clear of ego's track along it, is no threat (README).
    lane_keep_enabled: bool = True
    lane_keep_max_ego_offset_m: float = 0.8
    lane_keep_max_ego_heading_deg: float = 20.0
    lane_keep_max_offset_m: float = 1.2
    lane_keep_max_heading_deg: float = 8.0
    lane_keep_min_free_m: float = 1.3
    # A mover not turning toward ego beyond its lane's own turn needs only this much (README).
    lane_keep_calm_free_m: float = 1.0
    lane_keep_horizon_s: float = 1.5
    lane_keep_route_s: float = 3.0
    lane_keep_route_min_m: float = 20.0
    lane_keep_heading_slack_deg: float = 1.0
    lane_keep_own_turn_credit: bool = False
    lane_keep_follow_s: float = 1.0
    lane_keep_follow_min_m: float = 10.0
    lane_keep_follow_tol_ms2: float = 0.5
    lane_keep_turn_in_drift_ms: float = 0.3
    lane_keep_swerve_ms2: float = 4.0
    lane_keep_min_speed_ms: float = 5.0
    lane_keep_follow_branch: bool = True
    lane_keep_all_branches: bool = True
    # Lane return (README): a mover turning back to its lane with the measured miss opening
    # gets its turn away counted, against a smaller margin.
    lane_return_enabled: bool = True
    lane_return_min_free_m: float = 1.2
    # A body the map holds on ego's own track counts as in ego's lane for the engage grade.
    lane_track_certain: bool = True
    # Target follow (README): a mover following its own map lane is judged on the road
    # path's prediction of it, joined to its lane over a short ramp.
    target_follow_enabled: bool = True
    # Oncoming movers keeping their own map lane are judged too (README target follow, oncoming).
    target_follow_oncoming: bool = True
    target_follow_max_offset_m: float = 1.2
    target_follow_max_heading_deg: float = 8.0
    target_follow_heading_lead_s: float = 0.5
    target_follow_max_lat_rate_ms: float = 1.0
    target_follow_max_ego_drift_ms: float = 0.3
    target_follow_max_ego_away_m: float = 0.8
    target_follow_hold_s: float = 0.25
    target_follow_tol_ms2: float = 0.5
    target_follow_ramp_s: float = 0.5
    target_follow_ramp_min_m: float = 5.0
    target_follow_clear_m: float = 0.0
    target_follow_max_branches: int = 12
    target_follow_max_lat_ms2: float = 10.0


DEFAULT = AEBCalibration()


def ego_path_params(cal: AEBCalibration = DEFAULT) -> EgoPathParams:
    """EgoPathModel tunables from the calibration AEB is running."""
    return EgoPathParams(
        gain_prior=cal.ego_path_gain_prior,
        learn_enabled=cal.ego_path_gain_learning_enabled,
        cap_enabled=cal.ego_path_cap_enabled,
        meas_window_s=cal.ego_path_meas_window_s,
        learn_window_s=cal.ego_path_learn_window_s,
        learn_min_steer=cal.ego_path_learn_min_steer,
        learn_max_lat_ms2=cal.ego_path_learn_max_lat_ms2,
        learn_tau_s=cal.ego_path_learn_tau_s,
        sat_ratio=cal.ego_path_sat_ratio,
        sat_release_ratio=cal.ego_path_sat_release_ratio,
        sat_min_lat_ms2=cal.ego_path_sat_min_lat_ms2,
        sat_enter_s=cal.ego_path_sat_enter_s,
        sat_exit_s=cal.ego_path_sat_exit_s,
        sat_cap_margin=cal.ego_path_sat_cap_margin,
    )

