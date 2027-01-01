# AEB calibration reference

> Lookup table for `AEBCalibration`. Pipeline architecture, filter behaviour and
> engagement rationale stay in `core/aeb/README.md`.

## Constants

All constants live in `AEBCalibration` (frozen dataclass, `core/aeb/calibration.py`).
`DEFAULT = AEBCalibration()` is the production singleton. Tests can pass a modified
instance to `build_pipeline(cal)` or `evaluate_frame(frame, cal)`.

| Constant | Default | Role |
|----------|---------|------|
| `full_brake_decel` | 7.8 m/s² | Full brake deceleration |
| `aeb_reserve_release_s` | 0.35 | How fast the build-up reserve latched at engagement bleeds off. **0 holds it for the event**, which is what removes the fade: on clip e9fb04c9 the command fell 10.68 to 0.41 m/s² across 2.4 s with the warn still sounding, because a reserve recomputed from live `v_closing` hands its metres back as ego slows. Held, the command holds, the event is 0.7-0.9 s shorter and the residual gap grows from 3.1 m to 5.0 m at 100 km/h. **The cost is headroom**: the command then sits at the cap for ~80% of the event, so a lead that suddenly brakes harder gets no increase, AEB is already at maximum. Setting 0.35 (the measured build-up) frees that headroom and answers a lead step in 0.16 s, but spends the whole margin: the p90-lag stop lands on the obstacle (−0.02 m) and so does the loaded double against its measured 4% model over-read. Paying for it with a larger `stop_buffer` was tried at 2.5 m and rejected: it re-introduces braking while creeping up to a stopped queue (parked in `_soft_crawl_rear_end_should_not_engage_without_slam`). Partial release does not reconcile them either, the two requirements have no overlap: responsiveness needs ≥0.75 of the reserve gone, the over-read case needs ≤0.5. That conflict is set by the engage bar, not by this knob |
| `aeb_engage_frac` | 0.85 | Fraction of `capability_decel` (not `effective_max`) at which a new engagement fires. Since the demand is tracked to the stop buffer, this is also how hard AEB brakes. Lukas asked for 90% of the truck on 2026-10-06, confirmed it in game the same evening, and set 0.85 for margin: on the stop sim it engages 2-3.5 m further out at 100-120 km/h and still ends on the buffer, and it leaves room for a truck braking up to ~10% weaker than believed. A 0.50 bar shipped in 1.1.2-preview.1 after a corpus reprice (the corpus cannot score timing) and was reverted the same day: it held about half the truck, 6 m/s² on a trailer rig that stops at 14. On today's stop sim (slam-fitted plant, bumper fixed, `stop_buffer` 0.5) every rig at 40-120 km/h ends 0.50 m or more short at p90 build-up; the older numbers below predate both. Re-swept on the stop simulator after the base change: 0.85 is the knee. 0.90 leaves 0.07 m of residual at p90 brake lag and 0.95 collides, while 0.80 costs 2.2 m of trigger distance to buy 0.3 m of margin. The corpus sensitivity table under "Geometry-graded engage fraction" was priced against `effective_max` and no longer applies to these numbers |
| `ego_decel_frac` | 0.9 | Tracking headroom on the **command** only. It is not part of the entry bar: `engage_threshold` and `aeb_warn_near_full_frac` run off `capability_decel` (`capacity − downhill`), while the target cap, `aeb_disarm_frac` and `aeb_warn_frac` run off `effective_max`. Folding it into entry made the real bar 0.765 of capacity and pushed the 100 km/h engage point 3.7 m further out on a 13.89 m/s² double |
| `warn_ttb` | 1.3 s | WARN threshold |
| `brake_ttb` | 0.2 s | BRAKE threshold |
| `stop_buffer` | 0.5 m | Gap the clearance demand plans to stop short by. Was 0.7 while ego's body was the reference rig's for every truck; lowered once the SDK wheels size the body (`core/radar/README.md` §17, confirmed in game 2026-10-04). Closed-loop stop sim (`tests/aeb/test_stop_distance_envelope.py`, 4 rigs x 5 speeds), shipped release, median / worst residual: median lag +0.07 / -0.04 -> -0.01 / -0.03 m, p90 lag -0.01 / -0.03 -> -0.02 / -0.06 m. The released reserve already spends most of the buffer, so the sim moves far less than 0.2 m. Since 2026-11-18 this is the buffer from 60 km/h of closing up: `stop_buffer_low_m` below |
| `stop_buffer_low_m` | 0.3 m | Stop buffer at `stop_buffer_low_kmh` (10) of closing or less, linear up to `stop_buffer` at `stop_buffer_full_kmh` (60); latched at engagement (README, clearance demand). Lukas, 2026-11-18. Stop sim: 60 and 90 km/h unchanged, 25 to 40 km/h stops end 0.08 to 0.14 m nearer and engage 0.1 to 0.17 m later. Equal to `stop_buffer` restores the flat buffer |
| `ego_half_width` | 1.265 m | Ego arc corridor half-width (flush trailer standoff 2026-08-11). Fitted on `vehicle.volvo.fh_2024` 6x4; live sessions now size every truck from its SDK wheels with this as the reference, and use it only when the layout is unreadable (`core/radar/README.md` §17) |
| `ego_half_length` | 3.333 m | Ego capsule half-length (flush trailer standoff 2026-08-11; body extents via `capsule_extents`; collision segments are cap-aligned: extents minus half_width, see `core/radar/README.md` §8). Same reference role as `ego_half_width` |
| `corridor_margin` | 0.5 m | Corridor padding for crossing-path sample uncertainty |
| `cross_zone_base` | 1.0 m | Along-track pad in front of and behind a 90 deg target (`|sin(heading diff)|`). Collision and the stop demand both see it. 0 disables |
| `cross_zone_speed` | 0.3 s | Extra along-track length (`this * speed`) on top of `cross_zone_base` |
| `cross_zone_radial` | 0.7 m | Halo around the body at 90 deg, so a required stop clears more than the skin |
| `stop_buffer_response_s` | 0.25 s | Brake build-up **lag** for a solo tractor. The clearance model applies it as a time (ego rolls at `v0` for this long before decel starts), which is why the co-directional limit still comes out as `dv^2 / (2 * (gap - dv * this))`. Since the entry bar moved off `ego_decel_frac` this is the only entry margin, and once engaged it is released over `aeb_reserve_release_s`, so an oversized pad reads as "fires early, then lets go". Sized on AEB's own response: AEB always slams, and 17 full-pedal slams (AEB and driver, solo and trailer, 2026-10-04) build up in 0.20 s median / 0.24 s p90. The old 0.30 came from 61 mostly gentle episodes (0.25 / 0.37 s). At 0.25 every stop-distance case stops clear on the slam plant; 0.20 reaches the bumper at slam p90. A larger pad trips crawl engage in a queue (`_soft_crawl_rear_end_should_not_engage_without_slam`) |
| `stop_buffer_response_trailer_s` | 0.30 s | Same term with a trailer attached, and the term that dominates trigger distance at speed. Trailer slams build up no slower than solo ones, so the stop-distance envelope would take 0.25, but in the TMP convoy sim (`tools/acc_platoon`, lead stops dead from 80 km/h, three seeds) 0.25 put two followers on the truck ahead: there the pad also pays for seeing a braking lead through netcode. 0.30 is contact-free with 0.29-0.63 m left, 0.35 leaves 0.56-0.79 m, the old 0.40 0.91-1.05 m (all on the slam plant). Was 0.50, then 0.40 against the gentle-braking fit |
| `aeb_target_rate_engaged_ms3` | 30 m/s³ | Target slew while engaged. The engagement edge itself is exempt and steps straight to the requirement: ramping from zero used to cost the entire brake build-up window |
| `aeb_engage_frac_certain` | 0.85 | **In-game trial from 2026-08-11**, was 0.70. Now equal to `aeb_engage_frac`, so the geometry grading is flat and aligned in-lane traffic no longer skips the uncertainty hedge (`tests/aeb/test_engage_sensitivity.py::test_graded_bar_brakes_earlier_on_an_in_lane_obstacle` fails by design while this holds). Note this knob does not soften braking: required decel is recomputed as the gap closes, so engaging later means engaging at a *higher* demand. On clip `ac6b48b4` the engage-tick command rises 6.26 to 7.61 m/s², and headroom below `effective_max` for the loop to recover a build-up shortfall drops from 30% to 15% |
| `oncoming_gate_wide_m` | 2.4 m | Oncoming gate scope also covers a miss line out to this, past ego's half width (0 disables) |
| `oncoming_gate_wide_rate_mps` | −0.25 m/s | Wide band closing rate |
| `oncoming_gate_wide_min_speed_ms` | 14 m/s | Wide band only at road speed (no floor: 9 worse clips, 10 m/s: 5; 10 m/s also kept a stray onset in 66cf7904) |
| `oncoming_gate_wide_range_m` | 45 m | Past this the wide band needs `oncoming_gate_dmiss_rate_mps`: a slow drift far out is a bend artefact |
| `oncoming_gate_wide_opposite_lane` | False | Wide band skips a car the arc places in the opposite lane (True at 10 m/s: 4 more worse clips) |
| `avoidability_gate_enabled` | True | Lets the four guess stages (`OutOfLaneParallelFilter`, `SweepPassFilter`, both corner-entry stages) drop a parked body only until its clearance demand reaches the braking deadline (README, Avoidability gate). False restores the bare stages; that is how the corpus is A/B'd. No threshold to tune: the deadline is the engage test at fraction 1 |
| `clearance_required_enabled` | True | Clearance demand model. False restores the relative-frame `_required_decel_two_frame` / `_codir_required_cap` path; that is how the corpus is A/B'd. It reverts the **formula only**, not the `max`-over-targets aggregation, which is unconditional: OFF therefore differs from the pre-change tree on exactly the multi-target clips (2 on the store as of 2026-08-23, `e66a2827` and `e9aaf92b`, both `false_negative -> true_positive`) |
| `clearance_horizon_s` | 5.0 s | How far the occupancy profile is sampled. Independent of `arc_horizon_max`: collision detection keeps `dynamic_horizon` so no filter verdict moves. Past the window a still-occupying target is linearly extrapolated to the closed-form peak, so this is not a demand cliff |
| `clearance_samples` | 24 | Dense grid over `[0, dynamic_horizon]`, where the hit actually lives. With the golden-section refinement the effective resolution is ~10 ms, which is why the co-directional equivalence is exact rather than approximate |
| `clearance_far_samples` | 8 | Sparse tail out to `clearance_horizon_s`. The cheap lever if a tick ever crowds the loop budget: 0 costs only the demand on distant slow closers, all of it under ~1.2 m/s2 |
| `clearance_refine_steps` | 4 | Golden-section steps inside the argmax bracket. 0 leaves grid error on a lead whose demand peaks at a short `t*` |
| `clearance_clear_margin_s` | 0.30 s | Hold the last conflict position this long past the frame a crosser vacates it, so ego does not arrive on its tail. Only applies when occupancy ends inside the window, so a co-directional lead never sees it (pinned by `test_the_clear_margin_never_fires_for_a_co_directional_lead`) |
| `aeb_release_hold_ratio` | 0.0 | Brake hold after a disengage as a multiple of the engagement's length, capped by the 0.3 s state hold; `None` restores the fixed hold that stretched a one-tick trigger to ~0.3 s near-full braking. 0, 0.5 and 1.0 all sat on one trade line, about 2.5 real clips braked less per false brake softened; 0 by Lukas's request (README "Two-stage entry and release hold") |
| `aeb_release_hold_min_s` | 0.0 s | Floor on that hold, for chatter on 1-2 tick dropouts; 0.067 s sat between 0 and 0.5 on the same line |
| `aeb_soft_stage_s` | 0.1 s | Soft first stage of an engagement that is not certain in-lane, latched or crashed; 0 is off. The ceiling: 0.2 s collides at p90 build-up on the stop sim, 0.3 s at median (`tests/aeb/test_two_stage_entry.py`) |
| `aeb_soft_stage_frac` | 0.3 | Share of `capability_decel` the soft stage brakes at (Lukas asked for ~30 %) |
| `disarm_hold_ttc_s` | 3.0 s | Geometry latch window while engaged: hold the event while any colliding target's unbraked ttc is inside it (anti-pumping; was `warn_ttb`) |
| `aeb_standstill_release_kmh` | 0.5 km/h | Ego speed under which an engagement counts as at standstill (README, standstill release) |
| `aeb_standstill_release_s` | 0.5 s | Standstill dwell after which the engagement ends and the latched set is cleared; a stop shorter than this changes nothing |
| `capsule_parallel_margin_scale` | 0.3 | Near-parallel capsule contacts use `margin * scale` blended by heading sine toward full margin at perpendicular; kills adjacent-lane side-graze FPs (ab524f87 / 29bf31b8). 1.0 disables |
| `lane_half_width` | 1.95 m | EGO lane boundary |
| `lane_separation` | 3.9 m | Road lane pitch |
| `out_of_lane_scan_samples` | 10 | OutOfLaneParallelFilter horizon lane scan count |
| `out_of_lane_los_keep_m` | 1.95 m | OutOfLaneParallelFilter LOS keep: measured CBDR miss under this keeps the body (0 disables) |
| `out_of_lane_los_keep_rate_mps` | 0.0 m/s | LOS keep needs the miss not opening |
| `out_of_lane_los_keep_range_m` | 20 m | LOS keep range; past it the straight-line miss is wrong on bends (no range: 15 new FPs at ~50 m) |
| `out_of_lane_los_keep_min_lat_m` | 2.2 m | LOS keep only for a body this far to ego's side; nearer bodies are the centre scan's case |
| `stationary_ool_graze_min_m` | 0.90 m | Stationary straddle: closest centreline sample must stay above this |
| `stationary_ool_graze_max_m` | 1.50 m | Stationary straddle: closest sample must stay at or below this |
| `stationary_ool_span_scale` | 1.5 | Stationary straddle: farthest sample ≥ `lane_half_width ×` this |
| `head_on_dot` | -0.7 | `head_on` flag threshold |
| `co_directional_dot` | 0.7 | `co_directional` flag threshold |
| `evasion_g` | 0.08×9.81 | Ego evasion lateral accel |
| `oncoming_body_sep_miss_scale` | 0.25 | OppositeLane body-sep also needs measured miss ≥ clear_bar × this |
| `oncoming_body_sep_soft_m` | 0.80 m | Pose clear when `d_abs ≥ clear_bar − soft` (EGO lane allowed) |
| `oncoming_closing_dmiss_rate_mps` | −1.5 m/s | Turn-into-path: miss closing this fast with ego turning |
| `oncoming_closing_lat_m` | 0.85 m | Turn-into-path: straight `|lat|` must collapse under this |
| `oncoming_closing_dabs_lat_ratio` | 10.0 | Turn-into also needs `d_abs ≥ \|lat\| × ratio` (adjacent vs inflated) |
| `oncoming_shared_bend_ratio` | 0.5 | Turn-into exits when target `\|κ\| ≥ ego \|κ\| ×` this: both on one bend, so `\|lat\|` sweeping the nose is a pass, not a turn-into. Magnitude only, no sign test |
| `max_evasion_lat_g` | 0.35×9.81 | Refuse Opp/TmpCross suppress when required `a_lat` exceeds this and `|lat|` clears the stage arm |
| `max_evasion_min_lat_m` | 7.0 | OppositeLane arm: `|lat|` must reach this (or `clear_bar`) before max-g refuse |
| `max_evasion_min_lat_m_opp_fast` | 4.5 | Opp arm when target ≥ `max_evasion_opp_fast_kmh`. Provisional n=1 (`0af8aedb`); corpus ablation finds no twins |
| `max_evasion_opp_fast_kmh` | 60.0 | Target speed for opp_fast arm. Provisional; do not retune as if corpus-fit |
| `max_evasion_min_lat_m_tmp_cross` | 3.0 | TmpCross arm (lower): cca-class TMP never hits Opp head_on |
| `tmp_cross_in_corridor_pass` | false | TmpCross: pass when `|lat| ≤ lane_half_width` ahead (and miss closing) |
| `evasion_max_dkappa` | 0.016 /m | Max curvature offset for evasion arcs; binds below about 7 m/s. 0.008 to 0.016 cleared 3 labelled false brakes, flat to 0.025, no positive moved (2026-10-24) |
| `opposite_lane_kappa_scale` | 2.0 | Kappa multiplier when target in own lane |
| `turning_diverge_kappa` | 0.007 /m | Corner threshold for Fix-C/D conditions; also the straight/turning split in `TmpCrossTrafficFilter` |
| `tight_turn_enabled` | True | `TightTurnFilter`: drop a body in a walking-pace turn whose measured miss is not closing (README) |
| `tight_turn_min_kappa` | 0.1 /m | Ego curvature for the stage (0.08 with an opening miss reached one TP) |
| `tight_turn_min_rate_mps` | 0.0 m/s | Measured miss must not be closing |
| `bend_chain_enabled` | True | `BendChainFilter`: a stopped oncoming car whose neighbours bend their lane beside ego (README) |
| `bend_chain_min_facing` | 0.7 | Target heading dot with ego must be at or below minus this (without it: 2 TPs lost offline) |
| `bend_chain_max_speed_ms` | 3.0 m/s | Crawl bar; 0 = parked only (-0.75 instead of -7.5); crawlers are deadline-held in the stage |
| `bend_chain_trailer_targets` | True | A TMP trailer record may be the target |
| `bend_chain_min_mates` | 3 | Lane-mates needed, at least one ahead of and one behind the target |
| `bend_chain_s_min_m` / `_s_max_m` | 3 / 70 m | Mate distance along the target's heading |
| `bend_chain_k_max` / `_k_tol` | 0.05 / 0.006 /m | Max implied curvature; position and heading curvature must agree within the tolerance |
| `bend_chain_lat_tol_m` | 1.0 m | Mate position off the heading-predicted bend (without it: 22 TPs dropped offline) |
| `bend_chain_max_gap_m` | 40 m | Max extrapolation from the member nearest ego |
| `bend_chain_clear_m` | 2.6 m | Ego offset from the fitted lane needed to drop (2.2: same offline) |
| `bend_chain_max_angle_deg` | 15° | Ego heading against the lane tangent |
| `bend_pose_enabled` | True | `BendPoseFilter`: a parked body turned with the bend traffic reads, a lane or more outside ego's lane on it (README). Runs outside the avoidability gate |
| `bend_pose_min_outside_m` | 3.0 m | Body outside ego's lane on the bend needed to drop. On the 130-clip risk set (final config -57.5): 2.5 is +72.5 with eight positives lost (`2615ce44` sev 5 among them), 3.5 is -50.5, keeps `2305570d` and clears fewer false brakes |
| `bend_pose_body_tol_frac` / `_parked_tol_frac` | 0.3 / 0.3 | Body may be turned this share (3° minimum) beyond the bend that moving traffic / the parked row reads. 0.5: -12.0 on the risk set, `0ef90588` (sev 4) lost |
| `bend_pose_body_min_frac` | 0.5 | Body turned at least this share of the bend. 0.4: +14.5 on the risk set, `2615ce44` (sev 5) lost |
| `bend_pose_bend_blend` | 0.5 | Bend used for a body turned less than traffic: 0 the body's own, 1 traffic's. 0 scores -64.25 on the risk set and keeps `2305570d`, but neither `c5db3acb` (2.43 m out) nor `8e530f10` is dropped |
| `bend_pose_max_toward_ms2` | 1.5 m/s² | Ego turning toward the body's side harder than this keeps it (`1d7eb731` 2.6). 2.5 scores the same on the risk set |
| `bend_pose_mover_min_speed_ms` / `_window_m` / `_min_ahead_m` | 4 m/s / 40 m / 10 m | Moving traffic; within this of the body along ego's axis; this far ahead of ego |
| `tmp_cross_center_hit_dist` | 2.5 m | `TmpCrossTrafficFilter` straight-snapshot genuine-crosser threshold: centre closest-approach at/below this is a real T-bone (pass), above is a body-graze clear (suppress) |
| `tmp_cross_los_keep_m` / `_straight_m` | 1.5 / 2.5 m | TmpCross LOS keep: measured miss under this (turning / straight snapshot), closing at `oncoming_closing_dmiss_rate_mps`, keeps the crosser (0 disables) |
| `tmp_cross_los_keep_range_m` | 28 m | LOS keep range (no range: 25 worse, 28 m: 15) |
| `tmp_cross_los_keep_min_fwd_dot` | −0.9 | LOS keep only for a crosser, not a near head-on car (identical at −0.93) |
| `tmp_cross_los_keep_min_speed_ms` | 6.0 m/s | LOS keep skips junction crawlers (identical at 6.7; `fwd_dot` alone: 3 more FPs) |
| `avoidability_gate_tmp_cross` | true | TmpCross runs in the gate's TMP crossing scope: a car coming at ego on a measured line inside ego's half width is released at the braking deadline (false: bare stage) |
| `tmp_cross_gate_min_fwd_dot` | −0.9 | Crossing scope: crossers down to this; below it a head-on car counts only on ego's path |
| `tmp_cross_gate_head_on_lat_m` | 0.5 m | Crossing scope head-on band off ego's path (1.0: +1 TP +1 FP; 1.5: +2 TP +4 FP) |
| `tmp_cross_gate_confirm_s` / `_confirm_miss_m` | 0.20 s / 0.3 m | Engage confirm for a released crosser on a measured line this close to ego's centre (None: oblique 0.40 s). `249e9d51` 3.75 s to 3.54 s for +3 FP; 0.30 s any line 3.65 s +2; 0.10 s 3.45 s +5; 0.06 s +5 |
| `trapped_crosser_enabled` | true | A slow TMP crosser that hits ego on every pedal is never dropped by TmpCross past the braking deadline, and engages after the short confirm |
| `trapped_crosser_max_speed_ms` / `_range_m` | 6.0 m/s / 60 m | Scope. No speed cap: +6 positives, +15 FP, mostly oncoming trucks in a bend |
| `trapped_crosser_brake_ms2` / `_accel_ms2` / `_horizon_s` | 4.0 / 2.0 m/s² / 2.5 s | Hardest pedal its driver is credited with, and how far ahead it is checked. 6 / 3 recovered 2 fewer positives for 2 fewer FP without the cap |
| `trapped_crosser_confirm_s` | 0.20 s | Engage confirm for a trapped crosser instead of the oblique one |
| `adjacent_settle_enabled` | true | A mover beside ego's path is dropped while it can still straighten up there (false: no such stage) |
| `adjacent_settle_ms2` / `_slower_ms2` | 4.0 / 3.0 m/s² | Sideways accel its driver is credited with, and the same for a vehicle slower than ego. Higher drops more |
| `adjacent_settle_min_dot` / `_min_speed_ms` | 0.7 / 1.0 m/s | Scope: within 45 degrees of ego's heading, moving |
| `adjacent_settle_slower_ms` / `_crawl_ms` | 1.5 / 4.0 m/s | Ego closing at least this fast: a vehicle under the crawl speed is judged as before |
| `adjacent_settle_enter_s` / `_min_rate_ms` / `_miss_m` | 2.5 s / 0.6 m/s / 2.7 m | Also kept when slower than ego: enters ego's path within this time, moving across at least this fast, on a measured line this close |
| `crash_keep_range_m` / `_lat_m` | 40 / 5.85 m | A moving vehicle in a confirmed crash this far ahead and to the side is never dropped as out of lane or steerable round (0 range: off) |
| `co_same_turn_lookahead_scale` | 0.5 | Extended lookahead fraction of horizon |
| `diverge_dip_samples` | 8 | `_is_approaching` window samples for the in-lane pass-through dip check |
| `aeb_engage_confirm_s` | 0.06 s | Sustained-qualification wait for near-certain engagement entries (3rd tick at 30 Hz) |
| `aeb_engage_confirm_oblique_s` | 0.40 s | Sustained-qualification wait for oblique out-of-lane entries (extrapolation-fragile class); 0.40 silences three FPs on the labelled corpus for +2 FN |
| `aeb_warn_confirm_oblique_s` | 0.30 s | Warn persistence for oblique out-of-lane threats; keeps ≥ 0.1 s warn lead ahead of an oblique engagement. 0.30 silences short clear-pass flicker (the 2 s head-on bend unit case no longer warns). Pair with `aeb_warn_confirm_vetoed_s` and `aeb_warn_frac` |
| `aeb_warn_confirm_vetoed_s` | 1.00 s | Warn persistence when **every** colliding target is engage-vetoed **and** outside ego's lane band: the extrapolation-phantom class. Latency, never silence. Saturates at 1.0 s |
| `aeb_warn_frac` | 0.60 | Fraction of `effective_max` at which `AEB_warn` rises via demand. Raised from 0.50 with the persistence windows to cut highway oncoming beeps (`63538d5`), then silently reset to 0.50 by `f39d262`, which drivers reported as a beep before they would start braking for stopped traffic. Restored 2026-10-02. At 90 km/h toward a stopped car on a 17 t rig (capacity 11.8, trailer lag 0.4 s) warn opens at ~60 m / 2.4 s TTC against ~69 m / 2.8 s at 0.50; engagement is ~40 m / 1.6 s. Labelled corpus (1312 clips): `false_warn` 42 -> 32, every brake verdict unchanged. Cost: warn lead of 0.5 s or more before an AEB brake on 65 of 675 braked clips, against 98 at 0.50. 0.70 measured `false_warn` 23 but only 30 clips keep a 0.5 s lead, so it was not taken |
| `aeb_warn_near_full_frac` | 0.85 | Demand fraction of `capability_decel` above which the warn cue survives the user-braking suppression. Equal to `aeb_engage_frac` (pinned by `test_near_full_warn_bar_matches_the_engage_bar`), so any engagement warns even while the driver brakes; raising it restores a quiet band but silences the cue on under-braking drivers. `f39d262` raised the engage bar to 0.90 and left this at 0.85, which beeped at a braking driver for demand between the two with no AEB brake behind it; realigned 2026-10-02 (corpus: one `false_warn` to `true_negative`, no other verdict moved) |
| `ff_assist_full_pedal` | 0.40 | Driver pedal (after the brake curve) from which the FF assist adds all of AEB's demand; linear from `ff_assist_ramp_lo` (2026-12-09, Lukas) |
| `ff_assist_ramp_lo` | 0.03 | Driver pedal (after the brake curve) under which the FF assist adds nothing |
| `ff_assist_rise_per_s` | 2.0 | Pedal per second the FF assist lift may rise by; it lets go at once |
| `aeb_ff_min_frac` | 0.20 | Share of `effective_max` a confirmed demand needs before the FF assist acts, not engaged (2026-12-09, Lukas) |
| `aeb_confirm_occupancy` | 0.6 | Min qualified fraction over the trailing confirm window for the three `OccupancyConfirm` streaks (risk / engage / warn) to fire |
| `aeb_confirm_max_gap_frames` | 2 | Max consecutive unqualified frames tolerated before a confirm streak drops; absorbs isolated collision-grid / TMP-jitter dropouts |
| `aeb_certain_fwd_dot` | 0.94 | `|fwd_dot|` above which an in-lane colliding target is "certain" and skips the confirm wait (0.90 until 2026-10-25; 0.95 same, 0.97 loses two TPs) |
| `aeb_warn_confirm_oncoming_s` | 2.00 s | Warn occupancy while *every* colliding target is head-on / near-head-on (opposite-carriageway phantom class) |
| `aeb_warn_clear_class` | True | Clear threat (README, Warn classes): ego arc and measured CBDR line both within `aeb_warn_clear_band_m` of ego's path for `aeb_warn_clear_hold_s`, driving ego's way or stopped. Gets the look-ahead warn and is never oncoming. False restores the old classes for A/B |
| `aeb_warn_clear_band_m` | 1.0 m | The test-track trailer sat at 0.3-0.9 m by both measures when straight ahead; queues across a bend at 1.2-1.9 m. Trailers parked 1-2 m off the path get a shorter lead. Against the 0.85 build both warn classes take the labelled corpus from 31 to 25 false warns (crossers -8, clear class +2, no brake verdict moved); a 1.5 m band nets 30, the lane band (1.95 m) 32 |
| `aeb_warn_clear_hold_s` | 0.50 s | How long the body must stay in the band first; the timer runs before the collision horizon reaches it. 0.3 s let one-tick bend flickers through, which the 0.3 s state hold stretches into a beep |
| `aeb_warn_lead_s` | 1.1 s | A clear threat warns when the clearance demand with this much extra build-up lag reaches the engage bar: AEB would have to brake this much later if nothing changed. 1.1 leaves a full second after the two-tick confirm. 0 disables |
| `aeb_warn_near_band_m` | 2.5 m | Near threat (README, Warn classes): a stopped, aligned, non-TMP body inside this band by both evidence lines, ego near-straight and the body in range, takes the 0.4 s look-ahead and is never oncoming. Covers trailers parked 1-2 m off the path. Test track: 6 late or silent stops now lead by 0.34-0.74 s. Labelled corpus: +1 false warn (`de899e27`, an S-bend the tier cannot tell from a trailer approach), no other verdict moved. 0 disables |
| `aeb_warn_near_hold_s` | 0.20 s | Band dwell before a near threat counts. Shorter than the clear hold because the other conditions already remove the bend flickers |
| `aeb_warn_near_lead_s` | 0.4 s | Look-ahead lag for a near threat, same meaning as `aeb_warn_lead_s`. Lukas: the full second is for dead-ahead threats only. At 1.1 s the tier warned 22 of 31 test-track stops a second ahead for the same corpus cost |
| `aeb_warn_near_max_kappa` | 0.005 1/m | Ego path curvature above which no near threat forms: the unseen-bend projection that puts queues into the band. A corpus false-warn target sat at 0.011 |
| `aeb_warn_near_max_range_m` | 70 m | Near threats form only inside this range; a queue first seen at 78 m warned without a brake |
| `aeb_warn_other_lead_s` | 0.4 s | Every other colliding non-crosser raises the raw warn when AEB would have to brake this much later, through the usual confirm and class windows. Corpus: no verdict moved. 0.6 s on both this and the near lead: +12 braked events warned 0.4 s ahead for +10 false warns. 0 disables |
| `aeb_warn_crossers_with_brake` | True | When every colliding target is a moving crosser (`abs(fwd_dot) < aeb_warn_crosser_dot`, 0.5), the cue starts with the brake. Their pre-brake warns were 9 of the corpus false warns, and their lead before a real brake was about zero |
| `aeb_warn_confirm_wide_lat_s` | 0.60 s | Warn occupancy while *every* colliding target projects past `aeb_warn_wide_lat_m` off the ego arc |
| `aeb_warn_wide_lat_m` | 4.0 m | Arc-lateral offset above which a colliding target counts as "a full lane over" for the warn gate |
| `aeb_warn_wide_lat_sticky_s` | 0.20 s | How long the wide class survives a lapse, so a target closing under the bar cannot buy back the instant warn |
| `aeb_warn_instant_min_s` | 0.05 s | Raw-warn floor under the certain-geometry instant bypass; kills single-frame demand spikes. Costs warn lead, see below |
| `aeb_warn_ttb_needs_narrow` | True | An all-wide-lateral set clears the wide-lateral window even under the TTB slam, which presumes an in-path target |
| `aeb_warn_max_range_m` | 90 m | Raw warn is dropped when the nearest colliding target is past this; no genuine corpus warn opens beyond ~80 m |
| `corner_entry_min_road_bend` | 0.10 rad | Min ego↔tangent angle for Mode-B suppression |
| `corner_entry_min_lateral` | 0.4 m | Min |lat_signed| to claim "off ego axis" (Mode B) |
| `corner_entry_lateral_tol` | 1.5 m | Chord-offset tolerance for arc-consistency check (Mode B) |

**Warn comfort status (residual false_warn 3 on the 610-clip store):** the gate
took `false_warn` 43 -> 3 with no verdict other than false_warn moving. The
three left (`075d163a`, `6f5a1555`, `75f2969c`) were reviewed and accepted:
`075d163a` now fires only its one reasonable trigger, the other two are
persistent converging geometry no warn knob reaches.

`aeb_warn_instant_min_s` is the knob to revisit first. It buys exactly one
false_warn (`9fa4c844`) and costs two extra genuine clips plus a third of the
meaningful warn lead (clips with >= 0.3 s lead, 21 -> 14). Set it to 0 to trade
back. `aeb_warn_confirm_wide_lat_s` must not go past 0.6: at 0.7 it drops
`88f8223d`, a real converging crosser. Full frontier, per-clip traces, and the
rejected levers (demand floors, slope gate, speed-ratio carve-outs,
co-directional out-of-lane window): `tools/aeb_corpus_run/progress.md`.

## Map lane rules

Behaviour and the clips behind each number: `core/aeb/README.md`, "Map lane
rules". None of these does anything without a map snapshot. A change here needs
a full-corpus run replayed with the map and no true positive lost or delayed;
the standard corpus score replays without a map and cannot see them.

| Constant | Default | Role |
|---|---|---|
| `lane_track_enabled` | True | Master switch: off, no lane frame is bound and lane track, lane clear and lane keep all do nothing |
| `lane_track_oncoming` | True | Lane track keeps an oncoming body through `OppositeLaneFilter`, its mirror and `TmpCrossTrafficFilter` |
| `lane_track_stationary` | True | Lane track keeps a stopped body through `EgoEvasionFilter` and the avoidability gate |
| `lane_track_certain` | True | A body held on ego's track counts as in ego's lane for the engage grade, beyond `lane_confidence_range_m` too |
| `lane_track_max_offset_m` | 2.5 m | Ego further than this from its lane centre binds no lane frame |
| `lane_track_max_heading_deg` | 20 deg | Same, on ego's heading against the lane |
| `lane_track_overlap_m` | 0.3 m | Overlap with ego's swept width that puts a body on ego's track |
| `lane_track_hold_s` | 0.25 s | Unbroken time on the track before lane track speaks |
| `lane_track_min_along` | 0.9 | Cosine of a mover's travel against the lane; under it the mover is crossing, not on the track |
| `lane_track_range_m` | 150 m | Lane track range along the lane |
| `lane_follow_max_lat_ms2` | 9.9 m/s^2 | Lane clear and lane keep stand down where ego's lane up to the body bends harder than this at ego's speed. Under 10: an R 60 bend at 90 km/h must fail it (6 until 2026-11-18) |
| `lane_clear_stationary` | True | Lane clear: `OutOfLaneParallelFilter` drops a parked body the map holds clear of ego's track. On since 2026-11-18; the straight-through bend scenario warns 0.67 s later with it (README) |
| `lane_clear_max_offset_m` | 0.8 m | Lane clear only with ego this close to its lane centre (1.5 with a toward-only drift test lost 3 true positives) |
| `lane_clear_max_drift_ms` | 0.3 m/s | Lane clear only with ego moving across its lane no faster than this, either way |
| `lane_clear_min_free_m` | 1.3 m | Room between the parked body and ego's swept width |
| `lane_clear_arrival_free_m` | 0.5 m | Room that must remain after ego's drift toward it; cannot bind at the default drift bar |
| `lane_clear_drift_horizon_s` | 1.5 s | Longest time that drift is run forward |
| `lane_clear_hold_s` | 0.15 s | Unbroken time clear before lane clear speaks. Never 0: a missing sight then counts as held (0.5 until 2026-11-18) |
| `lane_clear_over_follow` | True | Lane clear is read before the follow-threat pass for a stopped body |
| `lane_change_clear` | True | Lane change clear: a parked body clear of both lanes of ego's lane change (README) |
| `lane_change_min_drift_ms` | 0.2 m/s | Ego's speed across its lane from which the lane change rule speaks; overlaps lane clear's 0.3 |
| `lane_change_max_heading_deg` | 10 deg | Ego heading off its lane beyond this: no lane change verdict |
| `lane_change_settle_ms2` | 1.0 m/s^2 | Decel across that must stop ego by the lane it settles in; beyond it, the tipping point |
| `lane_change_overshoot_m` | 0.5 m | How far past that lane centre the stop may land |
| `lane_change_min_free_m` | 1.0 m | Room beyond ego's half width; 0.5 cut too close at 138 km/h (`870f17e3`) |
| `lane_change_lane_min_m` / `lane_change_lane_max_m` | 2.5 / 7.0 m | Where the neighbour lane is searched beside ego's |
| `lane_change_excuse_lane_turn` | True | The swing-back excursion leaves out the lane's own turn away from the side ego leaves (`fab094c2`) |
| `lane_keep_enabled` | True | `LaneKeepFilter`, the last stage |
| `lane_keep_max_ego_offset_m` | 0.8 m | Lane keep only with ego this close to the centre of the lane it keeps (1.6 lost `86aaab6d`, `8a5612e7`, `0a20598b`) |
| `lane_keep_max_ego_heading_deg` | 20 deg | Same, on ego's heading |
| `lane_keep_max_offset_m` | 1.2 m | Mover further than this from its own route gets no verdict |
| `lane_keep_max_heading_deg` | 8 deg | Same, on the mover's heading against its route |
| `lane_keep_min_free_m` | 1.3 m | Room that must remain between the mover's lane and ego's track (1.0 made `2c6eac90` late) |
| `lane_keep_calm_free_m` | 1.0 m | The same room for a mover not turning toward ego beyond its lane; a flat 1.0 made `993fdee4` late |
| `lane_keep_horizon_s` | 1.5 s | Longest time either vehicle's sideways motion is run forward; shorter when they pass sooner |
| `lane_keep_route_s` | 3.0 s | How far along the mover's lane the room is measured, in seconds of its travel |
| `lane_keep_route_min_m` | 20 m | Floor on that length |
| `lane_keep_heading_slack_deg` | 1.0 deg | Mover heading error not counted as motion toward ego (2.0 lost `e9d61021`, `993fdee4`) |
| `lane_keep_follow_s` | 1.0 s | Stretch of the mover's lane ahead whose curvature its turn is compared with |
| `lane_keep_follow_min_m` | 10 m | Floor on that stretch |
| `lane_keep_follow_tol_ms2` | 0.5 m/s^2 | Mover's turn beyond its lane's that is not counted |
| `lane_keep_turn_in_drift_ms` | 0.3 m/s | Ego's steering toward the mover counts once ego drifts that way this fast |
| `lane_keep_swerve_ms2` | 4.0 m/s^2 | Or once the steering is this hard |
| `lane_keep_min_speed_ms` | 5.0 m/s | Below this, only slow oncoming TMP vehicles with stricter lane alignment can qualify from 2.0 m/s |
| `lane_keep_own_turn_credit` | False | Count every mover's turn away from ego. Lost 2 true positives; lane return is the guarded form |
| `lane_keep_follow_branch` | True | The keep frame follows ego's steering through a fork instead of ending at it |
| `lane_keep_all_branches` | True | Every branch of the mover's lane must stay clear, not just the one it steers for |
| `lane_return_enabled` | True | Lane return: a mover turning away with the measured miss opening gets its turn away counted |
| `lane_return_min_free_m` | 1.2 m | Room that must remain for lane return |

---
