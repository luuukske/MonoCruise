# AEB (Automatic Emergency Braking)

> AEB-specific reference. Shared fundamentals (coordinate system, rotation,
> world→ego transforms, the shared-memory buffer, Vehicle state/smoothing,
> ArcPath geometry, position-based curvature) live in
> `core/radar/README.md`: read that first.
>
> Agent workflow and do-not-break rules: top-level `AGENTS.md`.

---

## 1. Data pipeline

AEB is a consumer of `RadarThread`:

```python
rt = registry.get_thread("radar_thread")
with rt.data._lock:
    vehicles      = rt.data.vehicles
    tmp_session   = rt.data.tmp_session
    ego_x, ego_y, ego_z = rt.data.ego_x, rt.data.ego_y, rt.data.ego_z
    ego_yaw_rad   = rt.data.ego_yaw_rad
    ego_speed     = rt.data.ego_speed
    ego_pitch_rad = rt.data.ego_pitch_rad
    ego_steer     = rt.data.ego_steer
    ego_curvature = rt.data.ego_curvature      # may be None
    paused        = rt.data.paused
```

Vehicle instances are shared references: do not mutate them from AEB. All
smoothing, yaw EMA, position history, and curvature state is produced once
per frame by the radar thread.

### TMP trailer-as-vehicle kinematic swap

In TMP sessions, other players' trailers appear as separate top-level radar
vehicles (`is_tmp=True`, `is_trailer=True`). The shared-memory speed field for
those slots has no engine telemetry: it commonly reports 0: and the
position-history LS fit can also return 0 during transients (small chord,
stall, fresh spawn). Without correction, AEB sees a "stationary" obstacle
directly ahead of ego and triggers falsely.

`_swap_trailer_kinematics()` in `thread.py` walks the vehicle list once at the
top of each loop. Every `is_tmp` + `is_trailer` entry resolves its tractor
through ACC's lock, `core/acc/trailer_lock.py::resolve_tractor` (the SDK rig
link first, then the strict / loose geometric lock, see `core/acc/README.md`
§4), with its own sticky cache on `AEBThread._trailer_to_tractor`. A trailer
under 0.5 m/s returns as a shallow copy with `speed` and `acceleration`
replaced by the tractor's filtered values. The trailer's pose, yaw, curvature,
and trailer-flag stay its own: only the kinematics it cannot self-measure are
inherited. ACC has the same swap in `core/acc/tracker.py::_top_leads`.
Parked trailers and any other non-TMP trailer record are never swapped.

Until 2026-10-24 the swap took the nearest same-heading non-trailer within 30 m,
TMP or not, parked trailers included. Against the SDK link on 657 clips it picked
the wrong tractor on 17.5% of the frames where it fired: a truck more than 2 m
off the trailer's axis (next lane) in half the wrong picks, the next truck in the
queue ahead in a third, the one behind in the rest, each nearer to the trailer's
centre than its own tractor (median 6.7 m ahead). A stopped trailer ahead of ego
took a moving truck's speed in 72 tracks across 56 clips, two thirds of those
frames from the next lane, and a parked trailer ahead of ego in 7 tracks across
6 clips. The lock leaves 0 of either (`tools/tmp_trailer_link_probe.py`). Do not
bring back a nearest-body pairing.

Only the precompute and main collision iterations consume `vehicles_eff`. The
radar visualizer still reads the original `vehicles` so raw vs filtered speed
displays remain meaningful for debugging the source data.

### Ego curvature: steer-led, gain adapted, grip capped

AEB **does not** consume `RadarData.ego_curvature` (the 25-sample
position-history fit). The ego path must react instantly to steering input;
a history-based fit lags the truck through a transient steer and either
smears the ego corridor onto the outgoing lane (false positive after the
corner clears) or leaves it pointing at the previous lane (false negative
into the corner).

The path comes from `EgoPathModel` (`core/radar/ego_path_model.py`), stepped
once per new radar frame on the simulated clock. It is the old steer proxy
plus the two things that proxy could not know: which vehicle is being driven,
and whether it can still hold the line the wheel is asking for.

```python
capped     = sign(steer) * min(|gain * steer|, cap)   # cap = EMA of |kappa_meas| * 1.10
kappa_path = (1 - w) * gain * steer + w * capped      # w: how much the cap owns
```

- **Gain** starts at `cal.ego_path_gain_prior`, still the historical
  `radians(12)` = 0.2094, and is learned per vehicle from the driven line.
  Per-vehicle gains run 0.09 to 0.24: a long bus turns far less per unit steer
  than a 4x2 tractor, so a fixed value draws a corridor up to twice too tight.
  The prior stays historical on purpose. The fleet median is 0.19, but moving
  the prior there was measured and rejected: on one corpus vehicle the truth is
  0.137 and on another 0.205, so a median prior is a coin flip that shifts every
  filter threshold at once. A measured per-vehicle gain is the accuracy claim;
  the prior is only where a fresh session starts.
- **Cap**: saturation is detected, never assumed from a constant. Measured
  saturated plateaus run 6 to 13 m/s^2 and rise with speed, so a fixed
  lateral-g ceiling would either bind on ordinary cornering or never bind.
  The cap is what the vehicle is currently measured to hold.
- **`w` is confirmed first, then ramped, and both halves are load-bearing.**
  `sat_enter_s` of sustained evidence arms the cap; only then does `w` move,
  toward a target that follows the measured/commanded ratio (full at
  `sat_ratio`, zero at `sat_release_ratio`), at `sat_ramp_s` up and
  `sat_exit_s` down. The cap value itself is an EMA (`sat_cap_tau_s`).

  Both halves were measured. The first version latched: the corpus
  frame-to-frame step at engagement was 0.032 1/m at p90 against 0.0006 in
  ordinary driving, so the corridor radius halved in one frame, visible in the
  debug view and enough to step filter regimes across their kappa thresholds.
  Dropping the confirm window and letting the ratio drive `w` on its own fixed
  the step (p90 0.0050) but capped on turn-in transients, where the measurement
  window still trails the wheel: clips that merely brushed the cap went from 3
  to 61 of 405, and the corpus went from 4 better / 3 worse to 5 better / 7
  worse. Confirm plus ramp keeps the selectivity (3 of 405) at a p90 step of
  0.0071, and the while-capped jitter at 0.0025 from 0.0088. Scaling `w` across
  the ratio band instead of arming all-or-nothing was also measured and
  rejected: it capped mild under-turn (ratio 0.75 to 0.85) that the latch never
  took, which is what cost `e0fd28b3`, the clip `oncoming_closing_lat_m` exists
  to recover.

  **Two lag traps sit either side of the detector, and both were live:**

  - The **ratio** compares a yaw delta across the window against the command.
    Tested against the instantaneous steer, a fast wind-on reads as understeer,
    because the wheel has already moved on. It reads `_kappa_cmd_ref`, the
    command averaged over that same window, so the comparison is like for like.
  - The **cap value** smooths downward only (`max(ema, raw)`). Into a tightening
    corner both the window and the EMA trail the real line, and a cap under it
    points the corridor at traffic the truck is already curving around.

The **rule**: measured curvature may only lower the magnitude while saturation
is confirmed. It never raises it, never flips its sign, and never replaces the
steer term in the linear regime, so unwinding the wheel and counter-steering
still reach the corridor on the same frame. Do not add an "optional" history
fallback beyond that cap: the reactivity loss is the problem, not the
transient-sample count.

The rule binds the published value too: `EgoPathState.kappa_cap` is set only
while `sat_weight > 0`. Unarmed, the EMA is just the measured line within
`sat_cap_margin` of what the truck is doing anyway, and a consumer that reads
it as a ceiling bounds its arcs to the turn ego is already in. That is how it
reached the evasion corridor: over a 200 clip sample it bit 78.1% of moving
frames, 98.5% of them with the tires in their linear range, and 22.3% of
frames lost both escape arcs at once.

The learner and the cap split on lateral load, and that split is load-bearing:
underperformance below `ego_path_learn_max_lat_ms2` is geometry, so the gain
adapts; underperformance above `ego_path_sat_min_lat_ms2` is grip, so the cap
takes it and the gain is left alone. Without it a single understeering corner
would teach the model that the truck steers badly everywhere.

Clips never record the learned gain (a new clip field bumps `CONSENT_VERSION`),
so replay re-derives it with `clip_replay.ego_path_replay` before the first tick.
It takes the weighted geometric mean of ratios accepted by the live learner
over the whole clip once their effective learning time covers two learn
windows. Each frame's weight is the live learner's update fraction. With less
evidence, replay keeps the ordinary slow learner's estimate. Windows overlap,
so a brief stretch of turning can add many samples without providing much
independent evidence. The bus in `8aefa3a2` had 39 accepted samples but only
0.40 s of effective learning time. Using those samples alone delayed its
grip-cap onset.

### What it did to the corpus

Measured 2026-09-21 over 2225 clips (1144 labelled, ignore and unlabelled excluded),
against today's fixed-gain path with no cap:

| | clips whose stream moved | better | worse |
|---|---|---|---|
| grip cap only | 149 (6.7%) | 5 | 5 |
| cap + learned gain | 647 (29.1%) | 10 | 8 |

**No true positive is lost in either column.** Better is two false negatives recovered
(`6adac35a` and `7b945148`, both crash clips) plus false positives becoming true
negatives; worse is entirely "brakes where the label says it should not", on clips
labelled `fp` or `tn`.

Every flip opened by hand came down the same way: the old corridor was up to three times
more curved than the line the truck actually held, and that error was sweeping the
corridor off targets by accident in both directions. On `84cdd6b3` the truck was on a
114 m radius at 91 km/h with a 22.5 km/h vehicle 33 m dead ahead, and the driver steered
around it a second later; on `d16d0575` a lead at 0.74 s headway decelerating 1.5 m/s^2
was held out of lane. An accurate path hands both decisions back to AEB's own threat and
evasion logic, which is where they belong. Read a verdict drop here as that class
surfacing rather than as a regression on its own: the corpus windows were hand-tagged
against the old corridor.

`RadarData.ego_curvature` is consumed by ACC, not AEB.

### Target-vehicle curvature: two-source blend

Per-target arc curvature is computed by `_vehicle_curvature_blend()` in
`filters.py`. AEB-local two-source path prediction combines:

| Signal | Source | Role |
|--------|--------|------|
| `pos_kappa` | `ego_curvature_from_history` on the last `cal.aeb_pos_history_len = 6` samples of `v._position_history` (shorter than the full 25-sample fit used elsewhere) | **Smooth**: damps single-frame yaw noise |
| `yaw_kappa` | `radians(v.angular_velocity) / abs_v_speed`: per-frame yaw rate already maintained by the radar thread | **Responsive**: single-frame rotation signal |

```python
if pos_kappa is not None and yaw_kappa is not None:
    v_curvature = cal.aeb_yaw_blend * yaw_kappa + (1 - cal.aeb_yaw_blend) * pos_kappa
elif pos_kappa is not None:
    v_curvature = pos_kappa
elif yaw_kappa is not None:
    v_curvature = yaw_kappa
else:
    v_curvature = 0.0
```

`aeb_yaw_blend` (default `0.4`) controls the mix. This produces
`v_curvature`, the raw measured curvature used by same-curve and diverge
filters. Arcs built for prediction use `arc_curvature`, which is `v_curvature`
after Fix D over-rotation damping when that damping applies. Visualization and
collision must use the same `arc_curvature` so the debug view matches what AEB
actually evaluates. Call sites that go through the helper:

1. `thread.py::_build_vehicle_collision_data` (precompute path): collision tractor + trailer
2. `thread.py::loop` (per-vehicle else branch): visualization, deriving `arc_curvature` from `_dampen_turning_curvature(...)`, then passing it to `v.get_arc(...)` and trailer `build_arc(...)`
3. `filters.py::_build_vehicle_collision_data` (test harness path): collision tractor + trailer

`LaneClassifier.apply` does **not** recompute `v_curvature`: the upstream
call sites above populate it on the `FilterContext` once per frame and the
stage reads it as-is. Recomputing there would double-step the One-Euro state
(see below).

### One-Euro post-filter on `v_curvature`

The yaw+pos blend is fed through a per-vehicle One-Euro filter
(`VehicleCurvatureBlender` in `filters.py`) before reaching the pipeline.
Speed-adaptive low-pass: cutoff = `min_cutoff + beta · |dkappa/dt|`. Quiet
steady state → heavy smoothing (kills single-frame jitter). Genuine corner
entry → cutoff jumps with the derivative and the filter approaches
passthrough within a frame. Reference: Casiez et al., "1€ Filter", CHI 2012.

State lives on `AEBThread._curvature_blender`, keyed by `vehicle.id`. The
helper is stepped exactly once per vehicle per frame: first call site that
sees the vehicle (precompute or fallback else branch in the per-vehicle
loop) advances the filter; `LaneClassifier` reads the cached value from
`ctx.v_curvature`. The blender is `prune`d at the end of each loop against
the current `vehicles_eff` id set so disappearing targets release state.

Calibration:

| Knob | Default | Role |
|------|---------|------|
| `aeb_kappa_one_euro_min_cutoff` | 1.0 Hz | Smooth-floor cutoff at zero derivative |
| `aeb_kappa_one_euro_beta` | 200.0 | Slope of cutoff vs `|dkappa/dt|`: higher = snappier transient, lets more noise through |
| `aeb_kappa_one_euro_d_cutoff` | 1.0 Hz | Low-pass on the derivative estimate (rejects noise-driven cutoff swings) |
| `aeb_kappa_one_euro_beta_turn_scale` | 30.0 | Progressive beta attenuation with `\|kappa\|`: `beta_eff = beta / (1 + scale * \|x_prev\|)`. Counters in-turn cutoff inflation from magnitude-scaling noise (yaw_rate/v amplification, pos-fit numerical sensitivity). 0 disables |

When `_vehicle_curvature_blend()` is called without a blender (e.g. test
paths that don't carry filter state across frames), it returns the raw
blended value. Production paths in `AEBThread` always pass the blender.

Never call `v.get_arc()` from AEB without a `curvature_override`: the
fallback inside `traffic.py::get_arc` uses the full 25-sample
`curvature_from_history()` fit, which lags exiting a corner and leaves
the tractor arc curved long after the trailer arc has straightened.

Do not enlarge `aeb_pos_history_len` toward 25: the responsiveness gain
is the whole point, and `curvature_from_history()` on the full buffer is
what ACC uses.

---

## 2. Module layout

| Module | Role |
|--------|------|
| `core/aeb/calibration.py` | Frozen `AEBCalibration` dataclass: all tunable constants. `DEFAULT` singleton used by both `thread.py` and tests. |
| `core/aeb/lane_frame.py` | `Lane` enum, `project_to_ego_arc()`, `classify()`: arc-projected lane membership, replacing the old cross-product `lateral_offset`. Also the body-in-lane primitives (`_any_body_in_ego_lane`, `_body_centreline_d_abs`). |
| `core/aeb/filters.py` | Named filter pipeline: the stage classes + `FilterContext` + `build_pipeline()`. |
| `core/aeb/one_euro.py` | `OneEuroFilter`, the low-pass on each target's blended curvature (§1). |
| `core/aeb/mover_scan.py` | `scan_arcs`: the arcs and horizons `OutOfLaneParallelFilter` scans for lane entry (§3, mover lane-entry scan). |
| `core/aeb/adjacent_settle.py` | `AdjacentSettleFilter`, the last stage: a mover beside ego's path that can still straighten up there (§3, Adjacent settle). |
| `core/aeb/overlap_ghosts.py` | `OverlapGhostHold`: bodies deep inside ego, skipped as ghosts until they separate (§4). |
| `core/aeb/avoidability.py` | `AvoidabilityGate`, which ends a guess-based drop of a parked body at the braking deadline (§3, Avoidability gate). |
| `core/aeb/trapped_crosser.py` | `trapped_crosser`: a slow TMP crosser no pedal takes out of ego's way (§3, Trapped crosser). |
| `core/aeb/road_paths.py` | Ego's road path and road-ahead targets' bent arcs from the map worker's routes (Road-bent trajectories), and ego's lane frame (Map lane rules). |
| `core/aeb/lane_track.py` | Where a body sits against ego's own track along its map lane: `lane_sight`, `on_ego_track`, `clear_of_ego_track`, `lane_keep_free` (Map lane rules). |
| `core/aeb/lane_keep.py` | `LaneKeepFilter`, the last stage (Map lane rules). |
| `core/aeb/debug_overlays.py` | Map lanes, the map path and ACC trail arcs drawn by the debug window. |
| `core/aeb/thread.py` | `AEBThread`: data acquisition, ego-arc construction, pipeline dispatch, TTB/state output. |

---

## 3. Filter pipeline

`build_pipeline(cal)` returns the ordered list of stage instances. Each stage
exposes `.apply(ctx) -> FilterResult`. The first stage that returns
`suppressed=True` short-circuits and the vehicle is skipped. If all stages
pass, the vehicle enters collision evaluation.

| Stage | Purpose |
|-------|---------|
| `RangeFilter` | Distance gate (`cal.max_range`) |
| `ElevationFilter` | Membership in radar's `off_surface_ids` (core/radar/README.md §15) |
| `LowSpeedTrailerFilter` | Trailers while ego is below `cal.trailer_ignore_below_kmh` |
| `LaneClassifier` | Populates `ctx` geometry fields; sets `ctx.lane` via `lane_frame` |
| `OppositeLaneFilter` | Oncoming vehicles in their own lane (collapses Fix A + Fix B) |
| `CoDirectionalDivergeFilter` | Co-directional arcs already diverging (Fix C + outer-lane same-turn) |
| `TurningCrossTrafficFilter` | Cross-traffic turning through intersection (Fix D absorbed) |
| `TurnCompletionFilter` | Crosser turning into the oncoming lane whose turn-then-hold path never reaches ego's corridor |
| `EgoSettleFilter` | Ego turning onto a road whose turn-then-hold path runs against a straight car a lane off its line all the way |
| `OutOfLaneParallelFilter` | Capsule lane-keeping adjacent / roadside traffic; also rear overtakers |
| `TmpCrossTrafficFilter` | TMP-only: straight snapshot uses centre closest-approach (T-bone vs body-graze), turning snapshot uses full-horizon endpoint lane; inside `AvoidabilityGate`'s TMP crossing scope |
| `SweepPassFilter` | Stationary cross-traffic ego turns through |
| `CornerEntryStationaryFilter` | Stationary at corner entry: out-of-lane oncoming/co-dir, or in-lane with arc consistency |
| `BendChainFilter` | Stopped or crawling car facing ego whose neighbours bend their lane beside ego, not through it |
| `BendPoseFilter` | Parked body turned with the bend that traffic (or its parked row) reads, standing a lane or more outside ego's lane on it; no map |
| `TightTurnFilter` | Walking-pace turn (radius 10 m or less) whose arc wraps onto a body the measured line is not closing on |
| `EgoEvasionFilter` | Ego can steer around target within 0.08 g (runs for `Lane.EGO` too) |
| `LaneKeepFilter` | Map only: a mover following its own map lane, whose lane stays clear of ego's track (Map lane rules) |
| `TargetFollowFilter` | Map only: a mover following its own map lane, judged on its lane-following path against ego's corridor (Target follow) |
| `LaneJoinFilter` | Map only: a mover heading for the lane beside ego's that can still stop on its centre (Lane join) |
| `AdjacentSettleFilter` | Mover beside ego's path whose driver can still straighten up before touching it, unless ego runs up on it and a hit is near certain (Adjacent settle) |

`OutOfLaneParallelFilter`, `SweepPassFilter`, both corner-entry stages and
`BendChainFilter` run inside `AvoidabilityGate` (see "Avoidability gate" below).

`FilterContext.d_miss` carries the measured CBDR miss for the vehicle, computed
once per vehicle per frame by the `los_miss` memo in `thread.py::loop`. It is
`None` when the track is too short; filters must fail open on `None`.

Fix labels A/B/C/D are retired: the logic now lives in the named stages above.

The legacy `RearOvertakerFilter` was retired in favour of a unified
"braking worsens" classification in the collision-evaluation step (see §5).
That check compares closing-speed magnitude under braked vs unbraked
trajectories and subsumes the rear-overtaker case along with cross-traffic
scenarios where braking parks ego in a target's path.

### `LowSpeedTrailerFilter`

Suppresses `is_trailer` targets that sit **behind the cab** while
`|ego_speed|` is under `cal.trailer_ignore_below_kmh` (20 km/h), in both
directions of travel. Coupling drives the truck under a trailer on purpose:
backing on to the fifth wheel and pulling out from under a dropped one are
the same geometry at manoeuvring speed, and the trailer body is inside the
ego capsule by design. No geometric test separates that from a threat,
because it *is* an intentional collision course.

Two details are load-bearing:

- The behind test uses the **body frame** (`-dx sin(yaw) - dz cos(yaw)`), not
  `ctx.ego_fwd_*`. That pair flips with travel direction (`build_arc`
  normalises reversing to positive speed), so a trailer being backed under
  would read as "ahead" and pass.
- Trailers **ahead** of the cab are never touched. Rolling into the back of a
  parked trailer at 10-15 km/h is a labelled TP class in the corpus
  (`1df08197`, `ced27cc6`, `84fafd65`, `541030ee`, `3fc7738c`, `4ba23e1c`);
  a blanket low-speed trailer ignore turned all six into misses for +143
  corpus points.

Latched ids bypass the stage, so an event that engaged above the floor keeps
its pipeline seat and runs to completion instead of releasing the brake as
ego decelerates through 20 km/h.

Corpus: -324.00 to -342.30 over 784 clips. FP 40 to 34, TP and FN unchanged.
The six cleared are `c6595282`, `08223dda`, `db1ae7e7`, `97f813ce`,
`b295e45f`, `638920e7`, plus a partial on `aeaa0d6c`.

### `LaneClassifier`: canonical lane primitive

`LaneClassifier` is the first stage to populate all geometry fields. It uses
`project_to_ego_arc()` from `core/aeb/lane_frame.py` to compute the arc-projected
lateral offset. For curved ego arcs, the returned `d_abs` is the **maximum** of
the circle-offset and the straight-line heading offset. This prevents a tight ego
turn from projecting an opposite-lane vehicle into the EGO bucket.

Lane thresholds (`cal.lane_half_width=1.95 m`, `cal.lane_separation=3.9 m`):

| d_abs | Lane |
|-------|------|
| ≤ 1.95 m | `EGO` |
| 1.95–1.95 m | `ADJACENT` (empty range: no ADJACENT in practice) |
| 1.95–7.8 m | `OPPOSITE_OR_OUTER` |
| > 7.8 m | `OFF_ROAD` |

### Travel frame: reversing targets

Target arcs have always moved along the direction of travel (`ArcPath.build` flips
`fwd` for negative speed), but the regime flags that choose which filters apply
(`head_on`, `near_head_on`, `co_directional`) were read off the **heading**. A
reversing truck therefore sat in a regime that contradicted its own arc:

- Clip d80936f9: a TMP truck facing ego at an angle (heading `fwd_dot` -0.67)
  backed across ego's lane at 2.9 m/s. The heading frame called it oncoming in
  its own lane, so `OppositeLaneFilter` and the 3.9 m head-on lateral gap
  dropped it and the arc assumed it would stop at `full_brake_decel`. It brakes
  since the TMP speed floor went (§4); at road speed the same pose is scenario
  `tp_reversing_truck_backs_across_path`.
- Clip 66874532: a rig heading ego's way (`fwd_dot` +0.85) backed diagonally into
  ego's lane at 4.5 m/s. The heading frame got that one right by accident: it
  read co-directional, which is the one class that was not wrong for it.

The rule has two halves, and both are needed:

1. **Regimes follow travel.** `travel_sign(v.speed, cal)` is -1 once the signed
   speed is below `-cal.reversing_speed_ms` (1.0 m/s, the same line
   `sweep_pass_max_target_speed` draws for "stationary"), and `fwd_dot` is taken
   against the travel direction everywhere a regime is decided: `LaneClassifier`,
   the collision-data helper (both copies), Fix D damping, follow-threat and
   `clip_replay`. Products that turn `fwd_dot` back into a velocity use
   `ctx.v_travel_speed`, so `speed * fwd_dot` keeps meaning velocity along ego.
   Target velocity itself stays `v.speed * heading`, which was always right.
2. **A reversing target is never oncoming.** `head_on` and `near_head_on` are
   forced false for it. Every oncoming rule models a driver proceeding along a
   road who can see ego: `OppositeLaneFilter` (keeps its lane or steers away),
   the head-on lateral gap (§8), the full-brake target arc, the oncoming risk
   and warn persistence windows, and the head-on LOS bar. None of that
   describes a truck backing up. Travel frame alone moved 66874532 into
   `OppositeLaneFilter` and turned a severity-4 TP into a miss; the scenario
   `tp_reversing_rig_backs_into_lane` pins the warn time that exposes it.

`TmpCrossTrafficFilter` also skips reversing targets by name: it models a TMP
driver sweeping through a junction. Geometric stages
(`CoDirectionalDivergeFilter`, `TurningCrossTrafficFilter`,
`OutOfLaneParallelFilter`, `EgoEvasionFilter`) run unchanged in the travel frame.

`_body_centreline_d_abs` samples along the heading (`arc.yaw_rad`), not
`arc.fwd_*`: capsule extents are heading-relative, so the travel `fwd` mirrored
the samples off a reversing body. `TmpCrossTrafficFilter`'s sweep arc is rebuilt
with the sign of `v.speed`, since `ArcPath.speed` is stored as `|speed|`.

The radar side of the same clip is in `core/radar/README.md` (position
mismatch): before it, a reversing TMP vehicle was frozen 5 frames in 6 and read at
about half its speed, so none of the above could see it clearly anyway.

**Measured** (pre-change baseline -> radar run rule plus travel frame, 810 local /
491 remote clips): local -386.93 -> -421.15, remote +358.71 -> +326.27. Misses to
TP: 5f0da738, 0a5eacdc; 9cc70333 miss to late; 4cb90214, 626d28b6 and 888b45fd FP
to silent, a823f720 false warn to silent. No verdict got worse. ebb1e8cf (labelled
FP for parked bodies) brakes 0.9 s longer, on a real TMP truck reversing across
ego's path about 6 m ahead.

### `OppositeLaneFilter`

Applies to `head_on` vehicles (`fwd_dot < cal.head_on_dot=-0.7`), and to
`near_head_on` for the **body-separation** fast path only (collide can start
before `fd` crosses `head_on_dot`).

1. Lane check: `own_lane = ctx.lane in (OPPOSITE_OR_OUTER, OFF_ROAD)`
2. Body-separation fast path: if pose `d_abs >= clear_bar - oncoming_body_sep_soft_m`
   and the measured miss agrees, suppress (also when lane reads `EGO` under the
   soft bar: corner-pull adjacent). Skip when `oncoming_closing_into` (below)
   or when `max_evasion_lat_g` refuses (physically unavoidable closing). Opp
   arms max-g refuse at 7 m by default; targets ≥ `max_evasion_opp_fast_kmh`
   (60) use the lower `max_evasion_min_lat_m_opp_fast` (4.5) arm.
3. Evasion arc test (`head_on` only): for each target arc, build two curvature-offset arcs
   (`base_curvature ± delta_kappa_t`, `decel=0`). If either clears `ego_arc`, suppress.
   - `delta_kappa_t = min(evasion_g_oncoming / v², evasion_max_dkappa)`, scaled by
     `opposite_lane_kappa_scale` when `own_lane`.
   - Fix B: `delta_kappa_t = max(delta_kappa_t, min(|ego_curvature|, shared_turn_max_kappa))`
     when `own_lane` and ego is turning, **except** when CBDR miss is closing
     fast while ego turns (below).

**Turn-into-path (CBDR miss rate).** Ego steering into oncoming can inflate
arc `d_abs` while the measured miss shrinks (clip `e0fd28b3`: `d_miss` rate
about −5.6 m/s). Closing predicate: `|ego_curvature| >= turning_diverge_kappa`,
`d_miss_rate <= oncoming_closing_dmiss_rate_mps` (−1.5 m/s), straight-frame
`|lat| < oncoming_closing_lat_m` (0.85 m), and arc inflation
`d_abs >= |lat| * oncoming_closing_dabs_lat_ratio` (honest adjacent stays
body-sep; turn-into with inflated `d_abs` still skips). On that course skip
body-sep and Fix B κ expansion; also skip engagement-entry LOS / turn
extrapolation vetoes so warn can promote to brake. Evasion clearance still may
suppress. Colliding closing targets also earn `certain_geom` for instant engage.
`OppositeLaneFilterMirrored` stays `Lane.EGO` only.
The whole stage runs inside the avoidability gate's oncoming scope (below):
a drop of a car whose measured line closes through ego's width ends at the
braking deadline.

**Oncoming pose (2026-11-29, Lukas; not yet confirmed in game).** A parallel
oncoming car (`fwd_dot <= -oncoming_pose_min_dot`, -0.95) that sits
`oncoming_pose_led_m` (4.5 m) or more off ego's straight line, off ego's arc
(`project_to_ego_arc`) and, while ego turns, off its circle is judged by its
pose: `oncoming_pose_clear` (`core/aeb/mover_scan.py`) counts as a measured clear
in the body-separation test, and the avoidability gate's oncoming scope does not
release it. Mostly TruckersMP cars passing in the next lane, where a 0.6 s fit of
the netcode's positions reads a line through ego. Corpus without a map, against
`fccd6ce`: 11 false-brake clips cleared, `a77a2a81` (sev 3, a real but minor
threat) and `e9d61021` (sev 2, accepted) lost, `f159b6da` (sev 5) brakes 0.55 s
later inside its 0.95 s window, every other positive within 0.08 s. Replayed with
the local map: 7 cleared, `a77a2a81` lost, `7c255f8d` (sev 3) 0.41 s later, still
inside its window, `f159b6da` unchanged. Measured and not kept: 3.9 m (15 cleared, also lost `f173fc47`, sev 5, a real threat, and
`3fa195fd`; `a9da39b8` 0.48 s late), and the circle alone (22 cleared, 20 lost:
it also took cars straight ahead of a turning ego). Lukas's review of the class
(`review_oncoming_2026-11-29.txt`) found real threats from 5 to 6.5 m to the side
(`d4c77493`, `dfec7c86`). Both still brake at the same tick: `d4c77493` was angled
and then inside 4.5 m, and `dfec7c86`, which the test clears, is braked through
the stage's other tests. So do not widen the heading band or lower the distance
without a corpus run and that review. With the
map the lane keep stage does not separate this class either: the false brakes
that pass every lane keep gate have the same room and free margin as about 16
positives. Nor does the sender's own SDK velocity (radar §19) in place of the 0.6 s
position fit (67 TruckersMP clips carrying it): its line sits a median 0.25 m from
the pose heading's, predicts the pass no better (2.66 against 2.86 m median
error), and as a clear test at the body bar plus 1 m it cleared 6 more false-brake
clips for `98f3cf6e` and `dbf66b2f`, a car that turned into ego.

**Oncoming pose on a shared bend (2026-11-30, not yet confirmed in game).** On a
bend the straight-line and `fwd_dot` tests above never hold for a car in its own
lane: the bend turns it off ego's heading and brings it onto ego's straight line.
While ego turns at `oncoming_pose_bend_min_kappa` (0.002, a radius of 500 m or
less) the pose test also passes a car that sits `oncoming_pose_led_m` or more off
ego's circle, ahead along it, and runs against the circle's tangent where it is
within `oncoming_pose_bend_deg` (12). Measured without a map against `7c902bc`:
8 false-brake clips and 1 stray cleared, no positive lost by the score, but
`768ab99a` (sev 1) no longer brakes (geometry still engages in its window) and
`e5b79e2a`, `72d988db` and `93ff68cd` brake 0.31, 0.20 and 0.17 s later. Without
the curvature floor it also took `3fa195fd`, `0ef3c38d` and `c3d46655`, all on
near-straight road (radius 600 to 1600 m); 20 degrees cleared 4 more and lost
`9deddc3d`.

**Shared bend beats the `|lat|` collapse.** `|lat|` is measured against ego's
straight-ahead axis, so mid-corner it sweeps through zero on *every* oncoming
pass while the arc offset stays a full lane wide. That is what made clip
`7d76e26d` brake: `d_abs` held 6.95 m against a 2.46 m body bar for the whole
approach, and the only signal that disagreed was `|lat|` grazing 0.16 m for four
ticks. `lane_frame.shares_bend` exits the predicate first: the target must be turning
(`|v_curvature| >= turning_diverge_kappa`) at `oncoming_shared_bend_ratio` (0.5)
or more of ego's `|κ|`, which says it is following the same road and the wide
arc offset is real rather than ego's held steer extrapolated. Measured ratios:
`7d76e26d` 0.73-0.97 and `458b8166` 0.97-1.07 on the bend, against 0.00-0.04 for
the turn-into TP `e0fd28b3`, whose oncoming target runs straight (`|v_curvature|`
under 0.002) while ego turns at 0.05-0.06.

**No sign test, deliberately.** Two vehicles meeting on one bend usually carry
*opposite*-signed curvature, because each signs its own travel direction: over
the corpus, 89.8% of head-on ticks with both vehicles turning inside 40 m are
opposite-signed (n=34154). Requiring agreement would miss most real shared
bends, and requiring disagreement would miss `7d76e26d` itself, which is
same-signed. The magnitude ratio carries the whole test and stays correct under
either convention. `CoDirectionalDivergeFilter` Fix C does use a sign test, but
it compares co-directional traffic, where both vehicles sign the same way.

**Bend miss (2026-11-25).** The CBDR line assumes both vehicles drive straight. On
a bend that is false, and for the car in the inner lane the straight line sweeps
through ego's centre on every pass: two cars on concentric lanes 5.5 m apart
(radius 178 m, 11.6 and 26.2 m/s) read 0.28 m at 60 m apart. That is what braked
`132557d1` (an oncoming truck at 94 km/h a lane over on a gentle bend, line 0.97 to
0.13 m, map lane 5.5 m over the whole pass): the body-sep fast path refused on the
measured band and the oncoming gate released the drop.
`thread._los_bend_shift` fits the same LOS window in Cartesian form and returns how far
bending the extrapolation by each vehicle's own turn (ego's path curvature, the
target's blended curvature) moves the closest approach; `d_miss_bend` is the
straight line plus that shift. It is read only on a shared road bend: `shares_bend`
holds, both curvatures lie between `los_bend_min_kappa` (0.004) and
`los_bend_max_kappa` (0.015), and ego's curvature held within `los_bend_steady_kappa`
(0.003) over the LOS window (`_steady_kappa`). `filters.bend_miss`
is the wider of the two lines, read by body-sep's measured agreement and by both gate
scopes (oncoming, TMP crossing): the bent line can only agree with a pose that says
clear and only keep a drop. The LOS veto, the extrapolation veto, TmpCross's LOS keep
and the gates' body test keep the straight line. `los_bend_miss_enabled` False is
the old behaviour.

Measured and not kept (983-clip subset with the map): the Cartesian bent line as the
miss itself, ego's turn counted without a shared bend, and junction-turn curvature.
Together they cleared about 40 false brakes on the subset but lost 9 labelled
positives at 36 to 60 each (`c84e4989`, `9b2eac5b`, `05d140ae`, `aaf430a8`,
`fec92301`, `0e80305a`): the straight polar fit reads short at high closing speed,
and that bias is what catches an oncoming car drifting in; ego's own turn at the
onset of a swerve (`9b2eac5b`, -0.007 rising to -0.05) bent the line clear of a car
it then met; a junction turner straightens out (`249e9d51` lost its brake). Without
the two floors and ego's steadiness a TMP curvature blip (0.015 then 0.002) moved
`01e038e7`'s brake 0.27 s later and a 0.007 one lost `6990e48a`. A steadiness test on
the target's curvature too lost `132557d1` itself (the truck's curvature ramps into
the bend); ego's steadiness costs `39b3bcbb` and `931d4268` (ego still turning in).
Do not widen the scope without a full map corpus run on those clips. Also measured and
not kept: the TMP crossing scope's head-on offset read off ego's arc instead of the
straight-ahead axis (`810432e1`, 0.4 m ahead, 3 m off the arc) lost `94625253` without
the map, a head-on car 0.15 m off the axis and 0.6 m off a barely curved arc. `78456931` (tp) keeps
its 4.47 s brake on the lead; only the tail after its window goes, held at HEAD by a
truck passing 5.2 m clear on the bend.

### `CoDirectionalDivergeFilter`

Applies only to `co_directional` vehicles (`fwd_dot > cal.co_directional_dot=0.7`).
For each arc with `speed > 0.5 m/s` evaluate `_is_approaching` at the hit point
(lookahead `co_dir_diverge_lookahead_s=0.25 s`). **Suppress only when every
colliding body of the rig diverges** (the first approaching arc passes the rig):
a tractor pulling into the outer lane genuinely diverges, but if its trailer is
still closing in ego's lane the rig is a real rear-end course, and vetoing on the
cab arc (evaluated first) would drop the approaching trailer with it (crash clip
434f0401).
Extended lookahead (`dynamic_horizon × co_same_turn_lookahead_scale=0.5`) when
all four conditions hold: vehicle in outer lane, both curvatures above threshold,
same curvature sign.

**Trailer-in-lane rescue.** The lane primitive (`ctx.lane`) keys off the tractor
reference point only, so a long trailer swung across ego's lane while its tractor
rides the outer lane of a shared curve reads as EGO-lane-clear: the extended
lookahead then extrapolates the whole rig away as "diverging" and suppresses a
genuine rear-end until the cab crosses into ego's lane at contact (crash clip
434f0401). `_any_body_in_ego_lane` samples each arc's rigid body capsule
centreline (rear→front) at `t=0`; when any body is physically inside
`lane_half_width`, the same-turn extended lookahead is dropped and the in-lane
dip check is armed. The centreline (no body half-width) is used so a
corridor-grazing outer-lane body is not miscounted as in-lane
(`fp_co_directional_outer_lane` stays suppressed). Regression scenario:
`tp_trailer_in_lane_shared_curve`. The same primitive gates the equivalent
tractor-based lane checks in `OutOfLaneParallelFilter` and `EgoEvasionFilter`.

**Pass-through dip check (in-lane only).** The `_is_approaching` endpoint
comparison alone inverts for fast closers: the hit time is the capsule
contact moment (bumper gap ≈ the effective corridor margin since the
cap-alignment fix), so a modest closing speed already carries the `t + dt`
sample beyond the target, center distance grows again, and a lead about to
be rear-ended reads as "diverging" (FN clip fbc397b3: 97 km/h ego suppressed
a 20 km/h in-lane lead until impact, back when the padded contact distance
still put the inversion near ~70 km/h closing). Fix:
`_is_approaching` samples `cal.diverge_dip_samples` points across the
window; when `dip_active` and any sample's center distance drops below the
sum of the body half-widths (no corridor margin), the extrapolated bodies
overlap and the pair counts as approaching regardless of the endpoints.
`dip_active` is `ctx.lane == Lane.EGO` in `TurningCrossTrafficFilter`, and
`ctx.lane == Lane.EGO or in_lane_body` in this stage (see the trailer-in-lane
rescue above): for out-of-lane targets with no body in ego's lane an
extrapolated body overlap is usually a constant-curvature artifact (e.g.
overtaking a slower outer-lane vehicle in a shared turn:
`fp_co_directional_outer_lane`), which is exactly what the filter exists to
suppress. Regression scenario: `tp_fast_closing_lead` (80 km/h closing, in-lane).

### `OutOfLaneParallelFilter`

Suppresses co-directional / stationary traffic whose body stays out of ego's
lane: the capsule collision body registers a grazing corridor overlap for a
long vehicle driving or parked alongside ego that the point model mostly
missed. A target whose centre never enters ego's lane over the horizon
(arc-projected offset stays above `lane_half_width`) is lane-keeping adjacent
traffic or a roadside object, not a collision course. Head-on own-lane
oncoming is handled by `OppositeLaneFilter`; follow / latched threats and any
body sample already in the EGO band (trailer swung into path, clip 434f0401)
are exempt.

**Stationary adjacent straddle.** An angled parked body can put the reference
pose (or a shallow centreline graze) in `Lane.EGO` while the far end sits in
the adjacent lane (clip `82acb8e8`: samples ~1.0–3.5 m). When
`min(d_abs)` in `(stationary_ool_graze_min_m, stationary_ool_graze_max_m]` and
`max(d_abs)` in `[lane_half_width * stationary_ool_span_scale, lane_separation]`,
suppress as roadside. Stationary centre scans also use `v.position` instead of the
body-offset `arc.start`, which otherwise fakes an in-lane centre.

**Rear-overtaker early suppress.** Faster co-directional traffic approaching
from behind in another lane (`v·ego_fwd > ego_speed` and `dx·ego_fwd < 0`) is
suppressed *before* the predicted-centre scan. That scan is circular: it
projects onto the same bent ego arc that manufactures the phantom capsule
hit, so it leaks exactly on the wiggle ticks that create the FP (passing
clips f0b2ace6 / 02642609). A genuine cut-in brings its body into the EGO
band and is not suppressed here; braking_worsens covers the same class if
anything still reaches collision eval.

**LOS keep.** The centre scan judges the body on ego's predicted arc; the measured
line of sight can disagree. A body whose CBDR miss (`d_miss`, centre to centre) is
under `out_of_lane_los_keep_m` (1.95 m) and not opening (`d_miss_rate <=
out_of_lane_los_keep_rate_mps`, 0) is kept, but only within
`out_of_lane_los_keep_range_m` (20 m), where a straight-line miss still holds on a
bend, and only while it sits at least `out_of_lane_los_keep_min_lat_m` (2.2 m) to
ego's side. Corpus 2026-10-25: `9dd61ad5`, `23b45d39`, `bfbb018d` FN to TP;
`2b98649d` TN to FP and `a6b22e0f` to a false warn. Without the range the keep added
15 worse clips, the false brakes about 50 m out on bends; without the lateral bar,
bodies at ego's lane edge added stray onsets (`caaa583f`, `261c0185`).

**Mover lane-entry scan (2026-11-29, Lukas: widen the movement allowed between lanes).**
The centre scan holds the target's measured curvature for the whole 2.5 to 3 s arc. At road
speed that turns a small curvature error into lanes of sideways travel (0.001 1/m is 2.8 m at
90 km/h and 3 s), so a car steady a lane or two over, or one that ends its lane change in the
next lane, was "predicted" into ego's lane. For a co-directional mover whose centre is
`out_of_lane_mover_scan_min_d_m` (3.9 m, one lane) or more off ego's arc while ego drives
`out_of_lane_mover_scan_min_kmh` (40 km/h) or faster, the scan believes the arc only
`out_of_lane_mover_scan_s` (1.5 s) ahead, `out_of_lane_mover_far_scan_s` (1.0 s) from
`out_of_lane_mover_far_d_m` (7 m), with its curvature capped at
`out_of_lane_mover_max_lat_ms2` (3 m/s^2 sideways, more than a lane change or a road bend at
that speed asks). The scan runs every frame, so a car that keeps coming is caught as it does.
Closer movers, town speed, stationary bodies and every bypass above are unchanged;
`out_of_lane_mover_scan_s = None` is the old scan.

Measured on 4726 labelled clips without the map: 31 false-brake clips and 3 stray brakes in
positives go, 2 false warns go silent, nothing new brakes. Two positives are lost, `9bfd3174`
(slow TMP truck a lane over) and `3124dbad` (AI truck a lane over while ego passes), both a
vehicle that stays 4 to 5 m to the side; `d35e8a03` is gained. With the map (the lane rules
already drop part of the class) it is 15 false-brake clips and 2 strays, the same two
positives lost and nothing new braking. The cost is reaction on cut-ins
from a lane or more over, by decision: 25 positives brake later, median 0.2 s (`978f28ce`
+0.48 s, `48cf23e7` +0.41, `c7ff95e9` +0.34), and `b3acc7b2` loses its first brake, for a TMP
car 4 m to the side, keeping the one at 8.08 s. What was measured and not kept:
the short scan for every mover (11 positives lost), the gate at 3.5 m (`b4d0cb45` lost), a
1.2 s scan (9 lost), a 1.0 s tier from 5.5 or 6 m (`f1e5faf1`, a TMP truck merging across two
lanes at 5 m/s), a 2.0 or 2.5 m/s^2 cap (`993fdee4`, `68ca7d28`), and a stricter out-of-lane
seat for the follow flag (22 more misses). Against the recorded future of every
co-directional mover in 1600 clips, other path models did not do better: holding the
straight heading, fading the curvature toward ego's, a yaw-rate fit or the course over ground
for the heading each moved false lane entries by 10 % or less for as many real entries
missed. The horizon is the lever: 1.5 s halves false entries and still catches 92 % of the
entries that happen within 1.5 s. Enforced by `tests/aeb/test_out_of_lane_mover_scan.py`.

**The scan outranks two bypasses (2026-11-29, Lukas: 60 false-brake clips against the
released build).** Most of what was left in the class never reached the scan: the follow flag
(a slowing car whose arc offset shrinks 0.3 m/s or more gets it) and the LOS keep both pass a
car before it. For a mover the scan already applies to that also sits a lane off ego's arc by
the circle (`far_lane_mover`, so a lead round a bend, far off ego's straight line but on its
circle, keeps both), drives `out_of_lane_mover_bypass_min_kmh` (30 km/h) or faster and points
within `out_of_lane_mover_bypass_min_dot` (0.85, 32 degrees) of ego's heading, the scan
decides (`out_of_lane_mover_follow_scan`, `out_of_lane_mover_los_scan`). The follow flag still
exempts it from `CoDirectionalDivergeFilter` and still sets its arc decel. A car crossing at
`out_of_lane_mover_far_max_closing_ms` (5 m/s) or more sideways toward ego keeps the 1.5 s scan
past 7 m: the 1.0 s tier delayed `68ca7d28`'s brake 0.22 s and nearly lost it.

Measured against the released build without the map, everything in this section together: 58
false-brake clips and 7 strays go, 2 false warns go silent, nothing new brakes. Three positives
are lost: `9bfd3174` (reviewed, fine), `44f52060` (car 4 m to the side, 6 m ahead, parallel) and
`9c01eec7` (TMP car 6.5 m to the side), all severity 1 to 3. With the map: 32 false-brake clips
and 5 strays, `9bfd3174` and `9c01eec7` lost, nothing new braking. The bypass step alone makes 12
positives brake later, median 0.44 s, `20bacdce` +1.1 s and `9485c0fc` losing its first brake.
Measured and not kept: dropping both bypasses with no speed or heading floor (15 positives
lost, mostly slow junction and merge traffic), a 35 km/h floor (5 lost), the follow bypass
alone (12 lost) and a 0.95 heading floor (3 fewer false brakes, nothing more kept). Enforced by
`tests/aeb/test_out_of_lane_mover_bypass.py`.

### `TurnCompletionFilter`

A car coming out of a side road and turning into the oncoming lane is measured
mid-turn: heading 95-125 degrees off ego's, curvature 0.02-0.08 1/m. Every target
arc holds that curvature for the whole horizon, so the arc keeps rotating past
anti-parallel and curls into ego's lane, where the real car straightens out
5-13 m to ego's side. Fix D (`_dampen_turning_curvature`) only divides the
curvature by 3 and stops acting at `fwd_dot <= near_head_on_dot`, so these reached
collision evaluation and the clearance demand read the ceiling. This was the
largest single shape among labelled crossing false brakes (42 of 78 by the cluster
read), and only 8 of 95 crossing true positives looked like it.

The stage predicts the turn the way it ends: rotate at the measured `|v_curvature|`
until the heading is anti-parallel to ego, then hold it. It suppresses only when
that path, sampled at the body centre and both ends, never comes within
`ego_hw + target_hw + corridor_margin + turn_complete_clear_m` (0 m: the corridor the hit test itself uses) of ego's arc
anywhere along ego's reach. A car turning across ego's lane to reach the far lane
crosses the corridor on that path and is kept, whatever the timing. Scope, each
condition failing toward the brake:

- Moving (`turn_complete_min_speed_ms`, 2 m/s), turning at least
  `turn_complete_min_kappa` (0.008), not co-directional, not head-on, not reversing.
- Turning toward anti-parallel. A turn toward ego's heading (pulling out ahead) was
  measured with the same model and turned good intervention `a83af583` into a miss
  for no gain, so it stays out.
- Not latched, not follow-flagged, no trailer and not a trailer record (off-tracking
  puts a trailer inside the tractor's path).
- Not in `Lane.EGO` and no body sample in ego's lane band.

The turn direction comes from the target's own arc positions, not
`heading_at_dist`, which turns opposite to the motion on curved arcs (radar README
§8).

Measured (2026-10-24, 2629 scored clips, local and contributed stores): 9 false
positives to silent (`6ab6d921`, `8f7cc4ae`, `09f0f0dd`, `d7d06ad6`, `d24c3111`,
`5eb10077`, `c8492f1b`, `f4428a15`, `5614ec5e`), no positive moved. Curvature floor
0.02 cleared 6, 0.012 cleared 8, 0.006 nothing more. The pad started at 1.0 m;
1.0 and 0.5 clear the same nine, 0.25 one more (`fbd896b2`), and 0 a second
(`c626671f`), with no positive moved anywhere in that range, so the shipped pad is 0:
the predicted path only has to stay out of the corridor the hit test uses. Straight crossers that pass ahead of a slow ego are untouched: the
perpendicular halo sees them first by design (clearance-based demand).

**Settle lane (2026-11-30, not yet confirmed in game).** A held turn at the
measured curvature is the stage's guess, and a car turning in tightens its turn
mid-way, so the turn-then-hold path lands inside ego's short reach at walking pace
(`12dc00f0`: a car turning into ego's road passed 5 m to its side, the held turn
ended 0.1 m from ego's line). A driver expects it to end in the lane on its own
side. So a turner that still sits `turn_settle_lane_m` (3.9 m, a lane) or more off
ego's path settles there: samples inside the corridor bar no longer keep it while
they stay on the side it is on, and a path that crosses ego's line (a car turning
across to the far lane) is kept as before. Rigs (a tractor with trailers or a
trailer record) take the settle path too (`turn_settle_rigs`): a turn into the
lane on its own side off-tracks away from ego's line. Never for a
`crash_confirmed` car: a spinning wreck reads as a turner (`b828cd28`). Measured
without a map against `7c902bc`: 23 false-brake clips and 1 stray cleared, no
positive lost by the score, but brake onsets moved: `d1669e4e` (sev 1) 0.47 s later
inside its window, `4df14e14` (sev 5, already after its window) 0.42 s later, and
the rigs part took the only in-window brake of `b0f9c7ce` (sev 2) and the late
brake of `b6edb8ab` (sev 1); both keep geometry in the window, so the score still
counts them. The rigs part alone is 8 of the 23 clips. 3.0 m clears the same
clips. Head-on turners (`fwd_dot` past -0.7) were measured and not kept: 11 more
cleared for 15 positives lost.

**Tightened settle (2026-12-03, Lukas: filter the whole class of side turners swinging toward
ego, not one clip; not yet confirmed in game).** Mid-turn the measured curvature is a fraction
of the curvature the turn ends on: drivers start gently and tighten into the lane. Held at the
measured curvature the turn sweeps across ego's line, so every settler was kept until it had
nearly finished turning, by which time AEB had braked (`5651382b`: an AI truck out of a side
road on the left, 12.6 m off at 28 km/h turning at 0.058 1/m, braked 9.4 m/s^2 at 74 km/h for
0.5 s; it passed 5.4 m left). A settler whose held turn crosses ego's line is now asked the
question a driver asks: can it still finish its turn clear of ego with a turn traffic makes?
The stage reruns the turn-then-hold path at the tightest curvature three caps allow
(`turn_settle_tighten_scale`, 3 times its own curvature, so a straight crosser is never guessed
into a turn; `turn_settle_tighten_ms2`, 7.5 m/s^2 sideways; `turn_settle_tighten_max_kappa`,
0.15 1/m) and drops the target only when that path keeps every body sample out of the corridor
bar, not merely on its own side: the close swing-ins the corpus labels as threats ended 1.8 to
3.2 m from ego's line (`d5f39aa2`, `faf8d27e`), the settlers 4 to 18 m. A measured line inside
ego's half width closing at `turn_settle_tighten_keep_rate_mps` (-1.0 m/s) or faster keeps the
target (`533ee71b`). The caps are the measured turn envelope of traffic, not a fit: over 600
clips, turning AI cars at 6 to 12 m/s pull 7.6 to 9.5 m/s^2 sideways at p99 and AI trucks 5.7
to 7.1, curvature p90 0.08 to 0.1 and p99 0.1 to 0.2.

Measured against `235dfcb` without a map: 19 false-brake clips cleared, no stray onset added,
`2d0b1a3d` (sev 1, a truck crossing ahead of ego in a right bend, closest real gap 13.4 m)
lost, `efc13cec` (sev 5) loses only its brake 1.5 s before its window, `533ee71b` and
`65b46b8a` (sev 1) brake 0.11 and 0.04 s later inside their windows. With the map: 14 cleared
(the map already cleared the rest), `fe811101` (tn) no longer brakes, the same single loss. On
811 unlabelled clips since 1.2.0-preview.1 five brakes of the class went (`5651382b`,
`62a940ad`, `66bb1623`, `878c3cf1`, `bdb29c30`) and nothing else moved. A first draft (1.5
times its curvature, 4 m/s^2, on its own side only) cleared 7. What the stage cannot see: a
turner whose turn is not yet measurable at the onset (`|v_curvature|` under
`turn_complete_min_kappa`; 13 labelled false brakes, e.g. `13c1cd55`, `b961f8c4`) is a straight
crosser aimed at ego until it turns. Those slow about 9 km/h over 2 s on a measured line that is
not closing, but so do real crossers (`e46cb09b`, `7214bc39`, `c45171d1`), so they are left to
the map's junction layout.

### `EgoSettleFilter`

The mirror of the settle lane, for ego (2026-11-30, not yet confirmed in game).
Ego turning onto a road (`|ego_curvature| >= ego_settle_min_kappa`, 0.01) has its
own arc curl through the traffic on that road, while the driver will straighten
out in a lane of it. The stage turns ego at its measured curvature until it runs
parallel to a straight target (`|v_curvature|` under `turn_complete_min_kappa`),
then holds that heading 30 m. When ego ends running against the target and that
whole path stays `ego_settle_lane_m` (3.0 m) or more off the target's straight
line, the target is dropped. Kept: a turn that ends running with the target (ego
merging into its flow), a path that crosses or nears its line, a co-directional,
reversing, slow (under 2 m/s), turning, latched, follow-flagged or
crash-confirmed target, and any body in ego's lane. It runs bare after
`TurnCompletionFilter`. Measured without a map: 13 false-brake clips cleared
(`63a3b938`, `c8861dfa`: ego turning right onto a main road, a car passing in the
far lane) and a stray, no positive lost (`d9ad4c64` brakes 0.11 s later; on the map
replay `4389976a`, sev 5, brakes 0.45 s later); 2.5 m cleared one more and made
`1634d4eb` late. Keeping a car whose measured line already runs through ego's width
gave `4389976a` back and undid 10 of the 13: the stage exists to overrule that line.

### `TightTurnFilter`

At walking pace in a tight turn (`|ego_curvature| >= tight_turn_min_kappa`, 0.1
1/m, a radius of 10 m or less) ego's arc wraps round within the horizon and sweeps
onto parked and slow bodies beside the turn. The measured line of sight says
whether ego is closing on the body: a known track whose miss is not closing
(`d_miss_rate >= tight_turn_min_rate_mps`, 0) drops it, latched and follow-flagged
ids excepted. Like the gated stages the drop ends at the braking deadline when
the measured line passes through the body (`core/aeb/turn_completion.py`).
Measured 2026-10-25 on the per-onset traces: every true positive in a turn that
tight was closing at -1.4 m/s or faster; corpus `346fe93a` and `ed1e366a` FP to
TN, nothing worse. It runs bare after `BendChainFilter`, before
`EgoEvasionFilter`.

### `TmpCrossTrafficFilter`

TMP-only filter that absorbs MP-data uncertainty for routine intersection
maneuvers. TMP position/yaw/curvature snapshots are jittered enough that an
in-progress turn at a side road can briefly project an arc through ego's lane
even though the actual MP target is sweeping past. Applies to TMP vehicles
(`v.is_tmp=True`) that aren't co-directional and have non-trivial speed. For
each target arc with a collision hit, build a non-braked "sweep" arc from the
snapshot's `(start, yaw, curvature, speed)`, then branch on how trustworthy
the snapshot's motion is (`ctx.v_curvature`):

- **Straight snapshot** (`|v_curvature| < turning_diverge_kappa`): the motion
  is trustworthy, so decide on the geometry directly. Take the closest approach
  of the two reference **centres** over the horizon (ego arc vs sweep arc). If
  they genuinely meet (`d_min <= cal.tmp_cross_center_hit_dist`) it is a real
  T-bone → **pass** (brake). If the centres miss (the collision is only the
  target's long body grazing ego's corridor as it sweeps clear) → **suppress**.
- **Turning snapshot** (`|v_curvature| >= turning_diverge_kappa`): the jittered
  curvature makes the predicted centre path unreliable, so keep the full-horizon
  endpoint-lane test. Endpoint in `OPPOSITE_OR_OUTER` / `OFF_ROAD` → the target
  sweeps clear → **suppress**; endpoint in `Lane.EGO` → real continuing threat →
  **pass**.

The split fixes a false negative in the old design, which used the endpoint
test for **all** TMP cross-traffic. The endpoint answers "where does the target
*end up* at the 3 s horizon", not "does it occupy ego's lane *when ego
arrives*". A genuine straight perpendicular crosser on a dead-center collision
course always ends tens of metres past ego's lane at the endpoint, so it was
suppressed at every range (no warn, no brake in TMP sessions until the crosser's
measured speed dropped: corpus FN clip ffd29f9e). The centre-miss test answers
the correct question for the trustworthy straight case: a real collision brings
the reference centres to ~0 m, a body-only graze keeps them metres apart. The
turning branch is unchanged and still suppresses the mid-turn jitter phantom
(regression `fp_tmp_side_road_right_turn` phase 2, `fp_cross_traffic_completing_turn`).

Optional `tmp_cross_in_corridor_pass`: when enabled, do not graze-suppress if the
body is already inside `|lat| ≤ lane_half_width` ahead with a closing (or unknown)
miss rate. Default off: max_evasion fail-closed covers the hard TMP twins without
the side-road FP cost. `max_evasion_lat_g` also refuses TmpCross suppress when
straight-frame `|lat|` clears `max_evasion_min_lat_m_tmp_cross` (3 m; Opp
uses the higher 7 m arm) and required lateral accel exceeds the truck
budget (physically unavoidable closing).

No imminence / TTB floor is used: the turning phantom persists to `hit ≈ 0`
(the jittered vehicle sweeps through ego's lane right up to closest approach),
so any positive "never suppress below this hit time" floor would leak that
regression. A turning TMP target that is genuinely on a collision course and
close-in relies on the engagement-certainty gate + TTB slam net downstream, not
this stage. That net never saw such a target: a suppressed vehicle reaches no
engagement test, so the stage dropped a slow left turner from 31.7 m to impact
(`249e9d51`). Since 2026-11-24 the stage runs inside `AvoidabilityGate`'s TMP
crossing scope ("Avoidability gate" below): the drop of a car coming at ego on a
measured line through ego's width ends at the braking deadline, which is a
deadline on the guess, not a hit-time floor on the stage.

**Why it could drop that car.** The stage drops every TMP hit it is handed unless
a keep recognises it; the 3 s end point is its only evidence of a phantom. In
`249e9d51` the max-evasion keep held the car to 33.5 m and switched off at 31.7 m,
where the car came inside its 3 m arm (steering clear still needed 4.6 m/s^2).
The LOS keep never applied: 4.0 to 4.6 m/s against its 6 m/s bar, outside 28 m
until 27.4 m, and from 27.9 m its closing test failed because `d_miss` is a
distance: once the line passes ego's centre `|d_miss|` grows again (0.02 to 0.85 m)
while the line stays inside ego. The turning branch's end point lay 5.8 to 8.9 m off
ego's path while the same path put the car 1.3 to 1.8 m off it at ego's arrival.

**LOS keep.** Both branches judge one jittered snapshot. The measured line of sight
averages the track over `los_veto_window_s`, so when it says the crosser is coming
at ego the stage keeps it: `d_miss` under `tmp_cross_los_keep_m` (1.5 m; 2.5 m,
`tmp_cross_los_keep_straight_m`, for a straight snapshot, the same bar as
`tmp_cross_center_hit_dist`), closing at `oncoming_closing_dmiss_rate_mps`
(-1.5 m/s), within `tmp_cross_los_keep_range_m` (28 m), and only for a real
crosser: `fwd_dot >= tmp_cross_los_keep_min_fwd_dot` (-0.9; a near head-on car
belongs to the oncoming stages) moving at `tmp_cross_los_keep_min_speed_ms`
(6 m/s) or more, so junction crawlers stay with the sweep tests. Corpus
2026-10-25: the bare keep turned 9 FN into TP for 25 worse clips; the range cut
that to 15, the `fwd_dot` and speed bars to one TN to FP (`98a28656`, the same
picture as the rescued `865b4db7`). The two bars are flat: -0.93 and 6.7 m/s
score the same.

Uses a freshly-built non-braking arc from the **undamped** `ctx.v_curvature`
(rather than `base_target_arc`) in both branches: the standard arc may be
truncated by target-side full-brake modeling at near-head-on angles, and its
Fix D over-rotation damping straightens the arc of a target genuinely sweeping
through a corner. Either one distorts the projected centre path and endpoint and
masks where the cross-traffic actually sweeps to.

Non-TMP targets bypass entirely: AI vehicles' arcs are deterministic and
already handled by `OppositeLaneFilter`, `TurningCrossTrafficFilter`, etc.
Reversing targets bypass too: the stage models a driver sweeping through a
junction, and its centre-miss graze test suppressed a rig backing into ego's lane.

### `CornerEntryStationaryFilter`

Suppresses stationary targets (`|speed| < sweep_pass_max_target_speed`) at
corner *entry* (`|ego_curvature| < turning_diverge_kappa`) when their pose
implies they sit on a curved road continuation rather than blocking ego's
straight-line path.

- Symmetric road-bend formula: `road_bend = acos(|fwd_dot|)`: folds oncoming
  (`fwd_dot ≈ -1`) and co-directional (`fwd_dot ≈ +1`) cases into `[0, π/2]`.
- Implied curvature `road_bend / dist` must exceed `corner_entry_min_implied_kappa`
  (0.005, both stages). It used to share `turning_diverge_kappa` (0.007), which
  left stopped TruckersMP queues 50-60 m out on a gentle bend (heading 15 degrees
  off, implied 0.0036-0.0044) to brake for (`d811181d`). Measured 2026-10-24 over
  2629 clips: 0.004 and 0.005 clear the same three false positives (`d811181d`,
  `84532316`, `8b916d74`) with no positive moved, 0.0035 one more, and 0.0025 turns
  true positive `c7546a38` into a miss. 0.005 is the end of that band furthest from
  the loss.
- **Mode A** (out-of-lane): vehicle in `OPPOSITE_OR_OUTER`/`OFF_ROAD` → suppress.
  Covers the original "around the bend" oncoming case, now also co-directional.
- **Mode B** (in-lane): vehicle in `Lane.EGO` → require geometric consistency
  with a curved continuation. Yaw-rotation direction must match lateral-offset
  direction, and `|dist · sin(road_bend / 2) − |lat_signed||` must fall within
  `corner_entry_lateral_tol`. Catches MP stopped queues whose lead vehicle
  projects to ego's straight axis but whose pose only makes sense on a curve.
- The chord test is a guess that the road bends away, so both stages run
  inside the avoidability gate (below), which ends the guess at the braking
  deadline (`3837af63`: the stage held a 54 km/h stop, now braked from 4.84 s
  instead of 5.11 s). An override that passed any closing CBDR miss inside
  the two bodies was measured against it and not kept: 27 points worse
  over the corpus, mostly longer false brakes beside parked cars, for two
  low-speed catches (`5bf156fe`, `7ec4ff63`) whose demand never left half of
  capacity.
- Latched ids skip **Mode B** (`lane == EGO`). Mode A's out-of-lane queue
  must stay suppressed even if a graze latched the id.
  Mode B's `implied_kappa = road_bend / dist` grows as range falls, so a few
  degrees of yaw error that was legal at 40 m fires at 17 m while AEB is
  already braking. Do not add an in-lane bypass here: Mode B *is* the in-lane
  case (`fp_mp_stationary_corner_entry`). `CornerEntryStationaryFilterMirrored`
  is Mode A. Follow-threat ids do pass it: a stopped in-path cut-in can sit in
  `OPPOSITE_OR_OUTER` while occupying the corridor (clip `c3c7a529`, d_abs ~4 m
  at bite).
- **Mode B passes on ego's road path** (`ctx.ego_arc.bent`, Road-bent
  trajectories). The plain pipeline judged the target first, and the map has
  already placed it in ego's lane round the bend, which is what Mode B guesses
  against. Since `056fd20` (floor 0.005) Mode B fired there and the R 150 scenes
  lost all their map gain. The exception cost nothing on the corpus (2026-11-10,
  10555 clips on the map: 42 changed, 18 brake earlier, 23 warn only, none
  later or removed, labelled cost unchanged).
- **A braked-for body still in ego's lane is never dropped** (Mode A, both
  stages). The lane bucket keys off the reference point, so a long or angled
  body whose centre reads `OPPOSITE_OR_OUTER` can still reach ego's lane. A
  latched id with a body centreline sample inside `lane_half_width` and ahead
  of ego's front (`_latched_body_in_lane`, shared with four more stages; see
  the latched-threat hold) passes Mode A; a queue whose body stays out of the
  band is still suppressed when latched.
  Without it the stage dropped the vehicle AEB was braking for whenever
  `|ego_curvature|` crossed `turning_diverge_kappa` mid-event: clip `da5dee09`
  released at 48 km/h 14 m short of a stopped truck (0.97 m off ego's driven
  line), and `16e65bcc` released for 0.27 s at 80 km/h. The headway hold
  removed in `59cc071` used to mask this. Measured over 2642 clips, releases
  above 20 km/h of a body on ego's recorded driven line fell 17 to 4
  (`CornerEntryStationaryFilter`) and 14 to 9 (`...Mirrored`), with no verdict
  change and no new engagement. **Entry is deliberately unchanged**: applying
  the same body test before engagement rescued two misses but braked for seven
  parked trailers and cars whose bodies reach the band at the roadside. The
  remaining Mirrored drops are mid-turn targets on ego's curved path, which
  `project_to_ego_arc`'s `max(d_arc, d_straight)` reads as out of lane.

### Avoidability gate: a guess may not outlive the braking deadline

`OutOfLaneParallelFilter`, `SweepPassFilter` and both corner-entry stages drop a
stationary body on a guess about ego's own path: the road bends away, ego is
sweeping past, the body is parked beside the lane. `build_pipeline` wraps each
in `AvoidabilityGate`. The guess stands while AEB could still stop short of the
body if it turns out wrong. Once the body's clearance demand reaches
`brake_deadline_ms2`, the demand at which AEB engaging now just stops (the
engage test at fraction 1: `capability_decel` less the downhill term), the drop
is overruled and the hit goes through normal collision evaluation. Bar, confirm
windows and engagement vetoes are unchanged.

Every condition fails toward the stage's own verdict:

| Condition | Why |
|-----------|-----|
| Parked by both the speed field and the raw position track (`v_ground_meas`, first to last LOS sample) | TMP can report 0 for a car pulling away (`addfcf09`: range 2.3 to 7.1 m at reported speed 0). Movers are out of scope: their unknown is the target, not ego's path, and an override on movers braked for crossers |
| Measured CBDR line passes through a body (`measured_miss_inside_body`) | Evidence the arc's hit is not extrapolation alone. Uses the real corners of the tractor and every trailer on the side facing ego's line: a symmetric reach with the trailer length added both ways put a trailer 10 m off the line inside (`24b77ccb`) |
| Predicted hit at `t > 0` | A body ego already overlaps (TMP ghosting beside ego) hits every path at once, and no brake or steer changes that (`addfcf09`, `e65b74ce`) |
| Clearance demand `>= brake_deadline_ms2` | Past this point, keeping the drop bets a collision on the guess |

**Why the brake side and not the steer side.** On the reported clips the body
was avoidable by plain unwinding (zero extra lateral load) almost to the end:
`cb0154bb` until 4.31 s, `ddf9b4fd` until 4.24 s. Meanwhile the demand passed
full capacity at 4.25 s and 4.04 s. The stages held a stopped car past the last
point where braking could still prevent the hit. A steer-limit gate was built
and measured first: suppress only while some constant curvature inside the
truck's grip clears the body, with grip from the corpus envelope (p99 of
`v^2 |kappa_meas|` over 3334 clips: 7.9 m/s^2 at 6.5 m/s rising to 11.9 at
30 m/s). It moved those two clips only to 4.35 s and 4.45 s, and a
constant-curvature fan under-counts real escapes such as turn-then-straighten,
so in yards it braked where the driver got through (`d6bb3129`, +0.7 s). With a
0.35 g budget on the change of curvature it also overrode last-second swerves
the driver completed (`9fa4c844`, `51d2b08d`, `280d4419`). Also measured and not
shipped: keeping the drop past the deadline while ego's curvature rate, run to
the hit, clears the bare body (a steer already under way). Corpus delta +0.02.

**What it does not cover.** The window between the engage bar and capacity,
where a guess still stands by design (`30ad90a1`: demand crosses the bar at
4.12 s, the deadline releases at 4.43 s, AEB brakes at 4.60 s after its confirm
windows, against 5.25 s without the gate). Moving targets outside the oncoming
and TMP crossing scopes (`736195a7` is held by the LOS veto, not by a stage).

**Corpus** (1366 labelled clips, 2026-10-06, engage bar at 0.50, without the
corner-entry override above):
-1464.08 to -1511.46. `7f76bcfa` FN to TP; `0248961e`, `4c94e5cb`, `ce8fb093`
FP to TN; `5bf156fe` late to FN and `7ec4ff63` TP to late (both under 30 km/h,
demand never past half of capacity); `24b77ccb` TN to FP for 0.45 s, a label to
review: it is an `auto_crash` clip whose speed falls 18.1 to 10.3 m/s at 8.00 s,
0.03 s after the predicted hit on vid 19's trailer. Cost-only: 23 true
positives better and 12 worse (11 of them lost the removed override's
earlier release), 19 false positives cheaper and 6 costlier (already braking, now
0.1 to 0.4 s sooner). On the bare stages `ddf9b4fd` braked at 4.82 s and
`cb0154bb` at 4.87 s; with the gate 4.21 s and 4.18 s, against label windows
opening at 4.17 s and 4.18 s.

**Oncoming scope (`OppositeLaneFilter`, card 128).** The body-separation and
evasion-arc drops are a guess too: that the oncoming car keeps to its own lane
or that someone steers clear. `build_pipeline` wraps the stage in
`AvoidabilityGate(..., oncoming=True)`, which swaps the stationarity condition
for `oncoming_drifting_in`: `head_on` or `near_head_on`, the measured CBDR line
inside ego's own half width (`d_miss <= ego_hw`, stricter than the body test
the stationary scope uses) and still closing (`d_miss_rate <=
oncoming_gate_dmiss_rate_mps`, -1.0 m/s), unless the oncoming pose test
(`OppositeLaneFilter`, above) clears the car. The other three rows of the table
apply unchanged. Corpus (927 scored clips, 2026-10-08): -148.78 to -189.82;
`c84e4989`, `9cc70333`, `0075fd8c` late to TP, `c3f71053` quality 0.09 to
0.55, no TP lost, and six oncoming passes TN to FP, each a single brake of
about 0.28 s (`6f5a1555`, `248f3efa`, `89e102a8`, `4f5910b5`, `3daaba45`,
`bae7b8cd`). Measured and not kept: the scope without the two conditions
(-208.36, but 23 new FPs, two of them 3 to 6 s long), either condition alone
(-180.37 and -191.33, 16 and 10 new FPs), and a 0.10 s / 0.20 s persistence on
top of both (-156.12 / -151.37: the gained TPs release on the same one or two
frames the FPs do).

**Wide band (2026-10-25).** A car closing on a miss line between ego's half width
and `oncoming_gate_wide_m` (2.4 m) also counts, at its own rate
(`oncoming_gate_wide_rate_mps`, -0.25 m/s), but only at road speed (`ego_speed >=
oncoming_gate_wide_min_speed_ms`, 14 m/s) and only for a car the arc does not
already place in the opposite lane (`oncoming_gate_wide_opposite_lane` False): one
holding its own lane on that line is the ordinary pass. Past
`oncoming_gate_wide_range_m` (45 m) the band needs the base closing rate: on a
bend the straight-line miss of a car that stays in its lane drifts in slowly
(`test_the_clearance_model_alone_declines_the_measured_clear_pass` read about
1.8 m closing at -0.6 to -0.9 m/s from 48 to 60 m), while the far rescues closed
at -3 to -16 m/s. The
body test and the deadline still apply. Measured on 2625 clips: the bare band -64 (9 worse), with a
10 m/s floor -70 (5 worse), plus the lane condition -79 (1 worse). Not kept:
releasing before the deadline for a miss under 0.6 m closing at 2.5 m/s (+3, one
new FP, nothing gained).

**TMP crossing scope (`TmpCrossTrafficFilter`, 2026-11-24).** The stage's drop is a
guess as well: that a TMP car whose hit it vetoes finishes its turn or sweeps past.
`build_pipeline` wraps it in `AvoidabilityGate(..., crossing=True)`, which swaps
stationarity for `tmp_crossing_in`: `head_on` or `near_head_on`, the measured CBDR
line inside ego's own half width, and either a crosser (`fwd_dot >=
tmp_cross_gate_min_fwd_dot`, -0.9) or a head-on car within
`tmp_cross_gate_head_on_lat_m` (0.5 m) of ego's path; a head-on car in its own lane
is the ordinary pass. There is no rate condition: a car crossing in front of ego
moves its line through ego's centre, so `|d_miss|` grows while it is still coming
at ego. The body test and the deadline apply unchanged; lane track and lane clear
do not, they speak about parked bodies. `avoidability_gate_tmp_cross` False is
the bare stage.

**Crosser confirm.** A released crosser whose measured line passes within
`tmp_cross_gate_confirm_miss_m` (0.3 m) of ego's centre engages after
`tmp_cross_gate_confirm_s` (0.20 s) instead of the oblique window (0.40 s then, 0.60 s since 2026-11-30; tiered
entry). `249e9d51` is eligible from 3.38 s and the oblique window alone held the
brake to 3.75 s; with it AEB brakes at 3.54 s. No position or demand rule could
have avoided that crash: at 3.38 s, the first tick it was a threat, stopping
needed 17.6 m/s^2. Lukas chose 0.20 s / 0.3 m over 0.30 s for any released line
(3.65 s, 2 fewer false brakes), 2026-11-24. None skips the oblique window for
another vehicle. The confirm adds no positives; it only brakes earlier.

Measured on 4596 labelled clips (both stores, no map, 2026-11-24): 8 positives FN
to TP (`249e9d51`, which brakes at 3.54 s in its 3.13 to 4.50 s window,
`dbf66b2f`, `4389976a`, `0e80305a`, `d432fe91`, `94625253`, `4b14b801`,
`d1806233`), 6 TN to FP (single brakes of about 0.3 s: `cd8fc218`, `39b3bcbb`,
`d208a62f` from the scope, `c27c22e7`, `b59695d8`, `bcbe5886` from the crosser
confirm), and 4 brake onsets outside a positive's window (`e5b79e2a`, one tick at
the burn-in edge, `33972682`, `b0f9c7ce`, `66cf7904`). With the map (1076 local
clips on a map): only `d208a62f` and `cd8fc218` TN to FP (`c27c22e7` stays quiet
with the map; `b59695d8` and `bcbe5886` are contributed clips, not in that run); the
map already catches the local positives, and `249e9d51` has no replay map match.

Measured and not kept:

- Judging the turning branch at ego's arrival instead of at the 3 s end point (the
  bare swept body meeting ego at the same moment, with or without the measured
  line): +7 TP for +27 to 28 FP on the local store without the map, +2 for about
  +20 with it. The end point stands
  in for the junction driver who yields or finishes the turn, which no kinematic
  test separated: `10c5079c` (labelled fp) reads like `249e9d51`, a crawling car on
  a 0.6 m line 24 m out.
- A closing-rate condition (-1.0 m/s): loses `249e9d51`, whose line stops shrinking
  at 27 m. Any angle (90 degree crossers): +1 TP, +5 FP. A head-on band of 1.0 m:
  +1 TP, +1 FP; 1.5 m: +2 TP, +4 FP. A 0.6 m line bar, picked on the local false
  brakes, lost `4389976a` and `d432fe91` on the contributed store.
- Lowering the stage's own max-evasion arm (3 m to 0, 1.5 or 2 m): +1 TP, +3 FP.
- Crosser confirm variants, each against the scope alone: the near-certain 0.06 s
  window for every released crosser, `249e9d51` at 3.45 s, +9 FP (+8 with a line
  under 0.5 m, +5 under 0.3 m); 0.20 s for any released line +4 FP, under 0.5 m +3
  and one more stray onset; 0.30 s for any line 3.65 s, +2 FP. Over the kept 0.20 s
  / 0.3 m, 0.10 s / 0.3 m brakes `249e9d51` at 3.45 s for 2 more FP (`c0599748`,
  `ec882814`) and no positive (Lukas kept 0.20 s). A 0.06 s window for
  every vehicle on a line under 0.5 m, not just released crossers: +42 FP.

`tests/aeb/harness.py::evaluate_frame` builds its context without a LOS track
or `clearance_fn`, so the gate fails closed there and scenarios see the bare
stages. The gate's own cases are in `tests/aeb/test_avoidability_gate.py`.

### Trapped crosser

`core/aeb/trapped_crosser.py`, 2026-12-31, asked for by Lukas after a TruckersMP
arcade session, confirmed in game. `TmpCrossTrafficFilter` guesses that a
crossing player clears the lane, and every exception to that guess left out slow
ones: its LOS keep needs 6 m/s, the TMP crossing scope needs a car coming at ego, and
the stage itself only passes below 1 m/s. So a truck creeping across ego's lane was
ignored until it had nearly stopped there (`1c4c050c` broadside at 6 km/h, dropped
from 32 m to 14 m; `42d9e585` at 14 km/h, dropped from 19 m to 12 m).

A TMP body is trapped when all of these hold:

- it is neither co-directional nor head-on, moves at 6 m/s or less
  (`trapped_crosser_max_speed_ms`) and is within `trapped_crosser_range_m` (60 m);
- the braking deadline has passed (the gate's own test);
- its rectangle meets ego's, ego unbraked on its own arc, whether it brakes at 4 m/s^2,
  accelerates at 2 m/s^2, does half of either or holds its speed, over 2.5 s. When it
  reads as turning, both the turn and the straight path must hit, because the turn may
  be yaw jitter. An overlap at t = 0 is a ghost or a body alongside, never trapped.

The verdict does two things. The gate around `TmpCrossTrafficFilter` lets the body
through, and a trapped body engages after `trapped_crosser_confirm_s` (0.20 s) instead
of the oblique 0.60 s, dropped before or not. `f5671cd3` needs only the second: the
truck could have driven clear until it stopped, and an earlier drop had restarted the
wait. There is no lower speed bound for that reason. The LOS veto, latches, warn gates
and every other stage are untouched, and `avoidability_gate_tmp_cross` False still
gives the bare stage.

Brake onsets (no map): `1c4c050c` 4.48 s to 3.35 s (TTC 0.36 to 1.41 s), `42d9e585`
4.48 to 3.87 (0.35 to 0.95), `f5671cd3` 5.80 to 5.46 (0.80 to 1.15; still too late to
stop from 84 km/h).

Measured on 3363 labelled TMP clips without the map: `bdcfb9ad` late to TP, `25b5ec08`
FN to TP, 25 positives earlier by a median 0.32 s, for one new FP (`6dbc64df`, an
auto-tagged background clip where the driver braked too; Lukas accepted that brake) and
one stray onset (`b0e194f0`).
With the map (3068 of 3364 clips match one): `bdcfb9ad` late to TP, 18 positives
earlier by a median 0.37 s, and the same single FP and stray; no positive lost or later.
`25b5ec08` already brakes there and gains 0.52 s, and the three arcade clips brake at
the same moments as without the map. Two clips that were false brakes already brake
0.4 s earlier (`2f1e6377`, `b9c6fb70`).
The speed cap was chosen on the same clips it was scored on.

Measured and not kept: no speed cap, 8 positives recovered for 16 new FP and 5 strays;
11 of those 16 are oncoming trucks keeping their lane round a bend, which read as
crossing. Pedal limits of 6 and 3 m/s^2, 6 recovered for 14 FP. Overriding the other
guess stages as well, no more recovered for 5 more FP. Do not raise the cap without a
corpus run and Lukas's review.

Cost: 0.3 ms median and under 2 ms worst per call, only for a body that already passed
every cheaper test. Enforced by `tests/aeb/test_trapped_crosser.py`.

### Adjacent settle

`AdjacentSettleFilter` (`core/aeb/adjacent_settle.py`, `adjacent_settle_enabled`), the last
stage, 2026-12-31. Asked for by Lukas, confirmed in game 2027-01-01: people get brakes for
driving next to someone, and AEB should act only when a hit is almost certain, not on small
movements. The case is `82a142b4`: a truck 3.9 to 4.6 m to the side with over 1 m of clear
room twitched its steering for 0.2 s, and the arc carried that twitch into ego's lane.

A mover within 45 degrees of ego's heading is dropped while its whole rig is still beside
ego's path and `adjacent_settle_ms2` (4 m/s^2) sideways would keep it there:
`rate^2 / (2 x 4) < gap`. The gap is the smallest clearance of any body corner to ego's path
(corners behind ego's rear do not count). The rate is the vehicle's heading against the
tangent of ego's path where it is; a rate off its position track read 6 to 20 m/s whenever
ego's curvature estimate jittered. Latched and crash-confirmed bodies are never dropped.

That alone (first version) lost 16 brakes on real hits, and Lukas reviewed them: genuine losses.
What they share and most false brakes lack is that ego runs up on the vehicle. So with ego
at least `adjacent_settle_slower_ms` (1.5 m/s) faster it stays a threat when any of these holds:

- it crawls (under `adjacent_settle_crawl_ms`, 4 m/s);
- staying out needs `adjacent_settle_slower_ms2` (3 m/s^2) or more;
- it moves across at `adjacent_settle_min_rate_ms` (0.6 m/s) or more, reaches ego's path
  within `adjacent_settle_enter_s` (2.5 s), and its measured miss is within
  `adjacent_settle_miss_m` (2.7 m) or unknown.

Measured with the map on every clip where the stage can act:

| | Before | First version | This one |
|---|---|---|---|
| Labelled false-brake clips braking for a neighbour | 76 | 17 | 31 (14 of them shorter) |
| Positives losing their brake, of 2321 | | 66 | 31 |
| of those, ego would have been hit | | 16 | 2 (`39d96205`, `dcd938bf`) |

50 of 287 unlabelled clips go silent and 43 get shorter. 41 positives brake later, median 0.17 s,
at most 1.34 s. Nothing new brakes. Of the 31 lost, 22 never entered ego's path and 6 entered it without
contact, among them `2d4d8028` (severity 5, passing ego faster than it drives). The first brake
of `993fdee4` goes too; its second, the real one, needs "Crash beside ego" below. Without the map 63 false-brake clips go silent and 43 positives are lost, 8 of them
hits. The limits were picked on the same clips they were scored on.

Measured and not kept: "ignore it until it is in ego's path" (half again as many hits lost for
a few more false brakes), one lower limit of 2 m/s^2 for everyone (loses more of the reviewed
clips and clears no more), a 1.5 s entry time (`3b5467f1` lost) and no crawl exemption
(`68f3189a` and `7e4ac845` lost). Enforced by `tests/aeb/test_adjacent_settle.py`.

### Crash beside ego

`crashing_ahead` in `core/aeb/filters.py`, 2026-12-31, driven 2027-01-01, the crash case itself seen in replay only. In `993fdee4`
(severity 5) trucks ahead in the next lane collided and swung across ego's path.
AEB held them only because an earlier brake for driving beside one had latched it. Adjacent
settle removed that brake, and then `OutOfLaneParallelFilter` (its arc keeps it out of ego's lane)
and `EgoEvasionFilter` (ego can steer round it) dropped the crashing trucks. Lukas called that
a serious issue.

Both guesses mean nothing in a crash. So neither stage drops a body that is
`crash_confirmed`, still moving, going ego's way, up to `crash_keep_range_m` (40 m) ahead and
`crash_keep_lat_m` (5.85 m, 1.5 lanes) to the side. It still has to be on a collision course
and meet every engagement test.

Measured on 5163 labelled clips without the map: 9 changed, all positives. `993fdee4` brakes at
5.66 s, `719fab36` brakes where it did not, five brake up to 0.4 s earlier, and no false brake is
added. The map replay of the 202 clips it touches agrees. Of 1780 unlabelled clips none starts
braking; 5 that braked already brake longer. Without the side limit a crash two lanes over braked
(`2a0b71f5`, labelled false, severity 5) and two positives braked 0.6 to 0.7 s before their
window. Enforced by `tests/aeb/test_crash_beside_ego.py`.

### Road-bent trajectories

The road path does not drop anything, and it does not move a decision AEB
already makes (the one place the map may do that is "Map lane rules" below).
With a fresh map snapshot AEB builds one extra path, ego's road path, and uses
it only for targets the road puts in ego's lane:

1. **Following.** Ego gets a road path only while it follows its lane
   (`core/road_layout/road_bend.py`): within 2.5 m of the lane, within 20° of its
   heading, and turning inside the road's curvature over the next second of
   travel, give or take 0.2 m/s² of lateral accel plus a quarter of the road's
   curvature. Turning in early or late counts. The road just behind (the last
   7.5 m of travel) joins that range, because the smoothed curvature at the foot
   already leans into a bend a few metres ahead. A driver steering against the
   bend, holding straight on past its start or changing lanes gets no road path.
2. **Profile.** The road path starts on ego's own curvature (the steering-led
   `EgoPathModel` value) and blends into the lane's curvature over
   `road_bend_ramp_s` (1.0 s) of travel, 10 to 50 m: the lead into the bend. It
   keeps ego's heading against the lane. Where two lanes become one (step 4) it
   joins the merged lane by position instead: at a roundabout exit the curvature
   blend carried a 2.8 degree heading error 4.4 m into the oncoming lane over 90 m.
   Joining by position everywhere was measured too: 33 brakes added instead of 20,
   two more labelled false brakes and one caught miss lost (cost -32 against -69).
   It is a `BentPath` (`core/radar/bent_path.py`) with the braked and escape arcs
   offset from it.
3. **Corner limit.** From the start of the first corner that needs more than
   `road_bend_max_lat_ms2` (25) at the vehicle's speed, the path keeps the
   vehicle's own curvature: the corner is ignored where it begins, not where it
   crosses the limit, or the path turns in halfway and then cuts across. 25 is
   measured, not truck physics: on 600 clips the smoothed map curvature overstates
   the line ETS2 drivers take, and they followed the map line through every band
   up to 25 m/s² of map demand. At 4.0 (the first guess) the road path ran p50
   1.3 m outside the real line at 3 s for 4 to 6 m/s² of demand and 3.8 to 8.9 m
   from 6 to 12; at 25 it is within 1.2 m in every band. Above 25 it is map kinks,
   and following them made the path worse (p90 4.5 m at 1 s without a limit).
4. **Route.** Of the candidate routes (the router's, every branch past a tip,
   overlapping lanes ego could be on) the ones whose end point needs the least
   change of curvature from what the vehicle does now are tried first, and the
   first one the vehicle is following wins (copies of one lane, branches sharing
   its start, are tried once). Plain least force would send a truck steadily
   following a curve down every straight exit. Where two lanes become one
   (`LaneRoute.merge_s`: a lane ego could equally be on runs into the route), the
   offset ego holds from either lane fades out by the merge, so the path joins the
   merged lane instead of running on beside it; holding the offset put both the
   ACC and the AEB path over the centre line after a two-lane roundabout exit.
5. **Which targets.** A target is a road-ahead candidate when a body sample sits
   ahead in ego's lane along the road path and none does along the plain arc
   (`lane_frame.road_ahead_in_lane`), and its centre sits inside ego's map lane
   (half a lane, 2.25 m, from the route centreline), so a car on the shoulder of a
   bend stays with the plain arcs. A mover must also travel within 45° of the lane
   there, so cross and oncoming traffic at junction curves stays plain.
6. **Either path.** A candidate first runs today's pipeline on the plain arcs
   (`_plain_flags`). If no stage drops it and the plain corridor is hit, today's
   evaluation stands untouched; only otherwise is it judged on the road path, with
   its own arcs bent along its lane by the same rules. Every other target, and
   everything after the per-target loop (latches, holds, warn gate), sees the
   plain arcs exactly as before. So the road path can only add or advance braking.

On the road path lanes are classified along its own centreline: the
straight-line guard in `project_to_ego_arc` (`max(d_arc, d_straight)`) protects
against ego's steering being extrapolated, and following the lane is the
evidence the guard was missing. `EgoEvasionFilter`'s in-lane closer bypass is
judged along it for stationary targets, so a crashed car in ego's lane round a
bend is not "cleared" by a 0.08 g swerve off the steer arc. Bodies keep
ArcPath's heading convention (`core/radar/README.md` §8).

Why not bend every path. Replacing ego's arc with a bent path for every target
was measured first, on the 1265 labelled clips the map covers: blending by
position onto the lane erased ego's drift on straight roads and cost 24 true
positives (cost 40.45 -> 314.59); keeping the drift (curvature blend gated on
following) still lost 5 to 7, because a different path moves marginal clips
across every threshold the filters were tuned on, and bending targets weakened
cut-ins. Judging road-ahead candidates on the road path alone (without step 6)
lost no labelled TP but an independent review found four unlabelled TMP clips
where it braked later or not at all (`00379e62`, `98fe58eb`, `fd3def1e`,
`d388de19`): a target today's arc already caught lost that catch. The user labels
and the review are the safety arbiters, so the road may only add.

Closed loop on a synthetic lane (`tests/aeb/test_road_bent_scenarios.py`, ego
following the lane at 61 to 79 km/h):

| scene | today warn / brake | with the map |
|---|---|---|
| crashed car in lane 55 m into an R 250 bend | 7.9 / 7.9 s | 6.6 / 6.9 s |
| same, R 150 | 10.6 / 10.6 s | 9.3 / 10.0 s |
| cars parked beside the bend, either side | unchanged | unchanged |
| ego holds straight on past the bend start | unchanged | unchanged |
| oncoming traffic in the bend | unchanged | unchanged |
| R 60 bend at 90 km/h, car on the outside | 3.7 / 4.2 s | 3.7 / 4.2 s (corner ignored) |

Corpus (`tools/map_aeb_ab.py`, 4283 clips on the map, 1271 labelled): decisions
change on 429 clips and no brake is removed or delayed (one "ignore" clip loses
6 brake ticks after the same onset). Braking is added on 20 (4 labelled misses
caught, 3 labelled no-event clips that the review rated real threats, possibly
TMP lag, 13 unlabelled) and starts earlier on 182; 6 labelled no-event clips
gain a warning. Labelled cost 46.38 -> -69.74. Independent Sonnet review
(`tools/map_judge_brief.md`, 106 clips over three rounds, labels hidden): no
safety regression remains; the four found in round 2 are now identical to today
or earlier; `c9a38ba4` (a slower rig directly ahead-right on a single-lane ramp,
closing at 5 km/h) and `cc213123` stay unclear.

Cost: profiles are rebuilt every 0.1 s and shifted along the path in between;
only road-ahead targets are bent, and the road path's braked and escape arcs are
built only in a frame that has one. Replayed AEB loop p50 +0.2 to 1.0 ms, p95 up
to +5 ms. Without a map, or with `road_bend_enabled`
off, there is no road path and AEB is bit-identical. Replays rebuild the map
with `tools/map_replay.py`; `tools/map_aeb_ab.py` runs the A/B.

### Learned paths

`core/aeb/learned_paths.py`, on by default (`learned_path_enabled`, Lukas 2026-12-13; confirmed in
game by Lukas 2026-12-14). Map only: without a route nothing runs and AEB is bit-identical.
The same smoothed ego path is ACC's lookahead: AEB's thread publishes it as `ego_prediction`
(read whole, never changed in place) and runs the network when either this switch or ACC's
`acc_scene_lookahead` is on (core/road_layout/README.md, Learned lookahead for ACC).

1. **Ego.** The scene lookahead (`core/road_layout/scene_lookahead.py`) predicts ego's path from
   its motion, blinkers, pedals, its route and branches and the eight nearest vehicles. Its most
   likely candidate, smoothed over time (a candidate is kept until another is 10 points more
   likely, the path eases over 0.15 s), takes the road path's slot whenever there is a route and
   ego moves at 3 m/s or more. The road path's rules are unchanged: it only adds targets that sit
   in ego's lane along it (`road_ahead_in_lane`), and target follow reads it as one of ego's paths.
   `bend_ego` still runs for the lane frame it sets. The path becomes a curvature profile
   (constant per 5 m, exact heading at each step), leaving ego on its own curvature.
2. **Lane changers** (`learned_target_paths`, off: see the corpus run below). Up to `learned_target_max` (2) movers with ego (within 30 degrees, 100 m ahead,
   20 m behind, 12 m aside), with a route, moving across their own lane at
   `learned_target_lat_ms` (0.5 m/s) or more in the last `learned_target_hold_s` (1 s), run along
   the predicted path's shape: their arcs (tractor and trailers) are bent with it, speed and
   acceleration stay their own. Never a latched or crash-confirmed body, and never a mover heading
   for ego's side faster than `learned_target_toward_max_ms` (1 m/s, by its heading against its
   lane or its offset rate): there the network and its smoothing trailed a swerve into ego's lane
   and braked 0.23 s later (`test_a_truck_that_leaves_its_lane_for_egos_is_braked_for_as_it_leaves`).
3. **Cost.** The network runs at most every 0.05 s, for ego and the picked movers in one batch.
   Between runs the paths ride along with the vehicles. Live AEB connects to the
   shared model process once AEB or ACC needs the prediction and lets go at teardown. Only the network runs there. The histories,
   smoothing, path publication, collision tests and brake decisions stay on AEB's thread.
   With target prediction off, ego still sees all the traffic but the thread skips maintaining
   each target's private motion history. See core/road_layout/README.md, Scene worker.

The review tool's map overlay (`clip_replay._bend_snapshot`) and the live debug window draw the
learned path in the road path's place.

Map corpus run (2026-12-13, 4356 labelled clips with a map, off against on; flat corpus cost):

| | Off | Ego path only | Ego path and lane changers |
|---|---|---|---|
| Cost | 1207 | 1213 | 1220 |
| False-brake clips braking | 321 | 321 (2 cleared, 2 added) | 319 (9 cleared, 7 added) |
| Positives braking in window | 2234 | 2238 (6 won, 2 lost, none sev 5) | 2232 (11 won, 13 lost) |
| Positives earlier / later | | 61 / 33 | 81 / 68 |

The lane changers' shape lost `68ca7d28` and `2d4d8028` (both sev 5): it stays off. The ego path
braked `97d98128` (sev 5) 1.0 s and `c0f9f43f` (sev 5) 0.3 s later, and 15 sev-4/5 positives earlier.

### Map lane rules: lane track, lane clear, lane keep

The road path above only adds braking. These rules let the map's lanes give a
second opinion on a stage's verdict, in both directions, and they are the one
place where the map may drop a target. Lukas asked for that on 2026-11-15, over
the earlier "never on the map's say-so" rule; each rule was checked in a
full-corpus A/B with the map in which no true positive was lost or made late. All of them
judge by position in one frame, none replaces an arc, and with no map there is
no frame: every stage decides exactly as before.

**Lane frame** (`RoadPaths.bind_ego_lane`, `lane_offset`). Ego's route centreline
as a curve. A point is read as metres ahead along it and metres right of ego's
own track: ego's offset in its lane is subtracted, so a truck hugging the line
carries that with it. The frame is bound while ego is within
`lane_track_max_offset_m` (2.5) and `lane_track_max_heading_deg` (20) of its
lane, and it ends where another branch has left the route by 1.5 m
(`LaneRoute.divergence`): past a fork nobody knows which lane is ego's. A route
that reads apart at its first sample and together again 5 m on is a
neighbouring lane that starts just ahead of ego, not a branch, and does not end
the frame (`e0f4b928` lost its frame for single frames on it, which restarts
every hold below). `lane_sight` reads a body by its centre and both ends of its
centreline; `reach` is the nearest of the three to ego's track, so a long rig
angled across the road counts by its nearest end. The keep frame is the same on
the branch ego's steering follows through a fork (the road path's lane, full
length); only lane keep reads it.

**Lane track: a body on ego's own track is kept.** `on_ego_track`: the body
overlaps ego's swept width by `lane_track_overlap_m` (0.3 m) within 150 m, a
mover also travels along the lane (cosine 0.9 or more), and that has held for
`lane_track_hold_s` (0.25 s) unbroken (`LaneTrackHold`). Then

- `OppositeLaneFilter` and its mirror pass it: oncoming on ego's own track is
  not keeping to its lane;
- `TmpCrossTrafficFilter` passes a near-head-on one: it is no junction sweep;
- `EgoEvasionFilter` passes a stopped one, by position alone;
- `AvoidabilityGate` overrides a guess stage's drop of a parked one, and `BendPoseFilter`
  keeps a parked one by the same rule (it runs outside the gate);
- with `lane_track_certain` it counts as in ego's lane for the engage grade
  (`certain_geom_ids`) and its lane is trusted beyond `lane_confidence_range_m`;
- with `lane_track_los` (on, 2026-11-30: Lukas asked for the map to win back missed brakes)
  the LOS veto skips a body whose centreline is within `lane_track_dead_m` (1.0 m) of ego's
  track and `lane_track_los_range_m` (50 m) away, not head-on or reversing, while ego keeps
  within `lane_track_los_max_offset_m` (1.0 m) of its lane centre and drifts across it at no
  more than `lane_track_los_max_drift_ms` (0.6 m/s). Round a bend the straight CBDR miss of a
  lead braking in ego's own lane reads 10 to 30 m (`81fb90e3`).

Lane track LOS, map corpus against the build before it: 11 positives back (severity 3:
`48e62b35`, `6f79e464`, `29a35d5d`), none lost, 2 false-brake clips added (`99c512ce`,
`c50788b8`) and 2 strays (`a7b3483a`, `7117b4d3`, early brakes for the same obstacle). Without
the range and ego guards it added 5 false-brake clips and 13 strays: bodies 52 to 100 m out and
ego moving across its lane. The drift bar sits between 0.58 m/s (`81fb90e3`, kept) and
0.63 m/s (a stray), so move it only with a map corpus run. The same rule for movers in
`OutOfLaneParallelFilter` moved nothing: the in-lane movers that stage drops in missed
positives are leads pulling away, not the threat. A 1.3 m band also brakes `805e5a14`, which
`test_clip_805e5a14` pins as roadside vehicles to warn for, not brake. Nor for co-directional movers in
`EgoEvasionFilter`: 1 positive (`ba144e02`) for 2 false-brake clips, 7 strays and 8 false
warns. Missed positives whose in-lane lead never
collides in the geometry (about 40 on the map corpus) mostly show a lead at constant speed:
nothing for the map to add.

**Lane clear: a parked body clear of ego's track stays out of lane.** On by
default since 2026-11-18 (`lane_clear_stationary`, Lukas), see the end of this
paragraph.
`clear_of_ego_track`, stationary bodies only: at least `lane_clear_min_free_m`
(1.3 m) between the body and ego's swept width; ego within
`lane_clear_max_offset_m` (0.8 m) of its lane centre and moving across the lane
at no more than `lane_clear_max_drift_ms` (0.3 m/s, either way); ego's drift
toward it over the time to reach it (1.5 s at most) leaving
`lane_clear_arrival_free_m` (0.5 m); all held `lane_clear_hold_s` (0.15 s)
unbroken. Then `OutOfLaneParallelFilter` drops it through a sweep of ego's arc,
and the avoidability gate does not hand it back at the braking deadline. Latched
and crash-confirmed bodies are exempt. At the defaults the arrival term cannot
bind (0.3 m/s for 1.5 s leaves 0.85 m); it is there for a looser drift bar. The
hold must never be 0: a missing sight then counts as held.

**Drift to the bar** (`lane_clear_drift_to_arrival`, on since 2026-11-25, Lukas).
The drift is ego's speed times the sine of its heading error, so a centred truck
angled one degree across its lane at 80 km/h reads 0.4 m/s and fails the calm bar
while keeping its lane. With the switch on, a drift above the bar still counts as
keeping the lane while, held for `lane_clear_drift_horizon_s` (1.5 s), it leaves ego
within `lane_clear_max_offset_m` of its lane centre, either side. It only widens the
calm test: every calm verdict stands and the arrival room still binds. A lane change
(1.2 m/s, `e0f4b928`) never stays in the bar. Full map replay of 4597 labelled clips
against 173d824: six false brakes and one false warning gone (`e3263183`, `a784a7cb`,
`7f9d79cb`, `082e1a0f`, `d5b5aa69`, `2f46e0eb`, `4acbdfd3`), one brake down to a
warning (`4a619b2a`), four false brakes later, no true positive lost, braked or warned
later. It moves one pinned cost, accepted by Lukas (2026-11-25): the synthetic driver
going straight on at an R 250 bend warns 0.77 s later instead of 0.67, so the test
now allows 0.8 (the brake is unchanged). Every variant that counts the lane's own turn against
ego's steering keeps that warning at 0.67 but clears at most one of the six
(`7f9d79cb`): over the whole horizon, at ego's foot, or beyond lane keep's 0.5 m/s^2
tolerance. Real bend entries look like that synthetic driver until the driver steers
in. Dropping the calm bar outright cleared 22 on a 658-clip subset but lost
`da9fbbba` and `b9b7a8ed`, which drift toward the body at 0.4 to 2.5 m/s.

With lane clear enabled, two cases in `tests/aeb/test_road_bent_scenarios.py`
change. Those tests build their own lane, a straight followed by a bend, from
synthetic points. In the R 250 case with a car parked 4.5 m outside the bend,
lane clear removes the warning at 5.57 s and the brake at 6.30 s as intended.
When the driver continues straight toward a car on that line, the truck is
still centred on the shared approach at 6.40 s, when the plain arc first warns.
Lane clear trusts the mapped bend and holds the warning until 7.17 s (7.07 before
drift to the bar), when ego
has started leaving the lane. Braking starts at 7.20 s either way. That warning
delay kept lane clear off by default until Lukas switched it on (2026-11-18),
accepting it for the false brakes it removes: on the same synthetic bends it
drops two brakes and three warnings for cars parked 4 to 4.5 m outside the bend
and adds nothing. Both tests now pin the road path alone with lane clear off, and
`test_lane_clear_drops_parked_cars_beside_a_bend_and_adds_nothing` and
`test_lane_clear_delays_the_warning_for_a_driver_not_taking_the_bend_but_never_the_brake`
pin the default: never a later brake, the warning at most 0.8 s later (0.7 until
drift to the bar, 2026-11-25).

**Drivable bend.** Lane clear and lane keep both assume ego follows its lane, so
neither speaks where that lane, between ego and the body, bends harder than
`lane_follow_max_lat_ms2` (9.9 m/s^2) at ego's speed (`lane_drivable`): on an
R 60 bend at 90 km/h lane clear held back the brake for a car on the outside by
1.8 s. Must stay under 10 for that scenario. It was 6 until 2026-11-18: drivers in
the corpus take R 60 to 110 bends at 70 to 105 km/h (7 to 12 m/s^2 on the map's
curvature), and 11 false brakes beside such bends stood on this guard alone.

The first version (ego within 1.5 m, 2.0 m free, drift toward the body only,
3 s) cleared 19 false brakes and 15 false warnings on its 288-clip subset and
lost three true positives (`793a60fd`, `72456399`, `6c7d47b4`) with a fourth
late (`1d7eb731`): ego changing lanes toward a parked rig. Lukas has since
relabelled `72456399` and `1d7eb731` fp (by 2026-11-22) and `6c7d47b4` fp (2026-11-25);
`793a60fd` stays tp. Centred and calm
keeps all four. Do not go back to a toward-only drift test, and do not widen
this calm test to lane changes: at the onset of `e0f4b928` ego is 1.4 m off its
lane centre moving across at 1.2 m/s, the same picture as the four. Lane changes
have their own rule below, which judges the body against the lane ego moves to.

**Lane change clear: a parked body clear of both lanes of ego's lane change.**
On since 2026-11-18 (`lane_change_clear`, Lukas). While ego moves across its lane
at `lane_change_min_drift_ms` (0.2 m/s, overlapping lane clear's calm bar so the
hold does not restart between the two) or more and heads no more than
`lane_change_max_heading_deg` (10) off it, `RoadPaths.bind_lane_change` finds
where ego will settle:

- back at its own lane centre, when ego is on the far side of it and already slowing
  its way across by at least half the decel that stopping there needs (`ac7bb3ab`
  crossed its centre at 1 m/s toward cars parked on the shoulder, not slowing; it is
  labelled fp since 2026-11-25);
- else the neighbour lane on that side, found in the map window 2.5 to 7 m over
  (`lane_change_lane_min_m`, `lane_change_lane_max_m`). No such lane, no verdict.

Either way ego must be able to stop its motion across by that lane centre plus
`lane_change_overshoot_m` (0.5 m) at `lane_change_settle_ms2` (1 m/s^2): past that
is the tipping point and the rule stands down. A stopped body is then clear
(`lane_change_clear`) when every corner sits `lane_change_min_free_m` (1.0 m) beyond
ego's half width from the lane ego settles in, or on the side ego leaves, past
where ego is now, after ego's turn back toward it over the time to reach it (lane
keep's excursion; `1d7eb731` swerved back at 5 m/s^2 toward the rig it was leaving).
That turn is ego's against its lane, so where the lane itself turns away from the side
ego leaves, the part that is only the lane's turn does not count
(`lane_change_excuse_lane_turn`, 2026-12-12): ego cutting an S bend onto a branch read
3.4 m/s^2 back toward parked rigs it was leaving and braked (`fab094c2`). Ego's own turn
toward that side, and any lane turning toward it, still count whole.
It feeds the same hold and the same `OutOfLaneParallelFilter` drop as lane clear.
A body in the lane ego moves to is never clear, which is what the four true
positives above need.

**Frame handover** (`lane_change_handover_carry`, on since 2026-11-25). Partway
through a lane change the keep frame moves onto the lane ego is moving to, with ego
still short of its centre. The settle-back branch above then asks for ego already
slowing its way across, which a lane change does only after the line, and ego's
lateral accel (its steering against the lane) reads about ±0.6 m/s^2 round zero
there: the binding flickered, the hold restarted and `870f17e3` braked at 4.50 s at
138 km/h for a pair parked on the shoulder 103 to 114 m ahead. So the lane the last
binding settled in carries over: bound within 0.3 s, on the same side, and the keep
frame on it (ego's offset from that lane within 0.5 m of its offset in the frame),
ego settles there without the slowing test while the tipping point holds. The route
lags as well: at 5.02 s the router still had ego on the old lane, 2.5 m off, the lane
frame was unbound and no lane change was read at all (brake at 5.08 s). While only
the keep frame is bound, the lane change under way carries on (`carry_only`) and
nothing new binds. A return to ego's own centre with no binding to that lane before
it (`ac7bb3ab`) keeps the slowing test.

Map replay of 3978 labelled clips (both stores, against the working tree with the
bend miss): only `870f17e3` changes, fp to silent (25 brake and 10 warn ticks gone).
`3f7615bf`, `03513a5e` and `b521845a` show the same handover but brake for another
reason. Of 11405 unlabelled or ignore clips on the map two change: TMP `44938b4e`
loses its brake at 4.48 s and its warning, and `d2aab867` its geometric engage moves
3.88 to 4.27 s with no brake or warning moved. `44938b4e` is the other half alone
(Lukas, 2026-11-25: it must not brake): the keep frame hands over without a flicker,
but the route frame drops for 0.06 s, the hold restarts and AEB braked for a body
parked beyond the destination lane 47 m ahead. Off, decisions are the old ones.

The first trial used 0.5 m free (the corridor margin); a reviewer TP at 138 km/h
(`870f17e3`) has its stopped pair 1.1 to 1.4 m beyond the target lane, so 1.0 is
the floor. Lukas relabelled `870f17e3` fp on 2026-11-25. `2354647a`, the clip this rule began with, stays a brake: the angled
TruckersMP truck noses 0.44 m into the target lane, 0.57 m from ego's settled path,
and later creeps toward it.

**The map outranks the follow flag for a stopped body.** A queue creeping to a
stop qualifies as a slowing lead (follow-threat flag) once ego's lane change
shrinks the gap across, and the flag let it skip `OutOfLaneParallelFilter` before
lane clear spoke (`2354647a`). A stopped body cuts nothing in, so lane clear is
read first (`lane_clear_over_follow`); a latched body still skips both.

Corpus, map replay of 3820 labelled clips (2026-11-18, against the defaults before
it; a false trigger is any brake onset outside the labelled window): lane change
clear with the drivable bend at 9.9, the hold at 0.15 s and the follow override
scored -51.0, with 31 fewer false triggers and 20 fewer false-positive clips
braking. One true positive is lost (`28382b5f`, sev 1) and `32f67b3d` brakes 0.2 s
later, both accepted by Lukas; early brakes before the window (`2183c4c3`,
`2e15d24b`, `da9fbbba`) are gone, which he wants. Raising lane clear's calm drift
bar to 0.5 m/s cleared about 11 more false-positive clips but lost `72456399`, one of
the four above; it stays at 0.3. `72456399` is fp now and does not brake
at 173d824, so that loss no longer stands; the drift case is below (drift to the bar).

**Lane keep: a mover on its own lane, clear of ego's, is not braked for.**
`LaneKeepFilter` is the last stage, so it only judges what every other stage let
through, and never a latched or crash-confirmed id. `lane_keep_free` returns the
metres to spare, or None (no verdict) unless

- ego is within `lane_keep_max_ego_offset_m` (0.8 m) of the centre of the lane
  it keeps and within 20 degrees of it (1.6 m lost `86aaab6d`, `8a5612e7`,
  `0a20598b`);
- the mover does `lane_keep_min_speed_ms` (5 m/s) or more (`7dd7fec0`) and sits
  within 1.2 m and 8 degrees of its own route (`MapSnapshot.target_routes`).
  Slow oncoming TMP vehicles without trailers can qualify from 2 m/s when they
  are within 0.6 m and 3 degrees of their own route and are aligned against
  ego's map lane (heading dot at most -0.98). The same room and drift checks
  apply;
- its lane, every branch of it over the next 3 s of its travel (20 m at least),
  stays inside the keep frame. The smallest distance from that lane to ego's
  track is the room (`RoadPaths.route_gap`).

From the room come off both half widths, the mover's offset toward ego, and how
far each can still move across before they have passed (1.5 s at most,
`_excursion`): ego's drift; ego's steering toward it, counted only once ego also
drifts that way at 0.3 m/s or the turn is a 4 m/s^2 swerve (a steering transient
is not a plan: always counting it lost 11 clears, never counting it lost
`eb839d5f` and `1c399790`); the mover's heading error beyond 1 degree of slack
(2 degrees lost `e9d61021`, `993fdee4`); and the mover's turn beyond what its
lane does over the next second and the 15 m behind it, less 0.5 m/s^2 (following
a bend is no swerve; without the term `68ca7d28` and `0af8aedb` were lost). The
mover is dropped when `lane_keep_min_free_m` (1.3 m) or more remains (1.0 made
`2c6eac90` late), or `lane_keep_calm_free_m` (1.0 m) when it does not turn toward ego
beyond its lane's own turn (the turn term above is zero). On since 2026-11-19: over 3820
map clips that cleared 14 false triggers and 10 false-positive clips; `e9d61021`, whose
only brake came 0.14 s before its window, loses its geometry hit (accepted by Lukas as a
temporary regression) and `4c880cb2` brakes 0.16 s later. A flat 1.0 also made
`993fdee4` (sev 5) 0.09 s late: its trailer still read 1.03 m free while its tractor was
already cutting in, and the trailer showed 0.5 m/s^2 of that turn, which the calm test
catches. `2c6eac90` does not move with the calm bar.

**Lane return.** A mover turning back to its lane (the second half of an aborted
lane change, a slip lane swinging away) fails lane keep on its offset and
heading while it is already leaving. When the measured miss is opening
(`d_miss_rate` finite and not negative) and its turn is away from ego's track,
the turn away is counted too, against `lane_return_min_free_m` (1.2 m). Both
conditions are load-bearing: counting the turn away for every mover lost two
true positives at 1.0 m and at 1.2 m.

Why not looser. A plain lane keep (ego within 1.6 m, 0.5 m free, no turn terms)
cleared 120 false brakes and lost 32 true positives with 6 more late. The lost
and the cleared are the same scene, a vehicle beside ego's lane with a yaw rate
across it, so the guards above are what tells them apart and each is pinned on
the clips named. Loosen one only with a full-corpus run on the map and nothing
lost (`tools/aeb_corpus_run`, map scoring).

The slow oncoming exception (2026-12-19) was checked across 5,091 labelled
clips. Of those, 2,521 had eligible speed and vehicle data plus a map match,
and 122 reached the changed lane check and needed a baseline replay. The
exception moved corpus cost by -4.75. It cleared the brake on `3a102aff` and
the warning on `c6fef070`. On `85dc2b78`, peak brake demand fell from 2.62 to
0.89 m/s². All three changes were on negative clips.

Corpus, replayed with the local map (4387 labelled clips, 4330 at the first two
steps), each step against the one before:

| step | cost | changes |
|---|---|---|
| map, none of these rules | -8244.50 | |
| lane track | -8577.00 | 8 misses and 4 late caught; 5 no-event clips gain a brake or a warning, 2 warnings become brakes |
| lane-track certainty, lane keep | -8775.25 | 51 false brakes and 3 false warnings cleared; 2 misses and 1 late caught; 2 no-event clips gain a brake, 1 warning becomes a brake |
| lane clear (on for this run), lane return | -21.00 more | 6 false brakes and 7 false warnings cleared, 1 false brake becomes a warning |
| current defaults | -8803.50 | 4387 clips; +40.25 against the preceding guarded full run, with no positive verdict lost or made late |

No positive verdict is lost or made late at any step. Against the lane-keep
reference, four positive clips start braking later before their labelled windows:
`625c88b4` by 0.08 s, `44588696` by 0.23 s, `dcab867a` by 0.03 s and
`66874532` by 0.34 s. The standard corpus score replays without a map; all
4331 clips shared with its earlier baseline keep their verdict and cost. The
current-default run includes the drivable-bend guard, the plain-flags rule
below and lane clear's then off default; switching it on was measured in the
lane clear row (6 false brakes and 7 false warnings with lane return, nothing
lost), not as a separate full run.

Road path first. A road-ahead candidate's `_plain_flags` run (Road-bent
trajectories, step 6) sees no lane rule: with lane track passing the body on
the plain arcs, "today would flag it" turned true, the road path was skipped
and a crashed car behind an R 150 bend was warned for 0.5 s later than before.

Closed loop on a synthetic two-lane road (`tests/aeb/test_lane_keep.py`, ego at
97 km/h, a truck at 54 km/h joining the next lane over an S-shaped slip road
that never comes closer than a lane): without a map AEB brakes at 1.9 s on the
slip road's bend, with the map not at all; a truck that leaves its lane for
ego's at 3.0 s is braked for at 3.1 s; with ego drifting toward the slip road at
1.5 m/s the map changes nothing.

Cost: `lane_sight` runs for every body while a frame is bound, three lane
lookups each. With the full nearest-point search that was +1.8 ms per replayed
tick at p50 (+2.6 at p90, 40 map clips); `road_bend.fast_offset` (every eighth
vertex, then the segments round the two nearest) replaced it in the lane frame
and `route_gap`. On 40 map clips with two replays per mode, the paired on-minus-off
cost was +0.63 ms/tick at p50 and +1.36 at p90; the earlier differences were
computed from separately sorted samples, not paired timings. Lane keep itself
is lazy: it runs only for movers every other stage let through.

Tests: `tests/aeb/test_lane_track.py`, `tests/aeb/test_lane_keep.py`.

### Target follow

Lane keep and the turn completion stage each carry their own picture of where a
mover goes: lane keep the distance from its lane polyline to ego's track (only
while ego's own lane is known and ego is centred in it), turn completion a turn
held at the measured curvature. Target follow asks `RoadPaths`, the module that
builds ego's road path, for one prediction of the mover along its own map lane.
`TargetFollowFilter` is the last stage, so it only judges what every other stage
let through, never a latched or crash-confirmed id, and with no map or
`target_follow_enabled` off it never acts. On by default since Lukas checked every
change by hand (below).

**Oncoming (`target_follow_oncoming`, on).** The stage judges head-on movers too: it
cleared 11 false-brake clips on the map replay with no positive moved (2026-11-30, on by
Lukas's decision the same day; before, oncoming traffic was left to the oncoming stages).
Near the onset the oncoming false brakes it misses are spread over no target route,
ego drift, offset and corridor entry; no single gate holds them.

**Following** (`RoadPaths.target_following`, the tipping point). The mover is
within `target_follow_max_offset_m` (1.2 m) of its lane; its measured turn lies
inside the curvature of any of its branches over the next second and of the
15 m behind, give or take `target_follow_tol_ms2` (0.5 m/s^2, lane keep's
bend tolerance); and its heading error, less what the lane itself turns within
`target_follow_heading_lead_s` (0.5 s) ahead or behind, is under
`target_follow_max_heading_deg` (8) and moves it across at no more than
`target_follow_max_lat_rate_ms` (1 m/s). The lane-turn allowance is what lets a
car turning slightly early or late through a 10 m prefab turn count (`12dc00f0`
read 9.5 degrees there); the rate bound is what stops it excusing a swerve on a
gentle bend: without it the slip-road truck of `test_lane_keep` that leaves its
lane at 12 degrees was braked for 0.33 s later than lane keep alone. Held
`target_follow_hold_s` (0.25 s) unbroken.

**The path** (`RoadPaths.follow_target`). Every branch of the mover's route,
skipping overlapping lanes it is not on (more than the offset bar away) and
branches it could not drive at its speed (`target_follow_max_lat_ms2`, 10:
prefab U-turn curves of 3 to 6 m radius read 14 to 26 m/s^2 at 9 m/s). On each,
each body (tractor and trailers) leaves its own pose on its own curvature and
joins the lane at the offset it holds, by position, over `target_follow_ramp_s`
(0.5 s, at least `target_follow_ramp_min_m`, 5 m), faded onto the merged lane by
`merge_s` as on the road path. A body moving across its lane keeps moving: its
heading against the lane, beyond what the lane turns within the lead time and
lane keep's 1 degree slack, carries on for lane keep's 1.5 s (`_lane_drift`).
Without it a TruckersMP truck sliding toward ego in its blind spot (`f9f9b2eb`, 5
degrees, offset 0.9 to 1.2 m) passed the following test each tick and was
snapped back onto its lane. The path is those points, resampled onto the
`BentPath` grid, not a curvature profile: integrating one put a 10 m radius turn
0.9 m off its lane after 26 m; the points stay within 0.3 m. Bodies on it point
along the motion, not the §8 mirror: it is a new consumer and nothing was tuned
on the mirror here, while in a tight turn the mirror swings a car's length
across the corridor. More than `target_follow_max_branches` (12), or any branch
it cannot build, gives no verdict.

**The verdict is spatial.** The mover is dropped when no body on any branch
comes within ego's corridor (ego and body half widths, `corridor_margin`, plus
`target_follow_clear_m`, 0) anywhere along ego's reach, on ego's plain arc or on
its road path when it has one. Where, not when: a time-aligned miss on bare
bodies dropped a crosser whose lane does cross ego's path because the timing
worked out (`affb36ba`), the uncertainty the crosser halo exists for. Turn
completion and lane keep judge by place for the same reason.

TruckersMP vehicles are judged the same way, by decision (Lukas, 2026-11-16): a
player who keeps the lane is filtered like AI, one who does not fails the
following test. Excluding them was tried; the two TMP positives it protected
(`652e5aa8`, `f9f9b2eb`) turned out to be gaps in the general guards, fixed below.

**Guards.** The first full run with a time-aligned verdict and none of these
cleared 42 false brakes and 3 false warnings but lost 29 true positives, delayed
2 and turned 2 late ones into misses, the same trade as the plain lane keep
above. Each guard answers one class of them:

| Guard | Class it keeps |
|---|---|
| Ego's road path checked as well as the plain arc | A lead in ego's lane on a bend: predicted along the lane it parted from ego's straight plain arc 50 m out (`6b1d35ec`) |
| Ego along every lane of its route it could take (`RoadPaths.follow_ego`, the same follow path) checked too | At a junction ego's branch is unknown until it steers: ego about to turn left across an oncoming car (`a839180c`), into a 90 degree bend at 28 km/h (`6260049a` partly) |
| No verdict for a body in ego's lane band on either path (`ctx.lane == EGO` or any body sample) | Leads in ego's own lane, cut-ins already in it |
| Ego on its lane frame (within `lane_track_max_offset_m`, 2.5 m, and lane keep's 20 degrees), not moving across toward the body faster than `target_follow_max_ego_drift_ms` (0.3 m/s, lane keep's) | Ego changing lanes into a vehicle that keeps its own (`b5880bda` at 3.2 m/s); ego 33 degrees off the junction lane it was read on (`f9f9b2eb`) |
| No verdict for a body the map puts in ego's lane (its nearest end within `lane_half_width` of ego's own track in the lane frame) | A slow truck dead ahead in ego's lane on a gentle bend while ego had no road path, so the plain arc read it outside (`652e5aa8`) |
| Ego not off centre away from the body by more than `target_follow_max_ego_away_m` (0.8 m) | A driver evading it (`72eb3a97`); every positive at lane keep's 1.0 m ego-offset cliff had ego off centre away from the target. Off centre toward it is allowed: the room is measured from ego's own track (`f0dca9e1`, 1.4 m toward a merger) |
| Not `head_on` | Oncoming traffic that `OppositeLaneFilter`'s measured-closing rescue kept |

Requiring ego's road path (ego following its lane) for any verdict was tried for
`a839180c` and dropped: at 96 km/h `f0dca9e1`'s ego, 1.4 m off centre, has no road
path. Following ego along every branch fixed it instead.

**Distances off the arc itself.** The corridor test and the lane-band check read
ego's plain arc as a path (`bend_arc` at its own curvature), not through
`project_to_ego_arc`, whose `max(d_arc, d_straight)` guard exists to keep ego's
steering from pulling oncoming cars into the ego bucket. Here it hid ego curving
into the next lane: at 90 km/h `c0686b57`'s ego curved left at about 10 m/s^2 while
the road bent right, toward a slower car in the left lane; a point on ego's arc
24 m out read 4.55 m off it.

**Measured** (2026-11-16, map corpus, against `latest_tune_base_full.json`, brake
onsets compared as well as verdicts: the geometry scorer counts a positive whose
brake starts later as a hit). The last full run (TruckersMP included, guards up to
the map-lane row) changed 39 clips; each later fix only keeps more, so the 255
clips any run had changed cover the current version. On them: 10 false brakes
cleared (`f0dca9e1`, `12dc00f0`, TMP `d7cb4f5e` among them), none added;
`09366bc8` brakes 4.48 to 4.69 s (a roundabout entry Lukas judged braked early
anyway); `df0e9ffd` loses a stray brake 1.8 s before its window, braking in it
neither way; `6260049a` is relabelled ignore. On the 487 unlabelled local clips on
the map, three change: `69c3b696` and `c8861dfa` lose a brake, TMP `0360826c`
brakes 4.56 to 4.77 s. Checked by hand (Lukas, 2026-11-16): every change is right.
`69c3b696` and `c8861dfa` were early or false brakes (labelled fp); `0360826c` is a
merging lane that turns into ego's, its first brake false while the car still
followed its lane; `09366bc8` braked too early anyway; `df0e9ffd`'s early brake is
false; TMP `d7cb4f5e` clearly follows its lane. A minimum reach of 20 m for slow ego
was tried for `69c3b696` and dropped: it brought both fp brakes back. Switched on
by default after that check (Lukas, 2026-11-16).

**Ego's front counts.** The corridor runs from ego's path point to the end of its
arc plus ego's front overhang (`fwd_len`), as the hit test's capsule does. Ending
it at the arc's end missed a crosser just in front of a slow ego's bumper:
`5118b3f6` (ego pulling out left at 15 km/h on the gas, a car crossing 10 m ahead at
50 km/h, Lukas: a clear true positive) braked 0.48 s later and half as long. The
price, by decision: `69c3b696` (driver already at full brake), `c8861dfa` and
`4bf4c6af` brake again, as without target follow. Behind the path point is left
out: braking cannot help a conflict there.

**Measured** (2026-11-17). Full map run on the defaults before the front fix
(`latest_tf_final_full.json`, 4385 shared clips): -29.00, 10 false brakes cleared,
nothing worse, positives changed only `09366bc8` and `df0e9ffd`. With the front fix,
off against on over the 323 clips any run or review had touched (the fix only
keeps more, so they cover it): no positive lost or later except `0360826c` (4.56 to
4.77 s, before its window; its first brake false, by review) and `df0e9ffd` (stray
brake gone); 14 labelled false brakes cleared entirely (`f0dca9e1`, `12dc00f0`, TMP
`d7cb4f5e`, `326d3686`, `96759a57`, `8f11e0e0`, `01f87a22`, `f1c06b45` among them),
7 reduced (`133eb85a`, `8f502aaa`, `22e2edf8`, all false the whole clip). On the
unlabelled contributed store (7151 clips on the local map) the version before the
front fix changed 65, listed in
`tools/aeb_corpus_run/corpus_agent_improvement/ids_target_follow_review.txt`; Lukas
rated the largest (all of them false brakes but `5118b3f6`, fixed above, `b84716ac`
a bad capture and `22e2edf8` unclear). No map: the standard corpus replay without a
map is identical on all 4386 shared clips.

**Joining its lane, tried and dropped** (2026-11-17). `3f41d3fe` (labelled fp): a car
pulling out of a side road ahead-right, still turning into the next lane (curvature
0.076, 10 degrees off it), is held on that turn by its plain arc into ego's lane,
counted as following only from 4.48 s, and latched when AEB engages at 4.66 s, before
the 0.25 s hold ends. Counting a car turning back into line within 0.5 m of a move as
following, with its predicted move across stopping once aligned, made it count from
4.1 s, but the brake stayed: pointing 10 to 14 degrees toward ego while it straightens,
and with ego drifting toward it at up to 0.8 m/s, its path comes within the corridor
margin of ego's (2.1 to 3.1 m against a 2.68 m bar). On the full map run it cleared no
new false brake and moved TMP positive `e41293d2` 0.04 s later, so it is out. What is
left there is margin, not prediction.

**TruckersMP weaves, tried and dropped** (2026-11-17). `e41293d2` (TMP, labelled tp)
warns at 2.94 s and brakes in the warm-up for vid 117, a car alongside in the next lane
that keeps it (0.1 m off, under 1 degree): its 0.4 to 0.6 s lane-keeping weaves read
0.002 to 0.0035 1/m from both curvature sources, the arc holds that for 3 s (7 to 10 m
of drift into ego's lane) and the following test reads it as 1 to 2.7 m/s^2 of turn
out of its lane. The radar's 25-sample fit halves the spikes but stays past the
tolerance. The triggers date from `a3392d2` (the TMP speed floor removal), not from
this stage. Counting a car within 0.5 m and 2 degrees of its lane as following through
a curvature spike, with the turn carried 0.5 s, removed the early triggers but cleared
no new false brake and lost `498282fa` (tp to miss) and `993fdee4` (tp to late, already
lane keep's heading-slack cliff): a cut-in starts looking exactly like that. What tells
a weave apart is time (it reverses within a second), which no single-frame test sees.

**Cost** (12 map clips, 3716 ticks, two replays per mode, paired per tick): +0.55 ms
p50, +3.7 ms p90, +31 ms worst, on 3.8 ms / 6.1 ms. Ego's every-lane paths are built
only when a body reaches the stage, each target branch skips ego paths whose box
cannot reach it, and the following test reads other branches and the lane behind
only when the vehicle's own lane falls short; the three cut the first measurement
(+1.0 / +7.9 / +72 ms) with every decision unchanged on the 323 clips. Tests: `tests/aeb/test_target_follow.py`.

### Lane join

`LaneJoinFilter` (`core/aeb/lane_join.py`, `lane_join_enabled`, map only, the last stage)
lets go of a mover that joins the lane beside ego's from further out while it can still stop
there (Lukas, 2026-11-25). The case is `c01e50a2`: a TruckersMP truck two lanes over moving
into the next lane at about 2 m/s, which its plain arc carried on into ego's lane because the
arc held 3.7 m/s^2 of turn for 3 s, where a lane change turns back halfway.

- **Ego's lane** is the one it keeps while it moves across it under `lane_join_change_drift_ms`
  (0.5 m/s), within lane keep's 0.8 m and 20 degrees. Faster, it is the lane ego can still settle
  in at `lane_join_ego_settle_ms2` (3 m/s^2) within `lane_join_ego_overshoot_m` (1 m) past its
  centre: its own lane while short of that centre, else the next lane on that side. Lane join
  makes this test itself and leaves lane change clear's 1 m/s^2 alone. Lane change clear's
  0.2 m/s binding flipped ego's lane every few frames and restarted every body's hold
  (`478d7717`); at 1 m/s^2 ego crossing at 3.5 m/s beside a truck that kept its lane had no lane
  at all (`ffb1688a`). Within `lane_join_ego_push_m` (1 m) of the centre it settles in, ego still
  pushing toward that side harder than `lane_join_ego_push_ms2` (1.5 m/s^2) has no lane either: a
  lane change eases off there, a swerve does not (`7f002208`, 0.3 to 0.9 m short at 2 to
  3.6 m/s^2, braked 0.14 s late without it; `ffb1688a` pushes as hard only 1.7 m or more short).
  While ego changes lanes only bodies on the side it moves to are judged:
  judging the lane ego leaves as "beside it" let go of its own lead (`b13f5c5c`) and cost 15
  labelled positives.
- **The next lane** is the map lane beside ego's on the body's side, searched from ego's foot.
  No such lane, or a next lane under `lane_change_lane_min_m` (2.5 m) from ego's at the body,
  is no verdict: where it has merged into ego's lane a car in ego's lane read 0.01 m beyond the
  next lane's centre (`6457d079`). Only bodies strictly ahead, within `lane_join_range_m`.
- **The body** is read by its distance beyond that centre (away from ego) and its rate toward
  ego now, a quadratic fit over `lane_join_fit_s` (0.4 s) of its own positions, never its
  curvature. The window's mean rate lagged a swerve by 0.2 s (`02e3a612`, 0 to 4 m/s across in
  0.3 s, a reckless cut-off that should brake).
- **Where it must stop.** Its body must stop `lane_join_clear_m` (1 m, lane keep's calm room)
  short of ego's: past the next lane's centre by the lane spacing less both half widths, the
  room and ego's own offset toward it (the overshoot while ego moves into its lane). With ego
  centred in 4.5 m lanes that is 1 m past the centre. Stopping on the centre itself (the first
  version) handed back trucks still crossing at 2.5 to 3 m/s 1 m short of it (`478d7717`,
  `4426f36d`).
- **It is let go** once all of these have held `lane_join_hold_s` (0.25 s): its centre sat
  beyond the next lane's far edge (half the lane spacing) within `lane_join_from_s` (3 s), or ego
  is moving into its lane, beside which any body beyond the next lane's centre is outside it; it
  is still beyond the centre; it moves across slower than `lane_join_max_rate_ms` (3.5 m/s);
  stopping where it must needs under `lane_join_max_settle_ms2` (2 m/s^2); it travels along the
  lane at `lane_join_min_speed_ms` or more, crossing no steeper than `lane_join_max_cross_ratio`
  (0.25: speed across over speed along, about 14 degrees; `39d96205` came 3.5 m/s across at
  6 m/s along, every filtered false brake read 0.17 or less) and braking no harder than
  `lane_join_max_brake_ms2` (3 m/s^2; `e0638fb2` braked at 7.6 beside ego's lane, the filtered
  false brakes at 2.3 or less); and it is not latched, crash-confirmed or head-on. A
  reading that jumps further than the body could move, across a gap too, or a change of side
  forgets where it came from. A TruckersMP trailer takes its tractor's verdict, because the
  tractor shows where the truck goes; trailers are not judged themselves. While the lane frame
  itself is missing (ego's lane handing over mid lane change, `ffb1688a`) the last verdicts hold
  for `lane_join_gap_s` (0.25 s); a frame that exists but fails ego's tests holds nothing.
  `lane_join_accel_lead_s` (0, off) judges a body still pushing toward ego where that push leaves
  it later: at 0.3 s it read `c01e50a2`'s own lane change push as a swerve and braked again.
**Why the far edge.** Without it (the single rule) the stage also let go of cut-ins from the
next lane that start on or beyond its centre: `e40cccb7` braked 0.8 s later, `6457d079` engaged
1.3 s later, `bca96716` went from 0.44 s before its window to 0.33 s into it. With it a car
already in the next lane is let go only beside a lane change of ego's into the lane between.

**Measured** (2026-11-26, map replay, lane join on against off). Labelled (3993 clips on the
map): only false brakes change. `478d7717`, `4426f36d`, `ffb1688a`, `fa55c804`, `1e13ace1` and
`c6e84845` go silent, `99112930` keeps its brake with fewer warnings, and no labelled positive
brakes, warns or engages later. Unlabelled (11408 on the map): 14 clips lose their brake
(`c01e50a2` and `5cb35565` among them, both false by Lukas), two lose their first onset, and 11
brake 0.06 to 0.31 s later. Without the three guards the tuned rule lost `39d96205` and
`e0638fb2` and braked `7f002208` 0.14 s late.

### `BendChainFilter`

A queue standing in the oncoming lane on a bend sits on ego's arc while ego has
not yet steered into the bend, so each stopped car reads as an obstacle dead
ahead. The other vehicles say where the road goes: `core/aeb/bend_chain.py` reads
the bend from them, never from a map or the road model (the road model follows
too slowly for AEB).

- Target: stopped or crawling (`max(speed, measured ground speed) <=
  bend_chain_max_speed_ms`, 3 m/s; an unknown track keeps it), facing ego (heading
  dot `<= -bend_chain_min_facing`, 0.7), not latched or follow-flagged.
  TruckersMP trailer records may be the target (`bend_chain_trailer_targets`):
  the braking id was often the trailer.
- Lane-mates: every other non-trailer vehicle in `FilterContext.frame_vehicles`
  `bend_chain_s_min_m..s_max_m` (3-70 m) along the target's heading whose
  position and heading agree on one circle through the target: implied
  curvatures `2 lo / s^2` and `dh / s` within `bend_chain_k_tol` (0.006) and the
  position within `bend_chain_lat_tol_m` (1 m) of the heading-predicted bend. The
  last test is what keeps a car one lane over at 40 m from passing for a mate on
  a fake bend. A mate may face either way.
- At least `bend_chain_min_mates` (3), with mates both ahead of and behind the
  target. The fitted lane is extrapolated to ego only from the member nearest
  ego along it (`bend_chain_max_gap_m`, 40 m), and the target is dropped when ego
  sits `bend_chain_clear_m` (2.6 m) or more off that lane, heading within
  `bend_chain_max_angle_deg` (15 degrees) of its tangent.

The stage runs inside the avoidability gate, whose parked scope ends a drop at
the braking deadline. A crawler is outside that scope, so the stage applies the
same deadline and body test to it itself. Corpus 2026-10-25 (2625 clips):
-5796.5 to -5804.0, `48397295` and `772faf71` FP to TN, `167806f4` and
`9f205c43` false warns cleared, nothing worse. Offline, without the facing
condition, the same fit dropped 2 true positives (same-direction queues). Parked
cars only: -0.75. Without the crawler's deadline hold: -14.5, the extra two
(`2ea43aa9`, `e85c4635`) braking at the deadline.

### `BendPoseFilter`

A truck or car parked on the shoulder of a bend sits on ego's straight or barely
curved arc while ego has not yet steered into the bend (`c5db3acb`, `8e530f10`):
dead ahead or a metre off it at 60 to 70 m, turned 8 to 13 degrees the way the road
goes, and ego later passes it 4 to 5 m to its side. `core/aeb/bend_pose.py` reads the
bend without a map.

**Why the earlier stages miss it.** Every parked-body stage is a guess inside the
avoidability gate, and at road speed the guess is overruled the moment it matters: the
arc first reaches a body 65 m out, where at 105 km/h the clearance demand is already
9.2 m/s^2 against a deadline of 10.9 (`c5db3acb`), and in `8e530f10` it passes the
deadline 0.1 s after the first hit. Under that, `OutOfLaneParallelFilter` keeps any
body with a centreline sample in the lane band of ego's arc, and the corner-entry
stages need an implied curvature `bend / range` of 0.005 where these read 0.0021 and
0.0034 (lowering it to 0.0025 already lost `c7546a38`). With the map, lane clear
drops `c5db3acb` for a second and then ego's drift toward the body (0.30 to 0.43 m/s,
the driver late into the bend) breaks its 0.3 m/s calm bar.

**The pose alone does not separate them.** Over the corpus, of the stationary bodies at
brake onsets turned 4 to 30 degrees and standing 2 m or more outside a lane bent by their
own heading, 55 were at true onsets against 195 at false ones: TruckersMP crash scenes
leave cars askew in the lane, and a bend that starts ahead of ego puts in-lane cars
outside a lane bent from ego. What separates them is the rest of the road:

- Target: stationary by the speed field and the raw track (`measured_stationary`), not
  latched, follow-flagged or crash-confirmed, 20 to 100 m ahead, turned (folded, so a
  body facing ego counts) 4 to 30 degrees.
- The bend comes from other vehicles 10 m or more ahead and within 40 m of the body
  along ego's axis, turned the same way by 2 degrees or more, each scaled to the body's
  range (`turn * ahead / their ahead`). Moving traffic (4 m/s and up, TruckersMP
  trailer records excluded) keeps to its lane, so its median is read first. Without
  agreement there, the parked row is read: the nearest parked body, trailer records
  included, because a row bends with the road only near the body (`8e530f10` turns 13
  to 46 degrees over 30 m, and a median of the row read 28.6 against 12.6).
- The body must be turned with that bend: at least half of it and at most 30 % (3
  degrees minimum) beyond it. A body turned well past the road is a car askew, which
  says nothing of where the road goes. A body turned less is parked along it askew,
  and the bend used is halfway between the two (`bend_pose_bend_blend`): the lesser
  alone put `c5db3acb`'s trailer 2.43 m out, traffic's alone over-reads a bend that
  tightens past the body.
- Ego's lane on that bend: curvature linear from ego's own to the one that turns the
  road by the bend at the body, so left offset `k_ego x^2 / 6 + bend x / 3`. The body
  is dropped when it stands 3.0 m or more outside that, on the side away from the bend.
  The chord model (`x tan(bend / 2)`, the bend starting at ego) touched more true
  onsets at every threshold in the offline onset sweep.
- Ego turning toward the body's side harder than 1.5 m/s^2 is a lane change or swerve
  toward it, not the road (`1d7eb731` swerved at 2.6 m/s^2), and a bend ego could not
  take at 6 m/s^2 at its speed is no road ego is on.

**Outside the avoidability gate, by decision.** Inside it the stage would change nothing
on the clips it exists for (above). The corroboration is what stands in for the gate, and
the map outranks the pose: a body lane track holds on ego's own track is kept (Map lane
rules), so with map data a crashed car in ego's lane is never dropped once the map has seen
it there for `lane_track_hold_s`. Closed loop on the synthetic bends of
`tests/aeb/test_road_bent_scenarios.py`, a two-car pile-up in ego's lane round the bend (the
second car turned with it, reading the bend) brakes exactly as with the stage off, on R 40 to
250 bends (`test_a_crashed_pile_up_round_a_bend_brakes_the_same_with_the_bend_pose_stage`);
without the override the stage dropped those cars on up to 69 ticks.

**The cost without a map.** Every crashed-car case on that track brakes as before at speeds
the bend can be taken at. A pile-up 8 to 18 m into a tight bend, ego still on the straight
toward it faster than the bend allows, brakes later: R 40 at 20 m/s (10 m/s^2 to take it)
0.3 to 0.6 s, R 60 at 20 m/s 0.13 s, and at 16 to 20 m/s some warnings come 0.1 to 0.7 s
later. The pose reads a bend that starts at ego, so a sharp bend that starts ahead looks
like the body stands outside it; the bend read from the bodies cannot tell the two apart.

**Corpus** (2026-11-22, 4456 labelled clips, after Lukas relabelled `72456399`, `1d7eb731` and
`6784d69d` as false positives): no map -8144.50 to -8250.75, 39 FP to TN (`c5db3acb` among
them), 5 FP to a warning only, 29 false warnings cleared; with the map -8839.75 to -8919.25, 33
FP to TN, 4 to a warning only, 14 false warnings cleared. One true positive to a miss either way,
accepted by Lukas: `2305570d` (sev 1, ego passed 4.3 m beside the parked rig). Measured and not kept: moving traffic
alone with a 0.7 tolerance (+120.5, seven positives lost, among them `2615ce44` and
`ee3089f1` whose traffic read twice the body's turn), any vehicle with 0.7 (+85.0).
`8e530f10` (unlabelled) no longer brakes at 4.17 s; its later brake at 8.82 s is
unchanged. Tests: `tests/aeb/test_bend_pose.py`.

### `EgoEvasionFilter`

After all previous stages pass, checks if ego could steer around the target
within `evasion_g=0.08 g`. Uses `margin=0.0` for evasion arc checks (physical
body clearance, not padded corridor).

**The escape arcs and the grip cap.** `thread.py::_evasion_kappas` offsets the
ego path by `delta_kappa = min(evasion_g / v², evasion_max_dkappa)` on each
side. While `EgoPathModel` has saturation confirmed, the arc that turns
*tighter* than the line ego holds may only spend the grip left over
(`cap - |kappa_path|`), so a truck already at the ceiling has no tighter escape
route. The arc that unwinds asks for less curvature than the path and is never
limited; in the linear regime neither is. The allowance fades with
`sat_weight` rather than switching, because clamping outright on the arming
frame stepped the corridor edge 1.8x as far as the path under it.

**The low-speed cap.** `evasion_max_dkappa` caps the offset, and at 0.008 it bound
below about 10 m/s, where `evasion_g / v²` would allow far more: the escape arcs
assumed a truck at walking pace could barely steer, so bodies the driver was
plainly turning past at a yard or junction reached collision evaluation. 0.016
binds below about 7 m/s. Measured 2026-10-24 over 2629 clips: 0.010 and 0.012
cleared 2 false brakes, 0.016 to 0.025 cleared 3 (`2f02076c`, `6ef94605`,
`063950fc`), no positive moved at any value. The same cap bounds the
`OppositeLaneFilter` evasion arcs.

**`ctx.lane == Lane.EGO` by itself never bypasses this stage.** Lane-EGO
classification is not evidence of danger: stationary shoulder vehicles and
passing traffic on wide or curved roads land in the EGO bucket routinely, and
a target a 0.08 g steer clears is not a threat whatever bucket it sits in.
The in-lane closer bypass below uses the straight body frame (`|lat|`, axial,
closing), not the lane bucket, because a parked truck's arc origin inflates
`d_abs` into `OPPOSITE_OR_OUTER` while the body is still dead ahead.

| Bypass | Condition | Why |
|--------|-----------|-----|
| Latched threat | `v.id in latched_threat_ids` | Mid-brake hold. Dropping the vehicle AEB is already braking for empties `colliding_ids` and collapses demand. Same seat as `OutOfLaneParallelFilter`. |
| In-lane closer | ahead, straight `\|lat\| <= lane_half_width`, closing `> aeb_min_closing_ms` (1.0), and co-directional or stationary | Pre-brake rescue for a lead in the lane band. Weak closing stays on the 0.08 g check. Shoulder FPs sit outside the band (`fp_parked_shoulder` x=2.2). |
| Head-on | `head_on` **and** target moving | Oncoming traffic belongs to `OppositeLaneFilter`, which runs its own evasion arcs at `evasion_g_oncoming`. A *stationary* target facing ego is a parked obstacle, not oncoming, so it runs the check unless the in-lane closer bypass already took it. |
| Trailer swing | out-of-lane co-directional mover with a body inside `lane_half_width` | Genuine rear-end course; crash clip 434f0401 must never be evasion-suppressed. This is the one place the trailer-in-lane rescue is deliberately *stronger* than `Lane.EGO`. |
| Follow-threat | `v.id in follow_threat_ids` **and** ego at or below `follow_threat_evasion_exempt_kmh` (50 km/h) | Measured to keep low-speed true positives (follow-threat flag section). Above it the latch is ACC-shaped lead tracking, which does not establish danger, so it does not shield a target. |

Do not change the OR-of-sides rule (suppress if *either* 0.08 g arc misses)
into AND: that re-opens the shoulder FP class the 0.08 g filter exists for.

---

## 4. Ghosts: bodies AEB cannot hit

AEB skips two kinds of body before they reach the precompute or the pipeline,
and draws them in the debug window as ghosts (grey, dashed, `AEBSnapshot.ghost_ids`).
Both kinds are skipped even while latched, and end the latch. TruckersMP targets
otherwise run the same pipeline as
AI traffic: there is no TMP speed floor any more.

### No TMP speed floor (removed 2026-10-12)

Until v1.1.3, `TmpRelSpeedFilter` and a twin in the collision precompute dropped
every TMP target under 15 km/h relative speed above 50 km/h, and under 50 km/h
relative below it, against an ego speed latched at warn onset. It stood in for a
no-collision zone signal that did not exist yet, and it hid real low-speed
dangers with the ghosts: below 50 km/h the follow-threat flag was AEB's only way
in (card 127), and a truck backing across ego's lane at 40 km/h (`d80936f9`)
stayed silent by design. The zone gate below, the exit hold (radar §18), TMP SDK
speed with the lag split (radar §19) and the overlap gate cover what it guessed
at.

Measured on removal (933 local / 548 remote labelled clips): local -189.82 ->
-275.98, remote +618.41 -> +542.79. Seven misses or late brakes now brake in time
(`d80936f9`, `ccc7eaa4`, `ed2d9555`, `2f525a54`, `208f32fb`, `676db3b8`,
`7e2a64b7`). The costs are the false brakes the floor had been hiding: `af84dcc5`
(oncoming TMP truck passing at 1.5 m, 12.7 m/s^2), `8e213c9e` (TMP trailer beside
a bend at 50 km/h whose demand steps 0.06 -> 10.3 m/s^2 in one frame), `000a3c1a`
and `1a9f5ffa` braking longer (both fixed by the overlap gate), and three false
warns under a second. Do not bring a speed floor back to fix one of these: find
the stage that let it through, as for AI traffic.

### No-collision zones

While radar's zone gate is open (`core/radar/README.md` §18) every TMP id is in
`ncz_ids`, and `_read_radar_snapshot` folds them into the set AEB skips with the
off-surface ids. After a reported zone exit, the rigs still inside ego stay in
`ncz_ids` until they separate (radar §18, "Exit hold").

**A zone ghost ends the latch.** At the top of `AEBThread.loop` every latched id in
`ncz_ids` is released (`_release_latched`), so it is skipped like any other zone
ghost. Inside a reported zone no player can be hit, latched or not. The exemption
it replaces only ever acted when the zone opened mid-brake, and that is the case
that turned into a ghost: driving at walking pace into trucks parked inside a
zone, AEB latched them before the zone opened and then braked inside them for as
long as ego overlapped them, since an overlapping body collides every frame and
refreshes its own latch (`807b5b28`, 2026-10-12). A wrong zone flag next to a
real truck is the gate's own failure to guard (radar §18: fresh, connected,
confirmed, teleport guard); it already drops every unlatched truck.

### Overlap ghosts

Two solid bodies cannot sit inside each other, so a body found deep inside ego is
not something AEB can hit: a TruckersMP player ghosted by lag, by a zone ego
cannot see, or by TruckersMP pulling two crashed players apart; an AI car spawned
on top of ego. `OverlapGhostHold` (`core/aeb/overlap_ghosts.py`), stepped once per
AEB tick in `AEBThread.loop`, finds them and AEB skips them like zone ghosts:

- **Deep, or inside for too long.** A body arms the hold when it overlaps ego's
  box shrunk by `overlap_ghost_depth_m` (0.3 m) on every side. It also arms once it has stayed
  inside ego's box shrunk by `overlap_ghost_contact_m` (0.2 m, the exit hold's box
  slack) for `overlap_ghost_persist_s` (0.3 s) without a break; a gap between
  steps longer than that (a pause) restarts the count. Ego's box is the §17
  wheel geometry from `ego_box`, the one the radar exit hold uses.
- **The bodies AEB evaluates.** Vehicle records via `vehicle_box`, nested trailers
  centred on `tr.position` as AEB's own arcs and debug view place them. ACC's
  `trailer_vehicles` shift TMP nested trailers from the coupler to the centre;
  with that body, ego sat 1 m inside the second trailer of TMP doubles it was
  following at 20 m (`b08d8245`, `ee735383`). A first version measured that
  body and, with a 0.5 m bar, lost 12 true positives, most of them to it.
- **Whole rigs.** A hit on any body holds its rig: TMP trailer records with their
  tractor (`rigs_inside`, the exit hold's pairing) and a vehicle with its nested
  trailers.
- **Held until separation.** A rig stays a ghost while any member overlaps ego's
  unshrunk box, then is released. Unlike the exit hold, a new deep overlap arms
  it again.
- **AI and TMP alike.** Neither can overlap ego that far for real.
- **Latched ids too.** A latched body that arms the hold is released from the latch
  (`_release_latched`) and skipped, as a zone ghost is. Lukas, 2026-10-20: past the
  depth bar a body is ignored no matter what (see "Why no latched exemption").

Why the persistence arm: real contact is an impact, not a slow merge. Of the
labelled positives that overlapped their target at AEB's first engagement, none
had been 0.2 m inside for more than 0.08 s (the contact frame), while the ghosts
had been for 0.65 to 7.6 s. Without it, a ghost that slides in slowly reaches the
engage bar before the depth bar: driving at 13 km/h through TMP trucks parked
just past a zone exit, AEB latched one 1.05 m inside after 0.75 s and kept
braking as it went deeper (`f392c9ce`, 2026-10-12).

Why no latched exemption (removed 2026-10-20, Lukas's decision over the measured
cost): AEB braked among TruckersMP trucks that drove into ego in a zone the gate had
missed (`f42de1cc`, radar §18 teleport guard), because each had been latched on
approach and a latched body was never a ghost. Lukas wants a body past the depth
bar ignored without exception and judged the crash clips' box depths unreliable
(early previews sized car bodies as trucks). Corpus A/B on 1734 labelled clips,
exemption kept vs removed: the release fired on 159 clips, 149 of them real
crashes; 134 brake less (6667 -> 4163 ticks), and in 126 crash clips AEB lets go
after impact at a median 24 km/h (p90 66, max 109; 47 above 40 km/h, e.g.
`c62004d2` from 74 km/h, `5c0982fe` from 52). The affected clips span every build,
18 from 1.1.1 on. `148e8a47` turns from TP to late, `55848211` scores better, four
false brakes get shorter (`bfbb351e` 125 -> 18 ticks); net +17 on the score, which
cannot see post-impact braking. Replay rides the already-braked recording, so the
live speeds would be higher. The zone fix alone silences `f42de1cc`; this rule is
for ghosts the zone gate never sees.

Why 0.5 m: Lukas lowered the bar from 1.5 m on 2026-10-17 to ghost more
overlapping bodies. It sits under the 0.73 m real-contact depth measured below,
which the 1.5 m history says not to do. Corpus replay, tick by tick, on the 975
scored clips: no verdict moved and the score is bit-identical (-1753.00). The
hold differs on 63 clips; on 62 nothing AEB does changed, and `cca0f835` loses 18
ticks of brake and warn, 17 of them after its window (8.17 to 9.12 s, window ends
8.20 s): the impact tail, where the body is deep and no longer latched. No clip
gained a tick. Probed lower: 0.3 m is identical to 0.5; 0.2 m loses 38 ticks on
4 clips and turns `3b90c5e8` and `0492498b` from late into misses, still with no
gain. The corpus cannot see the exposed case: a positive is a TP if any
tick of its window engages, so a fast crash where the first frames of overlap are
already past 0.5 m (the `eb92f30d` class, 155 km/h closing, 0.73 m at first
engagement) loses its last frames unseen.

Why 1.5 m (history): replayed with the gate off, AEB's first engagement on 705 labelled
positives found the colliding body overlapping ego in 10 of them, by 0.73 m at
most (`eb92f30d`, SP, 155 km/h closing), apart from `d2989cac` (below). The
ghosts it braked for were 1.7 to 2.4 m inside at that moment and 2.2 m or more at
their deepest. Bars of 1.0, 1.5 and 2.0 m score identically; 1.5 leaves room on
both sides. Real threats do get deeper once ego is into them (2.5 m inside its
labelled window on `f217b4eb`), every time after AEB had engaged: that is what
the latched exemption was for until 2026-10-20 (above).

Measured on top of the floor removal: local -275.98 -> -277.27, remote +542.79 ->
+537.79. `aeaa0d6c` (SP trailer appearing inside a stopped ego), `addfcf09` (TMP
car inside ego from the first frame) and `1a9f5ffa` (TMP cars on ego's hip at
walking pace) go silent; `000a3c1a` brakes 1.4 s instead of 5.3 s. One cost:
`d2989cac` (sev 1) swiped a parked TMP trailer at 40 km/h, lost 8 km/h on impact
and slid on through it to 2.8 m. AEB's late brake there came after the impact and
after the labelled window, and is now blocked: late becomes a miss.

Do not lower the bar further, arm on shallow overlap, or
measure nested trailers on a different body from the one AEB evaluates: each turns
a real crash into a ghost. Bringing the latched exemption back is Lukas's call: it
restores post-impact braking and AEB braking inside latched ghosts together.

---

## 5. AEB Thread Interface

Read from other threads (acquire `data._lock` first):

```python
aeb = registry.get_thread("aeb_thread").data
aeb.AEB_warn                       # bool: warn fraction or TTB, after user-braking suppression
aeb.AEB_brake                      # bool: engagement latched and target > 0
aeb.AEB_cue                        # bool: HMI cue (warn OR brake, sound's gate, quiet once stopped); all visuals read it
aeb.AEB_target_decel_ms2           # float: rate-limited commanded decel (m/s²)
aeb.AEB_ff_decel_ms2               # float: FF decel (m/s²); engaged: the demand; idle: confirmed demand >= aeb_ff_min_frac, else 0
aeb.AEB_required_decel_ms2         # float: slope-corrected required decel
aeb.AEB_effective_max_decel_ms2    # float: slope-corrected capacity ceiling
aeb.AEB_realized_decel_ms2         # float: lead-compensated measured decel
aeb.time_to_brake                  # float: seconds (1e9 = no threat)
aeb.em_stop_requested              # bool: mirror of AEB_brake
aeb.snapshot                       # AEBSnapshot: full debug state
```

### With AEB off

With `AEB_enabled` and `debug` both off the collision checks rest. The loop still builds ego's path and,
while ACC needs it, the scene lookahead's prediction, because ACC reads both. The tick that sees AEB go off
clears every target, latch and confirm window, lets go of the brake at once and publishes an idle snapshot
(`_stand_down`); before 2027-01-01 a brake already on ran out its release hold first. Switching it on starts
as after a restart. With `debug` on everything runs, for the debug window and the clips. Enforced by
`test_switching_aeb_off_mid_brake_lets_go_at_once`.

### Continuous-decel logic

1. Pipeline runs as before. First `suppressed=True` short-circuits.
2. For surviving targets: collision check yields `unbraked_hit` and
   `braked_hit`. Per-target `closing_speed` is the **vector magnitude** of
   the relative velocity in world frame (`|v_ego_vec − v_target_vec|`), not
   the axial projection onto ego's heading. The axial form clamps to zero
   for rear-overtakers and misses the rear-end-worsens case.
   - `braking_worsens` is set if either:
     - `braked_hit is not None` and (`v_target_along_ego > ego_speed`
       — pure rear-overtaker shortcut for imminent collisions where
       `t_braked` is too small for the comparison below — **or**
       `closing_braked > closing_unbraked + brake_worsens_hysteresis_ms`
       — cross-traffic where braking parks ego in target's path), **or**
     - `braked_hit is None` and `v_target_along_ego > ego_speed` and the
       target is behind ego (`dx·ego_fwd < 0`): full braking clears a
       rear-overtaker entirely, but feeding its closing speed into
       required_decel still reads an adjacent-lane pass as a frontal
       threat (passing FP clips f0b2ace6 / 02642609). Scoped behind ego
       so a faster crosser ahead, where braking *is* the avoidance, still
       contributes.
   - Targets flagged `braking_worsens` are added to `braking_worsens_ids`
     and excluded from `best_ttb` / `best_v_closing`. AEB engagement on
     these is forbidden.
   - Non-worsens targets set `ttb = unbraked_ttc` and contribute to
     `best_ttb`, `best_closing_distance`, `best_v_closing` (all from the
     lowest-`ttb` target).
3. Required decel, **per target, aggregated by `max`** (`core/aeb/clearance.py`).
   The demand is the smallest constant ego decel that keeps ego's front behind
   every body it would otherwise occupy the same space as. See
   "Clearance-based demand" below for the derivation.
   ```
   # per occupancy sample k of one target, with lag = stop_buffer_response_s:
   D_k        = s_near(t_k) - ego_front_to_surface - stop_buffer   (- latched pad)
   a_roll     = 2 * (v0 * t_k - D_k) / (t_k - lag)²      # still rolling at t_k
   a_stop     = v0² / (2 * (D_k - v0 * lag))             # stopped before t_k
   a_k        = a_roll if a_roll * (t_k - lag) <= v0 else a_stop
   required_target   = max over k of a_k                 # INF when unavoidable
   required_decel    = max over targets of required_target
   # ego_front_to_surface = fwd_len (capsule_extents), the bumper itself
   road_grade        = tan(ego_pitch_rad), 0 if |·| > MAX_EGO_GRADE
   slope_accel       = g · sin(atan(road_grade))      # +ve = uphill
   downhill_offset   = max(−slope_accel, 0)           # gravity stealing brake force
   effective_max     = ego_decel_frac · capacity_estimate − downhill_offset
   capability_decel  = capacity_estimate − downhill_offset
   effective_required= required_decel + downhill_offset
   ```
   `max` over targets, not "the lowest-`ttb` target's demand". A crosser can now
   report a low demand honestly, and with the old single-target selection it
   would have masked a slower-`ttb` lead behind it. `best_ttb` stays a separate
   aggregate for the TTB slam and the displays.
   **`ego_front_to_surface` is `fwd_len`, the bumper.** The capsule insets its segment by
   `half_width` and the cap lands on the body end (radar README), so adding `half_width`
   again (2026-07-19 to 2026-10-04) put ego's front 1.27 m ahead of the real one on the
   FH: every stop ended `ego_half_width + stop_buffer` short at any speed, 1.82-1.91 m in
   that day's clips at `stop_buffer` 0.5. Every `stop_buffer` tuning before the fix carried it.
   **The build-up reserve is latched at engagement.** Before engagement the lag
   term is live, because the entry decision has to
   account for build-up. Once engaged it becomes a fixed distance
   (`_engage_pad_dist_m`, seeded from the rate the binding constraint actually
   closes at) and `lag` goes to zero, cleared on disarm. Re-charging it every tick was
   the "brakes hard then fades out" complaint: the reserve shrinks with speed,
   so it hands metres back through the stop and the demand decays with it.
   **The stop buffer follows the closing speed, latched at engagement** (Lukas,
   2026-11-18). `stop_buffer_m` gives `stop_buffer_low_m` (0.3 m) at a closing speed of
   `stop_buffer_low_kmh` (10) or less, linear up to `stop_buffer` (0.5 m) at
   `stop_buffer_full_kmh` (60) and above. Idle, the closing speed is read off the
   occupancy profile itself (ego speed less the rate `s_near` moves over its first
   0.5 s, so a crosser or a parked body closes at ego's speed), which keeps the avoidability
   gate, the warn lead and the engage test on the same buffer. At engagement it is
   latched with the reserve, on the binding constraint's closing rate
   (`_engage_buffer_m`), and cleared on disarm. Read live through the stop, every
   stop ended on the short buffer, because any stop ends at a crawl: on the stop sim
   60 and 90 km/h stops went 0.52 -> 0.33 m. Latched, those are unchanged and 25 to
   40 km/h stops end 0.08 to 0.14 m nearer (0.41 to 0.54 m on the solo and trailer rigs);
   engagement moves 0.1 to 0.17 m later there. `stop_buffer_low_m = stop_buffer`
   restores the flat buffer (`tests/aeb/test_stop_buffer_latch.py`).
   Replayed on clip e9fb04c9 the commanded decel fell 10.68 to 0.41 m/s²
   across a 2.4 s event, with the warn still sounding at the end. Latched, the
   command holds, the event is 0.7-0.9 s shorter, and the residual gap grows
   from 3.1 m to 5.0 m at 100 km/h with the p90-lag margin unchanged.

   Note what this exposes rather than causes: with `aeb_engage_frac` at 0.85
   and `aeb_engage_frac_certain` at 0.90, AEB only fires when the threat needs
   ~90% of the truck, so a *consistent* stop at that demand is a near-maximum
   stop (~80% of the event at the command cap). The gentleness in the old
   profile was the reserve leaking, not a designed proportionality.

   Two bases, and mixing them up is the "AEB steps in far too early and then
   crawls to a stop" bug. `effective_max` caps the *command*, because
   `ego_decel_frac` is the headroom the tracking controller corrects into.
   `capability_decel` is what the truck can actually deliver, and that is the
   only honest question for an *entry* threshold. Basing entry on
   `effective_max` multiplied the two hedges and put the real bar at
   `0.85 · 0.90 = 0.765` of capacity: 3.7 m of extra trigger distance at
   100 km/h on a 13.89 m/s² double. Small next to the capacity error that
   shipped alongside it (20 m), but it compounds with it.
   `capacity_estimate` is read from `sending_thread.data.aeb_max_brake_ms2`
   (per-truck `aeb_capacity_ms2`, physical full-pedal decel) with a fallback to
   `max_brake_ms2` then a constant. The tracker itself stays in I=1.1 units
   for the mapper and ACC. Clip replay overrides `_read_max_brake_ms2` with
   the recorded number and must not re-apply the live slider.

   **The slope term is the one place radar's negated pitch does not cancel.**
   Every consumer in `core/radar/elevation.py` pairs `ego_pitch_rad` with a
   forward axis negated the same way, so the gate is exactly sign-invariant
   (radar README §15, "the doubly-negated frame"). Gravity has nothing to pair
   against, so this is the only site that has to know which way is up. Do not
   try to fix it by changing the sign in `core/radar/thread.py`: that breaks the
   gate and leaves this term wrong anyway.

   **A pose past `MAX_EGO_GRADE` reads level**, the same bound and the same
   discard-not-clamp policy the elevation gate uses. Unclamped, a wreck, an
   embankment or an airborne truck injected up to 9.81 m/s² into
   `effective_required` and out of `capability_decel`; measured `|ego grade|`
   p100 on real road is 0.126. Corpus effect of the clamp alone, over the 1,275
   clips scored both before and after: two false positives recovered
   (`bb8f3596`, `50df93bc`, both long weak brakings at 1.0-1.8 m/s² with no
   threat behind them) and **zero** other clips moved by any amount.

   `threat_present = required_decel > 0`. Slope modifies a threat-derived
   demand, it never sources one: `warn_by_decel` and the FF branch both
   require `threat_present`. Deceleration-based entry also requires positive
   demand from an engagement-eligible target. In `295a4008` the 1.22 m/s² grade
   offset alone crossed the reduced entry bar. Without the warning gate the
   offset raises `effective_required`
   and lowers `warn_threshold` (itself `0.5 · effective_max`) at the same
   time, so pitch alone crosses the bar once `downhill_offset ≥ 0.3 ·
   capacity_estimate`, about 17°. Public roads never reach that; a wreck,
   an embankment or an airborne truck does immediately, which was the
   phantom-warn-after-crash class (clip b530ea7b: 9 warn ticks and 92 FF
   ticks up to 3.16 m/s² with `colliding_ids` empty and `ttb`/`ttc` at
   infinity for the entire clip; 844 of 7199 corpus warn ticks were pure
   slope). The time-to-brake entry branch stays independent: it owns the
   geometric threats where `required_decel` collapses to 0 by design.
4. Engagement hysteresis (slope-aware):
   - `brake_ttb_active = (time_to_brake < cal.brake_ttb + cal.brake_response_window_s)`
    : emergency criterion for path-crossing / arc-cross threats where
     `v_closing ≈ 0` collapses the `required_decel = v_closing²/2d` formula
     but the geometry still says full brake can't avoid intersection. The
     `brake_response_window_s` headroom compensates for actuator lag + the
     rate-limited brake ramp so the slam fires before impact rather than
     after the pedal has already needed to be at full. Without it, AEB
     stays in WARN forever in these scenarios.
   - Geometry-driven engagement latch: once engaged, hold engagement
     while any colliding target has `unbraked_ttc < disarm_hold_ttc_s`.
     A working brake pushes `effective_required` under the disarm
     threshold and headway over the distance latch by construction
     (`required ~ v²`, `headway = d/v`), so a narrow hold window releases
     mid-stop and the event pumps: release at ~30 km/h closing, coast,
     re-engage at 7 m (clip 29c8e7e0). The hold releases when the target
     clears laterally (not colliding), accelerates away (ttc grows), or
     ego stops (no closing → ttc ∞). Entry is untouched.
   - Latched threats never hold the brake by themselves: see
     "Latched-threat hold" below. The latched set keeps a target in the
     pipeline and on the instant re-engage path, nothing more.
   - Engage when `effective_required ≥ aeb_engage_frac · capability_decel`
     **OR** `brake_ttb_active`, subject to the tiered entry certainty gate
     below. `aeb_warn_near_full_frac` shares this base so it stays equal to
     `aeb_engage_frac` in absolute terms; `aeb_disarm_frac` and
     `aeb_warn_frac` stay on `effective_max` and are unchanged.
   - **Tiered entry certainty gate**: a new engagement additionally requires
     one of: (a) `brake_ttb_engage_active` (imminent, full brake barely
     avoids: instant), (b) certain geometry: a colliding, non-LOS-vetoed
     target in `Lane.EGO` with `|fwd_dot| ≥ aeb_certain_fwd_dot` (aligned
     in-lane traffic: rear-end or wrong-way, whose collision prediction
     barely depends on arc extrapolation: instant), (c) continuity: a
     colliding target already in `_latched_threat_ids` (instant), or (d)
     qualification sustained for a geometry-graded confirm window (tracked
     by `AEBThread._engage_confirm`, an `OccupancyConfirm`; reset while
     engaged): `aeb_engage_confirm_s` when any qualifying colliding
     target is **near-certain** (in `Lane.EGO`, or aligned `|fwd_dot| ≥
     aeb_certain_fwd_dot` in any lane: one classification step from
     certain), else `aeb_engage_confirm_oblique_s` for **oblique
     out-of-lane** threats, the extrapolation-fragile class (corner
     sweeps, mutual-turn passes) whose corpus phantoms qualify ≤ ~0.15 s.
     A TMP crosser the avoidability gate released, on a measured line within
     0.3 m of ego's centre, waits `tmp_cross_gate_confirm_s` (0.20 s) instead
     ("Avoidability gate", crosser confirm). So does a trapped crosser
     (`trapped_crosser_confirm_s`, 0.20 s, "Trapped crosser").
     **Lapse tolerance (occupancy window).** The confirm window is not a
     hard-reset timer. `OccupancyConfirm` (`core/aeb/confirm.py`) tracks the
     per-frame qualification over a trailing window and fires when the
     window has elapsed AND the qualified fraction reaches
     `aeb_confirm_occupancy`, dropping the streak only after more than
     `aeb_confirm_max_gap_frames` consecutive unqualified frames. This
     absorbs the per-frame detection flicker (the 36-sample collision time
     grid, TMP jitter walking the predicted course across coverage edges)
     that used to restart the whole window on a single missed frame, without
     letting sparse 1-tick blips accumulate: they never reach the occupancy
     threshold and a long gap resets. The instant paths (a)/(b)/(c) and the
     reset-while-engaged behaviour are unchanged.
     Known trade at 0.20 s: a genuine perpendicular crosser whose
     qualification sustains ~0.16 s (clip ffd29f9e) loses the brake: warn
     still fires and the TTB slam net catches a materializing threat, but
     the phantom and genuine distributions touch at ~0.16 s, so the window
     cannot separate them perfectly. Rationale: corpus analysis showed phantom engagements
     from extrapolation-fragile crossing arcs qualify for 1-2 ticks and
     vanish, while genuine threats sustain qualification 3-30 ticks; and
     the dominant genuine classes (in-lane aligned) skip the wait entirely,
     so the confirm window costs real rear-end/head-on events zero latency.
     Required-decel magnitude is NOT a certainty signal: crossing-arc
     phantoms enter at ~200% of max (collapsed d_remaining) while genuine
     rear-ends enter at 70-100%. Warn is untouched by this gate; the FF assist waits on the same
     windows through `geom_engage` (section 9, pedal authority).
   - **Per-target risk confirm** shares the same `OccupancyConfirm`
     mechanism (`AEBThread._risk_confirm`, keyed by vehicle id). A colliding
     target must sustain qualification for `risk_confirm_s`
     (`risk_confirm_oncoming_s` for head-on) before it contributes to the
     aggregates; an id survives up to `aeb_confirm_max_gap_frames` missed
     frames before being dropped, so a single collision-grid dropout no
     longer restarts its clock or evicts it from the tracking dict.
   - Disarm when `effective_required <  aeb_disarm_frac · effective_max` **AND
     NOT** `brake_ttb_active` **AND NOT** `geom_threat_latched`.
5. Setpoint pipeline:
   - When `brake_ttb_active`: `target_raw = effective_max` (slam: required formula is unreliable).
   - Otherwise: `target_raw = clamp(effective_required, 0, effective_max)` while engaged.
   - **Deadband + rate-limit**: if `|Δ| < aeb_target_deadband_ms2` and the
     held value is younger than `aeb_target_refresh_min_s`, hold. Else move
     toward `target_raw` capped at `aeb_target_rate_ms3 · dt` (m/s² per tick).
   - The published value is `AEB_target_decel_ms2` consumed by sending_thread.
6. Flags:
   - `AEB_warn` rises on `effective_required ≥ aeb_warn_frac · effective_max`
     OR `time_to_brake < warn_ttb`, gated by warn persistence: certain /
     near-certain geometry, imminent TTB, latched threats, and active
     engagement warn instantly, while oblique out-of-lane threats must
     sustain the raw warn condition for the `aeb_warn_confirm_oblique_s`
     occupancy window (tracked by `AEBThread._warn_confirm`, an
     `OccupancyConfirm` observed every frame; the streak follows the raw
     condition, so the user-braking display suppression never resets it, and
     an isolated 1-2 frame dropout does not restart the window). Because warn
     qualifies on a superset of the engage-qualified frames, uses the same
     `aeb_confirm_occupancy` / `aeb_confirm_max_gap_frames`, and
     `aeb_warn_confirm_oblique_s ≤ aeb_engage_confirm_oblique_s − 0.1`, the
     warn streak confirms at least 0.1 s before an oblique engagement even
     through flicker: the driver's gas-override reaction window is preserved.
     Default `aeb_warn_confirm_oblique_s` is 0.50 s since 2026-11-30 (0.30 before; paired with
     `aeb_warn_frac=0.60` and the vetoed window below): short clear-pass
     encounters that only flicker the raw condition may stay silent. That is
     intentional comfort trade; see TUNING.md TODO for residual false_warn.

     **Fully-vetoed out-of-lane persistence.** A second, longer occupancy
     window (`aeb_warn_confirm_vetoed_s`, `AEBThread._warn_vetoed_confirm`)
     applies on the frames where *every* colliding target is both in
     `engage_vetoed_ids` and outside ego's lane band
     (`ego_lane_colliding_ids`). That intersection is the extrapolation-phantom
     class: highway oncoming at tens of metres whose predicted contact the LOS
     or turn veto has already refused to engage on. The window is latency, not
     silence: a course that persists still warns, and the instant paths
     (engaged, TTB slam, latched) bypass it. A target only joins the vetoed set
     once its LOS track is long enough (`los_veto_min_samples`), so the opening
     frames of a short encounter still use the ordinary oblique timing.

     **Evidence-class persistence (oncoming / wide-lateral).** Two more
     all-targets windows sit alongside the vetoed one, because near-certain
     geometry alone was granting an instant warn to the corpus's two dominant
     phantom-beep classes. `aeb_warn_confirm_oncoming_s` applies while every
     colliding target is head-on or near-head-on: opposite-carriageway traffic
     is aligned (`|fwd_dot| >= aeb_certain_fwd_dot`), so it reached
     `nearcertain_geom_ids` and beeped on a single frame of corridor clip.
     `aeb_warn_confirm_wide_lat_s` applies while every colliding target
     projects more than `aeb_warn_wide_lat_m` off the ego arc, roughly a full
     lane over: slow or stopped vehicles ego is passing. Both are latency, not
     silence, and share the vetoed window's instant bypasses, with one
     exception: the TTB slam presumes an in-path target, so
     `aeb_warn_ttb_needs_narrow` makes an all-wide-lateral set clear the
     wide-lateral window even when `brake_ttb_active`. See "Warn classes" below
     for the two classes that override these windows. Separately,
     `aeb_warn_max_range_m` drops the raw warn when the nearest colliding
     target is past it: no corpus clip's genuine warn opens beyond ~80 m, and a
     beep about something further out is not actionable.

     **Class stickiness and the instant floor.** Two escapes closed the gate's
     back door. A target that shrinks under `aeb_warn_wide_lat_m` as it closes
     used to leave the wide class mid-approach and collect an instant warn the
     gate had been refusing a frame earlier, so the class is sticky across
     `aeb_warn_wide_lat_sticky_s` of lapse. The grace is deliberately short: it
     bridges a collision-grid dropout but lets a target that genuinely leaves
     and re-approaches start fresh, which is what keeps the one real trigger in
     `075d163a` while dropping its two phantom ones. Separately,
     `aeb_warn_instant_min_s` makes even certain geometry show a couple of
     frames of raw warn before the instant bypass fires, since a single-frame
     demand spike on a target that then vanishes is a tracking artefact that
     the 0.3 s state hold would otherwise stretch into an audible beep.

     Corpus effect of the whole gate: `false_warn` 43 -> 3, `TN` 286 -> 326,
     every other verdict unmoved. Three genuine clips lose their warn
     (`adf20ad7`, `4ba23e1c`, `505af174`, all one-to-two-frame blips). The
     dominant price is lead, not coverage: warn-before-brake clips 120 -> 59
     and clips with at least 0.3 s of lead 28 -> 14, almost all of it from
     `aeb_warn_instant_min_s`. Setting that knob to 0 restores lead (88
     warn-before-brake, 21 at >= 0.3 s) at the cost of one false_warn
     (`9fa4c844`). See TUNING.md before touching either.
   - `AEB_brake` is true while engagement is latched and the published target
     is above zero. Other subsystems (cruise/HMI) gate off this flag.
   - **User-braking suppression**: when `_read_user_braking()` is true and
     demand has not reached `aeb_warn_near_full_frac · capability_decel`,
     `AEB_warn` is forced false: a driver already braking is not warned about a
     threat they are handling. This silences the cue only. Engagement, the
     published target, and `AEB_brake` are untouched. Three sources count:
     - `main_pedal_thread.brakeval`, the physical brake axis, compared against
       `_USER_BRAKE_LATCH_THRESHOLD` (0.03).
     - `main_pedal_thread.opdbrakeval`, any OPD brake including the coast-down
       floor. Any value above zero silences the cue.
     - `sending_thread.mapper_command_brake`, the CC/ACC/limiter command. Any
       value above zero silences the cue.

     The physical-pedal threshold is a joystick deadzone: a light dab still
     counts, and AEB engagement remains the emergency override if it is not
     enough. OPD and the mapper have no floor: any commanded brake means
     MonoCruise is already slowing the truck.

     All three taps are AEB-free by construction: `brakeval` is raw axis input,
     `opdbrakeval` is snapped before the AEB override, and
     `mapper_command_brake` is read upstream of the point where AEB's FF and
     slam merge into the pedal. **Never source this from `abackward` or
     `brake_output`**: both contain AEB's own brake, so AEB would read its own
     output back and silence its own warning. The old `if self._engaged:
     return False` guard existed only to paper over that contamination.

     The shadow-near sampler uses `_read_addressing_brake` instead (physical /
     mapper above 0.03, no OPD): OPD coast-down is on whenever the foot is off
     the gas, and would keep the sampler from ever firing.
7. Hold semantics: warn/brake state holds for 0.3 s after a downgrade to
   suppress chatter, identical to the old WARN→STANDBY hold. The hold shapes
   `aeb_state` and `AEB_brake`, but must **not** re-assert `AEB_warn` on a tick
   where the user-braking suppression fired. Suppression is computed before the
   hold and `warn_suppressed` carries past it. Without that carry the hold
   reinstated the cue for up to 0.3 s after every warn, and since each
   legitimate re-warn re-arms the hold, a driver braking through a decaying
   threat heard near-continuous beeping. Sound follows a two-tick gate on the
   HMI cue, and the cue is `AEB_warn OR AEB_brake`, not warn alone:
   `start_warning` only after two consecutive cue ticks, so a pulse the
   100 ms CC-panel poll never sampled cannot beep. Any cue end (threat gone,
   user-braking suppression, or brake released) uses soft `stop_warning()`:
   finish the current clip plus `_AEB_WARNING_STOP_EXTRA_REPLAYS`.
   `stop_warning(hard=True)` is teardown only.

   The brake half of the cue is load-bearing, and dropping it is how AEB
   brakes silently. `self._engaged` sits *inside* `if warn_raw:`, so an
   engagement latch can only upgrade an existing raw warn, it can never source
   one. A threat that spikes, engages, then leaves the corridor takes
   `effective_required` below `warn_threshold` on the very next tick while the
   latch keeps braking, so warn is a one-tick spike and the two-tick gate eats
   it. The 0.3 s hold does not rescue it either: the hold re-asserts warn only
   on a state *downgrade*, and the state stays BRAKE throughout. Clip
   `0a2dbd74` is the reference case: 42 brake ticks at 84 km/h, 2 warn ticks
   (the two engagement edges), no beep. 37 of 561 braking clips in the corpus
   never reached two consecutive warn ticks. Binding the cue to `AEB_brake`
   leaves `AEB_warn` itself untouched, so no corpus verdict moves, and it also
   means an engagement outbeats the user-braking suppression by construction,
   which is what "AEB engagement is the emergency override" above already
   promises.

   The visuals (CC panel blink, pedal bar flicker) read `AEB_cue`, never
   `AEB_warn`. It is the sound's own cue, true on every tick `start_warning`
   runs and held `_HMI_CUE_OFF_DELAY_S` (0.2 s) after, so the 100 ms UI poll
   cannot miss a pulse that beeped; the panel's 2 s afterglow then outlasts
   every style's soft-stop tail. When the panel read `AEB_warn` the two split
   whenever AEB braked without a warn: clip `f61ae726` braked 2.8 s with OPD
   coast-down suppressing warn throughout (beep, no flash), and `7d9caa56`
   held the brake 3.8 s at standstill on the geometry latch with zero demand,
   so warn dropped while the beep ran on.

   Once AEB has stopped the truck the whole cue goes quiet, sound and visuals
   together (`_hmi_stopped_step`): the latch sets when the cue holds at
   `|ego_speed| <= _HMI_STOPPED_SPEED_MS` (0.5 m/s, above the ~0.15 m/s
   standstill jitter) and clears when warn and brake both end or ego moves off
   past `aeb_min_engage_speed_kmh`. A standstill warning is not actionable, and
   standstill warns flicker on `ttb = 0` ticks, so warn is muted with brake. The
   "AEB intervention" popup, which has fired by then (0.5 s of brake, under
   5 m/s), covers the hold. Engagement, the brake hold and the published
   `AEB_brake` are untouched: this is HMI only.
8. Head-on targets: modelled as also braking at `full_brake_decel (7.8 m/s²)`
   inside the collision pipeline (unchanged).

### Two-stage entry and release hold (on since 2026-12-03, Lukas, not yet confirmed in game)

Both soften phantom triggers at a measured cost to real ones. Lukas weighed the numbers below
and asked for both; do not loosen either, or turn one off, without him.

**Two-stage entry.** An engagement brakes in full at once when its target is certain in-lane
geometry (`certain_engage`), latched (a re-engagement on a threat already braked for) or
crash-confirmed. Every other engagement (near-certain, oblique, the TMP crossing confirm and
the TTB slam on anything else) starts with `aeb_soft_stage_s` (0.1 s) at
`aeb_soft_stage_frac` (30 %) of `capability_decel`. The soft stage clips what is published,
not what is tracked: the target, the FF floor and the published demand are all capped,
because `AEBDecelController` brakes in full on any of them (`demand >= full_decel` returns
pedal 1.0), while the internal target keeps stepping and slewing as before, so from 0.1 s on
the outputs are exactly the single-stage ones. Clipping the tracked target instead lost
the onset step that keeps braking through a demand flicker (`54617051`). The controller's
onset pre-fill is not used up by a soft command: it fires when the full stage arrives, on
the same 0.35 s clock (`core/sending_thread/README.md`, onset pre-fill). Without that, the
full stage built at partial-pedal speed (`16e65bcc`).

Why 0.1 s: there is no budget for more. At the 0.85 bar the stop sim (stationary obstacle,
slam-fitted plant) still stops every rig at 30-120 km/h with 0.1 s at 30 % at p90 build-up,
residual down from ~0.5 m to 0.1-0.45 m; 0.2 s collides at p90 on the bobtail and at
30-50 km/h on every rig, and 0.3 s collides at median build-up
(`tests/aeb/test_two_stage_entry.py` pins both ends). Onset features cannot route the
triggers either: over 82 false-brake and 526 real onsets a grouped-CV classifier scored
AUC 0.70-0.76, every false-brake cause class (adjacent-lane movers, passing oncoming,
crossers, stopped cars at the edge) has more real onsets of the same shape, and 1-3 tick
triggers are more common in real events (52) than in false ones (19), mostly TruckersMP
near-head-on misses on the TTB path (`f173fc47`, sev 5). The certain/latched/crash split
was the best ratio of the rules tried.

**Release hold.** The 0.3 s state hold in item 7 is set on the change *into* BRAKE, so it
is a minimum brake time counted from onset, not a hold after the demand falls. An
engagement that lasts past 0.3 s lets go the tick it disengages; one that ends sooner was
stretched to 0.3 s while the published target fell at `aeb_target_rate_ms3` (8 m/s^3),
which kept the brake at about 80 % of capacity through the hold (median over the labelled
corpus): a one-tick trigger braked like a 0.3 s stomp. `aeb_release_hold_ratio` makes the
brake hold after a disengage last that many times the engagement's own length, at least
`aeb_release_hold_min_s`, never past the state hold (`release_hold_end`); it ships at 0, so
a trigger lets go the tick it disengages. `None` restores the fixed hold. An engagement of
unknown length (a warm clip start) keeps the full hold, and engagement, the target and warn
are untouched: only `AEB_brake` and the state end sooner. Long events release exactly as
before (`tests/aeb/test_release_hold.py`).

**What they cost.** Measured on the 549 labelled local clips that brake, replaying each
variant through `AEBThread` and driving its published outputs through `AEBDecelController`
and the stop sim's plant (probe in `tools/aeb_corpus_run/two_stage_probe/`, local), against
both off. "Softened" is a false-brake clip AEB takes 0.5 km/h less off; "braked less" is a
positive that sheds 2 km/h less by the end of its window. The replay is open loop (it
rides the recorded trajectory), so it cannot show the closed loop braking harder later;
for a demand past capacity (the TTB slam) there is nothing to recover.

| | false-brake clips softened (of 53) | median speed a false brake takes | positives braked less (of 476) |
|---|---|---|---|
| neither | | 10.4 km/h | |
| release only | 19 (sev sum 29) | 7.1 km/h | 47 (sev sum 121) |
| soft stage only | 33 (63) | 7.8 km/h | 167 (486) |
| both (shipped) | 37 (68) | 5.2 km/h | 192 (547; 13 of them sev 5) |

Positives braked less lose p90 4.6 km/h, at most 17.8 km/h, by the end of their window.
The release alone was also measured at ratio 0.5 and 1.0 and with a 0.067 s floor: every
setting sat on the same line, about 2.5 positives braked less per false brake softened, and
ego speed did not separate them (both spread evenly over 0-100 km/h). Of the release's 78
real episodes cut, 14 re-engage within 1.5 s, where the early release leaves a gap in the
brake. On the contributed store (18,738 clips, aggregate counts only) the release alone
softens 139 of 396 labelled false-brake clips that brake and brakes 249 of 1,991 positives
less; both together soften 275 (median speed a false brake takes 9.9 -> 6.0 km/h, 110 now
peak under 35 % of capacity against 64) and brake 731 positives less (717 lose 0.5 m).

### Warn classes: clear threats and crossers

Lukas, 2026-10-06: a driver who is not paying attention should get at least a second
of warning, and complicated scenes should stay quiet. Two classes do that, both in the
collision loop of `core/aeb/thread.py` and both warn-only (no brake verdict moves).

**Clear threat** (`aeb_warn_clear_class`). The ego arc and the measured CBDR line both
put the body within `aeb_warn_clear_band_m` (1.0 m) of ego's path, the body drives
ego's way (`co_directional`) or is stopped (`measured_stationary`), and that has held
for `aeb_warn_clear_hold_s` (0.5 s). The hold timer runs before the collision horizon
reaches the body, which only picks up a stopped car about 3 s out; counted from there,
the hold ate the lead at speed. A clear threat:

- warns once AEB would have to brake `aeb_warn_lead_s` (1.1 s) later if nothing
  changed: the clearance demand with that much extra build-up lag reaching the engage
  bar. 1.1 s leaves a full second after the two-tick warn confirm at steady speeds. The
  usual user-braking suppression still applies, so a driver already braking hears
  nothing new;
- is never oncoming traffic, even facing ego: the 2 s oncoming window held the warn of
  a parked trailer facing the truck to the brake tick on every test-track stop that day.

Both evidence lines and the hold are load-bearing. Queues facing ego across an unseen
bend project into ego's lane band at 36-66 m, and so do adjacent-lane queues for a
co-directional body. On the local store the stopped-facing exemption alone cost 12
`true_negative -> false_warn` with no band, 6 with the lane band (1.95 m), 5 at 1.0 m
(one-tick flickers the 0.3 s state hold stretches into a beep), and 0 with the 0.5 s
hold. Over the whole labelled corpus both classes together take the 0.85 build from
31 false warns to 25 (crossers -8, clear class +2, no brake verdict moved); a 1.5 m band
nets 30 and the lane band 32. Trailers parked 1-2 m off ego's path only qualify once they are inside the band,
so their lead is shorter: the evidence at that range cannot tell them from a bend.

**Complicated scenes get about 0.4 s.** Lukas, 2026-10-07: the full second is for dead-ahead
threats only; everything else should warn about 0.4 s before the brake with as few false
warns as possible. Two paths do that, both the same look-ahead test with a 0.4 s lead.

*Near threat* (`aeb_warn_near_band_m`). A stopped body (`measured_stationary`) that is
aligned with ego's travel (co-directional or facing ego), not a TruckersMP player, within
`aeb_warn_near_max_range_m` (70 m), with ego on a near-straight path
(`|kappa| <= aeb_warn_near_max_kappa`, 0.005 1/m), and inside `aeb_warn_near_band_m`
(2.5 m) by both evidence lines for `aeb_warn_near_hold_s` (0.2 s) leads by
`aeb_warn_near_lead_s` (0.4 s) and is never oncoming: a trailer parked facing the truck a
metre or two off its path otherwise sat in the 2 s oncoming window until the brake. Each
condition removed a measured false-warn source: TMP bodies were 22 of the 34 targets a broad
draft warned for without a brake (queues and netcode jitter beside the lane), moving and
crosswise bodies change at the last second, ego curvature above 0.005 is the unseen-bend
projection again, and the range cap drops a queue first seen at 78 m. Test track: 6 stops
that warned late or not at all now lead by 0.34-0.74 s. Labelled corpus: one
`true_negative -> false_warn` (`de899e27`), no other verdict moved. That clip is a stopped
car facing ego in the far lane of a gentle S-bend at 94 km/h; its offset closes 1.6 -> 1.1 m
at 64 m exactly like the test-track trailer approaches, the warn comes 0.4 s before AEB would
have braked, and the driver followed the bend 0.25 s after it.

*Everything else* (`aeb_warn_other_lead_s`). Any other colliding target that is not a moving
crosser raises the raw warn on the same test, but through the usual confirm and class
windows (oblique, vetoed, oncoming, wide-lateral), so it can only bring a warn forward where
those windows already allow one. Corpus cost zero, gain small: the corpus brakes in these
scenes are mostly sudden. Over the 651 braked labelled positives the colliding set formed a
median 0.34 s before the brake, and in half of them the target was still dropped by a filter
0.4 s before it (parallel out-of-lane 133, opposite-lane and evasion 72, TMP rel-speed 31),
released a median 0.12 s before the brake. A look-ahead cannot lead what the pipeline does not
yet see. Measured and not shipped: a 0.6 s lead on both paths (+12 events warned 0.4 s ahead,
+10 false warns) and a warn look-ahead on the avoidability gate, warning before a guessed drop
is released (+2 events, +1 false warn). Both trade about one false warn per early warn.

**Moving crossers** (`aeb_warn_crossers_with_brake`). When every colliding target is a
moving body crossing at `|fwd_dot| < aeb_warn_crosser_dot` (0.5), the cue starts with
the brake. Perpendicular traffic turns or stops at the last second, these were 9 of the
corpus false warns, and their warn lead before a real brake was already about zero.

### Clearance-based demand

`core/aeb/clearance.py`. Replaces `_required_decel_two_frame` and
`_codir_required_cap` for **every** target class; both functions survive only as
the `clearance_required_enabled = False` A/B path and as the fallback when a
target produces no corridor occupancy at all.

**The problem it fixes.** The relative frame drove `|v_ego − v_target|` to zero
over the closing distance. For a 90° crosser that vector is
`sqrt(v_ego² + v_t²)`, most of it lateral, and brakes cannot remove a lateral
component: ego at 80 km/h against a crosser at 90 reads ~120 km/h of "closing
speed" it must somehow shed. The `d_rel <= 0` fallback was worse in kind, not
just degree: it explicitly required ego to come to a full stop at the contact
point. Meanwhile the one model that credited target motion,
`_codir_required_cap`, returned `_INF` for anything with `fwd_dot < 0.7`. So a
crosser ego could simply arrive behind was priced as a wall, and AEB engaged
far earlier than the situation deserved.

**The model.** Braking cannot make ego arrive *earlier*, so the only escape
braking buys is *arrive behind*. Work in ego arc-length `s`: the arc's shape
comes from curvature, not speed, so it is fixed independently of the
deceleration being solved for. Sample the target capsule over the window, keep
the times it sits inside ego's corridor, and take `s_near(t)` as the smallest
arc-length any of its body points reaches. Ego's front must stay behind that
for every such `t`. Each sample yields a closed-form minimum decel (the two
branches in step 3 above, which meet continuously at `D = v0 · (t + lag) / 2`),
and the target's demand is their maximum.

**Why this is one model and not a crossing special case.** The same expression
reproduces what the old code computed by hand:

| Geometry | `s_near(t)` | Result |
|---|---|---|
| Steady lead in lane | `gap + v_lead · t`, linear | peaks at `t* = 2·gap/dv` and evaluates to exactly `dv² / (2 · d_rel)` |
| Braking lead | follows the lead's decel profile | lands on the `r_stop` branch, and reads **higher** where the binding moment falls between the lead's start and its stop |
| Head-on | shrinks; the arc already carries `full_brake_decel` | the honest requirement, and unavoidable geometries return `INF` as before |
| Crosser | ends when it vacates | demand is what it takes to be behind the conflict *while it is occupied*, which is the question that was never asked |
| Stopped / turning-in target | never ends inside the window | last sample binds: stop-short, unchanged |

**Perpendicular body buffer.** A crosser's heading and speed are not reliable,
so the physical capsule is not the whole threat. `_apply_cross_zone` expands
the target by `|sin(heading diff)|`: extra length of
`cross_zone_base + cross_zone_speed * v` along travel (1 m plus 0.3 s at
90 deg) and a radial halo of `cross_zone_radial` (0.7 m). Parallel and
head-on headings get zero. Collision and the occupancy profile both read the
inflated body, so a required stop also stops short of the halo. Lane
classification stays on the physical capsule. A turning body that only the
halo touches is a completing-turn graze (`TurningCrossTrafficFilter`); a
straight crosser the halo is the first to see stays a threat. Below 3 m/s
ego speed, an unlatched, non-crashed AI rig whose tractor's measured miss is
at least a lane wide and opening also drops if every predicted hit is on a
turning trailer's padding and the physical capsules miss (`4c33fdf5`). A
tractor hit or predicted physical contact keeps the existing evaluation. Do
not call `ArcPath.build()` when applying the halo: `build()` re-derives `fwd` from yaw
and drops reverse travel. Do not restore the old ghost-arc comb.

Standard replay on 5,091 labelled clips (2026-12-19), with the slope-entry
guard above, moved the score from -8660 to -8681. Five false brakes went
silent. Both runs scored 196 misses and 41 late positives.

`test_clearance.py` pins the first three as equivalences. The braking-lead case
is the one deliberate correction: `max(r_move, r_stop)` sampled two points of a
continuous curve and could under-read a hard-braking lead by about 30%.

**Horizon.** Collision detection keeps `dynamic_horizon` exactly, so
`colliding_ids`, `unbraked_ttc` and every filter verdict are untouched. The
solver samples its own copies of the target arcs (`dataclasses.replace` with a
longer `horizon`; only the `position_at_dist` clamp moves, the curve is the
same) over `clearance_samples` dense to `dynamic_horizon` plus
`clearance_far_samples` sparse to `clearance_horizon_s`. A target still in the
corridor at the window edge has its `s_near` linearly extrapolated to the
closed-form peak `t* = lag + 2·(C − dv·lag)/dv`, which is what recovers
`dv²/(2·(gap − dv·lag))` for a distant slow-closing lead instead of truncating
its demand to zero. That extrapolation is the same constant-velocity assumption
the relative frame always made, and it is bounded to 60 s past the window.

**Cost.** ~120 µs per colliding target worst case against a 33.3 ms tick, and it
only runs for targets that already produced a hit. Two implementation choices
carry that and are pinned by `test_the_solver_stays_cheap_enough_for_the_30_hz_loop`:
the lateral test runs *before* the arc-length one so `project_to_ego_arc` and
its `atan2` are only paid for points already inside the corridor (213 µs → 62 µs
for an identical result), and each arc is coarse-rejected on its body centre
before its five body points are touched.

**Bodies abreast (CD-S1b, 2026-11-25).** A body alongside or behind ego's front that
the unbraked arcs still touch reads INF (no decel puts ego's front behind it). That is
the fail-closed overlap below, kept by decision, not a slip in `occupancy_profile`'s
`p_s <= 0` order: moving the test past the half width only drops points within a half
width of the rear axle. Lukas wants ego merging or turning into an occupied lane braked
(`3b90c5e8`, `8a2fcf11`; `2ffc40fe` less so at its higher speed), which is the same
geometry. Measured and not kept: treating a body wholly behind ego's front surface that
is slower than ego as braking worsens. It cleared 12 false brakes and 2 false warns
(`1108af1c`, `ca7c5dad`, `fe291ab0`, `94400375`) and lost 6 labelled positives at 12 to
48 each (`5ececafb`, `0d4f0d59`, ego turning hard past a car beside it; `5a61af51`,
`10d4ea02`, `bfbb018d`, `f9132bca`), the late brakes of `3b90c5e8` and `8a2fcf11`, and
later brakes on crash positives; a 2 m/s margin, no turn and no latched body still lost
`10d4ea02`.

**Fail-closed properties.** Every degenerate input resolves toward braking, not
away from it: a target that never clears gives stop-short; an already-overlapping
geometry gives `INF` (clamped to `_REQUIRED_CEIL_MS2` so logs and clip records
stay finite); no occupancy at all falls back to the old relative frame; and an
over-long predicted occupancy, which is what a bad target-speed estimate
produces, brakes *earlier*, not later. The TTB slam, `geom_threat_latched` and the
decel floor are all untouched.

**Corpus, 2026-08-24** (`clearance_required_enabled` off vs on). Two stores:
`score_once.py` only reads the local one, so the contributed store has to be
scored explicitly (`ClipStore(contributed_clip_root())`) or its clips are
silently absent from any A/B.

| | local off | local on | contrib off | contrib on |
|---|---|---|---|---|
| Total cost (lower is better) | −41.93 | **−385.42** | 33.07 | **0.84** |
| True positives | 226 | 240 | 14 | 15 |
| False negatives | 46 | 30 | 2 | 1 |
| Late | 7 | 9 | 1 | 1 |
| False positives | 18 | 22 | 5 | 5 |
| False warns | 9 | 14 | 1 | 1 |

Scoring is deterministic: two identical runs agree on every clip. Numbers from
different sessions are not comparable, though, because the label set moves.

The gain is not the crossing work. It is the braking-lead correction and the
`max` aggregation, both of which raise the demand on genuine in-lane threats
that used to sit under the bar: 19 clips move the right way, and 10 of them
never see more than one colliding target at once, so the aggregation cannot
explain those. The crossing work shows up as *later* entry on events that
already engaged, which the corpus cannot price because its labels are windows,
not timings; `tests/aeb/test_crossing_clearance.py` measures that instead
(0.17 s to 0.50 s later on four crossing geometries, none dropped).

**The one new false positive is not a crosser.** `fa53208a` (sev 1) is ego
overtaking a slower vehicle about a lane and a half over: `fwd_dot` 1.00, 10 m
ahead, 4.6 to 5.6 m lateral, 18 km/h of closing. Its lateral gap is shrinking at
about 2.4 m/s, and the binding sample sits 1.4 s out where that extrapolates to
roughly a metre, so the model reads a cut-in and refuses to be alongside when it
lands. The demand is arithmetically right (`s_near` about 32.9 m against 36 m of
freewheel, with 1.0 s of braking left after the lag); whether the geometry is
real depends on whether that lateral convergence is the target merging or ego's
own arc bending under hard acceleration. Note the guard that would normally own
this class does not reach it: `codir_adjacent_veto_axial_ms` needs axial closing
under 2.0 m/s and this is 5.0.

The price is 4 false positives and 5 false warns, plus lost lead on two clips.

**The lost-lead class, and why the engage bar is not the lever.** `3a47b621`
(sev 5, TMP) keeps its true positive but its quality falls 0.81 to 0.19: an
oblique oncoming convergence, 45 m ahead and 28 m left at `fwd_dot` −0.47,
where the relative frame demanded 18.1 m/s² and the clearance model demands
6.7. Sweeping `aeb_engage_frac` from 0.90 down to **0.70 does not move it at
all** (brake at 8.64 s, quality 0.19, at every value), because the engagement
aggregate excludes engage-vetoed ids and the demand is not what is waiting. The
gate is `aeb_engage_confirm_oblique_s`: at 0.40 the brake lands at 8.64, at 0.30
8.55, at 0.20 8.47, at 0.0 8.28. Priced over the corpus, buying that lead back
costs false positives steeply and nothing else:

| `aeb_engage_confirm_oblique_s` | local cost | TP | FN | **FP** | `3a47b621` |
|---|---|---|---|---|---|
| **0.40 (shipped)** | −385.42 | 240 | 30 | **22** | −1.90 |
| 0.30 | −378.46 | 240 | 30 | **26** | −3.04 |
| 0.25 | −377.81 | 240 | 30 | **28** | −3.60 |
| 0.20 | −390.60 | 241 | 29 | **33** | −4.04 |

Eleven extra unwanted brake interventions to buy one true positive and half of
one clip's lead. Total cost barely moves because the cost model prices FN at
10x FP, which is exactly where that model stops matching what a driver feels.
**Leave it at 0.40.** (Superseded 2026-11-30, below.)

**0.60 s, a driver's reaction (2026-11-30).** Lukas asked for AEB to react like a driver with a
slightly faster reaction, and the oblique window went to 0.60 s (warn 0.50 s, keeping the
0.1 s lead). Without the map: 64 false-brake clips and 4 strays go, nothing new brakes. He
reviewed every positive it costs (`tools/aeb_corpus_run/corpus_agent_improvement/
ground_truth_lukas_2026-11-30.json`): three he wants braked lose their engage (`2b17a5e4`,
`bdcfb9ad` late, `99fac78b`), six he would rather see braked lose it, the rest he rated
better not braked or should not brake. 0.50 s cleared 35 clips for two of the three. A 0.3 s
window for co-directional targets outside ego's lane and track cleared 66 clips for 101
positives: keep co-directional targets on the short window.

`2202afb9` was the other one (sev 3, TP to FN) and is now labelled `ignore`, so
it no longer scores. The diagnosis is still worth keeping: a hard-braking lead
90 m ahead around a bend, relative frame 16.3 m/s², clearance model 5.8. By hand
(lead stopping from 14.2 m/s at about 10 m/s², ego at 23 m/s) it is roughly 4
plus the reserve, so **5.8 is the correct number and 16.3 was inflated
threefold** by the lateral part of `v_closing` on the bend. Do not "fix" either
clip by re-inflating the demand.

**Side effect worth knowing.** With every veto disabled the demand layer does
not engage on the measured clear-pass oncoming case, but not because the
geometry declines it: the clearance demand spikes to about 17 m/s^2 as the
bodies come level, and at the 0.90 bar that spike is too brief to confirm
(`test_the_clearance_model_alone_declines_the_measured_clear_pass`). During the
2026-10-06 trial of a 0.50 bar it did confirm, and the LOS veto held the case
alone. The vetoes still scope to engagement entry.

### LOS-rate engagement veto (CBDR)

New engagements evaluate a second, engagement-only aggregate chain that
excludes targets vetoed by measured line-of-sight drift. A genuine collision
course holds near-constant world-frame bearing while range shrinks (constant
bearing, decreasing range); corner cross-traffic whose extrapolated arc
phantom-intersects ego's corridor drifts its bearing consistently instead.
Per target, `_los_predicted_miss()` fits bearing/range slopes over the last
`los_veto_window_s` of raw positions (`AEBThread._los_tracks`, fed every
frame for every tracked vehicle, pruned with the blender) and estimates
`d_miss = |omega_los| * R^2 / |v_rel|`. It is computed at most once per
vehicle per frame (`los_miss` memo in `loop`) and reused by every consumer
below.

Veto fires only when the track has `los_veto_min_samples`, the target is
beyond a range floor, and `d_miss` exceeds a miss bar. `_los_veto_bar()`
picks the pair:

| Geometry | Range floor | Miss bar | Why |
|----------|-------------|----------|-----|
| Co-directional or crossing | `los_veto_min_range_m` (25 m) | `los_veto_miss_dist_m` (6.0 m) | Relative motion is not constant, so the estimate needs a wide margin. Corpus separation: genuine engagement edges 0.05-4.4 m, corner phantoms 6.8-12.3 m. |
| Head-on (`fwd_dot < head_on_dot`) | `los_veto_headon_min_range_m` (20 m) | `los_veto_headon_miss_dist_m` (2.8 m) | An antiparallel encounter lasts 1-3 s and is decided by lateral separation alone, so the bar is physical body clearance (`ego_hw + target_hw` is about 2.4 m) plus measurement margin. |
| Head-on but manoeuvring | falls back to the general pair | | `|v_curvature| >= los_veto_headon_max_kappa` (0.05, about R 20 m) at `abs_speed >= los_veto_headon_min_speed_ms`: a target turning that hard is not holding a straight line, so straight-line CBDR does not describe it. The speed floor is required because `kappa = yaw_rate / v` diverges near zero speed. |

The head-on branch exists because the dominant labelled false-positive class
was oncoming traffic that the arc model placed in `Lane.EGO`. On a bend of
1000-1500 m radius the lateral shift over 40-90 m of straight-line
extrapolation is 1-4 m, which is exactly a lane width, and the steer-derived
ego curvature cannot see a bend that gentle. The 2.8 m bar was derived on the
360-clip corpus, where the split at the engaging tick was 8 genuine head-on
engagements measuring 0.19-2.72 m of miss against 13 phantoms measuring
1.74-6.24 m; it held unchanged when the corpus grew to 514.

Scope is strictly engagement *entry*: warn, disarm and the geometry latch
all keep the full aggregates, so a wrong veto costs latency on
one target, never silence. Vetoed ids are published in
`snapshot.los_vetoed_ids`.

### Extrapolation vetoes

`_extrapolation_veto()` bars engagement entry on two further classes where the
predicted contact rests on extrapolation the system cannot support. Both feed
the same engagement-only aggregate as the LOS veto, so warn is untouched and
the FF assist waits on them before engagement (section 9, pedal authority). `ctx.lane == Lane.EGO` and `_any_body_in_ego_lane` are hard
exemptions: the trailer-in-lane rescue must survive both (clip 434f0401).
`extrap_veto_enabled` disables the whole helper.

- **Ego-turn extrapolation** (non-co-directional targets). A hit reachable only
  by holding the current steer for `turn_veto_min_ttc_s` (1.2 s) while
  `|ego_curvature| >= turn_veto_min_kappa` (0.010, about R 100 m) is vetoed.
  Real turns are transient (entry, apex, exit); a constant-curvature ego arc
  swept 20-30 degrees into a junction manufactures crossings with traffic on
  the road ego is turning onto. Near-term hits and straight-line driving are
  untouched, so the scope is junctions and roundabouts only. Corpus: the
  labelled phantoms sat at 17-31 degrees of required sweep with the target
  23-49 m off the ego arc, while every genuine engagement while turning had
  its hit within 0.5 s or its target inside the lane.
- **Matched-speed neighbour** (co-directional, out of lane). Vetoed when the
  axial closing speed `ego_speed - v_target_along_ego` is in
  `[0, codir_adjacent_veto_axial_ms)` (2.0 m/s) **and** the measured
  `d_miss >= codir_adjacent_veto_miss_m` (1.5 m; 2.0 until 2026-10-25, the drop
  cleared one FP with nothing worse). Braking removes at most the
  axial component, so at under 7 km/h of axial closure any predicted contact is
  lateral and brakes do not steer. Raising this to 4.0 silenced `bbed6ec4` but
  turned `5366cb63` TP into FN and `cf0b2767` TP into LATE; reverted. The lower bound of the band matters: a
  *faster* target is an overtaker, which `braking_worsens` already owns and
  which the corpus labels as a genuine threat when it cuts in. The miss term
  matters too: a neighbour whose measured track is converging on ego is a real
  side contact, and with no measurement yet the veto stays off.

### Closing-speed floor

`aeb_min_closing_ms` (1.0 m/s) bars engagement entry on any target whose
world-frame relative speed `|v_ego - v_target|` is under the bar, feeding
`closing_floor_ids` and the same engagement-only aggregate as the vetoes above.
It is a comfort gate, not a threat judgement: under 1 m/s the contact AEB would
prevent is a 3.6 km/h nudge, and an automatic stop is a worse outcome than the
bump it avoids. It applies to every class, not just the co-directional
neighbour `codir_adjacent_veto_axial_ms` already owns, because the same
argument holds for a crawling crosser and for a stopped obstacle ego is
creeping at.

Two consequences to keep in mind when reading a trace:

- **A decelerating lead is delayed, not suppressed.** Relative speed is
  measured at the current frame while `required_decel` already integrates the
  lead's deceleration, so a lead braking from matched speed sits under the bar
  for however long it takes to open 1 m/s of difference: about 0.2 s at 5 m/s²,
  and the gap it costs is that window times the closing rate, which is under
  0.1 m by construction. The threat is not re-derived from scratch: the frame
  the bar clears is the frame the existing demand engages on.
- **Warn is untouched, holds are untouched; the FF assist waits.** Like the other
  engagement-entry gates, the floor is subtracted from `best_ttb_engage` and
  friends only. A target under the bar still warns, feeds
  `AEB_ff_decel_ms2` once engaged, still counts for disarm and for the geometry latch,
  and an event already engaged runs to completion on the full
  aggregates. The one coupling is the documented `aeb_warn_confirm_vetoed_s`
  window, which a matched-speed target **out of ego's lane** now takes.

### Lane confidence range

`Lane.EGO` is treated as certainty only where pose can actually fix a lane.
For a non-co-directional target an unseen road bend displaces it by roughly
`kappa_road * s^2 / 2`, which reaches a lane half-width (1.95 m) at about 30 m
for the gentlest bend worth worrying about, so beyond
`lane_confidence_range_m` neither `certain_geom_ids` nor `nearcertain_geom_ids`
is populated and the target takes the oblique confirm window instead of an
instant engage. Engagement is not blocked, only its instant path: a stopped
obstacle 55 m ahead still brakes well outside the range, it just confirms
first (`test_far_obstacle_still_engages_through_the_confirm_window`).

**Co-directional targets are exempt** from both this range and the oblique
window, via `lane_trusted` and the `ctx.co_directional` term in
`nearcertain_geom_ids`. A pair travelling the same way shares whatever bend it
is on, so the bend's lateral error is common-mode and cancels; the pair is
simply not the extrapolation-fragile class the window exists for. Dropping
that exemption cost two true positives on the corpus (`cad4dae6`: a vehicle
merging in from the right and stopping dead ahead, 55 m to 15 m at constant
bearing, which read as "oblique" only because `fwd_dot` was 0.91 rather than
0.95).

A `lane_confidence_miss_m` clause used to re-earn the lane at any range when
the measured miss was near zero. It was **removed**: on the expanded corpus it
was wrong on every clip it touched (`44681ca9`, `4c18f4cd`, `d53658ef`,
`f0450e0f`, all labelled false positives). The reason is that `d_miss` scales
as `omega * R^2 / v_rel`, so at 40-120 m it is a short-baseline measurement
extrapolated over a long lever arm and cannot resolve the very bend that puts
the target in the wrong lane bucket. The measurement outranks pose only where
its own error is smaller than the pose error it is correcting, which for this
estimator means removing certainty (a *large* miss is robust to that noise),
not restoring it.

These mechanisms are a stopgap for not having a road model. When
`core/acc/road_model.py` is stable enough to consume here, the honest fix is to
project lane membership onto the estimated road instead of onto a
constant-curvature extrapolation, and these range and miss bars should be
re-derived against it rather than carried over.

### Geometry-graded engage fraction

Shipped: both fractions at 0.85, flat (`core/aeb/TUNING.md`). The demand is
tracked to the stop buffer, so the bar is also how hard AEB brakes: Lukas asked
for 90% of the truck, then set 85% for margin. A 0.50 bar was released in 1.1.2-preview.1 after a
corpus reprice and reverted on 2026-10-06: it started early and then held about
half the truck (6 m/s^2 on a trailer rig that stops at 14), which drivers felt
as slow braking. The rest of this section is the history before that.

`aeb_engage_frac` (0.85) is a hedge: only take the brake off the driver once
the situation needs most of the truck's capacity, because the geometry that
produced `required_decel` might be wrong. Where the geometry is certain that
hedge buys nothing, so the threshold is graded by the same
`certain_geom_ids` the confirm window already uses (aligned, in-lane,
lane-trusted, not engage-vetoed): `aeb_engage_frac_certain` (0.70) applies
when such a target is colliding, `aeb_engage_frac` otherwise.

This is the fix for the largest missed-positive class on the corpus: 21 of 79
misses were in-lane co-directional rear-ends the pipeline tracked as colliding
and warned on, whose demand peaked at 0.18-0.83 of capacity and so never
crossed a flat 0.85. On a 10 m/s² truck the graded bar engages at about
6.3 m/s² of required decel instead of 7.65, both of which are well past
comfortable braking (2-3 m/s²).

**This knob has no flat band.** Unlike the veto thresholds it is a pure
sensitivity trade, and every value buys true positives at a steady price in
false ones, so it should be re-priced against the corpus whenever the label
set changes rather than treated as settled:

| `aeb_engage_frac_certain` | TP | late | FN | FP | FP cost |
|---|---|---|---|---|---|
| 0.85 (ungraded) | 161 | 5 | 74 | 6 | 0.83 |
| 0.80 | 167 | 4 | 69 | 6 | 0.86 |
| 0.75 | 169 | 4 | 67 | 7 | 1.42 |
| **0.70** | **174** | **6** | **60** | **8** | **3.26** |
| 0.65 | 177 | 5 | 58 | 10 | 8.38 |
| 0.60 | 182 | 9 | 49 | 10 | 10.71 |

0.80 is free. 0.70 is the knee. Below it the price climbs sharply: 0.65 costs
two more false positives and 2.5x the comfort cost for three true positives.
0.60 is available if the miss rate matters more than comfort: it costs the
same clip count as 0.65 but brakes harder on them. Every clip the lower bar
newly brakes on is the same shape as the ones it rescues (a co-directional
slow or stopped lead in ego's lane at 30-60 m), so there is no geometric
scoping that separates them: this really is the sensitivity dial.

Soft crawl / matched-speed in-lane rear-ends whose `v²/2d` stays under the
graded bar still only engage via the ~0.50 s TTB slam (or wait until demand
climbs). A former `certain_engage_ttb` bridge that engaged whenever TTB was
under 1.30 s for certain geometry was removed: at crawl speed that was metres
of bumper gap and felt like AEB ignoring the collision boxes.

### Oncoming clearance: pose plus measurement

`OppositeLaneFilter`'s body-separation fast path suppresses a head-on target
outright when its arc-projected offset already exceeds `ego_hw + v_hw_coll`.
That is the same extrapolation-fragile quantity the engagement vetoes exist to
distrust, and it accounted for 18 of the 79 missed positives: on every one of
them the fast path fired, and on several the measured CBDR miss flatly
contradicted the pose (clip 9cc70333: pose 9.1 m of clearance, measurement
0.44 m).

The fast path now also requires `ctx.d_miss >= clear_bar *
oncoming_body_sep_miss_scale`, failing open when there is no track yet. The
scale is **0.25**, not 1.0: at parity the guard costs 5 false positives for
2 true positives, because the pose-clear and measurement-clear populations
overlap heavily. At 0.25 it only overrides the shortcut when the measurement
says the two will pass within about 0.6 m of centreline separation, which is a
dead-on course, and it costs nothing. The remaining head-on misses need
evidence this system does not have; they are the road model's to fix.

### Latched-threat hold

`AEBThread._latched_threat_ids: set[int]` keeps an engaged target attached
to the pipeline across frames. It never holds the brake: after a threat, AEB
keeps braking only on demand (`effective_required` above the disarm bar), the
TTB slam, or `geom_threat_latched` (still colliding, unbraked TTC inside
`disarm_hold_ttc_s`). When the danger passes, AEB lets go. Membership does three
things:

1. **Skip-set exemption**: the elevation gate (§6) never drops a latched id. A
   target the netcode moves off the road surface mid-stop stays the target.
   No-collision zone ghosts and overlap ghosts are the exception: they end the
   latch (§4).
2. **Spatial drop-filter bypass**: `OutOfLaneParallelFilter` and
   `EgoEvasionFilter` skip a latched id; `CornerEntryStationaryFilter` skips
   a latched **Mode B** (`Lane.EGO`) id. The 0.08 g evasion pair and Mode B
   `implied_kappa` are pose-jitter sensitive at short range and would otherwise
   fire on the vehicle AEB is already braking for. Six more stages keep a
   latched id whose **body is still in ego's lane ahead** (below).

**Body still in ego's lane ahead.** `OppositeLaneFilter`,
`CoDirectionalDivergeFilter`, `TurningCrossTrafficFilter`,
`TmpCrossTrafficFilter` and both corner-entry stages (Mode A) pass a latched id
when `_latched_body_in_lane` holds: a body centreline sample within
`lane_half_width` of ego's arc **and** ahead of ego's front (`s > 0`, the arc
starts at the front bumper), with ego at or above `aeb_min_engage_speed_kmh`.
These stages predict that a target will leave ego's path (it diverges, turns
off, sweeps past, or sits on a bend); before engagement that prediction is what
keeps AEB quiet, but once AEB is braking for a body that is still physically in
front of ego, the clearance demand already prices in the target's motion and
lets go when it really clears. Re-running the prediction mid-brake let go of the
vehicle instead (card 131, after the corner-entry case in `da5dee09`).

- **Ahead, not alongside.** Without `s > 0`, a TMP car passing on ego's hip at
  walking pace (`1a9f5ffa`, false positive) held the brake 2.3 s instead of
  0.6 s, through standstill and roll-back.
- **Engage floor.** Below `aeb_min_engage_speed_kmh` the driver has authority
  and no new event can start, so the filters keep their say there.
- **Body test, not every latched id.** Bypassing for any latched id gained less
  (corpus cost -1321 against -1331).
- **Entry unchanged.** Not-yet-latched targets still face every filter: the
  same body test at entry braked for parked trailers at the roadside (see the
  corner-entry section).
- **Measured** over 1321 scored clips: no verdict change, cost -1312.0 to
  -1330.9, 17 clips better (mostly TP quality, `77902df4` 0.20 to 0.98), two
  existing false positives brake longer (`3fe405cd` +0.27 s, `88726134`
  +0.07 s). Releases above 20 km/h with at least 3 m/s^2 of demand the tick
  before, where ego's body then came within 0.5 m of the target in the
  recording, fell 24 to 12 (`TmpCrossTrafficFilter`), 26 to 20
  (`OppositeLaneFilter`), 20 to 17 (`CoDirectionalDivergeFilter`) and 6 to 4
  (`TurningCrossTrafficFilter`). The rest are targets not yet in ego's lane
  when AEB lets go (cut-ins, oncoming drifting in, side crossers): an entry
  question, not a mid-brake one.
3. **Instant re-engage**: a latched id that becomes colliding again engages
   through the `certain` path, with no confirm window. The demand still has to
   clear the engage bar.

**Lifetime.** A hit (the id is in `colliding_ids`) refreshes the latch and
stamps `_latched_hit_mono`. Between hits, an id stays latched while it can
still steer into ego's lane: forward of ego along the arc (`s > 0`) and within
`cal.latched_steer_in_half_width_m` of it, which covers ego's lane and the
lanes either side. Out of that band longer than `cal.latched_scope_release_s`,
it is released; the grace absorbs lane-classification flicker. Inside it, it is
released `cal.latched_max_s` after its last hit, so no latch outlives its
threat by more than that. Stamps travel with the clip warm state
(`AEBWarmState.latched_scope_ok_mono`, `latched_hit_mono`); older clips start
both at the window start.

**Why there is no distance hold any more.** Until 2026-09-23 a latched id inside
`latched_min_headway_s` (1.5 s) of headway held engagement and floored the target
at 70 % of max. It dates from 2026-05-24, when the required decel was the relative
`v_closing^2 / 2d`: that collapses to 0 the moment ego matches a lead's speed, even
with the lead still braking two metres ahead. The clearance demand (section 5)
prices the lead's own braking in, and the geometry latch keeps a real collision
course engaged, so the hold only ever added braking after the danger had passed.
Clip `33d87007` is the case: a car cut in at 120 km/h, the threat ended at 5.31 s,
and the hold braked at 4 m/s^2 until 9.21 s while the car pulled away, until the
driver floored the gas. The 2026-09-11 opening-gap lookahead could not catch it: it
credited `closing x 1.0 s`, and a cut-in that has just been matched is not closing.
Two earlier fixes (scope release, the lookahead) narrowed the hold; neither changed
what it measured, a following distance, which is ACC's job and not an emergency.

Measured on removal: the corpus verdicts barely move (one FP becomes TN), 39
clips improve and 77 lose TP quality. The large losses are windows tagged
against the old pipeline: several end exactly where the hold used to release
(`77902df4`, `cbd525cd`), and others were copied from preview.20 recordings
whose live brake was the hold itself at `required 0.00` (`84faf786`,
`5f5bb8f3`). A closed-loop run on the real thread with a distracted driver
(lead braking hard, then on at 1.5 m/s^2 to a stop) shows the known cost: the
brake now tracks the demand smoothly instead of holding 4 m/s^2, and lets go at
walking pace once the lead is momentarily faster, so a driver who never brakes
rolls into the stopped lead below `aeb_min_engage_speed_kmh`. Accepted by design
(2026-09-23): AEB decides whether a danger exists, and with none predicted it
coasts. Do not add a stop-completion hold to cover this case.

**Standstill release.** An engagement ends after `aeb_standstill_release_s` (0.5 s)
with |ego speed| under `aeb_standstill_release_kmh` (0.5 km/h), and the whole latched
set is released with it. Braking cannot change the fate of a stopped ego, and a hold
that survives there is geometry alone. The log of 2026-10-20 shows the failure:
`engaged=True` for 26 s at 0 km/h among TruckersMP trucks that overlapped ego (rig
extents inside ego's width), `why=geom_latch`, `ttc=0.000`. Each truck had joined the
latched set while AEB was engaged, which then exempted it from the overlap-ghost hold
(§4), and each hit refreshed its own latch, so neither `latched_max_s` nor the ghost
rule could end it. Overlap ghosts now end the latch themselves; the release still
covers a latched body touching ego short of the ghost bars (inside
`overlap_ghost_contact_m`), which refreshes its latch the same way. New engagements still need `aeb_min_engage_speed_kmh`, so
nothing re-engages at rest. Do not widen the speed to the engage floor: that would
cut the end of real stops, which the stop-distance envelope guards. A promotion-time
overlap check alone would not have helped: those trucks were adjacent when they
joined the latch and overlapped later. Enforced by `tests/aeb/test_standstill_release.py`.

| Knob | Default | Role |
|------|---------|------|
| `latched_scope_release_s` | 0.5 s | Grace before a latched id outside the steer-in band is dropped |
| `latched_steer_in_half_width_m` | 5.5 m | Half-width of the band a latched id may stay in between hits: ego's lane and the next one out |
| `latched_max_s` | 2.0 s | Longest a latched id outlives its last hit |

### Follow-threat flag

Behavioral latch for a genuine slowing lead (co-directional, sustained closing
and own deceleration over `follow_threat_window_s`, then `follow_threat_hold_s`).
While the hold is active, the target must be in `Lane.EGO` **or** arc-projected
`d_abs` must be shrinking at a cut-in rate (between
`follow_threat_min_lat_converge_ms` and `follow_threat_max_lat_converge_ms`).
A braking cut-in often decels before its centre enters ego lane. A parked body
ego sweeps past on a bend collapses `d_abs` at 15-25 m/s and must not inherit
the flag (`8e213c9e`).

   Flagged ids are exempt from `CoDirectionalDivergeFilter`, are exempt from
`EgoEvasionFilter` **only while ego is at or below
`follow_threat_evasion_exempt_kmh`** (the latched-id and in-lane closer bypasses
are separate and speed-agnostic), and get follow-track decel on collision arcs so
a braking lead does not clip through on constant-speed projection. Implemented in
`AEBThread._update_follow_threats`.

The speed gate on the evasion exemption is deliberate. The flag is a
lead-following signal of the same shape ACC uses, and following something is
not evidence that it is dangerous, so at road speed it must not be able to wave
a target past a geometric filter. Below 50 km/h the exemption began as the
fallback for the TMP speed floor, which discarded real low-speed dangers there.
The floor is gone (§4), and dropping the exemption with it was measured
(2026-10-12): `865b4db7` (sev 3) becomes a miss, while three false brakes get much
shorter (`6764072a` 3.5 s -> 0.3 s, `c5f01c56` 2.1 s -> 0.5 s). Kept for the
miss; re-measure before removing it. The gate reads live ego speed: the warn-onset
latch it used to share with the floor went with it.

| Knob | Default | Role |
|------|---------|------|
| `follow_threat_window_s` | 0.6 s | Trailing kinematic window |
| `follow_threat_hold_s` | 2.0 s | Hold after kinematic qualification |
| `follow_threat_min_decel_ms2` | 0.8 m/s² | Min own-decel slope to qualify |
| `follow_threat_max_lat_converge_ms` | 10.0 m/s | Cap on the out-of-lane lat-converge seat; sweep-past is faster |
| `follow_threat_evasion_exempt_kmh` | 50 km/h | Ego speed at or below which a flagged lead skips `EgoEvasionFilter` |

**No arc decel cap.** The flagged lead's arc takes the measured slope of its speed field
uncapped, unlike kinematic accel (6 m/s² in `_accel_to_arc_params`). A 6 m/s² cap was in
place from 2026-10-24 because a TruckersMP speed dip (22 to 11 m/s in a few ticks,
`08eb7c46`) read as 18.7 m/s², but real TruckersMP stops read that hard too. Removed
2026-12-29 on v1.2.0-preview.2 replays. Without the map (5110 labelled clips) 47 brakes
inside the labelled window came back (12 of severity 3 or 4), 3 were lost (severity 2 at
most) and false brakes went 472 -> 476. With the map and the learned path (1921 clips
where the cap was reached) 39 came back (`cea2147a`, `36fb62b0`, `09aed2ce`, `757151dd` at
severity 4), 2 were lost (`c82dffee` brakes 0.53 s later, `1c3c5497`) and 3 false brakes
were added. Known cost: `caed5d33` (sev 5), `b827d431` and `d2c2dd65` brake 0.14 to 0.25 s
later, as their window opens. The corpus score hid the loss: it counts `geom_engage`,
which most of these clips still reached. Do not bring a cap back without counting brakes
in the window.

### Closed-loop coupling

`sending_thread` consumes `AEB_target_decel_ms2` via `AEBDecelController`:
- Feedforward pedal from the inverse brake curve (`_brake_pedal_from_decel`).
- Disturbance observer instead of a PI: a brake-plant model (dead time plus
  first-order lag, keyed on trailer presence) is driven by the pedal actually
  sent to the game, and the filtered residual against measured decel is the
  environment bias. That bias is subtracted from the target before the inverse
  curve, so grade, capacity error and curve error are compensated without an
  integrator to wind up. Both model taus are set slower than the measured
  median on purpose: modelling the plant slower than it is biases the estimate
  toward under-braking, and only over-braking is dangerous.
- Decel measurement for this loop uses its own 0.12 s differentiator, not the
  0.30 s `_spd_smooth` that capacity learning and published telemetry read.
- The merge stays `b = max(b, aeb_pedal)`, so a driver out-braking AEB wins,
  and `AEB_ff_decel_ms2` floors the commanded decel so a stale target cannot
  silence AEB.
- `AEB_required_decel_ms2` is published **uncapped** for this reason: when it
  reaches the decel pedal 1.0 can deliver, sending_thread slams rather than
  inverting the curve at the `ego_decel_frac`-capped target. Do not clamp that
  field to `effective_max_decel`, it is the saturation signal.
- Mapper's fast-PID trim is frozen while `AEB_brake` is true (via
  `AccelToPedals.step(..., freeze_trim=True)`) so two controllers don't
  fight on the brake.
- All three AEB→pedal paths (engagement slam in `main_pedal_thread`, FF
  additive in `sending_thread`, closed-loop controller in `sending_thread`)
  are gated by `gas_output / gasval >= 0.8`: full gas pedal is the user
  override and defeats AEB braking authority across every layer.
---

## 6. Elevation filter (shared road-surface gate)

AEB no longer owns an elevation test. `RadarThread` runs the shared gate
(`core/radar/elevation.py`) once per frame and publishes
`RadarData.off_surface_ids`; the AEB snapshot carries that set and three
places consume it: the collision-arc precompute, the fallback path, and
`ElevationFilter` in the pipeline.

```python
off_surface_ids = off_surface_ids - self._latched_threat_ids   # never drop a latched threat
...
if v.id in off_surface_ids:
    continue
```

The full model, the constants, the corpus fits behind them and the failsafe
list live in `core/radar/README.md` §15. Two properties matter here:

- The band is **tighter than the old ±5 m window inside ~65 m** (it kills
  traffic on a road under a bridge ego is crossing) and **wider beyond it**
  (a lead over a crest is no longer lost). Measured: the old window dropped
  4.06 % of candidate leads above 85 km/h; the new gate drops 0.00 %.
- Suppression is **latched-threat-exempt and persistence-gated**, so no
  single-frame rotation or pitch glitch can pull a target out of the
  pipeline mid-event.

`cal.elevation_margin` is retained on `AEBCalibration` for recorded-clip
metadata compatibility only. It no longer gates anything: do not tune it.

---

## 7. Calibration constants

The full constant-by-constant reference moved to `core/aeb/TUNING.md`. All tunables
live in `AEBCalibration` (frozen dataclass, `core/aeb/calibration.py`); `DEFAULT` is
the production singleton and tests pass a modified instance to `build_pipeline(cal)`
or `evaluate_frame(frame, cal)`.

## 8. Head-on lateral-gap activation

`cal.lane_separation = 3.9 m`: oncoming vehicles whose centerlines are this far
apart laterally are suppressed at the `arc_arc_collision` level
(`min_lateral_gap`). Passed only for `near_head_on` vehicles (`fwd_dot < -0.5`),
which excludes reversing targets: the gap assumes a driver keeping to its own lane.

---

## 9. Critical Rules: Do Not Break (AEB-specific)

Agent-facing copy of these rules also lives in the top-level `AGENTS.md` (keep that in sync if you change them).

- **AEB is a consumer of `RadarThread`.** Do not open the traffic shared-memory buffer directly and do not mutate `Vehicle` instances.
- **Elevation comes from radar's `off_surface_ids`, minus the latched set.** Do not reintroduce a local pitch-window test in `thread.py` or `filters.py`, and do not tune `cal.elevation_margin`: it is dead, kept only so recorded clip calibrations still deserialize. See `core/radar/README.md` §15.
- **Ghosts are skipped, never filtered by speed.** There is no TMP speed floor (§4); do not bring one back to fix a TMP false brake. A zone ghost ends the latch; `OverlapGhostHold` arms past `overlap_ghost_depth_m` or after `overlap_ghost_persist_s` inside ego, on the bodies AEB evaluates, and ends the latch of a latched body it arms on (Lukas, 2026-10-20, over a measured loss of post-impact braking, §4).
- **AEB ego curvature is the yaw-rate proxy, full stop.** Do not read `RadarData.ego_curvature` from AEB.
- **Target-vehicle curvature is the `_vehicle_curvature_blend` helper** (sliced position fit blended with `angular_velocity`-derived yaw rate, weighted by `cal.aeb_yaw_blend`, then One-Euro filtered per-vehicle by `AEBThread._curvature_blender`). Do not call `v.curvature_from_history()` directly from AEB paths and do not enlarge `aeb_pos_history_len` toward 25. The blender must be stepped exactly **once per vehicle per frame**: any new call site must thread the existing `ctx.v_curvature` through rather than re-invoking `_vehicle_curvature_blend(...)` with the production blender.
- **`co_directional` must use `fwd_dot > 0.7`, not `abs(fwd_dot) > 0.7`.** The two flags must be mutually exclusive with `head_on`.
- **Regimes read the travel direction, and a reversing target is never oncoming.** Take `fwd_dot` through `travel_sign(v.speed, cal)` wherever it decides a regime, and keep `head_on` / `near_head_on` false for a reversing target. Heading alone dropped a truck backing across ego's lane (d80936f9); travel alone put a rig backing into the lane under the oncoming evasion rules (66874532). See the travel frame section.
- **All tunable constants live in `AEBCalibration`.** Do not introduce new bare numeric literals in `thread.py` or `filters.py`. Add the constant to `calibration.py` first.
- **`lane_frame.project_to_ego_arc` is the canonical lane primitive.** Do not use cross-product `lateral_offset` for lane classification: it compresses on curved roads. The `max(d_arc, d_straight)` formula in `project_to_ego_arc` is the safety-critical fix.
- **`OppositeLaneFilter` body-separation check uses `ego_hw + v_hw_coll`, not corridor width.** The margin (`corridor_margin=0.5 m`) is for probabilistic corridor overlap; body separation uses only actual half-widths.
- **`EgoEvasionFilter` uses `margin=0.0` for evasion arc checks.** Physical body clearance, not padded corridors. Main collision detection still uses `cal.corridor_margin`.
- **Fix B has no ego_k guard.** The `own_lane` check is the only gate; `|ego_curvature|` expands `delta_kappa_t` only if it would actually increase it.
- **Fix D (target arc over-rotation damping) applies to `arc_curvature`, not `v_curvature`.** `v_curvature` is the raw measured value used by `same_curve` and `CoDirectionalDivergeFilter`. Collision and visualization arcs both use the damped `arc_curvature` when building predicted paths.
- **`LaneClassifier` must run before `OppositeLaneFilter`, `CoDirectionalDivergeFilter`, and `EgoEvasionFilter`**: those stages read `ctx.lane`, `ctx.fwd_dot`, `ctx.v_curvature` etc. populated by `LaneClassifier`.
- **TMP trailer-as-vehicles get tractor speed/accel via `_swap_trailer_kinematics`.** Buffer speed for trailer slots is unreliable (often 0). The swap is done on a shallow copy: never mutate the original Vehicle.
- **AEB pedal authority is two-layered, never binary-gated to zero.** The **sub-engagement FF assist** adds force on top of the driver's own braking before AEB engages; the **closed-loop** layer (`AEBDecelController` tracking `AEB_target_decel_ms2`) owns the brake once `AEB_brake` is true, and main_pedal_thread then cuts gas only. Since 2026-12-09 (Lukas, drivers said the assist braked unnaturally hard approaching slowing traffic and woke up at roundabouts) the FF assist acts only when really needed and grows with the driver's press. Not engaged, `AEB_ff_decel_ms2` is published only on `geom_engage` (engagement's own filters: the vetoes and the tiered confirm windows, instant for certain geometry, latched targets and the TTB slam) from the engage-eligible aggregates, and only once `effective_required_engage` reaches `aeb_ff_min_frac` (0.2) of `effective_max`. Before, it followed any `required_decel > 0` on the full aggregates with no confirm: on Lukas's own brake log (2026-11-19 to 12-02) 38 assists above 15 km/h lifted a median 10 % press to 54 % pedal, several to 1.0, on 0.1 to 0.5 s demands AEB itself refused to engage on, 14 of them in turns. Engaged, it is unchanged (full aggregates, the TTB slam at `effective_max`) because `AEBDecelController` reads it as its floor. In sending_thread (`core/sending_thread/aeb_ff_assist.py`) the lift toward the FF pedal is weighted by the driver's own pedal after the brake curve: 0 at `ff_assist_ramp_lo` (0.03), all of the demand from `ff_assist_full_pedal` (0.4), linear between, so a light press is never startled into a hard stop and a firm one gets what the threat needs. The lift rises at `ff_assist_rise_per_s` (2.0 pedal/s) and lets go at once. Do not weight it on the raw axis (with a 1.6 brake curve a raw 12 % press is 3 % pedal) and do not step it in. The old ramp (full weight at a raw 0.12) took a 6 % press to 0.48 pedal. Enforced by `tests/aeb/test_ff_assist_gate.py` and `tests/test_aeb_ff_assist.py`. All AEB pedal paths are gated by `gas_output >= 0.8` (full-gas user authority, the only override that can defeat AEB braking).

**History (2026-08-11):** main_pedal_thread used to slam `brake_output = 1.0` on engagement. Because sending_thread merges every AEB path with `max()`, that slam pinned the pedal at 1.0 for the whole engagement and `AEBDecelController` never influenced the output: `AEB_target_decel_ms2` and its rate limit were dead code. Measured over 32 engagement clips, realized decel was a median **2.25x** the published target, which left **5 to 6 m** of unused gap on 65 km/h stops (0.2 m at crawl, hence the speed-squared symptom). An earlier attempt to drop the slam in favour of *pure FF* was reverted because AEB felt silenced; that failed for two reasons now fixed: the target ramped from 0 at `aeb_target_rate_ms3` (0.8 s to reach the requirement, so the first bite was ~0.005 pedal), and there was no pad for brake build-up. Engagement now steps the target straight to the requirement, and `stop_buffer_response_s` covers the plant lag. Do not restore the slam without re-reading the high-speed stop overshoot notes: a `max()`-merged constant of 1.0 silently disables every layer beneath it.
- **AEB and em_stop send on the full brake axis.** The `g_brake_intensity` invert is for mapper/ACC. While `AEB_brake` or `em_stop` is true, `apply_brake_intensity(..., full_authority=True)` writes the logical pedal. AEB planning and `AEBDecelController` use `aeb_max_brake_ms2` from `aeb_capacity_ms2` (`core/sending_thread/aeb_capacity.py`), the physical decel pedal 1.0 can make. Sub-engagement FF assist stays on the invert and the unscaled tracker. `I < 1.0` cannot be fully recovered. Warn hourly while AEB is enabled and the slider is below 85%, never when AEB is off. Do not remap an engaged AEB back onto the 1.1 invert, and do not leave AEB planning on the unscaled tracker: that made a 150% slider look like the 1.1 tune.
- **Engagement-entry vetoes never touch warn timing beyond persistence, and never touch disarm or the holds.** Since 2026-12-09 they do gate the FF assist before engagement (pedal authority above, Lukas's decision). `_los_veto_bar`, `_extrapolation_veto`, the closing-speed floor, and the lane-confidence range all feed `engage_vetoed_ids`, which is subtracted from the engagement-only aggregate chain (`best_ttb_engage` and friends) and from the `certain_geom` instant path. The full aggregates still drive `AEB_warn`, the engaged `AEB_ff_decel_ms2`, the disarm gate and the geometry latch. The one permitted coupling is `aeb_warn_confirm_vetoed_s`: when every colliding target is vetoed **and** out of ego's lane, warn waits on a longer occupancy window. That is a delay a persisting course clears, not a suppression, and a vetoed target may never be removed from the warn aggregate outright. Keep it that way: a wrong veto must cost latency on one target, never silence. Measured on the labelled corpus, the vetoes left warn coverage on positive clips unchanged (135 of 160 clips, identical lead-time distribution) while cutting warn ticks on must-not-trigger clips by 11 %.
- **A measured miss may remove certainty, never grant it.** The vetoes exist because arc-projected lane membership is an extrapolation and the CBDR miss is a measurement, so a *large* measured miss removes certainty (head-on bar, matched-speed neighbour). The converse does not hold: `d_miss` scales as `omega * R^2 / v_rel`, so a small value at range is not evidence of danger, it is a short-baseline fit over a long lever arm. A `lane_confidence_miss_m` clause that restored certainty on a small miss was tried and removed after the corpus grew: it was wrong on all four clips it affected. Also do not let a veto fire with no measurement at all unless its own physics stands alone (the ego-turn branch does; the matched-speed branch deliberately does not).
- **The engage fraction is graded by certainty, and only by certainty.** `aeb_engage_frac_certain` applies when a colliding, non-engage-vetoed target is in `certain_geom_ids`, the same set that grants the instant confirm path. Do not widen it to `nearcertain_geom_ids` or to demand magnitude: required-decel size is not a certainty signal (see the tiered entry gate), and the corpus shows every clip the lower bar newly brakes on is geometrically identical to the ones it rescues. Unlike the veto thresholds it has no flat band, so re-price it against the corpus rather than assuming it still holds.
- **Co-directional targets are exempt from the lane-confidence range and the oblique confirm window.** Both exemptions rest on the same fact: a pair travelling the same way shares whatever bend it is on, so the bend's lateral error is common-mode. Removing either one costs true positives on vehicles merging in and stopping ahead, which read as oblique purely because `fwd_dot` lands just under `aeb_certain_fwd_dot`.
- **Warn suppression while already braking.** `aeb_warn` is suppressed when `_read_user_braking()` is true UNLESS `effective_required >= cal.aeb_warn_near_full_frac × capability_decel`. That helper is true for the driver's physical `brakeval` above `_USER_BRAKE_LATCH_THRESHOLD` (0.03), or any `opdbrakeval` / `sending_thread.mapper_command_brake` above zero. All three taps are AEB-free by construction; never source it from `abackward` or `brake_output`, which carry AEB's own slam and FF and would silence the warn during engagement. The driver / ACC / OPD already addressing the threat does not need a redundant alert: only surface it when AEB itself wants near-full brake.

---

## 10. Test suite

```
tests/aeb/
    harness.py          # Frame, EgoState, make_vehicle, evaluate_frame
    test_scenarios.py   # pytest parametrized over 12 scenarios
    report.py           # standalone human-readable table: python -m tests.aeb.report
    scenarios/
        tp_stopped_in_lane.py
        tp_slow_lead.py
        tp_lane_cutter.py
        tp_head_on_in_lane.py
        fp_oncoming_straight.py
        fp_oncoming_gentle_curve.py
        fp_oncoming_sharp_curve.py
        fp_corner_entry_stationary.py
        fp_side_road_uturn.py
        fp_overtaker.py
        fp_co_directional_outer_lane.py
        fp_parked_shoulder.py
```

`tests/aeb/test_engage_vetoes.py` covers the engagement-entry vetoes. The
scenario harness (`evaluate_frame`) stops at the filter pipeline and does not
run the engagement state machine, so those tests drive whole synthetic clips
through `run_headless` instead: ego and an oncoming vehicle on a shared 1200 m
bend with ego reporting zero steer, which is the mechanism the head-on bar
exists for. Only the oncoming lane offset changes between cases (0 m and 2 m
brake, 3 m does not and only warns).

Run with: `pytest tests/aeb -v`
Report: `python -m tests.aeb.report`

### Stop-distance envelope: the arbiter for entry-bar changes

`tests/aeb/test_stop_distance_envelope.py` simulates a whole AEB stop: the
shipped `_required_decel_two_frame`, the shipped entry bar, the real
`AEBDecelController`, and a brake plant fitted to 61 recorded braking episodes
(dead time 0.12 s, tau 0.19 s median / 0.31 s p90). It reports residual gap.

**Use it, not the corpus, whenever the engage point moves.** The corpus scores
positives on geometry and cannot see the bar there at all (see corpus scoring
below), and headless replay never touches the brake pedal, so it is structurally
blind to whether the truck actually stops. The corpus arbitrates *filtering*;
this arbitrates *timing*.

What it pins:

- with the capacity estimate correct, every rig stops clear at 40-120 km/h;
- at `_BRAKE_SCALE_MAX` (1.05× truth) it still stops — collisions begin near
  1.10×, which is where that ceiling comes from;
- under-reading capacity is always safe, just early and soft;
- the response pads survive p90 brake build-up;
- **a descent engages earlier, not later.** The two bases diverge on a grade
  (`capability_decel` loses the gravity term, `effective_required` gains it), so
  the bar in raw required-decel terms is `frac · (capacity − downhill) −
  downhill` and falls about twice as fast as capability does. On an 8% descent a
  bobtail engages on 7.2 m/s² instead of 8.7 and finishes with 2.4 m more in
  hand. This was expected to be the dangerous case and is the opposite;
- **the decel controller is not bypassed.** Entry at 0.85 of capability leaves
  only 5.6% below the command cap, which looked thin enough that the saturation
  override might hold pedal 1.0 for whole events and reinstate the old slam.
  Measured duty at full pedal is 0.17-0.36 of engaged ticks on the flat and
  lower on a grade, so most of a stop is genuine tracking.

The closed loop converges onto the distance it planned for, finishing on
`stop_buffer`, so there is no slack beyond what the pad and the capacity
estimate provide. That is why both are treated as safety parameters.

### Corpus scoring: filtering, not timing

`core/aeb/clip_score.py` scores the labelled corpus on the verdicts from
`clip_eval.outcome_under`. Since 2026-10-14 it judges which vehicles the
pipeline lets through, not when or for how long AEB braked. Lukas: the corpus is
for filtering vehicles, not for re-testing the longitudinal behaviour around the
recorded interventions. A replay rides the recorded trajectory, already slowed
by the live brake, so a later bar never sees the demand it would have met.

- **Positives** (clips with a should-trigger window) are a TP when, on some tick
  inside the window, AEB brakes or the snapshot's `geom_engage` is set. That flag
  is the engagement entry test with the demand bar taken out: speed floor, an
  engage-eligible target (colliding, risk-confirmed, braking does not worsen it,
  no entry veto) and the same tiered confirm with the same instant paths. It
  never gates a brake. Late when that first happens after the window, FN when
  never. The bar, the pads and the capacity cannot move a positive; the filters,
  the hit test, `braking_worsens`, the entry vetoes and the confirm windows can.
- **Negatives** keep their rule: any brake is a false positive, a warn alone a
  false warn.
- **Stray triggers.** A brake onset more than `TRIGGER_SLACK_S` (1.5 s) outside
  a positive's window adds one false trigger to that clip. Closer than that is
  timing: dropping the bar from 0.85 to 0.5 moves an onset about 1.3 s at
  90 km/h on an 8 m/s² truck, and of the replayed onsets before a window, 105
  sit within 1.25 s of it and the next one is past 1.5 s.
- **Flat costs.** A TP earns `TP_REWARD` per severity point with no overlap or
  peak-decel quality. A false trigger costs `FP_TRIGGER_COST` per severity
  point (1.0; the median phantom brake cost 0.93 under the old duration and
  intensity formula) however long it held or hard it braked, a false warn a
  quarter of that.

Onsets are attributed by time, not by vehicle id. `target_vid` is on 110
positives and requiring it changes two verdicts, one of them a wrong label
(`04764cb8` names the adjacent-lane car while AEB brakes, correctly, for the
crash dead ahead), and TMP trailers carry their own ids, so attributing onsets
by id mostly found tractor/trailer pairs.

**What it no longer sees.** The score rewards braking less: a higher engage bar
removes false positives and never costs a positive, so a pipeline that never
brakes scores like perfect filtering. The stop-distance envelope above guards
that direction. `format_corpus` prints "braked in window N/M positives" so the
effect stays visible, unscored. A truncated brake is invisible too.

Measured on the local store, 960 scored clips, old scorer against this one:
total -318.51 to -1768.00, TP 385 to 421, FN 53 to 19, late 13 to 11; false
positives (65), false warns (14) and true negatives (430) unchanged, with
identical brake streams. 33 FN and 4 late became TP; 39 TPs are on geometry
alone, and 13 of the 14 of those with a `target_vid` engage on the labelled
target. `ccc7eaa4` went TP to late: its only in-window reaction was a warn, and
the old TP came from a brake 4.65 s before the window. 23 positives carry stray
triggers. Corpus totals quoted before 2026-10-14, here and in the radar README,
used the old scorer and are not comparable.

### Corpus result

Measured over the 514 labelled clips in the local store (272 must-not-trigger,
242 with a should-trigger window). "vetoes" is the engagement-entry work;
"graded" adds the geometry-graded engage fraction and the oncoming clearance
guard:

| | before | vetoes | + graded |
|---|---|---|---|
| False positives (must-not-trigger clips that engaged) | 46 | 6 | 8 |
| ... in SP | 14 | 4 | 4 |
| ... in TMP | 32 | 2 | 4 |
| Comfort cost of those engagements | 21.18 | 0.83 | 3.26 |
| True positives | 161 | 161 | 174 |
| Late | 5 | 5 | 7 |
| False negatives | 74 | 74 | 59 |
| Total corpus cost | 1038.3 | 1033.2 | 654.5 |

No clip regresses on the positive side against the original at any stage.

The positive side is bit-identical, and setting the new knobs back to their
pre-change values reproduces the old score exactly, so nothing else moved.

Every **veto** threshold sits inside a flat response band rather than on a
cliff, which is the check that those numbers are not fitted to individual
clips: `lane_confidence_range_m` is flat over 25-33 m,
`los_veto_headon_miss_dist_m` over 2.4-2.8 m, `turn_veto_min_kappa` over
0.008-0.018, `turn_veto_min_ttc_s` over 0.8-1.2 s, and
`codir_adjacent_veto_axial_ms` over 1.5-2.0 m/s. `turn_veto_min_kappa` 0.008
removes one more sev-1 false positive but sits one step from 0.006, which
costs a true positive; 0.012 kept the margin until 2026-10-25. On 2625 clips
0.010 clears four FPs with nothing worse, 0.008 turns `bdcfb9ad` TP into late:
the veto only holds entry while the hit is 1.2 s or more out, so the cliff is
latency, not a miss, and 0.010 ships. On the same corpus `aeb_certain_fwd_dot`
0.94 and 0.95 clear the same six (0.90 before), 0.97 loses two TPs: 0.94 keeps
the margin.
`aeb_engage_frac_certain` is the exception and has no such band: see the
geometry-graded engage section for its trade curve.

The eight survivors are two stopped-vehicle-at-the-lane-edge clips
(`15eba13d`, `7add71c9`, both sev 1, sitting inside the distribution of
genuine stopped-lead engagements), two long-range oncoming clips (`1c25f5a1`
at 60 m, `27ba3683` at 94 m), two far off-lane clips (`4099ba36`, `6a9c94cd`)
whose ego curvature falls just under the turn veto, and the two slow-lead
clips the graded engage bar buys (`6d23fe39`, `82acb8e8`). Together they cost
3.26, against 21.18 before.

### Steer formula for scenarios

The AEB yaw-rate proxy: `kappa = radians(steer * speed * 12) / speed = radians(steer * 12)`.
Inverting: `steer = kappa * 180 / (12 * pi)` (speed cancels).
Do **not** include `speed` in the inverse formula.

---

## 11. Review and labelling tool

`python -m tools.aeb_review` (dev only, never shipped). `tools/aeb_review.py` holds
the window and the label form; `tools/aeb_review_widgets.py` holds the scene, the
timeline strip, the key table and the background decoder; `tools/aeb_review_transport.py`
holds playback; `tools/aeb_filter_trace.py` and `tools/aeb_filter_charts.py` hold the
`C` filter-tuning window. Reviewers (below) add `tools/aeb_review_remote.py`,
`tools/aeb_review_claims.py`, `tools/aeb_review_sync.py` and `tools/aeb_review_import.py`.

### Ground reference markers

The scene is ego-locked: ego sits at a fixed screen point and the range rings are
drawn around it, so nothing in the background moves when ego drives. A replay of a
straight 90 km/h run and a replay of a truck parked at a light look the same, and a
heading change only shows up as the whole world silently swinging.

`_draw_ground_markers` fixes that with a world-anchored dot lattice: a small dot at
every 10 m of the world X/Z grid, a larger one where both axes hit a 100 m multiple.
Because the dots are pinned to world coordinates, they slide backwards at ego's
speed and rotate with ego's heading, which is what makes acceleration, braking and
steering readable frame to frame. They double as a scale: dot to dot is 10 m.

The lattice is culled to the window rect, so a 1200x700 view draws about 280 dots
and costs ~1.2 ms of a 33 ms frame. `_MARKER_MAX_DOTS` bounds the candidate loop;
past it the 10 m dots are dropped and only the 100 m ones remain, so an absurdly
large window degrades instead of stalling the repaint.

### Decode happens off the GUI thread

Opening a clip is the gzip (`ClipStore.load`, about 20 ms) and then the radar
replay. A tagging load measures about 0.4 s. The chart trace is another 0.1 s
and runs only while that window is open. The AEB re-run (about 0.8 s) stays a
separate job.

Decode has its own thread. Scan, the server pull, and the chart jobs share
another, so a rescan cannot sit in front of the clip you just clicked. The
window keeps eight decoded clips and queues the next four. The thumbnail and
the label form are filled from the gzip before the replay finishes.

`replay_frames` used to run twice per open, because the ego-path gain rebuilt
the clock on its own. It runs once now, and that pass reads slot kinematics
instead of building `Vehicle` objects: about 15 ms, down from about 120 ms.
What is left is `TrafficReader.replay_frame`, the same smoother live radar
runs, plus the arc snapshots the scene draws. Do not skip the smoother to make
the open faster. The scene would no longer be what AEB saw.

The review scene does not read `off_by_t`, so its decode skips the elevation
gate. The chart re-run decodes again with the gate on, because headless AEB
reads those ids. Do not feed the review stream into `run_headless`.

### Map overlay

The Map checkbox (off by default) draws this machine's lane edges for the clip
and AEB's road-bent ego path, the same dashed line as the live debug window.
Matching and that second replay run on their own thread, so tagging stays on
the plain arcs until the overlay is ready. No installed map, or a drive that
does not sit on one, leaves the plain view and says so next to the checkbox.
The overlay is draw-only: recorded decisions and the label form do not change.
The review scene never reads the live map worker.

### Current decisions

The scene, the decision strip and the readout show what the build that recorded
the clip decided. A clip from before a filter change keeps braking there however
the filter changed, and on a v1.2 build the map lane rules act only with a map,
which the plain replay and the standard corpus score leave out. The Now checkbox
(off by default) re-runs this working tree's AEB over the clip on its own thread
(`tools/aeb_review_now.py`, `run_headless(..., keep_snapshots=True)`) and shows
that run's snapshots and decisions instead: arcs, colliding and suppressed ids,
state, ttc. With Map on the re-run uses the local game map, as live AEB does; the
label next to the checkbox says which (`now, ets2`, `now, no map match`). The C
window's now row follows the same toggles; its rec row stays the recording.

The proposal (W) and the landing frame are read off the recording only: a window
copied from the current code's reaction is still AEB judging itself.

The hit cross means two things. Recorded, it marks the colliding vehicle where it is
now: clips do not store the predicted hit point, so the replay puts it on the nearest
colliding body. With Now it is AEB's own predicted contact point, where ego and the
body meet at the time to collision along their paths, which can sit well ahead of the
vehicle (`35ead5ef` at 4.66 s: the car 9.7 m ahead, the hit 25.7 m ahead on ego's
left-bending path, the same 1.95 s to collision).

Measured on the clips that prompted it (2026-11-16): `ea1ca85d` and `2f0c1e39`
brake without the map and are silent with it (lane keep and lane return, which
no recording had live); `41f16dd7` is silent either way; `f0dca9e1` and
`12dc00f0` still brake with the map.

### The clip list

A rescan used to gunzip every clip's metadata on the decode thread. On 2275
clips that was about 4 s with the files already cached and about 12 s from a
cold disk, and the first open waited behind it.

Each store keeps `.review_index.json` next to the clips: filename, mtime in
nanoseconds (stored as text, the integer does not round-trip through JSON),
size, clip id, trigger, label, notes. A refresh stats the directory and peeks
only new or rewritten files. Reopening the tool is about 0.07 s for both
stores. The first open, or a refresh with no index, peeks on eight threads:
about 2 s for 2275 clips. `list_clips` only matches `*.json.gz`, so the index
is not a clip and is not uploaded.

`ClipStore.peek_metadata` reads a 64 KB prefix before falling back to the whole
file. Metadata needs a median 14 KB of a 423 KB clip (max seen 20 KB), so a
listing touches a few percent of the store instead of all of it. The fallback
matters: `thumbnail_jpeg` lives in the metadata and can push it past the prefix.

### Traffic does not start the clip at 0 km/h

A clip window is an arbitrary cut of a continuous stream, so every vehicle in the
first frame was already moving and live radar already had a warm filter for it.
Replay used to start each one cold, which showed up as the jump at the head of
every clip: 0 km/h, then a ramp. Measured over 40 clips against a centred offline
fit, mean speed error was **40.0 km/h at t=0** (p90 92.9) and stayed above the
steady-state floor for about a second.

`cold_start_speeds(clip)` reads ahead over the leading frames, takes each id's
first four buffer positions at the live full-update cadence, and fits them with
`_raw_speed_from_position_history`, the same estimator the live chain uses. Both
the traffic and the parked buffer are scanned, in the id-precedence order
`replay_frame` uses: the parked buffer carries moving vehicles too, and they are
built with `speed = 0.0`. The result goes to `TrafficReader.set_cold_start_speeds`
(see core/radar/README.md section 7). Error at t=0 drops to **2.5 km/h**, which is
the same as the steady-state error at t=1.2 s: no transient left.

**The corpus objective was being paid for this.** Seven clips had a brake window
opening within 0.12 s of the `burn_in_s` edge, latched since the clip's start by
traffic that read as stopped; five of them scored TP quality 1.00 by braking six
seconds before the labelled event, and one scored an outright false positive. With
the seed, five move to the real event, the false positive disappears, and no clip
gains a brake. On the 792 clips both runs score, the total moves -441.00 to
-431.57: the metric giving back credit it should not have had, not a behaviour
regression. (The published -421.00 baseline was over 793 clips; the extra one has
since been relabelled `ignore`, which is unrelated to this change.) The
synthetic phasings in `tests/aeb/test_crossing_clearance.py` and
`tests/aeb/test_engage_vetoes.py` were measured against the cold start and were
re-measured with it gone.

### Desmoothing the recorded decel

`LiveAEB.target_decel_ms2` is what the tick **published**, after the deadband
(`aeb_target_deadband_ms2`, `aeb_target_refresh_min_s`) and the slew limit
(`aeb_target_rate_ms3`). On a real engagement it reads 0.26, 1.11, 1.40, 1.67 over
four ticks while the demand was already at full capacity (10.84 m/s²). Plotting the
published value puts the apparent moment of threat up to half a second late, which
is exactly the moment the reviewer is placing a window against.

`clip_replay.raw_target_decel` rebuilds the pre-slew `target_raw` from the recorded
tick (`engaged`, `time_to_brake` against `brake_ttb + brake_response_window_s`,
`required_decel_ms2` clamped to `effective_max_decel_ms2`) and `replay_clip` puts it
on every `ReviewFrame` as `raw_target_ms2`. It was inexact only under the latched-hold
floor, which no longer exists, so clips recorded on preview.23 or older can read below
the recorded target during a hold tail. It is never wrong about onset timing, which is
what it is drawn for. `required_decel_ms2` is already raw and needs no rebuild.

### Filter tuning charts (C)

The scene answers "what did AEB decide". It cannot answer "why did this vehicle's
speed read 42 m/s while it was doing 36", which is a radar-filter question and the
one that a suspicious clip usually turns into. `C` opens a separate top-level window
plotting one vehicle's chain over the clip: the speed chain (raw through
`speed_ema`, `speed_corr` and `acc_speed`), the accel chain against its gate
thresholds, the step 4 gates including `tau`, the four lag entry gates, and a row
per filter state flag. `tools/README.md` documents the lanes and the axes.

Nothing is simulated. While the chart window is open, `ClipLoader.load` derives
the trace from the same `decode_radar_stream` result as the review frames, about
0.1 s. A tagging pass does not build it. Opening the window later reuses the
stream kept on the decoded clip, so it does not replay the radar again. Values
are read off the replayed `Vehicle` objects, or rebuilt with the production helpers.

Two decision bands sit above the lanes: `rec` from the clip, and `now` from
`clip_eval.run_headless` at the working tree's constants, with the disagreements
ticked. The re-run is 0.8 s a clip, more than the rest of the load put together,
so it is a lazy follow-up job that only fires while the chart window is open. Do
not move it into `ClipLoader.load`: that cost lands on every clip in a tagging
pass, which is the one thing the review tool is optimised against.

The step 4 gates are the exception: `_acc_speed_step` returns only a speed, so the
tool restates that arithmetic to expose `tau`, `ramp`, `consistency` and `ff_gate`.
Every frame carries the residual between the rebuilt `acc_speed` and the recorded
one, and `tests/aeb/test_filter_charts.py` fails if they ever disagree. Do not
relax that test: without it the gate lane can drift away from `traffic.py` and keep
drawing confident, wrong curves.

The two windows share one clock and one keymap. Scrubbing either moves both, the
vehicle picker follows the labelled target until it is used by hand, and every
review binding still works while the chart window has focus, so a tagging pass
never has to click back.

### Should-trigger window proposal

`recorded_band` proposes the span the live AEB reacted over: the warn-or-brake
ticks, or the ticks with a finite `time_to_collision` when it stayed silent. Over
the 133 labelled `tp` clips in the local store that band matches the human window
within 0.3 s at **both** ends for 66% of clips (median error 0.01 s start, 0.02 s
end).

The proposal is drawn dashed on the strip and **never applied on load**; `W`
commits it. That is deliberate. The corpus exists to judge AEB, so seeding ground
truth from AEB's own output and saving it unexamined would quietly encode "AEB was
right". `fn` clips are the case that proves it: the recorded band is wrong there by
definition, which is what makes them misses.

---

### Reviewers

A few people Lukas enrolled tag clips too, as internal helpers (2026-10-15).
Dev tooling only; nothing here ships.

**Who.** Each reviewer has a handle (`r_` plus 2 to 16 lowercase letters or
digits) and a token. The ld-tech endpoint `api/v1/aeb_review.php` keeps only the
token's sha256 in its server config. Lukas's tool claims with the pull token.

**Claims, so nobody tags a clip twice.** Selecting a clip claims it for 2 h,
moving on unsaved releases it, saving marks it done. A clip someone else holds
or tagged says so in the list, and Ctrl+N and save-and-advance skip it; it can
still be opened. A reviewer's sync claims 50 random untagged clips for
7 days, and the next batch comes only after 80% of this one is tagged. A clip
that arrived with a label (a contributor tagged it locally) is never drawn: the
batch opens each candidate, marks a labelled one tagged by `intake` for good so
it is not opened again, and gives up after 400 candidates per call to keep the
claims lock short.
`python -m tools.aeb_review_remote --seed-done` marks every clip Lukas tagged
done, so none is handed out. A network failure never blocks tagging: Lukas's
done ids and reviewers' labels wait in `aeb_reviews/` next to the clip stores
and are retried.

**Done never clobbers a reviewer.** `done` skips a clip a reviewer holds open
or has tagged, so their label still lands and the claims table keeps who
tagged it. It answers `skipped` and `held` (still open); held ids stay pending
and go again on the next push, so a clip whose lease runs out is still marked.
The `intake` marker is not a reviewer and is replaced.

**Sync with server.** One button, steps in order, one status line each. A
failed step keeps its queue on disk and the later steps still run.

- Reviewer: send queued labels, then remove clips the server has as finished
  and download the open batch. The prune comes after the send, because a
  label the server asks the clip for is uploaded from the local file. A saved
  label cannot be edited after the sync that sent it: its clip is gone.
- Lukas: send pending done ids (ids only), pull contributed clips, then read
  every reviewer record and show the import as a dry run. "Import N reviewer
  labels" writes only after a yes, through `apply_plan`: it skips the clip open
  in the window, never touches a disputed or labelled clip, and saving waits
  until it ends. Reviewer labels come down only this way; his never go up.

Claims keep their own thread; the batch, the records and the import run on a
sync thread with its own HTTP session, so a 50-clip batch never queues a claim.
The button is off while a sync runs and refuses a second one within 30 s. A
batch clip that failed in transit is fetched once more, a refused one never,
and the daily clip cap stops the batch. The batch prune refuses the pull token:
for it every clip Lukas tagged reads as "done, mine".

**Lukas's labels never leave this machine.** His saves send the clip id only.
The server keeps reviewers' labels as records, never inside a clip, and refuses
to serve a clip that carries a label.

**What a reviewer receives.** Batch clips only, redacted on serve:
`captured_at` and `calibration_id` blanked, `client_version` cut to
major.minor, and every `t_wall` shifted by one random whole number of seconds
(at least 30 days) inside [2^30, 2^31) s. One binade has one float spacing, so
every difference stays exact. Replay decides the same but is not bit-identical
in general: the radar's LS speed slope and AEB's LOS-rate fit average absolute
timestamps, which moved target decel by 8e-14 m/s2 on one of four real clips,
with no decision change. Positions, thumbnail and calibration are kept because
the verdict depends on them. Positions are not noised (position noise is itself
an `ignore` reason) and the world is not translated (the map overlay needs real
coordinates). A `should_trigger` window is `t_rel` from `t_mono`, in the review
tool and in scoring, and the shift touches only `t_wall`, so a window set on a
redacted copy fits the original (`tests/aeb/test_review_redaction.py`).

**Old builds leave review.** Reviewers see only clips recorded at or above the
intake floor, `min_client_version` in the ld-tech policy file (`1.2.0-preview.1`
since 2026-11-29: most v1.1 clips showed problems already fixed, and there were
far more than reviewers could tag). A batch never draws an older clip, the next
batch call retires an open batch claim on one (claim marker `retired`, so the
batch tops up from newer builds at once), and a reviewer cannot claim one,
except to renew a claim already held, so a label already made still lands. The
reviewer's sync deletes retired clips from the batch store. Lukas is not bound:
to him a retired clip reads as free. Retiring is not a label: no clip is marked
`ignore`, because labels stay human-only. Raising the floor later retires that
build's clips the same way.

**Own clips.** `--reviewer --own` opens the reviewer's own capture store. Debug
keeps clips after upload under the same id, so claims dedupe against Lukas's
pulled copy. A labelled clip the server never received goes up whole with its
label stripped, indexed as a review upload so no batch hands it out.

**Import.** `python -m tools.aeb_review_import` reports; `--apply` writes. Sync
with server runs the same report and the same apply. It is
the only code allowed to move a reviewer's label into a clip (AGENTS.md): it
never writes over a label, re-reads each clip right before writing, sets `by`
to the reviewer's handle, backs up every file it rewrites under
`aeb_reviews/backup/`, and lists reviewers who disagree instead of picking one.
`--remove-reviewer r_xxxx` clears every label that reviewer set. A label Lukas
saves over a reviewer's becomes his (`by` empty).

**Leaks.** Nothing stops a reviewer keeping what they saw. A leaked reviewer
token reaches that reviewer's batch and at most 300 clip downloads a day, and
the claims table records who held which clip.

## 12. Screenshot capture

`core/aeb/screenshot.py::grab_thumbnail()` supplies the optional
`thumbnail_jpeg` clip field; `capture.py` calls it off-thread
(`AEBClipRecorder._start_thumbnail_grab`) so no control loop is touched. Three
properties are load-bearing, not incidental, and must not be relaxed without
updating the claims linked below.

### Game-window crop only

`FindWindowW(None, title)` is tried for the vanilla titles then the
TruckersMP titles ("Euro Truck Simulator 2 Multiplayer", "American Truck
Simulator Multiplayer"), in that order (`ctypes`, no pywin32 dependency).
FindWindowW is an exact-title match, so the vanilla string alone misses
TMP and every contributed TMP clip after the crop landed with no
screenshot. If no title hits, `FindWindowW("prism3d", None)` is the
fallback: that is the SCS window class, shared by SP and TMP. The handle
is cached and revalidated with `IsWindow` before every capture, since the
game can be restarted between clips. `GetWindowRect` gives the source rect
of the screen copy (next section).

**No game window found means `None`, never a full-monitor grab.** Before
this, `ImageGrab.grab()` took no bbox and captured the whole primary
display: a user with the game on a second monitor uploaded whatever sat on
the first one, and one sampled clip in the local store shows a strip of
desktop chrome along the top edge. Do not reintroduce an unconditional
fallback grab; it defeats the reason this code exists.

### The copy must not hold the GIL

The capture fires on the tick AEB warns or brakes, so it must not stop the
control threads. `ImageGrab.grab(bbox=...)` did: on Windows Pillow copies the
**whole primary monitor** (24 MB at 4K) and only then crops, all inside one C
call that holds the GIL. Every Python thread, the sending thread included,
stopped for the length of the copy: 60-250 ms measured with ETS2 open, and in
the local clip store (2026-10-12) the worst loop gap per engagement clip had a
median of 104 ms with a thumbnail against 37 ms without, up to 2.2 s, always
at the trigger. Pedals were frozen for that long right as AEB took over.

`_stretch_capture` copies only the window rect and lets GDI scale it straight
to the thumbnail size (`StretchBlt`, `HALFTONE`, then `GetDIBits` of a
240x135 bitmap), through plain `ctypes` calls, which drop the GIL. Measured
on the same machine: 50-100 ms per capture and a 2.6 ms worst gap on a 2 ms
ticker thread, against 67-146 ms for Pillow. Do not go back to `ImageGrab`
or any other copy that runs inside one GIL-holding call. The source is still
the screen DC (what is on screen inside the game rect), the same as before,
and the GDI objects are freed in a `finally`; `GetDIBits` needs the bitmap
deselected first.

Non-Windows platforms never look up a window (`ctypes.windll` does not exist
there) and always return `None`. `_game_window_rect()` checks
`sys.platform` before any `ctypes.windll` access, so importing this module
on Linux CI stays safe; keep any new Windows-only call behind that guard.

### `_MAX_PX = 240`: text must not survive

At the previous `480x270`, sampled real clips had a readable speedometer,
speed-limit signs, a route HUD city name, job cargo/payment figures, and a
full in-game notification sentence. The clip-contribution consent prompt
tells contributors "text is not legible", and that sentence is only true at
240x135, so this constant backs a user-facing claim. Raising it makes the
claim false.

Resolution ladder on one sampled frame at quality 50: 480x270 (17.5 KB) text
readable; 360x203 (10.9 KB) marginal; 240x135 (5.7 KB) illegible with road
layout still clear; 160x90 (3.1 KB) vehicles too mushy to tag. 240x135 was
re-checked against the two hardest sampled frames, a TMP scene with nametags
and a frame with a notification popup, and no text survives either.

Existing clips in the store stay at 480x270; only newly captured ones drop
to 240x135. `tools/aeb_review.py` renders both sizes, aspect-correct, from
the original decoded pixmap each time rather than re-scaling a scaled copy.

### Scaled displays: thread DPI, not a process-wide flip

The screen copy works in physical pixels. `GetWindowRect`
on a thread that is not per-monitor aware returns virtualized coordinates.
On a 4K display at 175% those are 1/1.75 of the real window, so the crop
is a corner of the game (measured: logical 842x601 against a 1474x1052
window) and in-game text survives the 240 px downscale. That breaks the
consent claim that text is not legible.

`grab_thumbnail` calls `SetThreadDpiAwarenessContext`
(`DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`) around both the rect query
and the screen copy, then restores the previous context. Both calls have to
sit inside it, or the source rect and the screen DC disagree on scale. The thumbnail thread has
no windows, so the thread override is allowed. Do not move this to
`SetProcessDpiAwarenessContext`. A process-wide flip rescales the Qt
settings panel and debug windows.

If the thread context call fails, the crop is left as-is and a debug line
is logged. Do not "fix" that by multiplying the rect by `dpi/96`: a
process that is already system-DPI aware would be scaled twice.

---

## 13. Clip contribution intake policy

`core/aeb/intake_policy.py` holds the server's terms for the opt-in clip
sharing: whether intake is open at all, and the floors a clip has to clear.
Nothing uploads yet; this is the gate the uploader will consult.

`contribution_enabled()` also gates capture itself: `core/aeb/capture.py` starts
a recorder when `Settings.debug` **or** the opt-in is current. A contribute-only
user gets `capture_tn=False` so the `shadow_near` and `random` background
triggers never fire. Someone who is both debug and contributing keeps the debug
behaviour.

### No clip store rotates

`ClipStore` never evicts, in any mode and in any root (local corpus, the
contributed pull root, a tester's store). Clips leave a store only by an explicit
`delete`: the review tool, or the uploader's delete-on-accept for a contribute-only
user. The one bound is the disk: `write` returns `None` while the clip drive has
less than `_MIN_FREE_BYTES` (2 GB) free, warning once per low-space episode.
Relabelling rewrites in place and is not gated.

Do not reintroduce a cap. The mode is per process but the directory is per
machine: the release build (debug off, contributing) and a debug checkout both
write `default_clip_root()`, and on 2026-09-13 the release build's 100 MB
contributor cap evicted 809 corpus clips on its first save. Growth without a cap
is small: a contribute-only store keeps only what triage or eligibility held back,
about 38% of captures by the section 15 corpus, and every tester combined sent
about 230 MB in the five weeks before triage.

### Fetched only for users who opted in

`start_policy_fetch()` returns `None` and starts no thread unless
`contribution_enabled()` is true, which requires both `Settings.aeb_contribute`
and a consent version at or above `CONSENT_VERSION`. A machine that never ticked
the box therefore makes **no request to the server at all**, which is what keeps
this a continuation of the consent the user already gave rather than a new
network behaviour. Do not move the fetch above that gate.

It is a plain daemon thread at boot, like `core/update_check`, so the Qt main
thread never waits on it. Failures are logged and swallowed.

### Fail closed

`upload_blocked_reason()` returns a reason string, or `None` to allow. Every
unknown is a refusal: no policy cached, a policy that cannot be parsed, an
unparseable version against a floor, and the dataclass defaults themselves all
refuse. `accepting: false` is the fleet kill switch and needs no client release.

The document is a static JSON file at the edge rather than an endpoint, so it
costs nothing to serve and cannot be knocked over.

### Cache

The **raw response text** is cached in `Settings.aeb_intake_policy_json`, not the
parsed fields, so a field added server-side survives a round trip through an
older client. `aeb_intake_checked` stamps the last successful fetch and is only
advanced after a response parses, so a bad response retries on the next boot
rather than being cached as a refusal for a full window. The refresh window comes
from the cached policy's own `refresh_hours`.

---

## 14. Clip upload

`core/aeb/upload.py` is the **only** module in this package that may send a clip
anywhere, and `tests/aeb/test_upload_egress.py` asserts that by scanning the
package rather than trusting the convention. `intake_policy.py` is the one other
module allowed to make a request at all, and it only fetches the kill switch.

### Consent is checked twice

Once in `capture._on_clip_written`, which is where a clip enters the upload path,
and once in `ClipUploader._handle` before the socket is opened. The first check
is not redundant: since the capture gate widened to `debug or
contribution_enabled()`, the writer callback also fires for debug testers who
never opted in, and their clips must never reach the queue. **A config flag is
never consent.** Both checks read the setting live, so unticking the box stops
uploads immediately rather than at the next boot.

### Eligibility is per clip, never per store

`clip_ineligible_reason()` judges each clip from its own metadata:

- `shadow_near` and `random` are background negatives and are never contributed.
- A thumbnail whose long side exceeds `screenshot._MAX_PX` predates the
  game-window crop and may show the whole monitor with legible text.
- An unreadable thumbnail, unreadable metadata, or a non-null `client_id` all
  refuse. Fail closed.

The capture-time TN exclusion does not cover this, because a user who is both
debug and contributing keeps `capture_tn=True` by design and their store holds
clips from many builds. Judge the image, not a version string.

### Responses

Sends are paced by `_MIN_SEND_GAP_S`. A clip is captured about once a minute, but
the queue holds up to `_QUEUE_MAX`, so a machine that was offline would otherwise
drain it back to back. An edge rate limit counts requests rather than intentions,
and a contributor tripping one on their own recovery traffic loses every clip
still queued, since a paused uploader drops rather than retries. Measured against
the live rule on 2026-08-10: it fires from about the fifth rapid request.

`accepted` and `duplicate` delete locally; `quota` and `closed` pause the whole
uploader for the server's `retry_after_s`; a bare `429` pauses on the status
alone, because an edge throttle answers with an HTML page carrying no `reason`
and would otherwise read as an ordinary refusal. Everything else is kept and not
retried. Network errors and 5xx retry four times with bounded backoff, waiting on
the stop event so shutdown stays prompt. **A debug user never deletes**, whatever
`aeb_delete_after_upload` says: that store is the working corpus.

### One notification per clip

Exactly one of "sent" or "saved" fires for a given clip. The uploader announces a
successful send, coalescing after the first into a summary once per
`_NOTIFY_COOLDOWN_S`, held while AEB is intervening (`note_intervention`, called
from the capture tick). When a clip stays on the machine the `on_kept` callback
fires instead, and `capture._notify_kept` shows the old "AEB clip saved" popup to
debug users only. Refusals and offline machines never claim a send.

`aeb_submissions.jsonl` beside the store records one line per attempt, capped at
5000 lines, carrying no coordinates and no image data. It is what makes
delete-on-ack defensible, and it is also what drives the retry pass below.

### Holdover retry, driven by the log and not by the store

A clip is offered once, at the moment it is written. Without a retry pass an
offline machine, or an hour of server downtime, silently costs every clip
captured in that window: a failed send is abandoned and no later run knows the
clip exists.

`_retry_pending()` runs on the uploader thread before the queue loop. It reads
`SubmissionLog.retryable_clip_ids()`, which returns ids whose **most recent**
entry is in `_RETRYABLE_RESULTS`, and re-offers up to `_RETRY_BATCH` of them
oldest-first through the normal `_handle()` path, so eligibility, consent and
pacing all still apply.

`paused` is one of those results, which is why the pause check sits **after** the
eligibility check rather than first: a clip held back by a pause needs a log
entry to be recoverable, while one that was never going to be sent must stay out
of the log entirely. Without that, hitting the daily cap at noon would lose every
clip captured for the rest of the day.

**A clip with no log entry is unreachable from here.** That is the safety
property, and it holds by construction rather than by a filter: a back
catalogue, anything captured before this feature shipped, and everything the
eligibility rules refuse have no entries, so a retry pass cannot reach them. Do
not replace the log lookup with a store scan.

## 15. Upload triage: which clips still carry information

`core/aeb/clip_triage.py` is the second eligibility gate. Section 14 judges a
clip on privacy and provenance; this one judges whether it says anything the
corpus does not already hold. It runs in `ClipUploader._triage_reason`, on the
uploader thread, after the metadata gate and before the pause check, so a clip
it refuses never gets a submission-log entry and is therefore unreachable from
the retry pass by the same construction section 14 relies on.

### Measured, not assumed

Every threshold below comes from replaying the 852 labelled contributed clips
held on 2026-09-10 and scoring each candidate rule by how much of the reviewer's
time it saves against what it costs in labelled positives. "Waste" means a clip
that was tagged `ignore` or `tn`, the two outcomes that consume a review slot and
return nothing. Baseline waste rate over that corpus was 50.6%.

| Rule | dropped | waste | tp lost | fn lost | fp lost |
|---|---|---|---|---|---|
| no traffic in the clip | 31 | 100% | 0 | 0 | 0 |
| nothing came within `NEAR_RANGE_M` | 80 | 92.5% | 0 | 1 | 5 |
| min TTC past `QUIET_TTC_S` and no brake | 97 | 100% | 0 | 0 | 0 |
| **all three** | **208** | **97.1%** | **0** | **1** | **5** |

Survivor waste rate falls to 35.6% with all 237 true positives intact. The three
rules are cheap because each names a clip in which nothing ever approached ego:
they are not a proxy for "boring", they are a statement that the recorded scene
contains no encounter to judge.

### Rules that were measured and rejected

Traffic density and ego speed both **fail** as filters, in the direction opposite
to intuition. Median vehicle count is 8 on waste clips against 29 on useful ones,
and median ego speed at the action is 59 km/h on waste against 50 km/h on useful.
Dense, slow scenes are where the events are. `crossing` geometry is 83.6% waste
and `codirectional` is 40.9%, so the geometry that looks least interesting is the
one worth keeping. Do not reintroduce a "dense and slow is noise" rule.

A crash trigger with nothing in ego's corridor scores 99.1% waste, and it is
still **deliberately not implemented**. A collision that AEB never saw coming is
exactly what the crash trigger exists to capture, and a rule keyed on "no target
was ever in the corridor" would refuse the clearest misses this corpus can hold.
`test_a_crash_clip_that_missed_a_close_target_still_goes` pins that.

### The straight sub-40 class is sampled, not refused

Bucketing the corpus by relative motion, speed band, corridor gap and lane gives
81 distinct scenes, and the top five cover 44% of all clips. The largest single
bucket, a co-directional in-lane lead below 40 km/h, is 160 clips on its own. It
is repetitive but **not** low value at 35.0% waste, so banning it would cost real
positives: over the survivors of the three rules above it is 136 clips carrying
66 tp and 13 fn.

`is_straight_slow()` therefore feeds `sample_keeps()` rather than
`triage_reason()`. One clip in `STRAIGHT_SAMPLE_EVERY` is sent, counting the
first as sent, so the class keeps a trickle of coverage and a regression in it
still surfaces between versions. The position counter lives in
`Settings.aeb_triage_straight_seen` rather than in the uploader, because a driver
who relaunches often would otherwise send the first clip of every session and
land far above one in ten.

### Scene classes: who caused the encounter

Added 2026-10-05 after v1.1.0 stable pushed contributions to 150-200 clips a day,
past both the server caps and a reviewer's day. The driver asked for fewer clips of
ordinary AEB braking, fewer of ego driving recklessly, and more of other drivers
cutting in or arriving at odd angles. `_classify_scene` sorts each clip into one
of three classes plus unclassified, and the uploader treats them differently.

Attribution is the core of it. A target entering ego's lane looks identical in the
ego frame whether it steered or ego did, so each vehicle's own heading change over
the 3 s before the entry decides it: the one that turned by `MOVER_DEG` while the
other held is the one that moved. Both turning together within `CURVE_REL_DEG` is
the road bending and attributes nothing; without that check every bend produced a
fake lane entry.

| Class | Rule | Upload |
|---|---|---|
| other driver | cut-in into ego's lane within 40 m, reversing, crossing, turning across, oncoming drifting in; ego at 20 km/h or more | always, outside the budget |
| ego reckless | ego at `RECKLESS_SPEED_KMH` or more, ego changing lane into under 1 s of gap, ego in the oncoming lane | 1 in 10 |
| standard | steady in-lane lead or stopped vehicle, nobody entered or turned | 1 in 4 (1 in 10 below 40 km/h, as before) |
| unclassified | everything else | sent, within the budget |

`DAILY_BUDGET` then caps what sampling lets through per local day. Crash clips are
exempt: they carry 11 of the 14 contributed misses, which is the same reason G4 was
refused above. Undecoded clips are exempt too, since triage fails open.

`RECKLESS_SPEED_KMH` is 115, not 110: the 105-110 band is the TruckersMP limiter and
held 4 misses, while every labelled clip past 115 was ignore, tp at 130+ or fp.

Replayed over the 1599 contributed clips in capture order, against the triage
before this change:

| | before | after |
|---|---|---|
| clips sent | 1237 | 768 |
| busiest day (2026-10-03) | 198 | 59 |
| fn kept | 10 / 14 | 10 / 14 |
| tp kept | 247 / 302 | 200 / 302 |
| fp kept | 104 / 118 | 82 / 118 |
| ignore kept | 398 / 667 | 285 / 667 |

The other-driver class is **not** low-waste by label: crossing scenes are still
about 79% ignore. It ships because the driver asked for that geometry, not because
the labels recommend it. Sample counters and the day count live in settings for
the same restart reason as the straight counter, and a retried clip never draws a
sample or budget slot again: it won one when first offered, and drawing again
used to refuse a retried straight clip nine times in ten.

### Fail open, unlike section 14

`SceneSummary.decoded` is False when the clip has no AEB ticks or the radar
stream will not replay, and every geometry rule is skipped in that case. Triage
is a redundancy filter, so a clip it cannot judge is offered. That is the
opposite of the consent and thumbnail gates, which fail closed on purpose: those
protect the contributor, this one only protects the reviewer's afternoon.

Definitions here mirror `tools/aeb_agent/features.py` so the shipped gate and the
offline corpus tooling agree on what a primary target is. If `_primary` or the
co-directional test drifts from that file, the measured rates above stop
describing what the gate does.

---

## 16. Replay timebase

`core/aeb/clip_timebase.py` (`replay_frames`) is where every replay gets its radar
frames: `decode_radar_stream`, `cold_start_speeds`, headless scoring, the review
tool, triage and the ACC harness. It returns copies and never mutates the clip.
`decode_radar_stream(clip, as_recorded=True)` skips both corrections below, for a
probe that needs the capture-time input.

Step counting does not build `Vehicle` objects. It unpacks position, speed and
the TMP flag from each traffic slot, with the same occupied-slot rule as
`TrafficReader._build_vehicles_from_raw` (non-zero position and quaternion).
Parked-buffer vehicles are skipped by `_pair_steps` and never override a traffic
id, so they are not decoded here. The smoothing pass still builds full vehicles.
`_VEH_HDR` has to stay in step with `_VEHICLE_OBJECT_FORMAT`.

### Legacy pairing (schema 4 and older)

Those clips carry the ego pose from the telemetry thread, up to three physics steps
older than the traffic buffer beside it (`core/radar/README.md` section 16). Replay
re-pairs them from data the clip already holds:

- **Ego steps** per frame pair: `|displacement| * 60 / speed`, with the speed read at
  the end of the step, rounded when within 0.25 of a whole number.
- **Traffic steps**: every car in one buffer moved the same whole number of steps.
  AI cars carry their speed; TMP cars do not, so their travel per step is measured
  over a +-6 frame window, first on wall time and then on the step index that pass
  produced. One AI car or two agreeing TMP cars decide the count.
- **Lag**: the running sum of traffic minus ego steps, re-anchored on its minimum
  over +-45 frames (the freshest telemetry poll lags zero) and clamped to 3. An
  uncounted pair holds the lag rather than guessing.
- Ego is advanced by the lag along the midpoint heading, with speed and yaw moved on
  their per-step rates.

Where nothing can be counted, TMP scenes with one or two cars or a stopped scene, the
recorded pairing is kept, so the worst case is the old replay.

### The simulated clock (every schema)

Live radar integrates vehicle kinematics on `simulatedTime` at the traffic step. No
clip records it, and adding a field would bump `CONSENT_VERSION`, so replay rebuilds
it: each segment's `t_wall` becomes `t0 + steps / 60` when its counts cover at least
half the frame pairs and explain its wall duration within 5 %. Synthetic test clips
that do not move in physics steps fail that check and keep `t_wall`.

### What it did to the corpus

Measured 2026-09-14 over 747 labelled clips, after the local store had been pruned
to 298 files, so the totals do not compare with earlier sections:

| | cost | FN | TP | FP | false warn | TN |
|---|---|---|---|---|---|---|
| wall clock, recorded pairing | +404.59 | 64 | 388 | 110 | 25 | 155 |
| re-pairing only | +380.31 | 62 | 389 | 111 | 24 | 155 |
| simulated clock only | +788.86 | 75 | 375 | 106 | 28 | 156 |
| **both (shipped)** | **+617.49** | 70 | 382 | 107 | 26 | 157 |

Re-pairing is a clean gain. The clock costs score, and about equally in SP (+186,
where the rebuilt clock is exact) and TMP (+199), so it is not a reconstruction
artefact: AEB's entry path was tuned against the wall clock's timing noise. It was
adopted anyway, for three measured reasons:

- **It removes phantom engagements.** `d16d0575` no longer engages at all (the
  latched-hold test replays it `as_recorded` for that reason), and 9 must-not-trigger
  clips stop braking, against 6 that start.
- **Much of the loss was labels built on noise.** The corpus is mostly
  `auto_engagement` captures, recorded because an older AEB fired, and many positive
  labels were drawn around that trigger. Where the trigger came from wall-clock noise,
  the clean clock reads as a miss.
- **Closed loop it is not later.** Against a lead braking at 4 to 10 m/s2 ahead of
  three rigs at 60 to 100 km/h and 0.8 to 2.0 s headway (108 cases, positions on
  physics steps, the `_lead_brake_sim.py` harness), the step clock engages 0.27 s
  earlier on average, worst residual gap -0.11 m against -0.15 m, and no case loses
  more than 0.25 m.

### After the 2026-09-15 relabel

Lukas re-reviewed every clip whose verdict the timebase flipped and every
slow-approach-at-speed positive (ego at 60 km/h or more, lead closing under 25 km/h),
by hand. On the restored store, 1280 labelled clips:

| | cost | FN | TP | FP | false warn | TN |
|---|---|---|---|---|---|---|
| wall clock, recorded pairing | +23.21 | 85 | 573 | 131 | 32 | 448 |
| **physics-step timebase** | **+94.12** | 89 | 567 | 126 | 34 | 451 |

The relabel took the timebase's cost from +240 to +71. What is left is real, not
labelling: the 12 positives the step clock still loses were each reviewed and kept
(`0b0bcfd8`, `280b8d64`, `5e8ac731`, `6895548c`, `72406b04`, `73490d0f`, `7a2b27df`,
`7c1e86b1`, `7e2f395c`, `a7c911a9`, `ccc7eaa4`, `dc321ac6`). Every remaining
positive is a danger AEB must brake for, however the longitudinal estimates read it;
the fix belongs in the entry path, never in the labels. The step clock also adds 21
phantom brakes or warnings (17 TMP) against 20 it removes.

Two labelling rules came out of the pass:

- **A TMP lead stall is `ignore`, never `fp`.** The lead's position freezes, reads
  0 km/h at highway speed, then snaps back (`1223f8d3`, `430f5fd0`, `9ca453d8`,
  `f54e3098`, `ef817c01`). At onset that is the same observable as a dead stop, so an
  `fp` label would teach entry to wait on real sudden stops.
- **A slow approach whose lead never braked is not a positive.** Measure it on the
  step clock: closing speed from the gap slope, lead deceleration from a fit of its
  own positions, never from AEB's decision stream.

## 17. Warning sound

`core/aeb/warning_sounds.py` holds the styles (Original, Simple, Volvo Cars, Volvo
Trucks, Scania, Tesla; a settings file that still says "Volvo style" resolves to Volvo Cars)
and `WarningPlayer` in `core/aeb/warning_player.py` plays them. The cue itself (warn
or brake, two-tick arm) is unchanged and lives in `_hmi_sound_step` in `thread.py`.

The Volvo Cars, Volvo Trucks, Scania and Tesla styles are **synthesized imitations**, never
recordings: a sampled car warning would ship third-party audio. A reference clip may be
measured to tune them, never bundled. Tesla style was measured off one on 2026-10-05: five
90 ms beeps on a 145 ms grid, 1100 Hz with a quarter-level 1165 Hz beating
against it, flat level, no overtones, a burst every second. Volvo Cars style was
fitted to the clip at 0:10 of YouTube video vY2U-dzoiEA. Its timbre is plain (1568 Hz,
the octave below at -9 dB, the octave above at -23 dB); what a first by-ear version
got wrong was the time shape, and it measured 10 to 15 dB off per tone. The fitted
model, `_render_ringing`, is a dry pip (2 ms rise, a strike 8.6x the held level dying
over 2.4 ms, 74 ms hold, 24 ms exponential fade) on shared oscillators so overlapping
fades add, plus a ring per frequency: a one-pole follower of that tone's level
(80 ms at 784 Hz, 102 ms at 1568 Hz, 14 ms at 3136 Hz) at 0.3 of it, phase-shifted
against the pip (pi at 1568 Hz). That phase is real, not a fitting artefact: the
reference dips to -55 dB right as each pip fades, where pip and ring cancel, then
holds near -33 dB through the gap, which is the reverb a listener hears. Least
squares on the per-tone envelopes of all six pips brought it to 2.0 / 2.2 / 1.3 dB
RMS per tone. Ring frequencies are rounded to whole cycles per 1.0 s period so the
loop has no phase jump, and a soft stop fades over 30 ms because the ring is still
about 35 dB under the strike where a stop lands. Tesla repeats with a 1.0 s period,
so repeats never run together.

Volvo Cars: soft third group (2026-10-07). Drivers reported two quiet retriggers after
the main warning, the last barely audible. The 2026-10-05 fit had cut the reference at
0.835 s, just before them. A second download of the same video, the full 35 s, was
measured and deleted. It shows a third group of three pips exactly one group period
(0.376 s) after the second. The levels are least-squares fits through
`_render_ringing`, so the main pips' ring is counted. They come out at 0.055, 0.102
and 0.057 of a main pip (-25, -20 and -25 dB), with 4 dB RMS error over that stretch.
The first soft pip lands in the second group's ring and hardly stands out, which is why
drivers hear two retriggers. The video cuts all sound about 90 ms into the last soft pip.
That looks like an edit, so the fit stops there and the model lets the pip ring out.
`tail_s` went from 0.751 to 0.376, so the one-shot is still 1.5 s long and ends in silence.

Volvo Cars style is `one_shot`, because the real system sounds once when it triggers
and never again during that event (Lukas, 2026-10-05). The cue can still flicker
inside one event, so a new warning needs the cue clear for `rearm_s` (1.0 s) first;
a cue that returns sooner is the same event and stays silent. Rendered from silence
with no wrap or ring warm-up, since nothing precedes it. A soft stop never cuts it.
The cost is deliberate: a long AEB brake is silent after the first 1.1 s in this
style, exactly as in the car; the brake and the popup do not depend on it.

| Style | Cycle | While the cue holds | When it ends |
|---|---|---|---|
| Original | Lukas's own recording, shipped since 1.0 | replayed 0.15 s before it ends | one extra pass |
| Simple | one 2.8 kHz beep | steady beeping | the beep in flight, then one more |
| Volvo Cars style | two groups of three struck pips, then a third group 20 to 25 dB down, ringing out | once per AEB event, never repeated | always plays out |
| Volvo Trucks style | one 0.5 s bar: four notes, a pause; braking adds a layer on top | bar after bar, at least three | the bar in flight, then one more |
| Scania style | one 0.47 s bar: four notes, high low low high, the same for warn and brake | bar after bar | the bar in flight, then one more |
| Tesla style | five beeps, then 0.275 s of silence (1.0 s period) | burst after burst | the burst in flight, then one more |

### Volvo Trucks: two layers

Measured on 2026-10-06 off a screen recording of a Volvo Trucks video that Lukas
supplied (kept local, never bundled), with his timestamps for what is warn and what is
brake. The recording has music and engine under it, and a first read took the 1.2 kHz
double pips for the warning. They are something else in the video; Lukas named the
443 Hz pulse train as the warning.

Both layers live on one **bar** of 0.50123 s (the measured period, 2.0 Hz) cut into
six slots of 83.5 ms. `Partial` is one frequency with a level per slot (dB, None for no
note) and one envelope: delay, rise, hold, fade.

- **Foundation**, slots 0 to 3, then a 167 ms pause. Each note is a 443 Hz tone held
  72 ms with a 36 ms fade, a 1744 Hz ping that starts 4 ms late, rises over 30 ms and
  fades in 19 ms, and clicks at 1317, 2195, 2641, 3083 and 3520 Hz that fade in 12 to 62
  ms. The first note is 6 to 8 dB hotter than the next three. The reference's first
  note of each event is a further 4 to 6 dB louder with a harder click; that is not
  modelled, because a loop cannot play a different first bar.
- **Brake layer**, slots 2 to 5 of the same bar: four pings at 1744 Hz. Each starts 12 ms
  before its slot, rises in 3 ms, holds 24 ms and fades in 20 ms. A 443 Hz tone holds the
  pause, from late in slot 3 until it has faded before the bar ends. Slots 0 and 1 are
  silent. The tone and the last ping still ring a little past the bar end and wrap into
  the bar's opening (about 0.026 at the end, 80 ms of tail), see the swap bars below. The recording also
  has a broadband tick near 150 ms, and smaller ones later in the bar. Those ticks do not
  repeat from bar to bar (pairwise correlation about 0 across the steady brake bars), so
  they are the truck's brakes in the video, not the warning, and they are not synthesized.

Per-partial envelopes of the synthesized bars agree with the reference to 1 to 5 dB
RMS (foundation 1.1 to 3.4). The brake ping's band envelope is about 4 dB RMS, its peaks
within about 1 dB, and the pause tone about 2 dB. The shapes are least-squares fits
(scratchpad, numpy; not shipped), floor-clamped so the recording's noise is not fitted.
Each frequency is rounded to whole cycles per bar so the loop wraps in phase.

The reference sounded at least four bars for every event; `min_cycles` is 3 by Lukas's
call (2026-10-10). Every looping style, trucks included, plays one full extra cycle after
the cue clears (`stop_extra_cycles=1`), as Original always did. A soft stop never cuts a
bar short. The bar the cue ends in completes, and the fade finishes in its pause: the pause is
only 31 ms, so a fade aimed at the middle of it ran into the next bar's first note.

The brake layer is not a second clip. A second `pygame` sound starts on the next mixer
buffer, which on Windows is long enough to put the brake beeps off the foundation's
beat. `render_with_brake` adds the layer onto the foundation's own samples, and the
player queues that bar on the same channel. While a bar plays, a change in braking
replaces the queued bar, so the swap is the bar boundary. A brake that begins during a
bar is heard from the next one.

The wrapped ring is what made a swap click: a brake bar ends mid-ring, and the bar after
it was rendered without that ring (a cut), or started with a ring that no bar had struck
(brake after plain). `_swap_kind` therefore queues a swap bar wherever braking changes:
`brake_in` (foundation plus only the layer's freshly struck notes), `plain_tail`
(foundation plus the wrapped ring, which decays on) and `tail` (the ring alone, 2 ms
fade, closes a warning that ends in braking). They are the same samples as the bars
they replace, split by `_render_layer(part=...)`, so the loop and braking-to-braking
bars are unchanged (`tests/aeb/test_warning_sounds.py`). A bar cannot fade at its own
end, because the bar after it is not known when it is queued: the ring is finished in
the next bar instead. A brake with no preceding warn starts on `brake_in`. `thread.py` passes `braking=aeb_brake`
to `start_warning` each tick the cue holds.

### Scania: one pattern

Measured on 2026-10-07 off 0:12 to 0:44 of YouTube video lEbKE8JCI6c (Euro NCAP tests of
a Scania R-series), downloaded with Lukas's OK, measured in the session scratchpad and
deleted. The clip has three warnings over music and engine noise. All three repeat one
pattern, with no change between warning and braking (Lukas: Scania has one pattern,
unlike Volvo).

The bar is 0.4714 s. Note onsets fall at 0, 95, 200 and 303 ms, measured off each note's
strike in 42 bars (within 3 ms). That grid is uneven, so the bar carries `slot_starts_s`
in place of equal slots. Every note is harmonics 1, 2, 4 and 8 of one 269.5 Hz
fundamental. Per note they measure 264 to 271, 536 to 539, 1078 to 1084 and 2140 to
2160 Hz, and the code locks them to exact multiples. Harmonic 8 is a strike that fades in
32 ms. Notes one and four lead with harmonic 4 (-18 and -23 dB, 28 ms hold, 27 ms fade).
Notes two and three lead with harmonic 2 (-25.5 dB), with harmonic 4 about 5 dB under it,
held about 65 ms. The fundamental sits 3 to 7 dB under harmonic 2 in every note. The
fourth note's harmonic 2 starts 20 ms late and holds about 100 ms, so it carries on after
the high tone and is still dying out at the loop point. A soft stop's fade lands on that
tail, and `test_every_sound_ends_quiet_where_it_can_be_cut` checks that the tail only
falls there rather than requiring silence.

**The fundamental sets the pitch.** The first version left it out. A threshold on spectral
contrast missed it because engine noise sits in that band, and Lukas heard the result as
too high. The pitch is heard at 269.5 Hz only when that tone is present, so
`test_the_scania_tone_keeps_its_low_fundamental` pins it. It shows up as a 269 Hz band
envelope that follows every note and drops back to the floor in the gaps (-31 to -35 dB
against a -43 dB floor). The 134 Hz band and the other low bands stay flat through the
pattern, so they are engine noise.

The parameters are least-squares fits to per-tone envelopes taken from the median over
those 42 bars. The synthesized bar was put through the same band filters as the reference.
Per-tone error is 0.8 dB RMS for the fundamental, 1.3 dB for harmonic 2, 2.4 dB for
harmonic 4 and 2.9 dB for the strike. What is left at harmonic 4 is a dip in the middle of
notes two and three that looks like beating in the recording; it is not modelled. In one
warning the pattern stopped after the first note of a bar, which may be an edit in the
video. The style finishes the bar in flight, like the others.

Synthesized cycles loop in the mixer (`loops=-1`) and are stopped inside the
silence that closes a cycle, so the rhythm is sample-accurate and a stop never
cuts a tone; a sleep-timed replay would jitter by the Windows clock step. All six
are built when the handler is created, because synthesis takes up to 70 ms and
`start_warning` runs on the AEB tick. Style and volume are re-read from settings
each time a warning starts from silence, never mid-warning.

A cue that returns while the last cycle plays out resumes the loop. Before
2026-10-05 the loop thread exited in that window and left the state `RUNNING`
with no thread behind it, so the returning warning made no sound.

Volume is a percent of `FULL_VOLUME` (0.8 mixer level), floored at `MIN_VOLUME_PCT`
so a typed 0 cannot silently mute a collision warning. 100%, the default, is exactly
the fixed 0.8 every warning played at before the setting existed.

Every style is matched to the original's **loudness**, not its peak: the loudest
400 ms of K-weighted signal (ITU-R BS.1770, the broadcast loudness weighting), so a
driver who switches style keeps the same level at the same volume setting.
`test_every_style_sounds_as_loud_as_the_original` holds them within 1 dB, and a
change to any style's tones or timing has to re-solve its `gain`. Volvo Trucks lands within 0.1 dB with the foundation alone and 0.9 dB with the brake
layer on top. The two layers share the scale that puts the foundation's peak at
`gain`, so braking does not change the foundation's level and the sum stays under
full scale. Scania sits 0.4 dB under the original, inside the 1 dB band. Its first
note sets the peak, about 4 dB over the other three, so `gain` 0.97 is as loud as it
goes without clipping. No limiter, for the same reason as Volvo Cars below. Volvo Cars style is the
one exception, about 4 dB under the rest by request: its strike sets the peak, so
it cannot reach the others' level without squashing the strike. A tanh limiter that
did exactly that was tried and heard as clipping. The strike was cut from the fitted
8.6 to 5.0 instead (about 3.2x the held level against the reference's 4 to 5x),
clean and still recognisable, and the level left where that lands. As a one-shot
it also carries 0.38 s of closing silence after the soft group, so its ring dies out inside the buffer
instead of being cut while still audible.

The settings panel's test button (for streamers balancing it against game audio)
drives `WarningTest`: one cue of `TEST_CUE_S` (1.0 s of warning, no brake layer)
through its own `WarningPlayer`, so the style's repeat rules apply exactly as in a
real event. The trucks brake layer is not part of the button. It plays only while
AEB is actually braking. A press while it still sounds holds the cue longer,
as a returning warning does. It never touches the AEB thread's player: that one
is soft-stopped on every idle AEB tick and would cut the test off. An idle press
builds a fresh player, because AEB teardown quits the mixer under an old one.
`busy()` counts a one-shot style's re-arm window as part of the event, so a press
during it reuses the player and stays silent, as a real event would.

---

*Source: `core/aeb/thread.py`, `core/aeb/filters.py`, `core/aeb/calibration.py`,
`core/aeb/lane_frame.py`, `core/radar/*`: LD-Tech / MonoCruise.*

