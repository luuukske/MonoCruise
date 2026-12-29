# Cruise control orchestrator

> ACC in-lane tracking: `core/acc/README.md`. IIDM+CAH formulas: `core/acc/ACC_ARCHITECTURE.md`.
> Longitudinal children: `core/longitudinal/README.md`. Root `AGENTS.md` for CC/limiter
> mutual exclusion, disengage scope, user gas override, and mapper arbitration.

## Thread responsibilities

Each tick: snapshot telemetry and pedal, run CC button FSM and ACC gap FSM, build `LongCtx`,
handle mode-flip PID reset, CC-only disengage, dispatch by `Settings.cc_mode`, publish
`wanted_accel_ms2` and `active_controller` for `sending_thread` and UI.

CC-only disengage: raw/game brake thresholds (threshold for raw can be set to zero in settings),
retarder, motor brake, park/reverse, disarm-on-stop, crash speed drop.
The game-brake test is `gameBrake` more than 0.2 above the highest pedal MonoCruise
sent in the last 0.5 s (`core/sending_thread/README.md`): the game's reading lags, so
a shorter window read ACC's or AEB's own fast brake release as an in-game brake.
Neutral does not disengage: positive CC/ACC bids are clamped to 0 while
`gear_dashboard == 0`, with a popup after 2 s continuous N. Skip the clamp while
`auto_neutral_holding` so auto-neutral can see the launch bid and shift to drive.
Limiter path never sees these.

The published command has a companion, `commanded_brake_accel_ms2`: equal to it except while
CC coasts (Efficiency), when it is the higher bid the brake follows
(`core/longitudinal/README.md`, Coasting).

User OPD gas override (cruise mode, limiter active): latch excludes CC/ACC bids so the
limiter caps the user pedal until gas releases or ego falls below CC target minus margin.

Panic bypass of the limiter (`core/longitudinal/limiter_override.py`): a fast
stab while already at the cap drops CC, ACC, and limiter bids together. The pedal
only has to move a small minimum; a slow lift does not count. A held floor does
not either. The latch ends only once speed drops below 5 km/h above the cap,
after it has been at least that far over.
Engage emits a priority-2 warning with a short message.

## Button presses (`press_counter.py`)

Short presses fire per press **counted**, not per press **observed**. This thread
samples `main_pedal_thread`'s published button level on its own clock, and both
run at `max(Settings.polling_rate, 10)`. At 10 Hz that is a 100 ms tick, so a tap
can begin and end entirely between two samples and be lost. Measured in the wild:
6 of 22 rapid taps dropped, while slow presses were never affected.

Counting has to happen where the edges are actually visible. `button_device_thread`
(100 Hz, drains every HID report) and `keyboard_thread` (OS hook, no polling)
each publish their own press counts; `resolve_press_count()` in
`core/input_bindings.py` reads them. `main_pedal_thread` consumes those deltas
into `cc_button_press_counts`, seeded at zero for all five bindings so a consumer
baselining on first sight cannot swallow the first press, and falls back to its
own edge detection only for joystick bindings, which have no source counter.
Counting in the pedal thread alone was not enough: it polls at the same 10 Hz and
missed the tap before its own counter ever saw it. `PressCounter.take_short`
returns how many counted presses still owe an action, excluding one still in
progress (it may yet become a long press). A long press calls `consume_one` so the
same press never also fires a short action.

Long presses still come from the level, since they need continuous hold. Only the
short-press path is count-driven.

Presses counted while input is gated are **discarded**, never queued: `discard()`
runs whenever telemetry is disconnected, the game is paused, the pedal device is
lost, the buttons are unassigned, or park/reverse blocks increase. Without that,
unpausing would replay a burst of speed changes at once.

`main_pedal_thread` also latches each press for `_BUTTON_MIN_HOLD_S`, which keeps
the level representative for anything reading it; correctness no longer depends on
that latch.

## Set-speed units

ETS2 steps and shows integer km/h. ATS (`Settings.last_game == 2`) steps and shows
integer mph. The number on `CruiseController` stays km/h either way: an ATS step
converts with the international mile, 1 mph = 1.609344 km/h, and the PID still
turns that into m/s with `/ 3.6`. ACC and AEB are not part of this conversion.
They already consume m/s.

The mph grid stays inside the existing 30 to 130 km/h set-speed clamp, so the
lowest ATS set speed is 19 mph and the highest is 80 mph. The global limiter box
is 38 to 80 mph, the same 60 to 130 km/h range the ETS2 box uses. A limit saved
earlier as km/h is shown as the nearest mph and is not rewritten until the driver
edits the box. A step that does not change the displayed number leaves the stored
km/h alone, so a target set in ETS2 is not nudged just by pressing a blocked step.

## Road speed limit (`road_limit.py`)

The SDK publishes the posted limit of the road under the truck (`speedLimit`, m/s,
0 where there is none). Two independent options in the cruise control settings
use it:

- **Limit to road speed limit** (`autospeedlimit_variable`): the global limit
  becomes the lower of the driver's box and the posted limit. It is applied at
  runtime through `CruiseController.global_limit_kmh`, which every former reader
  of `global_speed_limit_kmh` now uses: the set-speed clamp, both limiter
  branches and the ATS button grid. The setting itself is never written. The
  first version saved each posted limit into it and cleared it on switch-off,
  which erased the driver's own limit. The clamp stays destructive, like the
  global limit: with only this option on, leaving a 50 zone keeps the set speed
  at 50.
- **Set speed follows road limit** (`autospeedtarget_variable`): each new posted
  limit becomes the set speed (the limiter cap in Speed limiter mode), on the
  driver's unit grid and under the global limit. It fires on a change only, so a
  button adjustment survives until the next sign, including a brief flicker
  through "no limit". A road with no posted limit keeps the set speed: disabling
  CC there dropped ACC mid-follow without a word.

The SDK value is a 32-bit float, so `int(v * 3.6)` reads 80 as 79 and 130 as
129. `road_limit_kmh` rounds in the driver's unit, which also puts ATS limits on
whole mph.

## ACC gap buttons (`acc_distance.py`)

One button assigned cycles the level and wraps; two assigned step and clamp, and
are suppressed while both are held. Same count-driven short press as above.

`Settings.acc_gap_level` has two writers: these buttons and the "Following
distance" dropdown in the settings panel. Both bindings are optional, so the
dropdown is the only way to reach the setting without spare hardware. It is
shown only while `acc_enabled` is on, and revealed from the BETA confirm
callback rather than the toggle, so declining the prompt does not leave the row
behind. The panel re-reads the level on its binding poll, or a press made while
the drawer is open would leave the dropdown showing a stale level.

Level labels carry their headway (`_GAP_LEVEL_LABELS` in the panel) and the
level is parsed back out of the display text, so the level must stay the first
digit in the label. Headway per level is `T_HEADWAY_BY_LEVEL_S`; see
`core/acc/ACC_ARCHITECTURE.md` §14 for the values and their open provenance.

## Adaptive cruise (`acc_controller.py`)

Publishes an upper bound on commanded accel (m/s²). Orchestrator uses `min(speed_pid, cap)`.

The gap law itself (`iidm`, `cah`, `acc_blend`, `level_gain`, `comfort_gain`,
`lead_law`) lives in `idm_cah.py` as pure functions of a gap plus an `ACConfig`.
`acc_controller.py` keeps everything stateful: smoothing, the chain, the overlays,
anticipation, blinker arbitration. `_lead_law` is a thin delegate.

### Gap-error shaping

How eager the loop is comes from the **wanted** gap, not the current one: `level_gain`
is 1.0 at level 2 by construction and flat with distance (1.24 / 1.00 / 0.85 / 0.70 at
80 km/h). Keying it on the current gap was tried first and made a close setting go
slack behind a far-off lead. On top of that, `w_close` adds firmness once ego is
genuinely close in absolute terms, and `w_open` relieves braking for a lead opening
the gap, but only at or beyond the wanted gap: inside it the relief fades back out, so
a close vehicle pulling away keeps the full close-range gain. Acceleration is scaled
upward only, so a far setting is never throttled by its own smoothness. Where CAH
demands deceleration the result is floored at `max(a_acc, a_cah)`, so relief can hand
back comfort margin but never the glide-to-stop rate.

Approaching a **stopped** vehicle used to flatline near -2 m/s² and then hand the stop
to the TTC overlay at -6.55 unfiltered, because `cah()` reported zero for a stationary
lead (both sides of its branch test are zero there, and the branch it picked is 0/0).
Full derivation and the measured before/after: `core/acc/ACC_ARCHITECTURE.md` §8.2 and
§8.4.

### Anticipation and chain tuning

Multi-lead anticipation (`anticipation.py`, a pure function of the chain) weights pairwise
time gaps (cosine ramp `ANT_GAP_FULL_S` to `ANT_GAP_ZERO_S`), multiplies down the chain, and
EMA-filters the total delta (`ANT_TAU_S`). It adds prediction and nothing else: the virtual
lead is differenced against the law on the unmodified immediate lead, never `a_base`, the
anticipated command never sets `is_emergency`, and anticipation alone brakes no harder than
`ANT_BRAKE_FLOOR_MS2` (-3.0). The first two were phantom full-brake paths; see
`core/acc/ACC_ARCHITECTURE.md` §9.3, §9.7, and §9.8 for what was measured and rejected.
Unconfirmed it only lifts off (§9.13): to `ANT_LIFT_FLOOR_MS2` (-0.3) until the immediate
lead slows, a member beyond brakes firmly, or one needs firm braking at its own gap.
Score confidence ramps (`ANT_SCORE_MIN` to `ANT_SCORE_FULL`); per-vehicle confidence EMA
is fast up / slow down. Primary-lead ghost hold (`PRIMARY_GHOST_HOLD_S`) fades braking
when the immediate lead vanishes. Accel-side lift (`ANT_KV`, `ANT_KA`, TTC ramp) fades when
decel anticipation binds. Stationary immediate lead disables anticipation (speed ramp
`ANT_LEAD_MOVING_MIN_MS` to `ANT_LEAD_MOVING_FULL_MS`).

### Brake onset

A law that reaches `max_decel_ms2` is no longer an emergency: it goes through the
jerk limiter, which chases a law more than `J_ONSET_DEAD_MS2` below the command
with `J_ONSET_TAU_S`. Only the emergency band and the TTC overlay still step to
full brake in one tick. The old snap is what TruckersMP drivers felt as a stomp;
measurements and the two related ideas that were not shipped are in
`core/acc/ACC_ARCHITECTURE.md` §13.2 and §13.3.

### Brake release and landing

The brake lets go toward the law at every speed (`J_RELEASE_TAU_S`); only the
lost-lead path and the standstill hold keep the plain jerk rate. What keeps
heavy traffic from feeling eager is on the gas side: for `GAS_PACE_S` after a
brake the cap climbs above zero at `J_GAS_PACE_MS3`, faded out through the
launch band. `brake_landing.BrakeLanding` then stops the immediate-lead law
braking past the lead once the lead's smoothed speed is flat, counting the
speed the truck still sheds while the brake lets go. It comes in once the truck
brakes past 0.5 m/s² and stays until the truck brakes less than 0.15 with nothing
left to ease; a lead still slowing is landed on where its speed will be 0.5 s on.
Rationale, guards and measurements: `core/acc/ACC_ARCHITECTURE.md` §13.1 and §13.4.

Before landing, `approach_profile.approach_band` keeps the immediate-lead law near
the constant decel that meets a slower or stopped lead: at least that need, and
no more than 1.15 times it plus 0.2 m/s² until the approach turns critical. The
law on its own held speed toward a stopped vehicle, then braked firmly, or at
close settings braked far over the need and crawled in. §13.5.

After that, `approach_profile.brake_follow_limit` may ease the immediate-lead
command by at most 1 m/s² when ego is already closing and the brake has run past
both the lead's deceleration and the constant deceleration that would meet its
speed. It stays out when the gap is closing much faster than those speeds (the
picture is late, and easing it made a hard stop late), when the gap is short in
time, and in the last few metres. `follow_share` 0 disables it. It acts only on a
lead braking harder than 0.3 m/s², fully from 0.6. It used to act on any accel
below zero, and the smoothed accel trails off just below zero for seconds after a
brake: the limit kept easing the law toward `s0` instead of the wanted gap, and
after a short slowdown ego settled at 0.7 to 0.8 of its wanted gap.

Those two fades turned an up-to-1 m/s² easing on over 0.3 m/s² of lead braking
and 1 m/s of closing, so a lead braking at 0.5 got 0.74 m/s² less braking than one
braking at 0.3 (30 m, closing 2 m/s, level 3), and closing faster on a braking
lead got up to 0.5 less. With `monotone=True` (the controller's call) the limit
never eases past the least it gives the same lead braking less or closing less,
sampled at `FOLLOW_EDGE_SAMPLES` states from each gate's start (0.3 m/s², 0.5 m/s)
up to the current one (`_edge_cap`; the gate's start alone left 0.13 m/s² inside
the closing fade at 0.8 of the wanted gap). A harder-braking or faster-closing
lead never gets less braking, to within 0.02 m/s² over the level 2 and 3 maps
(`test_a_lead_braking_harder_never_gets_less_braking`,
`test_closing_faster_never_gets_less_braking`). It costs the convoy's desync
snap 0.02 m/s² of peak brake (2.03 to 2.05, baseline raised with Lukas's
approval, 2026-11-20): the old notch eased that brake part-way up its ramp.

### Blinker arbitration

Tracker publishes `indicated_lead`, `blinker_b_eff` and `blinker_committed`
separately from `leads[]`. This controller applies R5–R8 (freer-lane pass in two
stages, tighter-lane min, hysteresis, TTC floor). Anticipation still reads
`leads[]` only. Candidacy and the intent model: `core/acc/README.md` §5.

**Anticipation stops once ego is leaving the lane** (`BlinkerArbiter.leaving_lane`:
stage 2, committed, or the post-collapse release hold). `leads[]` is then the lane
being left. Gating it on stage 2 alone was not enough: behind a slow platoon,
anticipation holds ego back far enough that the immediate-lead law already allows
the pass, so the arbiter never leaves `lane` and the platoon kept braking a
committed overtake (measured 2026-10-08 with five leads at `ANT_KV` 0.8: about
-1.15 m/s² held through the change, stage 2 after 3.2 s at 45 m and never at 35 m;
with the gate the command reaches +1.0 m/s² 0.6 to 0.8 s after commit). Stage 1
(blinking, not yet moving over) keeps anticipating. The immediate lead, the
overlays and AEB are untouched, so a committed change still brakes for the
vehicle actually ahead. Pinned by `test_committed_change_lets_go_of_the_lane_ahead`.

**The indicated lead carries no collision authority.** `_pick_indicated_lead`
publishes only vehicles that are *not* in ego's corridor, so by construction
there is no collision path from ego's front to one. `_indicated_accel` therefore
bounds its demand at `-b_comfort` and the indicated-only path never runs
`_safety_overlays` and never returns `is_emergency`.

It used to do all three. A vehicle in the next lane could return
`emergency_decel_ms2` (-8.0) or `max_decel_ms2` (-6.55) with the emergency flag
set, and that flag is precisely what bypasses `_jerk_limit` and `_output_filter`,
so the command stepped there in a single tick. Combined with the one-sided R4
window (`core/acc/README.md` §5) it fired while ego was mid-overtake alongside a
slower vehicle: measured -6.55 m/s² unfiltered for a car 2 m off ego's front
bumper in the adjacent lane, with ego's own lane clear and asking for +1.21.
Unfiltered full brake for a vehicle ego cannot hit is its own rear-end risk for
whoever is behind ego. If merging behind a candidate needs more than comfort
braking, the merge is not happening and lane policy should own the tick; the
bound means the driver feels "not helping you in there" instead of a slam.
`leads[]` and AEB remain the collision backstop for the moment ego's body
actually enters the lane, and both keep full authority.

Stage 2 (`pass`) releases the lane being left rather than taking a min against
it. How much is released is `release_fraction`, ramped on whether the gap the
old lead still holds is realistic: full authority below `BLINKER_RELEASE_TTC_MIN_S`
or the speed-scaled gap floor, none above the full marks. So a committed overtake
with room lifts the cap entirely, and one that runs out of room gets the old lead
back proportionally, before `_safety_overlays` (TTC 1.5 s) has to catch it.

**The release outlives `b_eff`.** R11 collapses the blinker scalar on merge
completion, but the vehicle ego just left is still published for as long as its
score takes to decay (release p90 1.06 s). Ending the release at the collapse put
that vehicle back in full command for exactly that window, and since ego had been
accelerating under the release it was now closing faster than before, so the lane
law demanded a brake. Measured as a **-2.2 m/s² step** in the command, felt from
the seat as a brake tap just as ego clears the old lane, which is what
`test_no_blip_across_the_whole_collapse_window` pins.

`released_vid` therefore latches the vacated vehicle during stage 2 and keeps
releasing it after `b_eff` is gone, until it leaves the chain, another vehicle
becomes the primary, or `BLINKER_RELEASE_HOLD_S` (2.0 s) expires. The target is
`_chain_tail_accel`, the command the chain would give with that vehicle removed,
which is what "let it go" means once there is no indicated lane left to aim at.
Two guards keep the hold honest: it only latches once `lane_offset_m` has reached
`BLINKER_RELEASE_HOLD_MIN_M` (2.0 m), so an aborted lane change never carries a
release past its intent, and `release_fraction` is still evaluated every frame, so
closing on the vacated vehicle hands authority straight back.

Two bugs made stage 2 unreachable and are fixed here:

- **The ghost fade in `arbitrate` was dead code.** It branched on `ghost_age_s`,
  which is non-`None` only when `_ghost_vid == primary.vid`; but
  `_apply_primary_ghost` runs first and clears `_ghost_vid` whenever it is in the
  chain, and the primary always is. So the fade never ran and the two ghost
  mechanisms overwrote each other every frame. The blinker path no longer touches
  `_ghost_vid`; it suppresses the ghost while committed and nothing else.
- **`mode_mono` was stamped every frame**, including frames where the mode did
  not change, so `now - mode_mono` was one frame time and the `BLINKER_HYST_S`
  dwell test always passed. The hysteresis was permanent rather than 0.4 s:
  `soften`/`pass` could never fall back to `lane`, and `pass` could never yield
  to a tighter indicated lane. `_set_mode` stamps only on a real change.

### Braking authority vs tracker confidence

The tracker publishes leads at `score > 0`; this controller only starts trusting
one at `score > ANT_SCORE_MIN` (0.5). Everything in that gap used to receive full
braking authority anyway, because the TTC overlay ran on `chain_raw[0]` before the
confidence blend. Measured on the clip corpus, 22.9 % of overlay trips came from a
lead below the confidence floor and 8.2 % from one at exactly zero confidence,
nearly all of them stationary vehicles at 6 to 24 m. The least certain leads were
getting the most violent response.

`ANT_SCORE_MIN` is the **only** knob measured to change latch time: it was
lowered from 1.0 to 0.5 for lock p50 0.99 -> 0.81 s and cut-in lock 1.26 -> 1.10 s.
Loosening any of the road-model smoothing left latch time bit-identical (see
`core/acc/README.md` §9 rejected table). The floor also gates the TTC overlay
below, so lowering it buys reaction time at the cost of some braking exposure:
hard-brake trips on stopped vehicles rose 147 -> 154 on the clip corpus, which is
an upper bound because that count includes legitimate stopped traffic. Do not
lower it further; at 0.25 the median gained 0.02 s while cut-in latch got worse.

Two rules now:

- The **TTC overlay** (`ttc_hard_s` to `max_decel_ms2`) requires
  `_score_conf(...) > 0`. Below that the lead still goes through the normal
  IIDM+CAH law with the confidence blend, so it decelerates, just not at full
  authority. The **close-range emergency overlay** (`d_emergency_m`) stays
  ungated: at that distance certainty is irrelevant.
- Low confidence may **soften braking, never invert it**. With a single-lead
  chain the blend's alternative is `NO_LEAD_CEILING_MS2` (+1.5 m/s²), so a
  zero-confidence lead used to blend all the way to full acceleration toward the
  very target the lead law wanted to brake for. When the pre-blend lead law is
  negative the blended command is now clamped at 0, i.e. coast at worst.

Enforced by `tests/acc/test_overlay_confidence_gate.py`.

### Standstill hold

`standstill_hold.py` pins the cap at zero while ego is stopped behind a close
lead, and releases it on the gap law's wanted accel (0.25 m/s², the hold FSM's
launch bid), not on the lead's speed. The lead's `acc_speed` is latched at 0
until it holds 0.6 m/s for 0.5 s, so the old speed test launched only once the
lead was doing ~1.35 m/s; the law sees the gap and `a_lead` about 0.6 s sooner.
The engage-time margin, the no-bid-at-rest rule and the snap from a positive
cap each fix a measured failure: rationale and numbers in
`core/acc/ACC_ARCHITECTURE.md` §10.1. Enforced by `tests/acc/test_standstill_hold.py`.

### Pulling away

`pull_away.py`, below 4 m/s only. `LeadMotion` measures the immediate lead's
speed from its own displacement (gap plus ego odometer), which sees a crawl
`acc_speed` still latches at 0; the smoothed lead takes that speed while
`acc_speed` is under 0.8 m/s. `pace_lift` raises the law toward the lead's pace
and gives a launch bid at rest, where IIDM cannot see lead speed at all. Both
the command and the standstill hold's wanted accel go through it. It only ever
raises a law, never inside 75 % of the wanted gap, and never touches the raw lead
the safety overlays read. Rationale and convoy measurements:
`core/acc/ACC_ARCHITECTURE.md` §10.2. Enforced by `tests/acc/test_pull_away.py`
and the `slow_pull_away` and `creep` runs in `tests/acc/test_platoon.py`.

While ACC's bid is the command and it follows a lead it measures moving, the
thread publishes `commanded_crawl_follow` beside the command, so the hold FSM
does not read steady speed keeping under 2 km/h as a stop (§10.3).

### Lead gear shifts

`shift_debt.py`. A TruckersMP truck pulling away stalls for about a second at
each upshift, and ACC used to lift off for every stall and then stall again at
its own upshift. While the immediate lead stalls off a steady pull, the law sees
its pull held and the speed it lost credited back, and ego's own stall repays
the credit. Only the smoothed lead the law reads changes; the raw lead the
overlays read, anticipation and the standstill hold do not. Braking, a lead
under 3 m/s, a weak pull, or a slower vehicle ahead of the lead turn it off.
`shift_hold_s = 0` restores the old law. Rationale, real-clip numbers and convoy
measurements: `core/acc/ACC_ARCHITECTURE.md` §9.11. Enforced by
`tests/acc/test_shift_debt.py`.

Ego's own upshift is the other half (`shift_debt.OwnShiftHold`, §9.12). While
ego's drive is cut the law kept climbing, as the lead pulled away and ego lost
speed. The gas followed it, and the truck kicked when the clutch closed. A cut
is ego's accel falling away under a command that still asks for the pull. Until
the drive is back, the command may not rise above its value at the cut. After
that it climbs back to the law at 1 m/s³. It only holds rises, so braking and
lower commands pass straight through. `own_shift_hold_s = 0` switches it off.

### Lead-loss grace

Brief empty-chain ticks reuse the last chain for `LEAD_LOSS_GRACE_S` so IIDM state does not
step between brake command and `NO_LEAD_CEILING_MS2`.

### No-lead path

Ceiling routed through the same jerk and output filter as real commands so `_prev_cmd_ms2`
stays continuous (see ACC architecture §15). The orchestrator hands CC's bid to the ACC
child, which passes a free-road target (the bid, between `NO_LEAD_CEILING_MS2` 1.5 and one
onset dead band above `a_max`, 2.5); with no lead that target is the ceiling, so ACC no
longer caps the acceleration profile on an empty road. Without a target (every probe and
tool calling `accel_cap_ms2` with one argument) the ceiling is the old 1.5. Rationale:
`core/longitudinal/README.md`, "ACC with no lead, or a lead far ahead".

### Free-road lift

`free_road_lift.py`, applied to the command just before the jerk limiter. A far lead gets
about IIDM's free-road accel `a_max (1 - (v/v0)^δ)` from the law, so every tracked lead out
to 150 m used to cap the driver's profile near 1.5 m/s². The command is raised toward the
free-road target by a weight that is a smoothstep on `law / a_free`: 0 at or below 0.88,
1 at 0.98. At gap level 3 from 30 km/h behind an equal-speed lead that is 0.60 at 30 m,
0.91 at 60 m and 0.97 at 100 m.

- It never lowers the law, never touches an emergency output, and below 0.88 the command
  is bit-identical to the law (pinned on randomly sampled binding states by
  `tests/acc/test_free_road_lift.py`). Close following, approach, landing, standstill,
  pull-away, anticipation and the overlays all sit below the band.
- It is stateless on purpose: the weight falls the same tick the law starts to bind.
  Far-lead law noise is small (about 0.01 of ratio per 1 m/s of lead speed error), so the
  command moves by under 0.1 m/s² for it.
- Do not lower the 0.88 edge to make ACC livelier in traffic: at 10 km/h it is what keeps a
  lead 30 m ahead (3x the wanted gap) on the plain law.

### ACC debug log (`acc_debug.py`)

With `debug` on in `config.json`, `acc_debug.csv` at the project root gets a row at 20 Hz
while ACC has a lead, plus a 2 s tail. It answers "which term braked here" from a drive:

- what the law saw: the raw lead (gap, speed, accel, score) and the smoothed one (plus the
  slower feedforward accel and confidence), the second chain member, ego speed and accel;
- the law's terms on the smoothed lead: IIDM, CAH, their blend, the lead-brake feedforward,
  the accel nudge, the whole `lead_law`, then the pull-away lift and approach band
  (`banded_law`, unslewed) and the monotone follow limit;
- the stateful stages: the band's slewed pull, landing engaged and its gap excess,
  anticipation's delta, standstill hold, blinker leaving the lane;
- the outputs: the command before free-road lift (`law_out_ms2`, from
  `AdaptiveCruiseController.debug_raw`), after it, after the jerk limiter, and the cap;
- `need_ms2`, the constant decel that meets the lead's current speed at the wanted gap,
  and `gap_ratio`, `ttc_s`, `closing_ms`;
- anticipation: the third chain member, the member asking the most braking (index,
  weight, gap, speed, accel, its own law), the virtual lead's offsets, and §9.13's
  confirmation and floor. The second member is usually the lead's own tractor.

The law terms are recomputed statelessly from the smoothed lead, so they leave out shift
debt's change to the lead the law reads (the stateful columns and `law_out_ms2` carry it).
No vehicle or player id is written: a new immediate lead is the `lead_changed` flag. Rows go
through `DebugCsvSink` (`core/sending_thread/README.md`, no disk I/O on a control loop) and
the row is only built when one is due, so the cruise loop pays nothing between rows.
`tests/acc/test_acc_debug.py`.
