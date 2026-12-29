# Longitudinal controllers

> Set-speed PID, speed limiter, and ACC cap are children of `LongitudinalController`.
> Orchestration, mode flip, disengage, and arbitration live in `cruise_control_thread`.
> Agent invariants (CC/limiter exclusion, continuous limiter tracker, winner label,
> one mapper): root `AGENTS.md`.

## Stack

Each child `step(LongCtx)` returns `LongOutput(wanted_ms2, active)`. The orchestrator
builds `LongCtx` once per tick, runs children, and publishes `min(...)` of active bids
to telemetry for the single `AccelToPedals` instance in `sending_thread`.

| Child | Role |
|-------|------|
| `CruiseController` | Set-speed PID, target EMA, output EMA, gearshift D-freeze |
| `SpeedLimiter` | Global cap PID; continuous tracker (always `active=True` while enabled) |
| `AdaptiveCruiseController` | Wraps IIDM+CAH cap from `acc_controller.py` |

## CruiseController (`cc.py`)

Buttons, disengage, and global-limit clamp on target are orchestrator-owned. This class
owns PID state only.

- Target clamped every tick via `global_speed_limit_kmh`.
- D-term uses EMA-smoothed speed; D gain zeroed during clutch + post-release block/ramp
  (mirrors mapper gearshift machine).
- Output EMA bypassed when game throttle > 0.1 and CC wants brake.
- Integral freezes and leaks (`_HOLD_INTEGRAL_LEAK_TAU_S`) while `sending_thread.data.hold_active`
  so standstill does not wind the integrator to its clamp.
- Speed error only. Grade feed-forward is `AccelToPedals` road load, not this PID
  (see root `AGENTS.md`).
- Positive bids are capped by the acceleration envelope below, then rate-limited on
  the way up by the selected profile's jerk. Negative bids keep the plain
  `Settings.cc_accel_min_ms2` clamp and are never rate-limited.

### Coasting (`coasting.py`, Efficiency and Normal)

The truck may roll up to `coast_over_kmh` above the set speed before CC brakes: 5 km/h with
Efficiency (promised for v1.2 in GitHub discussion 25), 1 km/h with Normal (Lukas,
2026-12-29), none with Sport. There is no setting and nothing on the panel, by decision.
The first drive swung 7 over and 2 under; the fix below was confirmed in game the same day
(2026-12-29).

- CC publishes two bids. `wanted_ms2` is the bid it always had and drives the gas.
  `brake_ms2` is a higher one that holds the top speed, and only the brake follows it.
  Between them the mapper uses neither pedal (`core/sending_thread/README.md`, Coasting).
  Do not replace the pair with a "no gas above the set speed" switch: on a flat road it
  switches on and off around the set speed.
- `CoastBand` allows `0.25 x (top speed - speed)`, so the brake fades in on its own: late on
  a mild hill, from about 2 km/h over on a 5 % one. It was 0.8, which left a light brake no
  time to build. Keep it under half of `cc_kp`: steeper than CC's own slope, the brake bid
  meets the normal one a few km/h over and the band switches off mid-brake.
- The top is the lower of set speed + 5 and `global_limit_kmh` (the driver's limit and the
  road limit). A set speed at the limit gets no band, and the limiter's own bid caps the
  brake bid as well.
- A lowered set speed closes the band until the truck has slowed to it: pressing minus on
  a hill must brake as before.
- The orchestrator takes the lowest bid for the brake too, and only CC's own is raised, so
  ACC and the limiter brake as before. A bend caps the brake bid from the moment it asks for
  less than the band allows, but its braking starts from `wanted_ms2`: started from the
  higher bid, a bend seen late was braked for 0.75 s later.
- On Sport the allowance is 0, `brake_ms2` stays `None` and nothing changes.

The closed-loop hill model (`tests/longitudinal/coast_sim.py`) uses a light brake that gives
0.42 of its curve 0.8 s late, as fitted on that drive; with an ideal brake it hid the
overshoot. In it, Efficiency tops out within 0.1 km/h of +5 on 3 to 8 % and at +5.9 on 12 %,
with one brake application. Normal, whose band leaves less room, reaches +1.6 on 5 % and
+2.6 on 8 % before it settles at +1.
Enforced by `tests/longitudinal/test_coasting.py`.

## Acceleration envelope (`accel_envelope.py`)

`Settings.cc_accel_max_ms2` used to be the accel ceiling: a flat 1.0 m/s² at every
speed. With `cc_kp = 0.5` any speed error above ~8 km/h saturated it, so MonoCruise
commanded the same acceleration at 15 km/h as at 85 km/h. That is wrong at both ends,
which is what users reported: weak off the line, a shove at highway speed.

The replacement is a comfort shape per profile. `Settings.cc_accel_max_ms2` survives
as a hard rail on top, default 4.0, above every shape; the old shipped 1.0 and 2.5
are remapped to it on load, and a value a driver set to something else is left alone.

### The shape

```
a(v) = a_cruise + (a_launch - a_cruise) / (1 + (v / v_half)²)
```

Flat at rest (zero slope, so a launch does not start on a jerk step), halfway to the
cruise value at `v_half`, and smooth everywhere: there is no knee.

| Profile | a_launch | v_half | a_cruise | rise jerk | 20 km/h | 50 km/h | 85 km/h |
|---|---|---|---|---|---|---|---|
| Efficiency | 1.50 | 32 km/h | 0.35 | 1.0 m/s³ | 1.18 | 0.68 | 0.49 |
| Normal | 2.20 | 45 km/h | 0.50 | 2.0 m/s³ | 1.92 | 1.26 | 0.87 |
| Sport | none | | | none | | | |

Normal is the default. Efficiency is the same curve at 55 to 70 % of Normal at every
speed, so it feels like a gentler Normal rather than a different character.

Why this family (2026-10-19): a flat launch to a knee at 10 to 12 km/h, then a power
taper, asked Efficiency for 0.14 m/s² at 50 km/h and Normal for 0.29 at 85. The pull
was gone before the truck left town, and a highway resume crawled.
`test_the_pull_does_not_fall_away_through_town_speeds` pins the fix: no 10 km/h step
may cost more than a fifth of the pull.

Sport has no shape. The speed error is the bid, with no `cc_accel_max_ms2` rail and
no rise limit, so whenever the bid is more than the gear can do the pedal is on the
floor. That is a standing driver decision (2026-10-19): Sport is always uncapped.

`tools/accel_envelope_probe.py` prints the table, 0-50 / 0-90 times, and where a rig
model cannot deliver the request.

### No capability term

Removed 2026-10-19. The envelope used to be `min(shape, 0.95 * a_cap)`, with `a_cap`
the mapper's published `mapper_est_max_accel_ms2`. That estimate is not good enough
to cap a request with. In the 2026-10-19 mapper log it read 1.36 m/s² in 4th to 8th
gear while the truck pulled 1.0 to 1.6 on 20 to 50 % gas (the mapper's own
`StrengthScale` knew; the published estimate does not carry it), so a town pull was
held at 1.29 m/s². At 85 km/h it read 2.05 where full pedal gave 1.33, so it never
bound there. It could only hurt.

A truck that really cannot meet the shape now rails the pedal, which is what a driver
does and what Sport does on purpose. The mapper is built for that: its fast integrator
is back-calculated while the pedal is saturated, and its slow integrator does not wind
against a railed pedal.

Do not bring it back as a per-profile share either. Normal = 0.70 x capability was
costed and rejected before the estimate was even in question: a 40 t rig at 85 km/h
has 0.71 m/s² at gas=1.0, so the share commands 0.50 where railing delivers 0.71.

### ACC with no lead, or a lead far ahead

ACC's cap is min-merged with the cruise bid. With no lead it used to bid a flat
`NO_LEAD_CEILING_MS2` (1.5 m/s²), which capped every profile on an empty road: in the
2026-10-19 log Sport held exactly 1.50 to 90 km/h. Behind any tracked lead (tracker range
150 m) the IIDM law did the same thing through its free-road term, `a_max (1 - (v/v0)^δ)`
with `a_max` 1.5, even when the lead was far away and pulling away.

The orchestrator now hands CC's bid to the ACC child, which turns it into a free-road
target (`free_road_target_ms2` in `core/longitudinal/acc.py`): the bid clamped to
`[NO_LEAD_CEILING_MS2, a_max + j_onset_dead]`, 1.5 to 2.5 m/s². With no lead that target
is ACC's cap. With a lead, `core/cruise_control_thread/free_road_lift.py` raises the law
toward it while the law already grants nearly its whole free-road accel, and not at all
once the lead binds (`core/cruise_control_thread/README.md`, "Free-road lift"). Both go
through ACC's own jerk limiter and output filter. Below 1.5 nothing changed.

The 2.5 bound is load-bearing. From it, a lead that starts to bind (law near 1.4) is met
at the plain 2.5 m/s³ jerk rate, because the drop stays inside the onset chase's 1.0 m/s²
dead band. A 4.0 bound stepped the command down through the onset chase every time a car
came into range. Normal's strongest bid (2.2) is under it, so ACC never caps Normal or
Efficiency on a free road; Sport with ACC on is held at 2.5 there, which no truck exceeds
outside the lowest gears. With ACC off Sport has no ceiling at all.

Measured behind a faster lead 80 m ahead (closed loop, 3.0 m/s² truck): 0 to 40 km/h took
7.8 s on the law alone, 5.4 s on Normal and 4.8 s on Sport, with the gap above 115 m.
Closing on a slower or stopped lead from 150 m, minimum gap and peak decel were identical
with and without the lift and top speed rose by at most 0.9 km/h, because closing speed
takes the law out of the band within a second or two. The platoon sim is bit-identical
with the lift on and off, on Normal and on Sport. Enforced by
`tests/acc/test_no_lead_follow.py` and `tests/acc/test_free_road_lift.py`.

### Rise limiting

Comfort is dominated by jerk, not peak acceleration, so each comfort profile
rate-limits how fast its bid may climb. Two details are load-bearing:

- The limit is measured against `max(prev_bid, 0)`, not the raw previous bid. Against a
  raw -0.5 a bid moving to +0.3 would be held negative for several ticks and read as
  phantom braking.
- It is bypassed entirely while `gear_dashboard == 0`. Neutral has no torque path to
  the wheels, so the limit buys no comfort there, and auto-neutral decides to shift
  back to drive off this bid crossing `_AUTONEUTRAL_WANTED_ACCEL_ON_MS2` (0.25 m/s²).
  Ramping from zero in neutral delayed every launch by up to half a second.

### Why this is not in the mapper

`AccelToPedals` is a closed loop on measured acceleration
(`error_ms2 = wanted_smooth - raw_smooth`) with a fast PI and a slow integrator. Gas
inflated there is observed as excess acceleration and integrated back out within a
second or two, so it is self-cancelling. Worse, `PedalCapacityTracker` would learn the
inflated gain as truck capability. The shaping belongs to the request. ACC inherits it
for free through the orchestrator `min()`, so the measured gap law is untouched.

The envelope is never applied to `SpeedLimiter`: that controller's positive bid caps
the **user's own pedal** through the min-merge in `SendingThread`, so shaping it would
throttle a driver flooring it below the cap.

## SpeedLimiter (`limiter.py`)

Lifecycle via orchestrator; no disengage logic here. Gains: `Settings.limiter_*`.

### Continuous tracker

PID runs every tick while enabled; returns `LongOutput(wanted, True)` even below the cap
so the mapper tightens the gas pedal progressively (see `AGENTS.md`).

The one exception is a telemetry disconnect. The speed it would track is stale, so the
limiter bids nothing and resets its PID state, while the enabled flag and target stay
set so the cap is back on the first connected tick. The zeroed pedals in
`sending_thread`'s disconnected branch used to be the only defence against that stale
bid.

### D-term on low-passed speed

The D-term differentiates the same power-shaped error as the P-term, but on speed through a
0.10 s low-pass (`_KD_SPEED_SMOOTH_TAU_S`). Telemetry speed only moves at the game's ~20 Hz
physics rate while the limiter ticks at the polling rate (100 Hz), so the tick-to-tick
derivative was zero for four ticks and five times too large on the fifth, and the bid jumped
by up to 0.4 m/s² between 10 Hz log samples (2026-10-21). Gains, the overshoot boost and how
fast the cap reacts are unchanged: on a 20 Hz staircase at 0.25 m/s² the low-pass cuts the
D-term ripple from 0.23 to 0.02 m/s² with the same mean. Do not smooth the output instead: the
limiter's positive bid caps the driver's own pedal, and a slower cap lets the truck through
the limit. Enforced by `tests/longitudinal/test_limiter_d_term.py`.

### Overshoot protection

The kp term already bids strong decel for small overshoots; recovery time is mostly set
by the **floor** clamp, not gain above it. `_overshoot_floor` adds a cubic extra decel
term (`_OVERSHOOT_CUBIC_K * excess_ms³`), capped at `|accel_min|`, so overshoot protection
at most doubles the user-tuned floor. The published bid is then raised to
`_LIMITER_MAX_DECEL_MS2` (1.0 m/s²) when the floor plus cubic is deeper than that.
A limit set far below current speed eases the truck back. It does not haul it down
at the old doubled floor (2.0 at the old default, 3.0 at a saved floor of -1.5).
Do not remove the ceiling. Grade is still the mapper's feed-forward, so this cap
is extra closing rate, not the brake that holds a hill.

- **Deadband** (`_OVERSHOOT_DEADBAND_MS`, 0.15 m/s ≈ 0.5 km/h): protection contributes
  nothing until ego is past the limit by more than the deadband, so ACC can sit at the
  cap without the protection floor winning the orchestrator `min()` on every small drift.
  The cubic runs off `overshoot_ms - deadband`, keeping zero slope at the engagement
  boundary. This is not the forbidden "only when over the limit" gate on the limiter bid:
  the continuous tracker still runs and bids every tick, only the extra floor is deadbanded.
- Cubic: negligible at the engagement boundary, meaningful only for real overshoot.
  Its own term still saturates at `|accel_min|`, but the published bid stops at the ceiling.
- **Engagement gate**: cubic scales by shortfall vs external decel only, measured against
  the **full** overshoot (`overshoot_ms / _OVERSHOOT_CLEAR_S`) since the recovery target is
  the limit itself, not the deadband edge. The protection's own commanded decel is
  subtracted before comparing measured decel to that requirement. Prevents self-defeating
  leak when the protection is doing the braking.
- Asymmetric engage/leak taus (`_CUBIC_ENGAGE_TAU_S`, `_CUBIC_LEAK_TAU_S`): bias toward
  not stacking brake when the mapper or driver is already slowing ego.
- kp boost when overshooting: blended over `_OVERSHOOT_BOOST_BAND_MS` to avoid chatter at zero error.
- Measured accel for the gate: tracking differentiator on speed (`_ACCEL_TRACK_TAU_S`), shorter
  than the mapper's accel tau so external braking is seen quickly. Not `lv_accelerationX`: that
  telemetry field is lateral (truck-local right/left), not longitudinal, and reads nonzero from
  cornering alone (see root `AGENTS.md` domain invariants).

## Panic bypass (`limiter_override.py`)

A limit set lower than the driver meant has two outs. The brake ceiling above is the
passive one. The other is a pedal gesture, owned by `CruiseControlThread` because
the limiter child never sees the pedal.

Holding the gas at the floor keeps the limiter in command. That is the normal
"floor it until the cap" case, and it must not get past the limit. The bypass is
a fast stab while speed is already within `_BIND_UNDER_KMH` of the cap or over it.
How far the pedal moves is only a minimum (`_GAS_FLOOR` to `_GAS_RELEASE`). A
slow lift of any size does not qualify. The speed gates are `_QUICK_RELEASE_S`
on the way off and `_BLIP_WINDOW_S` on the way back.

1. Gas has been at `_GAS_FLOOR` for `_ARM_HOLD_S` in one press. Time on the floor
   counts on the way up, so a driver who has been pressing into the cap can stab
   as soon as it binds. A short press does not arm.
2. Gas falls through `_GAS_RELEASE` within `_QUICK_RELEASE_S` of leaving the floor.
   That interval is the speed of the lift. A roll-off drops the arm.
3. Gas is back at the floor inside `_BLIP_WINDOW_S`, and the lift lasted at least
   `_RELEASE_MIN_S` so a one-sample dip does not count.

While latched, the orchestrator publishes no CC, ACC, or limiter bid. The driver's
pedal is the only longitudinal command. AEB is untouched. Lifting off does not
end it. The latch ends only when speed falls below `_REARM_ABOVE_KMH` above the
cap, and only after the bypass has already been at least that far over, so a
stab at the cap can still pull away. The next approach needs a new stab. The rising edge emits a warning popup
at priority 2 with a short message (`PopupWindow.emit`, not the log-handler notice).

Do not treat a held floor as the bypass. That was the case this exists to refuse.

## ACC child (`acc.py`)

The ACC child takes the lowest of the following-distance, corner and red light commands. The set-speed PID stays in `CruiseController`. Inner following law:
`core/cruise_control_thread/acc_controller.py` and `core/acc/ACC_ARCHITECTURE.md`.

### Corner speed

With ACC engaged and a fresh map, `corner_speed.py` limits the speed for the
curvature of ego's lane ahead, even on an empty road. Bends faster than the
profile's limit are left to the set speed.

**Profile on a world grid.** Curvature is measured at stations every 2.5 m of
travel, numbered from ego's own odometer, so a station is the same piece of
road on every route rebuild. It is the least-squares slope of the lane's
heading over +-17.5 m of stations, then the widest reading over the next 17.5 m,
so a bend reads tight from its first metre and eases where it eases (widened
both ways it kept the bend 17.5 m past its exit and the pull out of it came
late). Headings come from the map's own segments, never from the foot segment,
which moves with ego: a grid resampled from the foot read different radii on
successive frames of the same circular bend. A half metre kink on a straight
reads as a radius of several hundred metres. A station keeps its value once the
route ahead no longer covers it fully (the first 30 m or so), and for 3 s while
a fresh map has no usable route (none, more than 3 m off the lane or 20 degrees
off its heading). A foot that jumps more than 30 m beyond the travelled
distance clears the grid.

**Corner cutting.** Drivers cut bends, and a short bend is driven on a much
wider radius than its lane. The estimate: the driver's line is the lane averaged
over the widest window (35 to 60 m) whose average stays within 0.7 m of the lane
at that station, and its curvature is the heading the lane turns over that window.
0.7 m is well under half the 2 m a 4.5 m ETS2 lane leaves beside a 2.5 m truck (Lukas,
2026-12-14 for every style, down from 0.9 m on 2026-12-01 and 1.5 m before). A station
takes the lower of that and the plain fit,
so cutting never makes a bend tighter, and it stays below the racing line with the
same swing (`R + w/2 * cot^2(turn/4)` for a swing `w`). The gain is on shallow
bends: 10 degrees of 60 m reads 201 m (147 m plain fit), 20 degrees of 60 m gets no
cut (80 m), a 10 degree kink reads its plain fit, about 100 km/h on Normal (at 0.9 m:
258 m, 100 m and 130 km/h). Bends of 30 degrees or more and
tight short ones keep the plain fit, and a long bend its own radius. Only windows that fit both ways count, so a station is
published once 30 m of lane lies beyond it: a cut that grew as more lane came into
view would brake for a bend at the horizon, then let go. The search skips
stations flatter than 600 m and costs about 0.4 ms per map tick (1 ms at a
junction with branches).

**Branches.** Every route the map cannot rule out counts: ego's route and its
`alternatives` (branches at a tip, lanes ego could equally be on). At each station
the gentlest of them sets the limit, so ACC never slows for a turn the driver may
not take, and a junction or a sibling lane never switches the planner off. Once ego
is on a turning lane on its own, that lane's limit applies. Branch stations count
only up to ego's route's last station: ego's route reaches 200 m, a branch 200 m
from its tip (up to 250 m), and past the route's end only the branches voted, so
every junction whose side roads all bend there braked for a bend straight on
never had (2026-12-09).

**Limits and plan.** The cornering style (`cc_corner_style`, `corner_style.py`, its
own dropdown under the ACC checkbox) sets the lateral accel bends are driven at
(Bus 1.7, Slow 4.6, Normal 5.5, Sport 6.3 m/s^2, on the cut line, listed slowest first) and the
planned brake into them (`brake_share` of `cc_accel_min_ms2`: 50, 60, 80, 100 %). Slow is the
Efficiency acceleration profile's bend values under the name that fits the dropdown; a saved
"Efficiency" still loads as Slow.
The plan brakes into every limit at that decel and climbs out of it at the
acceleration profile's comfort accel (0.5 to 1.5 m/s^2), so between bends it speeds up
and brakes late, the way a driver does.

**Cornering style is not the acceleration style** (Lukas, 2026-12-14). The two bend
values come from `cc_corner_style` and never from `cc_accel_profile`; the climb out of a
bend stays on the acceleration profile because that is the accel ego will actually have.
`with_corner_style` swaps only those two fields on the profile, so a style equal to the
acceleration style plans bit-identically to before the dropdown, and a config without the
key starts on its acceleration style (nobody's bends changed). Bus is for the Coaches DLC,
whose passengers react to lateral and braking force. SCS publishes no limit (preview blog,
2026) and the DLC's G-force indicator shows one in game: 1.7 m/s^2 is Lukas's own value
(2026-12-14), not read from the game. On the winding test road a Bus at 80 km/h holds
1.69 m/s^2 and brakes up to 1.15 m/s^2 (1.75 at 90 km/h); a bend seen late still gets
the constant decel that meets it (above), up to twice the cruise decel. At the 0.7 m cut a
10 degree kink reads 147 m, which a Bus takes at 57 km/h.

**Command.** The demand follows the plan: the constant accel that meets it at
every point of a 2 s preview, measured from 0.5 s ahead for brake response,
with points within 1 s of travel (7.5 m at least) sharing that distance so a
small excess near ego cannot stab the brake. Two rules sit on top:

- A pull between bends starts only if the plan lets ego run 1.5 m/s faster for
  6 s of travel without first peaking short of that and falling back; otherwise
  ego holds its speed. Once started it runs until the plan brakes. On a winding
  road the plan rises and falls by a metre a second every curvature wave, and
  following it pulled and braked on each one.
- A bend seen too late for the plan (ego already above it) gets the constant
  decel that still meets every limit, `(v_limit^2 - v^2) / (2 d)`, no more: one
  firm brake instead of a hard stab that eases off. It can reach twice the
  configured cruise decel (2 m/s^2 by default).

The first planner switched between "ahead" and "here" targets, and every
switch stepped the target and swung the throttle; the second followed only the
constant-decel line, which held speed on short straights between bends.

`CornerCommand` turns the demand into a cap: a 0.3 s low-pass and a 1.2 m/s^3
jerk limit on entry, and a release toward the cruise bid at the same jerk limit.
That includes losing the map: with no snapshot or a stale one the grid is cleared
at once, but the brake is let go over about a second, never in one tick (the old
planner dropped up to 2 m/s^2 of brake in one tick each time a junction or a map
gap reset it). A tick with dt 0 holds both the planner and the command: on
release builds `time.monotonic()` steps in 15.6 ms, so above about 64 Hz such
ticks are routine, and resetting on them dropped the brake the same way. Traffic
braking still takes the lower command on the same tick.

`tests/longitudinal/test_corner_speed.py` drives closed loops through winding,
tightening and jittered roads and pins the jerk limit and the number of command
swings; do not trade those for speed. The jittered road (0.2 m of map noise) allows 6 swings,
raised from 4 with the 0.7 m cut (Lukas, 2026-12-14): the count is seed-sensitive and the
0.9 m cut already gave 6 on half the seeds. Their lateral accel is measured on the
cut line, and the cut is pinned between the plain radius and the racing line.

### Red lights

`red_light.py` stops ACC for ego's own traffic light (Lukas, 2026-12-29: always on with ACC, no setting and no config
key, whatever the panel's countdown says; confirmed in game 2026-12-29). It is the only code that drives the truck and
may read `traffic_light_thread` (`tests/test_traffic_light.py`); AEB never does. It only lowers ACC's bid, never
raises it, and without a matched light the bid is bit-identical. Which light is ego's: `core/traffic_light/README.md`.

**The stop.** The need is the constant decel that puts the bumper 3 m short of the junction lane's start, where the
light stands. The gas fades out as the need nears 1 m/s^2 and the brake then holds the need. The distance ignores the
0.6 s a light brake takes to build, and past 1 m/s^2 the brake is asked for 1.5 times the excess: without both, the
truck of the 2026-12 log (a light brake gives 42 %, 0.8 s late) ended every stop at 2 m/s^2 or past the line. The last
10 m at walking pace never pull: following the need there crept up to the line on the gas and braked again.

**Timing.** A red that ends before ego can be there is ignored. One that ends a little later is met at the constant
decel that reaches the line as it turns green, started early (0.3 m/s^2), so ego rolls through. A green, its yellow
included, that ends before ego is there is a red. Once braking for one, ego must be able to make it by 15 % more to
let go.

**Too late.** A need above 1.9 m/s^2 at the first look is left to the driver: no brake at all, rather than one that
ends in the junction. A stop under way may use up to 3 m/s^2.

**Losing the light.** A light that is no longer matched is kept 1 s on ego's own odometry, then the brake lets go at
the corner command's jerk limit. Under 3 m/s in the last 10 m a red is kept to its end instead.

**Going again.** At rest within 10 m of a red, ACC holds a bid of 0 until the light is not red and the driver taps the
gas, set/+ or start: ACC cannot see everything that crosses a junction. The hold outlives a pause, CC off and a lost
light, so the truck never sets off on its own; moving faster than 1 m/s ends it. Behind a vehicle the standstill hold
owns the stop, and ego follows it as before.

**The driver.** Gas while it brakes means "drive on": that light is ignored until it has been out of sight for 5 s.

Closed loop: `tests/longitudinal/light_sim.py`, the coasting truck in front of one light. On the recorded drive of
2026-12-29 it brakes for the four reds ego stopped at, for none of the five greens ego drove through, and for one
light on the road ahead that ego turned off before.
