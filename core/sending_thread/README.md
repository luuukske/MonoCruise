# Sending thread and pedal I/O

> Maps commanded accel to game pedals via shared memory (`SCSController`).
> Longitudinal arbitration in `cruise_control_thread`; agent rules in root `AGENTS.md`.

## Sending thread (`thread.py`)

Opens SCS controls, runs `AccelToPedals`, hold FSM, pedal capacity learning, optional
visualization bar, hazard toggling, AEB decel assist, auto-neutral, creep compensation,
and commander merge (CC/ACC/limiter/AEB/user). Publishes `aforward` / `abackward` on
`SendingThreadData` as the **logical** pedals (what the mapper and viz use). The value
written to `SCSController.abackward` is remapped by live `g_brake_intensity` as the
last step before send, except AEB and `em_stop` which keep the full brake axis.
See **Brake intensity** below.

## Hazards

`hazards_variable` gates every automatic press. Pedal loss turns hazards on
on the rising edge and leaves them on. So does a hard brake on the pedal
actually sent to the game, at the driver's slam floor (0.8), above 10 km/h
like the driver slam itself: a stomp at rest is a hold, not an emergency,
and holding it does not arm the lamps once the truck rolls. That check sits
after the user-override merge, so an ACC brake the driver has overridden
never lights the lamps. Braking-intensity compensation is applied after this
check and does not change the floor.

`autodisable_hazards` turns them off from those same sent pedals: gas at the
autodisable floor (0.60), brake clear, above 12 km/h. The lamps do not go
off just because the hard brake ended; they wait for accelerator.

## AccelToPedals (`accel_to_pedals.py`)

Single mapper instance for the process. Converts wanted m/s² to gas/brake with smoothing,
leaky integral, road-load feed-forward, adaptive full-pedal accel/brake estimates,
gearshift integrator freeze, and tuning CSV rows when high-demand estimates underperform.

- Road load is gravity along grade plus rolling resistance and aero. Pitch comes from
  telemetry `rotationY` as a normalized full-circle float, converted by
  `_road_grade_from_norm`. Rolling coefficient is `mapper_rolling_resistance`.
  Grade uses a slow EMA for pitch noise; a large grade error blends toward a
  short tau with `1-exp(-(err/ref)^2)` so a real hill still tracks. Rolling and
  aero stay slower. Slope compensation stays in this mapper, not the cruise PID.
  A positive accel bid is never mapped to brake by gravity (downhill launch).
  Positive `slow_integral` leftover from a climb bleeds off when already
  accelerating with no accel bid, so it cannot keep FF on gas over a crest.
- Coasting (`coast_pedals.py`): `brake_wanted_ms2` is a second, higher bid for the brake
  alone (`core/longitudinal/README.md`, Coasting). Gas when the bid plus road load asks for
  pull, brake when the higher one asks for less than the truck's own roll, otherwise both
  pedals are exactly 0. In between there is no tracking error, so nothing winds up. With no
  pedal the truck rolls 0.4 to 0.5 m/s² better than the road load says (5102 log ticks), so
  after 0.8 s without pedals the slow integral moves to the measured roll; without that the
  brake comes in late. That roll is what the low-speed gas map (`gas_deadband`) also takes
  off, so when gas takes over, the slow integral gets it back; counted twice, gas started 2
  km/h under the set speed (2026-12-29). While the brake holds the top, an extra integral
  (`_BRAKE_KI`) makes up for a light brake giving 40 to 80 % of its curve; without it the
  truck ran to 7 over. AEB and the hold FSM switch it off for the tick. A brake bid at or
  below the bid leaves the mapper bit-identical.
- Adaptive accel/brake estimates learn from load-compensated accel (`raw + road_load`),
  so a slope cannot bias the learned full-pedal capability.
- Fast-trim anti-windup: while the gas pedal is railed and the truck is still short of
  the bid, the fast integrator is held. It used to be back-calculated to the rail, which
  for a bid above capability meant cancelling the excess and pinning it at -1.5 m/s²; the
  pedal then sagged once the bid came back into range and unwound at 0.25 m/s² per
  second. A closed-loop run of the real mapper (40 t, 50 to 75 km/h) finished 2 to 3 s
  sooner with the hold. With the truck over-delivering at the rail, and on the brake
  side, the back-calculation is unchanged. Sport bids far above capability on purpose
  and the CC envelope no longer stops at 0.95 x the estimate, so this path is common now
  (`core/longitudinal/README.md`). Enforced by `tests/test_mapper_rail_hold.py`.
- Also holds the shared telemetry mass-estimate helper that `telemetry_thread` uses.

### Launch governor (`launch_governor.py`)

At a launch the game's automatic clutch slips from rest to somewhere between 5 and 20 km/h,
and `game_clutch` reads pressed the whole time. `_gearshift_factor` treats that as a
gearshift: it freezes the measured accel at its value when the clutch opened and stops the
fast trim integrating. The pedal during a launch was therefore pure feedforward,
`(wanted + road_load) / capacity`, and that feedforward is wrong at a launch:

- Fitted over 62 logged slip launches (September 2026, mostly 17 t): accel = 0.25 +
  2.75 x throttle (0.3 s dead time) - 0.68 x g sin(grade). The learned per-gear capacity
  the feedforward divides by read anywhere from 1.2 to 4.0 on those same launches, so it
  does not predict the launch.
- Road load includes `mapper_rolling_resistance` x g (0.69 m/s2), a coast fit a slipping
  clutch never sees, and the idle creep the game adds is only counted in gear 1.
- 2026-09-28, 5% grade, capacity 1.31: ACC asked for +0.3 to +0.4 m/s2, gas went to 1.0,
  the truck did about 2 m/s2, ACC braked, and it repeated every 4.5 s. That is the
  "lurching" launch behind slow traffic. Across recent launches the truck overshot the bid
  1.2 to 1.8x at a 1.5 bid and 3 to 6x at small bids.

The governor caps the mapper's gas while that lasts. It arms when the clutch is pressed
below 1.5 m/s in a forward gear with CC/ACC commanding, never in limiter mode or under
AEB. It is a PI servo in pedal units on the live accel (`raw_smooth_live`), with gains
divided by `gain_scale` because launch gain falls with mass: kp 0.30, ki 0.40 while the
truck is short of the bid and 0.80 while it is ahead. On the rising edge of a launch bid
the cap starts no lower than the pedal that holds the grade, so a hill start never waits
for the integrator. Once the clutch has closed and the gearshift ramp has run out (or
above 7 m/s) the cap opens at 1.0/s, and the governor goes idle on the first tick it no
longer binds, so handing back is bumpless. In `accel_to_pedals_debug.csv` it shows as
`gas_cmd` below `effort`.

Closed loop, the real mapper against the fitted plant (a reduced copy is in
`tests/test_mapper_launch_governor.py`). Peak accel while the clutch slips, and t90, the
time to 90% of the bid after it starts ramping:

| case | peak before | peak after | t90 before / after |
|---|---|---|---|
| bid 0.35, 5% grade, capacity 1.31 (the 09-28 rig) | 2.49 (7.1x) | 1.21 (3.5x) | n/a |
| bid 0.35, flat, capacity 3.0 | 0.93 (2.7x) | 0.40 (1.1x) | n/a |
| bid 0.8, flat | 1.46 (1.8x) | 0.85 (1.1x) | 0.56 / 0.84 s |
| bid 1.5, flat | 2.29 (1.5x) | 1.54 (1.0x) | 0.82 / 1.08 s |
| bid 0.8, 8% grade | 2.46 (3.1x) | 1.48 (1.8x) | 0.16 / 0.56 s |
| 10 t, bid 1.5, flat | 3.93 (2.6x) | 1.50 (1.0x) | 0.64 / 1.12 s |
| 40 t, bid 1.0, 3% grade | 1.05 (1.0x) | 1.03 (1.0x) | 0.80 / 0.90 s |

The truck reaches the bid 0.1 to 0.5 s later, because before it got there by overshooting.
Hills still overshoot: the holding pedal comes from the same learned capacity, which
under-reads at a launch, and it stays because a hill start must not stall.

Rules:

- Ceiling only. It never raises gas above what the mapper computed;
  `test_governor_only_lowers_gas` pins it.
- Never in limiter mode, where the mapper's gas caps the driver's own pedal, or under AEB.
- It starts from the gas actually sent, and while it binds the rate limiter's memory is held
  at the cap. In neutral the mapper keeps its gas trajectory running so gas returns at once
  when a gear engages. With auto neutral that trajectory had already reached 1.0 by the
  time drive engaged, and the first tick in gear stepped straight there.
- Do not fix this by un-freezing the measured accel during the slip instead. The freeze is
  there for gearshifts, and the fast trim's P and D cannot undo a feedforward at twice the
  truth before the loop delay lets them see it.
- Retune against the plant fit, not by feel. The loop delay is roughly half a second (plant
  dead time plus the measurement's tracking differentiator), and `KI_RISE` sets the phase
  margin against it: about 1 rad/s crossover and 55 degrees at the fitted gain.

## Low-speed strength (`strength_scale.py`)

A pull below about 12 m/s measures roughly twice the slope the gas map is dividing by, including in the anchor gear. At cruise speed the same map is close. The persisted learner never sees the pull: the pedal and the accel are both moving, so every settle gate stays shut, the feedforward stays hot, and the fast trim chops the pedal off once the surge shows up in the 0.30 s differentiator.

`StrengthScale` is not that learner. While the clutch is closed, the pedal has been steady, and speed is under 12 m/s, a pull that outruns the model raises one scale (rise about 0.3 s, ceiling 2.6). A sag, a shift, or gear 1 below 3 m/s does not move it. The scale multiplies capacity fully below 8 m/s and fades to 1 by 20 m/s, so a town pull does not leave the highway pedal short. It can fall back toward 1 over about 8 s when a real low-speed sample says the truck is no longer that strong. Until the scale is actually above 1 the pedal is still `demand / capacity`. Once it is up, the pedal uses `(demand - offset) / slope` so the corrected full-pedal number is not divided through the origin.

## Pedal capacity (`pedal_capacity.py`)

Always-on brake decel and gas gain learning (replaces legacy brake efficiency tracker).

**Brake**: `update_brake` every tick; accept samples only when pedal and decel settle,
and only from a **hard hold**: a firm press (tune pedal at least 0.5, or a sent pedal of at
least 0.9 on a slider too low to reach that) held for `BRAKE_HOLD_MIN_S` (1.3 s). See
**Taps do not teach** below.
Candidate inverts the fitted brake curve; pedal³ weighting; a sample moves the estimate
at the same rate whether the stop was harder or softer than the current figure. Road load
canceled before sampling. Fast EMA during
deep settled AEB braking. Candidates reject above `_BRAKE_CANDIDATE_MAX_FRACTION` (1.35) of
the load baseline. The pedal is the value written to the game, read back into tune units
with `effective_brake_pedal` (the inverse of the cruise remap) so a slider change is not
learned as truck weakness. See **Brake intensity**.

**Gas**: `update_accel` every tick that the pedal is above zero, learning the zero-pedal
offset, the shape-function anchor and the per-gear ratio. Same acceptance discipline as the
brake side, and for the same reason.

### Taps do not teach

Replayed over 4 days of `brake_debug.csv` (2026-10-04 to 10-07), firm holds shorter than
1.3 s were 3% of the accepted brake samples and **56% of the scale's total movement**: the
AEB rate is 0.30 per tick at full pedal, so the two or three settled ticks a tap produces
became the estimate. Their candidates also spread wider (p10 0.86 against 0.93 for longer
holds). Light braking (5013 samples) read a median 0.67 of the model against 1.05 for firm
holds, the same bias that split off `aeb_scale`, and dragged the scale down slowly.

So `update_brake` only learns once a firm press has been held `BRAKE_HOLD_MIN_S`, measured
on the 0.10 s smoothed pedal: a 0.1 s dither does not end a hold, a real ease-off does.
The same replay (from 1.00, at the log's 20 Hz) ends at 1.00, the ceiling, instead of 0.95. `aeb_scale`
inherits the gate through `last_settled_brake_sample`, and `FullPedalRun` uses the same
length (see **Full-pedal credit**). Cost: the mapper's scale now only moves on hard stops,
so a driver who never brakes hard keeps the model (or what was persisted); the fast PI
absorbs the light-pedal residual. Do not shorten the hold to buy samples.

### Dry roads only, and per second

On 2026-11-20 Lukas drove in heavy snow (traction plugin wetness 0.76, the SDK surface still
`road`). Full-pedal stops there delivered 4 to 6 m/s2 against about 11 dry, every one grip
limited, and the AEB stops among them read 0.24 to 0.4 of the model. `brake_scale` went 0.87 ->
0.35 within that drive. On the dry road the next day the mapper believed 4.7 m/s2 against a real
11 to 12 (AEB's dry slams measured that), sent about 3x the pedal and let the fast trim pull it
back: ACC brake onsets peaked at 1.24x the asked decel (median, p90 1.62x) against 0.96x (p90 1.20x)
before. No firm hold that day, so nothing could teach it back.

- `update_brake` takes the sending thread's `wet_road` (`is_wet` on the plugin's wetness, the
  gate AEB's learners already had) and learns nothing then (gate `wet`). Grip caps a wet stop, not
  the brakes, and below the grip limit the same pedal brakes the same, so the dry scale is the
  right one for the mapper. Replaying the brake log of 2026-11-20/21 from 0.87: 0.37 without the
  gate, 0.87 with it. Without the plugin the wetness is unknown and nothing changes, so a snowy
  drive still teaches the scale down there.
- Wheel slip does not separate a grip-limited stop from a brake-limited one: the worst wheel's
  slip on firm dry braking is a median 0.6 to 0.75 (one wheel locking or chattering), about what
  the snowy stops showed, and dry accepted samples with slip above 0.3 read 1.12 of the model.
  Do not gate on it without a better measure (the share of locked wheels over a window, as the
  traction plugin's README suggests).
- The alphas now count per `_BRAKE_ALPHA_DT_S` (0.033 s, the cadence the tests run at) of
  accepted samples, not per call. Per call, the 100 Hz loop learned over 3x faster per second of
  braking than the tests and the 20 Hz log replays ever showed. At 30 Hz every step is the same as
  before; live it is about 3x slower. It does not stop a run of wet stops on its own (the replay
  above is at the new rate); the wet gate does.

### The pedal model is affine, not a line through the origin

`candidate = accel / pedal` is only a capability estimate if zero pedal means zero accel. It
does not. At gas 0 in gear the sim still drives the truck, measured at **+0.50 m/s2, flat**
across 10-55 t and 5-35 m/s over 4021 `sample_kind="coast"` rows, and flat over the length of
a coast episode (+0.540 at 0 s, +0.485 at 5 s), so it is physics and not differentiator lag.
An independent affine fit of the accepted samples per gear and mass bucket puts the intercept
at **0.51-0.76 in every bucket**, agreeing with the coast number.

Dividing an affine signal by the pedal makes the answer blow up as the pedal shrinks. Replayed
over 1.3 M rows of `accel_to_pedals_debug.csv`, the estimate walked from **9.36 m/s2 at pedal
0.05-0.10 down to 1.17 at full pedal**: an 8x spread that is a function of pedal position and
nothing else. It is one-directional, so it never averages out.

The gates did not catch it because they were never looking for it. Of the samples that passed
every gate, **75.9% were taken at constant speed and 13.3% while the truck was slowing down**,
carrying 39.8% and 10.0% of the pedal-cubed weight. `_WEIGHT_POWER` suppresses them but there
are too many for that to be enough.

Three changes close it:

- **Band split.** Below `_ACCEL_OFFSET_MAX_PEDAL` (0.25) the offset dominates, so that band
  fits the intercept and never touches the slope. Above `_ACCEL_SLOPE_MIN_PEDAL` (0.35) the
  slope dominates. Between them neither term is separable, so neither is learned. The offset
  band is additionally skipped whenever the modelled slope contribution already exceeds the
  offset, which is what keeps low gears (slope 5+ m/s2) out of the intercept fit.
- **Authority gate.** A slope sample must still carry `_ACCEL_MIN_AUTHORITY_MS2` (0.10),
  `_ACCEL_MIN_AUTHORITY_FRAC` (0.25) of the measurement and, since 2026-10-20,
  `_ACCEL_MIN_AUTHORITY_ROAD_FRAC` (0.5) of the road load that was added back, once the offset
  is removed. This is what keeps a constant-speed reading out of an acceleration-capability
  estimate. Each sample's log residual is also clamped at `_ACCEL_RESIDUAL_MAX` (0.15). The
  road term exists because the road-load model's error lands on the authority whole: a 10 t
  truck holding 100 km/h needs gas 0.15-0.5, so its authority sat at 0.1-0.3 m/s2 against
  0.4-1.1 of modelled load. Dividing by it read the truck as
  2.5x weaker within a second (estimate 2.37 -> 0.89 m/s2, anchor 2.56 -> 0.59 in one burst),
  the gas map turned 2.5x too steep, and CC and the limiter pumped the pedal 0 to 0.5 at about
  1 Hz. A flat absolute floor of 0.30 replayed almost as well but stopped a heavy truck's
  settled weak pull from teaching (`test_a_depressed_sample_would_have_dropped_the_anchor_without_the_gates`),
  which is why the floor scales with road load instead. Re-measure with
  `tools/capacity_learner_replay.py <date>`, which feeds the log into `update_accel` at the
  live 100 Hz. Enforced by `tests/test_accel_capacity_cruise.py` and
  `tests/test_pedal_capacity_guards.py`.
- **Candidate rejection restored.** The per-candidate bound existed as
  `_clamp(candidate, _ACCEL_GAIN_MIN_MS2, _ACCEL_GAIN_MAX_MS2)` until commit `e151848`
  replaced the per-gear dict with the shape function; the bounds were renamed to
  `_ACCEL_ANCHOR_*` and re-applied to the anchor only. The sample-level guard is back, tested
  in the shape function's own units against the implied anchor.

`_ACCEL_ANCHOR_MIN/MAX_MS2` are 0.2 and 7.5 rather than 0.5 and 8.0 because the anchor is the
pedal **slope** now; full-pedal capability is `offset + slope`, so the old bounds move down by
the offset. `accel_gain_for_gear` returns that sum, scaling the offset by `weight_factor` so
the mapper's own division returns it whole: the offset is mass-independent, the slope is not.

### The anchor and ratio walked their degenerate direction

`log_ratio += lr_ratio * x * residual` carries the lever arm `x = _ANCHOR_GEAR - gear`, which
reaches -8 in top gear, while the anchor update does not. One top-gear sample therefore moved
the ratio 8x further than the anchor. With the gear distribution as lopsided as it is (gear 14
is 100 k of ~400 k accepted samples at 17 t against 842 at gear 1) the pair is only identified
along one direction, and the unnormalized step slid it along the other. Replayed over the full
log the ratio hit both rails repeatedly. Normalizing that step by `1 + x^2` fixes the lever arm
without touching the anchor rate the gear-shift replay tuned; the ratio then stays inside
1.05-1.33 over the same replay.

Replaying the fixed learner over the same 1.3 M rows, the offset converges to **0.509**,
independently reproducing the 0.504 measured from coast. Top gear at 17 t reads **1.029 m/s2**
against a measured **1.02**; before the fix the persisted state gave **0.203** against the same
truth, which is why a bid over 0.2 m/s2 floored the throttle.

### Gas learning rate is per second

Until 2026-10-21 the anchor, ratio and offset moved by a fixed alpha per call: 0.08 x pedal³
for the anchor, doubled when the sample read weaker than the estimate. At the 100 Hz loop
that is a time constant of about 0.06 s, so the gas map was whatever the last half second
of settled pedal said. The 0.15 residual clamp bounds one step, not a reading that persists.

On 2026-10-21, with the cruise-noise and mass-law fixes already live, a 10.5 t truck's anchor
went 1.75 -> 0.69 -> 0.38 in about two minutes. It fell while the driver had the pedal (a
limiter bypass at 100-105 km/h, then manual driving), which `accel_to_pedals_debug.csv` does
not record because it only logs while the mapper commands; replaying the rows it did record
kept the anchor at 1.79. The map turned about 2.5x too steep and the limiter pumped the gas
0 -> 0.44 at about 1 Hz at a steady 100 km/h. A synthetic floored pedal reading 40 % of the
model halved the anchor in 0.75 s.

Each step is now `rate x pedal³ x dt`, dt the time since the previous call (capped at
0.05 s), so learning speed no longer depends on the loop rate: `_ACCEL_ANCHOR_RATE_PER_S` 0.5
at full pedal, ratio and offset 0.125, the same 4:1 split the alphas had. Gas no longer uses
`_UNDERPERFORM_MULT`: an estimate that is too low is the one that steepens the map and pumps;
one that is too high only makes the gas lazy, and the fast trim covers it. Replayed over the
October mapper log at 100 Hz:

| rate | time inside a >25 % fall within 60 s | worst 60 s fall | pull measured / believed, median |
|---|---|---|---|
| per call (old) | 15.4 % | x0.25 | 1.02 |
| 1.0 / s | 3.3 % | x0.29 | 1.08 |
| **0.5 / s** | **1.7 %** | **x0.46** | **1.10** |
| 0.25 / s | 0.5 % | x0.59 | 1.13 |

The pull error rises because a fast learner re-fits each pull while it happens and so
predicts pulls well by construction; a slow one settles between pulls and cruise, which one
anchor cannot both fit. 0.5 was taken because every existing learner test passes at it
unchanged; 0.25 is the next step if the map still drifts. Cost: a truck that really differs
needs about 10 s of settled full-pedal pulls to move the map 2x (30 s at 70 % pedal), and
the fast trim carries the difference meanwhile. Why the driver's own pulls read weak at
100+ km/h is not known yet; `gas_learn_debug.csv` (see **Debug logs**) records them. Do not go
back to per-call alphas. Enforced by `tests/test_accel_capacity_cruise.py`.

### Gas capacity and mass

The anchor is one number shared by every rig, normalized to 20 t by `weight_factor`: learning
multiplies a candidate by it and the mapper divides the estimate by it. So `weight_factor` alone
decides what a trailer change does to the gas map before a single sample is learned at the new
mass. Since 2026-10-21 it is `(mass / 20 t) ^ 0.85`, clamped to 0.40-4.0 (about 7-100 t), times
1.02 with a trailer.

**Why it changed.** Until then it was a straight line in tonnes (`1 + 0.27 * (t - 20) / 12.7`,
clamped 0.55-1.85), an effective exponent of ~0.45. Between 10.5 t and 40.8 t it moved 1.84x
where the truck moves 3-4x. On 2026-10-20 Lukas unhooked a 40.8 t load: gear 9 delivered
~2.7 m/s2 on 55 % gas against an estimate of 1.66, the gas map was 2-3x too steep, and CC and the
limiter pumped the pedal at about 1 Hz, the same symptom as the cruise collapse above. The
1.85 ceiling also sat at 37 t, so every heavier rig read as 37 t.

**How 0.85 was measured.** Full-throttle pulls (gas at least 0.85 for 0.5 s, clutch closed for
0.8 s, gear held 1.5 s, grade under 0.08 rad, accel over 0.2 m/s2), slope taken as
`(accel + road load - 0.5) / gas`, binned by gear and by 2 m/s of speed so engine speed is matched,
17 t against 25, 31 and 41 t on the same 14-speed tractor, 2026-09-28 to 10-20 (10-03 excluded, a
12-speed truck). 59 matched cells give a weighted median exponent of **0.85**, mean 0.86, most
cells 0.75-0.95, with no trend between the 25, 31 and 41 t bands (0.92, 0.84, 0.87). A
power-per-mass check (`mass * authority * speed` at full throttle) stays at 510-650 kW from 17 to
41 t, which also says close to 1/mass. Physics says 1.0 for a pure force over mass; the shortfall
is most likely mass the road-load model treats as fixed (driveline inertia, aero as a force).
Fitting without the speed match reads 0.6-0.9, because a heavier truck sits lower in each gear.

`tools/capacity_learner_replay.py <month> --bands` adds a transfer check: the error on pulls
taken after a mass change of over 1.4x, before the anchor has learned at the new mass. Over
2026-08 to 10-20 (measured / believed, median):

| law | after going heavier | after going lighter |
|-----|--------------------:|--------------------:|
| linear (old, `--legacy-mass-law`) | 0.86 | 1.23 |
| mass^1.0 | 1.13 | 0.95 |
| **mass^0.85** | **1.04** | **1.02** |

Either error direction pumps the gas in one of the two transitions, under-reading after the
change makes the map steep, so the exponent that balances both is the one to want. October on its
own is worse for every law (heavier, old / 1.0 / 0.85: 1.33 / 1.99 / 1.75): its "heavier" pulls are mostly launches
in gears 4-8 right after an anchor that was learned on a bobtail in a yard, where the shape
function's gear extrapolation and the dirt surface both read low. That is not a mass-law error.

**Not validated: the bobtail end.** Settled full-throttle pulls under 12 t are a few dozen, mostly
in a yard on dirt (rolling resistance the road-load model does not have) or at motorway speed
(where an aero force the model under-counts weighs most on a light truck). They read weaker
than any exponent predicts, so 10 t sits on the extrapolation. A bobtail-versus-loaded drive on
flat tarmac, same tractor, steady pulls in gears 8-12 and steady 80-100 km/h cruise, would settle
it.

**Migration.** An anchor persisted before 2026-10-21 was normalized under the linear law, so
read under the new one it moves every rig but 20 t (capability +37 % at 10.5 t, +7 % at 17 t,
-21 % at 41 t). `pedal_capacity_accel_mass_model` (2) marks the law the anchor is in. An older one is
re-expressed once, at the first `update_accel` with a mass over 3 t, by
`weight_factor / legacy_weight_factor` at that mass, and written with the new version at once: the
rig the driver starts on keeps exactly the gas map it had, and every other rig moves to the new
law. Every capacity save carries the version, so a later start never migrates twice.

**No per-load state and no faster relearn on a mass change.** With the law right the anchor is
already right at the new mass, and a load-keyed anchor would split the samples that a light rig
gets few of (bobtail pulls are under 1 % of the log). What is still shared across rigs that should
not be is the truck: a second tractor with another engine teaches the same anchor.

### Gear ratios from the SDK (`gear_shape.py`)

The SDK publishes every forward gear's ratio and the axle ratio (`gearRatiosForward`,
`gearDifferential`; the telemetry thread passes them on as `gear_ratios_forward` and
`gear_differential`). The gas shape uses them: the pedal slope in a gear is
`anchor x (R / 4.0)^k`, R its gear x axle ratio, the anchor quoted at a total ratio of 4.0, and
`k` starts at 1.0, a wheel force that goes through the ratio. Only the anchor, `k` and the
zero-gas offset are learned; the old per-gear step is not used while ratios are known.

**Why.** On 2026-11-20 Lukas swapped the FH's 14-speed for a 6-speed (4.70 / 2.21 / 1.53 / 1.00 /
0.76 / 0.67, axle 3.91). One learned step per gear (1.18 by the next day, clamped to 1.05 to
1.45) cannot fit steps of 2.13 / 1.44 / 1.53 / 1.32 / 1.13, and its slow lever-normalized rate
gives gears 1 to 3 about a twentieth of the anchor's learning rate. On the next, dry drive, gears
1 to 3 read 1.4 to 2x the believed pull and ACC launches in gear 1 overshot to 4.5-6 m/s2. Pull
per unit of ratio (settled pulls, gas 0.35 and up, 1000 to 1900 rpm) held 1.2 to 1.9 from gear 1
to 6 on that dry road; believed against measured, gear 1 to 6:

| | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| measured (m/s2 per gas, real units, 17 t) | 3.97 | 3.27 | 3.22 | 1.46 | 1.04 | 0.98 |
| learned gear-number shape | 2.77 | 2.32 | 1.57 | 1.34 | 1.12 | 0.97 |
| ratio shape, k = 1, migrated anchor | 6.9 | 3.25 | 2.25 | 1.47 | 1.12 | 0.98 |

Gear 3 still reads high (the low-speed strength scale covers part of it at 12 m/s) and gear 1
reads low against the ratio: the median mixes the build-up after the clutch closes, while the
overshooting launches did 5 to 6 m/s2. Over-reading only makes gas lazy and the fast trim covers it;
under-reading is what overshoots and pumps. Whether `k` is 1 on a 12- or 14-speed is not
measured (no ratios were logged before 2026-11-21); the old fit on the 14-speed sat at its 1.05
floor, which hints below 1, so `k` stays learned within 0.4 to 1.3. `gas_learn_debug.csv`
carries `gear_ratio` and `accel_ratio_exp` from now on.

**Why learning stays.** The ratios fix the shape across gears, not the truck's strength: the SDK
has no engine torque (a 1.5 to 2x spread between engines), no zero-gas drive (the 0.5 to 0.9
offset) and nothing on the mass law's error. A fixed map wrong by 2x is what pumped CC and the
limiter at 1 Hz in October.

**Snow.** The same snowy drive read full-pedal pulls in gears 1 and 2 at a quarter to a half of the
dry road's per unit of ratio (the wheels spun), so `update_accel` skips a wet road like the brake
learners (gate `wet`, the traction plugin's wetness; unknown without it).

**Migration and fallback.** An anchor persisted before (`pedal_capacity_accel_gear_model` 0) was
quoted at gear 6. The first time ratios arrive it is re-quoted so that the current truck's gear 6
(its top gear if it has fewer) keeps exactly the slope it had, `k` starts at 1.0, and the model
version is written at once, so it happens once. Ratios that are missing, zero or not finite are
ignored and the last good set is kept; with none ever seen the gear-number shape runs exactly as
before (`tools/capacity_learner_replay.py` still replays that way: the old logs have no ratios).

### Gear-shift poisoning (the post-shift pedal step)

For a long time CC/ACC stepped the gas pedal up about 5-10% for a few seconds after every
gear change, at unchanged demand. Repeated fixes to the mapper's clutch freeze, blend ramp
and capacity glide never removed it, because the fault was never in `accel_to_pedals.py`.

Measured over 36 h of debug logs, 1602 clean steady-demand upshifts:

- The driveline takes about **1.5 s** to restore torque. True accel goes to about
  **-0.7 m/s²** during the shift and stays below its pre-shift level for seconds after.
- The old gear-dwell gate was **0.30 s**, so it opened while accel was still deeply
  depressed. **60%** of ticks in the 0.3-2.0 s recovery window passed every remaining gate,
  because the gas pedal ramps slowly enough during recovery to read as settled.
- Those samples carry pedal³ weight of **0.514 against 0.329** in steady cruise (the pedal is
  high exactly then), and `_UNDERPERFORM_MULT` doubles the rate again because a recovery
  sample is by definition below expectation.
- So the tracker attributed the torque interruption to the truck being weak, dropped the
  anchor, and `gas = combined / max_a_use` rose. That is the pedal step.

Two gates close it, and both are needed. Replaying the real learner over the same 36 h:
today 3.433, dwell alone 3.910, settle gate alone 4.111, **both 4.778**, against a reference
of 4.708 built from pristine samples only. Both together land within 1.5% of that reference.

- `_GEAR_DWELL_S` **1.50 s**, sized on the measured recovery rather than the differentiator
  glitch it originally guarded. `_LOW_GEAR_DWELL_S` stays shorter (0.30 s) so brief low-gear
  holds during a launch can still learn; the settle gate covers them.
- An **accel-settled gate** mirroring the decel-settled gate: the accel signal itself has to
  have stopped moving, not just the pedal. A call-stream gap restarts both windows, which is
  what handles a shift through neutral (gas is cut to zero there, so `update_accel` stops
  being called and the window must not straddle the hole).

The candidate is a window mean on both sides for the same reason the brake side is.

Consequence to expect on first drive after this: the persisted anchor is currently poisoned
low, so it re-learns upward over tens of minutes rather than jumping. Steady-state gas will
fall as it does (the replay predicts roughly 28%), and `fast_i`, which sat permanently at
-0.2 to -0.5 absorbing the over-generous feedforward, should relax toward zero.

**What is learned is `brake_scale`, a dimensionless correction on the baseline, not an
absolute m/s².** Capacity is a property of the rig, and the rig changes the moment you back
under a trailer: braked axles roughly double while the EMA carries the old number. At the
shipped rate an absolute scalar needs hours of *accepted* samples to catch up, and accepted
samples are ~0.07% of ticks, so in practice it never does. Measured live: 44 recorded
engagements read `max_brake_ms2` 8.90 on an 18-wheel 24 t double whose baseline is 13.89,
10.53 on a 12-wheel single against 12.58, and 9.54 on a bobtail against 10.22 — the error
tracks rig size, because it is the rig change the estimator cannot follow. `update_brake`
now re-resolves `scale × baseline_brake_ms2(wheels, mass)` every tick, so a trailer hookup
lands in the same tick and only the correction is carried across.

The bounds are asymmetric on purpose:

- `_BRAKE_SCALE_MIN` 0.35 — a genuinely weak rig (wet grip, worn brakes, fade) must be
  believable all the way down. AEB planning against capability the truck no longer has is
  what hits things.
- `_BRAKE_SCALE_MAX` **1.00** — the learner may correct the model down but never up.
  Over-reading raises the entry bar, so AEB engages at a gap sized for a stop it cannot
  make; the stop simulation collides from about 1.10× truth. This replaces the old
  `_BRAKE_CEILING_NOMINAL_MULT` workaround, which allowed ~19.5 m/s².

**Why the ceiling is one-sided.** The room for an upward correction is already spent by the
model. Probed 2026-08-12 on one double with cargo as the only variable:

| rig | probe (peak-A) | model | model/probe |
|-----|---------------:|------:|------------:|
| double, empty, 24.3 t | 15.10 | 13.91 | 0.92 |
| double, 16 t cargo, 40.5 t | 11.37 | 11.87 | **1.04** |

The over-prediction on the loaded rig is not a fitting accident: refitting the power law
over all six measured points, or any subset, still runs 3.8-4.5% high there, and the two
controlled cargo-only pairs disagree on the mass exponent (0.31 from 24→54 t, 0.555 from
24.3→40.5 t). On top of a model already 4% high, a ceiling of 1.02 collides at 80-120 km/h
under p90 brake lag; 1.05 collides at every speed.

The mechanism a one-sided ceiling blocks is a **carry-over, the same class as the bug that
motivated this rewrite**: `brake_scale` is global but the model's error is not. Learning
1.05 on the empty double, where the model is 8% low and samples honestly say 1.08, then
hooking cargo applies it to a model already 4% high. Raising the ceiling needs the mass
exponent resolved first, which needs a probe at a third cargo mass.

The residual risk is baseline error rather than estimator drift, and the baseline is fitted
to one user's rigs.

A brake sample moves the estimate at `_UNDERPERFORM_MULT` (2.0) whether it is above or
below the current figure. It used to rise at half that rate, which settled the estimate
4-10% under the samples and made the cruise pedal harder than the commanded stop. A
weaker stop still drops it at that same rate, down to `_BRAKE_SCALE_MIN`. The ceiling
stays 1.00: AEB plans with this number, and believing more brake than the model engages
late. Gas learning still applies the 2.0 only when the sample is below the estimate.

**The brake baseline is braked axles vs mass** (`baseline_brake_ms2`), fitted as
`70.8 * wheels^0.52 * mass^-0.31`. It must never divide by `weight_factor`: that is the
*acceleration* model, where more mass means less accel. Measured on full-pedal stops:

| rig | wheels | mass | measured | fitted | 1/mass model |
|-----|-------:|-----:|---------:|-------:|-------------:|
| bobtail | 6 | 10.5 t | 10.14 | 10.20 | 9.48 |
| single trailer | 12 | 17.0 t | 12.70 | 12.58 | 11.93 |
| double, empty | 18 | 24.0 t | 13.90 | 13.96 | 12.68 |
| double, ~29 t cargo | 18 | 54.3 t | **10.85** | 10.84 | **5.65** |

All four within 1%. Everything is in *A_true* units, `(decel - road_load) / frac(pedal)`.
Clip-derived rows are raw peak decel at pedal ~1.0 and must be converted before use, since
`frac(1.0)` is 0.912, not 1: skipping that runs the fit about 7% low.

**The mass exponent is 0.31, not 1.** The loaded double is the controlled test: same rig,
same 18 wheels, cargo only. Mass rises 2.26x and decel falls just 22%, because air brakes
are load-sensed, so braking force scales with the weight on each axle. A pure `1/mass` form
is 48% low there, which is exactly the regime where AEB must not under-brake.

Getting here took three wrong turns worth recording. First reading said `1/mass` was broken,
from assuming 12 wheels on every trailer rig, when the 24 t combination is a double with 18.
Second reading said `wheels/mass` fitted to ±5%, but every rig then available had wheels and
mass moving together (+6 wheels and +7 t per trailer), so the two exponents were not
separately identified: only a cargo change at fixed wheels separates them. Third mixed units,
fitting clip raw peak decel against probe `A_true` and landing 7% low. **Do not fit this
model on rigs that vary wheels and mass together, and normalise units first.**

Fit caveat: one user's trucks. The `sample_kind="brake"` rows in `coast_debug.csv` are the
cheap way to extend it, since a full-pedal stop needs no traffic.

**Reading those rows: take the peak A per stop, not a windowed mean.** `decel / frac(pedal)`
is only a capacity estimate once the plant has plateaued, and a stop from low speed brakes
for well under a second, so it never gets there. A fixed settling window then under-reports
by up to 25% and fakes a decay across a run. With peak-A, four back-to-back bobtail stops
20 s apart measured 9.19 / 9.01 / 9.51 / 9.41 (mean 9.28, ±2.7%) against a 9.74 prediction.
No fade in those four. The telemetry does carry `brakeTemperature` and `airPressure`
(wear is not exposed); whether either moves ETS2's braking is open, see the grip columns
in the brake debug log below.

The old baseline was inverted *and* low, so for a loaded rig the partial-pedal candidate cap
sat at 7.9 m/s² against a real 13-14: every truthful sample was rejected as contaminated and
the estimate froze at ~10. That is why AEB believed 10.0 while the truck delivered 14
(high-speed stop overshoot notes, clip ab291591).

**Cargo only counts while a trailer is attached.** The SDK keeps reporting the assigned
job's `cargoMass` after you unhook, which read a bobtail as 39.8 t instead of 10.7 t and
corrupted every mass-scaled term (accel `weight_factor`, `gain_scale`, creep FF, this
baseline). `compute_estimated_mass_kg` drops cargo when `trailer_count == 0`.

**Measured brake plant, from 61 fitted braking episodes.** Fitting a first-order-plus-dead-
time build-up to the *speed* trace (never to differentiated decel, which amplifies the 20 Hz
physics staircase) gives tau 0.19 s median, 0.31 s p90, 0.38 s max, with 0.12 s dead time.
Build-up (dead + tau) is therefore 0.25 s median and 0.37 s p90. The observer's model taus
(0.25 solo / 0.50 trailer) sit above that, which is the intended safe side, and the fit
could not separate the load classes, so they are left alone. `stop_buffer_response_s` in AEB
was sized against this until 2026-10-04. Full-pedal slams are faster (tau 0.08 s median,
build-up 0.24 s p90, see the onset guard below), so the fit describes ordinary braking
and the pad now follows the slams (`core/aeb/TUNING.md`).

`brake_efficiency.nominal_max_brake_decel_ms2` now defers to `baseline_brake_ms2` instead of
carrying its own `11.5 * wheels/12 * 17000/mass`. That old form had the same `1/mass` error
and collapsed on a loaded rig: against the probe it read **45% low on the 54 t double** and
30% low at 40 t, which inverts the whole point of a degradation warning, since a healthy
truck looks like it is over-performing and real fade can never reach the ratio. It returns
decel *at brake=1.0*, so it scales the fitted asymptote by `brake_curve_fraction(1.0)`.

**Gas**: shape model `G(gear) = anchor * (R / 4.0)^k`, R the gear's gear x axle ratio from the
SDK (see **Gear ratios from the SDK**), learned in log-space; without ratios the older
`anchor * ratio^(_ANCHOR_GEAR - gear)`. Skipped after clutch, gear dwell, moving pedal, or on a
wet road. Persisted to `settings.json` on drift.

## AEB decel controller (`AEBDecelController` in `thread.py`)

Owns the brake pedal while `AEB_brake` is true (gas is cut in `main_pedal_thread`).
Feedforward is the inverse brake curve at the commanded decel; a disturbance observer
supplies the correction.

- **Observer**: a plant model (dead time then first-order lag) is driven by the brake
  actually written to the game, filtered with the same 0.12 s lag the measurement
  carries, and the residual against measured decel is the environment bias. Because
  model and measurement share the lag, the residual is bias rather than lag, so it
  settles with the plant instead of behind it. No integrator, so nothing winds up.
- **Load classes**: the plant model is keyed on trailer presence and sits at the measured
  lag: dead 0.10 s / tau 0.19 s solo (median of 61 braking episodes, dead 0.12), dead 0.12 s
  / tau 0.31 s with a trailer (the p90; the 2026-08-12 trailer probe read 0.22-0.30 and
  refuted the older ~0.65 s figure). The models used to sit at 0.25 / 0.50 s on purpose, so
  the observer leaned toward under-braking. Drivers paid for it: during the engagement slam
  the real truck ran far ahead of the slow model, the residual read as a large bias, and
  the pedal fell to near zero while the target was still 4-10 m/s2 (every no-driver stop in
  `brake_debug.csv`, 2026-10-04), which reads as "AEB braked for nothing". In the stop sim
  at 100% slider the lowest decel after the hit went 87% -> 94% of target and the residual
  gap +0.28 -> +0.46 m, p90 lag unchanged. `test_never_overshoots_the_target_decel` covers
  trailer plants up to 0.65 s; its 0.80 s case was dropped with Lukas's approval, since the
  measured maximum is 0.38 s. A fully median model (0.19 s both) reaches 100% but fails the
  0.65 s case and the "uses the truck it has" peak. With a single solo-tuned model, trailer
  plants overshot the target decel by up to 39%.
- **Onset guard** (`_AEB_ONSET_GUARD_S`, 1.0 s from engagement): the bias may add brake
  but not remove it. AEB always opens with a slam, and slams build fast: 17 full-pedal
  onsets in `brake_debug.csv` (2026-09-29 to 10-04, AEB and driver slams, solo and
  trailer) fit dead time 0.075-0.15 s and tau 0.08 s median (0.02-0.19), while gentle
  driver or cruise onsets fit 0.23-0.6 s. No single model fits both, and against the slower one the
  residual during build-up read as bias and cut the pedal: 64-77% of target 0.3-0.6 s
  after the hit at 100%, 155% and 300% alike. The stop sim put that dip at 0.49-0.74; the
  guard holds it at 0.90-0.97 with every gap equal or larger. A faster model was tried
  instead: it fixes fast plants but sends slow ones to 1.4-1.6x target and costs up to
  0.3 m. The price is paid only when the truck brakes harder than AEB believes: up to
  1.24x target for the first second on a truck 25% stronger, then 1.00x.
- **Onset pre-fill** (`_AEB_PREFILL_*`): a command of at least 75% of what full pedal
  delivers opens at full pedal, and hands over to tracking once the measured decel reaches
  85% of the command or after 0.35 s. ETS2 builds a full pedal in well under 0.1 s (slam
  fits on `brake_debug.csv`, tau 0.02-0.10 s) but a partial one like gentle braking (tau
  0.1-0.5 s, dead time up to 0.17 s), and the build-up pad assumes a slam. AEB engages at
  85% of the truck, so its tracked pedal sits just under full: on the slider-gain truck
  that is the top of the tune range, sent 0.6 at 125%, which built at partial-pedal speed.
  With a plant that builds like that, 90% of the command arrives in 0.15 s instead of 0.37 s
  (0.22 s instead of 0.91 s on a truck 15% weaker than believed) and peaks at 1.1x. Routine
  commands never pre-fill, which `test_a_routine_command_never_opens_at_full_pedal` pins.
  A command under the 75 % mark does not use the pre-fill up: AEB's soft first stage
  (`core/aeb/README.md`, two-stage entry) publishes 30 % for 0.1 s, and its full stage then
  pre-fills on the same 0.35 s clock. Used up on the soft tick, the full stage built at
  partial-pedal speed.
  This is not the 2026-08-11 engagement slam: that one was merged by `max` and held the
  pedal at 1.0 for the whole event; this one ends on the controller's own clock.
- **Slider axis** (`AebPedalAxis`): the controller's pedal is a point on its capacity's
  brake curve. Above `I = 1.1` the sending thread maps it to the sent pedal that delivers
  that decel and maps the sent pedal back for the observer. The tune range runs through the
  same remap as the driver's pedal; with a measured full pedal the extra between the tune
  top and a sent 1.0 is spread linearly over the rest of the travel, unmeasured that part is
  skipped. Full pedal is always a sent 1.0 so a slam reaches the slider's extra. Writing
  the pedal raw braked `I / 1.1` times harder than planned (2.7x at 300%), which the
  additive bias could only undo by cutting the pedal to ~0.06. At or below 1.1 the axis is
  the identity.
- **Measurement**: its own 0.12 s tracking differentiator. Do not point this at
  `_spd_smooth` (0.30 s), which `PedalCapacityTracker` and published telemetry depend on.
- The commanded decel is floored at `AEB_ff_decel_ms2` so a stale or zero published
  target cannot silence AEB, and the pedal merge stays a `max` so the driver can always
  out-brake it.
- **Saturation override**: when the uncapped `AEB_required_decel_ms2` reaches what pedal
  1.0 can deliver, the controller returns 1.0 immediately instead of inverting the curve
  at the capped target. AEB's `ego_decel_frac` (0.9) headroom is a tracking margin; once
  the threat needs more than the truck has there is nothing left to track, and holding
  back only costs metres. This matters most downhill, where `effective_max_decel` also
  subtracts the gravity term: on an 8% grade the capped target inverts to pedal 0.67.

Convergence of a routine command is plant-limited, not filter-limited: solo reaches ~84%
of target at 0.5 s and ~96% at 0.8 s. An emergency command pre-fills instead (above). The
distance the build-up costs is paid for by `stop_buffer_response_s` in AEB, not here.

## FF assist (`aeb_ff_assist.py`)

Before AEB engages, `AEB_ff_decel_ms2` is a demand AEB's own filters have confirmed and that
needs at least a fifth of the truck (`core/aeb/README.md` section 9, pedal authority). The assist
turns it into a brake pedal on the inverse brake curve and lifts the driver's brake toward it.

- **Authority follows the driver's own press**, read after the brake curve
  (`brakeval ** brake_exponent_variable`): none at `ff_assist_ramp_lo` (0.03), all of the demand
  from `ff_assist_full_pedal` (0.4), linear between. The lift is that weight times the shortfall
  `ff_pedal - b`, so it never lowers the brake and never passes the demand. A light press gets a
  light nudge, a firm one the braking the threat needs. The old ramp weighed the raw axis to
  full at 0.12: with a 1.6 brake curve that was 3 % of real pedal, and a 6 to 10 % press was
  lifted to 0.5 to 1.0 pedal (2026-12-09, drivers called it unnaturally hard).
- **It rises at `ff_assist_rise_per_s`** (2.0 pedal/s, about 0.45 s to a full lift) and lets go
  at once when the demand, the driver's press or the lift's room goes.
- Full gas (0.8) defeats it, as every AEB pedal path. It stays on the brake-intensity invert and
  the unscaled tracker (Brake intensity, below); engaged AEB braking is `AEBDecelController`'s.

## Hold controller (`hold_controller.py`)

Single authority for hill rollback prevention. FSM: ROLLING / STOPPING / HOLDING / LAUNCHING.
Hold states combine slope feedforward (inverse brake curve) plus a rollback integrator that
only adds brake. LAUNCHING ramps feedforward down; integrator stays active; ramp retreats on
live rollback, not on stored integrator level (avoids steep-hill launch livelock).

ROLLING captures STOPPING below 2 km/h on any command at or below zero, except
while `crawl_follow` is set: ACC is keeping speed behind a lead it measures
moving (`commanded_crawl_follow` on the telemetry thread, passed in only while
the tracking commander owns the command). Then a mild decel is speed keeping, and
the capture still happens on a command at or below -0.3 m/s², under 1 km/h, on
any rollback, or when the measured (or commanded) decel plus 30 % of the uphill
grade's pull would reach zero within 1 s. Those four are what keep crawl follow
from ever rolling back further than the plain capture; do not relax one without
re-running the hill grid in `tests/test_hold_crawl_follow.py`. Rationale and
measurements: `core/acc/ACC_ARCHITECTURE.md` §10.3.

`Settings.hill_assist` (default on) is the driver's switch for this hold.
Off, the FSM is reset to ROLLING, except while AEB is braking, which still
runs it. Below the 2 km/h capture, a command that is not asking to slow also
drops the mapper brake, so sitting still does not keep the pedal down. The
driver's own pedal, the OPD creep-cancel cushion, and AEB stay. A truck on a
hill will roll. Do not remove the switch to stop that roll.

## Brake efficiency (`brake_efficiency.py`)

Optional cruise-only degradation warning via EMA of measured vs expected decel. Flat-road
gate; high-brake samples only. Expected decel follows the fitted brake curve, not a straight
line through the pedal: at the 0.70 sampling threshold the truck already makes 84% of full,
so the old `pedal * nominal` under-predicted by a fifth and read grip that much high.

**`BrakeEfficiencyTracker` is not wired to anything.** Nothing in `core/` constructs it; only
its three `Settings` flags exist. The model it references is now correct, but the warning
does not run, so fixing it changes no behaviour until something calls `update()`.

## Visualization bar (`visualization_bar.py`)

A 3 px always-on-top `Qt.Tool` strip along the bottom of the primary screen. Created on
the Qt main thread via `create_visualization_bar()`. It reads `aforward` / `abackward`
and flashes on `em_stop` / `AEB_cue` (the AEB sound's cue, warn or brake).

The 10 ms tick and its per-tick smoothing stay as they are, but `update()` runs only when
the gas rect, brake rect or flicker colour changed. Idle ticks used to repaint the full-width
translucent window at 100 Hz on the Qt main thread for nothing.

It must not call `raise_()` from its animation timer. A per-frame raise fights
`cc_panel` and can freeze Qt on Windows when the main window is minimised.
`WindowStaysOnTopHint` does not survive the NVIDIA overlay plus alt-tab: Qt still
reports the window visible, so `show()` never runs again. The main window puts it
back every 5 s with `SetWindowPos` (`ui/overlay_topmost.py`) without activating it.
The bar is `WA_ShowWithoutActivating` and `WindowDoesNotAcceptFocus` for the same reason.

### Lane departure corners (`lane_corners.py`)

The bar owns two more windows, one per bottom corner of its screen. On the side LDW is rumbling for, or an
LKA pulse steers away from, that corner turns steady dark orange, or blinks red when side traffic makes that
lane unsafe (`firing_alert`, colours and blink from `display.py`): a leg along the bottom edge and one up the side, each
25 % of the screen height long, solid for the first 40 % and then fading out, 6 px thick against the bar's
3 px. The bottom leg runs into the exact corner and the side leg starts on top of it, so the two
never overlap while fading. They follow `core/lane_departure/display.py` like the CC panel's lines: on at once, held 1 s after
firing stops, then a 0.25 s fade; only while the FFB plugin is hooked, never while AEB or an emergency stop
flashes the bar. They are the bar's in every other way: the "Live bottom bar" switch (`bar_variable`) shows
and hides them, the bar's tick drives them, `ensure_present` reopens them and the main window's 5 s
`SetWindowPos` keeps them on top. They are separate windows because growing the 3 px strip to hold the side
legs would make it a full-width window a quarter of the screen tall. Idle, they are transparent and
click-through and never repaint.

## Brake intensity (`core/scs_profile/intensity.py`)

In-game **Braking intensity** (`g_brake_intensity`, 1/3 left, 1 centre, 3 right)
makes the same pedal brake harder. Mapper, AEB and ACC were tuned at **I = 1.1**.
The remap inverts it, last step before `SCSController.abackward`:

`sent = min(1, logical * 1.1 / I)`

**A given pedal must brake the same at every slider setting.** That is the point
of the remap and it is confirmed by feel (Lukas, 2026-09-29): a small brake input
has the same effect at either end of the slider. It applies to the driver's own
pedal as well as to cruise, deliberately; only AEB and an `em_stop` slam bypass it.
Keep it that way. `test_a_small_input_brakes_the_same_across_the_slider` pins it.

Do not restore a pedal power or treat UI 50/100/150 as the gain (150% is `I = 3`).
At `I = 1.1` the remap is identity. At `I = 1.0` it is `* 1.1`. Unreadable files
behave as `I = 1.0`.

### What the slider does, measured 2026-09-29

- Per unit of **logical** pedal the truck braked as it did before the remap
  existed (27-30 against 26-34 m/s2 per unit, lag-aligned ACC braking over nine
  days at `I = 2.158`). The linear invert holds partial braking constant.
- Full-pedal capacity rises far less than the slider. The in-game A/B (one
  12-wheel 17 t rig, 90 km/h, peak capacity as the curve asymptote) read 12.6 m/s2
  at 100%, 14.9 at 135% and 16.2 at 150%: x1.29 where the slider value alone
  predicts x3. The likely cause is traction: past ~15-16 m/s2 the tyres are at
  their grip limit and ABS caps the decel, while at 100% the rig is still
  brake-limited. At 100% it matched `baseline_brake_ms2` (12.57) to 0.1%.
- The September learner multiplied every measured decel by `1.1 / I` and divided by
  the curve at the sent pedal. At 135% that read the truck 51-85% as strong as it
  was, and full-pedal stops, capped by traction, read 0.51. `brake_scale` walked
  from 0.94 to 0.57, the mapper believed 7.2 m/s2 against a real ~12, and ACC's peak
  delivered/requested decel went to 1.21 (median, 182 stops). After the fix: 0.99
  (11 stops), against 1.02 before the remap existed.

`tools/brake_intensity_probe.py` re-runs these checks from `brake_debug.csv`.

What follows from it:

- **Learning** reads the sent pedal back through the same remap,
  `effective_brake_pedal` = `min(1, sent * I / 1.1)`, and never scales decel, so
  `brake_scale` and `max_brake_ms2` stay in tune units at any slider.
- **AEB capacity** comes from its own per-truck scale, see **AEB capacity per truck**
  below. The extra a high slider buys at full pedal is rig and load dependent, so it is
  credited only once measured on this truck, slider and load (**Full-pedal credit**).
  Unmeasured, never let AEB's capacity exceed `aeb_scale * baseline`: with the September
  learner recovered it would have believed up to 2x the truck, and on 09-21 it already
  believed ~19.7 m/s2 against stops of at most 17.5.
- **AEB and `em_stop`** still pass `full_authority=True` and write the logical
  pedal, so a slam writes 1.0 and saturation cannot be starved. AEB first puts its
  own pedal on the sent axis (`AebPedalAxis`, see the AEB decel controller).
- `brake_scale` persisted under the old learner is dropped once, keyed on
  `pedal_capacity_brake_model`.

Sub-engagement FF assist and cruise stay on the invert and on the tracker in tune
units, so a slider change does not retune ACC. `I < 1.0` cannot be fully
recovered. If AEB is enabled and the slider is below 85%, warn once an hour.

`SendingThreadData.abackward` stays logical so the viz bar does not show the
remapped axis. `recent_brake_outputs` and the AEB observer use the sent value,
because `gameBrake` and the plant see that. CC's game-brake disengage compare
reads that window (`recent_brake.py`). It is 0.5 s of sent values by time, not a
tick count: `gameBrake` trails the sent pedal by 50 to 110 ms, and the old three
ticks (30 ms at 100 Hz) let every fast release by ACC or AEB read as the driver
braking in game, which disengaged CC (81 times in the brake debug log). Do not
shorten it below the game's lag. `max_brake_ms2` on `SendingThreadData` is in tune units;
`aeb_max_brake_ms2` is what AEB reads.

### AEB capacity per truck (`aeb_capacity.py`)

AEB plans with `aeb_capacity_ms2(baseline, aeb_scale, I)`:

`baseline * min(aeb_scale * frac(min(1, I/1.1)) / frac(1), min(1, I/1.1))`

The second term is the slider cut AEB always used. At `I = 1.0` it is 1/1.1, and that
is not an error to remove: the model matched the truck at 100% (table below), so a clean
100% user engages at about 90% of what full pedal delivers, which is the room AEB needs
to brake harder or step down. The first term is what the learner's own pedal model says
full pedal gives at this slider. Taking the lower stops a low slider being counted twice:
the learned scale already absorbs part of the cut, and multiplying the cut on top read a
slider-minimum rig at 0.15 of the model while it stopped at about 0.45.

`aeb_scale` is learned per truck, keyed `game|truck_id|trailer_count`, and only from
firm braking: tune pedal at least 0.5, or a sent pedal of at least 0.9 on a slider too
low to reach that, held past tap length (the tracker's hard hold, above). It takes the
tracker's settled sample (`last_settled_brake_sample`) before the mapper's 1.35x cap
gate, clamps it to 0.35-1.00 and moves at
`0.04 * firmness^3` per sample, so one full stop converges. An unmeasured truck starts at
0.95. At most 64 trucks are kept, least recently braked first out, persisted in
`aeb_brake_scales`. The mapper and ACC keep the global `brake_scale` unchanged.

Why it is separate, from 2026-10-03/04 data:

- Light braking reads low through the brake curve and road load: tune pedal under 0.3
  gave median candidates 0.69 at 135% and 0.47 at 100%, firm braking 0.96. Light samples
  carried about half the learning weight, so the shared scale only drifted down.
- One shared scale mixes trucks: a 19 min ATS drive moved the ETS2 FH's estimate from
  0.940 to 0.888, though that ATS truck stops at 0.97 of the model.
- Contributed v1.1.0 clips: 45 of 49 rig clusters ran AEB at or below 0.92 of the model,
  20 had learned down to 0.60-0.88.

Full-pedal stops 2026-10-04 (peak 0.5 s decel less road load, over `frac(1)`), divided
by `baseline_brake_ms2`:

| rig | 100% | 139% | 300% |
|---|---|---|---|
| FH bobtail 10.5 t | 1.03, 0.93 | 1.40 | 1.47 |
| FH single, 17.5 t | 1.00, 0.96, 0.89 | 1.25 | 1.44 |
| FH single, 25.7 t | 0.99 | 1.29 | 1.63-1.68 |
| FH single, 39.6 t | 1.15, 1.09 | 1.14 | |
| ATS 10-wheel, 36 t | 0.97, 0.97 | | |

The model holds to about 5% at 100%. Above it the gain runs from +3% to +65% by load,
which is why `aeb_scale` never carries it: a scale learned on the 25.7 t load at 139%
would over-read the 39.6 t load by about 13%. The ceiling stays 1.00 for the same
carry-over reason as `brake_scale`.

#### Full-pedal credit (`FullPedalStore`)

Peaks over-state what a stop delivers. Averaged over each settled full-pedal stop
instead, the FH bobtail at 135% stops at 1.27x the model (9 stops, 1.07-1.36) while AEB
planned with 0.95x, so it fired when the stop needed about 75% of the truck: "too early"
on 2026-10-04 even with the onset guard. The extra cannot be predicted (same trailer:
1.03 at 17.5 t, 1.19 at 25.7 t, 1.05 at 39.6 t, all at 139%), so it is measured.

- A **full-pedal stop** is a sent pedal of at least 0.97 on full authority (driver slam or
  long AEB saturation). `FullPedalRun` fits a least-squares slope to the speed trace from
  0.3 s after the slam while above 18 km/h, needs at least 1.0 s of it, and reports
  `(decel - road load) / (baseline x frac(1))` when the pedal comes off. It does not use
  the tracker's settled samples: during a slam the differentiated decel swings +-2 m/s2
  on the 20 Hz physics staircase, and on 2026-10-04 two full stops from 124 and 75 km/h
  produced one settled tick between them.
- **Taps are not stops.** The minimum was 0.5 s of trace (a 0.8 s hold). Over 4 days of
  logs, runs with under 1.0 s of trace scattered to p90 27% from the long-stop median
  per rig and slider, with 10 readings more than 20% low; at 1.0 s, p90 21% and 4 low,
  and holding longer gains nothing (the rest are the weak stops under the grip columns
  below). Two 1.1 s taps on the FH bobtail at `I = 1.73` (72 and 85 km/h, released at
  40-50) read 0.70 and 0.86 and became its credit. 1.0 s of trace after the 0.3 s settle
  is the tracker's 1.3 s hold. Cost: a stop must start above roughly 60 km/h to count.
- Stops are kept per `game|truck|trailers|slider`, then per load within 10% of mass (four
  loads, last five stops each, 64 keys), persisted in `aeb_full_pedal`.
- **Credit** needs two stops at this load and uses the weakest of the last five. Capacity
  becomes `max(today, baseline x ratio / 1.1)`: the same 1/1.1 room a clean 100% user has,
  never lower than the uncredited value. No transfer across loads or sliders. The weakest,
  not a median, because the same truck and slider spread more than the room between
  drives: the FH at 135% read 1.26-1.38 in the morning and 1.07-1.16 that evening
  (2026-10-04, same speeds; cause not established, weather is the suspect).
- In the stop sim (`stop_buffer` 0.5) an exact measurement moves the bobtail's engagement
  at 80 km/h from 35.3 m to 30.2 m at 135% (28.2 m on the 25.7 t load at 150%) with every
  gap at or above +0.12 m,
  including extra-braking shapes the axis does not assume. A measurement 5% high lands at
  the bumper (-0.03 m) only with the p90 build-up, which no AEB slam has shown.
- **Wet roads** (2026-11-18). The SDK does not show rain; the traction plugin does
  (`plugins/traction/README.md`, read by `core/traction/reader.py`). On a wet road the
  capacity AEB plans with, `aeb_max_brake_ms2`, is multiplied by `1 - 0.42 x wetness`:
  12 grip-limited stops on the FH at 115 % lost 17 % at wetness 0.42, and a dry credit
  over-read the wet truck by that much. Only the plan drops. `aeb_cap`, which the pedal axis
  and `AEBDecelController` use, stays dry: below the grip limit the same pedal brakes the
  same, and a lower model there would push a harder pedal for every target. The scale
  learners (`aeb_scale` and, since 2026-11-21, the mapper's `brake_scale`) and `FullPedalRun`
  skip a wet road (above 0.05; a run in progress is dropped, not measured), so the dry values
  are not dragged down by grip. No plugin, a stale one, or
  weather it cannot read means wetness unknown: factor 1.0, bit-identical to before.
  The factor is conservative where the truck is brake limited on dry (100 % slider):
  there wet grip may still exceed the brakes and AEB starts somewhat early in rain.

## Debug logs (`debug_csv.py`)

With `debug` on in `config.json`, `brake_debug.csv` at the project root gets every
braking tick at 20 Hz plus a 2 s tail: speed, the 0.30 s and 0.12 s decel
measurements, road load, each brake source (user, mapper, hold, AEB), the pedal
before and after the intensity remap, the tune pedal learning inverts, AEB's
target and demand, the learned capacity, and which gate ended the learner's tick.
Off by default, so it never ships to drivers. A header change rotates the old file
aside, the same as `coast_debug.csv`.

`accel_to_pedals_debug.csv` (the mapper, 10 Hz while it learns) goes through the same
`open_debug_csv` and is also `debug`-only now. Until 2026-10-12 it was written in every
build and its open read the **whole file** to check the header (`rf.read()`), on the
sending thread, at the first learning tick of each thread lifetime. At 382 MB that was
0.4-0.9 s idle and enough under game load to trip the watchdog (the 01:06:08 freeze on
2026-10-12 landed 3 s after cruise control engaged), and each restart's replacement
read it again. `open_debug_csv` reads the header line only (2 ms on the same file), so
never let an open read past it. A file over `_DEBUG_LOG_MAX_BYTES` (512 MB) is rotated
aside at open; `tools/acc_platoon/shifts.py` and `tools/tune_visualizer.py` read the live
file only, so a rotation leaves earlier history in the `_<stamp>` file.

`gas_learn_debug.csv` gets every tick `update_accel` is fed at 10 Hz, whoever owns the gas:
the inputs exactly as the learner received them (sent gas, accel, road load less creep, mass
and trailer), `gas_owner` (mapper or driver), the gate that ended the learner's tick, and the
anchor, ratio, offset and full-pedal estimate after it. The mapper log covers only the ticks
the mapper commanded, so the 2026-10-21 collapse, which happened on the driver's pedal, left
no trace in it. `tools/capacity_learner_replay.py --csv gas_learn_debug.csv` replays it. Same
512 MB rotation as the mapper log.

The grip columns (lateral accel, steer, brake temperature, air pressure, wipers, the
surface under most truck wheels, worst truck and trailer wheel slip, from
`telemetry_thread.grip_debug_fields`) are there for one open question. Full-pedal stops
on the FH plus a 17 t trailer at 125% read a median 1.1x the model over 33 slams, but
about one in six came in at 0.4-0.79x (three of five on 2026-10-06), while partial
braking in the same minutes held 0.82-0.98x. AEB engages at 85% of the truck, so a stop
in those conditions can run out of brake. Slip near 1 on a weak stop means locked wheels
(grip); normal slip with low air pressure or a hot brake points at the brake itself.

## No disk I/O on the control loop

The sending thread writes the pedals the game keeps. Whatever holds its loop holds the
driver's pedals too. On 2026-11-20 the disk stalled for seconds (game included) and the
loop froze four times inside `brake_debug.csv` / `gas_learn_debug.csv` flushes, each time
with the driver's gas at 95 % committed and the driver's brake never sent; speed went from
51 to 62 km/h while the driver braked. Restarts froze on the same file, the loop crawled
too slowly in between to earn back its restart quota, and the fourth freeze left the
driver with no MonoCruise pedals until quit. So nothing on this loop waits for the disk:

- Every debug CSV (`brake_debug`, `gas_learn_debug`, `coast_debug`, the mapper log, and
  the LA / LKA `*_debug.csv` and `*_ffb_debug.csv`, and ACC's `acc_debug.csv` on the cruise
  loop) is a `DebugCsvSink`: the caller only
  queues a row; one `debug_csv_writer` daemon thread opens (header line only, rotation
  as above), writes and flushes. A full queue (5000 batches, about a minute of rows)
  drops rows and counts them (`debug_csv_dropped()`); it never waits. `drain_debug_csv()`
  is for tests and exit only.
- Settings writes from this thread (`pedal_capacity`, `aeb_brake_scales`, `aeb_full_pedal`)
  use `Settings.save_async`: the values apply at once, `config.json` is written on the
  settings writer thread. `Settings.save` itself now writes outside the state lock, since
  every `Settings.x` read in every thread takes that lock (the GUI's 2.5 s fsync held it).
- `BrakeIntensityCache(background=True)` reads the profile on a helper thread and returns
  the last value; a replacement thread starts from the last value read, not from 1.0.
- Logging goes through `core/thread_management/log_queue.py` (README there).

Do not add a file open, read, write, flush, stat or fsync to this loop, the mapper, or
anything they call. Put it behind a queue or a helper thread, as above.

## Pedal dead man (`deadman.py`)

Backstop for a freeze nobody foresaw. `PedalDeadmanThread` (50 Hz, no file I/O) watches
the sending heartbeat. Once it is older than `STALE_S` (0.3 s, or three of the sending
thread's own loops while it idles at 1 Hz) after the sending thread has written at least
once, with the game connected, it writes to the controls block every tick:

- gas 0;
- brake = the larger of the brake the game had when the sending thread last wrote (a hold
  or an AEB brake it may resume) and the driver's own pedal, mapped like the sending
  thread maps it (`brake_output` or `brakeval ** exponent`, the slider remap, `em_stop`
  at full authority). Once the sending thread is gone (watchdog gave up, or between its
  force stop and the replacement), only the driver's pedal: a dead thread never resumes
  its hold.

It stops writing as soon as the sending heartbeat is fresh again, and logs one warning per
takeover (no popup: the watchdog's freeze popup already speaks). It never adds AEB's own
brake for an engagement that starts during the freeze: AEB's pedal authority stays the
sending thread's (`core/aeb/README.md`). Pinned by `tests/test_pedal_deadman.py`.

## Main pedal thread

See `core/main_pedal_thread/README.md` for joystick, OPD, em_stop, and button capture.
