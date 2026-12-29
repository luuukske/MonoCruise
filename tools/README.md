# tools/

Offline probes and build helpers. Nothing here ships in the app or is imported
by it, but `tests/invariants/` does scan this directory, so the AGENTS.md
hygiene rules apply to every file in it.

| File | What it does |
|---|---|
| `learned_lookahead/` | Dataset, training and export of the scene lookahead model (AEB's road path, ACC's lookahead). See its README. |
| `acc_response_map.py` | Axes, statistics, ASCII/text/JSON reports, rendering and the CLI. Documented below. |
| `acc_transition_probe.py` | Is the command smooth as the lead barely brakes? Sweeps `a_lead` through zero for the gain steps, then runs closed loop against noisy telemetry. Renders before/after in one process. |
| `acc_probe_rig.py` | Measurement half: loads a checkout, publishes a synthetic lead, reads the cap. Import this directly to build a new ACC probe without the map's presentation. |
| `aeb_clearance_probe.py`, `aeb_fetch.py`, `aeb_review.py`, `aeb_review_widgets.py`, `aeb_review_map.py`, `aeb_review_now.py` | AEB clip corpus tooling. The Map checkbox in review draws local lanes and AEB's road path; the Now checkbox shows this working tree's AEB decisions instead of the recorded ones, on the map while Map is on. See `core/aeb/README.md` section 11. |
| `aeb_review_transport.py`, `aeb_review_claims.py`, `aeb_review_remote.py`, `aeb_review_sync.py`, `aeb_review_import.py` | Review playback, and the reviewers: claims so nobody tags a clip twice, `--reviewer` batches and own clips, the Sync with server button, and the import that brings reviewer labels in with their handle, never over a label. See `core/aeb/README.md` section 11, reviewers. |
| `aeb_filter_trace.py`, `aeb_filter_charts.py` | The `C` window in the review tool: what the radar speed / accel / lag filters did to one vehicle over a clip. Documented below. |
| `clip_export/` | Clean top-down showcase video of one clip for trailers and docs: auto-reframes on ego and the threat, removes 60 Hz tick jitter. Read `tools/clip_export/README.md` first. |
| `aeb_agent/` | Headless clip analysis for an agent: text dossiers instead of watching a clip, scenario tags, scene context from ego's real path and the local map, and a mistag audit for a person to recheck. Read-only: clip labels are human-only, set in `aeb_review.py`. Read `tools/aeb_agent/README.md` first. |
| `acc_platoon/` | Ten MonoCruise clients in a TruckersMP convoy, closed loop: does ACC absorb a disturbance or grow it into a phantom jam, and is it still safe? Real radar chain, ACC, cruise PID, hold and (opt-in) AEB per client; TMP netcode modelled and calibrated on the clip corpus. `tests/acc/test_platoon.py` stands on it. Read `tools/acc_platoon/README.md` first. |
| `capacity_learner_replay.py` | Replays one day of `accel_to_pedals_debug.csv` into the gas-side capacity learner at the live loop rate and prints how far the high-gear estimate wandered. `--csv gas_learn_debug.csv` replays every tick the learner saw, the driver's own pedal included. Run it before touching any `update_accel` gate (`core/sending_thread/README.md`). Never saves. |
| `accel_envelope_probe.py` | What does the CC accel ceiling command at each speed, and how long is 0-50 / 0-90? Prints the per-profile table; `--rig loaded` (or `solo`, `midweight`) limits the request to a rig model's full-pedal accel, so the light and loaded regimes can be compared. |
| `brake_intensity_probe.py` | Reads `brake_debug.csv` (written with `debug` on): full-pedal capacity per braking-intensity value (how much a higher slider really adds at full brake), and lag-aligned partial braking against the learned capacity. Stdlib only, never imports `core.settings`. |
| `ego_geometry_probe.py` | Ego body and path origin the SDK wheel layout gives for the live truck (`--json` for agents), and with `--clips` the evidence for the rear-wheel path origin over the local clip store. Never imports `core.settings`. See `core/radar/README.md` §17. |
| `tmp_ncz_probe.py` | Live TruckersMP no-collision zone state from MonoCruise's plugin (`monocruise_tmp.dll`): heartbeat, connected, in-zone, streamed players and whether the AEB gate would open. The state carries no player identity. See `core/radar/README.md` §18. |
| `semaphore_probe.py` | Traffic lights and gates from ETS2LA's plugin (`Local\ETS2LASemaphore`), read only. `record` logs them with ego's pose while you drive; `analyze` reports the rotation order, empty slots, time units, range and TruckersMP, and how often the light matched from the map (`LocalCurve.semaphore_id`) was the one ego really drove past. |
| `tmp_sdk_probe.py`, `tmp_sdk_analyze.py` | TMP lag experiment: does the TruckersMP SDK's own vehicle velocity and network sample arrival beat the position-derived speed and the lag freeze? `tmp_sdk_probe.py live` shows the nearest bodies, `record` writes SDK block, ETS2LA traffic and ego pose to `tools/tmp_sdk_runs/` (gitignored); `tmp_sdk_analyze.py <file>` matches bodies, replays the radar chain at 30 Hz and reports speed lead, packet gaps and freezes. Needs plugin 1.0.3 (`tmp_plugin/README.md`, "Experimental vehicle block"). Recordings since 2026-12-10 also hold the zone state. |
| `tmp_collide_analyze.py` | Re-measure of TruckersMP's per-player collision flag (`CanCollideWith`, both call orders, plugin 1.0.6) from a `tmp_sdk_probe.py record` file: share answering true (true = the two rigs overlap right now, TruckersMP 2026-12-15) by ego zone and distance, trucks reading true while closing on ego outside a zone (a ghost TruckersMP holds, or a misread), players who spawned near ego, zone entries and exits, flips. Distances from the SDK poses. `--csv` for per-sample rows. Measurement only (`core/radar/README.md` §18). |
| `tmp_trailer_link_probe.py` | TMP trailer to tractor over the clip store: the SDK rig link (`Vehicle::GetTrailer`, plugin 1.0.3+) against ACC's sticky `resolve_tractor`, its strict acquire alone (`rigs_of`) and AEB's `_find_tractor_for_trailer`. Agree / wrong / none per linked trailer frame, by speed and articulation, and the speed error a wrong pick hands the trailer. Clips without `tmp_sdk_buf` are skipped. `--json` for agents. |
| `la_servo_bench.py`, `la_bench/` | LA wheel servo bench: steps, ramps and sines on the standing wheel, a fit of the rim (inertia, damping, friction, spring, delay) and a what-if on the fitted rim. `la_bench/road.py` is the road side of a design, model only: how far the wheel trails its target at the game's centring for 60, 90 and 130 km/h, and lane keeping pulses there; `calibrate` prints both. `capture --simulate` rehearses it with no game. `check` is the wheel check: a ladder of designs, a fit, a design for that rim verified on the wheel, a smoothness verdict and the `la_*` config keys. `speed` is the speed benchmark: ramps faster and steps bigger until the wheel falls behind or rings, beside what the fitted rim allows. `calibrate` is the short calibration (about 14 s: open-loop pushes, then a short relay; the raw trace saved). See `core/la/README.md`, "Bench". |
| `lka_pushback.py`, `la_torque_test.py` | How hard the driver pushed against each lane keeping pulse, from `lka_debug.csv` (`--json` for agents; older files are re-estimated). `la_torque_test.py` holds a known torque and checks the push estimate against it on the real wheel. See `core/la/README.md`, "The driver's push". |
| `lag_report.py` | Where MonoCruise lags: reads the GUI stall probe's lines in `monocruise.log` (a drive with `debug` on) and ranks map cells by process CPU, with stalls, traffic, lanes and the busiest thread, then each thread's late loop windows and how its CPU follows traffic. `--cell`, `--top`, `--json` for agents. Stdlib only. See `core/thread_management/README.md`, "GUI stall probe". |
| `profile_drive.py`, `profile_report.py` | Which Python code uses MonoCruise's one core while driving. `profile_drive.py` starts MonoCruise from source (the repo's `.venv` when there is one; `--pid` attaches instead) and records py-spy in 10 s chunks on the log's clock, sampling only the thread holding the GIL and never pausing the process (`pip install py-spy`, in `requirements-dev.txt`). Close MonoCruise normally to stop it. `profile_report.py` compares the hottest chunks with the calm half of the drive (what grew, per thread and function, own and inclusive, in % of one core), shows the hottest chunk or `--at HH:MM:SS` in detail, and takes each chunk's place from the GUI stall probe lines. Repo-relative names only; recordings in `tools/profile_out/` (gitignored). `--json` for agents. |
| `read_scs_profile.py` | Transmission and braking intensity for the selected ETS2/ATS profile. Steam Cloud vs local, `game.log.txt` identity, live `shifterType` when the SDK is up. `--json` for agents. |
| `road_layout_check.py` | Distance from a truck pose to the nearest lane centerline, including prefab junctions. See `core/road_layout/README.md`. |
| `road_layout_view.py` | Live lane map while driving. Separate window, north up, loads a sector when the truck gets near it. Guardrails, signs and posts draw out to 400 m. |
| `map_obstacle_probe.py`, `map_obstacle_parse.py`, `map_obstacle_props.py` | Times and classifies trees, signs, pillars, guardrails and other map objects in one sector. Vegetation is a density band, not individual trees. `map_obstacle_props.py` plugs them into the standalone lane view; the runtime map reads lanes only. |
| `map_lane_audit.py`, `map_path_eval.py`, `map_target_eval.py`, `map_path_render.py`, `map_aeb_ab.py`, `map_replay.py` | Map lanes against AI, TMP and ego trails; ego and target predicted paths against the truth; one-frame renders; AEB with and without the map; the map snapshot for any clip replay. See `core/road_layout/README.md`. Output in `tools/map_lane_audit_out/` (gitignored). |
| `plot_coast.py` | Coast-fit plots for the mapper. |
| `release.py`, `tune_visualizer.py` | Release packaging and live tuning UI. The stable-release SourceForge step is in `release.yml`, see "SourceForge default download" below. |
| `fetch_sdk_bundle.py` | Build helper, run by `release.yml`: downloads the live ETS2LA game plugin set for every published game version into `core/sdk_installer/bundled/`, the app's offline fallback. See "Bundled fallback" in `core/sdk_installer/README.md`. |

---

## acc_response_map.py

Answers "what does the ACC gap law actually command, and what did my change do
to it", without needing the game running.

### What it runs

Not a reimplementation of the law. It registers a stub `acc_thread` in the
registry, publishes one synthetic lead per query, patches `time.monotonic` to a
deterministic clock, and calls the real
`AdaptiveCruiseController.accel_cap_ms2`. Safety overlays, the confidence
blend, the jerk limiter and the output EMA are all in the loop.

Validated: off-overlay the probe reproduces `lead_law` to `0.000e+00` across
3785 random states, and TTC-overlay cells land exactly on `max_decel_ms2`. Every
run prints a settle residual (the change from quadrupling the tick count); it is
`0.0` for a single constant lead, because every EMA seeds to its input on the
first tick. A non-zero residual means something stateful is not converging and
the numbers should not be trusted.

`core.settings` is redirected at a throwaway directory before anything reads it,
the same way `conftest.py` does it, so no run can touch the live `config.json`.

### Coordinates

* **X, closing speed** `v_ego - v_lead`, positive = ego catching up. This is the
  sign the controller reasons in (`v_close`).
* **Y, lead deceleration**, positive = braking harder, so `a_lead = -y`.
* **Value**, the accel cap in m/s². It is a *cap*: cruise takes
  `min(speed_pid, cap)`, so wherever the surface sits at the no-lead ceiling the
  ACC is not binding at all. Those cells are hatched in the PNG.
* Cells where `v_lead` would be negative are masked, and drawn grey.
* Gap is the **published** `lead.dist_m`. The controller subtracts
  `ego_front_offset_m` (2.5 m) internally.

### Structural limits of this instrument

Read these before drawing a conclusion from a plot.

* **One lead, so multi-vehicle anticipation never runs.** It needs two or more
  chain members. Anything the virtual lead or the per-lead decel side would have
  contributed is absent by construction.
* **A state-space slice, not a trajectory.** Each cell is an instantaneous
  state. A real lead that brakes also changes `v_lead`, which walks you across
  the map. Use `--trace` for the time-domain question.
* **Steady state.** The map cannot show lag. `--trace` can.
* **A change that only fires on a measure-zero set is invisible here.** The
  strict CAH branch test in `b404efc` only differs at `v_lead = 0` *and*
  `a_lead = 0`, which is one point per panel. Use `--probe` for those.

### Agent recipes

Default to `--report text`. A PNG costs far more context than it returns, and
the text report carries the numbers a decision actually turns on.

Is lead braking reaching the command at all? The `cap span over the whole decel
axis` line is the answer as a single number per panel:

```bash
python tools/acc_response_map.py --scenario matched-speed --report text --no-ascii
```

Exact values at named states, no grid, no image, fastest mode:

```bash
python tools/acc_response_map.py --probe "ego=80,gap=40,closing=0,decel=4" --probe "ego=80,gap=40,closing=4,decel=0"
```

How long after the lead brakes does the cap respond, closed loop:

```bash
python tools/acc_response_map.py --scenario brake-onset
```

Machine-readable summary for a script to diff:

```bash
python tools/acc_response_map.py --scenario highway --report text --json -
```

### Comparing revisions

Every map run writes a `.npz` next to the PNG. Check the old revision out into a
worktree, point `--repo` at it, then diff. `--delta-only` renders just the change
panels, which is the small figure to reach for when the absolute surfaces are
already known.

```bash
git worktree add --detach /tmp/mc-base <rev>
```

```bash
python tools/acc_response_map.py --repo /tmp/mc-base --label base --report png --out out/base.png
```

```bash
python tools/acc_response_map.py --label head --compare out/base.npz --delta-only --report both --out out/change.png
```

Axes and conditions are recorded in the `.npz` and checked on load, so a
mismatched pair fails loudly instead of plotting a meaningless delta. The
headway of both runs is printed in the figure subtitle, and flagged in capitals
if they differ, because a gap-level mismatch silently turns the change column
into two effects added together.

`--repo` works on any revision back to `121f885` (the IIDM+CAH rewrite). The
loader tries several module paths and requires a class exposing
`accel_cap_ms2`, so it survives the file moves in between. Remove the worktree
when done, or `git worktree prune` after the temp directory is cleaned up.

### Scenarios

`--scenario NAME` sets defaults that any explicit flag overrides. `--help` lists
them with one-line descriptions.

| Scenario | Kind | Purpose |
|---|---|---|
| `highway` | map | one speed, three gaps around the level-3 wanted gap |
| `highway-pair` | map | two speeds by three gaps, the default comparison grid |
| `town` | map | low speed, short gaps |
| `cutin` | map | inside the wanted gap at low closing speed |
| `matched-speed` | map | zoom on the band where lead braking should matter |
| `brake-onset` | trace | closed-loop response lag |
| `stopped-lead` | probe | cap against a stopped lead, by speed and gap |

### Reading the text report

```
panel 80 km/h, gap 40 m
  cap -6.55 .. +1.33 m/s^2, zero at closing -0.2 m/s
  cap span over the whole decel axis   [closing 0: 2.06, closing 5: 4.23]
  cap span over the whole closing axis [decel 0: 5.71, decel 4: 6.93]
  at decel clamp 19.7%, at ceiling 0.3%
```

`cap span over the whole decel axis` is how much the command moves when the
lead's deceleration is swept across the entire Y range at a fixed closing speed.
It is the direct measure of whether `a_lead` is reaching the command. It read
near zero at `closing 0` before the §8.6 feedforward landed, which is the
regression to watch: a panel back near zero there means `a_lead` has lost its
path to the command again. `core/acc/ACC_ARCHITECTURE.md` §8.5 has the before
numbers, §8.6 the after.

The ASCII field is on by default in text mode, at about 15 lines per panel.
`--no-ascii` drops it when only the statistics are wanted, which puts a
six-panel report at roughly 40 lines total.

---

## acc_transition_probe.py

The response map is a steady-state slice, so it cannot see a filter that
switches time constants, and its default 0.06 m/s^2 grid is too coarse to
resolve a gain step near `a_lead = 0`. This probe covers both.

```bash
python tools/acc_transition_probe.py --report text
```

`worst gain jump` is the headline: the largest adjacent change in
`d(cap)/d(a_lead)` across a fine sweep. A hard clamp shows up as a near
vertical line in the gain panel of the PNG.

The `before` column is not a different revision. Every softening knob restores
the old behaviour at 0, and `rig.overrides` applies them to a fresh controller,
so both variants run against the working tree. The accel-side nudge (§8.9) is a
feature rather than a softening knob and stays live in both columns.

Chatter statistics average over `--seeds` runs (12 by default). Do not read a
single seed: it ranks the variants wrongly, which is how a floor band of 0.12
first looked better than 0.09.

### Building a new probe on the rig

`acc_probe_rig.Rig` is the reusable part. It exposes one primitive,
`rig.cap(ego_ms, dist_m, v_lead_ms, a_lead_ms2)`, returning the steady-state cap
for a constant lead state, plus `rig.mod` and `rig.cls` for the loaded revision's
module and controller class. Wrap calls in `patched_clock(rig.clock)` and call
`rig.cleanup()` when finished.

```python
from acc_probe_rig import Rig, patched_clock

rig = Rig(repo, gap_level=3, dt=1 / 30, settle=8, score=5.0)
with patched_clock(rig.clock):
    cap = rig.cap(80 / 3.6, dist_m=40.0, v_lead_ms=22.22, a_lead_ms2=-4.0)
rig.cleanup()
```

Pick a different cut when the map's two axes hide what you are after. Distance
on X is the obvious next one: it puts a whole stopped-lead approach on one panel
instead of one pixel.

### Trace output

`--trace` runs a closed loop with a **perfect actuator** (`ego accel = min(0,
cap)`), so the printed onset times are a floor. Mapper lag, brake build-up and
the ~20 Hz physics tick all add on top. `clamp` is the time the cap first
reaches `max_decel_ms2`; a value there means the smooth law did not get the job
done and the TTC overlay took over.

---

## aeb_filter_charts.py

Answers "why did this vehicle's speed, acceleration or freeze state look like
that", against a clip already in the corpus. Press `C` in `tools/aeb_review.py`.

It is not a simulator. Every number is read off the `Vehicle` objects that
`decode_radar_stream` already produced for the replay, so what is drawn is what
the filter did on that clip, at the constants in the working tree. Changing a
constant and reloading the clip redraws it.

### Where the numbers come from

`aeb_filter_trace.build_trace` walks one sample per radar frame per vehicle
within `TRACE_RANGE_M`, plus any id the live AEB ever tracked or suppressed.
Most signals are attributes (`speed`, `acc_speed`, `_speed_ema`, `acceleration`,
`_raw_speed`, the state flags). The rest are rebuilt with the production helpers
from `core/radar/traffic.py`, never re-derived by hand:

* `raw_long`, `accel_trend`, `accel_long`, `accel_win`, `lag_raw_recent`,
  `lag_raw_decay` and `lag_freeze_dur` all call the same private helper the
  filter calls.
* The step 4 gates (`ramp`, `consistency`, `ff_gate`, `accel_factor`,
  `speed_factor`, `tau`) have no such helper: `_acc_speed_step` returns only the
  speed. They are the one place the arithmetic is restated. `_RESIDUAL` carries
  the rebuilt `acc_speed` minus the recorded one on every frame, and
  `test_step4_rebuild_reproduces_the_recorded_acc_speed` fails the moment they
  disagree. Measured bit-exact over 50,119 samples on 25 corpus clips; a 1%
  change to the rebuilt `tau` fails the test.

### Which frames carry which signals

Sub-frames (`dt < _LOCATION_UPDATE_FREQUENCY`), clock re-anchors, lag freezes,
position-mismatch holds and a track's first full update all skip the chain. Half
the radar frames in a typical clip are sub-frames, so this is the normal case,
not an edge:

* `st_subframe` marks a copy, `st_bypassed` marks a real early return. They are
  never both set.
* Step 4 internals are **held** across sub-frames, because the filter genuinely
  still holds them, and left blank on a bypass.
* The lag gates only evaluate on full frames, which is why a trace is drawn
  through a hole up to `_MAX_GAP_S` rather than broken at every gap. Breaking at
  every gap left the lane empty: alternate samples were `NaN` so no two adjacent
  points ever existed.

`_thin` exists for the same reason. About half of consecutive samples are exact
repeats, so plotting every one draws a staircase whose treads are the radar rate
rather than anything the vehicle did. A run of equal values contributes its first
sample, plus its last when the run outlasted `_HOLD_MIN_S`: a one or two frame
copy becomes a line straight from update to update, while a genuine hold still
reads flat with a steep exit. Curves are drawn antialiased at float coordinates;
the grid, the state ticks and the decision band stay on integer pixels because
they are single-pixel verticals that antialiasing only blurs.

### Reading the lanes

| Lane | Axis | What it answers |
|---|---|---|
| speed chain | m/s, auto | Where does AEB's `speed` sit against ACC's `acc_speed`, and how far behind the raw input is each. |
| accel chain | m/s², symmetric | Does `acc_accel` reach the lead's real deceleration, and how far AEB's `accel` leads it once the short window is selected. `accel` and `acc_accel` fit the speed-scaled window; `accel_trend` and `accel_long` are the step-4 gate inputs and keep fixed windows. |
| step 4 gates | 0..1, `tau` at half scale, `accel_win` at 0.4 | Which term is setting the ACC filter's time constant right now, plus the live accel fit window in seconds. |
| lag entry gates | log2 of gate over threshold | Which of the four entry gates is holding a freeze open or shut. |
| filter state | one row per flag | Freeze, short window, mismatch, crash, standstill, sub-frame, bypass. |

Above the lanes sit two decision bands. **rec** is what the clip recorded live.
**now** is the same clip re-run through `clip_eval.run_headless` at the working
tree's constants, with a cyan tick wherever the two disagree. Everything below is
drawn at the current constants, so a recorded-only band could not be compared
against it; the second row is what makes "my change moved this" legible on the
same page. The re-run costs about 0.8 s a clip, more than the whole rest of the
load, so it is a **separate job the review window only asks for while the chart
window is open**, and it arrives after the clip is already on screen. The row
reads `now recomputing...` until it lands.

The lag lane needs its axis explained. The four gates run between roughly 0.1x
and 13x their own thresholds, so no single linear range shows all four. Each is
plotted as `log2(gate / its own threshold)`: **zero is the threshold**, +1 is
twice it, -1 is half it, clipped at ±3. A gate crossing zero is a gate changing
its answer.

The auto ranges use a percentile over the trace **past `_SETTLE_S`**. A fresh
track's least-squares slope runs through two or three points and reaches tens of
m/s², which is an artefact of the fit rather than of the vehicle; ranging on the
whole trace put every real signal flat against the axis.

### Workflow

The chart window is a separate top level, so it belongs on a second monitor. It
shares the review window's clock: scrubbing either moves both, and every review
binding still works while the chart window has focus, so tagging never needs a
click back. The vehicle picker follows the labelled target by default and
releases that link the moment it is used by hand.

`ClipLoader` builds the trace on its own thread from the decode the replay
already paid for, so opening the charts costs about 0.1 s per clip in the
background and nothing on the GUI thread.

## SourceForge default download

Publishing a **stable** release on GitHub makes its installer the file behind
the standard Download button on SourceForge, for every platform. This is the
`sourceforge-default` job in `.github/workflows/release.yml`.

SourceForge mirrors the GitHub release by itself a few minutes after publish,
under `/<tag>/`. The job polls its file listing for up to 30 minutes, then sets
the installer as default with SourceForge's release API. Without it,
SourceForge picks a default per platform by heuristic: Mac and Linux visitors
were being handed the newest upload, a preview.

- **Secret:** repository secret `SF_API_KEY`, the "Releases API Key" generated
  on the SourceForge account page of a project admin or release technician.
- **Previews never qualify.** The job runs on `release: published`, and CI
  publishes previews with `GITHUB_TOKEN`, which fires no workflow. It also
  refuses any draft, prerelease or non `vX.Y.Z` tag, so a manual run cannot
  promote one either.
- **Retry or test:** run the workflow by hand with `sourceforge_tag` set to an
  existing stable tag. Only this job runs, no build. The step logs what
  SourceForge now lists per platform; that list may be cached for a while.
- **Timing:** a stable release stays a draft until you publish it, so the
  default flips when you publish, not when CI attaches the build.
