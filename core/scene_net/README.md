# Scene network

One network that reads ego, the map when there is one, and up to 20 vehicles with their trails, once per
tick. It gives ACC and AEB one shared answer. **Status 2026-12-29: it picks ACC's leads, with
`core/acc/tracker.py` as the fallback (`core/acc/README.md` §12), not yet confirmed in game.** No config key, by
decision (Lukas). AEB does not read it (kept by `tests/scene_net/test_scene_thread.py`). The road model goes one
release after ACC is confirmed.

| Output | For |
|---|---|
| 6 candidate paths of ego, 5 to 150 m, with a probability each | AEB's road path slot, ACC's lookahead |
| Per vehicle: probability that it is on ego's way, and metres right of it | ACC's lead choice |
| Per vehicle: its own path, 5 to 60 m, in its own frame | display only at first (Lukas, 2026-12-29) |

Decisions (Lukas, 2026-12-29): in a lane change ACC follows the lane ego moves into, with the blinker logic
on top. AEB may use the path without a map if it holds up in ACC. Other vehicles' paths do not reach AEB yet.

The gap law, the geometric failsafe, the blinker logic, trailer matching and AEB's braking rules stay.

## Inputs

`inputs.SceneInputs` builds them for the app and for training alike (`tools/scene_net/dataset.py` steps the
same class), so the two cannot drift apart. Any change there needs a new dataset and a retrain. `push` runs on
every radar frame, `tokens` on the ones to predict. It never mutates a `Vehicle`, and mirroring a scene
mirrors its inputs (`tests/scene_net/test_scene_inputs.py`).

Trails are what the road model lived on and what the older lookahead never saw: with them and more vehicles,
the path without a map improved most. The vehicle path head reuses the encoder's view of each vehicle and adds
its own curvature, lane and trail; it is about 1 % of the network.

## Network

`model.SceneNet`, numpy only: 3 attention layers, 256 wide, 3.2 M weights. 2.6 ms at the median on one core
for 11 vehicles, the same as the older lookahead takes for ego alone. It holds the Python lock while it runs,
so it runs in a worker process (`worker.py`).

## From probability to a lock

The in-lane logit is integrated like the tracker's score (-6 to 6, published above 0):
`rate = clip(16 * (logit - cut), -48, 48)` per second, `cut = 0.5`, plus up to 2.0 with a map and 3.0 without
one as the predicted path turns 10 to 30 degrees on the way to the vehicle, minus 1.0 for a stopped vehicle.
The bend term is load-bearing: with one fixed cut the next lane locked in 6 to 8 % of sharp-bend samples on the tuning clips.
The rule is `locks.py`; `tools/scene_net/evaluate.py` scores recorded drives through the same functions.

**Faster since 2026-12-29** (Lukas felt it slow to notice a lane shift, not yet confirmed in game). The first rule
(gain 4, rate 12, -5 to 6) was most of the delay: in ego's lane changes with the blinker on the new lead locked
a median 0.92 s before the line with a map and 0.45 s without, against 1.67 and 1.85 for the tracker (27
changes). Now 1.28 and 0.97 s. Chosen on tuning clips, then on the 1,672 clips below: phantom leads 1.30 to 0.93
with a map (1.49 to 1.18 without), missed 8.4 to 7.6 (14.7 to 13.4), next-lane locks down in every bend band, locks
in bends of 30 degrees and over 0.7 to 1.9 points lower. The price is about 22 % more lock changes. Through the
live threads on 160 clips ACC's own phantom and missed leads moved by under 1 point, missed leads with the blinker
on fell 16.5 to 15.0 (21.3 to 18.1), and the closest lead changed 12 % more often.

The range must stay as wide as `ANT_SCORE_FULL` (5): ACC reads the score's size as confidence, so a range of 3,
which gives the same locks at half the gain, would make it follow at about half strength.

## In the app

`thread.SceneThread` (30 Hz, "scene_thread") reads radar, map, telemetry, pedals and AEB's ego curvature,
records every radar frame, and asks the model process it shares with the scene lookahead
(core/thread_management/README.md, Two cores) about 20 times a second, one scene in flight. A late
answer is folded in on the next loop. A pause resumes where it was; a gap over 1 s, a clock that runs back or a
jump over 60 m starts over and drops the answer still on its way. Any missing sibling reads as its neutral
value; without radar nothing runs. If the process dies the thread warns once and goes quiet.
`SceneData.snapshot` holds the last answer, replaced whole, and is cleared by a jump. `settled` stays False for
the first second after a start, reload or jump, because every score begins at 0. The thread always starts; with
`debug` off it only works while ACC is on, connects to the model process only then, and writes no log.

Its own work is 1.2 ms of CPU a loop with a map (replayed clips), about 4 % of a core. The other vehicles' own
paths were 70 % of the inputs' cost and nothing reads them yet, so `_OTHERS` leaves them out. They feed only
their own output, so no lock and no ego path changes. Turning them on needs a slower rate or cheaper map paths.

### Shadow log

With `debug` on, `shadow_log.py` writes `scene_shadow.csv` beside the project root through the shared debug writer (never on
the loop): four times a second, one row per vehicle ahead near ego's way, with both scores, the failsafe's
and both laterals. Rows wait until ego has driven past the spot, then get the truth from the way it took
(`truth.py`, the same judge as the training set), so the log says which of the two was right. Relative numbers
only: no position, no map, and running numbers instead of vehicle ids. ACC's tracker runs with cruise off too,
so any drive counts.

`acc_lead` says whether ACC published the vehicle as a lead, whoever picked it.

`python tools/scene_net/shadow_report.py --since 2026-12-29T18:00` gives the tables below for a drive, split by
map, TruckersMP and blinker, and lists where the two disagreed longest.

Checked on 240 held-out clips through the real thread, process and log (`tools/scene_net/shadow_replay.py`):
every number agreed with the offline score of the same clips within its spread. With the blinker on it locked
the next lane in 7.6 % of samples against 24.0 for today's tracker with a map (12.2 against 21.7 without).
It missed the lead in 33.5 % of those frames against 29.7 with a map (155 frames with a lead).

## Measured

With the first lock rule (above). 1,672 clips from 15 November on, none used for training or for choosing a setting. Truth is ego's own later
path: in lane within 1.5 m of it, next lane 3 to 6 m off it. "Today" is the full tracker, failsafe included,
with the learned lookahead when there is a map. Percent of samples, moving vehicles:

| | No map: today | No map: network | Map: today | Map: network |
|---|---|---|---|---|
| In lane, locked, bend under 15 degrees | 84.6 | 90.1 | 91.5 | 92.5 |
| In lane, locked, 15 to 30 | 56.2 | 67.7 | 80.0 | 83.6 |
| In lane, locked, 30 and over | 19.3 | 38.1 | 46.4 | 67.4 |
| Next lane, locked, under 15 | 8.4 | 4.0 | 8.2 | 3.3 |
| Next lane, locked, 15 to 30 | 7.2 | 4.9 | 7.1 | 4.4 |
| Next lane, locked, 30 and over | 4.4 | 1.7 | 3.1 | 2.2 |
| Frames with a phantom lead | 2.9 | 1.5 | 3.1 | 1.3 |
| Frames with a missed lead | 19.5 | 14.7 | 10.4 | 8.4 |
| Ego path over 1.75 m off at 60 m | 52.2 | 33.3 | 21.5 | 16.2 |

With the failsafe on top, as ACC will run it, phantom leads are 1.9 and 1.8.

Known weak spots:

- It fits the roads of its training clips better than new ones. Moving vehicles in lane, locked, tracker against
  network: clips on known roads 87.2 / 92.4 with a map and 73.0 / 84.5 without, on new roads 79.0 / 80.7 and 73.7 /
  76.3. Next-lane locks still halve on new roads. More dropout, hidden vehicles and fewer epochs bought nothing;
  the untried lever is weighting rarely driven roads up.
- An earlier 1,000 clip test with a bend term of 2.0 without a map failed the sharp-bend check (5.1 against
  1.5 today), over half of it from three clips. That is why the term is 3.0; sharp-bend numbers move a lot
  from sample to sample.
- Signalling alone makes a vehicle in the target lane count as in lane before ego has moved. On clips that
  came out better than today's tracker (Shadow log); watch the report's blinker split on a drive.
- Stopped leads rest on few clips.
- It is judged on recorded drives: nothing here shows how ACC feels when it acts on these locks.
