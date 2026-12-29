# Traffic lights

Finds the traffic light ahead of ego, for two readers: the cruise panel's countdown (`TrafficLightData.light`, off by
default, `traffic_light_countdown`) and ACC's stop at red (`TrafficLightData.stop`, always on with ACC,
`core/longitudinal/README.md`, Red lights). Idle while neither wants it. Nothing else in `core/` may read
`traffic_light_thread`, AEB least of all (`tests/test_traffic_light.py`).

| File | Job |
|---|---|
| `buffer.py` | reads and decodes `Local\ETS2LASemaphore`, never writes it |
| `match.py` | which light is ego's, merged yellow, the hold against flicker. Pure functions |
| `thread.py` | 10 Hz worker, publishes `TrafficLightData.light` and `.stop` |

The panel side is `ui/cc_panel/light.py` (`ui/cc_panel/README.md`, Traffic light).

## The buffer

Written by ETS2LA's plugin, which MonoCruise installs. 40 slots of 48 bytes, `=3f2h4fifii`: position inside its 512 m
sector, sector x and z, rotation, kind (1 light, 2 gate), seconds left, state, number. Measured on a TruckersMP drive
(2026-12-29, `tools/semaphore_probe.py`): the rotation is w, x, y, z and faces along the traffic it controls; empty
slots are all zero; the seconds reach 0 at the change and match the lights seen in TruckersMP. A light's number
repeats at every junction, so the same light is number plus position.

A buffer that stops changing for `STALE_S` counts as empty: a crashed plugin or a pause would otherwise freeze a
number on the panel.

## Which light is ours

The junction files name the light each lane obeys (`LocalCurve.semaphore_id`, carried to `MapLane.semaphore_id`). Ego's
route from the map worker gives the next lane start, and the light with that number standing within 15 m of it and
facing its traffic is ego's. Anything else shows nothing: no map, no route, two lights that fit, lanes at one stop
line that disagree, or another way ego could be going that meets a different light first.

**Lanes without a light.** Some junction lanes name a light the game never placed (a dozen on the measured drive).
Such a lane is skipped, or it hides every light behind it: on that drive the light was right at 100 m for 4 of 9
before and 7 of 9 after. It counts as missing only with a buffer that is not full and no light of that number and
direction within 60 m: one that stands further from its lane than 15 m still hides everything, never shows the next.

Result on that drive (9 lights): right 9 of 9 from 60 m, 7 of 9 from 100 m, the rest hidden. Two lights showed for a
second or two on a road ego then did not take. Not measured: singleplayer, ATS, lights that are off or flashing.

## Gates

The buffer also lists gates (barriers). They are decoded but never matched or shown, and get no yellow: a gate's
seconds run only for the 4 s it opens or closes and stay at 0 while closed, so there is no time to its next opening
to count down. Lukas wants no pictogram for them (2026-12-29).

Planned, not built (Lukas, 2026-12-29): ACC reacting to gates. The two gates on the measured drive stood 23 and 44 m
from the nearest map lane and ego passed neither, so which lane a gate blocks is unknown: it needs a recording of a
drive through some.

## Hold

A match has to hold 0.3 s before it shows and may be missing for 0.4 s.

## Yellow

Lukas, 2026-12-29: no yellow phase. The yellow after green counts as green and its 2 s are added to the green's time,
so the number runs straight down to red. The yellow before green counts as red the same way: shown as green it would
say go while the light still says stop. The buffer gives only the running phase's time, so `YELLOW_S` is a constant:
all 386 yellows measured, on 14 lights, lasted 2.0 s. A light with another length would make the number jump once, at
the start of its yellow. Off, flashing and unknown states show nothing.
