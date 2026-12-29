# CC Panel (`ui/cc_panel`)

## Purpose

`ui/cc_panel/main.py` implements the **Cruise Control Panel**: a small, always-on-top, translucent PySide6 window that renders (via `QPainter`) the most valuable driving-assistance state at a glance:

- **Set speed / display text** (e.g. `80 km/h`, `-- km/h`)
- **CC mode and enabled state**
  - `"Cruise control"` vs `"Speed limiter"` (affects icon + color)
  - enabled/disabled (affects color)
- **ACC status visualization** (when enabled)
  - whether ACC is enabled
  - whether ACC is *locked* onto a lead vehicle
  - current **distance setting** (1–4) shown as distance “lines”
  - whether the lead vehicle is considered a **truck** (affects icon/spacing)
- **AEB warning**
  - when `AEB_warn=True`, the panel starts a **blink animation** and uses the AEB color
  - after `AEB_warn` turns off, the blink can continue briefly for visibility (cooldown)
  - the main window passes the AEB thread's `AEB_cue` in as `AEB_warn`, every
    100 ms. That is the sound's own cue (warn or brake, two-tick gate, held
    0.2 s after), so the panel flashes whenever AEB beeps, including a brake
    without a warn, and its cooldown outlasts the beep's closing cycle. Both
    go quiet once AEB has stopped the truck; the intervention popup covers
    the standstill hold.

This panel is intended for **user-facing safety/status feedback**: it should remain responsive even when worker threads are busy and should not require those threads to touch Qt directly.

## Architecture (how it works)

- **Rendering**
  - A single internal widget (`_PanelWidget`) paints everything in `paintEvent()` using `QPainter`.
  - Icons are loaded from `ui/cc_panel/assets/` and tinted at paint time. Some pixmaps are cached to reduce redraw cost.

- **Threading model**
  - The public class `cc_panel` is a **thread-safe facade**.
  - Worker threads call `cc_panel.update(...)` freely. Each call merges fields into a pending dict under a lock and schedules **at most one** queued flush (`_flush_coalesced_sig` → apply + repaint). Other actions still use dedicated signals (`_show_sig`, `_move_sig`, …).
  - **Important**: the `QWidget` must still be **created and owned by the Qt main thread** (the thread running the `QApplication` event loop). Do not instantiate `cc_panel` inside a worker thread.

- **High-frequency `update()`**
  - Calling `update()` continuously (e.g. every telemetry tick) is supported: callers only pay a short critical section and dict merge; the GUI thread applies **one combined delta** per burst instead of one queued payload per call.
  - **Semantics**: last write wins per field among calls that are still pending before the next flush. If any call in a batch used `complete_update=True`, the merged batch carries `_complete_update` until applied.

- **State persistence**
  - The panel is draggable; on mouse release it persists its position via `Settings.save(values={"panel_x": ..., "panel_y": ...})`.
  - Use `cc_panel.ensure_on_screen()` to recover from saved coordinates that are off-screen (e.g. monitor layout changed).

## Public API (`cc_panel`)

All methods below are safe to call from any thread **unless noted otherwise**.

- **Construction (Qt main thread only)**
  - `cc_panel(text_content, cc_mode="Cruise control", cc_enabled=True, x_co=100, y_co=100, acc_enabled=False, scale_mult=1)`

- **Update state**
  - `update(new_text=None, cc_mode=None, cc_enabled=None, acc_locked=None, distance_to_lead=None, AEB_warn=None, complete_update=False, acc_enabled=None, acc_truck=None, lead_vehicle_speed=..., speed_unit=None, lane_state=None, lane_side=None, lane_alert=None, close_warn=None)`
  - Only provided fields are changed; omitted fields keep their previous values.
  - `complete_update=True` forces a full recalculation (useful if you changed multiple coupled fields or want to be extra safe after a state resync).
  - Coalesced: safe to invoke on every loop iteration; pending keys merge until the next GUI flush.

- **Visibility / lifecycle**
  - `show()` / `hide()` / `is_visible()` (`is_visible()` is Qt main thread only)
  - `stop()` closes the window and stops the panel (intended for shutdown).
  - `show()` does not `raise_()`. A per-frame `raise_()` fights the live pedal bar and can freeze Qt when the main window is minimised. Topmost is reasserted every 5 s from the main window (`ui/overlay_topmost.py`), because the NVIDIA overlay plus alt-tab can drop it while Qt still reports the panel visible.

- **Position / appearance**
  - `move(x, y)`
  - `update_scaling(scale_mult)` rescales layout, font, icons, and caches.
  - `set_background_opacity(opacity)` sets only the background opacity in \([0.0, 1.0]\). Text and icons remain fully opaque.
  - `ensure_on_screen()` (call from the **Qt main thread**) clamps the window back onto a visible screen and persists the corrected position.

## Typical usage

### Create in `main.py` (Qt main thread)

Create one instance after `QApplication` exists and keep it for the whole app lifetime.

```python
from ui.cc_panel.main import cc_panel
from core.settings import Settings

panel = cc_panel(
    text_content="-- km/h",
    cc_mode="Cruise control",
    cc_enabled=False,
    x_co=Settings.panel_x,
    y_co=Settings.panel_y,
    acc_enabled=False,
    scale_mult=getattr(Settings, "panel_scale", 1.0),
)
panel.show()
panel.ensure_on_screen()  # Qt thread only
```

### Update from worker threads (thread-safe)

Any thread can push partial updates without coordinating with the GUI thread.

```python
# e.g. inside a BaseThread.loop() or other worker logic
panel.update(
    new_text="80 km/h",
    cc_enabled=True,
    cc_mode="Cruise control",
)

# ACC enabled with distance visualization:
panel.update(
    acc_enabled=True,
    distance_to_lead=3,  # 1..4
)

# ACC lock acquired:
panel.update(
    acc_locked=True,
    acc_truck=False,      # True if lead vehicle should be treated as a truck
)

# AEB warning (triggers blinking):
panel.update(AEB_warn=True)
panel.update(AEB_warn=False)  # blink may continue briefly (cooldown)
```

## Implementation notes / conventions

- **Valid `cc_mode` strings**
  - The implementation currently special-cases `"Speed limiter"` and `"Cruise control"` for icon + color selection. Other values fall back to a placeholder icon and default cruise-control color when enabled.

- **ACC “distance lines”**
  - The panel clamps `distance_to_lead` to 1–4 for rendering.
  - When ACC is enabled, the distance lines are shown even before lock, to give immediate feedback when the user changes the distance setting.
  - When locked, the vehicle icon is shown alongside the lines; before lock, only the lines may be shown (depending on current logic).

- **AEB blinking**
  - Blinking is driven by a `QTimer` on the GUI thread.
  - Timing is expressed in frames at 60 Hz to keep a stable cadence.

- **Don’t block the GUI thread**
  - Keep updates small; do heavy work in worker threads and only publish the final UI state through `update()`.
  - The panel is `WA_ShowWithoutActivating` so `show()` cannot restore a minimised main window. The 100 ms main-window poll only calls `show()` when the panel is hidden.

## ACC distance lines and vehicle cutout

Lines are cached per distance setting. Vehicle cutout uses DestinationOut on an offscreen buffer each frame; pixmaps at max scale, drawn at animated scale. Bbox from settled targets keeps cache keys stable.

## Caches

Every cache is keyed by what it draws (sprite, size, colour, DPR; pixmaps by `cacheKey()`, never `id()`, which a
freed pixmap hands to the next one), so ACC lock, lead car/truck and AEB changes only pick the current icon and
reuse the rest. Only a scale or DPR change clears them. Clearing them on every lock or lead change used to rebuild
the cutout masks in per-pixel Python loops: 70 to 115 ms of GUI thread per change at 175 % scaling, repeated in
city traffic. The masks are now built with Qt blits (separable max filter as `CompositionMode_Lighten` on an opaque
grey copy, an exact max) and byte slicing, pixel for pixel what the loops made (`tests/test_cc_panel_masks.py`).

## Close-follow warning

`update(close_warn=True)` turns the tracked vehicle the warning orange (`WARN_COLOR`, shared with the lane lines
and the bar corners) and moves it to the closest slot, where gap 1 draws it, over the distance lines. The lines
keep showing the full wanted gap behind it in their own colour, exactly as without the warning, and a plain
warning triangle in the same orange stands on the closest line in front of the vehicle's bumper, set in a clear
ring of panel background (`_CLOSE_TRI_HALO_PX`) so it reads apart from the vehicle and the lines.

History: the first version, an orange vehicle on the wanted-gap lines, read to testers as an ACC fault. The
vehicle then kept its own colour with the triangle alone (2026-11-19), and on v1.2.0-preview.1 drivers could not
tell the warning was there, so Lukas brought the orange vehicle back next to the triangle (2026-11-28), counting
on the triangle to read as a warning rather than a fault. The closest line stays in its own colour by decision
(a Discord suggestion to turn it orange was declined): the lines show only the gap setting. The flag comes from
`ACCData.close_follow_warn` (`core/acc/README.md` section 11).

- Only while the distance lines show and a vehicle is tracked. No lines (ACC option off, speed limiter mode) or
  an AEB flash: nothing changes.
- The vehicle jumps to the front and back, no glide: the warning is part of the vehicle animation's layout key.
  While it shows, a gap change moves only the lines; the vehicle stays in front.
- Cost: the triangle, one more tinted vehicle pixmap, and at most one more cached line layer (the layer's box
  follows the vehicle's slot). The cutout masks are the plain ones.

## Traffic light

`update(light=("red" or "green", whole seconds))` or `light=None`. Drawn by `light.py` on the lead speed's line, from
the left edge a two-digit set speed has, so neither a third digit nor a lead moves it. It slides up from behind the
set speed like the lead speed, in 0.75 s both ways: a passed light must not linger for the lead's 2 s. The design is
Lukas's (2026-12-29): a standard traffic light cropped around the lit lamp, which never moves. Red keeps the
housing's top, green its bottom; the cut end fades out over a dimmed sliver of the yellow lamp, so the outline tells
the colour too. The seconds are plain white.

- Shown whatever the CC state or mode, with or without a lead; an AEB flash hides it until the flash ends.
- Red and green are not the AEB red or the limiter green, so neither reads as one of those.
- A horizontal version for US lights was tried and dropped: vertical is the norm there too, the buffer does not say
  how a light hangs, and it is wider.
- Tightest case: two-digit seconds beside a lead at 100 km/h or more, about 5 px apart at 100 % scaling.

## Lane lines (LDW / LKA)

`update(lane_state=..., lane_side=...)` draws one slanted line on each side of the distance lines, on their
perspective, only while the distance lines show (ACC in cruise control mode, no AEB flash). `core/lane_departure/display.py`
is the Qt-free part, shared with the bottom bar's corners (`core/sending_thread/README.md`): it maps the lane departure thread's `watch_reason` and FFB plugin status to a state, and holds the
per-side style weights.

| State | Look | When |
|---|---|---|
| `off` | no lines (as before) | LDW and LKA off, no map or lane, stale or paused data, plugin missing or not hooked |
| `disabled` | white, 30 % | lane known, system stands down: speed gate, sharp bend, fork, merge, route end, lane settle, hard braking, AEB, reverse |
| `standby` | full white | armed; the mutes of one close call (blinker, deliberate steering, swerve, returning) stay standby so a lane change does not flicker |
| warning | dark orange, steady, slightly wider, that side only | LDW rumbling (`firing_side`) or an LKA pulse steering away from that line |
| alert | red, blinking at 4 Hz, slightly wider, that side only | the same toward a lane side traffic makes unsafe (`firing_alert`, `core/lane_departure/README.md`, Side traffic) |

- A warning shows at once and stays 1 s after LDW/LKA stops, so the driver can tell it was MonoCruise and not the game.
  Firing again inside that second restarts it; the other side firing takes over at once. An alert is a warning:
  same hold, and once an episode is an alert it stays one to its end; its blink starts lit. Colours and the blink
  live in `display.py` (`WARN_COLOR`, `ALERT_COLOR`, `BLINK_S`), shared with the bar's corners.
- Other changes must hold 0.4 s before they show (a lane-settle or stale blip never reaches the screen), then fade over 0.25 s.
- An unknown detector reason reads as `disabled`: the panel never shows armed on a guess. Add new detector reasons to a
  bucket in `core/lane_departure/display.py`.
- Blue lane lines are reserved for a later mode; LDW and LKA stay white and red.
- Cost: two pen strokes per paint, no caches. `_lane_timer` is single-shot and only runs while a fade, settle or hold
  is pending.

## Lead speed indicator

Text rasterized for fractional blit; Gaussian eraser matches HTML prototype. Visibility follows lead_vehicle_speed is not None, not ACC lock.
