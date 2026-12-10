"""Does TruckersMP's per-player collision flag tell ghosts from solid trucks, and how early?

Reads a ``tools/tmp_sdk_probe.py record`` file made with plugin 1.0.6 or newer
(tmp_plugin/README.md, "Collision flag") and reports what ``CanCollideWith``
answered for every remote truck, asked both ways round. It reports the raw answer:
on the first drive (2026-12-10) true read as "ghosted", the opposite of the docs.

- coverage: how often each call order answered, and whether the two agree
- by zone and distance: share answering true with ego inside and outside a zone
- closing: true for a truck closing on ego outside a zone. Either a ghost TruckersMP
  still holds (after a zone exit, a spawn, a zone ahead) or a solid truck misread;
  check each on the drive, with the time since ego's last zone exit
- spawns: trucks that streamed in near ego, by time since they appeared
- zone edges: the flag for trucks near ego around each zone entry and exit
- flips: when a truck's answer changes, where and how fast it was closing

    python tools/tmp_collide_analyze.py tools/tmp_sdk_runs/<file>.bin [--csv out.csv]

Stdlib only, never imports ``core.settings``. Measurement only: AEB does not use the flag.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.radar.tmp_sdk import KIND_LOCAL_TRACTOR, KIND_TRACTOR, SdkBody, decode_frame  # noqa: E402
from core.radar.tmp_state import STALE_AFTER_S, decode_state  # noqa: E402
from tools.tmp_sdk_probe import Record, read_records  # noqa: E402

BANDS_M = (5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 250.0)
TRACK_GATE_M = 6.0
TRACK_LOST_S = 1.0
CLOSING_RANGE_M = 40.0
CLOSING_MIN_MS = 2.0
SPAWN_RANGE_M = 100.0
SPAWN_MAX_UPDATES = 10
SPAWN_WINDOWS_S = (2.0, 5.0, 10.0, 30.0, math.inf)
EDGE_RANGE_M = 100.0
EDGE_WINDOWS_S = ((-30.0, -10.0), (-10.0, -3.0), (-3.0, 0.0), (0.0, 3.0), (3.0, 10.0), (10.0, 30.0))
FLIPS_SHOWN = 30
EPISODES_SHOWN = 10


@dataclass
class Sample:
    """One remote truck in one plugin write."""

    t: float
    track: int
    distance_m: float
    can: bool | None
    rev: bool | None
    zone: str
    closing_ms: float
    speed_ms: float
    since_first_s: float
    updates: int


@dataclass
class Track:
    id: int
    first_t: float
    first_distance_m: float
    first_updates: int
    last_t: float
    x: float
    z: float
    vx: float
    vz: float
    samples: list[Sample] = field(default_factory=list)

    @property
    def spawned_near(self) -> bool:
        """Streamed in near ego (join, respawn, teleport), not driven into range."""
        return self.first_distance_m <= SPAWN_RANGE_M and self.first_updates <= SPAWN_MAX_UPDATES


@dataclass
class Run:
    records: int = 0
    frames: int = 0
    with_state: int = 0
    tracks: dict[int, Track] = field(default_factory=dict)
    zone_changes: list[tuple[float, bool]] = field(default_factory=list)

    @property
    def samples(self) -> list[Sample]:
        return [s for tr in self.tracks.values() for s in tr.samples]


class _ZoneClock:
    """Zone state from recorded state blobs; fresh while the plugin heartbeat keeps advancing."""

    def __init__(self) -> None:
        self._heartbeat: int | None = None
        self._seen_at = -math.inf

    def zone(self, rec: Record) -> str:
        if not rec.state or len(rec.state) < 16:
            return "unknown"
        heartbeat = int.from_bytes(rec.state[4:8], "little")
        if heartbeat != self._heartbeat:
            self._heartbeat, self._seen_at = heartbeat, rec.t_s
        st = decode_state(rec.state, heartbeat != 0 and rec.t_s - self._seen_at <= STALE_AFTER_S)
        if not (st.fresh and st.connected):
            return "unknown"
        return "in" if st.in_no_collision_zone else "out"


def _closing(remote: SdkBody, local: SdkBody | None) -> float:
    """Speed at which the remote truck closes on ego (positive: closing), from both SDK velocities."""
    if local is None:
        return math.nan
    rx, rz = remote.x - local.x, remote.z - local.z
    dist = math.hypot(rx, rz)
    if dist < 1e-6:
        return 0.0
    return -((remote.vx - local.vx) * rx + (remote.vz - local.vz) * rz) / dist


def _distance(remote: SdkBody, local: SdkBody | None) -> float:
    """Origin to origin from the SDK poses: GetDistanceFromLocalPlayer reads 0 until a streamed-in player's first update."""
    if local is None:
        return remote.distance_m
    return math.hypot(remote.x - local.x, remote.z - local.z)


def load(records: Iterable[Record]) -> Run:
    run = Run()
    clock = _ZoneClock()
    open_tracks: list[Track] = []
    last_hb: int | None = None
    last_zone = None
    for rec in records:
        run.records += 1
        zone = clock.zone(rec)
        run.with_state += rec.state is not None and len(rec.state) >= 16
        if zone in ("in", "out"):
            if last_zone in ("in", "out") and zone != last_zone:
                run.zone_changes.append((rec.t_s, zone == "in"))
            last_zone = zone
        frame = decode_frame(rec.sdk, rec.t_s) if rec.sdk else None
        if frame is None or not frame.connected:
            continue
        hb = int.from_bytes(rec.sdk[4:8], "little")
        if hb == last_hb:
            continue
        last_hb = hb
        run.frames += 1
        t = frame.read_s
        local = next((b for b in frame.bodies if b.kind == KIND_LOCAL_TRACTOR), None)
        open_tracks = [tr for tr in open_tracks if t - tr.last_t <= TRACK_LOST_S]
        used: set[int] = set()
        for body in (b for b in frame.bodies if b.kind == KIND_TRACTOR):
            dist = _distance(body, local)
            best, best_d = None, TRACK_GATE_M
            for tr in open_tracks:
                if tr.id in used:
                    continue
                dt = t - tr.last_t
                d = math.hypot(body.x - (tr.x + tr.vx * dt), body.z - (tr.z + tr.vz * dt))
                if d < best_d:
                    best, best_d = tr, d
            if best is None:
                best = Track(len(run.tracks), t, dist, body.updates, t, body.x, body.z, 0.0, 0.0)
                run.tracks[best.id] = best
                open_tracks.append(best)
            used.add(best.id)
            best.last_t, best.x, best.z, best.vx, best.vz = t, body.x, body.z, body.vx, body.vz
            best.samples.append(Sample(
                t, best.id, dist, body.can_collide, body.can_collide_rev, zone,
                _closing(body, local), body.speed_h, t - best.first_t, body.updates,
            ))
    return run


def _pct(part: int, whole: int) -> str:
    return f"{100.0 * part / whole:5.1f}%" if whole else "    -"


def _true(samples: list[Sample], attr: str) -> tuple[int, int]:
    answered = [getattr(s, attr) for s in samples if getattr(s, attr) is not None]
    return sum(1 for a in answered if a), len(answered)


def _shares(samples: list[Sample]) -> str:
    c, n = _true(samples, "can")
    cr, nr = _true(samples, "rev")
    return f"n={len(samples):6d}  {_pct(c, n)} | {_pct(cr, nr)}"


def _band(d: float) -> int:
    return next((i for i, hi in enumerate(BANDS_M) if d < hi), len(BANDS_M))


def _band_label(i: int) -> str:
    lo = BANDS_M[i - 1] if i > 0 else 0.0
    return f"{lo:3.0f}-{BANDS_M[i]:3.0f} m" if i < len(BANDS_M) else f"{lo:3.0f}+    m"


def report_coverage(run: Run) -> list[str]:
    samples = run.samples
    both = [s for s in samples if s.can is not None and s.rev is not None]
    agree = sum(1 for s in both if s.can == s.rev)
    return [
        f"records {run.records}, plugin writes {run.frames}, with zone state {run.with_state}, "
        f"remote trucks {len(run.tracks)}, samples {len(samples)}",
        f"answered: local asks {_pct(sum(s.can is not None for s in samples), len(samples))}, "
        f"remote asks {_pct(sum(s.rev is not None for s in samples), len(samples))}; "
        f"both orders agree on {_pct(agree, len(both))} of {len(both)}",
    ]


def report_bands(run: Run) -> list[str]:
    lines = ["share answering true (local asks | remote asks), by ego zone and distance:"]
    groups: dict[tuple[str, int], list[Sample]] = defaultdict(list)
    for s in run.samples:
        groups[(s.zone, _band(s.distance_m))].append(s)
    for zone in ("in", "out", "unknown"):
        keys = sorted(k for k in groups if k[0] == zone)
        if not keys:
            continue
        lines.append({"in": "  ego in a zone:", "out": "  ego outside a zone:"}.get(zone, "  zone state unknown:"))
        for key in keys:
            lines.append(f"    {_band_label(key[1]):>11s}  {_shares(groups[key])}")
    return lines


def _episodes(samples: list[Sample], hit) -> list[list[Sample]]:
    runs, cur = [], []
    for s in samples:
        if hit(s):
            cur.append(s)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return runs


def report_closing(run: Run) -> list[str]:
    def hit(s: Sample) -> bool:
        return (s.zone == "out" and s.distance_m < CLOSING_RANGE_M and s.closing_ms > CLOSING_MIN_MS
                and (s.can is True or s.rev is True))

    def since_exit(t: float) -> str:
        last = max((t0 for t0, entered in run.zone_changes if not entered and t0 <= t), default=None)
        return f"{t - last:6.1f} s" if last is not None else "  none"

    eps = [(tr.id, ep) for tr in run.tracks.values() for ep in _episodes(tr.samples, hit)]
    closing_out = sum(1 for s in run.samples if s.zone == "out" and s.distance_m < CLOSING_RANGE_M
                      and s.closing_ms > CLOSING_MIN_MS)
    lines = [f"true while closing on ego outside a zone (within {CLOSING_RANGE_M:.0f} m, faster than "
             f"{CLOSING_MIN_MS:.0f} m/s): {sum(len(ep) for _, ep in eps)} of {closing_out} samples, "
             f"{len({tid for tid, _ in eps})} trucks, {len(eps)} episodes (a ghost TruckersMP still holds, "
             f"or a solid truck misread: check each)"]
    for tid, ep in sorted(eps, key=lambda e: min(s.distance_m for s in e[1]))[:EPISODES_SHOWN]:
        lines.append(f"  truck {tid:4d}  t {ep[0].t:9.2f}-{ep[-1].t:9.2f}  "
                     f"min {min(s.distance_m for s in ep):5.1f} m  max closing {max(s.closing_ms for s in ep):5.1f} m/s  "
                     f"truck speed {max(s.speed_ms for s in ep) * 3.6:5.1f} km/h  since exit {since_exit(ep[0].t)}")
    return lines


def report_spawns(run: Run) -> list[str]:
    near = [tr for tr in run.tracks.values() if tr.spawned_near]
    lines = [f"spawned near ego (first seen within {SPAWN_RANGE_M:.0f} m, <= {SPAWN_MAX_UPDATES} samples since "
             f"stream-in): {len(near)} trucks; share answering true by time since they appeared:"]
    lo = 0.0
    for hi in SPAWN_WINDOWS_S:
        g = [s for tr in near for s in tr.samples if lo <= s.since_first_s < hi]
        label = f"{lo:4.0f}-{hi:4.0f} s" if math.isfinite(hi) else f"{lo:4.0f}+    s"
        lines.append(f"  {label}  {_shares(g)}")
        lo = hi
    return lines


def report_edges(run: Run) -> list[str]:
    lines = [f"zone edges: {sum(e for _, e in run.zone_changes)} entries, "
             f"{sum(not e for _, e in run.zone_changes)} exits; share answering true, trucks within "
             f"{EDGE_RANGE_M:.0f} m:"]
    samples = [s for s in run.samples if s.distance_m < EDGE_RANGE_M]
    for entered in (True, False):
        times = [t for t, e in run.zone_changes if e == entered]
        if not times:
            continue
        lines.append(f"  around each {'entry' if entered else 'exit'}:")
        for lo, hi in EDGE_WINDOWS_S:
            g = [s for s in samples if any(lo <= s.t - t0 < hi for t0 in times)]
            lines.append(f"    {lo:+5.0f} to {hi:+4.0f} s  {_shares(g)}")
    return lines


def report_flips(run: Run) -> list[str]:
    flips = []
    for tr in run.tracks.values():
        prev = None
        for s in tr.samples:
            if s.can is None:
                continue
            if prev is not None and s.can != prev.can:
                flips.append(s)
            prev = s
    lines = [f"flips of the local-asks answer: {len(flips)}"]
    for s in sorted(flips, key=lambda s: s.t)[:FLIPS_SHOWN]:
        lines.append(f"  t {s.t:9.2f}  truck {s.track:4d}  -> {'true' if s.can else 'false':5s}  "
                     f"{s.distance_m:6.1f} m  closing {s.closing_ms:5.1f} m/s  ego {s.zone}")
    return lines


def analyze(records: Iterable[Record]) -> tuple[Run, list[str]]:
    run = load(records)
    lines = report_coverage(run)
    if not any(s.can is not None or s.rev is not None for s in run.samples):
        lines.append("no collision answers: plugin 1.0.5 or older, or CanCollideWith returned nothing")
        return run, lines
    for part in (report_bands, report_closing, report_spawns, report_edges, report_flips):
        lines.append("")
        lines.extend(part(run))
    return run, lines


def write_csv(run: Run, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "track", "distance_m", "can", "rev", "zone", "closing_ms", "speed_ms",
                    "since_first_s", "updates"])
        for s in sorted(run.samples, key=lambda s: (s.t, s.track)):
            w.writerow([f"{s.t:.3f}", s.track, f"{s.distance_m:.2f}", s.can, s.rev, s.zone,
                        f"{s.closing_ms:.2f}", f"{s.speed_ms:.2f}", f"{s.since_first_s:.2f}", s.updates])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("recording", type=Path)
    ap.add_argument("--csv", type=Path, help="per-sample rows for every remote truck")
    args = ap.parse_args()
    run, lines = analyze(read_records(args.recording))
    print("\n".join(lines))
    if args.csv:
        write_csv(run, args.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
