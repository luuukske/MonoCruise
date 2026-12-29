"""Record and check the traffic light buffer of ETS2LA's plugin, for the light countdown.

    python tools/semaphore_probe.py record
    python tools/semaphore_probe.py analyze [file]

Reads three shared memory blocks and writes none; never imports ``core.settings``.
Recordings go to ``tools/semaphore_runs/`` (gitignored) and hold only ego's pose,
the lights and whether TruckersMP is connected.
"""

from __future__ import annotations

import argparse
import ctypes
import gzip
import math
import struct
import sys
import time
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.radar.scs_pose import layout_supported, pose_from_buffer  # noqa: E402
from core.radar.tmp_state import TmpStateReader  # noqa: E402
from core.traffic_light.buffer import BUFFER_NAME, BUFFER_SIZE, GATE, LIGHT, SLOT, SLOTS, Light, decode  # noqa: E402
from core.traffic_light.match import LaneStart, LightHold, lane_starts, light_of, pick, shown  # noqa: E402

RUNS_DIR = Path(__file__).resolve().parent / "semaphore_runs"
_POSE_NAME = "Local\\SCSTelemetry"
_POSE_SIZE = 4096
_MAGIC = b"MCSEM1\n"
# wall s, sim us, paused, TruckersMP connected, x, y, z, yaw rad, speed m/s, torn read
_HEAD = struct.Struct("<dQ??3dff?")
_RATE_HZ = 10.0

STATES = {0: "off", 1: "amber to red", 2: "red", 4: "amber to green", 8: "green", 32: "sleep"}
GATE_STATES = {0: "closing", 1: "closed", 2: "opening", 3: "open"}

@dataclass(frozen=True)
class Frame:
    t: float
    sim_s: float
    paused: bool
    tmp: bool
    x: float
    y: float
    z: float
    yaw: float
    speed: float
    torn: bool
    raw: bytes

    @property
    def forward(self) -> tuple[float, float]:
        return -math.sin(self.yaw), -math.cos(self.yaw)


class ReadOnlyBlock:
    """Copies a named block through a read-only view, opened per read so a game restart is seen."""

    def __init__(self, name: str, size: int) -> None:
        self._name, self._size = name, size
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.OpenFileMappingW.restype = ctypes.c_void_p
        k.OpenFileMappingW.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
        k.MapViewOfFile.restype = ctypes.c_void_p
        k.MapViewOfFile.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_size_t]
        k.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
        k.CloseHandle.argtypes = [ctypes.c_void_p]
        self._k = k

    def read(self, copies: int = 1) -> list[bytes] | None:
        read_only = 0x0004
        handle = self._k.OpenFileMappingW(read_only, False, self._name)
        if not handle:
            return None
        try:
            view = self._k.MapViewOfFile(handle, read_only, 0, 0, self._size)
            if not view:
                return None
            try:
                return [ctypes.string_at(view, self._size) for _ in range(copies)]
            finally:
                self._k.UnmapViewOfFile(view)
        finally:
            self._k.CloseHandle(handle)


def record(out: Path | None, minutes: float | None) -> int:
    lights, pose_block, tmp = ReadOnlyBlock(BUFFER_NAME, BUFFER_SIZE), ReadOnlyBlock(_POSE_NAME, _POSE_SIZE), TmpStateReader()
    RUNS_DIR.mkdir(exist_ok=True)
    path = out or RUNS_DIR / f"{time.strftime('%Y%m%dT%H%M%S')}.sem.gz"
    print(f"recording to {path.name}; Ctrl+C to stop")
    started = time.monotonic()
    frames, shown, flushed, missing = 0, 0.0, started, ""
    try:
        with gzip.open(path, "wb", compresslevel=5) as fh:
            fh.write(_MAGIC)
            while minutes is None or time.monotonic() - started < minutes * 60.0:
                now = time.monotonic()
                got, block = lights.read(copies=2), pose_block.read()
                pose = pose_from_buffer(block[0]) if block and layout_supported(block[0]) else None
                reason = "no light buffer (is the game running?)" if got is None else "no truck yet" if pose is None else ""
                if reason:
                    if reason != missing:
                        print(reason)
                    missing = reason
                    time.sleep(0.5)
                    continue
                missing = ""
                state = tmp.read(now)
                frame = Frame(now, pose.simulated_time_us / 1e6, pose.paused, state.fresh and state.connected,
                              pose.x, pose.y, pose.z, pose.yaw_norm * 2.0 * math.pi, pose.speed, got[0] != got[1], got[1])
                fh.write(_HEAD.pack(frame.t, pose.simulated_time_us, frame.paused, frame.tmp, frame.x, frame.y,
                                    frame.z, frame.yaw, frame.speed, frame.torn))
                fh.write(frame.raw)
                frames += 1
                if now - shown >= 1.0:
                    shown = now
                    print(_status(frame, frames))
                if now - flushed >= 10.0:
                    flushed = now
                    fh.flush()
                time.sleep(max(0.0, 1.0 / _RATE_HZ - (time.monotonic() - now)))
    except KeyboardInterrupt:
        pass
    finally:
        tmp.close()
    print(f"\n{frames} frames saved. Next: python tools/semaphore_probe.py analyze")
    return 0


def _status(frame: Frame, frames: int) -> str:
    fx, fz = frame.forward
    ahead = []
    found = decode(frame.raw)
    for light in found:
        dx, dz = light.x - frame.x, light.z - frame.z
        along = dx * fx + dz * fz
        if light.kind == LIGHT and along > 0.0 and light.forward[0] * fx + light.forward[1] * fz > 0.9:
            ahead.append((math.hypot(dx, dz), light))
    ahead.sort(key=lambda a: a[0])
    text = ", ".join(f"{STATES.get(a.state, a.state)} {a.remaining:.0f} s at {d:.0f} m" for d, a in ahead[:3])
    return (f"{frames:6d}  {frame.speed * 3.6:3.0f} km/h  {'TMP' if frame.tmp else 'SP '}  "
            f"{len(found):2d} in buffer  facing you: {text or 'none'}")


def load(path: Path) -> list[Frame]:
    """Every whole frame; a recording cut off mid-write keeps what came before."""
    data = zlib.decompressobj(wbits=31).decompress(path.read_bytes())
    if not data.startswith(_MAGIC):
        raise SystemExit("not a traffic light recording")
    frames, size = [], _HEAD.size + BUFFER_SIZE
    for at in range(len(_MAGIC), len(data) - size + 1, size):
        t, sim_us, paused, tmp, x, y, z, yaw, speed, torn = _HEAD.unpack_from(data, at)
        frames.append(Frame(t, sim_us / 1e6, paused, tmp, x, y, z, yaw, speed, torn,
                            data[at + _HEAD.size:at + size]))
    return frames


def quaternion_votes(lights: list[Light]) -> Counter:
    """Lights stand upright, so the two near-zero parts name the order."""
    votes: Counter = Counter()
    for light in lights:
        a, b, c, d = (abs(v) for v in light.quat)
        if b < 0.02 and d < 0.02 < min(a, c):
            votes["w, x, y, z"] += 1
        elif a < 0.02 and c < 0.02 < min(b, d):
            votes["x, y, z, w"] += 1
        else:
            votes["unclear"] += 1
    return votes


def analyze(path: Path, game: str, with_map: bool) -> int:
    frames = load(path)
    if len(frames) < 2:
        raise SystemExit("recording is empty")
    for name, part in (("SINGLEPLAYER", [f for f in frames if not f.tmp]), ("TRUCKERSMP", [f for f in frames if f.tmp])):
        if part:
            print(f"\n== {name}: {len(part)} frames ==")
            _report_buffer(part)
            _report_time(part)
            if with_map:
                _report_match(part, game)
    return 0


def _report_buffer(frames: list[Frame]) -> None:
    kinds, states, votes, gaps, far = Counter(), Counter(), Counter(), 0, []
    empty_kinds, dirty = Counter(), 0
    for frame in frames[::5]:
        found = decode(frame.raw)
        votes += quaternion_votes([a for a in found if a.kind == LIGHT])
        used = {a.slot for a in found}
        gaps += bool(used) and max(used) + 1 != len(used)
        for slot in set(range(SLOTS)) - used:
            raw = frame.raw[slot * SLOT.size:(slot + 1) * SLOT.size]
            empty_kinds[SLOT.unpack(raw)[9]] += 1
            dirty += any(raw)
        for a in found:
            kinds["light" if a.kind == LIGHT else "gate"] += 1
            states[STATES.get(a.state, f"? {a.state}") if a.kind == LIGHT else "gate " + GATE_STATES.get(a.state, f"? {a.state}")] += 1
        far += [math.hypot(a.x - frame.x, a.z - frame.z) for a in found]
        if len(found) == SLOTS:
            kinds["full buffer"] += 1
    print("kinds:", dict(kinds))
    print("rotation order:", dict(votes))
    print(f"empty slots: type values {dict(empty_kinds)}, {dirty} not all zero, {gaps} frames with a gap between used slots")
    print("states:", dict(states))
    if far:
        far.sort()
        print(f"distance: median {far[len(far) // 2]:.0f} m, furthest {far[-1]:.0f} m")
    print(f"copies changed while reading: {sum(f.torn for f in frames)}")


def _report_time(frames: list[Frame]) -> None:
    wall, sim, still = defaultdict(list), defaultdict(list), Counter()
    changes, left, lengths = Counter(), defaultdict(list), defaultdict(list)
    seen: dict = {}
    begun: dict = {}
    paused_moves = 0
    for before, frame in zip(frames, frames[1:]):
        gap = frame.t - before.t
        if gap > 1.0:
            seen, begun = {}, {}
            continue
        now = {a.key: a for a in decode(frame.raw)}
        for key, a in now.items():
            b = seen.get(key)
            if b is None:
                continue
            if a.state != b.state:
                changes[b.state, a.state, key[0]] += 1
                left[key[0], b.state].append(b.remaining)
                if key in begun:
                    lengths[key[0], b.state].append(frame.t - begun[key])
                begun[key] = frame.t
                continue
            fell = b.remaining - a.remaining
            if frame.paused:
                paused_moves += abs(fell) > 1e-3
            elif abs(fell) < 1e-4:
                still[key[0], a.state] += 1
            elif 0.0 < fell < 1.0:
                wall[key[0], a.state].append(fell / gap)
                if frame.sim_s > before.sim_s:
                    sim[key[0], a.state].append(fell / (frame.sim_s - before.sim_s))
        seen = now
        begun = {k: v for k, v in begun.items() if k in now}
    names = lambda kind, state: (STATES if kind == LIGHT else GATE_STATES).get(state, str(state))  # noqa: E731
    print("countdown, seconds lost per second (median over real time / simulated time):")
    for kind, state in sorted(set(wall) | set(still)):
        w, s = _median(wall[kind, state]), _median(sim[kind, state])
        print(f"  {'light' if kind == LIGHT else 'gate':5s} {names(kind, state):15s} {w:.2f} / {s:.2f}"
              f"  ({len(wall[kind, state])} steps, {still[kind, state]} without change)")
    print(f"moved while paused: {paused_moves}")
    print("state changes (time still shown just before, length of the whole phase):")
    for (old, new, kind), n in sorted(changes.items()):
        phase = _median(lengths[kind, old])
        print(f"  {names(kind, old):15s} -> {names(kind, new):15s} {n:4d}x  left {_median(left[kind, old]):.1f} s"
              f"  phase {phase:.1f} s")


def _median(values: list[float]) -> float:
    return sorted(values)[len(values) // 2] if values else math.nan


def _report_match(frames: list[Frame], game: str) -> None:
    """Replay the panel's own chain and compare what it showed with the light ego then drove past."""
    from core.road_layout.ego_route import EgoRouter
    from tools.map_replay import game_map

    gm = game_map(game, tmp=frames[0].tmp)
    if gm is None:
        print("map not installed, no matching check")
        return
    router, hold, box, window, starts, half = EgoRouter(), LightHold(), None, None, [], 400.0
    # (metres driven, time, light key or None, what the panel says or None)
    panel: list[tuple[float, float, tuple | None, tuple[str, float] | None]] = []
    crossed: list[tuple[float, tuple]] = []
    travelled, last, cost = 0.0, None, 0.0
    for frame in frames:
        lights = decode(frame.raw)
        if last is not None:
            step = math.hypot(frame.x - last.x, frame.z - last.z)
            travelled += step + (1000.0 if step > 50.0 else 0.0)
        if box is None or not (box[0] + 260 < frame.x < box[1] - 260 and box[2] + 260 < frame.z < box[3] - 260):
            box = (frame.x - half, frame.x + half, frame.z - half, frame.z + half)
            window = gm.lanes_in_box(*box)
            starts = lane_starts(window)
        if last is not None and 0.05 < step < 10.0:
            near = _crossed(last, frame, starts, lights)
            if near is not None:
                crossed.append((travelled, near.key))
        last = frame
        route = router.step(window, frame.x, frame.y, frame.z, *frame.forward)
        began = time.perf_counter()
        light = hold.step(hit[1] if (hit := pick(route, starts, lights)) else None, lights, frame.t)
        cost = max(cost, time.perf_counter() - began)
        said = shown(light)
        panel.append((travelled, frame.t, light.key if said else None, said))
    print(f"lights driven past: {len(crossed)}, slowest match {cost * 1e3:.1f} ms")
    for metres in (150, 100, 60, 30, 10):
        tally: Counter = Counter()
        for at, key in crossed:
            row = min((p for p in panel if p[0] <= at), key=lambda p: abs(at - p[0] - metres), default=None)
            if row is not None and abs(at - row[0] - metres) <= 8.0:
                tally["right" if row[2] == key else "hidden" if row[2] is None else "WRONG"] += 1
        print(f"  {metres:3d} m before: {dict(tally)}")
    _report_countdown(panel)


def _report_countdown(panel: list) -> None:
    """How often the light came and went, and whether its seconds ever ran backwards."""
    episodes, jumps, last = 0, [], None
    for _at, t, key, said in panel:
        if key is not None and (last is None or last[1] != key):
            episodes += 1
        elif key is not None and last[2][0] == said[0]:
            jumps.append(abs((last[2][1] - said[1]) - (t - last[0])))
        last = (t, key, said) if key is not None else None
    worst = max(jumps, default=0.0)
    print(f"shown {episodes} times; worst jump of a running countdown {worst:.2f} s over {len(jumps)} frames")


def _crossed(last: Frame, frame: Frame, starts: list[LaneStart], lights: list[Light]) -> Light | None:
    """The light whose lane start ego just rolled over."""
    fx, fz = frame.forward
    best = None
    for s in starts:
        if s.dx * fx + s.dz * fz < 0.9:
            continue
        before = (last.x - s.x) * s.dx + (last.z - s.z) * s.dz
        after = (frame.x - s.x) * s.dx + (frame.z - s.z) * s.dz
        across = abs((frame.x - s.x) * s.dz - (frame.z - s.z) * s.dx)
        if before < 0.0 <= after and across < 1.8 and (best is None or across < best[0]):
            best = (across, s)
    return light_of(best[1], lights) if best is not None else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record", help="log the lights and ego's pose while you drive")
    rec.add_argument("--out", type=Path)
    rec.add_argument("--minutes", type=float, help="stop by itself after this long")
    ana = sub.add_parser("analyze", help="answer the open questions from a recording")
    ana.add_argument("file", type=Path, nargs="?", help="default: the newest recording")
    ana.add_argument("--game", default="ets2", choices=("ets2", "ats"))
    ana.add_argument("--no-map", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "record":
        return record(args.out, args.minutes)
    path = args.file or max(RUNS_DIR.glob("*.sem.gz"), key=lambda p: p.stat().st_mtime, default=None)
    if path is None:
        raise SystemExit("no recording yet: run record first")
    return analyze(path, args.game, not args.no_map)


if __name__ == "__main__":
    raise SystemExit(main())
