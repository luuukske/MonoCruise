"""TruckersMP's per-player collision flag: an overlap test (TruckersMP, 2026-12-15), used by nothing.

Plugin 1.0.6 asks ``CanCollideWith`` both ways round for every remote rig and sets
four slot flag bits (tmp_plugin/README.md, "Collision flag"). The decoder, the clip
form and the probe must carry them; core/radar/README.md §18 keeps AEB off them.
"""
from __future__ import annotations

import re
import struct
from dataclasses import replace
from pathlib import Path

from core.radar import tmp_sdk
from tools import tmp_collide_analyze as an
from tools import tmp_sdk_probe as probe

_REPO = Path(__file__).resolve().parents[1]
_BASE = tmp_sdk.FLAG_PLACEMENT | tmp_sdk.FLAG_LINEAR | tmp_sdk.FLAG_ANGULAR | tmp_sdk.FLAG_SAMPLED
_CAN = tmp_sdk.FLAG_COLLIDE_KNOWN | tmp_sdk.FLAG_COLLIDE | tmp_sdk.FLAG_COLLIDE_REV_KNOWN | tmp_sdk.FLAG_COLLIDE_REV
_CANNOT = tmp_sdk.FLAG_COLLIDE_KNOWN | tmp_sdk.FLAG_COLLIDE_REV_KNOWN


def _body(x: float, z: float, vz: float, kind: int, flags: int, distance: float = 0.0,
          updates: int = 50, rig: int = 1) -> tuple:
    return (x, 1.0, z, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, vz, 0.0, 0.0, 0.0,
            20.0, updates, distance, kind, flags, rig)


def _sdk(hb: int, t: float, bodies: list[tuple]) -> bytes:
    head = tmp_sdk.HEADER.pack(tmp_sdk.VEHICLES_VERSION, hb, int(round(t * 1e6)), 0xFFFF, len(bodies), 1)
    return head + b"".join(tmp_sdk.SLOT.pack(*b) for b in bodies)


def _state(hb: int, in_zone: bool, events: int = 0) -> bytes:
    return struct.pack("=IIBBHHH", 2, hb, 1, int(in_zone), 3, 0, events)


def test_the_decoder_reads_the_bits_the_plugin_writes():
    src = (_REPO / "tmp_plugin" / "src" / "main.cpp").read_text(encoding="utf-8")
    for name, value in (("kFlagCollideKnown", tmp_sdk.FLAG_COLLIDE_KNOWN), ("kFlagCollide", tmp_sdk.FLAG_COLLIDE),
                        ("kFlagCollideRevKnown", tmp_sdk.FLAG_COLLIDE_REV_KNOWN),
                        ("kFlagCollideRev", tmp_sdk.FLAG_COLLIDE_REV)):
        assert re.search(rf"\b{name}\s*=\s*(\d+);", src).group(1) == str(value)
    assert "local.CanCollideWith( remote )" in src and "remote.CanCollideWith( local )" in src


def test_each_answer_is_three_valued_and_an_old_plugin_reads_unknown():
    frame = tmp_sdk.decode_frame(_sdk(7, 1.0, [
        _body(0.0, 0.0, 0.0, tmp_sdk.KIND_TRACTOR, _BASE),
        _body(5.0, 0.0, 0.0, tmp_sdk.KIND_TRACTOR, _BASE | _CAN),
        _body(9.0, 0.0, 0.0, tmp_sdk.KIND_TRACTOR, _BASE | _CANNOT),
        _body(13.0, 0.0, 0.0, tmp_sdk.KIND_TRACTOR,
              _BASE | tmp_sdk.FLAG_COLLIDE_KNOWN | tmp_sdk.FLAG_COLLIDE | tmp_sdk.FLAG_COLLIDE_REV_KNOWN),
    ]))
    answers = [(b.can_collide, b.can_collide_rev) for b in frame.bodies]
    assert answers == [(None, None), (True, True), (False, False), (True, False)]


def test_clips_keep_the_answers():
    frame = tmp_sdk.decode_frame(_sdk(7, 1.0, [_body(5.0, 0.0, -3.0, tmp_sdk.KIND_TRACTOR, _BASE | _CANNOT)]), 1.05)
    back = tmp_sdk.decode_frame(tmp_sdk.encode_frame(frame))
    assert back == frame and back.bodies[0].can_collide is False


def test_no_controller_reads_the_flag():
    """§18: it says whether two rigs overlap, not whether a player is solid, so nothing may act on it."""
    hits = []
    for path in (_REPO / "core").rglob("*.py"):
        if path.name == "tmp_sdk.py" and path.parent.name == "radar":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"can_collide|FLAG_COLLIDE|CanCollideWith", text):
            hits.append(str(path.relative_to(_REPO)))
    assert hits == []


def test_a_recording_with_zone_state_survives_the_round_trip_and_old_ones_still_read(tmp_path):
    rec = probe.Record(1.0, 1_000_000, False, True, 0.0, 1.0, 0.0, 10.0, 0.0, 0.0, 0.0,
                       b"traffic", None, b"sdk", _state(5, True))
    path = tmp_path / "v2.bin"
    with open(path, "wb") as f:
        f.write(probe.FILE_MAGIC)
        probe.write_record(f, rec)
    assert list(probe.read_records(path)) == [rec]

    old = tmp_path / "v1.bin"
    with open(old, "wb") as f:
        f.write(probe.FILE_MAGIC_V1)
        f.write(probe.RECORD.pack(1.0, 1_000_000, 0, 1, 0, 0.0, 1.0, 0.0, 10.0, 0.0, 0.0, 0.0))
        for blob in (b"traffic", None, b"sdk"):
            probe._write_blob(f, blob)
    (read,) = probe.read_records(old)
    assert read.state is None and read.sdk == b"sdk"


def _drive() -> list[probe.Record]:
    """Ego drives +z into a zone at 20 s. True reads as ghosted (measured 2026-12-10): a head-on truck reading
    true passes at 16 s, a rig parked in the zone reads true from 15 s, a truck spawns at 30 s, solid 4 s later."""
    records = []
    for n in range(40 * 20):
        t = n / 20.0
        ego_z = 10.0 * t
        local = _body(0.0, ego_z, 10.0, tmp_sdk.KIND_LOCAL_TRACTOR, _BASE, rig=0)
        bodies = [local]
        oncoming_z = 400.0 - 15.0 * t
        if 0.0 < oncoming_z - ego_z < 200.0:
            bodies.append(_body(0.0, oncoming_z, -15.0, tmp_sdk.KIND_TRACTOR, _BASE | _CAN,
                                distance=oncoming_z - ego_z, rig=1))
        parked_z = 210.0
        if abs(parked_z - ego_z) < 200.0:
            flags = _BASE | (_CAN if t >= 15.0 else _CANNOT)
            bodies.append(_body(4.0, parked_z, 0.0, tmp_sdk.KIND_TRACTOR, flags,
                                distance=abs(parked_z - ego_z), rig=2))
        if t >= 30.0:
            flags = _BASE | (_CAN if t < 34.0 else _CANNOT)
            bodies.append(_body(4.0, ego_z + 3.0, 10.0, tmp_sdk.KIND_TRACTOR, flags, distance=5.0,
                                updates=int((t - 30.0) * 5), rig=3))
        records.append(probe.Record(
            t, int(t * 1e6), False, True, 0.0, 1.0, ego_z, 10.0, 0.0, 0.0, 0.0, b"", None,
            _sdk(n + 1, t, bodies), _state(n + 1, t >= 20.0, 1 if t >= 20.0 else 0),
        ))
    return records


def test_the_analyzer_finds_the_synthetic_drive():
    run, lines = an.analyze(_drive())
    text = "\n".join(lines)

    assert len(run.tracks) == 3, "one track per truck: the predictor must follow a 15 m/s head-on truck"
    assert run.zone_changes == [(20.0, True)]
    assert "both orders agree on 100.0%" in text

    closing = next(ln for ln in lines if ln.startswith("true while closing on ego outside a zone"))
    assert ", 2 trucks, 2 episodes" in closing, "the head-on truck and the rig parked in the zone ahead"

    spawn = next(i for i, ln in enumerate(lines) if ln.startswith("spawned near ego"))
    assert ": 1 trucks;" in lines[spawn]
    assert lines[spawn + 1].strip().startswith("0-   2 s") and "100.0%" in lines[spawn + 1]
    assert lines[spawn + 3].strip().startswith("5-  10 s") and "  0.0%" in lines[spawn + 3]

    flips = next(ln for ln in lines if ln.startswith("flips of the local-asks answer"))
    assert flips.endswith(": 2")
    assert any("-> true" in ln and "ego out" in ln for ln in lines), "parked rig flips before ego enters"


def test_the_analyzer_says_so_when_the_plugin_gave_no_answers():
    old = [replace(r, sdk=bytes(_strip_collision(r.sdk))) for r in _drive()[:100]]
    _, lines = an.analyze(old)
    assert lines[-1].startswith("no collision answers")


def _strip_collision(raw: bytes) -> bytearray:
    out = bytearray(raw)
    count = tmp_sdk.HEADER.unpack_from(raw, 0)[4]
    for i in range(count):
        out[tmp_sdk.HEADER.size + i * tmp_sdk.SLOT.size + 77] &= 0x0F
    return out
