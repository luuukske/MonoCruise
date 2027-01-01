"""Reads only the telemetry fields MonoCruise uses from the SCS block (core/telemetry_thread/README.md)."""

from __future__ import annotations

import logging
import struct

logger = logging.getLogger(__name__)

SHM_NAME = "Local\\SCSTelemetry"
# Fields of this plugin revision; any other one is read through truck_telemetry.
REVISION = 12
_REVISION_AT = 40
_TRAILERS = 10
_STRING = 64

# name: (offset, format), by offset. An array reads as a tuple, unlike truck_telemetry's list.
_FIELDS: dict[str, tuple[int, str]] = {
    "sdkActive": (0, "?"), "paused": (4, "?"), "simulatedTime": (16, "Q"),
    "telemetry_plugin_revision": (40, "I"), "game": (52, "I"),
    "telemetry_version_game_major": (56, "I"), "telemetry_version_game_minor": (60, "I"),
    "gears": (68, "I"), "truckWheelCount": (80, "I"), "retarderBrake": (108, "I"),
    "truck_wheelSubstance": (120, "16I"), "gear": (504, "i"), "gearDashboard": (508, "i"),
    "engineRpmMax": (740, "f"), "gearDifferential": (744, "f"), "cargoMass": (748, "f"),
    "truckWheelRadius": (752, "16f"), "gearRatiosForward": (816, "24f"), "speed": (948, "f"),
    "engineRpm": (952, "f"), "userThrottle": (960, "f"), "userBrake": (964, "f"), "userClutch": (968, "f"),
    "gameSteer": (972, "f"), "gameThrottle": (976, "f"), "gameBrake": (980, "f"), "gameClutch": (984, "f"),
    "cruiseControlSpeed": (988, "f"), "airPressure": (992, "f"), "brakeTemperature": (996, "f"),
    "fuel": (1000, "f"), "speedLimit": (1068, "f"), "truck_wheelVelocity": (1136, "16f"),
    "truck_wheelLift": (1328, "16f"), "truckWheelSteerable": (1500, "16?"), "parkBrake": (1566, "?"),
    "motorBrake": (1567, "?"), "wipers": (1577, "?"), "blinkerLeftActive": (1578, "?"),
    "blinkerRightActive": (1579, "?"), "lightsHazards": (1588, "?"), "truckWheelOnGround": (1590, "16?"),
    "truckHookPositionX": (1664, "f"), "truckHookPositionZ": (1672, "f"), "truckWheelPositionX": (1676, "16f"),
    "truckWheelPositionZ": (1804, "16f"), "coordinateX": (2200, "d"),
    "coordinateY": (2208, "d"), "coordinateZ": (2216, "d"), "rotationX": (2224, "d"), "rotationY": (2232, "d"),
}
_TRUCK_ID_AT = 2428
_SUBSTANCES_AT, _SUBSTANCES = 4400, 25
_TRAILERS_AT, _TRAILER_SIZE = 6000, 1560
_TRAILER_FIELDS: dict[str, tuple[int, str]] = {
    "wheelOnGround": (64, "16?"), "attached": (80, "?"), "wheelCount": (148, "I"), "wheelVelocity": (232, "16f"),
    "wheelRadius": (552, "16f"), "hookPositionX": (664, "f"), "hookPositionZ": (672, "f"),
    "wheelPositionZ": (804, "16f"), "worldX": (872, "d"), "worldZ": (888, "d"), "rotationX": (896, "d"),
}
SIZE = _TRAILERS_AT + _TRAILERS * _TRAILER_SIZE


class _Plan:
    """One unpack for a whole field table: gaps are skipped in the format."""

    def __init__(self, fields: dict[str, tuple[int, str]]) -> None:
        self.names = list(fields)
        fmt, at, index = "<", 0, 0
        self._one: list[tuple[str, int]] = []
        self._many: list[tuple[str, slice]] = []
        for name, (offset, kind) in sorted(fields.items(), key=lambda item: item[1][0]):
            count = int(kind[:-1] or 1)
            fmt += f"{offset - at}x{kind}"
            at = offset + struct.calcsize("<" + kind)
            if count == 1:
                self._one.append((name, index))
            else:
                self._many.append((name, slice(index, index + count)))
            index += count
        self._struct = struct.Struct(fmt)

    def read(self, data: bytes, offset: int = 0) -> dict:
        values = self._struct.unpack_from(data, offset)
        out = {name: values[i] for name, i in self._one}
        for name, span in self._many:
            out[name] = values[span]
        return out


_TRAILER = _Plan(_TRAILER_FIELDS)


def _text(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("utf-8", "replace")


class BlockDecoder:
    """Turns one copy of the block into the fields; text is decoded again only when its bytes change.

    ``extra`` is for fields only the telemetry thread may name."""

    def __init__(self, extra: dict[str, tuple[int, str]] | None = None) -> None:
        self.truck = _Plan({**_FIELDS, **(extra or {})})
        self._id_raw, self._id = b"", ""
        self._substances_raw, self._substances = b"", []

    def __call__(self, data: bytes) -> dict:
        out = self.truck.read(data)
        raw = data[_TRUCK_ID_AT:_TRUCK_ID_AT + _STRING]
        if raw != self._id_raw:
            self._id_raw, self._id = raw, _text(raw)
        out["truckId"] = self._id
        raw = data[_SUBSTANCES_AT:_SUBSTANCES_AT + _SUBSTANCES * _STRING]
        if raw != self._substances_raw:
            self._substances_raw = raw
            self._substances = [_text(raw[i:i + _STRING]) for i in range(0, len(raw), _STRING)]
        out["substances"] = self._substances
        # Every reader stops at the first slot that is not attached, so the list does too.
        out["trailer"] = trailers = []
        for slot in range(_TRAILERS):
            trailer = _TRAILER.read(data, _TRAILERS_AT + slot * _TRAILER_SIZE)
            if not trailer["attached"]:
                break
            trailers.append(trailer)
        return out


def agrees_with_library(data: bytes, decode: BlockDecoder) -> bool | None:
    """Every field equals truck_telemetry's own reading of the same bytes; None when it is not installed."""
    try:
        from truck_telemetry.telemetry_version import v1_12
    except ImportError:
        return None

    def same(ours: dict, theirs: dict, names) -> bool:
        # repr: a NaN must equal itself.
        return all(repr(ours[n]) == repr(tuple(theirs[n]) if isinstance(theirs[n], list) else theirs[n])
                   for n in names)

    ours, theirs = decode(data), v1_12.parse_data(data)
    return (same(ours, theirs, [*decode.truck.names, "truckId"]) and list(ours["substances"]) == list(theirs["substances"])
            and all(same(a, b, _TRAILER_FIELDS) for a, b in zip(ours["trailer"], theirs["trailer"])))


class BlockReader:
    """Owns the telemetry thread's view of the block."""

    def __init__(self, extra: dict[str, tuple[int, str]] | None = None) -> None:
        self._shm = None
        self._decode = BlockDecoder(extra)
        # None until the first block was compared with truck_telemetry.
        self._trusted: bool | None = None

    def read(self) -> dict | None:
        """The fields, or None when this plugin needs the library. Raises while the game is not running."""
        if self._trusted is False:
            return None
        if self._shm is None:
            self._shm = self._open()
        data = bytes(self._shm.buf[:SIZE])
        if len(data) < SIZE or int.from_bytes(data[_REVISION_AT:_REVISION_AT + 4], "little") != REVISION:
            self.close()
            return None
        if not data[0]:
            # Let go of the block: a closed game's memory goes away with its last reader.
            self.close()
            return {"sdkActive": False}
        if self._trusted is None:
            self._trusted = agrees_with_library(data, self._decode) is not False
            if not self._trusted:
                logger.warning("SCS telemetry layout not recognised, reading it through the library")
                self.close()
                return None
        return self._decode(data)

    @staticmethod
    def _open():
        from multiprocessing.shared_memory import SharedMemory
        return SharedMemory(name=SHM_NAME, create=False)

    def close(self) -> None:
        shm, self._shm = self._shm, None
        if shm is not None:
            try:
                shm.close()
            except Exception:
                logger.debug("telemetry block close failed", exc_info=True)
