"""Traffic lights and gates from ETS2LA's plugin (``Local\\ETS2LASemaphore``), read only. See README.md."""

from __future__ import annotations

import logging
import math
import struct
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)

BUFFER_NAME = "Local\\ETS2LASemaphore"
SLOTS = 40
# Position in its 512 m sector, sector x and z, rotation w x y z, kind, seconds left, state, number.
SLOT = struct.Struct("=3f2h4fifii")
BUFFER_SIZE = SLOTS * SLOT.size
_SECTOR_M = 512.0

LIGHT, GATE = 1, 2
OFF, AMBER_TO_RED, RED, AMBER_TO_GREEN, GREEN, SLEEP = 0, 1, 2, 4, 8, 32

_RETRY_S = 1.0
# Lights that stop counting this long mean the plugin stopped writing: the numbers are old.
STALE_S = 1.5


@dataclass(frozen=True)
class Light:
    slot: int
    x: float
    y: float
    z: float
    quat: tuple[float, float, float, float]
    kind: int
    remaining: float
    state: int
    number: int

    @property
    def key(self) -> tuple[int, int, int, int]:
        """The same light across frames: its number repeats at every junction."""
        return self.kind, self.number, round(self.x), round(self.z)

    @property
    def forward(self) -> tuple[float, float]:
        """Travel direction (x, z) of the traffic it controls."""
        yaw = 2.0 * math.atan2(self.quat[2], self.quat[0])
        return -math.sin(yaw), -math.cos(yaw)


def decode(raw: bytes) -> list[Light]:
    """Used slots only: an empty slot has neither kind."""
    out = []
    for slot in range(SLOTS):
        px, py, pz, cx, cz, qw, qx, qy, qz, kind, left, state, number = SLOT.unpack_from(raw, slot * SLOT.size)
        if kind in (LIGHT, GATE) and all(math.isfinite(v) for v in (px, py, pz, qw, qy, left)):
            out.append(Light(slot, px + cx * _SECTOR_M, py, pz + cz * _SECTOR_M, (qw, qx, qy, qz),
                             kind, left, state, number))
    return out


class TrafficLightReader:
    """Owns the read-only view. ``read`` is empty while the plugin is missing or stopped writing."""

    def __init__(self) -> None:
        self._shm = None
        self._retry_at = 0.0
        self._last = b""
        self._changed_at = 0.0

    def _open(self, now: float) -> bool:
        if self._shm is not None:
            return True
        if now < self._retry_at:
            return False
        self._retry_at = now + _RETRY_S
        try:
            from multiprocessing.shared_memory import SharedMemory

            shm = SharedMemory(name=BUFFER_NAME, create=False)
        except Exception:
            return False
        if shm.size < BUFFER_SIZE:
            shm.close()
            self._retry_at = math.inf
            logger.warning("traffic light buffer has an unknown size, the countdown stays off")
            return False
        self._shm = shm
        logger.info("traffic light buffer opened")
        return True

    def read(self, now: float | None = None) -> list[Light]:
        now = time.monotonic() if now is None else now
        if not self._open(now):
            return []
        # The game writes while this reads: two equal copies in a row are a whole frame.
        raw = bytes(self._shm.buf[:BUFFER_SIZE])
        for _ in range(3):
            again = bytes(self._shm.buf[:BUFFER_SIZE])
            if again == raw:
                break
            raw = again
        return self.accept(raw, now)

    def accept(self, raw: bytes, now: float) -> list[Light]:
        """Lights of one frame, none once the frames stopped changing."""
        if raw != self._last:
            self._last, self._changed_at = raw, now
        elif now - self._changed_at > STALE_S:
            return []
        return decode(raw)

    def close(self) -> None:
        shm, self._shm = self._shm, None
        self._last = b""
        if shm is not None:
            try:
                shm.close()
            except Exception:
                logger.debug("traffic light buffer close failed", exc_info=True)
