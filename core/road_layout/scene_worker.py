"""Run the scene lookahead in the shared model process, outside the control threads' interpreter."""

from __future__ import annotations

import logging
import threading

import numpy as np

from core.model_process import MODELS
from core.road_layout.scene_lookahead import N_FEAT, ND, SceneModel

logger = logging.getLogger(__name__)

# Leave room in the 33 ms tick for the collision pipeline even on a missed prediction.
_WAIT_S = 0.014
_MAX_BYTES = 4096
# AEB's tick is waiting for this answer: it goes before any other network's.
_RANK = 0


def _load():
    """Runs in the model process: the network, and the function that answers one batch."""
    model = SceneModel()

    def run(data: bytes) -> bytes:
        offsets, probabilities = model(np.frombuffer(data, np.float32).reshape(-1, N_FEAT))
        return offsets.tobytes() + probabilities.tobytes()

    return bytes([model.K]), run


class SceneWorker:
    """Single caller, at most one outstanding prediction. A late reply is never reused."""

    def __init__(self) -> None:
        self._pipe = None
        self._started = False
        self._closed = False
        self._lock = threading.Lock()
        self._k = 0
        self._pending = False
        self._misses = 0

    def start(self) -> None:
        """Connect once; later calls do nothing, also after the process was lost."""
        if self._started:
            return
        self._started = True
        self._connect()

    def start_soon(self) -> None:
        """``start`` for a control loop: starting a process takes up to 0.2 s, so a short thread does it."""
        if self._started:
            return
        self._started = True
        threading.Thread(target=self._connect, name="scene_worker_start", daemon=True).start()

    def _connect(self) -> None:
        pipe = MODELS.connect(_load, _RANK)
        with self._lock:
            if not self._closed:
                self._pipe = pipe
                return
        if pipe is not None:
            MODELS.release(pipe)

    def __call__(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        pipe = self._pipe
        if pipe is None:
            return None
        try:
            if not self._k:
                if not pipe.poll():
                    return None
                self._k, = pipe.recv_bytes(1)
                logger.debug("scene worker ready")
            if self._pending:
                if not pipe.poll():
                    return None
                pipe.recv_bytes(_MAX_BYTES)
                self._pending = False
            if rows.nbytes > _MAX_BYTES:
                raise ValueError("scene batch too large")
            pipe.send_bytes(rows.tobytes())
            self._pending = True
            if not pipe.poll(_WAIT_S):
                self._misses += 1
                if self._misses == 1 or self._misses % 100 == 0:
                    logger.debug("scene prediction missed its deadline %d times", self._misses)
                return None
            reply = pipe.recv_bytes(_MAX_BYTES)
            self._pending = False
            data = np.frombuffer(reply, np.float32)
            count = len(rows) * self._k
            return data[:-count].reshape(len(rows), self._k, ND, 2), data[-count:].reshape(len(rows), self._k)
        except Exception:
            logger.warning("scene worker unavailable, keeping map paths", exc_info=True)
            self.close()
            return None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            pipe, self._pipe = self._pipe, None
        if pipe is not None:
            MODELS.release(pipe)
