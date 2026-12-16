"""Run the scene network outside the control threads' Python interpreter."""

from __future__ import annotations

import logging
import multiprocessing

import numpy as np

from core.road_layout.scene_lookahead import N_FEAT, ND, SceneModel

logger = logging.getLogger(__name__)

# Leave room in the 33 ms tick for the collision pipeline even on a missed prediction.
_WAIT_S = 0.014
_MAX_BYTES = 4096


def _serve(pipe) -> None:
    with pipe:
        try:
            model = SceneModel()
            pipe.send_bytes(bytes([model.K]))
            while True:
                data = pipe.recv_bytes(_MAX_BYTES)
                rows = np.frombuffer(data, np.float32).reshape(-1, N_FEAT)
                offsets, probabilities = model(rows)
                pipe.send_bytes(offsets.tobytes() + probabilities.tobytes())
        except (EOFError, BrokenPipeError):
            return
        except Exception:
            logger.exception("scene model worker failed")


class SceneWorker:
    """Single caller, at most one outstanding prediction. A late reply is never reused."""

    def __init__(self) -> None:
        self._process = None
        self._pipe = None
        self._k = 0
        self._pending = False
        self._misses = 0

    def start(self) -> None:
        ctx = multiprocessing.get_context("spawn")
        try:
            parent, child = ctx.Pipe()
            with child:
                proc = ctx.Process(target=_serve, args=(child,), name="scene_lookahead", daemon=True)
                proc.start()
            self._pipe = parent
            self._process = proc
        except Exception:
            logger.warning("scene worker could not start, keeping map paths", exc_info=True)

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
            pipe.close()
            self._pipe = None
            return None

    def close(self) -> None:
        if self._pipe is not None:
            self._pipe.close()
            self._pipe = None
        if self._process is not None:
            proc, self._process = self._process, None
            proc.join(0.2)
            if proc.is_alive():
                proc.terminate()
                proc.join(0.2)
            if not proc.is_alive():
                proc.close()
