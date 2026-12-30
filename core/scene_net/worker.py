"""The scene network in its own process, so its math never holds this process's Python lock."""

from __future__ import annotations

import logging
import multiprocessing

import numpy as np

from core.road_layout.scene_lookahead import ND
from core.scene_net.inputs import NVD, SceneTokens
from core.scene_net.model import SceneNet, SceneOutput

logger = logging.getLogger(__name__)

_MAX_BYTES = 1 << 16
_BLOCKS = ("ego", "alt", "hist", "trail", "ref", "veh", "own", "own_ref")
_PER_VEHICLE = ("veh", "own", "own_ref")


def pack(tokens: SceneTokens) -> bytes:
    """The token blocks as float32, vehicle blocks cut to the vehicles present."""
    n = len(tokens.ids)
    parts = [getattr(tokens, k)[:n] if k in _PER_VEHICLE else getattr(tokens, k) for k in _BLOCKS]
    return np.concatenate([np.array([n], np.float32), *(p.ravel() for p in parts)]).astype(np.float32).tobytes()


def unpack(data: bytes) -> SceneTokens:
    from core.road_layout.scene_lookahead import LAGS, N_ALT
    from core.scene_net import inputs as I
    a = np.frombuffer(data, np.float32)
    n, at = int(a[0]), 1
    shapes = dict(ego=(I.NE,), alt=(N_ALT, I.N_ALT_W), hist=(len(LAGS), I.N_HIST_W), trail=(I.N_EGO_TRAIL,),
                  ref=(ND, 2), veh=(n, I.NVW), own=(n, I.NOWN), own_ref=(n, NVD, 2))
    out = {}
    for k in _BLOCKS:
        size = int(np.prod(shapes[k]))
        out[k] = a[at:at + size].reshape(shapes[k])
        at += size
    if at != len(a):
        raise ValueError("scene message has the wrong size")
    return SceneTokens(**out, frame=(0.0, 0.0, 0.0, -1.0), ids=list(range(n)))


def _reply(out: SceneOutput) -> bytes:
    parts = (out.paths, out.prob, out.logit, out.lateral, out.veh_paths)
    return np.concatenate([np.ravel(p) for p in parts]).astype(np.float32).tobytes()


def _read_reply(data: bytes, n: int, k: int) -> SceneOutput:
    a = np.frombuffer(data, np.float32)
    cuts = np.cumsum([k * ND * 2, k, n, n, n * NVD * 2])
    if len(a) != cuts[-1]:
        raise ValueError("scene reply has the wrong size")
    paths, prob, logit, lateral, veh, _ = np.split(a, cuts)
    return SceneOutput(paths.reshape(k, ND, 2), prob, logit, lateral, veh.reshape(n, NVD, 2))


def _serve(pipe) -> None:
    with pipe:
        try:
            net = SceneNet()
            pipe.send_bytes(bytes([net.K]))
            while True:
                pipe.send_bytes(_reply(net(unpack(pipe.recv_bytes(_MAX_BYTES)))))
        except (EOFError, BrokenPipeError, KeyboardInterrupt):
            return
        except Exception:
            logger.exception("scene network process failed")


class SceneNetWorker:
    """One caller, one scene in flight. ``ask`` sends it, ``take`` waits a little for the answer."""

    def __init__(self) -> None:
        self._process = None
        self._pipe = None
        self._k = 0
        self._sent: SceneTokens | None = None

    @property
    def alive(self) -> bool:
        return self._pipe is not None

    @property
    def busy(self) -> bool:
        return self._sent is not None

    def start(self) -> None:
        ctx = multiprocessing.get_context("spawn")
        try:
            parent, child = ctx.Pipe()
            with child:
                proc = ctx.Process(target=_serve, args=(child,), name="scene_net", daemon=True)
                proc.start()
            self._pipe, self._process = parent, proc
        except Exception:
            logger.warning("scene network process could not start", exc_info=True)

    def ask(self, tokens: SceneTokens) -> bool:
        """Send a scene; False while starting, busy or gone."""
        if self._pipe is None or self._sent is not None:
            return False
        try:
            if not self._k:
                if not self._pipe.poll():
                    return False
                self._k, = self._pipe.recv_bytes(1)
                logger.debug("scene network ready")
            self._pipe.send_bytes(pack(tokens))
        except Exception:
            self._lost()
            return False
        self._sent = tokens
        return True

    def take(self, wait_s: float) -> tuple[SceneTokens, SceneOutput] | None:
        """The answer to the scene in flight with that scene, or None if it is not there yet."""
        if self._pipe is None or self._sent is None:
            return None
        try:
            if not self._pipe.poll(wait_s):
                return None
            out = _read_reply(self._pipe.recv_bytes(_MAX_BYTES), len(self._sent.ids), self._k)
        except Exception:
            self._lost()
            return None
        tokens, self._sent = self._sent, None
        return tokens, out

    def _lost(self) -> None:
        logger.warning("scene network process unavailable", exc_info=True)
        self._pipe.close()
        self._pipe = None
        self._sent = None

    def close(self) -> None:
        if self._pipe is not None:
            self._pipe.close()
            self._pipe = None
        self._sent = None
        proc, self._process = self._process, None
        if proc is not None:
            proc.join(0.2)
            if proc.is_alive():
                proc.terminate()
                proc.join(0.2)
            if not proc.is_alive():
                proc.close()
