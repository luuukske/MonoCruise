"""One helper process for the neural networks, shared by the threads that run them (core/thread_management/README.md)."""

from __future__ import annotations

import logging
import multiprocessing
import threading
from multiprocessing.connection import Connection, wait
from typing import Callable

logger = logging.getLogger(__name__)

# One pipe per connect, never reused: a frozen thread's pipe must not be shared with its replacement.
_SLOTS = 10
_MAX_BYTES = 1 << 16
_LAST_RANK = 99

# Returns the first message for the caller and the function that answers each later one.
Loader = Callable[[], tuple[bytes, Callable[[bytes], bytes]]]


def _serve(pipes: list[Connection]) -> None:
    """Answer one request at a time, lowest rank first. A failing network closes only its own pipe."""
    handlers: dict[Connection, Callable[[bytes], bytes] | None] = dict.fromkeys(pipes)
    ranks = dict.fromkeys(pipes, _LAST_RANK)
    while handlers:
        pipe = min(wait(list(handlers)), key=ranks.__getitem__)
        handler = handlers[pipe]
        try:
            if handler is None:
                ranks[pipe], load = pipe.recv()
                hello, handlers[pipe] = load()
                pipe.send_bytes(hello)
            else:
                pipe.send_bytes(handler(pipe.recv_bytes(_MAX_BYTES)))
            continue
        except (EOFError, OSError):
            pass
        except KeyboardInterrupt:
            return
        except Exception:
            logger.exception("model process: one network failed")
        del handlers[pipe]
        pipe.close()


class ModelProcess:
    """Starts with the first ``connect`` and ends with the last ``release``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process = None
        self._spare: list[Connection] = []
        self._used: list[Connection] = []

    @property
    def process(self):
        return self._process

    def connect(self, load: Loader, rank: int) -> Connection | None:
        """A pipe to ``load``'s network, or None. Its first message says the network is ready.

        ``load`` must be a module-level function; a waiting request with a lower rank is answered first."""
        with self._lock:
            try:
                if self._process is not None and not self._process.is_alive():
                    self._end()
                if self._process is None:
                    self._start()
                if not self._spare:
                    logger.warning("model process has no pipe left for another network")
                    return None
                pipe = self._spare.pop()
                self._used.append(pipe)
                pipe.send((rank, load))
                return pipe
            except Exception:
                logger.warning("model process could not start", exc_info=True)
                self._end()
                return None

    def release(self, pipe: Connection) -> None:
        """Hand a pipe back. Returns at once: a control loop may call this, and ending the process takes time."""
        pipe.close()
        try:
            threading.Thread(target=self._forget, args=(pipe,), name="model_process_release", daemon=True).start()
        except RuntimeError:
            self._forget(pipe)

    def _forget(self, pipe: Connection) -> None:
        with self._lock:
            if pipe in self._used:
                self._used.remove(pipe)
                if not self._used:
                    self._end()

    def _start(self) -> None:
        ctx = multiprocessing.get_context("spawn")
        pairs = [ctx.Pipe() for _ in range(_SLOTS)]
        children = [child for _, child in pairs]
        try:
            proc = ctx.Process(target=_serve, args=(children,), name="models", daemon=True)
            proc.start()
        except Exception:
            for parent, _ in pairs:
                parent.close()
            raise
        finally:
            for child in children:
                child.close()
        self._process, self._spare = proc, [parent for parent, _ in pairs]

    def _end(self) -> None:
        # Pipes still in use belong to their threads, which close them through release.
        for pipe in self._spare:
            pipe.close()
        self._spare, self._used = [], []
        proc, self._process = self._process, None
        if proc is None:
            return
        proc.join(0.2)
        if proc.is_alive():
            proc.terminate()
            proc.join(0.2)
        if not proc.is_alive():
            proc.close()


MODELS = ModelProcess()
