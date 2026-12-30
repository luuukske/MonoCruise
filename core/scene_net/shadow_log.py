"""What today's ACC tracker and the scene network each said, and which was right (README, Shadow log).

A few times a second every vehicle near ego's way becomes one row of a local CSV, written once ego has driven
past where the vehicle was. Relative numbers only: no position, map or player identity.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from core.road_layout.scene_lookahead import to_frame
from core.scene_net.inputs import EgoState, SceneTokens
from core.scene_net.locks import is_stopped, path_bend, vehicle_range
from core.scene_net.truth import lane_truth, unforeseen
from core.sending_thread.debug_csv import DebugCsvSink
from core.thread_management.registry import registry

logger = logging.getLogger(__name__)

LOG_NAME = "scene_shadow.csv"
_MAX_BYTES = 40 * 1024 * 1024
_EVERY_S = 0.25
_RANGE_M = 120.0
_WIDTH_M = 9.0
# A sample ego has not driven past by now is written without a truth.
_GIVE_UP_S = 25.0
_PAST_M = 12.0
# Path points kept, 0.5 m apart, and the most samples waiting for their truth.
_PATH_MAX = 1500
_WAITING_MAX = 200

HEADER = [
    "t_s", "utc", "frame", "track", "age_s", "trailer", "tmp", "map", "blinker", "ego_speed_ms", "speed_ms", "stopped",
    "dist_m", "bend_deg",
    "acc_score", "acc_failsafe", "acc_lat_m",     # today: score above 0, or the failsafe's, is a lock
    "acc_lead",                                   # 1 while ACC published it as a lead, whoever picked it
    "net_logit", "net_score", "net_lat_m",        # the network: score above 0 is a lock
    "true_lat_m", "true_along_m", "true_bend_deg",  # against ego's later path; empty when it never got there
    "unforeseen",                                 # ego changed its mind later, with no sign of it yet
    "answer_ms",
]


def read_acc() -> dict[int, tuple[float, float, float, bool]]:
    """ACC's tracks as id -> (tracker's score, failsafe score, metres right, is a lead); empty while ACC is down."""
    try:
        thread = registry.get_thread("acc_thread")
        if not thread.is_alive():
            return {}
        with thread.data._lock:
            said = thread.data.debug_components
        return {i: (c["score"], c["failsafe_score"], c["lat"], c["lead"]) for i, c in said.items() if c["seen"]}
    except (KeyError, AttributeError):
        logger.debug("acc tracks unavailable for the scene shadow log")
        return {}


class ShadowLog:
    """Samples waiting for ego to reach them, and the path ego has driven since."""

    def __init__(self, root: Path) -> None:
        self._sink = DebugCsvSink(root / LOG_NAME, HEADER, _MAX_BYTES)
        self._t0: float | None = None
        self._frame = 0
        self._tracks: dict[int, tuple[int, float, float]] = {}
        self._next_track = 0
        self._clear()

    def reset(self) -> None:
        """Ego was moved or the drive broke off: judge what waits on the way driven so far, then start over."""
        self._settle(math.inf)
        self._clear()

    def _clear(self) -> None:
        self._path: deque[tuple[float, float]] = deque()
        self._driven: deque[float] = deque()
        self._waiting: deque = deque()
        self._tracks.clear()
        self._last = -math.inf

    def close(self) -> None:
        self.reset()
        self._sink.close()

    def drive(self, ego: EgoState) -> None:
        """Extend ego's driven path; call on every radar frame."""
        x, z = ego.x - ego.origin_m * math.sin(ego.yaw), ego.z - ego.origin_m * math.cos(ego.yaw)
        if not self._path:
            self._path.append((x, z))
            self._driven.append(0.0)
            return
        step = math.hypot(x - self._path[-1][0], z - self._path[-1][1])
        if step >= 0.5:
            self._path.append((x, z))
            self._driven.append(self._driven[-1] + step)
            if len(self._path) > _PATH_MAX:
                self._path.popleft()
                self._driven.popleft()

    def tick(self, ego: EgoState, tokens: SceneTokens, out, scores: dict[int, float], acc: dict,
             answer_ms: float) -> None:
        """Take a sample when one is due and write those ego has passed."""
        self._note_tracks(ego.t, tokens.ids)
        self._settle(ego.t)
        if ego.t - self._last < _EVERY_S or not self._driven or ego.speed < -0.5:
            return
        self._last = ego.t
        self._t0 = ego.t if self._t0 is None else self._t0
        n = len(tokens.ids)
        if not n or len(self._waiting) >= _WAITING_MAX:
            return
        self._frame += 1
        veh = tokens.veh[:n].astype(np.float32)
        bend = path_bend(out.paths[out.prob.argmax()][None], vehicle_range(veh)[None])[0]
        stopped = is_stopped(veh)
        head = [ego.t - self._t0, datetime.now(timezone.utc).isoformat(timespec="milliseconds"), self._frame]
        rows = []
        for i, vid in enumerate(tokens.ids):
            px, py = float(veh[i, 1]) * 50.0, float(veh[i, 2]) * 10.0
            score, failsafe, lat, lead = acc.get(vid, (0.0, 0.0, None, False))
            on = score > 0.0 or failsafe > 0.0 or scores.get(vid, 0.0) > 0.0
            if not 0.0 < px < _RANGE_M or not (on or abs(float(out.lateral[i])) < _WIDTH_M):
                continue
            number, since, _ = self._tracks[vid]
            rows.append((i, px, py, [
                *head, number, ego.t - since, int(vid in self._trailers), int(ego.tmp), int(tokens.has_map),
                int(ego.blinker_right) - int(ego.blinker_left), ego.speed, float(veh[i, 7]) * 20.0, int(stopped[i]),
                math.hypot(px, py), float(bend[i]), score, failsafe, lat, int(lead),
                float(out.logit[i]), scores.get(vid, 0.0), float(out.lateral[i])]))
        if rows:
            self._waiting.append((ego.t, self._driven[-1], max(r[1] for r in rows), tokens, rows, answer_ms))

    def note_trailers(self, ids: frozenset[int]) -> None:
        self._trailers = ids

    _trailers: frozenset[int] = frozenset()

    def _note_tracks(self, t: float, ids) -> None:
        """Running numbers instead of the game's vehicle ids, and how long each has been followed."""
        for vid in ids:
            old = self._tracks.get(vid)
            if old is None or t - old[2] > 1.0:
                self._next_track += 1
                old = (self._next_track, t, t)
            self._tracks[vid] = (old[0], old[1], t)
        for vid in [v for v, (_, _, seen) in self._tracks.items() if t - seen > 5.0]:
            del self._tracks[vid]

    def _settle(self, t: float) -> None:
        while self._waiting:
            t0, at, reach, tokens, rows, answer_ms = self._waiting[0]
            # Along a bend the way is longer than the straight distance ahead.
            if self._driven[-1] - at < 1.3 * reach + _PAST_M and t - t0 < _GIVE_UP_S:
                return
            self._waiting.popleft()
            pts = self._path_since(at, 1.3 * reach + _PAST_M, tokens.frame)
            done = []
            for i, px, py, row in rows:
                truth = lane_truth(pts, px, py)
                late = truth is not None and unforeseen(tokens, i, truth[0])
                done.append([_fmt(v) for v in (*row, *(truth or (None, None, None)), int(late), answer_ms)])
            self._sink.writerows(done)

    def _path_since(self, at: float, length: float, frame) -> np.ndarray:
        out = [(0.0, 0.0)]
        for (x, z), driven in zip(self._path, self._driven):
            if driven > at + length:
                break
            if driven > at:
                out.append(to_frame(*frame, x, z))
        return np.asarray(out)


def _fmt(v) -> str:
    if v is None:
        return ""
    return f"{v:.3f}" if isinstance(v, float) else str(v)
