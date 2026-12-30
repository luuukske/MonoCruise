"""From the network's in-lane answers to steady locks (README, From probability to a lock).

``tools/scene_net/evaluate.py`` scores recorded drives through the same functions.
"""

from __future__ import annotations

import numpy as np

from core.road_layout.scene_lookahead import D, ND

# ACC reads the size as confidence, full at 5 (``ANT_SCORE_FULL``): speed up with the gain, never a smaller range.
SCORE_MIN = -6.0
SCORE_MAX = 6.0
# Score per second for each unit of logit past the cut, and its limit either way.
GAIN = 16.0
RATE_MAX = 48.0
CUT = 0.5
# Added to the cut as the predicted path turns 10 to 30 degrees on the way to the vehicle.
BEND_CUT_MAP = 2.0
BEND_CUT_NO_MAP = 3.0
STOP_CUT = -1.0
STOPPED_MS = 1.0
_DT_MAX_S = 0.3
# A score survives this long without its vehicle being seen.
_KEEP_S = 1.0

_MID = np.array([(a + b) / 2.0 for a, b in zip((0.0,) + tuple(D), D)])


def path_bend(paths: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Degrees each path ``(n, ND, 2)`` turns between ego and the arc lengths ``s`` ``(n, m)``."""
    p = np.concatenate([np.zeros((len(paths), 1, 2)), paths], 1)
    seg = np.diff(p, axis=1)
    h = np.unwrap(np.arctan2(seg[..., 1], seg[..., 0]), axis=1)
    j = np.clip(np.searchsorted(_MID, s), 1, ND - 1)
    r = np.arange(len(paths))[:, None]
    f = np.clip((s - _MID[j - 1]) / (_MID[j] - _MID[j - 1]), 0.0, 1.0)
    return np.abs(np.degrees(h[r, j - 1] + f * (h[r, j] - h[r, j - 1])))


def vehicle_range(veh: np.ndarray) -> np.ndarray:
    """Straight distance to each vehicle token, the arc length its bend is read at."""
    return np.clip(np.hypot(veh[..., 1].astype(np.float32) * 50.0, veh[..., 2].astype(np.float32) * 10.0), 0.0, 150.0)


def is_stopped(veh: np.ndarray) -> np.ndarray:
    return np.abs(veh[..., 7].astype(np.float32) * 20.0) < STOPPED_MS


def score_rate(logit, bend, stopped, bend_cut, gain=GAIN, cut=CUT, stop_cut=STOP_CUT):
    """Score per second; round a bend it takes more certainty to count as in lane."""
    c = cut + bend_cut * np.clip((bend - 10.0) / 20.0, 0.0, 1.0) + stop_cut * stopped
    return np.clip(gain * (logit - c), -RATE_MAX, RATE_MAX)


class SceneLocks:
    """One score per vehicle id, integrated over time; above zero the vehicle counts as in ego's lane."""

    def __init__(self) -> None:
        self.scores: dict[int, float] = {}
        self._seen: dict[int, float] = {}

    def step(self, t: float, tokens, out) -> None:
        """Fold in one network answer for the scene at time ``t``."""
        n = len(tokens.ids)
        if n:
            veh = tokens.veh[:n]
            bend = path_bend(out.paths[out.prob.argmax()][None], vehicle_range(veh)[None])[0]
            rate = score_rate(out.logit, bend, is_stopped(veh), BEND_CUT_MAP if tokens.has_map else BEND_CUT_NO_MAP)
            for vid, r in zip(tokens.ids, rate):
                dt = min(max(t - self._seen.get(vid, t), 0.0), _DT_MAX_S)
                self.scores[vid] = max(SCORE_MIN, min(SCORE_MAX, self.scores.get(vid, 0.0) + float(r) * dt))
                self._seen[vid] = t
        for vid in [v for v, seen in self._seen.items() if t - seen > _KEEP_S]:
            del self._seen[vid], self.scores[vid]
