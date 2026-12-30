"""Which vehicles really were in ego's lane, judged from where ego drove later.

Shared by the training set (``tools/scene_net/dataset.py``) and the shadow log.
"""

from __future__ import annotations

import math

import numpy as np

from core.scene_net.inputs import SceneTokens


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def lane_truth(pts: np.ndarray, px: float, py: float) -> tuple[float, float, float] | None:
    """``(metres right of ego's later path, how far along it, bend in degrees)``, None where it never got.

    ``pts``: the later drive in ego's frame, a point about every 0.5 m, starting at the origin.
    """
    if len(pts) < 5:
        return None
    a, s = pts[:-1], np.diff(pts, axis=0)
    ln = np.hypot(s[:, 0], s[:, 1])
    u = np.clip(((np.array([px, py]) - a) * s).sum(1) / ln**2, 0.0, 1.0)
    c = a + u[:, None] * s
    dist = np.hypot(px - c[:, 0], py - c[:, 1])
    m = int(dist.argmin())
    along = float(ln[:m].sum() + u[m] * ln[m])
    if not 3.0 <= along <= 150.0 or (m == len(s) - 1 and u[m] >= 0.999):
        return None
    side = float((s[m, 0] * (py - c[m, 1]) - s[m, 1] * (px - c[m, 0])) / ln[m])
    k0, k1 = min(4, len(s)), max(0, m - 2)
    h0 = math.atan2(*(pts[k0] - pts[0])[::-1])
    seg = pts[min(m + 2, len(pts) - 1)] - pts[k1]
    return side, along, abs(math.degrees(_wrap(math.atan2(seg[1], seg[0]) - h0)))


def turn_evidence(tok: SceneTokens) -> bool:
    """Ego already shows that it leaves its lane: blinker, wheel or drift."""
    return bool(tok.ego[9] or tok.ego[10] or abs(tok.ego[6]) > 0.1 or abs(tok.ego[23]) > 0.3)


def unforeseen(tok: SceneTokens, n: int, side: float) -> bool:
    """Ego later left vehicle ``n``'s lane, or moved into it, with nothing to show for it yet.

    Such a truth would teach that a stopped lead is no lead, or to lock the next lane early.
    """
    on_map, map_off, trust = tok.veh[n, 16] > 0.5, float(tok.veh[n, 18]) * 5.0, tok.veh[n, 19]
    return bool(on_map and trust > 0.5 and not turn_evidence(tok) and (
        abs(map_off) < 1.5 and abs(side) > 2.5 or abs(map_off) > 2.5 and abs(side) < 1.5))
