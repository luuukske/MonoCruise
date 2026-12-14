"""ACC's lane lookahead along the scene lookahead's predicted path (README, Learned lookahead).

AEB's thread predicts ego's most likely path once (``core/aeb/learned_paths.py``) and publishes it as
an ``EgoPrediction``; ACC reads that same prediction in its map path's place and keeps the map path's
trust. On by default (``Settings.acc_scene_lookahead``); anything missing, stale or failing hands back
the map path unchanged.
"""

from __future__ import annotations

import dataclasses
import logging
import math

from core.road_layout.scene_lookahead import D, EgoPrediction, local_points

logger = logging.getLogger(__name__)

# A prediction further than this from ACC's frame is not used (AEB runs the network every 0.05 s).
STALE_S = 0.3
# The scene lookahead never learned ego above this (faster drives were left out of training).
MAX_SPEED_MS = 120.0 / 3.6
_STEP = 2.5


def apply_prediction(ctx, pred: EgoPrediction | None, t: float, speed: float):
    """``ctx`` with its path along ``pred``; ``ctx`` itself when anything is missing or stale."""
    if ctx is None or pred is None or abs(t - pred.t) > STALE_S or speed > MAX_SPEED_MS:
        return ctx
    try:
        pts = local_points((ctx.ox, ctx.oz, ctx.fwd_x, ctx.fwd_z), pred.world)
        if pts is None:
            return ctx
        knots = [(0.0, 0.0)] + [(float(x), float(y)) for x, y in pts]
        return dataclasses.replace(ctx, path=_as_map_path(_spline(knots), ctx.path))
    except Exception:
        logger.debug("learned lookahead failed this tick; map path kept", exc_info=True)
        return ctx


def _cr(p0, p1, p2, p3, n: int) -> list:
    """Centripetal Catmull-Rom from p1 to p2, n samples (p1 included, p2 not)."""
    def tj(ti, a, b):
        return ti + max(math.hypot(b[0] - a[0], b[1] - a[1]), 1e-6) ** 0.5
    t0 = 0.0
    t1 = tj(t0, p0, p1)
    t2 = tj(t1, p1, p2)
    t3 = tj(t2, p2, p3)

    def lerp(a, b, ta, tb, t):
        w = (t - ta) / (tb - ta)
        return a[0] + w * (b[0] - a[0]), a[1] + w * (b[1] - a[1])
    out = []
    for k in range(n):
        t = t1 + (t2 - t1) * k / n
        a1, a2, a3 = lerp(p0, p1, t0, t1, t), lerp(p1, p2, t1, t2, t), lerp(p2, p3, t2, t3, t)
        b1, b2 = lerp(a1, a2, t0, t2, t), lerp(a2, a3, t1, t3, t)
        out.append(lerp(b1, b2, t1, t2, t))
    return out


def _spline(knots: list) -> list:
    """Smooth path through the predicted points, leaving the origin along ego's heading, every 2.5 m."""
    first = max(math.hypot(*knots[1]), 1.0)
    ext = [(-first, 0.0)] + knots + [(2 * knots[-1][0] - knots[-2][0], 2 * knots[-1][1] - knots[-2][1])]
    raw = []
    for i in range(1, len(ext) - 2):
        raw += _cr(ext[i - 1], ext[i], ext[i + 1], ext[i + 2], 16)
    raw.append(knots[-1])
    pts, s_next, acc = [raw[0]], _STEP, 0.0
    for a, b in zip(raw, raw[1:]):
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        while seg > 0 and acc + seg >= s_next:
            u = (s_next - acc) / seg
            pts.append((a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])))
            s_next += _STEP
        acc += seg
    return pts


def _as_map_path(loc: list, mp):
    """Predicted points every 2.5 m with the map path's trust; past their end the map path carries on, shifted."""
    poly = list(loc)
    if mp.reach_m > D[-1] + _STEP:
        bx, by = mp.point_at(D[-1])
        sx, sy = poly[-1][0] - bx, poly[-1][1] - by
        s = D[-1] + _STEP
        while s <= mp.reach_m:
            px, py = mp.point_at(s)
            poly.append((px + sx, py + sy))
            s += _STEP
    cum = [0.0]
    for a, b in zip(poly, poly[1:]):
        cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    ss, xs, ys, hs, ws = [], [], [], [], []
    j, s = 0, 0.0
    while s <= cum[-1]:
        while j < len(cum) - 2 and cum[j + 1] < s:
            j += 1
        seg = max(cum[j + 1] - cum[j], 1e-6)
        u = (s - cum[j]) / seg
        a, b = poly[j], poly[j + 1]
        ss.append(s)
        xs.append(a[0] + u * (b[0] - a[0]))
        ys.append(a[1] + u * (b[1] - a[1]))
        hs.append(math.atan2(b[1] - a[1], b[0] - a[0]))
        ws.append(mp.trust_at(s) if s <= mp.reach_m else 0.0)
        s += _STEP
    return dataclasses.replace(mp, s=tuple(ss), x=tuple(xs), y=tuple(ys), heading=tuple(hs), trust=tuple(ws))
