"""Reused body poses and the centre distance skip give what probing every sample afresh gave."""

from __future__ import annotations

import math
import random

from core.radar.traffic import ArcPath, _seg_seg_dist_sq_mid, arc_arc_collision, build_arc


def _arc(rng: random.Random, near: float) -> ArcPath:
    body = rng.random() < 0.8
    arc = build_arc(
        rng.uniform(-near, near), rng.uniform(-near, near), rng.uniform(-math.pi, math.pi), rng.uniform(0.0, 28.0),
        rng.uniform(0.001, 0.05) * rng.choice((-1.0, 1.0)), rng.uniform(0.9, 1.4), 4.0,
        decel=rng.choice((0.0, rng.uniform(0.0, 6.0))),
        fwd_len=rng.uniform(1.0, 9.0) if body else 0.0, back_len=rng.uniform(1.0, 9.0) if body else 0.0,
    )
    arc.parallel_margin_scale = rng.choice((1.0, 0.4))
    return arc


def _plain(a: ArcPath, b: ArcPath, margin: float, horizon: float, n: int, gap: float):
    """The sampling as it was: every pose computed for every probe of every pair."""
    has_body = a._has_body or b._has_body
    hw = a.half_width + b.half_width
    pms = min(a.parallel_margin_scale, b.parallel_margin_scale)

    def probe(t: float):
        ax, az, afx, afz, a0x, a0z, a1x, a1z = a.body_pose(t)
        bx, bz, bfx, bfz, b0x, b0z, b1x, b1z = b.body_pose(t)
        limit = hw + margin
        if has_body:
            dsq, mx, mz = _seg_seg_dist_sq_mid(a0x, a0z, a1x, a1z, b0x, b0z, b1x, b1z)
            if pms < 1.0:
                cos = abs(afx * bfx + afz * bfz)
                limit = hw + margin * (pms + (1.0 - pms) * math.sqrt(max(0.0, 1.0 - cos * cos)))
        else:
            dsq, mx, mz = (ax - bx) ** 2 + (az - bz) ** 2, (ax + bx) * 0.5, (az + bz) * 0.5
        lat = abs((bz - az) * afx - (bx - ax) * afz)
        return (mx, mz) if dsq < limit * limit and not (gap > 0.0 and lat >= gap) else None

    for i in range(n + 1):
        t = horizon * i * (1.0 / n)
        hit = probe(t)
        if hit is None:
            continue
        lo, hi = max(t - horizon * (1.0 / n), 0.0), t
        for _ in range(6):
            mid = (lo + hi) * 0.5
            earlier = probe(mid)
            if earlier is None:
                lo = mid
            else:
                hi, hit = mid, earlier
        return hi, hit[0], hit[1]
    return None


def test_reused_poses_give_the_same_hit_for_every_pair():
    rng = random.Random(7)
    hits = 0
    for _ in range(150):
        near = rng.choice((8.0, 25.0, 60.0))
        ego = _arc(rng, near)
        others = [_arc(rng, near) for _ in range(6)]
        margin, gap = rng.choice((0.0, 0.3)), rng.choice((0.0, 2.0))
        for other in others:
            want = _plain(ego, other, margin, 4.0, 20, gap)
            got = arc_arc_collision(ego, other, margin=margin, n_samples=20, min_lateral_gap=gap)
            assert got == want
            hits += want is not None
    assert hits > 50


def test_a_rebuilt_path_does_not_keep_its_old_poses():
    ego = build_arc(0.0, 0.0, 0.0, 10.0, 0.002, 1.2, 4.0, fwd_len=3.0, back_len=3.0)
    other = build_arc(0.0, -20.0, 0.0, 0.0, 0.0, 1.2, 4.0, fwd_len=3.0, back_len=3.0)
    assert arc_arc_collision(ego, other, margin=0.0, n_samples=20) is not None
    other.start_x = 50.0
    other.build()
    assert arc_arc_collision(ego, other, margin=0.0, n_samples=20) is None
