"""Scene lookahead features: the base set plus motion history, branch geometry, lane position, traffic and driver inputs.

Same frame and targets as feat_base.py: x forward, y right, the model predicts true point minus reference point.
"""
import math
from feat_base import D, ND, KINDS, SLOTS, arc_point, reference, slots, evidence  # noqa: F401
import feat_base as feat2

LAGS = (0.5, 1.0, 1.5, 2.0, 2.5)
ALT_D = D[:8]
N_ALT = 3
N_SET = 8
N_BASE = 93


def to_frame(ox, oz, fx, fz, wx, wz):
    dx, dz = wx - ox, wz - oz
    return dx * fx + dz * fz, dx * (-fz) + dz * fx


def point_at(pts, d):
    """World point at arc length d along a polyline, or None past its end."""
    acc = 0.0
    for a, b in zip(pts, pts[1:]):
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        if acc + seg >= d and seg > 1e-6:
            u = (d - acc) / seg
            return a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])
        acc += seg
    return None


def alt_block(route_pts, alts, frame):
    """Per alternative route: how far it lies right of ego's route at each distance (subject frame)."""
    ox, oz, fx, fz = frame
    rows = []
    for alt in alts:
        devs = []
        for d in ALT_D:
            p, q = point_at(route_pts, d), point_at(alt, d)
            if p is None or q is None:
                devs.append(None)
                continue
            a = point_at(route_pts, max(0.0, d - 1.0))
            b = point_at(route_pts, d + 1.0) or p
            hx, hz = b[0] - a[0], b[1] - a[1]
            n = math.hypot(hx, hz) or 1.0
            # Offset of the alternative right of the route, along the route's normal.
            devs.append(((q[0] - p[0]) * (-hz) + (q[1] - p[1]) * hx) / n)
        known = [x for x in devs if x is not None]
        if known:
            rows.append((sum(known[2:5]) / max(len(known[2:5]), 1) if len(known) > 2 else known[-1], devs))
    rows.sort(key=lambda r: r[0])
    out = []
    for i in range(N_ALT):
        if i < len(rows):
            devs = rows[i][1]
            last = 0.0
            vals = []
            for x in devs:
                last = x if x is not None else last
                vals.append(max(-20.0, min(20.0, last)) / 5.0)
            out += [1.0] + vals
        else:
            out += [0.0] * (1 + len(ALT_D))
    return out


def features(s):
    out = feat2.features(s)
    assert len(out) == N_BASE
    # Driver and rig inputs (ego only).
    if s["is_ego"]:
        out += [s["gas"], s["brake"], min(s["trailers"], 3) / 3.0, min(s["mass"], 60000.0) / 40000.0,
                float(s["tmp_session"])]
    else:
        out += [0.0, 0.0, 0.0, 0.0, float(s["is_tmp"])]
    r = s.get("route")
    if r:
        li, lc = r["lane_index"], max(r["lane_count"], 1)
        out += [min(li, 5) / 5.0, min(max(lc - 1 - li, 0), 5) / 5.0]
        out += alt_block(r["pts"], r["alts"], s["frame"])
    else:
        out += [0.0, 0.0] + [0.0] * (N_ALT * (1 + len(ALT_D)))
    # Motion history in the current subject frame.
    for h in s["hist"]:
        if h is None:
            out += [0.0] * 7
        else:
            x, y, dh, v, steer, off = h
            out += [1.0, x / 20.0, y / 5.0, dh * 3.0, v / 30.0, steer * 5.0,
                    0.0 if off is None else max(-6.0, min(6.0, off)) / 2.0]
    # Nearest vehicles as a set: position, heading and relative velocity in the subject frame.
    for i in range(N_SET):
        if i < len(s["tset"]):
            x, y, dh, vx, vy, L = s["tset"][i]
            out += [1.0, x / 100.0, y / 20.0, dh, vx / 10.0, vy / 10.0, min(L, 25.0) / 20.0]
        else:
            out += [0.0] * 7
    out.append(float(s["drive"]))
    return out


N_FEAT = N_BASE + 5 + 2 + N_ALT * (1 + len(ALT_D)) + len(LAGS) * 7 + N_SET * 7 + 1
_ALT0 = N_BASE + 7
_HIST0 = _ALT0 + N_ALT * (1 + len(ALT_D))
_SET0 = _HIST0 + len(LAGS) * 7


def _mirror_spec():
    """(sign per column, column permutation) that turns a sample into its left-right mirror image."""
    sign = [1.0] * N_FEAT
    perm = list(range(N_FEAT))
    for c in (2, 3, 9, 10, 11, 17, 18, 19, N_FEAT - 1):
        sign[c] = -1.0
    perm[12], perm[13] = 13, 12
    for i in range(ND):
        sign[28 + 4 * i + 1] = -1.0
        sign[28 + 4 * i + 3] = -1.0
    slot0 = 68
    for si in range(len(SLOTS)):
        sign[slot0 + 5 * si + 3] = -1.0
    for a, b in (("la", "ra"), ("lb", "rb")):
        ia, ib = slot0 + 5 * SLOTS.index(a), slot0 + 5 * SLOTS.index(b)
        for k in range(5):
            perm[ia + k], perm[ib + k] = ib + k, ia + k
    perm[N_BASE + 5], perm[N_BASE + 6] = N_BASE + 6, N_BASE + 5
    for i in range(N_ALT):
        for k in range(len(ALT_D)):
            sign[_ALT0 + i * (1 + len(ALT_D)) + 1 + k] = -1.0
    for i in range(len(LAGS)):
        for k in (2, 3, 5, 6):
            sign[_HIST0 + 7 * i + k] = -1.0
    for i in range(N_SET):
        for k in (2, 3, 5):
            sign[_SET0 + 7 * i + k] = -1.0
    return perm, sign


def mirror(X, Y, B=None):
    """Left-right mirror of a batch: X (n, N_FEAT), Y (n, ND, 2) targets, B (n, ND, 3) baseline laterals."""
    import numpy as np
    perm, sign = _mirror_spec()
    Xm = X[:, perm] * np.asarray(sign, X.dtype)
    # Alternatives are sorted by how far right they run: mirrored, the present ones reverse order.
    w = 1 + len(ALT_D)
    blk = Xm[:, _ALT0:_ALT0 + N_ALT * w].reshape(len(Xm), N_ALT, w).copy()
    cnt = (blk[:, :, 0] > 0.5).sum(1)
    for c in range(2, N_ALT + 1):
        rows = cnt == c
        if rows.any():
            blk[rows, :c] = blk[rows, :c][:, ::-1]
    Xm[:, _ALT0:_ALT0 + N_ALT * w] = blk.reshape(len(Xm), -1)
    Ym = Y.copy()
    Ym[..., 1] *= -1
    Bm = None if B is None else -B
    return Xm, Ym, Bm
