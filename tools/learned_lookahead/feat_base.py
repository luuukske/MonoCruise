"""Base lookahead features and targets shared by every vehicle (ego included); features.py extends them.

Subject frame: x forward, y right, origin at the subject (ego: its rear-axle path origin).
The model predicts, per distance D, the subject's true point minus the reference point (the map
path at that arc length, else the subject's own constant-curvature arc), as (dx, dy).
"""
import math

D = (5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 80.0, 100.0, 125.0, 150.0)
ND = len(D)
KINDS = ("road", "prefab")
SLOTS = ("ca", "la", "ra", "lb", "rb")


def arc_point(k, s):
    """Point at arc length s on a constant-curvature arc leaving the origin along +x (path_context convention)."""
    if abs(k) < 1e-6:
        return s, 0.0
    return math.sin(k * s) / k, -(1.0 - math.cos(k * s)) / k


def reference(mp, k, d):
    """Reference point and its heading at arc length d: the map path where it reaches, else the arc."""
    if mp is not None and d <= mp.reach_m:
        x, y = mp.point_at(d)
        return x, y, _heading(mp, d)
    x, y = arc_point(k, d)
    return x, y, -k * d


def _heading(mp, d):
    a = mp.point_at(max(0.0, d - 1.0))
    b = mp.point_at(min(mp.reach_m, d + 1.0))
    return math.atan2(b[1] - a[1], b[0] - a[0])


def features(s):
    """s: dict with the subject's state, route summary, reference shape and traffic slots."""
    out = [s["v"] / 30.0, s["acc"] / 3.0, s["yaw_rate"] * 3.0, s["kappa"] * 50.0,
           float(s["is_ego"]), float(s["is_tmp"]), float(not s["is_ego"] and not s["is_tmp"]),
           float(s["is_truck"]), min(s["length"], 25.0) / 20.0]
    if s["is_ego"]:
        out += [s["steer"] * 5.0, s["steer_rate"] * 5.0, s["k_aeb"] * 50.0, float(s["bl"]), float(s["br"]),
                1.0 if s["blink_age"] >= 0 else 0.0, max(s["blink_age"], 0.0) / 5.0]
    else:
        out += [0.0] * 7
    r = s.get("route")
    out += [1.0 if r else 0.0]
    if r:
        out += [r["off"] / 2.0, r["off_rate"], r["head"] * 5.0, min(r["lane_count"], 6) / 6.0,
                *[1.0 if r["kind"] == k else 0.0 for k in KINDS], r["branch"] / 300.0, r["merge"] / 300.0,
                min(r["n_alt"], 4) / 4.0, r["reach"] / 200.0, float(r["switched"])]
    else:
        out += [0.0] * 11
    for x, y, w, dev in s["shape"]:
        # Reference point, the map trust there, and how far the reference leaves the subject's own arc.
        out += [x / 100.0, y / 20.0, w, max(-20.0, min(20.0, dev)) / 5.0]
    for key in SLOTS:
        sl = s["slots"].get(key)
        if sl is None:
            out += [0.0, 1.5, 0.0, 0.0, 0.0]
        else:
            d, dv, off, stopped = sl
            out += [1.0, d / 100.0, dv / 10.0, off / 3.0, float(stopped)]
    return out


def slots(traffic, v_subject):
    """traffic: (s along the reference, offset right, speed) per other vehicle; nearest per lane slot."""
    best = {}
    for s_, off, vs in traffic:
        lane = "c" if abs(off) < 1.75 else "l" if -5.5 < off <= -1.75 else "r" if 1.75 <= off < 5.5 else None
        if lane is None:
            continue
        key = lane + ("a" if s_ > 0 else "b")
        if key == "cb":
            continue
        d = abs(s_)
        if key not in best or d < best[key][0]:
            best[key] = (d, vs - v_subject, off, abs(vs) < 1.0)
    return best


def evidence(s):
    """Signs that the subject is leaving its lane: blinker, steering, or drift across the lane."""
    r = s.get("route")
    if s["is_ego"] and (s["bl"] or s["br"] or abs(s["steer_rate"]) > 0.02):
        return True
    return bool(r) and abs(r["off_rate"]) > 0.3
