"""Learned paths for AEB (core/aeb/README.md, Learned paths): the model, its inputs and the path shape."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from core.aeb.calibration import DEFAULT
from core.aeb.learned_paths import LearnedPaths
from core.radar.bent_path import BentPath, bend_arc
from core.radar.traffic import build_arc
from core.road_layout.scene_lookahead import (
    D, LAGS, MODEL_PATH, N_FEAT, ND, SceneModel, curvature_profile, features, scene,
)


def _ego_sample(route=None) -> dict:
    sc = scene((0.0, 0.0, 0.0, -1.0), 0.0, None, 20.0, 0.0, [(3.5, -40.0, 18.0, 0.0)])
    return dict(sc, v=20.0, acc=0.0, yaw_rate=0.0, kappa=0.0, is_ego=True, is_tmp=False, is_truck=True,
                length=16.0, steer=0.0, steer_rate=0.0, k_aeb=0.0, bl=False, br=False, blink_age=-1.0,
                gas=0.3, brake=0.0, trailers=1.0, mass=30000.0, tmp_session=False, route=route,
                frame=(0.0, 0.0, 0.0, -1.0), hist=[None] * len(LAGS), drive=1)


def test_the_model_ships_and_gives_probabilities_over_its_candidates():
    assert MODEL_PATH.exists()
    net = SceneModel()
    x = np.asarray([features(_ego_sample())], np.float32)
    assert x.shape == (1, N_FEAT)
    prof, prob = net(x)
    assert prof.shape == (1, net.K, ND, 2)
    assert abs(float(prob.sum()) - 1.0) < 1e-5
    assert np.isfinite(prof).all()


def test_a_straight_calm_road_predicts_staying_on_it():
    net = SceneModel()
    prof, prob = net(np.asarray([features(_ego_sample())], np.float32))
    top = prof[0, int(np.argmax(prob[0]))]
    # Offsets from the reference (ego's straight arc here) stay small at 30 m.
    assert abs(float(top[D.index(30.0), 1])) < 1.0


def _distance_to(path: BentPath, x: float, y: float) -> float:
    pts = [path.position_at_dist(s * 0.25) for s in range(int(path.arc_length * 4) + 1)]
    # Arc frame of yaw 0: forward is -z, right is +x.
    return min(math.hypot(-wz - x, wx - y) for wx, wz in pts)


def test_the_path_shape_follows_a_lane_change_and_leaves_on_the_own_curvature():
    pts = [(d, 3.5 / (1 + math.exp(-(d - 40.0) / 8.0))) for d in D]
    arc = build_arc(0.0, 0.0, 0.0, 25.0, 0.001, 1.3, 5.0, fwd_len=8.0, back_len=8.0)
    ss, ks = curvature_profile(pts, arc.curvature, arc.arc_length)
    assert ss[0] == 0.0 and ks[0] == arc.curvature
    bent = bend_arc(arc, ss, ks, keep_flat=True)
    assert isinstance(bent, BentPath)
    for x, y in pts:
        if math.hypot(x, y) < arc.arc_length - 1.0:
            assert _distance_to(bent, x, y) < 0.3


def test_no_route_runs_nothing():
    lp = LearnedPaths()
    snap = SimpleNamespace(route=None, target_routes={}, window=None)
    for i in range(10):
        lp.step(i * 0.05, snap, (i * 0.05, 0.0, -i * 1.0, 0.0, 20.0, 0.0, 0.0, 1.0), [],
                (False, False, 0.0, 0.0, 0, 0.0, False), DEFAULT)
    arc = build_arc(0.0, 0.0, 0.0, 20.0, 0.0, 1.3, 5.0)
    assert lp.ego_arc(arc, 0.5) is None
    assert not lp.target_ids


def test_ego_prediction_is_published_read_only_for_acc_and_cleared_with_the_rest():
    from core.road_layout.ego_lane import LineIndex
    from core.road_layout.ego_route import build_route
    from core.road_layout.game_map import LaneWindow, pack_lane
    from core.road_layout.lanes import LaneLine
    line = LaneLine("road", "test", tuple((float(x), 0.0, 0.0) for x in range(-100, 601, 10)), None, 1, 0, 2, 0.0)
    lanes = (pack_lane(line),)
    window = LaneWindow((line,), (), (0, 0, 0, 0), lanes, LineIndex(lanes))
    lp = LearnedPaths()
    yaw = -math.pi / 2.0
    for i in range(12):
        t, x = i * 0.05, i * 1.0
        snap = SimpleNamespace(route=build_route(window.lanes, window.index, 0, x, 0.0, 1.0, 0.0),
                               target_routes={}, window=window)
        lp.step(t, snap, (t, x, 0.0, yaw, 20.0, 0.0, 0.0, 1.0), [], (False, False, 0.3, 0.0, 1, 30000.0, False),
                DEFAULT)
    pred = lp.ego_prediction
    assert pred is not None and abs(pred.t - 0.55) < 1e-9
    assert not pred.world.flags.writeable
    # Eastbound on a straight calm lane: the path starts at the path origin and keeps the lane.
    assert abs(pred.world[0, 0] - 12.0) < 0.5 and abs(pred.world[0, 1]) < 0.5
    assert np.all(np.abs(pred.world[1:6, 1]) < 1.0)
    lp.clear()
    assert lp.ego_prediction is None
