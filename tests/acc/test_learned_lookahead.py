"""ACC's learned lookahead (core/road_layout/learned_path.py): AEB's predicted ego path in the map path's place.

Off, missing or stale leaves the map path untouched. Synthetic straight lane, no map files.
World X east, Z south; ego heads east.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from core.acc.thread import ACCThread
from core.acc.tracker import ACCTracker
from core.road_layout.ego_lane import LineIndex
from core.road_layout.ego_route import build_route
from core.road_layout.game_map import LaneWindow, pack_lane
from core.road_layout.lanes import LaneLine
from core.road_layout.learned_path import MAX_SPEED_MS, STALE_S, apply_prediction
from core.road_layout.path_context import build_path_context
from core.road_layout.scene_lookahead import D, EgoPrediction
from core.settings import Settings
from core.thread_management.registry import registry

# Ego heading east: yaw with forward (-sin, -cos) = (1, 0).
_YAW = -math.pi / 2.0


def _snap(z=0.0):
    line = LaneLine("road", "test", tuple((float(x), 0.0, 0.0) for x in range(-100, 401, 10)), None, 1, 0, 2, 0.0)
    lanes = (pack_lane(line),)
    window = LaneWindow((line,), (), (0, 0, 0, 0), lanes, LineIndex(lanes))
    route = build_route(window.lanes, window.index, 0, 0.0, z, 1.0, 0.0)
    return SimpleNamespace(route=route, window=window)


def _ctx():
    return build_path_context(_snap(), 0.0, 0.0, 1.0, 0.0, 0.0, 20.0, 0.0)


def _pred(shift=lambda d: 0.0, t=0.0):
    # World z grows to the right of an eastbound truck.
    world = np.array([(0.0, 0.0)] + [(d, shift(d)) for d in D], np.float32)
    world.setflags(write=False)
    return EgoPrediction(t, world, 0.8)


def test_it_is_on_by_default_and_the_tracker_waits_for_the_thread():
    assert Settings.acc_scene_lookahead is True
    assert ACCTracker().use_learned_path is False


def test_without_a_fresh_prediction_the_map_path_stays():
    ctx = _ctx()
    assert apply_prediction(ctx, None, 0.0, 20.0) is ctx
    assert apply_prediction(ctx, _pred(t=0.0), STALE_S + 0.05, 20.0) is ctx
    assert apply_prediction(ctx, _pred(), 0.0, MAX_SPEED_MS + 1.0) is ctx
    assert apply_prediction(None, _pred(), 0.0, 20.0) is None


def test_a_broken_prediction_hands_back_the_map_path():
    ctx = _ctx()
    bad = EgoPrediction(0.0, np.zeros((1, 3), np.float32), 0.5)
    assert apply_prediction(ctx, bad, 0.0, 20.0) is ctx


def test_the_path_follows_the_prediction_with_the_map_paths_trust():
    ctx = _ctx()
    out = apply_prediction(ctx, _pred(lambda d: 3.5 / (1 + math.exp(-(d - 50.0) / 8.0))), 0.0, 20.0)
    assert out is not ctx and out.route is ctx.route and out.ox == ctx.ox
    assert abs(out.path.point_at(10.0)[1]) < 0.2
    assert abs(out.path.point_at(120.0)[1] - 3.5) < 0.2
    for s in (20.0, 80.0, 140.0):
        assert out.path.trust_at(s) <= ctx.path.trust_at(s) + 1e-9


def test_off_the_tracker_ignores_a_prediction():
    def run(use, pred):
        tr = ACCTracker()
        tr.use_learned_path = use
        tr.update(now_mono=0.0, dt=1.0 / 30.0, vehicles=[], ego_x=0.0, ego_z=0.0, ego_yaw_rad=_YAW,
                  ego_speed_ms=20.0, ego_steer=0.0, ego_history_kappa=0.0, blinker_left=False,
                  blinker_right=False, map_snapshot=_snap(),
                  ego_prediction=pred)
        return tr.last_map_ctx.path
    plain = run(False, None)
    shifted = _pred(lambda d: 3.5)
    assert run(False, shifted) == plain
    assert run(True, None) == plain
    assert run(True, shifted) != plain


def test_the_thread_reads_aebs_prediction_and_survives_without_it(monkeypatch):
    th = ACCThread()
    pred = _pred()
    monkeypatch.setattr(Settings.instance(), "acc_scene_lookahead", True)

    def missing(name):
        raise KeyError(name)
    monkeypatch.setattr(registry, "get_thread", missing)
    assert th._read_ego_prediction() is None and th._tracker.use_learned_path

    monkeypatch.setattr(registry, "get_thread", lambda name: SimpleNamespace(is_alive=lambda: True, ego_prediction=pred))
    assert th._read_ego_prediction() is pred
    monkeypatch.setattr(registry, "get_thread", lambda name: SimpleNamespace(is_alive=lambda: True))
    assert th._read_ego_prediction() is None

    monkeypatch.setattr(Settings.instance(), "acc_scene_lookahead", False)
    assert th._read_ego_prediction() is None and not th._tracker.use_learned_path
