"""The scene network's inputs (core/scene_net/README.md): mirror symmetry, no map, no side effects.

Synthetic scenes only. Ego heads along -z (yaw 0), so ego's right is +x.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from core.road_layout.ego_lane import LineIndex
from core.road_layout.ego_route import build_route
from core.road_layout.game_map import pack_lane
from core.road_layout.lanes import LaneLine
from core.scene_net.inputs import (
    MIRROR_SWAPS, NE, NOWN, NV, NVW, EgoState, SceneInputs, arc_coords, mirror_signs,
)
from tests.acc.harness import make_vehicle

_KAPPA = 0.004


def _bend(s: float, right: float, side: float) -> tuple[float, float, float]:
    """World pose ``right`` metres off a bend, ``s`` along it; ``side`` -1 is its mirror image."""
    h = _KAPPA * s
    x = -(1.0 - math.cos(h)) / _KAPPA + right * math.cos(h)
    z = -(math.sin(h) / _KAPPA) - right * -math.sin(h)
    return side * x, z, side * h


def _scene(side: float, with_map: bool, blinker: bool = True):
    inputs, vehicles, route = SceneInputs(), [], None
    line = LaneLine("road", "test", tuple((x, 0.0, z) for x, z, _ in (_bend(s, 0.0, side) for s in range(-60, 261, 5))),
                    None, 1, 0, 1, 0.0)
    lanes = (pack_lane(line),)
    for k in range(40):
        t = k / 20.0
        x, z, yaw = _bend(20.0 * t, 0.4, side)
        e = EgoState(t, x, z, yaw, 20.0, side * 0.02, side * _KAPPA, 1.0, blinker and side > 0, blinker and side < 0)
        vehicles = []
        for vid, (s0, right, v) in enumerate(((30.0, 0.0, 18.0), (45.0, 3.6, 22.0), (70.0, -3.6, 15.0)), 1):
            px, pz, h = _bend(s0 + v * t, right, side)
            veh = make_vehicle(vid, px, pz, v, yaw_rad=h)
            veh._smooth_yaw = h
            veh._trail_history = [(i, *_bend(s0 + v * t - 40.0 + i, right, side)[:2]) for i in range(0, 41, 2)]
            vehicles.append(veh)
        route = build_route(lanes, LineIndex(lanes), 0, x, z, -math.sin(yaw), -math.cos(yaw)) if with_map else None
        inputs.push(e, vehicles, route)
    return inputs.tokens(e, vehicles, route, {1: route} if with_map else None, 0), vehicles


@pytest.mark.parametrize("with_map", [False, True])
def test_a_mirrored_scene_gives_the_mirrored_inputs(with_map):
    a, _ = _scene(1.0, with_map)
    b, _ = _scene(-1.0, with_map)
    signs = mirror_signs()
    assert a.has_map is with_map and a.ids == b.ids
    for name in ("alt", "hist", "trail", "veh", "own", "ego"):
        want = getattr(a, name) * signs[name]
        if name == "ego":
            for i, j in MIRROR_SWAPS:
                want[[i, j]] = want[[j, i]]
        np.testing.assert_allclose(getattr(b, name), want, atol=2e-3, err_msg=name)
    np.testing.assert_allclose(b.ref, a.ref * (1.0, -1.0), atol=1e-2)


def test_shapes_and_absent_vehicles_stay_empty():
    t, _ = _scene(1.0, False)
    assert t.ego.shape == (NE,) and t.veh.shape == (NV, NVW) and t.own.shape == (NV, NOWN)
    assert len(t.ids) == 3
    assert not t.veh[3:].any() and not t.own[3:].any()
    assert np.isfinite(t.ego).all() and np.isfinite(t.veh).all() and np.isfinite(t.own).all()


def test_trails_reach_the_network_in_egos_frame():
    t, _ = _scene(1.0, False)
    first = t.veh[t.ids.index(1)]
    trail = first[20:].reshape(-1, 3)
    assert trail[:, 0].all()
    # The lead's trail runs back along the bend toward ego, so it gets nearer with every sample.
    assert (np.diff(trail[:, 1]) < 0.0).all()


def test_building_a_scene_changes_no_vehicle():
    _, vehicles = _scene(1.0, False)
    before = [(v.speed, v.position.x, v._smooth_yaw, list(v._trail_history)) for v in vehicles]
    inputs = SceneInputs()
    e = EgoState(0.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 1.0)
    inputs.push(e, vehicles, None)
    inputs.tokens(e, vehicles, None, None, 0)
    assert before == [(v.speed, v.position.x, v._smooth_yaw, list(v._trail_history)) for v in vehicles]


def test_a_frame_that_goes_back_in_time_is_ignored():
    inputs = SceneInputs()
    e = EgoState(1.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 1.0)
    inputs.push(e, [], None)
    inputs.push(EgoState(0.5, 99.0, 0.0, 0.0, 20.0, 0.0, 0.0, 1.0), [], None)
    assert len(inputs._ego.t) == 1


@pytest.mark.parametrize("kappa", [0.02, -0.02, 0.0])
def test_arc_coords_reads_a_point_on_the_arc_as_on_it(kappa):
    s = 40.0
    x, y = (s, 0.0) if not kappa else (math.sin(kappa * s) / kappa, -(1.0 - math.cos(kappa * s)) / kappa)
    along, right = arc_coords(kappa, x, y)
    assert along == pytest.approx(s) and right == pytest.approx(0.0, abs=1e-9)
