"""The shipped scene network on synthetic scenes: does it tell ego's lane from the next one at all.

Held-out accuracy is measured by ``tools/scene_net/evaluate.py``; this only guards the weights and the forward pass.
"""

from __future__ import annotations

import numpy as np
import pytest

from core.road_layout.scene_lookahead import ND
from core.scene_net.inputs import NVD, EgoState, SceneInputs
from core.scene_net.model import SceneNet
from tests.scene_net.test_scene_inputs import _scene


@pytest.fixture(scope="module")
def net():
    return SceneNet()


@pytest.mark.parametrize("with_map", [False, True])
@pytest.mark.parametrize("side", [1.0, -1.0])
def test_round_a_bend_the_lead_is_in_lane_and_its_neighbours_are_not(net, side, with_map):
    t, _ = _scene(side, with_map, blinker=False)
    said = dict(zip(t.ids, net(t).in_lane))
    assert said[1] > 0.9
    # Without a map the far neighbour is less sure, but stays on the right side of a coin toss.
    assert max(said[2], said[3]) < (0.3 if with_map else 0.5)


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_signalling_counts_the_lane_ego_moves_into_and_keeps_its_own_lead(net, side):
    """Lukas, 2026-12-29: in a lane change ACC follows the lane ego moves into."""
    off = net(_scene(side, True, blinker=False)[0]).in_lane
    on = net(_scene(side, True, blinker=True)[0]).in_lane
    assert on[2] > off[2] + 0.3
    assert on[0] > 0.9 and on[1] < 0.3


def test_output_shapes_follow_the_vehicles_in_the_scene(net):
    t, _ = _scene(1.0, True)
    out = net(t)
    assert out.paths.shape == (net.K, ND, 2) and out.prob.sum() == pytest.approx(1.0, abs=1e-5)
    assert out.in_lane.shape == out.lateral.shape == (3,) and out.veh_paths.shape == (3, NVD, 2)


def test_an_empty_road_still_gives_a_path(net):
    inputs = SceneInputs()
    for k in range(20):
        e = EgoState(k / 20.0, 0.0, -k * 1.0, 0.0, 20.0, 0.0, 0.0, 1.0)
        inputs.push(e, [], None)
    out = net(inputs.tokens(e, [], None, None, 0))
    assert out.in_lane.shape == (0,) and np.isfinite(out.paths).all()
    best = out.paths[out.prob.argmax()]
    assert abs(best[3, 1]) < 1.5


def test_leaving_out_the_other_vehicles_paths_changes_no_lock():
    """The app skips those inputs; ego's path and the in-lane answers must not notice."""
    tokens, _ = _scene(1.0, True)
    net = SceneNet()
    a = net(tokens)
    tokens.own[:] = 0.0
    tokens.own_ref[:] = 0.0
    b = net(tokens)
    for name in ("paths", "prob", "logit", "lateral"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
