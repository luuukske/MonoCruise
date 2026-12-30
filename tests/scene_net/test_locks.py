"""The lock rule the app and the offline evaluation share."""

import numpy as np

from core.cruise_control_thread.acc_controller import ANT_SCORE_FULL
from core.road_layout.scene_lookahead import D, ND
from core.scene_net import locks as K
from core.scene_net.model import SceneOutput
from tests.scene_net.test_scene_inputs import _scene


def _straight(k=1):
    return np.stack([np.stack([np.array(D), np.zeros(ND)], -1)] * k).astype(float)


def _arc(radius):
    s = np.array(D)
    return np.stack([radius * np.sin(s / radius), radius * (1 - np.cos(s / radius))], -1)[None]


def _out(n, logit):
    return SceneOutput(_straight(), np.ones(1), np.full(n, logit), np.zeros(n), np.zeros((n, 6, 2)))


def test_the_bend_is_the_turn_of_the_path_up_to_the_vehicle():
    s = np.array([[20.0, 60.0]])
    assert np.allclose(K.path_bend(_straight(), s), 0.0)
    assert np.allclose(K.path_bend(_arc(100.0), s), np.degrees(s / 100.0), atol=3.0)


def test_a_bend_takes_more_certainty_and_a_stopped_vehicle_less():
    straight, bend = K.score_rate(1.5, 0.0, False, K.BEND_CUT_MAP), K.score_rate(1.5, 40.0, False, K.BEND_CUT_MAP)
    assert straight > 0.0 > bend
    assert K.score_rate(1.5, 40.0, False, K.BEND_CUT_NO_MAP) < bend
    assert K.score_rate(0.0, 0.0, True, K.BEND_CUT_MAP) > 0.0 > K.score_rate(0.0, 0.0, False, K.BEND_CUT_MAP)


def test_a_lock_builds_over_time_drops_and_forgets_a_vehicle_that_left():
    tokens, _ = _scene(1.0, True, blinker=False)
    n, locks, t = len(tokens.ids), K.SceneLocks(), 10.0
    locks.step(t, tokens, _out(n, 5.0))
    assert n and all(v == 0.0 for v in locks.scores.values())
    for _ in range(20):
        t += 0.05
        locks.step(t, tokens, _out(n, 5.0))
    assert all(v == K.SCORE_MAX for v in locks.scores.values())
    for _ in range(30):
        t += 0.05
        locks.step(t, tokens, _out(n, -5.0))
    assert all(v == K.SCORE_MIN for v in locks.scores.values())
    tokens.ids = []
    locks.step(t + 1.5, tokens, _out(0, 0.0))
    assert not locks.scores


def test_a_sure_answer_reaches_full_confidence_within_a_quarter_second():
    # ACC reads the score's size as confidence: a range under ANT_SCORE_FULL would make it follow half-heartedly.
    assert K.SCORE_MAX >= ANT_SCORE_FULL
    tokens, _ = _scene(1.0, True, blinker=False)
    n, locks, t = len(tokens.ids), K.SceneLocks(), 10.0
    for i in range(7):
        locks.step(t + 0.05 * i, tokens, _out(n, -5.0))
    assert all(v == K.SCORE_MIN for v in locks.scores.values())
    for i in range(7, 12):
        locks.step(t + 0.05 * i, tokens, _out(n, 5.0))
    assert n and all(v >= ANT_SCORE_FULL for v in locks.scores.values())
