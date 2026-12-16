"""The scene worker may miss a frame. It must never answer with another frame's path."""

from types import SimpleNamespace

import numpy as np

from core.aeb.calibration import DEFAULT
from core.aeb.learned_paths import LearnedPaths
from core.radar.traffic import build_arc
from core.road_layout import scene_worker
from core.road_layout.ego_route import LaneRoute
from core.road_layout.scene_lookahead import N_FEAT, ND, SceneModel
from core.road_layout.scene_worker import SceneWorker


def test_spawned_model_matches_inline_for_ego_and_a_batch(monkeypatch):
    # CI scheduling is not a latency test. The deadline is exercised with a stalled pipe below.
    monkeypatch.setattr(scene_worker, "_WAIT_S", 10.0)
    worker = SceneWorker()
    worker.start()
    try:
        assert worker._pipe.poll(15)
        model = SceneModel()
        rng = np.random.default_rng(42)
        for n in (1, 3):
            rows = rng.standard_normal((n, N_FEAT)).astype(np.float32)
            offsets, probabilities = worker(rows)
            expected, weights = model(rows)
            np.testing.assert_allclose(offsets, expected, atol=1e-4)
            np.testing.assert_allclose(probabilities, weights, atol=1e-5)
    finally:
        worker.close()
    assert worker(rows) is None


class _Pipe:
    def __init__(self):
        self.sent = []
        self.replies = []
        self.waits = []
        self.closed = False

    def send_bytes(self, data):
        self.sent.append(data)
        if len(self.sent) == 2:
            self.replies.append(np.full(2 * ND + 1, 2, np.float32).tobytes())

    def poll(self, timeout=0):
        self.waits.append(timeout)
        return bool(self.replies)

    def recv_bytes(self, limit):
        reply = self.replies.pop(0)
        if reply is None:
            raise EOFError
        assert len(reply) <= limit
        return reply

    def close(self):
        self.closed = True


def test_startup_is_nonblocking_and_a_timeout_neither_queues_nor_reuses_a_prediction():
    worker = SceneWorker()
    pipe = worker._pipe = _Pipe()
    rows = np.zeros((1, N_FEAT), np.float32)
    assert worker(rows) is None
    assert not pipe.sent and pipe.waits == [0]
    pipe.replies.append(bytes([1]))
    assert worker(rows) is None
    assert 0 < pipe.waits[-1] < 1 / 60
    assert worker(rows) is None
    assert len(pipe.sent) == 1 and pipe.waits[-1] == 0
    pipe.replies.append(np.ones(2 * ND + 1, np.float32).tobytes())
    offsets, prob = worker(rows + 1)
    assert len(pipe.sent) == 2
    assert np.all(offsets == 2) and np.all(prob == 2)


def test_worker_death_and_model_reset_never_load_weights_on_the_live_loop():
    worker = SceneWorker()
    pipe = worker._pipe = _Pipe()
    pipe.replies.append(None)
    paths = LearnedPaths(worker)
    rows = np.zeros((1, N_FEAT), np.float32)
    assert paths._net()(rows) is None
    assert pipe.closed
    paths.clear()
    assert paths._net() is worker
    assert paths._net()(rows) is None


def test_missing_replies_do_not_refresh_the_last_good_path():
    rows = np.zeros((1, 1, ND, 2), np.float32), np.ones((1, 1), np.float32)
    replies = iter([rows, None, None])
    paths = LearnedPaths(lambda _: next(replies))
    route = LaneRoute(((0.0, 0.0), (0.0, -200.0)), 0.0, 0.0, 0, "road", 1, (), 200.0, None)
    snap = SimpleNamespace(route=route)
    arc = build_arc(0.0, 0.0, 0.0, 20.0, 0.0, 1.3, 5.0)
    for now in (1.0, 1.1, 1.4):
        paths.step(now, snap, (now, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0), [],
                   (False, False, 0.0, 0.0, 0, 0.0, False), DEFAULT)
        assert paths.ego_prediction.t == 1.0
        assert (paths.ego_arc(arc, now) is not None) == (now < 1.3)
