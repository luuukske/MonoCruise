"""The scene thread: its process, its missing siblings, and that only ACC reads it."""

import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core.scene_net import thread as T
from core.scene_net.model import SceneNet
from core.scene_net.worker import SceneNetWorker, _read_reply, _reply, pack, unpack
from tests.acc.harness import make_vehicle
from tests.scene_net.test_scene_inputs import _scene

ROOT = Path(__file__).resolve().parents[2]


class _Registry:
    def __init__(self, **threads):
        self.threads = threads

    def get_thread(self, name):
        return self.threads[name]


class _InProcess(SceneNetWorker):
    """The worker's protocol without a process: the answer is there on the next ``take``."""

    def __init__(self):
        super().__init__()
        self.net, self.hold = SceneNet(), False
        self._pipe = SimpleNamespace(close=lambda: None)

    def ask(self, tokens):
        if self._sent is not None:
            return False
        self._sent = tokens
        return True

    def take(self, wait_s):
        if self._sent is None or self.hold:
            return None
        tokens, self._sent = self._sent, None
        return tokens, self.net(tokens)


def _radar(k, vehicles=(), x=0.0, t0=100.0, **over):
    d = dict(_lock=threading.Lock(), paused=False, t_mono=t0 + k / 20.0, ego_t_kin=t0 + k / 20.0, vehicles=list(vehicles),
             trailer_vehicles=[], off_surface_ids=frozenset(), ego_x=x, ego_z=-20.0 * k / 20.0, ego_yaw_rad=0.0,
             ego_speed=20.0, ego_steer=0.0, ego_geometry=None, tmp_session=False)
    return SimpleNamespace(data=SimpleNamespace(**{**d, **over}), is_alive=lambda: True)


@pytest.fixture
def scene(monkeypatch, tmp_path):
    monkeypatch.setattr(T, "map_snapshot", lambda: None)
    s = T.SceneThread()
    s._log = T.ShadowLog(tmp_path)
    s._log._sink = SimpleNamespace(writerows=lambda rows: None, close=lambda: None)
    s._worker, s.running = _InProcess(), True

    def step(**threads):
        reg = _Registry(**threads)
        monkeypatch.setattr(T, "registry", reg)
        monkeypatch.setattr("core.scene_net.shadow_log.registry", reg)
        s.loop()
    s.step = step
    return s


def _lead(k):
    return make_vehicle(7, 0.0, -20.0 * k / 20.0 - 40.0, 20.0, yaw_rad=0.0)


def test_a_lead_straight_ahead_is_locked_with_every_other_sibling_missing(scene):
    for k in range(40):
        scene.step(radar_thread=_radar(k, [_lead(k)]))
    snap = scene.data.snapshot
    assert snap.ids == (7,) and snap.scores[7] > 0.0 and not snap.has_map
    assert np.abs(snap.path[:4, 1]).max() < 1.0


def test_a_missing_paused_or_repeated_radar_frame_runs_nothing(scene):
    scene.step()
    scene.step(radar_thread=_radar(1, [_lead(1)], paused=True))
    assert scene.data.snapshot is None
    scene.step(radar_thread=_radar(2, [_lead(2)]))
    seen = scene.data.snapshot
    scene.step(radar_thread=_radar(2, [_lead(2)]))
    assert seen is not None and scene.data.snapshot is seen


def test_an_answer_from_before_a_teleport_is_dropped(scene):
    scene._worker.hold = True
    scene.step(radar_thread=_radar(1, [_lead(1)]))
    assert scene._worker.busy
    scene.step(radar_thread=_radar(2, [], x=5000.0))
    scene._worker.hold = False
    scene._collect(0.0)
    assert scene.data.snapshot is None and not scene._locks.scores


def test_a_scene_survives_the_trip_to_the_process():
    tokens, _ = _scene(1.0, True)
    net, back = SceneNet(), unpack(pack(tokens))
    a, b = net(tokens), net(back)
    c = _read_reply(_reply(a), len(tokens.ids), net.K)
    for name in ("paths", "prob", "logit", "lateral", "veh_paths"):
        assert np.allclose(getattr(a, name), getattr(b, name), atol=1e-3), name
        assert np.allclose(getattr(a, name), getattr(c, name), atol=1e-3), name


def test_the_real_process_answers_and_its_loss_is_survived():
    tokens, _ = _scene(1.0, False)
    worker = SceneNetWorker()
    worker.start()
    try:
        end = time.monotonic() + 30.0
        while not worker.ask(tokens) and time.monotonic() < end:
            time.sleep(0.05)
        got = worker.take(5.0)
        assert got is not None and got[0] is tokens and len(got[1].logit) == len(tokens.ids)
        worker._process.terminate()
        worker._process.join(5.0)
        worker.ask(tokens)
        assert worker.take(1.0) is None and not worker.alive and not worker.ask(tokens)
    finally:
        worker.close()


def test_a_fresh_start_and_a_jump_count_only_after_a_second(scene):
    for k in range(40):
        scene.step(radar_thread=_radar(k, [_lead(k)]))
        snap = scene.data.snapshot
        assert snap.settled == (snap.t - 100.0 >= 1.0)
    assert scene.data.snapshot.settled
    scene._worker.hold = True
    scene.step(radar_thread=_radar(41, [_lead(41)], x=5000.0))
    assert scene.data.snapshot is None


def test_without_a_debug_log_it_runs_only_while_acc_is_on(scene, monkeypatch):
    scene._log = None
    monkeypatch.setattr(T.Settings.instance(), "acc_enabled", False)
    scene.step(radar_thread=_radar(1, [_lead(1)]))
    assert scene.data.snapshot is None
    monkeypatch.setattr(T.Settings.instance(), "acc_enabled", True)
    monkeypatch.setattr(T.Settings.instance(), "cc_mode", "Cruise control")
    scene.step(radar_thread=_radar(2, [_lead(2)]))
    assert scene.data.snapshot is not None


def test_only_acc_reads_the_scene_network():
    """ACC switched over on 2026-12-29. AEB waits for a full corpus run, on purpose."""
    readers = {p.relative_to(ROOT).as_posix() for p in (ROOT / "core").rglob("*.py")
               if "scene_net" not in p.parts and re.search(r"scene_thread|scene_net", p.read_text(encoding="utf-8"))}
    assert readers == {"core/acc/thread.py", "core/acc/tracker.py"}
