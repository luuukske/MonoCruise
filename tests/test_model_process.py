"""One helper process serves every network, and nobody's control loop waits for it."""

from __future__ import annotations

import time

import pytest

from core.model_process import ModelProcess


def _double():
    return b"double", lambda data: data * 2


def _broken():
    def run(data):
        raise ValueError("bad request")
    return b"broken", run


def _ask(pipe, data):
    pipe.send_bytes(data)
    assert pipe.poll(15.0)
    return pipe.recv_bytes()


@pytest.fixture
def models():
    host = ModelProcess()
    yield host
    for pipe in list(host._used):
        host.release(pipe)
    _until(lambda: host.process is None)


def _ended(process) -> bool:
    """A closed process object refuses every question, which is how the host leaves an ended one."""
    try:
        return not process.is_alive()
    except ValueError:
        return True


def _until(done, timeout=10.0):
    end = time.monotonic() + timeout
    while not done() and time.monotonic() < end:
        time.sleep(0.01)
    assert done()


def test_two_networks_share_one_process_and_one_failing_leaves_the_other_alone(models):
    a, b = models.connect(_double, 0), models.connect(_broken, 1)
    pid = models.process.pid
    assert a.poll(15.0) and a.recv_bytes() == b"double"
    assert b.poll(15.0) and b.recv_bytes() == b"broken"
    b.send_bytes(b"x")
    with pytest.raises((EOFError, OSError)):
        assert b.poll(15.0)
        b.recv_bytes()
    assert _ask(a, b"ab") == b"abab" and models.process.pid == pid


def test_the_process_ends_with_its_last_user_and_starts_again_for_the_next(models):
    first = models.connect(_double, 0)
    assert first.poll(15.0)
    process = models.process
    started = time.perf_counter()
    models.release(first)
    assert time.perf_counter() - started < 0.1, "a control loop may release"
    _until(lambda: models.process is None)
    _until(lambda: _ended(process))
    second = models.connect(_double, 0)
    assert second.poll(15.0) and second.recv_bytes() == b"double"


def test_a_killed_process_is_replaced_for_the_next_user(models):
    first = models.connect(_double, 0)
    assert first.poll(15.0)
    old = models.process
    old.terminate()
    old.join(5.0)
    second = models.connect(_double, 1)
    assert second.poll(15.0) and second.recv_bytes() == b"double"
    models.release(first)
    time.sleep(0.3)
    assert _ask(second, b"z") == b"zz", "the dead process's user must not end the new one"
