"""Traffic light probe: the recording format. The decoding and matching: tests/test_traffic_light.py."""
from __future__ import annotations

import gzip
import math
import struct

import pytest

import tools.semaphore_probe as sp
from core.traffic_light.buffer import SLOT
from core.road_layout.prefab import _CURVE, _curve_at


def _slot(x=0.0, z=0.0, *, yaw=0.0, kind=sp.LIGHT, state=2, number=0, left=5.0, cx=0, cz=0):
    return SLOT.pack(x, 0.0, z, cx, cz, math.cos(yaw / 2), 0.0, math.sin(yaw / 2), 0.0, kind, left, state, number)


def _buffer(*slots):
    return b"".join(slots).ljust(sp.BUFFER_SIZE, b"\0")


def test_the_rotation_order_is_read_from_upright_lights():
    lights = sp.decode(_buffer(_slot(yaw=1.0), _slot(yaw=-2.0)))
    assert sp.quaternion_votes(lights) == {"w, x, y, z": 2}


def test_a_recording_cut_off_mid_write_keeps_its_whole_frames(tmp_path):
    body = sp._MAGIC
    for i in range(50):
        body += sp._HEAD.pack(i * 0.1, i, False, True, 1.0, 2.0, 3.0, 0.5, 10.0, False) + _buffer(_slot(number=i % 4))
    whole = gzip.compress(body)
    path = tmp_path / "cut.sem.gz"
    path.write_bytes(whole[:-8])
    frames = sp.load(path)
    assert len(frames) == 50
    assert sp.decode(frames[5].raw)[0].number == 1


def test_the_junction_parser_reads_the_light_number_of_a_lane():
    curve = _CURVE.pack(0, 0, 0, 0, 0, 0, *[0.0] * 6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
                        *[-1] * 8, 0, 0, 3, 0, 0)
    assert _curve_at(curve, 0, 0).semaphore_id == 3
    assert struct.calcsize(_CURVE.format) == 132
