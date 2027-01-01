"""The compact telemetry reader gives what truck_telemetry gives, and steps aside when it cannot."""

from __future__ import annotations

import struct
from types import SimpleNamespace

import pytest

from core.settings import Settings
from core.telemetry_thread import block
from core.telemetry_thread.block import SIZE, BlockDecoder, BlockReader, agrees_with_library
from core.telemetry_thread.thread import TelemetryThread


def _data(trailers: int = 1, revision: int = 12, active: bool = True) -> bytearray:
    data = bytearray(SIZE)
    struct.pack_into("<?", data, 0, active)
    struct.pack_into("<I", data, 40, revision)
    struct.pack_into("<I", data, 52, 2)
    struct.pack_into("<f", data, 948, 22.5)
    struct.pack_into("<d", data, 2200, -12345.678)
    struct.pack_into("<16?", data, 1590, *[i < 6 for i in range(16)])
    data[2428:2428 + 15] = b"vehicle.volvo.x"
    data[4400:4406] = b"static"
    for slot in range(trailers):
        at = 6000 + slot * 1560
        struct.pack_into("<?", data, at + 80, True)
        struct.pack_into("<I", data, at + 148, 6)
        struct.pack_into("<d", data, at + 872, 7.25 + slot)
    return data


def _reader(data: bytearray) -> BlockReader:
    reader = BlockReader()
    reader._open = lambda: SimpleNamespace(buf=data, close=lambda: None)
    return reader


def test_the_fields_come_from_their_places():
    out = BlockDecoder()(bytes(_data(trailers=2)))
    assert (out["sdkActive"], out["game"], out["speed"], out["coordinateX"]) == (True, 2, 22.5, -12345.678)
    assert out["truckId"] == "vehicle.volvo.x" and out["substances"][:2] == ["static", ""]
    assert sum(out["truckWheelOnGround"]) == 6
    assert [t["worldX"] for t in out["trailer"]] == [7.25, 8.25]


def test_slots_after_the_first_detached_trailer_are_left_out():
    data = _data(trailers=3)
    struct.pack_into("<?", data, 6000 + 1560 + 80, False)
    assert len(BlockDecoder()(bytes(data))["trailer"]) == 1


def test_a_changed_truck_is_read_again():
    decode, data = BlockDecoder(), _data()
    assert decode(bytes(data))["truckId"] == "vehicle.volvo.x"
    data[2428:2428 + 15] = b"vehicle.scan.r\0"
    assert decode(bytes(data))["truckId"] == "vehicle.scan.r"


def test_every_field_agrees_with_the_library_when_it_is_installed():
    """CI has no truck_telemetry and gets None; any machine that has it must agree."""
    thread = TelemetryThread()
    assert agrees_with_library(bytes(_data(trailers=3)), thread._block._decode) is not False


@pytest.mark.parametrize("revision", [10, 13, 0])
def test_another_plugin_revision_is_left_to_the_library(revision):
    assert _reader(_data(revision=revision)).read() is None


def test_a_layout_the_library_reads_otherwise_is_left_to_it_for_good(monkeypatch):
    monkeypatch.setattr(block, "agrees_with_library", lambda data, decode: False)
    reader = _reader(_data())
    assert reader.read() is None
    monkeypatch.setattr(block, "agrees_with_library", lambda data, decode: True)
    assert reader.read() is None


def test_an_inactive_sdk_lets_go_of_the_block():
    closed = []
    reader = _reader(_data())
    assert reader.read()["sdkActive"]
    reader._shm = SimpleNamespace(buf=_data(active=False), close=lambda: closed.append(1))
    assert reader.read() == {"sdkActive": False}
    assert closed and reader._shm is None


def test_the_thread_saves_the_game_only_when_it_changes(monkeypatch):
    saved = []
    monkeypatch.setattr(Settings, "save_async", classmethod(lambda cls, values=None: saved.append(values)))
    monkeypatch.setattr(Settings.instance(), "last_game", 1)
    thread = TelemetryThread()
    thread.running = True
    thread._block = _reader(_data())
    thread.data.is_connected = True
    thread.loop()
    assert thread.sdk_initialized and saved == [{"last_game": 2}]
    monkeypatch.setattr(Settings.instance(), "last_game", 2)
    thread.loop()
    assert saved == [{"last_game": 2}]


def test_without_a_game_it_looks_less_often_and_picks_up_at_once(monkeypatch):
    from core.telemetry_thread import thread as module
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=lambda s: None))
    monkeypatch.setattr("ui.popup.popup_window.PopupWindow.emit", lambda *a, **k: None, raising=False)
    thread = TelemetryThread()
    thread.running = True

    def missing():
        raise FileNotFoundError
    thread._block._open = missing
    thread.loop()
    assert thread.loop_interval == TelemetryThread.loop_interval and not thread.sdk_initialized
    clock.now += 5.0
    thread.loop()
    assert thread.loop_interval > TelemetryThread.loop_interval
    monkeypatch.setattr(Settings.instance(), "last_game", 2)
    thread._block = _reader(_data())
    thread.loop()
    assert thread.loop_interval == TelemetryThread.loop_interval and thread.data.is_connected
