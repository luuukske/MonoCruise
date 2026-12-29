"""CC panel traffic light: place, crop, slide, AEB flash and the settings row. See ui/cc_panel/README.md."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QPoint
from PySide6.QtGui import QColor, QImage, QPainter, QRegion
from PySide6.QtWidgets import QApplication, QWidget

from core.settings import Settings
from ui.cc_panel import light as light_module
from ui.cc_panel.light import LIGHT_COLORS, whole_seconds
from ui.main_window.settings_panel import SettingsPanel


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def panel(qapp):
    from ui.cc_panel.main import cc_panel

    p = cc_panel("80 km/h", "Cruise control", True, scale_mult=2.0)
    yield p
    p.stop()


def _render(p, *, visual=None, **fields) -> QImage:
    state = dict(
        text_content="80 km/h", cc_mode="Cruise control", cc_enabled=True, acc_enabled=False, acc_locked=False,
        AEB_warn=False, lead_vehicle_speed=None, speed_unit="km/h", light=None, _complete_update=True,
    )
    state.update(fields)
    p._widget._on_update(state)
    p._widget._light_timer.stop()
    p._light_view.visual = p._light_view._to if visual is None else visual
    img = QImage(p._panel_w, p._panel_h, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(QColor("#000000"))
    pa = QPainter(img)
    p._widget.render(pa, QPoint(0, 0), QRegion(), QWidget.RenderFlag.DrawChildren)
    pa.end()
    return img


def _box(img: QImage, name: str) -> tuple[int, int, int, int] | None:
    """Bounding box of a lamp's own colour."""
    want = QColor(name)
    hits = [
        (x, y) for y in range(img.height()) for x in range(img.width())
        if max(abs(a - b) for a, b in zip(QColor(img.pixel(x, y)).getRgb()[:3], want.getRgb()[:3])) < 12
    ]
    if not hits:
        return None
    xs, ys = [x for x, _ in hits], [y for _, y in hits]
    return min(xs), min(ys), max(xs), max(ys)


def test_red_and_green_light_the_same_spot(panel):
    red = _box(_render(panel, light=("red", 12)), LIGHT_COLORS["red"])
    green = _box(_render(panel, light=("green", 12)), LIGHT_COLORS["green"])
    assert red and green
    assert max(abs(a - b) for a, b in zip(red, green)) <= 1


def test_a_third_digit_does_not_move_the_light(panel):
    two = _box(_render(panel, light=("red", 9)), LIGHT_COLORS["red"])
    three = _box(_render(panel, text_content="120 km/h", light=("red", 9)), LIGHT_COLORS["red"])
    assert two == three


def test_without_a_light_the_panel_is_drawn_as_before(panel):
    before = _render(panel)
    _render(panel, light=("green", 5))
    assert _render(panel) == before


def test_an_aeb_flash_hides_the_light_and_its_end_brings_it_back(panel):
    _render(panel, light=("red", 9))
    assert panel._light_view._to == 1.0
    panel._widget._on_update({"AEB_warn": True})
    assert panel._light_view._to == 0.0
    panel._widget._on_update({"AEB_warn": False})
    assert panel._light_view._to == 0.0, "the flash still runs out"
    panel._AEB_warn_off_time = time.time() - 10.0
    panel._widget._blink_tick()
    assert panel._light_view._to == 1.0


def test_the_light_slides_in_and_the_timer_stops(panel, monkeypatch):
    clock = [50.0]
    monkeypatch.setattr("ui.cc_panel.light.time.monotonic", lambda: clock[0])
    view, widget = panel._light_view, panel._widget
    widget._on_update({"light": ("green", 8)})
    assert widget._light_timer.isActive() and view.visual == 0.0
    seen = []
    for _ in range(9):
        clock[0] += 0.1
        widget._light_tick()
        seen.append(view.visual)
    assert seen == sorted(seen) and seen[-1] == 1.0
    assert not widget._light_timer.isActive()


def test_seconds_round_up_to_one_until_the_change():
    assert [whole_seconds(s) for s in (10.0, 9.01, 1.0, 0.2, 0.0)] == [10, 10, 1, 1, 1]


def test_a_missing_or_dead_worker_shows_no_light(monkeypatch):
    def missing(name):
        raise KeyError(name)

    monkeypatch.setattr(light_module.registry, "get_thread", missing)
    assert light_module.light_ahead() is None
    data = SimpleNamespace(light=("green", 8.2), _lock=threading.Lock())
    for alive, wanted in ((True, ("green", 9)), (False, None)):
        worker = SimpleNamespace(data=data, is_alive=lambda alive=alive: alive)
        monkeypatch.setattr(light_module.registry, "get_thread", lambda name, worker=worker: worker)
        assert light_module.light_ahead() == wanted


def test_the_settings_row_saves_and_goes_with_the_panel(qapp, monkeypatch):
    s = Settings.instance()
    saved = s.traffic_light_countdown, s.show_cc_ui
    s.traffic_light_countdown, s.show_cc_ui = False, True
    monkeypatch.setattr(SettingsPanel, "_get_thread", staticmethod(lambda name: None))
    host = QWidget()
    try:
        p = SettingsPanel(
            host, s, on_save=lambda: None, on_reset=lambda: None,
            show_confirm=lambda *a, **k: None, show_consent=lambda **kw: None,
        )
        p._bind_timer.stop()
        row = p.chk_traffic_light.parentWidget()
        assert not p.chk_traffic_light.isChecked() and not row.isHidden()
        p.chk_traffic_light.setChecked(True)
        assert s.traffic_light_countdown is True
        p.chk_show_speed.setChecked(False)
        assert s.show_cc_ui is False and row.isHidden()
        p.chk_show_speed.setChecked(True)
        assert not row.isHidden()
    finally:
        s.traffic_light_countdown, s.show_cc_ui = saved
        host.deleteLater()
