"""Settings-panel wiring for the corner speed style dropdown.

The row sits under the ACC checkbox and shows only while ACC is on, since corner speed is an ACC feature.
"""
from __future__ import annotations

import pytest

from PySide6.QtWidgets import QApplication, QWidget

from core.longitudinal.corner_style import CORNER_LABELS
from core.settings import Settings
from ui.main_window.settings_panel import SettingsPanel


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def panel(qapp):
    settings = Settings.instance()
    settings.cc_mode = "Cruise control"
    settings.cc_accel_profile = "Normal"
    settings.cc_corner_style = "Normal"
    settings.acc_enabled = True
    settings.cc_start_button = None

    host = QWidget()
    p = SettingsPanel(
        host,
        settings,
        on_save=lambda: None,
        on_reset=lambda: None,
        show_confirm=lambda *a, **k: None,
        show_consent=lambda **kw: None,
    )
    yield p, settings
    host.deleteLater()


def _row_hidden(p) -> bool:
    return p._grid.itemAtPosition(p._acc_corner_row, 1).widget().isHidden()


def test_dropdown_offers_every_style_and_the_bus(panel):
    p, _ = panel
    values = [p.opt_corner_style.itemText(i) for i in range(p.opt_corner_style.count())]
    assert values == list(CORNER_LABELS)
    assert "Bus" in values


def test_dropdown_starts_on_the_saved_style(panel):
    p, _ = panel
    assert p.opt_corner_style.currentText() == "Normal"


def test_selecting_a_style_writes_only_the_corner_setting(panel):
    p, settings = panel
    p.opt_corner_style.setCurrentText("Bus")
    assert settings.cc_corner_style == "Bus"
    assert settings.cc_accel_profile == "Normal"


def test_changing_the_acceleration_style_leaves_the_corner_dropdown_alone(panel):
    p, settings = panel
    p.opt_corner_style.setCurrentText("Slow")
    p.opt_accel_style.setCurrentText("Sport")
    assert (settings.cc_accel_profile, settings.cc_corner_style) == ("Sport", "Slow")
    assert p.opt_corner_style.currentText() == "Slow"


def test_an_efficiency_acceleration_style_shows_slow_when_no_style_was_saved(panel):
    p, settings = panel
    settings.cc_accel_profile = "Efficiency"
    settings.cc_corner_style = "ludicrous"
    p.apply_settings(settings)
    assert p.opt_corner_style.currentText() == "Slow"


def test_row_follows_the_acc_checkbox(panel):
    p, settings = panel
    assert not _row_hidden(p)

    settings.acc_enabled = False
    p.apply_settings(settings)
    assert _row_hidden(p)

    p._on_acc_toggled(False)
    assert _row_hidden(p)

    settings.acc_enabled = True
    p.apply_settings(settings)
    assert not _row_hidden(p)


def test_bulk_reload_repaints_the_dropdown_without_echoing(panel):
    p, settings = panel
    settings.cc_corner_style = "Bus"
    p.apply_settings(settings)
    assert p.opt_corner_style.currentText() == "Bus"
    assert settings.cc_corner_style == "Bus"


def test_a_junk_stored_style_shows_the_acceleration_styles_in_the_widget(panel):
    p, settings = panel
    settings.cc_accel_profile = "Sport"
    settings.cc_corner_style = "ludicrous"
    p.apply_settings(settings)
    assert p.opt_corner_style.currentText() == "Sport"
