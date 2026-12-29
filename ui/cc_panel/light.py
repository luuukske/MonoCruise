"""Traffic light icon and countdown above the set speed. See ui/cc_panel/README.md, Traffic light."""

from __future__ import annotations

import math
import time
from collections.abc import Callable

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QLinearGradient, QPainter, QPen, QPixmap

from core.thread_management.registry import registry

RED, AMBER, GREEN = "red", "amber", "green"
_ORDER = (RED, AMBER, GREEN)
# Off the AEB red (#FF0000) and the speed limiter green (#008B00) on purpose.
LIGHT_COLORS = {RED: "#FF5A4D", AMBER: "#FFB02E", GREEN: "#35D07F"}
INK = "#FFFFFF"
# Logical px: lamp, gap between lamps, lamp to housing edge, white border, housing corner, gap to the seconds.
_LAMP, _LAMP_GAP, _EDGE, _BORDER, _CORNER, _TEXT_GAP = 9.5, 3.0, 3.4, 2.6, 6.0, 4.5
# The lamps next to the lit one, cut off by the crop.
_OTHER_LAMP_ALPHA = 0.5
# How far a cut end runs on past the closed size, and the length it fades out over.
_CUT_REACH, _CUT_FADE = 2.5, 5.0
_SLIDE_S = 0.75


def whole_seconds(left: float) -> int:
    """Rounded up, so it reads 1 until the light changes."""
    return max(1, math.ceil(left))


def light_ahead() -> tuple[str, int] | None:
    """The worker's light in whole seconds, so the panel repaints only on a new number."""
    try:
        worker = registry.get_thread("traffic_light_thread")
        if not worker.is_alive():
            return None
        with worker.data._lock:
            light = worker.data.light
        return None if light is None else (light[0], whole_seconds(light[1]))
    except (KeyError, AttributeError, TypeError, ValueError):
        return None


class LightView:
    """What the panel shows of one light, and its slide out from behind the set speed."""

    def __init__(self, ease_in: Callable[[float], float], ease_out: Callable[[float], float]) -> None:
        self._ease_in, self._ease_out = ease_in, ease_out
        # Kept after the light is gone, so it can slide away.
        self._last: tuple[str, int] | None = None
        # 0 hidden behind the set speed, 1 in place.
        self.visual = 0.0
        self._from = self._to = self._t0 = 0.0
        self._buf: QPixmap | None = None

    def set(self, light: tuple[str, int] | None) -> bool:
        """Show a light or slide the last one away; True while it has to move."""
        if light is not None and light[0] in LIGHT_COLORS:
            self._last = light
            target = 1.0
        else:
            target = 0.0
        if target != self._to:
            self._from, self._to, self._t0 = self.visual, target, time.monotonic()
        return self.visual != self._to

    def step(self) -> bool:
        """Advance the slide; True until it is done."""
        t = (time.monotonic() - self._t0) / _SLIDE_S
        if t >= 1.0:
            self.visual = self._to
        else:
            ease = self._ease_in if self._to > self._from else self._ease_out
            self.visual = self._from + (self._to - self._from) * ease(t)
        return self.visual != self._to

    def paint(
        self, pa: QPainter, size: tuple[int, int], dpr: float, sc: float, font: QFont, x: float,
        hidden_baseline: float, shown_baseline: float, eraser: QPixmap, eraser_at: QPointF,
    ) -> None:
        """Icon and seconds from ``x`` on, the baseline sliding up from behind the set speed."""
        alpha = max(0.0, (self.visual - 0.5) / 0.5)
        if alpha <= 0.0 or self._last is None:
            return
        color, seconds = self._last
        baseline = hidden_baseline + (shown_baseline - hidden_baseline) * self.visual
        buf = self._buffer(size, dpr)
        bp = QPainter(buf)
        try:
            bp.setRenderHint(QPainter.RenderHint.Antialiasing)
            bp.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            bp.setOpacity(alpha)
            width = _paint_icon(bp, x, baseline - QFontMetrics(font).capHeight() / 2.0, sc, color)
            bp.setFont(font)
            bp.setPen(QColor(INK))
            bp.drawText(QPointF(x + width + _TEXT_GAP * sc, baseline), f"{seconds}s")
            # The lead speed's soft mask, gone once in place: the icon reaches lower than the text.
            bp.setOpacity(min(1.0, 3.0 * (1.0 - self.visual)))
            bp.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationOut)
            bp.drawPixmap(eraser_at, eraser)
        finally:
            bp.end()
        pa.drawPixmap(0, 0, buf)

    def _buffer(self, size: tuple[int, int], dpr: float) -> QPixmap:
        wanted = max(1, int(size[0] * dpr)), max(1, int(size[1] * dpr))
        buf = self._buf
        if buf is None or (buf.width(), buf.height()) != wanted or buf.devicePixelRatio() != dpr:
            buf = self._buf = QPixmap(*wanted)
            buf.setDevicePixelRatio(dpr)
        buf.fill(Qt.GlobalColor.transparent)
        return buf


def _paint_icon(pa: QPainter, x: float, centre_y: float, sc: float, light: str) -> float:
    """A traffic light cropped around its lit lamp, which never moves; returns the width."""
    lamp, border = _LAMP * sc, _BORDER * sc
    half_side = lamp / 2.0 + (_EDGE + _BORDER) * sc
    reach = half_side + _CUT_REACH * sc
    top = -half_side if light == RED else -reach
    bottom = half_side if light == GREEN else reach
    crop = QRectF(-half_side, top, 2.0 * half_side, bottom - top)
    # A cut end's border runs on far outside the crop.
    far = 4.0 * half_side
    half = border / 2.0
    housing = crop.adjusted(half, half - (0.0 if light == RED else far), -half, (0.0 if light == GREEN else far) - half)
    pa.save()
    pa.translate(x + half_side, centre_y)
    pa.setClipRect(crop)
    pa.setPen(QPen(QColor(INK), border))
    pa.setBrush(QColor(0, 0, 0, 150))
    pa.drawRoundedRect(housing, _CORNER * sc, _CORNER * sc)
    pa.setPen(Qt.PenStyle.NoPen)
    for i, name in enumerate(_ORDER):
        color = QColor(LIGHT_COLORS[name])
        color.setAlphaF(1.0 if name == light else _OTHER_LAMP_ALPHA)
        pa.setBrush(color)
        pa.drawEllipse(QPointF(0.0, (i - _ORDER.index(light)) * (_LAMP + _LAMP_GAP) * sc), lamp / 2.0, lamp / 2.0)
    pa.setOpacity(1.0)
    pa.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationOut)
    for closed, edge, inward in ((RED, top, 1.0), (GREEN, bottom, -1.0)):
        if light != closed:
            fade = QLinearGradient(0.0, edge, 0.0, edge + inward * _CUT_FADE * sc)
            fade.setColorAt(0.0, QColor(0, 0, 0, 255))
            fade.setColorAt(1.0, QColor(0, 0, 0, 0))
            pa.fillRect(crop, fade)
    pa.restore()
    return 2.0 * half_side
