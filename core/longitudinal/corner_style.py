"""Cornering style for ACC's corner speed, picked apart from the acceleration style. See core/longitudinal/README.md, Corner speed."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

from .accel_envelope import EFFICIENCY, NORMAL, SPORT, AccelProfile


@dataclass(frozen=True, slots=True)
class CornerStyle:
    """Lateral accel ACC drives bends at, and its planned brake into them as a share of the CC brake."""

    label: str
    lat_ms2: float
    brake_share: float


def _of(profile: AccelProfile, label: str | None = None) -> CornerStyle:
    return CornerStyle(label or profile.label, profile.corner_lat_ms2, profile.corner_brake_share)


# Coach passengers react to cornering and braking forces, but SCS publishes no limit (Coaches
# preview, 2026). 1.7 is Lukas's own setting (2026-12-14), not a value read from the game.
BUS = CornerStyle(label="Bus", lat_ms2=1.7, brake_share=0.5)
SLOW = _of(EFFICIENCY, "Slow")

# Slowest first: the dropdown lists them in this order.
CORNER_STYLES: tuple[CornerStyle, ...] = (BUS, SLOW, _of(NORMAL), _of(SPORT))
CORNER_LABELS: tuple[str, ...] = tuple(s.label for s in CORNER_STYLES)

# The acceleration profile's name for Slow stays valid: configs saved while it was Efficiency.
_BY_KEY: dict[str, CornerStyle] = {s.label.lower(): s for s in CORNER_STYLES} | {EFFICIENCY.label.lower(): SLOW}


def corner_label(name: object) -> str | None:
    """The dropdown label for ``name`` (case-insensitive, Efficiency counts as Slow), None when unknown."""
    found = _BY_KEY.get(name.strip().lower()) if isinstance(name, str) else None
    return None if found is None else found.label


def resolve_corner_style(name: object, fallback: AccelProfile) -> CornerStyle:
    """Look up a style by label. Unknown names take the style matching ``fallback``'s own bend values."""
    label = corner_label(name)
    if label is None:
        label = corner_label(fallback.label)
    return _BY_KEY[label.lower()] if label is not None else _of(fallback)


@lru_cache(maxsize=32)
def with_corner_style(profile: AccelProfile, style: CornerStyle) -> AccelProfile:
    """``profile`` with its bends driven as ``style`` says. The acceleration side stays the profile's."""
    return replace(profile, corner_lat_ms2=style.lat_ms2, corner_brake_share=style.brake_share)
