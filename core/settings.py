"""Settings singleton: Settings.load in main; read/write via Settings.x and Settings.save()."""

from __future__ import annotations

import atexit
import copy
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from dataclasses import MISSING, dataclass, field
from pathlib     import Path

from core.thread_management.registry import registry

# Frozen build: config.json lives next to the exe (updater expects that path).
if getattr(sys, "frozen", False):
    CONFIG_PATH = Path(sys.executable).resolve().parent / "config.json"
else:
    CONFIG_PATH = Path(__file__).parent.parent / "config.json"
BACKUP_PATH = CONFIG_PATH.with_suffix(CONFIG_PATH.suffix + ".bak")

# Brief coast-fit (0.01) made mapping worse. Remap that value back to 0.07.
_COAST_FIT_MAPPER_ROLLING_RESISTANCE = 0.01

# cc_accel_max_ms2 used to be the accel ceiling itself, then a 2.5 rail that sat
# under Normal's low-speed pull. Both shipped values are remapped to the default.
_LEGACY_CC_ACCEL_MAX_MS2 = 1.0
_PREVIOUS_RAIL_CC_ACCEL_MAX_MS2 = 2.5

_log = logging.getLogger("settings")

# Serializes config.json reads and writes. Taken before _state_lock, never after it.
_IO_LOCK = threading.RLock()
_FLUSH_TIMEOUT_S = 3.0


class _SingletonMeta(type):
    _instances: dict[type, object] = {}
    _lock = threading.Lock()

    def __call__(cls, *args, **kwargs):
        with cls._lock:
            if cls not in cls._instances:
                cls._instances[cls] = super().__call__(*args, **kwargs)
        return cls._instances[cls]

    def __getattribute__(cls, name):
        # Forward class-level field access (Settings.some_field) to the singleton instance.
        if not name.startswith("_"):
            try:
                dataclass_fields = super().__getattribute__("__dataclass_fields__")
                if name in dataclass_fields:
                    # No lock: one field is read whole, and a lock here stalled every reader behind one.
                    return getattr(_SingletonMeta._instances.get(cls) or cls(), name)
            except AttributeError:
                pass
        return super().__getattribute__(name)


# Consent text version for opt-in clip sharing. Bump whenever the shipped
# clip_contribution.md changes what leaves the machine, so the prompt reopens.
CONSENT_VERSION = 1


@dataclass
class Settings(metaclass=_SingletonMeta):
    # General settings
    debug: bool = False
    last_game: int = 1 # 1 = ETS2, 2 = ATS
    # How long a thread waiting for the Python lock lets a busy one run first (config.json only).
    # Python's default is 5; see core/thread_management/README.md, "GIL switch interval".
    gil_switch_ms: float = 1.0

    # Update channel: "stable" (default) or "preview" (opt into prereleases).
    # The updater reads this from config.json to decide which releases to offer.
    update_channel: str = "stable"

    # notify_for_updates: boot popup when update found; banner/tint always (update_check).
    notify_for_updates: bool = True
    # Written by update_check: throttle, cached latest tag, last popup time.
    last_update_check: float = 0.0
    latest_known_version: str = ""
    last_update_popup: float = 0.0

    # Whole minutes with the game SDK connected, and how many support
    # prompts have been dismissed. History, not user knobs (core/usage_hours.py).
    usage_minutes: int = 0
    support_prompts_dismissed: int = 0

    # UI position/appearance
    panel_x: int = None
    panel_y: int = None
    cc_panel_scaling: float = None
    show_cc_ui: bool = True
    # Countdown of the traffic light ahead on the cruise panel (core/traffic_light). ACC stops for lights whatever this says.
    traffic_light_countdown: bool = False
    hide_button_action: bool = False
    bar_variable: bool = True

    # User Input
    device: object = None
    gasaxis: int = None
    brakeaxis: int = None
    brake_inverted: bool = False
    gas_inverted: bool = False
    # Both pedals on one axis that rests in the middle. inverted selects its negative half.
    shared_pedal_axis: bool = False

    # Pedal configuration
    gas_exponent_variable: float = None
    brake_exponent_variable: float = None
    weight_adjustment: bool = True
    polling_rate: int = 100
    # Shift to neutral at crawl when stopping; back to drive on gas (manual + ACC).
    auto_neutral: bool = False

    # OPD
    max_opd_brake_variable: float = 0.04
    opd_mode_variable: int = 0
    offset_variable: float = 0.25

    # Safety & warnings
    hazards_variable: bool = True
    autodisable_hazards: bool = True
    # Brake hold at a stop. Off, a stopped truck is not held and can roll.
    hill_assist: bool = True
    autostart_variable: bool = True
    AEB_enabled: bool = False
    # Lane geometry from the installed game's own map files (core/map_thread).
    # Off means ACC and AEB never see the map: today's behaviour exactly.
    map_data_enabled: bool = True
    # Layer TruckersMP's own map additions over the base map while connected to a server.
    # A config.json switch only; off leaves the base game's roads.
    map_tmp_enabled: bool = True
    # ACC's lane lookahead along AEB's predicted ego path (core/road_layout/learned_path.py).
    # A config.json switch; off leaves ACC on the map path exactly as without it.
    acc_scene_lookahead: bool = True
    # Lane departure rumble on the wheel's force feedback (core/lane_departure). Off by default; Warn in the
    # settings' Lane departure dropdown.
    ldw_enabled: bool = False
    ldw_intensity: float = 1.0
    ldw_min_speed_kmh: float = 60.0
    # Bench test: warn on every close call, ignoring blinker, deliberate steering and bend rules.
    ldw_test_mode: bool = False
    # Lane keeping assist: a short steer back when the LDW detector catches a drift out of the lane, on the LA
    # core (core/lane_departure/lka.py). Off by default, config only for now; works with the rumble on or off.
    lka_enabled: bool = False
    lka_strength: float = 1.0
    # TruckersMP moderation gave the go-ahead for it; a config.json switch to keep it off there.
    lka_tmp_enabled: bool = True
    # LA steering through the same FFB plugin's servo (core/la). Config only, testers, no UI.
    la_enabled: bool = False
    la_strength: float = 1.0
    la_min_speed_kmh: float = 60.0
    # Fixed calibration for debugging: game force per m/s^2 of cornering, curvature per unit; 0 learns them.
    la_force_per_ms2: float = 0.0
    # The rim with hands, force units per lock per s^2; the servo is designed on it. 0 is the default (650).
    la_wheel_inertia: float = 0.0
    # The servo's design on that rim, from the wheel check (tools/la_servo_bench.py check): bandwidth in Hz and damping
    # ratio (0 is the default, 2 Hz and 0.7), and damping first under the cap. Used by LA and the lane keeping assist.
    la_bandwidth_hz: float = 0.0
    la_damping: float = 0.0
    la_damping_first: bool = False
    # A second servo design for the road, from the wheel calibration (0: none): blended in as the game's centring grows,
    # all of it from about 60 km/h. Used by LA and the lane keeping assist. core/la/README.md, "Fast on the road".
    la_road_inertia: float = 0.0
    la_road_bandwidth_hz: float = 0.0
    la_road_damping: float = 0.0
    # LA's servo cap out of 10000 (0 is the default 3000, bounded 1000 to 6000, the plugin's hard maximum). LA only: the
    # lane keeping assist never reads it. Raise it to hold harder bends (about 560 units per m/s^2 of cornering).
    la_servo_cap: float = 0.0
    # The plugin's push ahead (layout 5): the rim's own inertia, damping and friction from the wheel check's fit, and
    # its lead (the wheel's delay, s). 0 is none. Shared by LA and the lane keeping assist: they are the wheel's.
    la_ff_inertia: float = 0.0
    la_ff_damping: float = 0.0
    la_ff_friction: float = 0.0
    la_servo_lead_s: float = 0.0
    # How far ahead of now the push ahead follows the target's planned motion (the wheel's delay, s); 0 is now.
    la_ff_plan_s: float = 0.0
    # What the friction push climbs to while the wheel stands (a wheel that needs more to start than to slide).
    la_ff_breakaway: float = 0.0
    # Share of the game's steady FFB force removed while the assist steers, 0 to 1; 0 keeps the game's feel.
    la_cancel_share: float = 0.0
    la_kappa_per_steer: float = 0.0
    # The learned calibration kept for the next start (force_per_ms2, kappa_per_steer); used once the drive confirms it.
    la_saved_calibration: dict = field(default_factory=dict)
    # Learn the wheel from normal driving and park the servo at a still target (core/la/wheel_learner.py, LA and LKA).
    la_wheel_learning: bool = True
    # What the wheel learner learned, kept locally for the next start; delete it to learn afresh.
    la_wheel_learned: dict = field(default_factory=dict)
    # The wheel calibration (tools/la_servo_bench.py calibrate --save); while it is set the learner never steps the design.
    la_wheel_profile: dict = field(default_factory=dict)
    # Off on TruckersMP until moderation has answered for a steering torque (they cleared the rumble).
    la_tmp_enabled: bool = False
    # Test: keep steering through junctions, forks and merges; bends limited by lateral acceleration only.
    la_follow_all: bool = False
    # Test: steer above the arm speed whatever the driver does (no hand-backs, no hands-on check, no bend limit).
    la_always_on: bool = False
    # Warning style label from core/aeb/warning_sounds.py, and its volume in percent.
    aeb_sound: str = "Original"
    aeb_sound_volume: int = 100
    # Debug AEB clip capture: grab a screen thumbnail per clip for tagging context.
    aeb_capture_screenshots: bool = True
    # Opt-in clip sharing. Off until the consent prompt is accepted; the version
    # records which text was agreed to, so a changed document re-prompts.
    aeb_contribute: bool = False
    # Compared against CONSENT_VERSION below; older means the prompt reopens.
    aeb_contribute_consent_version: int = 0
    # Server intake policy cache (written by core/aeb/intake_policy.py, not user
    # knobs). Raw text is kept so unknown fields survive a round trip.
    aeb_intake_policy_json: str = ""
    aeb_intake_checked: float = 0.0
    # Delete a contributed clip once the server confirms it holds it. Debug
    # users never delete, whatever this says: that store is the working corpus.
    aeb_delete_after_upload: bool = True
    # Tell the user when a clip leaves the machine. Default on deliberately: a
    # silent background upload is what the notification exists to disprove.
    aeb_contribute_notify: bool = True
    # How many straight sub-40 clips this machine has triaged. Persisted so the
    # one-in-ten sample keeps its cadence across restarts, not a user knob.
    aeb_triage_straight_seen: int = 0
    # Same cadence for standard in-lane braking and ego-caused scenes, plus the
    # local day and how many clips it has sent (core/aeb/README.md section 15).
    aeb_triage_standard_seen: int = 0
    aeb_triage_reckless_seen: int = 0
    aeb_triage_day: str = ""
    aeb_triage_day_sent: int = 0

    # Cruise/ACC/Custom buttons
    brakedeadzone_variable: bool = True
    cc_dec_button: object = None
    cc_inc_button: object = None
    cc_start_button: object = None
    acc_dist_inc_button: object = None  # raises gap (toward farthest, level 4)
    acc_dist_dec_button: object = None  # lowers gap (toward closest, level 1)
    cc_mode: str = "Cruise control"
    acc_enabled: object = None
    acc_gap_level: int = 3  # 1=closest, 4=farthest. Drives ACC headway and cc_panel lines.
    # Acceleration style: shapes how hard CC/ACC pull at a given speed.
    cc_accel_profile: str = "Normal"
    # Cornering style for ACC's bend speed. A config without it starts on the acceleration style.
    cc_corner_style: str = "Normal"
    long_increments: int = 1
    short_increments: int = 5
    long_press_reset: bool = True

    # PID tuning (cruise_control_thread): defaults aligned with config.json
    cc_kp: float = 0.5
    cc_ki: float = 0.0
    cc_kd: float = 0.2
    cc_integral_clamp: float = 3.0
    # Safety rail above the envelope in core/longitudinal/accel_envelope.py, not the
    # shaper. Lowering it caps Efficiency and Normal; Sport ignores it.
    cc_accel_max_ms2: float = 4.0
    cc_accel_min_ms2: float = -1.0

    # PID tuning for SpeedLimiter: independent of CC so each can be tuned separately.
    # Brake floor is gentler than CC: a limit set too low must not haul the truck down.
    limiter_kp: float = 1.3
    limiter_ki: float = 0.0
    limiter_kd: float = 0.25
    limiter_integral_clamp: float = 3.0
    limiter_accel_min_ms2: float = -0.8

    # CC set-speed clamp and always-on limiter cap (Speed limiter mode); None disables.
    global_speed_limit_kmh: float | None = None
    # Road speed limit from the SDK: lowers the cap above, and drives the CC set speed.
    autospeedlimit_variable: bool = False
    autospeedtarget_variable: bool = False

    # AccelToPedals tuning: split gas (PID) / brake (feedforward + trim PI) architecture.
    # Weight baselines and smoothing constants stay fixed in code.
    mapper_accel_scale_ms2: float = 1.0       # baseline max gas accel for capacity estimate
    # Nominal brake scale. Not the max decel itself: baseline_brake_ms2 applies a
    # measured per-load-class multiplier on top (see core/sending_thread/README.md).
    mapper_brake_scale_ms2: float = 6.5
    mapper_rolling_resistance: float = 0.07   # rolling resistance coefficient for road load

    # Adaptive brake efficiency
    brake_efficiency_learning: bool = True
    brake_efficiency_alpha: float = 0.05
    brake_efficiency_warn_ratio: float = 0.75

    # PedalCapacityTracker: persisted estimates (0 = use baseline on next startup)
    # Learned brake correction on the rig baseline; dimensionless, 0 = unset.
    pedal_capacity_brake_scale: float = 0.0
    # Model version the scale above was learned under; a mismatch relearns it.
    pedal_capacity_brake_model: int = 0
    # Superseded by pedal_capacity_brake_scale: an absolute m/s2 cannot survive a
    # trailer hookup. Retained so existing config files still load.
    pedal_capacity_max_brake_ms2: float = 11.457
    # Legacy global accel scalar: kept as the cold-start seed source for the
    # shape-function anchor below before any new sample has been taken.
    pedal_capacity_max_accel_ms2: float = 2.124
    # Shape-function anchor gain at anchor gear (see pedal_capacity.py).
    pedal_capacity_accel_anchor_gain_ms2: float = 0.0
    # Per-gear ratio step for accel shape (0 = in-code default on startup).
    pedal_capacity_accel_ratio_step: float = 0.0
    # Zero-pedal tractive accel: the intercept of the affine pedal model.
    pedal_capacity_accel_zero_offset_ms2: float = 0.0
    # Mass law the anchor above is normalized under; an older one is migrated once.
    pedal_capacity_accel_mass_model: int = 0
    # Learned exponent on the SDK gear ratio (0 = in-code default on startup).
    pedal_capacity_accel_ratio_exponent: float = 0.0
    # 1: the anchor is quoted at a reference gear ratio; 0 (older): at gear 6, migrated once.
    pedal_capacity_accel_gear_model: int = 0
    # AEB brake scale per "game|truck|trailers", learned from firm braking only.
    aeb_brake_scales: dict = field(default_factory=dict)
    # Measured full-pedal stops per "game|truck|trailers|slider": [[mass_kg, [ratios]], ...].
    aeb_full_pedal: dict = field(default_factory=dict)

    _saved_state: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _state_lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False, compare=False)

    @staticmethod
    def _normalize_increment(value: object) -> int:
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            match = re.search(r"\d+", value)
            if match:
                return int(match.group(0))
        return 1

    @staticmethod
    def _normalize_accel_profile(value: object) -> str:
        from core.longitudinal.accel_envelope import PROFILE_LABELS

        if isinstance(value, str):
            for label in PROFILE_LABELS:
                if label.lower() == value.strip().lower():
                    return label
        _log.warning("invalid cc_accel_profile %r; falling back to 'Normal'", value)
        return "Normal"

    @staticmethod
    def _normalize_corner_style(value: object, accel_profile: str) -> str:
        from core.longitudinal.corner_style import corner_label

        label = corner_label(value)
        if label is None:
            label = corner_label(accel_profile) or "Normal"
            _log.warning("invalid cc_corner_style %r; falling back to %r", value, label)
        return label

    def _adopt_legacy_usage_seconds(self, data: dict) -> None:
        """Fold a pre-minute usage_seconds value into usage_minutes. Once."""
        if "usage_minutes" in data or "usage_seconds" not in data:
            return
        try:
            minutes = int(float(data["usage_seconds"]) // 60)
        except (TypeError, ValueError, OverflowError):
            return
        if minutes <= 0:
            return
        self.usage_minutes = minutes
        _log.info("converted stored usage to %d minutes", minutes)

    @staticmethod
    def _normalize_channel(value: object) -> str:
        if isinstance(value, str) and value.lower() in {"stable", "preview"}:
            return value.lower()
        _log.warning("invalid update_channel %r; falling back to 'stable'", value)
        return "stable"

    def _public_fields(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__ if not k.startswith("_")}

    @staticmethod
    def _dataclass_field_default(f) -> object:
        if f.default_factory is not MISSING:
            return f.default_factory()
        if f.default is not MISSING:
            return f.default
        return None

    @classmethod
    def instance(cls) -> "Settings":
        return cls()

    @staticmethod
    def _quarantine_corrupt_file(path: Path, reason: str) -> Path | None:
        """Rename corrupt config to *.corrupt-<timestamp>; never delete."""
        try:
            ts = time.strftime("%Y%m%d-%H%M%S")
            dest = path.with_suffix(path.suffix + f".corrupt-{ts}")
            shutil.move(str(path), str(dest))
            _log.error("config %s (%s); moved to %s", path.name, reason, dest.name)
            return dest
        except Exception:
            _log.exception("failed to quarantine corrupt config at %s", path)
            return None

    @classmethod
    def _try_read_config(cls, path: Path) -> tuple[dict | None, str | None]:
        """Read and parse a config file. Returns (data, error). data is None on failure."""
        try:
            with path.open() as fh:
                raw = json.load(fh)
        except FileNotFoundError:
            return None, "missing"
        except json.JSONDecodeError as exc:
            return None, f"invalid JSON ({exc.msg} line {exc.lineno})"
        except OSError as exc:
            return None, f"read error ({exc})"
        if not isinstance(raw, dict):
            return None, f"top-level JSON is {type(raw).__name__}, expected object"
        return raw, None

    @classmethod
    def load(cls) -> None:
        self = cls.instance()
        with _IO_LOCK:
            # Disk before the state lock: every Settings.x read in every thread waits on that lock.
            data, source, file_was_recoverable = cls._read_config_files()
            if cls._apply_loaded(self, data, source, file_was_recoverable):
                cls.save(force=True)

    @classmethod
    def _read_config_files(cls) -> tuple[dict, str, bool]:
        """config.json, else its backup, else nothing. Returns (data, source, recovered)."""
        data: dict | None = None
        source: str = "defaults"
        file_was_recoverable = False

        if CONFIG_PATH.exists():
            data, err = cls._try_read_config(CONFIG_PATH)
            if data is not None:
                source = "config.json"
            else:
                # Primary corrupt: try the backup before quarantining.
                _log.error("config.json unreadable: %s", err)
                if BACKUP_PATH.exists():
                    backup_data, backup_err = cls._try_read_config(BACKUP_PATH)
                    if backup_data is not None:
                        data = backup_data
                        source = "config.json.bak"
                        file_was_recoverable = True
                        _log.warning("recovered settings from %s", BACKUP_PATH.name)
                    else:
                        _log.error("config.json.bak also unreadable: %s", backup_err)
                cls._quarantine_corrupt_file(CONFIG_PATH, err or "unreadable")
        elif BACKUP_PATH.exists():
            # No primary file at all: last-resort recover from backup.
            backup_data, backup_err = cls._try_read_config(BACKUP_PATH)
            if backup_data is not None:
                data = backup_data
                source = "config.json.bak (primary missing)"
                file_was_recoverable = True
                _log.warning("config.json missing; recovered from %s", BACKUP_PATH.name)
            else:
                _log.error("config.json missing and backup unreadable: %s", backup_err)

        if data is None:
            data = {}
        return data, source, file_was_recoverable

    @classmethod
    def _apply_loaded(cls, self: "Settings", data: dict, source: str, file_was_recoverable: bool) -> bool:
        """Apply parsed config under the state lock. True when the merged result must be written back."""
        with self._state_lock:
            public_keys = [k for k in self.__dataclass_fields__ if not k.startswith("_")]


            missing_from_file = any(k not in data for k in public_keys)
            remapped_legacy_rolling = False
            remapped_legacy_accel_max = False

            for k in public_keys:
                if k in data:
                    v = data[k]
                    if k in {"short_increments", "long_increments"}:
                        v = self._normalize_increment(v)
                    elif k == "update_channel":
                        v = self._normalize_channel(v)
                    elif k == "usage_minutes":
                        try:
                            v = max(0, int(float(v)))
                        except (TypeError, ValueError, OverflowError):
                            v = 0
                    elif k == "cc_accel_profile":
                        v = self._normalize_accel_profile(v)
                    elif k == "cc_corner_style":
                        v = self._normalize_corner_style(v, self.cc_accel_profile)
                    elif k == "cc_accel_max_ms2":
                        try:
                            fv = float(v)
                        except (TypeError, ValueError):
                            fv = None
                        if (
                            fv is not None
                            and (
                                abs(fv - _LEGACY_CC_ACCEL_MAX_MS2) < 1e-9
                                or abs(fv - _PREVIOUS_RAIL_CC_ACCEL_MAX_MS2) < 1e-9
                            )
                        ):
                            f = self.__dataclass_fields__[k]
                            v = cls._dataclass_field_default(f)
                            remapped_legacy_accel_max = True
                    elif k == "mapper_rolling_resistance":
                        try:
                            fv = float(v)
                        except (TypeError, ValueError):
                            fv = None
                        if (
                            fv is not None
                            and abs(fv - _COAST_FIT_MAPPER_ROLLING_RESISTANCE) < 1e-9
                        ):
                            f = self.__dataclass_fields__[k]
                            v = cls._dataclass_field_default(f)
                            remapped_legacy_rolling = True
                    setattr(self, k, v)
                elif k == "cc_corner_style":
                    from core.longitudinal.corner_style import corner_label

                    setattr(self, k, corner_label(self.cc_accel_profile) or "Normal")
                else:
                    f = self.__dataclass_fields__[k]
                    setattr(self, k, cls._dataclass_field_default(f))

            self._adopt_legacy_usage_seconds(data)

            had_complete_file = (source.startswith("config.json")) and not missing_from_file
            self._saved_state = self._public_fields() if had_complete_file else {}

            _log.info(
                "settings loaded from %s (missing_keys=%s, recovered=%s)",
                source, missing_from_file, file_was_recoverable,
            )

            if remapped_legacy_rolling:
                _log.info(
                    "remapped mapper_rolling_resistance from coast-fit %.2f to %.2f",
                    _COAST_FIT_MAPPER_ROLLING_RESISTANCE,
                    self.mapper_rolling_resistance,
                )

            if remapped_legacy_accel_max:
                _log.info(
                    "remapped cc_accel_max_ms2 from the legacy ceiling %.2f to %.2f",
                    _LEGACY_CC_ACCEL_MAX_MS2,
                    self.cc_accel_max_ms2,
                )

            # Persist merged defaults when the file was incomplete or recovered.
            return not had_complete_file or remapped_legacy_rolling or remapped_legacy_accel_max

    @classmethod
    def _atomic_write(cls, payload: dict) -> None:
        """Atomic temp write + fsync, refresh .bak if primary parses, then os.replace."""
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)

        # Step 1+2: write temp file and fsync.
        fd, tmp_name = tempfile.mkstemp(
            prefix=CONFIG_PATH.name + ".",
            suffix=".tmp",
            dir=str(CONFIG_PATH.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump(payload, fh, indent=2, sort_keys=True)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    # fsync optional; ignore if the filesystem rejects it.
                    pass

            # Step 3: snapshot the current file as backup *only if* it is itself a valid dict.
            # Never overwrite a good backup with a corrupt primary.
            if CONFIG_PATH.exists():
                snapshot, err = cls._try_read_config(CONFIG_PATH)
                if snapshot is not None and snapshot:
                    try:
                        shutil.copy2(str(CONFIG_PATH), str(BACKUP_PATH))
                    except OSError:
                        _log.exception("failed to update %s", BACKUP_PATH.name)
                elif err:
                    _log.warning("not refreshing %s: current %s is %s",
                                 BACKUP_PATH.name, CONFIG_PATH.name, err)

            # Step 4: atomic replace.
            os.replace(str(tmp_path), str(CONFIG_PATH))
        except Exception:
            # Clean up temp file if anything went wrong before replace.
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise

    @classmethod
    def _apply_values(cls, self: "Settings", values: dict | None) -> None:
        """Set public fields from *values*. Caller holds the state lock."""
        if not values:
            return
        for k, v in values.items():
            if k in self.__dataclass_fields__ and not k.startswith("_"):
                setattr(self, k, v)

            if k == "polling_rate":
                for thread in registry.all_threads():
                    if hasattr(thread, "update_polling_rate"):
                        thread.update_polling_rate()

    @classmethod
    def save(cls, values: dict | None = None, *, force: bool = False):
        """Persist public fields when dirty; optional partial values; force after load merge.

        Waits for the disk: control loops and the GUI use save_async instead (README)."""
        self = cls.instance()
        with _IO_LOCK:
            with self._state_lock:
                cls._apply_values(self, values)
                current = copy.deepcopy(self._public_fields())
                if not force and current == self._saved_state:
                    return

            # Outside the state lock: a 2.5 s fsync there held every Settings.x read (2026-11-20).
            try:
                cls._atomic_write(current)
            except Exception:
                _log.exception("failed to persist settings; on-disk config left untouched")
                return

            with self._state_lock:
                self._saved_state = current
            cls._note_written()

    @classmethod
    def save_async(cls, values: dict | None = None) -> None:
        """Apply *values* now and write config.json on the settings writer thread. Never waits for the disk."""
        self = cls.instance()
        with self._state_lock:
            cls._apply_values(self, values)
        _SETTINGS_WRITER.request()

    @classmethod
    def flush_pending(cls, timeout: float = _FLUSH_TIMEOUT_S) -> bool:
        """Wait for queued save_async writes. Tests and shutdown only. False on timeout."""
        return _SETTINGS_WRITER.flush(timeout)

    @classmethod
    def disk_write_pending(cls) -> bool:
        return _SETTINGS_WRITER.pending()

    @classmethod
    def written_mtime_ns(cls) -> int | None:
        """mtime of config.json as this process last wrote it, so a reload can skip its own writes."""
        return _written_mtime_ns[0]

    @staticmethod
    def _note_written() -> None:
        try:
            _written_mtime_ns[0] = CONFIG_PATH.stat().st_mtime_ns
        except OSError:
            _written_mtime_ns[0] = None


_written_mtime_ns: list[int | None] = [None]


class _SettingsWriter:
    """Writes config.json for Settings.save_async on a daemon thread, many requests to one write."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._requested = False
        self._busy = False
        self._thread: threading.Thread | None = None

    def request(self) -> None:
        with self._cond:
            self._requested = True
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="settings_writer", daemon=True)
                self._thread.start()
            self._cond.notify_all()

    def pending(self) -> bool:
        with self._cond:
            return self._requested or self._busy

    def flush(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._requested or self._busy:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._cond.wait(remaining)
        return True

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._requested:
                    self._cond.wait()
                self._requested = False
                self._busy = True
            try:
                Settings.save()
            except Exception:
                _log.exception("settings writer: save failed")
            finally:
                with self._cond:
                    self._busy = False
                    self._cond.notify_all()


_SETTINGS_WRITER = _SettingsWriter()
atexit.register(_SETTINGS_WRITER.flush, _FLUSH_TIMEOUT_S)
