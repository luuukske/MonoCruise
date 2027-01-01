"""Scene network worker: one prediction per scene for ACC and AEB to share (README).

ACC picks its leads from it (core/acc/README.md §12). AEB does not read it yet.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from core.aeb.calibration import DEFAULT as CAL
from core.feature_needs import acc_on, pace
from core.map_thread.thread import map_snapshot
from core.radar.ego_geometry import EgoGeometry, calibration_geometry
from core.road_layout.scene_lookahead import drive_side
from core.scene_net.inputs import EgoState, SceneInputs
from core.scene_net.locks import SceneLocks
from core.scene_net.shadow_log import ShadowLog, read_acc
from core.scene_net.worker import SceneNetWorker
from core.settings import Settings
from core.thread_management.base_thread import BaseThread, ThreadData
from core.thread_management.registry import registry

logger = logging.getLogger(__name__)

_RUN_EVERY_S = 0.045
_WAIT_S = 0.014
_DRIVE_EVERY_S = 5.0
# A pause, reload or teleport: every history before it belongs to another drive.
_GAP_S = 1.0
_JUMP_M = 60.0
# After a start or a jump every score begins at 0: this long until they say who is in the lane.
_SETTLE_S = 1.0
# The other vehicles' own paths cost 70 % of the inputs and nothing reads them yet (README, In the app).
_OTHERS = False
_FALLBACK_GEOMETRY = calibration_geometry(CAL.ego_half_length, CAL.ego_half_width, CAL.arc_start_pctg)


@dataclass(frozen=True)
class SceneSnapshot:
    """What the network said about one frame; replaced whole, never changed in place."""

    t: float
    ids: tuple[int, ...]
    lateral: np.ndarray
    scores: dict[int, float]
    # Most likely ego path, (ND, 2) in the ego frame (origin x, z, forward x, z) it was predicted in.
    path: np.ndarray
    prob: float
    frame: tuple[float, float, float, float]
    # Other vehicles' paths in their own frames, None while they are not computed.
    veh_paths: np.ndarray | None
    has_map: bool
    # False for the first second after a start, a reload or a jump.
    settled: bool


@dataclass
class SceneData(ThreadData):
    snapshot: SceneSnapshot | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)


class SceneThread(BaseThread):
    loop_interval = 1.0 / 30.0
    max_restarts = 3

    def __init__(self) -> None:
        super().__init__(name="scene_thread")
        self.data = SceneData()
        self._worker = SceneNetWorker()
        # Both trackers' locks for a debug session; without it the network only runs while ACC is on.
        self._log = ShadowLog(Path(__file__).resolve().parents[2]) if Settings.debug else None
        self._last_t_mono = 0.0
        self._asked: EgoState | None = None
        self._asked_at = 0.0
        self._reset()

    def _reset(self) -> None:
        self._inputs = SceneInputs()
        self._locks = SceneLocks()
        self._first_t: float | None = None
        with self.data._lock:
            self.data.snapshot = None
        if self._log is not None:
            self._log.reset()
        self._ego: EgoState | None = None
        self._stale_answer = self._worker.busy
        self._last_run = -math.inf
        self._drive = 0
        self._drive_t = -math.inf

    def setup(self) -> None:
        if self._needed():
            self._worker.start()
        logger.debug("scene thread setup")

    def teardown(self) -> None:
        self._worker.close()
        if self._log is not None:
            self._log.close()
        with self.data._lock:
            self.data.snapshot = None
        logger.debug("scene thread teardown")

    def _needed(self) -> bool:
        return self._log is not None or acc_on()

    def loop(self) -> None:
        if not self.running:
            return
        self._collect(0.0)
        needed = self._needed()
        pace(self, resting=not needed)
        if not needed:
            return
        self._worker.start()
        frame = self._read_radar()
        if frame is None:
            return
        ego, vehicles = frame
        if self._ego is not None and not (
            0.0 < ego.t - self._ego.t <= _GAP_S
            and math.hypot(ego.x - self._ego.x, ego.z - self._ego.z) <= _JUMP_M
        ):
            if ego.t == self._ego.t:
                return
            self._reset()
        self._ego = ego
        if self._log is not None:
            self._log.drive(ego)
            self._log.note_trailers(frozenset(v.id for v in vehicles if v.is_trailer))
        snap = map_snapshot()
        route = snap.route if snap is not None else None
        self._inputs.push(ego, vehicles, route)
        if snap is not None and (self._drive == 0 or ego.t - self._drive_t >= _DRIVE_EVERY_S):
            self._drive = drive_side(snap.window, ego.x, ego.z, ego.yaw) or self._drive
            self._drive_t = ego.t
        if self._worker.busy or not self._worker.alive or ego.t - self._last_run < _RUN_EVERY_S:
            return
        routes = snap.target_routes if snap is not None else None
        tokens = self._inputs.tokens(ego, vehicles, route, routes, self._drive, _OTHERS)
        if self._worker.ask(tokens):
            self._last_run = ego.t
            self._asked, self._asked_at = ego, time.perf_counter()
            self._stale_answer = False
            self._collect(_WAIT_S)

    def _collect(self, wait_s: float) -> None:
        """Fold an answer that has arrived into the locks and publish it."""
        got = self._worker.take(wait_s)
        ego = self._asked
        if got is None or ego is None:
            return
        if self._stale_answer:
            self._stale_answer = False
            return
        tokens, out = got
        self._locks.step(ego.t, tokens, out)
        self._first_t = ego.t if self._first_t is None else self._first_t
        top = int(out.prob.argmax())
        snapshot = SceneSnapshot(ego.t, tuple(tokens.ids), out.lateral, dict(self._locks.scores), out.paths[top],
                                 float(out.prob[top]), tokens.frame,
                                 out.veh_paths if _OTHERS else None, tokens.has_map,
                                 ego.t - self._first_t >= _SETTLE_S)
        with self.data._lock:
            self.data.snapshot = snapshot
        if self._log is not None:
            answer_ms = (time.perf_counter() - self._asked_at) * 1e3
            self._log.tick(ego, tokens, out, snapshot.scores, read_acc(), answer_ms)

    def _read_radar(self) -> tuple[EgoState, list] | None:
        """Ego and traffic of a new, unpaused radar frame, or None. Never raises."""
        try:
            radar = registry.get_thread("radar_thread")
            if not radar.is_alive():
                return None
            d = radar.data
            with d._lock:
                if d.paused or d.t_mono <= self._last_t_mono:
                    return None
                self._last_t_mono = d.t_mono
                off = d.off_surface_ids
                vehicles = [v for v in (*d.vehicles, *d.trailer_vehicles) if v.id not in off]
                t = d.ego_t_kin if d.ego_t_kin > 0.0 else d.t_mono
                pose = (t, d.ego_x, d.ego_z, d.ego_yaw_rad, d.ego_speed, d.ego_steer)
                geometry, tmp = d.ego_geometry, bool(d.tmp_session)
        except (KeyError, AttributeError):
            logger.debug("radar unavailable for the scene network")
            return None
        if not isinstance(geometry, EgoGeometry):
            geometry = _FALLBACK_GEOMETRY
        bl, br, trailers, mass = _read_telemetry()
        gas, brake = _read_pedals()
        return EgoState(*pose, _aeb_curvature(), geometry.path_origin_m, bl, br, gas, brake, trailers, mass, tmp), vehicles


def _read_telemetry() -> tuple[bool, bool, int, float]:
    """(blinker left, blinker right, trailers, mass in kg); safe defaults while telemetry is down."""
    try:
        thread = registry.get_thread("telemetry_thread")
        if not thread.is_alive():
            return False, False, 0, 0.0
        d = thread.data
        with d._lock:
            return (bool(getattr(d, "blinkerLeft", False)), bool(getattr(d, "blinkerRight", False)),
                    int(getattr(d, "trailer_count", 0) or 0), float(getattr(d, "estimated_total_mass_kg", 0.0) or 0.0))
    except (KeyError, AttributeError):
        return False, False, 0, 0.0


def _read_pedals() -> tuple[float, float]:
    try:
        thread = registry.get_thread("main_pedal_thread")
        if not thread.is_alive():
            return 0.0, 0.0
        with thread.data._lock:
            return float(getattr(thread.data, "gasval", 0.0)), float(getattr(thread.data, "brakeval", 0.0))
    except (KeyError, AttributeError):
        return 0.0, 0.0


def _aeb_curvature() -> float:
    """AEB's steer-led ego curvature of its last frame, 0 while AEB is down."""
    try:
        thread = registry.get_thread("aeb_thread")
        if not thread.is_alive():
            return 0.0
        with thread.data._lock:
            arc = thread.data.snapshot.ego_arc
        return float(arc.curvature) if arc is not None else 0.0
    except (KeyError, AttributeError):
        return 0.0
