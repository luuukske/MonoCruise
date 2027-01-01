"""Radar thread: traffic + ego snapshot (``radar_thread``). See core/radar/README.md §12."""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field

from core.feature_needs import map_needed, pace, traffic_needed
from core.thread_management.base_thread import BaseThread, ThreadData
from core.thread_management.registry import registry

from .ego_geometry import EgoGeometry
from .ego_path import EGO_POSITION_HISTORY_LEN, ego_curvature_from_history
from .elevation import ElevationGate, EgoElevationTrack, RoadSurface, build_surface
from .reader import TrafficReader
from .scs_pose import ScsPose, ScsPoseReader
from .tmp_sdk import SdkFrame, TmpSdkReader, encode_frame, matched_only
from .tmp_state import (
    ExitGhostHold, NoCollisionZoneGate, TmpStateReader, ego_box, ncz_vehicle_ids,
)
from .traffic import Vehicle

from core.aeb.capture import get_recorder
from core.aeb.clip_schema import EgoTelemetry, RadarFrameRecord


logger = logging.getLogger(__name__)

# One retry when a game frame lands between the traffic copy and the pose read.
_PAIRED_READ_ATTEMPTS: int = 2


@dataclass
class RadarData(ThreadData):
    # Vehicles: Vehicle instances with per-id smoothing carried forward.
    vehicles: list[Vehicle] = field(default_factory=list)
    # Nested trailers as Vehicles for ACC scoring only. See core/radar/README.md §12.
    trailer_vehicles: list[Vehicle] = field(default_factory=list)
    tmp_session: bool = False

    # Ego state (copied from telemetry under telemetry's lock each frame).
    ego_x: float = 0.0
    ego_y: float = 0.0
    ego_z: float = 0.0
    ego_yaw_rad: float = 0.0       # rotationX * 2π: see aeb README.md §2
    ego_yaw_norm: float = 0.0      # raw rotationX (0..1)
    ego_speed: float = 0.0         # m/s
    ego_pitch_deg: float = 0.0
    ego_pitch_rad: float = 0.0
    ego_steer: float = 0.0
    ego_has_trailer: bool = False
    paused: bool = False
    # Body size and path origin from the SDK wheels (§17); None = calibration body.
    ego_geometry: EgoGeometry | None = None

    # Geometry-based ego curvature (1/m). None ⇒ caller falls back to yaw-rate proxy.
    ego_curvature: float | None = None

    # Ids confirmed off ego's road surface (bridge decks, crossings). Shared
    # AEB/ACC elevation gate: see core/radar/README.md §15.
    off_surface_ids: frozenset[int] = frozenset()
    road_surface: RoadSurface = field(default_factory=RoadSurface)

    # TruckersMP ids ego cannot collide with (no-collision zone). AEB only:
    # see core/radar/README.md §18.
    ncz_ids: frozenset[int] = frozenset()
    tmp_ncz_active: bool = False
    # The TruckersMP plugin reports a live server connection (map worker only).
    tmp_connected: bool = False

    # Monotonic time when snapshot was published.
    # Held (not bumped) while paused so AEB/ACC treat the frame as stale.
    t_mono: float = 0.0

    # Simulated clock of this frame (s), or wall time when it is unavailable.
    # Ego kinematics time on this, never t_mono. See core/radar/README.md §16.
    ego_t_kin: float = 0.0

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)


class RadarThread(BaseThread):
    loop_interval = 1 / 30
    max_restarts = 3

    def __init__(self) -> None:
        super().__init__(name="radar_thread")
        self.data = RadarData()
        self._traffic = TrafficReader()
        self._pose = ScsPoseReader()
        self._ego_position_history: list[tuple[float, float, float]] = []
        self._last_ego_hist_t: float = 0.0
        self._elevation_track = EgoElevationTrack()
        self._elevation_gate = ElevationGate()
        self._tmp_state = TmpStateReader()
        self._tmp_sdk = TmpSdkReader()
        self._ncz_gate = NoCollisionZoneGate()
        self._ncz_exit_hold = ExitGhostHold()
        # None until the first frame; then True when using SCS simulatedTime.
        self._kin_use_sim: bool | None = None
        self._was_paused: bool = False
        # No feature reads the traffic: nothing is decoded (README §12).
        self._resting: bool = False

    def setup(self) -> None:
        self._traffic.open()
        logger.debug("radar setup complete")

    def teardown(self) -> None:
        self._traffic.close()
        self._pose.close()
        self._tmp_state.close()
        self._tmp_sdk.close()
        self._forget_traffic()
        logger.debug("radar teardown complete")

    def _forget_traffic(self) -> None:
        """Drop every vehicle and history, so the next frame starts as after a restart."""
        self._traffic.clear_kinematics_state()
        self._ncz_gate.clear()
        self._ncz_exit_hold.clear()
        self._ego_position_history.clear()
        self._last_ego_hist_t = 0.0
        self._elevation_track.clear()
        self._elevation_gate.clear()
        self._kin_use_sim = None
        self._was_paused = False
        with self.data._lock:
            self.data.vehicles = []
            self.data.trailer_vehicles = []
            self.data.tmp_session = False
            self.data.off_surface_ids = frozenset()
            self.data.ncz_ids = frozenset()
            self.data.tmp_ncz_active = False
            self.data.tmp_connected = False

    def _reset_kinematics_clock(self) -> None:
        """Re-anchor after wall↔sim clock domain changes."""
        self._traffic.clear_kinematics_state()
        self._ego_position_history.clear()
        self._last_ego_hist_t = 0.0
        self._elevation_track.clear()
        self._elevation_gate.clear()
        logger.debug("radar kinematics clock domain reset")

    def _read_ego(self) -> tuple[
        float, float, float, float, float, float, bool, bool, float, int, float,
        int, int,
    ]:
        """Ego tuple: pose, speed, steer, pause, trailer, pitch, sim time, mass, wheels."""
        try:
            tel = registry.get_thread("telemetry_thread")
            if tel is None or not tel.is_alive():
                return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, False, 0.0, 0, 0.0, 0, 0
            with tel.data._lock:
                return (
                    float(getattr(tel.data, "coordinateX", 0.0)),
                    float(getattr(tel.data, "coordinateY", 0.0)),
                    float(getattr(tel.data, "coordinateZ", 0.0)),
                    float(getattr(tel.data, "rotationX", 0.0)),
                    float(getattr(tel.data, "speed", 0.0)),
                    float(getattr(tel.data, "userSteer", 0.0)),
                    bool(getattr(tel.data, "paused", False)),
                    bool(getattr(tel.data, "ego_has_trailer", False)),
                    float(getattr(tel.data, "rotationY", 0.0)),
                    int(getattr(tel.data, "simulated_time_us", 0) or 0),
                    float(getattr(tel.data, "estimated_total_mass_kg", 0.0)),
                    int(getattr(tel.data, "wheels_on_ground", 0) or 0),
                    int(getattr(tel.data, "trailer_count", 0) or 0),
                )
        except (KeyError, AttributeError):
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, False, 0.0, 0, 0.0, 0, 0

    @staticmethod
    def _kinematics_t(simulated_time_us: int) -> float:
        """Seconds on the SCS simulated clock, or wall time if unavailable."""
        if simulated_time_us > 0:
            return simulated_time_us / 1_000_000.0
        return time.time()

    def _read_geometry(self) -> EgoGeometry | None:
        """SDK wheel-layout geometry; None if telemetry is down or has none."""
        try:
            tel = registry.get_thread("telemetry_thread")
            if tel is None or not tel.is_alive():
                return None
            with tel.data._lock:
                geometry = getattr(tel.data, "ego_geometry", None)
            return geometry if isinstance(geometry, EgoGeometry) else None
        except (KeyError, AttributeError):
            return None

    def _read_blinkers(self) -> tuple[bool, bool]:
        """Telemetry blinkers for clip capture; False,False if telemetry is down."""
        try:
            tel = registry.get_thread("telemetry_thread")
            if tel is None or not tel.is_alive():
                return False, False
            with tel.data._lock:
                return (
                    bool(getattr(tel.data, "blinkerLeft", False)),
                    bool(getattr(tel.data, "blinkerRight", False)),
                )
        except (KeyError, AttributeError):
            return False, False

    def _capture_frame(
        self, recorder, now_mono: float, t_wall: float,
        ego_x: float, ego_y: float, ego_z: float, ego_yaw_norm: float,
        ego_speed: float, ego_steer: float, ego_pitch_raw: float,
        ego_has_trailer: bool, paused: bool, ego_mass_kg: float,
        traffic_buf: bytes | None, parked_buf: bytes | None,
        ego_wheels: int = 0, ego_trailer_count: int = 0,
        geometry: EgoGeometry | None = None, tmp_ncz: bool = False,
        tmp_ncz_exit: bool = False, tmp_sdk: SdkFrame | None = None,
    ) -> None:
        """Debug clip capture; never raises into the radar loop."""
        try:
            bl_left, bl_right = self._read_blinkers()
            ego = EgoTelemetry(
                coordinateX=ego_x, coordinateY=ego_y, coordinateZ=ego_z,
                rotationX=ego_yaw_norm, rotationY=ego_pitch_raw, speed=ego_speed,
                userSteer=ego_steer, paused=paused, ego_has_trailer=ego_has_trailer,
                estimated_total_mass_kg=ego_mass_kg,
                wheels_on_ground=ego_wheels, trailer_count=ego_trailer_count,
                blinkerLeft=bl_left, blinkerRight=bl_right,
            )
            ego.set_geometry(geometry)
            recorder.push_radar_frame(RadarFrameRecord(
                t_wall=t_wall, t_mono=now_mono, ego=ego,
                traffic_buf=traffic_buf, parked_buf=parked_buf, tmp_ncz=tmp_ncz,
                tmp_ncz_exit=tmp_ncz_exit,
                tmp_sdk_buf=encode_frame(tmp_sdk) if tmp_sdk is not None else None,
            ))
        except Exception:
            logger.debug("radar clip capture failed", exc_info=True)

    def _publish_ego_fields(
        self,
        ego_x: float,
        ego_y: float,
        ego_z: float,
        ego_yaw_norm: float,
        ego_speed: float,
        ego_steer: float,
        ego_has_trailer: bool,
        ego_pitch_deg: float,
        paused: bool,
        *,
        vehicles: list[Vehicle] | None = None,
        trailer_vehicles: list[Vehicle] | None = None,
        tmp_session: bool | None = None,
        ego_curvature: float | None = None,
        off_surface_ids: frozenset[int] | None = None,
        road_surface: RoadSurface | None = None,
        ncz_ids: frozenset[int] | None = None,
        tmp_ncz_active: bool | None = None,
        tmp_connected: bool | None = None,
        t_kin: float | None = None,
        bump_t_mono: bool = False,
        geometry: EgoGeometry | None = None,
    ) -> None:
        ego_yaw_rad = ego_yaw_norm * 2.0 * math.pi
        _pv = (ego_pitch_deg + 0.5) % 1.0 - 0.5
        ego_pitch_rad = -_pv * 2.0 * math.pi
        with self.data._lock:
            if vehicles is not None:
                self.data.vehicles = vehicles
            if trailer_vehicles is not None:
                self.data.trailer_vehicles = trailer_vehicles
            if tmp_session is not None:
                self.data.tmp_session = tmp_session
            if off_surface_ids is not None:
                self.data.off_surface_ids = off_surface_ids
            if road_surface is not None:
                self.data.road_surface = road_surface
            if ncz_ids is not None:
                self.data.ncz_ids = ncz_ids
            if tmp_ncz_active is not None:
                self.data.tmp_ncz_active = tmp_ncz_active
            if tmp_connected is not None:
                self.data.tmp_connected = tmp_connected
            self.data.ego_x = ego_x
            self.data.ego_y = ego_y
            self.data.ego_z = ego_z
            self.data.ego_yaw_rad = ego_yaw_rad
            self.data.ego_yaw_norm = ego_yaw_norm
            self.data.ego_speed = ego_speed
            self.data.ego_steer = ego_steer
            self.data.ego_pitch_deg = math.degrees(ego_pitch_rad)
            self.data.ego_pitch_rad = ego_pitch_rad
            self.data.ego_has_trailer = ego_has_trailer
            self.data.ego_geometry = geometry
            # Only overwrite curvature on a published (unpaused) frame.
            if bump_t_mono:
                self.data.ego_curvature = ego_curvature
            if t_kin is not None:
                self.data.ego_t_kin = t_kin
            self.data.paused = paused
            if bump_t_mono:
                self.data.t_mono = time.monotonic()

    def _sample_traffic_and_pose(
        self,
    ) -> tuple[tuple[bytes, bytes | None] | None, ScsPose | None]:
        """Traffic bytes plus the ego pose of the same game frame. See core/radar/README.md section 16."""
        raw, pose = None, None
        for _ in range(_PAIRED_READ_ATTEMPTS):
            sim_before = self._pose.simulated_time_us()
            raw = self._traffic.copy_raw()
            pose = self._pose.read()
            if pose is None or sim_before is None or pose.simulated_time_us == sim_before:
                break
        return raw, pose

    def _read_traffic(
        self,
        raw: tuple[bytes, bytes | None] | None,
        ego_x: float,
        ego_y: float,
        ego_z: float,
        ego_speed: float,
        t_kin: float,
        sdk: SdkFrame | None = None,
    ) -> tuple[list[Vehicle], list[Vehicle]] | None:
        capture = get_recorder()
        self._traffic.capture_raw = capture is not None
        if raw is None:
            return None
        return self._traffic.read_raw(
            raw, ego_x, ego_y, ego_z, ego_speed, t_now=t_kin, sdk=sdk,
        )

    def _rest(self) -> None:
        """Nothing reads the traffic. The map still follows ego's pose while the panel shows traffic lights."""
        if not self._resting:
            self._resting = True
            self._forget_traffic()
            logger.debug("radar resting: no feature reads the traffic")
        ego_only = map_needed()
        pace(self, resting=not ego_only)
        if not ego_only:
            return
        ego_x, ego_y, ego_z, yaw_norm, speed, steer, paused, has_trailer, pitch, *_ = self._read_ego()
        pose = self._pose.read()
        if pose is not None:
            ego_x, ego_y, ego_z, yaw_norm = pose.x, pose.y, pose.z, pose.yaw_norm
            pitch, speed, paused, steer = pose.pitch_raw, pose.speed, pose.paused, pose.steer
        state = self._tmp_state.read(time.monotonic())
        self._publish_ego_fields(
            ego_x, ego_y, ego_z, yaw_norm, speed, steer, has_trailer, pitch, paused,
            tmp_connected=state.fresh and state.connected, bump_t_mono=not paused, geometry=self._read_geometry(),
        )

    def loop(self) -> None:
        if not self.running:
            return
        if not traffic_needed():
            self._rest()
            return
        if self._resting:
            self._resting = False
            pace(self, resting=False)
            logger.debug("radar awake")

        (ego_x, ego_y, ego_z, ego_yaw_norm, ego_speed, ego_steer,
         paused, ego_has_trailer, ego_pitch_deg, simulated_time_us,
         ego_mass_kg, ego_wheels, ego_trailer_count) = self._read_ego()
        geometry = self._read_geometry()
        raw, pose = self._sample_traffic_and_pose()
        if pose is not None:
            # The telemetry thread's copy is up to 3 physics steps older than the traffic.
            ego_x, ego_y, ego_z = pose.x, pose.y, pose.z
            ego_yaw_norm, ego_pitch_deg, ego_speed = pose.yaw_norm, pose.pitch_raw, pose.speed
            paused, simulated_time_us = pose.paused, pose.simulated_time_us
            ego_steer = pose.steer
        t_kin = self._kinematics_t(simulated_time_us)
        use_sim = simulated_time_us > 0
        # Wall↔sim switch without a reset leaves Vehicle.time in the old domain
        # and produces huge/negative dt (stuck sub-frame path).
        if self._kin_use_sim is not None and self._kin_use_sim != use_sim:
            self._reset_kinematics_clock()
        self._kin_use_sim = use_sim

        # Pause / wall vs sim clock handling. See core/radar/README.md §7.
        if paused:
            self._was_paused = True
            self._publish_ego_fields(
                ego_x, ego_y, ego_z, ego_yaw_norm, ego_speed, ego_steer,
                ego_has_trailer, ego_pitch_deg, True,
                bump_t_mono=False,
                geometry=geometry,
            )
            capture = get_recorder()
            if capture is not None:
                self._capture_frame(
                    capture, time.monotonic(), time.time(),
                    ego_x, ego_y, ego_z, ego_yaw_norm, ego_speed, ego_steer,
                    ego_pitch_deg, ego_has_trailer, True, ego_mass_kg, None, None,
                    ego_wheels, ego_trailer_count, geometry,
                )
            return

        if self._was_paused:
            self._was_paused = False
            self._traffic.request_reanchor()
            self._elevation_track.clear()
            self._elevation_gate.clear()

        # Ego path history: advance only when the kinematics clock moves so a
        # hitch (frozen simulatedTime) does not stretch curvature samples.
        if t_kin > self._last_ego_hist_t:
            self._ego_position_history.append((t_kin, ego_x, ego_z))
            self._last_ego_hist_t = t_kin
            if len(self._ego_position_history) > EGO_POSITION_HISTORY_LEN:
                self._ego_position_history = self._ego_position_history[-EGO_POSITION_HISTORY_LEN:]

        ego_curvature = ego_curvature_from_history(self._ego_position_history)
        self._elevation_track.push(ego_x, ego_z, ego_y)

        # Read beside the traffic copy so packet ages describe the same frame (README §19).
        sdk_frame = self._tmp_sdk.read()
        traffic = self._read_traffic(raw, ego_x, ego_y, ego_z, ego_speed, t_kin, sdk_frame)
        if traffic is None:
            vehicles, trailer_vehicles = [], []
        else:
            vehicles, trailer_vehicles = traffic
        tmp_session = any(v.is_tmp for v in vehicles)

        ego_yaw_rad = ego_yaw_norm * 2.0 * math.pi
        _pv = (ego_pitch_deg + 0.5) % 1.0 - 0.5
        road_surface = build_surface(ego_y, -_pv * 2.0 * math.pi, self._elevation_track)
        off_surface_ids = self._elevation_gate.step(
            vehicles + trailer_vehicles, road_surface, ego_x, ego_z, ego_yaw_rad,
        )
        t_gate = time.monotonic()
        ego_xz = (ego_x, ego_z) if (ego_x or ego_z) else None
        tmp_state = self._tmp_state.read(t_gate)
        tmp_ncz = self._ncz_gate.step(tmp_state, t_gate, ego_xz)
        tmp_ncz_exit = self._ncz_gate.exited_zone
        exit_ghosts = self._ncz_exit_hold.step(
            tmp_ncz, tmp_ncz_exit,
            ego_box(ego_x, ego_z, ego_yaw_rad, geometry) if ego_xz is not None else None,
            vehicles, trailer_vehicles,
        )
        ncz_ids = ncz_vehicle_ids(tmp_ncz, vehicles, trailer_vehicles) | exit_ghosts

        self._publish_ego_fields(
            ego_x, ego_y, ego_z, ego_yaw_norm, ego_speed, ego_steer,
            ego_has_trailer, ego_pitch_deg, False,
            vehicles=vehicles,
            trailer_vehicles=trailer_vehicles,
            tmp_session=tmp_session,
            ego_curvature=ego_curvature,
            off_surface_ids=off_surface_ids,
            road_surface=road_surface,
            ncz_ids=ncz_ids,
            tmp_ncz_active=tmp_ncz,
            tmp_connected=tmp_state.fresh and tmp_state.connected,
            t_kin=t_kin,
            bump_t_mono=True,
            geometry=geometry,
        )

        capture = get_recorder()
        if capture is not None:
            with self.data._lock:
                now_mono = self.data.t_mono
            self._capture_frame(
                capture, now_mono, self._traffic.last_t_wall,
                ego_x, ego_y, ego_z, ego_yaw_norm, ego_speed, ego_steer,
                ego_pitch_deg, ego_has_trailer, False, ego_mass_kg,
                self._traffic.last_traffic_bytes, self._traffic.last_parked_bytes,
                ego_wheels, ego_trailer_count, geometry, tmp_ncz, tmp_ncz_exit,
                matched_only(sdk_frame, vehicles),
            )

