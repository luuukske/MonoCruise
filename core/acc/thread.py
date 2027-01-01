"""ACC thread: scores traffic and publishes in-lane leads on ``ACCData``.

Tracker only (no control law). Integration and ``LeadInfo``: ``core/acc/README.md`` §6–7."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field

from core.radar.ego_geometry import EgoGeometry
from core.feature_needs import acc_on, pace
from core.settings import Settings
from core.thread_management.base_thread import BaseThread, ThreadData
from core.thread_management.registry import registry

from .close_follow import CloseFollow
from .road_model import RoadModel
from .tracker import ACCTracker, LeadInfo, effective_score


logger = logging.getLogger(__name__)

# A network answer older than this no longer picks the lead (README §12).
_SCENE_MAX_AGE_S = 0.5


@dataclass
class ACCData(ThreadData):
    """Published in-lane lead snapshot."""
    enabled: bool = False

    # Primary lead (== leads[0]) broken out for cheap reads.
    has_lead: bool = False
    lead_id: int = -1
    lead_dist_m: float = 0.0
    lead_rel_speed_ms: float = 0.0
    lead_score: float = 0.0

    # Up to tracker.PUBLISHED_LEADS, closest first (post trailer→tractor swap). Empty when
    # no vehicle has score > 0. In-lane only; never indicated-lane candidates.
    leads: list[LeadInfo] = field(default_factory=list)
    # Best indicated-lane candidate (blinker bias); separate from leads[] (R15).
    indicated_lead: LeadInfo | None = None
    blinker_b_eff: float = 0.0
    ego_lat_vel_ms: float = 0.0
    # Signed metres ego has moved toward the indicated lane, and the latch
    # the controller arbitrates stage 2 on (README §5).
    blinker_lane_offset_m: float = 0.0
    blinker_committed: bool = False

    # Driver has followed closer than 0.7 s for a while (README §11). Display only.
    close_follow_warn: bool = False

    # Monotonic time this snapshot corresponds to (= radar t_mono).
    t_mono: float = 0.0

    # Debug-window scoring breakdown keyed by vehicle id (see README §6).
    debug_components: dict[int, dict] = field(default_factory=dict)
    debug_blinker: float = 0.0
    debug_ego_kappa: float = 0.0
    debug_corridor_half: float = 0.0
    debug_road_model: RoadModel = field(default_factory=RoadModel)
    # (world points, trust) of the fused map path, or None without a map (debug window).
    debug_map_path: tuple | None = None
    # True while the scene network picks the leads, False while the tracker does (README §12).
    scene_leads: bool = False

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)


class ACCThread(BaseThread):
    loop_interval = 1.0 / 30.0
    max_restarts = 3

    def __init__(self) -> None:
        super().__init__(name="acc_thread")
        self.data = ACCData()
        self._tracker = ACCTracker()
        self._close_follow = CloseFollow()
        self._last_snapshot_t: float = 0.0
        self._scene_leads = False
        # ACC is switched off: no lead is tracked (README, With ACC off).
        self._resting = False

    def setup(self) -> None:
        logger.debug("acc setup complete")

    def _read_ego_prediction(self):
        """AEB's predicted ego path while the lookahead switch is on (README §9); None otherwise. Never raises."""
        self._tracker.use_learned_path = bool(getattr(Settings, "acc_scene_lookahead", False))
        if not self._tracker.use_learned_path:
            return None
        try:
            aeb = registry.get_thread("aeb_thread")
            if not aeb.is_alive():
                return None
            return aeb.ego_prediction
        except (KeyError, AttributeError):
            logger.debug("aeb thread unavailable; ACC keeps the map path")
            return None

    def _read_scene_scores(self, t_kin: float) -> dict[int, float] | None:
        """The scene network's lock scores, or None to let the tracker pick the leads (README §12). Never raises."""
        scores = None
        try:
            scene = registry.get_thread("scene_thread")
            if scene.is_alive():
                with scene.data._lock:
                    snap = scene.data.snapshot
                if snap is not None and snap.settled and abs(t_kin - snap.t) <= _SCENE_MAX_AGE_S:
                    scores = snap.scores
        except (KeyError, AttributeError, TypeError):
            scores = None
        if (scores is not None) != self._scene_leads:
            self._scene_leads = scores is not None
            logger.debug("acc leads now from the %s", "scene network" if self._scene_leads else "tracker")
        return scores

    def teardown(self) -> None:
        self._close_follow.reset()
        with self.data._lock:
            self.data.enabled = False
            self.data.close_follow_warn = False
            self.data.has_lead = False
            self.data.leads = []
            self.data.indicated_lead = None
            self.data.blinker_b_eff = 0.0
            self.data.ego_lat_vel_ms = 0.0
            self.data.blinker_lane_offset_m = 0.0
            self.data.blinker_committed = False
        logger.debug("acc teardown complete")

    def _read_radar(self) -> tuple | None:
        try:
            rt = registry.get_thread("radar_thread")
        except KeyError:
            return None
        if not rt.is_alive():
            return None
        try:
            with rt.data._lock:
                return (
                    list(rt.data.vehicles),
                    list(rt.data.trailer_vehicles),
                    rt.data.ego_x,
                    rt.data.ego_y,
                    rt.data.ego_z,
                    rt.data.ego_yaw_rad,
                    rt.data.ego_speed,
                    rt.data.ego_steer,
                    rt.data.ego_curvature,
                    rt.data.paused,
                    rt.data.t_mono,
                    frozenset(getattr(rt.data, "off_surface_ids", frozenset())),
                    getattr(rt.data, "ego_geometry", None),
                    getattr(rt.data, "ego_t_kin", 0.0),
                )
        except AttributeError:
            return None

    @staticmethod
    def _read_map():
        """Fresh map worker snapshot, or None; a missing worker reads as no map."""
        from core.map_thread.thread import map_snapshot
        try:
            return map_snapshot()
        except Exception:
            logger.debug("map snapshot unreadable", exc_info=True)
            return None

    def _read_blinkers(self) -> tuple[bool, bool]:
        try:
            tel = registry.get_thread("telemetry_thread")
        except KeyError:
            return False, False
        if not tel.is_alive():
            return False, False
        try:
            with tel.data._lock:
                return (
                    bool(getattr(tel.data, "blinkerLeft", False)),
                    bool(getattr(tel.data, "blinkerRight", False)),
                )
        except AttributeError:
            return False, False

    def loop(self) -> None:
        if not self.running:
            return

        enabled = acc_on()
        resting = not enabled and not Settings.debug
        pace(self, resting=resting)
        if resting:
            if not self._resting:
                self._rest()
            return
        self._resting = False

        snap = self._read_radar()
        if snap is None:
            self._close_follow.reset()
            self._publish(enabled, [], None, self._last_snapshot_t)
            return

        (vehicles, trailer_vehicles, ex, ey, ez, eyaw, espeed, esteer,
         ekappa, paused, t_radar, off_ids, geometry, t_kin) = snap

        # Nested trailers (road-train trailers behind the first) ride in a
        # separate radar list; score them alongside top-level vehicles.
        targets = vehicles + trailer_vehicles

        # Paused / stale frame: hold the previous lead list.  Don't advance
        # the tracker so scores don't decay against a frozen frame.
        if paused or t_radar <= self._last_snapshot_t:
            self._publish(
                enabled, self.data.leads, self.data.indicated_lead,
                self._last_snapshot_t,
            )
            return

        dt = t_radar - self._last_snapshot_t if self._last_snapshot_t > 0 else self.loop_interval
        dt = max(1e-3, min(dt, 0.2))   # safety clamp.
        self._last_snapshot_t = t_radar

        bl_left, bl_right = self._read_blinkers()
        ego_prediction = self._read_ego_prediction()
        # The scene thread stamps its answers with the same clock.
        scene_scores = self._read_scene_scores(t_kin if t_kin > 0.0 else t_radar)

        try:
            leads = self._tracker.update(
                now_mono=t_radar,
                dt=dt,
                vehicles=targets,
                ego_x=ex, ego_z=ez,
                ego_yaw_rad=eyaw,
                ego_speed_ms=espeed, ego_steer=esteer,
                ego_history_kappa=ekappa,
                blinker_left=bl_left, blinker_right=bl_right,
                off_surface_ids=off_ids,
                ego_geometry=geometry if isinstance(geometry, EgoGeometry) else None,
                map_snapshot=self._read_map(),
                ego_prediction=ego_prediction,
                scene_scores=scene_scores,
            )
        except Exception:
            logger.exception("acc tracker update failed; holding previous leads")
            self._close_follow.reset()
            self._publish(enabled, [], None, t_radar)
            return

        if not enabled:
            self._close_follow.reset()
        elif leads:
            self._close_follow.step(t_radar, leads[0].dist_m, espeed, leads[0].rel_speed_ms)
        else:
            self._close_follow.step(t_radar, None, espeed)

        self._publish(
            enabled, leads, self._tracker.last_indicated_lead, t_radar,
        )

    def _rest(self) -> None:
        """Drop every track and lead; switching ACC on starts the tracker as after a restart."""
        self._resting = True
        self._tracker = ACCTracker()
        self._close_follow.reset()
        self._last_snapshot_t = 0.0
        self._scene_leads = False
        self._publish(False, [], None, 0.0)
        logger.debug("acc tracker at rest")

    def _publish(
        self,
        enabled: bool,
        leads: list[LeadInfo],
        indicated_lead: LeadInfo | None,
        t_mono: float,
    ) -> None:
        primary = leads[0] if leads else None
        debug = bool(Settings.debug)
        debug_components = self._debug_components(leads) if debug else {}
        with self.data._lock:
            self.data.enabled = enabled
            self.data.leads = leads
            self.data.indicated_lead = indicated_lead
            self.data.blinker_b_eff = self._tracker.last_b_eff
            self.data.ego_lat_vel_ms = self._tracker.last_ego_lat_vel_ms
            self.data.blinker_lane_offset_m = self._tracker.last_lane_offset_m
            self.data.blinker_committed = self._tracker.last_blinker_committed
            self.data.close_follow_warn = self._close_follow.warn and primary is not None
            self.data.has_lead = primary is not None
            self.data.lead_id = primary.vehicle.id if primary is not None else -1
            self.data.lead_dist_m = primary.dist_m if primary is not None else 0.0
            self.data.lead_rel_speed_ms = primary.rel_speed_ms if primary is not None else 0.0
            self.data.lead_score = primary.score if primary is not None else 0.0
            self.data.t_mono = t_mono
            self.data.debug_components = debug_components
            self.data.scene_leads = self._scene_leads
            self.data.debug_blinker = self._tracker.last_b_eff
            self.data.debug_ego_kappa = self._tracker.last_ego_kappa_used
            self.data.debug_corridor_half = self._tracker.last_corridor_half
            self.data.debug_road_model = self._tracker.last_road_model
            map_ctx = self._tracker.last_map_ctx if debug else None
            self.data.debug_map_path = (
                (map_ctx.world_path(), map_ctx.path.trust) if map_ctx is not None else None
            )

    def _debug_components(self, leads: list[LeadInfo]) -> dict[int, dict]:
        """Every track's inner state for the debug window and the shadow log."""
        lead_ids = {lead.vehicle.id for lead in leads}
        return {
            vid: {
                "score": st.score,
                "effective_score": effective_score(st),
                "scene_score": st.scene_score,
                "lead": vid in lead_ids,
                "failsafe": st.failsafe.authority,
                "failsafe_reason": st.failsafe.reason,
                "failsafe_score": st.failsafe_score,
                "in_path": st.in_path,
                "lat": st.last_lat,
                "dist_m": st.dist_m,
                "offset": st.last_offset,
                "yaw": st.last_yaw,
                "path": st.last_path,
                "baseline": st.last_baseline,
                "offset_for_score": st.last_offset_for_score,
                "yaw_diff_deg": st.last_yaw_diff_deg,
                "arc_angle_amp": st.last_arc_angle_amp,
                "evidence": st.last_evidence,
                "moving_validated": st.moving_validated,
                "road_weight": st.last_road_weight,
                "lat_uncertainty": st.last_lat_uncertainty,
                "offset_delta": st.last_offset_delta,
                "score_delta": st.last_score_delta,
                "trail_valid": st.last_trail_valid,
                "trail_is_straight": st.last_trail_is_straight,
                "trail_cx": st.last_trail_cx,
                "trail_cz": st.last_trail_cz,
                "trail_R": st.last_trail_R,
                "trail_sign": st.last_trail_sign,
                "trail_dir_x": st.last_trail_dir_x,
                "trail_dir_z": st.last_trail_dir_z,
                "trail_point_x": st.last_trail_point_x,
                "trail_point_z": st.last_trail_point_z,
                "trail_crossing_valid": st.last_trail_crossing_valid,
                "trail_crossing_x": st.last_trail_crossing_x,
                "trail_crossing_z": st.last_trail_crossing_z,
                "lat_margin": st.last_lat_margin,
                "corridor_half": st.last_corridor_half,
                "seen": st.last_seen_this_frame,
                "indicated_candidate": st.indicated_candidate,
            }
            for vid, st in self._tracker.tracks.items()
        }
