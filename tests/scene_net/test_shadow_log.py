"""The shadow log judges both trackers on where ego drove, and writes nothing that could place or name anyone."""


import numpy as np

from core.scene_net import shadow_log as S
from core.scene_net.inputs import EgoState, SceneInputs
from core.scene_net.model import SceneOutput
from core.road_layout.scene_lookahead import D, ND
from tests.acc.harness import make_vehicle

_X0, _Z0 = 41234.5, -73456.7
_LEAD, _NEXT = 918273, 645546


class _Sink:
    def __init__(self):
        self.rows = []

    def writerows(self, rows):
        self.rows += [dict(zip(S.HEADER, r)) for r in rows]

    def close(self):
        pass


def _drive(tmp_path, seconds, jump_at=None):
    """Straight on at 20 m/s behind a lead 40 m ahead, another truck one lane (3.6 m) to the right."""
    log, inputs, sink = S.ShadowLog(tmp_path), SceneInputs(), _Sink()
    log._sink = sink
    path = np.stack([np.stack([np.array(D), np.zeros(ND)], -1)])
    for k in range(int(seconds * 20)):
        t = 100.0 + k / 20.0
        z = _Z0 - 20.0 * k / 20.0
        e = EgoState(t, _X0, z, 0.0, 20.0, 0.0, 0.0, 1.0)
        vehicles = [make_vehicle(_LEAD, _X0, z - 40.0, 20.0, yaw_rad=0.0),
                    make_vehicle(_NEXT, _X0 + 3.6, z - 30.0, 20.0, yaw_rad=0.0)]
        inputs.push(e, vehicles, None)
        log.drive(e)
        if jump_at is not None and k == jump_at:
            log.reset()
            log.drive(e)
        tok = inputs.tokens(e, vehicles, None, None, 0)
        n = len(tok.ids)
        out = SceneOutput(path, np.ones(1), np.zeros(n), np.zeros(n), np.zeros((n, 6, 2)))
        log.tick(e, tok, out, {_LEAD: 3.0, _NEXT: -2.0}, {_LEAD: (0.0, 0.0, 0.1, True), _NEXT: (2.0, 0.0, 3.5, False)}, 3.0)
    return log, sink


def test_each_vehicle_is_judged_by_how_far_off_ego_s_later_path_it_was(tmp_path):
    _, sink = _drive(tmp_path, 12.0)
    lead = [r for r in sink.rows if float(r["net_score"]) > 0]
    other = [r for r in sink.rows if float(r["acc_score"]) > 0]
    assert len(lead) > 20 and len(other) > 20
    assert all(abs(float(r["true_lat_m"])) < 0.1 and 30.0 < float(r["true_along_m"]) < 45.0 for r in lead)
    assert all(abs(float(r["true_lat_m"]) - 3.6) < 0.1 for r in other)


def test_samples_wait_for_the_drive_and_a_jump_judges_them_on_the_way_driven_so_far(tmp_path):
    _, sink = _drive(tmp_path, 1.0)
    assert not sink.rows
    log, sink = _drive(tmp_path, 1.0, jump_at=19)
    assert sink.rows and all(r["true_lat_m"] == "" for r in sink.rows)


def test_no_position_or_game_vehicle_id_reaches_the_file(tmp_path):
    _, sink = _drive(tmp_path, 12.0)
    numbers = [abs(float(v)) for r in sink.rows for k, v in r.items() if k != "utc" and v != ""]
    assert max(numbers) < 10000.0
    assert {r["track"] for r in sink.rows} == {"1", "2"}


def test_a_missing_acc_thread_reads_as_no_tracks():
    assert S.read_acc() == {}
