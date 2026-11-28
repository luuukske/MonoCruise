"""Replay regression for stationary vehicles on a right bend."""
import pytest

from core.aeb.clip_eval import run_headless
from core.aeb.clip_store import ClipStore, contributed_clip_root
from tools.map_replay import ClipMap


@pytest.mark.needs_clips
def test_mapped_replay_warns_without_braking_at_the_roadside_vehicles():
    path = contributed_clip_root() / "20261126T213603Z_auto_engagement_805e5a14.json.gz"
    if not path.is_file():
        pytest.skip("clip 805e5a14 unavailable")
    clip = ClipStore().load(path)
    assert clip is not None
    clip_map = ClipMap(clip)
    if clip_map.window is None:
        pytest.skip("matching ETS2 map unavailable")

    replay = run_headless(clip, map_provider=clip_map)
    first_live_hit = next(tick.t_mono for tick in clip.aeb_ticks if tick.live_aeb.colliding_ids)
    first_live_warn = next(tick.t_mono for tick in clip.aeb_ticks if tick.live_aeb.aeb_warn)
    first_replay_hit = next(tick for tick in replay if tick.colliding_ids)
    first_replay_warn = next(tick for tick in replay if tick.aeb_warn)

    assert first_replay_hit.colliding_ids == {21}
    assert abs(first_live_hit - first_replay_hit.t_mono) <= 0.1
    assert abs(first_live_warn - first_replay_warn.t_mono) <= 0.1
    assert first_replay_warn.colliding_ids == {21}
    assert not any(tick.aeb_brake or tick.engaged for tick in replay)
