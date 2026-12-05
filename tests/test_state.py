"""JSON trend-state persistence."""
import json
from datetime import timedelta

import pytest

from yt_trends.models import ScoredVideo, Topic
from yt_trends.state import JsonStateStore, StateFileError

from conftest import make_video


def test_state_persists_handles_snapshots_and_channel_baselines(tmp_path, now):
    path = tmp_path / "nested" / "trend_state.json"
    state = JsonStateStore(path)
    state.save_handle("@Example", "UCx")
    state.save_snapshots([make_video("v1", views=100)], now - timedelta(hours=24))
    state.save_channel_baselines({"UCx": 2500}, now - timedelta(hours=1))
    state.commit()

    reopened = JsonStateStore(path)

    assert reopened.channel_id_for_handle("@EXAMPLE") == "UCx"
    assert reopened.previous_snapshots(["v1"], now)["v1"].views == 100
    assert reopened.recent_channel_baselines(
        ["UCx"], since=now - timedelta(days=14), before=now
    ) == {"UCx": 2500}


def test_previous_snapshot_chooses_latest_entry_before_cutoff_and_updates_same_time(tmp_path, now):
    state = JsonStateStore(tmp_path / "state.json")
    state.save_snapshots([make_video("v1", views=100)], now - timedelta(hours=48))
    state.save_snapshots([make_video("v1", views=500)], now - timedelta(hours=24))
    state.save_snapshots([make_video("v1", views=800)], now - timedelta(hours=24))
    state.save_snapshots([make_video("v1", views=900)], now - timedelta(hours=2))

    snapshot = state.previous_snapshots(["v1"], before=now - timedelta(hours=12))["v1"]

    assert snapshot.views == 800
    assert snapshot.captured_at == now - timedelta(hours=24)


def test_channel_baseline_history_returns_recent_median(tmp_path, now):
    state = JsonStateStore(tmp_path / "state.json")
    state.save_channel_baselines({"UCx": 1000}, now - timedelta(days=5))
    state.save_channel_baselines({"UCx": 5000}, now - timedelta(days=2))

    assert state.recent_channel_baselines(
        ["UCx"], since=now - timedelta(days=3), before=now
    ) == {"UCx": 5000}
    assert state.recent_channel_baselines(
        ["UCx"], since=now - timedelta(days=10), before=now
    ) == {"UCx": 3000}


def test_reports_are_replaceable_and_queryable_for_dedup(tmp_path, now):
    state = JsonStateStore(tmp_path / "state.json")
    video = ScoredVideo(
        make_video("v1", title="F-35 production", duration=45), 2, 100, True, 1, 1,
        content_type="shorts", is_short=True, media_format="short",
    )
    topic = Topic("F-35 production", ["fighter"], [video], details={"short_hook": "Hook"})
    yesterday = (now - timedelta(days=1)).strftime("%Y-%m-%d")
    today = now.strftime("%Y-%m-%d")
    state.save_report(yesterday, "2BitDefence", [topic])
    state.save_report(today, "2BitDefence", [topic])
    state.save_report(today, "2BitDefence", [topic])
    state.commit()

    assert state.recent_topics(
        "2BitDefence", now - timedelta(days=7), before_date=today
    ) == [["F-35 production", "fighter"]]
    saved = json.loads((tmp_path / "state.json").read_text())
    assert len(saved["reports"]) == 2
    assert saved["reports"][-1]["topics"][0]["details"]["short_hook"] == "Hook"
    evidence = saved["reports"][-1]["topics"][0]["evidence"][0]
    assert evidence["content_type"] == "shorts"
    assert evidence["is_short"] is True
    assert evidence["media_format"] == "short"


def test_prune_removes_expired_snapshots_baselines_and_reports(tmp_path, now):
    state = JsonStateStore(tmp_path / "state.json")
    state.save_handle("@keep", "UCx")
    state.save_snapshots([make_video("old")], now - timedelta(days=20))
    state.save_snapshots([make_video("new")], now)
    state.save_channel_baselines({"UCx": 100}, now - timedelta(days=20))
    state.save_channel_baselines({"UCx": 200}, now)
    old_date = (now - timedelta(days=20)).strftime("%Y-%m-%d")
    today = now.strftime("%Y-%m-%d")
    state.save_report(old_date, "n", [Topic("Old", [], [])])
    state.save_report(today, "n", [Topic("New", [], [])])

    state.prune(14, now)

    assert set(state.previous_snapshots(["old", "new"], now)) == {"new"}
    assert state.recent_channel_baselines(
        ["UCx"], since=now - timedelta(days=14), before=now
    ) == {"UCx": 200}
    assert state.recent_topics("n", now - timedelta(days=30), today) == []
    assert state.channel_id_for_handle("@keep") == "UCx"


def test_rollback_discards_uncommitted_state(tmp_path):
    path = tmp_path / "state.json"
    state = JsonStateStore(path)
    state.save_handle("@saved", "UCx")
    state.commit()
    state.save_handle("@unsaved", "UCy")
    state.rollback()

    assert state.channel_id_for_handle("@saved") == "UCx"
    assert state.channel_id_for_handle("@unsaved") is None


def test_invalid_json_state_fails_clearly(tmp_path):
    path = tmp_path / "state.json"
    path.write_text("{bad json", encoding="utf-8")

    with pytest.raises(StateFileError, match="cannot read trend state"):
        JsonStateStore(path)
