"""Video and topic scoring."""
from datetime import timedelta

import pytest

from yt_trends.config import Weights
from yt_trends.models import Snapshot, Topic
from yt_trends.scoring import (channel_baselines, channel_format_baselines, format_baseline_key,
                               rank_topics, score_video, score_videos, tokens)

from conftest import make_video


def test_baseline_uses_settled_uploads(now):
    uploads = {"UCa": [
        make_video("new", views=99999, age_hours=24),        # too new, excluded
        make_video("a", views=1000, age_hours=24 * 10),
        make_video("b", views=2000, age_hours=24 * 20),
        make_video("c", views=3000, age_hours=24 * 30),
        make_video("old", views=99999, age_hours=24 * 200),  # too old, excluded
    ]}
    assert channel_baselines(uploads, now) == {"UCa": 2000.0}


def test_baseline_falls_back_to_all_uploads(now):
    uploads = {"UCa": [make_video("a", views=100, age_hours=5), make_video("b", views=300, age_hours=5)]}
    assert channel_baselines(uploads, now) == {"UCa": 200.0}


def test_short_and_long_uploads_use_independent_baselines(now):
    uploads = {"UCa": [
        make_video("s1", views=100, age_hours=24 * 10, duration=30),
        make_video("s2", views=200, age_hours=24 * 20, duration=45),
        make_video("s3", views=300, age_hours=24 * 30, duration=60),
        make_video("l1", views=10000, age_hours=24 * 10, duration=300),
        make_video("l2", views=20000, age_hours=24 * 20, duration=600),
        make_video("l3", views=30000, age_hours=24 * 30, duration=1200),
    ]}

    baselines = channel_format_baselines(uploads, now, shorts_max_duration_sec=180)

    assert baselines[format_baseline_key("UCa", "short")] == 200
    assert baselines[format_baseline_key("UCa", "long")] == 20000


def test_growth_uses_snapshot_delta_when_available(now):
    video = make_video("v", views=3000, age_hours=72)
    prev = Snapshot(views=1000, captured_at=now - timedelta(hours=12))

    scored = score_video(video, baseline=7000, previous=prev, now=now)

    assert scored.has_history
    assert scored.views_24h == pytest.approx(4000)       # 2000 in 12h -> 4000/24h
    assert scored.outlier == pytest.approx(3000 / 7000)
    assert scored.pace == pytest.approx(4000 / 1000)


def test_first_sighting_uses_lifetime_average_without_extrapolating_new_uploads(now):
    fresh = score_video(make_video("v", views=500, age_hours=2), 1000, None, now)
    older = score_video(make_video("w", views=900, age_hours=72), 1000, None, now)

    assert not fresh.has_history
    assert fresh.views_24h == pytest.approx(500)   # age clamped to 24h
    assert older.views_24h == pytest.approx(300)


def test_score_videos_skips_shorts_and_sorts(now):
    videos = [make_video("short", views=10**6, duration=30), make_video("ok", views=500),
              make_video("best", views=5000)]
    result = score_videos(videos, {"UCa": 1000}, {}, now, min_duration_sec=61)
    assert [s.video.id for s in result] == ["best", "ok"]


def test_fresh_video_with_same_recent_growth_gets_higher_velocity_score(now):
    from yt_trends.models import Snapshot

    fresh = make_video("fresh", views=10000, age_hours=24)
    older = make_video("older", views=10000, age_hours=24 * 5)
    previous = {
        "fresh": Snapshot(views=8000, captured_at=now - timedelta(hours=24)),
        "older": Snapshot(views=8000, captured_at=now - timedelta(hours=24)),
    }

    fresh_score = score_video(fresh, 10000, previous["fresh"], now)
    older_score = score_video(older, 10000, previous["older"], now)

    assert fresh_score.outlier == older_score.outlier
    assert fresh_score.views_per_day == older_score.views_per_day == 2000
    assert fresh_score.age_decay > older_score.age_decay
    assert fresh_score.velocity > older_score.velocity
    assert fresh_score.score > older_score.score


def test_video_format_filter_uses_configured_duration_boundary(now):
    videos = [make_video("short", duration=90), make_video("long", duration=240)]

    shorts = score_videos(videos, {}, {}, now, min_duration_sec=0, video_format="shorts")
    long_form = score_videos(videos, {}, {}, now, min_duration_sec=0, video_format="long_form")

    assert [sv.video.id for sv in shorts] == ["short"]
    assert shorts[0].content_type == "shorts"
    assert shorts[0].is_short and shorts[0].media_format == "short"
    assert [sv.video.id for sv in long_form] == ["long"]
    assert long_form[0].content_type == "long_form"
    assert not long_form[0].is_short and long_form[0].media_format == "long"


def test_format_inclusion_flags_and_shorts_weight(now):
    videos = [make_video("short", views=1000, duration=90), make_video("long", views=1000, duration=240)]
    shorts_only = score_videos(
        videos, {}, {}, now, min_duration_sec=1, include_shorts=True, include_long=False
    )
    long_only = score_videos(
        videos, {}, {}, now, min_duration_sec=1, include_shorts=False, include_long=True
    )
    boosted = score_videos(
        videos[:1], {}, {}, now, min_duration_sec=1, shorts_weight=1.2
    )
    normal = score_videos(videos[:1], {}, {}, now, min_duration_sec=1)

    assert [sv.media_format for sv in shorts_only] == ["short"]
    assert [sv.media_format for sv in long_only] == ["long"]
    assert boosted[0].score == pytest.approx(normal[0].score * 1.2)


def _topic(title, channel_ids, score):
    from yt_trends.models import ScoredVideo
    videos = [ScoredVideo(make_video(f"{title}{i}", channel=c), 1, 1, False, 1, score)
              for i, c in enumerate(channel_ids)]
    return Topic(title=title, keywords=[], videos=videos)


def test_rank_topics_rewards_coverage_novelty_and_demand():
    covered = _topic("budget apps", ["UCa", "UCb", "UCc"], 1.0)
    stale = _topic("side hustle ideas", ["UCa"], 1.0)
    weights = Weights(performance=0, coverage=0.5, novelty=0.5, search_demand=0)

    ranked = rank_topics([stale, covered], weights, recent_topics=[["side hustle ideas"]], suggestions=[])

    assert [t.title for t in ranked] == ["budget apps", "side hustle ideas"]
    assert covered.is_new and not stale.is_new
    assert stale.novelty == pytest.approx(0.0)


def test_rank_topics_detects_repeat_entity_and_downranks_it():
    repeated = _topic("F-35 production deal", ["UCa"], 1.0)
    fresh = _topic("Naval radar export agreement", ["UCb"], 1.0)

    ranked = rank_topics(
        [repeated, fresh],
        Weights(performance=0, coverage=0, novelty=1, search_demand=0),
        recent_topics=[["F-35", "production program"]],
        suggestions=[],
    )

    assert ranked[0] is fresh
    assert not repeated.is_new
    assert repeated.repeat_similarity >= 0.5


def test_search_demand_counts_matching_suggestions():
    topic = _topic("credit score hacks", ["UCa"], 1.0)
    rank_topics([topic], Weights(), [], ["credit score 800", "best budget app", "how to fix credit"])
    assert topic.search_demand == pytest.approx(2 / 3)


def test_tokens_drop_stopwords():
    assert tokens("How to BUILD the best Budget in 2026!") == {"build", "budget", "2026"}
