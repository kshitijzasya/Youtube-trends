"""Video and topic scoring. Pure functions, no I/O."""
from __future__ import annotations

import math
import re
from datetime import datetime, timedelta
from statistics import median
from typing import Iterable, Mapping

from .config import Weights
from .models import ScoredVideo, Snapshot, Topic, Video

MIN_BASELINE_VIEWS = 100       # floor so tiny channels don't produce absurd ratios
MIN_SNAPSHOT_GAP_HOURS = 1.0   # ignore snapshots too close together to measure growth
NEW_TOPIC_SIMILARITY = 0.5     # below this overlap with past topics => "new"

STOPWORDS = frozenset((
    "a an the and or of to in on for with is are was were how why what when who i you my your "
    "this that it its vs from at by be we our us new best top ever just get got will can do does "
    "did not no yes all any more most very so than then into about over after before up down out "
    "video videos youtube watch full part episode ep official live defense defence military "
    "geopolitics war news update system systems technology army navy airforce forces explained"
).split())


def words(text: str) -> list[str]:
    """Lowercase content tokens, preserving common hyphenated platform designations."""
    return [w for w in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
            if len(w) > 2 and w not in STOPWORDS]


def tokens(text: str) -> set[str]:
    """Distinct content words."""
    return set(words(text))


def channel_baselines(uploads_by_channel: Mapping[str, Iterable[Video]], now: datetime) -> dict[str, float]:
    """Typical total views per channel: median of uploads aged 7-90 days.

    Falls back to the median of all fetched uploads when too few are in that window.
    """
    baselines = {}
    for channel_id, uploads in uploads_by_channel.items():
        uploads = list(uploads)
        settled = [v.views for v in uploads if timedelta(days=7) <= now - v.published_at <= timedelta(days=90)]
        pool = settled if len(settled) >= 3 else [v.views for v in uploads]
        if pool:
            baselines[channel_id] = float(median(pool))
    return baselines


def format_baseline_key(channel_id: str, media_format: str) -> str:
    """Stable storage key for a channel's format-specific view baseline."""
    return f"{channel_id}::{media_format}"


def channel_format_baselines(uploads_by_channel: Mapping[str, Iterable[Video]], now: datetime,
                             shorts_max_duration_sec: int = 180) -> dict[str, float]:
    """Compute independent channel medians for Shorts and long-form uploads."""
    baselines: dict[str, float] = {}
    for channel_id, channel_uploads in uploads_by_channel.items():
        uploads = list(channel_uploads)
        for media_format, matches in (
            ("short", [v for v in uploads if 0 < v.duration_sec <= shorts_max_duration_sec]),
            ("long", [v for v in uploads if v.duration_sec > shorts_max_duration_sec]),
        ):
            settled = [
                v.views for v in matches
                if timedelta(days=7) <= now - v.published_at <= timedelta(days=90)
            ]
            values = settled if len(settled) >= 3 else [v.views for v in matches]
            if values:
                baselines[format_baseline_key(channel_id, media_format)] = float(median(values))
    return baselines


def score_video(video: Video, baseline: float, previous: Snapshot | None, now: datetime,
                velocity_weight: float = 0.55, age_decay_days: float = 7.0,
                shorts_max_duration_sec: int = 180, shorts_weight: float = 1.0) -> ScoredVideo:
    """Score one video against its channel's normal.

    - outlier: total views / typical video views ("3x their usual").
    - views_24h: real growth since the last snapshot (scaled to 24h) when history exists,
      otherwise the lifetime daily average (age clamped to >= 24h so new uploads aren't extrapolated).
    - pace: views_24h / (typical views / 7), i.e. today's gain vs a typical video's first-week daily rate.
    - velocity: pace reduced smoothly with age, so fresh breakouts can outrank slow-aging videos.
    """
    baseline = max(baseline, MIN_BASELINE_VIEWS)
    age_hours = max((now - video.published_at).total_seconds() / 3600, 0.0)

    gap_hours = (now - previous.captured_at).total_seconds() / 3600 if previous else 0.0
    if previous and gap_hours >= MIN_SNAPSHOT_GAP_HOURS and video.views >= previous.views:
        views_24h = (video.views - previous.views) / gap_hours * 24
        has_history = True
    else:
        views_24h = video.views / max(age_hours, 24.0) * 24
        has_history = False

    outlier = video.views / baseline
    pace = views_24h / (baseline / 7)
    age_decay = math.exp(-age_hours / (age_decay_days * 24))
    velocity = pace * age_decay
    relative_signal = math.log1p(outlier)
    velocity_signal = math.log1p(velocity)
    is_short = 0 < video.duration_sec <= shorts_max_duration_sec
    media_format = "short" if is_short else "long" if video.duration_sec > shorts_max_duration_sec else "unknown"
    score = (1 - velocity_weight) * relative_signal + velocity_weight * velocity_signal
    if is_short:
        score *= shorts_weight
    return ScoredVideo(video=video, outlier=outlier, views_24h=views_24h,
                       has_history=has_history, pace=pace, score=score,
                       views_per_day=views_24h, age_decay=age_decay, velocity=velocity,
                       content_type=("shorts" if is_short else
                                     "long_form" if media_format == "long" else "unknown"),
                       is_short=is_short, media_format=media_format)


def score_videos(candidates: Iterable[Video], baselines: Mapping[str, float],
                 previous: Mapping[str, Snapshot], now: datetime, min_duration_sec: int,
                 video_format: str = "all", shorts_max_duration_sec: int = 180,
                 velocity_weight: float = 0.55, age_decay_days: float = 7.0,
                 include_shorts: bool = True, include_long: bool = True,
                 shorts_weight: float = 1.0) -> list[ScoredVideo]:
    """Score videos after applying the duration and optional Shorts/long-form filters."""
    def format_allowed(video: Video) -> bool:
        is_short = 0 < video.duration_sec <= shorts_max_duration_sec
        is_long = video.duration_sec > shorts_max_duration_sec
        if video_format == "shorts":
            return include_shorts and is_short
        if video_format == "long_form":
            return include_long and is_long
        return (include_shorts and is_short) or (include_long and is_long)

    scored = [
        score_video(
            v,
            baselines.get(
                format_baseline_key(
                    v.channel_id,
                    "short" if 0 < v.duration_sec <= shorts_max_duration_sec else "long",
                ),
                baselines.get(v.channel_id, 0.0),
            ),
            previous.get(v.id), now, velocity_weight, age_decay_days,
            shorts_max_duration_sec, shorts_weight,
        )
        for v in candidates
        if v.duration_sec >= min_duration_sec
        and format_allowed(v)
    ]
    return sorted(scored, key=lambda s: s.score, reverse=True)


def _jaccard(a: set[str], b: set[str]) -> float:
    """Set overlap in [0, 1]."""
    return len(a & b) / len(a | b) if a and b else 0.0


def _normalize(values: list[float]) -> list[float]:
    """Scale to [0, 1] by the max (all zeros stay zeros)."""
    top = max(values, default=0.0)
    return [v / top if top > 0 else 0.0 for v in values]


def rank_topics(topics: list[Topic], weights: Weights, recent_topics: Iterable[Iterable[str]],
                suggestions: Iterable[str]) -> list[Topic]:
    """Compute ranking signals for each topic and return them best first.

    - performance: mean score of the topic's best 3 videos
    - coverage: distinct channels
    - novelty: 1 - max token overlap with topics reported in the novelty window
    - search_demand: share of autocomplete suggestions that mention the topic
    """
    history = [tokens(" ".join(t)) for t in recent_topics]
    suggestion_tokens = [tokens(s) for s in suggestions]

    for topic in topics:
        best = sorted((sv.score for sv in topic.videos), reverse=True)[:3]
        topic.performance = sum(best) / len(best) if best else 0.0
        best_velocity = sorted((sv.velocity for sv in topic.videos), reverse=True)[:3]
        topic.velocity = sum(best_velocity) / len(best_velocity) if best_velocity else 0.0
        topic.coverage = len({sv.video.channel_id for sv in topic.videos})

        topic_tokens = tokens(" ".join([topic.title, *topic.keywords]))
        # Containment catches the same named platform/event even when this run has
        # different supporting keywords; Jaccard still distinguishes broad overlap.
        similarity = max(
            (max(_jaccard(topic_tokens, past),
                 len(topic_tokens & past) / min(len(topic_tokens), len(past))
                 if topic_tokens and past else 0.0)
             for past in history),
            default=0.0,
        )
        topic.repeat_similarity = similarity
        topic.novelty = 1.0 - similarity
        topic.is_new = similarity < NEW_TOPIC_SIMILARITY

        hits = sum(1 for st in suggestion_tokens if st & topic_tokens)
        topic.search_demand = hits / len(suggestion_tokens) if suggestion_tokens else 0.0

    perf = _normalize([t.performance for t in topics])
    cov = _normalize([float(t.coverage) for t in topics])
    demand = _normalize([t.search_demand for t in topics])
    for i, topic in enumerate(topics):
        topic.score = (weights.performance * perf[i] + weights.coverage * cov[i]
                       + weights.novelty * topic.novelty + weights.search_demand * demand[i])
    return sorted(topics, key=lambda t: t.score, reverse=True)
