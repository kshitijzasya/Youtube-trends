"""Atomic JSON state for the daily trend pipeline."""
from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from typing import Iterable, Mapping, Protocol

from .models import Snapshot, Topic, Video

STATE_VERSION = 1
EVIDENCE_VIDEOS = 5


class StateFileError(RuntimeError):
    """Raised when the trend state cannot be read or written safely."""


class TrendState(Protocol):
    """Persistence operations needed by the trend pipeline."""

    def channel_id_for_handle(self, handle: str) -> str | None: ...
    def save_handle(self, handle: str, channel_id: str) -> None: ...
    def previous_snapshots(self, video_ids: Iterable[str], before: datetime) -> dict[str, Snapshot]: ...
    def save_snapshots(self, videos: Iterable[Video], captured_at: datetime) -> None: ...
    def recent_channel_baselines(self, channel_ids: Iterable[str], since: datetime,
                                 before: datetime) -> dict[str, float]: ...
    def save_channel_baselines(self, baselines: Mapping[str, float], captured_at: datetime) -> None: ...
    def recent_topics(self, niche: str, since: datetime, before_date: str) -> list[list[str]]: ...
    def save_report(self, run_date: str, niche: str, topics: list[Topic]) -> None: ...
    def prune(self, retention_days: int, now: datetime) -> None: ...
    def commit(self) -> None: ...
    def rollback(self) -> None: ...
    def close(self) -> None: ...
    def describe(self) -> str: ...


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _timestamp(value: datetime) -> str:
    return _utc(value).isoformat(timespec="seconds").replace("+00:00", "Z")


def _parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def _empty_state() -> dict:
    return {
        "version": STATE_VERSION,
        "handles": {},
        "snapshots": {},
        "channel_baselines": {},
        "reports": [],
    }


class JsonStateStore:
    """JSON-backed state. Writes replace the file atomically; call close() after a run."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._state = self._read()

    def _read(self) -> dict:
        if not self.path.exists():
            return _empty_state()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise StateFileError(f"cannot read trend state {self.path}: {exc}") from exc
        if (not isinstance(data, dict) or data.get("version") != STATE_VERSION
                or not isinstance(data.get("handles"), dict)
                or not isinstance(data.get("snapshots"), dict)
                or not isinstance(data.get("channel_baselines"), dict)
                or not isinstance(data.get("reports"), list)):
            raise StateFileError(f"invalid or unsupported trend state format in {self.path}")
        return data

    def describe(self) -> str:
        return f"json:{self.path}"

    def channel_id_for_handle(self, handle: str) -> str | None:
        return self._state["handles"].get(handle.lower())

    def save_handle(self, handle: str, channel_id: str) -> None:
        self._state["handles"][handle.lower()] = channel_id

    def previous_snapshots(self, video_ids: Iterable[str], before: datetime) -> dict[str, Snapshot]:
        cutoff = _utc(before)
        result: dict[str, Snapshot] = {}
        for video_id in set(video_ids):
            entries = self._state["snapshots"].get(video_id, [])
            eligible = [entry for entry in entries if _parse_timestamp(entry["captured_at"]) <= cutoff]
            if eligible:
                latest = max(eligible, key=lambda entry: entry["captured_at"])
                result[video_id] = Snapshot(
                    views=int(latest["views"]),
                    captured_at=_parse_timestamp(latest["captured_at"]),
                )
        return result

    def save_snapshots(self, videos: Iterable[Video], captured_at: datetime) -> None:
        stamp = _timestamp(captured_at)
        for video in videos:
            entries = self._state["snapshots"].setdefault(video.id, [])
            record = {"captured_at": stamp, "views": int(video.views)}
            for index, old in enumerate(entries):
                if old["captured_at"] == stamp:
                    entries[index] = record
                    break
            else:
                entries.append(record)

    def recent_channel_baselines(self, channel_ids: Iterable[str], since: datetime,
                                 before: datetime) -> dict[str, float]:
        lower_bound = _utc(since)
        cutoff = _utc(before)
        result = {}
        for channel_id in set(channel_ids):
            entries = self._state["channel_baselines"].get(channel_id, [])
            values = [float(entry["views"]) for entry in entries
                      if lower_bound <= _parse_timestamp(entry["captured_at"]) <= cutoff]
            if values:
                result[channel_id] = float(median(values))
        return result

    def save_channel_baselines(self, baselines: Mapping[str, float], captured_at: datetime) -> None:
        stamp = _timestamp(captured_at)
        for channel_id, views in baselines.items():
            entries = self._state["channel_baselines"].setdefault(channel_id, [])
            record = {"captured_at": stamp, "views": float(views)}
            for index, old in enumerate(entries):
                if old["captured_at"] == stamp:
                    entries[index] = record
                    break
            else:
                entries.append(record)

    def recent_topics(self, niche: str, since: datetime, before_date: str) -> list[list[str]]:
        first_day = _utc(since).date()
        return [
            list(topic["keywords"])
            for report in self._state["reports"]
            if report["niche"] == niche
            and first_day <= date.fromisoformat(report["run_date"]) < date.fromisoformat(before_date)
            for topic in report["topics"]
        ]

    def save_report(self, run_date: str, niche: str, topics: list[Topic]) -> None:
        records = []
        for rank, topic in enumerate(topics, start=1):
            evidence = [{
                "title": sv.video.title,
                "url": sv.video.url,
                "channel": sv.video.channel_title,
                "views": sv.video.views,
                "views_per_day": round(sv.views_per_day),
                "views_24h": int(sv.views_24h),
                "outlier": round(sv.outlier, 2),
                "velocity": round(sv.velocity, 3),
                "age_decay": round(sv.age_decay, 3),
                "content_type": sv.content_type,
                "is_short": sv.is_short,
                "media_format": sv.media_format,
            } for sv in topic.videos[:EVIDENCE_VIDEOS]]
            records.append({
                "rank": rank,
                "topic": topic.title,
                "keywords": [topic.title, *topic.keywords],
                "score": round(topic.score, 4),
                "is_new": topic.is_new,
                "repeat_similarity": round(topic.repeat_similarity, 4),
                "details": topic.details,
                "evidence": evidence,
            })

        self._state["reports"] = [
            report for report in self._state["reports"]
            if report["run_date"] != run_date or report["niche"] != niche
        ]
        self._state["reports"].append({"run_date": run_date, "niche": niche, "topics": records})

    def prune(self, retention_days: int, now: datetime) -> None:
        cutoff = _utc(now) - timedelta(days=retention_days)
        for video_id, entries in list(self._state["snapshots"].items()):
            kept = [entry for entry in entries if _parse_timestamp(entry["captured_at"]) >= cutoff]
            if kept:
                self._state["snapshots"][video_id] = kept
            else:
                del self._state["snapshots"][video_id]
        for channel_id, entries in list(self._state["channel_baselines"].items()):
            kept = [entry for entry in entries if _parse_timestamp(entry["captured_at"]) >= cutoff]
            if kept:
                self._state["channel_baselines"][channel_id] = kept
            else:
                del self._state["channel_baselines"][channel_id]
        first_day = cutoff.date()
        self._state["reports"] = [
            report for report in self._state["reports"]
            if date.fromisoformat(report["run_date"]) >= first_day
        ]

    def commit(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        try:
            with temporary.open("w", encoding="utf-8") as stream:
                json.dump(self._state, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(self.path)
        except OSError as exc:
            raise StateFileError(f"cannot write trend state {self.path}: {exc}") from exc

    def rollback(self) -> None:
        self._state = self._read()

    def close(self) -> None:
        self.commit()
