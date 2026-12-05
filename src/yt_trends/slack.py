"""Slack output: Block Kit message, plain-text rendering for dry runs, webhook sender."""
from __future__ import annotations

import requests

from .models import ScoredVideo, Topic

SECTION_LIMIT = 2900  # Slack hard limit is 3000 chars per text field
BLOCK_LIMIT = 50      # Slack hard limit on blocks per message


class SlackError(RuntimeError):
    """Raised when the webhook rejects a message."""


def esc(text: object) -> str:
    """Escape Slack mrkdwn control characters."""
    return str(text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _bullets(label: str, items: list[str]) -> list[str]:
    """Bold label + bullet lines, or nothing for an empty list."""
    return [f"*{label}:*", *(f"• {esc(x)}" for x in items)] if items else []


def _badge(topic: Topic) -> str:
    """NEW / ONGOING marker."""
    return "🆕 NEW" if topic.is_new else "🔁 ONGOING"


def _format_label(video: ScoredVideo) -> str:
    if video.is_short or video.media_format == "short" or video.content_type == "shorts":
        return "YouTube Short"
    if video.media_format == "long" or video.content_type == "long_form":
        return "Long-form"
    return "Format unknown"


def _tag_list(tags: list[dict]) -> str:
    """Comma-separated tags; search-backed ones are marked with a magnifier."""
    return ", ".join(f"🔎 {t['tag']}" if t.get("in_search") else t["tag"] for t in tags)


def _metadata_lines(meta: dict) -> list[str]:
    """Slack lines for a topic's metadata package, or nothing when there is none."""
    if not meta:
        return []
    lines = ["*📦 Metadata package*"]
    if meta.get("description"):
        lines.append(f"*Description:* {esc(meta['description'])}")
    if meta.get("tags"):
        lines.append(f"*Tags* (🔎 = people search this): {esc(_tag_list(meta['tags']))}")
    if meta.get("hashtags"):
        lines.append(f"*Hashtags:* {esc(' '.join(meta['hashtags']))}")
    lines += _bullets("Thumbnail text", meta.get("thumbnail_text", []))
    return lines if len(lines) > 1 else []


def build_message(niche: str, run_date: str, topics: list[Topic], stats: dict) -> dict:
    """Webhook payload with one section per topic."""
    blocks: list[dict] = [{
        "type": "header",
        "text": {"type": "plain_text", "text": f"🔥 {niche}: top {len(topics)} topics ({run_date})"[:150]},
    }]
    # header + footer + (details, context, divider) per topic + one block per metadata package;
    # dividers are the first thing dropped when that would exceed Slack's block limit.
    packages = sum(1 for t in topics if _metadata_lines(t.details.get("metadata", {})))
    dividers = 2 + 3 * len(topics) + packages <= BLOCK_LIMIT
    for rank, topic in enumerate(topics, start=1):
        d = topic.details
        lines = [f"*{rank}. {esc(topic.title)}*  `{_badge(topic)}`  score {topic.score:.2f}"]
        if d.get("why_trending"):
            lines.append(f"_{esc(d['why_trending'])}_")
        lines += _bullets("Video angles", d.get("video_angles", []))
        lines += _bullets("Title ideas", d.get("title_ideas", []))
        lines += _bullets("Viewers are asking", d.get("audience_questions", []))
        if niche.casefold() == "2bitdefence":
            short_pick = next((sv for sv in topic.videos if _format_label(sv) == "YouTube Short"), None)
            if short_pick:
                lines.append(
                    f"*Shorts inspiration:* <{short_pick.video.url}|{esc(short_pick.video.title[:100])}>"
                )
        if d.get("short_hook"):
            lines.append(f"*Short hook / angle:* _{esc(d['short_hook'])}_")
        lines.append(
            f"*Signals:* video performance {topic.performance:.2f} · "
            f"velocity {topic.velocity:.2f}× channel pace · coverage {topic.coverage} channels · "
            f"novelty {topic.novelty:.0%} · autocomplete {topic.search_demand:.0%}"
        )
        if topic.repeat_similarity:
            lines.append(f"*Repeat match:* {topic.repeat_similarity:.0%} similarity in recent reports")
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": "\n".join(lines)[:SECTION_LIMIT]}})
        meta_lines = _metadata_lines(d.get("metadata", {}))
        if meta_lines:  # own block, so a long package can't push the details past Slack's 3000-char limit
            blocks.append({"type": "section",
                           "text": {"type": "mrkdwn", "text": "\n".join(meta_lines)[:SECTION_LIMIT]}})

        evidence = "\n".join(
            f"• <{sv.video.url}|{esc(sv.video.title[:55])}> ({_format_label(sv)}) — "
            f"{esc(sv.video.channel_title)} · "
            f"{sv.video.views:,} views · {sv.views_per_day:,.0f}/day · {sv.outlier:.1f}× channel baseline"
            f" · decay {sv.age_decay:.2f}"
            for sv in topic.videos[:3]
        )
        meta = (f"Channels ({topic.coverage}): {esc(', '.join(topic.channels))}\n"
                f"Keywords: {esc(', '.join(topic.keywords))}\nEvidence:\n{evidence}")
        blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text": meta[:SECTION_LIMIT]}]})
        if dividers:
            blocks.append({"type": "divider"})

    footer = (f"{stats.get('candidates', 0)} candidate videos from {stats.get('channels', 0)} channels · "
              f"YouTube quota {stats.get('quota_used', 0)} units · topics by {stats.get('clustered_by', '?')}")
    if not stats.get("history"):
        footer += " · first run: growth uses lifetime averages until tomorrow's snapshot"
    blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text": esc(footer)}]})
    return {"text": f"{niche}: top {len(topics)} YouTube topics for {run_date}", "blocks": blocks}


def render_text(niche: str, run_date: str, topics: list[Topic], stats: dict) -> str:
    """Human-readable version of the message (used by --dry-run)."""
    out = [f"== {niche}: top {len(topics)} topics ({run_date}) =="]
    for rank, topic in enumerate(topics, start=1):
        d = topic.details
        out.append(f"\n{rank}. {topic.title}  [{_badge(topic)}]  score={topic.score:.2f} "
                   f"(perf={topic.performance:.2f} velocity={topic.velocity:.2f}x "
                   f"channels={topic.coverage} novelty={topic.novelty:.2f} "
                   f"demand={topic.search_demand:.2f} repeat={topic.repeat_similarity:.2f})")
        if d.get("why_trending"):
            out.append(f"   why: {d['why_trending']}")
        if d.get("short_hook"):
            out.append(f"   short_hook: {d['short_hook']}")
        for key in ("video_angles", "title_ideas", "audience_questions"):
            for item in d.get(key, []):
                out.append(f"   {key}: {item}")
        meta = d.get("metadata", {})
        if meta.get("description"):
            out.append(f"   description: {meta['description']}")
        if meta.get("tags"):
            out.append(f"   tags: {_tag_list(meta['tags'])}")
        if meta.get("hashtags"):
            out.append(f"   hashtags: {' '.join(meta['hashtags'])}")
        for item in meta.get("thumbnail_text", []):
            out.append(f"   thumbnail_text: {item}")
        for sv in topic.videos[:3]:
            out.append(f"   - {sv.video.title} | {_format_label(sv)} | {sv.video.channel_title} | "
                       f"{sv.video.views:,} views | {sv.views_per_day:,.0f}/day | "
                       f"{sv.outlier:.1f}x | decay={sv.age_decay:.2f} | {sv.video.url}")
    out.append(f"\nstats: {stats}")
    return "\n".join(out)


def post(webhook_url: str, payload: dict, session: requests.Session) -> None:
    """Send a payload to an incoming webhook."""
    try:
        resp = session.post(webhook_url, json=payload, timeout=30)
    except requests.RequestException as exc:
        raise SlackError(f"network error ({type(exc).__name__})") from None
    if resp.status_code != 200:
        raise SlackError(f"HTTP {resp.status_code}: {resp.text[:200]}")
