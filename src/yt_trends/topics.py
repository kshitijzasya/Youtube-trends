"""Turning scored videos into topics: LLM clustering, keyword fallback, LLM enrichment."""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from string import Template

from .llm import JsonLlm, LlmError
from .models import ScoredVideo, Topic
from .scoring import tokens, words

log = logging.getLogger(__name__)

MAX_TAGS = 15
TAGS_CHAR_LIMIT = 500       # YouTube's limit for all tags together
MAX_HASHTAGS = 5
MAX_THUMBNAIL_TEXTS = 3
DESCRIPTION_LIMIT = 5000    # YouTube's description limit
DEFENSE_MARKERS = ("defense", "defence", "military", "geopolitic", "2bitdefence")
DEFENSE_GENERIC_TERMS = frozenset((
    "defense", "defence", "military", "geopolitics", "war", "news", "update",
    "weapon", "weapons", "system", "systems", "technology", "army", "navy",
    "airforce", "forces", "explained", "missile", "fighter", "aircraft", "tank",
    "drone", "ship", "submarine", "radar", "test", "deal", "contract", "program",
    "deployment", "launch",
))


def load_prompt(prompts_dir: Path, name: str) -> Template:
    """Read a $placeholder prompt template from the prompts directory."""
    return Template((prompts_dir / f"{name}.md").read_text(encoding="utf-8"))


def cluster_with_llm(llm: JsonLlm, videos: list[ScoredVideo], niche: str, max_topics: int,
                     template: Template) -> list[Topic]:
    """Ask the LLM to group videos into topics; unknown or duplicate video ids are dropped."""
    by_id = {sv.video.id: sv for sv in videos}
    payload = [{
        "id": sv.video.id,
        "title": sv.video.title,
        "channel": sv.video.channel_title,
        "score": round(sv.score, 2),
        "views": sv.video.views,
        "tags": list(sv.video.tags[:8]),
        "description": sv.video.description[:200],
    } for sv in videos]
    prompt = template.substitute(niche=niche, max_topics=max_topics,
                                 videos=json.dumps(payload, ensure_ascii=False))
    data = llm.complete_json(prompt)

    used: set[str] = set()
    topics = []
    for raw in data.get("topics") or []:
        if not isinstance(raw, dict) or not str(raw.get("topic", "")).strip():
            continue
        members = []
        for vid in raw.get("video_ids") or []:
            if vid in by_id and vid not in used:
                used.add(vid)
                members.append(by_id[vid])
        if members:
            keywords = [str(k) for k in raw.get("keywords") or [] if str(k).strip()][:6]
            topics.append(Topic(title=str(raw["topic"]).strip(), keywords=keywords, videos=members))
    if not topics:
        raise LlmError("LLM clustering returned no usable topics")
    return topics[:max_topics]


def cluster_by_keywords(videos: list[ScoredVideo], max_topics: int, niche: str = "") -> list[Topic]:
    """No-AI fallback: rank words/phrases from titles+tags by summed video score.

    A term needs at least two videos; defense niches also prefer specific multi-word
    platform/event phrases over generic military vocabulary.
    """
    defense_niche = any(marker in niche.lower() for marker in DEFENSE_MARKERS)
    weight: dict[str, float] = defaultdict(float)
    members: dict[str, list[ScoredVideo]] = defaultdict(list)
    for sv in videos:
        title_words = words(sv.video.title)
        tag_words = words(" ".join(sv.video.tags))
        terms = set(title_words) | set(tag_words)
        terms |= {f"{a} {b}" for a, b in zip(title_words, title_words[1:]) if a != b}
        if defense_niche:
            for source in (title_words, tag_words):
                terms |= {" ".join(source[i:i + size])
                          for size in (2, 3) for i in range(len(source) - size + 1)}
            terms = {term for term in terms
                     if not set(term.split()) <= DEFENSE_GENERIC_TERMS}
        for term in terms:
            weight[term] += sv.score
            members[term].append(sv)

    # Ties go to longer (more specific) phrases, then alphabetical, so output is deterministic.
    ranked = sorted((t for t in weight if len(members[t]) >= 2),
                    key=lambda t: (-weight[t], -len(t.split()), t))
    picked: list[str] = []
    for term in ranked:
        if len(picked) >= max_topics:
            break
        term_words = set(term.split())
        if not any(term_words <= set(p.split()) or set(p.split()) <= term_words for p in picked):
            picked.append(term)
    return [Topic(title=t, keywords=[t], videos=members[t]) for t in picked]


def enrich_with_llm(llm: JsonLlm, topics: list[Topic], niche: str, suggestions: list[str],
                    template: Template) -> None:
    """Fill topic.details (why_trending, questions, angles, titles) in place."""
    payload = [{
        "index": i,
        "topic": t.title,
        "status": "NEW" if t.is_new else "ONGOING",
        "channels_covering": t.channels,
        "videos": [{
            "title": sv.video.title,
            "channel": sv.video.channel_title,
            "views": sv.video.views,
            "views_last_24h": int(sv.views_24h),
            "times_channel_normal": round(sv.outlier, 1),
            "top_comments": sv.top_comments[:5],
        } for sv in t.videos[:4]],
    } for i, t in enumerate(topics)]
    prompt = template.substitute(niche=niche,
                                 suggestions=json.dumps(suggestions[:40], ensure_ascii=False),
                                 topics=json.dumps(payload, ensure_ascii=False))
    data = llm.complete_json(prompt)
    for raw in data.get("topics") or []:
        if not isinstance(raw, dict):
            continue
        index = raw.get("index")
        if isinstance(index, int) and 0 <= index < len(topics):
            topics[index].details = {
                "why_trending": str(raw.get("why_trending", "")).strip(),
                "audience_questions": [str(x) for x in raw.get("audience_questions") or []][:3],
                "video_angles": [str(x) for x in raw.get("video_angles") or []][:3],
                "title_ideas": [str(x) for x in raw.get("title_ideas") or []][:3],
                "short_hook": str(raw.get("short_hook", "")).strip()[:240],
            }


def _tag_cost(tag: str) -> int:
    """Characters a tag uses toward YouTube's limit (comma separator; quotes when it has spaces)."""
    return len(tag) + 1 + (2 if " " in tag else 0)


def mark_tags(raw_tags: list, suggestions: list[str]) -> list[dict]:
    """Clean tags, flag the ones backed by a real search suggestion, and fit YouTube's limits.

    A tag is in_search when all its words appear in one autocomplete suggestion.
    Search-backed tags come first; the LLM's order is kept inside each group.
    """
    suggestion_tokens = [tokens(s) for s in suggestions]
    seen: set[str] = set()
    marked = []
    for raw in raw_tags:
        tag = " ".join(str(raw).replace("#", " ").split())
        if not tag or tag.lower() in seen:
            continue
        seen.add(tag.lower())
        tag_tokens = tokens(tag)
        in_search = bool(tag_tokens) and any(tag_tokens <= st for st in suggestion_tokens)
        marked.append({"tag": tag, "in_search": in_search})
    marked.sort(key=lambda t: not t["in_search"])  # stable: keeps the LLM's order within each group

    kept, used = [], 0
    for tag in marked[:MAX_TAGS]:
        if used + _tag_cost(tag["tag"]) > TAGS_CHAR_LIMIT:
            continue
        used += _tag_cost(tag["tag"])
        kept.append(tag)
    return kept


def _hashtags(raw: list) -> list[str]:
    """Normalise to "#NoSpaces", de-duplicated, at most MAX_HASHTAGS."""
    out: dict[str, str] = {}
    for item in raw:
        body = "".join(str(item).replace("#", " ").split())
        if body:
            out.setdefault(body.lower(), f"#{body}")
    return list(out.values())[:MAX_HASHTAGS]


def build_metadata_with_llm(llm: JsonLlm, topics: list[Topic], niche: str, suggestions: list[str],
                            template: Template) -> None:
    """Fill topic.details["metadata"] (description, tags, hashtags, thumbnail_text) in place.

    Runs after enrich_with_llm, so it can reuse the title ideas; works without them too.
    """
    payload = [{
        "index": i,
        "topic": t.title,
        "keywords": t.keywords,
        "title_ideas": t.details.get("title_ideas", []),
        "why_trending": t.details.get("why_trending", ""),
        "evidence_tags": list(dict.fromkeys(tag for sv in t.videos[:4] for tag in sv.video.tags[:10]))[:30],
    } for i, t in enumerate(topics)]
    prompt = template.substitute(niche=niche,
                                 suggestions=json.dumps(suggestions[:40], ensure_ascii=False),
                                 topics=json.dumps(payload, ensure_ascii=False))
    data = llm.complete_json(prompt)
    for raw in data.get("topics") or []:
        if not isinstance(raw, dict):
            continue
        index = raw.get("index")
        if isinstance(index, int) and 0 <= index < len(topics):
            topics[index].details["metadata"] = {
                "description": str(raw.get("description", "")).strip()[:DESCRIPTION_LIMIT],
                "tags": mark_tags(raw.get("tags") or [], suggestions),
                "hashtags": _hashtags(raw.get("hashtags") or []),
                "thumbnail_text": [str(x).strip() for x in raw.get("thumbnail_text") or []
                                   if str(x).strip()][:MAX_THUMBNAIL_TEXTS],
            }
