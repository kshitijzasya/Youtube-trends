"""Topic clustering/enrichment, LLM plumbing and Slack formatting."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from yt_trends.config import LlmConfig, Secrets
from yt_trends.llm import FallbackLlm, GeminiClient, LlmError, build_llm, parse_json_object
from yt_trends.models import ScoredVideo, Topic
from yt_trends.slack import build_message, esc, render_text
from yt_trends.topics import (TAGS_CHAR_LIMIT, build_metadata_with_llm, cluster_by_keywords, cluster_with_llm,
                              enrich_with_llm, load_prompt, mark_tags)

from conftest import FakeLlm, FakeResponse, FakeSession, make_video

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"


def sv(vid, title="t", channel="UCa", score=1.0, tags=()):
    return ScoredVideo(make_video(vid, channel=channel, title=title, tags=tags), 2.0, 100, True, 1.0, score)


# --- clustering -------------------------------------------------------------

def test_cluster_with_llm_drops_unknown_and_duplicate_ids():
    videos = [sv("a"), sv("b"), sv("c")]
    llm = FakeLlm({"topics": [
        {"topic": "One", "keywords": ["k"], "video_ids": ["a", "b", "zzz"]},
        {"topic": "Two", "video_ids": ["b"]},           # b already used -> topic dropped
        {"topic": "Three", "video_ids": ["c"]},
        {"topic": "", "video_ids": ["c"]},              # nameless
    ]})

    topics = cluster_with_llm(llm, videos, "niche", 5, load_prompt(PROMPTS, "cluster"))

    assert [(t.title, [v.video.id for v in t.videos]) for t in topics] == [("One", ["a", "b"]), ("Three", ["c"])]
    assert '"id": "a"' in llm.prompts[0] and "niche" in llm.prompts[0]
    assert "named platform/system" in llm.prompts[0]


def test_cluster_with_llm_raises_when_nothing_usable():
    with pytest.raises(LlmError):
        cluster_with_llm(FakeLlm({"topics": []}), [sv("a")], "n", 5, load_prompt(PROMPTS, "cluster"))


def test_keyword_fallback_groups_shared_terms():
    videos = [
        sv("a", "Budget app review 2026", score=3),
        sv("b", "My budget app setup", score=2),
        sv("c", "Crypto crash explained", score=1),
        sv("d", "Crypto crash: what next", score=1),
    ]
    topics = cluster_by_keywords(videos, 5)
    titles = [t.title for t in topics]

    assert titles[0] == "budget app"
    assert "crypto crash" in titles
    assert "budget" not in titles  # contained in "budget app"


def test_defense_keyword_fallback_prefers_specific_platform_phrases():
    videos = [
        sv("a", "India S-400 missile intercept test", score=3),
        sv("b", "S-400 missile test explained", score=2),
        sv("c", "India military news update", score=1),
    ]

    topics = cluster_by_keywords(videos, 5, "2BitDefence military technology")

    assert any("s-400" in topic.title for topic in topics)
    assert all(topic.title not in {"military", "news", "update"} for topic in topics)


def test_enrich_maps_details_by_index():
    topics = [Topic("A", [], [sv("a")]), Topic("B", [], [sv("b")])]
    llm = FakeLlm({"topics": [
        {"index": 1, "why_trending": "because", "video_angles": ["x", "y", "z", "extra"]},
        {"index": 9, "why_trending": "ignored"},
    ]})

    enrich_with_llm(llm, topics, "n", ["s1"], load_prompt(PROMPTS, "details"))

    assert topics[0].details == {}
    assert topics[1].details["why_trending"] == "because"
    assert topics[1].details["video_angles"] == ["x", "y", "z"]
    assert topics[1].details["short_hook"] == ""


def test_enrichment_maps_short_hook():
    topics = [Topic("A", [], [sv("a")])]
    enrich_with_llm(
        FakeLlm({"topics": [{"index": 0, "short_hook": "One radar changed the equation."}]}),
        topics, "2BitDefence", [], load_prompt(PROMPTS, "details"),
    )
    assert topics[0].details["short_hook"] == "One radar changed the equation."
    assert "short_hook" in topics[0].details


def test_metadata_package_is_cleaned_and_mapped_by_index():
    topics = [Topic("A", ["ka"], [sv("a", tags=("ev tag",))]), Topic("B", [], [sv("b")])]
    topics[0].details = {"title_ideas": ["Title A"]}
    llm = FakeLlm({"topics": [
        {"index": 0, "description": "  Desc  ", "tags": ["budget app", "#Budget App", "zzz"],
         "hashtags": ["budget tips", "#BudgetTips", "#money"], "thumbnail_text": ["one", " ", "two", "3", "4"]},
        {"index": 7, "description": "ignored"},
    ]})

    build_metadata_with_llm(llm, topics, "n", ["best budget app 2026"], load_prompt(PROMPTS, "metadata"))

    meta = topics[0].details["metadata"]
    assert topics[0].details["title_ideas"] == ["Title A"]   # details kept
    assert meta["description"] == "Desc"
    assert meta["tags"] == [{"tag": "budget app", "in_search": True}, {"tag": "zzz", "in_search": False}]
    assert meta["hashtags"] == ["#budgettips", "#money"]  # "#BudgetTips" is a duplicate
    assert meta["thumbnail_text"] == ["one", "two", "3"]
    assert "metadata" not in topics[1].details
    assert "Title A" in llm.prompts[0] and "ev tag" in llm.prompts[0]


def test_mark_tags_puts_search_backed_first_and_fits_youtube_limit():
    tags = mark_tags(["zeta", "crash explained", "x" * 200, "y" * 200, "z" * 200],
                     ["crypto crash explained today"])

    assert tags[0] == {"tag": "crash explained", "in_search": True}
    assert sum(len(t["tag"]) + 1 + (2 if " " in t["tag"] else 0) for t in tags) <= TAGS_CHAR_LIMIT
    assert [t["tag"] for t in tags] == ["crash explained", "zeta", "x" * 200, "y" * 200]


# --- llm --------------------------------------------------------------------

def test_parse_json_object_handles_fences():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(LlmError):
        parse_json_object("[1, 2]")
    with pytest.raises(LlmError):
        parse_json_object("not json")


def test_fallback_uses_next_provider():
    llm = FallbackLlm([FakeLlm(LlmError("rate limited")), FakeLlm({"ok": True})])
    assert llm.complete_json("p") == {"ok": True}
    with pytest.raises(LlmError, match="all LLM providers failed"):
        FallbackLlm([FakeLlm(LlmError("x"))]).complete_json("p")


def test_build_llm_respects_keys_and_order(monkeypatch):
    monkeypatch.setattr("yt_trends.llm.genai.Client", lambda api_key: FakeGenAIClient())
    assert build_llm(LlmConfig(), Secrets("yt"), FakeSession()) is None
    config = LlmConfig(providers=("groq", "gemini"), gemini_model="g-main",
                       gemini_fallback_models=("g-backup", "g-main"))  # duplicate ignored
    chain = build_llm(config, Secrets("yt", "gk", "qk"), FakeSession())
    assert [c.name for c in chain.clients] == ["groq", "gemini:g-main", "gemini:g-backup"]
    only_gemini = build_llm(config, Secrets("yt", "gk"), FakeSession())  # no groq key
    assert [c.name for c in only_gemini.clients] == ["gemini:g-main", "gemini:g-backup"]


class FakeGenAIError(Exception):
    def __init__(self, code, headers=None, message=None, details=None, response_text=None):
        super().__init__(message or f"HTTP {code}")
        self.code = code
        self.message = message or f"HTTP {code}"
        self.details = details
        self.response = SimpleNamespace(headers=headers or {}, text=response_text)


class FakeGenAIModels:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeGenAIClient:
    def __init__(self, *responses):
        self.models = FakeGenAIModels(*responses)


def sdk_response(text='{"ok": true}'):
    return SimpleNamespace(text=text)


@pytest.fixture
def no_sleep(monkeypatch):
    """Record retry waits instead of sleeping."""
    waits = []
    monkeypatch.setattr("yt_trends.llm._sleep", waits.append)
    return waits


def test_overload_is_retried_then_succeeds(no_sleep):
    client = FakeGenAIClient(
        FakeGenAIError(503), FakeGenAIError(503), sdk_response()
    )
    assert GeminiClient("k", "m", 0.4, sdk_client=client).complete_json("p") == {"ok": True}
    assert no_sleep == [5, 15]


def test_gives_up_after_three_attempts(no_sleep):
    client = FakeGenAIClient(*[FakeGenAIError(503) for _ in range(3)])
    with pytest.raises(LlmError, match=r"HTTP 503.*after 3 attempts"):
        GeminiClient("k", "m", 0.4, sdk_client=client).complete_json("p")
    assert len(client.models.calls) == 3


def test_client_errors_are_not_retried(no_sleep):
    client = FakeGenAIClient(FakeGenAIError(400))
    with pytest.raises(LlmError, match="HTTP 400"):
        GeminiClient("k", "m", 0.4, sdk_client=client).complete_json("p")
    assert no_sleep == []


def test_structured_http_400_logs_details_and_falls_back_to_json_mode(caplog):
    schema = {"type": "OBJECT", "properties": {"ok": {"type": "BOOLEAN"}}}
    client = FakeGenAIClient(
        FakeGenAIError(
            400,
            message="Invalid response schema",
            details=[{"field": "responseSchema.properties.ok"}],
            response_text='{"error":{"status":"INVALID_ARGUMENT"}}',
        ),
        sdk_response('{"ok": true}'),
    )

    result = GeminiClient("k", "m", 0.4, sdk_client=client).complete_structured_json(
        "p", schema
    )

    assert result == {"ok": True}
    assert len(client.models.calls) == 2
    assert client.models.calls[0]["config"].response_schema == schema
    assert client.models.calls[1]["config"].response_schema is None
    assert client.models.calls[1]["config"].response_mime_type == "application/json"
    assert "Invalid response schema" in caplog.text
    assert "responseSchema.properties.ok" in caplog.text
    assert "INVALID_ARGUMENT" in caplog.text


def test_retry_after_header_is_respected_and_capped(no_sleep):
    client = FakeGenAIClient(
        FakeGenAIError(429, {"Retry-After": "999"}), sdk_response()
    )
    GeminiClient("k", "m", 0.4, sdk_client=client).complete_json("p")
    assert no_sleep == [60]


def test_network_blip_is_retried(no_sleep):
    import requests
    client = FakeGenAIClient(requests.ConnectionError("reset"), sdk_response())
    assert GeminiClient("k", "m", 0.4, sdk_client=client).complete_json("p") == {"ok": True}


def test_fallback_records_which_model_answered(no_sleep):
    main = GeminiClient(
        "k", "main", 0.4,
        sdk_client=FakeGenAIClient(*[FakeGenAIError(503) for _ in range(3)]),
    )
    backup = GeminiClient("k", "backup", 0.4, sdk_client=FakeGenAIClient(sdk_response()))
    chain = FallbackLlm([main, backup])
    assert chain.complete_json("p") == {"ok": True}
    assert chain.last_used == "gemini:backup"


def test_gemini_passes_key_to_sdk_without_prompt_leak(monkeypatch):
    created = []
    sdk = FakeGenAIClient(sdk_response('{"topics": []}'))

    def fake_client(api_key):
        created.append(api_key)
        return sdk

    monkeypatch.setattr("yt_trends.llm.genai.Client", fake_client)
    assert GeminiClient("SECRET", "m", 0.4).complete_json("hi") == {"topics": []}
    assert created == ["SECRET"]
    assert sdk.models.calls[0]["contents"] == "hi"
    assert "SECRET" not in sdk.models.calls[0]["contents"]


# --- slack ------------------------------------------------------------------

def test_esc():
    assert esc("<a> & b") == "&lt;a&gt; &amp; b"


def test_message_respects_block_kit_limits():
    long = "x" * 5000
    topics = []
    for i in range(15):
        t = Topic(title=long, keywords=[long], videos=[sv(f"v{i}", title=long)], coverage=1, score=0.5)
        t.details = {"why_trending": long, "video_angles": [long] * 3, "title_ideas": [long] * 3}
        topics.append(t)

    payload = build_message("niche", "2026-10-10", topics, {"history": False})

    assert len(payload["blocks"]) <= 50
    for block in payload["blocks"]:
        texts = [block["text"]["text"]] if "text" in block else [e["text"] for e in block.get("elements", [])]
        assert all(len(t) <= 3000 for t in texts)
    json.dumps(payload)  # serialisable


def test_message_with_metadata_respects_block_kit_limits():
    long = "x" * 5000
    topics = []
    for i in range(15):
        t = Topic(title=f"T{i}", keywords=["k"], videos=[sv(f"v{i}")], coverage=1, score=0.5)
        t.details = {"title_ideas": ["a"], "metadata": {
            "description": long, "tags": [{"tag": long, "in_search": True}],
            "hashtags": ["#a"], "thumbnail_text": [long] * 3}}
        topics.append(t)

    payload = build_message("niche", "2026-10-10", topics, {})

    assert len(payload["blocks"]) <= 50
    assert not any(b["type"] == "divider" for b in payload["blocks"])  # dropped to fit
    for block in payload["blocks"]:
        texts = [block["text"]["text"]] if "text" in block else [e["text"] for e in block.get("elements", [])]
        assert all(len(t) <= 3000 for t in texts)


def test_message_shows_metadata_with_search_marker():
    t = Topic("Fresh", ["k"], [sv("a")])
    t.details = {"metadata": {"description": "Desc", "hashtags": ["#a", "#b"], "thumbnail_text": ["Big"],
                              "tags": [{"tag": "hot", "in_search": True}, {"tag": "cold", "in_search": False}]}}

    payload = build_message("n", "2026-10-10", [t], {})
    text = render_text("n", "2026-10-10", [t], {})

    meta_block = payload["blocks"][2]["text"]["text"]
    assert "Metadata package" in meta_block and "🔎 hot, cold" in meta_block and "#a #b" in meta_block
    assert any(b["type"] == "divider" for b in payload["blocks"])
    assert "tags: 🔎 hot, cold" in text and "thumbnail_text: Big" in text


def test_message_shows_velocity_evidence_repeat_signal_and_hook():
    video = make_video("platform", title="S-400 test", views=12345, duration=45)
    scored = ScoredVideo(video, 2.5, 720, True, 1.5, 1.8,
                         views_per_day=720, age_decay=0.8, velocity=1.2,
                         content_type="shorts", is_short=True, media_format="short")
    long_video = ScoredVideo(
        make_video("long-platform", title="S-400 analysis", views=9000, duration=900),
        1.5, 500, True, 1.2, 1.4,
        content_type="long_form", is_short=False, media_format="long",
    )
    topic = Topic("S-400 test", ["S-400"], [scored, long_video], performance=1.8, coverage=2,
                  novelty=0.2, search_demand=0.75, velocity=1.2, repeat_similarity=0.8)
    topic.details = {"short_hook": "What did the test prove?"}

    payload = build_message("2BitDefence", "2026-10-10", [topic], {})
    text = render_text("2BitDefence", "2026-10-10", [topic], {})
    blocks_text = "\n".join(
        b.get("text", {}).get("text", "") +
        "\n" + "\n".join(e.get("text", "") for e in b.get("elements", []))
        for b in payload["blocks"]
    )

    assert "Short hook / angle" in blocks_text
    assert "velocity 1.20× channel pace" in blocks_text
    assert "12,345 views" in blocks_text and "Channel UCa" in blocks_text
    assert "Repeat match:* 80%" in blocks_text
    assert "YouTube Short" in blocks_text
    assert "Long-form" in blocks_text
    assert "Shorts inspiration" in blocks_text
    assert "short_hook: What did the test prove?" in text


def test_render_text_marks_new_and_ongoing():
    new = Topic("Fresh", ["k"], [sv("a")], is_new=True)
    old = Topic("Old", ["k"], [sv("b")], is_new=False)
    text = render_text("n", "2026-10-10", [new, old], {})
    assert "NEW" in text and "ONGOING" in text and "watch?v=a" in text
