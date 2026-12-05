import base64
import json
import logging
import os
import threading
from pathlib import Path

import pytest

import yt_trends.auto_shorts as auto_shorts
from yt_trends.auto_shorts import (
    AutoShortsConfig,
    AutoShortsError,
    GeminiImageGenerator,
    ProcessContext,
    load_config,
    main,
    run,
)


class Response:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self.payload = payload

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.responses.pop(0)


class RecordingNotifier:
    def __init__(self, events=None):
        self.messages = []
        self.events = events

    def send(self, message):
        self.messages.append(message)
        if self.events is not None:
            self.events.append("slack")


def text_response(topic="F-35 production deal"):
    text = json.dumps({
        "topic": topic,
        "image_prompt": "Editorial illustration of a fighter jet over an aircraft carrier at dusk.",
    })
    return Response(payload={"candidates": [{"content": {"parts": [{"text": text}]}}]})


def test_loads_standalone_defaults_from_yaml(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("auto_shorts:\n  output_path: images/topic.png\n", encoding="utf-8")

    config = load_config(config_path)

    assert config.enabled is True
    assert config.cron == "0 4 * * *"
    assert config.schedule_cron == "0 4 * * *"
    assert config.timezone == "Asia/Kolkata"
    assert config.notify_topic_first is True
    assert config.max_workers == 4
    assert config.output_dir == Path("images")
    assert config.niche == "2BitDefence"
    assert config.topic_model == "gemini-3.5-flash-lite"
    assert config.image_model == "gemini-3.5-flash-lite-image"
    assert config.output_path == Path("images/topic.png")


def test_missing_auto_shorts_section_uses_safe_defaults(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("niches: []\n", encoding="utf-8")

    config = load_config(config_path)

    assert config.enabled is True
    assert config.notify_topic_first is True
    assert config.output_dir == Path("output/shorts_runs")


def test_new_config_values_and_legacy_schedule_key_are_supported(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "auto_shorts:\n"
        "  enabled: false\n"
        "  cron: '15 5 * * 1'\n"
        "  timezone: UTC\n"
        "  notify_topic_first: false\n"
        "  max_workers: 6\n"
        "  output_dir: generated/assets\n"
        "  schedule_cron: '0 4 * * *'\n",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.enabled is False
    assert config.cron == "15 5 * * 1"
    assert config.timezone == "UTC"
    assert config.notify_topic_first is False
    assert config.max_workers == 6
    assert config.output_dir == Path("generated/assets")


def test_run_generates_one_topic_and_saves_gemini_image(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    image = b"mock-png-bytes"
    session = FakeSession(
        text_response(),
        Response(payload={"candidates": [{
            "content": {"parts": [{
                "inlineData": {"mimeType": "image/png", "data": base64.b64encode(image).decode()}
            }]}
        }]}),
    )
    output_path = tmp_path / "output" / "topic_image.png"

    result = run(
        AutoShortsConfig(output_path=output_path, output_dir=output_path.parent,
                         image_count=1, max_workers=1),
        session=session,
        image_generator=GeminiImageGenerator("test-key", "gemini-2.5-flash-image", session),
        notifier=RecordingNotifier(),
    )
    saved_path = result.image_paths[0]

    assert saved_path == output_path.with_name("topic_image_01.png")
    assert saved_path.read_bytes() == image
    assert "Topic: F-35 production deal" in capsys.readouterr().out
    assert len(session.calls) == 2
    assert all(call[1]["headers"]["x-goog-api-key"] == "test-key" for call in session.calls)
    assert session.calls[1][1]["json"]["generationConfig"]["responseModalities"] == ["IMAGE"]
    assert result.manifest_path.exists()


@pytest.mark.parametrize(
    ("image_response", "expected"),
    [
        (Response(status_code=429), "quota/rate limit"),
        (Response(status_code=403), "unavailable"),
        (Response(payload={"candidates": [{"content": {"parts": [{"text": "blocked"}]}}]}),
         "safety filters"),
    ],
)
def test_image_failures_keep_topic_and_print_fallback(
    tmp_path, monkeypatch, capsys, image_response, expected
):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    session = FakeSession(text_response(), image_response)

    result = run(
        AutoShortsConfig(output_path=tmp_path / "topic.png", output_dir=tmp_path,
                         image_count=1, max_workers=1),
        session=session,
        image_generator=GeminiImageGenerator("test-key", "gemini-3.5-flash-lite", session),
        notifier=RecordingNotifier(),
    )

    output = capsys.readouterr().out
    assert not result.image_paths
    assert "Topic: F-35 production deal" in output
    assert expected in output
    assert not (tmp_path / "topic.png").exists()
    assert result.manifest_path.exists()
    assert result.warnings


def test_image_generator_provider_boundary_can_be_replaced(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    session = FakeSession(text_response())

    class OtherProvider:
        def __init__(self):
            self.prompt = None

        def generate(self, prompt, output_path):
            self.prompt = prompt
            return output_path

    provider = OtherProvider()
    output_path = tmp_path / "provider" / "topic.png"

    result = run(
        AutoShortsConfig(output_path=output_path, output_dir=output_path.parent,
                         image_count=1, max_workers=1),
        session=session,
        image_generator=provider,
        notifier=RecordingNotifier(),
    )

    assert result.image_paths == (output_path.with_name("topic_01.png"),)
    assert provider.prompt.startswith("Editorial illustration")
    assert len(session.calls) == 1


def test_missing_api_key_fails_clearly(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(AutoShortsError, match="GEMINI_API_KEY is not set"):
        run(AutoShortsConfig(), session=FakeSession())


def test_disabled_run_skips_without_calling_media_or_slack(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    session = FakeSession()
    notifier = RecordingNotifier()

    result = run(
        AutoShortsConfig(enabled=False),
        session=session,
        notifier=notifier,
    )

    assert result is None
    assert not session.calls
    assert not notifier.messages
    assert "disabled in config.yaml" in caplog.text


def test_disabled_cli_exits_cleanly_without_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    config_path = tmp_path / "config.yaml"
    config_path.write_text("auto_shorts:\n  enabled: false\n", encoding="utf-8")

    assert main(["--config", str(config_path)]) == 0


def test_cli_loads_local_env_without_overriding_shell_values(tmp_path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("auto_shorts:\n  enabled: false\n", encoding="utf-8")
    (tmp_path / ".env").write_text(
        "GEMINI_API_KEY=from-dotenv\nSLACK_WEBHOOK_URL=https://example.test/hook\n",
        encoding="utf-8",
    )
    observed = {}

    def fake_run(config, force=False):
        observed["gemini"] = os.environ.get("GEMINI_API_KEY")
        observed["slack"] = os.environ.get("SLACK_WEBHOOK_URL")
        return None

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://shell.test/hook")
    monkeypatch.setattr(auto_shorts, "run", fake_run)

    assert main(["--config", str(config_path)]) == 0
    assert observed == {
        "gemini": "from-dotenv",
        "slack": "https://shell.test/hook",
    }


def test_force_overrides_disabled_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    notifier = RecordingNotifier()

    result = run(
        AutoShortsConfig(enabled=False, output_dir=tmp_path, image_count=1, max_workers=1),
        session=FakeSession(text_response()),
        image_generator=type("Generator", (), {"generate": lambda self, prompt, path: path})(),
        notifier=notifier,
        force=True,
    )

    assert result is not None
    assert notifier.messages[0].startswith(":movie_camera: auto_shorts started")


def test_can_disable_early_topic_notification(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    notifier = RecordingNotifier()
    result = run(
        AutoShortsConfig(
            notify_topic_first=False,
            output_dir=tmp_path,
            image_count=1,
            max_workers=1,
        ),
        session=FakeSession(text_response()),
        image_generator=type("Generator", (), {"generate": lambda self, prompt, path: path})(),
        notifier=notifier,
    )

    assert result is not None
    assert len(notifier.messages) == 1
    assert "completed" in notifier.messages[0]


def test_notifies_topic_before_parallel_images_then_continues(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    events = []
    barrier = threading.Barrier(2)
    session = FakeSession(text_response())
    original_post = session.post

    def record_topic_request(url, **kwargs):
        events.append("topic")
        return original_post(url, **kwargs)

    session.post = record_topic_request
    notifier = RecordingNotifier(events)

    class ParallelGenerator:
        def generate(self, prompt, output_path):
            events.append(f"image-start:{output_path.name}")
            barrier.wait(timeout=2)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"image")
            return output_path

    class Continuation:
        def __init__(self):
            self.context = None

        def proceed(self, context: ProcessContext):
            events.append("continuation")
            self.context = context
            return tmp_path / "manifest.json"

    continuation = Continuation()
    result = run(
        AutoShortsConfig(output_path=tmp_path / "topic.png", output_dir=tmp_path,
                         image_count=2, max_workers=2),
        session=session,
        image_generator=ParallelGenerator(),
        notifier=notifier,
        continuation=continuation,
    )

    assert events.index("topic") < events.index("slack") < events.index(
        next(event for event in events if event.startswith("image-start:"))
    )
    assert sum(event.startswith("image-start:") for event in events) == 2
    assert events.index("continuation") < len(events) - 1
    assert events[-1] == "slack"
    assert len(result.image_paths) == 2
    assert continuation.context and continuation.context.topic.topic == "F-35 production deal"
    assert len(notifier.messages) == 2
    assert "*Topic:* F-35 production deal" in notifier.messages[0]
    assert "*Images:*" in notifier.messages[1]


def test_one_image_failure_warns_but_continues_and_reports_success(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    notifier = RecordingNotifier()
    continuation_calls = []

    class PartialGenerator:
        def generate(self, prompt, output_path):
            if output_path.name.endswith("_01.png"):
                raise RuntimeError("image quota")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"ok")
            return output_path

    class Continuation:
        def proceed(self, context):
            continuation_calls.append(context)
            return tmp_path / "manifest.json"

    result = run(
        AutoShortsConfig(output_path=tmp_path / "topic.png", output_dir=tmp_path,
                         image_count=2, max_workers=2),
        session=FakeSession(text_response()),
        image_generator=PartialGenerator(),
        notifier=notifier,
        continuation=Continuation(),
    )

    assert len(result.image_paths) == 1
    assert "Image 1 failed: image quota" in result.warnings
    assert len(continuation_calls) == 1
    assert continuation_calls[0].warnings == result.warnings
    assert "completed with warnings" in notifier.messages[-1]
    assert "Image 1 failed: image quota" in notifier.messages[-1]
