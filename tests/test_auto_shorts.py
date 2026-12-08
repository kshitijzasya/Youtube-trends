import base64
import io
import json
import logging
import os
import re
import threading
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
from urllib.parse import unquote

import pytest
from PIL import Image

import yt_trends.auto_shorts as auto_shorts
from yt_trends.llm import FallbackLlm, GeminiClient
from yt_trends.auto_shorts import (
    AutoShortsConfig,
    AutoShortsError,
    GeminiImageGenerator,
    ProcessContext,
    StoryScene,
    StoryScript,
    allocate_scene_durations,
    load_config,
    main,
    parse_story_script,
    render_vertical_video,
    run,
    run_story,
    select_channel,
)
from yt_trends.auto_shorts.models import GEMINI_STORY_SCHEMA


@pytest.fixture(autouse=True)
def ffmpeg_tools_available(monkeypatch):
    monkeypatch.setattr(auto_shorts.shutil, "which", lambda binary: f"/mock/bin/{binary}")


class Response:
    def __init__(self, status_code=200, payload=None, content=b"", headers=None):
        self.status_code = status_code
        self.payload = payload
        self.content = content
        self.headers = headers or {}

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []
        self.get_calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.responses.pop(0)

    def get(self, url, **kwargs):
        self.get_calls.append((url, kwargs))
        return self.responses.pop(0)


class FakeGeminiModels:
    def __init__(self):
        self.calls = []
        self.on_call = None

    def generate_content(self, *, model, contents, config):
        call = {"model": model, "contents": contents, "config": config}
        self.calls.append(call)
        if self.on_call:
            self.on_call(contents)
        if "Choose exactly one original short-video story idea" in contents:
            text = text_response().json()["candidates"][0]["content"]["parts"][0]["text"]
        elif "Generate exactly 3 or 4 scenes" in contents:
            text = structured_story_response(sample=True)
        elif "Generate 10 to 14 scenes" in contents:
            text = structured_story_response()
        else:
            text = story_response().json()["choices"][0]["message"]["content"]
        return SimpleNamespace(text=text)


class FakeGeminiClient:
    def __init__(self):
        self.models = FakeGeminiModels()


@pytest.fixture(autouse=True)
def fake_gemini_sdk(monkeypatch):
    client = FakeGeminiClient()
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr("yt_trends.llm.genai.Client", lambda api_key: client)
    return client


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


def story_response():
    scenes = [
        {"beat": beat, "narration": f"Spoken line for {beat}.",
         "overlay_text": f"Caption for {beat}", "scene_prompt": f"Visual for {beat}"}
        for beat in ("setup", "rising_tension", "turning_point", "resolution")
    ]
    text = json.dumps({"title": "The Quiet Signal", "scenes": scenes})
    return Response(payload={"choices": [{"message": {"content": text}}]})


def sample_story_response():
    narration = (
        "A curious fox discovers a moonlit map hidden beneath the old bridge."
    )
    scenes = [
        {"beat": beat, "narration": narration, "overlay_text": f"Panel {index}",
         "scene_prompt": f"Two-dimensional comic panel {index}"}
        for index, beat in enumerate(
            ("setup", "rising_tension", "turning_point", "resolution"), 1
        )
    ]
    return Response(
        payload={"choices": [{"message": {"content": json.dumps({
            "title": "The Moonlit Map", "scenes": scenes,
        })}}]}
    )


def structured_story_response(sample=False):
    characters = [
        {"name": "Nia", "description": "A meticulous analyst with short curls and a teal blazer."},
        {"name": "Mara", "description": "A project manager with silver glasses and a navy suit."},
        {"name": "Dev", "description": "A client liaison with a mustard tie and a calm expression."},
    ]
    stages = (
        ["earned_value", "conflict", "hidden_proof", "reversal_payoff"]
        if sample
        else [
            "earned_value", "earned_value", "conflict", "conflict", "hidden_proof",
            "hidden_proof", "client_fallout", "reversal", "reversal", "payoff",
        ]
    )
    scenes = []
    for index, stage in enumerate(stages, 1):
        scenes.append({
            "scene_number": index,
            "stage": stage,
            "narration": (
                f"Nia presents the documented result. Mara says the client deserves the truth."
                if sample else f"Nia presents documented work. Mara says the client deserves truth."
            ),
            "caption": f"Proof appears {index}",
            "characters_present": ["Nia", "Mara"] if index % 2 else ["Nia", "Dev"],
            "camera_framing": "Static medium-wide two-character shot",
            "scene_action_and_lighting": (
                "Nia points to signed project records while Mara reacts beside a meeting-room "
                "table, glass office walls, coworkers and warm overhead lighting."
            ),
        })
    return json.dumps({
        "title": "The Quiet Signal",
        "premise": "A loyal analyst proves her work after an unfair dismissal.",
        "setting": "A glass-walled office and client meeting room.",
        "art_style": "Consistent 2D comic art with bold outlines and cel colors.",
        "characters": characters,
        "scenes": scenes,
    })


def save_patterned_image(path, size=(108, 192)):
    image = Image.new("RGB", size, color=(40, 90, 130))
    image.paste((210, 40, 30), (0, 0, size[0] // 2, size[1] // 2))
    image.paste(
        (30, 200, 70),
        (size[0] // 2, size[1] // 2, size[0], size[1]),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def profile_config(tmp_path, *, notify=True):
    profile = auto_shorts.ChannelProfile(
        name="new_channel",
        niche="Arctic exploration mysteries",
        story_style="Painterly science-fiction",
        character_style_anchor="A small brass automaton with a blue scarf",
        elevenlabs_voice_id="voice-123",
        output_dir=tmp_path / "new_channel",
        notifications_enabled=notify,
    )
    return AutoShortsConfig(
        output_dir=tmp_path,
        default_channel="new_channel",
        channels={"new_channel": profile},
        max_workers=2,
    )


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
    assert config.niche == "original short-form stories"
    assert config.topic_model == "gemini-4-hydrogen"
    assert config.image_model == "gemini-3.5-flash-lite-image"
    assert config.output_path == Path("images/topic.png")
    assert config.pollinations_base_url == "https://gen.pollinations.ai"
    assert config.pollinations_image_model == "flux"
    assert config.max_images_per_run == 4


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


def test_run_generates_one_topic_and_saves_gemini_image(
    tmp_path, monkeypatch, capsys, fake_gemini_sdk
):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    image = b"mock-png-bytes"
    session = FakeSession(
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
    assert len(session.calls) == 1
    assert fake_gemini_sdk.models.calls[0]["model"] == "gemini-4-hydrogen"
    assert "Choose exactly one original" in fake_gemini_sdk.models.calls[0]["contents"]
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
    session = FakeSession(image_response)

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
    session = FakeSession()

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
    assert len(session.calls) == 0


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


@pytest.mark.parametrize("failure_point", ["mkdir", "write"])
def test_output_directory_falls_back_to_temporary_storage(
    tmp_path, monkeypatch, failure_point
):
    primary = tmp_path / "configured" / "story_board"
    local_output = Path("output") / "story_board"
    fallback_root = tmp_path / "system-temp"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AUTO_SHORTS_OUTPUT_DIR", str(primary.parent))
    monkeypatch.delenv("OUTPUT_DIR", raising=False)
    monkeypatch.setattr(auto_shorts.tempfile, "gettempdir", lambda: str(fallback_root))

    if failure_point == "mkdir":
        original_mkdir = Path.mkdir

        def deny_primary(path, *args, **kwargs):
            if path in {primary, local_output}:
                raise PermissionError("read-only output")
            return original_mkdir(path, *args, **kwargs)

        monkeypatch.setattr(Path, "mkdir", deny_primary)
    else:
        primary.mkdir(parents=True)
        local_output.mkdir(parents=True)
        original_temporary_file = auto_shorts.tempfile.TemporaryFile

        def deny_primary_write(*args, **kwargs):
            if Path(kwargs.get("dir")) in {primary, local_output}:
                raise PermissionError("read-only output")
            return original_temporary_file(*args, **kwargs)

        monkeypatch.setattr(
            auto_shorts.tempfile, "TemporaryFile", deny_primary_write
        )

    output_dir = auto_shorts.resolve_output_dir(
        tmp_path / "ignored", channel="story_board"
    )

    assert output_dir == fallback_root / "yt_trends_output" / "story_board"
    test_file = output_dir / "write-check"
    test_file.write_text("writable", encoding="utf-8")
    assert test_file.read_text(encoding="utf-8") == "writable"


def test_story_board_runner_uses_writable_fallback_and_keeps_profile_voice(
    tmp_path, monkeypatch, fake_gemini_sdk
):
    base_config = load_config(Path(__file__).parents[1] / "config.yaml")
    profiles = dict(base_config.channels)
    restricted_dir = tmp_path / "restricted" / "story_board"
    profiles["story_board"] = replace(
        profiles["story_board"],
        output_dir=restricted_dir,
        notifications_enabled=False,
    )
    config = replace(
        base_config,
        default_channel="story_board",
        output_dir=tmp_path,
        channels=profiles,
    )
    fallback_root = tmp_path / "system-temp"
    local_output = Path("output") / "story_board"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.delenv("AUTO_SHORTS_OUTPUT_DIR", raising=False)
    monkeypatch.delenv("OUTPUT_DIR", raising=False)
    monkeypatch.setattr(
        auto_shorts.tempfile, "gettempdir", lambda: str(fallback_root)
    )
    original_mkdir = Path.mkdir

    def deny_restricted_output(path, *args, **kwargs):
        if path in {restricted_dir, local_output}:
            raise PermissionError("read-only output")
        return original_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", deny_restricted_output)

    result = run_story(
        config,
        channel="story_board",
        topic="A loyal analyst earns recognition",
        force=True,
        script_only=True,
    )

    expected_output = fallback_root / "yt_trends_output" / "story_board"
    assert result is not None
    assert result.channel == "story_board"
    assert result.run_dir.is_relative_to(expected_output)
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["audio_voice"] == "onyx"


def test_cli_passes_channel_topic_and_run_modes(tmp_path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("auto_shorts:\n  enabled: false\n", encoding="utf-8")
    observed = {}

    def fake_run_story(config, **kwargs):
        observed.update(kwargs)
        return None

    monkeypatch.setattr(auto_shorts, "run_story", fake_run_story)

    result = main([
        "--config", str(config_path),
        "--channel", "mystery",
        "--topic", "A signal under the ice",
        "--dry-run",
        "--script-only",
        "--sample-20s",
        "--force",
    ])

    assert result == 0
    assert {key: value for key, value in observed.items() if key not in {"session", "notifier"}} == {
        "channel": "mystery",
        "force": True,
        "topic": "A signal under the ice",
        "dry_run": True,
        "script_only": True,
        "max_seconds": 20,
    }
    assert isinstance(observed["session"], auto_shorts.requests.Session)
    assert observed["notifier"] is None


def test_cli_loads_local_env_without_overriding_shell_values(tmp_path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("auto_shorts:\n  enabled: false\n", encoding="utf-8")
    (tmp_path / ".env").write_text(
        "POLLINATIONS_API_KEY=from-dotenv\nSLACK_WEBHOOK_URL=https://example.test/hook\n",
        encoding="utf-8",
    )
    observed = {}

    def fake_run(config, channel=None, force=False, **kwargs):
        observed["gemini"] = os.environ.get("GEMINI_API_KEY")
        observed["pollinations"] = os.environ.get("POLLINATIONS_API_KEY")
        observed["slack"] = os.environ.get("SLACK_WEBHOOK_URL")
        return None

    monkeypatch.delenv("POLLINATIONS_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://shell.test/hook")
    monkeypatch.setattr(auto_shorts, "run_story", fake_run)

    assert main(["--config", str(config_path)]) == 0
    assert observed == {
        "gemini": None,
        "pollinations": "from-dotenv",
        "slack": "https://shell.test/hook",
    }


def test_force_overrides_disabled_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    notifier = RecordingNotifier()

    result = run(
        AutoShortsConfig(enabled=False, output_dir=tmp_path, image_count=1, max_workers=1),
        session=FakeSession(),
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
        session=FakeSession(),
        image_generator=type("Generator", (), {"generate": lambda self, prompt, path: path})(),
        notifier=notifier,
    )

    assert result is not None
    assert len(notifier.messages) == 1
    assert "completed" in notifier.messages[0]


def test_notifies_topic_before_parallel_images_then_continues(
    tmp_path, monkeypatch, fake_gemini_sdk
):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    events = []
    barrier = threading.Barrier(2)
    session = FakeSession()
    fake_gemini_sdk.models.on_call = lambda prompt: (
        events.append("topic") if "Choose exactly one original" in prompt else None
    )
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
        session=FakeSession(),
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


def test_channel_profiles_are_isolated_and_selectable(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "auto_shorts:\n"
        "  default_channel: mystery\n"
        "  channels:\n"
        "    mystery:\n"
        "      niche: Arctic exploration\n"
        "      story_style: Painterly\n"
        "      character_style_anchor: Brass automaton\n"
        "      elevenlabs_voice_id: voice-a\n"
        "      output_dir: output/mystery\n"
        "    cooking:\n"
        "      niche: Regional cooking\n"
        "      story_style: Documentary\n"
        "      character_style_anchor: A friendly chef\n"
        "      elevenlabs_voice_id: voice-b\n"
        "      output_dir: output/cooking\n",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert select_channel(config).name == "mystery"
    assert select_channel(config, "cooking").output_dir == Path("output/cooking")
    with pytest.raises(AutoShortsError, match="unknown channel profile"):
        select_channel(config, "missing")


def test_loads_pollinations_defaults_and_channel_overrides(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "pollinations:\n"
        "  base_url: https://gen.pollinations.ai\n"
        "  image_model: flux\n"
        "  audio_model: nova\n"
        "  max_images_per_run: 4\n"
        "auto_shorts:\n"
        "  channels:\n"
        "    story:\n"
        "      niche: mystery\n"
        "      story_style: illustrated\n"
        "      character_style_anchor: red scarf\n"
        "      gemini_model: gemini-3.8-flash\n"
        "      image_model: black-forest-labs/flux.1-schnell\n"
        "      audio_voice: alloy\n"
        "      audio_model: openai/tts-1-hd\n"
        "      max_images_per_run: 3\n"
        "      output_dir: output/story\n",
        encoding="utf-8",
    )

    config = load_config(config_path)
    profile = select_channel(config, "story")

    assert config.pollinations_audio_model == "openai/tts-1"
    assert config.pollinations_audio_voice == "nova"
    assert profile.gemini_model == "gemini-3.8-flash"
    assert profile.image_model == "black-forest-labs/flux.1-schnell"
    assert profile.audio_voice == "alloy"
    assert profile.audio_model == "openai/tts-1-hd"
    assert profile.max_images_per_run == 3


def test_story_parser_validates_arc_and_required_scene_fields():
    valid = {
        "title": "A Signal",
        "scenes": [
            {"beat": beat, "narration": "Narration", "caption_text": "Caption",
             "visual_prompt": "Visual"}
            for beat in ("setup", "rising_tension", "turning_point", "resolution")
        ],
    }

    parsed = parse_story_script(json.dumps(valid))
    assert parsed.title == "A Signal"
    assert [scene.beat for scene in parsed.scenes] == [
        "setup", "rising_tension", "turning_point", "resolution"
    ]

    valid["scenes"][2]["visual_prompt"] = ""
    with pytest.raises(AutoShortsError, match="every story scene"):
        parse_story_script(json.dumps(valid))


def test_scene_duration_allocation_uses_voiceover_duration():
    scenes = (
        StoryScene("setup", "one two", "one", "visual"),
        StoryScene("resolution", "one two three four", "two", "visual"),
    )

    durations = allocate_scene_durations(scenes, 12.0)

    assert durations == pytest.approx([4.0, 8.0])
    assert sum(durations) == pytest.approx(12.0)


def test_media_preflight_reports_missing_binaries_and_install_hints(monkeypatch):
    monkeypatch.setattr(auto_shorts.shutil, "which", lambda binary: None)

    with pytest.raises(AutoShortsError, match="ffmpeg, ffprobe") as error:
        auto_shorts.check_media_tools()

    assert "brew install ffmpeg" in str(error.value)
    assert "apt-get install -y ffmpeg" in str(error.value)
    assert "winget install Gyan.FFmpeg" in str(error.value)


def test_run_story_checks_media_tools_before_pollinations(tmp_path, monkeypatch):
    monkeypatch.setattr(auto_shorts.shutil, "which", lambda binary: None)
    session = FakeSession()

    with pytest.raises(AutoShortsError, match="Required media tool"):
        run_story(profile_config(tmp_path, notify=False), session=session)

    assert session.calls == []
    assert session.get_calls == []


def test_run_story_notifies_before_parallel_images_and_keeps_channel_assets_isolated(
    tmp_path, monkeypatch, fake_gemini_sdk
):
    monkeypatch.setenv("POLLINATIONS_API_KEY", "test-key")
    monkeypatch.setenv("POLLINATIONS_AUDIO_VOICE", "onyx")
    events = []
    image_barrier = threading.Barrier(2)
    session = FakeSession()
    fake_gemini_sdk.models.on_call = lambda prompt: (
        events.append("gemini-topic")
        if "Choose exactly one original short-video story idea" in prompt
        else None
    )

    class OrderedNotifier(RecordingNotifier):
        def send(self, message):
            super().send(message)
            events.append("slack")

    class ParallelImages:
        def generate(self, prompt, output_path):
            events.append("image")
            assert "A small brass automaton" in prompt
            image_barrier.wait(timeout=2)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            save_patterned_image(output_path)
            return output_path

    class Voiceover:
        def generate(self, narration, voice_id, output_path):
            events.append("voiceover")
            assert voice_id == "onyx"
            output_path.write_bytes(b"audio")
            return output_path

    def fake_render(images, story, durations, voiceover, output, run_dir, config,
                    audio_duration=None, max_seconds=None):
        events.append("render")
        assert len(images) == 10
        assert sum(durations) == pytest.approx(12.0)
        assert output.parent.parent == tmp_path / "new_channel" / "runs"
        output.write_bytes(b"video")
        return output

    monkeypatch.setattr(auto_shorts, "probe_duration", lambda path, binary: 12.0)
    monkeypatch.setattr(auto_shorts, "render_vertical_video", fake_render)
    notifier = OrderedNotifier(events)

    result = run_story(
        profile_config(tmp_path),
        session=session,
        image_generator=ParallelImages(),
        voiceover_generator=Voiceover(),
        notifier=notifier,
    )

    assert events.index("gemini-topic") < events.index("slack") < events.index("image")
    assert events.count("image") == 10
    assert events.index("voiceover") < events.index("render")
    assert result.channel == "new_channel"
    assert result.video_path and result.video_path.is_file()
    assert result.manifest_path.is_file()
    assert result.manifest_path.parent.parent == tmp_path / "new_channel" / "runs"
    assert "*Topic:* F-35 production deal" in notifier.messages[0]
    scene_images = sorted((result.run_dir / "images").glob("scene_*.png"))
    assert len(scene_images) == 10
    for path in scene_images:
        with Image.open(path) as image:
            assert image.size == (1080, 1920)
    manifest = json.loads(result.manifest_path.read_text())
    assert manifest["audio_voice"] == "onyx"
    assert manifest["audio_model"] == "openai/tts-1"
    assert manifest["render_validation"]["status"] == "passed"
    assert manifest["render_validation"]["scene_images_valid"] is True
    assert [beat["beat"] for beat in manifest["beat_durations"]] == [
        "setup", "setup", "rising_tension", "rising_tension", "turning_point",
        "turning_point", "turning_point", "resolution", "resolution", "resolution",
    ]
    assert manifest["output_metadata"]["width"] == 1080
    assert manifest["output_metadata"]["height"] == 1920
    assert manifest["output_metadata"]["fps"] == 30
    assert manifest["output_metadata"]["pixel_format"] == "yuv420p"


def test_run_story_disabled_skips_api_calls(monkeypatch):
    monkeypatch.delenv("POLLINATIONS_API_KEY", raising=False)
    session = FakeSession()
    result = run_story(AutoShortsConfig(enabled=False, channels={}), session=session)
    assert result is None
    assert session.calls == []


def test_run_story_aborts_on_scene_failure_and_notifies_slack(tmp_path, monkeypatch):
    monkeypatch.setenv("POLLINATIONS_API_KEY", "test-key")
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
    monkeypatch.setenv("SLACK_CHANNEL_ID", "C123")
    image_calls = []
    events = []

    class BrokenImage:
        def generate(self, prompt, output_path):
            image_calls.append(output_path)
            events.append("image")
            raise RuntimeError("provider quota")

    class Voiceover:
        def generate(self, narration, voice, output_path):
            events.append("voiceover")
            output_path.write_bytes(b"audio")
            return output_path

    def fail_if_rendered(*args, **kwargs):
        events.append("render")
        raise AssertionError("FFmpeg must not run after scene failure")

    monkeypatch.setattr(auto_shorts, "render_vertical_video", fail_if_rendered)
    slack_session = FakeSession(Response(payload={"ok": True}))
    with pytest.raises(AutoShortsError, match="scene image generation failed"):
        run_story(
            profile_config(tmp_path, notify=False),
            session=slack_session,
            image_generator=BrokenImage(),
            voiceover_generator=Voiceover(),
        )
    run_dir = next((tmp_path / "new_channel" / "runs").iterdir())
    manifest = json.loads((run_dir / "manifest.json").read_text())

    assert len(image_calls) == 10
    assert events.count("image") == 10
    assert "voiceover" not in events
    assert "render" not in events
    assert manifest["status"] == "failed"
    assert len(manifest["scene_failures"]) == 10
    assert slack_session.calls[0][0].endswith("/chat.postMessage")
    message = slack_session.calls[0][1]["json"]["text"]
    assert "*Channel:* new_channel" in message
    assert "*Run:*" in message
    assert "*Topic:* The Quiet Signal" in message
    assert "provider quota" in message


def test_run_story_aborts_on_audio_probe_failure_and_alerts_slack(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("POLLINATIONS_API_KEY", "test-key")
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
    monkeypatch.setenv("SLACK_CHANNEL_ID", "C123")

    class Images:
        def generate(self, prompt, output_path):
            save_patterned_image(output_path)
            return output_path

    class Voiceover:
        def generate(self, narration, voice, output_path):
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"audio")
            return output_path

    def fail_probe(path, binary):
        raise AutoShortsError("ffprobe could not validate generated audio")

    def fail_if_rendered(*args, **kwargs):
        raise AssertionError("FFmpeg must not run when audio duration is invalid")

    monkeypatch.setattr(auto_shorts, "probe_duration", fail_probe)
    monkeypatch.setattr(auto_shorts, "render_vertical_video", fail_if_rendered)
    slack_session = FakeSession(Response(payload={"ok": True}))

    with pytest.raises(AutoShortsError, match="ffprobe could not validate"):
        run_story(
            profile_config(tmp_path, notify=False),
            session=slack_session,
            image_generator=Images(),
            voiceover_generator=Voiceover(),
        )

    run_dir = next((tmp_path / "new_channel" / "runs").iterdir())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["render_validation"]["voiceover_duration_valid"] is False
    assert slack_session.calls[0][0].endswith("/chat.postMessage")
    assert "ffprobe could not validate generated audio" in slack_session.calls[0][1]["json"]["text"]


def test_render_vertical_video_invokes_mocked_ffmpeg_commands(tmp_path, monkeypatch):
    story = StoryScript(
        "Test",
        tuple(
            StoryScene(beat, "Narration", "Caption", "visual")
            for beat in ("setup", "rising_tension", "turning_point", "resolution")
        ),
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    images = [run_dir / f"image-{index}.png" for index in range(4)]
    for image_path in images:
        save_patterned_image(image_path)
    calls = []

    def fake_run(command, cwd=None):
        calls.append((command, cwd))
        target = Path(command[-1])
        target = (cwd / target) if cwd and not target.is_absolute() else target
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"mock-media")

    monkeypatch.setattr(auto_shorts.shutil, "which", lambda binary: f"/usr/bin/{binary}")
    monkeypatch.setattr(auto_shorts, "_run_media_command", fake_run)
    probed_clips = []

    def fake_probe(path, binary):
        probed_clips.append(Path(path).name)
        return 2.0

    monkeypatch.setattr(auto_shorts, "probe_duration", fake_probe)
    config = AutoShortsConfig()
    output = run_dir / "story.mp4"

    result = render_vertical_video(
        images, story, [2.0, 2.0, 2.0, 2.0], run_dir / "voice.mp3",
        output, run_dir, config,
    )

    assert result == output
    assert len(calls) == 6
    assert any("1080:1920" in " ".join(command) for command, _ in calls)
    assert any("yuv420p" in command for command, _ in calls)
    assert probed_clips == [f"clip_{index:02d}.mp4" for index in range(1, 5)]
    scene_commands = [command for command, _ in calls[:4]]
    assert all("-fps_mode" in command and "cfr" in command for command in scene_commands)
    assert all("setsar=1" in " ".join(command) for command in scene_commands)
    final_command = calls[-1][0]
    assert "loudnorm=I=-16:LRA=11:TP=-1.5" in " ".join(final_command)
    assert "+faststart" in final_command
    assert output.read_bytes() == b"mock-media"


def test_render_rejects_flat_scene_and_invalid_duration_before_ffmpeg(tmp_path, monkeypatch):
    story = StoryScript(
        "Test",
        (StoryScene("setup", "Narration", "Caption", "visual"),),
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    image_path = run_dir / "flat.png"
    Image.new("RGB", (20, 20), color=(10, 20, 30)).save(image_path)
    monkeypatch.setattr(
        auto_shorts, "_run_media_command",
        lambda *args, **kwargs: pytest.fail("FFmpeg ran before image validation"),
    )

    with pytest.raises(AutoShortsError, match="scene image validation failed"):
        render_vertical_video(
            [image_path], story, [2.0], None, run_dir / "out.mp4", run_dir,
            AutoShortsConfig(),
        )


def test_render_rejects_invalid_duration_before_ffmpeg(tmp_path, monkeypatch):
    story = StoryScript(
        "Test",
        (StoryScene("setup", "Narration", "Caption", "visual"),),
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    image_path = run_dir / "scene.png"
    save_patterned_image(image_path)
    monkeypatch.setattr(
        auto_shorts, "_run_media_command",
        lambda *args, **kwargs: pytest.fail("FFmpeg ran before duration validation"),
    )

    with pytest.raises(AutoShortsError, match="duration must be finite and positive"):
        render_vertical_video(
            [image_path], story, [float("nan")], None, run_dir / "out.mp4", run_dir,
            AutoShortsConfig(),
        )


def test_render_stops_when_ffprobe_rejects_a_scene_clip(tmp_path, monkeypatch):
    story = StoryScript(
        "Test",
        (StoryScene("setup", "Narration", "Caption", "visual"),),
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    image_path = run_dir / "scene.png"
    save_patterned_image(image_path)
    commands = []

    def fake_run(command, cwd=None):
        commands.append(command)
        Path(command[-1]).write_bytes(b"mock-media")

    monkeypatch.setattr(auto_shorts, "_run_media_command", fake_run)
    monkeypatch.setattr(auto_shorts, "probe_duration", lambda path, binary: 5.0)

    with pytest.raises(AutoShortsError, match="scene 1 clip duration mismatch"):
        render_vertical_video(
            [image_path], story, [2.0], None, run_dir / "out.mp4", run_dir,
            AutoShortsConfig(),
        )

    assert len(commands) == 1


def test_cached_media_command_resolves_output_path_when_running_in_subdirectory(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    run_dir = Path("output/shorts_runs/new_channel/runs/run-1")
    clip_dir = run_dir / "clips"
    clip_dir.mkdir(parents=True)
    output_path = run_dir / "silent.mp4"
    observed = {}

    def fake_run(command, cwd=None):
        temporary_path = Path(command[-1])
        observed["temporary_path"] = temporary_path
        observed["cwd"] = cwd
        temporary_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path.write_bytes(b"video")

    monkeypatch.setattr(auto_shorts, "_run_media_command", fake_run)

    auto_shorts._run_cached_media_command(
        ["ffmpeg", "-i", "clips.txt", str(output_path)],
        output_path,
        cwd=clip_dir,
    )

    assert observed["temporary_path"].is_absolute()
    assert observed["cwd"] == clip_dir
    assert output_path.read_bytes() == b"video"


def test_pollinations_client_uses_only_image_and_audio_endpoints():
    image = b"image-bytes"
    audio = b"audio-bytes"
    session = FakeSession(
        Response(content=image, headers={"Content-Type": "image/png"}),
        Response(content=audio, headers={"Content-Type": "audio/mpeg"}),
    )
    client = auto_shorts.PollinationsClient(
        "https://gen.pollinations.ai/", "test-key", session, timeout=30
    )

    image_bytes = client.generate_image("a scene / 1", "flux", 1080, 1920, 42)
    audio_bytes = client.generate_audio("spoken words", "openai/tts-1", "nova")

    assert image_bytes == image
    assert audio_bytes == audio
    assert session.calls == []
    assert session.get_calls[0][0].endswith("/image/a%20scene%201")
    assert session.get_calls[0][1]["headers"]["Authorization"] == "Bearer test-key"
    assert session.get_calls[0][1]["params"] == {
        "model": "flux", "width": 1080, "height": 1920, "seed": 42,
    }
    assert session.get_calls[1][0].endswith("/audio/spoken%20words")
    assert session.get_calls[1][1]["params"] == {
        "model": "openai/tts-1", "voice": "nova",
    }


def test_pollinations_client_normalizes_out_of_range_seed_before_request():
    session = FakeSession(Response(content=b"image"))
    client = auto_shorts.PollinationsClient(
        "https://gen.pollinations.ai", "test-key", session
    )

    client.generate_image("scene", "flux", 1080, 1920, 2_147_483_648 + 73)

    assert session.get_calls[0][1]["params"]["seed"] == 73
    assert 0 <= session.get_calls[0][1]["params"]["seed"] <= 2_147_483_647


def test_pollinations_image_generator_normalizes_vertical_png(tmp_path):
    source = Image.new("RGB", (300, 200), color=(200, 30, 20))
    source.paste((10, 200, 50), (0, 0, 150, 100))
    payload = io.BytesIO()
    source.save(payload, format="PNG")

    class ImageClient:
        seed = None

        def generate_image(self, prompt, model, width, height, seed):
            self.seed = seed
            return payload.getvalue()

    output = tmp_path / "scene.png"
    client = ImageClient()
    generator = auto_shorts.PollinationsImageGenerator(client, "flux", 108, 192)

    result = generator.generate("scene", output)

    with Image.open(result) as rendered:
        assert rendered.size == (108, 192)
        assert rendered.format == "PNG"
    assert 0 <= client.seed <= 2_147_483_647


def test_pollinations_image_request_sanitizes_prompt_and_logs_bad_request(caplog):
    session = FakeSession(Response(status_code=400, content=b"invalid prompt details"))
    client = auto_shorts.PollinationsClient(
        "https://gen.pollinations.ai", "test-key", session
    )

    with pytest.raises(auto_shorts.ImageGenerationError) as error:
        client.generate_image("Scene:\n50% of team #1!", "flux", 1080, 1920, 7)

    prompt = unquote(session.get_calls[0][0].split("/image/", 1)[1])
    assert "\n" not in prompt
    assert "%" not in prompt
    assert "#" not in prompt
    assert error.value.status_code == 400
    assert error.value.retryable is False
    assert "HTTP 400" in caplog.text
    assert "invalid prompt details" in caplog.text


def test_pollinations_image_generator_retries_transient_failure(tmp_path, monkeypatch):
    source = Image.new("RGB", (40, 40), color=(200, 30, 20))
    source.paste((10, 200, 50), (0, 0, 20, 20))
    payload = io.BytesIO()
    source.save(payload, format="PNG")

    class ImageClient:
        calls = 0

        def generate_image(self, prompt, model, width, height, seed):
            self.calls += 1
            if self.calls == 1:
                raise auto_shorts.ImageGenerationError("temporary", status_code=503)
            return payload.getvalue()

    client = ImageClient()
    monkeypatch.setattr(auto_shorts.time, "sleep", lambda delay: None)
    output = tmp_path / "scene.png"

    result = auto_shorts.PollinationsImageGenerator(client, "flux", 108, 192).generate(
        "scene", output
    )

    assert result == output
    assert client.calls == 2
    assert auto_shorts._valid_cached_image(output)


def test_cached_image_validation_rejects_flat_and_empty_images(tmp_path):
    flat = tmp_path / "flat.png"
    Image.new("RGB", (20, 20), color=(10, 20, 30)).save(flat)
    empty = tmp_path / "empty.png"
    empty.touch()
    patterned = tmp_path / "patterned.png"
    save_patterned_image(patterned, (20, 20))

    assert not auto_shorts._valid_cached_image(flat)
    assert not auto_shorts._valid_cached_image(empty)
    assert auto_shorts._valid_cached_image(patterned)


def test_pillow_overlay_renders_readable_text_at_vertical_size(tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGB", (640, 360), color=(30, 70, 90)).save(source)
    output = tmp_path / "overlays" / "scene.png"

    result = auto_shorts.render_overlay_image(
        source, "A clear story beat with readable text", output, 1080, 1920
    )

    with Image.open(result) as rendered:
        assert rendered.size == (1080, 1920)
        assert rendered.getpixel((540, 1500)) != rendered.getpixel((10, 10))
        assert rendered.getpixel((540, 1700)) == rendered.getpixel((10, 1700))


def test_ffprobe_duration_is_read_from_exact_command_output(tmp_path, monkeypatch):
    observed = {}

    def fake_run(command, **kwargs):
        observed["command"] = command
        return SimpleNamespace(stdout="19.84\n")

    monkeypatch.setattr(auto_shorts.shutil, "which", lambda binary: "/usr/bin/ffprobe")
    monkeypatch.setattr(auto_shorts.subprocess, "run", fake_run)

    duration = auto_shorts.probe_duration(tmp_path / "voiceover.mp3", "ffprobe")

    assert duration == pytest.approx(19.84)
    assert observed["command"][0] == "ffprobe"
    assert "format=duration" in observed["command"]


def test_script_only_and_dry_run_skip_media_requests(tmp_path, monkeypatch):
    monkeypatch.setenv("POLLINATIONS_API_KEY", "test-key")
    session = FakeSession()

    result = run_story(
        profile_config(tmp_path, notify=False),
        session=session,
        script_only=True,
    )

    assert result.video_path is None
    assert (result.run_dir / "script.json").is_file()
    assert not session.get_calls

    no_key_config = profile_config(tmp_path, notify=False)
    monkeypatch.delenv("POLLINATIONS_API_KEY", raising=False)
    dry_session = FakeSession()
    assert run_story(no_key_config, session=dry_session, dry_run=True) is None
    assert dry_session.calls == []
    assert not dry_session.get_calls


def test_failed_audio_retry_reuses_script_and_scene_images(tmp_path, monkeypatch):
    monkeypatch.setenv("POLLINATIONS_API_KEY", "test-key")
    profile = profile_config(tmp_path, notify=False)
    image_calls = []

    class CachedImages:
        def generate(self, prompt, output_path):
            image_calls.append(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            save_patterned_image(output_path)
            return output_path

    first_session = FakeSession(Response(status_code=503, content=b"temporarily unavailable"))
    with pytest.raises(AutoShortsError, match="voiceover request failed"):
        run_story(
            profile,
            session=first_session,
            image_generator=CachedImages(),
        )
    assert len(image_calls) == 10
    channel_output = profile.channels["new_channel"].output_dir
    assert (channel_output / ".active-run.json").is_file()

    second_session = FakeSession(
        Response(content=b"ID3mock-audio", headers={"Content-Type": "audio/mpeg"})
    )
    monkeypatch.setattr(auto_shorts, "probe_duration", lambda path, binary: 8.0)

    def fake_render(images, story, durations, voice, output, run_dir, config,
                    audio_duration=None, max_seconds=None):
        output.write_bytes(b"finished-video")
        return output

    monkeypatch.setattr(auto_shorts, "render_vertical_video", fake_render)
    result = run_story(
        profile,
        session=second_session,
        image_generator=CachedImages(),
    )

    assert result.video_path and result.video_path.read_bytes() == b"finished-video"
    assert len(image_calls) == 10
    assert second_session.calls == []
    assert len(second_session.get_calls) == 1
    assert not (channel_output / ".active-run.json").exists()


def test_20_second_sample_is_four_beats_and_45_to_55_words():
    response = sample_story_response().json()["choices"][0]["message"]["content"]
    parsed = parse_story_script(response, word_range=(45, 55))

    assert len(parsed.scenes) == 4
    assert sum(len(scene.narration.split()) for scene in parsed.scenes) == 48
    with pytest.raises(AutoShortsError, match="45-55 words"):
        parse_story_script(story_response().json()["choices"][0]["message"]["content"],
                           word_range=(45, 55))


def test_20_second_sample_rejects_long_captions():
    response = json.loads(
        sample_story_response().json()["choices"][0]["message"]["content"]
    )
    response["scenes"][0]["overlay_text"] = "One two three four five six seven eight nine"

    with pytest.raises(AutoShortsError, match="captions must contain no more than eight words"):
        parse_story_script(json.dumps(response), word_range=(45, 55))


def test_story_board_generation_prompt_uses_workplace_comeback_arc():
    config = load_config(Path(__file__).parents[1] / "config.yaml")
    profile = select_channel(config, "story_board")

    class PromptClient:
        prompt = ""

        def complete_json(self, prompt):
            self.prompt = prompt
            return json.loads(structured_story_response())

        def complete_structured_json(self, prompt, response_schema):
            self.prompt = prompt
            self.response_schema = response_schema
            return json.loads(structured_story_response())

    client = PromptClient()
    auto_shorts.generate_story(client, profile, topic="A loyal employee")

    for phrase in (
        "earned_value",
        "unfair dismissal",
        "hidden_proof",
        "client_fallout",
        "decisive comeback",
        "one short, original line of dialogue",
        "static medium-wide or two-character composition",
        "office layout or meeting-room details",
        "locked character descriptions",
        "do not copy any existing video's plot",
    ):
        assert phrase in " ".join(client.prompt.split())
    assert "Nia" in profile.character_style_anchor
    assert client.response_schema == GEMINI_STORY_SCHEMA


def test_gemini_story_schema_uses_only_basic_unbounded_types():
    def walk(schema):
        unsupported = {
            "$ref", "$defs", "minItems", "maxItems", "minLength", "maxLength", "enum"
        }
        assert not unsupported.intersection(schema)
        assert schema.get("type") in {"OBJECT", "ARRAY", "STRING", "INTEGER"}
        for value in schema.get("properties", {}).values():
            walk(value)
        if "items" in schema:
            walk(schema["items"])

    walk(GEMINI_STORY_SCHEMA)
    assert GEMINI_STORY_SCHEMA["properties"]["characters"]["items"]["type"] == "OBJECT"
    scene_properties = GEMINI_STORY_SCHEMA["properties"]["scenes"]["items"]["properties"]
    assert scene_properties["characters_present"]["items"] == {"type": "STRING"}


def test_story_generation_validates_json_mode_after_schema_http_400():
    config = load_config(Path(__file__).parents[1] / "config.yaml")
    profile = select_channel(config, "story_board")

    class SchemaRejected(Exception):
        code = 400
        message = "structured schema rejected"
        details = [{"field": "responseSchema"}]
        response = SimpleNamespace(text='{"error":{"status":"INVALID_ARGUMENT"}}')

    class Models:
        calls = []

        def generate_content(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs["config"].response_schema is not None:
                raise SchemaRejected()
            return SimpleNamespace(text=structured_story_response())

    models = Models()
    llm = FallbackLlm([
        GeminiClient(
            "test-key",
            profile.gemini_model,
            0.6,
            sdk_client=SimpleNamespace(models=models),
        )
    ])

    story = auto_shorts.generate_story(llm, profile, topic="A loyal employee")

    assert story.title == "The Quiet Signal"
    assert len(story.scenes) == 10
    assert models.calls[0]["config"].response_schema == GEMINI_STORY_SCHEMA
    assert models.calls[1]["config"].response_schema is None
    assert models.calls[1]["config"].response_mime_type == "application/json"


def test_structured_scene_prompt_uses_locked_characters_and_static_environment():
    config = load_config(Path(__file__).parents[1] / "config.yaml")
    profile = select_channel(config, "story_board")
    story = parse_story_script(structured_story_response())

    prompt = auto_shorts._scene_prompt(
        profile, story.scenes[0], story=story
    )

    assert "glass-walled office and client meeting room" in prompt
    assert "Nia" in prompt
    assert "short curls and a teal blazer" in prompt
    assert "static medium-wide two-character shot" in prompt.casefold()
    assert "meeting-room table" in prompt
    assert "2d comic panel art style" in prompt.casefold()
    assert not re.search(r"\b(blur|zoom|pan)\b", prompt.casefold())


def test_scene_prompt_removes_problematic_characters_and_keeps_style_anchor():
    config = load_config(Path(__file__).parents[1] / "config.yaml")
    profile = select_channel(config, "story_board")
    scene = StoryScene("setup", "Narration", "Caption", "Nia arrives:\n50% ready #1!")

    prompt = auto_shorts._scene_prompt(profile, scene)

    assert "\n" not in prompt
    assert "%" not in prompt
    assert "#" not in prompt
    assert "Nia" in prompt
    assert "2D comic panel art style" in prompt
    for phrase in (
        "medium wide two character shot",
        "employee and coworker",
        "full office layout",
        "meeting room",
        "relevant props",
        "lighting and mood",
    ):
        assert phrase in prompt.lower()


def test_slack_file_uploader_uses_external_upload_flow(tmp_path):
    class UploadSession(FakeSession):
        uploaded_bytes = b""

        def post(self, url, **kwargs):
            if url == "https://files.slack.test/upload":
                self.uploaded_bytes = kwargs["data"].read()
            return super().post(url, **kwargs)

    session = UploadSession(
        Response(payload={
            "ok": True,
            "upload_url": "https://files.slack.test/upload",
            "file_id": "F123",
        }),
        Response(),
        Response(payload={"ok": True}),
    )
    video = tmp_path / "final_short.mp4"
    video.write_bytes(b"mock-mp4-content")

    auto_shorts.SlackFileUploader("xoxb-test", "C123", session).upload(
        video, "A story", "Generated short"
    )

    assert session.calls[0][0].endswith("/files.getUploadURLExternal")
    assert session.calls[0][1]["headers"]["Authorization"] == "Bearer xoxb-test"
    assert session.calls[0][1]["data"] == {
        "filename": "final_short.mp4", "length": str(len(b"mock-mp4-content")),
    }
    assert session.calls[1][0] == "https://files.slack.test/upload"
    assert session.uploaded_bytes == b"mock-mp4-content"
    assert session.calls[2][0].endswith("/files.completeUploadExternal")
    assert session.calls[2][1]["json"]["channel_id"] == "C123"
    assert session.calls[2][1]["json"]["files"] == [
        {"id": "F123", "title": "A story"},
    ]


def test_main_sends_generation_error_to_configured_slack_webhook(
    tmp_path, monkeypatch, capsys
):
    config = profile_config(tmp_path)
    session = FakeSession(Response())
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.slack.test/services/test")
    monkeypatch.setattr(auto_shorts, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setattr(auto_shorts, "load_config", lambda path: config)
    monkeypatch.setattr(auto_shorts.requests, "Session", lambda: session)
    monkeypatch.setattr(
        auto_shorts, "run_story",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AutoShortsError("POLLINATIONS_API_KEY is not set")
        ),
    )

    status = main(["--config", str(tmp_path / "config.yaml"), "--channel", "new_channel"])

    assert status == 1
    assert session.calls[0][0] == "https://hooks.slack.test/services/test"
    assert "POLLINATIONS_API_KEY is not set" in session.calls[0][1]["json"]["text"]
    assert "POLLINATIONS_API_KEY is not set" in capsys.readouterr().err


def test_main_reports_missing_webhook_without_masking_original_error(
    tmp_path, monkeypatch, capsys
):
    config = profile_config(tmp_path)
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    monkeypatch.setattr(auto_shorts, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setattr(auto_shorts, "load_config", lambda path: config)
    monkeypatch.setattr(auto_shorts, "requests", SimpleNamespace(Session=FakeSession))
    monkeypatch.setattr(
        auto_shorts, "run_story",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AutoShortsError("POLLINATIONS_API_KEY is not set")
        ),
    )

    status = main(["--config", str(tmp_path / "config.yaml"), "--channel", "new_channel"])

    error_output = capsys.readouterr().err
    assert status == 1
    assert "POLLINATIONS_API_KEY is not set" in error_output
    assert "Slack error notification skipped" in error_output
    assert "Traceback" not in error_output


def test_run_story_uploads_video_and_records_slack_status(tmp_path, monkeypatch):
    monkeypatch.setenv("POLLINATIONS_API_KEY", "test-key")
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
    monkeypatch.setenv("SLACK_CHANNEL_ID", "C123")
    config = profile_config(tmp_path, notify=False)
    profile = config.channels["new_channel"]
    upload_profile = replace(
        profile,
        upload={
            "enabled": True,
            "bot_token_env": "SLACK_BOT_TOKEN",
            "channel_id_env": "SLACK_CHANNEL_ID",
        },
    )
    config = replace(config, channels={"new_channel": upload_profile})
    session = FakeSession(
        Response(payload={
            "ok": True,
            "upload_url": "https://files.slack.test/upload",
            "file_id": "F123",
        }),
        Response(),
        Response(payload={"ok": True}),
    )

    class Images:
        def generate(self, prompt, output_path):
            output_path.parent.mkdir(parents=True, exist_ok=True)
            save_patterned_image(output_path)
            return output_path

    class Voiceover:
        def generate(self, narration, voice, output_path):
            output_path.write_bytes(b"audio")
            return output_path

    def finish_video(images, story, durations, voice, output, run_dir, config,
                     audio_duration=None, max_seconds=None):
        output.write_bytes(b"video")
        return output

    monkeypatch.setattr(auto_shorts, "probe_duration", lambda path, binary: 8.0)
    monkeypatch.setattr(auto_shorts, "render_vertical_video", finish_video)

    result = run_story(
        config,
        session=session,
        image_generator=Images(),
        voiceover_generator=Voiceover(),
    )

    assert result.video_path and result.video_path.is_file()
    manifest = json.loads(result.manifest_path.read_text())
    assert manifest["slack_upload"]["status"] == "uploaded"
    assert any(
        call[0].endswith("/files.completeUploadExternal") for call in session.calls
    )
    assert session.calls[-1][0].endswith("/chat.postMessage")


def test_google_drive_upload_failure_is_non_blocking_and_recorded(
    tmp_path, monkeypatch, fake_gemini_sdk
):
    monkeypatch.setenv("POLLINATIONS_API_KEY", "test-key")
    monkeypatch.setenv("GDRIVE_CLIENT_ID", "client-id")
    monkeypatch.setenv("GDRIVE_CLIENT_SECRET", "client-secret")
    monkeypatch.setenv("GDRIVE_REFRESH_TOKEN", "refresh-token")
    monkeypatch.setenv("GDRIVE_FOLDER_ID", "folder-123")
    config = profile_config(tmp_path, notify=False)

    class Images:
        def generate(self, prompt, output_path):
            output_path.parent.mkdir(parents=True, exist_ok=True)
            save_patterned_image(output_path)
            return output_path

    class Voiceover:
        def generate(self, narration, voice, output_path):
            output_path.write_bytes(b"audio")
            return output_path

    class BrokenDriveUploader:
        def upload(
            self, file_path, client_id, client_secret, refresh_token, folder_id, filename
        ):
            assert file_path.name == "final_short.mp4"
            assert client_id == "client-id"
            assert client_secret == "client-secret"
            assert refresh_token == "refresh-token"
            assert folder_id == "folder-123"
            assert filename.endswith("_final_short.mp4")
            raise auto_shorts.GoogleDriveUploadError("temporary network failure")

    def finish_video(images, story, durations, voice, output, run_dir, config,
                     audio_duration=None, max_seconds=None):
        output.write_bytes(b"video")
        return output

    monkeypatch.setattr(auto_shorts, "probe_duration", lambda path, binary: 8.0)
    monkeypatch.setattr(auto_shorts, "render_vertical_video", finish_video)

    result = run_story(
        config,
        session=FakeSession(),
        image_generator=Images(),
        voiceover_generator=Voiceover(),
        gemini_sdk_client=fake_gemini_sdk,
        google_drive_uploader=BrokenDriveUploader(),
    )

    assert result.video_path and result.video_path.is_file()
    manifest = json.loads(result.manifest_path.read_text())
    assert manifest["status"] == "completed"
    assert manifest["google_drive_upload"]["status"] == "failed"
    assert any("temporary network failure" in warning for warning in manifest["warnings"])


def test_google_drive_upload_skips_when_oauth_environment_is_incomplete(
    tmp_path, monkeypatch, caplog
):
    for name in (
        "GDRIVE_CLIENT_ID",
        "GDRIVE_CLIENT_SECRET",
        "GDRIVE_REFRESH_TOKEN",
        "GDRIVE_FOLDER_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    warnings = []

    record = auto_shorts._attempt_google_drive_upload(
        tmp_path / "final_short.mp4", "story_board", "run-123", None, warnings
    )

    assert record["status"] == "skipped"
    assert len(warnings) == 1
    assert "GDRIVE_CLIENT_ID" in warnings[0]
    assert "GDRIVE_FOLDER_ID" in warnings[0]
    assert "Google Drive upload skipped" in caplog.text


def test_google_drive_uploader_uses_oauth_and_drive_files_create(
    tmp_path, monkeypatch, caplog
):
    caplog.set_level(logging.INFO, logger=auto_shorts.__name__)
    video_path = tmp_path / "final_short.mp4"
    video_path.write_bytes(b"sample-video")
    monkeypatch.setenv("GDRIVE_CLIENT_ID", "client-id")
    monkeypatch.setenv("GDRIVE_CLIENT_SECRET", "client-secret")
    monkeypatch.setenv("GDRIVE_REFRESH_TOKEN", "refresh-token")
    monkeypatch.setenv("GDRIVE_FOLDER_ID", "folder-123")
    api_calls = {}

    class FakeRequest:
        def execute(self):
            return {"id": "drive-file-123"}

    class FakeFiles:
        def create(self, **kwargs):
            api_calls["create"] = kwargs
            return FakeRequest()

    class FakeDrive:
        def files(self):
            return FakeFiles()

    class FakeMediaFileUpload:
        def __init__(self, filename, *, mimetype, resumable):
            self.filename = filename
            self.mimetype = mimetype
            self.resumable = resumable

    def fake_build(service, version, *, credentials, cache_discovery):
        api_calls["build"] = (service, version, credentials, cache_discovery)
        return FakeDrive()

    monkeypatch.setattr(auto_shorts, "build", fake_build)
    monkeypatch.setattr(auto_shorts, "MediaFileUpload", FakeMediaFileUpload)
    warnings = []

    record = auto_shorts._attempt_google_drive_upload(
        video_path, "story_board", "run-123", None, warnings
    )

    service, version, credentials, cache_discovery = api_calls["build"]
    create_args = api_calls["create"]
    media = create_args["media_body"]
    assert record == {
        "status": "uploaded",
        "file_id": "drive-file-123",
        "filename": "story_board_run-123_final_short.mp4",
    }
    assert (service, version, cache_discovery) == ("drive", "v3", False)
    assert credentials.client_id == "client-id"
    assert credentials.client_secret == "client-secret"
    assert credentials.refresh_token == "refresh-token"
    assert create_args["body"] == {
        "name": "story_board_run-123_final_short.mp4",
        "parents": ["folder-123"],
    }
    assert media.filename == str(video_path)
    assert media.mimetype == "video/mp4"
    assert media.resumable is True
    assert create_args["fields"] == "id"
    assert "drive-file-123" in caplog.text


def test_config_enables_slack_upload_for_default_channel():
    config = load_config(Path(__file__).parents[1] / "config.yaml")
    upload = config.channels["new_channel"].upload

    assert upload == {
        "enabled": True,
        "bot_token_env": "SLACK_BOT_TOKEN",
        "channel_id_env": "SLACK_CHANNEL_ID",
    }


@pytest.mark.parametrize("workflow_name", ["auto-shorts.yml", "auto-shorts-sample.yml"])
def test_short_workflow_passes_explicit_story_board_channel_and_always_uploads_outputs(
    workflow_name,
):
    workflow_path = Path(__file__).parents[1] / ".github" / "workflows" / workflow_name
    workflow = auto_shorts.yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    triggers = workflow.get("on", workflow.get(True))
    channel_input = triggers["workflow_dispatch"]["inputs"]["channel"]
    topic_input = triggers["workflow_dispatch"]["inputs"]["topic"]

    assert channel_input["default"] == "story_board"
    assert channel_input["required"] is True
    assert topic_input["required"] is False
    assert set(triggers) == {"workflow_dispatch"}
    steps = next(iter(workflow["jobs"].values()))["steps"]
    settings_step = next(step for step in steps if step.get("id") == "settings")
    generation_step = next(
        step for step in steps if step.get("name", "").startswith("Generate")
    )
    validation_step = next(
        step for step in steps if step.get("name") == "Validate required secrets"
    )
    ffmpeg_step = next(
        step for step in steps if step.get("name") == "Install FFmpeg and ffprobe"
    )
    setup_python_step = next(
        step for step in steps if step.get("uses") == "actions/setup-python@v5"
    )
    artifact_step = next(step for step in steps if step.get("uses") == "actions/upload-artifact@v4")

    assert settings_step["env"]["CHANNEL"] == "${{ inputs.channel }}"
    assert generation_step["env"]["CHANNEL"] == "${{ inputs.channel }}"
    assert "--channel" in generation_step["run"]
    assert "steps.settings.outputs.channel" not in generation_step["run"]
    assert generation_step["env"]["GEMINI_API_KEY"] == "${{ secrets.GEMINI_API_KEY }}"
    assert generation_step["env"]["POLLINATIONS_API_KEY"] == "${{ secrets.POLLINATIONS_API_KEY }}"
    for secret in (
        "GDRIVE_CLIENT_ID",
        "GDRIVE_CLIENT_SECRET",
        "GDRIVE_REFRESH_TOKEN",
        "GDRIVE_FOLDER_ID",
    ):
        assert generation_step["env"][secret] == f"${{{{ secrets.{secret} }}}}"
    assert validation_step["env"]["GEMINI_API_KEY"] == "${{ secrets.GEMINI_API_KEY }}"
    assert validation_step["env"]["POLLINATIONS_API_KEY"] == "${{ secrets.POLLINATIONS_API_KEY }}"
    assert "raise SystemExit" in validation_step["run"]
    assert steps.index(validation_step) < steps.index(setup_python_step)
    assert ffmpeg_step["run"].count("-version") == 2
    if workflow_name == "auto-shorts.yml":
        sample_input = triggers["workflow_dispatch"]["inputs"]["sample_20s"]
        assert sample_input["type"] == "boolean"
        assert sample_input["default"] is True
        assert generation_step["env"]["SAMPLE_20S"] == "${{ inputs.sample_20s }}"
        assert "--sample-20s" in generation_step["run"]
        assert 'if os.environ.get("TOPIC")' in generation_step["run"]
    assert artifact_step["if"] == "always()"
    assert "steps.settings.outputs.output_dir" in artifact_step["with"]["path"]
    assert artifact_step["with"]["path"].endswith("/**")
    assert "RCLONE_CONFIG_DATA" not in str(workflow)
    assert "setup-rclone" not in str(workflow)


def test_story_shorts_workflow_is_manual_artifact_only():
    workflow_path = Path(__file__).parents[1] / ".github" / "workflows" / "story-shorts.yml"
    workflow = auto_shorts.yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    triggers = workflow.get("on", workflow.get(True))
    inputs = triggers["workflow_dispatch"]["inputs"]
    steps = workflow["jobs"]["generate"]["steps"]
    validation_step = next(step for step in steps if step.get("name") == "Validate required secrets")
    ffmpeg_step = next(step for step in steps if step.get("name") == "Install and verify FFmpeg and ffprobe")
    generation_step = next(step for step in steps if step.get("name") == "Generate story short")
    artifact_step = steps[-1]

    assert set(triggers) == {"workflow_dispatch"}
    assert inputs["channel"]["default"] == "story_board"
    assert inputs["topic"]["required"] is False
    assert inputs["topic"]["default"] == ""
    assert inputs["sample_20s"]["type"] == "boolean"
    assert inputs["sample_20s"]["default"] is True
    assert validation_step["env"]["GEMINI_API_KEY"] == "${{ secrets.GEMINI_API_KEY }}"
    assert validation_step["env"]["POLLINATIONS_API_KEY"] == "${{ secrets.POLLINATIONS_API_KEY }}"
    assert "raise SystemExit" in validation_step["run"]
    assert ffmpeg_step["run"].count("-version") == 2
    assert generation_step["env"]["CHANNEL"] == "${{ inputs.channel }}"
    assert generation_step["env"]["GEMINI_API_KEY"] == "${{ secrets.GEMINI_API_KEY }}"
    assert generation_step["env"]["POLLINATIONS_API_KEY"] == "${{ secrets.POLLINATIONS_API_KEY }}"
    assert generation_step["env"]["POLLINATIONS_AUDIO_VOICE"] == "${{ vars.POLLINATIONS_AUDIO_VOICE }}"
    assert generation_step["env"]["STORY_VOICE"] == "${{ vars.STORY_VOICE }}"
    for secret in (
        "GDRIVE_CLIENT_ID",
        "GDRIVE_CLIENT_SECRET",
        "GDRIVE_REFRESH_TOKEN",
        "GDRIVE_FOLDER_ID",
    ):
        assert generation_step["env"][secret] == f"${{{{ secrets.{secret} }}}}"
    assert "--channel" in generation_step["run"]
    assert 'if topic:' in generation_step["run"]
    assert "args.append(\"--sample-20s\")" in generation_step["run"]
    assert artifact_step["uses"] == "actions/upload-artifact@v4"
    assert artifact_step["if"] == "always()"
    assert artifact_step["with"]["path"] == "output/shorts_runs/**"
    assert "RCLONE_CONFIG_DATA" not in str(workflow)
    assert "gdrive:" not in str(workflow)


def test_story_board_channel_profile_is_configured_and_isolated():
    config = load_config(Path(__file__).parents[1] / "config.yaml")
    profile = select_channel(config, "story_board")

    assert profile.name == "story_board"
    assert profile.audio_voice == "onyx"
    assert profile.audio_model == "openai/tts-1"
    assert profile.output_dir == Path("output/shorts_runs/story_board")
    assert profile.output_dir != config.channels["new_channel"].output_dir


@pytest.mark.parametrize(
    ("pollinations_voice", "story_voice", "expected_voice"),
    [
        (None, None, "onyx"),
        ("fable", None, "fable"),
        ("nova", "shimmer", "shimmer"),
    ],
)
def test_story_board_audio_voice_defaults_and_environment_overrides(
    tmp_path, monkeypatch, caplog, fake_gemini_sdk,
    pollinations_voice, story_voice, expected_voice,
):
    base_config = load_config(Path(__file__).parents[1] / "config.yaml")
    profiles = dict(base_config.channels)
    profiles["story_board"] = replace(
        profiles["story_board"],
        output_dir=tmp_path / "story_board",
        notifications_enabled=False,
    )
    config = replace(
        base_config,
        default_channel="story_board",
        output_dir=tmp_path,
        channels=profiles,
    )
    monkeypatch.delenv("POLLINATIONS_AUDIO_VOICE", raising=False)
    monkeypatch.delenv("STORY_VOICE", raising=False)
    if pollinations_voice:
        monkeypatch.setenv("POLLINATIONS_AUDIO_VOICE", pollinations_voice)
    if story_voice:
        monkeypatch.setenv("STORY_VOICE", story_voice)
    caplog.set_level(logging.INFO, logger=auto_shorts.__name__)

    result = run_story(
        config,
        channel="story_board",
        topic="The loyal analyst",
        script_only=True,
        force=True,
    )

    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["audio_voice"] == expected_voice
    assert manifest["audio_model"] == "openai/tts-1"
    assert f"narration voice={expected_voice}" in caplog.text
    assert "audio model=openai/tts-1" in caplog.text


def test_select_channel_normalizes_legacy_spacing_case_and_hyphens():
    config = load_config(Path(__file__).parents[1] / "config.yaml")

    assert select_channel(config, "Story board").name == "story_board"
    assert select_channel(config, "STORY-BOARD").name == "story_board"


def test_unknown_channel_error_lists_configured_profiles():
    config = load_config(Path(__file__).parents[1] / "config.yaml")

    with pytest.raises(AutoShortsError) as error:
        select_channel(config, "nonexistent")

    assert "story_board" in str(error.value)
    assert "new_channel" in str(error.value)


def test_sample_20s_generates_comic_script_and_caps_video_to_20_seconds(
    tmp_path, monkeypatch, fake_gemini_sdk
):
    monkeypatch.setenv("POLLINATIONS_API_KEY", "test-key")
    session = FakeSession()
    image_calls = []
    render_args = {}

    class Images:
        def generate(self, prompt, output_path):
            image_calls.append(prompt)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            save_patterned_image(output_path)
            return output_path

    class Voiceover:
        def generate(self, narration, voice, output_path):
            output_path.write_bytes(b"mock-mp3")
            return output_path

    def fake_render(images, story, durations, voice, output, run_dir, config,
                    audio_duration=None, max_seconds=None):
        render_args.update(
            duration=sum(durations), measured=audio_duration, max_seconds=max_seconds
        )
        output.write_bytes(b"mock-mp4")
        return output

    monkeypatch.setattr(
        auto_shorts,
        "probe_duration",
        lambda path, binary: 20.0 if path.name == "final_short.mp4" else 22.0,
    )
    monkeypatch.setattr(auto_shorts, "render_vertical_video", fake_render)

    result = run_story(
        profile_config(tmp_path, notify=False),
        session=session,
        image_generator=Images(),
        voiceover_generator=Voiceover(),
        max_seconds=20,
    )

    prompt = fake_gemini_sdk.models.calls[-1]["contents"]
    config = fake_gemini_sdk.models.calls[-1]["config"]
    assert "45-55 spoken narration words total" in prompt
    assert "Each on-screen caption should be 2-8 words" in prompt
    assert "summarize its own narration beat" in prompt
    assert "2D comic story" in prompt
    assert config.response_schema == GEMINI_STORY_SCHEMA
    assert len(image_calls) == 4
    assert all("2D comic panel" in image_prompt for image_prompt in image_calls)
    assert render_args == {"duration": 20.0, "measured": 22.0, "max_seconds": 20}
    assert result.video_path.name == "final_short.mp4"
