"""Standalone topic and image starter; not imported by the daily trends pipeline."""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import os
import re
import sys
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol
from uuid import uuid4

import requests
import yaml
from dotenv import load_dotenv

from . import slack
from .slack import SlackError

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
log = logging.getLogger(__name__)


class AutoShortsError(RuntimeError):
    """Raised when topic generation or configuration fails."""


class ImageGenerationError(RuntimeError):
    """Raised when Gemini cannot return an image."""


@dataclass(frozen=True)
class AutoShortsConfig:
    enabled: bool = True
    cron: str = "0 4 * * *"
    timezone: str = "Asia/Kolkata"
    notify_topic_first: bool = True
    max_workers: int = 4
    output_dir: Path = Path("output/shorts_runs")
    niche: str = "2BitDefence"
    topic_model: str = "gemini-3.5-flash-lite"
    image_model: str = "gemini-3.5-flash-lite-image"
    slack_webhook_env: str = "SLACK_WEBHOOK_URL"
    image_count: int = 3
    output_path: Path | None = None  # legacy file path; retained for older config files

    @property
    def schedule_cron(self) -> str:
        """Backward-compatible alias for the earlier schedule_cron setting."""
        return self.cron


@dataclass(frozen=True)
class GeneratedTopic:
    topic: str
    image_prompt: str


@dataclass(frozen=True)
class ProcessContext:
    """Inputs available to optional downstream media/assembly stages."""

    run_id: str
    timestamp: str
    topic: GeneratedTopic
    image_paths: tuple[Path, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class AutoShortsResult:
    run_id: str
    topic: GeneratedTopic
    image_paths: tuple[Path, ...]
    manifest_path: Path | None
    warnings: tuple[str, ...]


class ImageGenerator(Protocol):
    """Provider boundary for Gemini or a future image-generation service."""

    def generate(self, prompt: str, output_path: Path) -> Path: ...


class ContinuationStage(Protocol):
    """Extension point for script, voiceover, captions, and video assembly."""

    def proceed(self, context: ProcessContext) -> Path: ...


class SlackNotifier(Protocol):
    def send(self, message: str) -> None: ...


class WebhookSlackNotifier:
    """Slack incoming-webhook adapter used by the scheduled starter."""

    def __init__(self, webhook_url: str, session: requests.Session) -> None:
        self.webhook_url = webhook_url
        self.session = session

    def send(self, message: str) -> None:
        slack.post(self.webhook_url, {"text": message}, self.session)


class ManifestContinuation:
    """Default downstream stage: persist an asset manifest for later media steps."""

    def __init__(self, manifest_path: Path) -> None:
        self.manifest_path = manifest_path

    def proceed(self, context: ProcessContext) -> Path:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest = {
            "run_id": context.run_id,
            "timestamp": context.timestamp,
            "topic": context.topic.topic,
            "image_prompt": context.topic.image_prompt,
            "images": [str(path) for path in context.image_paths],
            "warnings": list(context.warnings),
            "next_steps": ["script", "voiceover", "captions", "video_assembly"],
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return self.manifest_path


def load_config(path: str | Path) -> AutoShortsConfig:
    """Load this standalone tool's small config section."""
    config_path = Path(path)
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise AutoShortsError(f"cannot load config {config_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise AutoShortsError("config file must contain a YAML mapping")
    values = raw.get("auto_shorts") or {}
    if not isinstance(values, dict):
        raise AutoShortsError("auto_shorts config must be a mapping")
    allowed = {
        "enabled", "cron", "timezone", "notify_topic_first", "max_workers", "output_dir",
        "niche", "topic_model", "image_model", "output_path", "schedule_cron",
        "slack_webhook_env", "image_count",
    }
    unknown = set(values) - allowed
    if unknown:
        raise AutoShortsError(f"unknown auto_shorts config key(s): {sorted(unknown)}")
    for key in ("niche", "topic_model", "image_model", "cron", "schedule_cron",
                "timezone", "slack_webhook_env"):
        if key in values and (not isinstance(values[key], str) or not values[key].strip()):
            raise AutoShortsError(f"auto_shorts.{key} must be a non-empty string")
    cron = values.get("cron", values.get("schedule_cron", "0 4 * * *"))
    if len(cron.split()) != 5:
        raise AutoShortsError("auto_shorts.cron must be a five-field cron expression")
    enabled = values.get("enabled", True)
    notify_topic_first = values.get("notify_topic_first", True)
    for key, value in (("enabled", enabled), ("notify_topic_first", notify_topic_first)):
        if not isinstance(value, bool):
            raise AutoShortsError(f"auto_shorts.{key} must be a boolean")
    legacy_output = values.get("output_path")
    if legacy_output is not None and (not isinstance(legacy_output, str) or not legacy_output.strip()):
        raise AutoShortsError("auto_shorts.output_path must be a non-empty path")
    output_dir = values.get("output_dir")
    if output_dir is None:
        output_dir = str(Path(legacy_output).parent) if legacy_output else "output/shorts_runs"
    if not isinstance(output_dir, str) or not output_dir.strip():
        raise AutoShortsError("auto_shorts.output_dir must be a non-empty path")
    image_count = values.get("image_count", 3)
    max_workers = values.get("max_workers", 4)
    if not isinstance(image_count, int) or isinstance(image_count, bool) or image_count < 1:
        raise AutoShortsError("auto_shorts.image_count must be a positive integer")
    if not isinstance(max_workers, int) or isinstance(max_workers, bool) or max_workers < 1:
        raise AutoShortsError("auto_shorts.max_workers must be a positive integer")
    return AutoShortsConfig(
        enabled=enabled,
        cron=cron,
        timezone=values.get("timezone", "Asia/Kolkata"),
        notify_topic_first=notify_topic_first,
        max_workers=max_workers,
        output_dir=Path(output_dir),
        niche=values.get("niche", "2BitDefence"),
        topic_model=values.get("topic_model", "gemini-3.5-flash-lite"),
        image_model=values.get("image_model", "gemini-3.5-flash-lite-image"),
        slack_webhook_env=values.get("slack_webhook_env", "SLACK_WEBHOOK_URL"),
        image_count=image_count,
        output_path=Path(legacy_output) if legacy_output else None,
    )


def _post_gemini(session: requests.Session, api_key: str, model: str, payload: dict):
    return session.post(
        GEMINI_URL.format(model=model),
        headers={"x-goog-api-key": api_key},
        json=payload,
        timeout=90,
    )


def generate_topic(api_key: str, model: str, niche: str,
                   session: requests.Session) -> GeneratedTopic:
    """Ask Gemini for one focused topic and one concise, safe editorial image prompt."""
    prompt = (
        f"Choose exactly one compelling topic for the {niche} YouTube channel, focused on "
        "defense news, military technology, or geopolitics. Keep it specific (a named platform, "
        "system, defense deal/test, or regional flashpoint), avoid inventing breaking-news claims, "
        "and return JSON with exactly two string fields: topic and image_prompt. The image_prompt "
        "must be concise, editorial, non-graphic, and suitable for an illustrative news thumbnail."
    )
    try:
        response = _post_gemini(session, api_key, model, {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.6},
        })
    except requests.RequestException as exc:
        raise AutoShortsError(f"Gemini topic request failed: {type(exc).__name__}") from exc
    if response.status_code != 200:
        print(f"Gemini topic request failed (HTTP {response.status_code}): {response.text[:200]}", file=sys.stderr)
        raise AutoShortsError(f"Gemini topic request failed (HTTP {response.status_code})")
    try:
        data = response.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
        result = json.loads(text)
        topic, image_prompt = result["topic"], result["image_prompt"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise AutoShortsError("Gemini returned an invalid topic response; expected topic and image_prompt") from None
    if not isinstance(topic, str) or not topic.strip():
        raise AutoShortsError("Gemini returned an empty topic")
    if not isinstance(image_prompt, str) or not image_prompt.strip():
        raise AutoShortsError("Gemini returned an empty image_prompt")
    return GeneratedTopic(topic.strip(), image_prompt.strip())


class GeminiImageGenerator:
    """Gemini implementation of the replaceable image-provider interface."""

    _EXTENSIONS = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}

    def __init__(self, api_key: str, model: str,
                 session: requests.Session | None = None) -> None:
        self.api_key = api_key
        self.model = model
        self._session_override = session
        self._thread_local = threading.local()

    def _session(self) -> requests.Session:
        if self._session_override is not None:
            return self._session_override
        session = getattr(self._thread_local, "session", None)
        if session is None:
            session = requests.Session()
            self._thread_local.session = session
        return session

    def generate(self, prompt: str, output_path: Path) -> Path:
        try:
            response = _post_gemini(self._session(), self.api_key, self.model, {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseModalities": ["IMAGE"]},
            })
        except requests.RequestException as exc:
            raise ImageGenerationError(
                f"Gemini image request failed ({type(exc).__name__}). The topic and prompt are still "
                "available; retry later or use another image provider."
            ) from exc

        if response.status_code != 200:
            if response.status_code == 429:
                reason = "Gemini image quota/rate limit reached"
            elif response.status_code in {400, 403, 404}:
                reason = "Gemini image model is unavailable for this request or API tier"
            else:
                reason = f"Gemini image request failed (HTTP {response.status_code})"
            raise ImageGenerationError(
                f"{reason}. The topic and prompt are still available; retry later, check model access, "
                "or use another image provider."
            )

        try:
            data = response.json()
            candidates = data.get("candidates", [])
            image_data = next(
                part["inlineData"]
                for candidate in candidates
                for part in candidate.get("content", {}).get("parts", [])
                if isinstance(part.get("inlineData"), dict) and part["inlineData"].get("data")
            )
            image_bytes = base64.b64decode(image_data["data"], validate=True)
        except (ValueError, KeyError, TypeError, AttributeError, StopIteration):
            raise ImageGenerationError(
                "Gemini returned no usable image (the model may be unavailable, quota-limited, or "
                "blocked by safety filters). The topic and prompt are still available; try another "
                "image provider or revise the prompt."
            ) from None

        mime_type = image_data.get("mimeType", "image/png")
        extension = self._EXTENSIONS.get(mime_type)
        if not extension:
            raise ImageGenerationError(f"Gemini returned an unsupported image type: {mime_type}")
        saved_path = output_path if output_path.suffix.lower() == extension else output_path.with_suffix(extension)
        try:
            saved_path.parent.mkdir(parents=True, exist_ok=True)
            saved_path.write_bytes(image_bytes)
        except OSError as exc:
            raise ImageGenerationError(f"cannot save generated image to {saved_path}: {exc}") from exc
        return saved_path


def _image_path(config: AutoShortsConfig, index: int) -> Path:
    filename = config.output_path.name if config.output_path else "topic_image.png"
    base_path = config.output_dir / filename
    return base_path.with_name(f"{base_path.stem}_{index:02d}{base_path.suffix or '.png'}")


def _generate_images(topic: GeneratedTopic, config: AutoShortsConfig, generator: ImageGenerator
                     ) -> tuple[list[Path], list[str]]:
    """Generate all requested images concurrently, retaining successful results."""
    completed: dict[int, Path] = {}
    warnings: list[str] = []
    with ThreadPoolExecutor(max_workers=min(config.max_workers, config.image_count)) as executor:
        futures = {
            executor.submit(
                generator.generate,
                topic.image_prompt,
                _image_path(config, index),
            ): index
            for index in range(1, config.image_count + 1)
        }
        for future in as_completed(futures):
            index = futures[future]
            try:
                completed[index] = future.result()
            except Exception as exc:  # each image is independent; keep processing the others
                warnings.append(f"Image {index} failed: {exc}")
    return [completed[index] for index in sorted(completed)], warnings


def run(config: AutoShortsConfig, session: requests.Session | None = None,
        image_generator: ImageGenerator | None = None,
        notifier: SlackNotifier | None = None,
        continuation: ContinuationStage | None = None,
        force: bool = False) -> AutoShortsResult | None:
    """Select and notify a topic, generate images concurrently, then continue downstream."""
    if not config.enabled and not force:
        log.info("auto_shorts is disabled in config.yaml; exiting without calling media APIs")
        return None
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise AutoShortsError("GEMINI_API_KEY is not set")
    session = session or requests.Session()
    webhook_url = os.environ.get(config.slack_webhook_env, "").strip()
    if notifier is None and not webhook_url:
        raise AutoShortsError(f"{config.slack_webhook_env} is not set")

    topic = generate_topic(api_key, config.topic_model, config.niche, session)
    run_id = uuid4().hex
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"Run ID: {run_id}")
    print(f"Topic: {topic.topic}")
    print(f"Image prompt: {topic.image_prompt}")
    notifier = notifier or WebhookSlackNotifier(webhook_url, session)
    if config.notify_topic_first:
        notifier.send(
            f":movie_camera: auto_shorts started\n*Run:* `{slack.esc(run_id)}`\n"
            f"*Time:* {slack.esc(timestamp)}\n*Topic:* {slack.esc(topic.topic)}"
        )

    generator = image_generator or GeminiImageGenerator(api_key, config.image_model)
    image_paths, warnings = _generate_images(topic, config, generator)
    for warning in warnings:
        print(f"Warning: {warning}")
    continuation = continuation or ManifestContinuation(
        config.output_dir / "asset_manifest.json"
    )
    context = ProcessContext(
        run_id=run_id,
        timestamp=timestamp,
        topic=topic,
        image_paths=tuple(image_paths),
        warnings=tuple(warnings),
    )
    manifest_path: Path | None = None
    try:
        manifest_path = continuation.proceed(context)
    except Exception as exc:
        warnings.append(f"Downstream continuation failed: {exc}")

    status = "completed" if not warnings else "completed with warnings"
    images_text = ", ".join(str(path) for path in image_paths) or "none"
    warnings_text = "\n".join(f"• {slack.esc(warning)}" for warning in warnings) or "None"
    manifest_text = str(manifest_path) if manifest_path else "not created"
    notifier.send(
        f":white_check_mark: auto_shorts {status}\n*Run:* `{slack.esc(run_id)}`\n"
        f"*Topic:* {slack.esc(topic.topic)}\n*Images:* {slack.esc(images_text)}\n"
        f"*Manifest:* {slack.esc(manifest_text)}\n*Warnings/errors:*\n{warnings_text}"
    )
    for image_path in image_paths:
        print(f"Image saved to: {image_path}")
    print(f"Manifest saved to: {manifest_text}")
    return AutoShortsResult(run_id, topic, tuple(image_paths), manifest_path, tuple(warnings))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate 2BitDefence assets using auto_shorts settings from config.yaml"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--force", action="store_true", help="run even when auto_shorts.enabled is false")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        env_path = Path(args.config).expanduser().resolve().parent / ".env"
        load_dotenv(env_path, override=False)
        result = run(load_config(args.config), force=args.force)
    except AutoShortsError as exc:
        print(f"auto_shorts: {exc}", file=sys.stderr)
        return 1
    except SlackError as exc:
        print(f"auto_shorts Slack notification failed: {exc}", file=sys.stderr)
        return 1
    return 1 if result and result.warnings else 0


if __name__ == "__main__":
    raise SystemExit(main())
