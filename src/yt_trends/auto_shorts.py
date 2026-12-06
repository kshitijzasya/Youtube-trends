"""Standalone, profile-isolated story video generator, separate from daily trends."""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import sys
import threading
import subprocess
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Protocol
from urllib.parse import quote
from uuid import uuid4

import httplib2
import requests
import yaml
from dotenv import load_dotenv
from google.auth.exceptions import GoogleAuthError
from google.oauth2.credentials import Credentials as OAuthCredentials
from googleapiclient.discovery import build
from googleapiclient.errors import Error as GoogleApiError
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageStat

from . import slack
from .llm import FallbackLlm, LlmError, build_gemini_llm

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
log = logging.getLogger(__name__)


class AutoShortsError(RuntimeError):
    """Raised when topic generation or configuration fails."""


class ImageGenerationError(RuntimeError):
    """Raised when an image provider cannot return a usable image."""

    def __init__(
        self, message: str, *, status_code: int | None = None, retryable: bool | None = None
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = (
            retryable
            if retryable is not None
            else status_code is None or status_code == 429 or status_code >= 500
        )


class SceneImageGenerationError(AutoShortsError):
    """Raised when one or more requested scene images are unusable."""

    def __init__(self, failures: list[tuple[int, str, str]]) -> None:
        self.failures = tuple(failures)
        details = "; ".join(
            f"scene {index} ({beat}): {message}" for index, beat, message in failures
        )
        super().__init__(f"scene image generation failed: {details}")


class GoogleDriveUploadError(AutoShortsError):
    """Raised by an optional Google Drive upload adapter."""


@dataclass(frozen=True)
class ChannelProfile:
    """Independent creative, voice, notification, and storage settings for one channel."""

    name: str
    niche: str
    story_style: str
    character_style_anchor: str
    output_dir: Path
    gemini_model: str = "gemini-4-hydrogen"
    image_model: str = "flux"
    audio_voice: str = "nova"
    audio_model: str = "openai/tts-1"
    max_images_per_run: int = 4
    elevenlabs_voice_id: str = ""
    notifications_enabled: bool = False
    slack_webhook_env: str | None = None
    upload: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class AutoShortsConfig:
    enabled: bool = True
    cron: str = "0 4 * * *"
    timezone: str = "Asia/Kolkata"
    notify_topic_first: bool = True
    max_workers: int = 4
    output_dir: Path = Path("output/shorts_runs")
    niche: str = "original short-form stories"
    gemini_api_key_env: str = "GEMINI_API_KEY"
    gemini_model: str = "gemini-4-hydrogen"
    gemini_fallback_models: tuple[str, ...] = ("gemini-3.8-flash", "gemini-3.5-flash-lite")
    topic_model: str = "gemini-4-hydrogen"
    image_model: str = "gemini-3.5-flash-lite-image"
    slack_webhook_env: str = "SLACK_WEBHOOK_URL"
    image_count: int = 3
    output_path: Path | None = None  # legacy file path; retained for older config files
    default_channel: str = "default"
    channels: Mapping[str, ChannelProfile] | None = None
    elevenlabs_api_key_env: str = "ELEVENLABS_API_KEY"
    elevenlabs_model: str = "eleven_multilingual_v2"
    ffmpeg_binary: str = "ffmpeg"
    ffprobe_binary: str = "ffprobe"
    video_width: int = 1080
    video_height: int = 1920
    fps: int = 30
    pollinations_base_url: str = "https://gen.pollinations.ai"
    pollinations_api_key_env: str = "POLLINATIONS_API_KEY"
    pollinations_image_model: str = "flux"
    pollinations_audio_model: str = "openai/tts-1"
    pollinations_audio_voice: str = "nova"
    max_images_per_run: int = 4
    request_timeout: int = 120

    @property
    def schedule_cron(self) -> str:
        """Backward-compatible alias for the earlier schedule_cron setting."""
        return self.cron


@dataclass(frozen=True)
class GeneratedTopic:
    topic: str
    image_prompt: str


@dataclass(frozen=True)
class StoryScene:
    beat: str
    narration: str
    overlay_text: str
    scene_prompt: str

    @property
    def caption_text(self) -> str:
        return self.overlay_text

    @property
    def visual_prompt(self) -> str:
        return self.scene_prompt


@dataclass(frozen=True)
class StoryScript:
    title: str
    scenes: tuple[StoryScene, ...]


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


@dataclass(frozen=True)
class StoryRunResult:
    run_id: str
    channel: str
    story: StoryScript
    run_dir: Path
    video_path: Path | None
    voiceover_path: Path | None
    manifest_path: Path
    warnings: tuple[str, ...]


class ImageGenerator(Protocol):
    """Provider boundary for Gemini or a future image-generation service."""

    def generate(self, prompt: str, output_path: Path) -> Path: ...


class ContinuationStage(Protocol):
    """Extension point for script, voiceover, captions, and video assembly."""

    def proceed(self, context: ProcessContext) -> Path: ...


class SlackNotifier(Protocol):
    def send(self, message: str) -> None: ...


class GoogleDriveUploadHook(Protocol):
    """Extension point for an optional Google Drive video uploader."""

    def upload(
        self,
        file_path: Path,
        client_id: str,
        client_secret: str,
        refresh_token: str,
        folder_id: str,
        filename: str,
    ) -> str: ...


class GoogleDriveUploader:
    """Uploads one MP4 into a configured Google Drive folder."""

    _SCOPES = ["https://www.googleapis.com/auth/drive.file"]

    def upload(
        self,
        file_path: Path,
        client_id: str,
        client_secret: str,
        refresh_token: str,
        folder_id: str,
        filename: str,
    ) -> str:
        try:
            credentials = OAuthCredentials(
                token=None,
                refresh_token=refresh_token,
                token_uri="https://oauth2.googleapis.com/token",
                client_id=client_id,
                client_secret=client_secret,
                scopes=self._SCOPES,
            )
            drive = build("drive", "v3", credentials=credentials, cache_discovery=False)
            media = MediaFileUpload(str(file_path), mimetype="video/mp4", resumable=True)
            uploaded_file = drive.files().create(
                body={"name": filename, "parents": [folder_id]},
                media_body=media,
                fields="id",
            ).execute()
            file_id = uploaded_file.get("id") if isinstance(uploaded_file, dict) else None
            if not isinstance(file_id, str) or not file_id.strip():
                raise GoogleDriveUploadError(
                    "Google Drive API response did not include a file ID"
                )
            return file_id.strip()
        except GoogleDriveUploadError:
            raise
        except HttpError as exc:
            status = getattr(getattr(exc, "resp", None), "status", "unknown")
            raise GoogleDriveUploadError(
                f"Google Drive API returned HTTP {status}"
            ) from exc
        except (
            GoogleApiError,
            GoogleAuthError,
            httplib2.HttpLib2Error,
            OSError,
            ValueError,
        ) as exc:
            raise GoogleDriveUploadError(
                f"Google Drive upload failed ({type(exc).__name__}): {exc}"
            ) from exc


class WebhookSlackNotifier:
    """Slack incoming-webhook adapter used by the scheduled starter."""

    def __init__(self, webhook_url: str, session: requests.Session) -> None:
        self.webhook_url = webhook_url
        self.session = session

    def send(self, message: str) -> None:
        slack.post(self.webhook_url, {"text": message}, self.session)


class SlackFileUploader:
    """Share a generated video using Slack's external file upload API."""

    API_BASE = "https://slack.com/api"

    def __init__(
        self, bot_token: str, channel_id: str, session: requests.Session, timeout: int = 120
    ) -> None:
        self.bot_token = bot_token
        self.channel_id = channel_id
        self.session = session
        self.timeout = timeout

    def _api_post(self, method: str, *, data: dict | None = None,
                  json_payload: dict | None = None) -> dict:
        try:
            response = self.session.post(
                f"{self.API_BASE}/{method}",
                headers={"Authorization": f"Bearer {self.bot_token}"},
                data=data,
                json=json_payload,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise AutoShortsError(
                f"Slack {method} request failed: {type(exc).__name__}"
            ) from None
        if response.status_code != 200:
            raise AutoShortsError(f"Slack {method} failed (HTTP {response.status_code})")
        try:
            result = response.json()
        except ValueError:
            raise AutoShortsError(f"Slack {method} returned invalid JSON") from None
        if not isinstance(result, dict) or result.get("ok") is not True:
            error = result.get("error", "unexpected response") if isinstance(result, dict) else "unexpected response"
            raise AutoShortsError(f"Slack {method} failed: {error}")
        return result

    def send_message(self, message: str) -> None:
        self._api_post(
            "chat.postMessage",
            json_payload={"channel": self.channel_id, "text": message},
        )

    def upload(self, file_path: Path, title: str, initial_comment: str) -> None:
        try:
            file_size = file_path.stat().st_size
        except OSError as exc:
            raise AutoShortsError(f"cannot read generated video {file_path}: {exc}") from exc
        if file_size <= 0:
            raise AutoShortsError(f"generated video is empty: {file_path}")

        upload = self._api_post(
            "files.getUploadURLExternal",
            data={"filename": file_path.name, "length": str(file_size)},
        )
        upload_url = upload.get("upload_url")
        file_id = upload.get("file_id")
        if not isinstance(upload_url, str) or not upload_url or not isinstance(file_id, str) or not file_id:
            raise AutoShortsError("Slack upload service returned no upload URL or file ID")
        try:
            with file_path.open("rb") as file_stream:
                response = self.session.post(
                    upload_url,
                    data=file_stream,
                    headers={"Content-Type": "application/octet-stream"},
                    timeout=self.timeout,
                )
        except (OSError, requests.RequestException) as exc:
            raise AutoShortsError(
                f"Slack video transfer failed: {type(exc).__name__}"
            ) from None
        if response.status_code != 200:
            raise AutoShortsError(f"Slack video transfer failed (HTTP {response.status_code})")

        self._api_post(
            "files.completeUploadExternal",
            json_payload={
                "files": [{"id": file_id, "title": title}],
                "channel_id": self.channel_id,
                "initial_comment": initial_comment,
            },
        )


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
    """Load standalone generator settings and isolated channel profiles."""
    config_path = Path(path)
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise AutoShortsError(f"cannot load config {config_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise AutoShortsError("config file must contain a YAML mapping")
    pollinations = raw.get("pollinations") or {}
    if not isinstance(pollinations, dict):
        raise AutoShortsError("pollinations config must be a mapping")
    allowed_pollinations_keys = {
        "base_url", "image_model", "audio_model", "audio_voice",
        "max_images_per_run", "api_key_env", "request_timeout",
    }
    unknown_pollinations_keys = set(pollinations) - allowed_pollinations_keys
    if unknown_pollinations_keys:
        raise AutoShortsError(
            f"unknown pollinations config key(s): {sorted(unknown_pollinations_keys)}"
        )
    for key in ("base_url", "image_model", "audio_model", "audio_voice", "api_key_env"):
        if key in pollinations and (
            not isinstance(pollinations[key], str) or not pollinations[key].strip()
        ):
            raise AutoShortsError(f"pollinations.{key} must be a non-empty string")
    base_url = pollinations.get("base_url", "https://gen.pollinations.ai").rstrip("/")
    if not base_url.startswith(("https://", "http://")):
        raise AutoShortsError("pollinations.base_url must use http:// or https://")
    image_model = pollinations.get("image_model", "flux")
    audio_model = pollinations.get("audio_model", "openai/tts-1")
    audio_voice = pollinations.get("audio_voice", "nova")
    pollinations_api_key_env = pollinations.get("api_key_env", "POLLINATIONS_API_KEY")
    max_images_per_run = pollinations.get("max_images_per_run", 4)
    if (
        not isinstance(max_images_per_run, int)
        or isinstance(max_images_per_run, bool)
        or max_images_per_run < 1
    ):
        raise AutoShortsError("pollinations.max_images_per_run must be a positive integer")
    request_timeout = pollinations.get("request_timeout", 120)
    if not isinstance(request_timeout, int) or isinstance(request_timeout, bool) or request_timeout < 1:
        raise AutoShortsError("pollinations.request_timeout must be a positive integer")
    # Pollinations' /audio route uses "nova" as a voice, while its model defaults to OpenAI TTS.
    if audio_model.lower() in {"alloy", "echo", "fable", "onyx", "nova", "shimmer"}:
        audio_voice = audio_model
        audio_model = "openai/tts-1"

    values = raw.get("auto_shorts") or {}
    if not isinstance(values, dict):
        raise AutoShortsError("auto_shorts config must be a mapping")
    allowed = {
        "enabled", "cron", "timezone", "notify_topic_first", "max_workers", "output_dir",
        "niche", "topic_model", "image_model", "output_path", "schedule_cron",
        "slack_webhook_env", "image_count", "default_channel", "channels",
        "elevenlabs_api_key_env", "elevenlabs_model", "ffmpeg_binary", "ffprobe_binary",
        "video_width", "video_height", "fps", "story_style", "character_style_anchor",
        "elevenlabs_voice_id", "gemini_api_key_env", "gemini_model",
        "gemini_fallback_models",
    }
    unknown = set(values) - allowed
    if unknown:
        raise AutoShortsError(f"unknown auto_shorts config key(s): {sorted(unknown)}")
    for key in (
        "niche", "topic_model", "image_model", "cron", "schedule_cron",
        "timezone", "slack_webhook_env", "gemini_api_key_env", "gemini_model",
    ):
        if key in values and (not isinstance(values[key], str) or not values[key].strip()):
            raise AutoShortsError(f"auto_shorts.{key} must be a non-empty string")
    gemini_model = values.get("gemini_model", values.get("topic_model", "gemini-4-hydrogen"))
    fallback_models_raw = values.get(
        "gemini_fallback_models", ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    )
    if (
        not isinstance(fallback_models_raw, (list, tuple))
        or any(not isinstance(model, str) or not model.strip() for model in fallback_models_raw)
    ):
        raise AutoShortsError("auto_shorts.gemini_fallback_models must be a list of model names")
    gemini_fallback_models = tuple(dict.fromkeys(model.strip() for model in fallback_models_raw))
    gemini_api_key_env = values.get("gemini_api_key_env", "GEMINI_API_KEY")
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
    webhook_env = values.get("slack_webhook_env", "SLACK_WEBHOOK_URL")
    profiles_raw = values.get("channels")
    if profiles_raw is None:
        profiles_raw = {
            values.get("default_channel", "default"): {
                "niche": values.get("niche", "original short-form stories"),
                "story_style": values.get("story_style", "Cinematic, concise, emotionally grounded."),
                "character_style_anchor": values.get(
                    "character_style_anchor",
                    "Use original characters and keep their appearance consistent in every scene.",
                ),
                "elevenlabs_voice_id": values.get(
                    "elevenlabs_voice_id", "configure-an-elevenlabs-voice-id"
                ),
                "gemini_model": gemini_model,
                "image_model": image_model,
                "audio_voice": audio_voice,
                "audio_model": audio_model,
                "max_images_per_run": max_images_per_run,
                "output_dir": output_dir,
                "notifications": {
                    "enabled": notify_topic_first,
                    "slack_webhook_env": webhook_env,
                },
            }
        }
    if not isinstance(profiles_raw, dict) or not profiles_raw:
        raise AutoShortsError("auto_shorts.channels must be a non-empty mapping")

    profiles: dict[str, ChannelProfile] = {}
    for name, profile_raw in profiles_raw.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(profile_raw, dict):
            raise AutoShortsError("each auto_shorts.channels entry must have a name and mapping")
        allowed_profile_keys = {
            "niche", "story_style", "character_style_anchor", "elevenlabs_voice_id",
            "output_dir", "notifications", "upload", "text_model", "image_model",
            "audio_voice", "audio_model", "max_images_per_run", "gemini_model",
        }
        unknown_profile_keys = set(profile_raw) - allowed_profile_keys
        if unknown_profile_keys:
            raise AutoShortsError(
                f"auto_shorts.channels.{name}: unknown key(s) {sorted(unknown_profile_keys)}"
            )
        default_fields = {
            "gemini_model": gemini_model,
            "text_model": gemini_model,
            "image_model": image_model,
            "audio_voice": audio_voice,
            "audio_model": audio_model,
        }
        for field_name in (
            "niche", "story_style", "character_style_anchor", "output_dir",
            "gemini_model", "text_model", "image_model", "audio_voice", "audio_model",
        ):
            field_value = profile_raw.get(field_name, default_fields.get(field_name))
            if not isinstance(field_value, str) or not field_value.strip():
                raise AutoShortsError(
                    f"auto_shorts.channels.{name}.{field_name} must be a non-empty string"
                )
        profile_max_images = profile_raw.get("max_images_per_run", max_images_per_run)
        if (
            not isinstance(profile_max_images, int)
            or isinstance(profile_max_images, bool)
            or profile_max_images < 1
        ):
            raise AutoShortsError(
                f"auto_shorts.channels.{name}.max_images_per_run must be a positive integer"
            )
        profile_audio_model = profile_raw.get("audio_model", audio_model).strip()
        profile_audio_voice = profile_raw.get("audio_voice", audio_voice).strip()
        if (
            profile_audio_model.lower()
            in {"alloy", "echo", "fable", "onyx", "nova", "shimmer"}
        ):
            if "audio_voice" not in profile_raw:
                profile_audio_voice = profile_audio_model
            profile_audio_model = "openai/tts-1"
        notifications = profile_raw.get("notifications") or {}
        upload = profile_raw.get("upload") or {}
        if not isinstance(notifications, dict) or not isinstance(upload, dict):
            raise AutoShortsError(
                f"auto_shorts.channels.{name}: notifications and upload must be mappings"
            )
        allowed_upload_keys = {"enabled", "bot_token_env", "channel_id_env"}
        unknown_upload_keys = set(upload) - allowed_upload_keys
        if unknown_upload_keys:
            raise AutoShortsError(
                f"auto_shorts.channels.{name}.upload: unknown key(s) {sorted(unknown_upload_keys)}"
            )
        upload_enabled = upload.get("enabled", False)
        if not isinstance(upload_enabled, bool):
            raise AutoShortsError(
                f"auto_shorts.channels.{name}.upload.enabled must be a boolean"
            )
        for field_name in ("bot_token_env", "channel_id_env"):
            field_value = upload.get(field_name)
            if field_value is not None and (
                not isinstance(field_value, str) or not field_value.strip()
            ):
                raise AutoShortsError(
                    f"auto_shorts.channels.{name}.upload.{field_name} must be a non-empty string"
                )
        notification_enabled = notifications.get("enabled", False)
        if not isinstance(notification_enabled, bool):
            raise AutoShortsError(
                f"auto_shorts.channels.{name}.notifications.enabled must be a boolean"
            )
        profile_webhook_env = notifications.get("slack_webhook_env")
        if profile_webhook_env is not None and (
            not isinstance(profile_webhook_env, str) or not profile_webhook_env.strip()
        ):
            raise AutoShortsError(
                f"auto_shorts.channels.{name}.notifications.slack_webhook_env must be non-empty"
            )
        profiles[name] = ChannelProfile(
            name=name,
            niche=profile_raw["niche"].strip(),
            story_style=profile_raw["story_style"].strip(),
            character_style_anchor=profile_raw["character_style_anchor"].strip(),
            output_dir=Path(profile_raw["output_dir"]),
            gemini_model=profile_raw.get(
                "gemini_model", profile_raw.get("text_model", gemini_model)
            ).strip(),
            image_model=profile_raw.get("image_model", image_model).strip(),
            audio_voice=profile_audio_voice,
            audio_model=profile_audio_model,
            max_images_per_run=profile_max_images,
            elevenlabs_voice_id=profile_raw.get("elevenlabs_voice_id", ""),
            notifications_enabled=notification_enabled,
            slack_webhook_env=profile_webhook_env,
            upload=dict(upload),
        )
    output_dirs = [profile.output_dir.resolve() for profile in profiles.values()]
    if len(output_dirs) != len(set(output_dirs)):
        raise AutoShortsError("each auto_shorts channel profile must use a distinct output_dir")
    for index, output_dir_path in enumerate(output_dirs):
        for other_path in output_dirs[index + 1:]:
            if output_dir_path in other_path.parents or other_path in output_dir_path.parents:
                raise AutoShortsError("channel output directories must not overlap")
    default_channel = values.get("default_channel", next(iter(profiles)))
    if default_channel not in profiles:
        raise AutoShortsError(
            f"auto_shorts.default_channel {default_channel!r} is not defined in channels"
        )
    for binary_key in ("elevenlabs_api_key_env", "elevenlabs_model", "ffmpeg_binary", "ffprobe_binary"):
        if binary_key in values and (
            not isinstance(values[binary_key], str) or not values[binary_key].strip()
        ):
            raise AutoShortsError(f"auto_shorts.{binary_key} must be a non-empty string")
    video_width = values.get("video_width", 1080)
    video_height = values.get("video_height", 1920)
    fps = values.get("fps", 30)
    for key, value in (("video_width", video_width), ("video_height", video_height), ("fps", fps)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise AutoShortsError(f"auto_shorts.{key} must be a positive integer")

    return AutoShortsConfig(
        enabled=enabled,
        cron=cron,
        timezone=values.get("timezone", "Asia/Kolkata"),
        notify_topic_first=notify_topic_first,
        max_workers=max_workers,
        output_dir=Path(output_dir),
        niche=profiles[default_channel].niche,
        gemini_api_key_env=gemini_api_key_env,
        gemini_model=gemini_model,
        gemini_fallback_models=gemini_fallback_models,
        topic_model=values.get("topic_model", gemini_model),
        image_model=values.get("image_model", "gemini-3.5-flash-lite-image"),
        slack_webhook_env=values.get("slack_webhook_env", "SLACK_WEBHOOK_URL"),
        image_count=image_count,
        output_path=Path(legacy_output) if legacy_output else None,
        default_channel=default_channel,
        channels=profiles,
        elevenlabs_api_key_env=values.get("elevenlabs_api_key_env", "ELEVENLABS_API_KEY"),
        elevenlabs_model=values.get("elevenlabs_model", "eleven_multilingual_v2"),
        ffmpeg_binary=values.get("ffmpeg_binary", "ffmpeg"),
        ffprobe_binary=values.get("ffprobe_binary", "ffprobe"),
        video_width=video_width,
        video_height=video_height,
        fps=fps,
        pollinations_base_url=base_url,
        pollinations_api_key_env=pollinations_api_key_env,
        pollinations_image_model=image_model,
        pollinations_audio_model=audio_model,
        pollinations_audio_voice=audio_voice,
        max_images_per_run=max_images_per_run,
        request_timeout=request_timeout,
    )


def _post_gemini(session: requests.Session, api_key: str, model: str, payload: dict):
    return session.post(
        GEMINI_URL.format(model=model),
        headers={"x-goog-api-key": api_key},
        json=payload,
        timeout=90,
    )


def _sanitize_pollinations_prompt(prompt: str, *, max_length: int = 700) -> str:
    normalized = unicodedata.normalize("NFKC", prompt)
    safe_chars = []
    for char in normalized:
        if unicodedata.category(char).startswith("C"):
            safe_chars.append(" ")
        elif char.isalnum() or char in " ,.-'()":
            safe_chars.append(char)
        else:
            safe_chars.append(" ")
    return " ".join("".join(safe_chars).split())[:max_length].rstrip()


def _response_snippet(response: requests.Response, max_length: int = 300) -> str:
    text = getattr(response, "text", "")
    if not isinstance(text, str) or not text:
        content = getattr(response, "content", b"")
        text = content.decode("utf-8", errors="replace") if isinstance(content, bytes) else ""
    text = "".join(
        " " if unicodedata.category(char).startswith("C") else char for char in text
    )
    text = " ".join(text.split())
    return text[:max_length] or "<empty response>"


class PollinationsClient:
    """Pollinations adapter restricted to image and voiceover media endpoints."""

    def __init__(self, base_url: str, api_key: str, session: requests.Session,
                 timeout: int = 120) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.session = session
        self.timeout = timeout

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def generate_image(self, prompt: str, model: str, width: int, height: int,
                       seed: int) -> bytes:
        prompt = _sanitize_pollinations_prompt(prompt)
        if not prompt:
            raise ImageGenerationError(
                "Pollinations image prompt is empty after sanitization", retryable=False
            )
        if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9._/-]+", model):
            raise ImageGenerationError("Pollinations image model is invalid", retryable=False)
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in (width, height)
        ):
            raise ImageGenerationError(
                "Pollinations image dimensions must be positive integers", retryable=False
            )
        if isinstance(seed, bool):
            raise ImageGenerationError(
                "Pollinations image seed must be an integer", retryable=False
            )
        try:
            seed = int(seed) % 2_147_483_648
        except (TypeError, ValueError, OverflowError) as exc:
            raise ImageGenerationError(
                "Pollinations image seed must be an integer", retryable=False
            ) from exc
        url = f"{self.base_url}/image/{quote(prompt, safe='')}"
        try:
            response = self.session.get(
                url,
                headers=self.headers,
                params={"model": model, "width": width, "height": height, "seed": seed},
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise ImageGenerationError(
                f"Pollinations image request failed: {type(exc).__name__}"
            ) from exc
        if response.status_code != 200 or not response.content:
            snippet = _response_snippet(response)
            retryable = (
                response.status_code == 429
                or response.status_code >= 500
                or response.status_code == 200
            )
            if response.status_code == 400:
                log.error(
                    "Pollinations image request failed (HTTP 400), response: %s", snippet
                )
            raise ImageGenerationError(
                f"Pollinations image request failed (HTTP {response.status_code}): {snippet}",
                status_code=response.status_code,
                retryable=retryable,
            )
        return response.content

    def generate_audio(self, text: str, model: str, voice: str) -> bytes:
        url = f"{self.base_url}/audio/{quote(text, safe='')}"
        try:
            response = self.session.get(
                url,
                headers=self.headers,
                params={"model": model, "voice": voice},
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise AutoShortsError(
                f"Pollinations voiceover request failed: {type(exc).__name__}"
            ) from exc
        if response.status_code != 200 or not response.content:
            raise AutoShortsError(
                f"Pollinations voiceover request failed (HTTP {response.status_code})"
            )
        content_type = response.headers.get("Content-Type", "").lower()
        if content_type.startswith(("application/json", "text/")):
            raise AutoShortsError("Pollinations voiceover endpoint returned an error body, not audio")
        return response.content


class PollinationsImageGenerator:
    """Image provider that validates and normalizes Pollinations output before caching it."""

    _MAX_ATTEMPTS = 3

    def __init__(self, client: PollinationsClient, model: str, width: int,
                 height: int) -> None:
        self.client = client
        self.model = model
        self.width = width
        self.height = height

    def generate(self, prompt: str, output_path: Path) -> Path:
        prompt = _sanitize_pollinations_prompt(prompt)
        if not prompt:
            raise ImageGenerationError(
                "Pollinations image prompt is empty after sanitization", retryable=False
            )
        seed = int.from_bytes(
            hashlib.sha256(str(output_path).encode()).digest()[:4], "big"
        ) & 0x7FFFFFFF
        for attempt in range(1, self._MAX_ATTEMPTS + 1):
            try:
                image_bytes = self.client.generate_image(
                    prompt, self.model, self.width, self.height, seed=seed
                )
                try:
                    with Image.open(io.BytesIO(image_bytes)) as source:
                        image = ImageOps.fit(
                            source.convert("RGB"),
                            (self.width, self.height),
                            method=Image.Resampling.LANCZOS,
                        )
                except (OSError, ValueError) as exc:
                    raise ImageGenerationError(
                        "Pollinations returned invalid image data"
                    ) from exc

                output_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    image.save(output_path, format="PNG", optimize=True)
                except OSError as exc:
                    raise ImageGenerationError(
                        f"could not save Pollinations image to {output_path}"
                    ) from exc
                if not _valid_cached_image(output_path):
                    raise ImageGenerationError(
                        "Pollinations returned a blank or flat image"
                    )
                return output_path
            except ImageGenerationError as exc:
                if attempt >= self._MAX_ATTEMPTS or not exc.retryable:
                    raise
                delay = min(0.25 * attempt, 1.0)
                log.warning(
                    "Pollinations image attempt %s/%s failed; retrying in %.2fs: %s",
                    attempt,
                    self._MAX_ATTEMPTS,
                    delay,
                    exc,
                )
                time.sleep(delay)
        raise ImageGenerationError("Pollinations image generation exhausted retries")


def generate_topic(client: FallbackLlm, niche: str) -> GeneratedTopic:
    """Ask Gemini for one story idea and a concise visual concept."""
    prompt = (
        f"Choose exactly one original short-video story idea for this channel niche: {niche}. "
        "Return a JSON object with two string fields: topic and image_prompt. Make the topic "
        "specific and story-friendly; image_prompt should describe a visual concept only, with "
        "no text, watermarks, or speech bubbles."
    )
    try:
        result = client.complete_json(prompt)
    except LlmError as exc:
        raise AutoShortsError(f"Gemini topic generation failed: {exc}") from exc
    topic, image_prompt = result.get("topic"), result.get("image_prompt")
    if not isinstance(topic, str) or not topic.strip():
        raise AutoShortsError("Gemini returned an empty topic")
    if not isinstance(image_prompt, str) or not image_prompt.strip():
        raise AutoShortsError("Gemini returned an empty image_prompt")
    return GeneratedTopic(topic.strip(), image_prompt.strip())


def select_channel(config: AutoShortsConfig, name: str | None = None) -> ChannelProfile:
    """Resolve the requested channel profile, defaulting to config.default_channel."""
    profiles = config.channels or {}
    selected = name or config.default_channel
    if selected in profiles:
        return profiles[selected]

    def normalize(value: str) -> str:
        return re.sub(r"[\s-]+", "_", value.strip().casefold())

    normalized_matches = [
        profile for profile_name, profile in profiles.items()
        if normalize(profile_name) == normalize(selected)
    ]
    if len(normalized_matches) == 1:
        return normalized_matches[0]
    if len(normalized_matches) > 1:
        raise AutoShortsError(
            f"ambiguous channel profile {selected!r}; configured profiles: "
            f"{', '.join(sorted(profiles))}"
        )
    raise AutoShortsError(
        f"unknown channel profile {selected!r}; configured profiles: {', '.join(sorted(profiles))}"
    )


_STORY_BEATS = ("setup", "rising_tension", "turning_point", "resolution")


def parse_story_script(text: str, word_range: tuple[int, int] | None = None) -> StoryScript:
    """Validate a Gemini story response and ensure every story-arc beat is present."""
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    try:
        data = json.loads(cleaned)
        title = data["title"]
        rows = data["scenes"]
        if (
            not isinstance(title, str)
            or not title.strip()
            or not isinstance(rows, list)
            or not all(isinstance(row, dict) for row in rows)
        ):
            raise ValueError
        scenes_list = []
        for row in rows:
            beat, narration = row["beat"], row["narration"]
            caption = row.get("overlay_text", row.get("caption_text"))
            visual = row.get("scene_prompt", row.get("visual_prompt"))
            if not all(isinstance(value, str) for value in (beat, narration, caption, visual)):
                raise ValueError
            scenes_list.append(
                StoryScene(beat, narration.strip(), caption.strip(), visual.strip())
            )
        scenes = tuple(scenes_list)
    except (ValueError, KeyError, TypeError, AttributeError):
        raise AutoShortsError(
            "Gemini returned an invalid story; expected title and structured scenes"
        ) from None
    if not 4 <= len(scenes) <= 12:
        raise AutoShortsError("story must contain between 4 and 12 scenes")
    if word_range == (45, 55) and len(scenes) != 4:
        raise AutoShortsError("20-second sample stories must contain exactly four beats")
    if any(not all((scene.narration, scene.caption_text, scene.visual_prompt)) for scene in scenes):
        raise AutoShortsError("every story scene needs narration, caption_text, and visual_prompt")
    if word_range == (45, 55) and any(
        len(scene.caption_text.split()) > 8 for scene in scenes
    ):
        raise AutoShortsError("20-second sample captions must contain no more than eight words")
    beat_positions = []
    for scene in scenes:
        if scene.beat not in _STORY_BEATS:
            raise AutoShortsError(f"unknown story beat: {scene.beat!r}")
        beat_positions.append(_STORY_BEATS.index(scene.beat))
    if (
        not all(beat in beat_positions for beat in range(len(_STORY_BEATS)))
        or beat_positions != sorted(beat_positions)
    ):
        raise AutoShortsError("story scenes must cover setup, rising_tension, turning_point, resolution in order")
    if word_range:
        narration_words = sum(len(scene.narration.split()) for scene in scenes)
        if not word_range[0] <= narration_words <= word_range[1]:
            raise AutoShortsError(
                f"story narration must contain {word_range[0]}-{word_range[1]} words; "
                f"received {narration_words}"
            )
    return StoryScript(title=title.strip(), scenes=scenes)


def _word_range_for_duration(max_seconds: int) -> tuple[int, int]:
    if max_seconds == 20:
        return (45, 55)
    return (max(8, round(max_seconds * 2.25)), max(12, round(max_seconds * 2.75)))


def generate_story(client: FallbackLlm, profile: ChannelProfile,
                   topic: str | None = None,
                   max_seconds: int | None = None,
                   idea_prompt: str | None = None) -> StoryScript:
    """Generate and validate the story arc through the shared Gemini JSON client."""
    topic_request = f"\nSelected story topic: {topic}" if topic else ""
    idea_request = f"\nGemini-generated visual idea: {idea_prompt}" if idea_prompt else ""
    timing_request = ""
    word_range = None
    if max_seconds:
        word_range = _word_range_for_duration(max_seconds)
        timing_request = (
            f"\nTarget duration: no more than about {max_seconds} seconds. Write "
            f"{word_range[0]}-{word_range[1]} spoken narration words total. Each on-screen "
            "caption should be 2-8 words, summarize its own narration beat, and appear in the "
            "lower safe zone."
        )
    comic_request = (
        "\nMake this a 2D comic story: panel-like composition, expressive line art, bold outlines, "
        "and a consistent flat-color palette in every scene."
        if max_seconds == 20 else ""
    )
    workplace_arc = ""
    if profile.name == "story_board":
        workplace_arc = """
Story arc for this channel: write an original workplace loyalty and earned-comeback story.
Setup: establish the employee's reliable contributions and loyalty.
Rising tension: management dismisses those contributions, takes credit, or ignores a reasonable
boundary. Keep the conflict believable and focused on work.
Turning point: a client or workplace deadline exposes the cost of management's choices; the
employee responds professionally rather than sabotaging anyone.
Resolution: show a clear reckoning and comeback through recognition, a better role, or a new
opportunity. Keep the employee's appearance and defining details consistent in every scene.
Use the same 2D comic-book art direction, line quality, and color palette across all four beats.
Do not retell any existing video, copy dialogue, or use real people or companies.
""".strip()
    prompt = f"""
Create an original short vertical-video story for a channel in this niche:
{profile.niche}

Story style:
{profile.story_style}

Character / visual continuity anchor (repeat its relevant details in every scene_prompt):
{profile.character_style_anchor}
{topic_request}
{idea_request}
{timing_request}
{comic_request}
{workplace_arc}

Return JSON only, in this shape:
{{
  "title": "short title",
  "scenes": [
    {{"beat":"setup","narration":"spoken words","overlay_text":"short on-screen text","scene_prompt":"scene visual"}},
    {{"beat":"rising_tension","narration":"...","overlay_text":"...","scene_prompt":"..."}},
    {{"beat":"turning_point","narration":"...","overlay_text":"...","scene_prompt":"..."}},
    {{"beat":"resolution","narration":"...","overlay_text":"...","scene_prompt":"..."}}
  ]
}}

Write exactly four scenes, one per beat in the order shown. Keep overlay_text concise (no more
than eight words), readable, and faithful to its own beat's narration in the lower safe zone.
Make every scene_prompt
specific to its beat, but repeat the character anchor and art direction verbatim so the main
character looks consistent in each image. Scene prompts must describe visuals only: no text,
watermarks, or speech bubbles. Do not write factual claims about real people or current events
unless supported by the supplied topic.
""".strip()
    try:
        data = client.complete_json(prompt)
    except LlmError as exc:
        raise AutoShortsError(f"Gemini story generation failed: {exc}") from exc
    return parse_story_script(json.dumps(data), word_range=word_range)


class VoiceoverGenerator(Protocol):
    def generate(self, narration: str, voice_id: str, output_path: Path) -> Path: ...


class ElevenLabsVoiceoverGenerator:
    """ElevenLabs text-to-speech adapter."""

    def __init__(self, api_key: str, model: str, session: requests.Session) -> None:
        self.api_key = api_key
        self.model = model
        self.session = session

    def generate(self, narration: str, voice_id: str, output_path: Path) -> Path:
        try:
            response = self.session.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
                headers={"xi-api-key": self.api_key, "Content-Type": "application/json"},
                json={"text": narration, "model_id": self.model},
                timeout=120,
            )
        except requests.RequestException as exc:
            raise AutoShortsError(f"ElevenLabs voiceover request failed: {type(exc).__name__}") from exc
        if response.status_code != 200 or not response.content:
            raise AutoShortsError(f"ElevenLabs voiceover failed (HTTP {response.status_code})")
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(response.content)
        except OSError as exc:
            raise AutoShortsError(f"cannot save voiceover to {output_path}: {exc}") from exc
        return output_path


def _load_overlay_font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size=size)
    except OSError:
        return ImageFont.load_default(size=size)


def _wrap_overlay_text(text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and font.getlength(candidate) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def render_overlay_image(source_path: Path, overlay_text: str, output_path: Path,
                         width: int, height: int) -> Path:
    """Fit a scene to 9:16 and paint readable, high-contrast text using Pillow."""
    try:
        with Image.open(source_path) as source:
            image = ImageOps.fit(
                source.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS
            ).convert("RGBA")
    except (OSError, ValueError) as exc:
        raise AutoShortsError(f"cannot load scene image {source_path}: {exc}") from exc

    font_size = max(42, width // 16)
    font = _load_overlay_font(font_size)
    margin = max(36, width // 16)
    lines = _wrap_overlay_text(overlay_text, font, width - 2 * margin)[:4] or [" "]
    line_height = int(font_size * 1.25)
    padding = max(28, width // 28)
    box_height = len(lines) * line_height + 2 * padding
    bottom_safe_zone = max(180, height // 8)
    top = height - box_height - bottom_safe_zone

    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle(
        (margin // 2, top, width - margin // 2, top + box_height),
        radius=max(16, width // 50),
        fill=(4, 12, 22, 205),
    )
    text_top = top + padding
    for line in lines:
        text_width = font.getlength(line)
        draw.text(
            ((width - text_width) / 2, text_top),
            line,
            font=font,
            fill=(255, 255, 255, 255),
            stroke_width=max(2, font_size // 18),
            stroke_fill=(0, 0, 0, 255),
        )
        text_top += line_height

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.alpha_composite(image, overlay).convert("RGB").save(
        output_path, format="PNG", optimize=True
    )
    return output_path


def _scene_prompt(profile: ChannelProfile, scene: StoryScene, comic_style: bool = False) -> str:
    details = _sanitize_pollinations_prompt(scene.visual_prompt, max_length=280)
    style = _sanitize_pollinations_prompt(profile.story_style, max_length=140)
    character = _sanitize_pollinations_prompt(
        profile.character_style_anchor, max_length=180
    )
    parts = [
        f"Scene: {details}",
        f"Visual style: {style}",
        f"Character continuity: {character}",
    ]
    if comic_style or profile.name == "story_board":
        parts.append(
            "2D comic panel art style, clean expressive line art, bold outlines, flat cel colors"
        )
    parts.append("Portrait composition, no text, no watermark")
    return _sanitize_pollinations_prompt(" ".join(parts))


def generate_scene_images(story: StoryScript, profile: ChannelProfile, output_dir: Path,
                          generator: ImageGenerator, width: int, height: int, max_workers: int,
                          max_images: int | None = None,
                          comic_style: bool = False,
                          ) -> tuple[list[Path], list[str]]:
    """Generate validated scene images; never substitute a graphic card for a failed scene."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[int, Path] = {}
    scene_count = len(story.scenes)
    image_limit = min(max_images or scene_count, scene_count)
    if image_limit == 1:
        selected = [1]
    else:
        selected = sorted({
            round(index * (scene_count - 1) / (image_limit - 1)) + 1
            for index in range(image_limit)
        })

    pending: dict[int, Path] = {}
    for index in selected:
        image_path = output_dir / f"scene_{index:02d}.png"
        if _valid_cached_image(image_path):
            paths[index] = image_path
            continue
        pending[index] = image_path

    failures: list[tuple[int, str, str]] = []
    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(pending)))) as executor:
        futures = {
            executor.submit(
                generator.generate,
                _scene_prompt(profile, story.scenes[index - 1], comic_style),
                pending[index],
            ): index
            for index in pending
        }
        for future in as_completed(futures):
            index = futures[future]
            try:
                image_path = future.result()
                if not _valid_cached_image(image_path):
                    raise ImageGenerationError(
                        f"scene {index} image is empty, flat, or invalid"
                    )
                paths[index] = image_path
            except Exception as exc:
                failures.append(
                    (index, story.scenes[index - 1].beat, f"{type(exc).__name__}: {exc}")
                )
    if failures:
        raise SceneImageGenerationError(sorted(failures))

    scene_paths: list[Path] = []
    for index in range(1, scene_count + 1):
        if index in paths:
            scene_paths.append(paths[index])
        else:
            nearest = min(selected, key=lambda source_index: abs(source_index - index))
            reused_path = paths[nearest]
            if not _valid_cached_image(reused_path):
                raise SceneImageGenerationError(
                    [(index, story.scenes[index - 1].beat, "mapped image is invalid")]
                )
            scene_paths.append(reused_path)
    return scene_paths, []


def allocate_scene_durations(scenes: tuple[StoryScene, ...] | list[StoryScene],
                             audio_duration: float) -> list[float]:
    """Allocate measured narration duration by spoken word count, summing exactly to audio duration."""
    if audio_duration <= 0 or not scenes:
        raise AutoShortsError("voiceover duration and scene list must be positive")
    word_counts = [max(1, len(scene.narration.split())) for scene in scenes]
    total_words = sum(word_counts)
    durations = [audio_duration * count / total_words for count in word_counts]
    durations[-1] = audio_duration - sum(durations[:-1])
    return durations


def check_media_tools(
    ffmpeg_binary: str | None = "ffmpeg", ffprobe_binary: str | None = "ffprobe"
) -> None:
    """Fail before generation when required FFmpeg tools are not available on PATH."""
    missing = [
        binary for binary in (ffmpeg_binary, ffprobe_binary)
        if binary and not shutil.which(binary)
    ]
    if not missing:
        return
    install_hints = (
        "macOS: brew install ffmpeg; "
        "Ubuntu/Debian: sudo apt-get update && sudo apt-get install -y ffmpeg; "
        "Windows: winget install Gyan.FFmpeg"
    )
    raise AutoShortsError(
        f"Required media tool(s) not found on PATH: {', '.join(missing)}. "
        f"Install FFmpeg (ffprobe is included) with: {install_hints}"
    )


def probe_duration(media_path: Path, ffprobe_binary: str = "ffprobe") -> float:
    """Read exact media duration from ffprobe output."""
    check_media_tools(ffmpeg_binary=None, ffprobe_binary=ffprobe_binary)
    try:
        result = subprocess.run(
            [ffprobe_binary, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(media_path)],
            check=True, capture_output=True, text=True, timeout=60,
        )
        duration = float(result.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise AutoShortsError(f"could not measure media duration for {media_path}: {exc}") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise AutoShortsError(f"ffprobe returned an invalid duration for {media_path}")
    return duration


def render_vertical_video(image_paths: list[Path], story: StoryScript, durations: list[float],
                          voiceover_path: Path | None, output_path: Path, run_dir: Path,
                          config: AutoShortsConfig, audio_duration: float | None = None,
                          max_seconds: int | None = None) -> Path:
    """Render cached scene motion clips, concatenate them, and mux the narration."""
    if len(image_paths) != len(story.scenes) or len(durations) != len(story.scenes):
        raise AutoShortsError("every story scene must have an image and duration")
    invalid_images = [
        scene.beat for scene, path in zip(story.scenes, image_paths)
        if not _valid_cached_image(path)
    ]
    if invalid_images:
        raise AutoShortsError(
            f"scene image validation failed before render: {', '.join(invalid_images)}"
        )
    if any(not math.isfinite(duration) or duration <= 0 for duration in durations):
        raise AutoShortsError("every scene duration must be finite and positive")
    check_media_tools(ffmpeg_binary=config.ffmpeg_binary, ffprobe_binary=None)

    clip_dir = run_dir / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)
    clip_paths: list[Path] = []
    for index, (image_path, duration) in enumerate(zip(image_paths, durations), 1):
        clip_path = clip_dir / f"clip_{index:02d}.mp4"
        if clip_path.is_file() and clip_path.stat().st_size:
            clip_paths.append(clip_path)
            continue
        frame_count = max(1, round(duration * config.fps))
        frame_denominator = max(1, frame_count - 1)
        x_start, x_end = (0.34, 0.60) if index % 2 else (0.60, 0.34)
        y_start, y_end = (0.40, 0.54) if index % 2 else (0.54, 0.40)
        video_filter = (
            f"scale={config.video_width}:{config.video_height}:force_original_aspect_ratio=increase,"
            f"crop={config.video_width}:{config.video_height},"
            f"zoompan=z='min(1+on*0.04/{frame_denominator},1.04)':"
            f"x='(iw-iw/zoom)*({x_start:.2f}+({x_end - x_start:.2f})*on/{frame_denominator})':"
            f"y='(ih-ih/zoom)*({y_start:.2f}+({y_end - y_start:.2f})*on/{frame_denominator})':d=1:"
            f"s={config.video_width}x{config.video_height}:fps={config.fps},"
            "setsar=1,format=yuv420p"
        )
        command = [
            config.ffmpeg_binary, "-y", "-loop", "1", "-framerate", str(config.fps),
            "-i", str(image_path), "-vf", video_filter, "-frames:v", str(frame_count),
            "-r", str(config.fps), "-fps_mode", "cfr",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an",
            str(clip_path),
        ]
        _run_cached_media_command(command, clip_path)
        clip_paths.append(clip_path)

    frame_tolerance = 1.0 / config.fps
    for index, (clip_path, target_duration) in enumerate(zip(clip_paths, durations), 1):
        measured_duration = probe_duration(clip_path, config.ffprobe_binary)
        expected_duration = round(target_duration * config.fps) / config.fps
        if abs(measured_duration - expected_duration) > frame_tolerance:
            raise AutoShortsError(
                f"scene {index} clip duration mismatch: expected about "
                f"{expected_duration:.3f}s, ffprobe measured {measured_duration:.3f}s"
            )

    concat_path = clip_dir / "clips.txt"
    concat_path.write_text(
        "".join(f"file '{clip.name}'\n" for clip in clip_paths),
        encoding="utf-8",
    )
    silent_video = run_dir / "silent.mp4"
    if not silent_video.is_file() or not silent_video.stat().st_size:
        _run_cached_media_command([
            config.ffmpeg_binary, "-y", "-f", "concat", "-safe", "1", "-i", concat_path.name,
            "-c", "copy", str(silent_video),
        ], silent_video, cwd=clip_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.is_file() and output_path.stat().st_size:
        return output_path
    if voiceover_path:
        target_duration = sum(durations)
        speed = audio_duration / target_duration if audio_duration and target_duration else 1.0
        audio_filters: list[str] = []
        while speed > 2.0:
            audio_filters.append("atempo=2.0")
            speed /= 2.0
        if speed > 1.001:
            audio_filters.append(f"atempo={speed:.5f}")
        audio_filters.append("loudnorm=I=-16:LRA=11:TP=-1.5")
        command = [
            config.ffmpeg_binary, "-y", "-i", str(silent_video), "-i", str(voiceover_path),
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
            "-b:a", "192k",
        ]
        command.extend(["-af", ",".join(audio_filters)])
        if max_seconds:
            command.extend(["-t", str(max_seconds)])
        command.extend(["-shortest", "-movflags", "+faststart", str(output_path)])
    else:
        command = [
            config.ffmpeg_binary, "-y", "-i", str(silent_video), "-c:v", "copy",
            "-movflags", "+faststart", str(output_path),
        ]
    _run_cached_media_command(command, output_path)
    return output_path


def _run_cached_media_command(command: list[str], output_path: Path,
                              cwd: Path | None = None) -> None:
    output_path = output_path.resolve()
    temporary_path = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
    temporary_command = [*command[:-1], str(temporary_path)]
    _run_media_command(temporary_command, cwd=cwd)
    try:
        temporary_path.replace(output_path)
    except OSError as exc:
        raise AutoShortsError(f"cannot finalize cached media file {output_path}: {exc}") from exc


def _story_payload(story: StoryScript, requested_topic: str | None = None,
                   max_seconds: int | None = None, selected_topic: str | None = None,
                   idea_prompt: str | None = None) -> dict[str, Any]:
    return {
        "title": story.title,
        "requested_topic": requested_topic,
        "selected_topic": selected_topic,
        "idea_prompt": idea_prompt,
        "max_seconds": max_seconds,
        "scenes": [
            {
                "beat": scene.beat,
                "narration": scene.narration,
                "overlay_text": scene.overlay_text,
                "scene_prompt": scene.scene_prompt,
            }
            for scene in story.scenes
        ],
    }


def _read_cached_story(path: Path, word_range: tuple[int, int] | None = None) -> StoryScript:
    try:
        return parse_story_script(path.read_text(encoding="utf-8"), word_range=word_range)
    except OSError as exc:
        raise AutoShortsError(f"cannot read cached story {path}: {exc}") from exc


def _read_cached_idea(path: Path) -> tuple[str | None, str | None]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AutoShortsError(f"cannot read cached story metadata {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise AutoShortsError(f"invalid cached story metadata: {path}")
    selected_topic = payload.get("selected_topic") or payload.get("requested_topic")
    idea_prompt = payload.get("idea_prompt")
    return (
        selected_topic.strip() if isinstance(selected_topic, str) and selected_topic.strip() else None,
        idea_prompt.strip() if isinstance(idea_prompt, str) and idea_prompt.strip() else None,
    )


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        temporary_path.replace(path)
    except OSError as exc:
        raise AutoShortsError(f"cannot write run cache {path}: {exc}") from exc


def _profile_fingerprint(profile: ChannelProfile, config: AutoShortsConfig,
                         max_seconds: int | None = None) -> str:
    settings = {
        "name": profile.name,
        "niche": profile.niche,
        "story_style": profile.story_style,
        "character_style_anchor": profile.character_style_anchor,
        "gemini_model": profile.gemini_model,
        "image_model": profile.image_model,
        "audio_model": profile.audio_model,
        "audio_voice": profile.audio_voice,
        "max_images_per_run": profile.max_images_per_run,
        "base_url": config.pollinations_base_url,
        "gemini_fallback_models": config.gemini_fallback_models,
        "width": config.video_width,
        "height": config.video_height,
        "fps": config.fps,
        "max_seconds": max_seconds,
    }
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode("utf-8")).hexdigest()


def _topic_run_dir(profile: ChannelProfile, topic: str, fingerprint: str) -> tuple[str, Path]:
    digest = hashlib.sha256(
        f"{profile.name}\0{fingerprint}\0{topic}".encode("utf-8")
    ).hexdigest()[:16]
    return digest, profile.output_dir / "runs" / f"topic-{digest}"


def _resume_run(profile: ChannelProfile, fingerprint: str) -> tuple[str, Path] | None:
    active_path = profile.output_dir / ".active-run.json"
    if not active_path.exists():
        return None
    try:
        data = json.loads(active_path.read_text(encoding="utf-8"))
        relative_dir = Path(data["run_dir"])
        run_dir = (profile.output_dir / relative_dir).resolve()
        run_dir.relative_to(profile.output_dir.resolve())
        run_id = data["run_id"]
        if not isinstance(run_id, str) or not run_id:
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError):
        raise AutoShortsError(f"invalid channel cache pointer: {active_path}") from None
    manifest_path = run_dir / "manifest.json"
    metadata_path = run_dir / "run.json"
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise AutoShortsError(f"invalid run metadata cache: {metadata_path}") from None
        if not isinstance(metadata, dict):
            raise AutoShortsError(f"invalid run metadata cache: {metadata_path}")
        if metadata.get("profile_fingerprint") != fingerprint:
            active_path.unlink(missing_ok=True)
            return None
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise AutoShortsError(f"invalid run manifest cache: {manifest_path}") from None
        if (
            isinstance(manifest, dict)
            and manifest.get("status") == "completed"
            and (run_dir / "final_short.mp4").is_file()
        ):
            active_path.unlink(missing_ok=True)
            return None
    return run_id, run_dir


def _store_active_run(profile: ChannelProfile, run_id: str, run_dir: Path) -> None:
    relative = run_dir.resolve().relative_to(profile.output_dir.resolve())
    _write_json(
        profile.output_dir / ".active-run.json",
        {"run_id": run_id, "run_dir": str(relative)},
    )


def _clear_active_run(profile: ChannelProfile, run_id: str) -> None:
    active_path = profile.output_dir / ".active-run.json"
    if not active_path.exists():
        return
    try:
        active = json.loads(active_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise AutoShortsError(f"invalid channel cache pointer: {active_path}") from None
    if isinstance(active, dict) and active.get("run_id") == run_id:
        active_path.unlink(missing_ok=True)


def _valid_cached_image(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size <= 0:
            return False
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            if image.width <= 0 or image.height <= 0:
                return False
            stats = ImageStat.Stat(image.convert("RGB"))
            return max(stats.stddev, default=0.0) > 2.0
    except (OSError, ValueError, ZeroDivisionError):
        return False


def _attempt_google_drive_upload(
    video_path: Path,
    channel: str,
    run_id: str,
    uploader: GoogleDriveUploadHook | None,
    warnings: list[str],
) -> dict[str, str]:
    env_values = {
        name: os.environ.get(name, "").strip()
        for name in (
            "GDRIVE_CLIENT_ID",
            "GDRIVE_CLIENT_SECRET",
            "GDRIVE_REFRESH_TOKEN",
            "GDRIVE_FOLDER_ID",
        )
    }
    missing = [name for name, value in env_values.items() if not value]
    if missing:
        message = (
            "Google Drive upload skipped: missing required environment variable(s): "
            + ", ".join(missing)
        )
        log.warning(message)
        warnings.append(message)
        return {"status": "skipped"}
    if not video_path.is_file() or not video_path.stat().st_size:
        message = f"Google Drive upload skipped: video file is missing or empty: {video_path}"
        log.warning(message)
        warnings.append(message)
        return {"status": "skipped"}

    filename = f"{channel}_{run_id}_final_short.mp4"
    try:
        active_uploader = uploader or GoogleDriveUploader()
        file_id = active_uploader.upload(
            video_path,
            env_values["GDRIVE_CLIENT_ID"],
            env_values["GDRIVE_CLIENT_SECRET"],
            env_values["GDRIVE_REFRESH_TOKEN"],
            env_values["GDRIVE_FOLDER_ID"],
            filename,
        )
    except GoogleDriveUploadError as exc:
        message = f"Google Drive upload failed: {exc}"
        log.warning(message)
        warnings.append(message)
        return {"status": "failed"}
    if not isinstance(file_id, str) or not file_id.strip():
        message = "Google Drive upload failed: uploader returned no file ID"
        log.warning(message)
        warnings.append(message)
        return {"status": "failed"}
    file_id = file_id.strip()
    log.info("Uploaded %s to Google Drive (file ID: %s)", filename, file_id)
    return {"status": "uploaded", "file_id": file_id, "filename": filename}


def _run_media_command(command: list[str], cwd: Path | None = None) -> None:
    try:
        subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True, timeout=900)
    except FileNotFoundError as exc:
        raise AutoShortsError(f"required media tool is unavailable: {exc.filename}") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip()[-1000:]
        raise AutoShortsError(f"media command failed (exit {exc.returncode}): {detail}") from exc
    except subprocess.TimeoutExpired as exc:
        raise AutoShortsError(f"media command timed out: {command[0]}") from exc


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


def run_story(
    config: AutoShortsConfig,
    channel: str | None = None,
    session: requests.Session | None = None,
    image_generator: ImageGenerator | None = None,
    voiceover_generator: VoiceoverGenerator | None = None,
    notifier: SlackNotifier | None = None,
    gemini_sdk_client=None,
    google_drive_uploader: GoogleDriveUploadHook | None = None,
    force: bool = False,
    topic: str | None = None,
    dry_run: bool = False,
    script_only: bool = False,
    max_seconds: int | None = None,
) -> StoryRunResult | None:
    """Generate a cached Pollinations story and assemble an isolated vertical short."""
    if not config.enabled and not force:
        log.info("auto_shorts is disabled in config.yaml; exiting without calling media APIs")
        return None

    profile = select_channel(config, channel)
    if max_seconds is not None and (
        not isinstance(max_seconds, int) or isinstance(max_seconds, bool) or max_seconds < 1
    ):
        raise AutoShortsError("--max-seconds must be a positive integer")
    if topic is not None:
        topic = topic.strip() or None
    if dry_run:
        print(
            f"Dry run: channel={profile.name}, gemini_model={profile.gemini_model}, "
            f"image_model={profile.image_model}, audio_model={profile.audio_model}, "
            f"audio_voice={profile.audio_voice}, max_seconds={max_seconds}, "
            f"output_dir={profile.output_dir}"
        )
        return None

    session = session or requests.Session()
    provider = None
    if not script_only:
        check_media_tools(config.ffmpeg_binary, config.ffprobe_binary)
        pollinations_api_key = os.environ.get(config.pollinations_api_key_env, "").strip()
        if not pollinations_api_key:
            raise AutoShortsError(f"{config.pollinations_api_key_env} is not set")
        provider = PollinationsClient(
            config.pollinations_base_url,
            pollinations_api_key,
            session,
            timeout=config.request_timeout,
        )
    fingerprint = _profile_fingerprint(profile, config, max_seconds)
    run_metadata_path: Path
    cached_run = None if force else (
        _topic_run_dir(profile, topic, fingerprint) if topic else _resume_run(profile, fingerprint)
    )
    if cached_run:
        run_id, run_dir = cached_run
    elif topic and not force:
        run_id, run_dir = _topic_run_dir(profile, topic, fingerprint)
    else:
        run_id = uuid4().hex
        run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = profile.output_dir / "runs" / f"{run_stamp}-{run_id[:8]}"
    run_metadata_path = run_dir / "run.json"
    metadata = {}
    if run_metadata_path.exists():
        try:
            metadata = json.loads(run_metadata_path.read_text(encoding="utf-8"))
            timestamp = metadata["timestamp"]
            if not isinstance(metadata, dict):
                raise ValueError
        except (OSError, ValueError, KeyError, TypeError):
            raise AutoShortsError(f"invalid run metadata cache: {run_metadata_path}") from None
    else:
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    run_dir.mkdir(parents=True, exist_ok=True)
    if not run_metadata_path.exists():
        metadata = {
            "run_id": run_id, "timestamp": timestamp, "channel": profile.name,
            "requested_topic": topic, "max_seconds": max_seconds,
            "profile_fingerprint": fingerprint,
        }
        _write_json(run_metadata_path, metadata)

    script_path = run_dir / "script.json"
    manifest_path = run_dir / "manifest.json"
    completed_manifest = None
    if not force and manifest_path.is_file():
        try:
            completed_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise AutoShortsError(f"invalid run manifest cache: {manifest_path}") from None
    final_video = run_dir / "final_short.mp4"
    warnings: list[str] = []
    webhook_env = profile.slack_webhook_env or config.slack_webhook_env
    webhook_url = os.environ.get(webhook_env, "").strip() if webhook_env else ""
    if notifier is None and profile.notifications_enabled and webhook_url:
        notifier = WebhookSlackNotifier(webhook_url, session)
    elif notifier is None and profile.notifications_enabled:
        warnings.append(f"{webhook_env or 'Slack webhook'} is not set; notifications skipped")

    upload_settings = profile.upload or {}
    upload_enabled = upload_settings.get("enabled", False)
    google_drive_upload_record = (
        completed_manifest.get("google_drive_upload", {"status": "pending"})
        if isinstance(completed_manifest, dict)
        else {"status": "pending"}
    )
    bot_token_env = upload_settings.get("bot_token_env", "SLACK_BOT_TOKEN")
    channel_id_env = upload_settings.get("channel_id_env", "SLACK_CHANNEL_ID")
    bot_token = os.environ.get(bot_token_env, "").strip()
    slack_channel_id = os.environ.get(channel_id_env, "").strip()
    slack_bot_client = (
        SlackFileUploader(bot_token, slack_channel_id, session)
        if bot_token and slack_channel_id else None
    )
    uploader = slack_bot_client if upload_enabled else None

    script_cached = script_path.is_file() and not force
    selected_topic = topic or metadata.get("selected_topic")
    idea_prompt = metadata.get("idea_prompt")
    topic_notification_sent = False

    def notify_selected_topic() -> None:
        nonlocal topic_notification_sent
        if topic_notification_sent or not notifier or not config.notify_topic_first or not selected_topic:
            return
        try:
            notifier.send(
                f":movie_camera: Story selected for *{slack.esc(profile.name)}*\n"
                f"*Run:* `{slack.esc(run_id)}`\n*Time:* {slack.esc(timestamp)}\n"
                f"*Topic:* {slack.esc(selected_topic)}"
            )
        except Exception as exc:
            warnings.append(f"Slack topic notification failed: {exc}")
        topic_notification_sent = True

    if script_path.is_file() and not force:
        story = _read_cached_story(
            script_path, word_range=_word_range_for_duration(max_seconds) if max_seconds else None
        )
        cached_topic, cached_idea = _read_cached_idea(script_path)
        selected_topic = topic or cached_topic or selected_topic or story.title
        idea_prompt = cached_idea or idea_prompt
    else:
        if not topic:
            _store_active_run(profile, run_id, run_dir)
        gemini_api_key = os.environ.get(config.gemini_api_key_env, "").strip()
        if not gemini_api_key and gemini_sdk_client is None:
            raise AutoShortsError(f"{config.gemini_api_key_env} is not set")
        try:
            text_client = build_gemini_llm(
                gemini_api_key,
                (profile.gemini_model, *config.gemini_fallback_models),
                temperature=0.6,
                sdk_client=gemini_sdk_client,
            )
        except LlmError as exc:
            raise AutoShortsError(f"cannot initialize Gemini text client: {exc}") from exc
        if not selected_topic:
            generated_topic = generate_topic(text_client, profile.niche)
            selected_topic = generated_topic.topic
            idea_prompt = generated_topic.image_prompt
        notify_selected_topic()
        metadata["selected_topic"] = selected_topic
        metadata["idea_prompt"] = idea_prompt
        _write_json(run_metadata_path, metadata)
        story = generate_story(
            text_client,
            profile,
            selected_topic,
            max_seconds,
            idea_prompt=idea_prompt,
        )
        _write_json(
            script_path,
            _story_payload(story, topic, max_seconds, selected_topic, idea_prompt),
        )

    if (
        not force
        and script_cached
        and isinstance(completed_manifest, dict)
        and completed_manifest.get("status") == "completed"
        and final_video.is_file()
        and final_video.stat().st_size
    ):
        cached_warnings = list(completed_manifest.get("warnings", []))
        slack_upload = completed_manifest.get("slack_upload", {})
        upload_status = slack_upload.get("status") if isinstance(slack_upload, dict) else None
        if upload_enabled and upload_status != "uploaded":
            upload_warning = None
            if uploader is None:
                upload_warning = (
                    f"Slack video upload skipped: configure non-empty {bot_token_env} "
                    f"and {channel_id_env}"
                )
            else:
                try:
                    uploader.upload(
                        final_video,
                        title=story.title,
                        initial_comment=(
                            f":white_check_mark: *{slack.esc(story.title)}* "
                            f"({slack.esc(profile.name)})\n"
                            f"*Run:* `{slack.esc(run_id)}`\n*Video:* {slack.esc(str(final_video))}"
                        ),
                    )
                except AutoShortsError as exc:
                    upload_warning = f"Slack video upload failed: {exc}"
                else:
                    upload_status = "uploaded"
            if upload_warning:
                cached_warnings.append(upload_warning)
                upload_status = "failed"
            completed_manifest["warnings"] = cached_warnings
            completed_manifest["slack_upload"] = {"status": upload_status}
            _write_json(manifest_path, completed_manifest)
            if notifier and not slack_bot_client:
                try:
                    notifier.send(
                        f":white_check_mark: auto_shorts completed"
                        f"{' with warnings' if cached_warnings else ''}\n"
                        f"*Channel:* {slack.esc(profile.name)}\n"
                        f"*Run:* `{slack.esc(run_id)}`\n"
                        f"*Topic:* {slack.esc(story.title)}\n"
                        f"*Video:* {slack.esc(str(final_video))}\n"
                        f"*Warnings/errors:*\n"
                        + ("\n".join(f"• {slack.esc(warning)}" for warning in cached_warnings) or "None")
                    )
                except Exception as exc:
                    cached_warnings.append(f"Slack completion notification failed: {exc}")
                    completed_manifest["warnings"] = cached_warnings
                    _write_json(manifest_path, completed_manifest)
        if google_drive_upload_record.get("status") != "uploaded":
            google_drive_upload_record = _attempt_google_drive_upload(
                final_video, profile.name, run_id, google_drive_uploader, cached_warnings
            )
            completed_manifest["google_drive_upload"] = google_drive_upload_record
            completed_manifest["warnings"] = cached_warnings
            _write_json(manifest_path, completed_manifest)
        if slack_bot_client:
            try:
                slack_bot_client.send_message(
                    f":white_check_mark: auto_shorts completed\n"
                    f"*Channel:* {slack.esc(profile.name)}\n"
                    f"*Run:* `{slack.esc(run_id)}`\n"
                    f"*Topic:* {slack.esc(story.title)}\n"
                    f"*Video:* {slack.esc(str(final_video))}"
                )
            except Exception as exc:
                cached_warnings.append(f"Slack completion notification failed: {exc}")
                completed_manifest["warnings"] = cached_warnings
                _write_json(manifest_path, completed_manifest)
        return StoryRunResult(
            run_id, profile.name, story, run_dir, final_video,
            run_dir / "voiceover.mp3", manifest_path,
            tuple(cached_warnings if upload_enabled else completed_manifest.get("warnings", [])),
        )

    notify_selected_topic()

    if not topic:
        _store_active_run(profile, run_id, run_dir)

    audio_duration: float | None = None
    video_duration: float | None = None
    slack_upload_status = "pending" if upload_enabled else "not_enabled"
    scene_failures: list[dict[str, str | int]] = []
    beat_durations: list[dict[str, Any]] = []
    render_validation: dict[str, Any] = {"status": "pending"}
    output_metadata: dict[str, Any] | None = None

    def write_manifest(status: str) -> None:
        _write_json(manifest_path, {
            "run_id": run_id,
            "timestamp": timestamp,
            "channel": profile.name,
            "topic": story.title,
            "max_seconds": max_seconds,
            "voiceover_duration_seconds": audio_duration,
            "video_duration_seconds": video_duration,
            "status": status,
            "script": str(script_path),
            "voiceover": str(run_dir / "voiceover.mp3"),
            "images": str(run_dir / "images"),
            "overlays": str(run_dir / "overlays"),
            "clips": str(run_dir / "clips"),
            "final_video": str(run_dir / "final_short.mp4"),
            "slack_upload": {"status": slack_upload_status},
            "google_drive_upload": google_drive_upload_record,
            "scene_failures": scene_failures,
            "beat_durations": beat_durations,
            "render_validation": render_validation,
            "output_metadata": output_metadata,
            "warnings": warnings,
        })

    def abort_scene_run(exc: SceneImageGenerationError) -> None:
        nonlocal slack_upload_status
        scene_failures[:] = [
            {"scene": index, "beat": beat, "error": message}
            for index, beat, message in exc.failures
        ]
        warnings.append(str(exc))
        slack_upload_status = "not_attempted"
        render_validation.update({"status": "failed", "scene_images_valid": False})
        write_manifest("failed")
        if slack_bot_client:
            failed_beats = "\n".join(
                f"• Scene {index} ({slack.esc(beat)}): {slack.esc(message)}"
                for index, beat, message in exc.failures
            )
            try:
                slack_bot_client.send_message(
                    f":x: auto_shorts aborted during scene generation\n"
                    f"*Channel:* {slack.esc(profile.name)}\n"
                    f"*Run:* `{slack.esc(run_id)}`\n"
                    f"*Topic:* {slack.esc(story.title)}\n"
                    f"*Failed beats:*\n{failed_beats}"
                )
            except Exception as notify_exc:
                warnings.append(f"Slack scene-failure notification failed: {notify_exc}")
                write_manifest("failed")
        raise AutoShortsError(str(exc)) from exc

    def abort_media_validation(message: str, details: dict[str, Any]) -> None:
        nonlocal slack_upload_status
        render_validation.update({"status": "failed", **details})
        warnings.append(message)
        slack_upload_status = "not_attempted"
        write_manifest("failed")
        if slack_bot_client:
            try:
                slack_bot_client.send_message(
                    f":x: auto_shorts media validation failed\n"
                    f"*Channel:* {slack.esc(profile.name)}\n"
                    f"*Run:* `{slack.esc(run_id)}`\n"
                    f"*Topic:* {slack.esc(story.title)}\n"
                    f"*Details:* {slack.esc(message)}"
                )
            except Exception as notify_exc:
                warnings.append(f"Slack pre-render notification failed: {notify_exc}")
                write_manifest("failed")
        raise AutoShortsError(message)

    if script_only:
        google_drive_upload_record = {"status": "not_applicable"}
        write_manifest("script_only")
        print(f"Script saved to: {script_path}")
        return StoryRunResult(
            run_id, profile.name, story, run_dir, None, None, manifest_path, tuple(warnings)
        )

    write_manifest("in_progress")
    generator = image_generator or PollinationsImageGenerator(
        provider, profile.image_model, config.video_width, config.video_height
    )
    try:
        image_paths, image_warnings = generate_scene_images(
            story, profile, run_dir / "images", generator,
            config.video_width, config.video_height, config.max_workers,
            max_images=profile.max_images_per_run,
            comic_style=max_seconds == 20,
        )
    except SceneImageGenerationError as exc:
        abort_scene_run(exc)
    warnings.extend(image_warnings)

    invalid_images = [
        (index, scene.beat, "scene image became invalid before overlay rendering")
        for index, (scene, image_path) in enumerate(zip(story.scenes, image_paths), 1)
        if not _valid_cached_image(image_path)
    ]
    if invalid_images:
        abort_scene_run(SceneImageGenerationError(invalid_images))

    overlay_paths: list[Path] = []
    for index, (scene, image_path) in enumerate(zip(story.scenes, image_paths), 1):
        overlay_path = run_dir / "overlays" / f"scene_{index:02d}.png"
        if not _valid_cached_image(overlay_path):
            render_overlay_image(
                image_path, scene.overlay_text, overlay_path,
                config.video_width, config.video_height,
            )
        overlay_paths.append(overlay_path)

    invalid_overlays = [
        (index, scene.beat, "rendered overlay image is invalid")
        for index, (scene, overlay_path) in enumerate(zip(story.scenes, overlay_paths), 1)
        if not _valid_cached_image(overlay_path)
    ]
    if invalid_overlays:
        abort_scene_run(SceneImageGenerationError(invalid_overlays))

    narration = " ".join(scene.narration for scene in story.scenes)
    voiceover_path = run_dir / "voiceover.mp3"
    if not voiceover_path.is_file() or not voiceover_path.stat().st_size or force:
        try:
            if voiceover_generator:
                voiceover_generator.generate(narration, profile.audio_voice, voiceover_path)
            else:
                audio = provider.generate_audio(
                    narration, profile.audio_model, profile.audio_voice
                )
                voiceover_path.parent.mkdir(parents=True, exist_ok=True)
                temporary_audio = voiceover_path.with_suffix(".mp3.tmp")
                temporary_audio.write_bytes(audio)
                temporary_audio.replace(voiceover_path)
        except (AutoShortsError, OSError) as exc:
            warnings.append(f"Voiceover stage failed and is cached for retry: {exc}")
            write_manifest("in_progress")
            raise AutoShortsError(str(exc)) from exc

    try:
        audio_duration = probe_duration(voiceover_path, config.ffprobe_binary)
    except AutoShortsError as exc:
        abort_media_validation(
            str(exc), {"scene_images_valid": True, "voiceover_duration_valid": False}
        )
    video_duration = min(audio_duration, float(max_seconds)) if max_seconds else audio_duration
    durations = allocate_scene_durations(story.scenes, video_duration)
    duration_sum = sum(durations)
    duration_sum_valid = (
        math.isfinite(duration_sum)
        and math.isclose(duration_sum, video_duration, rel_tol=0, abs_tol=1e-6)
    )
    if (
        len(durations) != len(story.scenes)
        or any(not math.isfinite(value) or value <= 0 for value in durations)
        or not duration_sum_valid
    ):
        abort_media_validation(
            "beat duration validation failed before video assembly",
            {
                "scene_images_valid": True,
                "voiceover_duration_valid": True,
                "beat_durations_valid": False,
                "beat_duration_sum_seconds": (
                    duration_sum if math.isfinite(duration_sum) else None
                ),
            },
        )

    beat_durations = [
        {
            "beat": scene.beat,
            "duration_seconds": round(duration, 6),
            "image": str(image_path),
            "overlay": str(overlay_path),
        }
        for scene, duration, image_path, overlay_path in zip(
            story.scenes, durations, image_paths, overlay_paths
        )
    ]
    render_validation.update({
        "status": "passed",
        "scene_images_valid": True,
        "overlay_images_valid": True,
        "voiceover_duration_valid": True,
        "voiceover_duration_seconds": audio_duration,
        "beat_durations_valid": True,
        "beat_duration_sum_seconds": duration_sum,
    })
    write_manifest("in_progress")

    try:
        render_vertical_video(
            overlay_paths, story, durations, voiceover_path, final_video, run_dir, config,
            audio_duration=audio_duration, max_seconds=max_seconds,
        )
    except AutoShortsError as exc:
        warnings.append(f"Video assembly failed and is cached for retry: {exc}")
        write_manifest("in_progress")
        raise AutoShortsError(str(exc)) from exc

    try:
        final_video_duration = probe_duration(final_video, config.ffprobe_binary)
        final_video_size = final_video.stat().st_size
        if final_video_size <= 0:
            raise AutoShortsError("FFmpeg produced an empty final video")
        allowed_duration_delta = max(0.1, 1.0 / config.fps)
        if abs(final_video_duration - video_duration) > allowed_duration_delta:
            raise AutoShortsError(
                f"final video duration mismatch: expected about {video_duration:.3f}s, "
                f"ffprobe measured {final_video_duration:.3f}s"
            )
    except (AutoShortsError, OSError) as exc:
        abort_media_validation(
            f"final video validation failed: {exc}",
            {
                "scene_images_valid": True,
                "voiceover_duration_valid": True,
                "beat_durations_valid": True,
                "output_video_valid": False,
            },
        )
    output_metadata = {
        "path": str(final_video),
        "size_bytes": final_video_size,
        "duration_seconds": final_video_duration,
        "width": config.video_width,
        "height": config.video_height,
        "fps": config.fps,
        "pixel_format": "yuv420p",
        "container": "mp4",
    }
    render_validation["output_video_valid"] = True

    if upload_enabled:
        if uploader is None:
            slack_upload_status = "failed"
            warnings.append(
                f"Slack video upload skipped: configure non-empty {bot_token_env} "
                f"and {channel_id_env}"
            )
        else:
            try:
                uploader.upload(
                    final_video,
                    title=story.title,
                    initial_comment=(
                        f":white_check_mark: *{slack.esc(story.title)}* "
                        f"({slack.esc(profile.name)})\n"
                        f"*Run:* `{slack.esc(run_id)}`\n*Video:* {slack.esc(str(final_video))}"
                    ),
                )
            except AutoShortsError as exc:
                slack_upload_status = "failed"
                warnings.append(f"Slack video upload failed: {exc}")
            else:
                slack_upload_status = "uploaded"

    google_drive_upload_record = _attempt_google_drive_upload(
        final_video, profile.name, run_id, google_drive_uploader, warnings
    )
    write_manifest("completed")
    if slack_bot_client:
        try:
            slack_bot_client.send_message(
                f":white_check_mark: auto_shorts completed\n"
                f"*Channel:* {slack.esc(profile.name)}\n"
                f"*Run:* `{slack.esc(run_id)}`\n"
                f"*Topic:* {slack.esc(story.title)}\n"
                f"*Video:* {slack.esc(str(final_video))}"
            )
        except Exception as exc:
            warnings.append(f"Slack completion notification failed: {exc}")
            write_manifest("completed")
    if notifier and not slack_bot_client:
        status = "completed" if not warnings else "completed with warnings"
        image_text = ", ".join(str(path) for path in image_paths) or "none"
        warning_text = "\n".join(f"• {slack.esc(warning)}" for warning in warnings) or "None"
        try:
            notifier.send(
                f":white_check_mark: auto_shorts {status}\n"
                f"*Channel:* {slack.esc(profile.name)}\n*Run:* `{slack.esc(run_id)}`\n"
                f"*Topic:* {slack.esc(story.title)}\n*Images:* {slack.esc(image_text)}\n"
                f"*Voiceover:* {slack.esc(str(voiceover_path))}\n"
                f"*Video:* {slack.esc(str(final_video))}\n"
                f"*Manifest:* {slack.esc(str(manifest_path))}\n*Warnings/errors:*\n{warning_text}"
            )
        except Exception as exc:
            warnings.append(f"Slack completion notification failed: {exc}")
            write_manifest("completed")
    if not topic:
        _clear_active_run(profile, run_id)

    print(f"Story: {story.title}")
    print(f"Channel: {profile.name}")
    print(f"Run directory: {run_dir}")
    print(f"Video: {final_video}")
    return StoryRunResult(
        run_id, profile.name, story, run_dir, final_video, voiceover_path,
        manifest_path, tuple(warnings),
    )


def run(config: AutoShortsConfig, session: requests.Session | None = None,
        image_generator: ImageGenerator | None = None,
        notifier: SlackNotifier | None = None,
        continuation: ContinuationStage | None = None,
        force: bool = False,
        gemini_sdk_client=None) -> AutoShortsResult | None:
    """Select and notify a topic, generate images concurrently, then continue downstream."""
    if not config.enabled and not force:
        log.info("auto_shorts is disabled in config.yaml; exiting without calling media APIs")
        return None
    api_key = os.environ.get(config.gemini_api_key_env, "").strip()
    if not api_key:
        raise AutoShortsError(f"{config.gemini_api_key_env} is not set")
    session = session or requests.Session()
    webhook_url = os.environ.get(config.slack_webhook_env, "").strip()
    if notifier is None and not webhook_url:
        raise AutoShortsError(f"{config.slack_webhook_env} is not set")

    text_client = build_gemini_llm(
        api_key,
        (config.gemini_model, *config.gemini_fallback_models),
        temperature=0.6,
        sdk_client=gemini_sdk_client,
    )
    topic = generate_topic(text_client, config.niche)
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
        description="Generate a channel-profile short video with Pollinations"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--channel", help="channel profile name from auto_shorts.channels")
    parser.add_argument("--topic", help="story premise; also gives the run a stable cache key")
    parser.add_argument("--dry-run", action="store_true", help="show settings without calling APIs")
    parser.add_argument("--script-only", action="store_true", help="generate/cache the story, skip media")
    duration_group = parser.add_mutually_exclusive_group()
    duration_group.add_argument(
        "--sample-20s", action="store_true",
        help="make a 20-second, 45-55-word, four-beat 2D comic sample",
    )
    duration_group.add_argument(
        "--max-seconds", type=int,
        help="target a maximum short duration (20 seconds uses 45-55 narration words)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="override auto_shorts.enabled and start a fresh uncached run",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    session = requests.Session()
    config = None
    profile = None
    notifier: SlackNotifier | None = None
    try:
        env_path = Path(args.config).expanduser().resolve().parent / ".env"
        load_dotenv(env_path, override=False)
        config = load_config(args.config)
        try:
            profile = select_channel(config, args.channel)
        except AutoShortsError:
            profile = None
        if profile is not None:
            webhook_env = profile.slack_webhook_env or config.slack_webhook_env
            webhook_url = os.environ.get(webhook_env, "").strip() if webhook_env else ""
            if profile.notifications_enabled and webhook_url:
                notifier = WebhookSlackNotifier(webhook_url, session)
        result = run_story(
            config,
            channel=args.channel,
            session=session,
            notifier=notifier,
            force=args.force,
            topic=args.topic,
            dry_run=args.dry_run,
            script_only=args.script_only,
            max_seconds=20 if args.sample_20s else args.max_seconds,
        )
    except Exception as exc:
        print(f"auto_shorts: {exc}", file=sys.stderr)
        should_notify = profile is None or profile.notifications_enabled
        if notifier is None and should_notify:
            webhook_env = (
                profile.slack_webhook_env or config.slack_webhook_env
                if profile is not None and config is not None
                else "SLACK_WEBHOOK_URL"
            )
            webhook_url = os.environ.get(webhook_env, "").strip()
            if webhook_url:
                notifier = WebhookSlackNotifier(webhook_url, session)
        if notifier and should_notify:
            channel_text = profile.name if profile else args.channel or "unknown"
            try:
                notifier.send(
                    f":x: auto_shorts generation failed for *{slack.esc(channel_text)}*\n"
                    f"*Error:* {slack.esc(exc)}"
                )
            except Exception as notification_exc:
                print(
                    f"auto_shorts: Slack error notification failed: {notification_exc}",
                    file=sys.stderr,
                )
        elif should_notify:
            print("auto_shorts: Slack error notification skipped; webhook is not configured",
                  file=sys.stderr)
        return 1
    if args.dry_run or args.script_only:
        return 0
    return 1 if result and result.video_path is None else 0


if __name__ == "__main__":
    raise SystemExit(main())
