"""Domain and structured-response models for the Shorts generator."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AutoShortsError(RuntimeError):
    """Raised when story generation or media processing fails."""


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


class LockedCharacter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=48)
    description: str = Field(min_length=1, max_length=260)


StoryStage = Literal[
    "earned_value",
    "conflict",
    "hidden_proof",
    "client_fallout",
    "reversal",
    "payoff",
    "reversal_payoff",
]


class StructuredScene(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_number: int = Field(ge=1)
    stage: StoryStage
    narration: str = Field(min_length=1, max_length=420)
    caption: str = Field(min_length=1, max_length=72)
    characters_present: list[str] = Field(min_length=2, max_length=6)
    camera_framing: str = Field(min_length=1, max_length=120)
    scene_action_and_lighting: str = Field(min_length=1, max_length=420)

    @field_validator("narration")
    @classmethod
    def narration_is_at_most_two_sentences(cls, value: str) -> str:
        sentence_ends = sum(value.count(mark) for mark in ".!?")
        if sentence_ends > 2:
            raise ValueError("narration must contain one or two concise sentences")
        return value.strip()

    @field_validator("caption")
    @classmethod
    def caption_is_short(cls, value: str) -> str:
        if len(value.split()) > 8:
            raise ValueError("captions must contain no more than eight words")
        return value.strip()


class StructuredStory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=100)
    premise: str = Field(min_length=1, max_length=360)
    setting: str = Field(min_length=1, max_length=240)
    art_style: str = Field(min_length=1, max_length=220)
    characters: list[LockedCharacter] = Field(min_length=2, max_length=6)
    scenes: list[StructuredScene] = Field(min_length=3, max_length=14)

    @model_validator(mode="after")
    def scenes_use_locked_characters(self) -> StructuredStory:
        names = [character.name for character in self.characters]
        if len(set(name.casefold() for name in names)) != len(names):
            raise ValueError("character names must be unique")
        allowed = {name.casefold() for name in names}
        for expected_number, scene in enumerate(self.scenes, 1):
            if scene.scene_number != expected_number:
                raise ValueError("scene_number values must be sequential starting at 1")
            if any(name.casefold() not in allowed for name in scene.characters_present):
                raise ValueError("characters_present must use names from the locked character list")
            if len({name.casefold() for name in scene.characters_present}) < 2:
                raise ValueError("each scene must include at least two distinct characters")
        return self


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
    output_path: Path | None = None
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
    scene_number: int = 0
    stage: str = ""
    characters_present: tuple[str, ...] = ()
    camera_framing: str = ""
    scene_action_and_lighting: str = ""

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
    premise: str = ""
    setting: str = ""
    art_style: str = ""
    characters: tuple[LockedCharacter, ...] = ()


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
    """Provider boundary for image generation."""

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
