"""Configuration loading: YAML for behaviour, environment variables for secrets."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Mapping

import yaml

MAX_TOPICS = 15  # keeps the Slack message under Block Kit's 50-block limit
KNOWN_PROVIDERS = ("gemini", "groq")


class ConfigError(ValueError):
    """Raised when config.yaml or the environment is invalid."""


@dataclass(frozen=True)
class Weights:
    """Relative weights of the topic ranking signals."""

    performance: float = 0.4
    coverage: float = 0.25
    novelty: float = 0.2
    search_demand: float = 0.15


@dataclass(frozen=True)
class NicheConfig:
    """Everything that defines one tracked niche."""

    name: str
    channels: tuple[str, ...]
    search_keywords: tuple[str, ...] = ()
    lookback_hours: int = 72
    topics: int = 5
    candidate_videos: int = 40
    min_duration_sec: int = 61
    video_format: str = "all"
    include_shorts: bool = True
    include_long: bool = True
    shorts_max_duration_sec: int = 180
    shorts_weight: float = 1.15
    velocity_weight: float = 0.55
    age_decay_days: float = 7.0
    search_results_per_keyword: int = 15
    max_discovered_channels: int = 30
    comments_per_video: int = 10
    region_code: str | None = None
    language: str | None = None
    slack_webhook_env: str = "SLACK_WEBHOOK_URL"
    weights: Weights = field(default_factory=Weights)


@dataclass(frozen=True)
class LlmConfig:
    """LLM provider order and model names."""

    providers: tuple[str, ...] = KNOWN_PROVIDERS
    gemini_model: str = "gemini-3.8-flash"
    gemini_fallback_models: tuple[str, ...] = ()  # tried in order when gemini_model is overloaded
    groq_model: str = "llama-3.3-70b-versatile"
    temperature: float = 0.4


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration."""

    niches: tuple[NicheConfig, ...]
    llm: LlmConfig
    state_path: Path = Path("data/trend_state.json")
    quota_budget: int = 8000
    dedup_days: int = 7
    retention_days: int = 14


@dataclass(frozen=True)
class Secrets:
    """API keys read from the environment. Empty values are treated as missing."""

    youtube_api_key: str
    gemini_api_key: str | None = None
    groq_api_key: str | None = None

    @staticmethod
    def from_env(env: Mapping[str, str] = os.environ) -> "Secrets":
        """Read secrets; only the YouTube key is mandatory."""
        youtube = env.get("YT_API_KEY", "").strip()
        if not youtube:
            raise ConfigError("YT_API_KEY is not set")
        return Secrets(
            youtube_api_key=youtube,
            gemini_api_key=env.get("GEMINI_API_KEY", "").strip() or None,
            groq_api_key=env.get("GROQ_API_KEY", "").strip() or None,
        )


def _build(cls, raw: Mapping, context: str):
    """Instantiate a dataclass from a mapping, rejecting unknown keys (catches typos)."""
    allowed = {f.name for f in fields(cls)}
    unknown = set(raw) - allowed
    if unknown:
        raise ConfigError(f"{context}: unknown key(s) {sorted(unknown)}")
    return cls(**raw)


def _parse_niche(raw: Mapping, index: int) -> NicheConfig:
    """Validate and build one niche block."""
    context = f"niches[{index}]"
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{context} must be a mapping")
    data = dict(raw)
    data["channels"] = tuple(str(c).strip() for c in data.get("channels") or () if str(c).strip())
    data["search_keywords"] = tuple(
        str(k).strip() for k in data.get("search_keywords") or () if str(k).strip()
    )
    data["weights"] = _build(Weights, data.get("weights") or {}, f"{context}.weights")
    niche = _build(NicheConfig, data, context)

    if not niche.name:
        raise ConfigError(f"{context}: name is required")
    if not niche.channels and not niche.search_keywords:
        raise ConfigError(f"{context}: needs at least one channel or search keyword")
    if not 1 <= niche.topics <= MAX_TOPICS:
        raise ConfigError(f"{context}: topics must be between 1 and {MAX_TOPICS}")
    if niche.lookback_hours < 1 or niche.candidate_videos < 1:
        raise ConfigError(f"{context}: lookback_hours and candidate_videos must be positive")
    if not isinstance(niche.video_format, str) or niche.video_format not in {"all", "shorts", "long_form"}:
        raise ConfigError(f"{context}: video_format must be all, shorts, or long_form")
    if not isinstance(niche.include_shorts, bool) or not isinstance(niche.include_long, bool):
        raise ConfigError(f"{context}: include_shorts and include_long must be booleans")
    if not niche.include_shorts and not niche.include_long:
        raise ConfigError(f"{context}: at least one of include_shorts or include_long must be true")
    if (not isinstance(niche.shorts_max_duration_sec, int) or isinstance(niche.shorts_max_duration_sec, bool)
            or niche.shorts_max_duration_sec < 1):
        raise ConfigError(f"{context}: shorts_max_duration_sec must be positive")
    if (not isinstance(niche.shorts_weight, (int, float))
            or isinstance(niche.shorts_weight, bool)
            or not math.isfinite(niche.shorts_weight) or niche.shorts_weight < 0):
        raise ConfigError(f"{context}: shorts_weight must be a non-negative number")
    if (not isinstance(niche.velocity_weight, (int, float))
            or isinstance(niche.velocity_weight, bool)
            or not math.isfinite(niche.velocity_weight) or not 0 <= niche.velocity_weight <= 1):
        raise ConfigError(f"{context}: velocity_weight must be between 0 and 1")
    if (not isinstance(niche.age_decay_days, (int, float))
            or isinstance(niche.age_decay_days, bool)
            or not math.isfinite(niche.age_decay_days) or niche.age_decay_days <= 0):
        raise ConfigError(f"{context}: age_decay_days must be positive")
    if not 1 <= niche.search_results_per_keyword <= 50:
        raise ConfigError(f"{context}: search_results_per_keyword must be between 1 and 50")
    if any(getattr(niche.weights, f.name) < 0 for f in fields(Weights)):
        raise ConfigError(f"{context}: weights must not be negative")
    return niche


def load_config(path: str | Path) -> AppConfig:
    """Load and validate config.yaml."""
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc

    settings = dict(raw.get("settings") or {})
    # Ignore obsolete DB settings from older config files; JSON is the only daily state backend.
    settings.pop("db_path", None)
    settings.pop("db_schema", None)
    legacy_novelty_days = settings.pop("novelty_days", 7)
    settings.setdefault("dedup_days", legacy_novelty_days)
    settings.setdefault("retention_days", 14)
    if (not isinstance(settings["dedup_days"], int) or isinstance(settings["dedup_days"], bool)
            or settings["dedup_days"] < 1):
        raise ConfigError("settings.dedup_days must be positive")
    if (not isinstance(settings["retention_days"], int) or isinstance(settings["retention_days"], bool)
            or settings["retention_days"] < settings["dedup_days"]):
        raise ConfigError("settings.retention_days must be an integer at least as large as dedup_days")
    llm_raw = dict(raw.get("llm") or {})
    for key in ("providers", "gemini_fallback_models"):
        if key in llm_raw:
            llm_raw[key] = tuple(str(v) for v in llm_raw[key] or ())
    llm = _build(LlmConfig, llm_raw, "llm")
    bad = [p for p in llm.providers if p not in KNOWN_PROVIDERS]
    if bad:
        raise ConfigError(f"llm.providers: unknown provider(s) {bad}; use {list(KNOWN_PROVIDERS)}")

    niches = tuple(_parse_niche(n, i) for i, n in enumerate(raw.get("niches") or ()))
    if not niches:
        raise ConfigError("at least one niche is required")
    names = [n.name for n in niches]
    if len(names) != len(set(names)):
        raise ConfigError("niche names must be unique")

    state_path = settings.get("state_path", "data/trend_state.json")
    if not isinstance(state_path, (str, Path)) or not str(state_path).strip():
        raise ConfigError("settings.state_path must be a non-empty path")
    settings["state_path"] = Path(state_path)
    config = _build(AppConfig, {**settings, "niches": niches, "llm": llm}, "settings")
    return config
