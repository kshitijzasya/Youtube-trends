"""Config loading and validation."""
from pathlib import Path

import pytest

from yt_trends.config import ConfigError, Secrets, load_config

ROOT = Path(__file__).resolve().parents[1]


def write(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return path


def test_shipped_config_is_valid():
    """The shipped 2BitDefence settings enable and weight both media formats."""
    config = load_config(ROOT / "config.yaml")
    assert config.niches
    defence = next(niche for niche in config.niches if niche.name == "2BitDefence")
    assert defence.video_format == "all"
    assert defence.include_shorts and defence.include_long
    assert defence.shorts_weight > 1
    assert defence.min_duration_sec == 1


def test_at_least_one_media_format_must_be_enabled(tmp_path):
    with pytest.raises(ConfigError, match="at least one"):
        load_config(write(
            tmp_path, "niches:\n  - name: x\n    search_keywords: [defense]\n"
                     "    include_shorts: false\n    include_long: false\n"
        ))


def test_unknown_key_is_rejected(tmp_path):
    path = write(tmp_path, "niches:\n  - name: x\n    channels: ['@a']\n    topcis: 5\n")
    with pytest.raises(ConfigError, match="topcis"):
        load_config(path)


def test_niche_needs_channels_or_keywords(tmp_path):
    with pytest.raises(ConfigError, match="at least one channel"):
        load_config(write(tmp_path, "niches:\n  - name: x\n"))


def test_unknown_provider_rejected(tmp_path):
    path = write(tmp_path, "llm:\n  providers: [openai]\nniches:\n  - name: x\n    channels: ['@a']\n")
    with pytest.raises(ConfigError, match="openai"):
        load_config(path)


def test_defaults_applied(tmp_path):
    config = load_config(write(tmp_path, "niches:\n  - name: x\n    search_keywords: [budget]\n"))
    niche = config.niches[0]
    assert niche.channels == ()
    assert niche.weights.performance == 0.4
    assert niche.video_format == "all"
    assert niche.velocity_weight == 0.55
    assert str(config.state_path) == "data/trend_state.json"
    assert config.dedup_days == 7
    assert config.retention_days == 14


def test_json_state_path_is_configurable_and_old_db_settings_are_ignored(tmp_path):
    config = load_config(write(
        tmp_path, "settings:\n  state_path: custom/state.json\n  db_path: data/old.db\n  db_schema: legacy\n"
                   "  novelty_days: 4\n"
                   "niches:\n  - name: x\n    search_keywords: [budget]\n"))
    assert config.state_path == Path("custom/state.json")
    assert config.dedup_days == 4


@pytest.mark.parametrize("value", ["podcasts", "long-form"])
def test_invalid_video_format_rejected(tmp_path, value):
    path = write(tmp_path, f"niches:\n  - name: x\n    search_keywords: [budget]\n    video_format: {value}\n")
    with pytest.raises(ConfigError, match="video_format"):
        load_config(path)


def test_retention_must_cover_dedup_window(tmp_path):
    path = write(tmp_path, "settings:\n  dedup_days: 8\n  retention_days: 7\n"
                           "niches:\n  - name: x\n    channels: ['@a']\n")
    with pytest.raises(ConfigError, match="retention_days"):
        load_config(path)


def test_secrets_from_env():
    secrets = Secrets.from_env({"YT_API_KEY": " k ", "GEMINI_API_KEY": "", "GROQ_API_KEY": "g"})
    assert (secrets.youtube_api_key, secrets.gemini_api_key, secrets.groq_api_key) == ("k", None, "g")
    assert Secrets.from_env({"YT_API_KEY": "k", "DATABASE_URL": "postgresql://unused"}).youtube_api_key == "k"
    with pytest.raises(ConfigError):
        Secrets.from_env({})
