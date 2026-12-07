import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image

import yt_trends.ui_app as ui_app

PATH_SLUG = "ab12CD34ef56"


@pytest.fixture
def ui_config(tmp_path):
    source = Path(__file__).parents[1] / "config.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    output_dir = tmp_path / "shorts"
    config["auto_shorts"]["output_dir"] = str(output_dir)
    config["auto_shorts"]["channels"]["story_board"]["output_dir"] = str(
        output_dir / "story_board"
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_path, output_dir / "story_board"


def _fake_run_story(output_dir, captured):
    def run_story(config, **kwargs):
        captured.append((config, kwargs))
        run_dir = output_dir / "runs" / "manual-test-run"
        run_dir.mkdir(parents=True, exist_ok=True)
        run_id = "a" * 16
        (run_dir / "run.json").write_text(
            json.dumps({"run_id": run_id}), encoding="utf-8"
        )
        (run_dir / "manifest.json").write_text(
            json.dumps({"status": "completed"}), encoding="utf-8"
        )
        video_path = run_dir / "final_short.mp4"
        video_path.write_bytes(b"test video")
        return SimpleNamespace(
            run_id=run_id,
            story=SimpleNamespace(title="The Earned Comeback"),
            run_dir=run_dir,
            video_path=video_path,
        )

    return run_story


def test_root_and_unknown_paths_are_404_and_slug_serves_ui(monkeypatch):
    monkeypatch.setenv("UI_PATH_SLUG", PATH_SLUG)
    client = TestClient(ui_app.create_app())

    root = client.get("/")
    wrong_slug = client.get("/wrongslug123")
    unknown_path = client.get(f"/{PATH_SLUG}/unknown")
    page = client.get(f"/{PATH_SLUG}")

    assert root.status_code == 404
    assert root.text == "Not Found"
    assert wrong_slug.status_code == 404
    assert unknown_path.status_code == 404
    assert page.status_code == 200
    assert 'name="reference_image"' in page.text
    assert 'name="story_outline"' in page.text
    assert 'name="secret_phrase"' not in page.text
    assert 'action="/generate"' in page.text


def test_unset_path_slug_fails_closed(monkeypatch):
    monkeypatch.delenv("UI_PATH_SLUG", raising=False)
    monkeypatch.setattr(ui_app, "load_dotenv", lambda *args, **kwargs: None)
    client = TestClient(ui_app.create_app())

    assert client.get("/").status_code == 404
    assert client.get(f"/{PATH_SLUG}").status_code == 404


def test_generation_and_download_work_directly_without_slug_or_phrase(
    ui_config, monkeypatch
):
    config_path, output_dir = ui_config
    calls = []
    monkeypatch.delenv("UI_PATH_SLUG", raising=False)
    monkeypatch.delenv("UI_SECRET_PHRASE", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(ui_app, "run_story", _fake_run_story(output_dir, calls))
    monkeypatch.setattr(
        ui_app,
        "_describe_reference_image",
        lambda data, mime, model, key: "Warm office lighting and teal clothing.",
    )
    image = Image.new("RGB", (40, 30), (10, 130, 170))
    payload = io.BytesIO()
    image.save(payload, format="PNG")
    client = TestClient(ui_app.create_app(config_path))

    generation = client.post(
        "/generate",
        data={"story_outline": "A loyal analyst proves the value of her work."},
        files={"reference_image": ("reference.png", payload.getvalue(), "image/png")},
    )

    assert generation.status_code == 200
    assert "The Earned Comeback" in generation.text
    assert '/videos/aaaaaaaaaaaaaaaa' in generation.text
    assert calls[0][1]["channel"] == "story_board"
    assert calls[0][1]["topic"] == "A loyal analyst proves the value of her work."
    assert calls[0][1]["idea_prompt"] == "Warm office lighting and teal clothing."
    assert calls[0][1]["force"] is True

    download = client.get("/videos/aaaaaaaaaaaaaaaa")
    assert download.status_code == 200
    assert download.content == b"test video"


def test_download_finds_video_in_configured_output_override(
    ui_config, tmp_path, monkeypatch
):
    config_path, _ = ui_config
    output_dir = tmp_path / "configured-output" / "story_board"
    run_id = "b" * 16
    run_dir = output_dir / "runs" / "completed-run"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps({"run_id": run_id}), encoding="utf-8"
    )
    (run_dir / "manifest.json").write_text(
        json.dumps({"status": "completed"}), encoding="utf-8"
    )
    (run_dir / "final_short.mp4").write_bytes(b"configured output video")
    monkeypatch.setenv("AUTO_SHORTS_OUTPUT_DIR", str(output_dir.parent))
    monkeypatch.delenv("OUTPUT_DIR", raising=False)
    client = TestClient(ui_app.create_app(config_path))

    response = client.get(f"/videos/{run_id}")

    assert response.status_code == 200
    assert response.content == b"configured output video"
