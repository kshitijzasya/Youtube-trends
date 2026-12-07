"""Secret-path local web UI for generating story_board videos."""
from __future__ import annotations

import html
import io
import json
import logging
import os
import re
import threading
import warnings
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from google import genai
from google.genai import types
from PIL import Image, ImageOps

from .auto_shorts import (
    AutoShortsError,
    load_config,
    output_dir_candidates,
    run_story,
    select_channel,
)

ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger(__name__)
PATH_SLUG_PATTERN = re.compile(r"[A-Za-z0-9_-]{12}\Z")
MAX_REFERENCE_BYTES = 8 * 1024 * 1024
MAX_REFERENCE_PIXELS = 20_000_000
MAX_OUTLINE_CHARS = 4_000

_FORM = """
<main>
  <h1>Story Board Studio</h1>
  <p>Create a vertical workplace-comeback story video.</p>
  {message}
  <form action="/generate" method="post" enctype="multipart/form-data">
    <label for="story_outline">Story outline</label>
    <textarea id="story_outline" name="story_outline" rows="6" maxlength="4000"
              placeholder="Describe the story you want to tell" required></textarea>
    <label for="reference_image">Reference image (optional)</label>
    <input id="reference_image" name="reference_image" type="file"
           accept="image/png,image/jpeg,image/webp">
    <button type="submit">Generate video</button>
  </form>
  {result}
</main>
"""

_STYLE = """
<style>
  :root { color-scheme: light; font-family: system-ui, sans-serif; background: #f4f6fb; color: #172033; }
  body { margin: 0; padding: 3rem 1rem; }
  main { max-width: 42rem; margin: auto; padding: 2rem; background: white; border-radius: 1rem; box-shadow: 0 1rem 3rem #19264216; }
  h1 { margin-top: 0; }
  form { display: grid; gap: .75rem; margin-top: 1.5rem; }
  label { font-weight: 650; margin-top: .5rem; }
  input, textarea, button { box-sizing: border-box; width: 100%; padding: .8rem; border: 1px solid #c8cfdd; border-radius: .5rem; font: inherit; }
  textarea { resize: vertical; }
  button { margin-top: .5rem; border: 0; background: #3158d5; color: white; font-weight: 700; cursor: pointer; }
  .notice { padding: .8rem 1rem; border-radius: .5rem; background: #eef2ff; }
  .error { background: #fff0ef; color: #8d241d; }
</style>
"""


def _page(
    message: str = "",
    *,
    result: str = "",
    error: bool = False,
) -> str:
    notice = (
        f'<p class="notice{" error" if error else ""}">{html.escape(message)}</p>'
        if message
        else ""
    )
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>Story Board Studio</title>"
        f"{_STYLE}</head><body>"
        + _FORM.format(message=notice, result=result)
        + "</body></html>"
    )


def _is_ui_path(path_slug: str) -> bool:
    configured_slug = os.environ.get("UI_PATH_SLUG", "")
    return bool(
        PATH_SLUG_PATTERN.fullmatch(configured_slug)
        and path_slug == configured_slug
    )


def _validated_reference_image(data: bytes) -> tuple[bytes, str]:
    if not data:
        raise HTTPException(status_code=400, detail="The reference image is empty")
    if len(data) > MAX_REFERENCE_BYTES:
        raise HTTPException(status_code=413, detail="Reference images must be 8 MB or smaller")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as source:
                if source.format not in {"JPEG", "PNG", "WEBP"}:
                    raise HTTPException(
                        status_code=400,
                        detail="Upload a JPEG, PNG, or WebP reference image",
                    )
                if source.width * source.height > MAX_REFERENCE_PIXELS:
                    raise HTTPException(
                        status_code=400,
                        detail="Reference images must be 20 megapixels or smaller",
                    )
                source.verify()
            with Image.open(io.BytesIO(data)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
                output = io.BytesIO()
                image.save(output, format="JPEG", quality=88, optimize=True)
    except HTTPException:
        raise
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        OSError,
        ValueError,
    ) as exc:
        raise HTTPException(status_code=400, detail="The reference image is invalid") from exc
    return output.getvalue(), "image/jpeg"


def _describe_reference_image(data: bytes, mime_type: str, model: str, api_key: str) -> str:
    """Turn a validated image into concise visual guidance using Gemini text generation."""
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model,
            contents=[
                "Describe only the visible visual style, palette, setting, and character "
                "appearance as concise guidance for an original story video. Do not copy "
                "text or suggest recreating a specific person.",
                types.Part.from_bytes(data=data, mime_type=mime_type),
            ],
            config=types.GenerateContentConfig(
                response_mime_type="text/plain",
                temperature=0.2,
                max_output_tokens=180,
            ),
        )
    except Exception as exc:
        log.error("Gemini reference-image analysis failed: %s", type(exc).__name__)
        raise AutoShortsError(
            f"Gemini could not analyze the reference image ({type(exc).__name__})"
        ) from exc
    description = response.text
    if not isinstance(description, str) or not description.strip():
        raise AutoShortsError("Gemini returned no visual guidance for the reference image")
    return description.strip()[:1200]


def _resolve_video(config_path: Path, run_id: str) -> Path | None:
    if not re.fullmatch(r"[a-f0-9]{16}|[a-f0-9]{32}", run_id):
        return None
    config = load_config(config_path)
    profile = select_channel(config, "story_board")
    for output_dir in output_dir_candidates(profile.output_dir, channel=profile.name):
        runs_root = (output_dir / "runs").resolve()
        if not runs_root.is_dir():
            continue
        for run_dir in runs_root.iterdir():
            try:
                resolved_dir = run_dir.resolve()
                resolved_dir.relative_to(runs_root)
                run_metadata = json.loads(
                    (resolved_dir / "run.json").read_text(encoding="utf-8")
                )
            except (OSError, ValueError, TypeError):
                continue
            if not isinstance(run_metadata, dict) or run_metadata.get("run_id") != run_id:
                continue
            video_path = resolved_dir / "final_short.mp4"
            manifest_path = resolved_dir / "manifest.json"
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                return None
            if (
                isinstance(manifest, dict)
                and manifest.get("status") == "completed"
                and video_path.is_file()
                and video_path.stat().st_size
            ):
                return video_path
            return None
    return None


def create_app(config_path: str | Path | None = None) -> FastAPI:
    """Build the UI app, optionally overriding its auto_shorts config path."""
    resolved_config = Path(config_path or ROOT / "config.yaml").resolve()
    load_dotenv(resolved_config.parent / ".env", override=False)
    app = FastAPI(
        title="Story Board Studio",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.config_path = resolved_config

    @app.get("/{path_slug}", response_class=HTMLResponse)
    def index(path_slug: str):
        if not _is_ui_path(path_slug):
            return PlainTextResponse("Not Found", status_code=404)
        return HTMLResponse(
            _page(),
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/generate", response_class=HTMLResponse)
    def generate(
        story_outline: str = Form(default=""),
        reference_image: UploadFile | None = File(default=None),
    ):
        outline = story_outline.strip()
        if not outline:
            response = HTMLResponse(
                _page(
                    "Enter a story outline to continue.",
                    error=True,
                ),
                status_code=400,
            )
            return response
        if len(outline) > MAX_OUTLINE_CHARS:
            response = HTMLResponse(
                _page(
                    "Story outlines must be 4,000 characters or shorter.",
                    error=True,
                ),
                status_code=400,
            )
            return response

        visual_guidance = ""
        try:
            if reference_image is not None and reference_image.filename:
                raw_image = reference_image.file.read(MAX_REFERENCE_BYTES + 1)
                image_bytes, mime_type = _validated_reference_image(raw_image)
                config = load_config(app.state.config_path)
                profile = select_channel(config, "story_board")
                api_key = os.environ.get(config.gemini_api_key_env, "").strip()
                if not api_key:
                    raise AutoShortsError(f"{config.gemini_api_key_env} is not set")
                visual_guidance = _describe_reference_image(
                    image_bytes, mime_type, profile.gemini_model, api_key
                )
            with app.state.generation_lock:
                result = run_story(
                    load_config(app.state.config_path),
                    channel="story_board",
                    topic=outline,
                    idea_prompt=visual_guidance,
                    force=True,
                )
            if result is None or result.video_path is None:
                raise AutoShortsError("The story pipeline did not produce a video")
            link = (
                f'<p class="notice">Ready: <strong>{html.escape(result.story.title)}</strong>'
                f' — <a href="/videos/{html.escape(result.run_id)}">Download video</a></p>'
            )
            response = HTMLResponse(
                _page(
                    "Video generation completed.",
                    result=link,
                )
            )
        except HTTPException as exc:
            response = HTMLResponse(
                _page(
                    str(exc.detail),
                    error=True,
                ),
                status_code=exc.status_code,
            )
        except AutoShortsError as exc:
            response = HTMLResponse(
                _page(str(exc), error=True),
                status_code=500,
            )
        except Exception as exc:
            log.exception("Unexpected story_board UI generation failure")
            response = HTMLResponse(
                _page(
                    f"Video generation failed ({type(exc).__name__}).",
                    error=True,
                ),
                status_code=500,
            )
        return response

    @app.get("/videos/{run_id}")
    def download_video(run_id: str):
        video_path = _resolve_video(app.state.config_path, run_id)
        if video_path is None:
            raise HTTPException(status_code=404, detail="Video not found")
        return FileResponse(
            video_path,
            media_type="video/mp4",
            filename=f"story_board-{run_id}.mp4",
            headers={"Cache-Control": "private, no-store"},
        )

    @app.api_route(
        "/{unknown_path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
    )
    def not_found(unknown_path: str):
        return PlainTextResponse("Not Found", status_code=404)

    app.state.generation_lock = threading.Lock()
    return app


app = create_app()
