"""Pillow-based scene validation, normalization, and caption rendering."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageStat

from .models import AutoShortsError, ImageGenerationError


def valid_cached_image(path: Path) -> bool:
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


def normalize_scene_image(path: Path, width: int, height: int) -> None:
    try:
        with Image.open(path) as source:
            if source.size == (width, height):
                return
            image = ImageOps.fit(
                source.convert("RGB"),
                (width, height),
                method=Image.Resampling.LANCZOS,
            )
        image.save(path, format="PNG", optimize=True)
    except (OSError, ValueError) as exc:
        raise ImageGenerationError(
            f"could not normalize scene image {path}: {exc}"
        ) from exc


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


def render_overlay_image(
    source_path: Path,
    overlay_text: str,
    output_path: Path,
    width: int,
    height: int,
) -> Path:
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
