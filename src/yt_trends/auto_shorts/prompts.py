"""Pollinations-safe prompt formatting for generated story scene art."""
from __future__ import annotations

import unicodedata

from .models import ChannelProfile, StoryScene, StoryScript


def sanitize_pollinations_prompt(prompt: str, *, max_length: int = 850) -> str:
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


def build_scene_prompt(
    profile: ChannelProfile,
    scene: StoryScene,
    comic_style: bool = False,
    story: StoryScript | None = None,
) -> str:
    parts: list[str] = []
    if story and story.characters:
        selected_names = {name.casefold() for name in scene.characters_present}
        characters = [
            f"{character.name} {sanitize_pollinations_prompt(character.description, max_length=65)}"
            for character in story.characters
            if not selected_names or character.name.casefold() in selected_names
        ]
        parts.extend([
            sanitize_pollinations_prompt(story.art_style, max_length=90),
            f"Character continuity {sanitize_pollinations_prompt(profile.character_style_anchor, max_length=90)}",
            f"Locked characters {' '.join(characters)}"[:170],
            f"Setting {sanitize_pollinations_prompt(story.setting, max_length=70)}",
            f"Camera framing {sanitize_pollinations_prompt(scene.camera_framing, max_length=60)}",
            f"Scene action and lighting {sanitize_pollinations_prompt(scene.scene_action_and_lighting, max_length=120)}",
        ])
    else:
        parts.extend([
            f"Scene: {scene.visual_prompt}",
            f"Visual style: {profile.story_style}",
            f"Character continuity: {profile.character_style_anchor}",
            "Medium wide two character shot with employee and coworker, clear actions and "
            "expressions, full office layout with desks or meeting room, relevant props, "
            "coworkers, lighting and mood",
        ])
    if comic_style or profile.name == "story_board" or (story and story.art_style):
        parts.append(
            "2D comic panel art style, clean expressive line art, bold outlines, flat cel colors"
        )
    parts.extend([
        "Static single-frame illustration, fixed composition, crisp details",
        "Portrait, no text, no watermark",
    ])
    return sanitize_pollinations_prompt(" ".join(parts))
