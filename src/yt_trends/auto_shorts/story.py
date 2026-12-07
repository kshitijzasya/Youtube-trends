"""Structured workplace story generation, parsing, and validation."""
from __future__ import annotations

import json
import re
from typing import Any

from ..llm import FallbackLlm, LlmError
from .models import (
    AutoShortsError,
    ChannelProfile,
    GEMINI_STORY_SCHEMA,
    GeneratedTopic,
    LockedCharacter,
    StoryScene,
    StoryScript,
    StructuredStory,
)

_STORY_BEATS = ("setup", "rising_tension", "turning_point", "resolution")
_STAGE_ORDER = {
    "earned_value": 0,
    "conflict": 1,
    "hidden_proof": 2,
    "client_fallout": 3,
    "reversal": 4,
    "reversal_payoff": 5,
    "payoff": 6,
}
_STRUCTURED_FIELDS = (
    "title", "premise", "setting", "art_style", "characters", "scenes"
)


def generate_topic(client: FallbackLlm, niche: str) -> GeneratedTopic:
    prompt = f"""
Choose exactly one original short-video story idea in this niche: {niche}
Return JSON only:
{{"topic":"short premise","image_prompt":"visual idea"}}
The premise should have a clear human stake, visual potential, and an emotional turn.
""".strip()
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


def _word_range_for_duration(max_seconds: int) -> tuple[int, int]:
    if max_seconds == 20:
        return (45, 55)
    return (max(8, round(max_seconds * 2.25)), max(12, round(max_seconds * 2.75)))


def _validate_scene_count(
    scenes: tuple[StoryScene, ...], word_range: tuple[int, int] | None,
    expected_range: tuple[int, int] | None,
) -> None:
    allowed = expected_range or ((3, 4) if word_range == (45, 55) else (10, 14))
    if not allowed[0] <= len(scenes) <= allowed[1]:
        if word_range == (45, 55):
            raise AutoShortsError("20-second sample stories must contain three or four scenes")
        raise AutoShortsError(
            f"full stories must contain {allowed[0]}-{allowed[1]} scenes"
        )
    if word_range:
        narration_words = sum(len(scene.narration.split()) for scene in scenes)
        if not word_range[0] <= narration_words <= word_range[1]:
            raise AutoShortsError(
                f"story narration must contain {word_range[0]}-{word_range[1]} words; "
                f"received {narration_words}"
            )


def _validate_story_stages(
    stages: list[str], word_range: tuple[int, int] | None
) -> None:
    try:
        ordered = [_STAGE_ORDER[stage] for stage in stages]
    except KeyError as exc:
        raise AutoShortsError(f"unknown story stage: {exc.args[0]!r}") from None
    if ordered != sorted(ordered):
        raise AutoShortsError("story stages must progress from conflict through payoff")
    present = set(stages)
    if word_range == (45, 55):
        if "hidden_proof" not in present or not (
            "reversal_payoff" in present
            or {"reversal", "payoff"}.issubset(present)
        ):
            raise AutoShortsError(
                "sample story must include hidden proof and a reversal/payoff"
            )
        if not ({"conflict", "earned_value"} & present):
            raise AutoShortsError("sample story must establish workplace conflict")
        return
    required = {
        "earned_value", "conflict", "hidden_proof",
        "client_fallout", "reversal", "payoff",
    }
    if not required.issubset(present):
        raise AutoShortsError(
            "full workplace story must cover earned value, conflict, hidden proof, "
            "client fallout, reversal, and payoff"
        )


def _structured_script(
    data: dict[str, Any],
    word_range: tuple[int, int] | None,
    expected_scene_range: tuple[int, int] | None,
) -> StoryScript:
    try:
        story = StructuredStory.model_validate(
            {key: data[key] for key in _STRUCTURED_FIELDS}
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise AutoShortsError(f"Gemini returned an invalid structured story: {exc}") from None

    scenes = tuple(
        StoryScene(
            beat=_stage_beat(scene.stage),
            narration=scene.narration.strip(),
            overlay_text=scene.caption.strip(),
            scene_prompt="",
            scene_number=scene.scene_number,
            stage=scene.stage,
            characters_present=tuple(scene.characters_present),
            camera_framing=scene.camera_framing.strip(),
            scene_action_and_lighting=scene.scene_action_and_lighting.strip(),
        )
        for scene in story.scenes
    )
    _validate_scene_count(scenes, word_range, expected_scene_range)
    _validate_story_stages([scene.stage for scene in story.scenes], word_range)
    return StoryScript(
        title=story.title.strip(),
        scenes=scenes,
        premise=story.premise.strip(),
        setting=story.setting.strip(),
        art_style=story.art_style.strip(),
        characters=tuple(story.characters),
    )


def _stage_beat(stage: str) -> str:
    if stage == "earned_value":
        return "setup"
    if stage == "conflict":
        return "rising_tension"
    if stage in {"hidden_proof", "client_fallout"}:
        return "turning_point"
    return "resolution"


def parse_story_script(
    text: str,
    word_range: tuple[int, int] | None = None,
    expected_scene_range: tuple[int, int] | None = None,
) -> StoryScript:
    """Validate structured story output while retaining cached legacy-script support."""
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    try:
        data = json.loads(cleaned)
    except (ValueError, AttributeError):
        raise AutoShortsError("Gemini returned invalid story JSON") from None
    if not isinstance(data, dict):
        raise AutoShortsError("Gemini story response must be a JSON object")

    if all(key in data for key in _STRUCTURED_FIELDS):
        return _structured_script(data, word_range, expected_scene_range)

    try:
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
        for index, row in enumerate(rows, 1):
            beat, narration = row["beat"], row["narration"]
            caption = row.get("overlay_text", row.get("caption_text"))
            visual = row.get("scene_prompt", row.get("visual_prompt"))
            if not all(isinstance(value, str) for value in (beat, narration, caption, visual)):
                raise ValueError
            scenes_list.append(
                StoryScene(
                    beat=beat,
                    narration=narration.strip(),
                    overlay_text=caption.strip(),
                    scene_prompt=visual.strip(),
                    scene_number=row.get("scene_number", index),
                    stage=row.get("stage", beat),
                )
            )
        scenes = tuple(scenes_list)
    except (ValueError, KeyError, TypeError, AttributeError):
        raise AutoShortsError(
            "Gemini returned an invalid story; expected title and structured scenes"
        ) from None
    if any(not all((scene.narration, scene.caption_text, scene.visual_prompt)) for scene in scenes):
        raise AutoShortsError("every story scene needs narration, caption_text, and visual_prompt")
    if word_range == (45, 55) and any(len(scene.caption_text.split()) > 8 for scene in scenes):
        raise AutoShortsError("20-second sample captions must contain no more than eight words")
    _validate_scene_count(scenes, word_range, expected_scene_range or (4, 14))
    beat_positions = []
    for scene in scenes:
        if scene.beat not in _STORY_BEATS:
            raise AutoShortsError(f"unknown story beat: {scene.beat!r}")
        beat_positions.append(_STORY_BEATS.index(scene.beat))
    if (
        not all(beat in beat_positions for beat in range(len(_STORY_BEATS)))
        or beat_positions != sorted(beat_positions)
    ):
        raise AutoShortsError(
            "story scenes must cover setup, rising_tension, turning_point, resolution in order"
        )
    return StoryScript(title=title.strip(), scenes=scenes)


def generate_story(
    client: FallbackLlm,
    profile: ChannelProfile,
    topic: str | None = None,
    max_seconds: int | None = None,
    idea_prompt: str | None = None,
) -> StoryScript:
    """Generate an original workplace comeback story using Gemini's JSON schema mode."""
    sample_mode = max_seconds == 20
    scene_range = (3, 4) if sample_mode else (10, 14)
    word_range = (45, 55) if sample_mode else None
    scene_count_instruction = (
        "Generate exactly 3 or 4 scenes. Write 45-55 spoken narration words total."
        if sample_mode else "Generate 10 to 14 scenes."
    )
    topic_request = f"\nSelected story topic: {topic}" if topic else ""
    idea_request = f"\nGemini-generated visual idea: {idea_prompt}" if idea_prompt else ""
    workplace_arc = ""
    if profile.name == "story_board":
        workplace_arc = """
Use this workplace loyalty/comeback progression. Full stories should give each stage one or more
distinct scenes, in order:
1. earned_value: establish a loyal employee's concrete work, sacrifice, and the proof of their value;
2. conflict: show unfair dismissal, denied credit, or pushback after the employee sets a fair boundary;
3. hidden_proof: reveal specific records, expertise, or backstory that changes how the conflict is seen;
4. client_fallout: make the client or workplace consequence tangible and show coworkers reacting;
5. reversal: let the proof force a credible shift in power or accountability;
6. payoff: deliver a decisive comeback, recognition, or better opportunity.
For a 3-scene sample combine earned value with conflict in scene 1, hidden proof in scene 2, and
reversal/payoff in scene 3. For a 4-scene sample use earned value, conflict, hidden proof/client
fallout, and reversal/payoff in order.
Every narration is one or two concise sentences with a concrete action, immediate consequence, and
one short, original line of dialogue. Keep the locked character descriptions unchanged throughout.
""".strip()
    sample_style = (
        "\nMake the sample a 2D comic story with clean expressive line art, bold outlines, and flat cel colors."
        if sample_mode else ""
    )
    prompt = f"""
Create an original vertical story short for channel {profile.name}, in this niche:
{profile.niche}
Keep this character continuity anchor stable across the story:
{profile.character_style_anchor}
{topic_request}
{idea_request}
{workplace_arc}
{sample_style}

Return a single JSON object matching the supplied schema. {scene_count_instruction}
Keep narration to 1-2 concise sentences per scene. Each on-screen caption should be 2-8 words,
lower-safe-zone readable, and summarize its own narration beat. Reuse at least two locked characters
in every scene, and list their exact names in characters_present.
Set camera_framing to a static medium-wide or two-character composition. In scene_action_and_lighting
include a distinct visible action/reaction, office layout or meeting-room details, desks and props,
coworkers, and lighting/mood. Keep art_style and character descriptions stable for the whole story.
Use original characters and dialogue; do not copy any existing video's plot or lines.
""".strip()
    try:
        structured_call = getattr(client, "complete_structured_json", None)
        data = (
            structured_call(prompt, GEMINI_STORY_SCHEMA)
            if structured_call is not None
            else client.complete_json(prompt)
        )
    except LlmError as exc:
        raise AutoShortsError(f"Gemini story generation failed: {exc}") from exc
    if not isinstance(data, dict):
        raise AutoShortsError("Gemini returned an invalid story response")
    return parse_story_script(
        json.dumps(data),
        word_range=word_range,
        expected_scene_range=scene_range,
    )
