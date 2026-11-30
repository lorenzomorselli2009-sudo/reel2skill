"""Deterministic zero-network heuristic perception provider for offline use and testing."""

from __future__ import annotations

import json
import re
from enum import Enum
from pathlib import Path
from types import UnionType
from typing import Any, TypeVar, Union, get_args, get_origin

from PIL import Image
from pydantic import BaseModel

from reel2skill.config import Reel2SkillSettings
from reel2skill.interfaces import MultimodalProvider
from reel2skill.perception.fusion import find_and_load_sidecar_transcript
from reel2skill.schemas import (
    DiscoveryReport,
    DiscussResponse,
    ExtractedKeyframe,
    LearnPlaybook,
    PlaybookStep,
    SkillDraft,
    TimestampCitation,
    TranscriptSegment,
    VideoMetadata,
    VisualObservation,
    format_timestamp,
)
from reel2skill.security.paths import is_reparse_or_symlink, safe_read_text

T = TypeVar("T", bound=BaseModel)

_TIMELINE_HEADING_RE = re.compile(r"^###\s+\[(\d{2}:\d{2})\]")
_BACKTICK_CMD_RE = re.compile(r"`([^`\n]{2,120})`")
_TITLE_LINE_RE = re.compile(r"^#\s*Video:\s*(.+)$", re.MULTILINE)
_QUESTION_LINE_RE = re.compile(r"^(?:Question|User question)\s*:\s*(.+)$", re.MULTILINE | re.I)


def _slugify(value: str, fallback: str = "reel-skill") -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    if len(slug) < 2:
        slug = fallback
    return slug[:63].strip("-") or fallback


def _parse_timestamp_label(label: str) -> float:
    parts = label.split(":")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return int(parts[0]) * 60.0 + int(parts[1])
    return 0.0


def _extract_prompt_signals(user_prompt: str) -> dict[str, Any]:
    title_match = _TITLE_LINE_RE.search(user_prompt)
    title = title_match.group(1).strip() if title_match else "Untitled Video"

    question_match = _QUESTION_LINE_RE.search(user_prompt)
    question = question_match.group(1).strip() if question_match else None

    citations: list[TimestampCitation] = []
    sections: list[tuple[str, float, str]] = []
    current_label = "00:00"
    current_secs = 0.0
    current_lines: list[str] = []

    for line in user_prompt.splitlines():
        heading = _TIMELINE_HEADING_RE.match(line.strip())
        if heading:
            if current_lines:
                sections.append((current_label, current_secs, " ".join(current_lines).strip()))
                current_lines = []
            current_label = heading.group(1)
            current_secs = _parse_timestamp_label(current_label)
        elif line.strip().startswith("- **"):
            cleaned = re.sub(r"^-\s*\*\*[^*]+\*\*:\s*", "", line.strip())
            if cleaned:
                current_lines.append(cleaned)

    if current_lines:
        sections.append((current_label, current_secs, " ".join(current_lines).strip()))

    for label, secs, evidence in sections[:5]:
        citations.append(
            TimestampCitation(
                timestamp_seconds=secs,
                timestamp_label=label,
                evidence=evidence[:180],
            )
        )

    commands: list[str] = []
    for match in _BACKTICK_CMD_RE.findall(user_prompt):
        cmd = match.strip()
        if any(
            cmd.startswith(prefix)
            for prefix in (
                "uv ",
                "pip ",
                "pipx ",
                "npm ",
                "npx ",
                "cargo ",
                "brew ",
                "docker ",
                "git ",
                "gh ",
                "python ",
            )
        ):
            if cmd not in commands:
                commands.append(cmd)

    return {
        "title": title,
        "question": question,
        "citations": citations,
        "sections": sections,
        "commands": commands,
    }


def _default_value_for_annotation(annotation: Any) -> Any:
    origin = get_origin(annotation)
    if origin in (Union, UnionType):
        args = [arg for arg in get_args(annotation) if arg is not type(None)]
        if type(None) in get_args(annotation):
            return None
        if args:
            return _default_value_for_annotation(args[0])
    if origin in (list, set, tuple):
        return []
    if origin is dict:
        return {}
    if isinstance(annotation, type):
        if issubclass(annotation, BaseModel):
            return _build_generic_model(annotation)
        if issubclass(annotation, Enum):
            return next(iter(annotation))
        if annotation is str:
            return "offline-heuristic"
        if annotation is bool:
            return False
        if annotation is int:
            return 1
        if annotation is float:
            return 0.0
        if annotation is Path:
            return Path(".")
    return None


def _build_generic_model(model_cls: type[T]) -> T:
    values: dict[str, Any] = {}
    for field_name, field_info in model_cls.model_fields.items():
        if not field_info.is_required():
            continue
        values[field_name] = _default_value_for_annotation(field_info.annotation)
    return model_cls.model_validate(values)


class HeuristicProvider(MultimodalProvider):
    """Deterministic offline provider using local metadata, sidecars, and Pillow."""

    def __init__(self, settings: Reel2SkillSettings | None = None) -> None:
        self.settings = settings or Reel2SkillSettings()

    @property
    def name(self) -> str:
        return "heuristic"

    def transcribe_audio(
        self, audio_path: Path, duration_seconds: float = 0.0
    ) -> list[TranscriptSegment]:
        return find_and_load_sidecar_transcript(audio_path, duration_seconds=duration_seconds)

    def analyze_keyframes(
        self, keyframes: list[ExtractedKeyframe], metadata: VideoMetadata
    ) -> list[VisualObservation]:
        observations: list[VisualObservation] = []
        for kf in keyframes:
            width = metadata.width or 0
            height = metadata.height or 0
            if kf.image_path.is_file() and not is_reparse_or_symlink(kf.image_path):
                try:
                    with Image.open(kf.image_path) as img:
                        width, height = img.size
                except (OSError, Image.DecompressionBombError):
                    pass

            ocr_data = self._load_ocr_sidecar(kf.image_path)
            default_ui = (
                f"Keyframe #{kf.index} ({width}x{height}) at "
                f"{format_timestamp(kf.timestamp_seconds)}"
            )
            observations.append(
                VisualObservation(
                    timestamp_seconds=kf.timestamp_seconds,
                    frame_path=kf.image_path,
                    ocr_text=str(ocr_data.get("ocr_text", "")),
                    ui_context=str(ocr_data.get("ui_context", default_ui)),
                    detected_code_or_commands=[
                        str(c)
                        for c in ocr_data.get("detected_code_or_commands", [])
                        if str(c).strip()
                    ],
                    visual_entities=[
                        str(e) for e in ocr_data.get("visual_entities", []) if str(e).strip()
                    ],
                )
            )
        return observations

    @staticmethod
    def _load_ocr_sidecar(image_path: Path) -> dict[str, Any]:
        for candidate in (
            image_path.with_suffix(".ocr.json"),
            Path(f"{image_path}.ocr.json"),
        ):
            if candidate.is_file() and not is_reparse_or_symlink(candidate):
                try:
                    loaded = json.loads(safe_read_text(candidate, max_bytes=2 * 1024 * 1024))
                    if isinstance(loaded, dict):
                        return loaded
                except (OSError, ValueError, json.JSONDecodeError):
                    return {}
        return {}

    def generate_structured(
        self, system_prompt: str, user_prompt: str, response_model: type[T]
    ) -> T:
        del system_prompt
        signals = _extract_prompt_signals(user_prompt)
        title: str = signals["title"]
        sections: list[tuple[str, float, str]] = signals["sections"]
        commands: list[str] = signals["commands"]
        citations: list[TimestampCitation] = signals["citations"]

        if issubclass(response_model, DiscussResponse):
            summary = (
                f"Offline heuristic summary for '{title}' "
                f"covering {len(sections)} timeline event(s)."
            )
            answer_parts = [f"[{lbl}] {txt}" for lbl, _, txt in sections[:4] if txt]
            answer = (
                " ".join(answer_parts)
                if answer_parts
                else f"Analyzed '{title}' offline without a cloud LLM."
            )
            takeaways = [txt[:140] for _, _, txt in sections[:3] if txt] or [
                f"Extracted {len(commands)} command(s) from timeline."
            ]
            result: BaseModel = DiscussResponse(
                question=signals["question"],
                video_summary=summary,
                answer=answer,
                key_takeaways=takeaways,
                citations=citations,
                suggested_followups=[
                    "What tools or repositories are referenced in this video?",
                    "Can you generate a step-by-step playbook from this video?",
                ],
            )
            return response_model.model_validate(result.model_dump())

        if issubclass(response_model, DiscoveryReport):
            result = DiscoveryReport(
                video_title=title,
                summary=f"Offline discovery report for '{title}'.",
                entities=[],
            )
            return response_model.model_validate(result.model_dump())

        if issubclass(response_model, LearnPlaybook):
            steps = [
                PlaybookStep(
                    step_number=idx + 1,
                    title=f"Step {idx + 1} ({lbl})",
                    instruction=txt or f"Review video segment at {lbl}.",
                    commands=commands if idx == 0 else [],
                    expected_outcome="Step matches the workflow shown in the video.",
                    timestamp_seconds=secs,
                    timestamp_label=lbl,
                )
                for idx, (lbl, secs, txt) in enumerate(sections[:6])
            ]
            if not steps:
                steps = [
                    PlaybookStep(
                        step_number=1,
                        title="Review extracted workflow",
                        instruction=f"Follow the steps demonstrated in '{title}'.",
                        commands=commands,
                        expected_outcome="Workflow completes without errors.",
                    )
                ]
            result = LearnPlaybook(
                title=f"Playbook: {title}",
                objective=f"Reproduce the workflow demonstrated in '{title}'.",
                prerequisites=["Python 3.11+ or relevant runtime shown in video"],
                steps=steps,
                verification_checklist=["Confirm expected outputs match the video demonstration."],
                pitfalls=["Generated offline using HeuristicProvider; verify commands manually."],
            )
            return response_model.model_validate(result.model_dump())

        if issubclass(response_model, SkillDraft):
            slug = _slugify(title)
            cmd_block = (
                "\n".join(f"- `{cmd}`" for cmd in commands) if commands else "- None detected"
            )
            instructions = (
                f"# {title}\n\n"
                "## Instructions\n"
                f"Apply the workflow demonstrated in **{title}**.\n\n"
                f"## Detected Commands\n{cmd_block}\n"
            )
            result = SkillDraft(
                name=slug,
                description=f"Reusable skill distilled offline from '{title}'.",
                triggers=[title.lower(), slug],
                instructions_markdown=instructions,
                examples_markdown=f"Run workflow from '{title}' on a matching task.",
                scripts=[],
                source_video=title,
            )
            return response_model.model_validate(result.model_dump())

        return _build_generic_model(response_model)
