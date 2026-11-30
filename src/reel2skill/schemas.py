"""Shared Pydantic v2 data contracts across all reel2skill subsystems."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from reel2skill._path_safety import (
    SKILL_NAME_RE as SKILL_NAME_RE,
)
from reel2skill._path_safety import (
    validate_relative_script_path,
    validate_safe_slug,
)


def format_timestamp(seconds: float) -> str:
    """Format non-negative seconds as MM:SS (e.g., 65.2 -> '01:05')."""
    total = max(0, int(round(seconds)))
    minutes, secs = divmod(total, 60)
    return f"{minutes:02d}:{secs:02d}"


class CognitiveMode(StrEnum):
    DISCUSS = "discuss"
    DISCOVER = "discover"
    LEARN = "learn"
    DISTILL_TO_SKILL = "distill-to-skill"


class SourceType(StrEnum):
    LOCAL_FILE = "local_file"
    YOUTUBE = "youtube"
    TIKTOK = "tiktok"
    INSTAGRAM = "instagram"
    REMOTE_URL = "remote_url"


class EntityKind(StrEnum):
    GITHUB_REPO = "github_repo"
    LIBRARY = "library"
    CLI_TOOL = "cli_tool"
    COMMAND = "command"
    URL = "url"
    MODEL = "model"
    CONCEPT = "concept"
    CONFIG_FILE = "config_file"


class VerificationStatus(StrEnum):
    VERIFIED = "verified"
    PLAUSIBLE = "plausible"
    UNVERIFIED = "unverified"
    NOT_FOUND = "not_found"


class RiskSeverity(StrEnum):
    SAFE = "safe"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class FindingCategory(StrEnum):
    INDIRECT_PROMPT_INJECTION = "indirect_prompt_injection"
    DANGEROUS_SHELL_COMMAND = "dangerous_shell_command"
    DATA_EXFILTRATION = "data_exfiltration"
    OBFUSCATED_PAYLOAD = "obfuscated_payload"
    PRIVILEGE_ESCALATION = "privilege_escalation"
    PATH_TRAVERSAL = "path_traversal"


class VideoMetadata(BaseModel):
    source: str
    source_type: SourceType
    video_id: str
    title: str = "Untitled Video"
    uploader: str | None = None
    duration_seconds: float = 0.0
    width: int | None = None
    height: int | None = None
    description: str | None = None
    webpage_url: str | None = None


class ExtractedKeyframe(BaseModel):
    index: int
    timestamp_seconds: float = Field(ge=0.0)
    image_path: Path
    scene_score: float = 0.0
    dhash: str = ""


class MediaBundle(BaseModel):
    cache_key: str
    metadata: VideoMetadata
    video_path: Path
    audio_path: Path | None = None
    keyframes: list[ExtractedKeyframe] = Field(default_factory=list)
    cache_dir: Path
    from_cache: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class TranscriptSegment(BaseModel):
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    text: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    speaker: str | None = None


class VisualObservation(BaseModel):
    timestamp_seconds: float = Field(ge=0.0)
    frame_path: Path | None = None
    ocr_text: str = ""
    ui_context: str = ""
    detected_code_or_commands: list[str] = Field(default_factory=list)
    visual_entities: list[str] = Field(default_factory=list)


class TimelineEvent(BaseModel):
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    timestamp_label: str
    spoken_text: str = ""
    ocr_text: str = ""
    visual_summary: str = ""
    code_or_commands: list[str] = Field(default_factory=list)
    frame_path: Path | None = None


class UnifiedTimeline(BaseModel):
    cache_key: str
    metadata: VideoMetadata
    events: list[TimelineEvent] = Field(default_factory=list)
    full_transcript: str = ""
    provider_name: str = "unknown"

    def to_context_markdown(self) -> str:
        """Render the synchronized audio + visual timeline into compact Markdown context."""
        lines = [
            f"# Video: {self.metadata.title}",
            f"- Source: `{self.metadata.source}` ({self.metadata.source_type.value})",
            f"- Duration: {format_timestamp(self.metadata.duration_seconds)} "
            f"({self.metadata.duration_seconds:.1f}s)",
            f"- Provider: `{self.provider_name}`",
            "",
            "## Synchronized Timeline",
        ]
        if not self.events:
            lines.append("_No timeline events extracted._")
        for ev in self.events:
            lines.append(f"### [{ev.timestamp_label}]")
            if ev.spoken_text:
                lines.append(f"- **Audio**: {ev.spoken_text}")
            if ev.visual_summary:
                lines.append(f"- **Visual**: {ev.visual_summary}")
            if ev.ocr_text:
                lines.append(f"- **On-screen OCR**: {ev.ocr_text}")
            if ev.code_or_commands:
                cmds = ", ".join(f"`{cmd}`" for cmd in ev.code_or_commands)
                lines.append(f"- **Code/Commands**: {cmds}")
        return "\n".join(lines)


class DiscoveredEntity(BaseModel):
    name: str
    normalized_name: str
    kind: EntityKind
    description: str = ""
    canonical_url: str | None = None
    install_or_usage: str | None = None
    first_seen_seconds: float = 0.0
    timestamps_seconds: list[float] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED
    verification_note: str | None = None
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class DiscoveryReport(BaseModel):
    video_title: str
    summary: str
    entities: list[DiscoveredEntity] = Field(default_factory=list)


class TimestampCitation(BaseModel):
    timestamp_seconds: float = Field(ge=0.0)
    timestamp_label: str
    evidence: str


class DiscussResponse(BaseModel):
    question: str | None = None
    video_summary: str
    answer: str
    key_takeaways: list[str] = Field(default_factory=list)
    citations: list[TimestampCitation] = Field(default_factory=list)
    suggested_followups: list[str] = Field(default_factory=list)


class PlaybookStep(BaseModel):
    step_number: int = Field(ge=1)
    title: str
    instruction: str
    commands: list[str] = Field(default_factory=list)
    expected_outcome: str = ""
    timestamp_seconds: float = 0.0
    timestamp_label: str = "00:00"


class LearnPlaybook(BaseModel):
    title: str
    objective: str
    prerequisites: list[str] = Field(default_factory=list)
    steps: list[PlaybookStep] = Field(default_factory=list)
    verification_checklist: list[str] = Field(default_factory=list)
    pitfalls: list[str] = Field(default_factory=list)


class SupportingScript(BaseModel):
    relative_path: str
    language: str = "python"
    description: str = ""
    content: str

    @field_validator("relative_path")
    @classmethod
    def _validate_relative_path(cls, value: str) -> str:
        return validate_relative_script_path(value)


class SkillDraft(BaseModel):
    name: str
    description: str
    triggers: list[str] = Field(default_factory=list)
    instructions_markdown: str
    examples_markdown: str = ""
    scripts: list[SupportingScript] = Field(default_factory=list)
    source_video: str = ""
    rendered_skill_md: str = ""

    @field_validator("name")
    @classmethod
    def _validate_skill_name(cls, value: str) -> str:
        return validate_safe_slug(value)


class SecurityFinding(BaseModel):
    rule_id: str
    category: FindingCategory
    severity: RiskSeverity
    location: str
    matched_text: str
    explanation: str
    remediation: str = ""


class SecurityReport(BaseModel):
    passed: bool
    blocked: bool = False
    max_severity: RiskSeverity = RiskSeverity.SAFE
    requires_human_confirmation: bool = True
    findings: list[SecurityFinding] = Field(default_factory=list)
    preview_diff: str = ""
    summary: str = ""


class DistillResult(BaseModel):
    skill_draft: SkillDraft
    security_report: SecurityReport
    saved_path: Path | None = None
    approved_by_human: bool = False
    content_digest: str = ""
    preview_id: str | None = None
