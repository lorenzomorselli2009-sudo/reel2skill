"""Deterministic renderer for portable SKILL.md agent skill documents."""

from __future__ import annotations

import re
import unicodedata

import yaml

from reel2skill.schemas import SKILL_NAME_RE, SkillDraft
from reel2skill.security.paths import is_windows_reserved_name

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_HASHTAG_RE = re.compile(r"(?:^|(?<=\s))#[A-Za-z0-9_]+")
_CONTROL_AND_INVISIBLE_RE = re.compile(
    r"[\x00-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2060-\u2069\u00ad\ufeff\U000e0000-\U000e007f]"
)
_WHITESPACE_RE = re.compile(r"\s+")


def _sanitize_inline_text(value: str, *, max_len: int = 500, strip_backticks: bool = False) -> str:
    """Collapse newlines, strip control/invisible characters, and bound length."""
    cleaned = _CONTROL_AND_INVISIBLE_RE.sub(" ", value or "")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if strip_backticks:
        cleaned = cleaned.replace("`", "'")
    # Neutralize standalone YAML document markers if they appear as the entire value
    if cleaned in {"---", "..."}:
        cleaned = "workflow"
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip()
    return cleaned


class SkillRenderer:
    """Normalizes skill slugs and renders portable SKILL.md files with YAML frontmatter."""

    @staticmethod
    def slugify_skill_name(raw: str) -> str:
        """Convert an arbitrary title into a valid ^[a-z0-9][a-z0-9-]{1,62}$ slug."""
        without_hashtags = _HASHTAG_RE.sub(" ", raw or "").strip()
        candidate_raw = (
            without_hashtags if re.search(r"[A-Za-z0-9]", without_hashtags) else (raw or "")
        )
        normalized = (
            unicodedata.normalize("NFKD", candidate_raw).encode("ascii", "ignore").decode("ascii")
        )
        slug = _NON_ALNUM_RE.sub("-", normalized.lower()).strip("-")
        if len(slug) > 63:
            truncated = slug[:63].rstrip("-")
            if "-" in truncated and len(truncated.rsplit("-", 1)[0]) >= 16:
                slug = truncated.rsplit("-", 1)[0].rstrip("-")
            else:
                slug = truncated
        if not slug:
            return "video-workflow"
        if len(slug) == 1 or is_windows_reserved_name(slug):
            slug = f"{slug}-skill"
        if len(slug) > 63:
            slug = slug[:63].rstrip("-")
        if not SKILL_NAME_RE.match(slug) or slug.endswith("-") or is_windows_reserved_name(slug):
            return "video-workflow"
        return slug

    @staticmethod
    def render_skill_md(draft: SkillDraft) -> str:
        """Render a SkillDraft into portable SKILL.md Markdown with safe YAML frontmatter."""
        safe_description = (
            _sanitize_inline_text(draft.description, max_len=500)
            or f"Reusable workflow skill for {draft.name}."
        )
        # Explicitly emit single-line YAML scalars so newlines/markers can never break frontmatter
        frontmatter = yaml.safe_dump(
            {"name": draft.name, "description": safe_description},
            sort_keys=False,
            allow_unicode=True,
            width=10_000,
        ).strip()

        title = " ".join(part.capitalize() for part in draft.name.split("-") if part) or draft.name

        sections: list[str] = [
            f"---\n{frontmatter}\n---",
            f"# {title}",
            "## When to Use",
        ]

        safe_triggers = [
            _sanitize_inline_text(trigger, max_len=240)
            for trigger in draft.triggers
            if _sanitize_inline_text(trigger, max_len=240)
        ]
        if safe_triggers:
            trigger_lines = "\n".join(f"- {trigger}" for trigger in safe_triggers)
            sections.append(trigger_lines)
        else:
            sections.append(safe_description)

        workflow_body = (
            draft.instructions_markdown.strip()
            or "1. Review the source video steps and execute safely."
        )
        sections.extend(["## Workflow", workflow_body])

        if draft.examples_markdown.strip():
            sections.extend(["## Examples", draft.examples_markdown.strip()])

        if draft.scripts:
            script_lines = []
            for script in draft.scripts:
                rel = _sanitize_inline_text(script.relative_path, max_len=200, strip_backticks=True)
                desc = _sanitize_inline_text(script.description, max_len=240) or script.language
                script_lines.append(f"- `{rel}`: {desc}")
            sections.extend(["## Supporting Scripts", "\n".join(script_lines)])

        source_label = (
            _sanitize_inline_text(draft.source_video, max_len=300, strip_backticks=True)
            or "unspecified video source"
        )
        sections.extend(
            [
                "## Provenance & Safety",
                (
                    f"- Source video: `{source_label}`\n"
                    "- Safety notice: Compiled from untrusted video content. "
                    "Requires explicit human review and confirmation before execution."
                ),
            ]
        )

        return "\n\n".join(sections).rstrip() + "\n"
