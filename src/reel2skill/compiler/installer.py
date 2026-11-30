"""Safe disk installer for compiled and human-approved skills."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from reel2skill.compiler.skill_renderer import SkillRenderer
from reel2skill.exceptions import SecurityBlockedError
from reel2skill.schemas import DistillResult, RiskSeverity, SecurityFinding, SecurityReport
from reel2skill.security.approval import HumanApprovalGate
from reel2skill.security.paths import (
    assert_no_symlinks_in_chain,
    assert_within_allowed_dirs,
    is_reparse_or_symlink,
    safe_write_text,
    validate_relative_script_path,
    validate_safe_slug,
)
from reel2skill.security.scanner import SecurityScanner

_SEVERITY_RANK: dict[RiskSeverity, int] = {
    RiskSeverity.SAFE: 0,
    RiskSeverity.LOW: 1,
    RiskSeverity.MEDIUM: 2,
    RiskSeverity.HIGH: 3,
    RiskSeverity.CRITICAL: 4,
}


def _merge_reports(existing: SecurityReport, fresh: SecurityReport) -> SecurityReport:
    """Combine pre-existing and freshly computed SecurityReports conservatively."""
    seen: set[tuple[str, str, str]] = set()
    merged_findings: list[SecurityFinding] = []
    for item in (*existing.findings, *fresh.findings):
        key = (item.rule_id, item.location, item.matched_text)
        if key not in seen:
            seen.add(key)
            merged_findings.append(item)

    max_sev = max(
        (existing.max_severity, fresh.max_severity, *(f.severity for f in merged_findings)),
        key=lambda s: _SEVERITY_RANK[s],
    )
    blocked = (
        existing.blocked
        or fresh.blocked
        or max_sev
        in {
            RiskSeverity.HIGH,
            RiskSeverity.CRITICAL,
        }
    )
    passed = not blocked and max_sev in {RiskSeverity.SAFE, RiskSeverity.LOW}
    return SecurityReport(
        passed=passed,
        blocked=blocked,
        max_severity=max_sev,
        requires_human_confirmation=True,
        findings=merged_findings,
        preview_diff=fresh.preview_diff or existing.preview_diff,
        summary=fresh.summary if fresh.findings else existing.summary,
    )


class SkillInstaller:
    """Writes validated, human-approved skill packages safely to disk."""

    @staticmethod
    def install(
        result: DistillResult,
        output_dir: Path,
        human_confirmed: bool,
        allow_risky_override: bool = False,
        *,
        allow_overwrite: bool = False,
        allowed_base_dirs: Sequence[Path] | None = None,
    ) -> Path:
        """Independently re-scan, verify approval, and write safely with anti-TOCTOU guards."""
        draft = result.skill_draft

        # Validate skill slug defensively even if constructed via model_construct
        try:
            validate_safe_slug(draft.name)
        except ValueError as exc:
            raise SecurityBlockedError(f"Invalid skill slug '{draft.name}': {exc}") from exc

        # Ensure rendered SKILL.md is present before independent re-scan
        skill_md_content = (
            draft.rendered_skill_md.strip() and draft.rendered_skill_md
        ) or SkillRenderer.render_skill_md(draft)
        draft_to_scan = draft.model_copy(update={"rendered_skill_md": skill_md_content})

        # Mandatory independent security re-scan (prevents forged SecurityReport or post-scan drift)
        fresh_report = SecurityScanner().scan_skill_draft(draft_to_scan, target_dir=output_dir)
        effective_report = _merge_reports(result.security_report, fresh_report)

        HumanApprovalGate.verify_can_install(
            effective_report,
            human_confirmed=human_confirmed,
            allow_risky_override=allow_risky_override,
        )

        output_dir = Path(output_dir)
        if allowed_base_dirs is not None:
            output_root = assert_within_allowed_dirs(output_dir, tuple(allowed_base_dirs))
        else:
            if output_dir.exists() and is_reparse_or_symlink(output_dir):
                raise SecurityBlockedError(
                    f"Output directory '{output_dir}' is a symlink or junction."
                )
            output_root = output_dir.resolve()

        raw_skill_root = output_root / draft.name
        if raw_skill_root.exists() or is_reparse_or_symlink(raw_skill_root):
            if is_reparse_or_symlink(raw_skill_root):
                raise SecurityBlockedError(
                    f"Skill directory '{raw_skill_root}' is a symlink or junction."
                )
            if not allow_overwrite:
                raise SecurityBlockedError(
                    f"Refusing to overwrite existing skill directory '{raw_skill_root}'. "
                    "Remove it first or explicitly opt into overwrite."
                )

        skill_root = raw_skill_root.resolve()
        if not skill_root.is_relative_to(output_root) or skill_root == output_root:
            raise SecurityBlockedError(
                f"Invalid skill directory target '{draft.name}' escapes output_dir."
            )

        # Validate all script paths before creating any directory or writing any file
        script_targets: list[tuple[Path, str]] = []
        for script in draft.scripts:
            try:
                norm_rel = validate_relative_script_path(script.relative_path)
            except ValueError as exc:
                raise SecurityBlockedError(
                    f"Supporting script path '{script.relative_path}' is invalid: {exc}"
                ) from exc
            raw_target = skill_root / norm_rel
            resolved_target = raw_target.resolve()
            if not resolved_target.is_relative_to(skill_root):
                raise SecurityBlockedError(
                    f"Supporting script path '{script.relative_path}' escapes skill root."
                )
            script_targets.append((raw_target, script.content))

        output_root.mkdir(parents=True, exist_ok=True)
        assert_no_symlinks_in_chain(output_root, raw_skill_root)

        if not allow_overwrite:
            try:
                skill_root.mkdir(parents=False, exist_ok=False)
            except FileExistsError as exc:
                raise SecurityBlockedError(
                    f"Refusing to overwrite existing skill directory '{skill_root}'."
                ) from exc
        else:
            skill_root.mkdir(parents=True, exist_ok=True)

        assert_no_symlinks_in_chain(output_root, skill_root)

        safe_write_text(
            skill_root / "SKILL.md",
            skill_md_content,
            root=skill_root,
            allow_overwrite=allow_overwrite,
        )

        for target, content in script_targets:
            safe_write_text(
                target,
                content,
                root=skill_root,
                allow_overwrite=allow_overwrite,
            )

        result.saved_path = skill_root
        result.approved_by_human = True
        return skill_root
