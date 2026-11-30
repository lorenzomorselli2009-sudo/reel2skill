"""Human-in-the-loop approval gate and cryptographic draft integrity helpers."""

from __future__ import annotations

import hashlib
import hmac
import json

from reel2skill.exceptions import HumanConfirmationRequiredError, SecurityBlockedError
from reel2skill.schemas import RiskSeverity, SecurityReport, SkillDraft

_SEVERITY_RANK: dict[RiskSeverity, int] = {
    RiskSeverity.SAFE: 0,
    RiskSeverity.LOW: 1,
    RiskSeverity.MEDIUM: 2,
    RiskSeverity.HIGH: 3,
    RiskSeverity.CRITICAL: 4,
}


def compute_draft_digest(draft: SkillDraft) -> str:
    """Compute a deterministic SHA-256 digest over a SkillDraft's installable content."""
    payload = {
        "name": draft.name,
        "rendered_skill_md": draft.rendered_skill_md,
        "scripts": sorted(
            (
                {"relative_path": script.relative_path, "content": script.content}
                for script in draft.scripts
            ),
            key=lambda item: item["relative_path"],
        ),
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_approval_token(provided: str | None, expected: str | None) -> bool:
    """Verify an out-of-band human approval token in constant time (minimum 16 chars)."""
    if not expected or len(expected.strip()) < 16:
        return False
    if not provided:
        return False
    return hmac.compare_digest(provided.strip().encode("utf-8"), expected.strip().encode("utf-8"))


class HumanApprovalGate:
    """Enforces security blocking and explicit human confirmation before saving skills."""

    @staticmethod
    def verify_can_install(
        report: SecurityReport,
        human_confirmed: bool,
        allow_risky_override: bool = False,
    ) -> None:
        """Validate that a security report allows installation and human approval was granted."""
        effective_severity = report.max_severity
        if report.findings:
            highest_finding = max(
                (f.severity for f in report.findings),
                key=lambda sev: _SEVERITY_RANK[sev],
            )
            if _SEVERITY_RANK[highest_finding] > _SEVERITY_RANK[effective_severity]:
                effective_severity = highest_finding

        effective_blocked = report.blocked or effective_severity in {
            RiskSeverity.HIGH,
            RiskSeverity.CRITICAL,
        }

        if effective_severity == RiskSeverity.CRITICAL:
            raise SecurityBlockedError(
                "Skill installation is unconditionally blocked due to CRITICAL security findings."
            )

        if effective_blocked and not allow_risky_override:
            raise SecurityBlockedError(
                f"Skill installation is blocked (max severity: {effective_severity.value}). "
                "Review findings or pass allow_risky_override=True to override non-critical blocks."
            )

        if not human_confirmed:
            raise HumanConfirmationRequiredError(
                "Explicit human confirmation is required before writing compiled skills to disk."
            )
