"""Deterministic and LLM-assisted technology entity discovery from timelines."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable

from reel2skill.discovery.verifier import EntityVerifier
from reel2skill.exceptions import PerceptionError
from reel2skill.interfaces import MultimodalProvider
from reel2skill.schemas import (
    DiscoveredEntity,
    DiscoveryReport,
    EntityKind,
    UnifiedTimeline,
)

logger = logging.getLogger(__name__)

_RESERVED_GITHUB_OWNERS = frozenset(
    {
        "topics",
        "features",
        "settings",
        "explore",
        "orgs",
        "users",
        "marketplace",
        "sponsors",
        "pricing",
        "enterprise",
        "security",
        "about",
        "login",
        "signup",
        "apps",
        "collections",
    }
)

_GITHUB_URL_RE = re.compile(
    r"https?://github\.com/(?P<owner>[A-Za-z0-9_.-]{1,100})/(?P<repo>[A-Za-z0-9_.-]{1,100})(?P<tail>[^\s<>\"')\]`]{0,200})",
    re.IGNORECASE,
)
_GH_CLONE_RE = re.compile(
    r"\bgh\s+repo\s+clone\s+(?P<owner>[A-Za-z0-9_.-]{1,100})/(?P<repo>[A-Za-z0-9_.-]{1,100})",
    re.IGNORECASE,
)
_GITHUB_CONTEXT_RE = re.compile(r"\b(?:github|git\s+clone|repo(?:sitory)?)\b", re.IGNORECASE)
_OWNER_REPO_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])(?P<owner>[A-Za-z0-9][A-Za-z0-9_.-]{0,38})/(?P<repo>[A-Za-z0-9][A-Za-z0-9_.-]{0,99})(?![A-Za-z0-9_./-])"
)
_HTTPS_URL_RE = re.compile(r"https://[^\s<>\"')\]`]{1,300}")

_COMMAND_RE = re.compile(
    r"(?P<cmd>(?:uv\s+(?:add|tool\s+install)|uvx|pip3?\s+install|pipx\s+install|"
    r"npm\s+(?:install|i)|npx|cargo\s+install|brew\s+install|docker\s+run|"
    r"git\s+clone)\s+[^\n`;&|]{1,250})",
    re.IGNORECASE,
)

_CONFIG_FILE_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])(?P<file>"
    r"pyproject\.toml|Dockerfile|SKILL\.md|package\.json|Cargo\.toml|"
    r"docker-compose\.ya?ml|[A-Za-z0-9][A-Za-z0-9_.-]{0,80}\.(?:yaml|yml|json|toml)"
    r")(?![A-Za-z0-9_./-])"
)

_VERSION_SPLIT_RE = re.compile(r"(?:==|>=|<=|~=|!=|<|>|@|\[)")


def _clean_repo_name(repo: str) -> str:
    cleaned = repo.rstrip(".,;:!?\"'")
    if cleaned.endswith(".git"):
        cleaned = cleaned[:-4]
    return cleaned


def _clean_package_token(token: str) -> str | None:
    stripped = token.strip(".,;:!?\"'`()[]{}")
    if not stripped or stripped.startswith("-"):
        return None
    if stripped.startswith(("http://", "https://", ".", "/", "~")):
        return None
    if stripped.endswith(".txt") or stripped.endswith(".whl"):
        return None
    if stripped.startswith("@") and "/" in stripped:
        scope, rest = stripped.split("/", 1)
        pkg_part = _VERSION_SPLIT_RE.split(rest, maxsplit=1)[0]
        candidate = f"{scope}/{pkg_part}".lower()
        return candidate if len(pkg_part) >= 1 else None
    pkg_name = _VERSION_SPLIT_RE.split(stripped, maxsplit=1)[0].lower()
    if not re.match(r"^[a-z0-9][a-z0-9._-]*$", pkg_name):
        return None
    return pkg_name


def _extract_from_text_chunk(
    text: str,
    timestamp: float,
    source_label: str,
) -> list[DiscoveredEntity]:
    if not text or not text.strip():
        return []

    found: list[DiscoveredEntity] = []
    evidence_snippet = f"[{source_label}] {text.strip()[:180]}"

    # 1. GitHub URLs
    github_repo_roots: set[str] = set()
    for match in _GITHUB_URL_RE.finditer(text):
        owner = match.group("owner")
        repo = _clean_repo_name(match.group("repo"))
        if owner.lower() in _RESERVED_GITHUB_OWNERS or not repo:
            continue
        canonical = f"https://github.com/{owner}/{repo}"
        github_repo_roots.add(canonical.lower())
        found.append(
            DiscoveredEntity(
                name=f"{owner}/{repo}",
                normalized_name=f"{owner.lower()}/{repo.lower()}",
                kind=EntityKind.GITHUB_REPO,
                description=f"GitHub repository {owner}/{repo}",
                canonical_url=canonical,
                install_or_usage=f"git clone {canonical}.git",
                first_seen_seconds=timestamp,
                timestamps_seconds=[timestamp],
                evidence=[evidence_snippet],
                confidence=0.95,
            )
        )

    # 2. gh repo clone owner/repo
    for match in _GH_CLONE_RE.finditer(text):
        owner = match.group("owner")
        repo = _clean_repo_name(match.group("repo"))
        if owner.lower() in _RESERVED_GITHUB_OWNERS or not repo:
            continue
        canonical = f"https://github.com/{owner}/{repo}"
        github_repo_roots.add(canonical.lower())
        found.append(
            DiscoveredEntity(
                name=f"{owner}/{repo}",
                normalized_name=f"{owner.lower()}/{repo.lower()}",
                kind=EntityKind.GITHUB_REPO,
                description=f"GitHub repository {owner}/{repo}",
                canonical_url=canonical,
                install_or_usage=match.group(0).strip(),
                first_seen_seconds=timestamp,
                timestamps_seconds=[timestamp],
                evidence=[evidence_snippet],
                confidence=0.92,
            )
        )

    # 3. owner/repo near git/github context
    if _GITHUB_CONTEXT_RE.search(text):
        text_without_urls = _HTTPS_URL_RE.sub(" ", text)
        for match in _OWNER_REPO_RE.finditer(text_without_urls):
            owner = match.group("owner")
            repo = _clean_repo_name(match.group("repo"))
            if owner.lower() in _RESERVED_GITHUB_OWNERS or owner.startswith("@"):
                continue
            if "/" in owner or "." in owner and owner.endswith((".py", ".ts", ".js")):
                continue
            canonical = f"https://github.com/{owner}/{repo}"
            found.append(
                DiscoveredEntity(
                    name=f"{owner}/{repo}",
                    normalized_name=f"{owner.lower()}/{repo.lower()}",
                    kind=EntityKind.GITHUB_REPO,
                    description=f"GitHub repository {owner}/{repo}",
                    canonical_url=canonical,
                    first_seen_seconds=timestamp,
                    timestamps_seconds=[timestamp],
                    evidence=[evidence_snippet],
                    confidence=0.82,
                )
            )

    # 4. Install / tool / run / clone commands + extracted packages/tools
    for match in _COMMAND_RE.finditer(text):
        raw_cmd = match.group("cmd").strip().rstrip(".,;:!?\"'`")
        if not raw_cmd:
            continue
        found.append(
            DiscoveredEntity(
                name=raw_cmd,
                normalized_name=re.sub(r"\s+", " ", raw_cmd.lower()),
                kind=EntityKind.COMMAND,
                description="Shell command observed in video.",
                install_or_usage=raw_cmd,
                first_seen_seconds=timestamp,
                timestamps_seconds=[timestamp],
                evidence=[evidence_snippet],
                confidence=0.9,
            )
        )
        found.extend(_extract_packages_from_command(raw_cmd, timestamp, evidence_snippet))

    # 5. HTTPS URLs (skip exact github.com/owner/repo roots already captured as GITHUB_REPO)
    for match in _HTTPS_URL_RE.finditer(text):
        url = match.group(0).rstrip(".,;:!?\"')")
        if not url:
            continue
        normalized_url = url.rstrip("/").removesuffix(".git").lower()
        if normalized_url in github_repo_roots:
            continue
        found.append(
            DiscoveredEntity(
                name=url,
                normalized_name=url.lower(),
                kind=EntityKind.URL,
                description="Referenced HTTPS URL.",
                canonical_url=url,
                first_seen_seconds=timestamp,
                timestamps_seconds=[timestamp],
                evidence=[evidence_snippet],
                confidence=0.85,
            )
        )

    # 6. Config files (scan text outside URLs so URL paths aren't misread as local files)
    text_no_urls = _HTTPS_URL_RE.sub(" ", text)
    for match in _CONFIG_FILE_RE.finditer(text_no_urls):
        filename = match.group("file")
        found.append(
            DiscoveredEntity(
                name=filename,
                normalized_name=filename.lower(),
                kind=EntityKind.CONFIG_FILE,
                description=f"Configuration or manifest file '{filename}'.",
                first_seen_seconds=timestamp,
                timestamps_seconds=[timestamp],
                evidence=[evidence_snippet],
                confidence=0.85,
            )
        )

    return found


def _extract_packages_from_command(
    raw_cmd: str,
    timestamp: float,
    evidence_snippet: str,
) -> list[DiscoveredEntity]:
    tokens = raw_cmd.split()
    if len(tokens) < 2:
        return []

    lower_tokens = [tok.lower() for tok in tokens]
    prefix2 = " ".join(lower_tokens[:2])
    prefix3 = " ".join(lower_tokens[:3])

    kind: EntityKind | None = None
    registry: str | None = None
    arg_start = 2

    if prefix3 == "uv tool install":
        kind = EntityKind.CLI_TOOL
        registry = "pypi"
        arg_start = 3
    elif prefix2 == "uv add":
        kind = EntityKind.LIBRARY
        registry = "pypi"
    elif lower_tokens[0] == "uvx":
        kind = EntityKind.CLI_TOOL
        registry = "pypi"
        arg_start = 1
    elif prefix2 in ("pip install", "pip3 install"):
        kind = EntityKind.LIBRARY
        registry = "pypi"
    elif prefix2 == "pipx install":
        kind = EntityKind.CLI_TOOL
        registry = "pypi"
    elif prefix2 in ("npm install", "npm i"):
        kind = EntityKind.LIBRARY
        registry = "npm"
    elif lower_tokens[0] == "npx":
        kind = EntityKind.CLI_TOOL
        registry = "npm"
        arg_start = 1
    elif prefix2 == "cargo install":
        kind = EntityKind.CLI_TOOL
        registry = "cargo"
    elif prefix2 == "brew install":
        kind = EntityKind.CLI_TOOL
        registry = "brew"

    if kind is None:
        return []

    extracted: list[DiscoveredEntity] = []
    skip_next = False
    for tok in tokens[arg_start:]:
        if skip_next:
            skip_next = False
            continue
        if tok in (
            "-r",
            "--requirement",
            "-e",
            "--editable",
            "-c",
            "--constraint",
            "-p",
            "--python",
        ):
            skip_next = True
            continue
        pkg = _clean_package_token(tok)
        if pkg is None:
            continue
        canonical_url: str | None = None
        if registry == "pypi":
            canonical_url = f"https://pypi.org/project/{pkg}/"
        elif registry == "npm":
            canonical_url = f"https://www.npmjs.com/package/{pkg}"
        extracted.append(
            DiscoveredEntity(
                name=pkg,
                normalized_name=pkg,
                kind=kind,
                description=f"{registry or 'Package'} dependency referenced by command.",
                canonical_url=canonical_url,
                install_or_usage=raw_cmd,
                first_seen_seconds=timestamp,
                timestamps_seconds=[timestamp],
                evidence=[evidence_snippet],
                confidence=0.9,
            )
        )
        if lower_tokens[0] in ("npx", "uvx"):
            break

    return extracted


def _merge_entities(entities: Iterable[DiscoveredEntity]) -> list[DiscoveredEntity]:
    merged: dict[tuple[EntityKind, str], DiscoveredEntity] = {}
    for entity in entities:
        key = (entity.kind, entity.normalized_name.strip().lower())
        existing = merged.get(key)
        if existing is None:
            timestamps = sorted({round(t, 3) for t in entity.timestamps_seconds})
            if not timestamps and entity.first_seen_seconds > 0:
                timestamps = [round(entity.first_seen_seconds, 3)]
            first_seen = timestamps[0] if timestamps else entity.first_seen_seconds
            merged[key] = entity.model_copy(
                update={
                    "normalized_name": key[1],
                    "timestamps_seconds": timestamps,
                    "first_seen_seconds": first_seen,
                    "evidence": list(dict.fromkeys(e for e in entity.evidence if e)),
                }
            )
            continue

        combined_ts = sorted(
            {round(t, 3) for t in [*existing.timestamps_seconds, *entity.timestamps_seconds]}
        )
        combined_evidence = list(
            dict.fromkeys(e for e in [*existing.evidence, *entity.evidence] if e)
        )
        first_seen = (
            combined_ts[0]
            if combined_ts
            else min(existing.first_seen_seconds, entity.first_seen_seconds)
        )
        merged[key] = existing.model_copy(
            update={
                "description": existing.description or entity.description,
                "canonical_url": existing.canonical_url or entity.canonical_url,
                "install_or_usage": existing.install_or_usage or entity.install_or_usage,
                "first_seen_seconds": first_seen,
                "timestamps_seconds": combined_ts,
                "evidence": combined_evidence,
                "confidence": max(existing.confidence, entity.confidence),
            }
        )

    return sorted(
        merged.values(),
        key=lambda ent: (ent.first_seen_seconds, ent.kind.value, ent.normalized_name),
    )


class EntityDiscoverer:
    """Extracts, enriches, deduplicates, and verifies entities from a UnifiedTimeline."""

    def __init__(
        self,
        provider: MultimodalProvider | None = None,
        verifier: EntityVerifier | None = None,
    ) -> None:
        self.provider = provider
        self.verifier = verifier or EntityVerifier()

    def discover(
        self,
        timeline: UnifiedTimeline,
        verify_online: bool = False,
    ) -> DiscoveryReport:
        """Discover and verify tools, repos, packages, URLs, and configs in a timeline."""
        candidates: list[DiscoveredEntity] = []

        if timeline.metadata.description:
            candidates.extend(
                _extract_from_text_chunk(
                    timeline.metadata.description,
                    timestamp=0.0,
                    source_label="description",
                )
            )

        for event in timeline.events:
            ts = event.start_seconds
            if event.spoken_text:
                candidates.extend(_extract_from_text_chunk(event.spoken_text, ts, "spoken"))
            if event.ocr_text:
                candidates.extend(_extract_from_text_chunk(event.ocr_text, ts, "ocr"))
            for cmd in event.code_or_commands:
                candidates.extend(_extract_from_text_chunk(cmd, ts, "code/command"))

        summary = ""
        if self.provider is not None and self.provider.name not in {"heuristic", "whisper"}:
            try:
                from reel2skill.compiler.modes import build_untrusted_boundary

                security_rule, wrapped_timeline = build_untrusted_boundary(
                    timeline.to_context_markdown()
                )
                llm_report = self.provider.generate_structured(
                    system_prompt=(
                        f"{security_rule}\n\n"
                        "Extract concrete technical entities (GitHub repos, libraries, CLI tools, "
                        "commands, URLs, AI models, config files) mentioned or shown in the video."
                    ),
                    user_prompt=wrapped_timeline,
                    response_model=DiscoveryReport,
                )
                summary = llm_report.summary.strip()
                candidates.extend(llm_report.entities)
            except PerceptionError as exc:
                logger.warning("LLM entity enrichment skipped due to error: %s", exc)

        deduped = _merge_entities(candidates)
        verified = self.verifier.verify_entities(deduped, online=verify_online)

        if not summary:
            summary = (
                f"Discovered {len(verified)} technical entity(ies) across "
                f"{len(timeline.events)} timeline event(s) in '{timeline.metadata.title}'."
            )

        return DiscoveryReport(
            video_title=timeline.metadata.title,
            summary=summary,
            entities=verified,
        )
