"""Safe allowlisted entity verification for discovered tools, packages, and repos."""

from __future__ import annotations

import re
from urllib.parse import urljoin, urlsplit

import httpx

from reel2skill.schemas import DiscoveredEntity, EntityKind, VerificationStatus
from reel2skill.security.net import validate_remote_url

ALLOWED_VERIFICATION_HOSTS = frozenset(
    {
        "api.github.com",
        "pypi.org",
        "registry.npmjs.org",
    }
)

_MAX_REDIRECT_HOPS = 2

_GITHUB_URL_RE = re.compile(
    r"^https://github\.com/(?P<owner>[A-Za-z0-9_.-]{1,100})/(?P<repo>[A-Za-z0-9_.-]{1,100}?)(?:\.git)?/?\Z"
)
_GITHUB_SLUG_RE = re.compile(r"^(?P<owner>[a-z0-9_.-]{1,100})/(?P<repo>[a-z0-9_.-]{1,100})\Z")
_PKG_SLUG_RE = re.compile(r"^(?:@[a-z0-9][a-z0-9._-]{0,100}/)?[a-z0-9][a-z0-9._-]{0,100}\Z")
_KNOWN_COMMAND_VERBS = frozenset(
    {
        "uv",
        "uvx",
        "pip",
        "pip3",
        "pipx",
        "npm",
        "npx",
        "cargo",
        "brew",
        "docker",
        "git",
        "gh",
        "python",
        "python3",
        "pytest",
        "ruff",
        "ollama",
    }
)


def _is_safe_path_token(token: str) -> bool:
    """Reject traversal segments ('.', '..', or embedded '..') in URL path segments."""
    if not token or token in {".", ".."} or ".." in token or "/" in token or "\\" in token:
        return False
    return True


def _extract_github_owner_repo(entity: DiscoveredEntity) -> tuple[str, str] | None:
    if entity.canonical_url:
        match = _GITHUB_URL_RE.match(entity.canonical_url.strip())
        if match:
            owner, repo = match.group("owner"), match.group("repo")
            if _is_safe_path_token(owner) and _is_safe_path_token(repo):
                return owner, repo
    match = _GITHUB_SLUG_RE.match(entity.normalized_name.strip().lower())
    if match:
        owner, repo = match.group("owner"), match.group("repo")
        if _is_safe_path_token(owner) and _is_safe_path_token(repo):
            return owner, repo
    return None


def _is_safe_pkg_slug(pkg: str) -> bool:
    if not _PKG_SLUG_RE.match(pkg):
        return False
    if ".." in pkg:
        return False
    parts = pkg.split("/")
    return all(_is_safe_path_token(p) for p in parts)


def _is_npm_entity(entity: DiscoveredEntity) -> bool:
    usage = (entity.install_or_usage or "").lower()
    url = (entity.canonical_url or "").lower()
    return (
        "npmjs.com" in url
        or "registry.npmjs.org" in url
        or usage.startswith(("npm ", "npx "))
        or entity.normalized_name.startswith("@")
    )


def _is_pypi_entity(entity: DiscoveredEntity) -> bool:
    usage = (entity.install_or_usage or "").lower()
    url = (entity.canonical_url or "").lower()
    return "pypi.org" in url or usage.startswith(("uv ", "uvx ", "pip ", "pip3 ", "pipx "))


def _is_other_registry_entity(entity: DiscoveredEntity) -> bool:
    usage = (entity.install_or_usage or "").lower()
    return usage.startswith(("cargo ", "brew ", "docker "))


def _is_plausible_offline(entity: DiscoveredEntity) -> bool:
    if entity.kind == EntityKind.GITHUB_REPO:
        return _extract_github_owner_repo(entity) is not None

    if entity.kind in (EntityKind.LIBRARY, EntityKind.CLI_TOOL):
        if not _is_safe_pkg_slug(entity.normalized_name.strip().lower()):
            return False
        if _is_npm_entity(entity) or _is_pypi_entity(entity) or _is_other_registry_entity(entity):
            return True
        if entity.canonical_url:
            match = _GITHUB_URL_RE.match(entity.canonical_url.strip())
            if (
                match
                and _is_safe_path_token(match.group("owner"))
                and _is_safe_path_token(match.group("repo"))
            ):
                return True
        return False

    if entity.kind == EntityKind.COMMAND:
        candidate = (entity.install_or_usage or entity.name or "").strip().lower()
        first_token = candidate.split()[0] if candidate else ""
        return first_token in _KNOWN_COMMAND_VERBS

    return False


def _verification_url_for_entity(entity: DiscoveredEntity) -> str | None:
    if entity.kind == EntityKind.GITHUB_REPO:
        owner_repo = _extract_github_owner_repo(entity)
        if owner_repo is None:
            return None
        owner, repo = owner_repo
        return f"https://api.github.com/repos/{owner}/{repo}"

    if entity.kind in (EntityKind.LIBRARY, EntityKind.CLI_TOOL):
        pkg = entity.normalized_name.strip().lower()
        if not _is_safe_pkg_slug(pkg):
            return None
        if _is_npm_entity(entity):
            return f"https://registry.npmjs.org/{pkg}"
        if _is_other_registry_entity(entity):
            return None
        if _is_pypi_entity(entity) or entity.kind == EntityKind.LIBRARY:
            return f"https://pypi.org/pypi/{pkg}/json"
        if entity.canonical_url:
            gh_match = _GITHUB_URL_RE.match(entity.canonical_url.strip())
            if gh_match:
                owner, repo = gh_match.group("owner"), gh_match.group("repo")
                if _is_safe_path_token(owner) and _is_safe_path_token(repo):
                    return f"https://api.github.com/repos/{owner}/{repo}"
    return None


class EntityVerifier:
    """Verifies discovered entities offline by canonical format or online via strict allowlist."""

    def __init__(
        self,
        timeout_seconds: float = 4.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self._client = client

    def verify_entities(
        self,
        entities: list[DiscoveredEntity],
        online: bool = False,
    ) -> list[DiscoveredEntity]:
        """Verify each entity offline (PLAUSIBLE/UNVERIFIED) or via allowlisted HTTPS checks."""
        if not entities:
            return []

        if not online:
            return [self._verify_offline(entity) for entity in entities]

        if self._client is not None:
            return [
                self._verify_online(entity, self._client, resolve_dns=False) for entity in entities
            ]

        # Never follow redirects automatically: every redirect hop must pass host/SSRF validation
        with httpx.Client(timeout=self.timeout_seconds, follow_redirects=False) as client:
            return [self._verify_online(entity, client, resolve_dns=True) for entity in entities]

    def _verify_offline(self, entity: DiscoveredEntity) -> DiscoveredEntity:
        if _is_plausible_offline(entity):
            return entity.model_copy(
                update={
                    "verification_status": VerificationStatus.PLAUSIBLE,
                    "verification_note": "Well-formed canonical reference (offline check).",
                }
            )
        return entity.model_copy(
            update={
                "verification_status": VerificationStatus.UNVERIFIED,
                "verification_note": "Not verified online.",
            }
        )

    def _verify_online(
        self,
        entity: DiscoveredEntity,
        client: httpx.Client,
        *,
        resolve_dns: bool,
    ) -> DiscoveredEntity:
        baseline = self._verify_offline(entity)
        target_url = _verification_url_for_entity(entity)
        if target_url is None:
            return baseline

        try:
            current_url = validate_remote_url(
                target_url,
                allowed_hosts=ALLOWED_VERIFICATION_HOSTS,
                require_https=True,
                resolve_dns=resolve_dns,
            )
        except ValueError as exc:
            return baseline.model_copy(
                update={
                    "verification_note": (
                        f"Blocked unsafe verification URL ({exc}); "
                        f"kept {baseline.verification_status.value}."
                    )
                }
            )

        headers = {"Accept": "application/json", "User-Agent": "reel2skill/0.1"}
        response: httpx.Response | None = None
        host = (urlsplit(current_url).hostname or "").lower()

        for _hop in range(_MAX_REDIRECT_HOPS + 1):
            try:
                response = client.get(current_url, headers=headers, follow_redirects=False)
            except httpx.HTTPError as exc:
                return baseline.model_copy(
                    update={
                        "verification_note": (
                            f"Online check failed for {host} ({exc}); "
                            f"kept {baseline.verification_status.value}."
                        )
                    }
                )

            if response.status_code in {301, 302, 303, 307, 308}:
                location = response.headers.get("location")
                if not location:
                    break
                next_url = urljoin(current_url, location)
                try:
                    current_url = validate_remote_url(
                        next_url,
                        allowed_hosts=ALLOWED_VERIFICATION_HOSTS,
                        require_https=True,
                        resolve_dns=resolve_dns,
                    )
                except ValueError as exc:
                    return baseline.model_copy(
                        update={
                            "verification_note": (
                                f"Blocked unsafe redirect from {host} ({exc}); "
                                f"kept {baseline.verification_status.value}."
                            )
                        }
                    )
                host = (urlsplit(current_url).hostname or "").lower()
                continue
            break

        if response is None:
            return baseline

        if response.status_code == 200:
            return entity.model_copy(
                update={
                    "verification_status": VerificationStatus.VERIFIED,
                    "verification_note": f"Verified via {host} (HTTP 200).",
                }
            )
        if response.status_code == 404:
            return entity.model_copy(
                update={
                    "verification_status": VerificationStatus.NOT_FOUND,
                    "verification_note": f"Not found on {host} (HTTP 404).",
                }
            )

        return baseline.model_copy(
            update={
                "verification_note": (
                    f"Inconclusive response from {host} (HTTP {response.status_code}); "
                    f"kept {baseline.verification_status.value}."
                )
            }
        )
