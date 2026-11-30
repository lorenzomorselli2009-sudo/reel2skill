"""Hardened media caching for downloaded videos, extracted bundles, and timelines."""

from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import ValidationError

from reel2skill.schemas import MediaBundle, UnifiedTimeline
from reel2skill.security.paths import (
    is_reparse_or_symlink,
    is_windows_reserved_name,
    safe_read_text,
)

_CACHE_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{3,63}\Z")
_PROVIDER_NAME_RE = re.compile(r"^[a-z0-9_-]{1,32}\Z")
_MAX_CACHE_JSON_BYTES = 10 * 1024 * 1024

_TRACKING_QUERY_PARAMS = frozenset(
    {
        "_r",
        "_t",
        "checksum",
        "fbclid",
        "feature",
        "gclid",
        "igsh",
        "igshid",
        "is_from_webapp",
        "mc_cid",
        "mc_eid",
        "pp",
        "sender_device",
        "share_app_id",
        "share_item_id",
        "share_link_id",
        "si",
        "web_id",
    }
)


def _is_tracking_param(name: str) -> bool:
    lowered = name.lower()
    return lowered.startswith("utm_") or lowered in _TRACKING_QUERY_PARAMS


def _normalize_url_or_string(source: str | Path) -> str:
    raw = str(source).strip()
    parsed = urlsplit(raw)
    if not (parsed.scheme and parsed.netloc):
        return raw

    filtered_query = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if not _is_tracking_param(key)
    ]
    return urlunsplit(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            parsed.path,
            urlencode(filtered_query, doseq=True),
            "",
        )
    )


def _path_contained_and_safe(candidate: Path, entry_root: Path) -> bool:
    """Verify a cached artifact path is non-symlinked and resolves inside entry_root."""
    if is_reparse_or_symlink(candidate):
        return False
    try:
        resolved_root = entry_root.resolve()
        resolved_candidate = candidate.resolve()
    except OSError:
        return False
    return resolved_candidate == resolved_root or resolved_candidate.is_relative_to(resolved_root)


class MediaCache:
    """Content-addressed disk cache for media bundles and unified timelines."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)

    def entry_dir(self, cache_key: str) -> Path:
        """Return a validated, non-escaping directory path for a given cache key."""
        if (
            not isinstance(cache_key, str)
            or not _CACHE_KEY_RE.match(cache_key)
            or is_windows_reserved_name(cache_key)
        ):
            raise ValueError(f"Invalid cache key: {cache_key!r}")

        if self.cache_dir.exists() and is_reparse_or_symlink(self.cache_dir):
            raise ValueError(f"Cache root '{self.cache_dir}' is a symlink or junction.")

        target = self.cache_dir / cache_key
        resolved_base = self.cache_dir.resolve()
        resolved_target = target.resolve()
        if not resolved_target.is_relative_to(resolved_base) or resolved_target == resolved_base:
            raise ValueError(f"Cache key '{cache_key}' escapes cache directory.")
        if target.exists() and is_reparse_or_symlink(target):
            raise ValueError(f"Cache entry '{target}' is a symlink or junction.")
        return target

    @staticmethod
    def _validate_provider_name(provider_name: str) -> str:
        if not _PROVIDER_NAME_RE.match(provider_name) or is_windows_reserved_name(provider_name):
            raise ValueError(f"Invalid provider name for cache lookup: {provider_name!r}")
        return provider_name

    @staticmethod
    def compute_key(source: str | Path) -> str:
        """Compute a stable 16-char SHA-256 hex key for a local file or remote URL."""
        local_file = MediaCache._existing_file(source)
        if local_file is not None:
            hasher = hashlib.sha256()
            size = local_file.stat().st_size
            hasher.update(f"{size}:".encode())
            with local_file.open("rb") as fh:
                while chunk := fh.read(65536):
                    hasher.update(chunk)
            return hasher.hexdigest()[:16]

        normalized = _normalize_url_or_string(source)
        return hashlib.sha256(normalized.encode()).hexdigest()[:16]

    @staticmethod
    def _existing_file(source: str | Path) -> Path | None:
        try:
            candidate = Path(source)
            if candidate.exists() and candidate.is_file() and not is_reparse_or_symlink(candidate):
                return candidate
        except OSError:
            return None
        return None

    def get_bundle(self, cache_key: str) -> MediaBundle | None:
        """Load a cached MediaBundle only if valid and all paths stay inside entry_dir."""
        try:
            entry_root = self.entry_dir(cache_key)
        except ValueError:
            return None

        bundle_path = entry_root / "bundle.json"
        if not bundle_path.is_file() or is_reparse_or_symlink(bundle_path):
            return None

        try:
            raw_json = safe_read_text(bundle_path, max_bytes=_MAX_CACHE_JSON_BYTES)
            bundle = MediaBundle.model_validate_json(raw_json)
        except (ValidationError, OSError, ValueError):
            return None

        # Anti-cache-poisoning: every artifact path MUST stay inside entry_root and not be symlinked
        if not _path_contained_and_safe(bundle.cache_dir, entry_root):
            return None
        if (
            not _path_contained_and_safe(bundle.video_path, entry_root)
            or not bundle.video_path.is_file()
        ):
            return None
        if bundle.audio_path is not None and not _path_contained_and_safe(
            bundle.audio_path, entry_root
        ):
            return None
        for kf in bundle.keyframes:
            if not _path_contained_and_safe(kf.image_path, entry_root):
                return None

        return bundle.model_copy(update={"from_cache": True})

    def save_bundle(self, bundle: MediaBundle) -> MediaBundle:
        """Persist a MediaBundle to bundle.json inside its cache directory."""
        target_dir = self.entry_dir(bundle.cache_key)
        target_dir.mkdir(parents=True, exist_ok=True)
        bundle_path = target_dir / "bundle.json"
        if is_reparse_or_symlink(bundle_path):
            raise ValueError(f"Refusing to overwrite symlinked cache file '{bundle_path}'.")
        bundle_path.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
        return bundle

    def get_timeline(
        self, cache_key: str, provider_name: str | None = None
    ) -> UnifiedTimeline | None:
        """Load a cached UnifiedTimeline for a specific provider or the default timeline."""
        try:
            target_dir = self.entry_dir(cache_key)
            if provider_name is not None:
                safe_provider = self._validate_provider_name(provider_name)
                filename = f"timeline_{safe_provider}.json"
            else:
                filename = "timeline.json"
        except ValueError:
            return None

        timeline_path = target_dir / filename
        if not timeline_path.is_file() or is_reparse_or_symlink(timeline_path):
            return None

        try:
            raw_json = safe_read_text(timeline_path, max_bytes=_MAX_CACHE_JSON_BYTES)
            return UnifiedTimeline.model_validate_json(raw_json)
        except (ValidationError, OSError, ValueError):
            return None

    def save_timeline(self, timeline: UnifiedTimeline) -> Path:
        """Persist a UnifiedTimeline to both provider-specific and default JSON files."""
        target_dir = self.entry_dir(timeline.cache_key)
        safe_provider = self._validate_provider_name(timeline.provider_name)
        target_dir.mkdir(parents=True, exist_ok=True)
        payload = timeline.model_dump_json(indent=2)

        provider_path = target_dir / f"timeline_{safe_provider}.json"
        default_path = target_dir / "timeline.json"
        if is_reparse_or_symlink(provider_path) or is_reparse_or_symlink(default_path):
            raise ValueError("Refusing to write to symlinked timeline cache file.")
        provider_path.write_text(payload, encoding="utf-8")
        default_path.write_text(payload, encoding="utf-8")
        return default_path

    def list_entries(self) -> list[MediaBundle]:
        """List all valid cached MediaBundle entries sorted by created_at descending."""
        if not self.cache_dir.exists() or is_reparse_or_symlink(self.cache_dir):
            return []

        entries: list[MediaBundle] = []
        for child in self.cache_dir.iterdir():
            if is_reparse_or_symlink(child) or not child.is_dir():
                continue
            bundle = self.get_bundle(child.name)
            if bundle is not None:
                entries.append(bundle)

        entries.sort(key=lambda item: item.created_at, reverse=True)
        return entries

    def clear(self) -> int:
        """Remove all cached subdirectories safely without traversing symlinks."""
        if not self.cache_dir.exists() or is_reparse_or_symlink(self.cache_dir):
            return 0

        removed = 0
        for child in list(self.cache_dir.iterdir()):
            if is_reparse_or_symlink(child):
                child.unlink()
                removed += 1
            elif child.is_dir():
                shutil.rmtree(child)
                removed += 1
        return removed
