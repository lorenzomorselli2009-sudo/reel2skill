"""Filesystem safety primitives (re-exported via reel2skill.security.paths)."""

from __future__ import annotations

import os
import re
import stat
from pathlib import Path, PurePosixPath

from reel2skill.exceptions import SecurityBlockedError

SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}\Z")

WINDOWS_RESERVED_NAMES = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)

_INVALID_PATH_CHARS_RE = re.compile(r'[\x00-\x1f\x7f<>:"|?*]')
_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400


def is_reparse_or_symlink(path: Path) -> bool:
    """Return True if path is a POSIX symlink or Windows symlink/junction/reparse point."""
    try:
        if path.is_symlink():
            return True
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode):
            return True
        attrs = getattr(st, "st_file_attributes", 0)
        if attrs & _FILE_ATTRIBUTE_REPARSE_POINT:
            return True
    except OSError:
        return False
    return False


def is_windows_reserved_name(segment: str) -> bool:
    """Return True if a path segment (ignoring extensions) is a Windows reserved device name."""
    cleaned = segment.strip().rstrip(". ")
    if not cleaned:
        return False
    stem = cleaned.split(".", 1)[0].lower()
    return stem in WINDOWS_RESERVED_NAMES


def validate_safe_slug(name: str) -> str:
    """Validate a skill slug against strict character, trailing-hyphen, and Windows device rules."""
    if not isinstance(name, str) or not SKILL_NAME_RE.match(name):
        raise ValueError(
            "Skill name must match ^[a-z0-9][a-z0-9-]{1,62}$ (lowercase slug with hyphens)"
        )
    if name.endswith("-"):
        raise ValueError("Skill name cannot end with a hyphen")
    if is_windows_reserved_name(name):
        raise ValueError(f"Skill name '{name}' is a reserved OS device name")
    return name


def validate_relative_script_path(value: str) -> str:
    """Validate a supporting script relative path strictly inside 'scripts/'."""
    if not isinstance(value, str):
        raise ValueError("SupportingScript relative_path must be a string")
    if _INVALID_PATH_CHARS_RE.search(value):
        raise ValueError(
            "SupportingScript relative_path contains control or forbidden filesystem characters"
        )

    if value != value.strip():
        raise ValueError(
            "SupportingScript relative_path cannot have leading or trailing whitespace"
        )

    normalized = value.replace("\\", "/")
    if not normalized or normalized.startswith("/") or ":" in normalized:
        raise ValueError("SupportingScript relative_path must be a relative POSIX path")

    raw_segments = normalized.split("/")
    for seg in raw_segments:
        if not seg or seg in {".", ".."}:
            raise ValueError(
                "SupportingScript relative_path cannot contain empty, '.', or '..' segments"
            )
        if seg != seg.strip() or seg.endswith(".") or seg.endswith(" "):
            raise ValueError(
                f"SupportingScript path segment '{seg}' has unsafe leading/trailing space or dot"
            )
        if is_windows_reserved_name(seg):
            raise ValueError(f"SupportingScript path segment '{seg}' is a reserved OS device name")

    posix = PurePosixPath(normalized)
    if ".." in posix.parts:
        raise ValueError("SupportingScript relative_path cannot contain '..'")
    if not posix.parts or posix.parts[0] != "scripts" or len(posix.parts) < 2:
        raise ValueError("SupportingScript relative_path must live under 'scripts/'")
    return str(posix)


def assert_no_symlinks_in_chain(root: Path, target: Path) -> None:
    """Ensure neither root nor any path component between root and target is a symlink/junction."""
    if root.exists() and is_reparse_or_symlink(root):
        raise SecurityBlockedError(f"Refusing to operate on symlinked root directory '{root}'.")

    resolved_root = root.resolve()
    try:
        rel = target.relative_to(root)
    except ValueError:
        try:
            rel = target.resolve().relative_to(resolved_root)
        except ValueError as exc:
            raise SecurityBlockedError(
                f"Target path '{target}' escapes allowed root '{resolved_root}'."
            ) from exc

    current = root
    for part in rel.parts:
        current = current / part
        if current.exists() or is_reparse_or_symlink(current):
            if is_reparse_or_symlink(current):
                raise SecurityBlockedError(
                    f"Refusing to traverse symlink or junction at '{current}'."
                )

    resolved_target = target.resolve()
    if not resolved_target.is_relative_to(resolved_root):
        raise SecurityBlockedError(
            f"Resolved target '{resolved_target}' escapes allowed root '{resolved_root}'."
        )


def assert_within_allowed_dirs(
    target_dir: Path, allowed_dirs: list[Path] | tuple[Path, ...]
) -> Path:
    """Verify target_dir resolves strictly within one of allowed_dirs with no symlink escape."""
    if not allowed_dirs:
        raise SecurityBlockedError("No allowed skill installation directories are configured.")

    if target_dir.exists() and is_reparse_or_symlink(target_dir):
        raise SecurityBlockedError(
            f"Output directory '{target_dir}' is a symlink or junction and is not allowed."
        )

    resolved_target = target_dir.resolve()
    for base in allowed_dirs:
        if base.exists() and is_reparse_or_symlink(base):
            continue
        resolved_base = base.resolve()
        if resolved_target == resolved_base or resolved_target.is_relative_to(resolved_base):
            assert_no_symlinks_in_chain(resolved_base, resolved_target)
            return resolved_target

    allowed_list = ", ".join(str(d.resolve()) for d in allowed_dirs)
    raise SecurityBlockedError(
        f"Output directory '{resolved_target}' is outside allowed skill directories: "
        f"[{allowed_list}]."
    )


def safe_read_bytes(path: Path, max_bytes: int, *, allow_symlink: bool = False) -> bytes:
    """Read a regular file up to max_bytes, rejecting symlinks, devices, and oversized files."""
    if not allow_symlink and is_reparse_or_symlink(path):
        raise ValueError(f"Refusing to read symlinked file: '{path}'")
    try:
        st = os.lstat(path) if not allow_symlink else os.stat(path)
    except OSError as exc:
        raise ValueError(f"Cannot inspect file '{path}': {exc}") from exc

    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Path is not a regular file: '{path}'")
    if st.st_size > max_bytes:
        raise ValueError(
            f"File '{path}' size ({st.st_size} bytes) exceeds limit ({max_bytes} bytes)."
        )

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    if not allow_symlink and hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW

    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as fh:
        data = fh.read(max_bytes + 1)

    if len(data) > max_bytes:
        raise ValueError(f"File '{path}' exceeded maximum readable size ({max_bytes} bytes).")
    return data


def safe_read_text(path: Path, max_bytes: int, *, allow_symlink: bool = False) -> str:
    """Read a UTF-8 text file safely up to max_bytes."""
    raw = safe_read_bytes(path, max_bytes=max_bytes, allow_symlink=allow_symlink)
    return raw.decode("utf-8", errors="replace")


def safe_write_text(
    path: Path,
    content: str,
    *,
    root: Path,
    allow_overwrite: bool = False,
) -> None:
    """Write UTF-8 text safely inside root with symlink checks and exclusive creation."""
    assert_no_symlinks_in_chain(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert_no_symlinks_in_chain(root, path)

    if is_reparse_or_symlink(path):
        raise SecurityBlockedError(f"Refusing to write to symlinked file '{path}'.")

    encoded = content.encode("utf-8")
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    binary = getattr(os, "O_BINARY", 0)

    if not allow_overwrite:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow | binary
        try:
            fd = os.open(path, flags, 0o644)
        except FileExistsError as exc:
            raise SecurityBlockedError(
                f"Refusing to overwrite existing file '{path}' (allow_overwrite=False)."
            ) from exc
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
        return

    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow | binary
    fd = os.open(tmp_path, flags, 0o644)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
        if is_reparse_or_symlink(path):
            raise SecurityBlockedError(f"Refusing to overwrite symlinked file '{path}'.")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
