"""Re-exports filesystem safety primitives from reel2skill._path_safety."""

from reel2skill._path_safety import (
    SKILL_NAME_RE,
    WINDOWS_RESERVED_NAMES,
    assert_no_symlinks_in_chain,
    assert_within_allowed_dirs,
    is_reparse_or_symlink,
    is_windows_reserved_name,
    safe_read_bytes,
    safe_read_text,
    safe_write_text,
    validate_relative_script_path,
    validate_safe_slug,
)

__all__ = [
    "SKILL_NAME_RE",
    "WINDOWS_RESERVED_NAMES",
    "assert_no_symlinks_in_chain",
    "assert_within_allowed_dirs",
    "is_reparse_or_symlink",
    "is_windows_reserved_name",
    "safe_read_bytes",
    "safe_read_text",
    "safe_write_text",
    "validate_relative_script_path",
    "validate_safe_slug",
]
