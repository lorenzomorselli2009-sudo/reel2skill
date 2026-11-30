"""Custom exceptions for reel2skill."""


class Reel2SkillError(Exception):
    """Base exception for all reel2skill errors."""


class IngestionError(Reel2SkillError):
    """Raised when media download, validation, or extraction fails."""


class FFmpegNotFoundError(IngestionError):
    """Raised when ffmpeg or ffprobe binaries are missing from PATH."""


class PerceptionError(Reel2SkillError):
    """Raised when multimodal perception or structured generation fails."""


class ProviderAuthError(PerceptionError):
    """Raised when required provider credentials or configuration are missing."""


class SecurityBlockedError(Reel2SkillError):
    """Raised when a skill draft fails security checks and is blocked from saving."""


class HumanConfirmationRequiredError(Reel2SkillError):
    """Raised when saving a compiled skill is attempted without explicit human confirmation."""
