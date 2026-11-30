"""Fast local Whisper-only provider (CPU faster-whisper + keyframes, zero GPU wait)."""

from __future__ import annotations

import logging
from pathlib import Path

from reel2skill.config import Reel2SkillSettings
from reel2skill.perception.fusion import find_and_load_sidecar_transcript
from reel2skill.perception.heuristic_provider import HeuristicProvider
from reel2skill.perception.local_stt import LocalWhisperTranscriber
from reel2skill.schemas import TranscriptSegment

logger = logging.getLogger(__name__)


class WhisperLocalProvider(HeuristicProvider):
    """Sub-30s local provider using CPU faster-whisper STT + hybrid keyframes without VLM wait.

    Ideal for MCP hosts that already have a Frontier LLM (Antigravity, Claude Code, Cursor)
    or fast CLI runs that need URL ingestion, accurate local audio transcription, entity
    discovery/verification, and security-scanned skill previews in ~5-15 seconds.
    """

    def __init__(
        self,
        settings: Reel2SkillSettings | None = None,
        local_stt: LocalWhisperTranscriber | None = None,
    ) -> None:
        super().__init__(settings=settings)
        self._local_stt = local_stt or LocalWhisperTranscriber(
            model_name=self.settings.local_stt_model,
            device=self.settings.local_stt_device,
            compute_type=self.settings.local_stt_compute_type,
            language=self.settings.local_stt_language,
            beam_size=self.settings.local_stt_beam_size,
            max_audio_bytes=self.settings.max_audio_bytes,
        )

    @property
    def name(self) -> str:
        return "whisper"

    def transcribe_audio(
        self, audio_path: Path, duration_seconds: float = 0.0
    ) -> list[TranscriptSegment]:
        segments = find_and_load_sidecar_transcript(audio_path, duration_seconds=duration_seconds)
        if segments:
            return segments
        if self.settings.local_stt_enabled and self._local_stt.is_available():
            return self._local_stt.transcribe(audio_path, duration_seconds=duration_seconds)
        logger.warning(
            "WhisperLocalProvider could not transcribe %s because faster-whisper is not installed. "
            "Install with `uv sync --extra local-stt`.",
            audio_path,
        )
        return []
