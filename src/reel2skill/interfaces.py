"""Abstract interfaces for pluggable multimodal perception backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from reel2skill.schemas import (
    ExtractedKeyframe,
    TranscriptSegment,
    VideoMetadata,
    VisualObservation,
)

T = TypeVar("T", bound=BaseModel)


class MultimodalProvider(ABC):
    """Abstract contract for cloud or local multimodal video/audio/LLM providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for this provider (e.g., 'gemini', 'openai', 'ollama', 'heuristic')."""

    @abstractmethod
    def transcribe_audio(
        self, audio_path: Path, duration_seconds: float = 0.0
    ) -> list[TranscriptSegment]:
        """Transcribe an audio file into timestamped transcript segments."""

    @abstractmethod
    def analyze_keyframes(
        self, keyframes: list[ExtractedKeyframe], metadata: VideoMetadata
    ) -> list[VisualObservation]:
        """Extract OCR, UI context, commands, and visual entities from sampled keyframes."""

    @abstractmethod
    def generate_structured(
        self, system_prompt: str, user_prompt: str, response_model: type[T]
    ) -> T:
        """Generate a response conforming to the provided Pydantic v2 schema."""
