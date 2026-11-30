"""Provider factory and cached multimodal perception orchestration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from reel2skill.config import Reel2SkillSettings
from reel2skill.exceptions import PerceptionError
from reel2skill.interfaces import MultimodalProvider
from reel2skill.perception.fusion import TimelineBuilder
from reel2skill.perception.gemini_provider import GeminiProvider
from reel2skill.perception.heuristic_provider import HeuristicProvider
from reel2skill.perception.local_stt import LocalWhisperTranscriber
from reel2skill.perception.ollama_provider import OllamaProvider
from reel2skill.perception.openai_provider import OpenAIProvider
from reel2skill.perception.whisper_provider import WhisperLocalProvider
from reel2skill.schemas import (
    MediaBundle,
    TranscriptSegment,
    UnifiedTimeline,
    VisualObservation,
)

if TYPE_CHECKING:
    from reel2skill.ingestion.cache import MediaCache


def create_provider(
    provider_name: str = "auto",
    settings: Reel2SkillSettings | None = None,
) -> MultimodalProvider:
    """Instantiate a MultimodalProvider by name or auto-detect from API keys and local STT.

    In 'auto' mode, selects Gemini if configured, else OpenAI if configured, else
    WhisperLocalProvider when local_stt_enabled is True and faster-whisper is installed,
    and otherwise falls back to HeuristicProvider without probing Ollama.
    """
    cfg = settings or Reel2SkillSettings()
    normalized = provider_name.strip().lower()

    if normalized == "auto":
        if cfg.gemini_api_key:
            return GeminiProvider(cfg)
        if cfg.openai_api_key:
            return OpenAIProvider(cfg)
        if cfg.local_stt_enabled and LocalWhisperTranscriber.is_available():
            return WhisperLocalProvider(cfg)
        return HeuristicProvider(cfg)
    if normalized == "gemini":
        return GeminiProvider(cfg)
    if normalized == "openai":
        return OpenAIProvider(cfg)
    if normalized == "ollama":
        return OllamaProvider(cfg)
    if normalized == "whisper":
        return WhisperLocalProvider(cfg)
    if normalized == "heuristic":
        return HeuristicProvider(cfg)

    raise PerceptionError(
        f"Unknown perception provider {provider_name!r}. "
        "Expected one of: auto, gemini, openai, ollama, whisper, heuristic."
    )


class PerceptionAnalyzer:
    """Orchestrates audio transcription, keyframe analysis, and timeline fusion."""

    def __init__(
        self,
        provider: MultimodalProvider,
        cache: MediaCache | Any | None = None,
    ) -> None:
        self.provider = provider
        self.cache = cache
        self._builder = TimelineBuilder()

    def analyze(self, bundle: MediaBundle, force_refresh: bool = False) -> UnifiedTimeline:
        """Analyze a MediaBundle into a UnifiedTimeline, using cache when available."""
        if self.cache is not None and not force_refresh:
            cached = self.cache.get_timeline(bundle.cache_key, provider_name=self.provider.name)
            if cached is not None:
                return cached

        segments: list[TranscriptSegment] = []
        if bundle.audio_path is not None and bundle.audio_path.is_file():
            segments = self.provider.transcribe_audio(
                bundle.audio_path,
                duration_seconds=bundle.metadata.duration_seconds,
            )

        observations: list[VisualObservation] = []
        if bundle.keyframes:
            observations = self.provider.analyze_keyframes(bundle.keyframes, bundle.metadata)

        timeline = self._builder.fuse(
            bundle=bundle,
            segments=segments,
            observations=observations,
            provider_name=self.provider.name,
        )

        if self.cache is not None:
            self.cache.save_timeline(timeline)

        return timeline
