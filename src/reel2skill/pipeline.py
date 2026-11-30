"""End-to-end orchestration pipeline for reel2skill."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from reel2skill.compiler import CognitiveEngine, SkillInstaller
from reel2skill.config import Reel2SkillSettings
from reel2skill.discovery import EntityDiscoverer
from reel2skill.ingestion import MediaCache, MediaIngestor
from reel2skill.interfaces import MultimodalProvider
from reel2skill.perception import PerceptionAnalyzer, create_provider
from reel2skill.schemas import (
    DiscoveryReport,
    DiscussResponse,
    DistillResult,
    LearnPlaybook,
    MediaBundle,
    UnifiedTimeline,
)
from reel2skill.security import SecurityScanner

__all__ = ["Reel2SkillPipeline"]


class Reel2SkillPipeline:
    """High-level facade coordinating ingestion, perception, discovery, security, and compiling."""

    def __init__(
        self,
        settings: Reel2SkillSettings | None = None,
        provider: MultimodalProvider | None = None,
        provider_name: str | None = None,
    ) -> None:
        self.settings = settings or Reel2SkillSettings()
        self.cache = MediaCache(self.settings.cache_dir)
        self.provider = provider or create_provider(
            provider_name or self.settings.provider,
            self.settings,
        )
        self.ingestor = MediaIngestor(self.settings)
        self.analyzer = PerceptionAnalyzer(self.provider, cache=self.cache)
        self.discoverer = EntityDiscoverer(self.provider)
        self.scanner = SecurityScanner()
        self.engine = CognitiveEngine(
            self.provider,
            discoverer=self.discoverer,
            scanner=self.scanner,
        )
        self.installer = SkillInstaller()

    def analyze_source(
        self, source: str | Path, force_refresh: bool = False
    ) -> tuple[MediaBundle, UnifiedTimeline]:
        """Ingest a video source and produce a synchronized multimodal timeline."""
        bundle = self.ingestor.ingest(source, force_refresh=force_refresh)
        timeline = self.analyzer.analyze(bundle, force_refresh=force_refresh)
        return bundle, timeline

    def discuss(
        self,
        source: str | Path,
        question: str | None = None,
        force_refresh: bool = False,
    ) -> DiscussResponse:
        """Analyze a video and produce a timestamp-cited discussion or Q&A response."""
        _, timeline = self.analyze_source(source, force_refresh=force_refresh)
        return self.engine.discuss(timeline, question=question)

    def discover(
        self,
        source: str | Path,
        verify_online: bool = False,
        force_refresh: bool = False,
    ) -> DiscoveryReport:
        """Extract and optionally verify tools, repositories, URLs, and entities from a video."""
        _, timeline = self.analyze_source(source, force_refresh=force_refresh)
        return self.engine.discover(timeline, verify_online=verify_online)

    def learn(
        self,
        source: str | Path,
        focus: str | None = None,
        force_refresh: bool = False,
    ) -> LearnPlaybook:
        """Compile a video workflow into a structured, reproducible learning playbook."""
        _, timeline = self.analyze_source(source, force_refresh=force_refresh)
        return self.engine.learn(timeline, focus=focus)

    def distill_preview(
        self,
        source: str | Path,
        skill_name: str | None = None,
        output_dir: Path = Path(".agents/skills"),
        force_refresh: bool = False,
    ) -> DistillResult:
        """Generate a security-scanned skill draft and preview diff without writing to disk."""
        _, timeline = self.analyze_source(source, force_refresh=force_refresh)
        return self.engine.distill_to_skill(
            timeline,
            skill_name=skill_name,
            target_dir=output_dir,
        )

    def install_distilled_skill(
        self,
        result: DistillResult,
        output_dir: Path,
        human_confirmed: bool,
        allow_risky_override: bool = False,
        *,
        allow_overwrite: bool = False,
        allowed_base_dirs: Sequence[Path] | None = None,
    ) -> Path:
        """Persist a previously previewed skill draft only after explicit human confirmation."""
        return self.installer.install(
            result,
            output_dir,
            human_confirmed,
            allow_risky_override=allow_risky_override,
            allow_overwrite=allow_overwrite,
            allowed_base_dirs=allowed_base_dirs,
        )
