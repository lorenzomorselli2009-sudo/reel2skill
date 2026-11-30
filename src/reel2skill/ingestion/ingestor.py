"""High-level media ingestion orchestrator combining cache, download, and extraction."""

from __future__ import annotations

import shutil
from pathlib import Path

from reel2skill.config import Reel2SkillSettings
from reel2skill.ingestion.cache import MediaCache
from reel2skill.ingestion.downloader import VideoDownloader
from reel2skill.ingestion.extractor import FFmpegExtractor
from reel2skill.schemas import MediaBundle
from reel2skill.security.paths import is_reparse_or_symlink


class MediaIngestor:
    """Ingests local or remote videos into cached MediaBundle artifacts."""

    def __init__(self, settings: Reel2SkillSettings | None = None) -> None:
        self.settings = settings or Reel2SkillSettings()
        self.cache = MediaCache(self.settings.cache_dir)
        self.downloader = VideoDownloader(self.settings)
        self.extractor = FFmpegExtractor(self.settings)

    def ingest(self, source: str | Path, force_refresh: bool = False) -> MediaBundle:
        """Ingest a video source, returning a cached or freshly extracted MediaBundle."""
        cache_key = self.cache.compute_key(source)
        if not force_refresh:
            cached = self.cache.get_bundle(cache_key)
            if cached is not None:
                return cached

        entry_dir = self.cache.entry_dir(cache_key)
        had_existing_bundle = (entry_dir / "bundle.json").is_file()
        entry_dir.mkdir(parents=True, exist_ok=True)

        try:
            video_path, metadata = self.downloader.download_or_copy(source, entry_dir, cache_key)
            audio_path = self.extractor.extract_audio(video_path, entry_dir / "audio.wav")
            keyframes = self.extractor.extract_keyframes(video_path, entry_dir / "frames")
        except Exception:
            if (
                not had_existing_bundle
                and entry_dir.exists()
                and not is_reparse_or_symlink(entry_dir)
            ):
                shutil.rmtree(entry_dir, ignore_errors=True)
            raise

        bundle = MediaBundle(
            cache_key=cache_key,
            metadata=metadata,
            video_path=video_path,
            audio_path=audio_path,
            keyframes=keyframes,
            cache_dir=entry_dir,
            from_cache=False,
        )
        return self.cache.save_bundle(bundle)
