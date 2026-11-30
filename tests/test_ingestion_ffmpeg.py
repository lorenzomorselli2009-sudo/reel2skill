"""Tests for FFmpeg extraction, dHash deduplication, VideoDownloader, and MediaIngestor."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yt_dlp
from PIL import Image, ImageDraw

from reel2skill.config import Reel2SkillSettings
from reel2skill.ingestion import FFmpegExtractor, MediaIngestor, VideoDownloader
from reel2skill.schemas import SourceType


def test_ffmpeg_probe_audio_and_scene_keyframes(
    tmp_path: Path,
    synthetic_mp4: Path,
    sample_settings: Reel2SkillSettings,
) -> None:
    extractor = FFmpegExtractor(sample_settings)
    ffmpeg_bin, ffprobe_bin = extractor.ensure_ffmpeg()
    assert Path(ffmpeg_bin).exists()
    assert Path(ffprobe_bin).exists()

    probe = extractor.probe_media(synthetic_mp4)
    assert probe["has_audio"] is True
    assert probe["width"] == 320
    assert probe["height"] == 240
    assert 1.5 <= float(probe["duration_seconds"]) <= 2.5

    wav_path = extractor.extract_audio(synthetic_mp4, tmp_path / "audio.wav")
    assert wav_path is not None
    assert wav_path.is_file()
    assert wav_path.stat().st_size > 44

    keyframes = extractor.extract_keyframes(synthetic_mp4, tmp_path / "frames")
    assert len(keyframes) >= 2
    assert keyframes[0].index == 0
    for kf in keyframes:
        assert kf.image_path.is_file()
        assert len(kf.dhash) == 16


def test_dhash_identical_vs_distinct_images(
    tmp_path: Path,
    sample_settings: Reel2SkillSettings,
) -> None:
    extractor = FFmpegExtractor(sample_settings)

    img_a = tmp_path / "gradient_a.png"
    img_b = tmp_path / "gradient_b.png"
    img_c = tmp_path / "inverse.png"

    # Horizontal gradient (left dark -> right bright)
    base = Image.new("RGB", (64, 64))
    draw = ImageDraw.Draw(base)
    for x in range(64):
        shade = int((x / 63) * 255)
        draw.line([(x, 0), (x, 63)], fill=(shade, shade, shade))
    base.save(img_a)
    base.save(img_b)

    # Opposite horizontal gradient (left bright -> right dark)
    inverted = Image.new("RGB", (64, 64))
    draw_inv = ImageDraw.Draw(inverted)
    for x in range(64):
        shade = 255 - int((x / 63) * 255)
        draw_inv.line([(x, 0), (x, 63)], fill=(shade, shade, shade))
    inverted.save(img_c)

    hash_a = extractor.compute_dhash(img_a)
    hash_b = extractor.compute_dhash(img_b)
    hash_c = extractor.compute_dhash(img_c)

    assert hash_a == hash_b
    assert extractor.hamming_distance(hash_a, hash_b) == 0
    assert extractor.hamming_distance(hash_a, hash_c) > sample_settings.dhash_hamming_threshold


def test_media_ingestor_cache_hit_and_force_refresh(
    synthetic_mp4: Path,
    sample_settings: Reel2SkillSettings,
) -> None:
    ingestor = MediaIngestor(sample_settings)

    first = ingestor.ingest(str(synthetic_mp4), force_refresh=False)
    assert first.from_cache is False
    assert first.video_path.is_file()
    assert first.audio_path is not None and first.audio_path.is_file()
    assert len(first.keyframes) >= 2

    second = ingestor.ingest(str(synthetic_mp4), force_refresh=False)
    assert second.from_cache is True
    assert second.cache_key == first.cache_key
    assert second.video_path == first.video_path

    refreshed = ingestor.ingest(str(synthetic_mp4), force_refresh=True)
    assert refreshed.from_cache is False
    assert refreshed.cache_key == first.cache_key


def test_video_downloader_classify_and_mocked_ytdlp(
    tmp_path: Path,
    synthetic_mp4: Path,
    sample_settings: Reel2SkillSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    downloader = VideoDownloader(sample_settings)

    assert downloader.classify_source("https://www.youtube.com/shorts/abc123") == SourceType.YOUTUBE
    assert downloader.classify_source("https://youtu.be/abc123") == SourceType.YOUTUBE
    assert downloader.classify_source("https://www.tiktok.com/@dev/video/123") == SourceType.TIKTOK
    assert downloader.classify_source("https://www.instagram.com/reel/XYZ/") == SourceType.INSTAGRAM
    assert downloader.classify_source(synthetic_mp4) == SourceType.LOCAL_FILE

    captured_opts: dict[str, Any] = {}

    class FakeYoutubeDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            captured_opts.update(opts)

        def __enter__(self) -> FakeYoutubeDL:
            return self

        def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            assert download is True
            outtmpl = str(captured_opts["outtmpl"])
            dest = Path(outtmpl.replace("%(ext)s", "mp4"))
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(synthetic_mp4, dest)
            return {
                "id": "yt_short_001",
                "title": "Mocked Short Workflow",
                "uploader": "mock_creator",
                "duration": 2.0,
                "width": 320,
                "height": 240,
                "webpage_url": url,
            }

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYoutubeDL)

    target_dir = tmp_path / "dl_target"
    video_path, metadata = downloader.download_or_copy(
        "https://www.youtube.com/shorts/yt_short_001",
        target_dir=target_dir,
        cache_key="ytshort001000001",
    )

    assert video_path.is_file()
    assert metadata.source_type == SourceType.YOUTUBE
    assert metadata.video_id == "yt_short_001"
    assert metadata.title == "Mocked Short Workflow"
    assert metadata.uploader == "mock_creator"
    assert metadata.duration_seconds == pytest.approx(2.0)
