"""Tests for Pydantic v2 schemas, formatting helpers, and MediaCache."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from reel2skill.ingestion import MediaCache
from reel2skill.schemas import (
    ExtractedKeyframe,
    MediaBundle,
    SkillDraft,
    SourceType,
    SupportingScript,
    TimelineEvent,
    UnifiedTimeline,
    VideoMetadata,
    format_timestamp,
)


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0.0, "00:00"),
        (5.4, "00:05"),
        (65.2, "01:05"),
        (125.9, "02:06"),
        (-4.5, "00:00"),
    ],
)
def test_format_timestamp(seconds: float, expected: str) -> None:
    assert format_timestamp(seconds) == expected


@pytest.mark.parametrize(
    "bad_slug",
    [
        "InvalidSlug",
        "bad slug",
        "-leading-hyphen",
        "a",
        "has_underscore",
        "x" * 64,
    ],
)
def test_skill_draft_rejects_invalid_slug(bad_slug: str) -> None:
    with pytest.raises(ValidationError):
        SkillDraft(
            name=bad_slug,
            description="Test skill",
            instructions_markdown="Run tests.",
        )


def test_skill_draft_accepts_valid_slug() -> None:
    draft = SkillDraft(
        name="ruff-uv-setup-01",
        description="Valid skill",
        instructions_markdown="1. Run `uv init`.",
    )
    assert draft.name == "ruff-uv-setup-01"


@pytest.mark.parametrize(
    "bad_path",
    [
        "../evil.sh",
        "scripts/../evil.sh",
        "/etc/passwd",
        "helper.py",
        "C:\\scripts\\run.py",
        "scripts/",
        "",
    ],
)
def test_supporting_script_rejects_unsafe_relative_path(bad_path: str) -> None:
    with pytest.raises(ValidationError):
        SupportingScript(
            relative_path=bad_path,
            content="print('nope')",
        )


def test_supporting_script_normalizes_valid_scripts_path() -> None:
    script = SupportingScript(
        relative_path="scripts\\nested\\check.py",
        content="print('ok')",
    )
    assert script.relative_path == "scripts/nested/check.py"


def test_unified_timeline_to_context_markdown(clean_timeline: UnifiedTimeline) -> None:
    rendered = clean_timeline.to_context_markdown()
    assert "# Video: 30s Python Workflow with uv and ruff" in rendered
    assert "## Synchronized Timeline" in rendered
    assert "### [00:00]" in rendered
    assert "**Audio**:" in rendered
    assert "**Visual**:" in rendered
    assert "**On-screen OCR**:" in rendered
    assert "`uv init`" in rendered
    assert "`gh repo clone astral-sh/ruff`" in rendered

    empty_timeline = UnifiedTimeline(
        cache_key="empty00000000001",
        metadata=VideoMetadata(
            source="demo.mp4",
            source_type=SourceType.LOCAL_FILE,
            video_id="empty",
            title="Empty Clip",
            duration_seconds=0.0,
        ),
        events=[],
        provider_name="heuristic",
    )
    empty_md = empty_timeline.to_context_markdown()
    assert "_No timeline events extracted._" in empty_md


def test_media_cache_roundtrip_list_and_clear(
    tmp_path: Path, clean_timeline: UnifiedTimeline
) -> None:
    cache = MediaCache(tmp_path / "cache")

    key_url_a = cache.compute_key("https://www.youtube.com/shorts/abc123?utm_source=ig")
    key_url_b = cache.compute_key("https://www.youtube.com/shorts/abc123")
    assert key_url_a == key_url_b
    assert len(key_url_a) == 16

    sample_file = tmp_path / "clip.mp4"
    sample_file.write_bytes(b"fake-mp4-bytes")
    file_key = cache.compute_key(sample_file)
    assert file_key != key_url_a

    entry_dir = cache.entry_dir(file_key)
    entry_dir.mkdir(parents=True, exist_ok=True)
    cached_video = entry_dir / "video.mp4"
    cached_video.write_bytes(b"fake-mp4-bytes")
    frame_path = entry_dir / "frame_0000.jpg"
    frame_path.write_bytes(b"fake-jpg")

    bundle = MediaBundle(
        cache_key=file_key,
        metadata=VideoMetadata(
            source=str(sample_file),
            source_type=SourceType.LOCAL_FILE,
            video_id=file_key,
            title="clip",
            duration_seconds=2.0,
        ),
        video_path=cached_video,
        keyframes=[
            ExtractedKeyframe(
                index=0,
                timestamp_seconds=0.0,
                image_path=frame_path,
                dhash="0000000000000000",
            )
        ],
        cache_dir=entry_dir,
        from_cache=False,
    )
    cache.save_bundle(bundle)

    loaded_bundle = cache.get_bundle(file_key)
    assert loaded_bundle is not None
    assert loaded_bundle.cache_key == file_key
    assert loaded_bundle.from_cache is True
    assert loaded_bundle.video_path == cached_video

    timeline_for_key = clean_timeline.model_copy(
        update={
            "cache_key": file_key,
            "events": [
                TimelineEvent(
                    start_seconds=0.0,
                    end_seconds=2.0,
                    timestamp_label="00:00",
                    spoken_text="Run uv init",
                )
            ],
        }
    )
    cache.save_timeline(timeline_for_key)

    loaded_default = cache.get_timeline(file_key)
    loaded_provider = cache.get_timeline(file_key, provider_name="fake")
    assert loaded_default is not None
    assert loaded_provider is not None
    assert loaded_default.cache_key == file_key
    assert loaded_provider.provider_name == "fake"
    assert cache.get_timeline(file_key, provider_name="missing") is None

    entries = cache.list_entries()
    assert len(entries) == 1
    assert entries[0].cache_key == file_key

    removed = cache.clear()
    assert removed == 1
    assert cache.list_entries() == []
    assert cache.get_bundle(file_key) is None
