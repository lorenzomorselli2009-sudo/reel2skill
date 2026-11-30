"""Tests for perception providers, timeline fusion, and entity discovery/verification."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import httpx
import pytest
from PIL import Image

from reel2skill.config import Reel2SkillSettings
from reel2skill.discovery import EntityDiscoverer, EntityVerifier
from reel2skill.perception import (
    OllamaProvider,
    OpenAIProvider,
    PerceptionAnalyzer,
    TimelineBuilder,
    create_provider,
)
from reel2skill.schemas import (
    DiscoveredEntity,
    DiscussResponse,
    EntityKind,
    ExtractedKeyframe,
    MediaBundle,
    SourceType,
    TranscriptSegment,
    UnifiedTimeline,
    VerificationStatus,
    VideoMetadata,
    VisualObservation,
)


def _make_dummy_bundle(tmp_path: Path, video_path: Path | None = None) -> MediaBundle:
    vid = video_path or (tmp_path / "video.mp4")
    if not vid.exists():
        vid.write_bytes(b"mp4-bytes")
    frame0 = tmp_path / "frame_0000.jpg"
    frame1 = tmp_path / "frame_0001.jpg"
    Image.new("RGB", (32, 32), color=(10, 20, 80)).save(frame0)
    Image.new("RGB", (32, 32), color=(180, 20, 40)).save(frame1)
    return MediaBundle(
        cache_key="bundle0000000001",
        metadata=VideoMetadata(
            source=str(vid),
            source_type=SourceType.LOCAL_FILE,
            video_id="vid01",
            title="Python Reel",
            duration_seconds=20.0,
        ),
        video_path=vid,
        keyframes=[
            ExtractedKeyframe(index=0, timestamp_seconds=1.0, image_path=frame0, dhash="0" * 16),
            ExtractedKeyframe(index=1, timestamp_seconds=11.0, image_path=frame1, dhash="f" * 16),
        ],
        cache_dir=tmp_path,
    )


def test_timeline_builder_fuse_aligns_and_deduplicates_ocr(tmp_path: Path) -> None:
    bundle = _make_dummy_bundle(tmp_path)
    segments = [
        TranscriptSegment(start_seconds=0.0, end_seconds=8.0, text="Run uv init first."),
        TranscriptSegment(start_seconds=10.0, end_seconds=18.0, text="Now run uv run pytest."),
    ]
    observations = [
        VisualObservation(
            timestamp_seconds=2.0,
            frame_path=bundle.keyframes[0].image_path,
            ocr_text="$ uv init",
            ui_context="Terminal startup",
            detected_code_or_commands=["uv init", "uv init"],
        ),
        VisualObservation(
            timestamp_seconds=8.0,
            frame_path=bundle.keyframes[0].image_path,
            ocr_text="$ uv init",
            ui_context="Terminal unchanged",
            detected_code_or_commands=["uv init"],
        ),
        VisualObservation(
            timestamp_seconds=12.0,
            frame_path=bundle.keyframes[1].image_path,
            ocr_text="$ uv run pytest",
            ui_context="Test runner output",
            detected_code_or_commands=["uv run pytest"],
        ),
    ]

    timeline = TimelineBuilder().fuse(bundle, segments, observations, provider_name="fake")
    assert timeline.provider_name == "fake"
    assert "Run uv init first." in timeline.full_transcript
    assert "Now run uv run pytest." in timeline.full_transcript
    assert len(timeline.events) == 3
    assert timeline.events[0].ocr_text == "$ uv init"
    assert timeline.events[0].code_or_commands == ["uv init"]
    # Duplicate adjacent OCR text is cleared
    assert timeline.events[1].ocr_text == ""
    assert timeline.events[2].ocr_text == "$ uv run pytest"
    assert timeline.events[2].spoken_text == "Now run uv run pytest."


def test_timeline_builder_sidecar_srt_fallback(
    tmp_path: Path,
    sidecar_srt: Path,
) -> None:
    video_copy = sidecar_srt.with_suffix(".mp4")
    video_copy.write_bytes(b"mp4-bytes")
    bundle = _make_dummy_bundle(tmp_path, video_path=video_copy)

    timeline = TimelineBuilder().fuse(bundle, segments=[], observations=[], provider_name="ollama")
    assert "uv init" in timeline.full_transcript
    assert "uv run pytest" in timeline.full_transcript
    assert len(timeline.events) == 2


def test_ollama_provider_sends_keep_alive_zero(
    tmp_path: Path,
    sample_settings: Reel2SkillSettings,
) -> None:
    bundle = _make_dummy_bundle(tmp_path)
    captured_requests: list[tuple[str, dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((request.url.path, body))
        if "images" in json.dumps(body):
            content = json.dumps(
                {
                    "timestamp_seconds": 1.0,
                    "ocr_text": "$ uv init",
                    "ui_context": "Terminal",
                    "detected_code_or_commands": ["uv init"],
                    "visual_entities": ["uv"],
                }
            )
        else:
            content = json.dumps(
                {
                    "question": "What does it do?",
                    "video_summary": "Shows uv init.",
                    "answer": "It initializes a project using uv init.",
                    "key_takeaways": ["Use uv init"],
                    "citations": [],
                    "suggested_followups": [],
                }
            )
        return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = sample_settings.model_copy(update={"provider": "ollama", "ollama_keep_alive": 0})
    provider = OllamaProvider(settings=settings, client=client)

    observations = provider.analyze_keyframes(bundle.keyframes[:1], bundle.metadata)
    assert len(observations) == 1
    assert observations[0].ocr_text == "$ uv init"

    structured = provider.generate_structured("sys", "user", DiscussResponse)
    assert structured.answer == "It initializes a project using uv init."

    assert len(captured_requests) == 2
    for path, payload in captured_requests:
        assert path == "/api/chat"
        assert payload["keep_alive"] == 0
        assert payload["stream"] is False


def test_openai_provider_with_mock_transport(
    tmp_path: Path,
    synthetic_mp4: Path,
) -> None:
    bundle = _make_dummy_bundle(tmp_path)
    audio_path = tmp_path / "audio.wav"
    shutil.copy2(synthetic_mp4, audio_path)
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer sk-test-fake"
        seen_paths.append(request.url.path)
        if request.url.path.endswith("/audio/transcriptions"):
            return httpx.Response(
                200,
                json={"segments": [{"start": 0.0, "end": 2.0, "text": "Run uv init and pytest."}]},
            )
        content_str = request.content.decode("utf-8", errors="ignore")
        if "image_url" in content_str:
            payload = {
                "observations": [
                    {
                        "timestamp_seconds": 1.0,
                        "ocr_text": "$ uv init",
                        "ui_context": "CLI",
                        "detected_code_or_commands": ["uv init"],
                        "visual_entities": ["uv"],
                    },
                    {
                        "timestamp_seconds": 11.0,
                        "ocr_text": "$ uv run pytest",
                        "ui_context": "CLI",
                        "detected_code_or_commands": ["uv run pytest"],
                        "visual_entities": ["pytest"],
                    },
                ]
            }
        else:
            payload = {
                "question": "Summary?",
                "video_summary": "Demonstrates uv and pytest.",
                "answer": "Uses uv init and uv run pytest.",
                "key_takeaways": ["uv init"],
                "citations": [],
                "suggested_followups": [],
            }
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(payload)}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = Reel2SkillSettings(
        cache_dir=tmp_path / "cache",
        openai_api_key="sk-test-fake",
        provider="openai",
    )
    provider = OpenAIProvider(settings=settings, client=client)

    segs = provider.transcribe_audio(audio_path, duration_seconds=2.0)
    assert len(segs) == 1
    assert "uv init" in segs[0].text

    obs = provider.analyze_keyframes(bundle.keyframes, bundle.metadata)
    assert len(obs) == 2
    assert obs[1].ocr_text == "$ uv run pytest"

    resp = provider.generate_structured("sys", "user", DiscussResponse)
    assert "uv init" in resp.answer
    assert any(p.endswith("/audio/transcriptions") for p in seen_paths)
    assert any(p.endswith("/chat/completions") for p in seen_paths)


def test_create_provider_auto_never_picks_ollama_unprompted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for env_var in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "REEL2SKILL_GEMINI_API_KEY",
        "REEL2SKILL_OPENAI_API_KEY",
        "REEL2SKILL_PROVIDER",
    ):
        monkeypatch.delenv(env_var, raising=False)

    no_keys_settings = Reel2SkillSettings(
        cache_dir=tmp_path / "cache",
        provider="auto",
        gemini_api_key=None,
        openai_api_key=None,
        local_stt_enabled=True,
    )
    monkeypatch.setattr(
        "reel2skill.perception.analyzer.LocalWhisperTranscriber.is_available",
        staticmethod(lambda: True),
    )
    auto_with_stt = create_provider("auto", no_keys_settings)
    assert auto_with_stt.name != "ollama"
    assert auto_with_stt.name == "whisper"

    # When local STT is disabled or unavailable, auto falls back to heuristic (never ollama).
    disabled_stt_settings = no_keys_settings.model_copy(update={"local_stt_enabled": False})
    assert create_provider("auto", disabled_stt_settings).name == "heuristic"

    monkeypatch.setattr(
        "reel2skill.perception.analyzer.LocalWhisperTranscriber.is_available",
        staticmethod(lambda: False),
    )
    auto_without_stt = create_provider("auto", no_keys_settings)
    assert auto_without_stt.name != "ollama"
    assert auto_without_stt.name == "heuristic"

    openai_settings = Reel2SkillSettings(
        cache_dir=tmp_path / "cache",
        provider="auto",
        gemini_api_key=None,
        openai_api_key="sk-test-only",
    )
    openai_auto = create_provider("auto", openai_settings)
    assert openai_auto.name == "openai"


def test_perception_analyzer_uses_fake_provider_and_cache(
    tmp_path: Path,
    synthetic_mp4: Path,
    fake_provider,
) -> None:
    from reel2skill.ingestion import MediaCache, MediaIngestor

    settings = Reel2SkillSettings(cache_dir=tmp_path / "cache", provider="heuristic")
    bundle = MediaIngestor(settings).ingest(str(synthetic_mp4))
    cache = MediaCache(settings.cache_dir)
    analyzer = PerceptionAnalyzer(provider=fake_provider, cache=cache)

    timeline_1 = analyzer.analyze(bundle)
    call_count_after_first = len(fake_provider.calls)
    assert call_count_after_first >= 2
    assert "uv init" in timeline_1.full_transcript

    # Second call loads from cache without invoking provider again
    timeline_2 = analyzer.analyze(bundle)
    assert len(fake_provider.calls) == call_count_after_first
    assert timeline_2.cache_key == timeline_1.cache_key


def test_entity_discoverer_and_verifier_online_mock(
    fake_provider,
    clean_timeline: UnifiedTimeline,
) -> None:
    discoverer = EntityDiscoverer(provider=fake_provider)
    report = discoverer.discover(clean_timeline, verify_online=False)
    names = {entity.normalized_name for entity in report.entities}
    assert "astral-sh/ruff" in names
    assert "uv" in names
    assert "pytest" in names

    # Verify offline mode makes zero HTTP calls
    def fail_if_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Unexpected HTTP call in offline mode: {request.url}")

    offline_verifier = EntityVerifier(
        timeout_seconds=4.0,
        client=httpx.Client(transport=httpx.MockTransport(fail_if_called)),
    )
    offline_entities = offline_verifier.verify_entities(report.entities, online=False)
    assert len(offline_entities) == len(report.entities)

    # Verify online mode against mocked GitHub + PyPI endpoints
    def mock_registry(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://api.github.com/repos/astral-sh/ruff":
            return httpx.Response(
                200,
                json={
                    "full_name": "astral-sh/ruff",
                    "html_url": "https://github.com/astral-sh/ruff",
                    "stargazers_count": 35000,
                    "description": "An extremely fast Python linter and code formatter.",
                },
            )
        if url == "https://pypi.org/pypi/pytest/json":
            return httpx.Response(
                200,
                json={
                    "info": {
                        "name": "pytest",
                        "summary": "pytest: simple powerful testing with Python",
                        "project_url": "https://pypi.org/project/pytest/",
                    }
                },
            )
        return httpx.Response(404, json={"message": "Not Found"})

    online_verifier = EntityVerifier(
        timeout_seconds=4.0,
        client=httpx.Client(transport=httpx.MockTransport(mock_registry)),
    )
    test_entities = [
        DiscoveredEntity(
            name="astral-sh/ruff",
            normalized_name="astral-sh/ruff",
            kind=EntityKind.GITHUB_REPO,
            canonical_url="https://github.com/astral-sh/ruff",
        ),
        DiscoveredEntity(
            name="pytest",
            normalized_name="pytest",
            kind=EntityKind.LIBRARY,
        ),
        DiscoveredEntity(
            name="nonexistent-ghost-pkg",
            normalized_name="nonexistent-ghost-pkg",
            kind=EntityKind.LIBRARY,
        ),
    ]
    verified = online_verifier.verify_entities(test_entities, online=True)
    by_name = {entity.normalized_name: entity for entity in verified}
    assert by_name["astral-sh/ruff"].verification_status == VerificationStatus.VERIFIED
    assert by_name["pytest"].verification_status == VerificationStatus.VERIFIED
    assert by_name["nonexistent-ghost-pkg"].verification_status in {
        VerificationStatus.NOT_FOUND,
        VerificationStatus.UNVERIFIED,
    }
