"""Tests for v0.2 local-first upgrades: hybrid talking-head keyframes, local STT, safe cookies."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yt_dlp

from reel2skill.config import Reel2SkillSettings
from reel2skill.exceptions import IngestionError, PerceptionError
from reel2skill.ingestion.downloader import (
    VideoDownloader,
    _parse_cookies_from_browser,
    _validate_cookies_file,
)
from reel2skill.ingestion.extractor import FFmpegExtractor
from reel2skill.mcp_server import create_mcp_server
from reel2skill.perception.local_stt import LocalWhisperTranscriber
from reel2skill.perception.ollama_provider import OllamaProvider
from reel2skill.schemas import TranscriptSegment


def test_hybrid_keyframes_cover_talking_head_video_without_scene_cuts(
    tmp_path: Path,
) -> None:
    """A static/talking-head video with zero hard scene cuts must still get full coverage."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("ffmpeg is required")

    video_path = tmp_path / "talking_head.mp4"
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=darkslategray:s=320x240:d=15:r=10",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    settings = Reel2SkillSettings(
        cache_dir=tmp_path / "cache",
        max_frame_gap_seconds=4.0,
        min_frame_interval_seconds=1.0,
        max_keyframes=20,
    )
    extractor = FFmpegExtractor(settings)
    keyframes = extractor.extract_keyframes(video_path, tmp_path / "frames")

    assert len(keyframes) >= 3
    timestamps = [kf.timestamp_seconds for kf in keyframes]
    assert timestamps == sorted(timestamps)
    assert timestamps[-1] >= 8.0
    # Ensure no intermediate temp files were left behind.
    assert not list((tmp_path / "frames").glob("raw_*.jpg"))
    assert not list((tmp_path / "frames").glob("uniform_*.jpg"))


def test_ollama_provider_uses_local_stt_when_no_sidecar_exists(tmp_path: Path) -> None:
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"RIFF" + b"\x00" * 64)

    class _FakeLocalSTT(LocalWhisperTranscriber):
        def __init__(self) -> None:
            super().__init__(model_name="base", device="cpu", compute_type="int8")
            self.called_with: Path | None = None

        @staticmethod
        def is_available() -> bool:
            return True

        def transcribe(
            self, audio_path: Path, duration_seconds: float = 0.0
        ) -> list[TranscriptSegment]:
            del duration_seconds
            self.called_with = audio_path
            return [
                TranscriptSegment(
                    start_seconds=0.0,
                    end_seconds=4.5,
                    text="Here are five Claude skills for your business.",
                )
            ]

    fake_stt = _FakeLocalSTT()
    provider = OllamaProvider(
        settings=Reel2SkillSettings(local_stt_enabled=True),
        local_stt=fake_stt,
    )
    segments = provider.transcribe_audio(audio_path, duration_seconds=5.0)
    assert fake_stt.called_with == audio_path
    assert len(segments) == 1
    assert "Claude skills" in segments[0].text


def test_local_stt_rejects_oversized_or_missing_audio(tmp_path: Path) -> None:
    transcriber = LocalWhisperTranscriber(max_audio_bytes=32)
    big_wav = tmp_path / "big.wav"
    big_wav.write_bytes(b"\x00" * 64)

    with pytest.raises(PerceptionError, match="exceeds limit"):
        transcriber._validate_audio_file(big_wav)

    with pytest.raises(PerceptionError, match="not found"):
        transcriber._validate_audio_file(tmp_path / "missing.wav")


def test_local_stt_decodes_16k_mono_wav_without_pyav(tmp_path: Path) -> None:
    """16kHz mono PCM WAVs must decode via stdlib wave + numpy, bypassing PyAV av.open()."""
    import wave

    from reel2skill.perception.local_stt import _decode_pcm16_mono_16k_wav

    wav_path = tmp_path / "mono16k.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        # 0.1s of silence + impulse
        wf.writeframes(b"\x00\x00" * 1599 + b"\xff\x7f")

    arr = _decode_pcm16_mono_16k_wav(wav_path)
    assert arr is not None
    assert len(arr) == 1600
    assert str(arr.dtype) == "float32"
    assert arr[-1] > 0.99


def test_safe_cookie_validation_and_ytdlp_forwarding(
    tmp_path: Path,
    synthetic_mp4: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _parse_cookies_from_browser("firefox") == ("firefox",)
    assert _parse_cookies_from_browser("Chrome:Default") == ("chrome", "Default")

    for bad in ("unknownbrowser", "chrome:../evil", "firefox\ninjected", "edge:bad/profile"):
        with pytest.raises(IngestionError):
            _parse_cookies_from_browser(bad)

    cookies_txt = tmp_path / "cookies.txt"
    cookies_txt.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    assert Path(_validate_cookies_file(cookies_txt)) == cookies_txt.resolve()

    with pytest.raises(IngestionError):
        _validate_cookies_file(tmp_path / "does_not_exist.txt")

    captured_opts: dict[str, Any] = {}

    class _FakeYDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            captured_opts.update(opts)

        def __enter__(self) -> _FakeYDL:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            assert download is True
            out_dir = Path(str(captured_opts["outtmpl"])).parent
            shutil.copy2(synthetic_mp4, out_dir / "video.mp4")
            return {
                "id": "tiktok-test",
                "title": "Demo TikTok",
                "duration": 2.0,
                "width": 320,
                "height": 240,
                "webpage_url": url,
            }

    monkeypatch.setattr("reel2skill.ingestion.downloader.validate_remote_url", lambda u, **_: u)
    monkeypatch.setattr(yt_dlp, "YoutubeDL", _FakeYDL)

    settings = Reel2SkillSettings(
        cache_dir=tmp_path / "cache",
        cookies_from_browser="firefox",
    )
    downloader = VideoDownloader(settings)
    dest, meta = downloader.download_or_copy(
        "https://www.tiktok.com/@dev/video/123456",
        tmp_path / "dl",
        "key1234567890abc",
    )
    assert dest.is_file()
    assert meta.title == "Demo TikTok"
    assert captured_opts["cookiesfrombrowser"] == ("firefox",)


async def test_mcp_respects_configured_provider_and_never_exposes_cookie_args(
    tmp_path: Path,
    synthetic_mp4: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MCP tools must inherit settings.provider when omitted and never expose cookie arguments."""
    captured_provider_names: list[str] = []

    def _capture_provider(provider_name: str = "auto", settings: Any = None) -> Any:
        captured_provider_names.append(provider_name)
        from reel2skill.perception.heuristic_provider import HeuristicProvider

        return HeuristicProvider(settings)

    monkeypatch.setattr("reel2skill.pipeline.create_provider", _capture_provider)

    settings = Reel2SkillSettings(
        cache_dir=tmp_path / "mcp_cache",
        provider="ollama",
    )
    server = create_mcp_server(settings)

    # Verify no MCP tool exposes cookie parameters to the LLM.
    tools = await server.list_tools()
    for tool in tools:
        schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", {})
        schema_str = json.dumps(schema).lower()
        assert "cookie" not in schema_str, f"Tool {tool.name} must not expose cookie args!"

    res = await server.call_tool("watch_and_discuss", {"source": str(synthetic_mp4)})
    assert res.is_error is False
    assert captured_provider_names == ["ollama"]
    payload = json.loads(res.content[0].text)
    assert "provider_warning" in payload


async def test_mcp_auto_argument_respects_configured_whisper_provider(
    tmp_path: Path,
    synthetic_mp4: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Passing provider='auto' to an MCP tool must still respect REEL2SKILL_PROVIDER=whisper."""
    captured_provider_names: list[str] = []

    def _capture_provider(provider_name: str = "auto", settings: Any = None) -> Any:
        captured_provider_names.append(provider_name)
        from reel2skill.perception.heuristic_provider import HeuristicProvider

        return HeuristicProvider(settings)

    monkeypatch.setattr("reel2skill.pipeline.create_provider", _capture_provider)

    settings = Reel2SkillSettings(
        cache_dir=tmp_path / "mcp_whisper_cache",
        provider="whisper",
    )
    server = create_mcp_server(settings)

    res_auto = await server.call_tool(
        "watch_and_discuss",
        {"source": str(synthetic_mp4), "provider": "auto"},
    )
    assert res_auto.is_error is False

    res_explicit = await server.call_tool(
        "watch_and_discuss",
        {"source": str(synthetic_mp4), "provider": "heuristic"},
    )
    assert res_explicit.is_error is False

    assert captured_provider_names == ["whisper", "heuristic"]


def test_ollama_batch_keep_alive_subsampling_and_resize(tmp_path: Path) -> None:
    """OllamaProvider must subsample frames, downscale images, and unload only on the last frame."""
    import base64
    import io

    import httpx
    from PIL import Image

    from reel2skill.schemas import ExtractedKeyframe, SourceType, VideoMetadata

    keyframes: list[ExtractedKeyframe] = []
    for idx in range(8):
        img_path = tmp_path / f"frame_{idx:02d}.jpg"
        Image.new("RGB", (1200, 1600), color=(idx * 25, 80, 140)).save(img_path, format="JPEG")
        keyframes.append(
            ExtractedKeyframe(
                index=idx,
                timestamp_seconds=float(idx * 10),
                image_path=img_path,
                dhash=f"{idx:016x}",
            )
        )

    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "timestamp_seconds": 0.0,
                            "ocr_text": "demo",
                            "ui_context": "screen",
                            "detected_code_or_commands": [],
                            "visual_entities": [],
                        }
                    ),
                }
            },
        )

    settings = Reel2SkillSettings(
        provider="ollama",
        ollama_keep_alive=0,
        ollama_batch_keep_alive="30s",
        ollama_max_image_dim=512,
        ollama_max_vision_frames=3,
        ollama_vision_num_predict=192,
    )
    provider = OllamaProvider(
        settings=settings,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    meta = VideoMetadata(
        source="demo.mp4",
        source_type=SourceType.LOCAL_FILE,
        video_id="vid123",
        title="Big Vertical Reel",
        duration_seconds=80.0,
    )
    observations = provider.analyze_keyframes(keyframes, meta)
    assert len(observations) == 3
    assert len(captured_payloads) == 3
    # Keep hot during batch, unload immediately on the last frame.
    assert captured_payloads[0]["keep_alive"] == "30s"
    assert captured_payloads[1]["keep_alive"] == "30s"
    assert captured_payloads[2]["keep_alive"] == 0
    assert captured_payloads[0]["options"]["num_predict"] == 192

    # Verify every sent image was downscaled <= 512px on longest side.
    for payload in captured_payloads:
        b64_img = payload["messages"][1]["images"][0]
        with Image.open(io.BytesIO(base64.b64decode(b64_img))) as sent_img:
            assert max(sent_img.size) <= 512


def test_whisper_local_provider_factory_and_modes(tmp_path: Path) -> None:
    """create_provider('whisper') returns WhisperLocalProvider and runs all 4 modes fast."""
    from reel2skill.compiler import CognitiveEngine
    from reel2skill.perception import WhisperLocalProvider, create_provider
    from reel2skill.schemas import SourceType, TimelineEvent, UnifiedTimeline, VideoMetadata

    provider = create_provider("whisper", Reel2SkillSettings(cache_dir=tmp_path / "cache"))
    assert isinstance(provider, WhisperLocalProvider)
    assert provider.name == "whisper"

    timeline = UnifiedTimeline(
        cache_key="whisper00000001",
        metadata=VideoMetadata(
            source="demo.mp4",
            source_type=SourceType.LOCAL_FILE,
            video_id="whisper00000001",
            title="UV Quickstart",
            duration_seconds=12.0,
        ),
        events=[
            TimelineEvent(
                start_seconds=0.0,
                end_seconds=6.0,
                timestamp_label="00:00",
                spoken_text="Run uv init and check astral-sh/ruff on GitHub.",
                code_or_commands=["uv init"],
            ),
            TimelineEvent(
                start_seconds=6.0,
                end_seconds=12.0,
                timestamp_label="00:06",
                spoken_text="Then run uv run pytest.",
                code_or_commands=["uv run pytest"],
            ),
        ],
        full_transcript="Run uv init and check astral-sh/ruff on GitHub. Then run uv run pytest.",
        provider_name="whisper",
    )
    engine = CognitiveEngine(provider)
    discussed = engine.discuss(timeline, question="What commands are used?")
    discovered = engine.discover(timeline, verify_online=False)
    playbook = engine.learn(timeline)
    distilled = engine.distill_to_skill(timeline, skill_name="uv-quickstart")

    assert "uv init" in discussed.answer
    assert any(e.normalized_name == "astral-sh/ruff" for e in discovered.entities)
    assert len(playbook.steps) == 2
    assert distilled.security_report.passed is True
    assert distilled.saved_path is None


def test_failed_download_cleans_orphan_cache_dir_and_sets_silent_ytdlp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed remote ingestion must leave zero empty cache folders and configure silent yt-dlp."""
    from reel2skill.ingestion import MediaCache, MediaIngestor

    captured_opts: dict[str, Any] = {}

    class _FailingYDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            captured_opts.update(opts)

        def __enter__(self) -> _FailingYDL:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            del url, download
            raise RuntimeError("TikTok is requiring login for access to this content")

    monkeypatch.setattr("reel2skill.ingestion.downloader.validate_remote_url", lambda u, **_: u)
    monkeypatch.setattr(yt_dlp, "YoutubeDL", _FailingYDL)

    cache_dir = tmp_path / "clean_cache"
    settings = Reel2SkillSettings(cache_dir=cache_dir)
    ingestor = MediaIngestor(settings)

    with pytest.raises(IngestionError, match="login-walled"):
        ingestor.ingest("https://www.tiktok.com/@dev/video/999999")

    assert captured_opts.get("noprogress") is True
    assert captured_opts.get("logger") is not None
    assert MediaCache(cache_dir).list_entries() == []
    if cache_dir.exists():
        assert list(cache_dir.iterdir()) == []


def test_ydl_ssrf_guard_blocks_subrequests_and_redirects_to_loopback() -> None:
    """_install_ydl_ssrf_guard must block sub-requests and 302 redirects targeting private IPs."""
    from types import SimpleNamespace

    from reel2skill.ingestion.downloader import _install_ydl_ssrf_guard

    class _DummyRedirectHandler:
        def redirect_request(
            self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
        ) -> str:
            del req, fp, code, msg, headers
            return newurl

    redir_handler = _DummyRedirectHandler()

    class _DummyRH:
        def _get_instance(self, **_kwargs: Any) -> Any:
            return SimpleNamespace(handlers=[redir_handler])

    class _DummyDirector:
        def __init__(self) -> None:
            self.handlers = {"Urllib": _DummyRH()}

        def send(self, request: Any) -> Any:
            return SimpleNamespace(url=request.url)

    dummy_ydl = SimpleNamespace(_request_director=_DummyDirector())
    _install_ydl_ssrf_guard(dummy_ydl)

    with pytest.raises(ValueError, match="SSRF"):
        dummy_ydl._request_director.send(SimpleNamespace(url="http://127.0.0.1:11434/api/tags"))

    opener = dummy_ydl._request_director.handlers["Urllib"]._get_instance()
    guarded_redir = opener.handlers[0]
    with pytest.raises(ValueError, match="SSRF"):
        guarded_redir.redirect_request(
            SimpleNamespace(full_url="https://public.example/v"),
            None,
            302,
            "Found",
            {},
            "http://169.254.169.254/latest/meta-data/",
        )


def test_extract_keyframes_subsamples_full_duration_without_truncating_tail(
    tmp_path: Path,
) -> None:
    """When candidates exceed max_keyframes, subsampling must still cover the end of the video."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("ffmpeg is required")

    video_path = tmp_path / "multi_scene.mp4"
    colors = ["navy", "crimson", "darkgreen", "goldenrod", "purple", "teal"]
    inputs: list[str] = []
    concat_parts: list[str] = []
    for idx, color in enumerate(colors):
        inputs.extend(["-f", "lavfi", "-i", f"color=c={color}:s=160x120:d=2:r=5"])
        concat_parts.append(f"[{idx}:v]")
    filter_expr = "".join(concat_parts) + f"concat=n={len(colors)}:v=1:a=0[v]"

    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            *inputs,
            "-filter_complex",
            filter_expr,
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    settings = Reel2SkillSettings(
        cache_dir=tmp_path / "cache",
        max_keyframes=3,
        min_frame_interval_seconds=0.5,
    )
    keyframes = FFmpegExtractor(settings).extract_keyframes(video_path, tmp_path / "frames")
    assert len(keyframes) == 3
    assert keyframes[0].timestamp_seconds < 1.0
    assert keyframes[-1].timestamp_seconds >= 9.5


def test_llm_non_slug_skill_name_normalized_and_hashtags_stripped(
    clean_timeline: Any,
) -> None:
    """LLM-returned non-slug skill names must normalize cleanly without ValidationError."""
    from reel2skill.compiler import CognitiveEngine, SkillRenderer
    from reel2skill.interfaces import MultimodalProvider

    slug = SkillRenderer.slugify_skill_name(
        "My AI made 40 videos overnight here Is How 😳 #fyp #claude #ai #english #howtotiktok"
    )
    assert slug == "my-ai-made-40-videos-overnight-here-is-how"

    class _MessyNameLLMProvider(MultimodalProvider):
        @property
        def name(self) -> str:
            return "gemini"

        def transcribe_audio(self, audio_path: Path, duration_seconds: float = 0.0) -> list[Any]:
            del audio_path, duration_seconds
            return []

        def analyze_keyframes(self, keyframes: list[Any], metadata: Any) -> list[Any]:
            del keyframes, metadata
            return []

        def generate_structured(self, system_prompt: str, user_prompt: str, response_model: Any):
            del system_prompt, user_prompt
            raw_json = json.dumps(
                {
                    "name": "Docker Setup_Guide #fyp #devops",
                    "description": "Set up Docker containers cleanly.",
                    "triggers": ["docker setup"],
                    "instructions_markdown": "1. Run `docker compose up -d`.",
                }
            )
            return response_model.model_validate_json(raw_json)

    res = CognitiveEngine(_MessyNameLLMProvider()).distill_to_skill(clean_timeline)
    assert res.skill_draft.name == "docker-setup-guide"
    assert res.security_report.passed is True


def test_tiktok_tracking_params_normalized_in_cache_key(tmp_path: Path) -> None:
    from reel2skill.ingestion import MediaCache

    cache = MediaCache(tmp_path / "cache")
    clean = "https://www.tiktok.com/@creator/video/7000000000000000001"
    noisy = f"{clean}?is_from_webapp=1&sender_device=pc&web_id=1234567890123456789&_r=1&_t=8abc123"
    assert cache.compute_key(clean) == cache.compute_key(noisy)


def test_cli_verify_online_alias_and_distill_yes_flag(
    tmp_path: Path,
    synthetic_mp4: Path,
    fake_provider: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner

    from reel2skill.cli import app

    runner = CliRunner()
    monkeypatch.setenv("REEL2SKILL_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(
        "reel2skill.pipeline.create_provider", lambda *_args, **_kwargs: fake_provider
    )
    monkeypatch.setattr(
        "reel2skill.discovery.verifier.EntityVerifier.verify_entities",
        lambda _self, entities, online=False: entities,
    )

    disc = runner.invoke(app, ["discover", str(synthetic_mp4), "--verify-online", "--json"])
    assert disc.exit_code == 0, disc.output
    parsed_disc = json.loads(disc.output)
    assert parsed_disc["entities"]

    skills_dir = tmp_path / "yes_skills"
    dist = runner.invoke(
        app,
        ["distill", str(synthetic_mp4), "--output-dir", str(skills_dir), "--yes", "--json"],
    )
    assert dist.exit_code == 0, dist.output
    parsed_dist = json.loads(dist.output)
    assert parsed_dist["approved_by_human"] is True
    assert (skills_dir / "ruff-uv-workflow" / "SKILL.md").is_file()


async def test_mcp_token_install_requires_preview_id_and_digest(
    tmp_path: Path,
    synthetic_mp4: Path,
    fake_provider: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError

    monkeypatch.setattr(
        "reel2skill.pipeline.create_provider", lambda *_args, **_kwargs: fake_provider
    )
    allowed_dir = tmp_path / "token_skills"
    token = "strict-oob-token-requires-preview-999"
    settings = Reel2SkillSettings(
        cache_dir=tmp_path / "cache",
        allow_mcp_install=True,
        mcp_approval_token=token,
        allowed_skill_dirs=[allowed_dir],
    )
    server = create_mcp_server(settings)

    # Valid token WITHOUT preview_id / expected_digest MUST be rejected
    with pytest.raises((ToolError, UnexpectedToolError, ValueError)):
        await server.call_tool(
            "save_approved_skill",
            {
                "source": str(synthetic_mp4),
                "output_dir": str(allowed_dir),
                "human_confirmed": True,
                "approval_token": token,
            },
        )
    assert not allowed_dir.exists()
