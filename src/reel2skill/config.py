"""Runtime configuration for reel2skill via environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Reel2SkillSettings(BaseSettings):
    """Application settings loaded from environment variables with REEL2SKILL_ prefix."""

    model_config = SettingsConfigDict(
        env_prefix="REEL2SKILL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    cache_dir: Path = Field(default_factory=lambda: Path.home() / ".cache" / "reel2skill")
    provider: Literal["auto", "gemini", "openai", "ollama", "whisper", "heuristic"] = "auto"

    gemini_api_key: str | None = None
    gemini_vision_model: str = "gemini-4-hydrogen"
    gemini_transcribe_model: str = "gemini-3.5-transcribe"

    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_vision_model: str = "gpt-4o-mini"
    openai_transcribe_model: str = "whisper-1"

    ollama_host: str = "http://127.0.0.1:11434"
    ollama_vision_model: str = "qwen2.5vl:7b"
    ollama_text_model: str = "qwen2.5:14b-instruct-q4_K_M"
    ollama_keep_alive: int | str = 0
    ollama_batch_keep_alive: int | str = "30s"
    ollama_max_image_dim: int = Field(default=640, ge=256, le=2048)
    ollama_max_vision_frames: int = Field(default=6, ge=1, le=30)
    ollama_vision_num_predict: int = Field(default=256, ge=64, le=2048)

    # Optional 100% local speech-to-text (faster-whisper on CPU int8 -> zero VRAM conflict)
    local_stt_enabled: bool = True
    local_stt_model: str = "base"
    local_stt_device: Literal["cpu", "auto", "cuda"] = "cpu"
    local_stt_compute_type: str = "int8"
    local_stt_beam_size: int = Field(default=1, ge=1, le=10)
    local_stt_language: str | None = None

    scene_threshold: float = Field(default=0.22, ge=0.01, le=0.95)
    min_frame_interval_seconds: float = Field(default=1.0, ge=0.1)
    max_frame_gap_seconds: float = Field(default=6.0, ge=1.0, le=120.0)
    max_keyframes: int = Field(default=20, ge=1, le=120)
    dhash_hamming_threshold: int = Field(default=6, ge=0, le=64)
    max_video_duration_seconds: int = Field(default=600, ge=5)

    # Optional authenticated yt-dlp cookies (user-configured only, NEVER exposed to MCP LLM args)
    cookies_from_browser: str | None = None
    cookies_file: Path | None = None

    # Security & resource exhaustion limits
    max_video_filesize_bytes: int = Field(default=100 * 1024 * 1024, ge=1024)
    max_audio_bytes: int = Field(default=50 * 1024 * 1024, ge=1024)
    max_frame_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    max_sidecar_bytes: int = Field(default=2 * 1024 * 1024, ge=1024)
    ffmpeg_timeout_seconds: int = Field(default=120, ge=5)

    # MCP & skill installation security controls (fail-closed by default)
    allow_mcp_install: bool = False
    mcp_approval_token: str | None = None
    allowed_skill_dirs: list[Path] = Field(
        default_factory=lambda: [Path(".agents/skills"), Path("skills")]
    )
    allow_skill_overwrite: bool = False

    @model_validator(mode="after")
    def _populate_standard_api_keys(self) -> Reel2SkillSettings:
        if not self.gemini_api_key:
            self.gemini_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not self.openai_api_key:
            self.openai_api_key = os.getenv("OPENAI_API_KEY")
        return self
