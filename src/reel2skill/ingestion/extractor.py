"""FFmpeg and FFprobe media extraction, probing, and perceptual keyframe deduplication."""

from __future__ import annotations

import json
import re
import shutil
import stat
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from reel2skill.config import Reel2SkillSettings
from reel2skill.exceptions import FFmpegNotFoundError, IngestionError
from reel2skill.schemas import ExtractedKeyframe
from reel2skill.security.paths import is_reparse_or_symlink

_PTS_TIME_RE = re.compile(r"pts_time:([\d.]+)")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_DEFAULT_SUBPROCESS_TIMEOUT_SECONDS = 120


def _validate_media_input_path(video_path: Path) -> Path:
    """Resolve and validate a local video input path against argument and protocol injection."""
    raw_str = str(video_path)
    if not raw_str or _CONTROL_CHAR_RE.search(raw_str):
        raise IngestionError("Media path contains invalid control characters.")

    if is_reparse_or_symlink(video_path):
        raise IngestionError(f"Refusing to process symlinked media file: '{video_path}'.")

    resolved = video_path.resolve()
    try:
        st = resolved.stat()
    except OSError as exc:
        raise IngestionError(
            f"Media file does not exist or cannot be inspected: '{video_path}'"
        ) from exc

    if not stat.S_ISREG(st.st_mode):
        raise IngestionError(f"Media input is not a regular file: '{video_path}'.")
    return resolved


def _safe_ffmpeg_input_arg(video_path: Path) -> str:
    """Return an explicit file: URI argument so leading '-' or protocol prefixes cannot inject."""
    resolved = _validate_media_input_path(video_path)
    return f"file:{resolved}"


def _safe_ffmpeg_output_arg(output_path: Path) -> str:
    """Resolve an output path and ensure it cannot be parsed as an FFmpeg CLI flag."""
    raw_str = str(output_path)
    if not raw_str or _CONTROL_CHAR_RE.search(raw_str):
        raise IngestionError("FFmpeg output path contains invalid control characters.")
    resolved = output_path.resolve()
    out_str = str(resolved)
    if out_str.startswith("-"):
        raise IngestionError(f"Unsafe FFmpeg output path starting with '-': '{out_str}'.")
    return out_str


class FFmpegExtractor:
    """Extracts audio tracks and deduplicated keyframes from video files using FFmpeg."""

    def __init__(self, settings: Reel2SkillSettings) -> None:
        self.settings = settings

    @staticmethod
    def ensure_ffmpeg() -> tuple[str, str]:
        """Verify ffmpeg and ffprobe are available on PATH and return their executable paths."""
        ffmpeg_bin = shutil.which("ffmpeg")
        ffprobe_bin = shutil.which("ffprobe")
        if not ffmpeg_bin or not ffprobe_bin:
            raise FFmpegNotFoundError(
                "Both 'ffmpeg' and 'ffprobe' must be installed and available on PATH. "
                "Install FFmpeg (e.g., `winget install Gyan.FFmpeg`, `brew install ffmpeg`, "
                "or `sudo apt install ffmpeg`) and retry."
            )
        return ffmpeg_bin, ffprobe_bin

    @staticmethod
    def probe_media(
        video_path: Path,
        *,
        timeout_seconds: int = _DEFAULT_SUBPROCESS_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        """Inspect video duration, resolution, and audio presence via hardened ffprobe."""
        _, ffprobe_bin = FFmpegExtractor.ensure_ffmpeg()
        safe_input = _safe_ffmpeg_input_arg(video_path)
        try:
            proc = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "quiet",
                    "-protocol_whitelist",
                    "file",
                    "-print_format",
                    "json",
                    "-show_format",
                    "-show_streams",
                    "--",
                    safe_input,
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise IngestionError(
                f"ffprobe timed out after {timeout_seconds}s for '{video_path}'."
            ) from exc

        if proc.returncode != 0:
            detail = proc.stderr.strip() or f"exit code {proc.returncode}"
            raise IngestionError(f"ffprobe failed for '{video_path}': {detail}")

        try:
            payload = json.loads(proc.stdout or "{}")
        except json.JSONDecodeError as exc:
            raise IngestionError(
                f"ffprobe returned invalid JSON for '{video_path}': {exc}"
            ) from exc

        streams: list[dict[str, Any]] = payload.get("streams") or []
        fmt: dict[str, Any] = payload.get("format") or {}

        video_stream = next(
            (stream for stream in streams if stream.get("codec_type") == "video"),
            None,
        )
        has_audio = any(stream.get("codec_type") == "audio" for stream in streams)

        raw_duration = fmt.get("duration")
        if raw_duration is None and video_stream is not None:
            raw_duration = video_stream.get("duration")

        try:
            duration_seconds = max(0.0, float(raw_duration)) if raw_duration is not None else 0.0
        except (TypeError, ValueError):
            duration_seconds = 0.0

        width = (
            int(video_stream["width"])
            if video_stream is not None and video_stream.get("width") is not None
            else None
        )
        height = (
            int(video_stream["height"])
            if video_stream is not None and video_stream.get("height") is not None
            else None
        )

        return {
            "duration_seconds": duration_seconds,
            "width": width,
            "height": height,
            "has_audio": has_audio,
        }

    def extract_audio(self, video_path: Path, output_wav: Path) -> Path | None:
        """Extract mono 16kHz PCM WAV audio, or return None if the video has no audio stream."""
        ffmpeg_bin, _ = self.ensure_ffmpeg()
        timeout = self.settings.ffmpeg_timeout_seconds
        probe = self.probe_media(video_path, timeout_seconds=timeout)
        if not probe["has_audio"]:
            return None

        output_wav = Path(output_wav)
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        safe_input = _safe_ffmpeg_input_arg(video_path)
        safe_output = _safe_ffmpeg_output_arg(output_wav)
        try:
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-nostdin",
                    "-protocol_whitelist",
                    "file",
                    "-i",
                    safe_input,
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    safe_output,
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise IngestionError(
                f"ffmpeg audio extraction timed out after {timeout}s for '{video_path}'."
            ) from exc

        if proc.returncode != 0:
            detail = proc.stderr.strip() or f"exit code {proc.returncode}"
            raise IngestionError(f"ffmpeg audio extraction failed for '{video_path}': {detail}")

        return output_wav

    @staticmethod
    def compute_dhash(image_path: Path) -> str:
        """Compute a 64-bit difference hash (dHash) returned as a 16-char hex string."""
        try:
            with Image.open(image_path) as image:
                grayscale = ImageOps.grayscale(image)
                resized = grayscale.resize((9, 8), Image.Resampling.LANCZOS)
                pixels = list(resized.tobytes())
        except Image.DecompressionBombError as exc:
            raise IngestionError(f"Image '{image_path}' exceeds safe pixel limits: {exc}") from exc

        value = 0
        for row in range(8):
            row_offset = row * 9
            for col in range(8):
                bit = 1 if pixels[row_offset + col] > pixels[row_offset + col + 1] else 0
                value = (value << 1) | bit
        return f"{value:016x}"

    @staticmethod
    def hamming_distance(h1: str, h2: str) -> int:
        """Return the Hamming distance between two hex dHash strings."""
        return (int(h1, 16) ^ int(h2, 16)).bit_count()

    @staticmethod
    def _mean_luma(image_path: Path) -> float:
        """Compute mean grayscale brightness [0..255] to distinguish flat-color scenes."""
        try:
            with Image.open(image_path) as image:
                grayscale = ImageOps.grayscale(image)
                resized = grayscale.resize((16, 16), Image.Resampling.BILINEAR)
                pixels = list(resized.tobytes())
        except Image.DecompressionBombError as exc:
            raise IngestionError(f"Image '{image_path}' exceeds safe pixel limits: {exc}") from exc
        return sum(pixels) / max(1, len(pixels))

    def _has_coverage_gap(
        self,
        timestamps: list[float],
        duration: float,
        max_gap: float,
    ) -> bool:
        """Return True if scene-detected timestamps leave any temporal gap exceeding max_gap."""
        if duration <= 0.0:
            return False
        if len(timestamps) < 2:
            return True
        ordered = sorted(timestamps)
        if ordered[0] > max_gap:
            return True
        for prev_ts, next_ts in zip(ordered, ordered[1:], strict=False):
            if (next_ts - prev_ts) > max_gap:
                return True
        return (duration - ordered[-1]) > max_gap

    def extract_keyframes(self, video_path: Path, output_dir: Path) -> list[ExtractedKeyframe]:
        """Extract hybrid scene-change + gap-filled keyframes with dHash deduplication."""
        ffmpeg_bin, _ = self.ensure_ffmpeg()
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        self._cleanup_glob(output_dir, "raw_*.jpg")
        self._cleanup_glob(output_dir, "uniform_*.jpg")
        self._cleanup_glob(output_dir, "frame_*.jpg")

        timeout = self.settings.ffmpeg_timeout_seconds
        probe = self.probe_media(video_path, timeout_seconds=timeout)
        duration = float(probe.get("duration_seconds") or 0.0)

        raw_pattern = output_dir / "raw_%04d.jpg"
        scene_filter = f"select='eq(n\\,0)+gt(scene\\,{self.settings.scene_threshold})',showinfo"
        scene_files, scene_timestamps = self._run_frame_filter(
            ffmpeg_bin=ffmpeg_bin,
            video_path=video_path,
            vf_expr=scene_filter,
            output_pattern=raw_pattern,
            glob_pattern="raw_*.jpg",
            use_vfr=True,
            output_dir=output_dir,
            timeout_seconds=timeout,
        )

        # Effective gap keeps talking-head / overlay videos evenly covered within max_keyframes.
        effective_max_gap = max(
            self.settings.min_frame_interval_seconds,
            self.settings.max_frame_gap_seconds,
            (duration / self.settings.max_keyframes) if duration > 0 else 0.0,
        )

        candidates: list[tuple[float, Path, float]] = [
            (
                scene_timestamps[idx] if idx < len(scene_timestamps) else float(idx),
                path,
                1.0,
            )
            for idx, path in enumerate(scene_files)
        ]

        scene_ts_list = [ts for ts, _, _ in candidates]

        # Hybrid fallback: add uniform frames if scene detection missed talking-head segments.
        if duration > 0 and self._has_coverage_gap(scene_ts_list, duration, effective_max_gap):
            if len(candidates) < 2 and duration <= effective_max_gap:
                sample_target = min(self.settings.max_keyframes, 6)
                uniform_interval = max(
                    self.settings.min_frame_interval_seconds,
                    duration / sample_target,
                )
            else:
                uniform_interval = effective_max_gap

            uniform_pattern = output_dir / "uniform_%04d.jpg"
            uniform_filter = f"fps=1/{uniform_interval:.4f},showinfo"
            uniform_files, uniform_timestamps = self._run_frame_filter(
                ffmpeg_bin=ffmpeg_bin,
                video_path=video_path,
                vf_expr=uniform_filter,
                output_pattern=uniform_pattern,
                glob_pattern="uniform_*.jpg",
                use_vfr=False,
                output_dir=output_dir,
                timeout_seconds=timeout,
            )
            for idx, path in enumerate(uniform_files):
                ts = (
                    uniform_timestamps[idx]
                    if idx < len(uniform_timestamps)
                    else idx * uniform_interval
                )
                # Never let a synthetic uniform frame preempt a nearby real scene cut.
                if any(
                    abs(ts - sc_ts) < self.settings.min_frame_interval_seconds
                    for sc_ts in scene_ts_list
                ):
                    path.unlink(missing_ok=True)
                    continue
                candidates.append((ts, path, 0.0))

        if not candidates:
            return []

        # Sort chronologically, preferring scene-cut frames when timestamps tie.
        candidates.sort(key=lambda item: (item[0], -item[2]))

        deduped: list[tuple[float, Path, float, str]] = []
        last_kept_ts = 0.0
        last_kept_dhash = ""
        last_kept_luma = 0.0

        for idx, (timestamp, raw_path, scene_score) in enumerate(candidates):
            frame_dhash = self.compute_dhash(raw_path)
            frame_luma = self._mean_luma(raw_path)

            if idx > 0 and deduped:
                elapsed = timestamp - last_kept_ts
                too_close_in_time = elapsed < self.settings.min_frame_interval_seconds
                visually_similar = (
                    self.hamming_distance(frame_dhash, last_kept_dhash)
                    <= self.settings.dhash_hamming_threshold
                    and abs(frame_luma - last_kept_luma) <= 12.0
                )
                # Keep frames that restore temporal coverage on talking-head videos with overlays.
                needed_for_coverage = elapsed >= (effective_max_gap * 0.95)
                if too_close_in_time or (visually_similar and not needed_for_coverage):
                    raw_path.unlink(missing_ok=True)
                    continue

            deduped.append((timestamp, raw_path, scene_score, frame_dhash))
            last_kept_ts = timestamp
            last_kept_dhash = frame_dhash
            last_kept_luma = frame_luma

        # Subsample evenly across the full duration if deduplicated candidates exceed max_keyframes
        max_kf = self.settings.max_keyframes
        if len(deduped) > max_kf:
            if max_kf <= 1:
                chosen_indices = {0}
            else:
                last_idx = len(deduped) - 1
                chosen_indices = {round(step * last_idx / (max_kf - 1)) for step in range(max_kf)}
            selected: list[tuple[float, Path, float, str]] = []
            for pos, entry in enumerate(deduped):
                if pos in chosen_indices:
                    selected.append(entry)
                else:
                    entry[1].unlink(missing_ok=True)
            deduped = selected

        kept: list[ExtractedKeyframe] = []
        for kept_idx, (timestamp, raw_path, scene_score, frame_dhash) in enumerate(deduped):
            final_path = output_dir / f"frame_{kept_idx:04d}.jpg"
            raw_path.replace(final_path)
            kept.append(
                ExtractedKeyframe(
                    index=kept_idx,
                    timestamp_seconds=round(max(0.0, timestamp), 3),
                    image_path=final_path,
                    scene_score=scene_score,
                    dhash=frame_dhash,
                )
            )

        self._cleanup_glob(output_dir, "raw_*.jpg")
        self._cleanup_glob(output_dir, "uniform_*.jpg")
        return kept

    @staticmethod
    def _run_frame_filter(
        *,
        ffmpeg_bin: str,
        video_path: Path,
        vf_expr: str,
        output_pattern: Path,
        glob_pattern: str = "raw_*.jpg",
        use_vfr: bool,
        output_dir: Path,
        timeout_seconds: int = _DEFAULT_SUBPROCESS_TIMEOUT_SECONDS,
    ) -> tuple[list[Path], list[float]]:
        safe_input = _safe_ffmpeg_input_arg(video_path)
        safe_output = _safe_ffmpeg_output_arg(output_pattern)
        cmd = [
            ffmpeg_bin,
            "-y",
            "-nostdin",
            "-protocol_whitelist",
            "file",
            "-i",
            safe_input,
            "-vf",
            vf_expr,
        ]
        if use_vfr:
            cmd.extend(["-fps_mode", "vfr"])
        cmd.append(safe_output)

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise IngestionError(
                f"ffmpeg keyframe extraction timed out after {timeout_seconds}s for '{video_path}'."
            ) from exc

        if proc.returncode != 0:
            detail = proc.stderr.strip() or f"exit code {proc.returncode}"
            raise IngestionError(f"ffmpeg keyframe extraction failed for '{video_path}': {detail}")

        raw_files = sorted(output_dir.glob(glob_pattern))
        timestamps = [float(match) for match in _PTS_TIME_RE.findall(proc.stderr or "")]
        return raw_files, timestamps

    @staticmethod
    def _cleanup_glob(directory: Path, pattern: str) -> None:
        for path in directory.glob(pattern):
            path.unlink(missing_ok=True)
