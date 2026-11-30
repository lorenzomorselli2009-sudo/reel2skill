"""Optional 100% local speech-to-text backed by faster-whisper (CPU int8 by default)."""

from __future__ import annotations

import importlib.util
import logging
import stat
import wave
from pathlib import Path
from typing import Any

from reel2skill.exceptions import PerceptionError
from reel2skill.schemas import TranscriptSegment
from reel2skill.security.paths import is_reparse_or_symlink

logger = logging.getLogger(__name__)

_DEFAULT_MAX_AUDIO_BYTES = 50 * 1024 * 1024
_WHISPER_SAMPLE_RATE = 16000


def _decode_pcm16_mono_16k_wav(audio_path: Path) -> Any | None:
    """Decode a 16kHz mono 16-bit PCM WAV to a float32 numpy array without PyAV.

    Returns None if the file is not a 16kHz mono 16-bit PCM WAV so the caller can
    fall back to faster-whisper's default decoder.
    """
    if audio_path.suffix.lower() != ".wav":
        return None
    try:
        import numpy as np  # type: ignore[import-not-found]

        with wave.open(str(audio_path), "rb") as wf:
            if (
                wf.getnchannels() != 1
                or wf.getsampwidth() != 2
                or wf.getframerate() != _WHISPER_SAMPLE_RATE
                or wf.getcomptype() != "NONE"
            ):
                return None
            frames = wf.readframes(wf.getnframes())
    except (ImportError, OSError, wave.Error):
        return None

    if not frames:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0


class LocalWhisperTranscriber:
    """Offline timestamped audio transcriber using faster-whisper on CPU/int8 by default.

    Running on CPU with int8 quantization avoids VRAM contention with local Ollama vision/text
    models on consumer GPUs (e.g., 8-11 GB VRAM) and requires no CUDA runtime libraries.
    """

    def __init__(
        self,
        model_name: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str | None = None,
        beam_size: int = 1,
        max_audio_bytes: int = _DEFAULT_MAX_AUDIO_BYTES,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.beam_size = beam_size
        self.max_audio_bytes = max_audio_bytes

    @staticmethod
    def is_available() -> bool:
        """Return True if the optional `faster_whisper` package is installed."""
        return importlib.util.find_spec("faster_whisper") is not None

    def _validate_audio_file(self, audio_path: Path) -> Path:
        if is_reparse_or_symlink(audio_path):
            raise PerceptionError(f"Refusing to transcribe symlinked audio file: '{audio_path}'.")
        resolved = audio_path.resolve()
        try:
            st = resolved.stat()
        except OSError as exc:
            raise PerceptionError(f"Audio file not found: '{audio_path}'.") from exc
        if not stat.S_ISREG(st.st_mode):
            raise PerceptionError(f"Audio path is not a regular file: '{audio_path}'.")
        if st.st_size > self.max_audio_bytes:
            raise PerceptionError(
                f"Audio file '{audio_path}' ({st.st_size} bytes) exceeds limit "
                f"({self.max_audio_bytes} bytes)."
            )
        return resolved

    def transcribe(
        self,
        audio_path: Path,
        duration_seconds: float = 0.0,
    ) -> list[TranscriptSegment]:
        """Transcribe a WAV/audio file into timestamped TranscriptSegment entries."""
        del duration_seconds
        if not self.is_available():
            logger.info(
                "faster-whisper is not installed; skipping local audio transcription. "
                "Install with `uv sync --extra local-stt`."
            )
            return []

        resolved = self._validate_audio_file(audio_path)

        audio_input: Any = _decode_pcm16_mono_16k_wav(resolved)
        if audio_input is None:
            audio_input = str(resolved)
        elif len(audio_input) == 0:
            return []

        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        model: Any = None
        try:
            try:
                model = WhisperModel(
                    self.model_name,
                    device=self.device,
                    compute_type=self.compute_type,
                    local_files_only=True,
                )
            except TypeError:
                model = WhisperModel(
                    self.model_name,
                    device=self.device,
                    compute_type=self.compute_type,
                )
            except Exception:
                model = WhisperModel(
                    self.model_name,
                    device=self.device,
                    compute_type=self.compute_type,
                    local_files_only=False,
                )
            raw_segments, _info = model.transcribe(
                audio_input,
                language=self.language,
                vad_filter=True,
                beam_size=self.beam_size,
            )
            segments: list[TranscriptSegment] = []
            for seg in raw_segments:
                text = str(getattr(seg, "text", "") or "").strip()
                if not text:
                    continue
                start = max(0.0, float(getattr(seg, "start", 0.0) or 0.0))
                end = max(start, float(getattr(seg, "end", start) or start))
                segments.append(
                    TranscriptSegment(
                        start_seconds=round(start, 2),
                        end_seconds=round(end, 2),
                        text=text,
                    )
                )
            return segments
        except PerceptionError:
            raise
        except Exception as exc:
            raise PerceptionError(f"Local faster-whisper transcription failed: {exc}") from exc
        finally:
            if model is not None:
                del model
