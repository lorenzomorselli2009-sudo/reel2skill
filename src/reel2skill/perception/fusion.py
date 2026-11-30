"""Timeline fusion and subtitle sidecar utilities for multimodal perception."""

from __future__ import annotations

import json
import re
from pathlib import Path

from reel2skill.exceptions import PerceptionError
from reel2skill.schemas import (
    ExtractedKeyframe,
    MediaBundle,
    SourceType,
    TimelineEvent,
    TranscriptSegment,
    UnifiedTimeline,
    VisualObservation,
    format_timestamp,
)
from reel2skill.security.paths import is_reparse_or_symlink, safe_read_text

_MAX_SIDECAR_BYTES = 2 * 1024 * 1024

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)
_SRT_TIME_RE = re.compile(
    r"(?P<start>(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3})\s*-->\s*(?P<end>(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3})"
)
_VTT_TAG_RE = re.compile(r"<[^>]+>")
_TXT_TIMESTAMP_RE = re.compile(r"^\[?(?P<mins>\d{1,3}):(?P<secs>\d{2})\]?\s+(?P<text>.+)$")


def strip_json_fences(raw: str) -> str:
    """Strip markdown code fences and isolate JSON payload if surrounded by prose."""
    text = raw.strip()
    match = _CODE_FENCE_RE.match(text)
    if match:
        text = match.group(1).strip()

    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass

    obj_start = text.find("{")
    obj_end = text.rfind("}")
    arr_start = text.find("[")
    arr_end = text.rfind("]")

    candidates: list[str] = []
    if obj_start != -1 and obj_end > obj_start:
        candidates.append(text[obj_start : obj_end + 1])
    if arr_start != -1 and arr_end > arr_start:
        candidates.append(text[arr_start : arr_end + 1])

    candidates.sort(key=len, reverse=True)
    for candidate in candidates:
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            continue
    return text


def parse_transcript_json(raw_text: str, *, provider_label: str) -> list[TranscriptSegment]:
    """Parse provider JSON transcript output into validated TranscriptSegments."""
    cleaned = strip_json_fences(raw_text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise PerceptionError(
            f"Invalid JSON in {provider_label} transcription output: {exc}"
        ) from exc

    items = data.get("segments", []) if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise PerceptionError(
            f"{provider_label} transcription output must be a JSON list or {{segments: [...]}}."
        )

    segments: list[TranscriptSegment] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        start = float(item.get("start_seconds", item.get("start", 0.0)))
        end = float(item.get("end_seconds", item.get("end", start)))
        segments.append(
            TranscriptSegment(
                start_seconds=max(0.0, start),
                end_seconds=max(max(0.0, start), end),
                text=text,
                confidence=item.get("confidence"),
                speaker=item.get("speaker"),
            )
        )
    return segments


def parse_observations_json(
    raw_text: str,
    batch: list[ExtractedKeyframe],
    *,
    provider_label: str,
) -> list[VisualObservation]:
    """Parse provider JSON keyframe output into VisualObservations linked to keyframes."""
    cleaned = strip_json_fences(raw_text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise PerceptionError(f"Invalid JSON in {provider_label} vision output: {exc}") from exc

    if isinstance(data, dict) and "observations" in data:
        items = data["observations"]
    elif isinstance(data, dict):
        items = [data]
    else:
        items = data

    if not isinstance(items, list):
        raise PerceptionError(
            f"{provider_label} vision output must be a JSON object, list, or "
            "{observations: [...]}."
        )

    observations: list[VisualObservation] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        default_kf = batch[idx] if idx < len(batch) else None
        raw_ts = item.get("timestamp_seconds")
        ts = (
            float(raw_ts)
            if raw_ts is not None
            else (default_kf.timestamp_seconds if default_kf else 0.0)
        )
        matched_kf = default_kf
        if matched_kf is None and batch:
            matched_kf = min(batch, key=lambda kf: abs(kf.timestamp_seconds - ts))

        observations.append(
            VisualObservation(
                timestamp_seconds=max(0.0, ts),
                frame_path=matched_kf.image_path if matched_kf else None,
                ocr_text=str(item.get("ocr_text", "")),
                ui_context=str(item.get("ui_context", "")),
                detected_code_or_commands=[
                    str(c) for c in item.get("detected_code_or_commands", []) if str(c).strip()
                ],
                visual_entities=[str(e) for e in item.get("visual_entities", []) if str(e).strip()],
            )
        )
    return observations


def _parse_cue_timestamp(raw_ts: str) -> float:
    cleaned = raw_ts.strip().replace(",", ".")
    parts = cleaned.split(":")
    if len(parts) == 3:
        hours, minutes, seconds = int(parts[0]), int(parts[1]), float(parts[2])
        return hours * 3600.0 + minutes * 60.0 + seconds
    if len(parts) == 2:
        minutes, seconds = int(parts[0]), float(parts[1])
        return minutes * 60.0 + seconds
    return float(cleaned)


def parse_srt_or_vtt(content: str, *, is_vtt: bool = False) -> list[TranscriptSegment]:
    """Parse SRT or WebVTT subtitle content into chronological TranscriptSegments."""
    normalized = content.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    blocks = re.split(r"\n{2,}", normalized.strip())
    segments: list[TranscriptSegment] = []

    for block in blocks:
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue
        if is_vtt and (
            lines[0].upper().startswith("WEBVTT")
            or lines[0].upper().startswith("NOTE")
            or lines[0].upper().startswith("STYLE")
            or lines[0].upper().startswith("REGION")
        ):
            continue

        time_idx: int | None = None
        time_match: re.Match[str] | None = None
        for idx, line in enumerate(lines):
            match = _SRT_TIME_RE.search(line)
            if match:
                time_idx = idx
                time_match = match
                break
        if time_idx is None or time_match is None:
            continue

        start = max(0.0, _parse_cue_timestamp(time_match.group("start")))
        end = max(start, _parse_cue_timestamp(time_match.group("end")))
        text_lines = lines[time_idx + 1 :]
        if not text_lines:
            continue
        text = _VTT_TAG_RE.sub("", " ".join(text_lines)).strip()
        text = re.sub(r"\s+", " ", text)
        if text:
            segments.append(TranscriptSegment(start_seconds=start, end_seconds=end, text=text))

    return sorted(segments, key=lambda seg: (seg.start_seconds, seg.end_seconds))


def parse_plain_transcript(content: str, duration_seconds: float = 0.0) -> list[TranscriptSegment]:
    """Parse plain-text sidecar transcript, supporting optional [MM:SS] prefixes."""
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if not lines:
        return []

    timed_segments: list[TranscriptSegment] = []
    for line in lines:
        match = _TXT_TIMESTAMP_RE.match(line)
        if match:
            start = int(match.group("mins")) * 60.0 + int(match.group("secs"))
            timed_segments.append(
                TranscriptSegment(
                    start_seconds=start,
                    end_seconds=start,
                    text=match.group("text").strip(),
                )
            )
    if timed_segments:
        for i, seg in enumerate(timed_segments):
            if i + 1 < len(timed_segments):
                seg.end_seconds = max(seg.start_seconds, timed_segments[i + 1].start_seconds)
            else:
                seg.end_seconds = max(seg.start_seconds, duration_seconds)
        return timed_segments

    joined = re.sub(r"\s+", " ", " ".join(lines)).strip()
    if not joined:
        return []
    return [
        TranscriptSegment(
            start_seconds=0.0,
            end_seconds=max(0.0, duration_seconds),
            text=joined,
        )
    ]


def load_subtitle_file(path: Path, duration_seconds: float = 0.0) -> list[TranscriptSegment]:
    """Load and parse a .srt, .vtt, or .txt transcript file safely up to 2 MB."""
    try:
        content = safe_read_text(path, max_bytes=_MAX_SIDECAR_BYTES)
    except ValueError as exc:
        raise PerceptionError(f"Subtitle sidecar rejected: {exc}") from exc
    suffix = path.suffix.lower()
    if suffix == ".srt":
        return parse_srt_or_vtt(content, is_vtt=False)
    if suffix == ".vtt":
        return parse_srt_or_vtt(content, is_vtt=True)
    return parse_plain_transcript(content, duration_seconds=duration_seconds)


def find_and_load_sidecar_transcript(
    media_path: Path,
    duration_seconds: float = 0.0,
    *,
    include_txt: bool = True,
) -> list[TranscriptSegment]:
    """Find and parse sidecar .srt, .vtt, or .txt files next to a media file."""
    extensions = (".srt", ".vtt", ".txt") if include_txt else (".srt", ".vtt")
    candidates: list[Path] = []

    for ext in extensions:
        candidates.append(media_path.with_suffix(ext))

    parent = media_path.parent
    if parent.is_dir():
        for stem in ("video", "transcript", "captions", "subtitles"):
            for ext in extensions:
                candidates.append(parent / f"{stem}{ext}")
        for ext in (".srt", ".vtt"):
            candidates.extend(sorted(parent.glob(f"*{ext}")))

    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve() if candidate.exists() else candidate
        if resolved in seen:
            continue
        seen.add(resolved)
        if candidate.is_file() and not is_reparse_or_symlink(candidate):
            try:
                segments = load_subtitle_file(candidate, duration_seconds=duration_seconds)
            except PerceptionError:
                continue
            if segments:
                return segments
    return []


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


class TimelineBuilder:
    """Synchronizes transcript segments and visual observations into a UnifiedTimeline."""

    def fuse(
        self,
        bundle: MediaBundle,
        segments: list[TranscriptSegment],
        observations: list[VisualObservation],
        provider_name: str,
    ) -> UnifiedTimeline:
        """Align spoken segments and visual observations chronologically."""
        resolved_segments = list(segments)
        if not resolved_segments:
            resolved_segments = self._fallback_sidecar_segments(bundle)

        sorted_segments = sorted(
            resolved_segments,
            key=lambda seg: (seg.start_seconds, seg.end_seconds),
        )
        sorted_observations = sorted(observations, key=lambda obs: obs.timestamp_seconds)

        full_transcript = " ".join(seg.text.strip() for seg in sorted_segments if seg.text.strip())

        if not sorted_observations:
            events = [
                TimelineEvent(
                    start_seconds=seg.start_seconds,
                    end_seconds=max(seg.start_seconds, seg.end_seconds),
                    timestamp_label=format_timestamp(seg.start_seconds),
                    spoken_text=seg.text.strip(),
                )
                for seg in sorted_segments
                if seg.text.strip()
            ]
            return UnifiedTimeline(
                cache_key=bundle.cache_key,
                metadata=bundle.metadata,
                events=events,
                full_transcript=full_transcript,
                provider_name=provider_name,
            )

        windows = self._build_observation_windows(
            sorted_observations, sorted_segments, bundle.metadata.duration_seconds
        )
        assigned_segments = self._assign_segments_to_windows(
            sorted_observations, sorted_segments, windows
        )

        events: list[TimelineEvent] = []
        prev_ocr = ""
        for idx, obs in enumerate(sorted_observations):
            win_start, win_end = windows[idx]
            spoken = " ".join(
                seg.text.strip() for seg in assigned_segments[idx] if seg.text.strip()
            )
            raw_ocr = obs.ocr_text.strip()
            if raw_ocr and raw_ocr == prev_ocr:
                ocr_text = ""
            else:
                ocr_text = raw_ocr
                if raw_ocr:
                    prev_ocr = raw_ocr

            commands = _dedupe_preserve_order(list(obs.detected_code_or_commands))
            events.append(
                TimelineEvent(
                    start_seconds=obs.timestamp_seconds,
                    end_seconds=max(obs.timestamp_seconds, win_end),
                    timestamp_label=format_timestamp(obs.timestamp_seconds),
                    spoken_text=spoken,
                    ocr_text=ocr_text,
                    visual_summary=obs.ui_context.strip(),
                    code_or_commands=commands,
                    frame_path=obs.frame_path,
                )
            )

        return UnifiedTimeline(
            cache_key=bundle.cache_key,
            metadata=bundle.metadata,
            events=events,
            full_transcript=full_transcript,
            provider_name=provider_name,
        )

    def _fallback_sidecar_segments(self, bundle: MediaBundle) -> list[TranscriptSegment]:
        duration = bundle.metadata.duration_seconds
        source_str = bundle.metadata.source
        if bundle.metadata.source_type == SourceType.LOCAL_FILE:
            source_path = Path(source_str)
            if source_path.exists() and not is_reparse_or_symlink(source_path):
                found = find_and_load_sidecar_transcript(
                    source_path, duration_seconds=duration, include_txt=False
                )
                if found:
                    return found
        if bundle.video_path.exists() and not is_reparse_or_symlink(bundle.video_path):
            return find_and_load_sidecar_transcript(
                bundle.video_path, duration_seconds=duration, include_txt=False
            )
        return []

    @staticmethod
    def _build_observation_windows(
        observations: list[VisualObservation],
        segments: list[TranscriptSegment],
        duration_seconds: float,
    ) -> list[tuple[float, float]]:
        max_seg_end = max((seg.end_seconds for seg in segments), default=0.0)
        windows: list[tuple[float, float]] = []
        for idx, obs in enumerate(observations):
            win_start = 0.0 if idx == 0 else obs.timestamp_seconds
            if idx + 1 < len(observations):
                win_end = max(win_start, observations[idx + 1].timestamp_seconds)
            else:
                win_end = max(duration_seconds, obs.timestamp_seconds, max_seg_end)
            windows.append((win_start, win_end))
        return windows

    @staticmethod
    def _assign_segments_to_windows(
        observations: list[VisualObservation],
        segments: list[TranscriptSegment],
        windows: list[tuple[float, float]],
    ) -> list[list[TranscriptSegment]]:
        buckets: list[list[TranscriptSegment]] = [[] for _ in observations]
        for seg in segments:
            seg_mid = (seg.start_seconds + seg.end_seconds) / 2.0
            best_idx = 0
            best_overlap = -1.0
            best_dist = float("inf")

            for idx, (win_start, win_end) in enumerate(windows):
                overlap = min(seg.end_seconds, win_end) - max(seg.start_seconds, win_start)
                if overlap == 0.0 and win_start <= seg.start_seconds <= win_end:
                    overlap = 0.0001
                dist = abs(seg_mid - observations[idx].timestamp_seconds)
                if overlap > 0.0:
                    if overlap > best_overlap or (overlap == best_overlap and dist < best_dist):
                        best_overlap = overlap
                        best_dist = dist
                        best_idx = idx
                elif best_overlap <= 0.0 and dist < best_dist:
                    best_dist = dist
                    best_idx = idx

            buckets[best_idx].append(seg)
        return buckets
