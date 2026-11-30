"""Video downloading and local file normalization into the media cache."""

from __future__ import annotations

import re
import shutil
import stat
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import yt_dlp

from reel2skill.config import Reel2SkillSettings
from reel2skill.exceptions import IngestionError
from reel2skill.ingestion.extractor import FFmpegExtractor
from reel2skill.schemas import SourceType, VideoMetadata
from reel2skill.security.net import extract_uri_scheme, validate_remote_url
from reel2skill.security.paths import is_reparse_or_symlink

ALLOWED_VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".webm", ".m4v"})
ALLOWED_COOKIE_BROWSERS = frozenset(
    {"chrome", "chromium", "edge", "firefox", "brave", "opera", "vivaldi", "safari"}
)
_SAFE_PROFILE_RE = re.compile(r"^[A-Za-z0-9 ._+-]{1,64}\Z")
_MAX_COOKIES_FILE_BYTES = 5 * 1024 * 1024
_IGNORED_DOWNLOAD_SUFFIXES = frozenset(
    {".part", ".ytdl", ".json", ".jpg", ".jpeg", ".png", ".webp", ".vtt", ".srt", ".ass"}
)


def _parse_cookies_from_browser(raw: str) -> tuple[str] | tuple[str, str]:
    """Validate and parse a user-configured browser spec (e.g. 'firefox' or 'chrome:Default')."""
    cleaned = raw.strip()
    if not cleaned or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise IngestionError("Invalid cookies_from_browser setting: contains control characters.")
    if ":" in cleaned:
        browser, profile = cleaned.split(":", 1)
    else:
        browser, profile = cleaned, ""
    browser_norm = browser.strip().lower()
    if browser_norm not in ALLOWED_COOKIE_BROWSERS:
        allowed = ", ".join(sorted(ALLOWED_COOKIE_BROWSERS))
        raise IngestionError(
            f"Unsupported browser '{browser}' for cookies_from_browser. Allowed: {allowed}."
        )
    profile_clean = profile.strip()
    if profile_clean:
        if (
            ".." in profile_clean
            or "/" in profile_clean
            or "\\" in profile_clean
            or not _SAFE_PROFILE_RE.match(profile_clean)
        ):
            raise IngestionError("Unsafe browser profile name in cookies_from_browser.")
        return (browser_norm, profile_clean)
    return (browser_norm,)


def _validate_cookies_file(path: Path) -> str:
    """Validate a user-configured Netscape cookies.txt file path safely."""
    raw_str = str(path)
    if not raw_str or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_str):
        raise IngestionError("Invalid cookies_file path: contains control characters.")
    if is_reparse_or_symlink(path):
        raise IngestionError(f"Refusing symlinked cookies_file: '{path}'.")
    resolved = path.resolve()
    try:
        st = resolved.stat()
    except OSError as exc:
        raise IngestionError(f"cookies_file does not exist or cannot be read: '{path}'.") from exc
    if not stat.S_ISREG(st.st_mode):
        raise IngestionError(f"cookies_file is not a regular file: '{path}'.")
    if st.st_size > _MAX_COOKIES_FILE_BYTES:
        raise IngestionError(
            f"cookies_file '{path}' exceeds maximum size ({_MAX_COOKIES_FILE_BYTES} bytes)."
        )
    return str(resolved)


def _matches_domain(host: str, domain: str) -> bool:
    return host == domain or host.endswith(f".{domain}")


def _format_ytdlp_error(source_url: str, exc: Exception) -> str:
    msg = str(exc)
    lowered = msg.lower()
    if any(
        token in lowered
        for token in ("login", "sign in", "cookies", "private", "401", "403", "age-restricted")
    ):
        advice = (
            "The video appears to be private, age-restricted, or login-walled. "
            "Configure REEL2SKILL_COOKIES_FROM_BROWSER (e.g. 'firefox') or "
            "REEL2SKILL_COOKIES_FILE (cookies.txt), or download the video locally as an MP4 "
            "and pass the local file path to reel2skill."
        )
    elif any(
        token in lowered
        for token in ("timed out", "timeout", "connection", "urlopen", "network", "dns", "resolve")
    ):
        advice = (
            "A network or DNS error occurred while reaching the video host. "
            "Verify your internet connection and URL, then retry."
        )
    else:
        advice = (
            "Verify the URL is publicly accessible and supported by yt-dlp, "
            "or download the video locally as an MP4 and pass the local path."
        )
    return f"Failed to download video from '{source_url}': {msg}. {advice}"


class _SilentYDLLogger:
    """Suppress direct yt-dlp stdout/stderr writes so --json and MCP stdio stay clean."""

    def debug(self, msg: str) -> None:
        del msg

    def info(self, msg: str) -> None:
        del msg

    def warning(self, msg: str) -> None:
        del msg

    def error(self, msg: str) -> None:
        del msg


def _install_ydl_ssrf_guard(ydl: Any) -> None:
    """Guard every yt-dlp sub-request and HTTP redirect hop against SSRF to non-public IPs."""
    director = getattr(ydl, "_request_director", None)
    orig_send = getattr(director, "send", None)
    if director is None or not callable(orig_send):
        return

    for handler in getattr(director, "handlers", {}).values():
        get_instance = getattr(handler, "_get_instance", None)
        if not callable(get_instance):
            continue
        orig_get_instance = get_instance

        def _make_safe_opener(*args: Any, _orig: Any = orig_get_instance, **kwargs: Any) -> Any:
            opener = _orig(*args, **kwargs)
            for h in getattr(opener, "handlers", ()):
                orig_redirect = getattr(h, "redirect_request", None)
                if callable(orig_redirect) and not getattr(h, "_r2s_guarded", False):

                    def _safe_redirect(
                        req: Any,
                        fp: Any,
                        code: int,
                        msg: str,
                        headers: Any,
                        newurl: str,
                        _orig_redir: Any = orig_redirect,
                    ) -> Any:
                        resolved_target = urljoin(getattr(req, "full_url", ""), newurl)
                        validate_remote_url(resolved_target, resolve_dns=True)
                        return _orig_redir(req, fp, code, msg, headers, newurl)

                    h.redirect_request = _safe_redirect
                    h._r2s_guarded = True
            return opener

        handler._get_instance = _make_safe_opener

    def _guarded_send(request: Any) -> Any:
        req_url = getattr(request, "url", None)
        if isinstance(req_url, str) and req_url:
            validate_remote_url(req_url, resolve_dns=True)
        response = orig_send(request)
        resp_url = getattr(response, "url", None)
        if isinstance(resp_url, str) and resp_url and resp_url != req_url:
            validate_remote_url(resp_url, resolve_dns=True)
        return response

    director.send = _guarded_send


class VideoDownloader:
    """Classifies video sources and copies local files or downloads remote URLs safely."""

    def __init__(self, settings: Reel2SkillSettings) -> None:
        self.settings = settings

    @staticmethod
    def classify_source(source: str | Path) -> SourceType:
        """Classify a source string or Path as local file, YouTube, TikTok, Instagram, or URL.

        Explicitly rejects non-http/https URI schemes (e.g. file://, ftp://, gopher://).
        """
        if isinstance(source, Path):
            return SourceType.LOCAL_FILE

        raw = str(source).strip()
        scheme = extract_uri_scheme(raw)
        if scheme is not None:
            if scheme not in {"http", "https"}:
                raise IngestionError(
                    f"Forbidden or unsupported URI scheme '{scheme}:' in source '{raw}'. "
                    "Only public http://, https:// URLs or local video file paths are allowed."
                )
            parsed = urlsplit(raw)
            if not parsed.netloc or not parsed.hostname:
                raise IngestionError(f"Malformed URL source: '{raw}'.")
            host = parsed.hostname.lower().rstrip(".")
            if _matches_domain(host, "youtube.com") or _matches_domain(host, "youtu.be"):
                return SourceType.YOUTUBE
            if _matches_domain(host, "tiktok.com"):
                return SourceType.TIKTOK
            if _matches_domain(host, "instagram.com"):
                return SourceType.INSTAGRAM
            return SourceType.REMOTE_URL

        return SourceType.LOCAL_FILE

    def download_or_copy(
        self, source: str | Path, target_dir: Path, cache_key: str
    ) -> tuple[Path, VideoMetadata]:
        """Copy a local video or download a remote video into target_dir and return metadata."""
        target_dir = Path(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        source_type = self.classify_source(source)

        if source_type == SourceType.LOCAL_FILE:
            return self._copy_local_file(Path(source), target_dir, cache_key)
        return self._download_remote(str(source).strip(), source_type, target_dir, cache_key)

    def _copy_local_file(
        self, src_path: Path, target_dir: Path, cache_key: str
    ) -> tuple[Path, VideoMetadata]:
        if is_reparse_or_symlink(src_path):
            raise IngestionError(f"Refusing to ingest symlinked video file: '{src_path}'.")
        if not src_path.exists() or not src_path.is_file():
            raise IngestionError(f"Local video file does not exist: '{src_path}'")

        ext = src_path.suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            supported = ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
            raise IngestionError(
                f"Unsupported video extension '{ext or '<none>'}' for '{src_path}'. "
                f"Supported extensions: {supported}."
            )

        file_size = src_path.stat().st_size
        self._enforce_filesize_limit(file_size, None)

        dest_path = target_dir / f"video{ext}"
        if src_path.resolve() != dest_path.resolve():
            shutil.copy2(src_path, dest_path)

        probe = FFmpegExtractor.probe_media(
            dest_path, timeout_seconds=self.settings.ffmpeg_timeout_seconds
        )
        duration = float(probe.get("duration_seconds") or 0.0)
        self._enforce_duration_limit(duration, dest_path)

        metadata = VideoMetadata(
            source=str(src_path),
            source_type=SourceType.LOCAL_FILE,
            video_id=cache_key,
            title=src_path.stem or "Untitled Video",
            duration_seconds=duration,
            width=probe.get("width"),
            height=probe.get("height"),
        )
        return dest_path, metadata

    def _download_remote(
        self,
        source_url: str,
        source_type: SourceType,
        target_dir: Path,
        cache_key: str,
    ) -> tuple[Path, VideoMetadata]:
        try:
            safe_url = validate_remote_url(source_url, resolve_dns=True)
        except ValueError as exc:
            raise IngestionError(f"Blocked unsafe remote URL '{source_url}': {exc}") from exc

        max_duration = self.settings.max_video_duration_seconds
        max_bytes = self.settings.max_video_filesize_bytes

        def _pre_download_filter(
            info_dict: dict[str, Any], *, incomplete: bool = False
        ) -> str | None:
            del incomplete
            dur = info_dict.get("duration")
            if dur is not None and float(dur) > max_duration:
                return f"Video duration {float(dur):.1f}s exceeds limit {max_duration}s."
            fsize = info_dict.get("filesize") or info_dict.get("filesize_approx")
            if fsize is not None and int(fsize) > max_bytes:
                return f"Video size {int(fsize)} bytes exceeds limit {max_bytes} bytes."
            return None

        ydl_opts: dict[str, Any] = {
            "outtmpl": str(target_dir / "video.%(ext)s"),
            "format": "mp4/bestvideo[ext=mp4]+bestaudio[ext=m4a]/best",
            "merge_output_format": "mp4",
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "logger": _SilentYDLLogger(),
            "max_filesize": max_bytes,
            "socket_timeout": 15,
            "enable_file_urls": False,
            "match_filter": _pre_download_filter,
        }
        if self.settings.cookies_file is not None:
            ydl_opts["cookiefile"] = _validate_cookies_file(self.settings.cookies_file)
        elif self.settings.cookies_from_browser:
            ydl_opts["cookiesfrombrowser"] = _parse_cookies_from_browser(
                self.settings.cookies_from_browser
            )

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                _install_ydl_ssrf_guard(ydl)
                info = ydl.extract_info(safe_url, download=True)
        except Exception as exc:
            raise IngestionError(_format_ytdlp_error(safe_url, exc)) from exc

        if not info:
            raise IngestionError(
                f"yt-dlp returned no metadata for '{safe_url}'. Verify the URL is valid."
            )

        if "entries" in info and info["entries"]:
            info = next((entry for entry in info["entries"] if entry), info)

        raw_duration = info.get("duration")
        duration = float(raw_duration) if raw_duration is not None else 0.0
        self._enforce_duration_limit(duration, None)

        dest_path = self._locate_downloaded_video(target_dir)
        if is_reparse_or_symlink(dest_path):
            dest_path.unlink(missing_ok=True)
            raise IngestionError("Downloaded media artifact is a symlink and was rejected.")
        self._enforce_filesize_limit(dest_path.stat().st_size, dest_path)

        width = int(info["width"]) if info.get("width") is not None else None
        height = int(info["height"]) if info.get("height") is not None else None

        if duration <= 0.0 or width is None or height is None:
            probe = FFmpegExtractor.probe_media(
                dest_path, timeout_seconds=self.settings.ffmpeg_timeout_seconds
            )
            if duration <= 0.0:
                duration = float(probe.get("duration_seconds") or 0.0)
            if width is None:
                width = probe.get("width")
            if height is None:
                height = probe.get("height")

        self._enforce_duration_limit(duration, dest_path)

        metadata = VideoMetadata(
            source=safe_url,
            source_type=source_type,
            video_id=str(info.get("id") or cache_key),
            title=str(info.get("title") or "Untitled Video"),
            uploader=info.get("uploader") or info.get("channel"),
            duration_seconds=duration,
            width=width,
            height=height,
            description=info.get("description"),
            webpage_url=info.get("webpage_url") or safe_url,
        )
        return dest_path, metadata

    def _enforce_duration_limit(self, duration: float, video_path: Path | None) -> None:
        if duration > self.settings.max_video_duration_seconds:
            if video_path is not None:
                video_path.unlink(missing_ok=True)
            raise IngestionError(
                f"Video duration {duration:.1f}s exceeds maximum allowed "
                f"{self.settings.max_video_duration_seconds}s."
            )

    def _enforce_filesize_limit(self, size_bytes: int, video_path: Path | None) -> None:
        if size_bytes > self.settings.max_video_filesize_bytes:
            if video_path is not None:
                video_path.unlink(missing_ok=True)
            raise IngestionError(
                f"Video file size {size_bytes} bytes exceeds maximum allowed "
                f"{self.settings.max_video_filesize_bytes} bytes."
            )

    @staticmethod
    def _locate_downloaded_video(target_dir: Path) -> Path:
        preferred = target_dir / "video.mp4"
        if preferred.is_file():
            return preferred

        candidates = [
            path
            for path in sorted(target_dir.glob("video.*"))
            if path.is_file() and path.suffix.lower() not in _IGNORED_DOWNLOAD_SUFFIXES
        ]
        if candidates:
            return candidates[0]

        raise IngestionError(
            f"Download completed but no video file was produced in '{target_dir}'."
        )
