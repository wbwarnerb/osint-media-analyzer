"""YouTube audio ingestion (yt-dlp Python API + ffmpeg).

* `parse_youtube_url` is a strict allow-list validator: http(s) only, YouTube hosts only, and a valid
  11-character video id. The URL handed to yt-dlp is *rebuilt* from the id, so no user-supplied query
  string, playlist, or shell text ever reaches the downloader. No shell is ever involved.
* `download_audio` fetches the best audio stream into the run directory and returns the file + metadata.
  The caller (pipeline) converts it to mono WAV with ffmpeg and makes a browser-playable MP3.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

YT_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com",
            "youtube-nocookie.com", "www.youtube-nocookie.com", "youtu.be", "www.youtu.be"}
ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
MAX_URL_LEN = 2048


class YouTubeError(ValueError):
    """User-facing ingestion error (bad URL, unavailable video, yt-dlp missing...)."""


def parse_youtube_url(url: str) -> dict:
    if not isinstance(url, str) or not url.strip():
        raise YouTubeError("Please paste a YouTube link.")
    url = url.strip()
    if len(url) > MAX_URL_LEN or any(c.isspace() or ord(c) < 32 for c in url):
        raise YouTubeError("That doesn't look like a single YouTube link.")
    p = urlparse(url)
    if p.scheme not in ("http", "https"):
        raise YouTubeError("Only http:// or https:// YouTube links are supported.")
    if p.username or p.password:
        raise YouTubeError("YouTube links with embedded credentials are not allowed.")
    host = (p.hostname or "").lower()
    try:
        port = p.port
    except ValueError:
        port = -1
    if host not in YT_HOSTS or port not in (None, 80, 443):
        raise YouTubeError(f"'{host or url[:40]}' is not a YouTube address "
                           "(youtube.com, youtu.be, youtube-nocookie.com).")
    vid = None
    parts = [x for x in p.path.split("/") if x]
    if host.endswith("youtu.be"):
        vid = parts[0] if parts else None
    elif p.path.rstrip("/") == "/watch":
        vid = (parse_qs(p.query).get("v") or [None])[0]
    elif len(parts) > 1 and parts[0] in ("shorts", "live", "embed", "v"):
        vid = parts[1]
    if not vid or not ID_RE.match(vid):
        raise YouTubeError("Could not find a valid video id in that link. Use a youtube.com/watch?v=…, "
                           "youtu.be/…, or /shorts/… link to a single video.")
    return {"video_id": vid, "url": f"https://www.youtube.com/watch?v={vid}"}


def ytdlp_status() -> dict:
    try:
        import yt_dlp

        return {"installed": True, "version": yt_dlp.version.__version__}
    except Exception as e:  # pragma: no cover - depends on env
        return {"installed": False, "error": str(e)}


def _ydl_class():
    try:
        import yt_dlp
    except ImportError as e:
        raise YouTubeError("yt-dlp is not installed. Run: uv pip install -e . (or uv pip install yt-dlp)") from e
    return yt_dlp.YoutubeDL


def _iso_date(d: str | None) -> str | None:
    if d and re.fullmatch(r"\d{8}", d):
        return f"{d[:4]}-{d[4:6]}-{d[6:]}"
    return d


def download_audio(url: str, out_dir: str | Path, progress: Callable[[str], None] | None = None,
                   max_minutes: float = 180.0) -> tuple[Path, dict]:
    """Download best audio for one YouTube video. Returns (file_path, source_metadata)."""
    info_in = parse_youtube_url(url)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    say = progress or (lambda m: None)
    last = {"pct": -10}

    def hook(d):
        if d.get("status") == "downloading":
            tot = d.get("total_bytes") or d.get("total_bytes_estimate")
            if tot:
                pct = int(100 * d.get("downloaded_bytes", 0) / tot)
                if pct - last["pct"] >= 20:
                    last["pct"] = pct
                    say(f"Downloading YouTube audio… {pct}%")

    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(out_dir / "source_audio.%(ext)s"),
        "noplaylist": True, "quiet": True, "no_warnings": True, "noprogress": True,
        "restrictfilenames": True, "socket_timeout": 30, "retries": 3, "progress_hooks": [hook],
        "max_filesize": 2 * 1024 ** 3,
    }
    runtimes = {n: {} for n in ("deno", "node", "bun") if shutil.which(n)}
    if runtimes:  # YouTube extraction needs a JS runtime for signature solving
        opts["js_runtimes"] = runtimes
    ff = shutil.which("ffmpeg")
    if ff:
        opts["ffmpeg_location"] = str(Path(ff).parent)
    YDL = _ydl_class()
    try:
        with YDL(opts) as ydl:
            say("Fetching YouTube video info…")
            pre = ydl.extract_info(info_in["url"], download=False)
            dur = (pre or {}).get("duration")
            if dur and dur > max_minutes * 60:
                raise YouTubeError(f"Video is {dur / 3600:.1f} h long; analyse a slice instead "
                                   "(set start/duration) or download it yourself.")
            say(f"Downloading YouTube audio: {(pre or {}).get('title', info_in['video_id'])}")
            info = ydl.extract_info(info_in["url"], download=True)
            dl = (info.get("requested_downloads") or [{}])[0].get("filepath") or ydl.prepare_filename(info)
    except YouTubeError:
        raise
    except Exception as e:
        msg = ANSI.sub("", str(e)).replace("ERROR: ", "").strip().splitlines()
        raise YouTubeError("YouTube download failed: " + (msg[-1] if msg else type(e).__name__)[:300]) from e
    path = Path(dl)
    if not path.exists():
        cands = sorted(out_dir.glob("source_audio.*"))
        if not cands:
            raise YouTubeError("yt-dlp finished but produced no audio file.")
        path = cands[0]
    meta = {
        "type": "youtube",
        "video_id": info.get("id") or info_in["video_id"],
        "title": info.get("title"),
        "uploader": info.get("uploader") or info.get("channel"),
        "upload_date": _iso_date(info.get("upload_date")),
        "duration": info.get("duration"),
        "webpage_url": info.get("webpage_url") or info_in["url"],
    }
    return path, meta


def download_video(url: str, out_dir: str | Path, progress: Callable[[str], None] | None = None,
                   max_height: int = 720) -> Path:
    """Download the video stream (≤ max_height, no audio) for frame grabs. Returns the file path."""
    info_in = parse_youtube_url(url)
    out_dir = Path(out_dir)
    say = progress or (lambda m: None)
    have = sorted(out_dir.glob("source_video.*"))
    if have:
        return have[0]
    opts = {
        "format": f"bv*[height<={max_height}][ext=mp4]/bv*[height<={max_height}]/b[height<={max_height}]/b",
        "outtmpl": str(out_dir / "source_video.%(ext)s"),
        "noplaylist": True, "quiet": True, "no_warnings": True, "noprogress": True,
        "restrictfilenames": True, "socket_timeout": 30, "retries": 3, "max_filesize": 2 * 1024 ** 3,
    }
    runtimes = {n: {} for n in ("deno", "node", "bun") if shutil.which(n)}
    if runtimes:
        opts["js_runtimes"] = runtimes
    YDL = _ydl_class()
    try:
        with YDL(opts) as ydl:
            say("Downloading YouTube video stream for frame grabs…")
            info = ydl.extract_info(info_in["url"], download=True)
            dl = (info.get("requested_downloads") or [{}])[0].get("filepath") or ydl.prepare_filename(info)
    except Exception as e:
        msg = ANSI.sub("", str(e)).replace("ERROR: ", "").strip().splitlines()
        raise YouTubeError("YouTube video download failed: " + (msg[-1] if msg else type(e).__name__)[:300]) from e
    path = Path(dl)
    if not path.exists():
        cands = sorted(out_dir.glob("source_video.*"))
        if not cands:
            raise YouTubeError("yt-dlp finished but produced no video file.")
        path = cands[0]
    return path
