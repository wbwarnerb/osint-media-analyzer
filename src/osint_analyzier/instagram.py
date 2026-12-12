"""Instagram ingestion (yt-dlp): reels/videos go through the audio pipeline, photo and carousel images become
screengrabs in Visuals.

* `parse_instagram_url` is a strict allow-list validator like the YouTube one: http(s), instagram.com hosts only,
  a /p/, /reel/, /reels/ or /tv/ shortcode. The URL handed to yt-dlp is rebuilt from the shortcode.
* Anonymous by default. Many posts need a signed-in session; that is opt-in only, via
  OSINT_INSTAGRAM_COOKIES_FROM_BROWSER (e.g. "chrome") or OSINT_INSTAGRAM_COOKIES (a cookies.txt path).
  Either one uses the user's own Instagram account.
* Images are fetched only from Instagram's CDN hosts.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from .youtube import ANSI, MAX_URL_LEN, YouTubeError, _iso_date, _ydl_class

IG_HOSTS = {"instagram.com", "www.instagram.com", "m.instagram.com", "instagr.am", "www.instagr.am"}
CODE_RE = re.compile(r"^[A-Za-z0-9_-]{5,64}$")
KINDS = {"p": "p", "reel": "reel", "reels": "reel", "tv": "tv"}
CDN_SUFFIXES = (".cdninstagram.com", ".fbcdn.net")
MAX_IMAGES = 20
MAX_IMAGE_BYTES = 25 * 1024 * 1024
LOGIN_HINT = ("Instagram wants a signed-in session for this post. If you're happy to use your own Instagram "
              "login, start the app with OSINT_INSTAGRAM_COOKIES_FROM_BROWSER=chrome (or set "
              "OSINT_INSTAGRAM_COOKIES to a cookies.txt file). Otherwise save the media yourself and upload it.")


class InstagramError(YouTubeError):
    """User-facing Instagram ingestion error (a YouTubeError so existing handlers catch it)."""


def is_instagram_url(url: str) -> bool:
    try:
        return (urlparse(str(url).strip()).hostname or "").lower() in IG_HOSTS
    except ValueError:
        return False


def parse_instagram_url(url: str) -> dict:
    if not isinstance(url, str) or not url.strip():
        raise InstagramError("Please paste an Instagram link.")
    url = url.strip()
    if len(url) > MAX_URL_LEN or any(c.isspace() or ord(c) < 32 for c in url):
        raise InstagramError("That doesn't look like a single Instagram link.")
    p = urlparse(url)
    if p.scheme not in ("http", "https"):
        raise InstagramError("Only http:// or https:// Instagram links are supported.")
    if p.username or p.password:
        raise InstagramError("Links with embedded credentials are not allowed.")
    host = (p.hostname or "").lower()
    try:
        port = p.port
    except ValueError:
        port = -1
    if host not in IG_HOSTS or port not in (None, 80, 443):
        raise InstagramError(f"'{host or url[:40]}' is not an Instagram address.")
    parts = [x for x in p.path.split("/") if x]
    # /p/CODE, /reel/CODE, /reels/CODE, /tv/CODE, optionally prefixed by /<username>/
    for i, part in enumerate(parts[:2]):
        if part in KINDS and i + 1 < len(parts):
            code = parts[i + 1]
            if CODE_RE.match(code):
                kind = KINDS[part]
                return {"shortcode": code, "kind": kind, "url": f"https://www.instagram.com/{kind}/{code}/"}
    raise InstagramError("Use a link to a single Instagram post or reel (instagram.com/p/…, /reel/… or /tv/…). "
                         "Profiles, stories and highlights aren't supported.")


def _cookie_opts() -> dict:
    browser = (os.getenv("OSINT_INSTAGRAM_COOKIES_FROM_BROWSER") or "").strip()
    if browser:
        return {"cookiesfrombrowser": (browser,)}
    f = (os.getenv("OSINT_INSTAGRAM_COOKIES") or "").strip()
    if f and Path(f).expanduser().is_file():
        return {"cookiefile": str(Path(f).expanduser())}
    return {}


def cookies_mode() -> str | None:
    o = _cookie_opts()
    return ("browser:" + o["cookiesfrombrowser"][0]) if "cookiesfrombrowser" in o else ("file" if o else None)


def _clean_error(e: Exception) -> str:
    msg = ANSI.sub("", str(e)).replace("ERROR: ", "").strip().splitlines()
    text = (msg[-1] if msg else type(e).__name__)[:300]
    low = text.lower()
    if any(k in low for k in ("login", "log in", "logged-in", "registered users", "cookies", "rate-limit", "empty media")):
        text += " " + LOGIN_HINT
    return text


def _best_image(entry: dict) -> str | None:
    thumbs = [t for t in entry.get("thumbnails") or [] if t.get("url")]
    if thumbs:
        best = max(thumbs, key=lambda t: (t.get("width") or 0) * (t.get("height") or 0))
        return best["url"]
    return entry.get("thumbnail")


def _cdn_ok(url: str) -> bool:
    try:
        p = urlparse(url)
    except ValueError:
        return False
    host = (p.hostname or "").lower()
    return p.scheme == "https" and any(host.endswith(s) for s in CDN_SUFFIXES)


def _download_image(url: str, dst: Path, client) -> Path:
    if not _cdn_ok(url):
        raise InstagramError(f"Refusing to fetch an image from outside Instagram's CDN ({urlparse(url).hostname}).")
    with client.stream("GET", url, headers={"Referer": "https://www.instagram.com/"}) as r:
        r.raise_for_status()
        size = 0
        with open(dst, "wb") as fh:
            for chunk in r.iter_bytes():
                size += len(chunk)
                if size > MAX_IMAGE_BYTES:
                    raise InstagramError("An Instagram image was unexpectedly large; skipped.")
                fh.write(chunk)
    return dst


def fetch(url: str, out_dir: str | Path, progress: Callable[[str], None] | None = None,
          max_minutes: float = 60.0, client=None) -> dict:
    """Fetch one Instagram post.

    Returns {"meta": source-metadata, "video": Path | None, "images": [Path, ...]}. The video (the first one in a
    carousel) keeps its audio, so the caller can run the normal audio pipeline on it and grab frames from it.
    """
    import httpx

    info_in = parse_instagram_url(url)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    say = progress or (lambda m: None)
    base = {"quiet": True, "no_warnings": True, "noprogress": True, "noplaylist": False,
            "socket_timeout": 30, "retries": 3, "restrictfilenames": True, "ignore_no_formats_error": True,
            **_cookie_opts()}
    import shutil

    ff = shutil.which("ffmpeg")
    if ff:
        base["ffmpeg_location"] = str(Path(ff).parent)
    YDL = _ydl_class()
    try:
        with YDL(base) as ydl:
            say("Fetching Instagram post info…")
            info = ydl.extract_info(info_in["url"], download=False)
    except Exception as e:
        raise InstagramError("Instagram lookup failed: " + _clean_error(e)) from e
    if not info:
        raise InstagramError("Instagram returned nothing for that link. " + LOGIN_HINT)
    entries = [x for x in (info.get("entries") or [info]) if isinstance(x, dict)]
    videos = [i for i, x in enumerate(entries) if x.get("formats")]
    stills = [x for x in entries if not x.get("formats")]

    video_path = None
    if videos:
        first = entries[videos[0]]
        dur = first.get("duration")
        if dur and dur > max_minutes * 60:
            raise InstagramError(f"That video is {dur / 60:.0f} min long; download it yourself and upload a slice.")
        opts = {**base, "format": "b[height<=1080]/bv*[height<=1080]+ba/b",
                "outtmpl": str(out_dir / "source_video.%(ext)s"), "max_filesize": 2 * 1024 ** 3,
                "merge_output_format": "mp4"}
        if info.get("_type") == "playlist":
            opts["playlist_items"] = str(videos[0] + 1)
        try:
            with YDL(opts) as ydl:
                say(f"Downloading Instagram video ({len(videos)} in post)" if len(videos) > 1 else "Downloading Instagram video…")
                ydl.extract_info(info_in["url"], download=True)
        except Exception as e:
            raise InstagramError("Instagram video download failed: " + _clean_error(e)) from e
        got = sorted(out_dir.glob("source_video.*"))
        if not got:
            raise InstagramError("yt-dlp finished but produced no video file.")
        video_path = got[0]

    images: list[Path] = []
    if stills:
        own = client is None
        client = client or httpx.Client(timeout=30, follow_redirects=True)
        try:
            idir = out_dir / "_ig_images"
            idir.mkdir(exist_ok=True)
            for n, x in enumerate(stills[:MAX_IMAGES], 1):
                u = _best_image(x)
                if not u:
                    continue
                say(f"Downloading Instagram image {n}/{min(len(stills), MAX_IMAGES)}…")
                try:
                    images.append(_download_image(u, idir / f"ig_{n:02d}.jpg", client))
                except InstagramError:
                    raise
                except Exception as e:
                    say(f"Image {n} skipped: {type(e).__name__}")
        finally:
            if own:
                client.close()
    if video_path is None and not images:
        raise InstagramError("No video or images could be fetched from that post. " + LOGIN_HINT)

    first = entries[videos[0]] if videos else (stills[0] if stills else info)
    caption = info.get("description") or first.get("description")
    meta = {
        "type": "instagram",
        "shortcode": info_in["shortcode"],
        "kind": info_in["kind"],
        "title": (caption or "").strip().splitlines()[0][:120] if caption else (info.get("title") or f"Instagram {info_in['shortcode']}"),
        "caption": caption,
        "uploader": info.get("channel") or first.get("channel") or info.get("uploader"),
        "uploader_name": info.get("uploader") or first.get("uploader"),
        "upload_date": _iso_date(info.get("upload_date") or first.get("upload_date")),
        "timestamp": info.get("timestamp") or first.get("timestamp"),
        "duration": first.get("duration") if videos else None,
        "webpage_url": info_in["url"],
        "media": {"videos": len(videos), "images": len(stills)},
        "signed_in": cookies_mode() is not None,
        "note": "Metadata and caption are supplied by the Instagram poster. They are NOT derived from the analysis.",
    }
    return {"meta": meta, "video": video_path, "images": images}
