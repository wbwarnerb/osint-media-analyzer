import importlib
import io
import json
import shutil
import subprocess

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from osint_analyzier import instagram
from osint_analyzier.instagram import InstagramError, parse_instagram_url
from osint_analyzier.pipeline import Options, analyze_instagram

FAST = Options(detectors=("enf",), spectrograms=False, gbif=False, use_birdnet=False)


@pytest.mark.parametrize("url,code,kind", [
    ("https://www.instagram.com/reel/Cop84x6u7CP/", "Cop84x6u7CP", "reel"),
    ("https://instagram.com/reels/Cop84x6u7CP", "Cop84x6u7CP", "reel"),
    ("https://www.instagram.com/p/aye83DjauH/?igsh=abc&utm_source=x", "aye83DjauH", "p"),
    ("https://www.instagram.com/someone/reel/CWqAgUZgCku/", "CWqAgUZgCku", "reel"),
    ("http://m.instagram.com/tv/BkfuX9UB-eK/", "BkfuX9UB-eK", "tv"),
])
def test_parse_instagram_url(url, code, kind):
    r = parse_instagram_url(url)
    assert r["shortcode"] == code and r["kind"] == kind
    assert r["url"] == f"https://www.instagram.com/{kind}/{code}/"   # rebuilt: no query string reaches yt-dlp


@pytest.mark.parametrize("url", [
    "https://www.instagram.com/someone/", "https://www.instagram.com/stories/someone/123/",
    "https://evil.example/instagram.com/p/aye83DjauH/", "ftp://www.instagram.com/p/aye83DjauH/",
    "https://user:pw@www.instagram.com/p/aye83DjauH/", "https://www.instagram.com:8443/p/aye83DjauH/",
    "https://www.instagram.com/p/aye83DjauH/ ; rm -rf /", "https://www.instagram.com/p/a$b/", "",
])
def test_parse_instagram_url_rejects(url):
    with pytest.raises(InstagramError):
        parse_instagram_url(url)


def test_cdn_allow_list():
    assert instagram._cdn_ok("https://scontent-lhr8-1.cdninstagram.com/v/x.jpg")
    assert instagram._cdn_ok("https://scontent.xx.fbcdn.net/v/x.jpg")
    assert not instagram._cdn_ok("http://scontent.cdninstagram.com/x.jpg")
    assert not instagram._cdn_ok("https://evil.com/cdninstagram.com.jpg")
    assert not instagram._cdn_ok("https://cdninstagram.com.evil.com/x.jpg")


def test_cookies_are_opt_in(monkeypatch, tmp_path):
    monkeypatch.delenv("OSINT_INSTAGRAM_COOKIES_FROM_BROWSER", raising=False)
    monkeypatch.delenv("OSINT_INSTAGRAM_COOKIES", raising=False)
    assert instagram._cookie_opts() == {} and instagram.cookies_mode() is None
    monkeypatch.setenv("OSINT_INSTAGRAM_COOKIES_FROM_BROWSER", "chrome")
    assert instagram._cookie_opts() == {"cookiesfrombrowser": ("chrome",)}
    monkeypatch.delenv("OSINT_INSTAGRAM_COOKIES_FROM_BROWSER")
    f = tmp_path / "c.txt"
    f.write_text("# Netscape HTTP Cookie File\n")
    monkeypatch.setenv("OSINT_INSTAGRAM_COOKIES", str(f))
    assert instagram._cookie_opts() == {"cookiefile": str(f)}


# ------------------------------------------------------------------ fake yt-dlp + CDN

def _jpeg_bytes(color=(90, 140, 200)):
    buf = io.BytesIO()
    Image.new("RGB", (400, 300), color).save(buf, "JPEG")
    return buf.getvalue()


def _cdn_client():
    def handler(req):
        assert req.url.host.endswith("cdninstagram.com")
        return httpx.Response(200, content=_jpeg_bytes(), headers={"content-type": "image/jpeg"})

    return httpx.Client(transport=httpx.MockTransport(handler))


def _fake_ydl(info, video_src=None, calls=None):
    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts
            if calls is not None:
                calls.append(opts)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=False):
            assert url.startswith("https://www.instagram.com/")
            if download:
                tmpl = self.opts["outtmpl"]
                shutil.copy(video_src, tmpl.replace("%(ext)s", "mp4"))
            return info

    return lambda: FakeYDL


def _thumbs(n):
    return [{"url": f"https://scontent.cdninstagram.com/v/img{n}_s.jpg", "width": 150, "height": 150},
            {"url": f"https://scontent.cdninstagram.com/v/img{n}_l.jpg", "width": 1080, "height": 1350}]


@pytest.fixture
def av_clip(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    p = tmp_path / "src.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=duration=6:size=320x240:rate=10",
                    "-f", "lavfi", "-i", "sine=frequency=60:duration=6", "-shortest", str(p)], check=True)
    return p


def test_photo_post_becomes_images_run(monkeypatch, tmp_path):
    info = {"_type": "playlist", "channel": "nycstreets", "uploader": "NYC Streets", "description": "Fordham Rd vibes\n#bronx",
            "upload_date": "20250614", "entries": [{"thumbnails": _thumbs(1), "formats": []},
                                                   {"thumbnails": _thumbs(2), "formats": []}]}
    monkeypatch.setattr(instagram, "_ydl_class", _fake_ydl(info))
    client = _cdn_client()
    monkeypatch.setattr(instagram, "fetch", lambda url, out, progress=None, _f=instagram.fetch: _f(url, out, progress, client=client))
    rep = analyze_instagram("https://www.instagram.com/p/aye83DjauH/", tmp_path / "run", FAST)
    assert rep["source"]["type"] == "instagram" and rep["source"]["uploader"] == "nycstreets"
    assert rep["source"]["title"] == "Fordham Rd vibes" and rep["source"]["upload_date"] == "2025-06-14"
    assert rep["source"]["media"] == {"videos": 0, "images": 2}
    assert [x["source"] for x in rep["visuals"]["images"]] == ["instagram", "instagram"]
    assert rep["input"]["playback"] is None and rep["detectors"] == {}
    assert (tmp_path / "run" / "visuals" / "img_002.jpg").exists()
    assert not (tmp_path / "run" / "_ig_images").exists()
    assert json.loads((tmp_path / "run" / "report.json").read_text())["source"]["shortcode"] == "aye83DjauH"


def test_reel_runs_audio_pipeline_and_keeps_video(monkeypatch, tmp_path, av_clip):
    calls = []
    info = {"channel": "hiker", "description": "Ribbon Falls", "duration": 6.0, "formats": [{"url": "x"}],
            "thumbnails": _thumbs(9)}
    monkeypatch.setattr(instagram, "_ydl_class", _fake_ydl(info, av_clip, calls))
    rep = analyze_instagram("https://www.instagram.com/reel/Cop84x6u7CP/", tmp_path / "run", FAST)
    assert rep["source"]["type"] == "instagram" and rep["input"]["playback"]
    assert rep["detectors"]["enf"]["status"] == "ok"
    from osint_analyzier import visuals

    assert visuals.find_video(tmp_path / "run").name == "source_video.mp4"   # frames can be grabbed later
    assert not (rep.get("visuals") or {}).get("images")                       # a reel's cover isn't added as a still
    assert calls[-1]["format"].startswith("b[") and "cookiesfrombrowser" not in calls[-1]


def test_login_error_explains_opt_in(monkeypatch, tmp_path):
    class Boom:
        def __init__(self, opts): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def extract_info(self, url, download=False):
            raise Exception("ERROR: [Instagram] X: This content is only available for registered users who follow this account")

    monkeypatch.setattr(instagram, "_ydl_class", lambda: Boom)
    with pytest.raises(InstagramError, match="OSINT_INSTAGRAM_COOKIES_FROM_BROWSER"):
        instagram.fetch("https://www.instagram.com/p/aye83DjauH/", tmp_path)


def test_refuses_non_cdn_image(monkeypatch, tmp_path):
    info = {"thumbnails": [{"url": "https://evil.example/x.jpg", "width": 9, "height": 9}], "formats": []}
    monkeypatch.setattr(instagram, "_ydl_class", _fake_ydl(info))
    with pytest.raises(InstagramError, match="outside Instagram's CDN"):
        instagram.fetch("https://www.instagram.com/p/aye83DjauH/", tmp_path, client=_cdn_client())


def test_web_accepts_instagram_link(tmp_path, monkeypatch):
    monkeypatch.setenv("OSINT_ANALYZIER_RUNS", str(tmp_path / "runs"))
    import osint_analyzier.web.app as webapp

    importlib.reload(webapp)
    seen = {}
    monkeypatch.setattr(webapp, "analyze_instagram", lambda url, d, opts, progress=None: seen.setdefault("url", url) and {})
    c = TestClient(webapp.app)
    r = c.post("/api/analyze-url", data={"url": "https://www.instagram.com/reel/Cop84x6u7CP/?igsh=x"})
    assert r.status_code == 200 and r.json()["shortcode"] == "Cop84x6u7CP"
    assert c.post("/api/analyze-url", data={"url": "https://www.instagram.com/someone/"}).status_code == 400
    assert c.post("/api/analyze-url", data={"url": "https://vimeo.com/123"}).status_code == 400
    import time

    for _ in range(50):
        if seen:
            break
        time.sleep(0.05)
    assert seen["url"] == "https://www.instagram.com/reel/Cop84x6u7CP/"


def test_silent_video_falls_back_to_frames_only(monkeypatch, tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    silent = tmp_path / "silent.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=duration=3:size=160x120:rate=10",
                    str(silent)], check=True)
    info = {"channel": "x", "duration": 3.0, "formats": [{"url": "x"}]}
    monkeypatch.setattr(instagram, "_ydl_class", _fake_ydl(info, silent))
    rep = analyze_instagram("https://www.instagram.com/reel/Cop84x6u7CP/", tmp_path / "run", FAST)
    assert rep["input"]["playback"] is None and "no audio track" in rep["errors"]["audio"]
    assert rep["summary"]["headline"]
    from osint_analyzier import visuals

    assert visuals.find_video(tmp_path / "run") is not None
