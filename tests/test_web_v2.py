"""Web UI backend v2: wav/mp3 upload, YouTube ingestion (mocked), audio playback, runs list, Claude CLI."""
import importlib
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from osint_analyzier import synthesis, youtube
from osint_analyzier.audio import write_wav
from osint_analyzier.synthetic import make_test_signal

FAST = "enf,aircraft,bioacoustics"
FORM = {"detectors": FAST, "gbif": "false", "use_birdnet": "false"}
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("OSINT_ANALYZIER_RUNS", str(tmp_path / "runs"))
    import osint_analyzier.web.app as webapp

    importlib.reload(webapp)
    return TestClient(webapp.app)


@pytest.fixture(scope="module")
def short_wav(tmp_path_factory):
    y, sr = make_test_signal(duration=20, grid=60)
    p = tmp_path_factory.mktemp("short") / "short60.wav"
    write_wav(p, y, sr)
    return p


@pytest.fixture(scope="module")
def short_mp3(short_wav):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg required")
    mp3 = short_wav.with_suffix(".mp3")
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(short_wav), "-ac", "1", "-b:a", "64k", str(mp3)],
                   check=True)
    assert 0 < mp3.stat().st_size < 400_000
    return mp3


def wait_done(client, rid, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = client.get(f"/api/runs/{rid}/status").json()
        if s["status"] in ("done", "error"):
            return s
        time.sleep(0.2)
    raise AssertionError("job timed out")


def test_index_and_static_are_offline(client):
    html = client.get("/").text
    assert "Video link" in html and "Instagram" in html and "Audio or video file" in html and "Screengrabs only" in html
    import re

    # no external CDN references at all in the shipped UI
    for name in ("index.html", "app.js", "style.css"):
        body = (Path(__file__).parents[1] / "src/osint_analyzier/web/static" / name).read_text()
        for m in re.finditer(r"""(?:src|href)=["'](https?://[^"']+)""", body):
            pytest.fail(f"external resource in {name}: {m.group(1)}")
        assert "cdn." not in body and "googleapis" not in body
    for p in ("/static/app.js", "/static/style.css"):
        assert client.get(p).status_code == 200


def test_wav_upload_audio_and_runs(client, short_wav):
    with open(short_wav, "rb") as fh:
        r = client.post("/api/analyze", files={"file": ("clip.wav", fh, "audio/wav")}, data=FORM)
    assert r.status_code == 200, r.text
    rid = r.json()["run_id"]
    assert wait_done(client, rid)["status"] == "done"
    rep = client.get(f"/api/runs/{rid}").json()["report"]
    assert rep["detectors"]["enf"]["nominal_frequency"] == 60
    assert rep["source"] == {"type": "file", "filename": "clip.wav"}
    for k in ("full", "enf", "aircraft"):
        img = client.get(f"/api/runs/{rid}/files/{rep['spectrograms'][k]['file']}")
        assert img.status_code == 200 and img.headers["content-type"] == "image/png"
    # audio playback endpoint (+ HTTP range so the player can seek)
    a = client.get(f"/api/runs/{rid}/audio")
    assert a.status_code == 200 and a.headers["content-type"].startswith("audio/") and len(a.content) > 1000
    part = client.get(f"/api/runs/{rid}/audio", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100
    # recent runs
    runs = client.get("/api/runs").json()
    assert [x["id"] for x in runs] == [rid]
    assert runs[0]["source_type"] == "file" and runs[0]["grid"] == 60
    assert client.get(f"/api/runs/{rid}/report.html").status_code == 200
    assert client.get(f"/api/runs/{rid}/files/..%2Fsecret.png").status_code in (400, 404)
    assert client.get("/api/runs/nope/audio").status_code == 404
    assert client.get("/api/runs/..%2F..%2Fetc/audio").status_code in (400, 404)


@needs_ffmpeg
def test_mp3_upload(client, short_mp3):
    with open(short_mp3, "rb") as fh:
        r = client.post("/api/analyze", files={"file": ("clip.mp3", fh, "audio/mpeg")}, data=FORM)
    assert r.status_code == 200, r.text
    rid = r.json()["run_id"]
    s = wait_done(client, rid)
    assert s["status"] == "done", s
    rep = client.get(f"/api/runs/{rid}").json()["report"]
    assert rep["input"]["duration_s"] == pytest.approx(20, abs=1.0)
    assert rep["detectors"]["enf"]["status"] == "ok"
    assert client.get(f"/api/runs/{rid}/audio").headers["content-type"] == "audio/mpeg"


def test_rejects_bad_uploads(client, tmp_path):
    bad = client.post("/api/analyze", files={"file": ("evil.exe", b"MZ", "application/octet-stream")}, data=FORM)
    assert bad.status_code == 415
    empty = client.post("/api/analyze", files={"file": ("empty.wav", b"", "audio/wav")}, data=FORM)
    assert empty.status_code == 400


@pytest.mark.parametrize("url,vid", [
    ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ("https://youtube.com/watch?v=dQw4w9WgXcQ&list=PL123&t=42", "dQw4w9WgXcQ"),
    ("https://youtu.be/dQw4w9WgXcQ?si=abc", "dQw4w9WgXcQ"),
    ("https://www.youtube.com/shorts/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ("https://m.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ("https://www.youtube.com/live/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
])
def test_youtube_url_ok(url, vid):
    p = youtube.parse_youtube_url(url)
    assert p["video_id"] == vid and p["url"] == f"https://www.youtube.com/watch?v={vid}"


@pytest.mark.parametrize("url", [
    "", "   ", "not a url", "ftp://youtube.com/watch?v=dQw4w9WgXcQ",
    "https://evil.com/watch?v=dQw4w9WgXcQ", "https://youtube.com.evil.com/watch?v=dQw4w9WgXcQ",
    "https://www.youtube.com/watch?v=short", "https://www.youtube.com/playlist?list=PL1234567890A",
    "https://user:pw@www.youtube.com/watch?v=dQw4w9WgXcQ", "https://www.youtube.com/watch?v=dQw4w9WgXcQ; rm -rf /",
    "file:///etc/passwd", "https://www.youtube.com:8443/watch?v=dQw4w9WgXcQ",
])
def test_youtube_url_rejected(url):
    with pytest.raises(youtube.YouTubeError):
        youtube.parse_youtube_url(url)


def test_youtube_endpoint_validation(client):
    r = client.post("/api/analyze-url", data={"url": "https://evil.example/watch?v=dQw4w9WgXcQ"})
    assert r.status_code == 400 and "YouTube" in r.json()["detail"]
    assert client.post("/api/analyze-url", data={"url": ""}).status_code in (400, 422)


def test_youtube_ingestion_mocked(client, short_wav, monkeypatch):
    calls = {}

    def fake_download(url, out_dir, progress=None, max_minutes=180.0):
        calls["url"] = url
        out_dir = Path(out_dir)
        dst = out_dir / "source_audio.wav"
        shutil.copy(short_wav, dst)
        if progress:
            progress("Downloading YouTube audio… 100%")
        return dst, {"type": "youtube", "video_id": "dQw4w9WgXcQ", "title": "Test clip", "uploader": "Tester",
                     "upload_date": "2020-01-02", "duration": 20, "webpage_url": url}

    monkeypatch.setattr(youtube, "download_audio", fake_download)
    r = client.post("/api/analyze-url", data={"url": "https://youtu.be/dQw4w9WgXcQ?si=zzz", "start_s": "2",
                                              "duration_s": "10", **FORM})
    assert r.status_code == 200, r.text
    rid = r.json()["run_id"]
    s = wait_done(client, rid)
    assert s["status"] == "done", s
    assert calls["url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"  # rebuilt from the id, query stripped
    rep = client.get(f"/api/runs/{rid}").json()["report"]
    assert rep["source"]["type"] == "youtube" and rep["source"]["title"] == "Test clip"
    assert "NOT derived from the audio" in rep["source"]["note"]
    assert rep["source"]["clip"] == {"start_s": 2.0, "duration_s": 10.0}
    assert rep["input"]["duration_s"] == pytest.approx(10, abs=0.6)
    assert rep["detectors"]["enf"]["nominal_frequency"] == 60
    assert client.get(f"/api/runs/{rid}/audio").status_code == 200
    item = client.get("/api/runs").json()[0]
    assert item["source_type"] == "youtube" and item["title"] == "Test clip"


def test_youtube_failure_reported(client, monkeypatch):
    def boom(*a, **k):
        raise youtube.YouTubeError("YouTube download failed: Video unavailable")

    monkeypatch.setattr(youtube, "download_audio", boom)
    rid = client.post("/api/analyze-url", data={"url": "https://youtu.be/dQw4w9WgXcQ", **FORM}).json()["run_id"]
    s = wait_done(client, rid)
    assert s["status"] == "error" and "Video unavailable" in s["error"]
    assert any(x["id"] == rid and x.get("status") == "error" for x in client.get("/api/runs").json())


# ---------------------------------------------------------------- Claude CLI
def test_claude_cli_enabled_by_default_and_stdin_closed(fake_claude, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert synthesis.claude_backend() == "cli"          # no opt-in env var needed
    seen = {}
    real = subprocess.run

    def spy(cmd, **kw):
        seen.update(kw)
        seen["cmd"] = cmd
        return real(cmd, **kw)

    monkeypatch.setattr(synthesis.subprocess, "run", spy)
    rep = {"detectors": {"enf": {"nominal_frequency": 60}}}
    out = synthesis.claude_synthesis(rep)
    assert seen["stdin"] == subprocess.DEVNULL
    assert seen["cmd"][1] == "-p" and "OSINT geolocation analyst" in seen["cmd"][2]
    assert out["status"] == "ok" and out["backend"] == "claude-cli"
    assert out["hypotheses"][0]["location"].startswith("Pacific Northwest")
    assert "-p" in fake_claude.read_text()


def test_claude_cli_timeout_and_errors(tmp_path, monkeypatch):
    import os
    import stat

    bindir = tmp_path / "b"
    bindir.mkdir()
    exe = bindir / "claude"
    exe.write_text("#!/bin/sh\nsleep 5\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}:" + os.environ["PATH"])
    monkeypatch.setenv("OSINT_DISABLE_CLAUDE_CLI", "0")
    with pytest.raises(RuntimeError, match="did not answer within"):
        synthesis.run_claude_cli("hi", timeout=0.5)
    exe.write_text("#!/bin/sh\necho boom >&2\nexit 3\n")
    with pytest.raises(RuntimeError, match="exit 3"):
        synthesis.run_claude_cli("hi")


def test_claude_api_key_wins_over_cli(fake_claude, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    assert synthesis.claude_backend() == "api"
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv("OSINT_DISABLE_CLAUDE_CLI", "1")
    assert synthesis.claude_backend() is None
    assert synthesis.claude_synthesis({"detectors": {}})["status"] == "skipped"


def test_claude_endpoint_and_capabilities(client, short_wav, fake_claude):
    caps = client.get("/api/capabilities").json()
    assert caps["claude_backend"] == "cli" and caps["claude"]["ready"] and caps["yt_dlp"]["installed"]
    with open(short_wav, "rb") as fh:
        rid = client.post("/api/analyze", files={"file": ("c.wav", fh, "audio/wav")},
                          data={"detectors": "enf", "claude": "true"}).json()["run_id"]
    assert wait_done(client, rid)["status"] == "done"
    rep = client.get(f"/api/runs/{rid}").json()["report"]
    assert rep["claude"]["status"] == "ok" and rep["claude"]["backend"] == "claude-cli"
    again = client.post(f"/api/runs/{rid}/claude")
    assert again.json()["status"] == "ok"
    import json
    import osint_analyzier.web.app as webapp

    on_disk = json.loads((webapp.RUNS / rid / "report.json").read_text())
    assert on_disk["claude"]["hypotheses"][0]["rank"] == 1


def test_claude_endpoint_skipped_without_backend(client, short_wav):
    with open(short_wav, "rb") as fh:
        rid = client.post("/api/analyze", files={"file": ("c.wav", fh, "audio/wav")}, data={"detectors": "enf"}).json()["run_id"]
    assert wait_done(client, rid)["status"] == "done"
    assert client.post(f"/api/runs/{rid}/claude").json()["status"] == "skipped"


def test_offline_world_map_ships_with_the_app():
    import json
    from pathlib import Path
    static = Path(__file__).resolve().parents[1] / "src" / "osint_analyzier" / "web" / "static"
    w = json.loads((static / "world.json").read_text())
    by = {c["iso"]: c for c in w["countries"] if c["iso"]}
    for iso in ("JP", "US", "NO", "FR", "GB", "AU"):  # NO and FR lack ISO_A2 in Natural Earth: the fallback must fill it
        assert by[iso]["d"].startswith("M") and len(by[iso]["c"]) == 2
    assert "Natural Earth" in w["meta"]["source"]
    html = (static / "index.html").read_text()
    assert 'id="mappanel"' in html and 'id="lockpanel"' in html
