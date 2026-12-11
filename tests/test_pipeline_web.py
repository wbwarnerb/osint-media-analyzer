import json
import shutil
import subprocess
import sys
import time

import pytest
from fastapi.testclient import TestClient

from osint_analyzier import synthesis
from osint_analyzier.pipeline import Options, analyze
from osint_analyzier.report import render_html

FAST = ("enf", "aircraft", "bioacoustics")


def test_full_pipeline(synth_60, tmp_path):
    rep = analyze(synth_60, tmp_path / "run", Options(detectors=FAST + ("speech",), gbif=False, use_birdnet=False,
                                                      allow_model_download=False))
    d = rep["detectors"]
    assert d["enf"]["nominal_frequency"] == 60
    assert d["aircraft"]["events"]
    assert d["bioacoustics"]["status"] == "ok"
    assert d["speech"]["status"] in ("ok", "not_installed", "error")
    for k in ("full", "enf", "aircraft", "enf_track"):
        f = tmp_path / "run" / rep["spectrograms"][k]["file"]
        assert f.exists() and f.stat().st_size > 10_000
        assert f.read_bytes()[:4] == b"\x89PNG"
    assert (tmp_path / "run" / "report.json").exists()
    assert "60 Hz" in rep["summary"]["headline"]
    html = render_html(rep, tmp_path / "run", tmp_path / "r.html")
    assert "data:image/png;base64" in html.read_text()


def test_claude_skipped_without_key(synth_60, tmp_path):
    assert synthesis.claude_backend() is None
    rep = analyze(synth_60, tmp_path / "run", Options(detectors=("enf",), claude=True, spectrograms=False))
    assert rep["claude"]["status"] == "skipped"


def test_claude_api_payload(monkeypatch):
    import httpx

    captured = {}

    def fake_post(url, **kw):
        captured.update(kw["json"])
        return httpx.Response(200, request=httpx.Request("POST", url), json={"content": [{"type": "text", "text":
            '{"hypotheses":[{"rank":1,"location":"USA","confidence":0.7,"reasoning":"60 Hz"}]}'}]})

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(synthesis.httpx, "post", fake_post)
    rep = {"detectors": {"enf": {"nominal_frequency": 60, "track": {"times": [1] * 1000, "freqs": [60] * 1000}}},
           "spectrograms": {"x": 1}}
    out = synthesis.claude_synthesis(rep)
    assert out["hypotheses"][0]["location"] == "USA"
    sent = captured["messages"][0]["content"]
    assert '"freqs"' not in sent and "spectrograms" not in sent  # bulky/raw data stripped


def test_cli_analyze(synth_60, tmp_path):
    out = tmp_path / "r.json"
    html = tmp_path / "r.html"
    proc = subprocess.run([sys.executable, "-m", "osint_analyzier", "analyze", str(synth_60), "--out", str(out),
                           "--html", str(html), "--work-dir", str(tmp_path / "w"), "--detectors", ",".join(FAST),
                           "--no-gbif", "--no-birdnet"], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert "60 Hz" in proc.stdout
    rep = json.loads(out.read_text())
    assert rep["detectors"]["aircraft"]["events"]
    assert html.exists()


def test_cli_doctor():
    proc = subprocess.run([sys.executable, "-m", "osint_analyzier", "doctor"], capture_output=True, text=True)
    assert proc.returncode == 0 and "ENF" in proc.stdout


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("OSINT_ANALYZIER_RUNS", str(tmp_path / "runs"))
    import importlib

    import osint_analyzier.web.app as webapp

    importlib.reload(webapp)
    return TestClient(webapp.app)


def test_web_endpoints(client, synth_60):
    assert client.get("/").status_code == 200
    assert "osint-analyzier" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/api/health").json()["ok"]
    assert client.get("/api/capabilities").status_code == 200
    with open(synth_60, "rb") as fh:
        r = client.post("/api/analyze", files={"file": ("synthetic.wav", fh, "audio/wav")},
                        data={"detectors": ",".join(FAST), "gbif": "false", "use_birdnet": "false"})
    assert r.status_code == 200
    jid = r.json()["job_id"]
    for _ in range(300):
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] != "running":
            break
        time.sleep(0.2)
    assert j["status"] == "done", j.get("error")
    rep = j["report"]
    assert rep["detectors"]["enf"]["nominal_frequency"] == 60
    for k in ("full", "enf", "aircraft"):
        img = client.get(f"/api/jobs/{jid}/files/{rep['spectrograms'][k]['file']}")
        assert img.status_code == 200 and img.headers["content-type"] == "image/png"
    assert client.get(f"/api/jobs/{jid}/report.html").status_code == 200
    assert client.get(f"/api/jobs/{jid}/files/..%2Fsecret.png").status_code in (400, 404)
    assert client.get("/api/jobs").status_code == 200
    assert client.post(f"/api/jobs/{jid}/claude").json()["status"] == "skipped"
