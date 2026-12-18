import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
from fastapi.testclient import TestClient

from osint_analyzier import synthesis, visuals, providers
from osint_analyzier.audio import write_wav
from osint_analyzier.detectors import speech, places, soundscape, adsb
from osint_analyzier.pipeline import Options, analyze
from osint_analyzier.web import app as web


def test_provider_routes(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    monkeypatch.setattr(web, "RUNS", tmp_path)
    run = tmp_path / "sample"
    (run / "visuals").mkdir(parents=True)
    (run / "visuals/img_001.jpg").write_bytes(b"synthetic")
    (run / "report.json").write_text(json.dumps({"detectors": {}, "visuals": {"images": [
        {"id": "img_001", "source": "upload", "file": "img_001.jpg", "ocr": ["Paris"]}]}}))
    calls = []

    def post(url, **kwargs):
        assert url == "https://api.openai.com/v1/responses"
        body = kwargs["json"]
        assert body["store"] is False
        parts = body["input"][0]["content"]
        calls.append(parts)
        return httpx.Response(200, request=httpx.Request("POST", url), json={"output": [
            {"content": [{"type": "output_text", "text": '{"country":[],"hypotheses":[]}'}]}]})

    monkeypatch.setattr(httpx, "post", post)
    client = TestClient(web.app)
    url = "/api/runs/sample"
    vis = client.post(url + "/visuals/analyze?provider=openai", json={"ids": ["img_001"]}).json()
    assert vis["result"].get("backend") == "openai-api", vis["result"]
    assert calls[0][1]["image_url"].startswith("data:image/jpeg;base64,")
    assert client.post(url + "/claude?provider=openai").json()["backend"] == "openai-api"
    assert len(calls[1]) == 1 and "synthetic" not in calls[1][0]["text"]
    assert client.post(url + "/claude?provider=nope").status_code == 422
    monkeypatch.delenv("OPENAI_API_KEY")
    assert client.post(url + "/claude?provider=openai").json()["status"] == "skipped"


def test_codex_image(monkeypatch, tmp_path):
    monkeypatch.setattr(providers.shutil, "which", lambda name: "codex")
    image = tmp_path / "sign.jpg"
    image.write_bytes(b"fake")
    def run(cmd, **kw):
        assert "read-only" in cmd and "--ephemeral" in cmd and str(image) in cmd
        assert "secret text" in kw["input"] and "secret text" not in cmd
        Path(cmd[cmd.index("-o")+1]).write_text('{"region":[]}')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(providers.subprocess, "run", run)
    assert synthesis._ask_claude("secret text", backend="codex", images=[image])["backend"] == "codex-cli"


def test_speech_regressions():
    assert speech.analyze(None, transcript_text="", language="en")["language"] is None
    r = speech.extract_clues("I won 10 games just now")
    assert not r["currencies"] and not r["regional_terms"]
    r = speech.extract_clues("We left Paris for london. Singapore. New York. 東京駅です")
    names = {p["name"]: p for p in r["places"]}
    assert names["New York"]["count"] == names["Singapore"]["count"] == 1
    assert "東京駅" in names and "London" in names and names["Paris"]["roles"] == ["origin"]


def test_ledger(monkeypatch, tmp_path):
    stops = tmp_path / "stops.txt"
    stops.write_text("stop_name,stop_lat,stop_lon\nFoo Station,1,2\nFoo Station,10,20\n")
    db = tmp_path / "index.sqlite"
    places.build(db, stops=stops)
    monkeypatch.setenv("OSINT_PLACES_DB", str(db))
    sp = speech.analyze(None, transcript_text="We're at Foo Station.")
    assert len(sp["segments"][0]["place_matches"][0]["candidates"]) == 2
    report = {"detectors": {"speech": sp}, "visuals": {"images": [{"file": "x", "ocr": ["Foo Station"]}]}}
    index = synthesis.heuristic_summary(report)
    assert index["cross_checks"] and index["timeline"][0]["id"] == "E0001"
    sp["segments"][0]["text"] = "abc " * 2000 + "last word"
    assert synthesis._slim(report)["detectors"]["speech"]["timeline"][0]["text"].endswith("last word")


def test_bird_filter(monkeypatch, tmp_path):
    src = write_wav(tmp_path / "test.wav", np.zeros(16000), 16000)
    def fake(*args, **kwargs):
        return {"location_filtered": kwargs["lat"] is not None,
                "gbif": {"combined_countries": [{"country": "US", "coverage": 1, "score": .4}]}}
    monkeypatch.setattr("osint_analyzier.pipeline.bioacoustics.analyze", fake)
    for verify in (True, False):
        opts = Options(detectors=("bioacoustics",), lat=40, lon=-109, verify_birds=verify, spectrograms=False)
        rep = analyze(src, tmp_path / str(verify), opts)
        assert bool(rep["summary"]["hypotheses"]) != verify


def test_historical_only(monkeypatch):
    seen = []
    def fetch(lat, lon, radius, when):
        seen.append(when)
        return {"aircraft": [{"icao24": "test", "alt_ft": 100, "distance_km": 1,
                              "time_position": when}], "errors": {}}
    monkeypatch.setattr(adsb, "fetch_aircraft", fetch)
    start = datetime.fromtimestamp(10000, timezone.utc)
    r = adsb.analyze([{"center": 40}], 1, 2, recording_start=start)
    assert seen == [10040, 10025, 10010]
    assert r["correlations"][0]["candidates"][0]["residual_s"] < 4
    assert not adsb.analyze([{"center": 40}], 1, 2)["correlations"]


def test_reference_and_continuity(tmp_path):
    y = np.random.default_rng(12).uniform(-.5, .5, 8000).astype(np.float32)
    write_wav(tmp_path / "bell.wav", y, 8000)
    sample = np.tile(y, 3)
    assert soundscape.references(sample, 8000, tmp_path)["events"][0]["label"] == "bell"
    assert soundscape.continuity(sample, 8000, {})["events"][0]["start"] == 1


def test_unicode_ocr(monkeypatch):
    monkeypatch.setattr(visuals.shutil, "which", lambda name: "tesseract")
    monkeypatch.setattr(visuals.subprocess, "run", lambda *a, **kw: SimpleNamespace(
        stdout="block_num\tpar_num\tline_num\tleft\ttop\twidth\theight\tconf\ttext\n1\t1\t1\t1\t2\t3\t4\t90\t東京駅\n"))
    assert visuals.ocr("image") == ["東京駅"]


def test_local_solar_and_weather(tmp_path, monkeypatch):
    from osint_analyzier.detectors import context
    archive = tmp_path / "weather.csv"
    archive.write_text("utc,lat,lon,description\n2026-03-20T12:00:00Z,0,0,Rain\n")
    monkeypatch.setenv("OSINT_WEATHER_CSV", str(archive))
    result = context.verify(0, 0, datetime(2026, 3, 20, 12, tzinfo=timezone.utc), [{"label": "Rain"}])
    assert result["solar"]["elevation_deg"] > 85
    assert result["weather"]["rain_label_detected"]


def test_visual_batches(tmp_path, monkeypatch):
    calls = []
    def ask(prompt, **args):
        calls.append((args.get("backend"), len(args.get("images", []))))
        return {"status": "ok", "backend": "codex-cli", "country": []}
    monkeypatch.setattr(synthesis, "_ask_claude", ask)
    imgs = [{"id": str(i), "file": f"{i}.jpg", "ocr": [], "source": "frame"} for i in range(8)]
    report = {"visuals": {"images": imgs}}
    res = visuals.vision_analysis(tmp_path, report, ids=[x["id"] for x in imgs], backend="codex")
    assert len(res["images"]) == 8
    assert calls == [("codex", 6), ("codex", 2), ("codex", 0)]


def test_yamnet_merge(monkeypatch):
    scores = np.array([[.8, .1], [.9, .2], [.1, .75]])
    monkeypatch.setattr(soundscape, "model_dir", lambda: Path("."))
    monkeypatch.setattr(Path, "exists", lambda self: True)
    monkeypatch.setattr(soundscape, "_load", lambda path: (lambda x: [SimpleNamespace(numpy=lambda: scores)], ["Rain", "Train"]))
    result = soundscape.classify(np.zeros(32000), 16000)
    assert [e["label"] for e in result["events"]] == ["Rain", "Train"]
    assert result["events"][0]["end"] == 1.44


def test_no_speech_not_evidence():
    report = {"detectors": {"speech": {"language": "en", "segments": [], "transcript": ""}}}
    assert not synthesis.heuristic_summary(report)["evidence"]
    assert "language" not in synthesis._slim(report)["detectors"]["speech"]


def test_local_phone_and_transit():
    result = speech.analyze(None, transcript_text="Platform 4. Call +44 20 7946 0958 from Platform 3.")
    assert not result["clues"]["places"]
    assert result["segments"][0]["events"]
    if "dialing_regions" in result["segments"][0]:
        assert result["segments"][0]["dialing_regions"] == ["GB"]


def test_reference_drift_trials(tmp_path):
    from osint_analyzier.detectors import enf
    data = 50 + np.random.default_rng(12).normal(0, .015, 800)
    enf.write_reference_csv(tmp_path / "test.csv", datetime(2026,1,1,tzinfo=timezone.utc), data)
    result = enf.compare_library({"nominal": 50, "times": list(range(610)), "freqs": data[50:660]}, tmp_path)[0]
    assert result["best"]["lag_index"] == 50
    assert len(result["clock_trials"]) == 4


def test_ranked_images_include_event(tmp_path, monkeypatch):
    from PIL import Image
    report = {"summary": {"timeline": [{"start": 60, "events": ["possible transit reference"]}]}}
    path = tmp_path / "frame.jpg"
    Image.new("RGB", (80, 80), "white").save(path)
    monkeypatch.setattr(visuals, "read_text", lambda path: [])
    for i in range(7):
        visuals.add_image(tmp_path, report, path, "frame.jpg", t=i*10)
    selected = visuals.rank_images(tmp_path, report)
    assert len(selected) == 6 and selected[0] == "img_007"
