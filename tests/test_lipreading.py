"""Offline coverage. Model weights and external downloads are unnecessary."""
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from osint_analyzier import pipeline, report, synthesis
from osint_analyzier.detectors import lip_worker as worker, lipreading as lips


def test_independent_ctc_and_audio_hints():
    tokens = ["<blank>", "▁HELLO", "▁THERE", "<eos>"]
    scores = np.log(np.array([[.01, .9, .08, .01], [.01, .9, .08, .01],
                              [.97, .01, .01, .01], [.01, .57, .41, .01]]))
    pieces = {t: i for i, t in enumerate(tokens)}
    words = [{"start": 4.12, "end": 4.16, "word": " there!"}]
    assert worker.assisted(scores, tokens, pieces, words, 100) == "HELLO THERE"
    assert worker.assisted(scores, tokens, pieces, words, 0) is None
    assert worker.decode(scores, tokens)[0] == "HELLO HELLO"
    assert worker.decode(scores[2:3], tokens) == ("", None)


def test_track_assignment_one_to_one():
    previous = {"a": (np.array([20, 20]), 50), "b": (np.array([90, 50]), 45)}
    faces = [(np.array(xy), 50) for xy in ((91, 50), (21, 22), (24, 20), (200, 200))]
    assert worker.associate(previous, faces) == {0: "b", 1: "a"}


def test_sync_requires_motion_and_energy():
    opening = np.random.default_rng(4).uniform(.05, .4, 140)
    audio = np.repeat(np.roll(opening, 3), 40)
    assert lips.sync_hint(opening, audio, 1000, 0)["audio_lag_ms"] == 120
    assert lips.sync_hint(opening, audio*0, 1000, 0) is None
    assert lips.sync_hint(opening*0, audio, 1000, 0) is None


def test_comparison_respects_window():
    row = {"start": 1, "end": 3, "text": "GOOD MORNING"}
    lips.compare(row, [{"start": 0, "end": 4, "words": [
        {"start": i, "end": i+1, "word": word}
        for i, word in enumerate(["Oh", "good", "morning!", "Jane"])]}])
    assert row["word_overlap"] == 1
    assert row["audio"] == "good morning!"
    assert row["shared_phrases"] == ["good morning"]


def test_missing_models_and_language(monkeypatch):
    opts = pipeline.Options(lipreading="auto")
    monkeypatch.setattr(lips, "available", lambda: False)
    assert lips.analyze(None, {}, opts, {})["status"] == "skipped"
    assert lips.analyze("clip.mp4", {}, opts, {})["status"] == "not_installed"
    monkeypatch.setattr(lips, "available", lambda: True)
    monkeypatch.setattr(lips, "valid", lambda *args: True)
    assert lips.analyze("clip.mp4", {}, opts, {"language": "de"})["status"] == "skipped"


@pytest.mark.parametrize("mode", ["visual", "compare", "assisted", "auto"])
def test_mode_isolation(monkeypatch, mode):
    monkeypatch.setattr(lips, "available", lambda: True)
    monkeypatch.setattr(lips, "valid", lambda *args: True)
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    word = {"start": 0., "end": 1., "word": "Hi", "probability": .9}
    sp = {"language": "en", "segments": [{"start": 0., "end": 2., "words": [word]}]}

    def run(cmd, **kw):
        cfg = json.loads(kw["input"])
        assert cfg.get("words") == ([word] if mode in ("auto", "assisted") else None)
        assert "OPENAI_API_KEY" not in kw["env"]
        return SimpleNamespace(returncode=0, stdout=json.dumps({"tracks": 1, "segments": [
            {"start": 0, "end": 1, "text": "HI", "_opening": []}]}))

    monkeypatch.setattr(lips.subprocess, "run", run)
    row = lips.analyze("x.mp4", {}, pipeline.Options(lipreading=mode), sp)["segments"][0]
    assert row["audio"] == ("" if mode == "visual" else "Hi")
    assert "_opening" not in row


def test_silent_clip_reporting_and_privacy(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline.audio, "ffprobe_metadata", lambda _: {
        "has_video": True, "audio_streams": 0, "duration": 12})
    monkeypatch.setattr(lips, "analyze", lambda *args: {
        "status": "ok", "model": lips.MODEL, "mode": "visual", "note": lips.NOTICE,
        "interpretation": "One window", "segments": [
            {"track": "Face 1", "start": 0, "end": 2, "path": [[0, .1, .2, .1]],
             "text": "LONDON <script>", "comparison": "Visual only", "possible_places": ["London"]}]})
    opts = pipeline.Options(start_s=8, duration_s=10, lipreading="visual")
    rep = pipeline.analyze("x.mp4", tmp_path, opts)
    assert rep["input"]["duration_s"] == 4 and rep["source"]["clip"]["start_s"] == 8
    assert not rep["summary"]["hypotheses"]
    assert rep["summary"]["timeline"][0]["source"] == "lipreading"
    assert "path" not in synthesis._slim(rep)["detectors"]["lipreading"]["segments"][0]
    assert rep["detectors"]["lipreading"]["segments"][0]["path"]
    html = report.render_html(rep, tmp_path, tmp_path/"out.html").read_text()
    assert "LONDON &lt;script&gt;" in html and "LONDON <script>" not in html


def test_web_upload_and_replay(tmp_path, monkeypatch):
    web = importlib.import_module("osint_analyzier.web.app")
    monkeypatch.setattr(web, "RUNS", tmp_path)
    monkeypatch.setattr(web, "JOBS", {})
    monkeypatch.setattr(web.visuals, "has_video_stream", lambda path: True)
    seen = []
    monkeypatch.setattr(web, "analyze", lambda src, out, opts, **kw: seen.append(opts.lipreading))
    monkeypatch.setattr(web, "_start_job", lambda name, path, fn: fn(None) or "test")
    client = TestClient(web.app)
    upload = {"file": ("x.mp4", b"video", "video/mp4")}
    for mode in ("compare", "off", "invalid"):
        response = client.post("/api/analyze", files=upload, data={} if mode == "off" else {"lipreading": mode})
        assert response.status_code == (422 if mode == "invalid" else 200)
    assert seen == ["compare", "off"]
    (tmp_path/"input_x.mp4").write_bytes(b"video")
    detectors = {}
    web.JOBS["test"] = {"dir": str(tmp_path), "report": {"detectors": detectors}}
    assert client.get("/api/runs/test/lip-video").status_code == 404
    detectors["lipreading"] = {"segments": [{"text": "Hi"}]}
    assert client.get("/api/runs/test/lip-video").content == b"video"
