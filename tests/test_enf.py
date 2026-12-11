import numpy as np

from osint_analyzier.audio import load_wav
from osint_analyzier.detectors import enf
from osint_analyzier.synthetic import make_test_signal


def test_classifies_60hz(synth_60):
    y, sr = load_wav(synth_60)
    r = enf.analyze(y, sr)
    assert r["nominal_frequency"] == 60
    assert r["confidence"] > 0.7
    assert r["snr_db"]["60"] > r["snr_db"]["50"] + 10
    assert "United States" in r["regions"]["regions"]


def test_classifies_50hz(synth_50):
    y, sr = load_wav(synth_50)
    r = enf.analyze(y, sr)
    assert r["nominal_frequency"] == 50
    assert "Europe" in r["regions"]["regions"]


def test_inconclusive_on_noise():
    y = np.random.default_rng(0).standard_normal(16000 * 20).astype(np.float32) * 0.1
    r = enf.analyze(y, 16000)
    assert r["nominal_frequency"] == "inconclusive"


def test_track_follows_wander(synth_60):
    y, sr = load_wav(synth_60)
    tr = enf.analyze(y, sr)["track"]
    t = np.array(tr["times"])
    f = np.array(tr["freqs"])
    assert len(f) >= 50
    assert abs(f.mean() - 60) < 0.01
    truth = 60 + 0.015 * np.sin(2 * np.pi * t / 23.0) + 0.008 * np.sin(2 * np.pi * t / 7.3 + 1.0)
    assert np.corrcoef(f, truth)[0, 1] > 0.8


def test_reference_correlation_finds_offset(synth_60, tmp_path):
    from datetime import datetime, timezone

    y, sr = load_wav(synth_60)
    tr = enf.analyze(y, sr)["track"]
    # Build a 10-minute reference log that contains the recording's ENF starting at +200 s
    rng = np.random.default_rng(1)
    ref = 60 + np.cumsum(rng.normal(0, 0.002, 600))
    t = np.array(tr["times"])
    ref[200 + int(t[0]): 200 + int(t[0]) + len(t)] = np.array(tr["freqs"])
    start = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
    csv = enf.write_reference_csv(tmp_path / "ref.csv", start, ref)
    res = enf.correlate_reference_csv(tr, csv)
    assert res["status"] == "ok"
    assert res["best"]["pearson_r"] > 0.95
    assert abs(res["best"]["reference_start"] - (start.timestamp() + 200)) <= 2
    assert res["best"]["reference_start_utc"].startswith("2026-06-01T12:03")
