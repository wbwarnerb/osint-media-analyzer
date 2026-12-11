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


def _wander_phase(t, nominal):
    w = 0.015 * np.sin(2 * np.pi * t / 23.0) + 0.008 * np.sin(2 * np.pi * t / 7.3 + 1.0)
    return 2 * np.pi * np.cumsum(nominal + w) / (1.0 / (t[1] - t[0]))


def test_detects_hum_present_only_at_second_harmonic():
    # Rectifier hum: clear 120 Hz, nothing at 60/180/240. The old averaged score called this inconclusive.
    sr = 16000
    t = np.arange(120 * sr) / sr
    y = 0.0015 * np.sin(2 * _wander_phase(t, 60)) + 0.05 * np.random.default_rng(0).standard_normal(len(t))
    r = enf.analyze(y, sr)
    assert r["nominal_frequency"] == 60
    assert r["track"]["harmonic_used"] == 2


def test_rejects_steady_tone_off_nominal():
    # A motor/fan at 50.4 Hz used to be reported as a 50 Hz grid with confidence 1.0.
    sr = 16000
    t = np.arange(60 * sr) / sr
    y = 0.05 * np.sin(2 * np.pi * 50.4 * t) + 0.01 * np.random.default_rng(0).standard_normal(len(t))
    r = enf.analyze(y, sr)
    assert r["nominal_frequency"] == "inconclusive"
    assert r["candidate_nominal"] == 50
    assert r["confidence"] == 0.0
    assert any("from nominal" in why for why in r["rejected_because"])


def test_flat_tone_on_nominal_is_flagged():
    sr = 16000
    t = np.arange(60 * sr) / sr
    y = 0.05 * np.sin(2 * np.pi * 59.9 * t) + 0.01 * np.random.default_rng(0).standard_normal(len(t))
    r = enf.analyze(y, sr)
    assert any("unusually flat" in w for w in r.get("warnings", []))


def test_noise_track_is_not_time_matched(tmp_path):
    from datetime import datetime, timezone

    y = np.random.default_rng(0).standard_normal(16000 * 60).astype(np.float32) * 0.1
    tr = enf.analyze(y, 16000)["track"]
    assert tr["quality"]["reliable"] is False
    ref = 60 + np.cumsum(np.random.default_rng(1).normal(0, 0.002, 3600))
    csv = enf.write_reference_csv(tmp_path / "ref.csv", datetime(2026, 6, 1, tzinfo=timezone.utc), ref)
    res = enf.correlate_reference_csv(tr, csv)
    assert res["status"] == "skipped"
    assert enf.correlate_reference_csv(tr, csv, force=True)["status"] == "ok"


def test_top_matches_are_distinct_peaks(synth_60, tmp_path):
    from datetime import datetime, timezone

    y, sr = load_wav(synth_60)
    tr = enf.analyze(y, sr)["track"]
    ref = 60 + np.cumsum(np.random.default_rng(1).normal(0, 0.002, 3600))
    t = np.array(tr["times"])
    ref[900 + int(t[0]): 900 + int(t[0]) + len(t)] = np.array(tr["freqs"])
    csv = enf.write_reference_csv(tmp_path / "ref.csv", datetime(2026, 6, 1, tzinfo=timezone.utc), ref)
    res = enf.correlate_reference_csv(tr, csv)
    lags = [m["lag_index"] for m in res["top_matches"]]
    n = res["samples_compared"]
    assert all(abs(a - b) >= n // 2 for i, a in enumerate(lags) for b in lags[i + 1:])
    assert res["margin_r"] > 0.3
    assert any("unreliable" in w for w in res["warnings"])  # < 120 s compared
