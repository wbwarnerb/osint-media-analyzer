import numpy as np
import pytest

from osint_analyzier import synthesis
from osint_analyzier.audio import load_wav
from osint_analyzier.detectors import tones

SR = 32000


def _noise(seconds, amp=0.01, seed=0):
    return amp * np.random.default_rng(seed).standard_normal(int(seconds * SR))


def _gated(freqs, pattern, seconds, amp=0.2, mod=None):
    t = np.arange(int(seconds * SR)) / SR
    sig = sum(np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs)
    if mod:
        sig *= (1 + 0.8 * np.sin(2 * np.pi * mod * t)) / 1.8
    if pattern is None:
        gate = np.ones_like(t)
    else:
        phase, gate, s = t % sum(a + b for a, b in pattern), np.zeros_like(t), 0.0
        for on, off in pattern:
            gate[(phase >= s) & (phase < s + on)] = 1
            s += on + off
    return amp * sig * gate


def _square(freq_track, amp=0.3):
    return amp * np.sign(np.sin(2 * np.pi * np.cumsum(freq_track) / SR))


def _hilo(f1, f2, dwell, seconds):
    t = np.arange(int(seconds * SR)) / SR
    return _square(np.where((t // dwell) % 2 == 0, f1, f2))


def _sweep(flo, fhi, period, seconds):
    t = np.arange(int(seconds * SR)) / SR
    return _square(flo + (fhi - flo) * (0.5 - 0.5 * np.cos(2 * np.pi * t / period)))


def _pad(sig):
    y = np.concatenate([_noise(1, seed=1), sig, _noise(1, seed=2)])
    return (y + _noise(len(y) / SR, seed=3)).astype(np.float32)


@pytest.mark.parametrize("freqs,pattern,seconds,mod,expected", [
    ((440, 480), [(2.0, 4.0)], 20, None, "NANP ringback"),
    ((480, 620), [(0.5, 0.5)], 8, None, "NANP busy"),
    ((350, 440), None, 6, None, "NANP dial tone"),
    ((400, 450), [(0.4, 0.2), (0.4, 2.0)], 15, None, "UK-style ringback"),
    ((425,), [(1.0, 4.0)], 16, None, "CEPT ringback"),
    ((400,), [(1.0, 2.0)], 12, 16, "Japanese ringback"),
])
def test_phone_tone_plans(freqs, pattern, seconds, mod, expected):
    r = tones.analyze(_pad(_gated(freqs, pattern, seconds, mod=mod)), SR)
    assert r["sirens"] == []
    assert [e["best"] for e in r["phone_tones"]] == [expected]
    e = r["phone_tones"][0]
    assert e["freqs_hz"] == pytest.approx(list(freqs), abs=1.0)
    assert e["confidence"] > 0.4
    if mod:
        assert e["modulation_hz"] == pytest.approx(mod, abs=1.5)


def test_double_ring_cadence_is_measured():
    e = tones.analyze(_pad(_gated((400, 450), [(0.4, 0.2), (0.4, 2.0)], 15)), SR)["phone_tones"][0]
    offs = sorted({round(c[1], 1) for c in e["cycles_s"]})
    assert offs == [0.2, 2.0]


@pytest.mark.parametrize("f1,f2,hint", [
    (440, 587, "perfect fourth"),
    (435, 488, "whole tone"),
])
def test_hilo_sirens_and_interval_hint(f1, f2, hint):
    r = tones.analyze(_pad(_hilo(f1, f2, 0.6, 8)), SR)
    assert r["phone_tones"] == []          # a siren's tone is not a French busy signal
    [s] = r["sirens"]
    assert s["type"] == "hi-lo"
    assert s["tones_hz"] == pytest.approx([f1, f2], abs=3)
    assert hint in s["interval_hint"]


@pytest.mark.parametrize("period,kind", [(5.0, "wail"), (0.3, "yelp")])
def test_sweep_sirens(period, kind):
    [s] = tones.analyze(_pad(_sweep(650, 1400, period, 14)), SR)["sirens"]
    assert s["type"] == kind
    assert s["period_s"] == pytest.approx(period, rel=0.1)
    assert s["f_low_hz"] < 750 and s["f_high_hz"] > 1300


def test_single_rise_and_fall_is_not_a_siren():
    t = np.arange(4 * SR) / SR      # one slow rev up and down, like an engine
    r = tones.analyze(_pad(_square(400 + 300 * np.sin(np.pi * t / 4))), SR)
    assert r["sirens"] == []


@pytest.mark.parametrize("nominal", [50, 60])
def test_mains_hum_comb_is_not_a_phone_tone(nominal):
    t = np.arange(20 * SR) / SR
    hum = sum(0.02 / k * np.sin(2 * np.pi * nominal * k * t) for k in range(1, 20))
    r = tones.analyze((hum + _noise(20, 0.005)).astype(np.float32), SR)
    assert r["phone_tones"] == [] and r["sirens"] == []


def test_noise_and_buried_tones_give_nothing_rather_than_a_wrong_country():
    assert tones.analyze(_noise(20, 0.05).astype(np.float32), SR)["phone_tones"] == []
    t = np.arange(20 * SR) / SR
    buried = 0.005 * (np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 480 * t)) / 2 * ((t % 6) < 2)
    r = tones.analyze((buried + _noise(20, 0.02)).astype(np.float32), SR)
    assert all(e["best"] in (None, "NANP ringback") for e in r["phone_tones"])


def test_existing_fixtures_have_no_tones(synth_60, synth_50):
    for path in (synth_60, synth_50):
        y, sr = load_wav(path)
        r = tones.analyze(y, sr)
        assert r["phone_tones"] == [] and r["sirens"] == []


def test_summary_uses_tones():
    r = tones.analyze(_pad(_gated((440, 480), [(2.0, 4.0)], 20)), SR)
    r["sirens"] = tones.analyze(_pad(_hilo(440, 587, 0.6, 8)), SR)["sirens"]
    s = synthesis.heuristic_summary({"detectors": {"tones": r}})
    regions = {h["region"]: h for h in s["hypotheses"]}
    assert "North America" in regions["Telephone tone plan"]["candidates"][0]
    assert "Siren style (hi-lo)" in regions
    assert any(e["detector"] == "tones" and "NANP ringback" in e["finding"] for e in s["evidence"])
