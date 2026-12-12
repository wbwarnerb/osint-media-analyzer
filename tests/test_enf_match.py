"""Grid-log ENF matching: scoring, verdicts, data parsing/caching, and the CLI/web entry points.

Grid logs are synthetic (AR(1) random walks shaped like real grid frequency) and written straight into
the per-test cache, so nothing is downloaded (conftest sets OSINT_ENF_OFFLINE=1).
"""
import json
from datetime import date, datetime, timedelta, timezone

import httpx
import numpy as np
import pytest

from osint_analyzier.detectors import enf, enf_grids, enf_match

T0 = datetime(2026, 9, 10, tzinfo=timezone.utc)


def _walk(days, seed, sigma=0.0015, keep=0.999):
    """AR(1) wander around 50 Hz: about ±33 mHz, like a real 50 Hz grid."""
    from scipy.signal import lfilter

    steps = np.random.default_rng(seed).normal(0, sigma, days * enf_grids.DAY_S)
    return 50.0 + lfilter([1.0], [1.0, -keep], steps)


@pytest.fixture(scope="module")
def walks():
    return {"gb": _walk(3, 1), "nordic": _walk(3, 2, sigma=0.0009)}


@pytest.fixture
def cached(walks):
    for grid, series in walks.items():
        (enf_grids.cache_dir() / grid).mkdir(parents=True, exist_ok=True)
        for k in range(3):
            d = (T0 + timedelta(days=k)).date()
            np.save(enf_grids._day_path(grid, d), series[k * 86400:(k + 1) * 86400].astype(np.float32))
    return walks


def _hum(series, start_s, secs, sr=4000, noise=0.03, seed=0):
    """Audio whose 50 Hz hum (+2nd/3rd harmonics) follows series[start_s:...] (1 value per second)."""
    t = np.arange(int(secs * sr)) / sr
    f = np.interp(t, np.arange(secs + 2) + 0.5, series[start_s:start_s + secs + 2])
    ph = 2 * np.pi * np.cumsum(f) / sr
    rng = np.random.default_rng(seed)
    y = 0.02 * np.sin(ph) + 0.03 * np.sin(2 * ph) + 0.015 * np.sin(3 * ph) + noise * rng.standard_normal(len(t))
    return y.astype(np.float32), sr


def _report(y, sr, source=None):
    return {"detectors": {"enf": enf.analyze(y, sr)}, "source": source or {}, "input": {}}


def test_sliding_scores_match_brute_force():
    rng = np.random.default_rng(0)
    ref = 50 + np.cumsum(rng.normal(0, 0.002, 400))
    ref[100] = np.nan
    q = ref[250:290] + rng.normal(0, 0.001, 40)
    rmse, r, off = enf_match.sliding_scores(q, ref)
    for i in (0, 50, 250, 300):
        w = ref[i:i + 40]
        if np.isnan(w).any():
            assert np.isnan(rmse[i])
            continue
        assert rmse[i] == pytest.approx(np.sqrt(np.mean((w - q) ** 2)), rel=1e-6)
        assert r[i] == pytest.approx(np.corrcoef(w, q)[0, 1], abs=1e-6)
        assert off[i] == pytest.approx(w.mean() - q.mean(), abs=1e-9)
    assert np.isnan(rmse[90])                      # window containing the gap
    assert int(np.nanargmin(rmse)) == 250


def test_finds_grid_and_start_time(cached):
    start = 86400 + 5 * 3600 + 17 * 60 + 9          # day 2, 05:17:09 UTC
    y, sr = _hum(cached["gb"], start, 200)
    res = enf_match.match(_report(y, sr), start=T0, end=T0 + timedelta(days=2, hours=12))
    assert res["status"] == "match", res["headline"]
    gb = next(g for g in res["grids"] if g["grid"] == "gb")
    assert gb["verdict"] == "match"
    found = datetime.fromisoformat(gb["best"]["start_utc"])
    assert abs((found - (T0 + timedelta(seconds=start))).total_seconds()) <= 1
    assert gb["uniqueness"] > 1.8 and gb["best"]["rmse_mhz"] < 3
    assert gb["best"]["start_local"].endswith("+01:00")          # BST in September
    nordic = next(g for g in res["grids"] if g["grid"] == "nordic")
    assert nordic["verdict"] == "no_match"
    assert res["headline"].startswith("Great Britain grid")
    assert len(gb["overlay"]["clip"]) == len(gb["overlay"]["reference"])


def test_short_clip_is_not_timestamped(cached):
    y, sr = _hum(cached["nordic"], 40000, 30)
    res = enf_match.match(_report(y, sr), start=T0, end=T0 + timedelta(days=2))
    assert res["status"] == "too_short"
    assert all(g["verdict"] == "too_short" for g in res["grids"])
    assert "too short to timestamp" in res["grids"][0]["explanation"]


def test_outside_window_is_no_match(cached):
    y, sr = _hum(cached["gb"], 2 * 86400 + 3600, 200)       # day 3
    res = enf_match.match(_report(y, sr), start=T0, end=T0 + timedelta(days=1, hours=20))
    assert res["status"] == "no_match"
    assert "No convincing match" in res["headline"]


def test_offline_without_cache_says_no_data():
    y, sr = _hum(_walk(1, 5), 100, 120)
    res = enf_match.match(_report(y, sr), start=datetime(2025, 1, 1, tzinfo=timezone.utc),
                          end=datetime(2025, 1, 2, tzinfo=timezone.utc))
    assert res["status"] == "no_data"
    assert any("downloads are off" in n for g in res["grids"] for n in g["notes"])


def test_window_from_upload_date_and_needs_dates(cached):
    y, sr = _hum(cached["gb"], 1000, 90)
    rep = _report(y, sr, {"type": "youtube", "upload_date": "20260912"})
    s, e_, why = enf_match.search_window(rep)
    assert why == "30 days before the upload date" and e_.date() == date(2026, 9, 13)
    assert (e_ - s).days == 30
    rep = _report(y, sr)
    assert enf_match.match(rep)["status"] == "needs_dates"


def test_60hz_has_no_free_grid_log(synth_60):
    from osint_analyzier.audio import load_wav

    y, sr = load_wav(synth_60)
    res = enf_match.match(_report(y, sr), start=T0, end=T0 + timedelta(days=1))
    assert res["status"] == "skipped" and "60 Hz" in res["message"]


def test_parse_neso_and_fingrid():
    start, secs, vals = enf_grids._parse_neso("dtm,f\n2026-11-01,49.981\n2026-11-01 00:00:01,49.975\n", 2026, 11)
    assert start == datetime(2026, 11, 1, tzinfo=timezone.utc) and list(secs) == [0, 1] and vals[1] == 49.975
    txt = "Time,Value\n2026-09-01 00:00:00.000,50.02\n2026-09-01 00:00:00.100,0\n2026-12-01 00:00:00.000,49.9\n"
    s, v = enf_grids._parse_fingrid(txt)
    assert datetime.fromtimestamp(s[0], tz=timezone.utc) == datetime(2026, 8, 31, 21, 0, tzinfo=timezone.utc)  # EEST
    assert datetime.fromtimestamp(s[2], tz=timezone.utc) == datetime(2026, 11, 30, 22, 0, tzinfo=timezone.utc)  # EET
    # dropouts (0 Hz) are discarded when binned into the daily cache
    enf_grids._store_days("nordic", datetime(1970, 1, 1, tzinfo=timezone.utc), s, v, {date(2026, 8, 31)})
    day = np.load(enf_grids._day_path("nordic", date(2026, 8, 31)))
    assert day[21 * 3600] == pytest.approx(50.02, abs=1e-4) and np.isnan(day[:21 * 3600]).all()


def test_gb_month_is_downloaded_once_and_cached(monkeypatch):
    monkeypatch.delenv("OSINT_ENF_OFFLINE")
    calls = []
    csv = "dtm,f\n" + "".join(f"2026-10-01 00:00:{s:02d},{50 + s / 1000:.3f}\n" for s in range(60))

    def handler(req):
        calls.append(str(req.url))
        if "package_show" in str(req.url):
            return httpx.Response(200, json={"result": {"resources": [
                {"name": "October 2026 – Historic Frequency Data", "format": "CSV", "url": "https://neso.test/oct.csv"}]}})
        return httpx.Response(200, text=csv)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    a = datetime(2026, 10, 1, tzinfo=timezone.utc)
    d = enf_grids.load_range("gb", a, a + timedelta(minutes=1), client=client)
    assert d["days_loaded"] == ["2026-10-01"] and d["freqs"][59] == pytest.approx(50.059, abs=1e-4)
    n = len(calls)
    enf_grids.load_range("gb", a, a + timedelta(minutes=1), client=client)
    assert len(calls) == n                               # second call served from cache
    # an unpublished month is remembered, so it is not re-requested every run
    nov = datetime(2026, 11, 1, tzinfo=timezone.utc)
    d = enf_grids.load_range("gb", nov, nov + timedelta(hours=1), client=client)
    assert d["days_missing"] and "not published" in d["notes"][0]
    n = len(calls)
    enf_grids.load_range("gb", nov, nov + timedelta(hours=1), client=client)
    assert len(calls) == n


def test_summary_uses_grid_match(cached):
    from osint_analyzier import synthesis

    y, sr = _hum(cached["nordic"], 50000, 200)
    rep = _report(y, sr)
    rep["detectors"]["enf"]["grid_match"] = enf_match.match(rep, start=T0, end=T0 + timedelta(days=2))
    s = synthesis.heuristic_summary(rep)
    assert s["hypotheses"][0]["region"].startswith("Nordic grid")
    assert "time_utc" in s["hypotheses"][0]
    assert all(not h["region"].startswith("50 Hz grid") for h in s["hypotheses"])
    slim = synthesis._slim(rep)
    assert all("overlay" not in g for g in slim["detectors"]["enf"]["grid_match"]["grids"])


def test_cli_and_web_enf_match(cached, tmp_path, monkeypatch):
    from click.testing import CliRunner
    from fastapi.testclient import TestClient

    from osint_analyzier.audio import write_wav
    from osint_analyzier.cli import main

    y, sr = _hum(cached["gb"], 30000, 200)
    wav = tmp_path / "hum.wav"
    write_wav(wav, y, sr)
    run = tmp_path / "run"
    res = CliRunner().invoke(main, ["analyze", str(wav), "--work-dir", str(run), "--detectors", "enf",
                                    "--enf-from", "2026-09-10", "--enf-to", "2026-09-11"])
    assert res.exit_code == 0, res.output
    assert "Grid logs: Great Britain grid" in res.output
    rep = json.loads((run / "report.json").read_text())
    assert rep["detectors"]["enf"]["grid_match"]["status"] == "match"
    assert (run / "enf_match.png").exists()
    html = (CliRunner().invoke(main, ["report", str(run), "--html", str(tmp_path / "r.html")]))
    assert html.exit_code == 0, html.output
    page = (tmp_path / "r.html").read_text()
    assert "When and where: grid frequency logs" in page and "Great Britain" in page

    # re-search the saved run from the CLI with a window that misses it
    res = CliRunner().invoke(main, ["enf-match", str(run), "--from", "2026-09-11", "--to", "2026-09-12"])
    assert res.exit_code == 0 and "no_match" in res.output
    assert not (run / "enf_match.png").exists()

    # and through the web API
    monkeypatch.setenv("OSINT_ANALYZIER_RUNS", str(tmp_path))
    import importlib

    from osint_analyzier.web import app as webapp

    importlib.reload(webapp)
    client = TestClient(webapp.app)
    r = client.post("/api/runs/run/enf-match", data={"start": "2026-09-10", "end": "2026-09-11", "grids": "gb"})
    assert r.status_code == 200, r.text
    gm = r.json()["grid_match"]
    assert gm["status"] == "match" and [g["grid"] for g in gm["grids"]] == ["gb"]
    assert r.json()["summary"]["hypotheses"][0]["region"].startswith("Great Britain")
    bad = client.post("/api/runs/run/enf-match", data={"start": "2026-09-10"})
    assert bad.status_code == 422
