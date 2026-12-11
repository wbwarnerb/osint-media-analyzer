import numpy as np

from osint_analyzier.audio import load_wav
from osint_analyzier.detectors import adsb, aircraft


def test_detects_doppler_pass(synth_60):
    y, sr = load_wav(synth_60)
    r = aircraft.analyze(y, sr)
    assert r["status"] == "ok"
    assert len(r["events"]) >= 1
    e = max(r["events"], key=lambda e: e["confidence"])
    assert 20 < e["center"] < 40          # true closest approach at 30 s
    assert e["f_approach_hz"] > e["f_recede_hz"]
    assert e["doppler_shift_hz"] > 10
    assert 40 < e["est_speed_mps"] < 100  # true speed 70 m/s


def test_no_pass_without_aircraft(synth_50):
    y, sr = load_wav(synth_50)
    assert aircraft.analyze(y, sr)["events"] == []


def test_correlate_ranks_closest_matching_aircraft():
    events = [{"id": 1, "center": 30.0, "est_speed_kts": 130}]
    ac = [
        {"icao24": "far", "lat": 0, "lon": 0, "alt_ft": 35000, "gs_kts": 450, "distance_km": 30},
        {"icao24": "near", "lat": 0, "lon": 0, "alt_ft": 1500, "gs_kts": 125, "distance_km": 1.2},
        {"icao24": "gnd", "lat": 0, "lon": 0, "alt_ft": 0, "gs_kts": 5, "distance_km": 0.5, "on_ground": True},
    ]
    res = adsb.correlate(events, ac)
    assert res[0]["candidates"][0]["icao24"] == "near"
    assert all(c["icao24"] != "gnd" for c in res[0]["candidates"])


def test_airplanes_live_parsing():
    import httpx

    def handler(req):
        assert "/v2/point/" in str(req.url)
        return httpx.Response(200, json={"ac": [{"hex": "a1b2c3", "flight": "ASA123 ", "t": "B738", "lat": 47.5,
                                                  "lon": -122.3, "alt_baro": 3000, "gs": 180}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    out = adsb.airplanes_live_point(47.6, -122.3, 10, client=client)
    assert out[0]["callsign"] == "ASA123" and out[0]["type"] == "B738"


def test_haversine():
    assert abs(adsb.haversine_km(0, 0, 0, 1) - 111.19) < 0.2
