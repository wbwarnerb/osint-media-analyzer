import httpx

from osint_analyzier.audio import load_wav
from osint_analyzier.detectors import bioacoustics, gbif, speech


def test_bird_band_fallback(synth_60):
    y, sr = load_wav(synth_60)
    fb = bioacoustics.bird_band_activity(y, sr)
    assert fb["available"] and fb["events"] >= 5
    assert 3000 < fb["peak_hz_median"] < 5500


def test_bioacoustics_without_network(synth_60):
    y, sr = load_wav(synth_60)
    r = bioacoustics.analyze(y, sr, synth_60, use_birdnet=False, gbif_lookup=False)
    assert r["status"] == "ok" and r["fallback"]["likely_birdsong"]


def test_gbif_combine(monkeypatch):
    def fake_match(name, client=None):
        return {"usageKey": hash(name) % 1000, "scientificName": name, "matchType": "EXACT"}

    data = {"A": [("US", 800), ("CA", 200)], "B": [("US", 500), ("MX", 500)]}

    def fake_facets(key, month=None, limit=40, client=None):
        name = "A" if key == hash("A") % 1000 else "B"
        tot = sum(c for _, c in data[name])
        return [{"country": k, "count": c, "share": c / tot} for k, c in data[name]]

    monkeypatch.setattr(gbif, "match_species", fake_match)
    monkeypatch.setattr(gbif, "country_facets", fake_facets)
    res = gbif.lookup_many(["A", "B"])
    assert res["combined_countries"][0]["country"] == "US"
    assert res["combined_countries"][0]["coverage"] == 1.0


def test_gbif_http_parsing(monkeypatch):
    def handler(req):
        if "species/match" in str(req.url):
            return httpx.Response(200, json={"usageKey": 9515886, "scientificName": "Turdus merula Linnaeus, 1758",
                                             "matchType": "EXACT", "rank": "SPECIES"})
        return httpx.Response(200, json={"facets": [{"field": "COUNTRY", "counts": [
            {"name": "GB", "count": 900}, {"name": "DE", "count": 100}]}]})

    c = httpx.Client(transport=httpx.MockTransport(handler))
    m = gbif.match_species("Turdus merula", client=c)
    f = gbif.country_facets(m["usageKey"], client=c)
    assert m["usageKey"] == 9515886 and f[0] == {"country": "GB", "count": 900, "share": 0.9}


def test_speech_clue_extraction():
    text = ("We just landed in Sydney, mate, it was a bloody long flight. Coffee was five dollars. "
            "Call me on +61 2 9374 4000 or meet at 42 George Street this arvo.")
    c = speech.extract_clues(text)
    names = [p["name"] for p in c["places"]]
    assert "Sydney" in names
    assert any("dollar" in x["currency"] for x in c["currencies"])
    regions = " ".join(x["region"] for x in c["regional_terms"])
    assert "Australia" in regions
    assert c["phones"] and c["addresses"]


def test_speech_provided_text():
    r = speech.analyze(None, transcript_text="Y'all come back to Texas now, the gas station is on Route 66.",
                       language="en")
    assert r["status"] == "ok"
    assert any(p["name"] == "Texas" for p in r["clues"]["places"])
    assert "US South" in r["interpretation"]


def test_speech_graceful_when_missing(monkeypatch, synth_60):
    monkeypatch.setattr(speech, "backend_available", lambda: None)
    r = speech.analyze(synth_60)
    assert r["status"] == "not_installed" and "install_hint" in r


def test_interpretation_reflects_birdnet_state():
    from osint_analyzier.detectors.bioacoustics import _interpretation
    chiff = {"scientific_name": "Phylloscopus collybita", "common_name": "Common Chiffchaff", "max_confidence": 0.78}
    song = {"likely_birdsong": True}
    # BirdNET found a species but GBIF was off: no install hint.
    out = {"birdnet": {"status": "ok", "species": [chiff]}, "gbif": None, "fallback": song}
    msg = _interpretation(out, ["Phylloscopus collybita"], gbif_lookup=False)
    assert "Common Chiffchaff" in msg and "GBIF" in msg and "Install" not in msg
    # BirdNET ran, nothing found, but bird-like activity: no install hint.
    out = {"birdnet": {"status": "ok", "species": []}, "gbif": None, "fallback": song}
    msg = _interpretation(out, [], gbif_lookup=True)
    assert "BirdNET found no species" in msg and "Install" not in msg
    # Only when BirdNET really is missing.
    out = {"birdnet": {"status": "not_installed"}, "gbif": None, "fallback": song}
    assert "Install BirdNET" in _interpretation(out, [], gbif_lookup=True)
    out = {"birdnet": {"status": "disabled"}, "gbif": None, "fallback": song}
    assert "Turn on BirdNET" in _interpretation(out, [], gbif_lookup=True)
