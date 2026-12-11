"""Analyst review of BirdNET detections, GBIF common-name matching, state/province overlap (all offline)."""
import importlib
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from osint_analyzier import synthesis
from osint_analyzier.detectors import bioacoustics, gbif


def _det(common, sci, start, conf):
    return {"common_name": common, "scientific_name": sci, "start": start, "end": start + 3, "confidence": conf}


DETS = [
    _det("Gun", "Gun", 0, 0.59),                                   # 0 sound event
    _det("Fox Sparrow", "Passerella iliaca", 3, 0.79),             # 1
    _det("Nightingale Wren", "Microcerculus philomela", 6, 0.25),  # 2 wrong
    _det("Pacific Wren", "Troglodytes pacificus", 9, 0.98),        # 3
    _det("Fox Sparrow", "Passerella iliaca", 12, 0.29),            # 4
    _det("Siren", "Siren", 15, 0.48),                              # 5 sound event (also a salamander genus!)
]
BIO = {"status": "ok", "birdnet": {"status": "ok", "detections": DETS}, "manual_species": []}

# Fake GBIF: two species, regions keyed by GADM id.
REGIONS = {
    "Passerella iliaca": [{"gid": "USA.5_1", "count": 300000}, {"gid": "USA.48_1", "count": 130000},
                          {"gid": "USA.10_1", "count": 20}],
    "Troglodytes pacificus": [{"gid": "USA.48_1", "count": 230000}, {"gid": "USA.5_1", "count": 110000},
                              {"gid": "USA.10_1", "count": 5000}],
}
NAMES = {"USA.5_1": "California", "USA.48_1": "Washington", "USA.10_1": "Florida"}


@pytest.fixture
def fake_gbif(monkeypatch):
    calls = []

    def match(name, client=None):
        calls.append(name)
        return {"usageKey": name, "matchType": "EXACT", "rank": "SPECIES", "canonicalName": name}

    def regions(key, month=None, **kw):
        rows = REGIONS.get(key, [])
        tot = sum(r["count"] for r in rows) or 1
        return [{**r, "share": r["count"] / tot} for r in rows]

    monkeypatch.setattr(gbif, "match_species", match)
    monkeypatch.setattr(gbif, "region_facets", regions)
    monkeypatch.setattr(gbif, "country_facets", lambda key, month=None, **kw: [{"country": "US", "count": 1, "share": 1.0}])
    monkeypatch.setattr(gbif, "gadm_name", lambda gid, **kw: {"gid": gid, "name": NAMES[gid], "country": "United States"})
    return calls


def test_sound_events_are_not_species():
    assert bioacoustics.is_sound_event(DETS[0]) and bioacoustics.is_sound_event(DETS[5])
    assert not bioacoustics.is_sound_event(DETS[1])


def test_review_drops_dismissed_and_sound_events(fake_gbif):
    rev = bioacoustics.review(BIO, dismissed=[2], month=5)
    kept = [s["common_name"] for s in rev["kept_species"]]
    assert kept == ["Pacific Wren", "Fox Sparrow"]
    assert [s["common_name"] for s in rev["removed_species"]] == ["Nightingale Wren"]
    assert {s["common_name"] for s in rev["sound_events"]} == {"Gun", "Siren"}
    assert set(fake_gbif) == {"Passerella iliaca", "Troglodytes pacificus"}  # Siren/Gun never sent to GBIF
    regs = rev["regions"]["combined_regions"]
    # Florida: Fox Sparrow has only 20 records there (vagrants), so it is not "in range" for both species.
    assert {r["name"] for r in regs if r["coverage"] == 1.0} == {"California", "Washington"}
    assert "California" in rev["interpretation"]


def test_dismissing_one_of_several_hits_keeps_species(fake_gbif):
    rev = bioacoustics.review(BIO, dismissed=[4])
    fox = next(s for s in rev["kept_species"] if s["common_name"] == "Fox Sparrow")
    assert fox["detections"] == 1 and rev["removed_species"] == []


class _Resp:
    def __init__(self, data):
        self._d = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._d


class _Client:
    """Scientific match fails for a common name; vernacular search returns a decoy first."""

    def get(self, url, params=None):
        if url.endswith("/species/match"):
            return _Resp({"matchType": "NONE"})
        return _Resp({"results": [
            {"key": 1, "canonicalName": "Passerella megarhyncha", "class": "Aves", "rank": "SPECIES",
             "vernacularNames": [{"vernacularName": "Thick-billed Fox Sparrow", "language": "eng"}]},
            {"key": 2, "nubKey": 2491872, "canonicalName": "Passerella iliaca", "class": "Aves", "rank": "SPECIES",
             "vernacularNames": [{"vernacularName": "Fox Sparrow", "language": "eng"}]},
        ]})


def test_common_name_resolves_via_vernacular_search():
    m = gbif.match_species("fox sparrow", client=_Client())
    assert m["canonicalName"] == "Passerella iliaca"
    assert m["usageKey"] == 2491872 and m["matchType"] == "VERNACULAR" and m["exactCommonName"]


def test_slim_uses_review():
    rep = {"detectors": {"bioacoustics": {**BIO, "birdnet": {**BIO["birdnet"]},
                                          "review": {"dismissed": [2], "kept_species": [{"common_name": "Fox Sparrow",
                                                     "scientific_name": "Passerella iliaca"}],
                                                     "removed_species": [{"common_name": "Nightingale Wren"}]}}}}
    slim = synthesis._slim(rep)["detectors"]["bioacoustics"]
    assert "Nightingale Wren" not in json.dumps(slim["birdnet"])
    assert slim["analyst_rejected_species"] == ["Nightingale Wren"]


@pytest.fixture
def client_with_run(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    (runs / "r1").mkdir(parents=True)
    (runs / "r1" / "report.json").write_text(json.dumps({"input": {}, "options": {}, "detectors": {"bioacoustics": BIO}}))
    monkeypatch.setenv("OSINT_ANALYZIER_RUNS", str(runs))
    import osint_analyzier.web.app as webapp

    importlib.reload(webapp)
    return TestClient(webapp.app), runs / "r1" / "report.json"


def test_bio_review_endpoint_persists(client_with_run, fake_gbif):
    c, path = client_with_run
    r = c.post("/api/runs/r1/bio-review", json={"dismissed": [2], "month": 6})
    assert r.status_code == 200, r.text
    saved = json.loads(path.read_text())
    assert saved["detectors"]["bioacoustics"]["review"]["dismissed"] == [2]
    assert saved["detectors"]["bioacoustics"]["review"]["month"] == 6
    assert any("Reviewed species" in h["region"] for h in saved["summary"]["hypotheses"])
    assert c.post("/api/runs/r1/bio-review", json={"dismissed": [], "month": 13}).status_code == 422


def test_bio_judgement_endpoint(client_with_run, fake_gbif, fake_claude):
    c, path = client_with_run
    c.post("/api/runs/r1/bio-review", json={"dismissed": [2]})
    r = c.post("/api/runs/r1/bio-judgement").json()
    assert r["status"] == "ok" and r["based_on"] == ["Pacific Wren", "Fox Sparrow"]
    sent = fake_claude.read_text()
    assert "Nightingale Wren" in sent and "analyst_rejected_species" in sent and '"Gun"' in sent
    assert json.loads(path.read_text())["detectors"]["bioacoustics"]["judgement"]["status"] == "ok"
    # Changing the review marks the old judgement stale.
    j = c.post("/api/runs/r1/bio-review", json={"dismissed": []}).json()["judgement"]
    assert j["stale"] is True
