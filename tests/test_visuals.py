import importlib
import json
import shutil
import subprocess

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from osint_analyzier import synthesis, visuals


def _jpeg(path, gps=None, color=(120, 160, 200), size=(320, 200)):
    im = Image.new("RGB", size, color)
    ex = Image.Exif()
    ex[0x010F] = "TestCam"
    if gps:
        lat, lon = gps
        ex.get_ifd(0x8825).update({1: "N" if lat >= 0 else "S", 2: (abs(int(lat)), int(abs(lat) % 1 * 60), 0.0),
                                   3: "E" if lon >= 0 else "W", 4: (abs(int(lon)), int(abs(lon) % 1 * 60), 0.0)})
    im.save(path, "JPEG", exif=ex)
    return path


def test_exif_gps_and_normalisation(tmp_path):
    src = _jpeg(tmp_path / "a.jpg", gps=(40.85, -73.9), size=(4000, 1000))
    rep = {}
    e = visuals.add_image(tmp_path / "run", rep, src, "a.jpg")
    assert e["exif"]["gps"] == {"lat": 40.85, "lon": -73.9} and e["exif"]["make"] == "TestCam"
    assert e["file"] == "img_001.jpg" and max(e["width"], e["height"]) == visuals.MAX_SIDE
    e2 = visuals.add_image(tmp_path / "run", rep, _jpeg(tmp_path / "b.jpg"), "b.jpg")
    assert e2["file"] == "img_002.jpg" and e2["exif"].get("gps") is None
    assert visuals.remove_image(tmp_path / "run", rep, "img_001")
    assert not (tmp_path / "run" / "visuals" / "img_001.jpg").exists()
    assert [x["id"] for x in rep["visuals"]["images"]] == ["img_002"]
    assert visuals.add_image(tmp_path / "run", rep, _jpeg(tmp_path / "c.jpg"), "c.jpg")["file"] == "img_003.jpg"


@pytest.fixture
def video(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    p = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=duration=6:size=320x240:rate=10",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=6", "-shortest", str(p)], check=True)
    return p


def test_extract_frames(video, tmp_path):
    assert visuals.has_video_stream(video)
    got = visuals.extract_frames(video, tmp_path / "f", times=[1, 3.5, 99], every_s=2, max_frames=10)
    times = [t for t, _ in got]
    assert 1.0 in times and 3.5 in times and 99 not in times
    assert {0.0, 2.0, 4.0} <= set(times)
    assert all(p.exists() for _, p in got)


def test_name_pattern_matches_osm_spellings():
    import re

    p = visuals.name_pattern("PC Richard")
    assert re.search(p, "P.C. Richard & Son", re.I)
    assert visuals.name_pattern("7") is None
    assert re.search(visuals.name_pattern("Capital One"), "Capital One Café", re.I)


def test_colocate_ranks_tightest_cluster():
    found = {
        "Capital One": [{"lat": 40.8610, "lon": -73.8900, "osm": "node/1", "label": "Capital One"},
                        {"lat": 40.7000, "lon": -73.9500, "osm": "node/2", "label": "Capital One"}],
        "Marshalls": [{"lat": 40.8612, "lon": -73.8905, "osm": "node/3", "label": "Marshalls"}],
        "PC Richard": [{"lat": 40.8608, "lon": -73.8898, "osm": "way/4", "label": "P.C. Richard & Son"},
                       {"lat": 40.7003, "lon": -73.9502, "osm": "node/5", "label": "P.C. Richard & Son"}],
    }
    c = visuals.colocate(found, radius_m=250)
    assert c[0]["matched"] == 3 and c[0]["of"] == 3 and abs(c[0]["lat"] - 40.861) < 0.001
    assert c[1]["matched"] == 2 and abs(c[1]["lat"] - 40.70) < 0.001
    assert "map_action=pano" in c[0]["links"]["street_view"]
    assert c[0]["confidence"] > c[1]["confidence"]


def test_osm_search_with_mock_services():
    seen = {}

    def handler(req):
        if "nominatim" in req.url.host:
            assert req.headers["user-agent"].startswith("osint-analyzier/")
            return httpx.Response(200, json=[{"display_name": "The Bronx, NY", "lat": "40.84", "lon": "-73.87",
                                              "boundingbox": ["40.78", "40.92", "-73.94", "-73.75"]}])
        seen["q"] = req.content.decode()
        return httpx.Response(200, json={"elements": [
            {"type": "node", "id": 1, "lat": 40.861, "lon": -73.890, "tags": {"name": "Capital One"}},
            {"type": "way", "id": 2, "center": {"lat": 40.8612, "lon": -73.8902}, "tags": {"brand": "Marshalls", "addr:street": "E Fordham Rd"}},
            {"type": "node", "id": 3, "lat": 40.80, "lon": -73.80, "tags": {"name": "Unrelated"}},
        ]})

    client = httpx.Client(transport=httpx.MockTransport(handler), headers={"User-Agent": visuals.UA})
    r = visuals.osm_search("Bronx, New York", ["Capital One", "Marshalls"], client=client)
    assert r["status"] == "ok" and r["hits"] == {"Capital One": 1, "Marshalls": 1}
    assert r["candidates"][0]["matched"] == 2 and r["area"]["query"] == "Bronx, New York"
    assert "(40.78,-73.94,40.92,-73.75)" in json.dumps(seen["q"]) or "40.78" in seen["q"]
    assert visuals.osm_search("x", ["only one"])["status"] == "error"


def test_osm_search_refuses_huge_area():
    def handler(req):
        return httpx.Response(200, json=[{"display_name": "United States", "lat": "39", "lon": "-98",
                                          "boundingbox": ["24", "49", "-125", "-66"]}])

    r = visuals.osm_search("USA", ["A", "Bbb", "Ccc"], client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert r["status"] == "error" and "too large" in r["error"]


def test_summary_uses_visuals():
    rep = {"detectors": {}, "visuals": {
        "images": [{"file": "img_001.jpg", "exif": {"gps": {"lat": 1.5, "lon": 2.5}}}],
        "analysis": {"status": "ok", "country": [{"name": "United States", "confidence": 0.9}],
                     "region": [{"name": "Bronx, New York City", "confidence": 0.7}],
                     "place_guess": {"description": "Fordham Road shopping strip", "confidence": 0.5}},
        "osm": {"status": "ok", "candidates": [{"lat": 40.86, "lon": -73.89, "matched": 3, "of": 3, "confidence": 0.6,
                                                "members": [{"name": "A", "label": "A", "distance_m": 0}]}]}}}
    s = synthesis.heuristic_summary(rep)
    regions = {h["region"]: h for h in s["hypotheses"]}
    assert regions["Image EXIF GPS"]["candidates"] == ["1.5, 2.5"]
    assert regions["Visual clues (Claude vision)"]["candidates"][0] == "Bronx, New York City"
    assert "Visual brand co-location (OpenStreetMap)" in regions
    assert any("Fordham Road" in e["finding"] for e in s["evidence"])


def test_cli_vision_uses_read_tool_in_image_folder(fake_claude, tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    img = _jpeg(tmp_path / "img_001.jpg")
    seen = {}
    real = subprocess.run

    def spy(cmd, **kw):
        seen.update(kw, cmd=cmd)
        return real(cmd, **kw)

    monkeypatch.setattr(synthesis.subprocess, "run", spy)
    out = synthesis._ask_claude("where?", images=[img])
    assert out["status"] == "ok"
    cmd = seen["cmd"]
    assert cmd[cmd.index("--tools") + 1] == "Read" and "img_001.jpg" in cmd[2]
    assert seen["cwd"] == str(tmp_path)


def test_api_vision_sends_image_blocks(tmp_path, monkeypatch):
    img = _jpeg(tmp_path / "img_001.jpg")
    sent = {}

    def post(url, **kw):
        sent.update(kw["json"])
        return httpx.Response(200, request=httpx.Request("POST", url), json={"content": [{"type": "text", "text": '{"ok": 1}'}]})

    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setattr(synthesis.httpx, "post", post)
    assert synthesis._ask_claude("where?", images=[img])["ok"] == 1
    content = sent["messages"][0]["content"]
    assert content[0]["type"] == "image" and content[0]["source"]["media_type"] == "image/jpeg"
    assert content[-1] == {"type": "text", "text": "where?"}


# ------------------------------------------------------------------ endpoints

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("OSINT_ANALYZIER_RUNS", str(tmp_path / "runs"))
    import osint_analyzier.web.app as webapp

    importlib.reload(webapp)
    return TestClient(webapp.app), webapp


def _img_bytes(gps=None, tmp=None):
    p = _jpeg(tmp / f"x{len(list(tmp.glob('x*')))}.jpg", gps=gps)
    return p.read_bytes()


def test_images_only_run_and_vision_flow(client, tmp_path, monkeypatch):
    c, webapp = client
    files = [("files", ("grab1.png", _img_bytes(tmp=tmp_path), "image/png")),
             ("files", ("photo.jpg", _img_bytes(gps=(40.86, -73.89), tmp=tmp_path), "image/jpeg"))]
    rid = c.post("/api/visual-runs", files=files).json()["run_id"]
    rep = c.get(f"/api/runs/{rid}").json()["report"]
    assert rep["source"]["type"] == "images" and len(rep["visuals"]["images"]) == 2
    assert rep["summary"]["hypotheses"][0]["region"] == "Image EXIF GPS"
    assert c.get(f"/api/runs/{rid}/visuals/img/img_001.jpg").headers["content-type"] == "image/jpeg"
    assert c.get(f"/api/runs/{rid}/visuals/img/..%2Freport.json").status_code in (400, 404)
    assert any(r["id"] == rid and r["images"] == 2 for r in c.get("/api/runs").json())
    assert c.post("/api/visual-runs", files=[("files", ("notes.txt", b"hi", "text/plain"))]).status_code == 415

    calls = []

    def fake_ask(payload, **kw):
        calls.append((payload, kw))
        return {"status": "ok", "backend": "fake", "country": [{"name": "United States", "confidence": 0.9}],
                "region": [{"name": "Bronx, NY", "confidence": 0.6}], "osm_search": {"area": "Bronx", "names": ["A", "B"]}}

    monkeypatch.setattr(synthesis, "_ask_claude", fake_ask)
    monkeypatch.setattr(synthesis, "claude_backend", lambda: "cli")
    monkeypatch.setattr(visuals, "ocr", lambda p, timeout=60: ["APPLIANCES", "SPEED LIMIT 25"])
    r = c.post(f"/api/runs/{rid}/visuals/analyze", json={"ids": ["img_002"], "note": "summer"}).json()
    assert r["visuals"]["analysis"]["region"][0]["name"] == "Bronx, NY"
    payload, kw = calls[0]
    assert [p.name for p in kw["images"]] == ["img_002.jpg"]
    assert "SPEED LIMIT 25" in payload and "summer" in payload and "Do NOT try to identify any person" in payload

    monkeypatch.setattr(visuals, "osm_search", lambda area, names, radius_m=250: {
        "status": "ok", "area": {"name": area, "query": area}, "names": names, "radius_m": radius_m, "hits": {},
        "candidates": [{"lat": 40.86, "lon": -73.89, "matched": 2, "of": 2, "confidence": 0.32, "spread_m": 40,
                        "members": [{"name": "A", "label": "A", "distance_m": 0}], "links": visuals.links(40.86, -73.89)}]})
    g = c.post(f"/api/runs/{rid}/visuals/geo", json={"area": "Bronx", "names": ["A", "B"]}).json()
    assert g["visuals"]["osm"]["candidates"][0]["matched"] == 2
    assert c.post(f"/api/runs/{rid}/visuals/geo", json={"area": "Bronx", "names": ["A", "B"], "radius_m": 5}).status_code == 422
    saved = json.loads((webapp.RUNS / rid / "report.json").read_text())
    assert saved["visuals"]["osm"]["status"] == "ok"
    # no video in an images-only run
    assert c.post(f"/api/runs/{rid}/visuals/frames", json={"times": [1]}).status_code == 409
    assert c.delete(f"/api/runs/{rid}/visuals/img_001").json()["visuals"]["images"][0]["id"] == "img_002"


def test_frames_from_uploaded_video(client, video):
    c, webapp = client
    rid = "vrun"
    d = webapp.RUNS / rid
    d.mkdir(parents=True)
    shutil.copy(video, d / "input_clip.mp4")
    (d / "report.json").write_text(json.dumps({"input": {}, "options": {}, "detectors": {},
                                               "source": {"type": "file", "filename": "clip.mp4"}}))
    r = c.post(f"/api/runs/{rid}/visuals/frames", json={"times": [1.0, 2.5]})
    assert r.status_code == 200, r.text
    imgs = r.json()["visuals"]["images"]
    assert [x["t"] for x in imgs] == [1.0, 2.5] and all(x["source"] == "frame" for x in imgs)
    assert c.post(f"/api/runs/{rid}/visuals/frames", json={}).status_code == 422


# ------------------------------------------------------------------ shareable report

def test_report_embeds_images_and_analysis(client, tmp_path, monkeypatch):
    from osint_analyzier import report as report_mod

    c, webapp = client
    rid = c.post("/api/visual-runs", files=[("files", ("street.jpg", _img_bytes(gps=(40.86, -73.89), tmp=tmp_path),
                                                       "image/jpeg"))]).json()["run_id"]
    rep = json.loads((webapp.RUNS / rid / "report.json").read_text())
    rep["visuals"]["analysis"] = {"status": "ok", "place_guess": {"description": "Fordham Rd, Bronx", "confidence": 0.5},
                                  "country": [{"name": "United States", "confidence": 0.9, "why": "MUTCD sign"}],
                                  "observations": {"text": ["APPLIANCES"], "businesses": [{"name": "P.C. Richard & Son"}]},
                                  "verification_steps": ["Check Street View"]}
    rep["visuals"]["osm"] = {"status": "ok", "area": {"name": "Bronx"}, "names": ["A", "B"], "radius_m": 250, "hits": {"A": 1},
                             "candidates": [{"lat": 40.86, "lon": -73.89, "matched": 2, "of": 2, "spread_m": 6,
                                             "members": [{"name": "A", "distance_m": 0}], "links": visuals.links(40.86, -73.89)}]}
    (webapp.RUNS / rid / "report.json").write_text(json.dumps(rep))
    webapp.JOBS.pop(rid, None)

    r = c.get(f"/api/runs/{rid}/report.html")
    assert r.status_code == 200
    html = r.text
    assert "data:image/jpeg;base64," in html               # the screengrab itself is embedded
    assert "Fordham Rd, Bronx" in html and "P.C. Richard &amp; Son" in html and "Street View" in html
    assert "GPS 40.85" in html                             # fixture EXIF stores whole minutes (40°51′)
    assert "Electrical network frequency" not in html      # no audio sections for an images-only run
    assert "<script" not in html.lower().replace('onclick="window.print()"', "")

    d = c.get(f"/api/runs/{rid}/report.html?download=1")
    assert "attachment" in d.headers["content-disposition"] and d.headers["content-disposition"].endswith('.html"')

    monkeypatch.setattr(report_mod, "find_chrome", lambda: None)
    assert c.get(f"/api/runs/{rid}/report.pdf").status_code == 503
    assert c.get("/api/capabilities").json()["pdf"] is False


def test_report_escapes_untrusted_text(tmp_path):
    from osint_analyzier.report import render_html

    rep = {"source": {"type": "youtube", "title": "<script>alert(1)</script>"}, "input": {}, "detectors": {},
           "summary": {"headline": "<img src=x onerror=alert(1)>", "hypotheses": [], "evidence": []}}
    html = render_html(rep, tmp_path, tmp_path / "r.html").read_text()
    assert "<script>alert" not in html and "<img src=x" not in html


@pytest.mark.skipif(not __import__("osint_analyzier.report", fromlist=["x"]).pdf_available(), reason="no Chrome")
def test_pdf_render_with_real_chrome(tmp_path):
    from osint_analyzier.report import render_html, render_pdf

    rep = {"source": {"type": "images"}, "input": {}, "detectors": {},
           "summary": {"headline": "Test headline", "hypotheses": [], "evidence": []}}
    pdf = render_pdf(render_html(rep, tmp_path, tmp_path / "r.html"), tmp_path / "r.pdf")
    assert pdf.read_bytes()[:5] == b"%PDF-" and pdf.stat().st_size > 5000


def test_summary_leads_with_visual_place_guess():
    rep = {"detectors": {}, "visuals": {"images": [], "analysis": {
        "status": "ok", "country": [{"name": "Japan", "confidence": 0.98}],
        "region": [{"name": "Shibuya, Tokyo", "confidence": 0.9}],
        "place_guess": {"description": "Shibuya Scramble Crossing, Tokyo", "confidence": 0.85}}}}
    s = synthesis.heuristic_summary(rep)
    top = s["hypotheses"][0]
    assert top["place"] == "Shibuya Scramble Crossing, Tokyo"
    assert top["confidence"] == 0.85  # Claude's own score for the place, not capped
    assert s["headline"].startswith("Shibuya Scramble Crossing, Tokyo (")


def test_place_queries_strip_non_place_clauses():
    a = {"place_guess": {"description": "1300 block of Third Street Promenade, Santa Monica, CA, outside Zumiez at 1344, looking toward Zara"},
         "osm_search": {"area": "Santa Monica, California"}, "region": [{"name": "Santa Monica, Los Angeles County, California"}]}
    qs = visuals.place_queries(a)
    assert qs[0] == ("Third Street Promenade, Santa Monica, CA", "place")
    assert ("Santa Monica, California", "area") in qs


def test_locate_place_geocodes_and_keeps_claude_coords():
    seen = []

    def handler(req):
        q = req.url.params["q"]; seen.append(q)
        if q.startswith("Third Street Promenade, Santa Monica, CA"):
            return httpx.Response(200, json=[{"lat": "34.0164", "lon": "-118.4965", "boundingbox": ["34", "34.1", "-118.5", "-118.4"], "display_name": "Third Street Promenade"}])
        return httpx.Response(200, json=[])

    a = {"place_guess": {"description": "Third Street Promenade, Santa Monica, CA, outside Zumiez"}}
    pg = visuals.locate_place(a, client=httpx.Client(transport=httpx.MockTransport(handler)), pause_s=0)
    assert (pg["lat"], pg["lon"]) == (34.0164, -118.4965) and pg["coords"]["precision"] == "place"
    assert seen == ["Third Street Promenade, Santa Monica, CA"]
    b = {"place_guess": {"description": "Shibuya Crossing", "lat": 35.66, "lon": 139.70}}
    pg = visuals.locate_place(b, client=httpx.Client(transport=httpx.MockTransport(lambda r: 1 / 0)))
    assert pg["coords"]["source"] == "Claude vision"  # no lookup when Claude already gave coordinates
