"""Visual geolocation: screengrabs and video frames.

Workflow (each step is optional and feeds the next):
1. Intake: uploaded images, or frames grabbed from the run's video (every N s, at given times, or on
   scene changes). Each image is normalised to `visuals/img_NNN.jpg`; EXIF (GPS, time, camera) is read
   from the original first. Screengrabs normally carry no EXIF.
2. OCR (tesseract, offline, if installed): raw text from signs and shopfronts.
3. Claude vision: structured clues (text, businesses, road-sign conventions, plates, architecture,
   infrastructure, vegetation, driving side) → country / region / place guesses, plus a geocodable
   search area and the business names worth looking up in OpenStreetMap.
4. OSM brand co-location: geocode the area (Nominatim), fetch every match for those names in it
   (Overpass), and rank spots where several of them sit within a few hundred metres of each other.
   Each candidate comes with Street View / Mapillary / OSM links for manual verification.
People in images are never identified; they are only described as general context.
"""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import httpx

from . import __version__, synthesis

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv", ".m4v", ".avi", ".3gp"}
IMG_RE = re.compile(r"^img_\d{3,4}\.jpg$")
MAX_SIDE = 2000
MAX_FRAMES = 40
MAX_VISION_IMAGES = 6
UA = f"osint-analyzier/{__version__} (local OSINT research tool)"
NOMINATIM = "https://nominatim.openstreetmap.org/search"
OVERPASS = "https://overpass-api.de/api/interpreter"
# Public mirrors, tried in order when the main instance is overloaded (429/5xx) or unreachable.
OVERPASS_MIRRORS = [OVERPASS, "https://overpass.kumi.systems/api/interpreter",
                    "https://overpass.private.coffee/api/interpreter"]
MAX_AREA_DEG = 1.5            # refuse Overpass searches over areas wider/taller than this


# ----------------------------------------------------------------------------- intake

def vdir(run_dir: str | Path) -> Path:
    d = Path(run_dir) / "visuals"
    d.mkdir(parents=True, exist_ok=True)
    return d


def state(report: dict) -> dict:
    v = report.setdefault("visuals", {})
    v.setdefault("images", [])
    return v


def _rational(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError, ZeroDivisionError):
        try:
            return x[0] / x[1]
        except Exception:
            return float("nan")


def _dms(v, ref) -> float | None:
    try:
        d, m, s = (_rational(a) for a in v)
    except Exception:
        return None
    out = d + m / 60 + s / 3600
    if math.isnan(out):
        return None
    return -out if str(ref).upper() in ("S", "W") else out


def read_exif(im) -> dict:
    """GPS position, capture time and camera from EXIF (empty dict when absent)."""
    out = {}
    try:
        ex = im.getexif()
    except Exception:
        return out
    if not ex:
        return out
    for tag, key in ((0x010F, "make"), (0x0110, "model"), (0x0131, "software")):
        if ex.get(tag):
            out[key] = str(ex[tag]).strip("\x00 ")
    sub = ex.get_ifd(0x8769) if hasattr(ex, "get_ifd") else {}
    when = (sub or {}).get(0x9003) or ex.get(0x0132)
    if when:
        out["datetime"] = str(when).strip("\x00 ")
    gps = ex.get_ifd(0x8825) if hasattr(ex, "get_ifd") else {}
    if gps and 2 in gps and 4 in gps:
        lat, lon = _dms(gps[2], gps.get(1, "N")), _dms(gps[4], gps.get(3, "E"))
        if lat is not None and lon is not None and abs(lat) <= 90 and abs(lon) <= 180:
            out["gps"] = {"lat": round(lat, 6), "lon": round(lon, 6)}
    return out


def _next_name(d: Path) -> str:
    nums = [int(p.stem[4:]) for p in d.glob("img_*.jpg") if p.stem[4:].isdigit()]
    return f"img_{(max(nums) + 1) if nums else 1:03d}.jpg"


def add_image(run_dir, report: dict, src: str | Path, original_name: str, source: str = "upload",
              t: float | None = None) -> dict:
    """Normalise one image into visuals/img_NNN.jpg and register it in report['visuals']."""
    from PIL import Image, ImageOps

    d = vdir(run_dir)
    with Image.open(src) as im:
        exif = read_exif(im)
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        name = _next_name(d)
        im.save(d / name, "JPEG", quality=90)
        w, h = im.size
    v = state(report)
    entry = {"id": Path(name).stem, "file": name, "source": source,
             "original_name": original_name, "t": None if t is None else round(float(t), 2),
             "width": w, "height": h, "exif": exif,
             "added_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    v["images"].append(entry)
    return entry


def remove_image(run_dir, report: dict, image_id: str) -> bool:
    v = state(report)
    keep = [x for x in v["images"] if x["id"] != image_id]
    if len(keep) == len(v["images"]):
        return False
    gone = next(x for x in v["images"] if x["id"] == image_id)
    v["images"] = keep
    p = vdir(run_dir) / gone["file"]
    if IMG_RE.fullmatch(gone["file"]) and p.exists():
        p.unlink()
    return True


# ----------------------------------------------------------------------------- video frames

def has_video_stream(path: str | Path) -> bool:
    exe = shutil.which("ffprobe")
    if not exe:
        return Path(path).suffix.lower() in VIDEO_EXT
    r = subprocess.run([exe, "-v", "error", "-select_streams", "v", "-show_entries", "stream=codec_type",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=60)
    return "video" in r.stdout


def find_video(run_dir: str | Path) -> Path | None:
    d = Path(run_dir)
    for p in sorted(d.glob("source_video.*")) + sorted(d.glob("input_*")):
        if p.suffix.lower() in VIDEO_EXT and has_video_stream(p):
            return p
    return None


def extract_frames(video: str | Path, out_dir: str | Path, every_s: float | None = None,
                   times: list[float] | None = None, scene: float | None = None,
                   max_frames: int = 24) -> list[tuple[float, Path]]:
    """Grab frames with ffmpeg. Returns [(time_s, jpg_path)] sorted by time."""
    ff = shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("ffmpeg is required to grab video frames")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    max_frames = max(1, min(int(max_frames), MAX_FRAMES))
    got: list[tuple[float, Path]] = []
    for i, t in enumerate(sorted({round(float(x), 2) for x in times or [] if float(x) >= 0})[:max_frames]):
        p = out_dir / f"t_{i:03d}.jpg"
        subprocess.run([ff, "-v", "error", "-y", "-ss", f"{t}", "-i", str(video), "-frames:v", "1", "-q:v", "2", str(p)],
                       capture_output=True, timeout=120)
        if p.exists() and p.stat().st_size:
            got.append((t, p))
    if every_s:
        every_s = max(0.5, float(every_s))
        pat = out_dir / "e_%03d.jpg"
        subprocess.run([ff, "-v", "error", "-y", "-i", str(video), "-vf", f"fps=1/{every_s}",
                        "-frames:v", str(max_frames), "-q:v", "2", str(pat)], capture_output=True, timeout=900)
        for i, p in enumerate(sorted(out_dir.glob("e_*.jpg"))):
            got.append((i * every_s, p))
    if scene:
        thr = min(0.9, max(0.05, float(scene)))
        r = subprocess.run([ff, "-v", "info", "-y", "-i", str(video), "-vf", f"select='gt(scene,{thr})',showinfo",
                            "-vsync", "vfr", "-frames:v", str(max_frames), "-q:v", "2", str(out_dir / "s_%03d.jpg")],
                           capture_output=True, text=True, timeout=900)
        ts = [float(m) for m in re.findall(r"pts_time:([0-9.]+)", r.stderr)]
        for i, p in enumerate(sorted(out_dir.glob("s_*.jpg"))):
            got.append((ts[i] if i < len(ts) else float("nan"), p))
    got.sort(key=lambda x: (math.isnan(x[0]), x[0]))
    return got[:max_frames]


# ----------------------------------------------------------------------------- OCR

def ocr_available() -> bool:
    return bool(shutil.which("tesseract"))


def ocr(path: str | Path, timeout: float = 60) -> list[str]:
    """Text lines tesseract finds (sparse-text mode suits signs). Empty if tesseract is missing."""
    exe = shutil.which("tesseract")
    if not exe:
        return []
    try:
        r = subprocess.run([exe, str(path), "stdout", "--psm", "11"], capture_output=True, text=True, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError):
        return []
    lines = []
    for ln in r.stdout.splitlines():
        ln = ln.strip()
        if len(re.sub(r"[^A-Za-z0-9]", "", ln)) >= 2 and ln not in lines:
            lines.append(ln)
    return lines[:80]


# ----------------------------------------------------------------------------- Claude vision

VISION_PROMPT = """You are an OSINT geolocation analyst. Work out where these images were taken using only what
is visible in them (plus the OCR text and EXIF below, which may be noisy or empty).

Look at: all readable text and its language/script; business names and whether they are chains (and where those
chains operate); road signs, their shapes, colours, units and wording conventions; road markings; licence plates
(format and colour only, do NOT transcribe full plate numbers); traffic lights, street lights, poles, bollards;
architecture and building materials; vegetation and climate; driving side; sun position and shadows; weather and
season. Do NOT try to identify any person: describe people only as general context (e.g. clothing for season).

Be calibrated: say how specific the evidence really is, and keep chains that exist in many places from driving
the guess on their own. Prefer clues that only fit few places (local transit/road-sign styles, regional chains,
area codes, street names).

For "place_guess", give "lat"/"lon" (decimal degrees) only when you can name the place well enough to know roughly
where it is, such as a landmark, street or town; otherwise leave them null. Never guess coordinates for a whole country.

For "osm_search": give one geocodable area to search in OpenStreetMap (as small as the evidence safely allows,
e.g. a borough or city, never a whole country) and up to 6 business/landmark names visible in the images that
are likely tagged in OpenStreetMap, spelled as on the sign. Leave "names" empty if no such names are visible.

Respond with ONLY a JSON object:
{{"observations": {{"text": ["..."], "businesses": [{{"name": "...", "chain": true, "where_it_operates": "..."}}],
  "signs_and_markings": [{{"what": "...", "implies": "..."}}], "vehicles_and_plates": ["..."],
  "architecture": "...", "infrastructure": "...", "vegetation_and_climate": "...", "driving_side": "left|right|unknown",
  "season_and_time": "...", "language_and_script": "..."}},
 "country": [{{"name": "...", "confidence": 0.0, "why": "..."}}],
 "region": [{{"name": "...", "confidence": 0.0, "why": "..."}}],
 "place_guess": {{"description": "...", "confidence": 0.0, "why": "...", "lat": null, "lon": null}},
 "osm_search": {{"area": "...", "names": ["..."]}},
 "verification_steps": ["..."], "caveats": ["..."]}}

CONTEXT:
{context}
"""


def vision_analysis(run_dir, report: dict, ids: list[str] | None = None, note: str = "",
                    model: str | None = None) -> dict:
    """OCR + Claude vision over the selected images (default: all, up to MAX_VISION_IMAGES)."""
    v = state(report)
    imgs = [x for x in v["images"] if not ids or x["id"] in ids][:MAX_VISION_IMAGES]
    if not imgs:
        return {"status": "error", "error": "No images to analyse"}
    d = vdir(run_dir)
    for x in imgs:
        if "ocr" not in x:
            x["ocr"] = ocr(d / x["file"])
    ctx = {"images": [{"file": x["file"], "source": x["source"], "video_time_s": x.get("t"),
                       "exif": x.get("exif") or {}, "ocr_text": x.get("ocr") or []} for x in imgs]}
    if note.strip():
        ctx["analyst_note"] = note.strip()[:2000]
    if not synthesis.claude_backend():
        return {"status": "skipped", "reason": "No Claude backend: install the `claude` CLI or set ANTHROPIC_API_KEY.",
                "images": [x["id"] for x in imgs]}
    res = synthesis._ask_claude(VISION_PROMPT.format(context=json.dumps(ctx, indent=1)), model=model,
                                images=[d / x["file"] for x in imgs], max_tokens=4000)
    res["images"] = [x["id"] for x in imgs]
    res["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return res


# ----------------------------------------------------------------------------- OSM co-location

def haversine_m(lat1, lon1, lat2, lon2) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def name_pattern(name: str) -> str | None:
    """Regex matching a sign's name in OSM whatever the punctuation/spacing ("PC Richard" ~ "P.C. Richard & Son")."""
    chars = re.sub(r"[^A-Za-z0-9]", "", name or "")[:24]
    if len(chars) < 3:
        return None
    return "[^A-Za-z0-9]*".join(chars)


def geocode_area(area: str, client: httpx.Client) -> dict:
    r = client.get(NOMINATIM, params={"q": area, "format": "jsonv2", "limit": 1})
    r.raise_for_status()
    hits = r.json()
    if not hits:
        raise ValueError(f"Could not find the area '{area}' in OpenStreetMap")
    h = hits[0]
    s, n, w, e = (float(x) for x in h["boundingbox"])
    return {"name": h.get("display_name"), "bbox": [s, w, n, e], "lat": float(h["lat"]), "lon": float(h["lon"])}


_NOT_PLACE = re.compile(r"^(outside|looking|near|in front|facing|across|opposite|filmed|shot|taken|seen|during|at night|toward|towards|with|by the)\b", re.I)


def place_queries(analysis: dict) -> list[tuple[str, str]]:
    """Geocoding queries for the vision place guess, most specific first, as (query, precision).
    "1300 block of Third Street Promenade, Santa Monica, CA, outside Zumiez" -> "Third Street Promenade, Santa Monica, CA"."""
    pg = analysis.get("place_guess") or {}
    parts = []
    for p in (pg.get("description") or "").split(","):
        p = re.sub(r"^\s*(the\s+)?\d+\s*(block|hundred block)\s+of\s+", "", p.strip(), flags=re.I)
        p = re.sub(r"\s*\(.*?\)\s*", " ", p).strip()
        if p and not _NOT_PLACE.match(p):
            parts.append(p)
    qs = []
    for k in (3, 2):
        if len(parts) >= k:
            qs.append((", ".join(parts[:k]), "place"))
    if len(parts) == 1:
        qs.append((parts[0], "place"))
    area = ((analysis.get("osm_search") or {}).get("area") or "").strip()
    if area:
        qs.append((area, "area"))
    for r in analysis.get("region") or []:
        if r.get("name"):
            qs.append((r["name"], "area"))
    seen, out = set(), []
    for q, prec in qs:
        if q.lower() not in seen:
            seen.add(q.lower()); out.append((q, prec))
    return out[:5]


def locate_place(analysis: dict, client: httpx.Client | None = None, pause_s: float = 1.0) -> dict:
    """Put coordinates on the vision place guess when Claude gave none, via OpenStreetMap Nominatim.
    Only the place description (text, never images) is sent. Updates and returns analysis["place_guess"]."""
    pg = analysis.get("place_guess") or {}
    try:
        lat, lon = float(pg.get("lat")), float(pg.get("lon"))
        if abs(lat) <= 90 and abs(lon) <= 180:
            pg.setdefault("coords", {"source": "Claude vision", "precision": "place"})
            return pg
    except (TypeError, ValueError):
        pass
    if not pg.get("description"):
        return pg
    own = client is None
    client = client or httpx.Client(timeout=30, headers={"User-Agent": UA})
    try:
        for i, (q, prec) in enumerate(place_queries(analysis)):
            if i and pause_s:
                import time
                time.sleep(pause_s)  # Nominatim's usage policy: at most one request a second
            try:
                g = geocode_area(q, client)
            except ValueError:
                continue
            pg["lat"], pg["lon"] = round(g["lat"], 6), round(g["lon"], 6)
            pg["coords"] = {"source": "OpenStreetMap", "query": q, "precision": prec, "match": g.get("name")}
            break
        else:
            pg["coords"] = {"source": "OpenStreetMap", "error": "No match for the place guess"}
    except httpx.HTTPError as ex:
        pg["coords"] = {"source": "OpenStreetMap", "error": f"OpenStreetMap request failed: {ex}"}
    finally:
        if own:
            client.close()
    analysis["place_guess"] = pg
    return pg


def overpass_names(names: list[str], bbox: list[float], client: httpx.Client) -> dict[str, list[dict]]:
    pats = {n: name_pattern(n) for n in names}
    pats = {n: p for n, p in pats.items() if p}
    if not pats:
        return {}
    s, w, n_, e = bbox
    box = f"({s},{w},{n_},{e})"
    body = "".join(f'nwr["{k}"~"{p}",i]{box};' for p in pats.values() for k in ("name", "brand"))
    q = f"[out:json][timeout:90];({body});out center tags;"
    r = _overpass(client, q)
    found: dict[str, list[dict]] = {n: [] for n in pats}
    for el in r.json().get("elements", []):
        lat = el.get("lat") or (el.get("center") or {}).get("lat")
        lon = el.get("lon") or (el.get("center") or {}).get("lon")
        if lat is None or lon is None:
            continue
        tags = el.get("tags") or {}
        label = " / ".join(dict.fromkeys(x for x in (tags.get("name"), tags.get("brand")) if x))
        for n, p in pats.items():
            if any(re.search(p, tags.get(k) or "", re.I) for k in ("name", "brand")):
                found[n].append({"lat": lat, "lon": lon, "osm": f"{el['type']}/{el['id']}", "label": label,
                                 "street": tags.get("addr:street"), "housenumber": tags.get("addr:housenumber")})
    return found


def _overpass(client: httpx.Client, query: str) -> httpx.Response:
    last: Exception | None = None
    for url in OVERPASS_MIRRORS:
        try:
            r = client.post(url, data={"data": query})
        except httpx.TransportError as e:
            last = e
            continue
        if r.status_code in (429, 502, 503, 504):
            last = httpx.HTTPStatusError(f"{r.status_code} from {url}", request=r.request, response=r)
            continue
        r.raise_for_status()
        return r
    raise last or httpx.HTTPError("no Overpass server answered")


def links(lat: float, lon: float) -> dict:
    return {"google_maps": f"https://www.google.com/maps/search/?api=1&query={lat:.6f},{lon:.6f}",
            "street_view": f"https://www.google.com/maps/@?api=1&map_action=pano&viewpoint={lat:.6f},{lon:.6f}",
            "mapillary": f"https://www.mapillary.com/app/?lat={lat:.6f}&lng={lon:.6f}&z=17",
            "osm": f"https://www.openstreetmap.org/?mlat={lat:.6f}&mlon={lon:.6f}#map=18/{lat:.6f}/{lon:.6f}"}


def colocate(found: dict[str, list[dict]], radius_m: float = 250.0, top: int = 10) -> list[dict]:
    """Rank spots where several of the searched names are within radius_m of each other."""
    names = [n for n, v in found.items() if v]
    cands = []
    for an in names:
        for a in found[an]:
            members = {an: (a, 0.0)}
            for other in names:
                if other == an:
                    continue
                best = min(((b, haversine_m(a["lat"], a["lon"], b["lat"], b["lon"])) for b in found[other]),
                           key=lambda x: x[1])
                if best[1] <= radius_m:
                    members[other] = best
            if len(members) < 2:
                continue
            lat = sum(m[0]["lat"] for m in members.values()) / len(members)
            lon = sum(m[0]["lon"] for m in members.values()) / len(members)
            spread = max(m[1] for m in members.values())
            cands.append({"lat": round(lat, 6), "lon": round(lon, 6), "matched": len(members),
                          "of": len(found), "spread_m": round(spread),
                          "members": [{"name": k, "label": m[0]["label"], "osm": m[0]["osm"],
                                       "street": m[0].get("street"), "distance_m": round(m[1])}
                                      for k, m in sorted(members.items())]})
    cands.sort(key=lambda c: (-c["matched"], c["spread_m"]))
    out = []
    for c in cands:  # drop near-duplicates of a better candidate
        if all(haversine_m(c["lat"], c["lon"], o["lat"], o["lon"]) > 150 for o in out):
            c["links"] = links(c["lat"], c["lon"])
            c["confidence"] = round(min(0.85, 0.2 + 0.2 * (c["matched"] - 1)) * (1 if c["matched"] >= 3 else 0.8), 3)
            out.append(c)
        if len(out) >= top:
            break
    return out


def osm_search(area: str, names: list[str], radius_m: float = 250.0, client: httpx.Client | None = None) -> dict:
    names = [n.strip() for n in names if n and n.strip()][:8]
    if not area.strip() or len(names) < 2:
        return {"status": "error", "error": "Give an area and at least two business/landmark names"}
    own = client is None
    client = client or httpx.Client(timeout=120, headers={"User-Agent": UA})
    try:
        geo = geocode_area(area, client)
        geo["query"] = area
        s, w, n, e = geo["bbox"]
        if n - s > MAX_AREA_DEG or e - w > MAX_AREA_DEG:
            return {"status": "error", "area": geo,
                    "error": f"'{geo['name']}' is too large to search ({n - s:.1f}° × {e - w:.1f}°). "
                             "Narrow it to a city or district."}
        found = overpass_names(names, geo["bbox"], client)
    except httpx.HTTPError as ex:
        return {"status": "error", "error": f"OpenStreetMap request failed: {ex}"}
    except ValueError as ex:
        return {"status": "error", "error": str(ex)}
    finally:
        if own:
            client.close()
    cands = colocate(found, radius_m=radius_m)
    return {"status": "ok", "area": geo, "names": names, "radius_m": radius_m,
            "hits": {k: len(v) for k, v in found.items()}, "candidates": cands,
            "note": "OSM coverage of shop names varies; a missing match is weak evidence. Verify each candidate "
                    "against Street View / Mapillary imagery.",
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def summary_hypotheses(report: dict) -> tuple[list[dict], list[dict]]:
    """(evidence, hypotheses) contributed by the visuals for heuristic_summary."""
    v = report.get("visuals") or {}
    ev, hy = [], []
    gps = [x for x in v.get("images") or [] if (x.get("exif") or {}).get("gps")]
    if gps:
        g = gps[0]["exif"]["gps"]
        ev.append({"detector": "visuals", "weight": 0.9, "finding": f"EXIF GPS in {gps[0]['file']}: {g['lat']}, {g['lon']}",
                   "detail": "Camera metadata can be edited or stripped; confirm against the image content."})
        hy.append({"region": "Image EXIF GPS", "basis": "image metadata",
                   "candidates": [f"{x['exif']['gps']['lat']}, {x['exif']['gps']['lon']}" for x in gps[:5]],
                   "confidence": 0.8})
    a = v.get("analysis") or {}
    if a.get("status") == "ok":
        regs = [r for r in a.get("region") or [] if r.get("name")]
        cs = [c for c in a.get("country") or [] if c.get("name")]
        best = (regs or cs or [{}])[0]
        pg = a.get("place_guess") or {}
        if best:
            # Score it as Claude rated the answer the summary leads with: the specific place when there is one,
            # else the best region or country. Images usually pin a location far more tightly than audio does.
            h = {"region": "Visual clues (Claude vision)", "basis": "images",
                 "candidates": [r["name"] for r in (regs or cs)[:6]],
                 "confidence": round(float(best.get("confidence") or 0), 3)}
            if pg.get("description"):  # the most specific answer, so the summary can lead with it
                h["place"] = pg["description"]
                h["confidence"] = round(float(pg.get("confidence") or h["confidence"]), 3)
            hy.append(h)
        if pg.get("description"):
            ev.append({"detector": "visuals", "weight": pg.get("confidence") or 0.3,
                       "finding": f"Place guess: {pg['description']}", "detail": pg.get("why")})
    o = v.get("osm") or {}
    if o.get("status") == "ok" and o.get("candidates"):
        c = o["candidates"][0]
        hy.append({"region": "Visual brand co-location (OpenStreetMap)", "basis": "images + OSM",
                   "candidates": [f"{x['lat']}, {x['lon']} ({x['matched']}/{x['of']}: "
                                  + ", ".join(m['name'] for m in x['members']) + ")" for x in o["candidates"][:5]],
                   "confidence": c["confidence"]})
        ev.append({"detector": "visuals", "weight": c["confidence"],
                   "finding": f"{c['matched']} of {c['of']} visible businesses co-located in OSM at {c['lat']}, {c['lon']}",
                   "detail": ", ".join(f"{m['label']} ({m['distance_m']} m)" for m in c["members"])})
    return ev, hy


def tmpdir() -> Path:
    return Path(tempfile.mkdtemp(prefix="osint-frames-"))
