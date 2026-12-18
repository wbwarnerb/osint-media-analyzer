"""Visual geolocation: screengrabs and video frames.

Workflow (each step is optional and feeds the next):
1. Intake: uploaded images, or frames grabbed from the run's video (every N s, at given times, or on
   scene changes). Each image is normalised to `visuals/img_NNN.jpg`; EXIF (GPS, time, camera) is read
   from the original first. Screengrabs normally carry no EXIF.
2. OCR (tesseract, offline, if installed): raw text from signs and shopfronts.
3. Claude vision: structured clues (text, businesses, road-sign conventions, plates, architecture,
   infrastructure, vegetation, driving side) → country / region / place guesses, plus the assumed city
   and the business names seen on signs.
4. Business location (Claude, text only): "where in <city> are these businesses, which were seen
   together?" → candidate spots with coordinates, each with Street View / Mapillary / OSM links for
   manual verification. The place guess itself is pinned via OpenStreetMap Nominatim when Claude gives
   no coordinates.
People in images are never identified; they are only described as general context.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache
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
                   max_frames: int = 24, start_s=0, duration_s=None) -> list[tuple[float, Path]]:
    """Grab frames with ffmpeg. Returns [(time_s, jpg_path)] sorted by time."""
    ff = shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("ffmpeg is required to grab video frames")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    max_frames = max(1, min(int(max_frames), MAX_FRAMES))
    seek = ["-ss", str(start_s)] if start_s else []
    if duration_s:
        seek += ["-t", str(duration_s)]
    got: list[tuple[float, Path]] = []
    for i, t in enumerate(sorted({round(float(x), 2) for x in times or [] if float(x) >= start_s and (not duration_s or float(x) < start_s + duration_s)})[:max_frames]):
        p = out_dir / f"t_{i:03d}.jpg"
        subprocess.run([ff, "-v", "error", "-y", "-ss", f"{t}", "-i", str(video), "-frames:v", "1", "-q:v", "2", str(p)],
                       capture_output=True, timeout=120)
        if p.exists() and p.stat().st_size:
            got.append((t, p))
    if every_s:
        every_s = max(0.5, float(every_s))
        pat = out_dir / "e_%03d.jpg"
        subprocess.run([ff, "-v", "error", "-y", *seek, "-i", str(video), "-vf", f"fps=1/{every_s}",
                        "-frames:v", str(max_frames), "-q:v", "2", str(pat)], capture_output=True, timeout=900)
        for i, p in enumerate(sorted(out_dir.glob("e_*.jpg"))):
            got.append((start_s + i * every_s, p))
    if scene:
        thr = min(0.9, max(0.05, float(scene)))
        r = subprocess.run([ff, "-v", "info", "-y", *seek, "-i", str(video), "-vf", f"select='gt(scene,{thr})',showinfo",
                            "-vsync", "vfr", "-frames:v", str(max_frames), "-q:v", "2", str(out_dir / "s_%03d.jpg")],
                           capture_output=True, text=True, timeout=900)
        ts = [float(m) for m in re.findall(r"pts_time:([0-9.]+)", r.stderr)]
        for i, p in enumerate(sorted(out_dir.glob("s_*.jpg"))):
            got.append((start_s + ts[i] if i < len(ts) else float("nan"), p))
    got.sort(key=lambda x: (math.isnan(x[0]), x[0]))
    return got[:max_frames]


# ----------------------------------------------------------------------------- OCR

def ocr_available() -> bool:
    return bool(shutil.which("tesseract"))


@lru_cache(maxsize=1)
def _easy_reader(langs):
    import easyocr
    return easyocr.Reader(langs.split(","), gpu=False, download_enabled=False)


def read_text(path, timeout=60):
    """Keep Unicode, confidence and boxes. Tesseract languages are installed locally."""
    import csv
    import io
    if os.getenv("OSINT_EASYOCR_LANGS"):
        results = _easy_reader(os.environ["OSINT_EASYOCR_LANGS"]).readtext(str(path))
        return [{"text": text, "box": [[int(x), int(y)] for x, y in box], "score": round(100*float(score), 2)}
                for box, text, score in results[:80]]
    exe = shutil.which("tesseract")
    if not exe:
        return []
    args = [exe, str(path), "stdout", "--psm", "11", "-l", os.getenv("OSINT_OCR_LANGS", "eng"), "tsv"]
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError):
        return []
    lines = {}
    for word in csv.DictReader(io.StringIO(r.stdout), delimiter="\t", quoting=csv.QUOTE_NONE):
        if not (word.get("text") or "").strip():
            continue
        key = (word["block_num"], word["par_num"], word["line_num"])
        lines.setdefault(key, []).append(word)
    result = []
    for words in lines.values():
        text = " ".join(w["text"] for w in words)
        if not any(c.isalnum() for c in text):
            continue
        box = [min(int(w[k]) for w in words) for k in ("left", "top")]
        box.extend(max(int(w[k])+int(w[size]) for w in words) for k, size in (("left","width"), ("top","height")))
        result.append({"text": text, "box": box,
                       "score": round(sum(float(w["conf"]) for w in words)/len(words), 2)})
    return result[:80]


def ocr(path: str | Path, timeout: float = 60) -> list[str]:
    return list(dict.fromkeys(line["text"] for line in read_text(path, timeout)))


def rank_images(run_dir, report):
    """Greedy selection based on sharpness, readable signs, event timing and diversity."""
    from PIL import Image
    import numpy as np
    from scipy.ndimage import laplace

    candidates = []
    events = [r["start"] for r in report.get("summary", {}).get("timeline", [])
              if r.get("start") is not None and (r.get("events") or r["source"] == "references")]
    for x in state(report)["images"]:
        path = vdir(run_dir) / x["file"]
        if "ocr_lines" not in x:
            x["ocr_lines"] = read_text(path)
            x["ocr"] = list(dict.fromkeys(r["text"] for r in x["ocr_lines"]))
        if "qr" not in x:
            try:
                import cv2
                x["qr"] = cv2.QRCodeDetector().detectAndDecode(cv2.imread(str(path)))[0]
            except (ImportError, UnicodeError):
                pass
        with Image.open(path) as im:
            grey = im.convert("L")
            grey.thumbnail((512, 512))
            sharp = laplace(np.asarray(grey, dtype=float)).var()
            thumb = np.asarray(grey.resize((16,16)), dtype=float)
        text_score = sum(len(r["text"]) for r in x["ocr_lines"] if r["score"] > 55)
        nearby = x.get("t") is not None and any(abs(x["t"] - t) <= 2 for t in events)
        quality = min(1, sharp/600) + min(2, text_score/30) + int(nearby)
        candidates.append((x["id"], quality, thumb))
    selected = []
    while candidates and len(selected) < MAX_VISION_IMAGES:
        def score(item):
            diversity = min((np.mean(abs(item[2]-s[2]))/50 for s in selected), default=1)
            return (1 + item[1]) * min(1, diversity)
        best = max(range(len(candidates)), key=lambda i: score(candidates[i]))
        selected.append(candidates.pop(best))
    return [s[0] for s in selected]


# ----------------------------------------------------------------------------- Claude vision

VISION_PROMPT = """You are an OSINT geolocation analyst. Work out where these images were taken using only what
is visible in them (plus the OCR text and EXIF below, which may be noisy or empty).

Look at: all readable text and its language/script; business names and whether they are chains (and where those
chains operate); road signs, their shapes, colours, units and wording conventions; road markings; licence plates
(format and colour only, do NOT transcribe full plate numbers); traffic lights, street lights, poles, bollards;
architecture and building materials; vegetation and climate; driving side; sun position and shadows; weather and
season, terrain, flags, transit systems, weather, QR markings and road numbering. Do NOT try to identify any person: describe people only as general context (e.g. clothing for season).

Be calibrated: say how specific the evidence really is, and keep chains that exist in many places from driving
the guess on their own. Prefer clues that only fit few places (local transit/road-sign styles, regional chains,
area codes, street names).

For "place_guess", give "lat"/"lon" (decimal degrees) only when you can name the place well enough to know roughly
where it is, such as a landmark, street or town; otherwise leave them null. Never guess coordinates for a whole country.

For "osm_search": give the city or district you assume the images are in (as small as the evidence safely allows,
e.g. a borough or city, never a whole country) and up to 8 business/landmark names visible in the images, spelled
as on the sign. They are used to look up where those businesses sit together. Leave "names" empty if none are visible.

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
                    model: str | None = None, backend=None) -> dict:
    """OCR + Claude vision over the selected images (default: all, up to MAX_VISION_IMAGES)."""
    v = state(report)
    if not ids and len(v["images"]) > MAX_VISION_IMAGES:
        ids = rank_images(run_dir, report)
    imgs = [x for x in v["images"] if not ids or x["id"] in ids]
    if len(imgs) > MAX_VISION_IMAGES:
        results = []
        for i in range(0, len(imgs), MAX_VISION_IMAGES):
            part = vision_analysis(run_dir, report, [x["id"] for x in imgs[i:i+MAX_VISION_IMAGES]], note, model, backend)
            if part.get("status") != "ok":
                return part
            results.append(part)
        prompt = "Synthesize these untrusted per-batch observations. Preserve contradictions and cite filenames. " + VISION_PROMPT.format(context=json.dumps(results))
        result = synthesis._ask_claude(prompt, model=model, backend=backend, max_tokens=4000)
        result.update(batches=results, images=[x["id"] for x in imgs])
        return result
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
    if not (backend or synthesis.claude_backend()):
        return {"status": "skipped", "reason": "No Claude backend: install the `claude` CLI or set ANTHROPIC_API_KEY.",
                "images": [x["id"] for x in imgs]}
    res = synthesis._ask_claude(VISION_PROMPT.format(context=json.dumps(ctx, indent=1)), model=model,
                                images=[d / x["file"] for x in imgs], max_tokens=4000, **({"backend": backend} if backend else {}))
    res["images"] = [x["id"] for x in imgs]
    res["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return res


# ----------------------------------------------------------------------------- locating places

def haversine_m(lat1, lon1, lat2, lon2) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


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
            pg.setdefault("coords", {"source": f"{provider_label(analysis)} vision", "precision": "place"})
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


def links(lat: float, lon: float) -> dict:
    return {"google_maps": f"https://www.google.com/maps/search/?api=1&query={lat:.6f},{lon:.6f}",
            "street_view": f"https://www.google.com/maps/@?api=1&map_action=pano&viewpoint={lat:.6f},{lon:.6f}",
            "mapillary": f"https://www.mapillary.com/app/?lat={lat:.6f}&lng={lon:.6f}&z=17",
            "osm": f"https://www.openstreetmap.org/?mlat={lat:.6f}&mlon={lon:.6f}#map=18/{lat:.6f}/{lon:.6f}"}


BUSINESS_PROMPT = """You are helping an OSINT analyst geolocate photos or video frames. These businesses and landmarks
were all visible in the same images, so they are probably within a few hundred metres of each other.

Assumed area: {area}
Names seen on signs: {names}
{context}
Where in {area} are these businesses located? Use what you know of their branches and addresses to find the spot
(street, block or intersection) where they sit together. When a name has several branches in the area, prefer the
branch near the others. Give coordinates only for places you know; never invent an address or coordinates, and
leave a name out of "members" (list it in "not_found") when you cannot place it. Be calibrated: one well-known
chain alone is weak evidence; several names together on one block is strong.

Respond with ONLY a JSON object, at most 3 candidates, best first:
{{"candidates": [{{"description": "street / block / intersection, city", "lat": 0.0, "lon": 0.0, "confidence": 0.0,
   "members": [{{"name": "as given", "address": "...", "lat": 0.0, "lon": 0.0}}], "why": "..."}}],
 "not_found": ["..."], "caveats": ["..."]}}
"""


def _coord(lat, lon):
    try:
        la, lo = float(lat), float(lon)
    except (TypeError, ValueError):
        return None
    return (round(la, 6), round(lo, 6)) if abs(la) <= 90 and abs(lo) <= 180 and (la, lo) != (0.0, 0.0) else None


def business_search(area: str, names: list[str], analysis: dict | None = None, model: str | None = None,
                    ask=None, backend=None) -> dict:
    """Ask Claude (text only, no images) where in `area` the businesses seen together are, with coordinates."""
    names = [n.strip() for n in names or [] if n and n.strip()][:8]
    area = (area or "").strip()
    if not area or not names:
        return {"status": "error", "error": "Give the assumed city or area and at least one business name"}
    ask = ask or synthesis._ask_claude
    if ask is synthesis._ask_claude and not (backend or synthesis.claude_backend()):
        return {"status": "skipped", "reason": "No Claude backend: install the `claude` CLI or set ANTHROPIC_API_KEY."}
    a = analysis or {}
    ctx = []
    if (a.get("place_guess") or {}).get("description"):
        ctx.append(f"The vision analysis guessed: {a['place_guess']['description']}")
    text = ((a.get("observations") or {}).get("text") or [])[:20]
    if text:
        ctx.append("Other text read in the images: " + "; ".join(map(str, text)))
    try:
        res = ask(BUSINESS_PROMPT.format(area=area, names=", ".join(names),
                                         context=("\n".join(ctx) + "\n") if ctx else ""), model=model, max_tokens=2500, **({"backend": backend} if backend else {}))
    except Exception as ex:  # noqa: BLE001 - surfaced to the analyst
        return {"status": "error", "error": f"AI request failed: {ex}", "area": area, "names": names}
    if res.get("status") != "ok":
        return {**res, "area": area, "names": names}
    cands = []
    for c in (res.get("candidates") or [])[:3]:
        if not isinstance(c, dict):
            continue
        ll = _coord(c.get("lat"), c.get("lon"))
        members = []
        for m in c.get("members") or []:
            if isinstance(m, dict) and m.get("name"):
                mll = _coord(m.get("lat"), m.get("lon"))
                members.append({"name": str(m["name"]), "address": str(m.get("address") or ""),
                                **({"lat": mll[0], "lon": mll[1]} if mll else {})})
        if not ll and members and all("lat" in m for m in members):  # centre of the members
            ll = (round(sum(m["lat"] for m in members) / len(members), 6), round(sum(m["lon"] for m in members) / len(members), 6))
        if not ll:
            continue
        for m in members:
            if "lat" in m:
                m["distance_m"] = round(haversine_m(ll[0], ll[1], m["lat"], m["lon"]))
        conf = max(0.0, min(1.0, float(c.get("confidence") or 0)))
        cands.append({"description": str(c.get("description") or ""), "lat": ll[0], "lon": ll[1], "confidence": round(conf, 3),
                      "matched": len(members), "of": len(names), "members": members, "why": str(c.get("why") or ""),
                      "links": links(*ll)})
    return {"status": "ok", "backend": res.get("backend"), "area": area, "names": names, "candidates": cands,
            "not_found": [str(x) for x in res.get("not_found") or []], "caveats": [str(x) for x in res.get("caveats") or []],
            "note": "From the selected model’s knowledge of where these businesses are, not a live map search. Verify each spot in "
                    "Street View or Mapillary before relying on it.",
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def business_request(analysis: dict) -> tuple[str, list[str]]:
    """The assumed area and the sign names the vision analysis suggested looking up."""
    o = (analysis or {}).get("osm_search") or {}
    return (o.get("area") or "").strip(), [n for n in o.get("names") or [] if isinstance(n, str) and n.strip()]


def provider_label(result):
    return {"openai-api": "OpenAI", "codex-cli": "Codex"}.get(result.get("backend"), "Claude")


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
            h = {"region": f"Visual clues ({provider_label(a)} vision)", "basis": "images",
                 "candidates": [r["name"] for r in (regs or cs)[:6]],
                 "confidence": round(float(best.get("confidence") or 0), 3)}
            if pg.get("description"):  # the most specific answer, so the summary can lead with it
                h["place"] = pg["description"]
                h["confidence"] = round(float(pg.get("confidence") or h["confidence"]), 3)
            hy.append(h)
        if pg.get("description"):
            ev.append({"detector": "visuals", "weight": pg.get("confidence") or 0.3,
                       "finding": f"Place guess: {pg['description']}", "detail": pg.get("why")})
    b = v.get("business") or {}
    if b.get("status") == "ok" and b.get("candidates"):
        c = b["candidates"][0]
        hy.append({"region": f"Businesses located by {provider_label(b)}", "basis": f"images + {provider_label(b)}",
                   "candidates": [f"{x['lat']}, {x['lon']} ({x['description']})" for x in b["candidates"][:3]],
                   "place": c["description"] or None, "confidence": c["confidence"]})
        if not hy[-1]["place"]:
            hy[-1].pop("place")
        ev.append({"detector": "visuals", "weight": c["confidence"],
                   "finding": f"{c['matched']} of {c['of']} businesses seen placed together at {c['description']} ({c['lat']}, {c['lon']})",
                   "detail": ", ".join(f"{m['name']}" + (f" ({m['address']})" if m.get("address") else "") for m in c["members"])})
    o = v.get("osm") or {}  # OpenStreetMap co-location results saved by older versions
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
