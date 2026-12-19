"""FastAPI backend for the local web UI.

Runs live in `<RUNS>/<run_id>/` (default `./runs`, same place the CLI writes). Run ids are either
web-job ids or CLI work-dir names; both are listed. `runs/web/<id>` from older versions is also found.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..providers import Provider
from .. import __version__, synthesis, visuals
from ..detectors import adsb as adsb_mod
from ..detectors import bioacoustics as bio_mod
from ..detectors import enf as enf_mod
from ..detectors import enf_grids as enf_mod_grids
from ..detectors import gbif as gbif_mod
from ..instagram import is_instagram_url, parse_instagram_url
from ..detectors import lipreading as lips
from ..pipeline import DETECTORS, Options, analyze, analyze_instagram, analyze_url, capabilities
from ..youtube import YouTubeError, download_video, parse_youtube_url

STATIC = Path(__file__).parent / "static"
RUNS = Path(os.getenv("OSINT_ANALYZIER_RUNS", Path.cwd() / "runs"))
MAX_UPLOAD_MB = int(os.getenv("OSINT_ANALYZIER_MAX_MB", "2048"))
ALLOWED_EXT = {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".flac", ".mp4", ".mov", ".webm", ".mkv",
               ".m4v", ".avi", ".3gp"}
RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,120}$")
FILE_RE = re.compile(r"^[A-Za-z0-9._-]+\.(png|json|wav|mp3|html|csv)$")

app = FastAPI(title="osint-analyzier", version=__version__)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
JOBS: dict[str, dict] = {}
_RUN_SLOT = threading.Semaphore(1)  # one heavy analysis at a time (TensorFlow/Whisper are memory hungry)


# ------------------------------------------------------------------ helpers
def _run_dir(run_id: str) -> Path | None:
    if not RUN_ID_RE.fullmatch(run_id or "") or run_id in (".", ".."):
        raise HTTPException(400, "bad run id")
    for base in (RUNS, RUNS / "web"):
        d = base / run_id
        if d.is_dir():
            return d
    return None


def _job(run_id: str) -> dict:
    j = JOBS.get(run_id)
    if j:
        return j
    d = _run_dir(run_id)
    rp = d / "report.json" if d else None
    if rp and rp.exists():  # saved run (survives server restarts)
        rep = json.loads(rp.read_text())
        try:  # rebuild the offline, rule-based summary so runs saved by older versions get current scoring
            rep["summary"] = synthesis.heuristic_summary(rep)
        except Exception:
            pass  # keep the saved summary
        j = {"id": run_id, "status": "done", "log": [], "report": rep, "dir": str(d), "error": None,
             "file": (rep.get("input") or {}).get("file")}
        JOBS[run_id] = j
        return j
    raise HTTPException(404, "Unknown run")


def _f(v, cast=float):
    if v in (None, "", "null"):
        return None
    try:
        return cast(v)
    except ValueError:
        raise HTTPException(422, f"Invalid number: {v!r}")


def _day(v: str, end: bool = False, field: str = "date"):
    """A YYYY-MM-DD (whole day) or ISO time from a form field, as an aware UTC datetime."""
    if not v:
        return None
    try:
        dt = datetime.fromisoformat(v.strip().replace("Z", "+00:00"))
    except ValueError:
        raise HTTPException(422, f"{field} must be a date like 2026-11-24")
    if len(v.strip()) == 10 and end:
        dt += timedelta(days=1)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _opts(detectors, lat, lon, radius_km, adsb, species, month, recorded_at, whisper_model, language,
          use_birdnet, gbif, claude, start_s, duration_s, enf_match=True, enf_from="", enf_to="") -> Options:
    rec = None
    if recorded_at:
        try:
            rec = datetime.fromisoformat(recorded_at.replace("Z", "+00:00"))
        except ValueError:
            raise HTTPException(422, "recorded_at must be ISO-8601, e.g. 2026-06-01T14:30:00Z")
        if rec.tzinfo is None:
            rec = rec.replace(tzinfo=timezone.utc)
    dets = tuple(d for d in detectors.split(",") if d in DETECTORS) or DETECTORS
    return Options(detectors=dets, lat=_f(lat), lon=_f(lon), radius_km=_f(radius_km) or 40.0, adsb=adsb,
                   recording_start=rec, species=[s.strip() for s in re.split(r"[,\n;]", species) if s.strip()],
                   month=_f(month, int), whisper_model=whisper_model or "base", language=language or None,
                   use_birdnet=use_birdnet, gbif=gbif, claude=claude, start_s=_f(start_s), duration_s=_f(duration_s),
                   enf_grid_match=enf_match, enf_from=_day(enf_from, field="enf_from"),
                   enf_to=_day(enf_to, end=True, field="enf_to"))


def _start_job(label: str, jdir: Path, runner) -> str:
    job = {"id": jdir.name, "status": "queued", "log": [], "report": None, "error": None, "dir": str(jdir),
           "started": time.time(), "file": label}
    JOBS[jdir.name] = job

    def say(m):
        job["log"].append({"t": round(time.time() - job["started"], 2), "msg": m})

    def work():
        say("Queued…")
        with _RUN_SLOT:
            job["status"] = "running"
            try:
                job["report"] = runner(say)
                job["status"] = "done"
            except Exception as e:
                job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"
                say(f"Failed: {job['error']}")

    threading.Thread(target=work, daemon=True).start()
    return jdir.name


def _new_run_dir() -> Path:
    jdir = RUNS / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6])
    jdir.mkdir(parents=True, exist_ok=True)
    return jdir


async def _save_upload(up: UploadFile, dest: Path):
    size = 0
    with open(dest, "wb") as fh:
        while chunk := await up.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1024 * 1024:
                raise HTTPException(413, f"Upload exceeds {MAX_UPLOAD_MB} MB")
            fh.write(chunk)
    if size == 0:
        raise HTTPException(400, "Uploaded file is empty")


# ------------------------------------------------------------------ pages / meta
@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC / "index.html").read_text()


@app.get("/api/health")
def health():
    return {"ok": True, "version": __version__}


@app.get("/api/capabilities")
def caps():
    from ..report import pdf_available

    return {**capabilities(), "allowed_extensions": sorted(ALLOWED_EXT), "max_upload_mb": MAX_UPLOAD_MB,
            "pdf": pdf_available()}


# ------------------------------------------------------------------ start analyses
@app.post("/api/analyze")
async def api_analyze(
    file: UploadFile = File(...), enf_reference: UploadFile | None = File(None),
    detectors: str = Form(",".join(DETECTORS)),
    lat: str = Form(""), lon: str = Form(""), radius_km: str = Form("40"),
    adsb: bool = Form(False), species: str = Form(""), month: str = Form(""),
    recorded_at: str = Form(""), whisper_model: str = Form("base"), language: str = Form(""),
    use_birdnet: bool = Form(True), gbif: bool = Form(True), claude: bool = Form(False), ai_backend: Provider = Form("claude"),
    verify_birds: bool = Form(False), local_translation: bool = Form(False), diarize: bool = Form(False), multilingual: bool = Form(False), enhance: bool = Form(False),
    lipreading: lips.Mode = Form("off"),
    start_s: str = Form(""), duration_s: str = Form(""),
    enf_match: bool = Form(True), enf_from: str = Form(""), enf_to: str = Form(""),
):
    name = file.filename or "upload.bin"
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(415, f"Unsupported file type '{ext or name}'. Allowed: {', '.join(sorted(ALLOWED_EXT))}")
    opts = _opts(detectors, lat, lon, radius_km, adsb, species, month, recorded_at, whisper_model, language,
                 use_birdnet, gbif, claude, start_s, duration_s, enf_match, enf_from, enf_to)
    opts.ai_backend = ai_backend
    opts.verify_birds = verify_birds
    opts.local_translation = local_translation
    opts.diarize = diarize
    opts.multilingual = multilingual
    opts.enhance = enhance
    opts.lipreading = lipreading
    jdir = _new_run_dir()
    src = jdir / ("input_" + re.sub(r"[^A-Za-z0-9._-]", "_", name)[:120])
    try:
        await _save_upload(file, src)
        if enf_reference is not None and enf_reference.filename:
            ref = jdir / "enf_reference.csv"
            await _save_upload(enf_reference, ref)
            opts.enf_reference_csv = str(ref)
    except HTTPException:
        import shutil

        shutil.rmtree(jdir, ignore_errors=True)
        raise
    rid = _start_job(name, jdir, lambda say: analyze(src, jdir, opts, progress=say,
                                                     source={"type": "file", "filename": name}))
    return {"run_id": rid, "job_id": rid}


@app.post("/api/analyze-url")
async def api_analyze_url(
    url: str = Form(...), enf_reference: UploadFile | None = File(None),
    detectors: str = Form(",".join(DETECTORS)),
    lat: str = Form(""), lon: str = Form(""), radius_km: str = Form("40"),
    adsb: bool = Form(False), species: str = Form(""), month: str = Form(""),
    recorded_at: str = Form(""), whisper_model: str = Form("base"), language: str = Form(""),
    use_birdnet: bool = Form(True), gbif: bool = Form(True), claude: bool = Form(False), ai_backend: Provider = Form("claude"),
    verify_birds: bool = Form(False), local_translation: bool = Form(False), diarize: bool = Form(False), multilingual: bool = Form(False), enhance: bool = Form(False),
    lipreading: lips.Mode = Form("off"),
    start_s: str = Form(""), duration_s: str = Form(""),
    enf_match: bool = Form(True), enf_from: str = Form(""), enf_to: str = Form(""),
):
    try:
        parsed = parse_instagram_url(url) if is_instagram_url(url) else parse_youtube_url(url)
    except YouTubeError as e:
        raise HTTPException(400, str(e))
    opts = _opts(detectors, lat, lon, radius_km, adsb, species, month, recorded_at, whisper_model, language,
                 use_birdnet, gbif, claude, start_s, duration_s, enf_match, enf_from, enf_to)
    opts.ai_backend = ai_backend
    opts.verify_birds = verify_birds
    opts.local_translation = local_translation
    opts.diarize = diarize
    opts.multilingual = multilingual
    opts.enhance = enhance
    opts.lipreading = lipreading
    jdir = _new_run_dir()
    if enf_reference is not None and enf_reference.filename:
        ref = jdir / "enf_reference.csv"
        await _save_upload(enf_reference, ref)
        opts.enf_reference_csv = str(ref)
    if "shortcode" in parsed:
        rid = _start_job(f"instagram:{parsed['shortcode']}", jdir,
                         lambda say: analyze_instagram(parsed["url"], jdir, opts, progress=say))
        return {"run_id": rid, "job_id": rid, "shortcode": parsed["shortcode"]}
    rid = _start_job(f"youtube:{parsed['video_id']}", jdir,
                     lambda say: analyze_url(parsed["url"], jdir, opts, progress=say))
    return {"run_id": rid, "job_id": rid, "video_id": parsed["video_id"]}


# ------------------------------------------------------------------ runs
_LIST_CACHE: dict[str, tuple[float, dict]] = {}


def _summarise(d: Path) -> dict | None:
    rp = d / "report.json"
    if not rp.exists():
        return None
    mt = rp.stat().st_mtime
    hit = _LIST_CACHE.get(str(d))
    if hit and hit[0] == mt:
        return hit[1]
    try:
        r = json.loads(rp.read_text())
    except Exception:
        return None
    src = r.get("source") or {}
    enf = (r.get("detectors") or {}).get("enf") or {}
    item = {"id": d.name, "title": src.get("title") or (r.get("input") or {}).get("file") or d.name,
            "source_type": src.get("type", "file"), "images": len((r.get("visuals") or {}).get("images") or []), "generated_at": r.get("generated_at"),
            "duration_s": (r.get("input") or {}).get("duration_s"),
            "grid": enf.get("nominal_frequency"), "headline": (r.get("summary") or {}).get("headline"),
            "mtime": mt}
    _LIST_CACHE[str(d)] = (mt, item)
    return item


@app.get("/api/runs")
def list_runs():
    items, seen = [], set()
    for base in (RUNS, RUNS / "web"):
        if not base.exists():
            continue
        for d in base.iterdir():
            if d.is_dir() and d.name not in seen and (it := _summarise(d)):
                seen.add(d.name)
                items.append(it)
    for j in JOBS.values():  # in-flight jobs without a report yet
        if j["status"] in ("queued", "running", "error") and j["id"] not in seen:
            items.append({"id": j["id"], "title": j.get("file"), "status": j["status"], "mtime": j.get("started", 0),
                          "source_type": "pending"})
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return items[:100]


@app.get("/api/runs/{run_id}/status")
def run_status(run_id: str):
    j = _job(run_id)
    return {"id": run_id, "status": j["status"], "log": j["log"], "error": j["error"], "file": j.get("file")}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    j = _job(run_id)
    return {k: j.get(k) for k in ("id", "status", "log", "report", "error", "file")}


@app.get("/api/runs/{run_id}/lip-video")
def lip_video(run_id: str):
    j = _job(run_id)
    if ((j.get("report") or {}).get("detectors", {}).get("lipreading") or {}).get("segments"):
        path = visuals.find_video(j["dir"])
        if path and not path.is_symlink():
            return FileResponse(path, headers={"X-Content-Type-Options": "nosniff"})
    raise HTTPException(404, "No video for lip review")


@app.get("/api/runs/{run_id}/audio")
def run_audio(run_id: str):
    """Browser-playable audio for the run (supports HTTP Range so the player can seek)."""
    j = _job(run_id)
    d = Path(j["dir"])
    name = ((j.get("report") or {}).get("input") or {}).get("playback")
    for cand in ([name] if name else []) + ["playback.mp3", "audio.wav"]:
        if cand and (d / cand).exists():
            return FileResponse(d / cand, media_type="audio/mpeg" if cand.endswith(".mp3") else "audio/wav",
                                headers={"Accept-Ranges": "bytes"})
    raise HTTPException(404, "No audio for this run")


@app.get("/api/runs/{run_id}/files/{name}")
def get_file(run_id: str, name: str):
    j = _job(run_id)
    if not FILE_RE.fullmatch(name):
        raise HTTPException(400, "bad file name")
    p = Path(j["dir"]) / name
    if not p.exists():
        raise HTTPException(404, "not found")
    return FileResponse(p)


def _report_name(j: dict, ext: str) -> str:
    rep = j.get("report") or {}
    title = (rep.get("source") or {}).get("title") or (rep.get("input") or {}).get("file") or j["id"]
    slug = re.sub(r"[^A-Za-z0-9]+", "-", str(title)).strip("-")[:60] or "report"
    return f"{slug}-geolocation-report.{ext}"


def _render_report(j: dict) -> Path:
    if not j.get("report"):
        raise HTTPException(409, "run not finished")
    from ..report import render_html

    return render_html(j["report"], j["dir"], Path(j["dir"]) / "report.html")


@app.get("/api/runs/{run_id}/report.html", response_class=HTMLResponse)
def html_report(run_id: str, download: bool = False):
    """Self-contained, printable HTML report (all images embedded). ?download=1 saves it as a file."""
    j = _job(run_id)
    p = _render_report(j)
    if download:
        return FileResponse(p, media_type="text/html", filename=_report_name(j, "html"))
    return HTMLResponse(p.read_text())


@app.get("/api/runs/{run_id}/report.pdf")
def pdf_report(run_id: str):
    """The same report as a PDF, printed by a local headless Chrome/Chromium/Edge."""
    from ..report import pdf_available, render_pdf

    j = _job(run_id)
    if not pdf_available():
        raise HTTPException(503, "PDF export needs Chrome, Chromium or Edge installed. Open the HTML report and use "
                                 "Print → Save as PDF instead.")
    html_path = _render_report(j)
    try:
        pdf = render_pdf(html_path, Path(j["dir"]) / "report.pdf")
    except RuntimeError as e:
        raise HTTPException(500, str(e))
    return FileResponse(pdf, media_type="application/pdf", filename=_report_name(j, "pdf"))


# ------------------------------------------------------------------ follow-up tools
class GbifReq(BaseModel):
    species: list[str]
    month: int | None = None


@app.post("/api/gbif")
def api_gbif(req: GbifReq):
    return gbif_mod.lookup_many(req.species, month=req.month)


class AdsbReq(BaseModel):
    lat: float
    lon: float
    radius_km: float = 40.0
    time: int | None = None
    run_id: str | None = None


@app.post("/api/adsb")
def api_adsb(req: AdsbReq):
    events, rec, job = [], None, None
    if req.run_id:
        job = _job(req.run_id)
        rep = job.get("report") or {}
        events = ((rep.get("detectors") or {}).get("aircraft") or {}).get("events", [])
        if (rep.get("input") or {}).get("recording_start"):
            rec = datetime.fromisoformat(rep["input"]["recording_start"])
    res = adsb_mod.analyze(events, req.lat, req.lon, req.radius_km, when=req.time, recording_start=rec)
    if job and job.get("report"):
        job["report"]["detectors"]["adsb"] = res
        job["report"]["summary"] = synthesis.heuristic_summary(job["report"])
        _persist(job)
    return res


@app.post("/api/runs/{run_id}/claude")
def api_claude(run_id: str, model: str | None = None, provider: Provider = "claude"):
    """Run (or re-run) Claude synthesis on a finished run; the answer is saved into report.json."""
    j = _job(run_id)
    if not j.get("report"):
        raise HTTPException(409, "run not finished")
    if provider == "claude" and not synthesis.claude_backend():
        res = {"status": "skipped",
               "reason": "No Claude backend: install the claude CLI or set ANTHROPIC_API_KEY."}
    else:
        try:
            res = synthesis.claude_synthesis(j["report"], model=model, **({"backend": provider} if provider != "claude" else {}))
        except Exception as e:
            res = {"status": "error", "error": str(e)}
    if res.get("status") == "ok":
        j["report"]["claude"] = res
        _persist(j)
    return res


@app.post("/api/runs/{run_id}/translate")
def api_translate(run_id: str, model: str | None = None, provider: Provider = "claude"):
    """Translate a non-English transcript to English, segment by segment; saved into report.json."""
    j = _job(run_id)
    if not j.get("report"):
        raise HTTPException(409, "run not finished")
    sp = (j["report"].get("detectors") or {}).get("speech") or {}
    if not synthesis.needs_translation(sp):
        raise HTTPException(409, "No non-English transcript to translate")
    try:
        res = synthesis.translate_segments(sp["segments"], sp.get("language"), model=model, **({"backend": provider} if provider != "claude" else {}))
    except Exception as e:
        res = {"status": "error", "error": str(e)}
    if res.get("status") == "ok":
        sp["translation"] = res
        _persist(j)
    return res


# ------------------------------------------------------------------ visuals (screengrabs / video frames)
MAX_IMAGE_MB = 40


def _vis_job(run_id: str) -> dict:
    j = _job(run_id)
    if not j.get("report"):
        raise HTTPException(409, "run not finished")
    return j


def _vis_save(j: dict) -> dict:
    if j["report"].get("claude"):
        j["report"]["claude"]["stale"] = True
    j["report"]["summary"] = synthesis.heuristic_summary(j["report"])
    _persist(j)
    return {"visuals": j["report"]["visuals"], "summary": j["report"]["summary"]}


async def _ingest_images(j: dict, files: list[UploadFile]) -> list[dict]:
    added = []
    tmp = visuals.tmpdir()
    try:
        for up in files:
            name = up.filename or "image"
            if Path(name).suffix.lower() not in visuals.IMAGE_EXT:
                raise HTTPException(415, f"'{name}' is not a supported image ({', '.join(sorted(visuals.IMAGE_EXT))})")
            dst = tmp / ("u" + re.sub(r"[^A-Za-z0-9._-]", "_", name)[-80:])
            data = await up.read()
            if not data:
                raise HTTPException(400, f"'{name}' is empty")
            if len(data) > MAX_IMAGE_MB * 1024 * 1024:
                raise HTTPException(413, f"'{name}' exceeds {MAX_IMAGE_MB} MB")
            dst.write_bytes(data)
            try:
                added.append(visuals.add_image(j["dir"], j["report"], dst, name, source="upload"))
            except Exception as e:
                raise HTTPException(400, f"Could not read image '{name}': {e}")
    finally:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
    return added


@app.post("/api/visual-runs")
async def api_visual_run(files: list[UploadFile] = File(...)):
    """Start an images-only run (no audio) from uploaded screengrabs."""
    jdir = _new_run_dir()
    first = files[0].filename if files else "images"
    rep = {"tool": "osint-analyzier", "version": __version__,
           "generated_at": datetime.now(timezone.utc).isoformat(),
           "source": {"type": "images", "filename": first},
           "input": {"file": f"{first}" + (f" (+{len(files) - 1} more)" if len(files) > 1 else ""), "duration_s": None,
                     "sample_rate": None, "metadata": {}, "playback": None},
           "options": {}, "detectors": {}, "spectrograms": {}, "timings": {}, "errors": {}}
    j = {"id": jdir.name, "status": "done", "log": [], "report": rep, "dir": str(jdir), "error": None, "file": first}
    try:
        await _ingest_images(j, files)
    except HTTPException:
        import shutil

        shutil.rmtree(jdir, ignore_errors=True)
        raise
    JOBS[jdir.name] = j
    _vis_save(j)
    return {"run_id": jdir.name}


@app.post("/api/runs/{run_id}/visuals/upload")
async def api_vis_upload(run_id: str, files: list[UploadFile] = File(...)):
    j = _vis_job(run_id)
    await _ingest_images(j, files)
    return _vis_save(j)


class FramesReq(BaseModel):
    every_s: float | None = None
    times: list[float] = []
    scene: float | None = None
    max_frames: int = 12


@app.post("/api/runs/{run_id}/visuals/frames")
def api_vis_frames(run_id: str, req: FramesReq):
    """Grab frames from the run's video (an uploaded video, or the YouTube video stream, downloaded on demand)."""
    j = _vis_job(run_id)
    if not (req.every_s or req.times or req.scene):
        raise HTTPException(422, "Give times, an interval (every_s) or a scene-change threshold")
    video = visuals.find_video(j["dir"])
    src = j["report"].get("source") or {}
    if video is None and src.get("type") == "youtube" and src.get("webpage_url"):
        try:
            video = download_video(src["webpage_url"], j["dir"])
        except YouTubeError as e:
            raise HTTPException(502, str(e))
    if video is None:
        raise HTTPException(409, "This run has no video to grab frames from. Upload screengrabs instead.")
    off = float((src.get("clip") or {}).get("start_s") or 0)  # audio times are relative to the clip start
    tmp = visuals.tmpdir()
    try:
        frames = visuals.extract_frames(video, tmp, every_s=req.every_s, times=[t + off for t in req.times],
                                        scene=req.scene, max_frames=req.max_frames, start_s=off,
                                        duration_s=(src.get("clip") or {}).get("duration_s"))
        if not frames:
            raise HTTPException(422, "No frames could be extracted (check the times are inside the video)")
        added = [visuals.add_image(j["dir"], j["report"], p, f"{Path(video).name} @ {t:.2f}s", source="frame",
                                   t=None if t != t else t - off) for t, p in frames]
    finally:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
    out = _vis_save(j)
    out["added"] = [x["id"] for x in added]
    return out


@app.delete("/api/runs/{run_id}/visuals/{image_id}")
def api_vis_delete(run_id: str, image_id: str):
    j = _vis_job(run_id)
    if not visuals.remove_image(j["dir"], j["report"], image_id):
        raise HTTPException(404, "no such image")
    return _vis_save(j)


@app.get("/api/runs/{run_id}/visuals/img/{name}")
def api_vis_image(run_id: str, name: str):
    j = _job(run_id)
    if not visuals.IMG_RE.fullmatch(name):
        raise HTTPException(400, "bad image name")
    p = Path(j["dir"]) / "visuals" / name
    if not p.exists():
        raise HTTPException(404, "not found")
    return FileResponse(p, media_type="image/jpeg")


@app.post("/api/runs/{run_id}/visuals/rank")
def rank_visuals(run_id: str):
    j = _vis_job(run_id)
    selected = visuals.rank_images(j["dir"], j["report"])
    return {**_vis_save(j), "selected": selected}


class VisAnalyzeReq(BaseModel):
    ids: list[str] = []
    note: str = ""


@app.post("/api/runs/{run_id}/visuals/analyze")
def api_vis_analyze(run_id: str, req: VisAnalyzeReq, model: str | None = None, provider: Provider = "claude"):
    """OCR + Claude vision clue extraction over the selected images."""
    j = _vis_job(run_id)
    try:
        res = visuals.vision_analysis(j["dir"], j["report"], ids=req.ids, note=req.note, model=model, **({"backend": provider} if provider != "claude" else {}))
    except Exception as e:
        res = {"status": "error", "error": str(e)}
    v = visuals.state(j["report"])
    if res.get("status") == "ok":
        if (res.get("place_guess") or {}).get("description"):
            visuals.locate_place(res)  # best effort: a pin for the map when Claude gave no coordinates
        v["analysis"] = res
        v.pop("osm", None)
        area, names = visuals.business_request(res)
        if area and names:  # where in that city the businesses on the signs are, straight into the report
            v["business"] = visuals.business_search(area, names, analysis=res, model=model, **({"backend": provider} if provider != "claude" else {}))
        else:
            v.pop("business", None)
    out = _vis_save(j)
    out["result"] = res
    return out


@app.post("/api/runs/{run_id}/visuals/locate")
def api_vis_locate(run_id: str):
    """Find coordinates for the vision place guess (runs analysed before Claude was asked for them)."""
    j = _vis_job(run_id)
    a = (visuals.state(j["report"]) or {}).get("analysis") or {}
    if a.get("status") != "ok" or not (a.get("place_guess") or {}).get("description"):
        raise HTTPException(409, "This run has no visual place guess to locate")
    (a["place_guess"] or {}).pop("coords", None)
    pg = visuals.locate_place(a)
    out = _vis_save(j)
    out["place_guess"] = pg
    return out


class BusinessReq(BaseModel):
    area: str
    names: list[str]


@app.post("/api/runs/{run_id}/visuals/businesses")
def api_vis_businesses(run_id: str, req: BusinessReq, model: str | None = None, provider: Provider = "claude"):
    """Ask Claude where in the assumed area the businesses seen together are (text only, no images)."""
    j = _vis_job(run_id)
    a = (visuals.state(j["report"]) or {}).get("analysis") or {}
    res = visuals.business_search(req.area, req.names, analysis=a if a.get("status") == "ok" else None, model=model, **({"backend": provider} if provider != "claude" else {}))
    visuals.state(j["report"])["business"] = res
    out = _vis_save(j)
    out["result"] = res
    return out


class BioReviewReq(BaseModel):
    dismissed: list[int] = []
    month: int | None = None


def _bio(j: dict) -> dict:
    if not j.get("report"):
        raise HTTPException(409, "run not finished")
    bio = (j["report"].get("detectors") or {}).get("bioacoustics") or {}
    if not ((bio.get("birdnet") or {}).get("detections") or bio.get("manual_species")):
        raise HTTPException(409, "No BirdNET detections or species for this run")
    return bio


@app.post("/api/runs/{run_id}/bio-review")
def api_bio_review(run_id: str, req: BioReviewReq):
    """Save which BirdNET detections the analyst dismissed and recompute the species range overlap."""
    j = _job(run_id)
    bio = _bio(j)
    if req.month is not None and not 1 <= req.month <= 12:
        raise HTTPException(422, "month must be 1-12")
    bio["review"] = bio_mod.review(bio, req.dismissed, month=req.month)
    if bio.get("judgement"):
        bio["judgement"]["stale"] = True  # based on the previous species list
    if j["report"].get("claude"):
        j["report"]["claude"]["stale"] = True
    j["report"]["summary"] = synthesis.heuristic_summary(j["report"])
    _persist(j)
    return {"review": bio["review"], "summary": j["report"]["summary"], "judgement": bio.get("judgement")}


@app.post("/api/runs/{run_id}/bio-judgement")
def api_bio_judgement(run_id: str, model: str | None = None, provider: Provider = "claude"):
    """Ask Claude where the kept species place the recording; saved into report.json."""
    j = _job(run_id)
    bio = _bio(j)
    if provider == "claude" and not synthesis.claude_backend():
        return {"status": "skipped", "reason": "No Claude backend: install the claude CLI or set ANTHROPIC_API_KEY."}
    try:
        res = synthesis.species_judgement(j["report"], model=model, **({"backend": provider} if provider != "claude" else {}))
    except Exception as e:
        res = {"status": "error", "error": str(e)}
    if res.get("status") == "ok":
        bio["judgement"] = res
        _persist(j)
    return res


def _persist(j: dict) -> None:
    try:
        (Path(j["dir"]) / "report.json").write_text(json.dumps(j["report"], indent=2, default=str))
        _LIST_CACHE.pop(str(j["dir"]), None)
    except OSError:
        pass


@app.post("/api/runs/{run_id}/enf-match")
def api_enf_match(run_id: str, start: str = Form(""), end: str = Form(""), grids: str = Form("")):
    """Search the GB/Nordic grid logs for this run's hum (downloads and caches the months needed)."""
    from ..pipeline import run_grid_match

    j = _job(run_id)
    rep = j.get("report") or {}
    if not ((rep.get("detectors") or {}).get("enf") or {}).get("track"):
        raise HTTPException(409, "No ENF track for this run")
    s_dt, e_dt = _day(start, field="start"), _day(end, end=True, field="end")
    if bool(s_dt) != bool(e_dt):
        raise HTTPException(422, "Give both a start and an end date, or neither")
    if s_dt and e_dt <= s_dt:
        raise HTTPException(422, "The end date must be after the start date")
    gl = [g for g in re.split(r"[,\s]+", grids) if g in enf_mod_grids.GRIDS] or None
    res = run_grid_match(rep, j["dir"], grids=gl, start=s_dt, end=e_dt)
    rep["detectors"]["enf"]["grid_match"] = res
    rep["summary"] = synthesis.heuristic_summary(rep)
    _persist(j)
    return {"grid_match": res, "summary": rep["summary"], "spectrograms": rep.get("spectrograms")}


@app.post("/api/runs/{run_id}/enf-reference")
async def api_enf_ref(run_id: str, file: UploadFile = File(...)):
    j = _job(run_id)
    tr = (((j.get("report") or {}).get("detectors") or {}).get("enf") or {}).get("track")
    if not tr:
        raise HTTPException(409, "No ENF track for this run")
    p = Path(j["dir"]) / "enf_reference.csv"
    p.write_bytes(await file.read())
    try:
        res = enf_mod.correlate_reference_csv(tr, p)
    except Exception as e:
        raise HTTPException(400, f"Could not parse reference CSV: {e}")
    j["report"]["detectors"]["enf"]["reference_correlation"] = res
    _persist(j)
    return res
