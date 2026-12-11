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
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import __version__, synthesis
from ..detectors import adsb as adsb_mod
from ..detectors import bioacoustics as bio_mod
from ..detectors import enf as enf_mod
from ..detectors import gbif as gbif_mod
from ..pipeline import DETECTORS, Options, analyze, analyze_url, capabilities
from ..youtube import YouTubeError, parse_youtube_url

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


def _opts(detectors, lat, lon, radius_km, adsb, species, month, recorded_at, whisper_model, language,
          use_birdnet, gbif, claude, start_s, duration_s) -> Options:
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
                   use_birdnet=use_birdnet, gbif=gbif, claude=claude, start_s=_f(start_s), duration_s=_f(duration_s))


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
    return {**capabilities(), "allowed_extensions": sorted(ALLOWED_EXT), "max_upload_mb": MAX_UPLOAD_MB}


# ------------------------------------------------------------------ start analyses
@app.post("/api/analyze")
async def api_analyze(
    file: UploadFile = File(...), enf_reference: UploadFile | None = File(None),
    detectors: str = Form(",".join(DETECTORS)),
    lat: str = Form(""), lon: str = Form(""), radius_km: str = Form("40"),
    adsb: bool = Form(False), species: str = Form(""), month: str = Form(""),
    recorded_at: str = Form(""), whisper_model: str = Form("base"), language: str = Form(""),
    use_birdnet: bool = Form(True), gbif: bool = Form(True), claude: bool = Form(False),
    start_s: str = Form(""), duration_s: str = Form(""),
):
    name = file.filename or "upload.bin"
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(415, f"Unsupported file type '{ext or name}'. Allowed: {', '.join(sorted(ALLOWED_EXT))}")
    opts = _opts(detectors, lat, lon, radius_km, adsb, species, month, recorded_at, whisper_model, language,
                 use_birdnet, gbif, claude, start_s, duration_s)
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
    use_birdnet: bool = Form(True), gbif: bool = Form(True), claude: bool = Form(False),
    start_s: str = Form(""), duration_s: str = Form(""),
):
    try:
        parsed = parse_youtube_url(url)
    except YouTubeError as e:
        raise HTTPException(400, str(e))
    opts = _opts(detectors, lat, lon, radius_km, adsb, species, month, recorded_at, whisper_model, language,
                 use_birdnet, gbif, claude, start_s, duration_s)
    jdir = _new_run_dir()
    if enf_reference is not None and enf_reference.filename:
        ref = jdir / "enf_reference.csv"
        await _save_upload(enf_reference, ref)
        opts.enf_reference_csv = str(ref)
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
            "source_type": src.get("type", "file"), "generated_at": r.get("generated_at"),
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


@app.get("/api/runs/{run_id}/report.html", response_class=HTMLResponse)
def html_report(run_id: str):
    j = _job(run_id)
    if not j.get("report"):
        raise HTTPException(409, "run not finished")
    from ..report import render_html

    return render_html(j["report"], j["dir"], Path(j["dir"]) / "report.html").read_text()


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
        _persist(job)
    return res


@app.post("/api/runs/{run_id}/claude")
def api_claude(run_id: str, model: str | None = None):
    """Run (or re-run) Claude synthesis on a finished run; the answer is saved into report.json."""
    j = _job(run_id)
    if not j.get("report"):
        raise HTTPException(409, "run not finished")
    if not synthesis.claude_backend():
        res = {"status": "skipped",
               "reason": "No Claude backend: install the claude CLI or set ANTHROPIC_API_KEY."}
    else:
        try:
            res = synthesis.claude_synthesis(j["report"], model=model)
        except Exception as e:
            res = {"status": "error", "error": str(e)}
    j["report"]["claude"] = res
    if res.get("status") == "ok":
        _persist(j)
    return res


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
    j["report"]["summary"] = synthesis.heuristic_summary(j["report"])
    _persist(j)
    return {"review": bio["review"], "summary": j["report"]["summary"], "judgement": bio.get("judgement")}


@app.post("/api/runs/{run_id}/bio-judgement")
def api_bio_judgement(run_id: str, model: str | None = None):
    """Ask Claude where the kept species place the recording; saved into report.json."""
    j = _job(run_id)
    bio = _bio(j)
    if not synthesis.claude_backend():
        return {"status": "skipped", "reason": "No Claude backend: install the claude CLI or set ANTHROPIC_API_KEY."}
    try:
        res = synthesis.species_judgement(j["report"], model=model)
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
