"""FastAPI backend for the local web UI."""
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
from ..detectors import enf as enf_mod
from ..detectors import gbif as gbif_mod
from ..pipeline import DETECTORS, Options, analyze, capabilities

STATIC = Path(__file__).parent / "static"
RUNS = Path(os.getenv("OSINT_ANALYZIER_RUNS", Path.cwd() / "runs" / "web"))
MAX_UPLOAD_MB = int(os.getenv("OSINT_ANALYZIER_MAX_MB", "2048"))

app = FastAPI(title="osint-analyzier", version=__version__)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
JOBS: dict[str, dict] = {}
_LOCK = threading.Lock()


def _job(job_id: str) -> dict:
    j = JOBS.get(job_id)
    if not j:
        rp = RUNS / job_id / "report.json"
        if rp.exists():  # survive server restarts
            j = {"id": job_id, "status": "done", "log": [], "report": json.loads(rp.read_text()), "dir": str(RUNS / job_id)}
            JOBS[job_id] = j
        else:
            raise HTTPException(404, "Unknown job")
    return j


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC / "index.html").read_text()


@app.get("/api/health")
def health():
    return {"ok": True, "version": __version__}


@app.get("/api/capabilities")
def caps():
    return capabilities()


def _f(v, cast=float):
    if v in (None, "", "null"):
        return None
    return cast(v)


@app.post("/api/analyze")
async def api_analyze(
    file: UploadFile = File(...),
    detectors: str = Form(",".join(DETECTORS)),
    lat: str = Form(""), lon: str = Form(""), radius_km: str = Form("40"),
    adsb: bool = Form(False), species: str = Form(""), month: str = Form(""),
    recorded_at: str = Form(""), whisper_model: str = Form("base"), language: str = Form(""),
    use_birdnet: bool = Form(True), gbif: bool = Form(True), claude: bool = Form(False),
):
    job_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    jdir = RUNS / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", file.filename or "upload.bin")[:120]
    src = jdir / f"input_{safe}"
    size = 0
    with open(src, "wb") as fh:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1024 * 1024:
                raise HTTPException(413, f"Upload exceeds {MAX_UPLOAD_MB} MB")
            fh.write(chunk)
    rec = None
    if recorded_at:
        rec = datetime.fromisoformat(recorded_at.replace("Z", "+00:00"))
        if rec.tzinfo is None:
            rec = rec.replace(tzinfo=timezone.utc)
    opts = Options(detectors=tuple(d for d in detectors.split(",") if d), lat=_f(lat), lon=_f(lon),
                   radius_km=_f(radius_km) or 40.0, adsb=adsb, recording_start=rec,
                   species=[s.strip() for s in re.split(r"[,\n;]", species) if s.strip()], month=_f(month, int),
                   whisper_model=whisper_model or "base", language=language or None, use_birdnet=use_birdnet,
                   gbif=gbif, claude=claude)
    job = {"id": job_id, "status": "running", "log": [], "report": None, "error": None, "dir": str(jdir),
           "started": time.time(), "file": file.filename}
    JOBS[job_id] = job

    def work():
        try:
            job["report"] = analyze(src, jdir, opts, progress=lambda m: job["log"].append(
                {"t": round(time.time() - job["started"], 2), "msg": m}))
            job["status"] = "done"
        except Exception as e:
            job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"

    threading.Thread(target=work, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/jobs")
def list_jobs():
    out = []
    if RUNS.exists():
        for p in sorted(RUNS.iterdir(), reverse=True)[:50]:
            if (p / "report.json").exists() or p.name in JOBS:
                j = JOBS.get(p.name, {})
                out.append({"id": p.name, "status": j.get("status", "done"), "file": j.get("file")})
    return out


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    j = _job(job_id)
    return {k: j.get(k) for k in ("id", "status", "log", "report", "error", "file")}


@app.get("/api/jobs/{job_id}/files/{name}")
def get_file(job_id: str, name: str):
    j = _job(job_id)
    if "/" in name or ".." in name or not re.fullmatch(r"[A-Za-z0-9._-]+\.(png|json|wav|html)", name):
        raise HTTPException(400, "bad file name")
    p = Path(j["dir"]) / name
    if not p.exists():
        raise HTTPException(404, "not found")
    return FileResponse(p)


@app.get("/api/jobs/{job_id}/report.html", response_class=HTMLResponse)
def html_report(job_id: str):
    j = _job(job_id)
    if not j.get("report"):
        raise HTTPException(409, "job not finished")
    from ..report import render_html

    dst = render_html(j["report"], j["dir"], Path(j["dir"]) / "report.html")
    return dst.read_text()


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
    job_id: str | None = None


@app.post("/api/adsb")
def api_adsb(req: AdsbReq):
    events, rec = [], None
    if req.job_id:
        rep = _job(req.job_id).get("report") or {}
        events = ((rep.get("detectors") or {}).get("aircraft") or {}).get("events", [])
        if (rep.get("input") or {}).get("recording_start"):
            rec = datetime.fromisoformat(rep["input"]["recording_start"])
    res = adsb_mod.analyze(events, req.lat, req.lon, req.radius_km, when=req.time, recording_start=rec)
    if req.job_id and _job(req.job_id).get("report"):
        _job(req.job_id)["report"]["detectors"]["adsb"] = res
    return res


@app.post("/api/jobs/{job_id}/claude")
def api_claude(job_id: str, model: str | None = None):
    j = _job(job_id)
    if not j.get("report"):
        raise HTTPException(409, "job not finished")
    if not synthesis.claude_backend():
        return JSONResponse({"status": "skipped", "reason": "Set ANTHROPIC_API_KEY (or OSINT_ALLOW_CLAUDE_CLI=1)."})
    try:
        res = synthesis.claude_synthesis(j["report"], model=model)
    except Exception as e:
        res = {"status": "error", "error": str(e)}
    j["report"]["claude"] = res
    return res


@app.post("/api/jobs/{job_id}/enf-reference")
async def api_enf_ref(job_id: str, file: UploadFile = File(...)):
    j = _job(job_id)
    tr = (((j.get("report") or {}).get("detectors") or {}).get("enf") or {}).get("track")
    if not tr:
        raise HTTPException(409, "No ENF track for this job")
    p = Path(j["dir"]) / "enf_reference.csv"
    p.write_bytes(await file.read())
    try:
        res = enf_mod.correlate_reference_csv(tr, p)
    except Exception as e:
        raise HTTPException(400, f"Could not parse reference CSV: {e}")
    j["report"]["detectors"]["enf"]["reference_correlation"] = res
    return res
