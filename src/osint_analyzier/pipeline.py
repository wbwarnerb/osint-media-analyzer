"""End-to-end analysis pipeline."""
from __future__ import annotations

import json
import os
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Callable

import numpy as np

from . import providers, __version__, audio, spectrogram, synthesis, youtube
from .detectors import lipreading as lips
from .detectors import context, listening, soundscape, adsb, aircraft, bioacoustics, enf, enf_match, speech, tones

DETECTORS = ("enf", "bioacoustics", "speech", "aircraft", "tones", "environment", "continuity", "references", "context")


@dataclass
class Options:
    sr: int = audio.DEFAULT_SR
    detectors: tuple[str, ...] = DETECTORS
    lat: float | None = None
    lon: float | None = None
    radius_km: float = 40.0
    adsb: bool = False
    adsb_time: int | None = None           # unix seconds for historical OpenSky lookups
    recording_start: datetime | None = None
    species: list[str] = field(default_factory=list)
    month: int | None = None
    use_birdnet: bool = True
    gbif: bool = True
    whisper_model: str = "base"
    language: str | None = None
    allow_model_download: bool = True
    enf_reference_csv: str | None = None
    enf_grid_match: bool = True            # search public grid logs (GB, Nordic) for when/where the hum matches
    enf_grids: list[str] = field(default_factory=list)   # empty = every grid with a matching nominal frequency
    enf_from: datetime | None = None       # search window; default comes from the recording/upload date
    enf_to: datetime | None = None
    verify_birds: bool = False
    local_translation: bool = False
    diarize: bool = False
    multilingual: bool = False
    enhance: bool = False
    lipreading: lips.Mode = "off"
    ai_backend: providers.Provider = "claude"
    claude: bool = False
    claude_model: str | None = None
    spectrograms: bool = True
    start_s: float | None = None           # analyse only a slice of the media
    duration_s: float | None = None


def _run(name, fn, timings, errors):
    t0 = time.time()
    try:
        return fn()
    except Exception as e:  # never let one detector break the run
        errors[name] = f"{type(e).__name__}: {e}"
        return {"status": "error", "error": str(e), "trace": traceback.format_exc(limit=3)}
    finally:
        timings[name] = round(time.time() - t0, 3)


def analyze_url(url: str, out_dir: str | Path, opts: Options | None = None,
                progress: Callable[[str], None] | None = None) -> dict:
    """Download a YouTube video's audio stream, then run the normal pipeline on it."""
    opts = opts or Options()
    out_dir = Path(out_dir)
    path, meta = youtube.download_audio(url, out_dir, progress=progress)
    meta["note"] = "Metadata supplied by YouTube. It is NOT derived from the audio analysis."
    if opts.start_s or opts.duration_s:
        meta["clip"] = {"start_s": opts.start_s or 0, "duration_s": opts.duration_s}
    return analyze(path, out_dir, opts, progress=progress, source=meta)


def media_only_report(source: dict, label: str, note: str | None = None) -> dict:
    """Skeleton report for a run with no analysable audio (images, or a silent video)."""
    rep = {"tool": "osint-analyzier", "version": __version__,
           "generated_at": datetime.now(timezone.utc).isoformat(), "source": source,
           "input": {"file": label, "duration_s": None, "sample_rate": None, "metadata": {}, "playback": None},
           "options": {}, "detectors": {}, "spectrograms": {}, "timings": {}, "errors": {}}
    if note:
        rep["errors"]["audio"] = note
    return rep


def analyze_instagram(url: str, out_dir: str | Path, opts: Options | None = None,
                      progress: Callable[[str], None] | None = None) -> dict:
    """Fetch an Instagram post. A video goes through the normal audio pipeline; photos (and carousel stills)
    are added to Visuals. A post with only photos becomes an images-only run."""
    from . import instagram, visuals

    opts = opts or Options()
    out_dir = Path(out_dir)
    say = progress or (lambda m: None)
    got = instagram.fetch(url, out_dir, progress=say)
    meta = got["meta"]
    if got["video"] is not None:
        if opts.start_s or opts.duration_s:
            meta["clip"] = {"start_s": opts.start_s or 0, "duration_s": opts.duration_s}
        try:
            report = analyze(got["video"], out_dir, opts, progress=say, source=meta)
        except audio.AudioError as e:
            say("The video has no usable audio track; keeping it for frame grabs")
            why = "it has no audio track" if "does not contain any stream" in str(e) or "empty" in str(e) else str(e)[:160]
            report = media_only_report(meta, meta.get("title") or "Instagram video",
                                       f"The Instagram video could not be analysed for sound: {why}. "
                                       "Use Grab frames in the Visuals tab to geolocate it visually.")
    else:
        report = media_only_report(meta, meta.get("title") or "Instagram photos")
    for n, p in enumerate(got["images"], 1):
        try:
            visuals.add_image(out_dir, report, p, f"Instagram image {n}", source="instagram")
        except Exception as e:  # a broken still shouldn't sink the run
            say(f"Instagram image {n} could not be read: {type(e).__name__}")
    import shutil

    shutil.rmtree(out_dir / "_ig_images", ignore_errors=True)
    if got["images"] or not report.get("summary"):
        report.setdefault("visuals", {}).setdefault("images", [])
        report["summary"] = synthesis.heuristic_summary(report)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    say("Done")
    return report


def analyze(src: str | Path, out_dir: str | Path, opts: Options | None = None,
            progress: Callable[[str], None] | None = None, source: dict | None = None) -> dict:
    opts = opts or Options()
    src, out_dir = Path(src), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    say = progress or (lambda m: None)
    timings, errors = {}, {}

    meta = audio.ffprobe_metadata(src)
    if opts.lipreading != "off" and meta.get("has_video") and meta.get("audio_streams") == 0:
        source = source or {"type": "file", "filename": src.name.removeprefix("input_")}
        start = opts.start_s or 0
        if start or opts.duration_s:
            source["clip"] = {"start_s": start, "duration_s": opts.duration_s}
        duration = max(0, meta["duration"] - start) if meta.get("duration") else opts.duration_s
        if opts.duration_s and duration is not None:
            duration = min(duration, opts.duration_s)
        report = media_only_report(source, source.get("title") or source.get("filename") or src.name)
        report["input"].update(metadata=meta, duration_s=duration)
        report["options"] = {"lipreading": opts.lipreading, "ai_backend": opts.ai_backend}
        say("Reading visible speech without audio")
        report["detectors"]["lipreading"] = _run(
            "lipreading", lambda: lips.analyze(src, meta, opts, {}), report["timings"], report["errors"])
        return _finish(report, opts, out_dir, say)
    say("Extracting audio (ffmpeg → mono WAV)")
    clip = audio.prepare(src, out_dir, sr=opts.sr, start_s=opts.start_s, duration_s=opts.duration_s)
    say("Encoding browser playback copy")
    playback = audio.make_playback(clip.path, out_dir)
    source = source or {"type": "file", "filename": src.name.removeprefix("input_")}
    if source.get("type") == "file" and (opts.start_s or opts.duration_s):
        source["clip"] = {"start_s": opts.start_s or 0, "duration_s": opts.duration_s}
    y, sr = clip.samples, clip.sr
    rec_start = opts.recording_start
    if rec_start is None and meta.get("creation_time"):
        try:
            rec_start = datetime.fromisoformat(str(meta["creation_time"]).replace("Z", "+00:00"))
        except ValueError:
            pass
    if rec_start:
        if rec_start.tzinfo is None:
            rec_start = rec_start.replace(tzinfo=timezone.utc)
        rec_start += timedelta(seconds=opts.start_s or 0)
    month = opts.month or (rec_start.month if rec_start else None)

    report: dict = {
        "tool": "osint-analyzier", "version": __version__,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "input": {"file": source.get("title") or source.get("filename") or src.name,
                  "duration_s": round(clip.duration, 3), "sample_rate": sr,
                  "metadata": meta, "recording_start": rec_start.isoformat() if rec_start else None,
                  "playback": playback.name},
        "options": {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in opts.__dict__.items()},
        "detectors": {}, "spectrograms": {}, "timings": timings, "errors": errors,
    }
    d = report["detectors"]
    rms = float(np.sqrt(np.mean(y ** 2))) if y.size else 0.0
    report["input"]["rms_dbfs"] = round(20 * np.log10(rms + 1e-12), 2)

    if "enf" in opts.detectors:
        say("ENF mains-hum analysis")
        d["enf"] = _run("enf", lambda: enf.analyze(y, sr), timings, errors)
        tr = (d["enf"] or {}).get("track")
        if tr and d["enf"].get("nominal_frequency") and os.getenv("OSINT_ENF_REFERENCES"):
            d["enf"]["library"] = _run("enf_library", lambda: enf.compare_library(
                tr, os.environ["OSINT_ENF_REFERENCES"]), timings, errors)
        if tr and opts.enf_reference_csv:
            d["enf"]["reference_correlation"] = _run(
                "enf_reference", lambda: enf.correlate_reference_csv(tr, opts.enf_reference_csv), timings, errors)
    if "aircraft" in opts.detectors:
        say("Aircraft Doppler analysis")
        d["aircraft"] = _run("aircraft", lambda: aircraft.analyze(y, sr), timings, errors)
        if opts.adsb and opts.lat is not None and opts.lon is not None:
            say("Querying open ADS-B feeds")
            evs = (d["aircraft"] or {}).get("events", [])
            d["adsb"] = _run("adsb", lambda: adsb.analyze(evs, opts.lat, opts.lon, opts.radius_km,
                                                          when=opts.adsb_time, recording_start=rec_start),
                             timings, errors)
    if "tones" in opts.detectors:
        say("Sirens & phone tones")
        d["tones"] = _run("tones", lambda: tones.analyze(y, sr), timings, errors)
    if "bioacoustics" in opts.detectors:
        say("Bioacoustics (BirdNET / GBIF)")
        d["bioacoustics"] = _run("bioacoustics", lambda: bioacoustics.analyze(
            y, sr, clip.path, lat=opts.lat if opts.verify_birds else None,
            lon=opts.lon if opts.verify_birds else None, date=rec_start, species=opts.species, month=month,
            use_birdnet=opts.use_birdnet, gbif_lookup=opts.gbif), timings, errors)
    if "speech" in opts.detectors:
        say("Speech / language analysis")
        d["speech"] = _run("speech", lambda: speech.analyze(clip.path, model_size=opts.whisper_model,
                                                            language=opts.language,
                                                            allow_download=opts.allow_model_download,
                                                            local_translation=opts.local_translation,
                                                            diarize=opts.diarize, multilingual=opts.multilingual),
                           timings, errors)
    if opts.lipreading != "off":
        say("Analysing visible speech locally")
        def read_lips():
            video = src if meta.get("has_video") else None
            video_meta = meta
            if source.get("type") == "youtube":
                skipped = lips.preflight(opts, d.get("speech", {}))
                if skipped:
                    return skipped
                video = youtube.download_video(source["webpage_url"], out_dir, progress=say)
                video_meta = audio.ffprobe_metadata(video)
            return lips.analyze(video, video_meta, opts, d.get("speech", {}), y, sr)
        d["lipreading"] = _run("lipreading", read_lips, timings, errors)
    if opts.enhance:
        say("Preparing independent audio tracks")
        channels = next((s.get("channels", 1) for s in meta.get("streams", []) if s.get("codec_type") == "audio"), 1)
        tracks = _run("tracks", lambda: listening.channels(src, out_dir, opts.start_s, clip.duration, channels), timings, errors)
        if "enhanced" in tracks:
            report["input"]["tracks"] = tracks
            if "speech" in d:
                d["speech_retry"] = _run("speech_retry", lambda: speech.analyze(
                    out_dir / tracks["enhanced"], model_size=opts.whisper_model, language=opts.language,
                    allow_download=opts.allow_model_download), timings, errors)
    if "environment" in opts.detectors:
        say("Environmental sounds (YAMNet)")
        d["environment"] = _run("environment", lambda: soundscape.classify(y, sr), timings, errors)
    if "references" in opts.detectors and os.getenv("OSINT_SOUND_LIBRARY"):
        d["references"] = _run("references", lambda: soundscape.references(y, sr, os.environ["OSINT_SOUND_LIBRARY"]), timings, errors)
    if "continuity" in opts.detectors:
        d["continuity"] = _run("continuity", lambda: soundscape.continuity(
            y, sr, meta, d.get("enf", {}).get("track")), timings, errors)

    if "context" in opts.detectors:
        if rec_start and opts.lat is not None and opts.lon is not None:
            d["context"] = _run("context", lambda: context.verify(
                opts.lat, opts.lon, rec_start, d.get("environment", {}).get("events", [])), timings, errors)
        video = next((s for s in meta.get("streams", []) if s.get("codec_type") == "video"), None)
        if video:
            d["flicker"] = _run("flicker", lambda: context.flicker(
                src, video, opts.start_s, clip.duration, d.get("enf", {}).get("nominal_frequency")), timings, errors)

    if opts.spectrograms:
        say("Rendering spectrograms")
        markers = (d.get("aircraft") or {}).get("events") or []
        report["spectrograms"] = _run("spectrograms", lambda: spectrogram.render_all(y, sr, out_dir, markers),
                                      timings, errors)
        tr = (d.get("enf") or {}).get("track")
        if tr and isinstance(report["spectrograms"], dict) and "status" not in report["spectrograms"]:
            m = spectrogram.render_enf_track(tr["times"], tr["freqs"], tr["nominal"], out_dir / "enf_track.png")
            if m:
                report["spectrograms"]["enf_track"] = m

    if (d.get("enf") or {}).get("track") and opts.enf_grid_match:
        say("Matching the hum against grid frequency logs")
        d["enf"]["grid_match"] = _run("enf_grid_match", lambda: run_grid_match(
            report, out_dir, grids=opts.enf_grids or None, start=opts.enf_from, end=opts.enf_to,
            progress=say, allow_download=opts.allow_model_download), timings, errors)

    return _finish(report, opts, out_dir, say)


def _finish(report, opts, out_dir, say):
    timings, errors = report["timings"], report["errors"]
    say("Synthesising")
    report["summary"] = synthesis.heuristic_summary(report)
    if opts.claude:
        say(f"{opts.ai_backend} synthesis")
        report["claude"] = _run("claude", lambda: synthesis.claude_synthesis(report, model=opts.claude_model, backend=None if opts.ai_backend == "claude" else opts.ai_backend),
                                timings, errors)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    say("Done")
    return report


def run_grid_match(report: dict, out_dir: str | Path, grids=None, start=None, end=None, progress=None,
                   allow_download: bool = True) -> dict:
    """Search GB/Nordic grid logs for the run's ENF track and draw the best overlay (enf_match.png)."""
    res = enf_match.match(report, grids=grids, start=start, end=end, progress=progress, allow_download=allow_download)
    top = next((g for g in res.get("grids") or [] if g.get("overlay")), None)
    specs = report.get("spectrograms")
    if top and res.get("status") in ("match", "possible") and isinstance(specs, dict):
        b = top["best"]
        m = spectrogram.render_enf_match(top["overlay"], f"{top['grid_name']} from {b['start_utc'][:19].replace('T', ' ')} UTC",
                                         Path(out_dir) / "enf_match.png")
        if m:
            specs["enf_match"] = m
    elif isinstance(specs, dict):
        specs.pop("enf_match", None)
        (Path(out_dir) / "enf_match.png").unlink(missing_ok=True)
    return res


def capabilities() -> dict:
    return {
        "lipreading": lips.available(),
        "yt_dlp": youtube.ytdlp_status(),
        "instagram_cookies": __import__("osint_analyzier.instagram", fromlist=["x"]).cookies_mode(),
        "ffmpeg": bool(audio.ffmpeg_path()),
        "yamnet": (soundscape.model_dir() / "saved_model.pb").exists(),
        "birdnet": bioacoustics.birdnet_available(),
        "speech_backend": speech.backend_available(),
        "claude_backend": synthesis.claude_backend(),
        "claude": synthesis.claude_info(),
        "providers": {"claude": synthesis.claude_info(), **providers.available()},
        "detectors": list(DETECTORS),
        "enf_grids": {k: {"name": v["name"], "nominal": v["nominal"], "covers": v["covers"], "lag": v["lag"]}
                      for k, v in enf_match.enf_grids.GRIDS.items()},
    }
