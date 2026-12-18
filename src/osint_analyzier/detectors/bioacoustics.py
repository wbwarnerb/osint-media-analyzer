"""Detector 2: bioacoustics (BirdNET species + GBIF range lookup).

BirdNET (via `birdnetlib`) is optional because it pulls in TensorFlow / TFLite.
When it is not installed, a spectral bird-band activity detector still runs so the
pipeline never crashes, and manually supplied species can still be range-checked on GBIF.
"""
from __future__ import annotations

import importlib.util
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.signal import stft

from . import gbif

# BirdNET also labels non-animal sounds. They carry the label in both name fields ("Gun_Gun").
# They are kept in the detection list (a siren or gunfire can still be a clue) but never treated as species.
SOUND_EVENT_LABELS = {"Dog", "Engine", "Environmental", "Fireworks", "Gun", "Human non-vocal", "Human vocal",
                      "Human whistle", "Noise", "Power tools", "Siren"}


def is_sound_event(det: dict) -> bool:
    sci, common = (det.get("scientific_name") or "").strip(), (det.get("common_name") or "").strip()
    return sci in SOUND_EVENT_LABELS or (bool(sci) and sci == common)


def summarize_species(dets: list[dict]) -> list[dict]:
    """Group detections by species: hit count, best confidence, and the times heard."""
    species = {}
    for d in dets:
        s = species.setdefault(d["scientific_name"], {"scientific_name": d["scientific_name"],
                                                      "common_name": d["common_name"], "detections": 0,
                                                      "max_confidence": 0.0, "times": []})
        s["detections"] += 1
        s["max_confidence"] = max(s["max_confidence"], d["confidence"])
        s["times"].append(d.get("start"))
    return sorted(species.values(), key=lambda s: -s["max_confidence"])


INSTALL_HINT = ("BirdNET is optional. Enable it with:  uv pip install -e '.[birdnet]'  "
                "(macOS: installs tensorflow; Linux: tflite-runtime). Model weights ship with birdnetlib.")


def birdnet_available() -> bool:
    return importlib.util.find_spec("birdnetlib") is not None


def run_birdnet(wav_path: str | Path, lat=None, lon=None, date: datetime | None = None,
                min_conf=0.25) -> dict:
    from birdnetlib import Recording  # type: ignore
    from birdnetlib.analyzer import Analyzer  # type: ignore

    analyzer = Analyzer()
    kw = {"min_conf": min_conf}
    if lat is not None and lon is not None:
        kw.update(lat=lat, lon=lon)
    if date is not None:
        kw["date"] = date
    rec = Recording(analyzer, str(wav_path), **kw)
    rec.analyze()
    dets = [{"common_name": d.get("common_name"), "scientific_name": d.get("scientific_name"),
             "start": d.get("start_time"), "end": d.get("end_time"),
             "confidence": round(float(d.get("confidence", 0)), 3)} for d in rec.detections]
    for d in dets:
        d["kind"] = "sound_event" if is_sound_event(d) else "species"
    return {"detections": dets,
            "species": summarize_species([d for d in dets if d["kind"] == "species"]),
            "sound_events": summarize_species([d for d in dets if d["kind"] == "sound_event"])}


def bird_band_activity(y, sr, fmin=1500.0, fmax=10000.0) -> dict:
    """Fallback: tonal energy in the bird band (chirps/whistles) over time."""
    fmax = min(fmax, sr / 2 - 100)
    if fmax <= fmin + 200:
        return {"available": False, "note": f"Sample rate {sr} Hz too low for bird-band analysis"}
    nper = 512 if sr <= 24000 else 1024
    f, t, z = stft(y, fs=sr, nperseg=nper, noverlap=nper // 2)
    p = np.abs(z) ** 2
    band = (f >= fmin) & (f <= fmax)
    low = (f >= 100) & (f < fmin)
    pb = p[band]
    band_db = 10 * np.log10(pb.mean(axis=0) + 1e-20)
    low_db = 10 * np.log10(p[low].mean(axis=0) + 1e-20) if low.any() else np.zeros_like(band_db)
    tonality = pb.max(axis=0) / (pb.mean(axis=0) + 1e-20)  # spectral peakiness
    floor = np.percentile(band_db, 30)
    active = (band_db > floor + 6) & (tonality > 8) & (band_db > low_db - 20)
    dt = t[1] - t[0] if len(t) > 1 else 0.0
    segs, start = [], None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        if (not a or i == len(active) - 1) and start is not None:
            end = i if not a else i + 1
            if (end - start) * dt >= 0.05:
                pk = f[band][np.argmax(pb[:, start:end].sum(axis=1))]
                segs.append({"start": round(float(t[start]), 2), "end": round(float(t[min(end, len(t) - 1)]), 2),
                             "peak_hz": round(float(pk), 1)})
            start = None
    ratio = float(active.mean()) if active.size else 0.0
    peaks = [s["peak_hz"] for s in segs]
    return {
        "available": True,
        "activity_ratio": round(ratio, 4),
        "events": len(segs),
        "segments": segs[:200],
        "peak_hz_median": round(float(np.median(peaks)), 1) if peaks else None,
        "likely_birdsong": bool(len(segs) >= 5 and ratio > 0.01),
    }


def analyze(y, sr, wav_path, lat=None, lon=None, date=None, species=None, month=None,
            use_birdnet=True, gbif_lookup=True, min_conf=0.25) -> dict:
    out = {"status": "ok", "location_filtered": lat is not None and lon is not None, "birdnet": {"available": birdnet_available()}, "fallback": None,
           "species": [], "gbif": None}
    if use_birdnet and birdnet_available():
        try:
            bn = run_birdnet(wav_path, lat=lat, lon=lon, date=date, min_conf=min_conf)
            out["birdnet"].update(status="ok", **bn)
            out["species"] = [s["scientific_name"] for s in bn["species"]]
        except Exception as e:
            out["birdnet"].update(status="error", error=str(e))
    else:
        out["birdnet"]["status"] = "not_installed" if not birdnet_available() else "disabled"
        out["birdnet"]["install_hint"] = INSTALL_HINT
    out["fallback"] = bird_band_activity(y, sr)
    manual = [s for s in (species or []) if s]
    names = list(dict.fromkeys(out["species"] + manual))
    out["manual_species"] = manual
    if names and gbif_lookup:
        weights = {s["scientific_name"]: s["max_confidence"] * (1 if s["detections"] > 1 else .55) for s in out["birdnet"].get("species", [])}
        try:
            out["gbif"] = gbif.lookup_many(names, month=month, weights=weights)
        except Exception as e:
            out["gbif"] = {"error": str(e)}
    out["interpretation"] = _interpretation(out, names, gbif_lookup)
    return out


def _interpretation(out: dict, names: list[str], gbif_lookup: bool) -> str:
    bn = out["birdnet"]
    bn_species = bn.get("species") or []
    gb = out["gbif"] or {}
    if gb.get("combined_countries"):
        top = ", ".join(c["country"] for c in gb["combined_countries"][:6])
        return f"Species occurrence (GBIF) overlaps most in: {top}."
    if names:
        heard = ", ".join(s["common_name"] or s["scientific_name"] for s in bn_species[:5]) or ", ".join(names[:5])
        if not gbif_lookup:
            why = "GBIF range lookup was off for this run (turn on GBIF to map where these species occur)."
        elif gb.get("error"):
            why = f"GBIF range lookup failed: {gb['error']}"
        else:
            why = "GBIF returned no range data for them."
        return f"Species identified: {heard}. {why}"
    birdsong = out["fallback"].get("likely_birdsong")
    status = bn.get("status")
    if status == "ok":
        return ("BirdNET found no species above the confidence threshold, though there is bird-like tonal "
                "activity; pass --species if you can identify it by ear." if birdsong
                else "BirdNET found no species; no strong bird activity detected.")
    if status == "error":
        return f"BirdNET failed ({bn.get('error')}); the fallback detector " + (
            "found bird-like tonal activity." if birdsong else "found no strong bird activity.")
    if birdsong:
        hint = ("Install BirdNET" if status == "not_installed" else "Turn on BirdNET")
        return (f"Bird-like tonal activity detected (fallback detector). {hint} or pass --species "
                "to identify species and run GBIF range lookups.")
    return "No strong bird activity detected."


def review(bio: dict, dismissed: list[int], month: int | None = None, gbif_lookup: bool = True) -> dict:
    """Recompute the species list and range overlap from the detections the analyst kept.

    `dismissed` holds indices into `bio["birdnet"]["detections"]`. Sound events (gun, engine, ...)
    never count as species, including in reports saved before they were labelled.
    """
    dets = (bio.get("birdnet") or {}).get("detections") or []
    drop = {int(i) for i in dismissed if 0 <= int(i) < len(dets)}
    kept = [d for i, d in enumerate(dets) if i not in drop]
    species = summarize_species([d for d in kept if not is_sound_event(d)])
    sound = summarize_species([d for d in kept if is_sound_event(d)])
    removed = summarize_species([d for i, d in enumerate(dets) if i in drop and not is_sound_event(d)])
    removed = [r for r in removed if r["scientific_name"] not in {s["scientific_name"] for s in species}]
    manual = [m for m in bio.get("manual_species") or [] if m]
    names = list(dict.fromkeys([s["scientific_name"] for s in species] + manual))
    weights = {s["scientific_name"]: s["max_confidence"] * (1 if s["detections"] > 1 else .55) for s in species}
    out = {"dismissed": sorted(drop), "month": month, "kept_species": species, "sound_events": sound,
           "removed_species": removed, "gbif": None, "regions": None,
           "updated_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    if names and gbif_lookup:
        try:
            out["gbif"] = gbif.lookup_many(names, month=month, weights=weights)
        except Exception as e:
            out["gbif"] = {"error": str(e)}
        try:
            out["regions"] = gbif.region_overlap(names, month=month, weights=weights)
        except Exception as e:
            out["regions"] = {"error": str(e)}
    regs = (out["regions"] or {}).get("combined_regions") or []
    full = [r for r in regs if r["coverage"] >= 1.0]
    if not names:
        out["interpretation"] = "No species left after review."
    elif regs:
        best = full or regs[:5]
        label = "All kept species occur in" if full else "Kept species overlap most in"
        out["interpretation"] = f"{label}: " + ", ".join(f"{r['name']} ({r['country']})" for r in best[:8]) + "."
    else:
        out["interpretation"] = f"{len(names)} species kept; no GBIF range data."
    return out
