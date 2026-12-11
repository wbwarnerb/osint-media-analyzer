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
    species = {}
    for d in dets:
        s = species.setdefault(d["scientific_name"], {"scientific_name": d["scientific_name"],
                                                      "common_name": d["common_name"], "detections": 0,
                                                      "max_confidence": 0.0})
        s["detections"] += 1
        s["max_confidence"] = max(s["max_confidence"], d["confidence"])
    return {"detections": dets, "species": sorted(species.values(), key=lambda s: -s["max_confidence"])}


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
    out = {"status": "ok", "birdnet": {"available": birdnet_available()}, "fallback": None,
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
        weights = {s["scientific_name"]: s["max_confidence"] for s in out["birdnet"].get("species", [])}
        try:
            out["gbif"] = gbif.lookup_many(names, month=month, weights=weights)
        except Exception as e:
            out["gbif"] = {"error": str(e)}
    if out["gbif"] and out["gbif"].get("combined_countries"):
        top = ", ".join(c["country"] for c in out["gbif"]["combined_countries"][:6])
        out["interpretation"] = f"Species occurrence (GBIF) overlaps most in: {top}."
    elif out["fallback"].get("likely_birdsong"):
        out["interpretation"] = ("Bird-like tonal activity detected (fallback detector). Install BirdNET or pass "
                                 "--species to identify species and run GBIF range lookups.")
    else:
        out["interpretation"] = "No strong bird activity detected."
    return out
