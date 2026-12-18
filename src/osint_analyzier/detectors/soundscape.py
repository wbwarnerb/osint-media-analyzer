"""Local AudioSet events, reference audio matches and continuity screens."""
from __future__ import annotations

import csv
import hashlib
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import signal

from ..audio import decimate_to, load_wav


def model_dir():
    return Path(os.getenv("OSINT_YAMNET_DIR", ".models/yamnet"))


@lru_cache(maxsize=1)
def _load(folder):
    import tensorflow as tf
    with (folder / "assets/yamnet_class_map.csv").open(encoding="utf8") as f:
        labels = [r["display_name"] for r in csv.DictReader(f)]
    return tf.saved_model.load(str(folder)), labels


def classify(y, sr, threshold=0.35):
    if not (model_dir() / "saved_model.pb").exists():
        return {"status": "not_installed", "reason": "Provide a local YAMNet SavedModel in OSINT_YAMNET_DIR."}
    model, labels = _load(model_dir())
    samples, _ = decimate_to(y, sr, 16000)
    events, last = [], {}
    step = 7680  # 480 ms hops, windows of 960 ms
    for offset in range(0, len(samples), step * 120):
        chunk = samples[offset:offset + step * 121]
        scores = model(chunk.astype(np.float32))[0].numpy()
        for i, row in enumerate(scores[:120]):
            t = round((offset + step*i) / 16000, 3)
            end = round(min(len(samples)/16000, t + .96), 3)
            for index in np.argsort(row)[-3:][::-1]:
                if row[index] < threshold:
                    break
                name, score = labels[index], round(float(row[index]), 3)
                previous = last.get(name)
                if previous and previous["end"] >= t:
                    previous.update(end=end, confidence=max(previous["confidence"], score))
                else:
                    event = {"label": name, "start": t, "end": end, "confidence": score}
                    last[name] = event
                    events.append(event)
    return {"status": "ok", "model": "YAMNet/1", "events": events,
            "note": "Sound categories are leads. Music, broadcast audio and synthetic speech labels require review."}


def references(y, sr, root):
    """Normalized waveform correlation for known recordings, e.g. station chimes or jingles."""
    samples, rate = decimate_to(y, sr, 8000)
    events = []
    for path in sorted(Path(root).glob("*.wav")):
        ref, rs = load_wav(path)
        ref, _ = decimate_to(ref, rs, rate)
        n = len(ref)
        if not rate//2 <= n <= min(len(samples), 60*rate):
            continue
        ref = ref - np.mean(ref)
        energy = np.linalg.norm(ref)
        if energy < 1e-5:
            continue
        power = np.r_[0., np.cumsum(samples**2, dtype=float)]
        corr = signal.correlate(samples, ref, mode="valid", method="fft")
        score = np.abs(corr) / (energy * np.sqrt(np.maximum(1e-9, power[n:] - power[:-n])))
        best = int(np.argmax(score))
        if score[best] >= .75:
            events.append({"start": best/rate, "end": (best+n)/rate, "label": path.stem,
                           "confidence": round(min(1., float(score[best])), 4)})
    return {"status": "ok", "events": events, "note": "Reference waveform similarity only. Check provenance."}


def continuity(y, sr, meta, track=None):
    events, seen = [], {}
    last = None
    for i in range(0, len(y)-sr+1, sr):
        block = y[i:i+sr]
        db = 10*np.log10(float(np.mean(block**2)) + 1e-12)
        if last is not None and abs(db-last) > 30 and max(db,last) > -45:
            events.append({"start": i/sr, "label": "Abrupt level change", "delta_db": round(db-last, 1)})
        last = db
        if db > -55:
            key = hashlib.sha256(block.tobytes()).digest()
            if key in seen:
                events.append({"start": i/sr, "label": "Repeated one-second PCM block", "first": seen[key]})
            seen.setdefault(key, i/sr)
    track = track or {}
    for t, delta in zip(track.get("times", [])[1:], np.diff(track.get("freqs", []))):
        if abs(delta) > .08:
            events.append({"start": t, "label": "Hum frequency jump", "delta_hz": round(float(delta), 4)})
    streams = {s["codec_type"]: s for s in meta.get("streams", []) if "codec_type" in s}
    for field in ("start_time", "duration"):
        try:
            diff = float(streams["audio"][field])-float(streams["video"][field])
        except (KeyError, ValueError, TypeError):
            continue
        if abs(diff) > .5:
            events.append({"label": f"Audio/video {field} mismatch", "delta_s": round(diff, 3)})
    return {"status": "ok", "events": events, "note": "Review markers only. Natural changes, codecs and silence can also trigger these."}
