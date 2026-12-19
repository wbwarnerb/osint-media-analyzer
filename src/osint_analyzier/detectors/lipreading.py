"""Local visual speech, model setup and timestamp-aligned evidence comparison."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Literal

import httpx
import numpy as np

from . import speech

Mode = Literal["off", "auto", "visual", "assisted", "compare"]
BASE = "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/"
FILES = {
    "tokens.json": (BASE+"tokens.json", "97f0f20cfebadaf51f7cdb9e7a26835fa0fbd6a956701434e899a4f9934d979c"),
    "lipread_ctc.int8.onnx": (BASE+"lipread_ctc.int8.onnx", "da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b"),
    "face_landmarker.task": ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
                             "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"),
}
NOTICE = ("Experimental English visual guesses. Mouth motion can be unrelated to speech. "
          "Overlapping audio may belong to another speaker. Verify against the video. Agreement and timing are not proof of what was said or of dubbing.")
MODEL = "Auto-AVSR LRS3 visual CTC int8 · non-commercial research only"


def folder():
    return Path(os.getenv("OSINT_LIPREADING_DIR", ".models/lipreading")).expanduser().resolve()


def interpreter():
    return folder() / ("env/Scripts/python.exe" if os.name == "nt" else "env/bin/python")


def available():
    return interpreter().is_file() and all((folder()/f).is_file() for f in FILES) and bool(shutil.which("ffmpeg"))


@lru_cache(maxsize=8)
def _digest(path, mtime, size):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024**2), b""):
            sha.update(part)
    return sha.hexdigest()


def valid(path, digest):
    if not path.is_file():
        return False
    stat = path.stat()
    return _digest(path, stat.st_mtime_ns, stat.st_size) == digest


def setup():
    root = folder()
    root.mkdir(parents=True, exist_ok=True)
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("Install uv first to create the isolated lip-reading environment.")
    if not interpreter().exists():
        subprocess.run([uv, "venv", "--python", "3.12", str(root/"env")], check=True)
    subprocess.run([uv, "pip", "install", "--python", str(interpreter()), "mediapipe==1.5.0",
                    "onnxruntime==1.32.0", "opencv-contrib-python==5.1.0.95"], check=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for name, (url, digest) in FILES.items():
            if valid(root/name, digest):
                continue
            dest = Path(tmp)/name
            with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r, dest.open("wb") as f:
                r.raise_for_status()
                for chunk in r.iter_bytes():
                    f.write(chunk)
            if not valid(dest, digest):
                raise RuntimeError(f"Checksum mismatch for {name}")
            dest.replace(root/name)
    subprocess.run([str(interpreter()), "-I", "-c", "import mediapipe, cv2, onnxruntime"], check=True)


def sync_hint(opening, y, sr, start):
    """Compare mouth opening and short-term energy. Positive lag means later audio."""
    if y is None or len(opening) < 75:
        return None
    left = round(start*sr)
    n = min(len(opening), (len(y)-left)*25//sr)
    if n < 75:
        return None
    edges = left + np.arange(n+1)*sr//25
    power = np.r_[0., np.cumsum(y[left:edges[-1]]**2, dtype=float)]
    energy = np.log1p(10000 * np.diff(power[edges-left])/np.diff(edges))
    if energy.std() < .15:
        return None
    x = np.asarray(opening[:n])[12:-12]
    if x.std() < .015:
        return None
    scores = []
    for lag in range(-12, 13):
        a = energy[12+lag:n-12+lag]
        scores.append(float(np.corrcoef(a, x)[0, 1]) if a.std() > .01 else 0.)
    best = int(np.argmax(scores))
    if scores[best] < .45 or best in (0,24):
        return None
    return {"audio_lag_ms": (best-12)*40, "correlation": round(scores[best], 2)}


def compare(row, segments):
    """Use only overlapping words when word-level Whisper timing is available."""
    audio = []
    for s in segments:
        if s["end"] <= row["start"] or s["start"] >= row["end"]:
            continue
        if s.get("words"):
            audio.extend(w["word"].strip() for w in s["words"]
                         if row["start"] <= (w["start"]+w["end"])/2 < row["end"])
        else:
            audio.append(s["text"])
    row["audio"] = " ".join(audio)
    if not row["text"] or not row["audio"]:
        row["comparison"] = "Visual only" if row["text"] else "No readable speech"
        return
    a, b = [re.findall(r"[\w']+", text.casefold()) for text in (row["text"], row["audio"])]
    match = SequenceMatcher(None, a, b, autojunk=False)
    row["word_overlap"] = round(match.ratio(), 3)
    row["comparison"] = "Same wording" if a == b else "Partial agreement" if match.ratio() >= .5 else "Different wording"
    row["shared_phrases"] = [" ".join(a[i:i+k]) for i, _, k in match.get_matching_blocks() if k >= 2]


def preflight(opts, sp):
    """Skip unavailable or unsupported runs before fetching a video stream."""
    if not available():
        return {"status": "not_installed", "reason": "Run osint-analyzier setup-lipreading and restart the server."}
    if not all(valid(folder()/f, digest) for f, (_,digest) in FILES.items()):
        raise RuntimeError("Lip-reading model checksum failed. Run osint-analyzier setup-lipreading.")
    mode = opts.lipreading
    language = sp.get("language") or opts.language
    if mode != "visual" and language and language.lower() != "en":
        return {"status": "skipped", "reason": f"English model only. Audio language is {language}. "
                "For English footage with a dubbed soundtrack, choose visual only."}
    return None


def analyze(video, meta, opts, sp, y=None, sr=None):
    if not video:
        return {"status": "skipped", "reason": "Lip reading requires a video stream."}
    skipped = preflight(opts, sp)
    if skipped:
        return skipped
    mode = opts.lipreading
    transcript = sp.get("segments", []) if mode != "visual" else []
    words = [w for s in transcript for w in s.get("words", []) if w.get("probability", 0) >= .75]
    if mode in ("auto", "assisted"):
        mode = "assisted" if words else "compare" if transcript else "visual"
    stream = next((s for s in meta.get("streams", []) if s.get("codec_type") == "video"), {})
    cfg = {"video": str(Path(video).resolve()), "models": str(folder()), "start": opts.start_s or 0,
           "duration": opts.duration_s, "resolution": max(stream.get("width", 0), stream.get("height", 0)) or 768}
    if mode == "assisted":
        cfg["words"] = words
    env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "TMPDIR", "SYSTEMROOT", "USERPROFILE",
                                      "MPLCONFIGDIR", "TEMP", "TMP") if k in os.environ}
    proc = subprocess.run([str(interpreter()), "-I", str(Path(__file__).with_name("lip_worker.py"))],
                          input=json.dumps(cfg), text=True, capture_output=True, env=env,
                          timeout=max(300, 5*(opts.duration_s or meta.get("duration") or 3600)))
    if proc.returncode:
        raise RuntimeError("Lip-reading worker failed. " + (proc.stderr.strip().splitlines() or ["Check dependencies."])[-1][:240])
    result = json.loads(proc.stdout)
    for row in result["segments"]:
        opening = row.pop("_opening")
        if mode != "visual":
            row["sync_hint"] = sync_hint(opening, y, sr, row["start"])
        compare(row, transcript)
        row["possible_places"] = [p["name"] for p in speech.extract_clues(row["text"].lower())["places"]]
    readable = sum(bool(r["text"]) for r in result["segments"])
    result.update(status="ok", model=MODEL, mode=mode, note=NOTICE,
                  interpretation=f"Face tracks · {result['tracks']} · Windows with tentative English text · {readable}")
    return result
