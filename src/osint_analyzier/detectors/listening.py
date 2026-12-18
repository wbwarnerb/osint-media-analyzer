"""Optional local passes. Operate on derived audio without changing forensic input."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from .. import audio


def channels(src, folder, offset, duration, count):
    files = {}
    filters = {"enhanced": "highpass=f=85,lowpass=f=7600,afftdn=nf=-30,dynaudnorm"}
    if count >= 2:
        filters.update(left="pan=mono|c0=c0", right="pan=mono|c0=c1",
                       side="pan=mono|c0=0.5*c0-0.5*c1")
    for label, filt in filters.items():
        dest = Path(folder) / f"{label}.wav"
        subprocess.run([audio.ffmpeg_path(), "-v", "error", "-y", "-ss", str(offset or 0), "-i", str(src),
                        "-t", str(duration), "-vn", "-af", filt, "-ar", "16000", "-ac", "1", str(dest)],
                       check=True, timeout=900)
        files[label] = dest.name
    return files


def speakers(path, segments):
    model = os.getenv("OSINT_DIARIZATION_MODEL")
    if not model or not Path(model).exists():
        raise RuntimeError("Set OSINT_DIARIZATION_MODEL to the local pyannote model directory")
    from pyannote.audio import Pipeline
    pipeline = Pipeline.from_pretrained(model)
    result = pipeline(str(path))
    tracks = getattr(result, "exclusive_speaker_diarization", result)
    turns = [{"start": round(t.start, 3), "end": round(t.end, 3), "speaker": str(label)}
             for t, _, label in tracks.itertracks(yield_label=True)]
    for seg in segments:
        def overlap(t):
            return min(t["end"], seg["end"]) - max(t["start"], seg["start"])
        best = max(turns, key=overlap, default=None)
        if best and overlap(best) > 0:
            seg["speaker"] = best["speaker"]
    return turns


def translate(model, y, language, segments):
    translated, _ = model.transcribe(y, language=language, task="translate", vad_filter=True)
    lines = [""] * len(segments)
    for s in translated:
        i = max(range(len(lines)), key=lambda i: min(s.end, segments[i]["end"]) - max(s.start, segments[i]["start"]))
        if min(s.end, segments[i]["end"]) > max(s.start, segments[i]["start"]):
            lines[i] = (lines[i] + " " + s.text.strip()).strip()
    return {"status": "ok", "backend": "faster-whisper", "segments": lines, "missing": lines.count(""),
            "source_language": language, "target_language": "en", "note": "Local Whisper translation, approximate timing."}
