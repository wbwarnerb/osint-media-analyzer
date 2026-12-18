"""Audio extraction (ffmpeg) and loading helpers."""
from __future__ import annotations

import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile

DEFAULT_SR = 32000


class AudioError(RuntimeError):
    pass


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


def ffprobe_metadata(path: str | Path) -> dict:
    """Best-effort container metadata (creation_time, duration, GPS tags) via ffprobe."""
    probe = shutil.which("ffprobe")
    if not probe:
        return {}
    try:
        import json

        out = subprocess.run(
            [probe, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            capture_output=True, text=True, timeout=60,
        )
        data = json.loads(out.stdout or "{}")
    except Exception:
        return {}
    fmt = data.get("format", {})
    tags = {k.lower(): v for k, v in (fmt.get("tags") or {}).items()}
    for s in data.get("streams", []):
        for k, v in (s.get("tags") or {}).items():
            tags.setdefault(k.lower(), v)
    meta = {
        "duration": float(fmt["duration"]) if fmt.get("duration") else None,
        "format_name": fmt.get("format_name"),
        "creation_time": tags.get("creation_time") or tags.get("com.apple.quicktime.creationdate"),
        "location": tags.get("location") or tags.get("com.apple.quicktime.location.iso6709") or tags.get("location-eng"),
        "make": tags.get("com.apple.quicktime.make") or tags.get("make"),
        "model": tags.get("com.apple.quicktime.model") or tags.get("model"),
        "has_video": any(s.get("codec_type") == "video" for s in data.get("streams", [])),
        "streams": [{k: s[k] for k in ("codec_type", "codec_name", "channels", "sample_rate", "start_time",
                                        "duration", "avg_frame_rate", "width", "height", "bit_rate") if k in s}
                    for s in data.get("streams", [])],
        "encoder": tags.get("encoder"),
        "audio_streams": sum(1 for s in data.get("streams", []) if s.get("codec_type") == "audio"),
    }
    return {k: v for k, v in meta.items() if v not in (None, "")}


def extract_audio(src: str | Path, dst_wav: str | Path, sr: int = DEFAULT_SR,
                  start_s: float | None = None, duration_s: float | None = None) -> Path:
    """Extract mono 16-bit PCM WAV from any video/audio container using ffmpeg.

    Falls back to direct WAV read/resample when ffmpeg is missing and the input is a WAV.
    """
    src, dst_wav = Path(src), Path(dst_wav)
    if not src.exists():
        raise AudioError(f"Input file not found: {src}")
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    ff = ffmpeg_path()
    if ff:
        cmd = [ff, "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
        if start_s:
            cmd += ["-ss", f"{float(start_s):.3f}"]
        cmd += ["-i", str(src)]
        if duration_s:
            cmd += ["-t", f"{float(duration_s):.3f}"]
        cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-acodec", "pcm_s16le", str(dst_wav)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not dst_wav.exists():
            raise AudioError(f"ffmpeg failed to extract audio from {src.name}: {proc.stderr.strip()[:500]}")
        return dst_wav
    if src.suffix.lower() == ".wav":
        y, in_sr = load_wav(src)
        if start_s or duration_s:
            a = int((start_s or 0) * in_sr)
            y = y[a:a + int(duration_s * in_sr)] if duration_s else y[a:]
        if in_sr != sr:
            from scipy.signal import resample_poly
            from math import gcd

            g = gcd(in_sr, sr)
            y = resample_poly(y, sr // g, in_sr // g).astype(np.float32)
        write_wav(dst_wav, y, sr)
        return dst_wav
    raise AudioError(
        "ffmpeg is not installed, so audio cannot be extracted from video/compressed files. "
        "Install it with `brew install ffmpeg` (macOS) or `apt install ffmpeg`, or supply a .wav file."
    )


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Load a WAV as mono float32 in [-1, 1]."""
    sr, data = wavfile.read(str(path))
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        data = data.astype(np.float32) / max(abs(info.min), info.max)
    return data.astype(np.float32), int(sr)


def write_wav(path: str | Path, y: np.ndarray, sr: int) -> Path:
    y = np.asarray(y, dtype=np.float64)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 1.0:
        y = y / peak
    pcm = (np.clip(y, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return Path(path)


@dataclass
class AudioClip:
    path: Path
    samples: np.ndarray
    sr: int

    @property
    def duration(self) -> float:
        return len(self.samples) / float(self.sr)


def make_playback(wav: str | Path, dst_dir: str | Path) -> Path:
    """Browser-playable copy of the analysed audio: MP3 when ffmpeg+libmp3lame exist, else the WAV itself."""
    wav, dst_dir = Path(wav), Path(dst_dir)
    ff = ffmpeg_path()
    if ff:
        dst = dst_dir / "playback.mp3"
        proc = subprocess.run([ff, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(wav),
                               "-ac", "1", "-codec:a", "libmp3lame", "-b:a", "96k", str(dst)],
                              capture_output=True, text=True)
        if proc.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
            return dst
    return wav


def prepare(src: str | Path, work_dir: str | Path, sr: int = DEFAULT_SR,
            start_s: float | None = None, duration_s: float | None = None) -> AudioClip:
    work_dir = Path(work_dir)
    wav = extract_audio(src, work_dir / "audio.wav", sr=sr, start_s=start_s, duration_s=duration_s)
    y, real_sr = load_wav(wav)
    if y.size == 0:
        raise AudioError("Extracted audio is empty (does the file contain an audio track?)")
    return AudioClip(path=wav, samples=y, sr=real_sr)


def decimate_to(y: np.ndarray, sr: int, target_sr: int) -> tuple[np.ndarray, int]:
    """Anti-aliased integer-ratio resampling to target_sr."""
    from math import gcd

    from scipy.signal import resample_poly

    if sr == target_sr:
        return y, sr
    g = gcd(int(sr), int(target_sr))
    return resample_poly(y, target_sr // g, sr // g).astype(np.float32), target_sr
