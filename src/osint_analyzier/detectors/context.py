"""Candidate checks. Inputs (coordinates, date, local archives) are assumptions."""
from __future__ import annotations

import csv
import math
import os
import subprocess
from datetime import datetime, timezone
from fractions import Fraction

import numpy as np
from scipy import signal

from ..audio import ffmpeg_path
from .adsb import haversine_km


def sunlight(lat, lon, when):
    """Approximate geometric solar elevation, neglecting atmospheric refraction."""
    days = when.timestamp()/86400 - 10957.5
    g = math.radians((357.529 + .98560028*days) % 360)
    lam = math.radians((280.459 + .98564736*days + 1.915*math.sin(g) + .020*math.sin(2*g)) % 360)
    tilt = math.radians(23.439 - .00000036*days)
    ra = math.atan2(math.cos(tilt)*math.sin(lam), math.cos(lam))
    dec = math.asin(math.sin(tilt)*math.sin(lam))
    hour = math.radians((280.46061837 + 360.98564736629*days + lon) % 360) - ra
    phi = math.radians(lat)
    elev = math.asin(math.sin(phi)*math.sin(dec)+math.cos(phi)*math.cos(dec)*math.cos(hour))
    return {"elevation_deg": round(math.degrees(elev), 1),
            "shadow_to_height": round(1/math.tan(elev), 2) if elev > .05 else None}


def verify(lat, lon, when, events):
    sun = sunlight(lat, lon, when)
    findings = [{"label": f"Candidate solar elevation {sun['elevation_deg']}°", "start": 0}]
    result = {"status": "ok", "candidate_only": True, "solar": sun, "events": findings}
    archive = os.getenv("OSINT_WEATHER_CSV")
    if archive:
        nearby = []
        with open(archive, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                t = datetime.fromisoformat(row["utc"].replace("Z","+00:00"))
                t = t if t.tzinfo else t.replace(tzinfo=timezone.utc)
                seconds = abs((t-when).total_seconds())
                km = haversine_km(lat, lon, float(row["lat"]), float(row["lon"]))
                if seconds <= 3600 and km <= 25:
                    nearby.append((km/25 + seconds/3600, row))
        if nearby:
            obs = min(nearby, key=lambda x:x[0])[1]
            rain = any("rain" in e["label"].lower() for e in events)
            result["weather"] = {"observation": obs, "rain_label_detected": rain}
            findings.append({"label": f"Nearby observation: {obs['description']}. Audio rain label: {rain}"})
    return result


def flicker(path, stream, offset, duration, nominal):
    """Only report unaliased luminance peaks in high frame-rate footage."""
    rate = float(Fraction(stream.get("avg_frame_rate") or "0"))
    if rate <= 240:
        return {"status": "skipped", "reason": "Above 240 fps required to distinguish 100/120 Hz without aliasing."}
    cmd = [ffmpeg_path(), "-v", "error", "-ss", str(offset or 0), "-i", str(path), "-t", str(min(duration, 30)),
           "-vf", "scale=8:8:flags=area,format=gray", "-an", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, timeout=180, check=True).stdout
    frames = np.frombuffer(raw, dtype=np.uint8).reshape((-1, 64))
    if len(frames) < rate*2:
        return {"status": "skipped", "reason": "Less than two seconds of high-rate video."}
    f, power = signal.welch(frames.mean(axis=1), rate, nperseg=int(rate*2))
    events = []
    for hz in (100, 120):
        band = abs(f-hz)
        peak = power[band < .75].max()
        floor = np.median(power[(band >= 1) & (band <= 5)])
        if peak > 1e-4 and peak > 20*floor:
            events.append({"label": f"{hz} Hz brightness modulation", "start": 0, "end": round(len(frames)/rate,2),
                           "agrees_with_hum": nominal*2 == hz if nominal else None})
    return {"status": "ok", "events": events, "note": "Assumes constant frame rate. LED drivers can produce unrelated peaks."}
