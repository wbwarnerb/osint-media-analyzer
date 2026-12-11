"""Detector 4a: aircraft pass detection from the low-frequency spectrogram (30–500 Hz).

Approach
1. Decimate to 2 kHz and compute a high-resolution STFT.
2. Remove stationary components (mains hum, engines idling, fans) by subtracting each
   frequency bin's temporal median -> only *moving* narrowband energy remains.
3. Pick prominent narrowband peaks per frame and link them into tracks.
4. Keep tracks that last long enough and fall in frequency (approach -> recede Doppler).
5. Group simultaneous tracks (harmonic families) into pass events and estimate the
   Doppler ratio and implied source speed: v = c * (r - 1) / (r + 1).
A broadband-envelope detector also flags loud low-frequency swells typical of jets.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks, stft

from ..audio import decimate_to

SPEED_OF_SOUND = 343.0
FMIN, FMAX = 30.0, 500.0


def _spectrogram(y, sr, window_s=0.5, hop_s=0.125):
    yd, sd = decimate_to(y, sr, 2000) if sr > 2000 else (y, sr)
    nper = int(min(len(yd), window_s * sd))
    hop = max(1, int(hop_s * sd))
    nfft = int(2 ** np.ceil(np.log2(nper * 4)))
    f, t, z = stft(yd, fs=sd, window="hann", nperseg=nper, noverlap=max(0, nper - hop), nfft=nfft,
                   boundary=None, padded=False)
    sel = (f >= FMIN) & (f <= FMAX)
    db = 20 * np.log10(np.abs(z[sel]) + 1e-12)
    return f[sel], t, db


def _link_tracks(peaks_per_frame, times, max_gap=3, rel_jump=0.04, abs_jump=3.0):
    active, done = [], []
    for j, peaks in enumerate(peaks_per_frame):
        used = set()
        for tr in active:
            last_f = tr["f"][-1]
            best, best_d = None, None
            for i, (pf, pdb) in enumerate(peaks):
                if i in used:
                    continue
                d = abs(pf - last_f)
                if d <= max(abs_jump, rel_jump * last_f) and (best_d is None or d < best_d):
                    best, best_d = i, d
            if best is not None:
                used.add(best)
                tr["t"].append(times[j]); tr["f"].append(peaks[best][0]); tr["db"].append(peaks[best][1])
                tr["last"] = j
        still = []
        for tr in active:
            (still if j - tr["last"] <= max_gap else done).append(tr)
        active = still
        for i, (pf, pdb) in enumerate(peaks):
            if i not in used:
                active.append({"t": [times[j]], "f": [pf], "db": [pdb], "last": j})
    return done + active


def detect_passes(y, sr, min_duration=4.0, prominence_db=8.0, max_peaks=6, min_rel_drop=0.06) -> dict:
    f, t, db = _spectrogram(y, sr)
    if db.shape[1] < 8:
        return {"status": "ok", "events": [], "tracks": [], "broadband_events": [],
                "note": "Recording too short for aircraft analysis"}
    resid = db - np.median(db, axis=1, keepdims=True)
    peaks_per_frame = []
    for j in range(resid.shape[1]):
        col = resid[:, j]
        floor = np.median(col)
        idx, props = find_peaks(col, prominence=prominence_db, height=floor + prominence_db)
        if idx.size:
            order = np.argsort(props["peak_heights"])[::-1][:max_peaks]
            idx = idx[order]
        pk = []
        for i in idx:
            # parabolic interpolation for sub-bin frequency
            if 0 < i < len(col) - 1:
                a, b, c = col[i - 1], col[i], col[i + 1]
                den = a - 2 * b + c
                delta = 0.5 * (a - c) / den if den else 0.0
            else:
                delta = 0.0
            pk.append((float(f[i] + delta * (f[1] - f[0])), float(db[i, j])))
        peaks_per_frame.append(pk)
    dt = float(t[1] - t[0]) if len(t) > 1 else 0.125
    raw = _link_tracks(peaks_per_frame, t)
    tracks = []
    for tr in raw:
        tt, ff = np.asarray(tr["t"]), np.asarray(tr["f"])
        if tt[-1] - tt[0] < min_duration or len(tt) < 6:
            continue
        ffs = uniform_filter1d(ff, size=min(5, len(ff)))
        k = max(2, len(ffs) // 8)
        f_start, f_end = float(np.median(ffs[:k])), float(np.median(ffs[-k:]))
        slope = float(np.polyfit(tt, ffs, 1)[0])
        d = np.diff(ffs)
        mono = float(np.mean(d <= 0.05)) if d.size else 0.0
        rel_drop = (f_start - f_end) / max(f_start, 1e-6)
        tracks.append({
            "start": float(tt[0]), "end": float(tt[-1]), "f_start": f_start, "f_end": f_end,
            "slope_hz_s": slope, "monotonic_fraction": mono, "rel_drop": rel_drop,
            "peak_db": float(np.max(tr["db"])), "times": tt, "freqs": ffs,
            "doppler": rel_drop >= min_rel_drop and slope < 0 and mono >= 0.6,
        })
    dop = sorted([tr for tr in tracks if tr["doppler"]], key=lambda x: x["start"])
    events = []
    for tr in dop:
        if events and tr["start"] <= events[-1]["_end"] and tr["end"] >= events[-1]["_start"]:
            events[-1]["_tracks"].append(tr)
            events[-1]["_start"] = min(events[-1]["_start"], tr["start"])
            events[-1]["_end"] = max(events[-1]["_end"], tr["end"])
        else:
            events.append({"_start": tr["start"], "_end": tr["end"], "_tracks": [tr]})
    out_events = []
    for i, ev in enumerate(events):
        trs = ev["_tracks"]
        main = max(trs, key=lambda x: (x["end"] - x["start"]) * (x["peak_db"] + 200))
        ratio = main["f_start"] / max(main["f_end"], 1e-6)
        speed = SPEED_OF_SOUND * (ratio - 1) / (ratio + 1)
        # closest-approach time: steepest part of the frequency curve
        g = np.gradient(main["freqs"], main["times"]) if len(main["times"]) > 2 else np.array([0.0])
        tca = float(main["times"][int(np.argmin(g))]) if len(g) else (ev["_start"] + ev["_end"]) / 2
        f_center = float(np.sqrt(main["f_start"] * main["f_end"]))
        fund = min(tr["f_start"] for tr in trs)
        n_h = len(trs)
        conf = float(np.clip(0.35 + 0.15 * min(n_h, 3) + 0.2 * np.clip((main["end"] - main["start"]) / 15, 0, 1)
                             + 0.2 * np.clip(main["rel_drop"] / 0.2, 0, 1), 0, 0.98))
        kind = "propeller / rotorcraft (tonal harmonic comb)" if n_h >= 2 and fund < 200 else (
            "tonal aircraft-like source" if speed > 25 else "slow moving tonal source (vehicle/boat/drone?)")
        out_events.append({
            "id": i + 1,
            "start": round(ev["_start"], 2), "end": round(ev["_end"], 2), "center": round(tca, 2),
            "duration": round(ev["_end"] - ev["_start"], 2),
            "peak_frequency_hz": round(f_center, 2),
            "f_approach_hz": round(main["f_start"], 2), "f_recede_hz": round(main["f_end"], 2),
            "doppler_shift_hz": round(main["f_start"] - main["f_end"], 2),
            "doppler_ratio": round(ratio, 4),
            "est_speed_mps": round(speed, 1), "est_speed_kts": round(speed * 1.94384, 1),
            "slope_hz_s": round(main["slope_hz_s"], 3),
            "harmonic_tracks": n_h,
            "track_freqs_hz": [round(tr["f_start"], 1) for tr in sorted(trs, key=lambda x: x["f_start"])],
            "classification": kind,
            "confidence": round(conf, 3),
        })
    bb = broadband_events(f, t, db)
    return {
        "status": "ok",
        "frame_step_s": round(dt, 4),
        "events": out_events,
        "broadband_events": bb,
        "tracks_considered": len(tracks),
        "doppler_tracks": len(dop),
        "interpretation": _interpret(out_events, bb),
    }


def broadband_events(f, t, db, min_rise_db=6.0, min_duration=4.0):
    """Slow swells of 30-500 Hz energy (jets, helicopters at distance)."""
    lin = np.mean(10 ** (db / 10), axis=0)
    env = 10 * np.log10(lin + 1e-20)
    if len(env) < 10:
        return []
    dt = t[1] - t[0]
    sm = uniform_filter1d(env, size=max(3, int(2.0 / dt)))
    base = np.percentile(sm, 20)
    idx, props = find_peaks(sm, prominence=min_rise_db, width=max(1, int(min_duration / dt)))
    out = []
    for k, i in enumerate(idx):
        l, r = int(props["left_bases"][k]), int(props["right_bases"][k])
        out.append({"center": round(float(t[i]), 2), "start": round(float(t[l]), 2), "end": round(float(t[r]), 2),
                    "rise_db": round(float(sm[i] - base), 1)})
    return out


def _interpret(events, bb):
    if not events and not bb:
        return "No aircraft-like Doppler passes or low-frequency swells detected."
    parts = []
    if events:
        parts.append(f"{len(events)} Doppler pass candidate(s): " + "; ".join(
            f"t≈{e['center']}s, {e['f_approach_hz']}→{e['f_recede_hz']} Hz (~{e['est_speed_kts']} kt)" for e in events[:5]))
    if bb:
        parts.append(f"{len(bb)} broadband low-frequency swell(s) (possible jet/helicopter).")
    return " ".join(parts)


def analyze(y, sr) -> dict:
    return detect_passes(y, sr)
