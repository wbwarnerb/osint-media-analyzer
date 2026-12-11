"""Detector 1: Electrical Network Frequency (mains hum) analysis.

* Welch PSD with harmonic-weighted SNR around the 50 Hz family (50/100/150/200)
  and the 60 Hz family (60/120/180/240).
* Nominal grid classification with a confidence score.
* Second-by-second ENF track via zero-padded STFT + parabolic peak interpolation.
* Sliding-window Pearson correlation of the track against a reference ENF log (CSV).
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, stft, welch

from ..audio import decimate_to

ANALYSIS_SR = 1000
HARMONIC_WEIGHTS = {1: 1.0, 2: 1.0, 3: 0.8, 4: 0.6}

GRID_REGIONS = {
    50: {
        "summary": "50 Hz grid: Europe, most of Asia, Africa, Australia/NZ, most of South America, Russia, "
                   "Middle East, India, China, and eastern Japan (Tokyo/Tohoku/Hokkaido).",
        "regions": ["Europe", "UK & Ireland", "Russia", "China", "India", "Most of Asia", "Middle East",
                    "Africa", "Australia", "New Zealand", "Argentina", "Chile", "Uruguay", "Paraguay",
                    "Bolivia", "Eastern Japan (Tokyo, Tohoku, Hokkaido)"],
        "synchronous_grids": ["Continental Europe (ENTSO-E)", "Great Britain", "Ireland", "Nordic",
                              "Baltic/IPS-UPS (Russia)", "India national grid", "China (State Grid/CSG)",
                              "Australia NEM", "Eastern Japan"],
    },
    60: {
        "summary": "60 Hz grid: North America (USA, Canada, Mexico), Central America & Caribbean (most), "
                   "Brazil, Colombia, Venezuela, Peru, Ecuador, Taiwan, South Korea, Philippines, "
                   "Saudi Arabia, and western Japan (Osaka/Kyoto/Nagoya/Kyushu).",
        "regions": ["United States", "Canada", "Mexico", "Central America", "Caribbean (most)", "Brazil",
                    "Colombia", "Venezuela", "Peru", "Ecuador", "Taiwan", "South Korea", "Philippines",
                    "Saudi Arabia", "Western Japan (Osaka, Kyoto, Nagoya, Kyushu)", "Guam / US territories"],
        "synchronous_grids": ["US/Canada Eastern Interconnection", "Western Interconnection (WECC)",
                              "ERCOT (Texas)", "Quebec", "Western Japan", "Korea (KEPCO)", "Brazil SIN"],
    },
}


def _band_snr(f, psd, center, peak_half=0.6, noise_half=4.0):
    """Peak power near `center` relative to the median noise floor of the surrounding band (dB)."""
    peak_sel = (f >= center - peak_half) & (f <= center + peak_half)
    noise_sel = (f >= center - noise_half) & (f <= center + noise_half) & ~peak_sel
    if not peak_sel.any() or not noise_sel.any():
        return None, None
    idx = np.argmax(psd[peak_sel])
    peak = psd[peak_sel][idx]
    peak_f = f[peak_sel][idx]
    floor = np.median(psd[noise_sel]) + 1e-30
    return float(10 * np.log10(peak / floor)), float(peak_f)


def harmonic_snr(y, sr, nominal):
    """Per-harmonic SNR (dB) for a nominal grid family plus a weighted score."""
    yd, sd = decimate_to(y, sr, ANALYSIS_SR) if sr > ANALYSIS_SR else (y, sr)
    nper = int(min(len(yd), sd * 8))
    f, psd = welch(yd, fs=sd, nperseg=nper, noverlap=nper // 2, nfft=int(2 ** np.ceil(np.log2(nper * 2))))
    rows, wsum, score = [], 0.0, 0.0
    for k, w in HARMONIC_WEIGHTS.items():
        c = nominal * k
        if c >= sd / 2 - 5:
            continue
        snr, pf = _band_snr(f, psd, c, peak_half=0.6 * k ** 0.5, noise_half=4.0 + k)
        if snr is None:
            continue
        rows.append({"harmonic": k, "frequency": c, "snr_db": round(snr, 2), "peak_hz": round(pf, 3)})
        score += w * max(snr, 0.0)
        wsum += w
    return rows, (score / wsum if wsum else 0.0)


def classify(snr50, snr60, min_snr=6.0, min_margin=3.0):
    best, other = (60, 50) if snr60 >= snr50 else (50, 60)
    best_snr, other_snr = max(snr50, snr60), min(snr50, snr60)
    margin = best_snr - other_snr
    strength = float(np.clip((best_snr - 3.0) / 12.0, 0, 1))
    separation = float(np.clip(margin / 12.0, 0, 1))
    conf = round(strength * (0.35 + 0.65 * separation), 3)
    if best_snr < min_snr or margin < min_margin:
        return "inconclusive", conf, margin
    return best, conf, margin


def enf_track(y, sr, nominal, harmonic=1, window_s=4.0, hop_s=1.0, search_half=1.0):
    """Second-by-second ENF estimate (Hz, normalised to the fundamental)."""
    yd, sd = decimate_to(y, sr, ANALYSIS_SR) if sr > ANALYSIS_SR else (y, sr)
    c = nominal * harmonic
    sos = butter(4, [c - 3 * harmonic, c + 3 * harmonic], btype="bandpass", fs=sd, output="sos")
    yb = sosfiltfilt(sos, yd)
    nper = int(min(len(yb), window_s * sd))
    hop = int(hop_s * sd)
    nfft = int(2 ** np.ceil(np.log2(nper * 16)))
    f, t, z = stft(yb, fs=sd, window="hann", nperseg=nper, noverlap=max(0, nper - hop), nfft=nfft,
                   boundary=None, padded=False)
    mag = np.abs(z)
    sel = np.where((f >= c - search_half * harmonic) & (f <= c + search_half * harmonic))[0]
    if sel.size < 3 or mag.shape[1] == 0:
        return np.array([]), np.array([])
    freqs = []
    df = f[1] - f[0]
    for j in range(mag.shape[1]):
        col = mag[sel, j]
        i = int(np.argmax(col))
        if 0 < i < len(col) - 1:
            a, b, g = np.log(col[i - 1] + 1e-20), np.log(col[i] + 1e-20), np.log(col[i + 1] + 1e-20)
            denom = a - 2 * b + g
            delta = 0.5 * (a - g) / denom if denom != 0 else 0.0
        else:
            delta = 0.0
        freqs.append((f[sel[i]] + delta * df) / harmonic)
    return t.astype(float), np.asarray(freqs, dtype=float)


def analyze(y, sr) -> dict:
    h50, s50 = harmonic_snr(y, sr, 50)
    h60, s60 = harmonic_snr(y, sr, 60)
    label, conf, margin = classify(s50, s60)
    result = {
        "status": "ok",
        "nominal_frequency": label,
        "confidence": conf,
        "snr_db": {"50": round(s50, 2), "60": round(s60, 2)},
        "margin_db": round(margin, 2),
        "harmonics": {"50": h50, "60": h60},
        "track": None,
    }
    nominal = label if label in (50, 60) else (60 if s60 >= s50 else 50)
    fam = h60 if nominal == 60 else h50
    best_h = max(fam, key=lambda r: r["snr_db"])["harmonic"] if fam else 1
    times, freqs = enf_track(y, sr, nominal, harmonic=best_h)
    if len(freqs):
        result["track"] = {
            "nominal": nominal, "harmonic_used": best_h,
            "times": [round(float(v), 3) for v in times],
            "freqs": [round(float(v), 5) for v in freqs],
            "mean_hz": round(float(np.mean(freqs)), 5),
            "std_hz": round(float(np.std(freqs)), 5),
            "min_hz": round(float(np.min(freqs)), 5),
            "max_hz": round(float(np.max(freqs)), 5),
        }
    if label in (50, 60):
        result["regions"] = GRID_REGIONS[label]
        result["interpretation"] = (
            f"Mains hum matches a {label} Hz grid (SNR {max(s50, s60):.1f} dB, margin {margin:.1f} dB). "
            + GRID_REGIONS[label]["summary"]
        )
    else:
        result["regions"] = None
        result["interpretation"] = (
            "No clear mains hum: the recording may be battery-powered, outdoors, or heavily noise-suppressed. "
            f"(50 Hz score {s50:.1f} dB, 60 Hz score {s60:.1f} dB)"
        )
    return result


# ---------------------------------------------------------------- reference correlation

def _parse_time(v: str):
    v = v.strip()
    try:
        return float(v), False
    except ValueError:
        pass
    dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp(), True


def load_reference_csv(path: str | Path):
    """Load a reference ENF log. Accepts `time,frequency` columns where time is seconds or ISO-8601.

    Header names are flexible (timestamp/time/t and frequency/freq/f/hz); a headerless 2-column CSV also works.
    """
    times, freqs, is_abs = [], [], False
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        raise ValueError("Reference CSV is empty")
    start = 0
    try:
        float(rows[0][1])
    except (ValueError, IndexError):
        start = 1
        header = [h.strip().lower() for h in rows[0]]
        ti = next((i for i, h in enumerate(header) if h in ("timestamp", "time", "t", "datetime", "utc")), 0)
        fi = next((i for i, h in enumerate(header) if h in ("frequency", "freq", "f", "hz", "enf")), 1)
    else:
        ti, fi = 0, 1
    for r in rows[start:]:
        if len(r) <= max(ti, fi) or not r[fi].strip():
            continue
        t, a = _parse_time(r[ti])
        is_abs = is_abs or a
        times.append(t)
        freqs.append(float(r[fi]))
    order = np.argsort(times)
    return np.asarray(times)[order], np.asarray(freqs)[order], is_abs


def correlate_reference(track_times, track_freqs, ref_times, ref_freqs, step_s=1.0, top_n=5,
                        ref_is_absolute=False, recording_offset_s=0.0) -> dict:
    """Slide the extracted ENF track along the reference and compute Pearson r at each lag."""
    tt = np.asarray(track_times, float)
    tf = np.asarray(track_freqs, float)
    if len(tf) < 5:
        return {"status": "error", "message": "ENF track too short for correlation"}
    grid = np.arange(tt[0], tt[-1] + 1e-9, step_s)
    q = np.interp(grid, tt, tf)
    rgrid = np.arange(ref_times[0], ref_times[-1] + 1e-9, step_s)
    r = np.interp(rgrid, ref_times, ref_freqs)
    n = len(q)
    if len(r) < n:
        return {"status": "error", "message": "Reference log is shorter than the recording"}
    qz = q - q.mean()
    qn = np.linalg.norm(qz) + 1e-12
    windows = np.lib.stride_tricks.sliding_window_view(r, n)
    wz = windows - windows.mean(axis=1, keepdims=True)
    corr = (wz @ qz) / (np.linalg.norm(wz, axis=1) * qn + 1e-12)
    order = np.argsort(corr)[::-1][:top_n]
    matches = []
    for i in order:
        start = float(rgrid[i] - grid[0] + recording_offset_s)
        m = {"lag_index": int(i), "reference_start": start, "pearson_r": round(float(corr[i]), 4)}
        if ref_is_absolute:
            m["reference_start_utc"] = datetime.fromtimestamp(start, tz=timezone.utc).isoformat()
        matches.append(m)
    return {"status": "ok", "samples_compared": n, "best": matches[0], "top_matches": matches,
            "correlation_curve_len": int(len(corr))}


def correlate_reference_csv(track: dict, csv_path: str | Path, **kw) -> dict:
    rt, rf, is_abs = load_reference_csv(csv_path)
    return correlate_reference(track["times"], track["freqs"], rt, rf, ref_is_absolute=is_abs, **kw)


def write_reference_csv(path, start: datetime, freqs, step_s=1.0):
    """Helper (mostly for tests/demos): write an ISO-timestamped reference log."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp", "frequency"])
        for i, f in enumerate(freqs):
            w.writerow([(start + timedelta(seconds=i * step_s)).isoformat(), f"{f:.5f}"])
    return Path(path)
