"""Detector 1: Electrical Network Frequency (mains hum) analysis.

* Welch PSD SNR around the 50 Hz family (50/100/150/200) and the 60 Hz family
  (60/120/180/240), scored by the strongest two harmonics so hum that only shows
  up at 100/120 Hz (rectifier hum) is not diluted by silent harmonics.
* Nominal grid classification with a confidence score, plus plausibility checks
  that reject tones a real grid would not produce (too far off nominal, harmonics
  that disagree, or an erratic track).
* Second-by-second ENF track via zero-padded STFT + parabolic peak interpolation.
* Sliding-window Pearson correlation of the track against a reference ENF log (CSV),
  gated on track quality and reporting distinct peaks with a margin to the runner-up.
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.signal import correlate, butter, sosfiltfilt, stft, welch

from ..audio import decimate_to

ANALYSIS_SR = 1000
HARMONICS = (1, 2, 3, 4)
TOP_HARMONICS = 2              # family score = mean SNR of its strongest N harmonics
MAX_OFFSET_HZ = 0.2            # real grids stay well within this of nominal
MAX_HARMONIC_SPREAD_HZ = 0.1   # strong harmonics must agree once divided by k
TRACK_BAND_HZ = 0.1            # track frames this close to the median count as in-band
MIN_IN_BAND_FRACTION = 0.8
MAX_MEDIAN_STEP_HZ = 0.05      # median |frame-to-frame change|; noise jumps ~0.5 Hz
FLAT_TRACK_STD_HZ = 0.001      # flatter than this over a long clip suggests a non-grid tone
MIN_CORRELATION_SAMPLES = 120  # shorter tracks give unreliable time matches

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
    rows = []
    for k in HARMONICS:
        c = nominal * k
        if c >= sd / 2 - 5:
            continue
        snr, pf = _band_snr(f, psd, c, peak_half=0.6 * k ** 0.5, noise_half=4.0 + k)
        if snr is None:
            continue
        rows.append({"harmonic": k, "frequency": c, "snr_db": round(snr, 2), "peak_hz": round(pf, 3)})
    top = sorted((max(r["snr_db"], 0.0) for r in rows), reverse=True)[:TOP_HARMONICS]
    return rows, (float(np.mean(top)) if top else 0.0)


def track_quality(freqs, nominal, duration_s=None) -> dict:
    """Judge whether an ENF track looks like real grid hum rather than noise or a steady machine tone."""
    f = np.asarray(freqs, float)
    if f.size < 3:
        return {"reliable": False, "reasons": ["track too short"]}
    med = float(np.median(f))
    offset = med - nominal
    in_band = float(np.mean(np.abs(f - med) <= TRACK_BAND_HZ))
    step = float(np.median(np.abs(np.diff(f))))
    reasons, warnings = [], []
    if abs(offset) > MAX_OFFSET_HZ:
        reasons.append(f"median {med:.3f} Hz is {offset:+.3f} Hz from nominal (grids stay within "
                       f"±{MAX_OFFSET_HZ} Hz): likely a motor/fan tone or speed-altered audio")
    if in_band < MIN_IN_BAND_FRACTION:
        reasons.append(f"only {in_band:.0%} of frames within ±{TRACK_BAND_HZ} Hz of the median: track is erratic")
    if step > MAX_MEDIAN_STEP_HZ:
        reasons.append(f"median frame-to-frame jump {step:.3f} Hz: track is noise-like")
    if not reasons and (duration_s or 0) >= 30 and float(np.std(f)) < FLAT_TRACK_STD_HZ:
        warnings.append("track is unusually flat for a real grid; it may be a steady non-grid tone")
    return {"reliable": not reasons, "reasons": reasons, "warnings": warnings,
            "offset_hz": round(offset, 5), "in_band_fraction": round(in_band, 3), "median_step_hz": round(step, 5)}


def harmonic_spread(rows, min_snr=6.0):
    """Spread (Hz, normalised to the fundamental) of the peak frequencies of the strong harmonics."""
    norm = [r["peak_hz"] / r["harmonic"] for r in rows if r["snr_db"] >= min_snr]
    return (float(max(norm) - min(norm)), len(norm)) if len(norm) >= 2 else (0.0, len(norm))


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


def combined_track(y, sr, nominal, family_rows, min_snr=10.0, max_drop_db=15.0):
    """ENF track from every strong harmonic, plus a measurement-noise estimate.

    Each harmonic k gives its own estimate of the fundamental; higher harmonics move k times as far for the
    same grid change, so they are weighted by SNR (linear) times k². Frames where a harmonic strays from the
    per-frame median are left out of that frame's average. Noise is estimated from how much the
    harmonics disagree (independent measurements of the same quantity), or, with a single usable
    harmonic, from the second difference of the track.
    """
    strong = sorted((r for r in family_rows if r["snr_db"] >= min_snr), key=lambda r: -r["snr_db"])
    if strong:
        top = strong[0]["snr_db"]
        strong = [r for r in strong if r["snr_db"] >= top - max_drop_db]
    if not strong:
        best = max(family_rows, key=lambda r: r["snr_db"])["harmonic"] if family_rows else 1
        strong = [{"harmonic": best, "snr_db": 0.0}]
    tracks, weights, used = [], [], []
    times = None
    for r in strong:
        t, f = enf_track(y, sr, nominal, harmonic=r["harmonic"])
        if not len(f) or (times is not None and len(f) != len(times)):
            continue
        times = t
        tracks.append(f)
        weights.append(10 ** (r["snr_db"] / 10) * r["harmonic"] ** 2)
        used.append(r["harmonic"])
    if not tracks:
        return np.array([]), np.array([]), [], 0.0
    T = np.vstack(tracks)
    if len(tracks) == 1:
        f = T[0]
        noise = float(np.std(np.diff(f, 2)) / np.sqrt(6)) if len(f) > 3 else 0.0
        return times, f, used, noise
    w = np.asarray(weights)[:, None] * np.ones_like(T)
    med = np.median(T, axis=0)
    w[np.abs(T - med) > 0.02] = 0.0
    wsum = w.sum(0)
    f = np.where(wsum > 0, (T * w).sum(0) / np.maximum(wsum, 1e-30), med)
    # Each harmonic's noise variance is taken as c / weight; every pair's disagreement estimates c, and the
    # optimally weighted average then has variance c / sum(weights).
    wts = np.asarray(weights)
    cs = []
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            dd = T[i] - T[j]
            cs.append(float(np.var(dd - np.median(dd))) / (1 / wts[i] + 1 / wts[j]))
    noise = float(np.sqrt(np.median(cs) / wts.sum()))
    return times, f, used, noise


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
    times, freqs, used, noise = combined_track(y, sr, nominal, fam)
    quality = None
    if len(freqs):
        quality = track_quality(freqs, nominal, duration_s=len(y) / sr)
        result["track"] = {
            "nominal": nominal, "harmonic_used": best_h, "harmonics_combined": used,
            "noise_hz": round(noise, 5),
            "times": [round(float(v), 3) for v in times],
            "freqs": [round(float(v), 5) for v in freqs],
            "mean_hz": round(float(np.mean(freqs)), 5),
            "std_hz": round(float(np.std(freqs)), 5),
            "min_hz": round(float(np.min(freqs)), 5),
            "max_hz": round(float(np.max(freqs)), 5),
            "quality": quality,
        }
    # Plausibility: a peak near 50/60 Hz is only grid hum if it behaves like a grid.
    rejected = []
    if label in (50, 60):
        spread, _ = harmonic_spread(fam)
        if spread > MAX_HARMONIC_SPREAD_HZ:
            rejected.append(f"strong harmonics disagree by {spread:.3f} Hz once divided by k: not one mains source")
        if quality is None:
            rejected.append("no ENF track could be extracted")
        elif not quality["reliable"]:
            rejected.extend(quality["reasons"])
        if rejected:
            result["candidate_nominal"] = label
            result["rejected_because"] = rejected
            label = "inconclusive"
            result["nominal_frequency"] = label
            result["confidence"] = 0.0
    if quality and quality.get("warnings"):
        result["warnings"] = list(quality["warnings"])
    if label in (50, 60):
        result["regions"] = GRID_REGIONS[label]
        result["interpretation"] = (
            f"Mains hum matches a {label} Hz grid (SNR {max(s50, s60):.1f} dB, margin {margin:.1f} dB). "
            + GRID_REGIONS[label]["summary"]
        )
    elif rejected:
        result["regions"] = None
        result["interpretation"] = (
            f"A tone near {result['candidate_nominal']} Hz was found but does not behave like mains hum: "
            + "; ".join(rejected) + "."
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


def _distinct_peaks(corr, top_n, exclusion):
    """Indices of the highest correlation values, each at least `exclusion` lags from any already picked."""
    picked = []
    for i in np.argsort(corr)[::-1]:
        if all(abs(int(i) - j) >= exclusion for j in picked):
            picked.append(int(i))
            if len(picked) == top_n:
                break
    return picked


def correlate_reference(track_times, track_freqs, ref_times, ref_freqs, step_s=1.0, top_n=5,
                        ref_is_absolute=False, recording_offset_s=0.0) -> dict:
    """Slide the extracted ENF track along the reference and compute Pearson r at each lag.

    Returned matches are distinct peaks (at least half the track length apart), so `margin_r`
    (best minus runner-up) shows whether the best alignment really stands out.
    """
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
    # Center once and use rolling sums to avoid a reference_length × clip_length allocation.
    centered = r - r.mean()
    sums = np.r_[0., centered.cumsum()]
    squares = np.r_[0., (centered**2).cumsum()]
    energy = squares[n:] - squares[:-n] - (sums[n:] - sums[:-n])**2 / n
    corr = correlate(centered, qz, mode="valid") / (np.sqrt(np.maximum(energy, 0)) * qn + 1e-12)
    corr = np.clip(corr, -1, 1)
    matches = []
    for i in _distinct_peaks(corr, top_n, exclusion=max(5, n // 2)):
        start = float(rgrid[i] - grid[0] + recording_offset_s)
        m = {"lag_index": int(i), "reference_start": start, "pearson_r": round(float(corr[i]), 4)}
        if ref_is_absolute:
            m["reference_start_utc"] = datetime.fromtimestamp(start, tz=timezone.utc).isoformat()
        matches.append(m)
    best_r = matches[0]["pearson_r"]
    second_r = matches[1]["pearson_r"] if len(matches) > 1 else None
    warnings = []
    if n < MIN_CORRELATION_SAMPLES:
        warnings.append(f"only {n} s of ENF compared; matches under ~{MIN_CORRELATION_SAMPLES} s are unreliable")
    if second_r is not None and best_r - second_r < 0.1:
        warnings.append(f"best match barely beats the runner-up (r {best_r} vs {second_r}): timestamp is ambiguous")
    return {"status": "ok", "samples_compared": n, "best": matches[0], "top_matches": matches,
            "second_best_r": second_r,
            "margin_r": round(best_r - second_r, 4) if second_r is not None else None,
            "warnings": warnings, "correlation_curve_len": int(len(corr))}


def correlate_reference_csv(track: dict, csv_path: str | Path, force: bool = False, **kw) -> dict:
    """Correlate a track against a reference CSV, refusing tracks that do not look like real ENF.

    Quality is recomputed from the track itself so reports saved before this check still get it.
    """
    if not force:
        q = track_quality(track.get("freqs") or [], track.get("nominal", 60))
        if not q["reliable"]:
            return {"status": "skipped", "quality": q,
                    "message": "ENF track is not reliable enough to time-match: " + "; ".join(q["reasons"])}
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


def compare_library(track, directory):
    """Check independently supplied grid CSVs and reference WAVs. Expose drift trials separately."""
    from ..audio import load_wav
    results = []
    for path in sorted(Path(directory).iterdir()):
        if path.suffix.lower() not in (".csv", ".wav"):
            continue
        row = {"reference": path.name}
        results.append(row)
        try:
            if path.suffix.lower() == ".wav":
                reference = analyze(*load_wav(path))
                rt = reference.get("track")
                if not rt or reference.get("nominal_frequency") != track["nominal"]:
                    row.update(status="skipped", message="No compatible hum in reference recording")
                    continue
                times, freqs, absolute = rt["times"], rt["freqs"], False
            else:
                times, freqs, absolute = load_reference_csv(path)
                if abs(np.median(freqs) - track["nominal"]) > .5:
                    row.update(status="skipped", message="Reference frequency mismatch")
                    continue
            row.update(correlate_reference(track["times"], track["freqs"], times, freqs, ref_is_absolute=absolute))
            if row["status"] == "ok" and row["samples_compared"] >= 600:
                row["clock_trials"] = []
                for ppm in (-500, -100, 100, 500):
                    trial = correlate_reference(np.asarray(track["times"])*(1 + ppm / 1e6),
                                                track["freqs"], times, freqs, ref_is_absolute=absolute)
                    if trial["status"] == "ok":
                        row["clock_trials"].append({"ppm": ppm, **trial["best"]})
                row["warnings"].append("Exploratory clock drift trials add chances of a coincidental fit.")
        except (OSError, ValueError, KeyError, IndexError) as exc:
            row.update(status="error", message=str(exc))
    return results
