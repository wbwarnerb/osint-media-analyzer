"""Detector 5: telephone call-progress tones and emergency-siren patterns.

Both follow national conventions, so the pattern itself is a location clue.

Phone tones (dial / ringback / busy)
1. Resample to 8 kHz. A 0.25 s STFT (≈1 Hz bins after zero-padding) finds *steady, pure*
   narrowband tones in 300–1300 Hz: the frequency must hold within ~1 Hz frame to frame,
   and the tone must not be a harmonic of a lower tone or carry strong harmonics itself
   (sirens and musical notes do).
2. Tones that are on at the same times are grouped (e.g. 440 + 480 Hz). Symmetric sidebands
   a few Hz either side of a carrier are folded in as amplitude modulation (Japan 16 Hz, India 25 Hz).
3. A 40 ms STFT measures the on/off cadence of the group, which is matched against the
   ITU-T E.180 tone plans in `PHONE_TONES`.

Sirens
A 64 ms STFT tracks the dominant pitch in 300–2500 Hz. Runs of ≥2 s are classed as
* hi-lo: two alternating discrete pitches (continental-Europe style; the interval is a hint),
* wail / yelp / phaser: a smooth periodic sweep, split by sweep period.

Everything here is a hint, not proof: films, TV, games and imported vehicles reuse these
sounds, and a tone heard down a phone line comes from whichever network generated it,
which for an international call can be the called country's.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import find_peaks, stft

from ..audio import decimate_to

SR = 8000

# ITU-T E.180 (Suppl. 2) tone plans. freqs in Hz, cadence = repeating (on_s, off_s) cycles,
# None = continuous. Only well-known, distinctive plans are listed.
NANP = "North America (NANP: US, Canada, Caribbean)"
CEPT = "Continental Europe (425 Hz CEPT plan: DE, AT, CH, IT, ES, NL, Nordics…) and many others incl. Brazil"
UKLIKE = "UK, Ireland, Australia, New Zealand (double-ring)"
PHONE_TONES = [
    {"name": "NANP dial tone", "kind": "dial", "freqs": (350, 440), "cadence": None, "regions": NANP},
    {"name": "NANP ringback", "kind": "ringback", "freqs": (440, 480), "cadence": [(2.0, 4.0)], "regions": NANP},
    {"name": "NANP busy", "kind": "busy", "freqs": (480, 620), "cadence": [(0.5, 0.5)], "regions": NANP},
    {"name": "NANP reorder (fast busy)", "kind": "reorder", "freqs": (480, 620), "cadence": [(0.25, 0.25)],
     "regions": NANP},
    {"name": "UK dial tone", "kind": "dial", "freqs": (350, 450), "cadence": None, "regions": "United Kingdom"},
    {"name": "UK-style ringback", "kind": "ringback", "freqs": (400, 450), "cadence": [(0.4, 0.2), (0.4, 2.0)],
     "regions": UKLIKE},
    {"name": "UK busy", "kind": "busy", "freqs": (400,), "cadence": [(0.375, 0.375)], "regions": "United Kingdom, Ireland"},
    {"name": "CEPT dial tone", "kind": "dial", "freqs": (425,), "cadence": None, "regions": CEPT},
    {"name": "CEPT ringback", "kind": "ringback", "freqs": (425,), "cadence": [(1.0, 4.0)], "regions": CEPT},
    {"name": "CEPT busy", "kind": "busy", "freqs": (425,), "cadence": [(0.5, 0.5)], "regions": CEPT},
    {"name": "Russian ringback", "kind": "ringback", "freqs": (425,), "cadence": [(0.8, 3.2)],
     "regions": "Russia and other former-USSR networks"},
    {"name": "Russian busy", "kind": "busy", "freqs": (425,), "cadence": [(0.4, 0.4)],
     "regions": "Russia and other former-USSR networks"},
    {"name": "French dial tone", "kind": "dial", "freqs": (440,), "cadence": None, "regions": "France"},
    {"name": "French ringback", "kind": "ringback", "freqs": (440,), "cadence": [(1.5, 3.5)], "regions": "France"},
    {"name": "French busy", "kind": "busy", "freqs": (440,), "cadence": [(0.5, 0.5)], "regions": "France"},
    {"name": "400 Hz dial tone", "kind": "dial", "freqs": (400,), "cadence": None,
     "regions": "Japan (dial); India (dial, 25 Hz modulated); UK number-unobtainable"},
    {"name": "Japanese ringback", "kind": "ringback", "freqs": (400,), "cadence": [(1.0, 2.0)],
     "regions": "Japan (400 Hz, 16 Hz modulated)"},
    {"name": "Japanese busy", "kind": "busy", "freqs": (400,), "cadence": [(0.5, 0.5)], "regions": "Japan"},
    {"name": "Indian busy", "kind": "busy", "freqs": (400,), "cadence": [(0.75, 0.75)], "regions": "India"},
    {"name": "Chinese dial tone", "kind": "dial", "freqs": (450,), "cadence": None, "regions": "China"},
    {"name": "Chinese ringback", "kind": "ringback", "freqs": (450,), "cadence": [(1.0, 4.0)], "regions": "China"},
    {"name": "Chinese busy", "kind": "busy", "freqs": (450,), "cadence": [(0.35, 0.35)], "regions": "China"},
]

SWEEP_REGIONS = ("North America (dominant style); also common in Australia/NZ, UK & Ireland, Latin America "
                 "and much of Asia, so weak on its own")
HILO_REGIONS = ("Continental Europe (DE, AT, FR, NL, BE, IT, Nordics…) and Japanese ambulances; also some "
                "UK/Commonwealth and Latin American services")
# (low ratio, high ratio, hint). Conventions vary by service and vehicle; treat as hints.
INTERVAL_HINTS = [
    (1.10, 1.15, "≈ whole tone: French 'pin-pon' style"),
    (1.22, 1.28, "≈ major third: Japanese ambulance style (≈960/770 Hz)"),
    (1.30, 1.37, "≈ perfect fourth: German/Austrian Martinhorn style"),
]
CAVEAT = ("Films, TV, games and imported vehicles reuse these sounds, and a tone heard over a phone comes from "
          "the network that generated it (for an international call, possibly the called country).")

TONE_FMIN, TONE_FMAX = 300.0, 1300.0
TONE_CONTRAST_DB = 15.0      # peak above the frame's median level in band
TONE_FREQ_TOL_HZ = 6.0       # observed vs. plan frequency
STEADY_STEP_HZ = 1.0         # max frame-to-frame frequency change of a steady tone
MIN_TONE_S = 0.5             # total steady time before a tone is considered
SIREN_CONTRAST_DB = 18.0
MIN_SIREN_S = 2.0


def _stft_db(y, win_s, hop_s, nfft_min, fmin, fmax):
    nper = int(win_s * SR)
    if len(y) < nper:
        return None
    hop = max(1, int(hop_s * SR))
    nfft = max(nfft_min, int(2 ** np.ceil(np.log2(nper))))
    f, t, z = stft(y, fs=SR, window="hann", nperseg=nper, noverlap=nper - hop, nfft=nfft,
                   boundary=None, padded=False)
    sel = (f >= fmin) & (f <= fmax)
    return f[sel], t, 20 * np.log10(np.abs(z[sel]) + 1e-12)


def _interp(col, i, df, f0):
    if 0 < i < len(col) - 1:
        a, b, c = col[i - 1], col[i], col[i + 1]
        den = a - 2 * b + c
        delta = 0.5 * (a - c) / den if den else 0.0
    else:
        delta = 0.0
    return float(f0 + (i + delta) * df)


def _runs(mask):
    """[(start_idx, end_idx_exclusive)] of True runs."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


# ----------------------------------------------------------------------------- phone tones

def _steady_tones(y):
    spec = _stft_db(y, 0.25, 0.05, 8192, TONE_FMIN, 2 * TONE_FMAX)
    if spec is None:
        return [], None
    f, t, db = spec
    df = f[1] - f[0]
    band = f <= TONE_FMAX
    nb = int(band.sum())
    floor = np.median(db[band], axis=0)
    peaks = []                     # per frame: [(freq, contrast)]
    for j in range(db.shape[1]):
        col = db[:nb, j]
        idx, _ = find_peaks(col, prominence=10.0, height=floor[j] + TONE_CONTRAST_DB)
        # drop window sidelobes: a peak close to a much stronger one
        idx = [i for i in idx if not any(abs(f[k] - f[i]) <= 25 and col[k] - col[i] >= 20 for k in idx)]
        peaks.append([(_interp(col, i, df, f[0]), float(col[i] - floor[j])) for i in idx])
    hop = float(t[1] - t[0]) if len(t) > 1 else 0.05
    hist = np.zeros(int(TONE_FMAX) + 3)
    for pk in peaks:
        for b in {int(round(pf)) for pf, _ in pk}:
            hist[b] += 1
    hist = uniform_filter1d(hist, 5) * 5
    centers, _ = find_peaks(hist, height=MIN_TONE_S / hop, distance=8)
    tones = []
    for c in centers:
        fr = np.full(len(peaks), np.nan)
        for j, pk in enumerate(peaks):
            near = [pf for pf, _ in pk if abs(pf - c) <= 4.0]
            if near:
                fr[j] = min(near, key=lambda v: abs(v - c))
        keep = np.zeros(len(fr), bool)
        for a, b in _runs(~np.isnan(fr)):
            # split at frequency jumps (onset/offset leakage) and keep the steady stretches
            cuts = [a] + [a + 1 + i for i in np.flatnonzero(np.abs(np.diff(fr[a:b])) > STEADY_STEP_HZ)] + [b]
            for c0, c1 in zip(cuts, cuts[1:]):
                if c1 - c0 >= 3:
                    keep[c0:c1] = True
        if keep.sum() * hop < MIN_TONE_S:
            continue
        freq = float(np.median(fr[keep]))
        k = np.flatnonzero(keep)

        def level(hz):
            i = int(np.argmin(np.abs(f - hz)))
            lo, hi = max(0, i - 3), min(len(f), i + 4)
            return float(np.median(np.max(db[lo:hi, k], axis=0) - floor[k]))

        lvl = level(freq)
        sub = level(freq / 2) if freq / 2 >= f[0] else -99.0
        harm = max(level(freq * 2), level(freq * 3) if freq * 3 <= f[-1] else -99.0)
        tones.append({"freq": freq, "mask": keep, "contrast_db": lvl,
                      "is_harmonic": sub >= TONE_CONTRAST_DB,          # a lower tone is present at f/2
                      "pure": harm <= lvl - 10.0})
    return [x for x in tones if not x["is_harmonic"] and not _in_hum_comb(x["freq"], tones)], t


def _in_hum_comb(freq, tones):
    """n × 50/60 Hz with steady tones at both (n-1) and (n+1) × nominal: mains-hum harmonics, not a phone tone."""
    have = [x["freq"] for x in tones]
    for nom in (50.0, 60.0):
        if abs(freq - nom * round(freq / nom)) <= 1.5 and all(
                any(abs(h - (freq + s * nom)) <= 1.5 for h in have) for s in (-1, 1)):
            return True
    return False


def _fold_sidebands(tones):
    """An AM tone (Japan 16 Hz, India 25 Hz) shows as carrier ± m: fold the sidebands into the carrier."""
    tones = sorted(tones, key=lambda x: -x["contrast_db"])
    gone = set()
    for ci, c in enumerate(tones):
        if ci in gone:
            continue
        for li, lo in enumerate(tones):
            m = c["freq"] - lo["freq"]
            if li in gone or li == ci or not 5 < m < 30:
                continue
            hi = [k for k, x in enumerate(tones) if k not in gone and k != ci and abs(x["freq"] - c["freq"] - m) <= 2]
            if hi:
                gone.update({li, hi[0]})
                c["modulation_hz"] = round(m, 1)
                c["mask"] = c["mask"] | lo["mask"] | tones[hi[0]]["mask"]
                break
    return [x for k, x in enumerate(tones) if k not in gone]


def _group_tones(tones):
    tones = _fold_sidebands(tones)
    n = len(tones)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            a, b = tones[i]["mask"], tones[j]["mask"]
            if (a & b).sum() / max(1, (a | b).sum()) >= 0.6:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(tones[i])
    out = []
    for g in groups.values():
        g = sorted(g, key=lambda x: x["freq"])
        mod = next((x["modulation_hz"] for x in g if x.get("modulation_hz")), None)
        mask = np.any([x["mask"] for x in g], axis=0)
        out.append({"freqs": [x["freq"] for x in g], "mask": mask, "modulation_hz": mod,
                    "pure": all(x["pure"] for x in g)})
    return out


def _cadence(y, freqs, t0, t1, coverage=1.0):
    """On/off cycles of a tone group between t0 and t1 (seconds), from a 40 ms STFT.

    coverage = fraction of [t0, t1] in which the steady-tone pass saw the tone; "continuous"
    needs it high, so a gated tone buried in noise is never mistaken for a dial tone."""
    a, b = max(0, int((t0 - 0.5) * SR)), min(len(y), int((t1 + 0.5) * SR))
    spec = _stft_db(y[a:b], 0.04, 0.01, 1024, min(freqs) - 25, max(freqs) + 25)
    if spec is None or spec[2].shape[1] < 10:
        return {"continuous": False, "cycles": [], "span_s": 0.0}
    _, t, db = spec
    # ~70 ms smoothing hides AM ripple (16/25 Hz) but keeps 0.2 s gaps
    e = 10 * np.log10(uniform_filter1d(np.sum(10 ** (db / 10), axis=0), 7) + 1e-20)
    top = np.percentile(e, 95)
    on = median_filter(e >= top - 6.0, size=5)
    runs = _runs(on)
    span = float(t[-1] - t[0])
    if not runs:
        return {"continuous": False, "cycles": [], "span_s": span}
    hop = float(t[1] - t[0])
    longest = float(max(r[1] - r[0] for r in runs) * hop)
    if coverage >= 0.85 and (np.percentile(e, 10) > top - 12.0 or (len(runs) == 1 and longest >= 0.9 * (t1 - t0))):
        return {"continuous": True, "cycles": [], "span_s": round(longest, 2)}
    if np.percentile(e, 10) > top - 12.0:          # too little on/off contrast to read a cadence
        return {"continuous": False, "cycles": [], "span_s": span}
    cycles = []   # (on, following off); an "on" cut by the window start has no known length
    for (s0, e0), (s1, _) in zip(runs, runs[1:]):
        if s0 > 0:
            cycles.append((round(float((e0 - s0) * hop), 3), round(float((s1 - e0) * hop), 3)))
    return {"continuous": False, "cycles": cycles, "span_s": span}


def _cadence_score(cycles, pattern):
    if not cycles:
        return 0.0

    def ok(obs, ref):
        return abs(obs - ref) <= max(0.1, 0.25 * ref)

    k = len(pattern)
    best = 0.0
    for r in range(k):
        hits = [ok(on, pattern[(i + r) % k][0]) and ok(off, pattern[(i + r) % k][1])
                for i, (on, off) in enumerate(cycles)]
        best = max(best, float(np.mean(hits)))
    return best


def _match_plan(freqs, cad):
    out = []
    for p in PHONE_TONES:
        if len(p["freqs"]) != len(freqs):
            continue
        err = max(abs(a - b) for a, b in zip(sorted(freqs), p["freqs"]))
        if err > TONE_FREQ_TOL_HZ:
            continue
        if p["cadence"] is None:
            if not cad["continuous"] or cad["span_s"] < 2.0:
                continue
            score = 1.0
        else:
            if cad["continuous"]:
                continue
            score = _cadence_score(cad["cycles"], p["cadence"])
            if score < 0.75:
                continue
        n = len(cad["cycles"])
        conf = (0.5 if p["cadence"] is None else 0.35 + 0.1 * min(n, 4)) * score * (1 - err / (3 * TONE_FREQ_TOL_HZ))
        out.append({"name": p["name"], "kind": p["kind"], "regions": p["regions"],
                    "plan_freqs_hz": list(p["freqs"]),
                    "plan_cadence_s": [list(c) for c in p["cadence"]] if p["cadence"] else "continuous",
                    "freq_error_hz": round(err, 1), "cadence_score": round(score, 2),
                    "confidence": round(min(0.8, conf), 3)})
    return sorted(out, key=lambda m: -m["confidence"])


def _regular(cycles, min_cycles=3, max_cv=0.2):
    c = np.asarray([x for x in cycles if x[0] >= 0.1 and x[1] >= 0.1], float)
    if len(c) < min_cycles:
        return False
    cv = c.std(axis=0) / c.mean(axis=0)
    return bool(np.all(cv <= max_cv))


def detect_phone_tones(y8, exclude=()):
    tones, t = _steady_tones(y8)
    if not tones:
        return []
    events = []
    for g in _group_tones(tones):
        idx = np.flatnonzero(g["mask"])
        t0, t1 = float(t[idx[0]]), float(t[idx[-1]])
        if any(s <= t1 and t0 <= e for s, e in exclude):     # inside a siren: not a phone tone
            continue
        if not g["pure"] or len(g["freqs"]) > 2:
            continue
        cad = _cadence(y8, g["freqs"], t0, t1, coverage=float(g["mask"][idx[0]:idx[-1] + 1].mean()))
        matches = _match_plan(g["freqs"], cad)
        events.append({
            "start": round(t0, 2), "end": round(t1, 2),
            "freqs_hz": [round(f, 1) for f in g["freqs"]], "modulation_hz": g["modulation_hz"],
            "continuous": cad["continuous"], "cycles_s": [list(c) for c in cad["cycles"][:12]],
            "matches": matches[:4],
            "best": matches[0]["name"] if matches else None,
            "regions": matches[0]["regions"] if matches else None,
            "confidence": matches[0]["confidence"] if matches else 0.0,
        })
    # Unmatched steady tones are noise for the analyst unless they repeat with a regular cadence.
    events = [e for e in events if e["matches"] or _regular(e["cycles_s"])]
    for i, e in enumerate(sorted(events, key=lambda e: e["start"])):
        e["id"] = i + 1
    return sorted(events, key=lambda e: e["start"])


# ----------------------------------------------------------------------------- sirens

def _pitch_track(y8):
    spec = _stft_db(y8, 0.064, 0.016, 2048, 300.0, 2500.0)
    if spec is None:
        return None, None
    f, t, db = spec
    df = f[1] - f[0]
    floor = np.median(db, axis=0)
    i = np.argmax(db, axis=0)
    p = np.full(db.shape[1], np.nan)
    for j in range(db.shape[1]):
        if db[i[j], j] - floor[j] >= SIREN_CONTRAST_DB:
            p[j] = _interp(db[:, j], i[j], df, f[0])
    return t, p


def _interval_hint(ratio):
    for lo, hi, hint in INTERVAL_HINTS:
        if lo <= ratio <= hi:
            return hint
    return None


def _classify_run(tt, ff):
    lf = np.log(ff)
    dt = float(np.median(np.diff(tt)))
    # --- hi-lo: two discrete pitches, alternating
    lo_c, hi_c = np.percentile(lf, 15), np.percentile(lf, 85)
    for _ in range(10):
        lab = np.abs(lf - hi_c) < np.abs(lf - lo_c)
        if lab.all() or (~lab).all():
            break
        lo_c, hi_c = float(np.median(lf[~lab])), float(np.median(lf[lab]))
    ratio = float(np.exp(hi_c - lo_c))
    near = np.minimum(np.abs(lf - lo_c), np.abs(lf - hi_c)) <= 0.025
    if 1.06 <= ratio <= 1.6 and near.mean() >= 0.85:
        lab_s = median_filter(lab.astype(int), size=5).astype(bool)
        segs = _runs(lab_s) + _runs(~lab_s)
        dw = sorted(((b - a) * dt for a, b in segs if 0 < a and b < len(lab_s)))
        if len(segs) >= 4 and dw and 0.25 <= np.median(dw) <= 2.0 and np.std(dw) / np.mean(dw) < 0.35:
            return {"type": "hi-lo", "tones_hz": [round(float(np.exp(lo_c)), 1), round(float(np.exp(hi_c)), 1)],
                    "interval_ratio": round(ratio, 3), "interval_hint": _interval_hint(ratio),
                    "dwell_s": round(float(np.median(dw)), 2), "regions": HILO_REGIONS,
                    "confidence": round(min(0.6, 0.3 + 0.05 * len(segs)), 3)}
    # --- sweep: smooth, wide and periodic
    sm = uniform_filter1d(lf, 3)
    lo_f, hi_f = np.percentile(sm, 5), np.percentile(sm, 95)
    if np.exp(hi_f - lo_f) < 1.3 or np.percentile(np.abs(np.diff(sm)), 95) > 0.2:
        return None
    x = sm - sm.mean()
    ac = np.correlate(x, x, "full")[len(x) - 1:]
    ac = ac / (ac[0] + 1e-12)
    pk, _ = find_peaks(ac, height=0.4)
    period = float(pk[0] * dt) if pk.size else None
    dur = float(tt[-1] - tt[0])
    # A single rise/fall is usually an engine revving: a siren repeats its sweep.
    if period is None or dur < 1.5 * period:
        return None
    if period < 0.1:
        kind, conf = "phaser", 0.35
    elif period <= 0.6:
        kind, conf = "yelp", 0.45
    elif period >= 1.5:
        kind, conf = "wail", 0.45 if dur >= 2.5 * period else 0.35
    else:
        kind, conf = "sweep (medium rate)", 0.3
    return {"type": kind, "f_low_hz": round(float(np.exp(lo_f)), 1), "f_high_hz": round(float(np.exp(hi_f)), 1),
            "period_s": round(period, 3), "regions": SWEEP_REGIONS, "confidence": conf}


def detect_sirens(y8):
    t, p = _pitch_track(y8)
    if t is None or len(t) < 10:
        return []
    dt = float(t[1] - t[0])
    valid = ~np.isnan(p)
    filled = median_filter(valid.astype(int), size=7).astype(bool) | valid   # bridge gaps up to ~0.1 s
    out = []
    for a, b in _runs(filled):
        if (b - a) * dt < MIN_SIREN_S or valid[a:b].mean() < 0.8:
            continue
        ok = valid[a:b]
        r = _classify_run(t[a:b][ok], p[a:b][ok])
        if r:
            r.update({"start": round(float(t[a]), 2), "end": round(float(t[b - 1]), 2)})
            out.append(r)
    for i, e in enumerate(out):
        e["id"] = i + 1
    return out


# ----------------------------------------------------------------------------- entry point

def _interpret(phone, sirens):
    if not phone and not sirens:
        return "No telephone call-progress tones or siren patterns detected."
    parts = []
    for e in phone[:4]:
        hz = " + ".join(f"{f:g}" for f in e["freqs_hz"])
        if e["best"]:
            parts.append(f"{e['best']} ({hz} Hz) at {e['start']} s → {e['regions']}")
        else:
            parts.append(f"Unmatched repeating tone {hz} Hz at {e['start']} s")
    for s in sirens[:4]:
        desc = (f"hi-lo siren {s['tones_hz'][0]:g}/{s['tones_hz'][1]:g} Hz" + (f" ({s['interval_hint']})" if s.get("interval_hint") else "")
                if s["type"] == "hi-lo" else f"{s['type']} siren {s['f_low_hz']:g}–{s['f_high_hz']:g} Hz")
        parts.append(f"{desc} at {s['start']} s")
    return "; ".join(parts) + "."


def analyze(y, sr) -> dict:
    y8, _ = decimate_to(np.asarray(y, dtype=np.float32), sr, SR) if sr != SR else (y, sr)
    sirens = detect_sirens(y8)
    phone = detect_phone_tones(y8, exclude=[(s["start"] - 0.5, s["end"] + 0.5) for s in sirens])
    return {"status": "ok", "phone_tones": phone, "sirens": sirens,
            "interpretation": _interpret(phone, sirens), "caveat": CAVEAT}
