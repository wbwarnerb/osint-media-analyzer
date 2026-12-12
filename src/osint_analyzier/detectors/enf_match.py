"""Match an ENF track against grid-frequency logs to find which grid it came from and when.

The track is slid along each grid's 1 Hz log over a search window and every position is scored by the
RMSE between the clip's frequencies and the log's (absolute values, not just shape: an audio clock
error of 100 ppm shifts ENF by only 5 mHz, so a real match sits within a few mHz). Plain correlation is
not used to rank, because grid frequency wanders like a random walk and random walks correlate with
each other easily; calibration on real GB data showed time-reversed decoys reaching r = 0.99.

What tells a real match from luck is uniqueness: how much worse the best *other* time fits
(`uniqueness` = runner-up RMSE / best RMSE, with the runner-up at least one clip-length away).
Calibrated on November 2026 GB data with 2-7 mHz of measurement noise: true matches reach a median
ratio of 1.6-1.8 at 2 min and 2-3 at 3-5 min, while decoys stayed at or below about 1.4.
Everything runs on FFT-based sliding sums: a month of 1 s data takes well under a second per grid.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
from scipy.signal import fftconvolve

from . import enf_grids

MIN_SECONDS_TO_TIMESTAMP = 60     # below this, a time match is not trustworthy at all
POSSIBLE_SECONDS = 90
SOLID_SECONDS = 180               # at or above this, a clear match can be called confident
POSSIBLE_UNIQUENESS = 1.5
MATCH_UNIQUENESS = 1.8
NOISY_MHZ = 8.0                   # track noise above this swamps the grid's own second-to-second wander
MIN_VAR_HZ2 = (0.0005) ** 2       # flatter windows (stuck sensors, filled gaps) are not scored
STFT_WINDOW_S = 4.0               # enf.enf_track's analysis window: the reference is smoothed to match


def _resample_track(times, freqs):
    t = np.asarray(times, float)
    f = np.asarray(freqs, float)
    grid = np.arange(np.round(t[0]), np.round(t[-1]) + 1e-9, 1.0)
    return grid, np.interp(grid, t, f)


def _smooth(ref: np.ndarray, window_s: float) -> np.ndarray:
    """Hann-weighted moving average (NaN-aware), mimicking the STFT window the track was measured with."""
    n = max(1, int(round(window_s)))
    if n <= 1:
        return ref.astype(float)
    w = np.hanning(n + 2)[1:-1]
    w /= w.sum()
    ok = np.isfinite(ref)
    num = fftconvolve(np.where(ok, ref, 0.0), w, mode="same")
    den = fftconvolve(ok.astype(float), w, mode="same")
    out = np.where(den > 0.5, num / np.maximum(den, 1e-9), np.nan)
    return out


def sliding_scores(q: np.ndarray, ref: np.ndarray, nominal: float = 50.0):
    """Absolute RMSE, Pearson r and mean offset of q against every window of ref (NaN-aware).

    Works on deviations from nominal to avoid cancellation in the running sums. Returns arrays of length
    len(ref) - len(q) + 1; windows containing any NaN, or with almost no variation, are NaN.
    """
    n = len(q)
    ok = np.isfinite(ref)
    r0 = np.where(ok, ref - nominal, 0.0).astype(float)
    bad = np.concatenate([[0], np.cumsum(~ok)])
    win_bad = bad[n:] - bad[:-n]
    c1 = np.concatenate([[0.0], np.cumsum(r0)])
    c2 = np.concatenate([[0.0], np.cumsum(r0 * r0)])
    s1 = c1[n:] - c1[:-n]
    s2 = c2[n:] - c2[:-n]
    qd = np.asarray(q, float) - nominal
    qm = qd.mean()
    cross = fftconvolve(r0, qd[::-1], mode="valid")     # sum(w * q) for every window
    mse = (s2 - 2 * cross + float(np.sum(qd * qd))) / n
    rmse = np.sqrt(np.maximum(mse, 0.0))
    wm = s1 / n
    wvar = s2 / n - wm * wm
    qvar = float(np.var(qd))
    cov = cross / n - wm * qm
    r = np.clip(cov / (np.sqrt(np.maximum(wvar, 0.0) * qvar) + 1e-15), -1.0, 1.0)
    offset = wm - qm
    invalid = (win_bad > 0) | (wvar < MIN_VAR_HZ2)
    for arr in (r, rmse, offset):
        arr[invalid] = np.nan
    return rmse, r, offset


def _distinct(order, exclusion, k):
    picked = []
    for i in order:
        i = int(i)
        if all(abs(i - j) >= exclusion for j in picked):
            picked.append(i)
            if len(picked) == k:
                break
    return picked


def variability(q: np.ndarray, ref_smoothed: np.ndarray, noise_hz: float) -> dict:
    """Where the clip's swing (max-min over its length) falls among the grid's own swings of that length."""
    n = len(q)
    ref = ref_smoothed[np.isfinite(ref_smoothed)]
    if len(ref) < n * 20:
        return {}
    step = max(1, len(ref) // 20000)
    starts = np.arange(0, len(ref) - n, step)
    view = np.lib.stride_tricks.sliding_window_view(ref, n)[starts]
    swings = view.max(1) - view.min(1)
    clip_swing = float(q.max() - q.min())
    # measurement noise inflates the clip's swing by roughly 2-3 sigma; discount it
    adj = max(0.0, clip_swing - 2.5 * noise_hz)
    pct = float(np.mean(swings <= adj) * 100)
    return {"clip_swing_hz": round(clip_swing, 4), "clip_swing_noise_adjusted_hz": round(adj, 4),
            "grid_median_swing_hz": round(float(np.median(swings)), 4),
            "grid_p95_swing_hz": round(float(np.quantile(swings, 0.95)), 4),
            "percentile": round(pct, 1)}


def match_grid(times, freqs, grid: str, start: datetime, end: datetime, noise_hz: float = 0.0,
               top_n: int = 5, client=None, progress=None, allow_download: bool = True) -> dict:
    """Search one grid's log between start and end for the best alignment of the track."""
    info = enf_grids.GRIDS[grid]
    tgrid, q = _resample_track(times, freqs)
    n = len(q)
    clip_s = float(tgrid[-1] - tgrid[0] + 1)
    # The clip must fit entirely inside the window, so extend the end by its length.
    data = enf_grids.load_range(grid, start, end + timedelta(seconds=clip_s), client=client,
                                progress=progress, allow_download=allow_download)
    out = {"grid": grid, "grid_name": info["name"], "covers": info["covers"], "publisher": info["publisher"],
           "source_url": info["url"], "window_start": start.isoformat(), "window_end": end.isoformat(),
           "days_loaded": len(data["days_loaded"]), "days_missing": data["days_missing"],
           "notes": data["notes"]}
    ref = _smooth(np.asarray(data["freqs"], float), STFT_WINDOW_S)
    if np.isfinite(ref).sum() < n * 2:
        out.update(status="no_data", message=f"No {info['name']} frequency data for this window"
                   + (f" ({'; '.join(data['notes'])})" if data["notes"] else "") + ".")
        return out
    rmse, r, offset = sliding_scores(q, ref, info["nominal"])
    usable = np.isfinite(rmse)
    out["positions_searched"] = int(usable.sum())
    if not usable.any():
        out.update(status="no_data", message="The log had no usable stretch for this window.")
        return out
    cost = np.where(usable, rmse, np.inf)
    picks = _distinct(np.argsort(cost), max(5, n), top_n)
    tz = ZoneInfo(info["local_tz"])
    matches = []
    for i in picks:
        if not np.isfinite(cost[i]):
            break
        t = datetime.fromtimestamp(data["start"] + i - tgrid[0], tz=timezone.utc)   # recording start (t=0)
        matches.append({"start_utc": t.isoformat(timespec="seconds"),
                        "start_local": t.astimezone(tz).isoformat(timespec="seconds"),
                        "pearson_r": round(float(r[i]), 4), "rmse_mhz": round(float(rmse[i]) * 1000, 2),
                        "offset_mhz": round(float(offset[i]) * 1000, 2), "_i": i})
    best = matches[0]
    b_rmse = float(cost[picks[0]])
    second = float(cost[picks[1]]) if len(picks) > 1 and np.isfinite(cost[picks[1]]) else None
    # positions (at least one clip-length from the best) fitting within 10% of the best
    far = np.abs(np.arange(len(cost)) - picks[0]) >= n
    rivals = int(np.sum(far & (cost <= b_rmse * 1.1)))
    # best-match overlay for plotting
    i = best.pop("_i")
    for m in matches[1:]:
        m.pop("_i", None)
    out["overlay"] = {"t": [round(float(v), 1) for v in tgrid], "clip": [round(float(v), 5) for v in q],
                      "reference": [round(float(v), 5) for v in ref[i:i + n]]}
    out.update(status="ok", seconds_compared=n, best=best, top_matches=matches,
               uniqueness=round(second / max(b_rmse, 1e-9), 3) if second is not None else None,
               near_ties=rivals, noise_mhz=round(noise_hz * 1000, 2), variability=variability(q, ref, noise_hz))
    return out


def fit_limit_mhz(noise_mhz: float) -> float:
    """Largest RMSE a true match should have: twice the measurement noise plus ~3 mHz of audio clock error."""
    return float(np.hypot(2 * noise_mhz, 3.0))


def verdict(n_seconds: int, result: dict) -> tuple[str, str]:
    """('match'|'possible'|'ambiguous'|'no_match'|'too_short'|'no_data', explanation) for one grid."""
    if result.get("status") != "ok":
        return ("no_data" if result.get("status") == "no_data" else "no_match"), result.get("message", "")
    b = result["best"]
    rm = b["rmse_mhz"]
    u = result.get("uniqueness") or 1.0
    noise = result.get("noise_mhz") or 0.0
    fits = rm <= fit_limit_mhz(noise)
    ties = result.get("near_ties", 0)
    if n_seconds < MIN_SECONDS_TO_TIMESTAMP:
        why = (f"Only {n_seconds} s of hum: too short to timestamp. Grid frequency wanders like a random walk, so "
               f"a clip this short usually fits some moment by chance. At least {MIN_SECONDS_TO_TIMESTAMP} s is "
               f"needed, ideally {SOLID_SECONDS} s or more.")
        if not fits:
            why += (f" Even so, nothing in this log comes close (best {rm:.1f} mHz against a {fit_limit_mhz(noise):.1f} "
                    "mHz limit), which counts against this grid for the searched dates.")
        return "too_short", why
    if fits and u >= MATCH_UNIQUENESS and n_seconds >= SOLID_SECONDS:
        return "match", (f"Strong, unique match: within {rm:.1f} mHz of the log, and the next-best time fits "
                         f"{u:.1f}× worse.")
    if fits and (u >= MATCH_UNIQUENESS or (u >= POSSIBLE_UNIQUENESS and n_seconds >= POSSIBLE_SECONDS)):
        return "possible", (f"Good match (within {rm:.1f} mHz; next-best time fits {u:.1f}× worse), but with "
                            f"{n_seconds} s of hum treat the time as a lead to check.")
    if noise > NOISY_MHZ:
        return "too_noisy", (f"The hum is too noisy to time-match: each reading is uncertain by about ±{noise:.0f} mHz, "
                             "more than the grid itself moves from second to second. A cleaner or longer recording "
                             "of the hum is needed.")
    if fits:
        return "ambiguous", (f"The clip fits the log closely ({rm:.1f} mHz) at several times ({ties} others within "
                             f"10%), so it cannot be pinned to one. A longer clip would separate them.")
    return "no_match", (f"Nothing in this window fits (closest {rm:.1f} mHz; a true match should be within "
                        f"{fit_limit_mhz(noise):.1f} mHz). Either the recording is not from this grid, or it was made outside "
                        "the searched dates.")


def search_window(report: dict, start: datetime | None = None, end: datetime | None = None,
                  days_before: int = 30) -> tuple[datetime, datetime, str]:
    """Pick the dates to search: explicit dates, else the run's recording/upload time, else none."""
    if start and end:
        return start, end, "dates you chose"
    src = report.get("source") or {}
    inp = report.get("input") or {}
    anchor, why = None, ""
    if inp.get("recording_start"):
        anchor, why = datetime.fromisoformat(inp["recording_start"]), "the file's recording time"
    elif src.get("timestamp"):
        anchor, why = datetime.fromtimestamp(float(src["timestamp"]), tz=timezone.utc), "the post's upload time"
    elif src.get("upload_date"):
        u = str(src["upload_date"]).replace("-", "")
        anchor, why = datetime(int(u[:4]), int(u[4:6]), int(u[6:8]), 23, 59, 59, tzinfo=timezone.utc), "the upload date"
    if anchor is None:
        raise ValueError("No recording or upload date to anchor the search: choose a date range.")
    if anchor.tzinfo is None:
        anchor = anchor.replace(tzinfo=timezone.utc)
    if why == "the file's recording time":
        return anchor - timedelta(days=2), anchor + timedelta(days=2), f"±2 days around {why}"
    return anchor - timedelta(days=days_before), anchor + timedelta(hours=1), f"{days_before} days before {why}"


def match(report: dict, grids: list[str] | None = None, start: datetime | None = None,
          end: datetime | None = None, client=None, progress=None, allow_download: bool = True) -> dict:
    """Run the grid search for a report's ENF track and summarise which grid and time fit best."""
    e = (report.get("detectors") or {}).get("enf") or {}
    tr = e.get("track") or {}
    nominal = e.get("nominal_frequency")
    if nominal not in (50, 60) or not tr.get("freqs"):
        return {"status": "skipped", "message": "No reliable mains hum to match against grid logs."}
    if not (tr.get("quality") or {}).get("reliable", True):
        return {"status": "skipped", "message": "The ENF track is not reliable enough to match against grid logs."}
    candidates = [g for g in (grids or list(enf_grids.GRIDS)) if enf_grids.GRIDS[g]["nominal"] == nominal]
    if not candidates:
        return {"status": "skipped",
                "message": f"No free second-by-second log is available for any {nominal} Hz grid "
                           f"({', '.join(enf_grids.UNAVAILABLE[nominal][:4])}…). Upload a reference CSV instead."}
    try:
        s, t_end, why = search_window(report, start, end)
    except ValueError as ex:
        return {"status": "needs_dates", "message": str(ex)}
    if (t_end - s).days > 92:
        return {"status": "needs_dates", "message": "Search at most 92 days at a time."}
    noise = float(tr.get("noise_hz") or 0.0)
    n = int(round(tr["times"][-1] - tr["times"][0])) + 1
    grids_out = []
    for g in candidates:
        res = match_grid(tr["times"], tr["freqs"], g, s, t_end, noise_hz=noise, client=client,
                         progress=progress, allow_download=allow_download)
        res["verdict"], res["explanation"] = verdict(n, res)
        grids_out.append(res)
    rank = {"match": 0, "possible": 1, "ambiguous": 2, "too_short": 3, "too_noisy": 4, "no_match": 5, "no_data": 6}
    grids_out.sort(key=lambda g: (rank.get(g["verdict"], 9), (g.get("best") or {}).get("rmse_mhz") or 1e9))
    top = grids_out[0]
    others = [g for g in grids_out[1:] if g["verdict"] in ("match", "possible")]
    if top["verdict"] in ("match", "possible") and not others:
        b = top["best"]
        headline = (f"{top['grid_name']} grid, recording started about {b['start_utc'][:19].replace('T', ' ')} UTC "
                    f"({b['start_local'][11:16]} local)" + (" (possible)" if top["verdict"] == "possible" else ""))
        status = top["verdict"]
    elif top["verdict"] in ("match", "possible"):
        headline = "More than one grid fits: " + ", ".join(g["grid_name"] for g in [top, *others])
        status = "ambiguous"
    elif all(g["verdict"] == "too_short" for g in grids_out if g["status"] == "ok") and any(g["status"] == "ok" for g in grids_out):
        headline = f"Clip too short to timestamp ({n} s of hum)"
        status = "too_short"
    elif all(g["verdict"] == "too_noisy" for g in grids_out if g["status"] == "ok") and any(g["status"] == "ok" for g in grids_out):
        headline = f"Hum too noisy to time-match (±{noise * 1000:.0f} mHz per reading)"
        status = "too_noisy"
    elif any(g["verdict"] == "ambiguous" for g in grids_out):
        headline = "Fits several times equally well: " + ", ".join(g["grid_name"] for g in grids_out if g["verdict"] == "ambiguous")
        status = "ambiguous"
    elif any(g["status"] == "ok" for g in grids_out):
        headline = "No convincing match in " + " or ".join(g["grid_name"] for g in grids_out if g["status"] == "ok")
        status = "no_match"
    else:
        headline = "No grid data available for the searched dates"
        status = "no_data"
    return {"status": status, "headline": headline, "seconds_of_hum": n, "window_start": s.isoformat(),
            "window_end": t_end.isoformat(), "window_reason": why, "grids": grids_out,
            "not_covered": enf_grids.UNAVAILABLE.get(nominal, []),
            "searched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
