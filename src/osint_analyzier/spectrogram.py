"""High-resolution spectrogram rendering (full band, ENF zoom, aircraft low band)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import spectrogram as _spectrogram  # noqa: E402

from .audio import decimate_to  # noqa: E402

DPI = 140


def _stft_db(y, sr, nperseg, noverlap, nfft=None):
    f, t, sxx = _spectrogram(y, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap,
                             nfft=nfft, scaling="density", mode="psd")
    return f, t, 10 * np.log10(sxx + 1e-20)


def _axes_meta(fig, ax, t0, t1, f0, f1, path) -> dict:
    """Plot-area geometry so the web UI can map time/frequency to pixels."""
    pos = ax.get_position()
    w, h = fig.get_size_inches() * fig.dpi
    return {
        "file": Path(path).name,
        "width": int(round(w)), "height": int(round(h)),
        # fractions measured from the top-left of the image
        "plot_left": pos.x0, "plot_right": pos.x1,
        "plot_top": 1 - pos.y1, "plot_bottom": 1 - pos.y0,
        "t_min": float(t0), "t_max": float(t1), "f_min": float(f0), "f_max": float(f1),
    }


MAX_FRAMES = 4000


def _cap_overlap(n, nperseg, noverlap, max_frames=MAX_FRAMES):
    """Limit the number of STFT frames for long recordings (keeps PNG rendering fast)."""
    hop = max(nperseg - noverlap, int(np.ceil(n / max_frames)))
    return max(0, nperseg - hop)


def _robust_clim(db):
    lo, hi = np.percentile(db, [5, 99.7]) if db.size else (-120, 0)
    return lo, hi


def render_band(y, sr, path, fmin, fmax, title, target_sr=None, window_s=0.05, overlap=0.75,
                nfft_factor=1, cmap="magma", figsize=(16, 5.5), markers=None) -> dict:
    if target_sr and target_sr < sr:
        y, sr = decimate_to(y, sr, target_sr)
    nperseg = max(64, int(sr * window_s))
    nperseg = min(nperseg, max(64, len(y)))
    noverlap = _cap_overlap(len(y), nperseg, int(nperseg * overlap))
    nfft = int(2 ** np.ceil(np.log2(nperseg * nfft_factor)))
    f, t, db = _stft_db(y, sr, nperseg, noverlap, nfft)
    sel = (f >= fmin) & (f <= fmax)
    f, db = f[sel], db[sel]
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)
    vmin, vmax = _robust_clim(db)
    t_max = len(y) / sr
    ax.imshow(db, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
              extent=[0, t_max, f[0] if f.size else fmin, f[-1] if f.size else fmax], interpolation="nearest")
    for m in markers or []:
        ax.axvspan(m["start"], m["end"], color="cyan", alpha=0.12)
        ax.axvline(m["center"], color="cyan", lw=0.8, ls="--")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(title)
    fig.tight_layout()
    meta = _axes_meta(fig, ax, 0, t_max, f[0] if f.size else fmin, f[-1] if f.size else fmax, path)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return meta


def render_enf(y, sr, path, figsize=(16, 9)) -> dict:
    """4x2 grid zooming on 50 Hz and 60 Hz families (fundamental + 3 harmonics)."""
    yd, sd = decimate_to(y, sr, 1000) if sr > 1000 else (y, sr)
    duration = len(yd) / sd
    win_s = min(8.0, max(1.0, duration / 8))
    nperseg = int(sd * win_s)
    nfft = int(2 ** np.ceil(np.log2(nperseg * 4)))
    nperseg = min(nperseg, len(yd))
    f, t, db = _stft_db(yd, sd, nperseg, _cap_overlap(len(yd), nperseg, int(nperseg * 0.875)), nfft)
    fig, axes = plt.subplots(2, 4, figsize=figsize, dpi=DPI, sharex=True)
    for row, base in enumerate((50, 60)):
        for k in range(1, 5):
            ax = axes[row, k - 1]
            c = base * k
            half = 2.5 * k if k > 1 else 5.0  # 45-55 / 55-65 for the fundamental
            sel = (f >= c - half) & (f <= c + half)
            if not sel.any():
                ax.set_visible(False)
                continue
            d = db[sel]
            vmin, vmax = _robust_clim(d)
            ax.imshow(d, origin="lower", aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax,
                      extent=[0, duration, f[sel][0], f[sel][-1]], interpolation="nearest")
            ax.axhline(c, color="w", lw=0.5, ls=":")
            ax.set_title(f"{base} Hz grid · harmonic {k} ({c} Hz)", fontsize=9)
            if k == 1:
                ax.set_ylabel("Hz")
            if row == 1:
                ax.set_xlabel("Time (s)")
    fig.suptitle("ENF zoom: 50 Hz family (top) vs 60 Hz family (bottom)")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    w, h = fig.get_size_inches() * fig.dpi
    plt.close(fig)
    return {"file": Path(path).name, "width": int(w), "height": int(h), "t_min": 0.0, "t_max": duration}


def render_enf_track(times, freqs, nominal, path, figsize=(16, 3.5)) -> dict | None:
    if times is None or len(times) == 0:
        return None
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)
    ax.plot(times, freqs, color="#2b8cbe", lw=1.2)
    if nominal:
        ax.axhline(nominal, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("ENF (Hz)")
    ax.set_title(f"Extracted ENF track (nominal {nominal} Hz)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    meta = _axes_meta(fig, ax, times[0], times[-1], float(np.min(freqs)), float(np.max(freqs)), path)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return meta


def render_enf_match(overlay: dict, label: str, path, figsize=(16, 3.5)) -> dict | None:
    """The clip's ENF track drawn over the grid log at the best-matching time."""
    if not overlay or not overlay.get("t"):
        return None
    t = np.asarray(overlay["t"], float)
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)
    ax.plot(t, overlay["reference"], color="#9aa5b5", lw=3.0, label=f"Grid log: {label}")
    ax.plot(t, overlay["clip"], color="#d6336c", lw=1.2, label="This recording")
    ax.set_xlabel("Time into recording (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title("ENF match: recording vs grid log at the best-fitting time")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    lo = float(min(np.min(overlay["clip"]), np.min(overlay["reference"])))
    hi = float(max(np.max(overlay["clip"]), np.max(overlay["reference"])))
    meta = _axes_meta(fig, ax, t[0], t[-1], lo, hi, path)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return meta


def render_all(y, sr, out_dir, aircraft_markers=None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nyq = sr / 2
    specs = {}
    specs["full"] = render_band(y, sr, out_dir / "spectrogram_full.png", 0, nyq,
                                f"Full spectrum (0–{int(nyq)} Hz)", window_s=0.032, cmap="magma")
    specs["enf"] = render_enf(y, sr, out_dir / "spectrogram_enf.png")
    specs["aircraft"] = render_band(y, sr, out_dir / "spectrogram_aircraft.png", 20, 500,
                                    "Low-frequency aircraft / propeller band (20–500 Hz)",
                                    target_sr=2000, window_s=0.5, overlap=0.9, nfft_factor=4,
                                    cmap="inferno", markers=aircraft_markers)
    if nyq > 2000:
        specs["bird"] = render_band(y, sr, out_dir / "spectrogram_bird.png", 1000, min(12000, nyq),
                                    "Bird band (1–12 kHz)", window_s=0.02, cmap="magma")
    return specs
