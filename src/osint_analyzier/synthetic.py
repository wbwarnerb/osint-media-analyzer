"""Synthetic test signals: ENF hum + harmonics, Doppler aircraft pass, bird-like chirps, noise."""
from __future__ import annotations

import numpy as np

C = 343.0


def doppler_tone(t, f0, speed, altitude, t_ca, harmonics=(1, 2, 3), amps=(1.0, 0.6, 0.35)):
    """Overhead pass of a tonal source (propeller blade-pass) with physically modelled Doppler."""
    x = speed * (t - t_ca)
    r = np.sqrt(x ** 2 + altitude ** 2)
    v_r = -speed * x / r                      # radial velocity toward listener (+ approaching)
    fr = 1.0 / (1.0 - v_r / C)                # Doppler factor
    env = (altitude / r) ** 1.2
    sr = 1.0 / (t[1] - t[0])
    out = np.zeros_like(t)
    for k, a in zip(harmonics, amps):
        phase = 2 * np.pi * np.cumsum(k * f0 * fr) / sr
        out += a * np.sin(phase)
    return out * env


def make_test_signal(duration=60.0, sr=16000, grid=60, seed=7, hum_amp=0.05, aircraft=True, birds=True,
                     noise_amp=0.01):
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * sr)) / sr
    # ENF with realistic slow wander (±20 mHz)
    wander = 0.015 * np.sin(2 * np.pi * t / 23.0) + 0.008 * np.sin(2 * np.pi * t / 7.3 + 1.0)
    phase = 2 * np.pi * np.cumsum(grid + wander) / sr
    y = hum_amp * (np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.3 * np.sin(3 * phase) + 0.2 * np.sin(4 * phase))
    if aircraft:
        y += 0.25 * doppler_tone(t, f0=95.0, speed=70.0, altitude=150.0, t_ca=duration * 0.5)
    if birds and sr >= 16000:
        for c in np.linspace(5, duration - 5, int(duration / 4)):
            n = int(0.12 * sr)
            s = int(c * sr)
            tt = np.arange(n) / sr
            f = 3500 + 1500 * tt / tt[-1]
            y[s:s + n] += 0.05 * np.sin(2 * np.pi * np.cumsum(f) / sr) * np.hanning(n)
    y += noise_amp * rng.standard_normal(len(t))
    return (y / max(1.0, np.max(np.abs(y)) * 1.05)).astype(np.float32), sr
