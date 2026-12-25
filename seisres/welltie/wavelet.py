"""Wavelet utilities: statistical wavelet, spectra, band / phase summaries, phase rotation.

Phase convention (same as :mod:`seisres.physics.wavelets`): a constant rotation by phi is
``w_phi = w cos(phi) - H[w] sin(phi)`` (positive-frequency coefficients times exp(+i phi)).
A rotation of 180 deg is a polarity reversal.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import hilbert, welch, windows


def ricker(f_hz: float, dt_ms: float, length: int) -> np.ndarray:
    t = (np.arange(length) - length // 2) * dt_ms / 1000.0
    a = (np.pi * f_hz * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def rotate(w: np.ndarray, deg: float) -> np.ndarray:
    """Constant-phase rotation, computed on a zero-padded copy to avoid wrap-around."""
    L = len(w)
    pad = np.pad(np.asarray(w, float), (4 * L, 4 * L))
    an = hilbert(pad)
    return np.real(an * np.exp(1j * np.deg2rad(deg)))[4 * L:5 * L]


def stat_wavelet(traces, dt_ms: float, length: int, nfft: int = 512, nperseg: int = 64) -> np.ndarray:
    """Zero-phase wavelet with amplitude spectrum sqrt(mean Welch power spectrum) of ``traces``.

    Phase is *assumed* zero. The seismic spectrum also contains the reflectivity spectrum (usually
    blue), so the dominant frequency of this wavelet tends to be biased high.
    """
    fs = 1000.0 / dt_ms
    fgrid = np.linspace(0, fs / 2, nfft // 2 + 1)
    psds = []
    for tr in traces:
        x = np.asarray(tr, float)
        x = x[np.isfinite(x)]
        if len(x) < 2 * nperseg:
            continue
        f, p = welch(x - x.mean(), fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2, detrend="constant")
        psds.append(np.interp(fgrid, f, p))
    if not psds:
        raise RuntimeError("Not enough finite samples for a statistical wavelet.")
    amp = np.sqrt(np.mean(psds, axis=0))
    wf = np.fft.fftshift(np.fft.irfft(amp, n=nfft))
    c, h = nfft // 2, length // 2
    w = wf[c - h:c + h + 1] * windows.tukey(length, alpha=0.3)
    return w / (np.max(np.abs(w)) + 1e-30)


def spectrum(w: np.ndarray, dt_ms: float, nfft: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """One-sided spectrum with the wavelet's centre sample at time zero."""
    pad = np.zeros(nfft)
    pad[:len(w)] = w
    pad = np.roll(pad, -(len(w) // 2))
    return np.fft.rfftfreq(nfft, d=dt_ms / 1000.0), np.fft.rfft(pad)


def band_metrics(f: np.ndarray, amp: np.ndarray, drop_db: float = 6.0, fmin: float = 3.0) -> dict:
    a = amp / (amp.max() + 1e-30)
    thr = 10 ** (-drop_db / 20)
    k = int(np.argmax(np.where(f >= fmin, a, 0)))
    lo = hi = k
    while lo > 0 and a[lo - 1] >= thr:
        lo -= 1
    while hi < len(a) - 1 and a[hi + 1] >= thr:
        hi += 1
    return dict(f_peak_hz=float(f[k]), f_lo_hz=float(f[lo]), f_hi_hz=float(f[hi]), bandwidth_hz=float(f[hi] - f[lo]),
                f_centroid_hz=float(np.sum(f * a ** 2) / np.sum(a ** 2)), drop_db=drop_db)


def phase_summary(w: np.ndarray, dt_ms: float, drop_db: float = 10.0) -> dict:
    """Fit phase(f) = phi0 - 2 pi f tau in the -drop_db band (weights = amplitude)."""
    f, W = spectrum(w, dt_ms)
    a = np.abs(W) / np.abs(W).max()
    bm = band_metrics(f, a, drop_db)
    sel = (f >= bm["f_lo_hz"]) & (f <= bm["f_hi_hz"])
    out = dict(bm)
    out.update(phi0_deg=np.nan, tau_ms=np.nan, polarity_reversed=None, phi0_effective_deg=np.nan,
               peak_lag_ms=float((np.argmax(np.abs(w)) - len(w) // 2) * dt_ms))
    if sel.sum() < 4:
        return out
    ph = np.unwrap(np.angle(W[sel]))
    A = np.column_stack([np.ones(sel.sum()), -2 * np.pi * f[sel]])
    coef, *_ = np.linalg.lstsq(A * a[sel, None], ph * a[sel], rcond=None)
    phi0 = (np.rad2deg(coef[0]) + 180) % 360 - 180
    rev = abs(phi0) > 90
    out.update(phi0_deg=float(phi0), tau_ms=float(coef[1] * 1000), polarity_reversed=bool(rev),
               phi0_effective_deg=float(phi0 - np.sign(phi0) * 180 if rev else phi0))
    return out


def resolution_summary(v_m_s: float, f_hz: float) -> dict:
    if not (np.isfinite(v_m_s) and np.isfinite(f_hz) and f_hz > 0):
        return {}
    lam = v_m_s / f_hz
    return dict(velocity_m_s=v_m_s, f_hz=f_hz, wavelength_m=lam, lambda_over_4_m=lam / 4, lambda_over_8_m=lam / 8)
