"""Depth-interface reflectivity -> seismic time grid.

``to_seismic_grid(method="sinc")`` (default) places every reflection coefficient on the 4 ms grid with a
Hann-windowed sinc at its true, sub-sample interface time, so that for any wavelet band-limited below
Nyquist ``(w * r)[k] = sum_i R_i w(t_k - t_i)`` (the exact synthetic). ``method="bin_sum"`` is the legacy
boxcar summation into [t_k - dt/2, t_k + dt/2): it keeps every coefficient (sum ~ 0.5 delta ln AI) but
quantises interface times to +-dt/2, which for a 20-70 Hz wavelet gives ~60 % synthetic error.

A grid sample is *valid* only if at least ``coverage_min`` of the log interfaces around it are QC-good,
so partially missing log intervals do not masquerade as low reflectivity. ``aliasing_check`` measures
the error of any binned series against the exact continuous-time synthetic.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve, resample


def to_seismic_grid(t_if_ms: np.ndarray, rc: np.ndarray, ok: np.ndarray, grid_ms: np.ndarray,
                    coverage_min: float, method: str = "sinc", half_samples: int = 16) -> tuple[np.ndarray, np.ndarray, dict]:
    """Reflectivity on the seismic grid.

    method="sinc" (default): band-limited resampling r[k] = sum_i R_i h(t_k - t_i), h = Hann-windowed
        sinc with cut-off at Nyquist. For any wavelet band-limited below Nyquist, (w * r)[k] equals the
        exact synthetic sum_i R_i w(t_k - t_i) up to the kernel truncation error, i.e. every coefficient
        keeps its true (sub-sample) time. Validity: the h^2-weighted fraction of QC-good interfaces
        around t_k must be >= coverage_min.
    method="bin_sum": legacy boxcar summation into [t_k - dt/2, t_k + dt/2) (timing quantised to +-dt/2).
    """
    grid_ms = np.asarray(grid_ms, float)
    dt = float(grid_ms[1] - grid_ms[0])
    n = len(grid_ms)
    finite = np.isfinite(t_if_ms)
    tf = t_if_ms[finite]
    okf = np.asarray(ok, bool)[finite]
    rcf = np.where(okf, np.nan_to_num(rc[finite]), 0.0)
    if method == "bin_sum":
        idx = np.floor((tf - (grid_ms[0] - dt / 2)) / dt).astype(int)
        inb = (idx >= 0) & (idx < n)
        n_all = np.bincount(idx[inb], minlength=n).astype(float)
        n_good = np.bincount(idx[inb], weights=okf[inb].astype(float), minlength=n)
        s = np.bincount(idx[inb], weights=rcf[inb], minlength=n)
        valid = (n_all > 0) & (n_good >= coverage_min * n_all)
    elif method == "sinc":
        s = np.zeros(n)
        w_all = np.zeros(n)
        w_good = np.zeros(n)
        kc = np.round((tf - grid_ms[0]) / dt).astype(int)
        for off in range(-half_samples, half_samples + 1):
            k = kc + off
            m = (k >= 0) & (k < n)
            u = (grid_ms[k[m]] - tf[m]) / dt
            h = np.sinc(u) * 0.5 * (1.0 + np.cos(np.pi * u / (half_samples + 1)))
            np.add.at(s, k[m], rcf[m] * h)
            np.add.at(w_all, k[m], h ** 2)
            np.add.at(w_good, k[m], okf[m] * h ** 2)
        # a grid sample needs log support at sub-sample distance (otherwise only sinc tails reach it)
        idx = np.floor((tf - (grid_ms[0] - dt / 2)) / dt).astype(int)
        inb = (idx >= 0) & (idx < n)
        n_all = np.bincount(idx[inb], minlength=n).astype(float)
        valid = (n_all > 0) & (w_good >= coverage_min * np.maximum(w_all, 1e-30))
    else:
        raise ValueError(f"Unknown method {method!r}")
    r = np.where(valid, s, np.nan)
    info = {"method": method, "coverage_min": coverage_min, "n_grid": n, "n_valid": int(valid.sum()),
            "median_interfaces_per_bin": float(np.median(n_all[n_all > 0])) if (n_all > 0).any() else 0.0}
    return r, valid, info


def upsampled(w: np.ndarray, dt_ms: float, factor: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Band-limited (FFT) upsampling of a sampled wavelet; returns (lags_ms, values)."""
    L = len(w)
    pad = np.pad(w, (L, L))
    up = resample(pad, len(pad) * factor)
    lags = (np.arange(len(up)) / factor - (L + L // 2)) * dt_ms
    return lags, up


def exact_synthetic(t_if_ms: np.ndarray, rc: np.ndarray, grid_ms: np.ndarray, w: np.ndarray, dt_ms: float) -> np.ndarray:
    """s(t_k) = sum_i R_i w(t_k - t_i) with w evaluated at the true (unbinned) delays."""
    lags, wu = upsampled(w, dt_ms)
    half = (len(w) // 2 + 1) * dt_ms
    out = np.zeros(len(grid_ms))
    for ti, ri in zip(t_if_ms, rc):
        k0, k1 = np.searchsorted(grid_ms, [ti - half, ti + half])
        if k1 > k0:
            out[k0:k1] += ri * np.interp(grid_ms[k0:k1] - ti, lags, wu, left=0.0, right=0.0)
    return out


def aliasing_check(t_if_ms, rc, ok, grid_ms, r_binned, valid, w, dt_ms) -> dict:
    """Relative L2 difference between binned-then-convolved and exact synthetics on fully valid samples."""
    from scipy.ndimage import binary_erosion

    m = np.asarray(ok, bool) & np.isfinite(t_if_ms)
    exact = exact_synthetic(t_if_ms[m], rc[m], grid_ms, w, dt_ms)
    binned = fftconvolve(np.where(valid, r_binned, 0.0), w, mode="same")
    sup = binary_erosion(valid, np.ones(len(w), bool), border_value=0)
    if sup.sum() < 10:
        return {"rel_l2_error": None, "corr": None, "n": int(sup.sum())}
    e, b = exact[sup], binned[sup]
    return {"rel_l2_error": float(np.linalg.norm(b - e) / np.linalg.norm(e)),
            "corr": float(np.corrcoef(b, e)[0, 1]), "n": int(sup.sum())}
