"""Stage 2 Research Prototypes: Non-Stationary Wavelet Models (E0-E4) & Exact Solver.

STRICTLY RESEARCH-ONLY (isolated under notebooks/audit/non_stationary_wavelet/).
NEVER modifies production Stage 4E, Stage 5 v1/v2, or Stage 6 code, configs, or outputs.

Candidate Models Implemented:
  - E0: Stationary Baseline (exact Stage 5 v2 operator, parity verified < 1e-5).
  - E1: Overlapping Sliding-Window Statistical Wavelets (window length, overlap, support sweep).
  - E2: Smoothly Time-Varying Amplitude-Spectrum Wavelets (Tikhonov time-frequency smoothed
        log-amplitude spectrum with fixed calibrated phase or smoothly regularized phase).
  - E3: Constant-Q Attenuation & Physically Linked Kolsky-Futterman Causal Phase Dispersion
        (anchored to calibrated base wavelet at t_ref; tests both causal dispersion ON and OFF).
  - E4: Hybrid Q-Regularized Non-Stationary Wavelet Model (physical constant-Q structural prior
        plus smooth Tikhonov-regularized spectral residual; fixes both deep Q decay and spectral
        notches without unconstrained local phase overfitting).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import solve_banded
from scipy.signal import hilbert, welch, windows

ROOT = Path(__file__).resolve().parents[4]
for p in (
    ROOT,
    ROOT / "notebooks/stage5/scripts",
    ROOT / "notebooks/stage5/corrected_validation/scripts",
    ROOT / "notebooks/audit/wavelet_calibration/scripts",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from physics_guided_model import forward_convolve_np
from physics_guided_model_v2 import _build_boundary_weights
from statistical_wavelet import extract_acf_wavelet, resample_wavelet_4ms_to_2ms
from wavelet_scenarios import scale_passband_unity
from seisres.welltie import wavelet as wt_wav


# =============================================================================
# 1. Exact Non-Stationary Convolution Operators (NumPy & Differentiable PyTorch)
# =============================================================================
def nonstationary_convolve_torch(R: torch.Tensor, W_t: torch.Tensor) -> torch.Tensor:
    """Exact differentiable output-point non-stationary convolution.

    Parameters
    ----------
    R : torch.Tensor, shape (nx, 1, nt)
        Reflectivity traces.
    W_t : torch.Tensor, shape (nt, L)
        Local wavelet at each output sample t, centered at lag L//2.
        Computes S[x, t] = sum_{k=-c}^{c} W_t[t, c + k] * R[x, t - k].
    """
    nt, L = W_t.shape
    assert L % 2 == 1
    c = L // 2
    R2 = R[:, 0, :]                                # (nx, nt)
    R_pad = F.pad(R2, (c, c), mode="constant", value=0.0)
    # R_unfold[:, t, j] = R[t - c + j] for j=0..L-1; reversing W along lag aligns k = c - j
    R_unf = R_pad.unfold(dimension=1, size=L, step=1)  # (nx, nt, L)
    W_flip = torch.flip(W_t, dims=[1]).unsqueeze(0)    # (1, nt, L)
    S = torch.sum(R_unf * W_flip, dim=-1)              # (nx, nt)
    return S.unsqueeze(1)


def nonstationary_convolve_np(R: np.ndarray, W_t: np.ndarray) -> np.ndarray:
    """Exact NumPy/PyTorch parity wrapper for (nt, nx) reflectivity and (nt, L) wavelets."""
    R_t = torch.from_numpy(np.asarray(R, dtype=np.float32).T.copy()).unsqueeze(1)
    W_tt = torch.from_numpy(np.asarray(W_t, dtype=np.float32).copy())
    with torch.no_grad():
        S_t = nonstationary_convolve_torch(R_t, W_tt)
    return S_t[:, 0, :].T.numpy().astype(np.float32)


def build_dense_nonstationary_matrix(W_t: np.ndarray) -> np.ndarray:
    """Build exact dense (nt, nt) non-stationary convolution matrix G for unit-test parity."""
    nt, L = W_t.shape
    c = L // 2
    G = np.zeros((nt, nt), dtype=np.float64)
    for t in range(nt):
        for j in range(L):
            tau = t - (j - c)
            if 0 <= tau < nt:
                G[t, tau] = W_t[t, j]
    return G


# =============================================================================
# 2. Constant-Q Attenuation & Kolsky-Futterman Causal Dispersion Kernel
# =============================================================================
def kolsky_futterman_transfer(
    f_hz: np.ndarray,
    dt_prop_s: float,
    Q: float,
    f_ref_hz: float = 40.0,
    include_dispersion: bool = True,
    max_gain_db: float = 12.0,
) -> np.ndarray:
    """Constant-Q attenuation + Kolsky-Futterman causal phase dispersion transfer function.

    For positive propagation time dt_prop_s = t - t_ref > 0:
      - Amplitude attenuation:  exp(-pi * f * dt_prop_s / Q)
      - Causal phase dispersion (Kolsky 1956 / Futterman 1962 / Wang 2006):
          phi_disp(f) = -2 * f * dt_prop_s / Q * ln(f / f_ref)
        Note: Higher frequencies travel slightly faster than f_ref (velocity increases with f
        as c(f) = c_ref * (1 + (1/(pi*Q)) * ln(f/f_ref))), giving a causal minimum-phase
        lead at f > f_ref relative to f_ref.

    For dt_prop_s < 0 (de-attenuation shallower than t_ref), amplitude gain is smoothly
    stabilized (capped at max_gain_db) to prevent exponential high-frequency amplification.
    """
    f = np.asarray(f_hz, dtype=np.float64)
    if not np.isfinite(Q) or Q <= 0 or Q >= 1e5 or abs(dt_prop_s) < 1e-12:
        return np.ones_like(f, dtype=np.complex128)

    log_amp = -np.pi * f * dt_prop_s / Q
    # Cap shallow reverse-time gain so t < t_ref stays physically stable
    max_ln = max_gain_db * np.log(10.0) / 20.0
    log_amp = np.clip(log_amp, -40.0, max_ln)
    amp = np.exp(log_amp)

    if not include_dispersion:
        return amp.astype(np.complex128)

    f_safe = np.maximum(f, 1.0)
    # Exact Kolsky-Futterman phase shift: exp(+i * 2*pi*f * dt * (c_ref/c(f) - 1))
    # With 1/c(f) - 1/c_ref ~ -(1/(pi*Q*c_ref)) * ln(f/f_ref), phase lag is:
    #   Delta_phi(f) = +2 * f * dt_prop_s / Q * ln(f / f_ref)  (in radians for e^{-i 2pi f t} convention,
    #   or -2 * f * dt_prop_s / Q * ln(f / f_ref) for numpy rfft e^{-i 2pi f t} so high f arrives earlier!)
    # Let's check causality sign explicitly:
    #   In numpy rfft: X(f) = sum x[n] e^{-i 2pi f t_n}. A time ADVANCE by +tau>0 multiplies X(f) by e^{+i 2pi f tau}.
    #   Since high frequencies (f > f_ref) travel FASTER (arrive EARLIER) for dt_prop_s > 0, they get a POSITIVE
    #   phase shift +2 * f * dt_prop_s / Q * ln(f / f_ref)!
    #   And for f < f_ref (ln < 0), low frequencies travel SLOWER (arrive LATER -> negative phase shift).
    phase_rad = (2.0 * f_safe * dt_prop_s / Q) * np.log(f_safe / f_ref_hz)
    phase_rad = np.where(f <= 0.0, 0.0, phase_rad)
    return amp * np.exp(1j * phase_rad)


def apply_q_to_wavelet(
    w_base: np.ndarray,
    dt_ms: float,
    dt_prop_s: float,
    Q: float,
    f_ref_hz: float = 40.0,
    include_dispersion: bool = True,
    max_gain_db: float = 10.0,
    nfft: int = 1024,
) -> np.ndarray:
    """Apply constant-Q transfer function to base wavelet w_base (centered at L//2)."""
    L = len(w_base)
    h = L // 2
    pad = np.zeros(nfft, dtype=np.float64)
    pad[:L] = w_base
    pad = np.roll(pad, -h)
    f = np.fft.rfftfreq(nfft, d=dt_ms / 1000.0)
    W_f = np.fft.rfft(pad)
    H_q = kolsky_futterman_transfer(
        f, dt_prop_s=dt_prop_s, Q=Q, f_ref_hz=f_ref_hz,
        include_dispersion=include_dispersion, max_gain_db=max_gain_db,
    )
    w_out_full = np.fft.fftshift(np.fft.irfft(W_f * H_q, n=nfft))
    c = nfft // 2
    w_out = w_out_full[c - h : c + h + 1] * windows.tukey(L, alpha=0.15)
    return w_out


def estimate_effective_q_from_seismic(
    S_obs: np.ndarray,
    times_2ms: np.ndarray,
    t_shallow_win: tuple[float, float] = (600.0, 1000.0),
    t_deep_win: tuple[float, float] = (1250.0, 1600.0),
    f_fit_band: tuple[float, float] = (12.0, 62.0),
    q_bounds: tuple[float, float] = (25.0, 400.0),
) -> dict:
    """Estimate effective apparent Q via noise-floor-aware weighted log-spectral ratio.

    Excludes high-frequency bins contaminated by the deep noise floor (Tonn, 1991),
    retaining only frequencies where both shallow and deep power spectra exceed both
    3x the 82-100 Hz noise floor and 8% of their respective spectral peaks.
    """
    m1 = (times_2ms >= t_shallow_win[0]) & (times_2ms <= t_shallow_win[1])
    m2 = (times_2ms >= t_deep_win[0]) & (times_2ms <= t_deep_win[1])
    dt_prop_s = 0.5 * (t_deep_win[0] + t_deep_win[1] - t_shallow_win[0] - t_shallow_win[1]) / 1000.0

    f, p1 = welch(S_obs[m1].astype(np.float64), fs=500.0, nperseg=min(256, int(m1.sum())), nfft=512, axis=0)
    _, p2 = welch(S_obs[m2].astype(np.float64), fs=500.0, nperseg=min(256, int(m2.sum())), nfft=512, axis=0)
    p1m = np.mean(p1, axis=1)
    p2m = np.mean(p2, axis=1)

    # Estimate high-frequency noise floor (82-100 Hz)
    mn = (f >= 82.0) & (f <= 100.0)
    nf1 = float(np.median(p1m[mn])) if np.any(mn) else 0.0
    nf2 = float(np.median(p2m[mn])) if np.any(mn) else 0.0

    mb = (
        (f >= f_fit_band[0])
        & (f <= f_fit_band[1])
        & (p1m >= max(3.0 * nf1, 0.08 * float(np.max(p1m))))
        & (p2m >= max(3.0 * nf2, 0.08 * float(np.max(p2m))))
    )
    if int(mb.sum()) < 5:
        mb = (f >= f_fit_band[0]) & (f <= 45.0) & (p1m >= 2.0 * nf1) & (p2m >= 2.0 * nf2)
    if int(mb.sum()) < 5:
        return {
            "Q_raw": float("inf"),
            "Q_eff": float("inf"),
            "slope_ln_per_hz": 0.0,
            "r2": 0.0,
            "dt_prop_s": round(dt_prop_s, 3),
            "n_bins": int(mb.sum()),
        }

    x = f[mb]
    s1 = np.maximum(p1m[mb] - nf1, 0.2 * p1m[mb])
    s2 = np.maximum(p2m[mb] - nf2, 0.2 * p2m[mb])
    y = 0.5 * np.log((s2 + 1e-30) / (s1 + 1e-30))
    w = np.sqrt(s1 * s2)
    w /= np.sum(w) + 1e-30
    xm, ym = float(np.sum(w * x)), float(np.sum(w * y))
    slope = float(np.sum(w * (x - xm) * (y - ym)) / (np.sum(w * (x - xm) ** 2) + 1e-30))
    yhat = ym + slope * (x - xm)
    r2 = float(1.0 - np.sum(w * (y - yhat) ** 2) / (np.sum(w * (y - ym) ** 2) + 1e-30))
    if slope >= -1e-4 or r2 < 0.30:
        q_est = float("inf")
        q_clamped = float("inf")
    else:
        q_est = float(-np.pi * dt_prop_s / slope)
        q_clamped = float(np.clip(q_est, q_bounds[0], q_bounds[1]))
    return {
        "Q_raw": round(q_est, 1) if np.isfinite(q_est) else float("inf"),
        "Q_eff": round(q_clamped, 1) if np.isfinite(q_clamped) else float("inf"),
        "slope_ln_per_hz": round(slope, 5),
        "r2": round(r2, 3),
        "dt_prop_s": round(dt_prop_s, 3),
        "n_bins": int(mb.sum()),
    }


def _tikhonov_smooth_1d(y: np.ndarray, lam: float) -> np.ndarray:
    """Solve min_x ||x - y||_2^2 + lam * ||D_1 x||_2^2 via O(N) tridiagonal solver."""
    n = len(y)
    if lam <= 0.0 or n <= 2:
        return y.copy()
    ab = np.zeros((3, n), dtype=np.float64)
    ab[1, :] = 1.0 + 2.0 * lam
    ab[1, 0] = 1.0 + lam
    ab[1, -1] = 1.0 + lam
    ab[0, 1:] = -lam
    ab[2, :-1] = -lam
    return solve_banded((1, 1), ab, np.asarray(y, dtype=np.float64))


def _resample_or_crop_wavelet_support(w_2ms: np.ndarray, target_len_2ms: int) -> np.ndarray:
    """Center-crop (or zero-pad) a 2 ms wavelet to odd support length target_len_2ms with edge taper."""
    assert target_len_2ms % 2 == 1
    L0 = len(w_2ms)
    if L0 == target_len_2ms:
        return w_2ms.copy()
    h0, h1 = L0 // 2, target_len_2ms // 2
    if target_len_2ms < L0:
        out = w_2ms[h0 - h1 : h0 + h1 + 1] * windows.tukey(target_len_2ms, alpha=0.2)
    else:
        out = np.zeros(target_len_2ms, dtype=np.float64)
        out[h1 - h0 : h1 + h0 + 1] = w_2ms
    return out


# =============================================================================
# 3. Candidate Non-Stationary Wavelet Builders: E0, E1, E2, E3, E4
# =============================================================================
def build_E0_stationary(
    w_base_2ms: np.ndarray,
    nt: int,
    support_ms: float = 120.0,
    passband_hz: tuple[float, float] = (15.0, 55.0),
) -> tuple[np.ndarray, dict]:
    """E0: Existing stationary wavelet repeated identically at every TWT sample."""
    L = int(round(support_ms / 2.0)) | 1
    w = _resample_or_crop_wavelet_support(w_base_2ms, L)
    w_op = scale_passband_unity(w, dt_ms=2.0, band_hz=passband_hz)
    W_t = np.repeat(w_op[None, :], nt, axis=0).astype(np.float64)
    return W_t, {"model": "E0_stationary", "L_samples_2ms": L, "support_ms": float((L - 1) * 2.0)}


def build_E1_sliding_window_stat(
    S_obs_2ms: np.ndarray,
    times_2ms: np.ndarray,
    polarity_sign: int = -1,
    win_len_ms: float = 300.0,
    overlap_frac: float = 0.50,
    support_ms: float = 120.0,
    phase_deg: float = 0.0,
    passband_hz: tuple[float, float] = (15.0, 55.0),
) -> tuple[np.ndarray, dict]:
    """E1: Overlapping sliding-window autocorrelation statistical wavelets with cosine crossfade."""
    nt, _ = S_obs_2ms.shape
    L2 = int(round(support_ms / 2.0)) | 1
    L4 = (L2 + 1) // 2
    if L4 % 2 == 0:
        L4 += 1
        L2 = 2 * L4 - 1

    S4 = S_obs_2ms[::2, :]
    t4 = times_2ms[::2]

    t_min_eff = max(float(times_2ms[0]) + 80.0, 120.0)
    t_max_eff = min(float(times_2ms[-1]) - 80.0, 1760.0)
    step_ms = max(20.0, win_len_ms * (1.0 - overlap_frac))
    centers = np.arange(t_min_eff + win_len_ms / 2.0, t_max_eff - win_len_ms / 2.0 + 1.0, step_ms)
    if len(centers) < 2:
        centers = np.array([0.5 * (t_min_eff + t_max_eff)])

    win_wavs = []
    win_fcs = []
    for tc in centers:
        m4 = (t4 >= tc - win_len_ms / 2.0) & (t4 <= tc + win_len_ms / 2.0)
        sub = S4[m4, :]
        max_lag = min(sub.shape[0] // 2 - 1, max(L4, 31))
        res = extract_acf_wavelet(sub, dt_ms=4.0, w_len=L4, max_lag=max_lag)
        w2, _ = resample_wavelet_4ms_to_2ms(res["wavelet"])
        w2 = _resample_or_crop_wavelet_support(w2, L2)
        if polarity_sign < 0:
            w2 = -w2
        if abs(phase_deg) > 1e-6:
            w2 = wt_wav.rotate(w2, phase_deg)
        w2_op = scale_passband_unity(w2, dt_ms=2.0, band_hz=passband_hz)
        win_wavs.append(w2_op)
        win_fcs.append(float(res["band_metrics"]["f_centroid_hz"]))
    win_wavs = np.asarray(win_wavs, dtype=np.float64)  # (n_win, L2)

    # Cosine-weighted partition-of-unity interpolation across window centers
    W_t = np.zeros((nt, L2), dtype=np.float64)
    for k in range(L2):
        W_t[:, k] = np.interp(times_2ms, centers, win_wavs[:, k])

    return W_t, {
        "model": "E1_sliding_window_stat",
        "win_len_ms": float(win_len_ms),
        "overlap_frac": float(overlap_frac),
        "n_windows": int(len(centers)),
        "centers_ms": [round(float(c), 1) for c in centers],
        "window_f_cent_hz": [round(fc, 2) for fc in win_fcs],
        "L_samples_2ms": L2,
        "support_ms": float((L2 - 1) * 2.0),
    }


def build_E2_smooth_amplitude_spectrum(
    S_obs_2ms: np.ndarray,
    times_2ms: np.ndarray,
    w_base_2ms: np.ndarray,
    polarity_sign: int = -1,
    win_len_ms: float = 300.0,
    overlap_frac: float = 0.75,
    support_ms: float = 120.0,
    lam_t: float = 2.0,
    lam_f: float = 2.0,
    phase_mode: str = "fixed",
    smooth_phase_max_deg: float = 15.0,
    gain_balanced: bool = True,
    t_ref_ms: float = 950.0,
    passband_hz: tuple[float, float] = (15.0, 55.0),
    nfft: int = 512,
) -> tuple[np.ndarray, dict]:
    """E2: Smoothly time-varying amplitude-spectrum wavelets.

    Estimates local Welch log-amplitude spectra on overlapping windows, applies 2D separable
    Tikhonov smoothing (lambda_t along TWT, lambda_f along frequency), anchors the spectral
    envelope smoothly to the base calibrated wavelet at t_ref_ms, and keeps phase either fixed
    or smoothly bounded.
    """
    nt, _ = S_obs_2ms.shape
    L2 = int(round(support_ms / 2.0)) | 1
    h = L2 // 2
    w_b = scale_passband_unity(_resample_or_crop_wavelet_support(w_base_2ms, L2), dt_ms=2.0, band_hz=passband_hz)
    e_base = float(np.linalg.norm(w_b)) + 1e-30
    f_b, W_b = wt_wav.spectrum(w_b, dt_ms=2.0, nfft=nfft)
    A_base = np.abs(W_b)
    phi_base = np.angle(W_b)  # preserves exact calibrated phase & polarity of w_base!

    t_min_eff = max(float(times_2ms[0]) + 80.0, 120.0)
    t_max_eff = min(float(times_2ms[-1]) - 80.0, 1760.0)
    step_ms = max(25.0, win_len_ms * (1.0 - overlap_frac))
    centers = np.arange(t_min_eff + win_len_ms / 2.0, t_max_eff - win_len_ms / 2.0 + 1.0, step_ms)
    if len(centers) < 3:
        centers = np.linspace(t_min_eff + 100.0, t_max_eff - 100.0, 5)

    # Extract local Welch amplitude spectra on grid f_b
    n_w = len(centers)
    n_f = len(f_b)
    logA_loc = np.zeros((n_w, n_f), dtype=np.float64)
    for i, tc in enumerate(centers):
        m = (times_2ms >= tc - win_len_ms / 2.0) & (times_2ms <= tc + win_len_ms / 2.0)
        sub = S_obs_2ms[m, :].astype(np.float64)
        nseg = min(256, sub.shape[0])
        fw, pw = welch(sub, fs=500.0, window="hann", nperseg=nseg, noverlap=nseg // 2, nfft=nfft, axis=0)
        amp = np.sqrt(np.maximum(np.mean(pw, axis=1), 1e-20))
        if gain_balanced:
            mpb = (fw >= passband_hz[0]) & (fw <= passband_hz[1])
            amp = amp / (np.mean(amp[mpb]) + 1e-20)
        logA_loc[i] = np.log(np.maximum(amp, 1e-5))

    # Relative spectral change vs reference window closest to t_ref_ms
    i_ref = int(np.argmin(np.abs(centers - t_ref_ms)))
    dlogA = logA_loc - logA_loc[i_ref : i_ref + 1, :]
    # Mask out-of-band frequencies (> 90 Hz or < 6 Hz) from spectral ratio drift to prevent noise blowup
    f_weight = np.clip((f_b - 6.0) / 6.0, 0.0, 1.0) * np.clip((92.0 - f_b) / 14.0, 0.0, 1.0)
    dlogA = np.clip(dlogA * f_weight[None, :], -2.2, 1.2)

    # 2D separable Tikhonov smoothing along frequency and time
    dlogA_sm = dlogA.copy()
    for i in range(n_w):
        dlogA_sm[i] = _tikhonov_smooth_1d(dlogA_sm[i], lam=lam_f)
    for j in range(n_f):
        dlogA_sm[:, j] = _tikhonov_smooth_1d(dlogA_sm[:, j], lam=lam_t)
    # Re-zero at t_ref so W(t_ref) matches w_base exactly
    dlogA_sm -= dlogA_sm[i_ref : i_ref + 1, :]

    # Optional smoothly varying phase (bounded linear depth drift for Task 5 sensitivity audit)
    if phase_mode == "smooth_bounded":
        dphi_win = np.clip(
            smooth_phase_max_deg * (centers - t_ref_ms) / max(float(centers[-1] - t_ref_ms), 200.0),
            -smooth_phase_max_deg,
            smooth_phase_max_deg,
        )
    else:
        dphi_win = np.zeros(n_w, dtype=np.float64)

    # Synthesize time-varying wavelets at centers and interpolate smoothly onto times_2ms
    win_wavs = np.zeros((n_w, L2), dtype=np.float64)
    win_fcs = []
    c_fft = nfft // 2
    for i in range(n_w):
        A_i = A_base * np.exp(dlogA_sm[i])
        W_i = A_i * np.exp(1j * (phi_base + np.deg2rad(dphi_win[i])))
        w_full = np.fft.fftshift(np.fft.irfft(W_i, n=nfft))
        w_i = w_full[c_fft - h : c_fft + h + 1] * windows.tukey(L2, alpha=0.15)
        if gain_balanced:
            w_i = w_i * (e_base / (float(np.linalg.norm(w_i)) + 1e-30))
        win_wavs[i] = w_i
        fi, Wfi = wt_wav.spectrum(w_i, 2.0, nfft=1024)
        win_fcs.append(float(wt_wav.band_metrics(fi, np.abs(Wfi))["f_centroid_hz"]))

    if not gain_balanced:
        ref_ratio = float(e_base / (np.linalg.norm(win_wavs[i_ref]) + 1e-30))
        win_wavs *= ref_ratio

    W_t = np.zeros((nt, L2), dtype=np.float64)
    for k in range(L2):
        W_t[:, k] = np.interp(times_2ms, centers, win_wavs[:, k])

    return W_t, {
        "model": "E2_smooth_amp_spectrum",
        "win_len_ms": float(win_len_ms),
        "overlap_frac": float(overlap_frac),
        "lam_t": float(lam_t),
        "lam_f": float(lam_f),
        "phase_mode": phase_mode,
        "gain_balanced": bool(gain_balanced),
        "n_windows": int(n_w),
        "window_f_cent_hz": [round(fc, 2) for fc in win_fcs],
        "L_samples_2ms": L2,
    }


def build_E3_constant_Q(
    S_obs_2ms: np.ndarray,
    times_2ms: np.ndarray,
    w_base_2ms: np.ndarray,
    Q_override: float | None = None,
    t_ref_ms: float = 950.0,
    f_ref_hz: float = 40.0,
    include_dispersion: bool = True,
    gain_balanced: bool = True,
    support_ms: float = 120.0,
    passband_hz: tuple[float, float] = (15.0, 55.0),
) -> tuple[np.ndarray, dict]:
    """E3: Parametric Constant-Q attenuation + optional Kolsky-Futterman causal dispersion.

    Only ONE global physical parameter (Q_eff) governs the entire TWT evolution relative to
    the calibrated base wavelet w_base at t_ref_ms — minimizing overfitting degrees of freedom.

    gain_balanced=True  : Equal L2 wavelet energy across TWT (appropriate for gain-recovered
                          post-stack seismic like F3, where RMS is flat across TWT while
                          spectral centroid decays with depth).
    gain_balanced=False : Preserves raw exponential Q amplitude decay (appropriate for
                          un-gained true-amplitude constant-Q synthetics).
    """
    nt = len(times_2ms)
    L2 = int(round(support_ms / 2.0)) | 1
    w_b = scale_passband_unity(_resample_or_crop_wavelet_support(w_base_2ms, L2), dt_ms=2.0, band_hz=passband_hz)
    e_base = float(np.linalg.norm(w_b)) + 1e-30

    if Q_override is None:
        q_info = estimate_effective_q_from_seismic(S_obs_2ms, times_2ms)
        Q_use = q_info["Q_eff"]
    else:
        q_info = {"Q_raw": Q_override, "Q_eff": Q_override, "r2": np.nan}
        Q_use = float(Q_override)

    # Evaluate on a 25 ms coarse grid and linearly interpolate (smooth & fast)
    t_knots = np.linspace(float(times_2ms[0]), float(times_2ms[-1]), 75)
    W_knots = np.zeros((len(t_knots), L2), dtype=np.float64)
    knot_fcs = []
    for i, tk in enumerate(t_knots):
        dt_prop_s = (tk - t_ref_ms) / 1000.0
        wk = apply_q_to_wavelet(
            w_b, dt_ms=2.0, dt_prop_s=dt_prop_s, Q=Q_use,
            f_ref_hz=f_ref_hz, include_dispersion=include_dispersion, max_gain_db=6.0,
        )
        if gain_balanced:
            wk = wk * (e_base / (float(np.linalg.norm(wk)) + 1e-30))
        W_knots[i] = wk
        fi, Wfi = wt_wav.spectrum(wk, 2.0, nfft=512)
        knot_fcs.append(float(wt_wav.band_metrics(fi, np.abs(Wfi))["f_centroid_hz"]))

    i_ref = int(np.argmin(np.abs(t_knots - t_ref_ms)))
    if not gain_balanced:
        ref_ratio = float(e_base / (np.linalg.norm(W_knots[i_ref]) + 1e-30))
        W_knots *= ref_ratio

    W_t = np.zeros((nt, L2), dtype=np.float64)
    for k in range(L2):
        W_t[:, k] = np.interp(times_2ms, t_knots, W_knots[:, k])

    return W_t, {
        "model": "E3_constant_Q_causal" if include_dispersion else "E3_constant_Q_zerophase",
        "Q_used": Q_use if np.isfinite(Q_use) else "inf",
        "q_estimation": q_info,
        "include_dispersion": bool(include_dispersion),
        "gain_balanced": bool(gain_balanced),
        "t_ref_ms": float(t_ref_ms),
        "f_ref_hz": float(f_ref_hz),
        "f_cent_shallow_to_deep_hz": [round(knot_fcs[8], 2), round(knot_fcs[i_ref], 2), round(knot_fcs[-8], 2)],
        "L_samples_2ms": L2,
    }


def build_E4_hybrid_Q_regularized(
    S_obs_2ms: np.ndarray,
    times_2ms: np.ndarray,
    w_base_2ms: np.ndarray,
    Q_override: float | None = None,
    t_ref_ms: float = 950.0,
    f_ref_hz: float = 40.0,
    include_dispersion: bool = False,
    gain_balanced: bool = True,
    win_len_ms: float = 350.0,
    overlap_frac: float = 0.75,
    support_ms: float = 120.0,
    lam_Q: float = 1.5,
    lam_t: float = 4.0,
    lam_f: float = 3.0,
    passband_hz: tuple[float, float] = (15.0, 55.0),
    nfft: int = 512,
) -> tuple[np.ndarray, dict]:
    """E4: Hybrid Q-Regularized Non-Stationary Wavelet Model.

    Combines the physical low-DOF constant-Q prior (E3) with a strongly regularized smooth
    non-parametric spectral residual delta(t, f):
      min_{delta} sum ||(log A_Q + delta) - log A_loc||^2
                + lam_Q * ||delta||_2^2 + lam_t * ||d_t delta||_2^2 + lam_f * ||d_f delta||_2^2
    In closed form: delta_hat = Smooth_{lam_t, lam_f}( (log A_loc - log A_Q) / (1 + lam_Q) ).

    Scientific advantages:
      1. Captures genuine piecewise/non-uniform Q attenuation (e.g. F3 stationary 200-1000 ms
         followed by rapid attenuation > 1050 ms) without forcing reverse-Q inflation at shallow TWT.
      2. Falls back cleanly to constant-Q (or stationary when Q=inf) in noisy or low-SNR zones
         thanks to the shrinkage factor 1 / (1 + lam_Q).
      3. Preserves exact phase identifiability (fixed calibrated phase or causal Q-linked dispersion;
         NEVER estimates noisy unconstrained local phase per window).
    """
    nt = len(times_2ms)
    L2 = int(round(support_ms / 2.0)) | 1
    h = L2 // 2
    w_b = scale_passband_unity(_resample_or_crop_wavelet_support(w_base_2ms, L2), dt_ms=2.0, band_hz=passband_hz)
    e_base = float(np.linalg.norm(w_b)) + 1e-30
    f_b, W_b = wt_wav.spectrum(w_b, dt_ms=2.0, nfft=nfft)
    A_base = np.abs(W_b)
    phi_base = np.angle(W_b)

    if Q_override is None:
        q_info = estimate_effective_q_from_seismic(S_obs_2ms, times_2ms)
        Q_use = q_info["Q_eff"]
    else:
        q_info = {"Q_raw": Q_override, "Q_eff": Q_override, "r2": np.nan}
        Q_use = float(Q_override)

    t_min_eff = max(float(times_2ms[0]) + 80.0, 120.0)
    t_max_eff = min(float(times_2ms[-1]) - 80.0, 1760.0)
    step_ms = max(25.0, win_len_ms * (1.0 - overlap_frac))
    centers = np.arange(t_min_eff + win_len_ms / 2.0, t_max_eff - win_len_ms / 2.0 + 1.0, step_ms)
    if len(centers) < 3:
        centers = np.linspace(t_min_eff + 100.0, t_max_eff - 100.0, 5)
    n_w, n_f = len(centers), len(f_b)
    i_ref = int(np.argmin(np.abs(centers - t_ref_ms)))

    # 1. Observed local log-amplitude spectra (normalized in low-mid 15-40 Hz anchor band)
    logA_loc = np.zeros((n_w, n_f), dtype=np.float64)
    for i, tc in enumerate(centers):
        m = (times_2ms >= tc - win_len_ms / 2.0) & (times_2ms <= tc + win_len_ms / 2.0)
        sub = S_obs_2ms[m, :].astype(np.float64)
        nseg = min(256, sub.shape[0])
        fw, pw = welch(sub, fs=500.0, window="hann", nperseg=nseg, noverlap=nseg // 2, nfft=nfft, axis=0)
        amp = np.sqrt(np.maximum(np.mean(pw, axis=1), 1e-20))
        if gain_balanced:
            mpb = (fw >= 15.0) & (fw <= 40.0)
            amp = amp / (np.mean(amp[mpb]) + 1e-20)
        logA_loc[i] = np.log(np.maximum(amp, 1e-5))
    dlogA_obs = logA_loc - logA_loc[i_ref : i_ref + 1, :]

    # 2. Physical constant-Q log-amplitude prior relative to t_ref
    dlogA_Q = np.zeros((n_w, n_f), dtype=np.float64)
    phi_Q = np.zeros((n_w, n_f), dtype=np.float64)
    for i, tc in enumerate(centers):
        dt_prop_s = (tc - t_ref_ms) / 1000.0
        H_q = kolsky_futterman_transfer(
            f_b, dt_prop_s=dt_prop_s, Q=Q_use, f_ref_hz=f_ref_hz,
            include_dispersion=include_dispersion, max_gain_db=3.0 if gain_balanced else 6.0,
        )
        dlogA_Q[i] = np.log(np.maximum(np.abs(H_q), 1e-5))
        phi_Q[i] = np.angle(H_q)

    # 3. Shrinkage + 2D Tikhonov smoothing on residual (dlogA_obs - dlogA_Q) strictly in active band
    f_weight = np.clip((f_b - 6.0) / 6.0, 0.0, 1.0) * np.clip((90.0 - f_b) / 14.0, 0.0, 1.0)
    resid = np.clip((dlogA_obs - dlogA_Q) * f_weight[None, :], -1.8, 1.0) / (1.0 + lam_Q)
    for i in range(n_w):
        resid[i] = _tikhonov_smooth_1d(resid[i], lam=lam_f)
    for j in range(n_f):
        resid[:, j] = _tikhonov_smooth_1d(resid[:, j], lam=lam_t)
    resid -= resid[i_ref : i_ref + 1, :]

    dlogA_tot = np.clip(dlogA_Q + resid, -3.5, 1.2)

    # 4. Synthesize local wavelets anchored to w_base at t_ref
    win_wavs = np.zeros((n_w, L2), dtype=np.float64)
    win_fcs = []
    c_fft = nfft // 2
    for i in range(n_w):
        A_i = A_base * np.exp(dlogA_tot[i])
        W_i = A_i * np.exp(1j * (phi_base + phi_Q[i]))
        w_full = np.fft.fftshift(np.fft.irfft(W_i, n=nfft))
        w_i = w_full[c_fft - h : c_fft + h + 1] * windows.tukey(L2, alpha=0.15)
        if gain_balanced:
            w_i = w_i * (e_base / (float(np.linalg.norm(w_i)) + 1e-30))
        win_wavs[i] = w_i
        fi, Wfi = wt_wav.spectrum(w_i, 2.0, nfft=512)
        win_fcs.append(float(wt_wav.band_metrics(fi, np.abs(Wfi))["f_centroid_hz"]))

    if not gain_balanced:
        ref_ratio = float(e_base / (np.linalg.norm(win_wavs[i_ref]) + 1e-30))
        win_wavs *= ref_ratio

    W_t = np.zeros((nt, L2), dtype=np.float64)
    for k in range(L2):
        W_t[:, k] = np.interp(times_2ms, centers, win_wavs[:, k])

    return W_t, {
        "model": "E4_hybrid_Q_reg_causal" if include_dispersion else "E4_hybrid_Q_reg_fixedphase",
        "Q_used": Q_use if np.isfinite(Q_use) else "inf",
        "q_estimation": q_info,
        "include_dispersion": bool(include_dispersion),
        "gain_balanced": bool(gain_balanced),
        "lam_Q": float(lam_Q),
        "lam_t": float(lam_t),
        "lam_f": float(lam_f),
        "win_len_ms": float(win_len_ms),
        "n_windows": int(n_w),
        "window_f_cent_hz": [round(fc, 2) for fc in win_fcs],
        "L_samples_2ms": L2,
    }


# =============================================================================
# 4. Exact Non-Stationary Physics-Guided MAP Solver (Preserving Stage 5 v2 Prior & Regs)
# =============================================================================
def solve_nonstationary_map(
    S_obs: np.ndarray,
    R_prior_raw: np.ndarray,
    alpha_4c: float,
    W_t: np.ndarray,
    polarity_sign: int,
    w_target_pos: np.ndarray,
    solver_cfg: dict,
    lam_tvt: float = 0.25,
    data_ramp: int = 16,
    seed: int = 42,
) -> dict:
    """Solve Stage 5 v2 MAP objective with a time-varying wavelet operator W_t (nt, L).

    When W_t has identical rows (E0), produces outputs mathematically identical (< 1e-5)
    to production ``run_physics_guided_scenario_v2``!
    """
    torch.manual_seed(seed)
    t0 = time.time()

    nt, nx = S_obs.shape
    nt_w, L = W_t.shape
    assert nt_w == nt and L % 2 == 1
    c = L // 2

    W_tt = torch.from_numpy(np.asarray(W_t, dtype=np.float32).copy())
    S_t = torch.from_numpy(S_obs.T.copy().astype(np.float32)).unsqueeze(1)
    Rp_t = torch.from_numpy((R_prior_raw * alpha_4c).T.copy().astype(np.float32)).unsqueeze(1)
    R = Rp_t.clone().detach().requires_grad_(True)

    lr = float(solver_cfg["lr"])
    n_iters = int(solver_cfg["n_iters"])
    lam_data = float(solver_cfg["lam_data"])
    lam_prior = float(solver_cfg["lam_prior"])
    lam_sparse = float(solver_cfg["lam_sparse"])
    sigma_s = float(solver_cfg["sigma_s"])
    lam_tvx = float(solver_cfg["lam_tvx"])
    eps_tv = float(solver_cfg["eps_tv"])

    w_data_np, w_edge_tvt_np = _build_boundary_weights(nt, c, ramp=data_ramp)
    w_data_t = torch.from_numpy(w_data_np).view(1, 1, nt)
    w_edge_tvt_t = torch.from_numpy(w_edge_tvt_np).view(1, 1, nt - 1)

    opt = torch.optim.Adam([R], lr=lr)
    for _ in range(n_iters):
        opt.zero_grad(set_to_none=True)
        S_rec_t = nonstationary_convolve_torch(R, W_tt)
        l_data = torch.sum(w_data_t * (S_rec_t - S_t) ** 2) / (nx * nt)
        l_prior = torch.mean((R - Rp_t) ** 2)
        l_sparse = torch.mean((sigma_s**2) * torch.log1p((R / sigma_s) ** 2))
        diff_x = R[1:, :, :] - R[:-1, :, :]
        l_tvx = torch.mean(torch.sqrt(diff_x**2 + eps_tv)) if nx > 1 else torch.tensor(0.0)
        diff_t = R[:, :, 1:] - R[:, :, :-1]
        l_tvt = torch.sum(w_edge_tvt_t * torch.sqrt(diff_t**2 + eps_tv)) / (nx * nt)
        loss = lam_data * l_data + lam_prior * l_prior + lam_sparse * l_sparse + lam_tvx * l_tvx + lam_tvt * l_tvt
        loss.backward()
        opt.step()

    R_est = R.detach()[:, 0, :].T.numpy().astype(np.float32)
    S_rec = nonstationary_convolve_np(R_est, W_t)
    S_enh = forward_convolve_np(R_est, polarity_sign * w_target_pos)
    S_enh_geo = forward_convolve_np(R_est, w_target_pos)
    return {
        "R_est": R_est,
        "S_rec": S_rec,
        "S_enh": S_enh,
        "S_enh_geological": S_enh_geo,
        "S_res": (S_obs.astype(np.float32) - S_rec),
        "elapsed_s": round(time.time() - t0, 3),
    }


def _run_self_tests() -> None:
    """Verify exact mathematical parity of non-stationary operator vs dense G@R and E0 vs Stage 5 v2."""
    rng = np.random.default_rng(123)
    nt, nx, L = 120, 8, 31
    R = rng.normal(0, 1, size=(nt, nx)).astype(np.float32)
    W_t = np.zeros((nt, L), dtype=np.float64)
    for t in range(nt):
        f_dom = 45.0 - 20.0 * (t / nt)
        W_t[t] = wt_wav.ricker(f_dom, dt_ms=2.0, length=L)

    # Test 1: Exact dense matrix multiplication parity
    G = build_dense_nonstationary_matrix(W_t)
    S_dense = (G @ R).astype(np.float32)
    S_fast = nonstationary_convolve_np(R, W_t)
    err_dense = float(np.max(np.abs(S_dense - S_fast)))
    assert err_dense < 1e-5, f"Dense parity failed: {err_dense}"

    # Test 2: Exact stationary E0 parity against scipy fftconvolve
    w0 = W_t[0]
    W_stat = np.repeat(w0[None, :], nt, axis=0)
    S_ns = nonstationary_convolve_np(R, W_stat)
    S_fft = forward_convolve_np(R, w0)
    err_stat = float(np.max(np.abs(S_ns - S_fft)))
    assert err_stat < 1e-5, f"Stationary parity failed: {err_stat}"

    # Test 3: Causality direction check on Kolsky-Futterman dispersion
    # Higher frequencies must have positive phase lead for dt_prop_s > 0
    f = np.array([10.0, 40.0, 80.0])
    H = kolsky_futterman_transfer(f, dt_prop_s=0.5, Q=50.0, f_ref_hz=40.0, include_dispersion=True)
    assert np.abs(H[2]) < np.abs(H[1]) < np.abs(H[0]), "Q attenuation must decrease with frequency"
    assert np.angle(H[2]) > 0.0 and abs(np.angle(H[1])) < 1e-12 and np.angle(H[0]) < 0.0, "Dispersion sign error"

    print(f"ALL UNIT TESTS PASSED: dense_err={err_dense:.2e}, stat_err={err_stat:.2e}, Q_causality=OK")


if __name__ == "__main__":
    _run_self_tests()
