"""Stage 3 Isolated Experimental Implementation: Non-Stationary Physics-Guided
Reflectivity Inversion (E4-OneSided Hybrid Q-Regularized + Causal Kolsky-Futterman).

STRICT ISOLATION GUARANTEE:
  - Lives exclusively under ``notebooks/stage5_nonstationary/``.
  - NEVER modifies production Stage 4E, Stage 5 v1/v2, Stage 6 scripts, configs,
    or validated outputs.
  - Preserves ``unet_4c_best.pt`` read-only (SHA-256 locked).
  - Reuses validated Stage 5 v2 boundary weighting (``_build_boundary_weights``)
    and uncertainty quantification (``compute_reflectivity_uncertainty_and_mask``)
    so Stationary (E0) vs. Non-Stationary (E4-OneSided) comparisons are exact.
"""

from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import solve_banded
from scipy.signal import welch, windows

ROOT = Path(__file__).resolve().parents[3]
for p in (
    ROOT,
    ROOT / "notebooks/stage5/scripts",
    ROOT / "notebooks/stage5/corrected_validation/scripts",
    ROOT / "notebooks/audit/wavelet_calibration/scripts",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from physics_guided_model import forward_convolve_np, load_4c_checkpoint, tiled_inference_4c
from physics_guided_model_v2 import _build_boundary_weights, compute_reflectivity_uncertainty_and_mask
from wavelet_scenarios import scale_passband_unity
from seisres.welltie import wavelet as wt_wav


# =============================================================================
# 1. Exact Differentiable Non-Stationary Convolution Operator
# =============================================================================
def nonstationary_convolve_torch(R: torch.Tensor, W_t: torch.Tensor) -> torch.Tensor:
    """Exact differentiable output-point non-stationary convolution (Margrave, 1998).

    Computes ``S[x, t] = sum_{k=-c}^{c} W_t[t, c + k] * R[x, t - k]`` for
    ``R`` of shape ``(nx, 1, nt)`` and ``W_t`` of shape ``(nt, L)`` with odd ``L = 2c + 1``.
    Reduces bit-for-bit to stationary ``F.conv1d`` when all rows of ``W_t`` are identical.
    """
    nt, L = W_t.shape
    if L % 2 != 1:
        raise ValueError(f"Wavelet support length L must be odd, got {L}")
    c = L // 2
    R2 = R[:, 0, :]
    R_pad = F.pad(R2, (c, c), mode="constant", value=0.0)
    R_unf = R_pad.unfold(dimension=1, size=L, step=1)  # (nx, nt, L)
    W_flip = torch.flip(W_t, dims=[1]).unsqueeze(0)    # (1, nt, L)
    return torch.sum(R_unf * W_flip, dim=-1).unsqueeze(1)


def nonstationary_convolve_np(R: np.ndarray, W_t: np.ndarray) -> np.ndarray:
    """NumPy wrapper for exact non-stationary convolution of (nt, nx) reflectivity."""
    R_t = torch.from_numpy(np.asarray(R, dtype=np.float32).T.copy()).unsqueeze(1)
    W_tt = torch.from_numpy(np.asarray(W_t, dtype=np.float32).copy())
    with torch.no_grad():
        S_t = nonstationary_convolve_torch(R_t, W_tt)
    return S_t[:, 0, :].T.numpy().astype(np.float32)


def build_dense_nonstationary_matrix(W_t: np.ndarray) -> np.ndarray:
    """Construct exact dense banded matrix G (nt, nt) for numerical unit-test verification."""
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
# 2. Constant-Q Viscoacoustic Transfer & Noise-Floor-Aware Q Estimator
# =============================================================================
def kolsky_futterman_transfer(
    f_hz: np.ndarray,
    dt_prop_s: float,
    Q: float,
    f_ref_hz: float = 40.0,
    include_dispersion: bool = True,
    max_gain_db: float = 6.0,
) -> np.ndarray:
    """Kolsky (1956) / Futterman (1962) / Kjartansson (1979) viscoacoustic transfer function.

    In the NumPy rfft convention X(f) = sum x[n] exp(-i 2 pi f t_n):
      - Attenuation:  |H(f)| = exp(-pi * f * dt_prop_s / Q)
      - Causal phase: angle H(f) = +(2 * f * dt_prop_s / Q) * ln(f / f_ref)
        so f > f_ref travels slightly faster (phase advance) and f < f_ref lags.
    """
    f = np.asarray(f_hz, dtype=np.float64)
    if not np.isfinite(Q) or Q <= 0.0 or Q >= 1e5 or abs(dt_prop_s) < 1e-12:
        return np.ones_like(f, dtype=np.complex128)

    max_ln = max_gain_db * np.log(10.0) / 20.0
    log_amp = np.clip(-np.pi * f * dt_prop_s / Q, -40.0, max_ln)
    amp = np.exp(log_amp)
    if not include_dispersion:
        return amp.astype(np.complex128)

    f_safe = np.maximum(f, 1.0)
    phase_rad = (2.0 * f_safe * dt_prop_s / Q) * np.log(f_safe / f_ref_hz)
    phase_rad = np.where(f <= 0.0, 0.0, phase_rad)
    return amp * np.exp(1j * phase_rad)


def estimate_effective_q(
    S_obs: np.ndarray,
    times_2ms: np.ndarray,
    t_shallow_win: tuple[float, float] = (600.0, 1000.0),
    t_deep_win: tuple[float, float] = (1250.0, 1600.0),
    f_fit_band: tuple[float, float] = (12.0, 62.0),
    q_bounds: tuple[float, float] = (25.0, 400.0),
    min_r2: float = 0.30,
) -> dict:
    """Noise-floor-aware weighted log-spectral-ratio Q estimator (Tonn, 1991).

    Retains only frequencies where both shallow and deep spectra exceed 3x the
    high-frequency (82-100 Hz) noise floor and 8% of their respective peak power,
    subtracting the noise floor before computing the log-amplitude spectral ratio.
    Falls back cleanly to Q_eff = inf (exact stationary operator) if slope >= 0 or R^2 < min_r2.
    """
    m1 = (times_2ms >= t_shallow_win[0]) & (times_2ms <= t_shallow_win[1])
    m2 = (times_2ms >= t_deep_win[0]) & (times_2ms <= t_deep_win[1])
    dt_prop_s = 0.5 * (t_deep_win[0] + t_deep_win[1] - t_shallow_win[0] - t_shallow_win[1]) / 1000.0

    f, p1 = welch(S_obs[m1].astype(np.float64), fs=500.0, nperseg=min(256, int(m1.sum())), nfft=512, axis=0)
    _, p2 = welch(S_obs[m2].astype(np.float64), fs=500.0, nperseg=min(256, int(m2.sum())), nfft=512, axis=0)
    p1m = np.mean(p1, axis=1)
    p2m = np.mean(p2, axis=1)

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
            "fallback_stationary": True,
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

    if slope >= -1e-4 or r2 < min_r2:
        return {
            "Q_raw": float("inf"),
            "Q_eff": float("inf"),
            "slope_ln_per_hz": round(slope, 5),
            "r2": round(r2, 3),
            "dt_prop_s": round(dt_prop_s, 3),
            "n_bins": int(mb.sum()),
            "fallback_stationary": True,
        }

    q_raw = float(-np.pi * dt_prop_s / slope)
    q_eff = float(np.clip(q_raw, q_bounds[0], q_bounds[1]))
    return {
        "Q_raw": round(q_raw, 1),
        "Q_eff": round(q_eff, 1),
        "slope_ln_per_hz": round(slope, 5),
        "r2": round(r2, 3),
        "dt_prop_s": round(dt_prop_s, 3),
        "n_bins": int(mb.sum()),
        "fallback_stationary": False,
    }


def _tikhonov_smooth_1d(y: np.ndarray, lam: float) -> np.ndarray:
    """O(N) tridiagonal solver for min_x ||x - y||_2^2 + lam * ||D_1 x||_2^2."""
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


def _crop_or_pad_wavelet(w_2ms: np.ndarray, target_len: int) -> np.ndarray:
    assert target_len % 2 == 1
    L0 = len(w_2ms)
    if L0 == target_len:
        return w_2ms.astype(np.float64).copy()
    h0, h1 = L0 // 2, target_len // 2
    if target_len < L0:
        return w_2ms[h0 - h1 : h0 + h1 + 1].astype(np.float64) * windows.tukey(target_len, alpha=0.2)
    out = np.zeros(target_len, dtype=np.float64)
    out[h1 - h0 : h1 + h0 + 1] = w_2ms
    return out


def smooth_onset_gate(times_2ms: np.ndarray, t_onset_ms: float = 1000.0, ramp_halfwidth_ms: float = 100.0) -> np.ndarray:
    """C1-smooth sin^2 one-sided onset gate g(t) in [0, 1].

    g(t) == 0.0 strictly for t <= t_onset_ms - ramp_halfwidth_ms,
    g(t) == 1.0 strictly for t >= t_onset_ms + ramp_halfwidth_ms.
    """
    t = np.asarray(times_2ms, dtype=np.float64)
    if ramp_halfwidth_ms <= 0.0:
        return (t >= t_onset_ms).astype(np.float64)
    u = np.clip((t - (t_onset_ms - ramp_halfwidth_ms)) / (2.0 * ramp_halfwidth_ms), 0.0, 1.0)
    return np.sin(0.5 * np.pi * u) ** 2


# =============================================================================
# 3. Stationary (E0) & Stage 3 E4-OneSided Non-Stationary Wavelet Builders
# =============================================================================
def build_stationary_wavelet_table(
    w_base_2ms: np.ndarray,
    nt: int,
    support_ms: float = 120.0,
    passband_hz: tuple[float, float] = (15.0, 55.0),
) -> tuple[np.ndarray, dict]:
    """Build exact stationary E0 wavelet table (nt, L)."""
    L = int(round(support_ms / 2.0)) | 1
    w = scale_passband_unity(_crop_or_pad_wavelet(w_base_2ms, L), dt_ms=2.0, band_hz=passband_hz)
    W_t = np.repeat(w[None, :], nt, axis=0).astype(np.float64)
    return W_t, {"model": "E0_Stationary", "L_samples_2ms": L, "support_ms": float((L - 1) * 2.0)}


def build_e4_onesided_wavelet_table(
    S_obs_2ms: np.ndarray,
    times_2ms: np.ndarray,
    w_base_2ms: np.ndarray,
    Q_override: float | None = None,
    one_sided: bool = True,
    t_onset_ms: float = 1000.0,
    ramp_halfwidth_ms: float = 100.0,
    t_ref_ms: float = 950.0,
    f_ref_hz: float = 40.0,
    include_dispersion: bool = True,
    gain_balanced: bool = True,
    win_len_ms: float = 350.0,
    overlap_frac: float = 0.75,
    support_ms: float = 120.0,
    lam_Q: float = 1.5,
    lam_t: float = 4.0,
    lam_f: float = 3.0,
    q_shallow_win: tuple[float, float] = (600.0, 1000.0),
    q_deep_win: tuple[float, float] = (1250.0, 1600.0),
    passband_hz: tuple[float, float] = (15.0, 55.0),
    nfft: int = 512,
) -> tuple[np.ndarray, dict]:
    """Build Stage 3 E4-OneSided Hybrid Q-Regularized Non-Stationary Wavelet Table.

    Mathematical Guarantees:
      1. When ``one_sided=True`` (F3 default), ``g(t) = 0`` strictly for
         ``t <= t_onset_ms - ramp_halfwidth_ms`` (e.g. ``<= 900 ms``), guaranteeing
         ``W_t[t] == w_base`` bit-for-bit over the stationary shallow/upper-clinoform zone.
      2. Below ``t_onset_ms``, engages physical constant-Q attenuation + causal
         Kolsky-Futterman phase dispersion (zero free phase DOF) + Tikhonov-shrunk
         log-amplitude residual ``delta(t, f)`` with C1-smooth sin^2 blending.
      3. When ``gain_balanced=True`` (post-stack gain-recovered F3), every depth row
         conserves exact base L2 energy ``||W_t[t]||_2 == ||w_base||_2``.
      4. When ``Q_eff == inf`` (stationary earth) and local spectral drift is negligible,
         shrinks cleanly back to ``w_base`` without overfitting.
    """
    nt = len(times_2ms)
    L2 = int(round(support_ms / 2.0)) | 1
    h = L2 // 2
    w_b = scale_passband_unity(_crop_or_pad_wavelet(w_base_2ms, L2), dt_ms=2.0, band_hz=passband_hz)
    e_base = float(np.linalg.norm(w_b)) + 1e-30
    f_b, W_b = wt_wav.spectrum(w_b, dt_ms=2.0, nfft=nfft)
    A_base = np.abs(W_b)
    phi_base = np.angle(W_b)

    if Q_override is None:
        q_info = estimate_effective_q(
            S_obs_2ms, times_2ms, t_shallow_win=q_shallow_win, t_deep_win=q_deep_win,
        )
        Q_use = float(q_info["Q_eff"])
    else:
        Q_use = float(Q_override)
        q_info = {"Q_raw": Q_use, "Q_eff": Q_use, "r2": float("nan"), "fallback_stationary": not np.isfinite(Q_use)}

    # Overlapping windows for local Welch spectra
    t_min_eff = max(float(times_2ms[0]) + 80.0, 120.0)
    t_max_eff = min(float(times_2ms[-1]) - 80.0, float(times_2ms[-1]) - 80.0)
    step_ms = max(25.0, win_len_ms * (1.0 - overlap_frac))
    centers = np.arange(t_min_eff + win_len_ms / 2.0, t_max_eff - win_len_ms / 2.0 + 1.0, step_ms)
    if len(centers) < 3:
        centers = np.linspace(t_min_eff + 100.0, t_max_eff - 100.0, 5)
    n_w, n_f = len(centers), len(f_b)
    i_ref = int(np.argmin(np.abs(centers - t_ref_ms)))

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

    # Physical constant-Q prior (strictly forward-attenuating for t > t_ref when one_sided=True)
    dlogA_Q = np.zeros((n_w, n_f), dtype=np.float64)
    phi_Q = np.zeros((n_w, n_f), dtype=np.float64)
    for i, tc in enumerate(centers):
        dt_prop_s = max(0.0, (tc - t_ref_ms) / 1000.0) if one_sided else (tc - t_ref_ms) / 1000.0
        H_q = kolsky_futterman_transfer(
            f_b, dt_prop_s=dt_prop_s, Q=Q_use, f_ref_hz=f_ref_hz,
            include_dispersion=include_dispersion, max_gain_db=3.0 if gain_balanced else 6.0,
        )
        dlogA_Q[i] = np.log(np.maximum(np.abs(H_q), 1e-5))
        phi_Q[i] = np.angle(H_q)

    # Tikhonov-shrunk smooth spectral residual restricted to active seismic band [6, 90] Hz
    f_weight = np.clip((f_b - 6.0) / 6.0, 0.0, 1.0) * np.clip((90.0 - f_b) / 14.0, 0.0, 1.0)
    resid = np.clip((dlogA_obs - dlogA_Q) * f_weight[None, :], -1.8, 1.0) / (1.0 + lam_Q)
    for i in range(n_w):
        resid[i] = _tikhonov_smooth_1d(resid[i], lam=lam_f)
    for j in range(n_f):
        resid[:, j] = _tikhonov_smooth_1d(resid[:, j], lam=lam_t)
    resid -= resid[i_ref : i_ref + 1, :]
    dlogA_tot = np.clip(dlogA_Q + resid, -3.5, 1.2)

    # Synthesize local wavelets at window centers
    win_wavs = np.zeros((n_w, L2), dtype=np.float64)
    c_fft = nfft // 2
    for i in range(n_w):
        A_i = A_base * np.exp(dlogA_tot[i])
        W_i = A_i * np.exp(1j * (phi_base + phi_Q[i]))
        w_full = np.fft.fftshift(np.fft.irfft(W_i, n=nfft))
        w_i = w_full[c_fft - h : c_fft + h + 1] * windows.tukey(L2, alpha=0.15)
        if gain_balanced:
            w_i = w_i * (e_base / (float(np.linalg.norm(w_i)) + 1e-30))
        win_wavs[i] = w_i

    if not gain_balanced:
        ref_ratio = float(e_base / (np.linalg.norm(win_wavs[i_ref]) + 1e-30))
        win_wavs *= ref_ratio

    W_att = np.zeros((nt, L2), dtype=np.float64)
    for k in range(L2):
        W_att[:, k] = np.interp(times_2ms, centers, win_wavs[:, k])

    if one_sided:
        g = smooth_onset_gate(times_2ms, t_onset_ms=t_onset_ms, ramp_halfwidth_ms=ramp_halfwidth_ms)[:, None]
        W_t = (1.0 - g) * w_b[None, :] + g * W_att
        if gain_balanced:
            # Conserve exact L2 energy smoothly across the ramp (while leaving g==0 bit-for-bit identical!)
            mask_blend = (g[:, 0] > 0.0)
            norms = np.linalg.norm(W_t[mask_blend], axis=1, keepdims=True) + 1e-30
            W_t[mask_blend] = W_t[mask_blend] * (e_base / norms)
    else:
        W_t = W_att

    # Compute diagnostic spectral centroids at representative TWT depths
    sample_ts = [300.0, 600.0, 900.0, 1100.0, 1300.0, 1500.0]
    centroids = {}
    for ts in sample_ts:
        if times_2ms[0] <= ts <= times_2ms[-1]:
            it = int(np.argmin(np.abs(times_2ms - ts)))
            fi, Wfi = wt_wav.spectrum(W_t[it], 2.0, nfft=512)
            centroids[f"{int(ts)}ms"] = round(float(wt_wav.band_metrics(fi, np.abs(Wfi))["f_centroid_hz"]), 2)

    return W_t, {
        "model": "E4_OneSided_HybridQ_CausalKF" if one_sided else "E4_TwoSided_HybridQ_CausalKF",
        "one_sided": bool(one_sided),
        "t_onset_ms": float(t_onset_ms),
        "ramp_halfwidth_ms": float(ramp_halfwidth_ms),
        "t_ref_ms": float(t_ref_ms),
        "f_ref_hz": float(f_ref_hz),
        "include_dispersion": bool(include_dispersion),
        "gain_balanced": bool(gain_balanced),
        "Q_used": Q_use if np.isfinite(Q_use) else "inf",
        "q_estimation": q_info,
        "lam_Q": float(lam_Q),
        "lam_t": float(lam_t),
        "lam_f": float(lam_f),
        "win_len_ms": float(win_len_ms),
        "overlap_frac": float(overlap_frac),
        "L_samples_2ms": L2,
        "centroids_hz_by_twt": centroids,
    }


# =============================================================================
# 4. Non-Stationary Physics-Guided MAP Solver & Ensemble Uncertainty Wrapper
# =============================================================================
def run_nonstationary_physics_guided(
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
    """Solve Stage 5 v2 MAP objective under time-varying wavelet operator W_t (nt, L).

    Preserves exact Stage 5 v2 regularization (``full_reg_tapered_edge_tvt``, ``no_clip``,
    frozen Stage 4C structural prior, Cauchy sparsity, lateral TV, edge temporal TV).
    """
    torch.manual_seed(seed)
    t0 = time.time()

    nt, nx = S_obs.shape
    nt_w, L = W_t.shape
    if nt_w != nt or L % 2 != 1:
        raise ValueError(f"Invalid W_t shape {W_t.shape} for nt={nt}")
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
    history = []
    max_grad_norm = 0.0
    for it in range(n_iters):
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
        gn = float(torch.linalg.norm(R.grad).item())
        if gn > max_grad_norm:
            max_grad_norm = gn
        opt.step()
        if it in (0, 25, 55, 85, n_iters - 1):
            history.append(
                {
                    "iter": it,
                    "total": round(float(loss.item()), 6),
                    "data": round(float(l_data.item()), 6),
                    "prior": round(float(l_prior.item()), 6),
                    "sparse": round(float(l_sparse.item()), 6),
                    "tvx": round(float(l_tvx.item()), 6),
                    "tvt": round(float(l_tvt.item()), 6),
                    "grad_norm": round(gn, 5),
                }
            )

    R_est = R.detach()[:, 0, :].T.numpy().astype(np.float32)
    S_rec = nonstationary_convolve_np(R_est, W_t)
    S_enh_display = forward_convolve_np(R_est, polarity_sign * w_target_pos)
    S_enh_geological = forward_convolve_np(R_est, w_target_pos)

    return {
        "R_est": R_est,
        "S_rec": S_rec,
        "S_enh": S_enh_display,
        "S_enh_geological": S_enh_geological,
        "S_diff": (S_enh_display - S_obs).astype(np.float32),
        "S_res_rec": (S_obs.astype(np.float32) - S_rec),
        "max_grad_norm": round(max_grad_norm, 5),
        "loss_history": history,
        "elapsed_s": round(time.time() - t0, 3),
    }


def verify_protected_files_sha256(manifest_path: Path, repo_root: Path = ROOT) -> tuple[int, int]:
    """Verify SHA-256 checksums of all protected project files."""
    import json

    hashes = json.loads(manifest_path.read_text())
    ok = sum(1 for rel, expected in hashes.items() if hashlib.sha256((repo_root / rel).read_bytes()).hexdigest() == expected)
    return ok, len(hashes)
