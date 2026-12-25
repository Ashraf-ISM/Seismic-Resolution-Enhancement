"""Comprehensive Quantitative Reflectivity Investigation & Audit Suite (F3 IL 362).

Strictly read-only against all production code, checkpoints, SEG-Y data, and Stage 4-6 outputs.
Writes all CSV tables, JSON manifests, and publication-quality diagnostic figures exclusively
under ``notebooks/audit/reflectivity_investigation/``.

Run:
    MPLCONFIGDIR=/tmp/mpl .venv/bin/python notebooks/audit/reflectivity_investigation/run_reflectivity_investigation.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.signal import butter, filtfilt, sosfiltfilt, welch
from scipy.stats import gaussian_kde, kurtosis, skew

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parent
TAB_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

for _p in (
    ROOT,
    ROOT / "notebooks/stage5/scripts",
    ROOT / "notebooks/stage5/corrected_validation/scripts",
    ROOT / "notebooks/stage5_nonstationary/scripts",
    ROOT / "F3_INTERACTIVE_VIEWER",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from nonstationary_physics_model import (  # noqa: E402
    build_e4_onesided_wavelet_table,
    estimate_effective_q,
    nonstationary_convolve_np,
    nonstationary_convolve_torch,
    verify_protected_files_sha256,
)
from physics_guided_model import forward_convolve_np  # noqa: E402
from physics_guided_model_v2 import _build_boundary_weights  # noqa: E402
from wavelet_scenarios import build_target_broadband_wavelet, load_all_scenarios  # noqa: E402


# =============================================================================
# Mathematical Metric Helpers
# =============================================================================
def gini_index(x: np.ndarray) -> float:
    """Hurley & Rickard (2009) Gini sparsity index in [0, 1] (Gaussian ~0.414, spike -> 1)."""
    a = np.sort(np.abs(np.asarray(x, dtype=np.float64).ravel()))
    a = a[np.isfinite(a)]
    n = len(a)
    s = float(np.sum(a))
    if n == 0 or s <= 1e-30:
        return 0.0
    k = np.arange(1, n + 1, dtype=np.float64)
    return float(1.0 - 2.0 * np.sum((a / s) * ((n - k + 0.5) / n)))


def hoyer_sparsity(x: np.ndarray) -> float:
    """Hoyer (2004) sparsity in [0, 1] (uniform=0, Gaussian~0.202, single spike=1)."""
    a = np.abs(np.asarray(x, dtype=np.float64).ravel())
    a = a[np.isfinite(a)]
    n = len(a)
    l2 = float(np.linalg.norm(a))
    if n <= 1 or l2 <= 1e-30:
        return 0.0
    l1 = float(np.sum(a))
    sq = np.sqrt(float(n))
    return float((sq - l1 / l2) / (sq - 1.0))


def l1_l2_normalized(x: np.ndarray) -> float:
    """Normalized L1/(sqrt(N)*L2) in (0, 1] (Gaussian = sqrt(2/pi) = 0.7979, spike -> 0)."""
    a = np.abs(np.asarray(x, dtype=np.float64).ravel())
    a = a[np.isfinite(a)]
    l2 = float(np.linalg.norm(a))
    if len(a) == 0 or l2 <= 1e-30:
        return 0.0
    return float(np.sum(a) / (np.sqrt(float(len(a))) * l2))


def corr_1d(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 4:
        return float("nan")
    x, y = x[m], y[m]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def nrmse_1d(est: np.ndarray, ref: np.ndarray) -> float:
    e = np.asarray(est, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    return float(np.sqrt(np.mean((e - r) ** 2)) / (np.sqrt(np.mean(r**2)) + 1e-30))


def acf_fwhm_ms(mat: np.ndarray, dt_ms: float = 2.0) -> float:
    x = np.asarray(mat, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    nt = x.shape[0]
    n2 = 1 << int(np.ceil(np.log2(max(64, 2 * nt))))
    acf = np.mean(np.fft.irfft(np.abs(np.fft.rfft(x, n=n2, axis=0)) ** 2, n=n2, axis=0), axis=1)
    if acf[0] <= 1e-15:
        return float("nan")
    acf = acf[: min(60, nt)] / acf[0]
    below = np.where(acf <= 0.5)[0]
    if len(below) == 0:
        return float("nan")
    k = int(below[0])
    if k == 0:
        return 0.0
    frac = (0.5 - acf[k - 1]) / (acf[k] - acf[k - 1] - 1e-15)
    return float(2.0 * (k - 1 + frac) * dt_ms)


def semblance_3tr(mat: np.ndarray) -> float:
    if mat.shape[1] < 3:
        return float("nan")
    x = np.asarray(mat, dtype=np.float64)
    s_sum = (x[:, :-2] + x[:, 1:-1] + x[:, 2:]) ** 2
    e_sum = 3.0 * (x[:, :-2] ** 2 + x[:, 1:-1] ** 2 + x[:, 2:] ** 2)
    return float(np.sum(s_sum) / (np.sum(e_sum) + 1e-30))


def mean_spectrum(mat: np.ndarray, dt_ms: float = 2.0, nfft: int = 1024) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (freqs_hz, mean_amp, mean_power) with Hann taper along axis 0."""
    x = np.asarray(mat, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    x = x - np.mean(x, axis=0, keepdims=True)
    win = np.hanning(x.shape[0])[:, None]
    X = np.fft.rfft(x * win, n=nfft, axis=0)
    freqs = np.fft.rfftfreq(nfft, d=dt_ms / 1000.0)
    amp = np.mean(np.abs(X), axis=1)
    pwr = np.mean(np.abs(X) ** 2, axis=1)
    return freqs, amp, pwr


def spectral_flatness_wiener(pwr: np.ndarray, mask: np.ndarray) -> float:
    """Geometric-to-arithmetic mean power ratio in [0, 1] (1.0 = perfectly white spectrum)."""
    p = np.maximum(pwr[mask], 1e-30)
    return float(np.exp(np.mean(np.log(p))) / np.mean(p))


def amplitude_sparsity_row(name: str, arr: np.ndarray, dt_ms: float = 2.0) -> dict:
    x = np.asarray(arr, dtype=np.float64)
    flat = x[np.isfinite(x)]
    ax = np.abs(flat)
    rms = float(np.sqrt(np.mean(flat**2))) + 1e-30
    ax_u = ax / rms  # unit-RMS normalized for scale-free comparison across domains
    p50, p75, p90, p95, p99, p995 = [float(np.percentile(ax, q)) for q in (50, 75, 90, 95, 99, 99.5)]
    p995_u = float(np.percentile(ax_u, 99.5))

    row = {
        "signal": name,
        "mean": round(float(np.mean(flat)), 5),
        "std": round(float(np.std(flat)), 4),
        "rms": round(rms, 4),
        "min": round(float(np.min(flat)), 4),
        "max": round(float(np.max(flat)), 4),
        "median_abs": round(p50, 4),
        "p75_abs": round(p75, 4),
        "p90_abs": round(p90, 4),
        "p95_abs": round(p95, 4),
        "p99_abs": round(p99, 4),
        "p99_5_abs": round(p995, 4),
        "skewness": round(float(skew(flat)), 4),
        "excess_kurtosis": round(float(kurtosis(flat, fisher=True)), 4),
        "l1_l2_norm": round(l1_l2_normalized(flat), 4),
        "hoyer_sparsity": round(hoyer_sparsity(flat), 4),
        "gini_index": round(gini_index(flat), 4),
        "pct_near_zero_lt_0p05rms": round(100.0 * float(np.mean(ax_u < 0.05)), 2),
        "pct_near_zero_lt_0p10rms": round(100.0 * float(np.mean(ax_u < 0.10)), 2),
        "pct_near_zero_lt_0p25rms": round(100.0 * float(np.mean(ax_u < 0.25)), 2),
        "pct_near_zero_lt_0p50rms": round(100.0 * float(np.mean(ax_u < 0.50)), 2),
        "pct_nonzero_gt_5pct_p995": round(100.0 * float(np.mean(ax_u > 0.05 * p995_u)), 2),
        "pct_nonzero_gt_10pct_p995": round(100.0 * float(np.mean(ax_u > 0.10 * p995_u)), 2),
        "pct_nonzero_gt_20pct_p995": round(100.0 * float(np.mean(ax_u > 0.20 * p995_u)), 2),
        "acf_fwhm_ms": round(acf_fwhm_ms(x, dt_ms=dt_ms), 3),
        "lat_corr_1tr": round(corr_1d(x[:, :-1], x[:, 1:]), 4) if x.ndim == 2 and x.shape[1] > 1 else float("nan"),
        "semblance_3tr": round(semblance_3tr(x), 4) if x.ndim == 2 and x.shape[1] > 2 else float("nan"),
    }
    return row


def spectral_row(name: str, mat: np.ndarray, dt_ms: float = 2.0, nfft: int = 1024) -> dict:
    f, amp, pwr = mean_spectrum(mat, dt_ms=dt_ms, nfft=nfft)
    tot_p = float(np.sum(pwr)) + 1e-30
    m_sig = (f >= 5.0) & (f <= 125.0)
    m_pb = (f >= 12.0) & (f <= 78.0)
    f_dom = float(f[m_sig][int(np.argmax(amp[m_sig]))])
    f_cent_amp = float(np.sum(f[m_sig] * amp[m_sig]) / (np.sum(amp[m_sig]) + 1e-30))
    f_cent_pwr = float(np.sum(f[m_sig] * pwr[m_sig]) / (np.sum(pwr[m_sig]) + 1e-30))
    a_pk = float(np.max(amp[m_sig]))
    m6 = m_sig & (amp >= 0.5 * a_pk)
    bw_6db = float(f[m6][-1] - f[m6][0]) if np.any(m6) else 0.0

    def _band_pct(lo, hi):
        mb = (f >= lo) & (f < hi)
        return round(100.0 * float(np.sum(pwr[mb])) / tot_p, 3)

    return {
        "signal": name,
        "f_dom_hz": round(f_dom, 2),
        "f_centroid_amp_hz": round(f_cent_amp, 2),
        "f_centroid_pwr_hz": round(f_cent_pwr, 2),
        "bw_6db_hz": round(bw_6db, 2),
        "flatness_12_78hz": round(spectral_flatness_wiener(pwr, m_pb), 4),
        "pct_pwr_0_12hz": _band_pct(0.0, 12.0),
        "pct_pwr_12_60hz": _band_pct(12.0, 60.0),
        "pct_pwr_60_78hz": _band_pct(60.0, 78.0),
        "pct_pwr_78_96hz": _band_pct(78.0, 96.0),
        "pct_pwr_96_125hz": _band_pct(96.0, 125.0),
        "pct_pwr_gt_125hz": round(100.0 * float(np.sum(pwr[f >= 125.0])) / tot_p, 4),
        "pct_pwr_in_12_78hz": _band_pct(12.0, 78.0),
    }


def main() -> None:
    t0 = time.time()
    print("=== REFLECTIVITY ESTIMATION TECHNICAL INVESTIGATION (F3 IL 362) ===")

    # 0. Verify 20/20 protected SHA-256 checksums BEFORE running
    manifest_path = ROOT / "notebooks/stage6_synthetic_validation/manifests/protected_files_sha256_before.json"
    ok_pre, n_prot = verify_protected_files_sha256(manifest_path, ROOT)
    assert ok_pre == n_prot, f"Pre-run SHA-256 check failed: {ok_pre}/{n_prot}"
    print(f"[0] Protected SHA-256 pre-check: {ok_pre}/{n_prot} intact")

    # 1. Load locked Stage 5 v2 & Stage 3 Non-Stationary IL 362 arrays (read-only)
    v2_base = ROOT / "notebooks/stage5/corrected_validation/outputs/baseline"
    v2_s1 = ROOT / "notebooks/stage5/corrected_validation/outputs/S1_well_lsq"
    ns_il362 = ROOT / "notebooks/stage5_nonstationary/outputs/il362"
    ns_wav = ROOT / "notebooks/stage5_nonstationary/outputs/wavelets"

    axes = np.load(v2_base / "il362_axes_v2.npz")
    t2 = axes["times_2ms_ms"].astype(np.float64)
    xl = axes["crosslines"].astype(np.int64)
    rms_scale_il362 = float(axes["rms_scale"])
    alpha_4c = float(axes["alpha_4c"])

    S_obs = np.load(v2_base / "il362_original_seismic_2ms_unclipped_norm.npy").astype(np.float32)
    R_prior = np.load(v2_base / "il362_baseline_4c_aligned_R_est.npy").astype(np.float32)
    S_4c_enh = np.load(v2_base / "il362_baseline_4c_aligned_S_enh.npy").astype(np.float32)

    z_hq_s1 = np.load(ns_il362 / "il362_S1_e4_onesided_outputs.npz")
    z_hq_s2 = np.load(ns_il362 / "il362_S2_e4_onesided_outputs.npz")
    R_hq = z_hq_s1["R_est"].astype(np.float32)
    S_enh_hq = z_hq_s1["S_enh"].astype(np.float32)
    S_enh_geo_hq = z_hq_s1["S_enh_geological"].astype(np.float32)
    S_rec_hq_saved = z_hq_s1["S_rec"].astype(np.float32)
    R_mask_hq = z_hq_s1["R_mask"].astype(bool)
    R_hq_s2 = z_hq_s2["R_est"].astype(np.float32)

    R_stat = np.load(v2_s1 / "il362_S1_R_est.npy").astype(np.float32)
    S_enh_stat = np.load(v2_s1 / "il362_S1_S_enh.npy").astype(np.float32)
    S_rec_stat_saved = np.load(v2_s1 / "il362_S1_S_rec.npy").astype(np.float32)

    W_t_s1 = np.load(ns_wav / "il362_S1_W_t_e4_onesided.npy").astype(np.float64)
    W_t_meta = json.loads((ns_wav / "il362_S1_W_t_metadata.json").read_text())
    scenarios = {s.scenario_id: s for s in load_all_scenarios(ROOT)}
    w_s1_op = scenarios["S1"].w_op_passband.astype(np.float64)
    w_s2_op = scenarios["S2"].w_op_passband.astype(np.float64)
    w_target_pos, t_wav = build_target_broadband_wavelet()

    # Verify viewer scale discrepancy (2504.41 vs 2482.72)
    from f3_enhancement_engine import GLOBAL_SURVEY_RMS, ALPHA_4C_GLOBAL

    viewer_scale_ratio = rms_scale_il362 / GLOBAL_SURVEY_RMS

    # Load F02-1 real well-log reflectivity (4 ms grid, XL 336)
    well_f021 = np.load(ROOT / "notebooks/audit/wavelet_calibration/synthetics/F02_1_synthetics_opendtect_wlt.npz")
    tw4 = well_f021["times_ms"].astype(np.float64)
    r_well_raw = well_f021["reflectivity_zero_filled"].astype(np.float64)
    w_valid = well_f021["valid_mask"].astype(bool)
    w_tie = w_valid & (tw4 >= 600.0) & (tw4 <= 1300.0)
    # Band-limited F02-1 well reflectivity (convolved with exact 4 ms Ormsby target wavelet)
    w_tgt_4ms = w_target_pos[::2]
    r_well_bl = np.convolve(r_well_raw, w_tgt_4ms / (np.sum(np.abs(w_tgt_4ms)) * 0.0 + 1.0), mode="same")
    # Also compute exact 12-78 Hz Ormsby-filtered well reflectivity with unit passband gain on 4 ms
    r_well_bl = np.convolve(r_well_raw, w_tgt_4ms * 2.0, mode="same")

    # Define analysis windows
    m_int = (t2 >= 200.0) & (t2 <= 1640.0)
    m_uz_t = (t2 >= 204.0) & (t2 <= 498.0)
    m_uz_x = (xl >= 373) & (xl <= 791)
    m_cz_t = (t2 >= 700.0) & (t2 <= 1250.0)
    m_cz_x = (xl >= 310) & (xl <= 560)

    zones = {
        "Full Interior (200-1640 ms)": (m_int, np.ones(len(xl), dtype=bool)),
        "User Zoom (204-498 ms, XL 373-791)": (m_uz_t, m_uz_x),
        "Clinoform Zoom (700-1250 ms, XL 310-560)": (m_cz_t, m_cz_x),
        "Shallow (200-600 ms)": ((t2 >= 200.0) & (t2 <= 600.0), np.ones(len(xl), dtype=bool)),
        "Upper-Mid (600-1000 ms)": ((t2 >= 600.0) & (t2 <= 1000.0), np.ones(len(xl), dtype=bool)),
        "Lower-Mid (1000-1300 ms)": ((t2 >= 1000.0) & (t2 <= 1300.0), np.ones(len(xl), dtype=bool)),
        "Deep (1300-1640 ms)": ((t2 >= 1300.0) & (t2 <= 1640.0), np.ones(len(xl), dtype=bool)),
    }

    # =========================================================================
    # SECTION 4A & 4B: Amplitude Distribution & Sparsity Table
    # =========================================================================
    print("[1] Computing amplitude distribution & sparsity diagnostics...")
    rows_amp = [
        amplitude_sparsity_row("Original F3 Seismic (S_obs)", S_obs[m_int]),
        amplitude_sparsity_row("Enhanced Seismic (S_enh, S1_HQ)", S_enh_hq[m_int]),
        amplitude_sparsity_row("Frozen 4C Prior (alpha*R_4c)", R_prior[m_int]),
        amplitude_sparsity_row("Estimated Reflectivity (R_est, S1_HQ)", R_hq[m_int]),
        amplitude_sparsity_row("Estimated Reflectivity (R_est, S1 Stat)", R_stat[m_int]),
        amplitude_sparsity_row("Estimated Reflectivity (R_est, S2_HQ)", R_hq_s2[m_int]),
        amplitude_sparsity_row("Confidence-Masked R_est (S1_HQ, R_mask)", np.where(R_mask_hq[m_int], R_hq[m_int], 0.0)),
        amplitude_sparsity_row("User Zoom: S_obs (204-498 ms)", S_obs[np.ix_(m_uz_t, m_uz_x)]),
        amplitude_sparsity_row("User Zoom: S_enh (S1_HQ)", S_enh_hq[np.ix_(m_uz_t, m_uz_x)]),
        amplitude_sparsity_row("User Zoom: R_est (S1_HQ)", R_hq[np.ix_(m_uz_t, m_uz_x)]),
        amplitude_sparsity_row("F02-1 Real Well Log R (4 ms raw, 600-1300 ms)", r_well_raw[w_tie], dt_ms=4.0),
        amplitude_sparsity_row("F02-1 Real Well Log R (12-78 Hz band-limited)", r_well_bl[w_tie], dt_ms=4.0),
    ]
    df_amp = pd.DataFrame(rows_amp)
    df_amp.to_csv(TAB_DIR / "table1_amplitude_and_sparsity.csv", index=False)

    # =========================================================================
    # SECTION 4C: Frequency-Domain & Deconvolution Spectral Ratio Diagnostics
    # =========================================================================
    print("[2] Computing frequency-domain & deconvolution spectral transfer metrics...")
    rows_spec = [
        spectral_row("Original F3 Seismic (S_obs, Full)", S_obs[m_int]),
        spectral_row("Enhanced Seismic (S_enh S1_HQ, Full)", S_enh_hq[m_int]),
        spectral_row("Frozen 4C Prior (R_prior, Full)", R_prior[m_int]),
        spectral_row("Estimated Reflectivity (R_est S1_HQ, Full)", R_hq[m_int]),
        spectral_row("Estimated Reflectivity (R_est S1 Stat, Full)", R_stat[m_int]),
        spectral_row("Forward Reconstruction (S_rec S1_HQ, Full)", S_rec_hq_saved[m_int]),
        spectral_row("Residual (S_obs - S_rec, Full)", (S_obs - S_rec_hq_saved)[m_int]),
        spectral_row("User Zoom: S_obs (204-498 ms)", S_obs[np.ix_(m_uz_t, m_uz_x)]),
        spectral_row("User Zoom: S_enh (S1_HQ)", S_enh_hq[np.ix_(m_uz_t, m_uz_x)]),
        spectral_row("User Zoom: R_est (S1_HQ)", R_hq[np.ix_(m_uz_t, m_uz_x)]),
        spectral_row("Deep (1300-1640 ms): S_obs", S_obs[(t2 >= 1300.0) & (t2 <= 1640.0)]),
        spectral_row("Deep (1300-1640 ms): S_enh (S1_HQ)", S_enh_hq[(t2 >= 1300.0) & (t2 <= 1640.0)]),
        spectral_row("Deep (1300-1640 ms): R_est (S1_HQ)", R_hq[(t2 >= 1300.0) & (t2 <= 1640.0)]),
        spectral_row("Deep (1300-1640 ms): R_est (S1 Stat)", R_stat[(t2 >= 1300.0) & (t2 <= 1640.0)]),
    ]
    df_spec = pd.DataFrame(rows_spec)
    df_spec.to_csv(TAB_DIR / "table2_spectral_and_deconv_metrics.csv", index=False)

    # =========================================================================
    # SECTION 4D: Cross-Correlations & Individual Trace Checks (incl. F02-1)
    # =========================================================================
    print("[3] Computing cross-correlations & individual trace diagnostics...")
    j_f021 = int(np.argmin(np.abs(xl - 336)))
    j_mid_uz = int(np.argmin(np.abs(xl - 582)))
    j_salt = int(np.argmin(np.abs(xl - 850)))

    pair_rows = []
    for zname, (mt, mx) in [
        ("Full Interior (200-1640 ms)", zones["Full Interior (200-1640 ms)"]),
        ("User Zoom (204-498 ms, XL 373-791)", zones["User Zoom (204-498 ms, XL 373-791)"]),
        ("Clinoform Zoom (700-1250 ms, XL 310-560)", zones["Clinoform Zoom (700-1250 ms, XL 310-560)"]),
        ("Deep (1300-1640 ms)", zones["Deep (1300-1640 ms)"]),
    ]:
        so = S_obs[np.ix_(mt, mx)]
        se = S_enh_hq[np.ix_(mt, mx)]
        rp = R_prior[np.ix_(mt, mx)]
        re = R_hq[np.ix_(mt, mx)]
        rs = R_stat[np.ix_(mt, mx)]
        sr = S_rec_hq_saved[np.ix_(mt, mx)]
        pair_rows.append(
            {
                "region": zname,
                "corr(R_est, S_obs)": round(corr_1d(re, so), 4),
                "corr(R_est, -S_obs)": round(corr_1d(re, -so), 4),
                "corr(R_est, S_enh)": round(corr_1d(re, se), 4),
                "corr(R_est, -S_enh)": round(corr_1d(re, -se), 4),
                "corr(R_est, S_enh_geological)": round(corr_1d(re, S_enh_geo_hq[np.ix_(mt, mx)]), 4),
                "corr(R_est, R_prior_4C)": round(corr_1d(re, rp), 4),
                "nrmse(R_est, R_prior_4C)": round(nrmse_1d(re, rp), 4),
                "nrmse(R_est, -S_enh)": round(nrmse_1d(re, -se), 4),
                "corr(S_obs, S_enh)": round(corr_1d(so, se), 4),
                "corr(S_obs, S_rec)": round(corr_1d(so, sr), 4),
                "corr(R_est_HQ, R_est_Stat)": round(corr_1d(re, rs), 4),
                "nrmse(R_est_HQ, R_est_Stat)": round(nrmse_1d(re, rs), 4),
            }
        )

    # F02-1 well-trace comparison at XL 336 on native 4 ms grid (600-1300 ms valid mask)
    r_hq_4ms_f021 = R_hq[::2, j_f021]
    r_pr_4ms_f021 = R_prior[::2, j_f021]
    s_obs_4ms_f021 = S_obs[::2, j_f021]
    s_enh_geo_4ms_f021 = S_enh_geo_hq[::2, j_f021]
    well_corr_summary = {
        "well": "F02-1 (IL 362, XL 336, 600-1300 ms valid 4 ms samples)",
        "n_valid_4ms_samples": int(w_tie.sum()),
        "corr(R_est, Well_R_raw)": round(corr_1d(r_hq_4ms_f021[w_tie], r_well_raw[w_tie]), 4),
        "corr(R_est, Well_R_bandlimited_12_78Hz)": round(corr_1d(r_hq_4ms_f021[w_tie], r_well_bl[w_tie]), 4),
        "corr(R_prior_4C, Well_R_raw)": round(corr_1d(r_pr_4ms_f021[w_tie], r_well_raw[w_tie]), 4),
        "corr(R_prior_4C, Well_R_bandlimited_12_78Hz)": round(corr_1d(r_pr_4ms_f021[w_tie], r_well_bl[w_tie]), 4),
        "corr(S_enh_geological, Well_R_bandlimited_12_78Hz)": round(corr_1d(s_enh_geo_4ms_f021[w_tie], r_well_bl[w_tie]), 4),
        "corr(-S_obs, Well_R_raw)": round(corr_1d(-s_obs_4ms_f021[w_tie], r_well_raw[w_tie]), 4),
        "corr(-S_obs, Well_R_bandlimited_12_78Hz)": round(corr_1d(-s_obs_4ms_f021[w_tie], r_well_bl[w_tie]), 4),
        "corr(S_obs, Well_syn_lsq_joint)": round(corr_1d(s_obs_4ms_f021[w_tie], well_f021["syn_lsq_joint_insample"][w_tie]), 4),
    }
    df_pairs = pd.DataFrame(pair_rows)
    df_pairs.to_csv(TAB_DIR / "table3_cross_correlations_and_traces.csv", index=False)

    # =========================================================================
    # SECTION 5: Independent Forward-Modelling Validation & Non-Uniqueness Check
    # =========================================================================
    print("[4] Running independent forward-modelling validation (non-stationary & stationary)...")
    S_rec_recomp_hq = nonstationary_convolve_np(R_hq, W_t_s1)
    S_rec_recomp_stat_of_hq = forward_convolve_np(R_hq, w_s1_op)
    S_rec_recomp_stat = forward_convolve_np(R_stat, w_s1_op)
    S_enh_recomp_hq = forward_convolve_np(R_hq, -w_target_pos)

    parity_srec_hq = float(np.max(np.abs(S_rec_recomp_hq - S_rec_hq_saved)))
    parity_senh_hq = float(np.max(np.abs(S_enh_recomp_hq - S_enh_hq)))
    parity_srec_stat = float(np.max(np.abs(S_rec_recomp_stat - S_rec_stat_saved)))
    print(
        f"    Forward-operator bit-level parity: "
        f"max|S_rec_HQ - saved|={parity_srec_hq:.2e}, max|S_enh_HQ - saved|={parity_senh_hq:.2e}, "
        f"max|S_rec_Stat - saved|={parity_srec_stat:.2e}"
    )

    fwd_rows = []
    for zname, (mt, mx) in zones.items():
        so = S_obs[np.ix_(mt, mx)].astype(np.float64)
        for mtag, sr in [
            ("S1_HQ_NonStat_W_t * R_hq", S_rec_recomp_hq[np.ix_(mt, mx)].astype(np.float64)),
            ("S1_Stat_W0 * R_hq (mismatch test)", S_rec_recomp_stat_of_hq[np.ix_(mt, mx)].astype(np.float64)),
            ("S1_Stat_W0 * R_stat", S_rec_recomp_stat[np.ix_(mt, mx)].astype(np.float64)),
            ("S_enh_HQ = (-W_target) * R_hq", S_enh_hq[np.ix_(mt, mx)].astype(np.float64)),
        ]:
            res = so - sr
            rel_e = float(np.sum(res**2) / (np.sum(so**2) + 1e-30))
            fwd_rows.append(
                {
                    "zone": zname,
                    "forward_model": mtag,
                    "corr_vs_S_obs": round(corr_1d(sr, so), 4),
                    "nrmse_vs_S_obs": round(nrmse_1d(sr, so), 4),
                    "rel_energy_err_pct": round(100.0 * rel_e, 2),
                    "rms_ratio_rec_over_obs": round(float(np.sqrt(np.mean(sr**2)) / (np.sqrt(np.mean(so**2)) + 1e-30)), 4),
                    "residual_rms": round(float(np.sqrt(np.mean(res**2))), 4),
                    "residual_lat_corr": round(corr_1d(res[:, :-1], res[:, 1:]), 4),
                }
            )
    df_fwd = pd.DataFrame(fwd_rows)
    df_fwd.to_csv(TAB_DIR / "table4_forward_model_validation.csv", index=False)

    # Frequency-dependent reconstruction error & spectral coherence (Full Interior + Deep)
    freq_bands = [(0.0, 12.0), (12.0, 35.0), (35.0, 60.0), (60.0, 85.0), (85.0, 125.0)]
    fband_rows = []
    for zname, mt in [
        ("Full Interior (200-1640 ms)", m_int),
        ("User Zoom (204-498 ms)", m_uz_t),
        ("Deep (1300-1640 ms)", (t2 >= 1300.0) & (t2 <= 1640.0)),
    ]:
        so = S_obs[mt].astype(np.float64)
        sr_hq = S_rec_recomp_hq[mt].astype(np.float64)
        sr_st = S_rec_recomp_stat[mt].astype(np.float64)
        win = np.hanning(so.shape[0])[:, None]
        nfft = 1024
        freqs = np.fft.rfftfreq(nfft, d=0.002)
        Fo = np.fft.rfft(so * win, n=nfft, axis=0)
        Fh = np.fft.rfft(sr_hq * win, n=nfft, axis=0)
        Fs = np.fft.rfft(sr_st * win, n=nfft, axis=0)
        for lo, hi in freq_bands:
            mb = (freqs >= lo) & (freqs < hi)
            eo = float(np.sum(np.abs(Fo[mb]) ** 2)) + 1e-30
            eh = float(np.sum(np.abs(Fo[mb] - Fh[mb]) ** 2))
            es = float(np.sum(np.abs(Fo[mb] - Fs[mb]) ** 2))
            # Magnitude-squared coherence proxy across traces
            coh_h = float(np.abs(np.sum(Fo[mb] * np.conj(Fh[mb]))) / (np.sqrt(eo * float(np.sum(np.abs(Fh[mb]) ** 2))) + 1e-30))
            coh_s = float(np.abs(np.sum(Fo[mb] * np.conj(Fs[mb]))) / (np.sqrt(eo * float(np.sum(np.abs(Fs[mb]) ** 2))) + 1e-30))
            amp_ratio_h = float(np.sqrt(float(np.sum(np.abs(Fh[mb]) ** 2)) / eo))
            fband_rows.append(
                {
                    "zone": zname,
                    "band_hz": f"{int(lo)}-{int(hi)} Hz",
                    "hq_band_nrmse": round(float(np.sqrt(eh / eo)), 4),
                    "stat_band_nrmse": round(float(np.sqrt(es / eo)), 4),
                    "hq_spectral_coh": round(coh_h, 4),
                    "stat_spectral_coh": round(coh_s, 4),
                    "hq_amp_ratio_rec_obs": round(amp_ratio_h, 4),
                }
            )
    df_fband = pd.DataFrame(fband_rows)
    df_fband.to_csv(TAB_DIR / "table5_frequency_band_recon_error.csv", index=False)

    # =========================================================================
    # SECTION 3 & 7: Exact MAP Loss/Gradient Budget & Null-Space Proof
    # =========================================================================
    print("[5] Measuring exact MAP loss/gradient norms & band-limit null-space non-uniqueness...")
    cfg_ns = yaml.safe_load((ROOT / "notebooks/stage5_nonstationary/config/stage5_nonstationary_config.yaml").read_text())
    scfg = cfg_ns["solver_invariants"]
    nt, nx = S_obs.shape
    w_data_np, w_edge_tvt_np = _build_boundary_weights(nt, 30, ramp=int(scfg["data_ramp"]))
    w_data_t = torch.from_numpy(w_data_np).view(1, 1, nt)
    w_edge_tvt_t = torch.from_numpy(w_edge_tvt_np).view(1, 1, nt - 1)
    S_t = torch.from_numpy(S_obs.T.copy()).unsqueeze(1)
    Rp_t = torch.from_numpy(R_prior.T.copy()).unsqueeze(1)
    W_tt = torch.from_numpy(W_t_s1.astype(np.float32).copy())

    grad_rows = []
    for stage_lbl, R_arr in [("Iter 0 (R = R_prior)", R_prior), ("Iter 110 (Converged R_est)", R_hq)]:
        R_var = torch.from_numpy(R_arr.T.copy()).unsqueeze(1).requires_grad_(True)
        S_rec_t = nonstationary_convolve_torch(R_var, W_tt)
        terms = {
            "L_data (lam=1.0)": float(scfg["lam_data"]) * torch.sum(w_data_t * (S_rec_t - S_t) ** 2) / (nx * nt),
            "L_prior (lam=0.35)": float(scfg["lam_prior"]) * torch.mean((R_var - Rp_t) ** 2),
            "L_Cauchy (lam=0.15, sig=0.35)": float(scfg["lam_sparse"]) * torch.mean(
                (float(scfg["sigma_s"]) ** 2) * torch.log1p((R_var / float(scfg["sigma_s"])) ** 2)
            ),
            "L_TVx (lam=0.08)": float(scfg["lam_tvx"]) * torch.mean(
                torch.sqrt((R_var[1:] - R_var[:-1]) ** 2 + float(scfg["eps_tv"]))
            ),
            "L_TVt_edge (lam=0.25)": float(scfg["lam_tvt"]) * torch.sum(
                w_edge_tvt_t * torch.sqrt((R_var[:, :, 1:] - R_var[:, :, :-1]) ** 2 + float(scfg["eps_tv"]))
            ) / (nx * nt),
        }
        g_norms = {}
        vals = {}
        for tname, tloss in terms.items():
            g = torch.autograd.grad(tloss, R_var, retain_graph=True)[0]
            g_norms[tname] = float(torch.linalg.norm(g).item())
            vals[tname] = float(tloss.item())
        tot_g = sum(g_norms.values()) + 1e-30
        tot_l = sum(vals.values()) + 1e-30
        for tname in terms:
            grad_rows.append(
                {
                    "stage": stage_lbl,
                    "term": tname,
                    "weighted_loss": round(vals[tname], 6),
                    "loss_share_pct": round(100.0 * vals[tname] / tot_l, 2),
                    "grad_l2_norm": round(g_norms[tname], 6),
                    "grad_share_pct": round(100.0 * g_norms[tname] / tot_g, 2),
                }
            )

    # Null-space non-uniqueness demonstration: add 50% RMS high-frequency (>95 Hz) spike-like perturbation
    rng = np.random.default_rng(42)
    sos_hp = butter(6, 95.0, btype="highpass", fs=500.0, output="sos")
    oob_noise = sosfiltfilt(sos_hp, rng.standard_normal(R_hq.shape), axis=0).astype(np.float64)
    oob_noise = oob_noise * (0.50 * float(np.sqrt(np.mean(R_hq[m_int] ** 2))) / (float(np.sqrt(np.mean(oob_noise[m_int] ** 2))) + 1e-30))
    R_oob = (R_hq.astype(np.float64) + oob_noise).astype(np.float32)
    S_rec_oob = nonstationary_convolve_np(R_oob, W_t_s1)
    nullspace_summary = {
        "perturbation_band_hz": "95-250 Hz (strictly above wavelet passband)",
        "perturbation_rms_frac_of_R": 0.50,
        "corr(R_perturbed, R_est)": round(corr_1d(R_oob[m_int], R_hq[m_int]), 4),
        "nrmse(R_perturbed, R_est)": round(nrmse_1d(R_oob[m_int], R_hq[m_int]), 4),
        "corr(S_rec_perturbed, S_rec_orig)": round(corr_1d(S_rec_oob[m_int], S_rec_recomp_hq[m_int]), 6),
        "nrmse(S_rec_perturbed, S_rec_orig)": round(nrmse_1d(S_rec_oob[m_int], S_rec_recomp_hq[m_int]), 6),
        "corr(S_rec_perturbed, S_obs)": round(corr_1d(S_rec_oob[m_int], S_obs[m_int]), 4),
        "nrmse(S_rec_perturbed, S_obs)": round(nrmse_1d(S_rec_oob[m_int], S_obs[m_int]), 4),
    }

    df_grad = pd.DataFrame(grad_rows)
    df_grad.to_csv(TAB_DIR / "table6_loss_gradient_and_nullspace.csv", index=False)

    # =========================================================================
    # SECTION 6: Non-Stationarity Audit Across Depth & Across Survey Inlines
    # =========================================================================
    print("[6] Auditing non-stationarity across depth zones and survey inlines...")
    ns_rows = []
    for zname, (mt, mx) in zones.items():
        r_hq_z = R_hq[np.ix_(mt, mx)]
        r_st_z = R_stat[np.ix_(mt, mx)]
        s_hq_z = S_enh_hq[np.ix_(mt, mx)]
        s_st_z = S_enh_stat[np.ix_(mt, mx)]
        w_mid = W_t_s1[int(np.mean(np.where(mt)[0]))]
        fw, amp_w, _ = mean_spectrum(w_mid, dt_ms=2.0, nfft=1024)
        mw = (fw >= 5.0) & (fw <= 115.0)
        w_cent = float(np.sum(fw[mw] * amp_w[mw]) / (np.sum(amp_w[mw]) + 1e-30))
        ns_rows.append(
            {
                "zone": zname,
                "mid_wavelet_centroid_hz": round(w_cent, 2),
                "max_abs_diff_R_HQ_vs_Stat": round(float(np.max(np.abs(r_hq_z - r_st_z))), 6),
                "nrmse_R_HQ_vs_Stat": round(nrmse_1d(r_hq_z, r_st_z), 5),
                "corr_R_HQ_vs_Stat": round(corr_1d(r_hq_z, r_st_z), 5),
                "nrmse_Senh_HQ_vs_Stat": round(nrmse_1d(s_hq_z, s_st_z), 5),
                "rec_nrmse_HQ": round(nrmse_1d(S_rec_recomp_hq[np.ix_(mt, mx)], S_obs[np.ix_(mt, mx)]), 4),
                "rec_nrmse_Stat": round(nrmse_1d(S_rec_recomp_stat[np.ix_(mt, mx)], S_obs[np.ix_(mt, mx)]), 4),
            }
        )
    df_ns = pd.DataFrame(ns_rows)
    df_ns.to_csv(TAB_DIR / "table7_nonstationarity_comparison.csv", index=False)

    # Check Q_eff across survey-wide transects (IL 244, 362, 442, 722)
    q_by_inline = {}
    tr_dir = ROOT / "notebooks/stage6_final/outputs/transects_survey_wide"
    for il_n in (244, 362, 442, 722):
        tp = tr_dir / f"il{il_n:03d}_v2_3d_transect.npz"
        if tp.exists():
            with np.load(tp) as zt:
                s_tr = zt["Orig"].astype(np.float32)
                live = np.all(np.isfinite(s_tr), axis=0)
                q_by_inline[f"IL_{il_n}"] = estimate_effective_q(s_tr[:, live], t2)

    # =========================================================================
    # GENERATE ALL 6 PUBLICATION-QUALITY DIAGNOSTIC FIGURES
    # =========================================================================
    print("[7] Rendering 6 publication-quality diagnostic figures...")

    # --- FIGURE 1: Three-Section Comparison (User Zoom + Clinoform Zoom + Difference (-S_enh - R_est)) ---
    fig, axes = plt.subplots(2, 4, figsize=(18.5, 9.2), dpi=200)
    fig.patch.set_facecolor("white")
    clip = 3.0
    for row_i, (rtitle, mt, mx) in enumerate(
        [
            ("User Zoom (204-498 ms, XL 373-791)", m_uz_t, m_uz_x),
            ("Clinoform Zoom (700-1250 ms, XL 310-560)", m_cz_t, m_cz_x),
        ]
    ):
        ext = [xl[mx][0], xl[mx][-1], t2[mt][-1], t2[mt][0]]
        so = S_obs[np.ix_(mt, mx)]
        se = S_enh_hq[np.ix_(mt, mx)]
        re = R_hq[np.ix_(mt, mx)]
        diff_se_re = (-se) - re  # Exact spectral difference removed by -W_target!
        panels = [
            (so, f"{'A' if row_i == 0 else 'E'}. Original Seismic S_obs\n{rtitle}", clip),
            (se, f"{'B' if row_i == 0 else 'F'}. Enhanced Seismic S_enh (S1_HQ)\nCorr(S_obs, S_enh)={corr_1d(so, se):.3f}", clip),
            (re, f"{'C' if row_i == 0 else 'G'}. Raw Estimated Reflectivity R_est\nCorr(R_est, -S_enh)={corr_1d(re, -se):.3f}", clip * 0.85),
            (diff_se_re, f"{'D' if row_i == 0 else 'H'}. Difference: (-S_enh) - R_est\nNRMSE={nrmse_1d(-se, re):.3f} (out-of-12-78 Hz tail)", clip * 0.85),
        ]
        for col_i, (arr_p, ttl, clp) in enumerate(panels):
            im = axes[row_i, col_i].imshow(arr_p, cmap="RdBu_r", vmin=-clp, vmax=clp, aspect="auto", extent=ext)
            axes[row_i, col_i].set_title(ttl, fontsize=9.5, fontweight="bold")
            axes[row_i, col_i].set_xlabel("Crossline", fontsize=8.5)
            axes[row_i, col_i].set_ylabel("TWT (ms)", fontsize=8.5)
    fig.suptitle(
        "Figure 1: Three-Section Comparison & Polarity-Aligned Residual Between Enhanced Seismic and Raw R_est (F3 IL 362)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(left=0.045, right=0.92, top=0.90, bottom=0.07, wspace=0.22, hspace=0.34)
    cax = fig.add_axes([0.935, 0.14, 0.013, 0.72])
    fig.colorbar(im, cax=cax, label="Normalized Amplitude (IL 362 RMS units)")
    fig.savefig(FIG_DIR / "fig1_three_section_comparison.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- FIGURE 2: Amplitude Histograms & Sparsity Diagnostics (Including Real F02-1 Well Log!) ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: Unit-RMS normalized amplitude density (log-y)
    bins = np.linspace(-4.5, 4.5, 140)
    for lbl, arr, col, ls, lw in [
        ("Original S_obs", S_obs[m_int], "#475569", "-", 1.7),
        ("Enhanced S_enh (S1_HQ)", S_enh_hq[m_int], "#dc2626", "--", 1.5),
        ("Frozen 4C Prior (R_prior)", R_prior[m_int], "#7c3aed", ":", 1.6),
        ("Estimated R_est (S1_HQ)", R_hq[m_int], "#1d4ed8", "-", 1.9),
    ]:
        u = arr.ravel() / (np.sqrt(np.mean(arr**2)) + 1e-12)
        hist, edges = np.histogram(u, bins=bins, density=True)
        ctrs = 0.5 * (edges[:-1] + edges[1:])
        axes[0].semilogy(ctrs, np.maximum(hist, 1e-4), color=col, ls=ls, lw=lw, label=lbl)
    # Smooth KDE for 123-sample F02-1 real well reflectivity
    u_well = r_well_raw[w_tie] / (np.sqrt(np.mean(r_well_raw[w_tie] ** 2)) + 1e-12)
    kde_grid = np.linspace(-4.2, 4.2, 200)
    kde_pdf = gaussian_kde(u_well, bw_method=0.35)(kde_grid)
    axes[0].semilogy(kde_grid, np.maximum(kde_pdf, 1e-4), color="#059669", ls="-.", lw=1.8, label="F02-1 Well R (raw 4 ms, KDE)")
    # Gaussian reference
    g_pdf = np.exp(-0.5 * bins**2) / np.sqrt(2.0 * np.pi)
    axes[0].semilogy(bins, np.maximum(g_pdf, 1e-4), color="#94a3b8", ls="--", lw=1.0, label="Gaussian N(0,1) ref")
    axes[0].set_xlim(-4.5, 4.5)
    axes[0].set_ylim(4e-4, 2.5)
    axes[0].set_title("A. Unit-RMS Amplitude Distribution (Log Scale)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Amplitude (unit-RMS normalized)")
    axes[0].set_ylabel("Probability Density")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=7.6, loc="upper right")

    # Panel B: Non-zero sample fraction vs threshold (|x|/RMS > tau)
    taus = np.linspace(0.0, 2.0, 81)
    for lbl, arr, col, ls, lw in [
        ("Original S_obs", S_obs[m_int], "#475569", "-", 1.7),
        ("Enhanced S_enh", S_enh_hq[m_int], "#dc2626", "--", 1.5),
        ("Estimated R_est (S1_HQ)", R_hq[m_int], "#1d4ed8", "-", 1.9),
        ("Masked R_est (R_mask)", np.where(R_mask_hq[m_int], R_hq[m_int], 0.0), "#0ea5e9", "-", 1.6),
        ("F02-1 Well R (raw 4 ms)", r_well_raw[w_tie], "#059669", "-.", 1.7),
        ("F02-1 Well R (12-78 Hz BL)", r_well_bl[w_tie], "#d97706", ":", 1.7),
    ]:
        u = np.abs(arr.ravel()) / (np.sqrt(np.mean(arr**2)) + 1e-12)
        frac = [100.0 * float(np.mean(u > t)) for t in taus]
        axes[1].plot(taus, frac, color=col, ls=ls, lw=lw, label=lbl)
    axes[1].set_title("B. Survival Curve: % Samples Above |x|/RMS Threshold", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Threshold tau (|x| / RMS)")
    axes[1].set_ylabel("% of Samples > tau")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=7.5, loc="upper right")

    # Panel C: Sparsity summary bar chart (Hoyer, Gini, Excess Kurtosis/10)
    bar_items = [
        ("S_obs", S_obs[m_int]),
        ("S_enh", S_enh_hq[m_int]),
        ("R_prior", R_prior[m_int]),
        ("R_est\n(S1_HQ)", R_hq[m_int]),
        ("R_mask", np.where(R_mask_hq[m_int], R_hq[m_int], 0.0)),
        ("F02-1\nBL Well", r_well_bl[w_tie]),
        ("F02-1\nRaw Well", r_well_raw[w_tie]),
    ]
    x_pos = np.arange(len(bar_items))
    w_b = 0.27
    h_vals = [hoyer_sparsity(a) for _, a in bar_items]
    g_vals = [gini_index(a) for _, a in bar_items]
    l_vals = [1.0 - l1_l2_normalized(a) for _, a in bar_items]
    axes[2].bar(x_pos - w_b, h_vals, width=w_b, color="#1d4ed8", label="Hoyer Sparsity")
    axes[2].bar(x_pos, g_vals, width=w_b, color="#059669", label="Gini Index")
    axes[2].bar(x_pos + w_b, l_vals, width=w_b, color="#d97706", label="1 - L1/(sqrt(N)*L2)")
    axes[2].axhline(0.202, color="#1d4ed8", ls=":", lw=0.9, alpha=0.6)
    axes[2].axhline(0.414, color="#059669", ls=":", lw=0.9, alpha=0.6)
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels([k for k, _ in bar_items], fontsize=8.0)
    axes[2].set_ylim(0, 1.0)
    axes[2].set_title("C. Quantitative Sparsity Metrics vs Real F02-1 Well", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("Sparsity Score (0=uniform, 1=spike)")
    axes[2].grid(True, axis="y", alpha=0.25)
    axes[2].legend(fontsize=7.6, loc="upper left")

    fig.suptitle(
        "Figure 2: Amplitude Distributions & Sparsity — F3 Seismic, Enhanced Seismic, R_est, and Real F02-1 Well Reflectivity",
        fontsize=12.0, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_amplitude_histograms_and_sparsity.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- FIGURE 3: Frequency Spectra & Deconvolution Transfer Ratio Proof ---
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.9), dpi=200)
    fig.patch.set_facecolor("white")

    f_all, a_obs, p_obs = mean_spectrum(S_obs[m_int], 2.0, 1024)
    _, a_enh, p_enh = mean_spectrum(S_enh_hq[m_int], 2.0, 1024)
    _, a_pri, p_pri = mean_spectrum(R_prior[m_int], 2.0, 1024)
    _, a_ref, p_ref = mean_spectrum(R_hq[m_int], 2.0, 1024)
    _, a_ws1, _ = mean_spectrum(w_s1_op, 2.0, 1024)
    _, a_wtg, _ = mean_spectrum(w_target_pos, 2.0, 1024)
    # Exact unwindowed FFT magnitude for wavelets (61 samples -> zero-padded to 1024)
    Wf_s1 = np.abs(np.fft.rfft(w_s1_op, n=1024))
    Wf_tg = np.abs(np.fft.rfft(w_target_pos, n=1024))

    # Panel A: Normalized Amplitude Spectra (0-160 Hz)
    axes[0].plot(f_all, a_obs / a_obs.max(), color="#475569", lw=1.7, label="Original S_obs")
    axes[0].plot(f_all, a_enh / a_enh.max(), color="#dc2626", lw=1.7, ls="--", label="Enhanced S_enh (S1_HQ)")
    axes[0].plot(f_all, a_pri / a_pri.max(), color="#7c3aed", lw=1.4, ls=":", label="Frozen 4C Prior R_prior")
    axes[0].plot(f_all, a_ref / a_ref.max(), color="#1d4ed8", lw=1.9, label="Estimated R_est (S1_HQ)")
    axes[0].plot(f_all, Wf_tg / Wf_tg.max(), color="#0f766e", lw=1.2, ls="-.", alpha=0.8, label="Target Ormsby W_target (12-78 Hz)")
    axes[0].axvline(125.0, color="#111111", ls="--", lw=1.0, label="4 ms Nyquist (125 Hz)")
    axes[0].axvspan(12.0, 78.0, color="#dbeafe", alpha=0.35)
    axes[0].set_xlim(0, 160)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("A. Normalized Amplitude Spectra (IL 362 Interior)", fontsize=10.3, fontweight="bold")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Normalized Amplitude")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=7.3, loc="upper right")

    # Panel B: Empirical Deconvolution Transfer Ratio |R_est(f)| / |S_obs(f)| vs Theoretical Wiener-MAP
    m_tr = (f_all >= 6.0) & (f_all <= 105.0)
    emp_ratio = a_ref / (a_obs + 1e-12)
    pri_ratio = a_pri / (a_obs + 1e-12)
    # Theoretical quadratic Wiener-MAP data-term gain: |W| / (|W|^2 + lam_prior)
    wiener_gain = Wf_s1 / (Wf_s1**2 + float(scfg["lam_prior"]))
    ideal_inv = np.clip(1.0 / (Wf_s1 + 1e-4), 0, 6.0)

    axes[1].plot(f_all[m_tr], emp_ratio[m_tr], color="#1d4ed8", lw=2.0, label="Empirical |R_est(f)| / |S_obs(f)|")
    axes[1].plot(f_all[m_tr], pri_ratio[m_tr], color="#7c3aed", lw=1.4, ls=":", label="4C Prior |R_prior(f)| / |S_obs(f)|")
    axes[1].plot(f_all[m_tr], wiener_gain[m_tr], color="#dc2626", lw=1.6, ls="--", label="Wiener-MAP |W|/(|W|^2 + 0.35)")
    axes[1].plot(f_all[m_tr], ideal_inv[m_tr], color="#059669", lw=1.2, ls="-.", alpha=0.75, label="Unregularized 1/|W_S1(f)| (clipped)")
    axes[1].axhline(1.0, color="#94a3b8", lw=0.8)
    axes[1].set_xlim(6, 105)
    axes[1].set_ylim(0, 4.2)
    axes[1].set_title("B. Deconvolution Gain |R(f)|/|S_obs(f)| vs Wavelet Inverse", fontsize=10.3, fontweight="bold")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Spectral Gain Ratio")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=7.3, loc="upper left")

    # Panel C: MAP Loss & Gradient Share Breakdown (Why R_est Stays Band-Limited!)
    sub_g = df_grad[df_grad["stage"] == "Iter 110 (Converged R_est)"]
    short_terms = ["Data\n(1.0)", "4C Prior\n(0.35)", "Cauchy\n(0.15*0.35^2)", "TV_x\n(0.08)", "TV_t edge\n(0.25)"]
    xp = np.arange(len(short_terms))
    axes[2].bar(xp - 0.18, sub_g["loss_share_pct"].values, width=0.36, color="#1d4ed8", label="% of Total Loss")
    axes[2].bar(xp + 0.18, sub_g["grad_share_pct"].values, width=0.36, color="#dc2626", label="% of Gradient Norm ||grad||_2")
    for idx_b, (ls_v, gs_v) in enumerate(zip(sub_g["loss_share_pct"].values, sub_g["grad_share_pct"].values)):
        axes[2].text(idx_b - 0.18, ls_v + 1.2, f"{ls_v:.1f}%", ha="center", fontsize=7.2, color="#1e3a8a")
        axes[2].text(idx_b + 0.18, gs_v + 1.2, f"{gs_v:.1f}%", ha="center", fontsize=7.2, color="#991b1b")
    axes[2].set_xticks(xp)
    axes[2].set_xticklabels(short_terms, fontsize=8.0)
    axes[2].set_ylim(0, 72)
    axes[2].set_title("C. Converged MAP Budget (Why Cauchy Cannot Sparsify)", fontsize=10.3, fontweight="bold")
    axes[2].set_ylabel("Share (%)")
    axes[2].grid(True, axis="y", alpha=0.25)
    axes[2].legend(fontsize=7.8, loc="upper right")

    fig.suptitle(
        "Figure 3: Spectral Evidence of True Passband Deconvolution vs. Band-Limit & Prior Dominance",
        fontsize=12.0, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_frequency_spectra_and_deconv_ratio.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- FIGURE 4: Individual Trace Comparisons (Raw & Normalized + F02-1 Real Well Tie) ---
    fig, axes = plt.subplots(3, 2, figsize=(16.5, 10.5), dpi=200)
    fig.patch.set_facecolor("white")

    # Row 0: User Zoom Center Trace XL 582 (204-498 ms) — Raw vs Unit-RMS Polarity-Aligned
    t_uz = t2[m_uz_t]
    o_582 = S_obs[m_uz_t, j_mid_uz]
    e_582 = S_enh_hq[m_uz_t, j_mid_uz]
    r_582 = R_hq[m_uz_t, j_mid_uz]
    axes[0, 0].plot(t_uz, o_582, color="#475569", lw=1.2, label="Original S_obs")
    axes[0, 0].plot(t_uz, e_582, color="#dc2626", lw=1.35, label="Enhanced S_enh (S1_HQ)")
    axes[0, 0].plot(t_uz, r_582, color="#1d4ed8", lw=1.2, alpha=0.85, label="Raw R_est (opposite sign = F3 rev. pol.)")
    axes[0, 0].axhline(0, color="#94a3b8", lw=0.6)
    axes[0, 0].set_title("A. XL 582 (User Zoom Center, Raw Amplitude)", fontsize=10.0, fontweight="bold")
    axes[0, 0].set_ylabel("Amplitude (RMS units)")
    axes[0, 0].grid(True, alpha=0.25)
    axes[0, 0].legend(fontsize=7.5, loc="upper right")

    # Normalized polarity-aligned (-R_est vs S_enh vs S_obs)
    _norm = lambda v: v / (np.sqrt(np.mean(v**2)) + 1e-12)
    axes[0, 1].plot(t_uz, _norm(o_582), color="#475569", lw=1.1, label="Norm S_obs")
    axes[0, 1].plot(t_uz, _norm(e_582), color="#dc2626", lw=1.4, label=f"Norm S_enh (r vs -R_est = {corr_1d(e_582, -r_582):.3f})")
    axes[0, 1].plot(t_uz, _norm(-r_582), color="#1d4ed8", lw=1.2, ls="--", label="Norm -R_est (polarity-aligned)")
    axes[0, 1].axhline(0, color="#94a3b8", lw=0.6)
    axes[0, 1].set_title("B. XL 582 Polarity-Aligned Overlay: Why S_enh & -R_est Nearly Overlap", fontsize=10.0, fontweight="bold")
    axes[0, 1].set_ylabel("Unit-RMS Amplitude")
    axes[0, 1].grid(True, alpha=0.25)
    axes[0, 1].legend(fontsize=7.5, loc="upper right")

    # Row 1: Well F02-1 Trace XL 336 (600-1250 ms) vs Actual F02-1 Well-Log Reflectivity!
    m_w_plot = (tw4 >= 650.0) & (tw4 <= 1220.0)
    t_wp = tw4[m_w_plot]
    axes[1, 0].plot(t_wp, _norm(-s_obs_4ms_f021[m_w_plot]), color="#475569", lw=1.0, alpha=0.7, label="Norm -S_obs (polarity-aligned)")
    axes[1, 0].plot(t_wp, _norm(r_hq_4ms_f021[m_w_plot]), color="#1d4ed8", lw=1.4, label=f"Norm R_est (r vs BL well = {well_corr_summary['corr(R_est, Well_R_bandlimited_12_78Hz)']:.3f})")
    axes[1, 0].plot(t_wp, _norm(r_well_bl[m_w_plot]), color="#059669", lw=1.4, ls="--", label="Norm F02-1 Well R (12-78 Hz band-limited)")
    axes[1, 0].axhline(0, color="#94a3b8", lw=0.6)
    axes[1, 0].set_title("C. Well F02-1 (XL 336): R_est vs Band-Limited Real Well Reflectivity", fontsize=10.0, fontweight="bold")
    axes[1, 0].set_ylabel("Unit-RMS Amplitude")
    axes[1, 0].grid(True, alpha=0.25)
    axes[1, 0].legend(fontsize=7.5, loc="upper right")

    # Raw 4 ms F02-1 well reflectivity stems vs R_est
    rw_n = _norm(r_well_raw[m_w_plot])
    axes[1, 1].vlines(t_wp, 0, rw_n, color="#059669", lw=1.0, alpha=0.75, label=f"F02-1 Raw 4 ms Well R (r vs R_est = {well_corr_summary['corr(R_est, Well_R_raw)']:.3f})")
    axes[1, 1].plot(t_wp, _norm(r_hq_4ms_f021[m_w_plot]), color="#1d4ed8", lw=1.35, label="Estimated R_est (band-limited)")
    axes[1, 1].axhline(0, color="#94a3b8", lw=0.6)
    axes[1, 1].set_title("D. Well F02-1 (XL 336): Raw 4 ms Well Reflectivity vs Band-Limited R_est", fontsize=10.0, fontweight="bold")
    axes[1, 1].set_ylabel("Unit-RMS Amplitude")
    axes[1, 1].grid(True, alpha=0.25)
    axes[1, 1].legend(fontsize=7.5, loc="upper right")

    # Row 2: Deep Trace XL 850 (1150-1600 ms) — Stationary vs Hybrid-Q R_est + Lag Cross-Correlation
    m_dp_tr = (t2 >= 1150.0) & (t2 <= 1600.0)
    t_dp = t2[m_dp_tr]
    axes[2, 0].plot(t_dp, S_obs[m_dp_tr, j_salt], color="#475569", lw=1.1, label="Original S_obs (deep)")
    axes[2, 0].plot(t_dp, -R_stat[m_dp_tr, j_salt], color="#d97706", lw=1.2, ls="--", label="Stationary -R_est (S1)")
    axes[2, 0].plot(t_dp, -R_hq[m_dp_tr, j_salt], color="#1d4ed8", lw=1.35, label="Hybrid-Q -R_est (S1_HQ, Q_eff=85.2)")
    axes[2, 0].axhline(0, color="#94a3b8", lw=0.6)
    axes[2, 0].set_title("E. Deep Trace XL 850 (1150-1600 ms): Stationary vs Hybrid-Q Reflectivity", fontsize=10.0, fontweight="bold")
    axes[2, 0].set_xlabel("Two-Way Time (ms)")
    axes[2, 0].set_ylabel("Amplitude (RMS units)")
    axes[2, 0].grid(True, alpha=0.25)
    axes[2, 0].legend(fontsize=7.5, loc="upper right")

    # Normalized lag cross-correlation (Full IL 362 interior)
    lags = np.arange(-25, 26)
    lags_ms = lags * 2.0

    def _lag_corr(a2d, b2d):
        out_c = []
        for lg in lags:
            if lg == 0:
                out_c.append(corr_1d(a2d, b2d))
            elif lg > 0:
                out_c.append(corr_1d(a2d[lg:], b2d[:-lg]))
            else:
                out_c.append(corr_1d(a2d[:lg], b2d[-lg:]))
        return np.array(out_c)

    axes[2, 1].plot(lags_ms, _lag_corr(-R_hq[m_int], S_enh_hq[m_int]), color="#dc2626", lw=1.8, label="Corr(-R_est, S_enh) [peak at 0 ms]")
    axes[2, 1].plot(lags_ms, _lag_corr(-R_hq[m_int], S_obs[m_int]), color="#1d4ed8", lw=1.7, label="Corr(-R_est, S_obs)")
    axes[2, 1].plot(lags_ms, _lag_corr(S_rec_recomp_hq[m_int], S_obs[m_int]), color="#059669", lw=1.5, ls="--", label="Corr(S_rec, S_obs)")
    axes[2, 1].axvline(0.0, color="#111111", ls=":", lw=1.0)
    axes[2, 1].axhline(0.0, color="#94a3b8", lw=0.6)
    axes[2, 1].set_title("F. Lag Cross-Correlation (Zero Time-Shift & Alignment Check)", fontsize=10.0, fontweight="bold")
    axes[2, 1].set_xlabel("Lag (ms)")
    axes[2, 1].set_ylabel("Pearson Correlation")
    axes[2, 1].grid(True, alpha=0.25)
    axes[2, 1].legend(fontsize=7.5, loc="upper right")

    fig.suptitle(
        "Figure 4: Trace-Level Waveform, Polarity, F02-1 Well-Log & Lag-Alignment Diagnostics (F3 IL 362)",
        fontsize=12.0, fontweight="bold", y=0.995,
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_individual_trace_comparisons.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- FIGURE 5: Forward-Modelling Validation & Non-Uniqueness Proof ---
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.2), dpi=200)
    fig.patch.set_facecolor("white")
    ext_full = [xl[0], xl[-1], t2[m_int][-1], t2[m_int][0]]
    S_res_hq = S_obs - S_rec_recomp_hq

    im0 = axes[0, 0].imshow(S_obs[m_int], cmap="RdBu_r", vmin=-3.0, vmax=3.0, aspect="auto", extent=ext_full)
    axes[0, 0].set_title("A. Observed F3 Seismic S_obs (IL 362)", fontsize=10.2, fontweight="bold")
    axes[0, 0].set_xlabel("Crossline")
    axes[0, 0].set_ylabel("TWT (ms)")

    axes[0, 1].imshow(S_rec_recomp_hq[m_int], cmap="RdBu_r", vmin=-3.0, vmax=3.0, aspect="auto", extent=ext_full)
    axes[0, 1].set_title(
        f"B. Forward Reconstruction S_rec = W_t * R_est\nr={corr_1d(S_rec_recomp_hq[m_int], S_obs[m_int]):.4f}, NRMSE={nrmse_1d(S_rec_recomp_hq[m_int], S_obs[m_int]):.4f}",
        fontsize=10.0, fontweight="bold",
    )
    axes[0, 1].set_xlabel("Crossline")
    axes[0, 1].set_ylabel("TWT (ms)")

    axes[0, 2].imshow(S_res_hq[m_int], cmap="RdBu_r", vmin=-2.0, vmax=2.0, aspect="auto", extent=ext_full)
    axes[0, 2].set_title(
        f"C. Forward Residual (S_obs - S_rec, clip +/-2)\nRMS={np.sqrt(np.mean(S_res_hq[m_int]**2)):.3f}, LatCorr={corr_1d(S_res_hq[m_int][:, :-1], S_res_hq[m_int][:, 1:]):.3f}",
        fontsize=10.0, fontweight="bold",
    )
    axes[0, 2].set_xlabel("Crossline")
    axes[0, 2].set_ylabel("TWT (ms)")

    # Bottom row: (D) Frequency-dependent reconstruction NRMSE, (E) Spectral coherence, (F) Null-space proof
    sub_fb_full = df_fband[df_fband["zone"] == "Full Interior (200-1640 ms)"]
    sub_fb_deep = df_fband[df_fband["zone"] == "Deep (1300-1640 ms)"]
    xb = np.arange(len(freq_bands))
    blbls = [f"{int(a)}-{int(b)}\nHz" for a, b in freq_bands]

    axes[1, 0].bar(xb - 0.18, sub_fb_full["hq_band_nrmse"].values, width=0.35, color="#1d4ed8", label="Full Interior (S1_HQ)")
    axes[1, 0].bar(xb + 0.18, sub_fb_deep["hq_band_nrmse"].values, width=0.35, color="#dc2626", label="Deep 1300-1640 ms (S1_HQ)")
    axes[1, 0].set_xticks(xb)
    axes[1, 0].set_xticklabels(blbls, fontsize=8.5)
    axes[1, 0].set_title("D. Frequency-Dependent Reconstruction NRMSE", fontsize=10.0, fontweight="bold")
    axes[1, 0].set_ylabel("Band NRMSE ||F(S_obs)-F(S_rec)|| / ||F(S_obs)||")
    axes[1, 0].grid(True, axis="y", alpha=0.25)
    axes[1, 0].legend(fontsize=8.0)

    axes[1, 1].bar(xb - 0.18, sub_fb_full["hq_spectral_coh"].values, width=0.35, color="#059669", label="Full Interior Coherence")
    axes[1, 1].bar(xb + 0.18, sub_fb_deep["hq_spectral_coh"].values, width=0.35, color="#d97706", label="Deep 1300-1640 ms Coherence")
    axes[1, 1].set_xticks(xb)
    axes[1, 1].set_xticklabels(blbls, fontsize=8.5)
    axes[1, 1].set_ylim(0, 1.22)
    axes[1, 1].set_title("E. Frequency-Band Complex Coherence (S_obs vs S_rec)", fontsize=10.0, fontweight="bold")
    axes[1, 1].set_ylabel("Spectral Coherence")
    axes[1, 1].grid(True, axis="y", alpha=0.25)
    axes[1, 1].legend(fontsize=8.0, loc="upper right")

    # Panel F: Null-space non-uniqueness trace overlay (XL 582, 300-450 ms)
    m_ns_tr = (t2 >= 300.0) & (t2 <= 450.0)
    t_ns = t2[m_ns_tr]
    axes[1, 2].plot(t_ns, R_hq[m_ns_tr, j_mid_uz], color="#1d4ed8", lw=1.4, label="R_est")
    axes[1, 2].plot(t_ns, R_oob[m_ns_tr, j_mid_uz], color="#7c3aed", lw=1.0, alpha=0.75, label=f"R_est + 50% >95 Hz (r_R={nullspace_summary['corr(R_perturbed, R_est)']:.3f})")
    axes[1, 2].plot(t_ns, S_rec_recomp_hq[m_ns_tr, j_mid_uz] - 3.5, color="#059669", lw=1.5, label="W_t * R_est (shifted -3.5)")
    axes[1, 2].plot(t_ns, S_rec_oob[m_ns_tr, j_mid_uz] - 3.5, color="#dc2626", lw=1.2, ls="--", label=f"W_t * R_pert (r_S={nullspace_summary['corr(S_rec_perturbed, S_rec_orig)']:.5f}!)")
    axes[1, 2].set_title("F. Null-Space Proof: 50% Out-of-Band R Change = Identical S_rec", fontsize=9.8, fontweight="bold")
    axes[1, 2].set_xlabel("Two-Way Time (ms)")
    axes[1, 2].set_ylabel("Amplitude (shifted for clarity)")
    axes[1, 2].grid(True, alpha=0.25)
    axes[1, 2].legend(fontsize=7.2, loc="upper right")

    fig.suptitle(
        "Figure 5: Forward-Modelling Validation (S_rec = W_t * R_est), Residual Structure & Band-Limit Null Space",
        fontsize=12.2, fontweight="bold", y=0.99,
    )
    fig.subplots_adjust(left=0.05, right=0.92, top=0.91, bottom=0.07, wspace=0.22, hspace=0.33)
    cax5 = fig.add_axes([0.935, 0.54, 0.013, 0.36])
    fig.colorbar(im0, cax=cax5, label="Amplitude (RMS)")
    fig.savefig(FIG_DIR / "fig5_forward_model_reconstruction.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- FIGURE 6: Local Depth-Dependent Spectra & Non-Stationarity Audit ---
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0), dpi=200)
    fig.patch.set_facecolor("white")

    depth_wins = [
        ("200-600 ms (Shallow)", (t2 >= 200.0) & (t2 <= 600.0), "#1d4ed8"),
        ("600-1000 ms (Upper-Mid)", (t2 >= 600.0) & (t2 <= 1000.0), "#059669"),
        ("1000-1300 ms (Lower-Mid)", (t2 >= 1000.0) & (t2 <= 1300.0), "#d97706"),
        ("1300-1640 ms (Deep)", (t2 >= 1300.0) & (t2 <= 1640.0), "#dc2626"),
    ]
    for lbl, mz, col in depth_wins:
        fz, ao_z, _ = mean_spectrum(S_obs[mz], 2.0, 512)
        _, ar_z, _ = mean_spectrum(R_hq[mz], 2.0, 512)
        axes[0].plot(fz, ao_z / ao_z.max(), color=col, lw=1.7, label=lbl)
        axes[1].plot(fz, ar_z / ar_z.max(), color=col, lw=1.7, label=lbl)
    axes[0].set_xlim(0, 125)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("A. Observed S_obs Spectra by Depth Zone", fontsize=10.3, fontweight="bold")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Normalized Amplitude")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=7.8)

    axes[1].set_xlim(0, 125)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_title("B. Estimated R_est (S1_HQ) Spectra by Depth Zone", fontsize=10.3, fontweight="bold")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Normalized Amplitude")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=7.8)

    # Panel C: Depth profile of |R_HQ - R_Stat| RMS & E4-OneSided wavelet centroid
    r_diff_depth = np.sqrt(np.mean((R_hq - R_stat) ** 2, axis=1))
    w_cents = np.zeros(len(t2))
    fw_t = np.fft.rfftfreq(512, d=0.002)
    m_wc = (fw_t >= 5.0) & (fw_t <= 115.0)
    for i in range(len(t2)):
        aw_i = np.abs(np.fft.rfft(W_t_s1[i], n=512))
        w_cents[i] = float(np.sum(fw_t[m_wc] * aw_i[m_wc]) / (np.sum(aw_i[m_wc]) + 1e-30))

    ax_c = axes[2]
    ax_c.plot(r_diff_depth[m_int], t2[m_int], color="#1d4ed8", lw=1.8, label="RMS(R_HQ - R_Stat)")
    ax_c.axhspan(204, 498, color="#fef3c7", alpha=0.55, label="User zoom (204-498 ms: diff = 0!)")
    ax_c.axhline(900, color="#64748b", ls="--", lw=1.0, label="E4 onset ramp (900-1100 ms)")
    ax_c.axhline(1100, color="#64748b", ls="--", lw=1.0)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("RMS(R_HQ - R_Stat) (blue)", color="#1d4ed8")
    ax_c.set_ylabel("Two-Way Time (ms)")
    ax_c.set_title("C. E4-OneSided Onset vs Depth (Stationary <=900 ms)", fontsize=10.0, fontweight="bold")
    ax_c.grid(True, alpha=0.25)

    ax_c2 = ax_c.twiny()
    ax_c2.plot(w_cents[m_int], t2[m_int], color="#dc2626", lw=1.5, ls="-.", label="W_t Centroid (Hz)")
    ax_c2.set_xlabel("Local Wavelet Centroid (Hz, red)", color="#dc2626")
    ax_c.legend(fontsize=7.3, loc="center right", bbox_to_anchor=(0.98, 0.52), framealpha=0.92)

    fig.suptitle(
        "Figure 6: Depth-Dependent Non-Stationarity Audit — Local Spectra & E4-OneSided Activation Profile (IL 362)",
        fontsize=12.0, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig6_depth_local_spectra_and_nonstationarity.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # =========================================================================
    # Save Reproducibility Manifest & Post-Run SHA-256 Verification
    # =========================================================================
    ok_post, _ = verify_protected_files_sha256(manifest_path, ROOT)
    assert ok_post == n_prot, f"Post-run SHA-256 check failed: {ok_post}/{n_prot}"

    manifest_out = {
        "investigation": "F3_IL362_Reflectivity_Estimation_Technical_Audit",
        "elapsed_s": round(time.time() - t0, 2),
        "protected_files_sha256_pre": f"{ok_pre}/{n_prot}",
        "protected_files_sha256_post": f"{ok_post}/{n_prot}",
        "il362_rms_scale_stage5": rms_scale_il362,
        "viewer_global_survey_rms": GLOBAL_SURVEY_RMS,
        "viewer_il362_scale_ratio": round(viewer_scale_ratio, 5),
        "alpha_4c_il362": alpha_4c,
        "alpha_4c_viewer_global": ALPHA_4C_GLOBAL,
        "forward_parity": {
            "max_abs_S_rec_HQ_vs_saved": parity_srec_hq,
            "max_abs_S_enh_HQ_vs_saved": parity_senh_hq,
            "max_abs_S_rec_Stat_vs_saved": parity_srec_stat,
        },
        "wavelet_e4_metadata": W_t_meta,
        "well_f021_direct_comparison": well_corr_summary,
        "nullspace_nonuniqueness_test": nullspace_summary,
        "survey_inline_q_estimates": q_by_inline,
        "solver_invariants": scfg,
    }
    (OUT_DIR / "config_manifest.json").write_text(json.dumps(manifest_out, indent=2))

    # Print key executive numbers to stdout for immediate verification
    print("\n=== KEY QUANTITATIVE SUMMARY ===")
    print("Table 1 (Amplitude & Sparsity — key columns):")
    print(df_amp[["signal", "rms", "excess_kurtosis", "hoyer_sparsity", "gini_index", "pct_near_zero_lt_0p10rms", "acf_fwhm_ms"]].to_string(index=False))
    print("\nTable 2 (Spectral — key columns):")
    print(df_spec[["signal", "f_dom_hz", "f_centroid_amp_hz", "bw_6db_hz", "flatness_12_78hz", "pct_pwr_in_12_78hz", "pct_pwr_gt_125hz"]].to_string(index=False))
    print("\nTable 3 (Cross-Correlations):")
    print(df_pairs[["region", "corr(R_est, -S_obs)", "corr(R_est, -S_enh)", "corr(R_est, R_prior_4C)", "nrmse(R_est, -S_enh)", "corr(R_est_HQ, R_est_Stat)"]].to_string(index=False))
    print("\nWell F02-1 Direct Check:", json.dumps(well_corr_summary, indent=2))
    print("\nTable 4 (Forward Modelling — Full & User Zoom & Deep):")
    print(df_fwd[df_fwd["zone"].isin(["Full Interior (200-1640 ms)", "User Zoom (204-498 ms, XL 373-791)", "Deep (1300-1640 ms)"])].to_string(index=False))
    print("\nTable 6 (Converged MAP Gradient Budget):")
    print(df_grad[df_grad["stage"] == "Iter 110 (Converged R_est)"].to_string(index=False))
    print("\nNull-Space Proof:", json.dumps(nullspace_summary, indent=2))
    print("\nTable 7 (Non-Stationarity by Depth):")
    print(df_ns.to_string(index=False))
    print(f"\n[DONE] Protected SHA-256 post-check: {ok_post}/{n_prot} intact | Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
