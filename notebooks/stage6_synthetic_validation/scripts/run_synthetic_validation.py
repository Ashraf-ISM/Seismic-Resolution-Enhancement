"""Comprehensive Synthetic Ground-Truth Validation for Frozen Stage 4C vs Stage 5 v2.

Validates across four strictly isolated, non-overlapping tracks:
  - Track A (Primary In-Domain, N=50 independent RGT+Q geological models, seeds 700,000-700,049):
      Exact held-out Stage 4C test distribution (zero overlap with train 2,000,000+ or val 500,000+).
      Evaluates Frozen 4C, Stage 5 v2 KnownW (oracle/upper-bound), Stage 5 v2 BlindStat (blind
      autocorrelation wavelet from S_noisy alone), and full 6-member blind uncertainty ensemble
      (separating sigma_phase, sigma_spectrum, sigma_residual vs ACTUAL ground-truth error!).
  - Track B (Cross-Domain Generalization & Thin-Bed, N=30 independent sections from
      data/synthetic/corrected_dataset/: 6 ordinary_test + 24 thin_bed_test at 4,8,12,16,24,32 ms):
      100% unseen by Stage 4C; evaluates both reflectivity-domain and band-limited seismic thin-bed
      resolution using exact stored thin_bed_top_samples / thin_bed_bottom_samples.
  - Track C (Reused Controlled 4-32 ms Thin-Bed Benchmark):
      Directly reuses notebooks/stage5/corrected_validation/tables/task4_thinbed_v2_detailed.csv
      (1,120 rows covering 4, 8, 12, 16, 20, 24, 32 ms; NOT rerun).
  - Track D (Out-of-Distribution Stress Test, N=10 existing sections in
      notebooks/stage-1-synthetic-data/data/test_ood_sections.npz, seeds 900,000-900,009):
      Extreme low-frequency (14-20 Hz), strong Q (20-50), low SNR (0.3-6.3 dB), large phase (+/-45 deg).

Strict scientific safeguards:
  - Never modifies Stage 4C checkpoint, Stage 5 v2 code, existing datasets, or F3 results.
  - Explicitly separates Reflectivity Domain (vs R_true) from Band-Limited Seismic Domain
    (vs clean input-band S_clean and clean broadband target S_target_true = W_target * R_true_op).
  - Paired bootstrap (10,000 resamples) strictly at the independent geological-model level.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.stats import spearmanr

ROOT_CAND = Path(__file__).resolve().parents[3]
for p in (
    ROOT_CAND / "notebooks/stage-1-synthetic-data",
    ROOT_CAND / "notebooks/stage5/corrected_validation/scripts",
    ROOT_CAND / "notebooks/stage5/scripts",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import seismic_synth as ss
from seisres.welltie import pipeline
from seisres.welltie import wavelet as wt_wav
from physics_guided_model import forward_convolve_np, load_4c_checkpoint, tiled_inference_4c
from physics_guided_model_v2 import (
    compute_reflectivity_uncertainty_and_mask,
    run_physics_guided_scenario_v2,
)
from validation import compute_section_metrics
from wavelet_scenarios import build_target_broadband_wavelet, scale_passband_unity


# =============================================================================
# Physical Wavelet Normalization & Blind Statistical Wavelet Extraction
# =============================================================================
def scale_wavelet_consistent_passband(w_peak: np.ndarray, dt_ms: float = 2.0) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Scale peak-normalized wavelet ``w_peak`` (max|w|=1) to unit passband amplitude so that
    |W_op(f)| = 1 across its active overlap with W_target's flat passband [12, 78] Hz.

    For broadband F3-like wavelets (Track A), the active band is [15, 55] Hz (identical to F3
    Stage 5 v2). For narrower low-frequency wavelets (Track B 15-40 Hz or Track D OOD 14-20 Hz),
    caps the upper normalization edge at the wavelet's -6 dB roll-off so gain does not blow up.
    Returns ``(w_op, c_w, band_used)`` where ``w_op = c_w * w_peak`` exactly.
    """
    w = np.asarray(w_peak, dtype=np.float64)
    w = w / (np.max(np.abs(w)) + 1e-30)
    fw, Wf = wt_wav.spectrum(w, dt_ms, nfft=2048)
    bm = wt_wav.band_metrics(fw, np.abs(Wf), drop_db=6.0, fmin=4.0)
    f_lo = max(12.0, min(15.0, bm["f_lo_hz"]))
    f_hi = min(55.0, max(f_lo + 6.0, bm["f_hi_hz"]))
    # If wavelet covers the full standard Stage 5 v2 [15, 55] Hz band, use exact (15.0, 55.0)
    if bm["f_lo_hz"] <= 18.0 and bm["f_hi_hz"] >= 50.0:
        band = (15.0, 55.0)
    else:
        band = (round(f_lo, 2), round(f_hi, 2))
    w_op = scale_passband_unity(w, dt_ms=dt_ms, band_hz=band)
    c_w = float(np.linalg.norm(w_op) / (np.linalg.norm(w) + 1e-30))
    return w_op, c_w, band


def extract_blind_stat_wavelet(S_noisy: np.ndarray, dt_ms: float = 2.0, length: int = 81, nperseg: int = 128) -> np.ndarray:
    """Zero-phase statistical wavelet extracted strictly from S_noisy alone (zero oracle info)."""
    # Subsample up to 64 evenly spaced traces for fast, representative Welch PSD estimation
    nx = S_noisy.shape[1]
    step = max(1, nx // 64)
    traces = [S_noisy[:, j] for j in range(0, nx, step)]
    w = wt_wav.stat_wavelet(traces, dt_ms=dt_ms, length=length, nfft=512, nperseg=nperseg)
    # Enforce positive central peak (normal polarity convention)
    c = length // 2
    if w[c] < 0:
        w = -w
    return (w / (np.max(np.abs(w)) + 1e-30)).astype(np.float64)


# =============================================================================
# Quantitative Metric Suites (Reflectivity Domain vs Band-Limited Seismic Domain)
# =============================================================================
def _corr(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def _band_coherence(a: np.ndarray, b: np.ndarray, fs: float = 500.0) -> dict[str, float]:
    """Frequency-band-specific correlation across exact F3 bands (10-35, 35-60, 60-95, 95-120 Hz)."""
    out = {}
    for lbl, flo, fhi in [("10_35Hz", 10.0, 35.0), ("35_60Hz", 35.0, 60.0), ("60_95Hz", 60.0, 95.0), ("95_120Hz", 95.0, 120.0)]:
        sos = butter(4, [flo, fhi], btype="bandpass", fs=fs, output="sos")
        fa = sosfiltfilt(sos, a.astype(np.float64), axis=0)
        fb = sosfiltfilt(sos, b.astype(np.float64), axis=0)
        out[f"coh_{lbl}"] = round(_corr(fa, fb), 4)
    return out


def compute_reflectivity_metrics(R_true: np.ndarray, R_pred: np.ndarray, sl: slice, sparse_mode: bool = False) -> dict:
    """Evaluate predicted reflectivity strictly against ground-truth R_true inside valid interior ``sl``."""
    yt = np.asarray(R_true[sl], dtype=np.float64)
    yp = np.asarray(R_pred[sl], dtype=np.float64)
    err = yp - yt
    rms_t = float(np.sqrt(np.mean(yt**2))) + 1e-12
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    nrmse = rmse / rms_t
    snr_db = float(10.0 * np.log10((np.sum(yt**2) + 1e-12) / (np.sum(err**2) + 1e-12)))
    r = _corr(yt, yp)
    amp_ratio = float(np.sum(yp * yt) / (np.sum(yt**2) + 1e-12))
    amp_ratio_err = abs(amp_ratio - 1.0)

    # Reflector detection metrics (trace-wise local extrema with +/- 1 sample = +/- 2 ms tolerance)
    thr_t = (0.20 * float(np.max(np.abs(yt)))) if sparse_mode else (1.0 * rms_t)
    thr_p = 0.5 * thr_t
    n_true_pk = 0
    n_pred_pk = 0
    n_tp_recall = 0
    n_tp_prec = 0
    loc_errs = []

    nt_s, nx_s = yt.shape
    step_x = max(1, nx_s // 64)  # 64 evenly spaced traces across section
    n_tr_eval = 0
    for j in range(0, nx_s, step_x):
        n_tr_eval += 1
        tr_t = yt[:, j]
        tr_p = yp[:, j]
        pk_t, _ = find_peaks(np.abs(tr_t), height=thr_t, distance=2)
        pk_p, _ = find_peaks(np.abs(tr_p), height=thr_p, distance=2)
        n_true_pk += len(pk_t)
        n_pred_pk += len(pk_p)

        for pt in pk_t:
            if len(pk_p) == 0:
                continue
            sgn_t = np.sign(tr_t[pt])
            same_sgn = pk_p[np.sign(tr_p[pk_p]) == sgn_t]
            if len(same_sgn) == 0:
                continue
            d_min = int(np.min(np.abs(same_sgn - pt)))
            if d_min <= 1:
                n_tp_recall += 1
                loc_errs.append(d_min * 2.0)

        for pp in pk_p:
            if len(pk_t) == 0:
                continue
            sgn_p = np.sign(tr_p[pp])
            same_sgn = pk_t[np.sign(tr_t[pk_t]) == sgn_p]
            if len(same_sgn) > 0 and int(np.min(np.abs(same_sgn - pp))) <= 1:
                n_tp_prec += 1

    rec = n_tp_recall / max(n_true_pk, 1)
    prec = n_tp_prec / max(n_pred_pk, 1)
    f1 = (2.0 * prec * rec) / (prec + rec + 1e-12)
    false_rate = 1.0 - prec
    missed_rate = 1.0 - rec
    false_per_tr = (n_pred_pk - n_tp_prec) / max(n_tr_eval, 1)

    sig = np.abs(yt) >= thr_t
    sign_agree = float(np.mean(np.sign(yp[sig]) == np.sign(yt[sig]))) if sig.any() else float("nan")

    # Amplitude-regime stratified MAE/amp-ratio (weak / moderate / strong true reflectors)
    reg_out = {}
    for rlbl, lo, hi in [("weak", 0.25 * rms_t, 0.75 * rms_t), ("mod", 0.75 * rms_t, 1.5 * rms_t), ("strong", 1.5 * rms_t, 1e9)]:
        m_r = (np.abs(yt) >= lo) & (np.abs(yt) < hi)
        if m_r.sum() >= 20:
            reg_out[f"amp_ratio_{rlbl}"] = round(float(np.sum(yp[m_r] * yt[m_r]) / (np.sum(yt[m_r] ** 2) + 1e-12)), 4)
            reg_out[f"mae_{rlbl}"] = round(float(np.mean(np.abs(err[m_r]))), 4)
        else:
            reg_out[f"amp_ratio_{rlbl}"] = np.nan
            reg_out[f"mae_{rlbl}"] = np.nan

    return {
        "refl_corr": round(r, 4),
        "refl_nrmse": round(nrmse, 4),
        "refl_mae": round(mae, 4),
        "refl_snr_db": round(snr_db, 2),
        "refl_amp_ratio": round(amp_ratio, 4),
        "refl_amp_ratio_err": round(amp_ratio_err, 4),
        "refl_det_recall": round(rec, 4),
        "refl_det_precision": round(prec, 4),
        "refl_det_f1": round(f1, 4),
        "refl_false_peak_rate": round(false_rate, 4),
        "refl_false_peaks_per_tr": round(false_per_tr, 2),
        "refl_missed_rate": round(missed_rate, 4),
        "refl_loc_err_ms": round(float(np.mean(loc_errs)), 3) if loc_errs else np.nan,
        "refl_sign_agree": round(sign_agree, 4),
        **reg_out,
    }


def compute_seismic_metrics(S_target: np.ndarray, S_pred: np.ndarray, sl: slice, prefix: str = "seis") -> dict:
    """Evaluate band-limited seismic strictly against clean target seismic inside valid interior ``sl``."""
    yt = np.asarray(S_target[sl], dtype=np.float64)
    yp = np.asarray(S_pred[sl], dtype=np.float64)
    err = yp - yt
    rms_t = float(np.sqrt(np.mean(yt**2))) + 1e-12
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    nrmse = rmse / rms_t
    snr_db = float(10.0 * np.log10((np.sum(yt**2) + 1e-12) / (np.sum(err**2) + 1e-12)))
    r = _corr(yt, yp)
    amp_ratio = float(np.sum(yp * yt) / (np.sum(yt**2) + 1e-12))
    rms_ratio = float(np.sqrt(np.mean(yp**2)) / rms_t)
    bands = _band_coherence(yt, yp, fs=500.0)
    out = {
        f"{prefix}_corr": round(r, 4),
        f"{prefix}_nrmse": round(nrmse, 4),
        f"{prefix}_mae": round(mae, 4),
        f"{prefix}_snr_db": round(snr_db, 2),
        f"{prefix}_amp_ratio": round(amp_ratio, 4),
        f"{prefix}_amp_ratio_err": round(abs(amp_ratio - 1.0), 4),
        f"{prefix}_rms_ratio": round(rms_ratio, 4),
    }
    for bk, bv in bands.items():
        out[f"{prefix}_{bk}"] = bv
    return out


def eval_trackB_thinbed_exact(
    arr: np.ndarray,
    R_true: np.ndarray,
    top_s: np.ndarray,
    bot_s: np.ndarray,
    is_reflectivity: bool,
) -> dict:
    """Measure thin-bed resolution directly at exact known (top_sample, bottom_sample) pairs
    across all 256 traces of a Track B blind thin-bed section.
    """
    nt, nx = arr.shape
    resolved = 0
    total = 0
    loc_errs = []
    for j in range(nx):
        t0, t1 = int(top_s[j]), int(bot_s[j])
        if t0 < 56 or t1 >= nt - 56 or t1 <= t0:
            continue
        r0, r1 = float(R_true[t0, j]), float(R_true[t1, j])
        if abs(r0) < 1e-6 or abs(r1) < 1e-6:
            continue
        total += 1
        tr = arr[:, j].astype(np.float64)
        sep = t1 - t0
        sgn0, sgn1 = np.sign(r0), np.sign(r1)
        # Search local extremum of matching sign within +/- max(1, sep//2) around t0 & t1
        rad = min(max(1, sep // 2), 3)
        w0 = tr[t0 - rad : t0 + rad + 1] * sgn0
        w1 = tr[t1 - rad : t1 + rad + 1] * sgn1
        p0 = (t0 - rad) + int(np.argmax(w0))
        p1 = (t1 - rad) + int(np.argmax(w1))
        a0, a1 = float(tr[p0] * sgn0), float(tr[p1] * sgn1)
        # Must exceed background floor and form two distinct events (p1 > p0)
        bg = float(np.std(tr[56 : nt - 56]))
        min_amp = (0.35 * bg) if is_reflectivity else (0.30 * bg)
        ok = (p1 > p0) and (a0 > min_amp) and (a1 > min_amp)
        if ok and sgn0 == sgn1:
            # Same-polarity Rayleigh criterion: distinct trough between p0 and p1 (< 0.85 of smaller peak)
            if p1 - p0 < 2:
                ok = False
            else:
                valley = float(np.min(tr[p0 : p1 + 1] * sgn0))
                ok = (valley / (min(a0, a1) + 1e-12)) < 0.85
        elif ok and sgn0 != sgn1:
            # Opposite polarity: sign must actually reverse between p0 and p1
            ok = (tr[p0] * tr[p1] < 0.0)
        if ok:
            resolved += 1
            loc_errs.append(0.5 * (abs(p0 - t0) + abs(p1 - t1)) * 2.0)
    return {
        "tb_resolved_frac": round(resolved / max(total, 1), 4),
        "tb_loc_err_ms": round(float(np.mean(loc_errs)), 3) if loc_errs else np.nan,
    }


def paired_bootstrap_ci(
    x_cand: np.ndarray,
    x_ref: np.ndarray,
    n_boot: int = 10000,
    seed: int = 202606,
) -> dict:
    """Paired bootstrap across independent geological models (NEVER pixels/traces)."""
    a = np.asarray(x_cand, dtype=np.float64)
    b = np.asarray(x_ref, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    n = len(a)
    d = a - b
    obs_mean = float(np.mean(d))
    obs_med = float(np.median(d))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(d[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided sign-bootstrap p-value approximation
    p_two = float(2.0 * min(np.mean(boot_means <= 0.0), np.mean(boot_means >= 0.0)))
    return {
        "n_models": int(n),
        "delta_mean": round(obs_mean, 4),
        "delta_median": round(obs_med, 4),
        "delta_sd": round(float(np.std(d, ddof=1)) if n > 1 else 0.0, 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "frac_models_improved": round(float(np.mean(d > 0.0)), 4),
        "p_boot_two_sided": round(min(1.0, p_two), 4),
    }


# =============================================================================
# Core Per-Section Runner (Shared Across Tracks A, B, and D)
# =============================================================================
def evaluate_section(
    S_obs: np.ndarray,
    S_clean: np.ndarray,
    R_true: np.ndarray,
    w_true: np.ndarray,
    model,
    w_tgt: np.ndarray,
    solver_cfg: dict,
    seed_id: int,
    sparse_mode: bool = False,
    run_uncertainty: bool = False,
    S_high_native: np.ndarray | None = None,
    tb_top: np.ndarray | None = None,
    tb_bot: np.ndarray | None = None,
    save_arrays: bool = False,
) -> dict:
    """Run Frozen 4C, Stage 5 v2 KnownW (oracle), and Stage 5 v2 BlindStat (blind) on one section.

    Consistent physical conventions (normal polarity +1):
      - R_true is in exact unit-peak wavelet units (S_clean = W_true * R_true).
      - R_4c_raw directly predicts R_true in unit-peak units (trained on S_noisy/scale -> R_true/scale).
      - Both KnownW (oracle wavelet w_op_known) and BlindStat (blind statistical wavelet w_op_stat)
        receive the EXACT SAME Stage 5 v2 blind prior R_prior = alpha_4c_blind * R_4c_raw so the
        only experimental difference between KnownW and BlindStat is the wavelet operator itself.
      - Analytical conversion to unit-peak reflectivity units: R_est_known_phys = R_est_known * c_known
        and R_est_blind_phys = R_est_blind * c_stat (zero fitted gain).
      - Clean broadband target seismic: S_target_true = W_target * (R_true / c_known), which has
        exact unity in-band amplitude relative to S_clean = W_op_known * (R_true / c_known).
    """
    nt, nx = S_obs.shape
    t2 = np.arange(nt, dtype=np.float64) * 2.0
    sl = slice(56, nt - 56)  # Strict unattenuated interior outside w_data collar (40 + 16 ramp)
    sl_collar = slice(0, 40)

    # 1. Wavelets (KnownW oracle vs BlindStat 100% blind)
    w_true_pk = w_true.astype(np.float64)
    w_true_pk = w_true_pk / (np.max(np.abs(w_true_pk)) + 1e-30)
    w_op_known, c_known, band_k = scale_wavelet_consistent_passband(w_true_pk, dt_ms=2.0)

    w_stat_128 = extract_blind_stat_wavelet(S_obs, dt_ms=2.0, length=len(w_true_pk), nperseg=128)
    w_op_stat, c_stat, band_s = scale_wavelet_consistent_passband(w_stat_128, dt_ms=2.0)

    # Exact broadband seismic target matched to W_target passband convention
    S_target_true = forward_convolve_np((R_true / c_known).astype(np.float32), w_tgt)

    # 2. Frozen Stage 4C (normal polarity +1; identical tiled inference as F3)
    R_4c_raw, _ = tiled_inference_4c(model, np.clip(S_obs, -5.0, 5.0), 128, 64, 0.05, 16)
    s4c_un = forward_convolve_np(R_4c_raw, w_tgt)
    alpha_4c_blind = float(np.sqrt(np.mean(S_obs[sl] ** 2)) / (np.sqrt(np.mean(s4c_un[sl] ** 2)) + 1e-12))
    S_4c_enh_blind = (s4c_un * alpha_4c_blind).astype(np.float32)
    S_4c_enh_oracle_scale = forward_convolve_np((R_4c_raw / c_known).astype(np.float32), w_tgt)
    S_4c_rec_known = forward_convolve_np((R_4c_raw * alpha_4c_blind).astype(np.float32), w_op_known)

    # 3. Stage 5 v2 — KnownW (Oracle/Upper-Bound; exact same alpha_4c_blind prior convention as BlindStat & F3!)
    res_known = run_physics_guided_scenario_v2(
        S_obs, R_4c_raw, alpha_4c_blind, w_op_known, +1, w_tgt, solver_cfg,
        boundary_mode="full_reg_tapered_edge_tvt", lam_tvt=0.25, seed=42,
    )
    R_known_phys = (res_known["R_est"] * c_known).astype(np.float32)

    # 4. Stage 5 v2 — BlindStat (100% Blind Field-Analog Experiment)
    res_blind = run_physics_guided_scenario_v2(
        S_obs, R_4c_raw, alpha_4c_blind, w_op_stat, +1, w_tgt, solver_cfg,
        boundary_mode="full_reg_tapered_edge_tvt", lam_tvt=0.25, seed=42,
    )
    R_blind_phys = (res_blind["R_est"] * c_stat).astype(np.float32)

    # 5. Evaluate Reflectivity Domain (strictly vs R_true) & Seismic Domain (strictly vs S_target_true & S_clean)
    method_rows = []
    # Noisy input baseline (seismic domain only — NEVER compared directly against R_true!)
    m_in_tgt = compute_seismic_metrics(S_target_true, S_obs, sl, prefix="bb")
    m_in_cln = compute_seismic_metrics(S_clean, S_obs, sl, prefix="rec")
    m_in_sec = compute_section_metrics("Noisy_Input", S_obs, S_obs, S_obs, None, t2, t2[sl.start], t2[sl.stop - 1])
    row_in = {
        "method": "Noisy_Input",
        "wavelet_mode": "none",
        **m_in_tgt,
        **m_in_cln,
        "f_centroid_hz": m_in_sec["f_centroid_hz"],
        "acf_fwhm_ms": m_in_sec["acf_fwhm_ms"],
        "super_nyq_gt125hz": m_in_sec["super_nyq_gt125hz"],
        "lateral_adj_corr": m_in_sec["lateral_adj_corr"],
    }
    if S_high_native is not None:
        row_in["native_high_corr"] = round(_corr(S_high_native[sl], S_obs[sl]), 4)
    if tb_top is not None:
        row_in.update({f"seis_{k}": v for k, v in eval_trackB_thinbed_exact(S_obs, R_true, tb_top, tb_bot, False).items()})
    method_rows.append(row_in)

    for mname, wmode, r_phys, s_enh, s_rec in [
        ("Frozen_4C", "none_learned", R_4c_raw, S_4c_enh_blind, S_4c_rec_known),
        ("Stage5_v2_KnownW", "oracle_known_W", R_known_phys, res_known["S_enh"], res_known["S_rec"]),
        ("Stage5_v2_BlindStat", "blind_stat_W", R_blind_phys, res_blind["S_enh"], res_blind["S_rec"]),
    ]:
        mr = compute_reflectivity_metrics(R_true, r_phys, sl, sparse_mode=sparse_mode)
        ms_bb = compute_seismic_metrics(S_target_true, s_enh, sl, prefix="bb")
        ms_rec = compute_seismic_metrics(S_clean, s_rec, sl, prefix="rec")
        msec = compute_section_metrics(mname, S_obs, s_enh, s_rec, r_phys, t2, t2[sl.start], t2[sl.stop - 1])
        row = {
            "method": mname,
            "wavelet_mode": wmode,
            **mr,
            **ms_bb,
            **ms_rec,
            "f_centroid_hz": msec["f_centroid_hz"],
            "acf_fwhm_ms": msec["acf_fwhm_ms"],
            "super_nyq_gt125hz": msec["super_nyq_gt125hz"],
            "lateral_adj_corr": msec["lateral_adj_corr"],
            "collar_R_rms_ratio": round(float(np.sqrt(np.mean(r_phys[sl_collar] ** 2)) / (np.sqrt(np.mean(R_true[sl] ** 2)) + 1e-12)), 4),
            "c_known": round(c_known, 4),
            "c_stat": round(c_stat, 4),
            "alpha_4c_blind": round(alpha_4c_blind, 4),
        }
        if mname == "Frozen_4C":
            row["bb_corr_oracle_scale"] = round(_corr(S_target_true[sl], S_4c_enh_oracle_scale[sl]), 4)
            row["bb_snr_db_oracle_scale"] = round(
                float(10.0 * np.log10((np.sum(S_target_true[sl] ** 2) + 1e-12) / (np.sum((S_4c_enh_oracle_scale[sl] - S_target_true[sl]) ** 2) + 1e-12))),
                2,
            )
        if S_high_native is not None:
            row["native_high_corr"] = round(_corr(S_high_native[sl], s_enh[sl]), 4)
        if tb_top is not None:
            row.update({f"refl_{k}": v for k, v in eval_trackB_thinbed_exact(r_phys, R_true, tb_top, tb_bot, True).items()})
            row.update({f"seis_{k}": v for k, v in eval_trackB_thinbed_exact(s_enh, R_true, tb_top, tb_bot, False).items()})
        method_rows.append(row)

    # 6. Full 6-Member Blind Uncertainty Ensemble + Phase vs Spectrum Decomposition (Validated vs ACTUAL Error!)
    unc_row = None
    unc_arrays = None
    if run_uncertainty:
        w_stat_64 = extract_blind_stat_wavelet(S_obs, dt_ms=2.0, length=len(w_true_pk), nperseg=64)
        w_op_64, c_64, _ = scale_wavelet_consistent_passband(w_stat_64, dt_ms=2.0)

        ens_op = {"spec128_p0": res_blind["R_est"]}
        ens_phys = {"spec128_p0": R_blind_phys}
        specs = [("spec128", w_stat_128), ("spec64", w_stat_64)]
        for s_lbl, w_base in specs:
            for ph in (-30.0, 0.0, 30.0):
                key = f"{s_lbl}_p{int(ph)}"
                if key == "spec128_p0":
                    continue
                w_rot = wt_wav.rotate(w_base, ph)
                w_rot = w_rot / (np.max(np.abs(w_rot)) + 1e-30)
                w_op_m, c_m, _ = scale_wavelet_consistent_passband(w_rot, dt_ms=2.0)
                rm = run_physics_guided_scenario_v2(
                    S_obs, R_4c_raw, alpha_4c_blind, w_op_m, +1, w_tgt, solver_cfg,
                    boundary_mode="full_reg_tapered_edge_tvt", lam_tvt=0.25, seed=42,
                )
                ens_op[key] = rm["R_est"]
                ens_phys[key] = (rm["R_est"] * c_m).astype(np.float32)

        # Exact unmodified Stage 5 v2 uncertainty & mask function!
        u_out = compute_reflectivity_uncertainty_and_mask(
            res_blind["R_est"], S_obs, res_blind["S_rec"], ens_op, t2,
            t_valid_min_ms=float(t2[sl.start]), t_valid_max_ms=float(t2[sl.stop - 1]),
        )
        # Convert uncertainty components to physical R_true units (* c_stat) for direct comparison vs |R_est - R_true|
        R_unc_phys = (u_out["R_uncertainty"] * c_stat).astype(np.float64)
        sig_wav_tot_phys = (u_out["sigma_wavelet"] * c_stat).astype(np.float64)
        sig_res_phys = (u_out["sigma_residual"] * c_stat).astype(np.float64)

        # Explicit Phase vs Spectrum uncertainty decomposition (strictly in physical R_true units)
        ph_128 = np.std(np.stack([ens_phys["spec128_p-30"], ens_phys["spec128_p0"], ens_phys["spec128_p30"]], axis=0), axis=0)
        ph_64 = np.std(np.stack([ens_phys["spec64_p-30"], ens_phys["spec64_p0"], ens_phys["spec64_p30"]], axis=0), axis=0)
        sigma_phase_phys = np.sqrt(0.5 * (ph_128**2 + ph_64**2))

        sp_m30 = np.std(np.stack([ens_phys["spec128_p-30"], ens_phys["spec64_p-30"]], axis=0), axis=0)
        sp_0 = np.std(np.stack([ens_phys["spec128_p0"], ens_phys["spec64_p0"]], axis=0), axis=0)
        sp_p30 = np.std(np.stack([ens_phys["spec128_p30"], ens_phys["spec64_p30"]], axis=0), axis=0)
        sigma_spec_blind_phys = np.sqrt((sp_m30**2 + sp_0**2 + sp_p30**2) / 3.0)
        sigma_oracle_wav_diff = np.abs(R_blind_phys.astype(np.float64) - R_known_phys.astype(np.float64))

        # Validate EVERY uncertainty component directly against ACTUAL ground-truth reflectivity error!
        true_err = np.abs(R_blind_phys.astype(np.float64) - R_true.astype(np.float64))
        e_int = true_err[sl]
        u_int = R_unc_phys[sl]
        c_int = u_out["R_confidence"][sl].astype(np.float64)
        m_int = u_out["R_mask"][sl].astype(bool)
        yt_int = R_true[sl].astype(np.float64)
        yp_int = R_blind_phys[sl].astype(np.float64)
        rms_t_int = float(np.sqrt(np.mean(yt_int**2))) + 1e-12

        # Normalized error relative to local reflectivity magnitude & raw absolute error
        sp_unc = float(spearmanr(u_int.ravel(), e_int.ravel()).statistic)
        sp_ph = float(spearmanr(sigma_phase_phys[sl].ravel(), e_int.ravel()).statistic)
        sp_sp = float(spearmanr(sigma_spec_blind_phys[sl].ravel(), e_int.ravel()).statistic)
        sp_res = float(spearmanr(sig_res_phys[sl].ravel(), e_int.ravel()).statistic)
        sp_owav = float(spearmanr(sigma_oracle_wav_diff[sl].ravel(), e_int.ravel()).statistic)

        # Correlation / NRMSE / sign agreement inside vs outside high-confidence R_mask
        r_in_mask = _corr(yt_int[m_int], yp_int[m_int]) if m_int.sum() > 20 else np.nan
        r_out_mask = _corr(yt_int[~m_int], yp_int[~m_int]) if (~m_int).sum() > 20 else np.nan
        nrmse_in_mask = float(np.sqrt(np.mean(e_int[m_int] ** 2)) / (np.sqrt(np.mean(yt_int[m_int] ** 2)) + 1e-12)) if m_int.sum() > 20 else np.nan
        nrmse_out_mask = float(np.sqrt(np.mean(e_int[~m_int] ** 2)) / (np.sqrt(np.mean(yt_int[~m_int] ** 2)) + 1e-12)) if (~m_int).sum() > 20 else np.nan
        sign_in_mask = float(np.mean(np.sign(yp_int[m_int]) == np.sign(yt_int[m_int]))) if m_int.sum() > 20 else np.nan
        sign_out_mask = float(np.mean(np.sign(yp_int[~m_int]) == np.sign(yt_int[~m_int]))) if (~m_int).sum() > 20 else np.nan

        # 10-decile calibration bins (mean predicted sigma vs mean actual |err| per uncertainty decile)
        qs = np.percentile(u_int.ravel(), np.linspace(0, 100, 11))
        cal_u, cal_e = [], []
        for qi in range(10):
            bm_q = (u_int >= qs[qi]) & (u_int <= qs[qi + 1] + (1e-9 if qi == 9 else -1e-12))
            cal_u.append(float(np.mean(u_int[bm_q])) if bm_q.any() else np.nan)
            cal_e.append(float(np.mean(e_int[bm_q])) if bm_q.any() else np.nan)

        unc_row = {
            "seed_id": int(seed_id),
            "spearman_R_unc_vs_true_err": round(sp_unc, 4),
            "spearman_sigma_phase_vs_true_err": round(sp_ph, 4),
            "spearman_sigma_spec_vs_true_err": round(sp_sp, 4),
            "spearman_sigma_res_vs_true_err": round(sp_res, 4),
            "spearman_oracle_wav_diff_vs_true_err": round(sp_owav, 4),
            "mean_sigma_phase_phys": round(float(np.mean(sigma_phase_phys[sl])), 4),
            "mean_sigma_spec_blind_phys": round(float(np.mean(sigma_spec_blind_phys[sl])), 4),
            "mean_sigma_wav_total_phys": round(float(np.mean(sig_wav_tot_phys[sl])), 4),
            "mean_sigma_res_phys": round(float(np.mean(sig_res_phys[sl])), 4),
            "mean_R_unc_phys": round(float(np.mean(u_int)), 4),
            "mean_true_abs_err": round(float(np.mean(e_int)), 4),
            "mask_coverage": round(float(np.mean(m_int)), 4),
            "strong_refl_in_mask": round(float(np.mean(m_int[np.abs(yt_int) >= np.percentile(np.abs(yt_int), 85)])), 4),
            "corr_in_mask": round(r_in_mask, 4),
            "corr_out_mask": round(r_out_mask, 4),
            "nrmse_in_mask": round(nrmse_in_mask, 4),
            "nrmse_out_mask": round(nrmse_out_mask, 4),
            "sign_agree_in_mask": round(sign_in_mask, 4),
            "sign_agree_out_mask": round(sign_out_mask, 4),
            "mean_conf_in_mask": round(float(np.mean(c_int[m_int])) if m_int.any() else 0.0, 4),
            "mean_conf_out_mask": round(float(np.mean(c_int[~m_int])) if (~m_int).any() else 0.0, 4),
            "cal_pred_deciles": cal_u,
            "cal_err_deciles": cal_e,
        }
        if save_arrays:
            unc_arrays = {
                "R_uncertainty_phys": R_unc_phys.astype(np.float32),
                "sigma_phase_phys": sigma_phase_phys.astype(np.float32),
                "sigma_spec_blind_phys": sigma_spec_blind_phys.astype(np.float32),
                "sigma_res_phys": sig_res_phys.astype(np.float32),
                "R_confidence": u_out["R_confidence"].astype(np.float32),
                "R_mask": u_out["R_mask"].astype(bool),
            }

    arrays_out = None
    if save_arrays:
        arrays_out = {
            "times_2ms_ms": t2.astype(np.float32),
            "S_noisy": S_obs.astype(np.float32),
            "S_clean": S_clean.astype(np.float32),
            "S_target_true": S_target_true.astype(np.float32),
            "R_true": R_true.astype(np.float32),
            "R_4c": R_4c_raw.astype(np.float32),
            "S_4c_enh": S_4c_enh_blind.astype(np.float32),
            "R_knownW": R_known_phys.astype(np.float32),
            "S_enh_knownW": res_known["S_enh"].astype(np.float32),
            "S_rec_knownW": res_known["S_rec"].astype(np.float32),
            "R_blindStat": R_blind_phys.astype(np.float32),
            "S_enh_blindStat": res_blind["S_enh"].astype(np.float32),
            "S_rec_blindStat": res_blind["S_rec"].astype(np.float32),
            "w_true": w_true_pk.astype(np.float32),
            "w_stat": w_stat_128.astype(np.float32),
        }
        if unc_arrays:
            arrays_out.update(unc_arrays)

    return {"rows": method_rows, "unc_row": unc_row, "arrays": arrays_out}


# =============================================================================
# Main Validation Orchestrator
# =============================================================================
def run_all_tracks(root: Path) -> dict:
    t_all = time.time()
    base = root / "notebooks/stage6_synthetic_validation"
    tab_dir = base / "tables"
    out_dir = base / "outputs"
    cache_dir = out_dir / "_cache"
    for p in (tab_dir, out_dir, cache_dir):
        p.mkdir(parents=True, exist_ok=True)

    cfg5 = yaml.safe_load((root / "notebooks/stage5/config/stage5_config.yaml").read_text())
    model, _ = load_4c_checkpoint(
        root / cfg5["paths"]["checkpoint_4c"],
        expected_sha256=cfg5["paths"]["checkpoint_4c_expected_sha256"],
    )
    w_tgt, _ = build_target_broadband_wavelet()
    solver_cfg = cfg5["physics_guided_solver"]

    # -------------------------------------------------------------------------
    # TRACK A: 50 Independent In-Domain Stage 4C Held-Out RGT+Q Geological Models
    # -------------------------------------------------------------------------
    print("=== TRACK A: 50 Independent In-Domain Stage 4C RGT+Q Models (seeds 700,000-700,049) ===")
    F3L = dict(in_f3=(58.0, 72.0), in_f_roll=(6.0, 12.0), p_q=0.3, decay_power=(0.0, 0.8), f_low_cut=(4.0, 10.0))
    syn = ss.SeismicSynthesizer(ss.make_cfg(**F3L), complexity=1.0)

    # First verify bit-exact generator & alignment parity
    a0, p0 = syn.section(700_000)
    chk_fwd = ss.apply_q_operator(a0["reflectivity"], a0["w_gates"], 0, int(p0["gate_len"]), "same")
    assert float(np.max(np.abs(chk_fwd - a0["input_clean"]))) < 1e-4, "Track A forward-operator parity failed!"

    trackA_rows = []
    trackA_unc_rows = []
    showcase_A = {}
    showcase_seeds_A = {700_000, 700_001, 700_002, 700_005}  # includes Q=off, Q=on, faulted, phase-rotated examples

    for idx_a, sd in enumerate(range(700_000, 700_050), 1):
        cf = cache_dir / f"trackA_{sd}.json"
        arr, par = syn.section(sd)
        sc = float(par["scale"])
        S_obs = (arr["input_noisy"] / sc).astype(np.float32)
        S_cln = (arr["input_clean"] / sc).astype(np.float32)
        R_tru = (arr["reflectivity"] / sc).astype(np.float32)
        S_hi_nat = (arr["target_high_clean"] / sc).astype(np.float32)
        want_save = sd in showcase_seeds_A

        if cf.exists() and not want_save:
            cached = json.loads(cf.read_text())
            trackA_rows.extend(cached["rows"])
            trackA_unc_rows.append(cached["unc_row"])
            continue

        t0 = time.time()
        ev = evaluate_section(
            S_obs, S_cln, R_tru, arr["w_in"], model, w_tgt, solver_cfg,
            seed_id=sd, sparse_mode=False, run_uncertainty=True,
            S_high_native=S_hi_nat, save_arrays=want_save,
        )
        meta_cols = {
            "track": "TrackA_InDomain_RGT_Q",
            "model_id": int(sd),
            "snr_db": round(float(par["snr_db"]), 2),
            "q_on": bool(par["q_on"]),
            "Q": round(float(par["Q"]), 1),
            "phase_deg": round(float(par["phase_deg"]), 2),
            "f_cent_in_hz": round(float(par["f_cent_in"]), 2),
            "f_peak_in_hz": round(float(par["f_peak_in"]), 2),
            "n_faults": int(par["n_faults"]),
            "fold_amp": round(float(par["fold_amp"]), 2),
            "noise_kind": str(par["noise_kind"]),
        }
        for r in ev["rows"]:
            r.update(meta_cols)
        ev["unc_row"].update(meta_cols)
        cf.write_text(json.dumps({"rows": ev["rows"], "unc_row": ev["unc_row"]}))
        trackA_rows.extend(ev["rows"])
        trackA_unc_rows.append(ev["unc_row"])
        if want_save:
            showcase_A[f"seed_{sd}"] = ev["arrays"]
            showcase_A[f"meta_{sd}"] = json.dumps(meta_cols)
        if idx_a % 10 == 0 or idx_a == 50:
            print(f"  [Track A {idx_a:2d}/50] seed {sd} (SNR={par['snr_db']:.1f}dB, Q={par['Q']:.0f}, ph={par['phase_deg']:.1f}°) done in {time.time() - t0:.1f}s")

    # Save showcase Track A arrays
    flat_A = {}
    for k, v in showcase_A.items():
        if isinstance(v, dict):
            for ak, av in v.items():
                flat_A[f"{k}__{ak}"] = av
        else:
            flat_A[k] = np.array(v)
    np.savez_compressed(out_dir / "trackA_showcase_sections.npz", **flat_A)

    df_A = pd.DataFrame(trackA_rows)
    df_A.to_csv(tab_dir / "trackA_50models_per_section_metrics.csv", index=False)

    # Save Track A uncertainty calibration & summary
    cal_u_mat = np.asarray([u.pop("cal_pred_deciles") for u in trackA_unc_rows], dtype=np.float64)
    cal_e_mat = np.asarray([u.pop("cal_err_deciles") for u in trackA_unc_rows], dtype=np.float64)
    df_unc_A = pd.DataFrame(trackA_unc_rows)
    df_unc_A.to_csv(tab_dir / "trackA_uncertainty_vs_true_error.csv", index=False)
    cal_df = pd.DataFrame({
        "decile": np.arange(1, 11),
        "pred_R_unc_mean": np.nanmean(cal_u_mat, axis=0).round(4),
        "pred_R_unc_sd": np.nanstd(cal_u_mat, axis=0).round(4),
        "true_abs_err_mean": np.nanmean(cal_e_mat, axis=0).round(4),
        "true_abs_err_sd": np.nanstd(cal_e_mat, axis=0).round(4),
    })
    cal_df.to_csv(tab_dir / "trackA_uncertainty_calibration_deciles.csv", index=False)

    # -------------------------------------------------------------------------
    # TRACK B: 30 Independent Cross-Domain Corrected-Dataset Sections (6 Ord + 24 Thin-Bed)
    # -------------------------------------------------------------------------
    print("\n=== TRACK B: 30 Independent Cross-Domain Sections (data/synthetic/corrected_dataset) ===")
    dc = root / "data/synthetic/corrected_dataset"
    md_B = pd.read_csv(dc / "section_metadata.csv")
    R_all_B = np.load(dc / "reflectivity.npy", mmap_mode="r")
    Sn_all_B = np.load(dc / "seismic_noisy.npy", mmap_mode="r")
    Sc_all_B = np.load(dc / "seismic_clean.npy", mmap_mode="r")
    W_all_B = np.load(dc / "wavelets.npy", mmap_mode="r")
    tb_top_all = np.load(dc / "thin_bed_top_samples.npy", mmap_mode="r")
    tb_bot_all = np.load(dc / "thin_bed_bottom_samples.npy", mmap_mode="r")

    test_B_md = md_B[md_B.split.isin(["ordinary_test", "thin_bed_test"])].reset_index(drop=True)
    trackB_rows = []
    showcase_B = {}
    # Pick 12 ms thin-bed example (first thin-bed with spacing 12 ms) and 8 ms example for showcase
    tb12_id = int(test_B_md[(test_B_md.split == "thin_bed_test") & (test_B_md.thin_bed_spacing_ms == 12.0)]["section_id"].iloc[0])
    tb8_id = int(test_B_md[(test_B_md.split == "thin_bed_test") & (test_B_md.thin_bed_spacing_ms == 8.0)]["section_id"].iloc[0])

    for idx_b, mrow in test_B_md.iterrows():
        sid = int(mrow["section_id"])
        sc = float(np.sqrt(np.mean(np.asarray(Sn_all_B[sid], dtype=np.float64) ** 2))) + 1e-12
        S_obs = (np.asarray(Sn_all_B[sid], dtype=np.float64) / sc).astype(np.float32)
        S_cln = (np.asarray(Sc_all_B[sid], dtype=np.float64) / sc).astype(np.float32)
        R_tru = (np.asarray(R_all_B[sid], dtype=np.float64) / sc).astype(np.float32)
        w_in = np.asarray(W_all_B[sid], dtype=np.float64)
        is_tb = bool(mrow["is_thin_bed_test"])
        want_save = sid in (tb12_id, tb8_id)

        t0 = time.time()
        ev = evaluate_section(
            S_obs, S_cln, R_tru, w_in, model, w_tgt, solver_cfg,
            seed_id=sid, sparse_mode=True, run_uncertainty=want_save,
            tb_top=(np.asarray(tb_top_all[sid]) if is_tb else None),
            tb_bot=(np.asarray(tb_bot_all[sid]) if is_tb else None),
            save_arrays=want_save,
        )
        meta_b = {
            "track": "TrackB_CrossDomain_641",
            "model_id": sid,
            "subsplit": str(mrow["split"]),
            "is_thin_bed": is_tb,
            "thin_bed_spacing_ms": float(mrow["thin_bed_spacing_ms"]) if is_tb else np.nan,
            "dominant_freq_hz": round(float(mrow["dominant_frequency_hz"]), 2),
            "phase_deg": round(float(mrow["phase_degrees"]), 2),
            "snr_db": round(float(mrow["snr_db"]), 2),
        }
        for r in ev["rows"]:
            r.update(meta_b)
        trackB_rows.extend(ev["rows"])
        if want_save:
            for ak, av in ev["arrays"].items():
                showcase_B[f"sec_{sid}__{ak}"] = av
            showcase_B[f"sec_{sid}__tb_top"] = np.asarray(tb_top_all[sid])
            showcase_B[f"sec_{sid}__tb_bot"] = np.asarray(tb_bot_all[sid])
            showcase_B[f"meta_{sid}"] = np.array(json.dumps(meta_b))
        if (idx_b + 1) % 10 == 0 or (idx_b + 1) == len(test_B_md):
            print(f"  [Track B {idx_b + 1:2d}/{len(test_B_md)}] sec {sid} ({mrow['split']}, sp={mrow['thin_bed_spacing_ms']}ms) done in {time.time() - t0:.1f}s")

    np.savez_compressed(out_dir / "trackB_showcase_thinbed.npz", **showcase_B)
    df_B = pd.DataFrame(trackB_rows)
    df_B.to_csv(tab_dir / "trackB_30models_per_section_metrics.csv", index=False)

    # -------------------------------------------------------------------------
    # TRACK D: 10 Existing OOD Stress-Test Sections (seeds 900,000-900,009)
    # -------------------------------------------------------------------------
    print("\n=== TRACK D: 10 Existing OOD Stress-Test Sections (test_ood_sections.npz) ===")
    ood_dir = root / "notebooks/stage-1-synthetic-data/data"
    ood_z = np.load(ood_dir / "test_ood_sections.npz")
    ood_p = json.loads((ood_dir / "test_ood_params.json").read_text())
    trackD_rows = []
    for i in range(len(ood_z["reflectivity"])):
        par = ood_p[i]
        sc = float(par["scale"])
        S_obs = (ood_z["input_noisy"][i].astype(np.float64) / sc).astype(np.float32)
        S_cln = (ood_z["input_clean"][i].astype(np.float64) / sc).astype(np.float32)
        R_tru = (ood_z["reflectivity"][i].astype(np.float64) / sc).astype(np.float32)
        S_hi = (ood_z["target_high_clean"][i].astype(np.float64) / sc).astype(np.float32)
        ev = evaluate_section(
            S_obs, S_cln, R_tru, ood_z["w_in"][i], model, w_tgt, solver_cfg,
            seed_id=int(par["seed"]), sparse_mode=False, run_uncertainty=False, S_high_native=S_hi,
        )
        meta_d = {
            "track": "TrackD_OOD_Stress",
            "model_id": int(par["seed"]),
            "snr_db": round(float(par["snr_db"]), 2),
            "Q": round(float(par["Q"]), 1),
            "phase_deg": round(float(par["phase_deg"]), 2),
            "f_cent_in_hz": round(float(par["f_cent_in"]), 2),
            "n_faults": int(par["n_faults"]),
        }
        for r in ev["rows"]:
            r.update(meta_d)
        trackD_rows.extend(ev["rows"])
    df_D = pd.DataFrame(trackD_rows)
    df_D.to_csv(tab_dir / "trackD_10ood_per_section_metrics.csv", index=False)
    print(f"  [Track D 10/10] OOD sections complete.")

    # =========================================================================
    # MODEL-LEVEL STATISTICAL AGGREGATION & PAIRED BOOTSTRAP (10,000 resamples)
    # =========================================================================
    def _build_model_level_summary(df: pd.DataFrame, metrics_refl: list[str], metrics_seis: list[str]) -> pd.DataFrame:
        rows_s = []
        piv_id = "model_id"
        # Reflectivity metrics (Frozen_4C, Stage5_v2_KnownW, Stage5_v2_BlindStat)
        for m in metrics_refl:
            sub = df.pivot(index=piv_id, columns="method", values=m)
            for meth in ["Frozen_4C", "Stage5_v2_KnownW", "Stage5_v2_BlindStat"]:
                vals = sub[meth].dropna().to_numpy(float)
                rec = {
                    "domain": "Reflectivity_vs_R_true",
                    "metric": m,
                    "method": meth,
                    "n_models": len(vals),
                    "mean": round(float(np.mean(vals)), 4),
                    "median": round(float(np.median(vals)), 4),
                    "sd": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                    "iqr": round(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 4),
                }
                if meth != "Frozen_4C":
                    pb = paired_bootstrap_ci(sub[meth].to_numpy(float), sub["Frozen_4C"].to_numpy(float))
                    rec.update({f"vs_4C_{k}": v for k, v in pb.items() if k != "n_models"})
                rows_s.append(rec)

        # Seismic metrics (Noisy_Input, Frozen_4C, Stage5_v2_KnownW, Stage5_v2_BlindStat)
        for m in metrics_seis:
            sub = df.pivot(index=piv_id, columns="method", values=m)
            for meth in ["Noisy_Input", "Frozen_4C", "Stage5_v2_KnownW", "Stage5_v2_BlindStat"]:
                vals = sub[meth].dropna().to_numpy(float)
                rec = {
                    "domain": "Seismic_vs_CleanTarget",
                    "metric": m,
                    "method": meth,
                    "n_models": len(vals),
                    "mean": round(float(np.mean(vals)), 4),
                    "median": round(float(np.median(vals)), 4),
                    "sd": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                    "iqr": round(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 4),
                }
                if meth != "Frozen_4C":
                    pb = paired_bootstrap_ci(sub[meth].to_numpy(float), sub["Frozen_4C"].to_numpy(float))
                    rec.update({f"vs_4C_{k}": v for k, v in pb.items() if k != "n_models"})
                if meth != "Noisy_Input":
                    pb_in = paired_bootstrap_ci(sub[meth].to_numpy(float), sub["Noisy_Input"].to_numpy(float))
                    rec.update({f"vs_Noisy_{k}": v for k, v in pb_in.items() if k in ("delta_mean", "ci95_lo", "ci95_hi", "p_boot_two_sided")})
                rows_s.append(rec)
        return pd.DataFrame(rows_s)

    m_refl = [
        "refl_corr", "refl_nrmse", "refl_mae", "refl_snr_db", "refl_amp_ratio", "refl_amp_ratio_err",
        "refl_det_f1", "refl_det_recall", "refl_det_precision", "refl_false_peak_rate",
        "refl_false_peaks_per_tr", "refl_missed_rate", "refl_loc_err_ms", "refl_sign_agree",
    ]
    m_seis = [
        "bb_corr", "bb_nrmse", "bb_mae", "bb_snr_db", "bb_amp_ratio", "bb_amp_ratio_err",
        "bb_coh_10_35Hz", "bb_coh_35_60Hz", "bb_coh_60_95Hz", "bb_coh_95_120Hz",
        "rec_corr", "rec_nrmse", "rec_snr_db", "acf_fwhm_ms", "f_centroid_hz",
    ]

    sum_A = _build_model_level_summary(df_A, m_refl, m_seis)
    sum_A.to_csv(tab_dir / "trackA_summary_and_paired_bootstrap.csv", index=False)

    sum_B = _build_model_level_summary(df_B, m_refl, m_seis)
    sum_B.to_csv(tab_dir / "trackB_summary_and_paired_bootstrap.csv", index=False)

    sum_D = _build_model_level_summary(df_D, m_refl, m_seis)
    sum_D.to_csv(tab_dir / "trackD_ood_summary.csv", index=False)

    # Track B thin-bed separation breakdown (4, 8, 12, 16, 24, 32 ms) separating Reflectivity vs Seismic!
    tb_B = df_B[df_B.is_thin_bed == True].copy()
    tb_B_grp = (
        tb_B.groupby(["thin_bed_spacing_ms", "method"], as_index=False)
        .agg(
            n_models=("model_id", "count"),
            refl_tb_resolved_frac=("refl_tb_resolved_frac", "mean"),
            refl_tb_loc_err_ms=("refl_tb_loc_err_ms", "mean"),
            seis_tb_resolved_frac=("seis_tb_resolved_frac", "mean"),
            seis_tb_loc_err_ms=("seis_tb_loc_err_ms", "mean"),
            refl_corr=("refl_corr", "mean"),
            bb_corr=("bb_corr", "mean"),
            bb_snr_db=("bb_snr_db", "mean"),
        )
        .round(4)
    )
    tb_B_grp.to_csv(tab_dir / "trackB_thinbed_by_spacing.csv", index=False)

    # Stratified Track A analysis (SNR bin, Q on/off, Phase 0 vs rotated, Wavelet freq, Faulted vs unfaulted)
    med_fc = float(df_A[df_A.method == "Frozen_4C"]["f_cent_in_hz"].median())
    strata_defs = [
        ("SNR_Low (<8 dB)", df_A.snr_db < 8.0),
        ("SNR_Mid (8-14 dB)", (df_A.snr_db >= 8.0) & (df_A.snr_db < 14.0)),
        ("SNR_High (>=14 dB)", df_A.snr_db >= 14.0),
        ("Q_Off (Stationary)", df_A.q_on == False),
        ("Q_On (Non-Stationary Atten.)", df_A.q_on == True),
        ("Phase_Zero (|phi|<1 deg)", df_A.phase_deg.abs() < 1.0),
        ("Phase_Rotated (|phi|>=1 deg)", df_A.phase_deg.abs() >= 1.0),
        (f"Freq_Lower (<{med_fc:.1f} Hz)", df_A.f_cent_in_hz < med_fc),
        (f"Freq_Higher (>={med_fc:.1f} Hz)", df_A.f_cent_in_hz >= med_fc),
        ("Geology_Unfaulted", df_A.n_faults == 0),
        ("Geology_Faulted (>=1 fault)", df_A.n_faults > 0),
    ]
    strat_rows = []
    for slbl, mask in strata_defs:
        sub = df_A[mask]
        for meth in ["Noisy_Input", "Frozen_4C", "Stage5_v2_KnownW", "Stage5_v2_BlindStat"]:
            sm = sub[sub.method == meth]
            strat_rows.append({
                "stratum": slbl,
                "method": meth,
                "n_models": len(sm),
                "refl_corr": round(float(sm["refl_corr"].mean()), 4) if "refl_corr" in sm and sm["refl_corr"].notna().any() else np.nan,
                "refl_snr_db": round(float(sm["refl_snr_db"].mean()), 2) if "refl_snr_db" in sm and sm["refl_snr_db"].notna().any() else np.nan,
                "refl_amp_ratio": round(float(sm["refl_amp_ratio"].mean()), 4) if "refl_amp_ratio" in sm and sm["refl_amp_ratio"].notna().any() else np.nan,
                "bb_corr": round(float(sm["bb_corr"].mean()), 4),
                "bb_snr_db": round(float(sm["bb_snr_db"].mean()), 2),
                "bb_coh_60_95Hz": round(float(sm["bb_coh_60_95Hz"].mean()), 4),
                "rec_snr_db": round(float(sm["rec_snr_db"].mean()), 2),
            })
    pd.DataFrame(strat_rows).to_csv(tab_dir / "trackA_stratified_analysis.csv", index=False)

    # Combined Synthetic vs Real F3 Comparison Table (Reusing verified Stage 6 & Stage 5 v2 tables!)
    f3_bench = pd.read_csv(root / "notebooks/stage6_final/tables/task3_unified_quantitative_benchmark.csv").set_index("method")
    tb_c = pd.read_csv(root / "notebooks/stage5/corrected_validation/tables/task4_thinbed_regression_v1_vs_v2.csv")

    def _getA(meth, col):
        return float(df_A[df_A.method == meth][col].mean())

    def _getB(meth, col):
        return float(df_B[df_B.method == meth][col].mean())

    comp_rows = [
        {
            "Metric": "Reflectivity Correlation (vs R_true) / 4-Well TDR-B r (Real F3)",
            "Domain_Note": "Synthetic = exact R_true (Track A N=50 / Track B N=30); Real F3 = TDR-uncertain 4-well tie",
            "Syn_TrackA_4C": round(_getA("Frozen_4C", "refl_corr"), 4),
            "Syn_TrackA_S5v2_KnownW": round(_getA("Stage5_v2_KnownW", "refl_corr"), 4),
            "Syn_TrackA_S5v2_BlindStat": round(_getA("Stage5_v2_BlindStat", "refl_corr"), 4),
            "Syn_TrackB_4C": round(_getB("Frozen_4C", "refl_corr"), 4),
            "Syn_TrackB_S5v2_KnownW": round(_getB("Stage5_v2_KnownW", "refl_corr"), 4),
            "Real_F3_4C": round(float(f3_bench.loc["Frozen_4C_aligned", "D_4well_tdrB_mean_r"]), 4),
            "Real_F3_S5v2_S1": round(float(f3_bench.loc["Stage5_v2_S1", "D_4well_tdrB_mean_r"]), 4),
            "Real_F3_S5v2_S2": round(float(f3_bench.loc["Stage5_v2_S2", "D_4well_tdrB_mean_r"]), 4),
        },
        {
            "Metric": "Seismic Broadband Correlation (vs S_target_true) / Forward Recon Corr (F3)",
            "Domain_Note": "Synthetic = vs clean broadband target W_target*R_true; Real F3 = forward reconstruction S_rec vs S_obs",
            "Syn_TrackA_4C": round(_getA("Frozen_4C", "bb_corr"), 4),
            "Syn_TrackA_S5v2_KnownW": round(_getA("Stage5_v2_KnownW", "bb_corr"), 4),
            "Syn_TrackA_S5v2_BlindStat": round(_getA("Stage5_v2_BlindStat", "bb_corr"), 4),
            "Syn_TrackB_4C": round(_getB("Frozen_4C", "bb_corr"), 4),
            "Syn_TrackB_S5v2_KnownW": round(_getB("Stage5_v2_KnownW", "bb_corr"), 4),
            "Real_F3_4C": round(float(f3_bench.loc["Frozen_4C_aligned", "B_il362_rec_corr"]), 4),
            "Real_F3_S5v2_S1": round(float(f3_bench.loc["Stage5_v2_S1", "B_il362_rec_corr"]), 4),
            "Real_F3_S5v2_S2": round(float(f3_bench.loc["Stage5_v2_S2", "B_il362_rec_corr"]), 4),
        },
        {
            "Metric": "NRMSE (Seismic Broadband vs S_target_true; Real F3 = Forward Recon NRMSE)",
            "Domain_Note": "Lower is better; Synthetic against true broadband target, Real F3 against S_obs",
            "Syn_TrackA_4C": round(_getA("Frozen_4C", "bb_nrmse"), 4),
            "Syn_TrackA_S5v2_KnownW": round(_getA("Stage5_v2_KnownW", "bb_nrmse"), 4),
            "Syn_TrackA_S5v2_BlindStat": round(_getA("Stage5_v2_BlindStat", "bb_nrmse"), 4),
            "Syn_TrackB_4C": round(_getB("Frozen_4C", "bb_nrmse"), 4),
            "Syn_TrackB_S5v2_KnownW": round(_getB("Stage5_v2_KnownW", "bb_nrmse"), 4),
            "Real_F3_4C": round(float(f3_bench.loc["Frozen_4C_aligned", "B_il362_rec_nrmse"]), 4),
            "Real_F3_S5v2_S1": round(float(f3_bench.loc["Stage5_v2_S1", "B_il362_rec_nrmse"]), 4),
            "Real_F3_S5v2_S2": round(float(f3_bench.loc["Stage5_v2_S2", "B_il362_rec_nrmse"]), 4),
        },
        {
            "Metric": "SNR (dB) (Seismic Broadband vs S_target_true; Real F3 = Controlled Thin-Bed S1/S2)",
            "Domain_Note": "Real F3 has no noise-free ground truth; Track C controlled synthetic SNR reported as reference",
            "Syn_TrackA_4C": round(_getA("Frozen_4C", "bb_snr_db"), 2),
            "Syn_TrackA_S5v2_KnownW": round(_getA("Stage5_v2_KnownW", "bb_snr_db"), 2),
            "Syn_TrackA_S5v2_BlindStat": round(_getA("Stage5_v2_BlindStat", "bb_snr_db"), 2),
            "Syn_TrackB_4C": round(_getB("Frozen_4C", "bb_snr_db"), 2),
            "Syn_TrackB_S5v2_KnownW": round(_getB("Stage5_v2_KnownW", "bb_snr_db"), 2),
            "Real_F3_4C": round(float(f3_bench.loc["Frozen_4C_aligned", "B_syn_thinbed_snr_S1_db"]), 2),
            "Real_F3_S5v2_S1": round(float(f3_bench.loc["Stage5_v2_S1", "B_syn_thinbed_snr_S1_db"]), 2),
            "Real_F3_S5v2_S2": round(float(f3_bench.loc["Stage5_v2_S2", "B_syn_thinbed_snr_S2_db"]), 2),
        },
        {
            "Metric": "High-Frequency Coherence (60-95 Hz)",
            "Domain_Note": "Synthetic = 60-95 Hz corr vs S_target_true; Real F3 = 60-95 Hz 4-well TDR-B coherence (LOWO=0.291)",
            "Syn_TrackA_4C": round(_getA("Frozen_4C", "bb_coh_60_95Hz"), 4),
            "Syn_TrackA_S5v2_KnownW": round(_getA("Stage5_v2_KnownW", "bb_coh_60_95Hz"), 4),
            "Syn_TrackA_S5v2_BlindStat": round(_getA("Stage5_v2_BlindStat", "bb_coh_60_95Hz"), 4),
            "Syn_TrackB_4C": round(_getB("Frozen_4C", "bb_coh_60_95Hz"), 4),
            "Syn_TrackB_S5v2_KnownW": round(_getB("Stage5_v2_KnownW", "bb_coh_60_95Hz"), 4),
            "Real_F3_4C": round(float(f3_bench.loc["Frozen_4C_aligned", "D_4well_tdrB_coh_60_95hz"]), 4),
            "Real_F3_S5v2_S1": round(float(f3_bench.loc["Stage5_v2_S1", "D_4well_tdrB_coh_60_95hz"]), 4),
            "Real_F3_S5v2_S2": round(float(f3_bench.loc["Stage5_v2_S2", "D_4well_tdrB_coh_60_95hz"]), 4),
        },
        {
            "Metric": "Thin-Bed Min Resolvable Separation (ms, Track C Controlled 4-32 ms) / ACF FWHM (F3)",
            "Domain_Note": "Track C S1/S2 min sep (ms); Real F3 IL 362 ACF FWHM (ms) shown in parentheses in report",
            "Syn_TrackA_4C": round(_getA("Frozen_4C", "acf_fwhm_ms"), 2),
            "Syn_TrackA_S5v2_KnownW": round(_getA("Stage5_v2_KnownW", "acf_fwhm_ms"), 2),
            "Syn_TrackA_S5v2_BlindStat": round(_getA("Stage5_v2_BlindStat", "acf_fwhm_ms"), 2),
            "Syn_TrackB_4C": round(float(tb_c[(tb_c.gt_wavelet == "S1") & (tb_c.method == "Baseline_4C_aligned")]["median_min_sep_ms"].iloc[0]), 1),
            "Syn_TrackB_S5v2_KnownW": round(float(tb_c[(tb_c.gt_wavelet == "S1") & (tb_c.method == "Stage5_v2_S1")]["median_min_sep_ms"].iloc[0]), 1),
            "Real_F3_4C": round(float(f3_bench.loc["Frozen_4C_aligned", "A_il362_acf_fwhm_ms"]), 2),
            "Real_F3_S5v2_S1": round(float(f3_bench.loc["Stage5_v2_S1", "A_il362_acf_fwhm_ms"]), 2),
            "Real_F3_S5v2_S2": round(float(f3_bench.loc["Stage5_v2_S2", "A_il362_acf_fwhm_ms"]), 2),
        },
        {
            "Metric": "Amplitude Preservation (Broadband Amp Ratio vs 1.0; Real F3 = Bright >5 Amp Ratio)",
            "Domain_Note": "1.000 = exact preservation; Real F3 = pooled 4-inline bright-spot (|S|>=5) amplitude ratio",
            "Syn_TrackA_4C": round(_getA("Frozen_4C", "bb_amp_ratio"), 4),
            "Syn_TrackA_S5v2_KnownW": round(_getA("Stage5_v2_KnownW", "bb_amp_ratio"), 4),
            "Syn_TrackA_S5v2_BlindStat": round(_getA("Stage5_v2_BlindStat", "bb_amp_ratio"), 4),
            "Syn_TrackB_4C": round(_getB("Frozen_4C", "bb_amp_ratio"), 4),
            "Syn_TrackB_S5v2_KnownW": round(_getB("Stage5_v2_KnownW", "bb_amp_ratio"), 4),
            "Real_F3_4C": round(float(f3_bench.loc["Frozen_4C_aligned", "B_bright_gt5_amp_ratio"]), 4),
            "Real_F3_S5v2_S1": round(float(f3_bench.loc["Stage5_v2_S1", "B_bright_gt5_amp_ratio"]), 4),
            "Real_F3_S5v2_S2": round(float(f3_bench.loc["Stage5_v2_S2", "B_bright_gt5_amp_ratio"]), 4),
        },
    ]
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(tab_dir / "synthetic_vs_real_f3_comparison.csv", index=False)

    # Clean up temporary per-section cache now that all CSVs & showcase NPZs are safely written
    shutil.rmtree(cache_dir, ignore_errors=True)

    summary = {
        "elapsed_s": round(time.time() - t_all, 1),
        "n_models_trackA": 50,
        "n_models_trackB": len(test_B_md),
        "n_models_trackD_ood": len(ood_z["reflectivity"]),
        "trackA_uncertainty_mean_summary": df_unc_A[[
            "spearman_R_unc_vs_true_err", "spearman_sigma_phase_vs_true_err",
            "spearman_sigma_spec_vs_true_err", "spearman_sigma_res_vs_true_err",
            "mean_sigma_phase_phys", "mean_sigma_spec_blind_phys", "mean_sigma_res_phys",
            "mask_coverage", "strong_refl_in_mask", "corr_in_mask", "corr_out_mask",
            "nrmse_in_mask", "nrmse_out_mask", "sign_agree_in_mask", "sign_agree_out_mask",
        ]].mean().round(4).to_dict(),
    }
    (tab_dir / "stage6_synthetic_validation_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nALL TRACKS COMPLETE in {summary['elapsed_s']}s!")
    print("\n=== TRACK A (N=50 In-Domain RGT+Q) KEY SUMMARY ===")
    show_m = ["refl_corr", "refl_nrmse", "refl_snr_db", "refl_amp_ratio", "refl_det_f1", "bb_corr", "bb_nrmse", "bb_snr_db", "bb_coh_60_95Hz", "rec_snr_db"]
    print(sum_A[sum_A.metric.isin(show_m)][["domain", "metric", "method", "mean", "median", "sd", "vs_4C_delta_mean", "vs_4C_ci95_lo", "vs_4C_ci95_hi"]].to_string(index=False))
    print("\n=== TRACK B (N=30 Cross-Domain 6.4.1) KEY SUMMARY ===")
    print(sum_B[sum_B.metric.isin(["refl_corr", "refl_snr_db", "refl_det_f1", "bb_corr", "bb_snr_db", "bb_coh_60_95Hz", "rec_snr_db"])][["domain", "metric", "method", "mean", "vs_4C_delta_mean", "vs_4C_ci95_lo", "vs_4C_ci95_hi"]].to_string(index=False))
    print("\n=== TRACK D (N=10 OOD Stress Test) KEY SUMMARY ===")
    print(sum_D[sum_D.metric.isin(["refl_corr", "refl_snr_db", "bb_corr", "bb_snr_db", "rec_snr_db"])][["domain", "metric", "method", "mean", "vs_4C_delta_mean"]].to_string(index=False))
    print("\n=== TRACK A UNCERTAINTY VS ACTUAL GROUND-TRUTH ERROR (N=50) ===")
    print(json.dumps(summary["trackA_uncertainty_mean_summary"], indent=2))
    return summary


if __name__ == "__main__":
    ROOT = pipeline.find_project_root()
    run_all_tracks(ROOT)
