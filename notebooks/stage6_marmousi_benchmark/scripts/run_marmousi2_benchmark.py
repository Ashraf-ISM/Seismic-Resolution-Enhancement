"""Stage 6 External Benchmark Runner — AGL Elastic Marmousi2 (Zero-Shot Blind Validation).

Strictly isolated under ``notebooks/stage6_marmousi_benchmark/``.
Uses EXACT frozen Stage 4C checkpoint (unet_4c_best.pt), exact Stage 5 v2 stationary
solver (E0), and exact Stage 3 non-stationary Hybrid-Q solver (E4-OneSided & E4-TwoSided)
with ZERO retraining or hyperparameter tuning on Marmousi2.

Tracks Executed:
  - Track M1 (Controlled Exact Ground Truth, 1061 x 681, 2 ms x 25 m):
      * M-A: Stationary (Q = inf, 32 Hz Ricker, 4 ms -> 2 ms polyphase, SNR = 12 dB + 15/10/6 dB sweep)
      * M-B: Piecewise F3-Like Q = 70 (causal KF below 1500 ms, gain-balanced, 12 dB)
             + 6-scenario ensemble uncertainty calibration vs. actual |R_est - R_true|
      * M-C: Uniform Strong Q = 65 (causal KF from seafloor 600 ms, true-amplitude, 12 dB)
      * Every regime evaluated under BOTH KnownW (oracle base) AND BlindStat (blind ACF base),
        comparing Input, Frozen U-Net, Classical Sparse (lam_prior=0), Stationary PG (E0),
        Non-Stationary Hybrid-Q One-Sided (E4-1S), and Two-Sided (E4-2S).
      * Separate steep-dip ablation (lam_tvx = 0.02 vs 0.08) + polarity-flip symmetry check.
  - Track M2 (Official UH 2D Elastic Wave-Equation Stress Test):
      * Kirchhoff_PreSTM_time.segy (migrated 2D elastic FD) & SYNTHETIC_time.segy
        (x = 4,000-13,000 m, 361 traces) under BlindStat and single-pseudo-well LSQ wavelet.

Verifies 20/20 protected project files via SHA-256 before and after execution.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.linalg import toeplitz
from scipy.signal import butter, filtfilt, resample_poly, welch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
for p in (
    ROOT,
    ROOT / "notebooks/stage5/scripts",
    ROOT / "notebooks/stage5/corrected_validation/scripts",
    ROOT / "notebooks/stage5_nonstationary/scripts",
    ROOT / "notebooks/audit/wavelet_calibration/scripts",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from physics_guided_model import forward_convolve_np, load_4c_checkpoint, tiled_inference_4c
from physics_guided_model_v2 import compute_reflectivity_uncertainty_and_mask
from statistical_wavelet import extract_acf_wavelet, resample_wavelet_4ms_to_2ms
from wavelet_scenarios import build_target_broadband_wavelet, scale_passband_unity
from seisres.welltie import wavelet as wt_wav
from nonstationary_physics_model import (
    build_e4_onesided_wavelet_table,
    build_stationary_wavelet_table,
    estimate_effective_q,
    kolsky_futterman_transfer,
    nonstationary_convolve_np,
    run_nonstationary_physics_guided,
    verify_protected_files_sha256,
)

BASE_DIR = ROOT / "notebooks/stage6_marmousi_benchmark"
OUT_DIR = BASE_DIR / "outputs"
TAB_DIR = BASE_DIR / "tables"
for d in (OUT_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)


def _snr_db(est: np.ndarray, ref: np.ndarray) -> float:
    num = float(np.sum(ref.astype(np.float64) ** 2))
    den = float(np.sum((est.astype(np.float64) - ref.astype(np.float64)) ** 2)) + 1e-30
    return float(10.0 * np.log10(num / den))


def _nrmse(est: np.ndarray, ref: np.ndarray) -> float:
    return float(np.sqrt(np.mean((est.astype(np.float64) - ref.astype(np.float64)) ** 2)) / (np.sqrt(np.mean(ref.astype(np.float64) ** 2)) + 1e-30))


def _mae(est: np.ndarray, ref: np.ndarray) -> float:
    return float(np.mean(np.abs(est.astype(np.float64) - ref.astype(np.float64))))


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    x, y = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _adj_corr(arr: np.ndarray) -> float:
    if arr.shape[1] < 2:
        return float("nan")
    return _corr(arr[:, :-1], arr[:, 1:])


def _bandpass(x: np.ndarray, f_lo: float, f_hi: float, fs: float = 500.0) -> np.ndarray:
    b, a = butter(4, [f_lo / (fs / 2.0), f_hi / (fs / 2.0)], btype="band")
    return filtfilt(b, a, x.astype(np.float64), axis=0)


def _forward_marmousi_convolutional(
    R_true: np.ndarray,
    t2: np.ndarray,
    w_src_2ms: np.ndarray,
    Q_true: float,
    t_onset_ms: float | None,
    gain_balanced: bool,
    snr_db: float,
    seed: int,
    t_ref_ms: float = 1150.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate native 4 ms noisy Marmousi2 seismic -> polyphase 2 ms upsampled (exact F3 pipeline)."""
    nt, nx = R_true.shape
    L = len(w_src_2ms)
    h = L // 2
    w_u = scale_passband_unity(w_src_2ms, dt_ms=2.0, band_hz=(15.0, 55.0))
    e_base = float(np.linalg.norm(w_u)) + 1e-30
    W_true = np.zeros((nt, L), dtype=np.float64)

    nfft = 1024
    pad = np.roll(np.pad(w_u, (0, nfft - L)), -h)
    f_arr = np.fft.rfftfreq(nfft, d=0.002)
    Wf = np.fft.rfft(pad)

    if not np.isfinite(Q_true):
        W_true[:] = w_u[None, :]
    else:
        t0_p = float(t_onset_ms) if t_onset_ms is not None else 605.0
        for i, tk in enumerate(t2):
            dt_s = max(0.0, (tk - t0_p) / 1000.0)
            H = kolsky_futterman_transfer(f_arr, dt_s, Q=Q_true, f_ref_hz=40.0, include_dispersion=True, max_gain_db=0.0)
            wk = np.fft.fftshift(np.fft.irfft(Wf * H, n=nfft))[nfft // 2 - h : nfft // 2 + h + 1]
            if gain_balanced:
                wk = wk * (e_base / (float(np.linalg.norm(wk)) + 1e-30))
            W_true[i] = wk
        if not gain_balanced:
            i_ref = int(np.argmin(np.abs(t2 - t_ref_ms)))
            fr, Wr = wt_wav.spectrum(W_true[i_ref], 2.0, nfft=1024)
            g_ref = float(np.mean(np.abs(Wr[(fr >= 15.0) & (fr <= 55.0)]))) + 1e-30
            W_true /= g_ref

    S_clean_2 = nonstationary_convolve_np(R_true, W_true).astype(np.float64)
    # Add colored seismic-band noise (8-105 Hz) calibrated to sub-seafloor interior SNR
    rng = np.random.default_rng(seed)
    col_n = _bandpass(rng.normal(0.0, 1.0, size=(nt, nx)), 8.0, 105.0, fs=500.0)
    m_sub = (t2 >= 660.0) & (t2 <= 2600.0)
    sig_rms = float(np.sqrt(np.mean(S_clean_2[m_sub] ** 2)))
    n_rms = float(np.sqrt(np.mean(col_n[m_sub] ** 2))) + 1e-30
    S_noisy_2_raw = S_clean_2 + col_n * (sig_rms * (10.0 ** (-snr_db / 20.0)) / n_rms)
    # Simulate native 4 ms recording + polyphase 4->2 ms upsampling (exact F3 acquisition pipeline!)
    S_noisy_4 = S_noisy_2_raw[::2, :]
    S_noisy_2 = resample_poly(S_noisy_4, up=2, down=1, axis=0, padtype="line")[:nt]

    # RMS-normalize on sub-seafloor interior (excluding dead water column)
    rms_s = float(np.sqrt(np.mean(S_noisy_2[m_sub] ** 2))) + 1e-30
    i_ref = int(np.argmin(np.abs(t2 - t_ref_ms)))
    fr, Wr = wt_wav.spectrum(W_true[i_ref], 2.0, nfft=1024)
    g_ref_norm = float(np.mean(np.abs(Wr[(fr >= 15.0) & (fr <= 55.0)]))) / rms_s
    W_true_unit = (W_true / rms_s) / (g_ref_norm + 1e-30)
    R_phys = R_true.astype(np.float64) * g_ref_norm  # exact: W_true_unit * R_phys == S_clean_2 / rms_s!
    return (
        (S_noisy_2 / rms_s).astype(np.float32),
        (S_clean_2 / rms_s).astype(np.float32),
        W_true_unit.astype(np.float64),
        R_phys.astype(np.float64),
    )


def _estimate_blind_stat_wavelet(S_obs_2ms: np.ndarray, t2: np.ndarray, t_win: tuple[float, float] = (720.0, 1480.0)) -> np.ndarray:
    m4 = (t2[::2] >= t_win[0]) & (t2[::2] <= t_win[1])
    res = extract_acf_wavelet(S_obs_2ms[::2, :][m4], dt_ms=4.0, w_len=31)
    w2, _ = resample_wavelet_4ms_to_2ms(res["wavelet"])
    return scale_passband_unity(w2, dt_ms=2.0, band_hz=(15.0, 55.0))


def _estimate_lsq_wavelet_from_pseudo_well(r_trace: np.ndarray, s_trace: np.ndarray, L: int = 61, reg: float = 0.05) -> np.ndarray:
    """Tikhonov-regularized least-squares wavelet extraction on a single pseudo-well trace."""
    n = len(r_trace)
    h = L // 2
    r_pad = np.pad(r_trace.astype(np.float64), (h, h))
    A = np.zeros((n, L), dtype=np.float64)
    for k in range(L):
        A[:, k] = r_pad[2 * h - k : 2 * h - k + n]
    ata = A.T @ A
    lam = reg * float(np.mean(np.diag(ata)) + 1e-12)
    w = np.linalg.solve(ata + lam * np.eye(L), A.T @ s_trace.astype(np.float64))
    return scale_passband_unity(w, dt_ms=2.0, band_hz=(15.0, 55.0))


def _best_lag_corr(a: np.ndarray, b: np.ndarray, max_lag: int = 12) -> tuple[float, int]:
    best_r, best_lag = 0.0, 0
    for lag in range(-max_lag, max_lag + 1):
        c = _corr(a, np.roll(b, lag, axis=0))
        if abs(c) > abs(best_r):
            best_r, best_lag = c, lag
    return best_r, best_lag * 2


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-shot AGL Elastic Marmousi2 benchmark.")
    parser.add_argument("--track-m2-only", action="store_true", help="Reuse existing Track M1 tables and rerun only Track M2 + non-zero mask calibration.")
    args = parser.parse_args()

    t_start = time.time()
    print("=== STAGE 6 EXTERNAL BENCHMARK: AGL ELASTIC MARMOUSI2 (ZERO-SHOT) ===")

    cfg = yaml.safe_load((BASE_DIR / "config/marmousi2_benchmark_config.yaml").read_text())
    solver_cfg = dict(cfg["solver_invariants"])
    manifest_path = ROOT / cfg["paths"]["protected_sha256_manifest"]
    ok_pre, n_prot = verify_protected_files_sha256(manifest_path, ROOT)
    assert ok_pre == n_prot, f"Pre-check SHA-256 mismatch: {ok_pre}/{n_prot}"

    model_4c, _ = load_4c_checkpoint(
        ROOT / cfg["paths"]["checkpoint_4c"],
        expected_sha256=cfg["paths"]["checkpoint_4c_expected_sha256"],
    )
    w_target_pos, _ = build_target_broadband_wavelet()

    # Load prepared Marmousi2 2 ms x 25 m ground-truth dataset
    zm = np.load(ROOT / cfg["paths"]["prepared_npz"])
    x_m = zm["x_m"].astype(np.float64)       # 681 traces: 0..17000 m
    t2 = zm["t2_ms"].astype(np.float64)      # 1061 samples: 560..2680 ms
    R_true = zm["R_true_2ms"].astype(np.float32)
    prestm_2ms = zm["prestm_2ms"].astype(np.float32)
    syn_uh_2ms = zm["syn_uh_2ms"].astype(np.float32)
    nt, nx = R_true.shape

    # Verified geological zone masks (2D boolean masks over (nt, nx), excluding seafloor water column!)
    T2D, X2D = np.meshgrid(t2, x_m, indexing="ij")
    zones = {
        "Full_SubSeafloor": (T2D >= 680.0) & (T2D <= 2580.0) & (X2D >= 500.0) & (X2D <= 16500.0),
        "Shallow_Layered": (T2D >= 680.0) & (T2D <= 1250.0) & (X2D >= 1000.0) & (X2D <= 16000.0),
        "Deep_Sub1500": (T2D >= 1580.0) & (T2D <= 2580.0) & (X2D >= 500.0) & (X2D <= 16500.0),
        "Gas_Sand_Channel": (T2D >= 1180.0) & (T2D <= 1550.0) & (X2D >= 2000.0) & (X2D <= 4200.0),
        "Steep_Fault_Core": (T2D >= 1200.0) & (T2D <= 2050.0) & (X2D >= 6000.0) & (X2D <= 12000.0),
        "Deep_Reservoir": (T2D >= 1950.0) & (T2D <= 2550.0) & (X2D >= 9000.0) & (X2D <= 12500.0),
        "Salt_HighVel_Flank": (T2D >= 1900.0) & (T2D <= 2580.0) & (X2D >= 3500.0) & (X2D <= 8500.0),
    }
    m_int_t = (t2 >= 680.0) & (t2 <= 2580.0)
    m_dp_t = (t2 >= 1600.0) & (t2 <= 2560.0)

    def _eval_and_record(
        rows: list[dict],
        regime: str,
        snr_db: float,
        wavelet_mode: str,
        method: str,
        Q_blind: float,
        R_est: np.ndarray | None,
        S_enh: np.ndarray,
        S_rec: np.ndarray | None,
        R_phys: np.ndarray,
        S_tgt: np.ndarray,
        S_obs: np.ndarray,
        S_clean: np.ndarray,
        W_used: np.ndarray | None,
        W_true_u: np.ndarray,
        elapsed_s: float,
    ) -> None:
        # Band-specific coherence on full interior & deep zone (1D/2D filtered along time axis)
        s_e_10_35, s_t_10_35 = _bandpass(S_enh, 10.0, 35.0), _bandpass(S_tgt, 10.0, 35.0)
        s_e_35_60, s_t_35_60 = _bandpass(S_enh, 35.0, 60.0), _bandpass(S_tgt, 35.0, 60.0)
        s_e_60_95, s_t_60_95 = _bandpass(S_enh, 60.0, 95.0), _bandpass(S_tgt, 60.0, 95.0)
        for zname, mz in zones.items():
            # Strong reflector sign accuracy (|R_phys| > P85 inside zone)
            if R_est is not None:
                rp_z = R_phys[mz]
                re_z = R_est[mz]
                r_corr = _corr(re_z, rp_z)
                r_nrmse = _nrmse(re_z, rp_z)
                r_snr = _snr_db(re_z, rp_z)
                m_str = np.abs(rp_z) > np.percentile(np.abs(rp_z), 85.0)
                sign_acc = float(np.mean(np.sign(re_z[m_str]) == np.sign(rp_z[m_str])))
                amp_rat = float(np.sqrt(np.mean(re_z**2)) / (np.sqrt(np.mean(rp_z**2)) + 1e-30))
                # Lateral continuity in rectangular bounding box of zone
                ti, xi = np.where(mz)
                r_lat = _adj_corr(R_est[ti.min() : ti.max() + 1, xi.min() : xi.max() + 1])
            else:
                r_corr = r_nrmse = r_snr = sign_acc = amp_rat = r_lat = np.nan

            if S_rec is not None:
                rec_nrmse = _nrmse(S_rec[mz], S_obs[mz])
                clean_rec_snr = _snr_db(S_rec[mz], S_clean[mz])
            else:
                rec_nrmse = clean_rec_snr = np.nan

            if W_used is not None:
                ti = np.unique(np.where(mz)[0])
                wc = float(np.mean([_corr(W_used[k], W_true_u[k]) for k in ti[::10]]))
            else:
                wc = np.nan

            rows.append(
                dict(
                    regime=regime,
                    snr_db=snr_db,
                    wavelet_mode=wavelet_mode,
                    method=method,
                    Q_blind_est=round(Q_blind, 1) if np.isfinite(Q_blind) else 9999.0,
                    zone=zname,
                    refl_corr=round(r_corr, 4) if np.isfinite(r_corr) else np.nan,
                    refl_nrmse=round(r_nrmse, 4) if np.isfinite(r_nrmse) else np.nan,
                    refl_snr_db=round(r_snr, 2) if np.isfinite(r_snr) else np.nan,
                    refl_sign_acc_p85=round(sign_acc, 4) if np.isfinite(sign_acc) else np.nan,
                    refl_amp_ratio=round(amp_rat, 3) if np.isfinite(amp_rat) else np.nan,
                    refl_lat_corr=round(r_lat, 4) if np.isfinite(r_lat) else np.nan,
                    bb_corr=round(_corr(S_enh[mz], S_tgt[mz]), 4),
                    bb_nrmse=round(_nrmse(S_enh[mz], S_tgt[mz]), 4),
                    bb_snr_db=round(_snr_db(S_enh[mz], S_tgt[mz]), 2),
                    coh_10_35=round(_corr(s_e_10_35[mz], s_t_10_35[mz]), 4),
                    coh_35_60=round(_corr(s_e_35_60[mz], s_t_35_60[mz]), 4),
                    coh_60_95=round(_corr(s_e_60_95[mz], s_t_60_95[mz]), 4),
                    rec_nrmse=round(rec_nrmse, 4) if np.isfinite(rec_nrmse) else np.nan,
                    clean_rec_snr_db=round(clean_rec_snr, 2) if np.isfinite(clean_rec_snr) else np.nan,
                    wav_corr_vs_true=round(wc, 4) if np.isfinite(wc) else np.nan,
                    elapsed_s=round(elapsed_s, 2),
                )
            )

    w_src = wt_wav.ricker(float(cfg["forward_regimes"]["ricker_fdom_hz"]), dt_ms=2.0, length=61)
    t_ref_ms = 1150.0  # Center of stationary shallow/upper-mid reference zone (below 605 ms seafloor)
    i_ref = int(np.argmin(np.abs(t2 - t_ref_ms)))

    rows_m1 = []
    rows_unc = []
    rows_ablation = []
    saved_arrays: dict[str, dict] = {}

    # =========================================================================
    # TRACK M1: M-A (Stationary), M-B (Piecewise Q=70 Gain-Bal), M-C (Uniform Q=65 True-Amp)
    # =========================================================================
    if args.track_m2_only:
        df_m1 = pd.read_csv(TAB_DIR / "table1_marmousi2_track_m1_metrics.csv")
        df_unc = pd.read_csv(TAB_DIR / "table2_marmousi2_uncertainty_calibration.csv")
        df_abl = pd.read_csv(TAB_DIR / "table3_marmousi2_ablations_and_polarity.csv")
        primary_regimes = []
        print("   [--track-m2-only] Loaded existing Track M1 tables; skipping Track M1.")
    else:
        primary_regimes = [
            ("MA_Stationary_Qinf", float("inf"), None, True, 12.0, 1001, True),
            ("MB_Piecewise_Q70_GainBal", 70.0, 1500.0, True, 12.0, 1002, True),
            ("MC_Uniform_Q65_TrueAmp", 65.0, 605.0, False, 12.0, 1003, True),
            # SNR sensitivity sweep on M-A & M-B (KnownW)
            ("MA_Stationary_Qinf", float("inf"), None, True, 15.0, 1011, False),
            ("MA_Stationary_Qinf", float("inf"), None, True, 6.0, 1012, False),
            ("MB_Piecewise_Q70_GainBal", 70.0, 1500.0, True, 15.0, 1013, False),
            ("MB_Piecewise_Q70_GainBal", 70.0, 1500.0, True, 6.0, 1014, False),
        ]

    for rname, q_true, t_on, gbal, snr_db, sd, is_primary in primary_regimes:
        print(f"\n[Track M1] {rname} | SNR={snr_db:.0f} dB (primary={is_primary})...")
        S_obs, S_clean, W_true_u, R_phys = _forward_marmousi_convolutional(
            R_true, t2, w_src, q_true, t_on, gbal, snr_db=snr_db, seed=sd, t_ref_ms=t_ref_ms,
        )
        S_tgt = forward_convolve_np(R_phys, w_target_pos).astype(np.float64)

        # Frozen Stage 4C U-Net zero-shot inference (normal polarity +1)
        t0_u = time.time()
        R4c_raw, _ = tiled_inference_4c(model_4c, S_obs, patch_size=128, stride=64, hann_floor=0.05, batch_size=16)
        dt_u = time.time() - t0_u
        S4c_u = forward_convolve_np(R4c_raw, w_target_pos)
        a4c = float(np.sqrt(np.mean(S_obs[m_int_t] ** 2)) / (np.sqrt(np.mean(S4c_u[m_int_t] ** 2)) + 1e-12))
        R4c_cal = (R4c_raw * a4c).astype(np.float32)
        S4c_enh = forward_convolve_np(R4c_cal, w_target_pos)

        # Blind noise-floor-aware Q estimation on sub-seafloor windows
        q_info = estimate_effective_q(
            S_obs, t2, t_shallow_win=(720.0, 1380.0), t_deep_win=(1750.0, 2480.0),
        )
        Q_blind = float(q_info["Q_eff"])
        print(f"   Blind Q_eff={Q_blind} (r2={q_info['r2']}, n_bins={q_info['n_bins']}) | 4C alpha={a4c:.3f}")

        # Record Noisy Input & Frozen U-Net baselines
        _eval_and_record(rows_m1, rname, snr_db, "None", "Noisy_Input", Q_blind, None, S_obs, None, R_phys, S_tgt, S_obs, S_clean, None, W_true_u, 0.0)
        _eval_and_record(rows_m1, rname, snr_db, "None", "Frozen_UNet", Q_blind, R4c_cal, S4c_enh, None, R_phys, S_tgt, S_obs, S_clean, None, W_true_u, dt_u)

        w_known = scale_passband_unity(W_true_u[i_ref], dt_ms=2.0, band_hz=(15.0, 55.0))
        w_blind = _estimate_blind_stat_wavelet(S_obs, t2, t_win=(720.0, 1480.0))
        modes = [("KnownW", w_known), ("BlindStat", w_blind)] if is_primary else [("KnownW", w_known)]

        ens_e0_R: dict[str, np.ndarray] = {}
        ens_e4_R: dict[str, np.ndarray] = {}

        for wmode, w_base in modes:
            W_e0, _ = build_stationary_wavelet_table(w_base, nt)
            W_e4_1s, m_e4_1s = build_e4_onesided_wavelet_table(
                S_obs, t2, w_base, Q_override=Q_blind, one_sided=True,
                t_onset_ms=1500.0, ramp_halfwidth_ms=100.0, t_ref_ms=1450.0,
                include_dispersion=True, gain_balanced=gbal, win_len_ms=350.0,
            )
            W_e4_2s, _ = build_e4_onesided_wavelet_table(
                S_obs, t2, w_base, Q_override=Q_blind, one_sided=False,
                t_ref_ms=t_ref_ms, include_dispersion=True, gain_balanced=gbal, win_len_ms=350.0,
            )

            # E0 Stationary
            o_e0 = run_nonstationary_physics_guided(S_obs, R4c_raw, a4c, W_e0, +1, w_target_pos, solver_cfg, 0.25, seed=42)
            _eval_and_record(rows_m1, rname, snr_db, wmode, "Stationary_PG_E0", Q_blind, o_e0["R_est"], o_e0["S_enh"], o_e0["S_rec"], R_phys, S_tgt, S_obs, S_clean, W_e0, W_true_u, o_e0["elapsed_s"])

            # E4 One-Sided
            o_e4_1s = run_nonstationary_physics_guided(S_obs, R4c_raw, a4c, W_e4_1s, +1, w_target_pos, solver_cfg, 0.25, seed=42)
            _eval_and_record(rows_m1, rname, snr_db, wmode, "NonStat_PG_E4_OneSided", Q_blind, o_e4_1s["R_est"], o_e4_1s["S_enh"], o_e4_1s["S_rec"], R_phys, S_tgt, S_obs, S_clean, W_e4_1s, W_true_u, o_e4_1s["elapsed_s"])

            if is_primary:
                # E4 Two-Sided
                o_e4_2s = run_nonstationary_physics_guided(S_obs, R4c_raw, a4c, W_e4_2s, +1, w_target_pos, solver_cfg, 0.25, seed=42)
                _eval_and_record(rows_m1, rname, snr_db, wmode, "NonStat_PG_E4_TwoSided", Q_blind, o_e4_2s["R_est"], o_e4_2s["S_enh"], o_e4_2s["S_rec"], R_phys, S_tgt, S_obs, S_clean, W_e4_2s, W_true_u, o_e4_2s["elapsed_s"])

                # Classical Sparse ablation (lam_prior = 0, no U-Net prior!) on KnownW for M-A & M-B
                if wmode == "KnownW" and rname in ("MA_Stationary_Qinf", "MB_Piecewise_Q70_GainBal"):
                    scfg_nop = dict(solver_cfg, lam_prior=0.0)
                    o_cl = run_nonstationary_physics_guided(S_obs, np.zeros_like(R4c_raw), 1.0, W_e0, +1, w_target_pos, scfg_nop, 0.25, seed=42)
                    _eval_and_record(rows_m1, rname, snr_db, wmode, "Classical_Sparse_NoPrior", Q_blind, o_cl["R_est"], o_cl["S_enh"], o_cl["S_rec"], R_phys, S_tgt, S_obs, S_clean, W_e0, W_true_u, o_cl["elapsed_s"])

            # Store primary 12 dB KnownW arrays for figures & notebook
            if is_primary and wmode == "KnownW":
                saved_arrays[rname] = {
                    "S_obs": S_obs,
                    "S_tgt": S_tgt.astype(np.float32),
                    "R_phys": R_phys.astype(np.float32),
                    "R_4c": R4c_cal,
                    "S_4c": S4c_enh,
                    "R_e0": o_e0["R_est"],
                    "S_e0": o_e0["S_enh"],
                    "R_e4_1s": o_e4_1s["R_est"],
                    "S_e4_1s": o_e4_1s["S_enh"],
                    "R_e4_2s": o_e4_2s["R_est"],
                    "S_e4_2s": o_e4_2s["S_enh"],
                    "W_e4_1s": W_e4_1s.astype(np.float32),
                    "W_true": W_true_u.astype(np.float32),
                    "Q_blind": Q_blind,
                }

            # Collect 6-scenario ensemble for M-B (Piecewise Q=70) uncertainty calibration!
            if is_primary and rname == "MB_Piecewise_Q70_GainBal":
                ens_e0_R[f"{wmode}_0"] = o_e0["R_est"]
                ens_e4_R[f"{wmode}_0"] = o_e4_1s["R_est"]
                for ph in (-30.0, 30.0):
                    w_rot = scale_passband_unity(wt_wav.rotate(w_base, ph), dt_ms=2.0, band_hz=(15.0, 55.0))
                    W_r0, _ = build_stationary_wavelet_table(w_rot, nt)
                    W_r4, _ = build_e4_onesided_wavelet_table(
                        S_obs, t2, w_rot, Q_override=Q_blind, one_sided=True,
                        t_onset_ms=1500.0, ramp_halfwidth_ms=100.0, t_ref_ms=1450.0,
                        include_dispersion=True, gain_balanced=True, win_len_ms=350.0,
                    )
                    ens_e0_R[f"{wmode}_{int(ph)}"] = run_nonstationary_physics_guided(S_obs, R4c_raw, a4c, W_r0, +1, w_target_pos, solver_cfg, 0.25, seed=42)["R_est"]
                    ens_e4_R[f"{wmode}_{int(ph)}"] = run_nonstationary_physics_guided(S_obs, R4c_raw, a4c, W_r4, +1, w_target_pos, solver_cfg, 0.25, seed=42)["R_est"]

        # Finalize M-B uncertainty calibration against ACTUAL pixel-wise |R_est - R_phys|!
        if is_primary and rname == "MB_Piecewise_Q70_GainBal":
            u_e0 = compute_reflectivity_uncertainty_and_mask(
                ens_e0_R["KnownW_0"], S_obs,
                nonstationary_convolve_np(ens_e0_R["KnownW_0"], build_stationary_wavelet_table(w_known, nt)[0]),
                ens_e0_R, t2, t_valid_min_ms=680.0, t_valid_max_ms=2580.0,
            )
            W_k4_ref = saved_arrays[rname]["W_e4_1s"].astype(np.float64)
            u_e4 = compute_reflectivity_uncertainty_and_mask(
                ens_e4_R["KnownW_0"], S_obs,
                nonstationary_convolve_np(ens_e4_R["KnownW_0"], W_k4_ref),
                ens_e4_R, t2, t_valid_min_ms=680.0, t_valid_max_ms=2580.0,
            )
            saved_arrays[rname]["R_unc_e4"] = u_e4["R_uncertainty"]
            saved_arrays[rname]["R_mask_e4"] = u_e4["R_mask"]
            saved_arrays[rname]["R_unc_e0"] = u_e0["R_uncertainty"]

            for mlabel, R_e, u_d in [("Stationary_PG_E0", ens_e0_R["KnownW_0"], u_e0), ("NonStat_PG_E4_OneSided", ens_e4_R["KnownW_0"], u_e4)]:
                abs_err = np.abs(R_e.astype(np.float64) - R_phys)
                unc = u_d["R_uncertainty"].astype(np.float64)
                msk = u_d["R_mask"].astype(bool)
                for zname in ("Full_SubSeafloor", "Shallow_Layered", "Deep_Sub1500", "Steep_Fault_Core", "Deep_Reservoir"):
                    mz = zones[zname]
                    # Subsample 1 in 4 for fast exact Spearman rank correlation
                    eu, ee = unc[mz][::4], abs_err[mz][::4]
                    rows_unc.append(
                        dict(
                            regime=rname,
                            model=mlabel,
                            zone=zname,
                            mean_R_unc=round(float(np.mean(unc[mz])), 4),
                            mean_sigma_wav=round(float(np.mean(u_d["sigma_wavelet"][mz])), 4),
                            mean_sigma_res=round(float(np.mean(u_d["sigma_residual"][mz])), 4),
                            mean_abs_err=round(float(np.mean(abs_err[mz])), 4),
                            pearson_unc_vs_err=round(_corr(eu, ee), 4),
                            spearman_unc_vs_err=round(float(spearmanr(eu, ee).statistic), 4),
                            mask_coverage=round(float(np.mean(msk[mz])), 4),
                            sign_acc_in_mask=round(float(np.mean(np.sign(R_e[mz & msk]) == np.sign(R_phys[mz & msk]))), 4) if np.any(mz & msk) else np.nan,
                            sign_acc_out_mask=round(float(np.mean(np.sign(R_e[mz & ~msk]) == np.sign(R_phys[mz & ~msk]))), 4) if np.any(mz & ~msk) else np.nan,
                        )
                    )

        # Steep-dip ablation (lam_tvx = 0.02 vs 0.08) & polarity-flip symmetry check on M-A 12 dB
        if is_primary and rname == "MA_Stationary_Qinf":
            scfg_dip = dict(solver_cfg, lam_tvx=float(cfg["solver_invariants"]["steep_dip_ablation_lam_tvx"]))
            W_k0, _ = build_stationary_wavelet_table(w_known, nt)
            o_dip = run_nonstationary_physics_guided(S_obs, R4c_raw, a4c, W_k0, +1, w_target_pos, scfg_dip, 0.25, seed=42)
            for zname in ("Full_SubSeafloor", "Steep_Fault_Core", "Deep_Reservoir"):
                mz = zones[zname]
                rows_ablation.append(
                    dict(
                        ablation="steep_dip_lam_tvx_0.02",
                        zone=zname,
                        refl_corr=round(_corr(o_dip["R_est"][mz], R_phys[mz]), 4),
                        bb_corr=round(_corr(o_dip["S_enh"][mz], S_tgt[mz]), 4),
                        bb_snr_db=round(_snr_db(o_dip["S_enh"][mz], S_tgt[mz]), 2),
                    )
                )
            # Polarity-flip symmetry check
            R4c_neg, _ = tiled_inference_4c(model_4c, -S_obs, patch_size=128, stride=64, hann_floor=0.05, batch_size=16)
            sym_corr_4c = _corr(-R4c_neg[zones["Full_SubSeafloor"]], R4c_raw[zones["Full_SubSeafloor"]])
            frac_pos_4c = float(np.mean(R4c_cal[zones["Full_SubSeafloor"]] > 0.05))
            frac_neg_4c = float(np.mean(R4c_cal[zones["Full_SubSeafloor"]] < -0.05))
            rows_ablation.append(
                dict(
                    ablation=f"polarity_flip_symmetry_4C (pos={frac_pos_4c:.3f},neg={frac_neg_4c:.3f})",
                    zone="Full_SubSeafloor",
                    refl_corr=round(sym_corr_4c, 4),
                    bb_corr=np.nan,
                    bb_snr_db=np.nan,
                )
            )

    if not args.track_m2_only:
        # Save primary compact visual NPZ (M-A, M-B, M-C)
        np.savez_compressed(
            OUT_DIR / "marmousi2_track_m1_primary_12db.npz",
            x_m=x_m.astype(np.float32),
            t2_ms=t2.astype(np.float32),
            **{f"{k}_{ak}": av for k, d in saved_arrays.items() for ak, av in d.items() if ak != "Q_blind"},
        )
        df_m1 = pd.DataFrame(rows_m1)
        df_unc = pd.DataFrame(rows_unc)
        df_abl = pd.DataFrame(rows_ablation)
        df_m1.to_csv(TAB_DIR / "table1_marmousi2_track_m1_metrics.csv", index=False)
        df_unc.to_csv(TAB_DIR / "table2_marmousi2_uncertainty_calibration.csv", index=False)
        df_abl.to_csv(TAB_DIR / "table3_marmousi2_ablations_and_polarity.csv", index=False)

    # Supplement: non-zero & strong-reflector sign accuracy inside/outside E4-1S R_mask
    # (separates exact-zero homogeneous layer interiors where np.sign(0.0) == 0).
    z1_chk = np.load(OUT_DIR / "marmousi2_track_m1_primary_12db.npz")
    Rp_mb = z1_chk["MB_Piecewise_Q70_GainBal_R_phys"].astype(np.float64)
    Re_mb = z1_chk["MB_Piecewise_Q70_GainBal_R_e4_1s"].astype(np.float64)
    Msk_mb = z1_chk["MB_Piecewise_Q70_GainBal_R_mask_e4"].astype(bool)
    rows_nz = []
    for zname in ("Full_SubSeafloor", "Shallow_Layered", "Deep_Sub1500", "Steep_Fault_Core", "Deep_Reservoir"):
        mz = zones[zname]
        nz = mz & (np.abs(R_true) > 1e-4)
        st = mz & (np.abs(R_true) > 0.01)
        rows_nz.append(
            dict(
                zone=zname,
                frac_exact_zero=round(float(np.mean(R_true[mz] == 0.0)), 4),
                frac_strong_gt_0p01=round(float(np.mean(np.abs(R_true[mz]) > 0.01)), 4),
                mask_coverage=round(float(np.mean(Msk_mb[mz])), 4),
                sign_acc_nz_in_mask=round(float(np.mean(np.sign(Re_mb[nz & Msk_mb]) == np.sign(Rp_mb[nz & Msk_mb]))), 4),
                sign_acc_nz_out_mask=round(float(np.mean(np.sign(Re_mb[nz & ~Msk_mb]) == np.sign(Rp_mb[nz & ~Msk_mb]))), 4),
                sign_acc_strong_in_mask=round(float(np.mean(np.sign(Re_mb[st & Msk_mb]) == np.sign(Rp_mb[st & Msk_mb]))), 4),
                sign_acc_strong_out_mask=round(float(np.mean(np.sign(Re_mb[st & ~Msk_mb]) == np.sign(Rp_mb[st & ~Msk_mb]))), 4),
                strong_reflector_retention=round(float(np.mean(Msk_mb[st])), 4),
            )
        )
    pd.DataFrame(rows_nz).to_csv(TAB_DIR / "table2b_mask_nonzero_reflector_accuracy.csv", index=False)

    # =========================================================================
    # TRACK M2: Official UH 2D Elastic Kirchhoff_PreSTM_time & SYNTHETIC_time
    # =========================================================================
    print("\n[Track M2] Official UH 2D Elastic Kirchhoff_PreSTM_time & SYNTHETIC_time stress test...")
    mx_live = (x_m >= 4000.0) & (x_m <= 13000.0)  # 361 live traces across fault core & deep reservoir!
    x_live = x_m[mx_live]
    R_live = R_true[:, mx_live].astype(np.float64)
    m_lt = (t2 >= 720.0) & (t2 <= 2540.0)
    m_lt_eval = (t2 >= 750.0) & (t2 <= 2500.0)
    j_pw = int(np.argmin(np.abs(x_live - 5000.0)))  # Single pseudo-well at x = 5000 m (quiet flank)
    mx_blind = np.ones(len(x_live), dtype=bool)
    mx_blind[max(0, j_pw - 2) : j_pw + 3] = False  # exclude +/- 50 m around pseudo-well (356 blind traces)
    m2_regions = {
        "Full_Live_4_13km": mx_blind,
        "Quiet_Flank_4_6km": mx_blind & (x_live >= 4000.0) & (x_live <= 6000.0),
        "Fault_Core_6_12km": mx_blind & (x_live >= 6000.0) & (x_live <= 12000.0),
    }

    rows_m2 = []
    m2_saved = {}
    for sname, S_raw in [("UH_SYNTHETIC_time", syn_uh_2ms[:, mx_live]), ("UH_Kirchhoff_PreSTM_time", prestm_2ms[:, mx_live])]:
        rms_u = float(np.sqrt(np.mean(S_raw[m_lt] ** 2))) + 1e-30
        S_u = (S_raw / rms_u).astype(np.float32)
        q_u = estimate_effective_q(S_u, t2, t_shallow_win=(750.0, 1400.0), t_deep_win=(1800.0, 2480.0))
        Q_u = float(q_u["Q_eff"])

        # Single pseudo-well regularized LSQ wavelet at x = 5000 m ONLY (zero blind-trace leakage!)
        # Captures UH's causal reversed-polarity wavelet & bulk delay (+12 ms SYN, +14 ms PreSTM).
        w_lsq = _estimate_lsq_wavelet_from_pseudo_well(R_live[m_lt, j_pw], S_u[m_lt, j_pw], L=61, reg=0.08)
        pk_idx = int(np.argmax(np.abs(w_lsq)))
        lag_samp_pw = pk_idx - (len(w_lsq) // 2)  # positive => wavelet peak delayed relative to t = 0
        pol = -1 if w_lsq[pk_idx] < 0.0 else +1
        pw_rec_corr = _corr(np.convolve(R_live[m_lt, j_pw], w_lsq, mode="same"), S_u[m_lt, j_pw])
        print(f"   {sname}: Q_blind={Q_u} | pw_lsq r={pw_rec_corr:.4f}, peak_lag={lag_samp_pw*2:+d} ms, pol={pol:+d}")

        R4c_u, _ = tiled_inference_4c(model_4c, pol * S_u, patch_size=128, stride=64, hann_floor=0.05, batch_size=16)
        a4c_u = float(np.sqrt(np.mean(S_u[m_lt] ** 2)) / (np.sqrt(np.mean(forward_convolve_np(R4c_u, w_target_pos)[m_lt] ** 2)) + 1e-12))
        S4c_u_geo = forward_convolve_np(R4c_u * a4c_u, w_target_pos)
        S_tgt_live = forward_convolve_np(R_live, w_target_pos)

        # Shift zero-lag U-Net prior back by pseudo-well causal bulk delay so R_prior aligns with
        # the reflectivity origin (t = 0) of w_lsq rather than its +12/+14 ms delayed trough!
        R4c_aligned = np.roll(R4c_u, -lag_samp_pw, axis=0)
        if lag_samp_pw > 0:
            R4c_aligned[-lag_samp_pw:] = 0.0
        elif lag_samp_pw < 0:
            R4c_aligned[:-lag_samp_pw] = 0.0

        w_bst = _estimate_blind_stat_wavelet(S_u, t2, t_win=(750.0, 2450.0)) * pol

        for mname, w_op, use_e4, r_prior in [
            ("UH_Input_Seismic", None, False, R4c_u),
            ("Frozen_UNet", None, False, R4c_u),
            ("Stationary_PG_E0_PseudoWellLSQ", w_lsq, False, R4c_aligned),
            ("NonStat_PG_E4_1S_PseudoWellLSQ", w_lsq, True, R4c_aligned),
            ("Stationary_PG_E0_PseudoWellLSQ_UnalignedPrior", w_lsq, False, R4c_u),
            ("Stationary_PG_E0_BlindStat", w_bst, False, R4c_u),
        ]:
            if mname == "UH_Input_Seismic":
                arr_eval = (pol * S_u).astype(np.float64)
                r_nrmse = np.nan
            elif mname == "Frozen_UNet":
                arr_eval = S4c_u_geo.astype(np.float64)
                r_nrmse = np.nan
            else:
                if use_e4:
                    Wm, _ = build_e4_onesided_wavelet_table(S_u, t2, w_op, Q_override=Q_u, one_sided=True, t_onset_ms=1500.0, t_ref_ms=1450.0, gain_balanced=True)
                else:
                    Wm, _ = build_stationary_wavelet_table(w_op, nt)
                oo = run_nonstationary_physics_guided(S_u, r_prior, a4c_u, Wm, pol, w_target_pos, solver_cfg, 0.25, seed=42)
                arr_eval = oo["S_enh_geological"].astype(np.float64)
                r_nrmse = _nrmse(oo["S_rec"][m_lt_eval], S_u[m_lt_eval])
                if sname == "UH_Kirchhoff_PreSTM_time" and mname in (
                    "Stationary_PG_E0_PseudoWellLSQ",
                    "NonStat_PG_E4_1S_PseudoWellLSQ",
                    "Stationary_PG_E0_BlindStat",
                ):
                    m2_saved[mname] = oo["S_enh_geological"].astype(np.float32)

            for rgn_name, mx_r in m2_regions.items():
                r_zero = _corr(arr_eval[m_lt_eval][:, mx_r], S_tgt_live[m_lt_eval][:, mx_r])
                r_best, lag_ms = _best_lag_corr(arr_eval[m_lt_eval][:, mx_r], S_tgt_live[m_lt_eval][:, mx_r], max_lag=12)
                ff, pp = welch(arr_eval[m_lt_eval][:, mx_r], fs=500.0, nperseg=256, nfft=512, axis=0)
                am = np.sqrt(np.mean(pp, axis=1)); mf = (ff >= 5.0) & (ff <= 115.0)
                fc = float(np.sum(ff[mf] * am[mf]) / (np.sum(am[mf]) + 1e-30))
                lat_c = _adj_corr(arr_eval[m_lt_eval][:, mx_r])
                rows_m2.append(
                    dict(
                        dataset=sname,
                        region=rgn_name,
                        method=mname,
                        Q_blind_est=round(Q_u, 1) if np.isfinite(Q_u) else 9999.0,
                        pw_lag_ms=int(lag_samp_pw * 2),
                        corr_zero_lag_vs_target=round(r_zero, 4),
                        corr_best_lag_vs_target=round(r_best, 4),
                        best_lag_ms=int(lag_ms),
                        rec_nrmse=round(r_nrmse, 4) if np.isfinite(r_nrmse) else np.nan,
                        f_centroid_hz=round(fc, 2),
                        lat_corr=round(lat_c, 4),
                    )
                )
        if sname == "UH_Kirchhoff_PreSTM_time":
            m2_saved["S_input"] = (pol * S_u).astype(np.float32)
            m2_saved["S_target"] = S_tgt_live.astype(np.float32)
            m2_saved["S_4c"] = S4c_u_geo.astype(np.float32)

    np.savez_compressed(
        OUT_DIR / "marmousi2_track_m2_prestm.npz",
        x_live_m=x_live.astype(np.float32),
        t2_ms=t2.astype(np.float32),
        **m2_saved,
    )

    df_m2 = pd.DataFrame(rows_m2)
    df_m2.to_csv(TAB_DIR / "table4_marmousi2_track_m2_uh_prestm.csv", index=False)

    # Final SHA-256 verification of all 20 protected files
    ok_post, _ = verify_protected_files_sha256(manifest_path, ROOT)
    assert ok_post == n_prot, f"Post-check SHA-256 mismatch: {ok_post}/{n_prot}"

    # Build clean summary JSON
    p12 = df_m1[(df_m1.snr_db == 12.0) & (df_m1.zone == "Full_SubSeafloor")].copy()
    p12["wavelet_mode"] = p12["wavelet_mode"].fillna("None")
    prev_elapsed = 0.0
    if args.track_m2_only and (TAB_DIR / "marmousi2_benchmark_summary.json").exists():
        prev_elapsed = float(json.loads((TAB_DIR / "marmousi2_benchmark_summary.json").read_text()).get("elapsed_total_s", 0.0))
    summary = {
        "protected_files_verified": f"{ok_post}/{n_prot}",
        "elapsed_total_s": round(prev_elapsed + (time.time() - t_start), 1) if args.track_m2_only else round(time.time() - t_start, 1),
        "elapsed_this_run_s": round(time.time() - t_start, 1),
        "track_m1_full_subseafloor_12db": p12[["regime", "wavelet_mode", "method", "refl_corr", "bb_corr", "bb_snr_db", "coh_60_95"]].to_dict(orient="records"),
        "track_m2_uh_prestm_full_live": df_m2[(df_m2.dataset == "UH_Kirchhoff_PreSTM_time") & (df_m2.region == "Full_Live_4_13km")][["method", "pw_lag_ms", "corr_zero_lag_vs_target", "corr_best_lag_vs_target", "best_lag_ms", "rec_nrmse", "f_centroid_hz"]].to_dict(orient="records"),
    }
    (TAB_DIR / "marmousi2_benchmark_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDONE in {summary['elapsed_total_s']}s | Protected SHA-256: {summary['protected_files_verified']}")


if __name__ == "__main__":
    main()
