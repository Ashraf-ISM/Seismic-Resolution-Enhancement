"""Stage 2 Research Benchmarks & Anti-Overfitting Validation Suite (E0 vs E1-E4).

STRICTLY ISOLATED RESEARCH SUITE under notebooks/audit/non_stationary_wavelet/.
NEVER modifies production Stage 4E, Stage 5 v1/v2, or Stage 6 scripts, configs,
checkpoints, or validated results. Verifies all 20 protected SHA-256 hashes.

Executes five anti-overfitting benchmark suites:
  - Suite A: Controlled stationary synthetic anti-overfitting test (Q = inf, known R_true).
  - Suite B: Controlled non-stationary constant-Q synthetic ground truth (Q = 40, 70, 100;
             causal Kolsky-Futterman dispersion ON & OFF, known R_true & S_target).
  - Suite C: Pure-noise falsification (colored F3-band noise; shallow/mid/deep HF noise gain).
  - Suite D: Task 3 real F3 design sweep (window 200/300/400 ms, overlap 50/75%,
             support 60/80/124 ms, smoothness lam_t, phase fixed/smooth/causal-Q).
  - Suite E: Real F3 4-well independent validation (OpendTect TDR & Checkshot-Drift TDR,
             including LOWO blind wavelets) + cross-inline generalization (IL 362 -> 244, 442, 722).
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.signal import butter, filtfilt, find_peaks, welch

ROOT = Path(__file__).resolve().parents[4]
for p in (
    ROOT,
    ROOT / "notebooks/stage5/scripts",
    ROOT / "notebooks/stage5/corrected_validation/scripts",
    ROOT / "notebooks/audit/wavelet_calibration/scripts",
    ROOT / "notebooks/audit/non_stationary_wavelet/scripts",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from physics_guided_model import forward_convolve_np, load_4c_checkpoint, tiled_inference_4c
from statistical_wavelet import extract_acf_wavelet, resample_wavelet_4ms_to_2ms
from wavelet_scenarios import build_target_broadband_wavelet, load_all_scenarios, load_lowo_2ms_wavelets, scale_passband_unity
from seisres.welltie import wavelet as wt_wav
from nonstationary_models import (
    apply_q_to_wavelet,
    build_E0_stationary,
    build_E1_sliding_window_stat,
    build_E2_smooth_amplitude_spectrum,
    build_E3_constant_Q,
    build_E4_hybrid_Q_regularized,
    estimate_effective_q_from_seismic,
    nonstationary_convolve_np,
    solve_nonstationary_map,
)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.1,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.1,
        "xtick.labelsize": 8.1,
        "ytick.labelsize": 8.1,
        "legend.fontsize": 7.6,
        "figure.titlesize": 11.4,
        "figure.titleweight": "bold",
        "savefig.dpi": 300,
    }
)

BASE_DIR = ROOT / "notebooks/audit/non_stationary_wavelet"
TAB_DIR = BASE_DIR / "tables"
FIG_DIR = BASE_DIR / "figures"
TAB_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _snr_db(est: np.ndarray, ref: np.ndarray) -> float:
    num = float(np.sum(ref.astype(np.float64) ** 2))
    den = float(np.sum((est.astype(np.float64) - ref.astype(np.float64)) ** 2)) + 1e-30
    return float(10.0 * np.log10(num / den))


def _nrmse(est: np.ndarray, ref: np.ndarray) -> float:
    return float(np.sqrt(np.mean((est - ref) ** 2)) / (np.sqrt(np.mean(ref**2)) + 1e-30))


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


def _band_corr(a: np.ndarray, b: np.ndarray, f_lo: float, f_hi: float, fs: float = 500.0) -> float:
    return _corr(_bandpass(a, f_lo, f_hi, fs), _bandpass(b, f_lo, f_hi, fs))


def _make_synthetic_reflectivity_2d(nt: int, nx: int, seed: int) -> np.ndarray:
    """Create realistic dipping + folded broadband geological reflectivity section (2 ms)."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, nx)
    R = np.zeros((nt, nx), dtype=np.float64)
    # 38 sparse/semi-dense dipping & gently folded horizons spanning 80..nt-80
    n_horizons = 38
    base_ts = np.linspace(55, nt - 55, n_horizons) + rng.uniform(-6, 6, size=n_horizons)
    for ih, t0 in enumerate(base_ts):
        amp = rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 1.35)
        dip = rng.uniform(-14.0, 14.0)
        fold = rng.uniform(-8.0, 8.0) * np.sin(2.0 * np.pi * x * rng.uniform(0.6, 1.6) + rng.uniform(0, 6.28))
        lat_mod = 1.0 + 0.25 * np.cos(2.0 * np.pi * x * rng.uniform(0.5, 2.0) + rng.uniform(0, 6.28))
        for j in range(nx):
            tj = int(round(t0 + dip * (x[j] - 0.5) + fold[j]))
            if 10 <= tj < nt - 10:
                R[tj, j] += amp * lat_mod[j]
    # Add realistic weak background stratigraphic reflectivity (blue-ish micro-layering)
    bg = rng.normal(0.0, 0.08, size=(nt, nx))
    bg = np.diff(bg, axis=0, prepend=bg[:1, :]) * 0.6
    R += bg
    R /= np.sqrt(np.mean(R**2)) + 1e-30
    return R.astype(np.float32)


def _generate_q_synthetic(
    R_true: np.ndarray,
    times_2ms: np.ndarray,
    w_source_2ms: np.ndarray,
    Q_true: float,
    include_dispersion: bool,
    snr_db: float,
    seed: int,
    t_ref_ms: float = 700.0,
    f_ref_hz: float = 40.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate clean & noisy synthetic seismic using exact non-stationary Q convolution."""
    nt, nx = R_true.shape
    L = len(w_source_2ms)
    W_true = np.zeros((nt, L), dtype=np.float64)
    w_src_u = scale_passband_unity(w_source_2ms, dt_ms=2.0, band_hz=(15.0, 55.0))

    if not np.isfinite(Q_true) or Q_true >= 1e5:
        W_true[:] = w_src_u[None, :]
    else:
        for i, tk in enumerate(times_2ms):
            # Physical propagation from t0 = 100 ms (surface/shallow source) downward!
            dt_prop_s = max(0.0, (tk - 100.0) / 1000.0)
            wk = apply_q_to_wavelet(
                w_src_u, dt_ms=2.0, dt_prop_s=dt_prop_s, Q=Q_true,
                f_ref_hz=f_ref_hz, include_dispersion=include_dispersion, max_gain_db=0.0,
            )
            W_true[i] = wk
        # Normalize global operator scale at t_ref_ms so seismic amplitude stays well-conditioned
        i_ref = int(np.argmin(np.abs(times_2ms - t_ref_ms)))
        w_ref = W_true[i_ref]
        f_r, Wf_r = wt_wav.spectrum(w_ref, 2.0, nfft=1024)
        mpb = (f_r >= 15.0) & (f_r <= 55.0)
        g_ref = float(np.mean(np.abs(Wf_r[mpb]))) + 1e-30
        W_true /= g_ref

    S_clean = nonstationary_convolve_np(R_true, W_true).astype(np.float64)
    # Add colored seismic-band noise (8-105 Hz) at target interior SNR
    rng = np.random.default_rng(seed + 777)
    raw_n = rng.normal(0.0, 1.0, size=(nt, nx))
    col_n = _bandpass(raw_n, 8.0, 105.0, fs=500.0)
    sl_i = slice(60, nt - 60)
    sig_rms = float(np.sqrt(np.mean(S_clean[sl_i] ** 2)))
    n_rms = float(np.sqrt(np.mean(col_n[sl_i] ** 2))) + 1e-30
    target_n_rms = sig_rms * (10.0 ** (-snr_db / 20.0))
    S_noisy = S_clean + col_n * (target_n_rms / n_rms)
    # RMS normalize to unit interior RMS (matching Stage 5 v2 convention)
    rms_s = float(np.sqrt(np.mean(S_noisy[sl_i] ** 2))) + 1e-30
    return (S_noisy / rms_s).astype(np.float32), (S_clean / rms_s).astype(np.float32), (W_true / rms_s).astype(np.float64)


def _eval_synthetic_case(
    case_name: str,
    Q_true: float,
    disp_true: bool,
    model_4c,
    inf_cfg: dict,
    solver_cfg: dict,
    w_target_pos: np.ndarray,
    w_src_base: np.ndarray,
    seed: int,
    snr_db: float = 12.0,
) -> list[dict]:
    """Run E0, E1, E2 (fixed & smooth phase), E3 (disp OFF & ON), E4 (disp OFF & ON) on one synthetic."""
    nt, nx = 720, 128  # 0..1438 ms at 2 ms, 128 traces -> exact UNet patch width!
    t2 = np.arange(nt, dtype=np.float64) * 2.0
    t_ref = 700.0

    R_true = _make_synthetic_reflectivity_2d(nt, nx, seed=seed)
    S_noisy, S_clean, W_true = _generate_q_synthetic(
        R_true, t2, w_src_base, Q_true=Q_true, include_dispersion=disp_true,
        snr_db=snr_db, seed=seed, t_ref_ms=t_ref,
    )
    # Match R_true scaling to S_noisy unit scale via exact W_true scale
    # Notice S_clean = nonstationary_convolve_np(R_true, W_true) EXACTLY!
    # So target broadband seismic in exact physical amplitude units is:
    # W_true at t_ref has unit 15-55 Hz gain -> S_target_true = W_target * (R_true / scale_factor)
    i_ref = int(np.argmin(np.abs(t2 - t_ref)))
    f_r, Wf_r = wt_wav.spectrum(W_true[i_ref], 2.0, nfft=1024)
    g_ref = float(np.mean(np.abs(Wf_r[(f_r >= 15.0) & (f_r <= 55.0)]))) + 1e-30
    R_true_phys = (R_true * g_ref).astype(np.float64)  # so W_true_unit * R_true_phys == S_clean!
    W_true_unit = W_true / g_ref
    S_target = forward_convolve_np(R_true_phys, w_target_pos).astype(np.float64)

    # Frozen 4C prior (normal polarity +1)
    R_4c_raw, _ = tiled_inference_4c(
        model_4c, S_noisy, patch_size=128, stride=64, hann_floor=0.05, batch_size=16,
    )
    sl_int = slice(80, nt - 80)
    S_4c_u = forward_convolve_np(R_4c_raw, w_target_pos)
    alpha_4c = float(
        np.sqrt(np.mean(S_noisy[sl_int] ** 2)) / (np.sqrt(np.mean(S_4c_u[sl_int] ** 2)) + 1e-12)
    )

    # Calibrated stationary base wavelet at t_ref (EXACT apples-to-apples base shared by E0, E2, E3, E4!)
    w_ref_calib = scale_passband_unity(W_true_unit[i_ref], dt_ms=2.0, band_hz=(15.0, 55.0))
    # Also compute blind mid-window statistical base for E0_BlindStat vs E1_SlidingWin comparison
    m_mid4 = (t2[::2] >= 480.0) & (t2[::2] <= 920.0)
    res_mid_stat = extract_acf_wavelet(S_noisy[::2, :][m_mid4], dt_ms=4.0, w_len=31)
    w_mid_stat_2ms, _ = resample_wavelet_4ms_to_2ms(res_mid_stat["wavelet"])
    w_mid_stat_2ms = scale_passband_unity(w_mid_stat_2ms, dt_ms=2.0, band_hz=(15.0, 55.0))

    # Build candidate operators (ALL blind to Q_true; ALL anchored models share identical w_ref_calib!)
    q_est_info = estimate_effective_q_from_seismic(
        S_noisy, t2, t_shallow_win=(250.0, 600.0), t_deep_win=(900.0, 1280.0),
    )
    Q_blind = q_est_info["Q_eff"]

    candidates = []
    # E0 (Stationary calibrated base at t_ref — exact apples-to-apples baseline for E2, E3, E4!)
    W_e0, _ = build_E0_stationary(w_ref_calib, nt)
    candidates.append(("E0_Stationary", W_e0))
    # E0_BlindStat (Stationary blind statistical baseline for fair comparison with unanchored E1)
    W_e0s, _ = build_E0_stationary(w_mid_stat_2ms, nt)
    candidates.append(("E0_BlindStat", W_e0s))
    # E1 (Unanchored sliding-window statistical ACF, 300 ms, 75% overlap)
    W_e1, _ = build_E1_sliding_window_stat(S_noisy, t2, polarity_sign=+1, win_len_ms=300.0, overlap_frac=0.75, support_ms=120.0)
    candidates.append(("E1_SlidingWin300", W_e1))
    # E2 (Smooth amplitude spectrum anchored to w_ref_calib, fixed phase vs smooth bounded phase)
    W_e2f, _ = build_E2_smooth_amplitude_spectrum(
        S_noisy, t2, w_ref_calib, polarity_sign=+1, win_len_ms=300.0, overlap_frac=0.75,
        lam_t=2.0, lam_f=2.0, phase_mode="fixed", gain_balanced=False, t_ref_ms=t_ref,
    )
    candidates.append(("E2_SmoothAmp_FixedPh", W_e2f))
    W_e2p, _ = build_E2_smooth_amplitude_spectrum(
        S_noisy, t2, w_ref_calib, polarity_sign=+1, win_len_ms=300.0, overlap_frac=0.75,
        lam_t=2.0, lam_f=2.0, phase_mode="smooth_bounded", smooth_phase_max_deg=15.0, gain_balanced=False, t_ref_ms=t_ref,
    )
    candidates.append(("E2_SmoothAmp_SmoothPh", W_e2p))
    # E3 (Constant-Q zero-phase vs causal Kolsky-Futterman anchored to w_ref_calib)
    W_e3z, _ = build_E3_constant_Q(S_noisy, t2, w_ref_calib, Q_override=Q_blind, t_ref_ms=t_ref, include_dispersion=False, gain_balanced=False)
    candidates.append(("E3_ConstQ_ZeroPh", W_e3z))
    W_e3c, _ = build_E3_constant_Q(S_noisy, t2, w_ref_calib, Q_override=Q_blind, t_ref_ms=t_ref, include_dispersion=True, gain_balanced=False)
    candidates.append(("E3_ConstQ_CausalKF", W_e3c))
    # E4 (Hybrid Q-Regularized fixed-phase vs causal Kolsky-Futterman anchored to w_ref_calib)
    W_e4f, _ = build_E4_hybrid_Q_regularized(
        S_noisy, t2, w_ref_calib, Q_override=Q_blind, t_ref_ms=t_ref,
        include_dispersion=False, gain_balanced=False, win_len_ms=300.0, overlap_frac=0.75, lam_Q=1.5, lam_t=4.0, lam_f=3.0,
    )
    candidates.append(("E4_HybridQ_FixedPh", W_e4f))
    W_e4c, _ = build_E4_hybrid_Q_regularized(
        S_noisy, t2, w_ref_calib, Q_override=Q_blind, t_ref_ms=t_ref,
        include_dispersion=True, gain_balanced=False, win_len_ms=300.0, overlap_frac=0.75, lam_Q=1.5, lam_t=4.0, lam_f=3.0,
    )
    candidates.append(("E4_HybridQ_CausalKF", W_e4c))

    zones = [
        ("Shallow (160-480 ms)", (t2 >= 160.0) & (t2 <= 480.0)),
        ("Mid (480-920 ms)", (t2 >= 480.0) & (t2 <= 920.0)),
        ("Deep (920-1320 ms)", (t2 >= 920.0) & (t2 <= 1320.0)),
        ("Full (160-1320 ms)", (t2 >= 160.0) & (t2 <= 1320.0)),
    ]

    rows = []
    for mname, W_cand in candidates:
        res = solve_nonstationary_map(
            S_noisy, R_4c_raw, alpha_4c, W_cand, polarity_sign=+1,
            w_target_pos=w_target_pos, solver_cfg=solver_cfg, lam_tvt=0.25, seed=42,
        )
        R_est = res["R_est"].astype(np.float64)
        S_enh = res["S_enh"].astype(np.float64)
        S_rec = res["S_rec"].astype(np.float64)

        for zname, mz in zones:
            # Wavelet recovery correlation vs W_true_unit inside zone
            w_corrs = [_corr(W_cand[k], W_true_unit[k]) for k in np.flatnonzero(mz)[::8]]
            rows.append(
                dict(
                    case=case_name,
                    seed=seed,
                    Q_true=Q_true if np.isfinite(Q_true) else 9999.0,
                    disp_true=disp_true,
                    Q_blind_est=Q_blind if np.isfinite(Q_blind) else 9999.0,
                    method=mname,
                    zone=zname,
                    refl_corr=round(_corr(R_est[mz], R_true_phys[mz]), 4),
                    refl_nrmse=round(_nrmse(R_est[mz], R_true_phys[mz]), 4),
                    refl_snr_db=round(_snr_db(R_est[mz], R_true_phys[mz]), 2),
                    bb_corr=round(_corr(S_enh[mz], S_target[mz]), 4),
                    bb_snr_db=round(_snr_db(S_enh[mz], S_target[mz]), 2),
                    bb_coh_60_95=round(_band_corr(S_enh[mz], S_target[mz], 60.0, 95.0), 4),
                    rec_nrmse=round(_nrmse(S_rec[mz], S_noisy[mz]), 4),
                    clean_rec_snr_db=round(_snr_db(S_rec[mz], S_clean[mz]), 2),
                    wav_corr_vs_true=round(float(np.mean(w_corrs)), 4),
                    elapsed_s=res["elapsed_s"],
                )
            )
    return rows


def main() -> None:
    t_start = time.time()
    print("=== STAGE 2 RESEARCH BENCHMARKS (E0 vs E1-E4, ISOLATED & READ-ONLY) ===")

    # 1. Pre-check SHA-256 of all 20 protected project files
    prot_path = ROOT / "notebooks/stage6_synthetic_validation/manifests/protected_files_sha256_before.json"
    prot_hashes = json.loads(prot_path.read_text())
    n_pre = sum(1 for p, h in prot_hashes.items() if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h)
    assert n_pre == len(prot_hashes), f"Pre-check SHA-256 mismatch: {n_pre}/{len(prot_hashes)}"

    cfg5 = yaml.safe_load((ROOT / "notebooks/stage5/config/stage5_config.yaml").read_text())
    inf_cfg = cfg5["inference_4c"]
    solver_cfg = cfg5["physics_guided_solver"]
    model_4c, _ = load_4c_checkpoint(
        ROOT / cfg5["paths"]["checkpoint_4c"],
        expected_sha256=cfg5["paths"]["checkpoint_4c_expected_sha256"],
    )
    w_target_pos, _ = build_target_broadband_wavelet()
    scenarios = {sc.scenario_id: sc for sc in load_all_scenarios(ROOT)}
    lowo_wavs = load_lowo_2ms_wavelets(ROOT)

    # Load F3 IL 362 data & prior
    v2_out = ROOT / "notebooks/stage5/corrected_validation/outputs"
    axes_npz = np.load(v2_out / "baseline/il362_axes_v2.npz")
    t2_f3 = axes_npz["times_2ms_ms"].astype(np.float64)
    xl_f3 = axes_npz["crosslines"].astype(np.int64)
    alpha_4c_f3 = float(axes_npz["alpha_4c"])
    S_obs_362 = np.load(v2_out / "baseline/il362_original_seismic_2ms_unclipped_norm.npy").astype(np.float32)
    nt_f3, nx_f3 = S_obs_362.shape
    R_4c_362_neg = (np.load(v2_out / "baseline/il362_baseline_4c_aligned_R_est.npy").astype(np.float32) / alpha_4c_f3)

    # Source wavelet for synthetic tests: clean 42 Hz Ricker at 2 ms (length 61)
    w_src_syn = wt_wav.ricker(42.0, dt_ms=2.0, length=61)

    # =========================================================================
    # SUITE A & B: Controlled Stationary (Q=inf) & Non-Stationary Constant-Q Synthetics
    # =========================================================================
    print("[Suite A & B] Running controlled stationary & constant-Q synthetic ground-truth benchmarks...")
    syn_rows = []
    # Suite A: 3 independent stationary models (Q = inf)
    for sd in [801, 802, 803]:
        syn_rows.extend(
            _eval_synthetic_case("Stationary_Qinf", float("inf"), False, model_4c, inf_cfg, solver_cfg, w_target_pos, w_src_syn, seed=sd, snr_db=12.0)
        )
    # Suite B: Non-stationary constant-Q models across Q = 100, 70, 40 (causal KF dispersion ON) + Q = 70 (zero-phase amplitude-only Q)
    for qv, disp_flag, cname, seeds in [
        (100.0, True, "ConstQ_100_Causal", [811, 812]),
        (70.0, True, "ConstQ_70_Causal", [821, 822]),
        (40.0, True, "ConstQ_40_Causal", [831, 832]),
        (70.0, False, "ConstQ_70_AmpOnly", [841, 842]),
    ]:
        for sd in seeds:
            syn_rows.extend(
                _eval_synthetic_case(cname, qv, disp_flag, model_4c, inf_cfg, solver_cfg, w_target_pos, w_src_syn, seed=sd, snr_db=12.0)
            )
    df_syn = pd.DataFrame(syn_rows)
    df_syn.to_csv(TAB_DIR / "table1_synthetic_stationary_and_Q_benchmarks.csv", index=False)

    # =========================================================================
    # SUITE C: Pure-Noise Falsification (100% Colored Noise, Shallow/Mid/Deep)
    # =========================================================================
    print("[Suite C] Running pure-noise falsification across E0-E4...")
    rng_n = np.random.default_rng(42)
    noise_raw = rng_n.normal(0.0, 1.0, size=(nt_f3, 128))
    noise_col = _bandpass(noise_raw, 10.0, 90.0, fs=500.0)
    sl_f3 = (t2_f3 >= 200.0) & (t2_f3 <= 1640.0)
    noise_col = (noise_col / (np.sqrt(np.mean(noise_col[sl_f3] ** 2)) + 1e-30)).astype(np.float32)
    R_4c_noise_neg, _ = tiled_inference_4c(model_4c, -noise_col, patch_size=128, stride=64, hann_floor=0.05, batch_size=16)

    # Build F3 IL 362 candidate wavelets (using PG-Well base for E0/E2/E3/E4 and blind stat for E1)
    w_s1_base = scenarios["S1"].w_op_passband
    w_s2_base = scenarios["S2"].w_op_passband
    W_f3_E0_s1, meta_e0_s1 = build_E0_stationary(w_s1_base, nt_f3)
    W_f3_E0_s2, meta_e0_s2 = build_E0_stationary(w_s2_base, nt_f3)
    W_f3_E1, meta_e1 = build_E1_sliding_window_stat(S_obs_362, t2_f3, polarity_sign=-1, win_len_ms=300.0, overlap_frac=0.75, support_ms=120.0)
    W_f3_E2_s1, meta_e2_s1 = build_E2_smooth_amplitude_spectrum(S_obs_362, t2_f3, w_s1_base, polarity_sign=-1, win_len_ms=300.0, overlap_frac=0.75, lam_t=2.0, lam_f=2.0, phase_mode="fixed")
    W_f3_E2_s2, meta_e2_s2 = build_E2_smooth_amplitude_spectrum(S_obs_362, t2_f3, w_s2_base, polarity_sign=-1, win_len_ms=300.0, overlap_frac=0.75, lam_t=2.0, lam_f=2.0, phase_mode="fixed")
    W_f3_E3z_s1, meta_e3z_s1 = build_E3_constant_Q(S_obs_362, t2_f3, w_s1_base, include_dispersion=False)
    W_f3_E3c_s1, meta_e3c_s1 = build_E3_constant_Q(S_obs_362, t2_f3, w_s1_base, include_dispersion=True)
    W_f3_E3z_s2, meta_e3z_s2 = build_E3_constant_Q(S_obs_362, t2_f3, w_s2_base, include_dispersion=False)
    W_f3_E4f_s1, meta_e4f_s1 = build_E4_hybrid_Q_regularized(S_obs_362, t2_f3, w_s1_base, include_dispersion=False, win_len_ms=350.0, overlap_frac=0.75, lam_Q=1.5, lam_t=4.0, lam_f=3.0)
    W_f3_E4c_s1, meta_e4c_s1 = build_E4_hybrid_Q_regularized(S_obs_362, t2_f3, w_s1_base, include_dispersion=True, win_len_ms=350.0, overlap_frac=0.75, lam_Q=1.5, lam_t=4.0, lam_f=3.0)
    W_f3_E4f_s2, meta_e4f_s2 = build_E4_hybrid_Q_regularized(S_obs_362, t2_f3, w_s2_base, include_dispersion=False, win_len_ms=350.0, overlap_frac=0.75, lam_Q=1.5, lam_t=4.0, lam_f=3.0)

    noise_models = [
        ("E0_PGWell", W_f3_E0_s1),
        ("E0_PGStat", W_f3_E0_s2),
        ("E1_Sliding300", W_f3_E1),
        ("E2_SmoothAmp_Well", W_f3_E2_s1),
        ("E2_SmoothAmp_Stat", W_f3_E2_s2),
        ("E3_ConstQ_ZeroPh", W_f3_E3z_s1),
        ("E3_ConstQ_CausalKF", W_f3_E3c_s1),
        ("E4_HybridQ_FixedPh", W_f3_E4f_s1),
        ("E4_HybridQ_CausalKF", W_f3_E4c_s1),
        ("E4_HybridQ_Stat", W_f3_E4f_s2),
    ]
    noise_zones = [
        ("Shallow (200-600 ms)", (t2_f3 >= 200.0) & (t2_f3 <= 600.0)),
        ("Mid (600-1300 ms)", (t2_f3 >= 600.0) & (t2_f3 <= 1300.0)),
        ("Deep (1300-1640 ms)", (t2_f3 >= 1300.0) & (t2_f3 <= 1640.0)),
        ("Full (200-1640 ms)", (t2_f3 >= 200.0) & (t2_f3 <= 1640.0)),
    ]
    rows_noise = []
    for mname, W_m in noise_models:
        out_n = solve_nonstationary_map(
            noise_col, R_4c_noise_neg, alpha_4c_f3, W_m, polarity_sign=-1,
            w_target_pos=w_target_pos, solver_cfg=solver_cfg, lam_tvt=0.25, seed=42,
        )
        S_n_enh = out_n["S_enh"].astype(np.float64)
        R_n_est = out_n["R_est"].astype(np.float64)
        for zname, mz in noise_zones:
            # 60-100 Hz RMS gain vs input pure noise
            in_hf = float(np.sqrt(np.mean(_bandpass(noise_col[mz], 60.0, 100.0) ** 2))) + 1e-30
            out_hf = float(np.sqrt(np.mean(_bandpass(S_n_enh[mz], 60.0, 100.0) ** 2)))
            in_rms = float(np.sqrt(np.mean(noise_col[mz] ** 2))) + 1e-30
            out_rms = float(np.sqrt(np.mean(S_n_enh[mz] ** 2)))
            # False peaks (> 1.5 input RMS) per trace
            n_fp = np.mean([len(find_peaks(np.abs(S_n_enh[mz, j]), height=1.5)[0]) for j in range(S_n_enh.shape[1])])
            rows_noise.append(
                dict(
                    method=mname,
                    zone=zname,
                    total_rms_gain=round(out_rms / in_rms, 4),
                    hf_60_100hz_gain=round(out_hf / in_hf, 4),
                    R_est_rms=round(float(np.sqrt(np.mean(R_n_est[mz] ** 2))), 4),
                    false_peaks_gt1p5_per_tr=round(float(n_fp), 3),
                )
            )
    df_noise = pd.DataFrame(rows_noise)
    df_noise.to_csv(TAB_DIR / "table2_pure_noise_falsification.csv", index=False)

    # =========================================================================
    # SUITE D: Task 3 Design Parameter Sweep on Real F3 IL 362 Representative Corridors
    # =========================================================================
    print("[Suite D] Running Task 3 hyperparameter design sweep on F3 IL 362...")
    # Representative corridor spanning F02-1 clinoforms (XL 300..380) + deep salt dome (XL 800..880) = 162 traces
    idx_corr = np.concatenate([np.arange(0, 81), np.arange(500, 581)])
    S_cor = S_obs_362[:, idx_corr]
    R4c_cor = R_4c_362_neg[:, idx_corr]
    m_sh = (t2_f3 >= 200.0) & (t2_f3 <= 600.0)
    m_md = (t2_f3 >= 600.0) & (t2_f3 <= 1300.0)
    m_dp = (t2_f3 >= 1300.0) & (t2_f3 <= 1640.0)
    m_fl = (t2_f3 >= 200.0) & (t2_f3 <= 1640.0)

    # Load F02-1 OpendTect TDR well reflectivity for local well-tie check on XL 336 (index 36 in S_cor!)
    z_f021 = np.load(ROOT / "notebooks/audit/wavelet_calibration/synthetics/F02_1_synthetics_opendtect_wlt.npz")
    tw_4 = z_f021["times_ms"].astype(np.float64)
    r0_f021 = z_f021["reflectivity_zero_filled"].astype(np.float64)
    val_f021 = z_f021["valid_mask"].astype(bool)
    w_tgt_4ms = w_target_pos[::2]
    syn_f021_bb = np.convolve(r0_f021, w_tgt_4ms, mode="same")
    m_w_f021 = val_f021 & (tw_4 >= 600.0) & (tw_4 <= 1300.0)

    def _eval_corridor(tag: str, family: str, W_m: np.ndarray, extra: dict) -> dict:
        out = solve_nonstationary_map(
            S_cor, R4c_cor, alpha_4c_f3, W_m, polarity_sign=-1,
            w_target_pos=w_target_pos, solver_cfg=solver_cfg, lam_tvt=0.25, seed=42,
        )
        res_arr = out["S_res"].astype(np.float64)
        R_e = out["R_est"].astype(np.float64)
        S_e_geo = out["S_enh_geological"].astype(np.float64)
        # Wavelet temporal smoothness metric: mean ||dW/dt||_2 / ||W||_2
        dw_dt = float(np.sqrt(np.mean(np.diff(W_m[m_fl], axis=0) ** 2)) / (np.sqrt(np.mean(W_m[m_fl] ** 2)) + 1e-30))
        # F02-1 well tie at XL 336 (index 36) decimated to native 4 ms
        tr_4ms = S_e_geo[::2, 36]
        r_f021 = _corr(tr_4ms[m_w_f021], syn_f021_bb[m_w_f021])
        # Deep 60-100 Hz energy fraction of enhanced seismic (checks deep noise blow-up!)
        deep_hf_rat = float(np.sqrt(np.mean(_bandpass(out["S_enh"][m_dp], 60.0, 100.0) ** 2)) / (np.sqrt(np.mean(out["S_enh"][m_dp] ** 2)) + 1e-30))
        row = dict(
            config_tag=tag,
            family=family,
            nrmse_shallow=round(_nrmse(out["S_rec"][m_sh], S_cor[m_sh]), 4),
            nrmse_mid=round(_nrmse(out["S_rec"][m_md], S_cor[m_md]), 4),
            nrmse_deep=round(_nrmse(out["S_rec"][m_dp], S_cor[m_dp]), 4),
            nrmse_full=round(_nrmse(out["S_rec"][m_fl], S_cor[m_fl]), 4),
            res_lat_corr_deep=round(_adj_corr(res_arr[m_dp, :81]), 4),
            R_lat_corr_deep=round(_adj_corr(R_e[m_dp, :81]), 4),
            R_rms_deep=round(float(np.sqrt(np.mean(R_e[m_dp] ** 2))), 4),
            deep_enh_hf_ratio=round(deep_hf_rat, 4),
            f021_well_r=round(r_f021, 4),
            wav_dt_roughness=round(dw_dt, 5),
            elapsed_s=out["elapsed_s"],
        )
        row.update(extra)
        return row

    rows_grid = []
    # Baselines
    rows_grid.append(_eval_corridor("E0_PGWell_120ms", "E0", W_f3_E0_s1, dict(win_ms=0, overlap=0.0, support_ms=120, lam_t=999.0, phase="fixed")))
    rows_grid.append(_eval_corridor("E0_PGStat_120ms", "E0", W_f3_E0_s2, dict(win_ms=0, overlap=0.0, support_ms=120, lam_t=999.0, phase="fixed")))

    # Sweep E1: Window lengths (200, 300, 400 ms) x Overlap (50%, 75%) x Support (60, 80, 124 ms)
    for wms in [200, 300, 400]:
        for ov in [0.50, 0.75]:
            for sup in [60, 80, 124]:
                if ov == 0.50 and sup in (60, 80) and wms != 300:
                    continue  # focused orthogonal design keeping sweep fast & balanced
                W_g, _ = build_E1_sliding_window_stat(S_obs_362, t2_f3, polarity_sign=-1, win_len_ms=float(wms), overlap_frac=ov, support_ms=float(sup))
                rows_grid.append(_eval_corridor(f"E1_w{wms}_ov{int(ov*100)}_L{sup}", "E1", W_g, dict(win_ms=wms, overlap=ov, support_ms=sup, lam_t=0.0, phase="fixed")))

    # Sweep E2: Smoothness lam_t (0.0, 0.1, 1.0, 4.0, 10.0) & phase mode (fixed vs smooth_bounded)
    for lt in [0.0, 0.1, 1.0, 4.0, 10.0]:
        W_g, _ = build_E2_smooth_amplitude_spectrum(S_obs_362, t2_f3, w_s1_base, polarity_sign=-1, win_len_ms=300.0, overlap_frac=0.75, lam_t=lt, lam_f=2.0, phase_mode="fixed")
        rows_grid.append(_eval_corridor(f"E2_Well_lt{lt}_fixed", "E2", W_g, dict(win_ms=300, overlap=0.75, support_ms=120, lam_t=lt, phase="fixed")))
    W_g_sp, _ = build_E2_smooth_amplitude_spectrum(S_obs_362, t2_f3, w_s1_base, polarity_sign=-1, win_len_ms=300.0, overlap_frac=0.75, lam_t=4.0, lam_f=2.0, phase_mode="smooth_bounded", smooth_phase_max_deg=15.0)
    rows_grid.append(_eval_corridor("E2_Well_lt4_smoothPh15", "E2", W_g_sp, dict(win_ms=300, overlap=0.75, support_ms=120, lam_t=4.0, phase="smooth_15deg")))

    # E3 & E4 variants (Zero/Fixed phase vs Causal Kolsky-Futterman dispersion, PG-Well & PG-Stat)
    for tag, fam, W_m, ph in [
        ("E3_Well_Q_ZeroPh", "E3", W_f3_E3z_s1, "fixed"),
        ("E3_Well_Q_CausalKF", "E3", W_f3_E3c_s1, "causal_Q"),
        ("E3_Stat_Q_ZeroPh", "E3", W_f3_E3z_s2, "fixed"),
        ("E4_Well_HybQ_FixedPh", "E4", W_f3_E4f_s1, "fixed"),
        ("E4_Well_HybQ_CausalKF", "E4", W_f3_E4c_s1, "causal_Q"),
        ("E4_Stat_HybQ_FixedPh", "E4", W_f3_E4f_s2, "fixed"),
    ]:
        rows_grid.append(_eval_corridor(tag, fam, W_m, dict(win_ms=350, overlap=0.75, support_ms=120, lam_t=4.0, phase=ph)))

    df_grid = pd.DataFrame(rows_grid)
    df_grid.to_csv(TAB_DIR / "table3_f3_task3_parameter_design_grid.csv", index=False)

    # =========================================================================
    # SUITE E: Real F3 Four-Well Independent Validation (OpendTect + CS-Drift + LOWO)
    #          AND Cross-Inline Generalization (IL 362 wavelets -> IL 244, 442, 722)
    # =========================================================================
    print("[Suite E] Running 4-well independent validation (with LOWO) & cross-inline generalization...")
    wells_meta = [
        ("F02-1", 362, 336),
        ("F03-2", 722, 848),
        ("F03-4", 442, 1007),
        ("F06-1", 244, 387),
    ]
    tr_dir = ROOT / "notebooks/stage6_final/outputs/transects_survey_wide"
    syn_dir = ROOT / "notebooks/audit/wavelet_calibration/synthetics"

    rows_wells = []
    rows_xil = []

    for well, il_num, xl_well in wells_meta:
        z_tr = np.load(tr_dir / f"il{il_num}_v2_3d_transect.npz")
        xl_pres = z_tr["xl_present"].astype(np.int64)
        orig_full = z_tr["Orig"].astype(np.float32)
        j_well = int(np.argmin(np.abs(xl_pres - xl_well)))
        j0 = max(0, min(j_well - 64, orig_full.shape[1] - 128))
        j1 = j0 + 128
        j_loc = j_well - j0
        S_w_cor = orig_full[:, j0:j1]
        R4c_w_neg, _ = tiled_inference_4c(model_4c, -S_w_cor, patch_size=128, stride=64, hann_floor=0.05, batch_size=16)

        # Build strictly blind LOWO base wavelet for this held-out well
        w_lowo_base = lowo_wavs[well]
        # Cross-inline frozen wavelets estimated ONLY on IL 362 (testing zero-recalibration transfer!)
        # PLUS locally estimated on this inline (to separate transfer vs local adaptation!)
        W_e0_lowo, _ = build_E0_stationary(w_lowo_base, nt_f3)
        W_e2_lowo_xil, _ = build_E2_smooth_amplitude_spectrum(S_obs_362, t2_f3, w_lowo_base, polarity_sign=-1, win_len_ms=300.0, overlap_frac=0.75, lam_t=4.0, lam_f=2.0, phase_mode="fixed")
        W_e3z_lowo_xil, _ = build_E3_constant_Q(S_obs_362, t2_f3, w_lowo_base, include_dispersion=False)
        W_e3c_lowo_xil, _ = build_E3_constant_Q(S_obs_362, t2_f3, w_lowo_base, include_dispersion=True)
        W_e4f_lowo_xil, _ = build_E4_hybrid_Q_regularized(S_obs_362, t2_f3, w_lowo_base, include_dispersion=False, win_len_ms=350.0, overlap_frac=0.75, lam_Q=1.5, lam_t=4.0, lam_f=3.0)
        W_e4c_lowo_xil, _ = build_E4_hybrid_Q_regularized(S_obs_362, t2_f3, w_lowo_base, include_dispersion=True, win_len_ms=350.0, overlap_frac=0.75, lam_Q=1.5, lam_t=4.0, lam_f=3.0)
        # Local inline-adapted E4 (blind to well!)
        W_e4f_lowo_loc, _ = build_E4_hybrid_Q_regularized(orig_full, t2_f3, w_lowo_base, include_dispersion=False, win_len_ms=350.0, overlap_frac=0.75, lam_Q=1.5, lam_t=4.0, lam_f=3.0)
        W_e4c_lowo_loc, _ = build_E4_hybrid_Q_regularized(orig_full, t2_f3, w_lowo_base, include_dispersion=True, win_len_ms=350.0, overlap_frac=0.75, lam_Q=1.5, lam_t=4.0, lam_f=3.0)
        W_e4f_stat_loc, _ = build_E4_hybrid_Q_regularized(orig_full, t2_f3, w_s2_base, include_dispersion=False, win_len_ms=350.0, overlap_frac=0.75, lam_Q=1.5, lam_t=4.0, lam_f=3.0)

        eval_list = [
            ("E0_LOWO_Stationary", W_e0_lowo, "global"),
            ("E0_Stat_Stationary", W_f3_E0_s2, "global"),
            ("E1_Sliding300_IL362", W_f3_E1, "xil_from_362"),
            ("E2_LOWO_SmoothAmp_IL362", W_e2_lowo_xil, "xil_from_362"),
            ("E3_LOWO_ConstQ_ZeroPh_IL362", W_e3z_lowo_xil, "xil_from_362"),
            ("E3_LOWO_ConstQ_CausalKF_IL362", W_e3c_lowo_xil, "xil_from_362"),
            ("E4_LOWO_HybridQ_FixedPh_IL362", W_e4f_lowo_xil, "xil_from_362"),
            ("E4_LOWO_HybridQ_CausalKF_IL362", W_e4c_lowo_xil, "xil_from_362"),
            ("E4_LOWO_HybridQ_FixedPh_LocalIL", W_e4f_lowo_loc, "local_inline"),
            ("E4_LOWO_HybridQ_CausalKF_LocalIL", W_e4c_lowo_loc, "local_inline"),
            ("E4_Stat_HybridQ_FixedPh_LocalIL", W_e4f_stat_loc, "local_inline"),
        ]

        # Load well synthetics for both TDRs
        wtag = well.replace("-", "_")
        well_tdrs = {}
        for tdr in ["opendtect_wlt", "checkshot_sonic_drift"]:
            zw = np.load(syn_dir / f"{wtag}_synthetics_{tdr}.npz")
            tw4 = zw["times_ms"].astype(np.float64)
            r0 = zw["reflectivity_zero_filled"].astype(np.float64)
            vm = zw["valid_mask"].astype(bool)
            syn_bb = np.convolve(r0, w_tgt_4ms, mode="same")
            well_tdrs[tdr] = (tw4, syn_bb, vm)

        for mname, W_m, xmode in eval_list:
            out = solve_nonstationary_map(
                S_w_cor, R4c_w_neg, alpha_4c_f3, W_m, polarity_sign=-1,
                w_target_pos=w_target_pos, solver_cfg=solver_cfg, lam_tvt=0.25, seed=42,
            )
            # Cross-inline residual & stability metrics
            res_w = out["S_res"].astype(np.float64)
            rows_xil.append(
                dict(
                    well=well,
                    inline=il_num,
                    method=mname,
                    transfer_mode=xmode,
                    nrmse_shallow=round(_nrmse(out["S_rec"][m_sh], S_w_cor[m_sh]), 4),
                    nrmse_mid=round(_nrmse(out["S_rec"][m_md], S_w_cor[m_md]), 4),
                    nrmse_deep=round(_nrmse(out["S_rec"][m_dp], S_w_cor[m_dp]), 4),
                    nrmse_full=round(_nrmse(out["S_rec"][m_fl], S_w_cor[m_fl]), 4),
                    res_lat_corr_deep=round(_adj_corr(res_w[m_dp]), 4),
                    R_lat_corr_deep=round(_adj_corr(out["R_est"][m_dp]), 4),
                )
            )

            # Well ties (600-1300 ms broadband + 60-95 Hz band coherence)
            tr_geo_4 = out["S_enh_geological"][::2, j_loc].astype(np.float64)
            for tdr, (tw4, syn_bb, vm) in well_tdrs.items():
                mw = vm & (tw4 >= 600.0) & (tw4 <= 1300.0)
                r_bb = _corr(tr_geo_4[mw], syn_bb[mw])
                # Band-specific coherence on full 600-1300 ms trace masked to valid samples
                r_10_35 = _corr(_bandpass(tr_geo_4, 10.0, 35.0, fs=250.0)[mw], _bandpass(syn_bb, 10.0, 35.0, fs=250.0)[mw])
                r_35_60 = _corr(_bandpass(tr_geo_4, 35.0, 60.0, fs=250.0)[mw], _bandpass(syn_bb, 35.0, 60.0, fs=250.0)[mw])
                r_60_95 = _corr(_bandpass(tr_geo_4, 60.0, 95.0, fs=250.0)[mw], _bandpass(syn_bb, 60.0, 95.0, fs=250.0)[mw])
                rows_wells.append(
                    dict(
                        well=well,
                        inline=il_num,
                        tdr=tdr,
                        method=mname,
                        transfer_mode=xmode,
                        corr_bb_600_1300=round(r_bb, 4),
                        coh_10_35=round(r_10_35, 4),
                        coh_35_60=round(r_35_60, 4),
                        coh_60_95=round(r_60_95, 4),
                    )
                )

    df_wells = pd.DataFrame(rows_wells)
    df_xil = pd.DataFrame(rows_xil)
    df_wells.to_csv(TAB_DIR / "table4_f3_fourwell_lowo_validation.csv", index=False)
    df_xil.to_csv(TAB_DIR / "table5_f3_crossinline_generalization.csv", index=False)

    # Create clean 4-well aggregated comparison table
    df_well_agg = (
        df_wells.groupby(["tdr", "method", "transfer_mode"], as_index=False)[
            ["corr_bb_600_1300", "coh_10_35", "coh_35_60", "coh_60_95"]
        ]
        .mean()
        .round(4)
    )
    df_well_agg.to_csv(TAB_DIR / "table6_f3_fourwell_summary_by_method.csv", index=False)

    # =========================================================================
    # DIAGNOSTIC FIGURES (5 Publication-Quality 300-DPI Stage 2 Figures)
    # =========================================================================
    print("[Figures] Generating 5 diagnostic figures...")

    # --- FIG 01: Synthetic Stationary Anti-Overfitting vs Non-Stationary Constant-Q ---
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 8.8), constrained_layout=True)
    m_order = [
        ("E0_Stationary", "E0 Stationary", "#333333"),
        ("E1_SlidingWin300", "E1 Sliding-300", "#7570b3"),
        ("E2_SmoothAmp_FixedPh", "E2 SmoothAmp", "#1b9e77"),
        ("E3_ConstQ_ZeroPh", "E3 Q (ZeroPh)", "#e6ab02"),
        ("E3_ConstQ_CausalKF", "E3 Q (CausalKF)", "#d95f02"),
        ("E4_HybridQ_FixedPh", "E4 HybridQ (FixPh)", "#377eb8"),
        ("E4_HybridQ_CausalKF", "E4 HybridQ (Causal)", "#003388"),
    ]
    cases_plot = [
        ("Stationary_Qinf", "Stationary\n(Q = ∞)"),
        ("ConstQ_100_Causal", "Mild Q\n(Q = 100)"),
        ("ConstQ_70_Causal", "F3-Like Q\n(Q = 70)"),
        ("ConstQ_40_Causal", "Strong Q\n(Q = 40)"),
        ("ConstQ_70_AmpOnly", "Zero-Ph Q\n(Q = 70)"),
    ]
    xc = np.arange(len(cases_plot))
    bw = 0.115

    # A. Deep-zone Reflectivity r
    ax = axes[0, 0]
    sub_dp = df_syn[df_syn.zone == "Deep (920-1320 ms)"]
    for idx_m, (mk, ml, col) in enumerate(m_order):
        vals = [float(sub_dp[(sub_dp.case == c) & (sub_dp.method == mk)]["refl_corr"].mean()) for c, _ in cases_plot]
        ax.bar(xc + (idx_m - 3) * bw, vals, width=bw, color=col, label=ml)
    ax.set_xticks(xc); ax.set_xticklabels([lbl for _, lbl in cases_plot])
    ax.set_ylabel("Deep Reflectivity Correlation r (↑)")
    ax.set_title("A. Deep-Zone (920–1320 ms) Reflectivity Recovery")
    ax.set_ylim(0.18, 0.88); ax.grid(True, axis="y", alpha=0.3); ax.legend(loc="upper right", ncol=2, fontsize=6.8)

    # B. Deep-zone Broadband Seismic SNR (dB)
    ax = axes[0, 1]
    for idx_m, (mk, ml, col) in enumerate(m_order):
        vals = [float(sub_dp[(sub_dp.case == c) & (sub_dp.method == mk)]["bb_snr_db"].mean()) for c, _ in cases_plot]
        ax.bar(xc + (idx_m - 3) * bw, vals, width=bw, color=col, label=ml)
    ax.set_xticks(xc); ax.set_xticklabels([lbl for _, lbl in cases_plot])
    ax.set_ylabel("Deep Broadband Target SNR (dB, ↑)")
    ax.set_title("B. Deep-Zone Broadband Seismic SNR vs. Clean Target")
    ax.grid(True, axis="y", alpha=0.3)

    # C. Full-section Reflectivity SNR (dB) — Anti-overfitting check on Stationary Q=inf!
    ax = axes[1, 0]
    sub_fl = df_syn[df_syn.zone == "Full (160-1320 ms)"]
    for idx_m, (mk, ml, col) in enumerate(m_order):
        vals = [float(sub_fl[(sub_fl.case == c) & (sub_fl.method == mk)]["refl_snr_db"].mean()) for c, _ in cases_plot]
        ax.bar(xc + (idx_m - 3) * bw, vals, width=bw, color=col, label=ml)
    ax.set_xticks(xc); ax.set_xticklabels([lbl for _, lbl in cases_plot])
    ax.set_ylabel("Full-Section Reflectivity SNR (dB, ↑)")
    ax.set_title("C. Full-Section Reflectivity SNR (Includes Stationary Anti-Overfit Test)")
    ax.grid(True, axis="y", alpha=0.3)

    # D. Wavelet Accuracy (Mean Corr vs True Time-Varying Wavelet W_true(t))
    ax = axes[1, 1]
    for idx_m, (mk, ml, col) in enumerate(m_order):
        vals = [float(sub_dp[(sub_dp.case == c) & (sub_dp.method == mk)]["wav_corr_vs_true"].mean()) for c, _ in cases_plot]
        ax.bar(xc + (idx_m - 3) * bw, vals, width=bw, color=col, label=ml)
    ax.set_xticks(xc); ax.set_xticklabels([lbl for _, lbl in cases_plot])
    ax.set_ylabel("Deep Wavelet Corr vs. W_true(t) (↑)")
    ax.set_title("D. Deep Wavelet Fidelity (Causal Dispersion vs. Zero-Phase)")
    ax.set_ylim(0.55, 1.05); ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Stage 2 Benchmark — Controlled Stationary (Q = ∞) & Non-Stationary Constant-Q Ground-Truth Validation")
    fig.savefig(FIG_DIR / "fig01_synthetic_stationary_vs_nonstationary_Q.png", dpi=300)
    plt.close(fig)

    # --- FIG 02: Pure-Noise Falsification Across Depth ---
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.2), constrained_layout=True)
    nm_plot = ["E0_PGWell", "E0_PGStat", "E1_Sliding300", "E2_SmoothAmp_Well", "E3_ConstQ_ZeroPh", "E3_ConstQ_CausalKF", "E4_HybridQ_FixedPh", "E4_HybridQ_CausalKF"]
    nm_short = ["E0\nWell", "E0\nStat", "E1\nSlid300", "E2\nSmAmp", "E3\nQ-0ph", "E3\nQ-KF", "E4\nHyb-0", "E4\nHyb-KF"]
    xn = np.arange(len(nm_plot))
    for i_z, (zn, zlbl, col) in enumerate([("Shallow (200-600 ms)", "Shallow (200–600 ms)", "#1b9e77"), ("Mid (600-1300 ms)", "Mid (600–1300 ms)", "#0055aa"), ("Deep (1300-1640 ms)", "Deep (1300–1640 ms)", "#cc2222")]):
        sub_n = df_noise[df_noise.zone == zn].set_index("method")
        axes[0].bar(xn + (i_z - 1) * 0.25, [float(sub_n.loc[m, "hf_60_100hz_gain"]) for m in nm_plot], width=0.24, color=col, label=zlbl)
        axes[1].bar(xn + (i_z - 1) * 0.25, [float(sub_n.loc[m, "false_peaks_gt1p5_per_tr"]) for m in nm_plot], width=0.24, color=col, label=zlbl)
    axes[0].axhline(1.0, color="k", ls="--", lw=1.0, label="1.0× Amplification Threshold")
    axes[0].set_xticks(xn); axes[0].set_xticklabels(nm_short)
    axes[0].set_ylabel("60–100 Hz Noise RMS Gain (< 1.0 = Suppression)")
    axes[0].set_title("A. Pure-Noise High-Frequency Gain by Depth Zone")
    axes[0].set_ylim(0.0, 1.18); axes[0].grid(True, axis="y", alpha=0.3); axes[0].legend(loc="upper right", ncol=2, fontsize=7.4)
    axes[1].set_xticks(xn); axes[1].set_xticklabels(nm_short)
    axes[1].set_ylabel("Hallucinated Peaks (> 1.5 RMS) / Trace (↓)")
    axes[1].set_title("B. Spurious Peak Hallucination Rate on Pure Noise")
    axes[1].set_ylim(0.0, 10.6); axes[1].grid(True, axis="y", alpha=0.3); axes[1].legend(loc="upper right", fontsize=7.6)
    fig.suptitle("Stage 2 Anti-Overfitting Test — Pure-Noise Falsification Across Shallow, Mid, and Deep TWT")
    fig.savefig(FIG_DIR / "fig02_pure_noise_and_deep_stability.png", dpi=300)
    plt.close(fig)

    # --- FIG 03: Task 3 Hyperparameter Design Sweep on Real F3 ---
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.0), constrained_layout=True)

    # A. E1 Window x Support sweep (Deep NRMSE vs Deep Residual Coherence)
    sub_e1 = df_grid[df_grid.family == "E1"]
    for sup, col, mk in [(60, "#d95f02", "o"), (80, "#1b9e77", "s"), (124, "#0055aa", "^")]:
        ss = sub_e1[(sub_e1.support_ms == sup) & (sub_e1.overlap == 0.75)].sort_values("win_ms")
        if len(ss):
            axes[0].plot(ss["win_ms"], ss["nrmse_deep"], marker=mk, color=col, lw=1.8, ms=6, label=f"E1 Support = {sup} ms (75% ov)")
    axes[0].axhline(float(df_grid[df_grid.config_tag == "E0_PGStat_120ms"]["nrmse_deep"].iloc[0]), color="#555555", ls="--", lw=1.2, label="E0 PG-Stat Baseline")
    axes[0].set_xticks([200, 300, 400]); axes[0].set_xlabel("Window Length (ms)")
    axes[0].set_ylabel("Deep Zone (1300–1640 ms) NRMSE (↓)")
    axes[0].set_title("A. E1 Window Length & Support Sweep")
    axes[0].grid(True, alpha=0.3); axes[0].legend(loc="lower left", fontsize=7.4)

    # B. E2 Smoothness lam_t sweep (Wavelet roughness vs Deep NRMSE & F02-1 Well r)
    sub_e2 = df_grid[(df_grid.family == "E2") & (df_grid.phase == "fixed")].sort_values("lam_t")
    axb = axes[1]
    l1, = axb.plot(range(len(sub_e2)), sub_e2["wav_dt_roughness"] * 100.0, "o-", color="#cc2222", lw=1.8, label="Wavelet Roughness (×100, ↓)")
    axb.set_xticks(range(len(sub_e2))); axb.set_xticklabels([str(x) for x in sub_e2["lam_t"]])
    axb.set_xlabel("Temporal Smoothness Regularization λ_t")
    axb.set_ylabel("Vertical Wavelet Roughness (×100)", color="#cc2222")
    axb2 = axb.twinx()
    l2, = axb2.plot(range(len(sub_e2)), sub_e2["f021_well_r"], "s--", color="#0055aa", lw=1.8, label="F02-1 Well Tie r (↑)")
    axb2.set_ylabel("F02-1 Well Tie r", color="#0055aa")
    axb.set_title("B. E2 Temporal Smoothness Regularization Sweep")
    axb.grid(True, alpha=0.3)
    axb.legend(handles=[l1, l2], loc="center right", fontsize=7.3)

    # C. Model Family Comparison on F3 Corridor (Deep NRMSE vs Deep HF Ratio vs F02-1 Tie)
    tags_c = ["E0_PGWell_120ms", "E0_PGStat_120ms", "E1_w300_ov75_L124", "E2_Well_lt4.0_fixed", "E3_Well_Q_ZeroPh", "E3_Well_Q_CausalKF", "E4_Well_HybQ_FixedPh", "E4_Well_HybQ_CausalKF"]
    lbls_c = ["E0\nWell", "E0\nStat", "E1\n300ms", "E2\nSmAmp", "E3\nQ-0ph", "E3\nQ-KF", "E4\nHyb-0", "E4\nHyb-KF"]
    sub_c = df_grid.set_index("config_tag")
    xc_g = np.arange(len(tags_c))
    axes[2].bar(xc_g - 0.18, [float(sub_c.loc[t, "nrmse_deep"]) for t in tags_c], width=0.34, color="#0055aa", label="Deep NRMSE (↓)")
    axes[2].bar(xc_g + 0.18, [float(sub_c.loc[t, "deep_enh_hf_ratio"]) for t in tags_c], width=0.34, color="#d95f02", label="Deep 60–100 Hz Ratio")
    axes[2].set_xticks(xc_g); axes[2].set_xticklabels(lbls_c, fontsize=7.5)
    axes[2].set_ylabel("Normalized Metric")
    axes[2].set_title("C. F3 Deep-Zone Fit vs. High-Frequency Boost")
    axes[2].set_ylim(0.0, 0.44); axes[2].grid(True, axis="y", alpha=0.3); axes[2].legend(loc="upper left", fontsize=7.4)

    fig.suptitle("Stage 2 Task 3 — Hyperparameter & Regularization Design Sweep on Real F3 (IL 362)")
    fig.savefig(FIG_DIR / "fig03_f3_hyperparameter_design_grid.png", dpi=300)
    plt.close(fig)

    # --- FIG 04: Time-Varying Wavelets W(t, tau) & Centroid Tracks (E0 to E4 on F3) ---
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.2), constrained_layout=True)
    wav_panels = [
        ("A. E0 Stationary (PG-Well)", W_f3_E0_s1),
        ("B. E1 Sliding-Window 300 ms (Stat)", W_f3_E1),
        ("C. E2 Smooth Amp. Spectrum (Well Base)", W_f3_E2_s1),
        ("D. E3 Constant-Q Causal KF (Well Base)", W_f3_E3c_s1),
        ("E. E4 Hybrid Q-Regularized (Fixed Ph.)", W_f3_E4f_s1),
    ]
    lags_ms = (np.arange(61) - 30) * 2.0
    m_disp = (t2_f3 >= 200.0) & (t2_f3 <= 1640.0)
    ext_w = [lags_ms[0], lags_ms[-1], t2_f3[m_disp][-1], t2_f3[m_disp][0]]
    fc_tracks = {}
    t_samp = np.arange(200.0, 1641.0, 60.0)

    for idx_p, (ttl, W_p) in enumerate(wav_panels):
        ax = axes[idx_p // 3, idx_p % 3]
        W_norm = W_p[m_disp] / (np.max(np.abs(W_p[m_disp]), axis=1, keepdims=True) + 1e-30)
        im = ax.imshow(W_norm, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto", extent=ext_w)
        ax.axvline(0.0, color="k", ls=":", lw=0.8)
        ax.axhline(600, color="lime", ls="--", lw=0.8); ax.axhline(1300, color="lime", ls="--", lw=0.8)
        ax.set_title(ttl); ax.set_xlabel("Lag τ (ms)"); ax.set_ylabel("TWT (ms)")
        # Track centroid along depth
        fcs = []
        for ts in t_samp:
            it = int(np.argmin(np.abs(t2_f3 - ts)))
            fw, Wf = wt_wav.spectrum(W_p[it], 2.0, nfft=512)
            fcs.append(float(wt_wav.band_metrics(fw, np.abs(Wf))["f_centroid_hz"]))
        fc_tracks[ttl.split(".")[1].strip()] = fcs

    # Panel F: Wavelet Centroid Evolution vs Observed F3 Centroid Track
    axf = axes[1, 2]
    df_st1_roll = pd.read_csv(ROOT / "notebooks/audit/wavelet_stationarity/tables/table3_spectral_evolution_by_twt.csv")
    axf.plot(df_st1_roll["f_cent_362_hz"], df_st1_roll["t_center_ms"], "k--", lw=2.0, label="Observed F3 IL 362")
    short_f_labels = [
        "E0 Stationary (Well)",
        "E1 Sliding-Win 300 ms",
        "E2 Smooth Amp. (Well)",
        "E3 Const-Q Causal KF",
        "E4 Hybrid-Q (Fixed Ph.)",
    ]
    for (lbl_raw, fcs), slbl, col in zip(fc_tracks.items(), short_f_labels, ["#777777", "#7570b3", "#1b9e77", "#d95f02", "#0055aa"]):
        axf.plot(fcs, t_samp, lw=1.8, color=col, label=slbl)
    axf.axhspan(600, 1300, color="#eef5ff", alpha=0.7)
    axf.invert_yaxis(); axf.set_ylim(1640, 200); axf.set_xlim(23, 53)
    axf.set_xlabel("Wavelet / Seismic Spectral Centroid (Hz)")
    axf.set_ylabel("TWT (ms)")
    axf.set_title("F. Wavelet Spectral Tracking vs. F3 TWT")
    axf.grid(True, alpha=0.3); axf.legend(loc="upper left", fontsize=6.9, framealpha=0.92)

    fig.suptitle("Stage 2 Candidate Wavelet Operators W(t, τ) on Real F3 Inline 362")
    fig.savefig(FIG_DIR / "fig04_f3_time_varying_wavelets_E0_to_E4.png", dpi=300)
    plt.close(fig)

    # --- FIG 05: Real F3 Four-Well LOWO & Cross-Inline Generalization ---
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.2), constrained_layout=True)
    wm_order = [
        ("E0_LOWO_Stationary", "E0\nLOWO"),
        ("E0_Stat_Stationary", "E0\nStat"),
        ("E1_Sliding300_IL362", "E1\nSlid"),
        ("E2_LOWO_SmoothAmp_IL362", "E2\nSmAmp"),
        ("E3_LOWO_ConstQ_ZeroPh_IL362", "E3\nQ-0ph"),
        ("E3_LOWO_ConstQ_CausalKF_IL362", "E3\nQ-KF"),
        ("E4_LOWO_HybridQ_FixedPh_IL362", "E4\nHyb-362"),
        ("E4_LOWO_HybridQ_CausalKF_IL362", "E4\nHyb-KF"),
        ("E4_LOWO_HybridQ_CausalKF_LocalIL", "E4\nKF-Loc"),
    ]
    xw = np.arange(len(wm_order))
    agg_od = df_well_agg[df_well_agg.tdr == "opendtect_wlt"].set_index("method")
    agg_cs = df_well_agg[df_well_agg.tdr == "checkshot_sonic_drift"].set_index("method")

    axes[0].bar(xw - 0.18, [float(agg_od.loc[m, "corr_bb_600_1300"]) for m, _ in wm_order], width=0.34, color="#0055aa", label="OpendTect TDR (4-Well Mean)")
    axes[0].bar(xw + 0.18, [float(agg_cs.loc[m, "corr_bb_600_1300"]) for m, _ in wm_order], width=0.34, color="#e6ab02", label="Checkshot-Drift TDR (4-Well)")
    axes[0].set_xticks(xw); axes[0].set_xticklabels([l for _, l in wm_order], fontsize=7.2)
    axes[0].set_ylabel("4-Well Mean Broadband r (600–1300 ms)")
    axes[0].set_title("A. Strictly Blind LOWO 4-Well Broadband Ties")
    axes[0].set_ylim(0.0, 0.50); axes[0].grid(True, axis="y", alpha=0.3); axes[0].legend(loc="upper right", fontsize=7.3)

    axes[1].bar(xw, [float(agg_od.loc[m, "coh_60_95"]) for m, _ in wm_order], width=0.55, color=["#555555", "#999999", "#7570b3", "#1b9e77", "#e6ab02", "#d95f02", "#377eb8", "#003388", "#0e6b5e"])
    axes[1].axhline(float(agg_od.loc["E0_LOWO_Stationary", "coh_60_95"]), color="k", ls="--", lw=1.0, label="E0 LOWO Baseline")
    axes[1].set_xticks(xw); axes[1].set_xticklabels([l for _, l in wm_order], fontsize=7.2)
    axes[1].set_ylabel("4-Well Mean 60–95 Hz Coherence (OpendTect TDR)")
    axes[1].set_title("B. High-Frequency (60–95 Hz) Blind Well Coherence")
    axes[1].set_ylim(0.0, 0.42); axes[1].grid(True, axis="y", alpha=0.3); axes[1].legend(loc="upper right", fontsize=7.4)

    # C. Cross-Inline Generalization: Deep-Zone NRMSE across Unseen Inlines (IL 244, 442, 722)
    unseen = df_xil[df_xil.inline != 362].groupby("method")[["nrmse_deep", "res_lat_corr_deep"]].mean()
    axes[2].bar(xw - 0.18, [float(unseen.loc[m, "nrmse_deep"]) for m, _ in wm_order], width=0.34, color="#0055aa", label="Unseen 3-IL Deep NRMSE (↓)")
    axes[2].bar(xw + 0.18, [float(unseen.loc[m, "res_lat_corr_deep"]) for m, _ in wm_order], width=0.34, color="#cc2222", label="Unseen 3-IL Deep Res. Coh. (↓)")
    axes[2].set_xticks(xw); axes[2].set_xticklabels([l for _, l in wm_order], fontsize=7.2)
    axes[2].set_ylabel("Mean Metric on Unseen Inlines (IL 244, 442, 722)")
    axes[2].set_title("C. Cross-Inline Transfer (Deep 1300–1640 ms)")
    axes[2].set_ylim(0.0, 0.92); axes[2].grid(True, axis="y", alpha=0.3); axes[2].legend(loc="upper right", fontsize=7.2)

    fig.suptitle("Stage 2 Real F3 Validation — Blind Four-Well Ties & Cross-Inline Generalization (E0 vs. E1–E4)")
    fig.savefig(FIG_DIR / "fig05_f3_fourwell_and_crossinline_generalization.png", dpi=300)
    plt.close(fig)

    # Post-check SHA-256 of all 20 protected project files
    n_post = sum(1 for p, h in prot_hashes.items() if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h)
    assert n_post == len(prot_hashes), f"Post-check SHA-256 mismatch: {n_post}/{len(prot_hashes)}"

    summary = {
        "protected_files_verified": f"{n_post}/{len(prot_hashes)}",
        "elapsed_total_s": round(time.time() - t_start, 1),
        "f3_il362_Q_estimate": meta_e3z_s1["q_estimation"],
        "synthetic_deep_refl_corr_by_case_and_method": (
            df_syn[df_syn.zone == "Deep (920-1320 ms)"]
            .pivot_table(index="method", columns="case", values="refl_corr", aggfunc="mean")
            .round(4)
            .to_dict()
        ),
        "synthetic_full_refl_snr_by_case_and_method": (
            df_syn[df_syn.zone == "Full (160-1320 ms)"]
            .pivot_table(index="method", columns="case", values="refl_snr_db", aggfunc="mean")
            .round(2)
            .to_dict()
        ),
        "f3_4well_opendtect_summary": agg_od[["corr_bb_600_1300", "coh_60_95"]].round(4).to_dict(orient="index"),
        "figures_generated": sorted([p.name for p in FIG_DIR.glob("*.png")]),
        "tables_generated": sorted([p.name for p in TAB_DIR.glob("*.csv")]),
    }
    (TAB_DIR / "stage2_benchmarks_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
