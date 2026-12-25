"""Task 1: Quantitative Scenario Sensitivity Analysis & Wavelet Provenance Proof.

Compares all 7 saved Stage 5 IL 362 outputs (S1, S2, S3_m30, S3_p30, S4_m30, S4_p30, S5)
read-only from ``notebooks/stage5/outputs/``:
  - 7x7 pairwise correlation matrices (enhanced seismic S_enh AND estimated reflectivity R_est)
  - 7x7 pairwise RMS difference matrices (absolute & normalized to RMS_orig)
  - 7x7 pairwise max absolute difference matrices
  - 7x7 pairwise frequency-spectrum L2 differences (5-100 Hz Welch amplitude)
  - Local reflector amplitude differences (strong |S|>1.0 RMS vs weak 0.25-0.75 RMS)
  - Thin-bed interval differences (Interval 1: F02-1 clinoforms; Interval 2: eastern bright package)
  - 7x7 Cross-Wavelet Forward Residual Matrix independently verifying that every saved scenario
    output actually used its exact intended wavelet (strict diagonal minimum check).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.signal import welch

STAGE5_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(STAGE5_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STAGE5_SCRIPTS))

from physics_guided_model import forward_convolve_np
from wavelet_scenarios import load_all_scenarios

SCENARIO_ORDER = ["S1", "S2", "S3_m30", "S3_p30", "S4_m30", "S4_p30", "S5"]
GROUP_DIRS = {
    "S1": "S1_well_lsq",
    "S2": "S2_statistical",
    "S3_m30": "S3_well_phase",
    "S3_p30": "S3_well_phase",
    "S4_m30": "S4_statistical_phase",
    "S4_p30": "S4_statistical_phase",
    "S5": "S5_normal_polarity",
}


def load_saved_il362_outputs(stage5_dir: Path) -> dict:
    """Load saved read-only Stage 5 IL 362 arrays directly from disk."""
    out_dir = stage5_dir / "outputs"
    bdir = out_dir / "baseline"
    axes = np.load(bdir / "il362_axes_and_metadata.npz")
    data = {
        "times_2ms_ms": axes["times_2ms_ms"].astype(np.float64),
        "crosslines": axes["crosslines"].astype(np.int64),
        "rms_scale": float(axes["rms_scale"]),
        "alpha_4c": float(axes["alpha_4c"]),
        "w_target_pos": axes["w_target_pos"].astype(np.float64),
        "S_orig": np.load(bdir / "il362_original_seismic_2ms_norm.npy").astype(np.float64),
        "Baseline_4C": {
            "S_enh": np.load(bdir / "il362_baseline_4c_enhanced_seismic.npy").astype(np.float64),
            "R_est": np.load(bdir / "il362_baseline_4c_reflectivity_scaled.npy").astype(np.float64),
            "R_raw": np.load(bdir / "il362_baseline_4c_reflectivity_raw.npy").astype(np.float64),
            "S_rec": np.load(bdir / "il362_baseline_4c_forward_recon.npy").astype(np.float64),
        },
        "scenarios": {},
    }
    for sid in SCENARIO_ORDER:
        sdir = out_dir / GROUP_DIRS[sid]
        p = f"il362_{sid}"
        data["scenarios"][sid] = {
            "S_enh": np.load(sdir / f"{p}_enhanced_seismic.npy").astype(np.float64),
            "R_est": np.load(sdir / f"{p}_reflectivity.npy").astype(np.float64),
            "S_rec": np.load(sdir / f"{p}_forward_recon.npy").astype(np.float64),
            "S_diff": np.load(sdir / f"{p}_difference.npy").astype(np.float64),
            "w_op": np.load(sdir / f"{p}_wavelet_op_passband.npy").astype(np.float64),
            "w_peak": np.load(sdir / f"{p}_wavelet_peak_norm.npy").astype(np.float64),
            "meta": json.loads((sdir / f"{p}_metadata.json").read_text()),
        }
    return data


def _welch_amp(sec: np.ndarray, dt_ms: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fs = 1000.0 / dt_ms
    f, p = welch(sec, fs=fs, window="hann", nperseg=256, noverlap=128, axis=0)
    pm = np.mean(p, axis=1)
    return f, np.sqrt(np.maximum(pm, 0.0)), pm


def run_task1(root: Path, val_tab_dir: Path) -> dict:
    stage5_dir = root / "notebooks/stage5"
    cfg = yaml.safe_load((stage5_dir / "config/stage5_config.yaml").read_text())
    saved = load_saved_il362_outputs(stage5_dir)
    scenarios_ref = {sc.scenario_id: sc for sc in load_all_scenarios(root)}

    t2 = saved["times_2ms_ms"]
    xl = saved["crosslines"]
    S_orig = saved["S_orig"]

    t_min = float(cfg["validation"]["analysis_t_min_ms"])
    t_max = float(cfg["validation"]["analysis_t_max_ms"])
    mt = (t2 >= t_min) & (t2 <= t_max)
    rms_orig = float(np.sqrt(np.mean(S_orig[mt] ** 2)))

    # Masks for local reflector strength and thin-bed zoom intervals
    strong_mask = np.abs(S_orig[mt]) > 1.0 * rms_orig
    weak_mask = (np.abs(S_orig[mt]) >= 0.25 * rms_orig) & (np.abs(S_orig[mt]) <= 0.75 * rms_orig)

    z1 = cfg["seismic"]["zoom_intervals"]["interval_1_clinoforms_F021"]
    z2 = cfg["seismic"]["zoom_intervals"]["interval_2_eastern_package"]
    mz1_t = (t2 >= z1["t_min_ms"]) & (t2 <= z1["t_max_ms"])
    mz1_x = (xl >= z1["xl_min"]) & (xl <= z1["xl_max"])
    mz2_t = (t2 >= z2["t_min_ms"]) & (t2 <= z2["t_max_ms"])
    mz2_x = (xl >= z2["xl_min"]) & (xl <= z2["xl_max"])

    rms_z1 = float(np.sqrt(np.mean(S_orig[np.ix_(mz1_t, mz1_x)] ** 2)))
    rms_z2 = float(np.sqrt(np.mean(S_orig[np.ix_(mz2_t, mz2_x)] ** 2)))

    n = len(SCENARIO_ORDER)
    # Precompute interior slices & spectra
    S_map = {sid: saved["scenarios"][sid]["S_enh"][mt] for sid in SCENARIO_ORDER}
    R_map = {sid: saved["scenarios"][sid]["R_est"][mt] for sid in SCENARIO_ORDER}
    Z1_map = {sid: saved["scenarios"][sid]["S_enh"][np.ix_(mz1_t, mz1_x)] for sid in SCENARIO_ORDER}
    Z2_map = {sid: saved["scenarios"][sid]["S_enh"][np.ix_(mz2_t, mz2_x)] for sid in SCENARIO_ORDER}

    spec_amp = {}
    f_cent = {}
    hf_ratio = {}
    f_grid = None
    for sid in SCENARIO_ORDER:
        f, amp, pwr = _welch_amp(S_map[sid], dt_ms=2.0)
        f_grid = f
        b5_100 = (f >= 5.0) & (f <= 100.0)
        spec_amp[sid] = amp[b5_100] / (np.linalg.norm(amp[b5_100]) + 1e-30)
        f_cent[sid] = float(np.sum(f * pwr) / (np.sum(pwr) + 1e-30))
        hf_ratio[sid] = float(np.sum(pwr[(f >= 60.0) & (f <= 100.0)]) / (np.sum(pwr) + 1e-30))

    # Build 7x7 matrices
    corr_S = np.zeros((n, n))
    corr_R = np.zeros((n, n))
    rms_diff_S = np.zeros((n, n))
    rms_diff_S_norm = np.zeros((n, n))
    rms_diff_R_norm = np.zeros((n, n))
    max_diff_S = np.zeros((n, n))
    max_diff_R = np.zeros((n, n))
    spec_l2_diff = np.zeros((n, n))
    fcent_diff = np.zeros((n, n))
    strong_rms_diff = np.zeros((n, n))
    weak_rms_diff = np.zeros((n, n))
    z1_rms_diff = np.zeros((n, n))
    z2_rms_diff = np.zeros((n, n))

    for i, si in enumerate(SCENARIO_ORDER):
        for j, sj in enumerate(SCENARIO_ORDER):
            aS, bS = S_map[si], S_map[sj]
            aR, bR = R_map[si], R_map[sj]
            dS = aS - bS
            dR = aR - bR

            corr_S[i, j] = float(np.corrcoef(aS.ravel(), bS.ravel())[0, 1])
            corr_R[i, j] = float(np.corrcoef(aR.ravel(), bR.ravel())[0, 1])
            rms_diff_S[i, j] = float(np.sqrt(np.mean(dS**2)))
            rms_diff_S_norm[i, j] = rms_diff_S[i, j] / rms_orig
            rms_diff_R_norm[i, j] = float(np.sqrt(np.mean(dR**2))) / (float(np.std(aR)) + 1e-30)
            max_diff_S[i, j] = float(np.max(np.abs(dS)))
            max_diff_R[i, j] = float(np.max(np.abs(dR)))
            spec_l2_diff[i, j] = float(np.linalg.norm(spec_amp[si] - spec_amp[sj]))
            fcent_diff[i, j] = abs(f_cent[si] - f_cent[sj])
            strong_rms_diff[i, j] = float(np.sqrt(np.mean(dS[strong_mask] ** 2))) / rms_orig
            weak_rms_diff[i, j] = float(np.sqrt(np.mean(dS[weak_mask] ** 2))) / rms_orig
            z1_rms_diff[i, j] = float(np.sqrt(np.mean((Z1_map[si] - Z1_map[sj]) ** 2))) / rms_z1
            z2_rms_diff[i, j] = float(np.sqrt(np.mean((Z2_map[si] - Z2_map[sj]) ** 2))) / rms_z2

    def _df(mat):
        return pd.DataFrame(np.round(mat, 4), index=SCENARIO_ORDER, columns=SCENARIO_ORDER)

    # Independent verification that every saved scenario used its exact intended wavelet:
    # 1. Verify saved wavelet matches freshly loaded Stage 4E reference wavelet to machine precision.
    # 2. Compute 7x7 Cross-Wavelet Forward Residual Matrix: NRMSE(W_j * R_i, S_obs).
    wavelet_match_checks = []
    cross_wav_nrmse = np.zeros((n, n))
    cross_wav_corr = np.zeros((n, n))
    s_obs_int = S_orig[mt]
    s_obs_std = float(np.std(s_obs_int))

    for i, si in enumerate(SCENARIO_ORDER):
        w_saved = saved["scenarios"][si]["w_op"]
        w_ref = scenarios_ref[si].w_op_passband
        w_err = float(np.max(np.abs(w_saved - w_ref)))
        R_full = saved["scenarios"][si]["R_est"]
        S_rec_saved = saved["scenarios"][si]["S_rec"]
        S_rec_recomp = forward_convolve_np(R_full, w_ref)
        rec_recomp_err = float(np.max(np.abs(S_rec_saved[mt] - S_rec_recomp[mt])))

        for j, sj in enumerate(SCENARIO_ORDER):
            w_j = scenarios_ref[sj].w_op_passband
            s_ij = forward_convolve_np(R_full, w_j)[mt]
            cross_wav_nrmse[i, j] = float(np.sqrt(np.mean((s_obs_int - s_ij) ** 2)) / s_obs_std)
            cross_wav_corr[i, j] = float(np.corrcoef(s_obs_int.ravel(), s_ij.ravel())[0, 1])

        best_j = int(np.argmin(cross_wav_nrmse[i]))
        diag_nrmse = float(cross_wav_nrmse[i, i])
        offdiag_min = float(np.min(np.delete(cross_wav_nrmse[i], i)))
        wavelet_match_checks.append(
            {
                "scenario": si,
                "saved_vs_stage4e_wavelet_max_err": w_err,
                "saved_vs_recomputed_forward_recon_max_err": rec_recomp_err,
                "intended_wavelet_nrmse": round(diag_nrmse, 4),
                "best_other_wavelet_nrmse": round(offdiag_min, 4),
                "margin_vs_best_other": round(offdiag_min - diag_nrmse, 4),
                "best_matching_wavelet": SCENARIO_ORDER[best_j],
                "strict_diagonal_minimum_verified": bool(best_j == i),
                "intended_wavelet_corr": round(float(cross_wav_corr[i, i]), 4),
            }
        )

    wav_check_df = pd.DataFrame(wavelet_match_checks)

    # Save all Task 1 CSV tables
    val_tab_dir.mkdir(parents=True, exist_ok=True)
    _df(corr_S).to_csv(val_tab_dir / "task1_pairwise_corr_seismic.csv")
    _df(corr_R).to_csv(val_tab_dir / "task1_pairwise_corr_reflectivity.csv")
    _df(rms_diff_S).to_csv(val_tab_dir / "task1_pairwise_rms_diff_seismic_raw.csv")
    _df(rms_diff_S_norm).to_csv(val_tab_dir / "task1_pairwise_rms_diff_seismic_norm.csv")
    _df(max_diff_S).to_csv(val_tab_dir / "task1_pairwise_max_abs_diff_seismic.csv")
    _df(max_diff_R).to_csv(val_tab_dir / "task1_pairwise_max_abs_diff_reflectivity.csv")
    _df(spec_l2_diff).to_csv(val_tab_dir / "task1_pairwise_spectrum_l2_diff.csv")
    _df(fcent_diff).to_csv(val_tab_dir / "task1_pairwise_fcentroid_diff_hz.csv")
    _df(strong_rms_diff).to_csv(val_tab_dir / "task1_pairwise_strong_reflector_rms_diff.csv")
    _df(weak_rms_diff).to_csv(val_tab_dir / "task1_pairwise_weak_reflector_rms_diff.csv")
    _df(z1_rms_diff).to_csv(val_tab_dir / "task1_pairwise_interval1_thinbed_rms_diff.csv")
    _df(z2_rms_diff).to_csv(val_tab_dir / "task1_pairwise_interval2_bright_rms_diff.csv")
    _df(cross_wav_nrmse).to_csv(val_tab_dir / "task1_cross_wavelet_forward_nrmse.csv")
    _df(cross_wav_corr).to_csv(val_tab_dir / "task1_cross_wavelet_forward_corr.csv")
    wav_check_df.to_csv(val_tab_dir / "task1_wavelet_provenance_verification.csv", index=False)

    # Compact pairwise summary table (all 21 unique pairs!)
    pair_rows = []
    for i in range(n):
        for j in range(i + 1, n):
            si, sj = SCENARIO_ORDER[i], SCENARIO_ORDER[j]
            pair_rows.append(
                {
                    "pair": f"{si} vs {sj}",
                    "corr_S_enh": round(float(corr_S[i, j]), 4),
                    "corr_R_est": round(float(corr_R[i, j]), 4),
                    "rms_diff_S_norm": round(float(rms_diff_S_norm[i, j]), 4),
                    "max_abs_diff_S": round(float(max_diff_S[i, j]), 4),
                    "spec_l2_diff": round(float(spec_l2_diff[i, j]), 4),
                    "delta_fcent_hz": round(float(fcent_diff[i, j]), 2),
                    "strong_refl_rms_diff": round(float(strong_rms_diff[i, j]), 4),
                    "weak_refl_rms_diff": round(float(weak_rms_diff[i, j]), 4),
                    "interval1_thinbed_rms_diff": round(float(z1_rms_diff[i, j]), 4),
                    "interval2_bright_rms_diff": round(float(z2_rms_diff[i, j]), 4),
                }
            )
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(val_tab_dir / "task1_all_21_pairs_summary.csv", index=False)

    idx = {s: k for k, s in enumerate(SCENARIO_ORDER)}
    summary = {
        "rms_orig_interior": round(rms_orig, 4),
        "all_7_wavelets_match_stage4e_exact": bool(wav_check_df["saved_vs_stage4e_wavelet_max_err"].max() < 1e-12),
        "all_7_scenarios_strict_diagonal_forward_minimum": bool(wav_check_df["strict_diagonal_minimum_verified"].all()),
        "phase_effect_S3_m30_vs_p30": {
            "corr_S": round(float(corr_S[idx["S3_m30"], idx["S3_p30"]]), 4),
            "corr_R": round(float(corr_R[idx["S3_m30"], idx["S3_p30"]]), 4),
            "rms_diff_S_norm": round(float(rms_diff_S_norm[idx["S3_m30"], idx["S3_p30"]]), 4),
            "interval1_rms_diff": round(float(z1_rms_diff[idx["S3_m30"], idx["S3_p30"]]), 4),
            "strong_refl_rms_diff": round(float(strong_rms_diff[idx["S3_m30"], idx["S3_p30"]]), 4),
        },
        "phase_effect_S4_m30_vs_p30": {
            "corr_S": round(float(corr_S[idx["S4_m30"], idx["S4_p30"]]), 4),
            "corr_R": round(float(corr_R[idx["S4_m30"], idx["S4_p30"]]), 4),
            "rms_diff_S_norm": round(float(rms_diff_S_norm[idx["S4_m30"], idx["S4_p30"]]), 4),
            "interval1_rms_diff": round(float(z1_rms_diff[idx["S4_m30"], idx["S4_p30"]]), 4),
            "strong_refl_rms_diff": round(float(strong_rms_diff[idx["S4_m30"], idx["S4_p30"]]), 4),
        },
        "spectrum_effect_S1_vs_S2": {
            "corr_S": round(float(corr_S[idx["S1"], idx["S2"]]), 4),
            "corr_R": round(float(corr_R[idx["S1"], idx["S2"]]), 4),
            "rms_diff_S_norm": round(float(rms_diff_S_norm[idx["S1"], idx["S2"]]), 4),
            "spec_l2_diff": round(float(spec_l2_diff[idx["S1"], idx["S2"]]), 4),
            "delta_fcent_hz": round(float(fcent_diff[idx["S1"], idx["S2"]]), 2),
            "interval1_rms_diff": round(float(z1_rms_diff[idx["S1"], idx["S2"]]), 4),
        },
        "polarity_effect_S2_vs_S5": {
            "corr_S_display": round(float(corr_S[idx["S2"], idx["S5"]]), 4),
            "corr_R_reflectivity": round(float(corr_R[idx["S2"], idx["S5"]]), 4),
            "rms_diff_S_norm": round(float(rms_diff_S_norm[idx["S2"], idx["S5"]]), 4),
            "max_abs_diff_R": round(float(max_diff_R[idx["S2"], idx["S5"]]), 4),
        },
    }
    (val_tab_dir / "task1_summary.json").write_text(json.dumps(summary, indent=2))
    return {
        "summary": summary,
        "corr_S": _df(corr_S),
        "corr_R": _df(corr_R),
        "rms_diff_S_norm": _df(rms_diff_S_norm),
        "max_diff_S": _df(max_diff_S),
        "spec_l2_diff": _df(spec_l2_diff),
        "cross_wav_nrmse": _df(cross_wav_nrmse),
        "wav_check_df": wav_check_df,
        "pair_df": pair_df,
    }


if __name__ == "__main__":
    from seisres.welltie import pipeline

    ROOT = pipeline.find_project_root()
    out = run_task1(ROOT, ROOT / "notebooks/stage5/validation/tables")
    print("=== Task 1 Wavelet Provenance Verification ===")
    print(out["wav_check_df"].to_string(index=False))
    print("\n=== Task 1 Summary ===")
    print(json.dumps(out["summary"], indent=2))
