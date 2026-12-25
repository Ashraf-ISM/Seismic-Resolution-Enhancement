"""Task 2: Amplitude Clipping Investigation & Quantitative Comparison.

Compares 3 amplitude conditioning regimes across all 4 complete F3 well inlines
(IL 362, IL 722, IL 442, IL 244) using the corrected boundary regularization:
  1. hard_clip_5  (existing Stage 5: clip to +/- 5.0)
  2. no_clip      (no clipping; exact linear RMS scaling, 100% invertible)
  3. soft_clip    (C1 linear-core / tanh-shoulder: exact identity |x|<=4.5, smooth tail -> 8.0, invertible)

Evaluates against RAW UNCLIPPED SEG-Y amplitudes:
  - Global & local amplitude preservation
  - Bright-spot reflector fidelity (|S_raw/RMS| > 4.5 and > 5.0)
  - Weak / medium / strong reflector preservation
  - Spectral stability (>125 Hz artifact energy, centroid)
  - Numerical stability (4C output range, NaN/Inf, max gradient norm, loss convergence)
  - Forward-model reconstruction against UNCLIPPED S_raw/RMS!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.ndimage import uniform_filter

HERE = Path(__file__).resolve().parent
STAGE5_SCRIPTS = HERE.parents[1] / "scripts"
for p in (str(HERE), str(STAGE5_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from physics_guided_model import load_4c_checkpoint
from physics_guided_model_v2 import (
    compute_baseline_4c_v2,
    invert_amplitude_clip,
    load_f3_inline_v2,
    run_physics_guided_scenario_v2,
)
from validation import compute_section_metrics
from wavelet_scenarios import build_target_broadband_wavelet, load_all_scenarios

WELLS = ["F02-1", "F03-2", "F03-4", "F06-1"]
CLIP_MODES = ["hard_clip_5", "no_clip", "soft_clip"]


def _loc_rms_corr(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    la = np.sqrt(np.maximum(uniform_filter(a.astype(np.float64) ** 2, size=(31, 25), mode="nearest"), 0.0))
    lb = np.sqrt(np.maximum(uniform_filter(b.astype(np.float64) ** 2, size=(31, 25), mode="nearest"), 0.0))
    v = la > 0.25 * float(np.median(la))
    return float(np.corrcoef(la[v], lb[v])[0, 1]), float(np.median(lb[v] / (la[v] + 1e-12)))


def run_task2_clipping_ablation(
    root: Path,
    tab_dir: Path,
    boundary_mode: str = "full_reg_tapered_edge_tvt",
    lam_tvt: float = 0.25,
) -> dict:
    stage5_dir = root / "notebooks/stage5"
    cfg = yaml.safe_load((stage5_dir / "config/stage5_config.yaml").read_text())
    seed = int(cfg["seed"])
    tab_dir.mkdir(parents=True, exist_ok=True)

    model, _ = load_4c_checkpoint(
        root / cfg["paths"]["checkpoint_4c"], expected_sha256=cfg["paths"]["checkpoint_4c_expected_sha256"]
    )
    sc_map = {sc.scenario_id: sc for sc in load_all_scenarios(root)}
    w_target_pos, _ = build_target_broadband_wavelet()
    w_s5_op = sc_map["S5"].w_op_passband
    inf_cfg = cfg["inference_4c"]
    solver_cfg = cfg["physics_guided_solver"]
    segy_path = root / cfg["paths"]["segy"]
    il362_npz = root / cfg["paths"]["il362_npz"]

    rows = []
    bright_spot_profiles = {}  # save IL 362 brightest trace for visual comparison!

    for well in WELLS:
        il_num = int(cfg["seismic"]["well_inlines"][well]["inline"])
        # Load raw unclipped once as exact ground-truth amplitude reference
        ref_d = load_f3_inline_v2(segy_path, il_num, clip_mode="no_clip", il362_npz_path=il362_npz)
        t2 = ref_d["times_2ms_ms"]
        mt = (t2 >= 200.0) & (t2 <= 1640.0)
        S_true_unclip = ref_d["seismic_2ms_unclipped_norm"].astype(np.float64)
        rms_raw = ref_d["rms_scale"]
        abs_true = np.abs(S_true_unclip[mt])
        m_weak = (abs_true >= 0.15) & (abs_true < 0.50)
        m_strong = (abs_true >= 1.50) & (abs_true < 4.50)
        m_gt45 = abs_true >= 4.50
        m_gt50 = abs_true >= 5.00

        for cmode in CLIP_MODES:
            d = load_f3_inline_v2(segy_path, il_num, clip_mode=cmode, il362_npz_path=il362_npz)
            S_in = d["seismic_2ms_norm"]
            # Check invertibility of preprocessing
            s_inv = invert_amplitude_clip(S_in, mode=cmode)
            inv_err_all = float(np.max(np.abs(s_inv[mt] - S_true_unclip[mt])))
            inv_err_gt5 = float(np.sqrt(np.mean((s_inv[mt][m_gt50] - S_true_unclip[mt][m_gt50]) ** 2))) if m_gt50.any() else 0.0

            base = compute_baseline_4c_v2(model, S_in, w_target_pos, w_s5_op, inf_cfg)
            n_nan_4c = int(np.sum(~np.isfinite(base["R_neg_raw"])))

            for sid in ["S1", "S2"]:
                sc = sc_map[sid]
                res = run_physics_guided_scenario_v2(
                    S_in, base["R_neg_raw"], base["alpha_4c"], sc.w_op_passband, sc.polarity_sign,
                    w_target_pos, solver_cfg, boundary_mode=boundary_mode, lam_tvt=lam_tvt, seed=seed,
                )
                S_enh = res["S_enh"].astype(np.float64)
                S_rec = res["S_rec"].astype(np.float64)
                # Also convert S_enh back to unclipped native scale (via invert_amplitude_clip if soft_clip)
                # Note: for fair comparison, evaluate S_enh directly in linear RMS units against S_true_unclip!
                n_nan_out = int(np.sum(~np.isfinite(S_enh)) + np.sum(~np.isfinite(res["R_est"])))

                # Metrics vs RAW UNCLIPPED S_true_unclip!
                m = compute_section_metrics(f"{sid}_{cmode}", S_true_unclip, S_enh, S_rec, res["R_est"], t2, 200.0, 1640.0)
                loc_r, loc_med = _loc_rms_corr(S_true_unclip[mt], S_enh[mt])

                def _amp_rat(mask):
                    if not np.any(mask):
                        return np.nan
                    return float(np.sqrt(np.mean(S_enh[mt][mask] ** 2)) / (np.sqrt(np.mean(S_true_unclip[mt][mask] ** 2)) + 1e-12))

                def _bright_nrmse(mask):
                    if not np.any(mask):
                        return np.nan
                    return float(
                        np.sqrt(np.mean((S_enh[mt][mask] - S_true_unclip[mt][mask]) ** 2))
                        / (np.sqrt(np.mean(S_true_unclip[mt][mask] ** 2)) + 1e-12)
                    )

                # Forward reconstruction NRMSE against UNCLIPPED S_true_unclip on bright spots (>5.0 RMS)!
                rec_gt5_nrmse = (
                    float(
                        np.sqrt(np.mean((S_rec[mt][m_gt50] - S_true_unclip[mt][m_gt50]) ** 2))
                        / (np.sqrt(np.mean(S_true_unclip[mt][m_gt50] ** 2)) + 1e-12)
                    )
                    if m_gt50.any()
                    else np.nan
                )

                rows.append(
                    {
                        "well": well,
                        "inline": il_num,
                        "scenario": sid,
                        "clip_mode": cmode,
                        "n_samples_gt5": int(m_gt50.sum()),
                        "input_inv_max_err": round(inv_err_all, 5),
                        "input_inv_gt5_rmse": round(inv_err_gt5, 4),
                        "n_nonfinite": n_nan_4c + n_nan_out,
                        "max_grad_norm": res["max_grad_norm"],
                        "max_abs_R_est": round(float(np.max(np.abs(res["R_est"][mt]))), 3),
                        "max_abs_S_enh": round(float(np.max(np.abs(S_enh[mt]))), 3),
                        "max_abs_S_true_unclip": round(float(np.max(abs_true)), 3),
                        "global_rms_ratio_vs_unclip": m["rms_ratio_vs_orig"],
                        "local_rms_spatial_corr": round(loc_r, 4),
                        "local_rms_ratio_median": round(loc_med, 4),
                        "amp_ratio_weak": round(_amp_rat(m_weak), 4),
                        "amp_ratio_strong": round(_amp_rat(m_strong), 4),
                        "amp_ratio_bright_gt45": round(_amp_rat(m_gt45), 4),
                        "amp_ratio_bright_gt50": round(_amp_rat(m_gt50), 4),
                        "bright_gt50_S_enh_nrmse": round(_bright_nrmse(m_gt50), 4),
                        "bright_gt50_rec_nrmse": round(rec_gt5_nrmse, 4),
                        "rec_corr_vs_unclip": m["rec_corr"],
                        "rec_nrmse_vs_unclip": m["rec_nrmse"],
                        "f_centroid_hz": m["f_centroid_hz"],
                        "acf_fwhm_ms": m["acf_fwhm_ms"],
                        "super_nyq_gt125hz": m["super_nyq_gt125hz"],
                        "lateral_adj_corr": m["lateral_adj_corr"],
                    }
                )

                if il_num == 362 and sid == "S1":
                    # Find crossline with highest bright-spot amplitude inside 200-1640 ms
                    idx_t_rel, idx_x = np.unravel_index(np.argmax(abs_true), abs_true.shape)
                    t_idx_full = np.flatnonzero(mt)[idx_t_rel]
                    if "meta" not in bright_spot_profiles:
                        bright_spot_profiles["meta"] = {
                            "inline": 362,
                            "crossline": int(ref_d["crosslines"][idx_x]),
                            "peak_t_ms": float(t2[t_idx_full]),
                            "peak_val_unclip": float(S_true_unclip[t_idx_full, idx_x]),
                        }
                        bright_spot_profiles["t2"] = t2
                        bright_spot_profiles["unclipped"] = S_true_unclip[:, idx_x]
                    bright_spot_profiles[f"in_{cmode}"] = S_in[:, idx_x].astype(np.float64)
                    bright_spot_profiles[f"S1_enh_{cmode}"] = S_enh[:, idx_x]

    df = pd.DataFrame(rows)
    df.to_csv(tab_dir / "task2_clipping_ablation_4inlines.csv", index=False)

    pooled = (
        df.groupby(["scenario", "clip_mode"], as_index=False)
        .agg(
            n_nonfinite=("n_nonfinite", "sum"),
            mean_max_grad=("max_grad_norm", "mean"),
            mean_rms_ratio=("global_rms_ratio_vs_unclip", "mean"),
            mean_loc_corr=("local_rms_spatial_corr", "mean"),
            mean_amp_weak=("amp_ratio_weak", "mean"),
            mean_amp_strong=("amp_ratio_strong", "mean"),
            mean_amp_gt50=("amp_ratio_bright_gt50", "mean"),
            mean_gt50_enh_nrmse=("bright_gt50_S_enh_nrmse", "mean"),
            mean_gt50_rec_nrmse=("bright_gt50_rec_nrmse", "mean"),
            mean_rec_corr=("rec_corr_vs_unclip", "mean"),
            mean_f_cent=("f_centroid_hz", "mean"),
            mean_lat_corr=("lateral_adj_corr", "mean"),
        )
        .round(4)
    )
    pooled.to_csv(tab_dir / "task2_clipping_ablation_pooled.csv", index=False)
    return {"df": df, "pooled": pooled, "bright_spot_profiles": bright_spot_profiles}


if __name__ == "__main__":
    from seisres.welltie import pipeline

    ROOT = pipeline.find_project_root()
    out = run_task2_clipping_ablation(ROOT, ROOT / "notebooks/stage5/corrected_validation/tables")
    print("=== Task 2 Amplitude Clipping Comparison (Pooled Across All 4 F3 Well Inlines vs Unclipped Raw SEG-Y) ===")
    print(out["pooled"].to_string(index=False))
    print("\nIL 362 Brightest Anomaly:", out["bright_spot_profiles"]["meta"])
