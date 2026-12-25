"""Task 1: Boundary Regularization Ablation & Artificial Edge Reflector Audit.

Compares 4 boundary handling schemes on IL 362 (S1 & S2) AND on a clean synthetic
edge-reflector test (checking whether any boundary scheme creates artificial edge reflectors
or degrades interior thin-bed resolution):
  1. legacy_v1_sliced          (original Stage 5 bug: sl = slice(30, nt-30))
  2. full_reg_no_tvt           (full-domain prior/sparsity/lat-TV + smooth data taper, lam_tvt=0)
  3. full_reg_tapered_edge_tvt (full-domain prior/sparsity/lat-TV + smooth data taper + edge temporal TV)
  4. full_reg_global_tvt       (full-domain prior/sparsity/lat-TV + smooth data taper + global temporal TV)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
STAGE5_SCRIPTS = HERE.parents[1] / "scripts"
for p in (str(HERE), str(STAGE5_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from physics_guided_model import compute_baseline_4c, forward_convolve_np, load_4c_checkpoint, tiled_inference_4c
from physics_guided_model_v2 import run_physics_guided_scenario_v2
from validation import compute_section_metrics
from wavelet_scenarios import build_target_broadband_wavelet, load_all_scenarios


def run_task1_boundary_audit(root: Path, tab_dir: Path) -> dict:
    stage5_dir = root / "notebooks/stage5"
    cfg = yaml.safe_load((stage5_dir / "config/stage5_config.yaml").read_text())
    seed = int(cfg["seed"])
    tab_dir.mkdir(parents=True, exist_ok=True)

    bdir = stage5_dir / "outputs/baseline"
    axes = np.load(bdir / "il362_axes_and_metadata.npz")
    t2 = axes["times_2ms_ms"].astype(np.float64)
    S_obs = np.load(bdir / "il362_original_seismic_2ms_norm.npy").astype(np.float32)
    alpha_4c = float(axes["alpha_4c"])
    w_target_pos = axes["w_target_pos"].astype(np.float64)

    model, _ = load_4c_checkpoint(
        root / cfg["paths"]["checkpoint_4c"], expected_sha256=cfg["paths"]["checkpoint_4c_expected_sha256"]
    )
    inf_cfg = cfg["inference_4c"]
    solver_cfg = cfg["physics_guided_solver"]
    R_neg, _ = tiled_inference_4c(
        model, -S_obs, int(inf_cfg["patch_size"]), int(inf_cfg["stride"]), float(inf_cfg["hann_floor"]), int(inf_cfg["batch_size"])
    )
    R_4c_sc = R_neg * alpha_4c

    sc_map = {sc.scenario_id: sc for sc in load_all_scenarios(root)}
    modes = [
        ("legacy_v1_sliced", 0.0),
        ("full_reg_no_tvt", 0.0),
        ("full_reg_tapered_edge_tvt", 0.25),
        ("full_reg_global_tvt", 0.04),
    ]

    # 1. IL 362 boundary collar & interior fidelity comparison (S1 & S2)
    rows = []
    profiles = {"t_mid_ms": []}
    for i0 in range(0, len(t2), 10):
        i1 = min(len(t2), i0 + 10)
        profiles["t_mid_ms"].append(float(0.5 * (t2[i0] + t2[i1 - 1])))
    profiles["rms_4c_refl"] = [
        round(float(np.sqrt(np.mean(R_4c_sc[i0 : min(len(t2), i0 + 10)] ** 2))), 4) for i0 in range(0, len(t2), 10)
    ]

    mt_int = (t2 >= 200.0) & (t2 <= 1640.0)
    s1_legacy_enh = None
    for sid in ["S1", "S2"]:
        sc = sc_map[sid]
        for bmode, ltvt in modes:
            res = run_physics_guided_scenario_v2(
                S_obs, R_neg, alpha_4c, sc.w_op_passband, sc.polarity_sign, w_target_pos,
                solver_cfg, boundary_mode=bmode, lam_tvt=ltvt, seed=seed,
            )
            R = res["R_est"]
            S_enh = res["S_enh"]
            if sid == "S1" and bmode == "legacy_v1_sliced":
                s1_legacy_enh = S_enh
            if sid == "S1":
                profiles[f"S1_{bmode}_refl"] = [
                    round(float(np.sqrt(np.mean(R[i0 : min(len(t2), i0 + 10)] ** 2))), 4) for i0 in range(0, len(t2), 10)
                ]

            m_int = compute_section_metrics(f"{sid}_{bmode}", S_obs, S_enh, res["S_rec"], R, t2, 200.0, 1640.0)
            # Boundary-zone metrics: top collar [0:30] (0-64 ms), transition [30:60] (64-124 ms), bottom collar [-30:]
            top_rms_r = float(np.sqrt(np.mean(R[:30] ** 2)))
            bot_rms_r = float(np.sqrt(np.mean(R[-30:] ** 2)))
            trans_top_rms = float(np.sqrt(np.mean(R[30:60] ** 2)))
            int_rms_r = float(np.sqrt(np.mean(R[mt_int] ** 2)))
            # Artificial edge reflector check: max |S_enh| inside muted water-column top [0:25] (t <= 52 ms where S_obs ~ 0!)
            muted_top_s_rms = float(np.sqrt(np.mean(S_enh[:25] ** 2)))
            muted_top_s_max = float(np.max(np.abs(S_enh[:25])))
            # Step kink metric at t = 30 boundary: RMS(|R[30] - R[29]|) vs interior RMS(|diff_t R|)
            step_kink_top = float(np.sqrt(np.mean((R[30] - R[29]) ** 2)))
            step_kink_bot = float(np.sqrt(np.mean((R[-30] - R[-31]) ** 2)))
            int_dt_rms = float(np.sqrt(np.mean(np.diff(R[mt_int], axis=0) ** 2)))

            corr_vs_legacy = (
                float(np.corrcoef(S_enh[mt_int].ravel(), s1_legacy_enh[mt_int].ravel())[0, 1])
                if (sid == "S1" and s1_legacy_enh is not None)
                else np.nan
            )

            rows.append(
                {
                    "scenario": sid,
                    "boundary_mode": bmode,
                    "lam_tvt": ltvt,
                    "top_collar_0_64ms_R_rms": round(top_rms_r, 4),
                    "top_collar_ratio_vs_4c": round(top_rms_r / (float(np.sqrt(np.mean(R_4c_sc[:30] ** 2))) + 1e-12), 2),
                    "bot_collar_last60ms_R_rms": round(bot_rms_r, 4),
                    "transition_64_124ms_R_rms": round(trans_top_rms, 4),
                    "interior_R_rms": round(int_rms_r, 4),
                    "muted_top_S_enh_rms": round(muted_top_s_rms, 4),
                    "muted_top_S_enh_max": round(muted_top_s_max, 4),
                    "boundary_step_kink_top_ratio": round(step_kink_top / (int_dt_rms + 1e-12), 3),
                    "boundary_step_kink_bot_ratio": round(step_kink_bot / (int_dt_rms + 1e-12), 3),
                    "interior_f_centroid_hz": m_int["f_centroid_hz"],
                    "interior_acf_fwhm_ms": m_int["acf_fwhm_ms"],
                    "interior_rms_ratio": m_int["rms_ratio_vs_orig"],
                    "interior_rec_corr": m_int["rec_corr"],
                    "interior_lat_adj_corr": m_int["lateral_adj_corr"],
                    "interior_corr_vs_legacy_v1": round(corr_vs_legacy, 5) if np.isfinite(corr_vs_legacy) else np.nan,
                    "max_grad_norm": res["max_grad_norm"],
                }
            )

    # 2. Controlled synthetic edge-artifact & thin-bed smearing check (checks whether global TVt hurts 12 ms!)
    nt_s, nx_s = 256, 128
    Rt = np.zeros((nt_s, nx_s), dtype=np.float64)
    Rt[120, :] = +1.0
    Rt[126, :] = +1.0  # 12 ms same-polarity thin bed in interior
    Rt[245, :] = +1.0  # reflector very close to bottom boundary (11 samples from edge!)
    w_s1 = sc_map["S1"].w_op_passband
    unit_scale = float(np.max(np.abs(forward_convolve_np(np.eye(1, 61, 30).T, w_s1)[:, 0])) / 2.5)
    Sw = (forward_convolve_np(Rt, w_s1) / unit_scale).astype(np.float32)
    Rn_s, _ = tiled_inference_4c(model, -Sw, 128, 64, 0.05, 16)
    Rp_s, _ = tiled_inference_4c(model, Sw, 128, 64, 0.05, 16)
    a_s = float(np.sqrt(np.mean(Sw[95:165] ** 2)) / (np.sqrt(np.mean(forward_convolve_np(Rp_s, w_target_pos)[95:165] ** 2)) + 1e-12))

    syn_edge_rows = []
    for bmode, ltvt in modes:
        rs = run_physics_guided_scenario_v2(
            Sw, Rn_s, a_s, w_s1, -1, w_target_pos, solver_cfg, boundary_mode=bmode, lam_tvt=ltvt, seed=seed
        )
        tr_enh = rs["S_enh_geological"][:, 64]
        tr_r = rs["R_est"][:, 64]
        # 12 ms thin-bed valley-to-peak on S_enh (lower = sharper!)
        v2p_12ms = float(np.min(tr_enh[121:126]) / (min(tr_enh[120], tr_enh[126]) + 1e-12))
        # Artificial edge reflector in zero top collar [0:30]
        top_edge_max_r = float(np.max(np.abs(tr_r[:30])))
        top_edge_max_s = float(np.max(np.abs(tr_enh[:30])))
        # Bottom collar stability around real edge reflector at t=245
        bot_collar_max_r = float(np.max(np.abs(tr_r[226:])))
        syn_edge_rows.append(
            {
                "boundary_mode": bmode,
                "lam_tvt": ltvt,
                "syn_12ms_same_pol_v2p": round(v2p_12ms, 4),
                "syn_top_zero_collar_max_R": round(top_edge_max_r, 4),
                "syn_top_zero_collar_max_S": round(top_edge_max_s, 4),
                "syn_bot_collar_max_R": round(bot_collar_max_r, 4),
            }
        )

    ab_df = pd.DataFrame(rows)
    prof_df = pd.DataFrame(profiles)
    syn_df = pd.DataFrame(syn_edge_rows)
    ab_df.to_csv(tab_dir / "task1_boundary_ablation_il362.csv", index=False)
    prof_df.to_csv(tab_dir / "task1_boundary_rms_profiles.csv", index=False)
    syn_df.to_csv(tab_dir / "task1_synthetic_edge_and_thinbed_check.csv", index=False)
    return {"ab_df": ab_df, "prof_df": prof_df, "syn_df": syn_df}


if __name__ == "__main__":
    from seisres.welltie import pipeline

    ROOT = pipeline.find_project_root()
    out = run_task1_boundary_audit(ROOT, ROOT / "notebooks/stage5/corrected_validation/tables")
    print("=== Task 1 Boundary Regularization Ablation (IL 362) ===")
    cols = ["scenario", "boundary_mode", "top_collar_0_64ms_R_rms", "top_collar_ratio_vs_4c", "bot_collar_last60ms_R_rms", "muted_top_S_enh_max", "boundary_step_kink_top_ratio", "interior_f_centroid_hz", "interior_acf_fwhm_ms", "interior_rec_corr", "interior_corr_vs_legacy_v1"]
    print(out["ab_df"][cols].to_string(index=False))
    print("\n=== Synthetic Edge-Artifact & 12 ms Thin-Bed Smearing Check ===")
    print(out["syn_df"].to_string(index=False))
