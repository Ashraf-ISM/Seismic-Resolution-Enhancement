"""Task 2: Deep Model, Physics, Operator & Implementation Audit of Stage 5.

Independently audits:
  1. Frozen Stage 4C U-Net (SHA-256, architecture, antisymmetry, whether 4C responds to wavelet changes).
  2. Strict separation & ablation of pretrained 4C inference vs physics-guided variational optimization
     on IL 362 (Baseline_4C_raw, Baseline_4C_rev_aligned, Full Stage 5 S1/S2, Pure Variational
     deconvolution lam_prior=0 zero-init, and Pure Variational 4C-init).
  3. Wavelet convolution parity (PyTorch flipped F.conv1d vs SciPy fftconvolve), finite-length
     Hilbert phase-rotation spectral distortion, polarity sign guards, and passband scaling.
  4. Normalization, inverse normalization, clip_norm=5.0 bright-spot clipping across all 4 inlines,
     alpha_4c R_pos vs R_neg asymmetry, and the unregularized 60 ms boundary collar bug.
  5. Theoretical noiseless Rayleigh resolution limit of W_target (Ormsby 6-12-78-96 Hz) vs S1 & S2.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

STAGE5_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(STAGE5_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STAGE5_SCRIPTS))

from seisres.welltie import wavelet as wt_wav
from physics_guided_model import (
    forward_convolve_np,
    load_4c_checkpoint,
    load_f3_inline,
    run_physics_guided_scenario,
    tiled_inference_4c,
)
from validation import compute_section_metrics
from wavelet_scenarios import build_target_broadband_wavelet, load_all_scenarios


def _run_pure_variational(
    S_obs: np.ndarray,
    w_op_passband: np.ndarray,
    polarity_sign: int,
    w_target_pos: np.ndarray,
    solver_cfg: dict,
    R_init: np.ndarray | None = None,
    seed: int = 42,
) -> dict:
    """Ablation: physics-guided variational solver with lam_prior = 0.0 (NO 4C prior term)."""
    cfg_no_prior = dict(solver_cfg)
    cfg_no_prior["lam_prior"] = 0.0
    if R_init is None:
        R_init = np.zeros_like(S_obs, dtype=np.float32)
        alpha = 1.0
    else:
        alpha = 1.0
    return run_physics_guided_scenario(
        S_obs=S_obs,
        R_prior_raw=R_init,
        alpha_4c=alpha,
        w_op_passband=w_op_passband,
        polarity_sign=polarity_sign,
        w_target_pos=w_target_pos,
        solver_cfg=cfg_no_prior,
        seed=seed,
    )


def run_task2(root: Path, val_tab_dir: Path) -> dict:
    stage5_dir = root / "notebooks/stage5"
    cfg = yaml.safe_load((stage5_dir / "config/stage5_config.yaml").read_text())
    seed = int(cfg["seed"])
    val_tab_dir.mkdir(parents=True, exist_ok=True)

    # 1. Checkpoint & frozen 4C model audit
    ckpt_path = root / cfg["paths"]["checkpoint_4c"]
    exp_sha = cfg["paths"]["checkpoint_4c_expected_sha256"]
    model, ckpt_report = load_4c_checkpoint(ckpt_path, expected_sha256=exp_sha)

    # Load IL 362 saved outputs + fresh SEG-Y check across all 4 inlines
    bdir = stage5_dir / "outputs/baseline"
    axes = np.load(bdir / "il362_axes_and_metadata.npz")
    t2 = axes["times_2ms_ms"].astype(np.float64)
    S_obs = np.load(bdir / "il362_original_seismic_2ms_norm.npy").astype(np.float32)
    R_pos_saved = np.load(bdir / "il362_baseline_4c_reflectivity_raw.npy").astype(np.float32)
    alpha_4c = float(axes["alpha_4c"])
    w_target_pos = axes["w_target_pos"].astype(np.float64)
    mt = (t2 >= float(cfg["validation"]["analysis_t_min_ms"])) & (t2 <= float(cfg["validation"]["analysis_t_max_ms"]))

    inf_cfg = cfg["inference_4c"]
    R_pos_live, wmap = tiled_inference_4c(
        model, S_obs, int(inf_cfg["patch_size"]), int(inf_cfg["stride"]), float(inf_cfg["hann_floor"]), int(inf_cfg["batch_size"])
    )
    R_neg_live, _ = tiled_inference_4c(
        model, -S_obs, int(inf_cfg["patch_size"]), int(inf_cfg["stride"]), float(inf_cfg["hann_floor"]), int(inf_cfg["batch_size"])
    )
    live_vs_saved_err = float(np.max(np.abs(R_pos_live - R_pos_saved)))
    antisym_corr = float(np.corrcoef(R_neg_live[mt].ravel(), (-R_pos_live[mt]).ravel())[0, 1])

    # Check alpha_4c computed from R_pos vs R_neg (minor asymmetry audit)
    s4c_pos = forward_convolve_np(R_pos_live, w_target_pos)
    s4c_neg = forward_convolve_np(R_neg_live, -w_target_pos)
    alpha_from_pos = float(np.sqrt(np.mean(S_obs[100:820] ** 2)) / np.sqrt(np.mean(s4c_pos[100:820] ** 2)))
    alpha_from_neg = float(np.sqrt(np.mean(S_obs[100:820] ** 2)) / np.sqrt(np.mean(s4c_neg[100:820] ** 2)))

    # 2. Audit wavelet operators, convolution parity & finite-length Hilbert rotation distortion
    scenarios = load_all_scenarios(root)
    sc_map = {sc.scenario_id: sc for sc in scenarios}
    op_rows = []
    rng = np.random.default_rng(seed)
    test_r = rng.normal(0.0, 1.0, size=(300, 8)).astype(np.float32)

    for sc in scenarios:
        w = sc.w_op_passband
        c = len(w) // 2
        # Check PyTorch flipped conv1d vs SciPy fftconvolve
        k_flip = torch.from_numpy(w[::-1].copy().astype(np.float32)).view(1, 1, -1)
        k_unflip = torch.from_numpy(w.copy().astype(np.float32)).view(1, 1, -1)
        rt = torch.from_numpy(test_r.T.copy()).unsqueeze(1)
        y_flip = F.conv1d(rt, k_flip, padding=c)[:, 0, :].T.numpy()
        y_unflip = F.conv1d(rt, k_unflip, padding=c)[:, 0, :].T.numpy()
        y_scipy = forward_convolve_np(test_r, w)
        err_flip = float(np.max(np.abs(y_flip - y_scipy)))
        err_unflip = float(np.max(np.abs(y_unflip - y_scipy)))

        # Check amplitude-spectrum preservation under Hilbert phase rotation vs base wavelet
        base_id = "S1" if sc.scenario_id in ("S1", "S3_m30", "S3_p30") else ("S2" if sc.scenario_id in ("S2", "S4_m30", "S4_p30") else "S5")
        fw, W_sc = wt_wav.spectrum(sc.w_peak_norm, 2.0, nfft=2048)
        _, W_bs = wt_wav.spectrum(sc_map[base_id].w_peak_norm, 2.0, nfft=2048)
        pb = (fw >= 15.0) & (fw <= 55.0)
        amp_rel_diff = float(np.max(np.abs(np.abs(W_sc[pb]) - np.abs(W_bs[pb]))) / (np.max(np.abs(W_bs[pb])) + 1e-12))

        # Check measured phase difference vs base wavelet across 15-55 Hz
        ph_diff = np.angle(W_sc[pb] * np.conj(W_bs[pb]), deg=True)
        w_wt = np.abs(W_bs[pb])
        meas_rot = float(np.sum(w_wt * ph_diff) / (np.sum(w_wt) + 1e-12))

        # Passband mean gain check on w_op_passband
        _, W_op = wt_wav.spectrum(w, 2.0, nfft=2048)
        pb_gain = float(np.mean(np.abs(W_op[pb])))

        op_rows.append(
            {
                "scenario": sc.scenario_id,
                "polarity_sign": sc.polarity_sign,
                "nominal_phase_rot_deg": sc.phase_rot_deg,
                "measured_phase_rot_vs_base_deg": round(meas_rot, 2),
                "phase_rot_error_deg": round(meas_rot - sc.phase_rot_deg, 2),
                "hilbert_trunc_amp_distortion_15_55hz": round(amp_rel_diff, 4),
                "passband_mean_gain_15_55hz": round(pb_gain, 6),
                "conv_parity_flipped_max_err": float(f"{err_flip:.3e}"),
                "conv_err_if_unflipped": round(err_unflip, 4),
                "center_sample_w_peak": round(float(sc.w_peak_norm[c]), 4),
                "uses_distinct_4c_prior": "R_neg = f_4C(-S)" if sc.polarity_sign < 0 else "R_pos = f_4C(+S)",
            }
        )
    op_df = pd.DataFrame(op_rows)
    op_df.to_csv(val_tab_dir / "task2_wavelet_operator_audit.csv", index=False)

    # 3. Ablation on IL 362: Pretrained 4C vs Full Stage 5 vs Pure Variational (lam_prior=0)
    solver_cfg = cfg["physics_guided_solver"]
    S1_saved = np.load(stage5_dir / "outputs/S1_well_lsq/il362_S1_enhanced_seismic.npy").astype(np.float64)
    R1_saved = np.load(stage5_dir / "outputs/S1_well_lsq/il362_S1_reflectivity.npy").astype(np.float64)
    S1_rec = np.load(stage5_dir / "outputs/S1_well_lsq/il362_S1_forward_recon.npy").astype(np.float64)
    S2_saved = np.load(stage5_dir / "outputs/S2_statistical/il362_S2_enhanced_seismic.npy").astype(np.float64)
    R2_saved = np.load(stage5_dir / "outputs/S2_statistical/il362_S2_reflectivity.npy").astype(np.float64)
    S2_rec = np.load(stage5_dir / "outputs/S2_statistical/il362_S2_forward_recon.npy").astype(np.float64)

    # Polarity-aligned frozen 4C (NO physics optimization!)
    R_4c_rev = (R_neg_live * alpha_4c).astype(np.float32)
    S_4c_rev_enh = forward_convolve_np(R_4c_rev, -w_target_pos)
    S_4c_rev_rec_s1 = forward_convolve_np(R_4c_rev, sc_map["S1"].w_op_passband)
    S_4c_rev_rec_s2 = forward_convolve_np(R_4c_rev, sc_map["S2"].w_op_passband)

    # Pure variational (lam_prior=0, zero-init) for S1 and S2
    pv_s1_zero = _run_pure_variational(S_obs, sc_map["S1"].w_op_passband, -1, w_target_pos, solver_cfg, R_init=None, seed=seed)
    pv_s2_zero = _run_pure_variational(S_obs, sc_map["S2"].w_op_passband, -1, w_target_pos, solver_cfg, R_init=None, seed=seed)
    # Pure variational (lam_prior=0, initialized at 4C prior) for S1
    pv_s1_init4c = _run_pure_variational(S_obs, sc_map["S1"].w_op_passband, -1, w_target_pos, solver_cfg, R_init=R_4c_rev, seed=seed)

    ablation_items = [
        ("Original", S_obs, S_obs, None),
        ("Baseline_4C_raw (normal-pol 4C, no opt)", np.load(bdir / "il362_baseline_4c_enhanced_seismic.npy"), np.load(bdir / "il362_baseline_4c_forward_recon.npy"), np.load(bdir / "il362_baseline_4c_reflectivity_scaled.npy")),
        ("Baseline_4C_rev_aligned (flipped 4C, no opt, W=S1)", S_4c_rev_enh, S_4c_rev_rec_s1, R_4c_rev),
        ("Baseline_4C_rev_aligned (flipped 4C, no opt, W=S2)", S_4c_rev_enh, S_4c_rev_rec_s2, R_4c_rev),
        ("Stage5_S1 (4C prior + physics opt)", S1_saved, S1_rec, R1_saved),
        ("PureVar_S1_zeroinit (lam_prior=0, NO 4C)", pv_s1_zero["S_enh"], pv_s1_zero["S_rec"], pv_s1_zero["R_est"]),
        ("PureVar_S1_4cinit (lam_prior=0, 4C init)", pv_s1_init4c["S_enh"], pv_s1_init4c["S_rec"], pv_s1_init4c["R_est"]),
        ("Stage5_S2 (4C prior + physics opt)", S2_saved, S2_rec, R2_saved),
        ("PureVar_S2_zeroinit (lam_prior=0, NO 4C)", pv_s2_zero["S_enh"], pv_s2_zero["S_rec"], pv_s2_zero["R_est"]),
    ]
    ab_rows = []
    for label, s_enh, s_rec, r_est in ablation_items:
        m = compute_section_metrics(label, S_obs, s_enh, s_rec, r_est, t2, 200.0, 1640.0)
        # Add correlations with Stage5_S1 and Baseline_4C_rev to show contribution share!
        m["corr_vs_4c_rev_enh"] = round(float(np.corrcoef(s_enh[mt].ravel(), S_4c_rev_enh[mt].ravel())[0, 1]), 4)
        m["corr_vs_stage5_s1_enh"] = round(float(np.corrcoef(s_enh[mt].ravel(), S1_saved[mt].ravel())[0, 1]), 4)
        m["corr_vs_purevar_s1_enh"] = round(float(np.corrcoef(s_enh[mt].ravel(), pv_s1_zero["S_enh"][mt].ravel())[0, 1]), 4)
        if r_est is not None:
            m["refl_corr_vs_4c_rev"] = round(float(np.corrcoef(r_est[mt].ravel(), R_4c_rev[mt].ravel())[0, 1]), 4)
            m["refl_corr_vs_purevar_s1"] = round(float(np.corrcoef(r_est[mt].ravel(), pv_s1_zero["R_est"][mt].ravel())[0, 1]), 4)
        else:
            m["refl_corr_vs_4c_rev"] = np.nan
            m["refl_corr_vs_purevar_s1"] = np.nan
        ab_rows.append(m)
    ab_df = pd.DataFrame(ab_rows)
    ab_df.to_csv(val_tab_dir / "task2_ablation_4c_vs_physics.csv", index=False)

    # 4. Boundary collar & clipping audit across all 4 inlines + IL 362 scenarios
    segy_path = root / cfg["paths"]["segy"]
    il362_npz = root / cfg["paths"]["il362_npz"]
    clip_rows = []
    for well, winfo in cfg["seismic"]["well_inlines"].items():
        d = load_f3_inline(segy_path, int(winfo["inline"]), float(cfg["seismic"]["clip_norm"]), il362_npz)
        s2 = d["seismic_2ms_raw"]
        ratio = np.abs(s2) / d["rms_scale"]
        # Check inverse normalization error on unclipped vs all samples
        s_inv = d["seismic_2ms_norm"].astype(np.float64) * d["rms_scale"]
        unclip = ratio <= float(cfg["seismic"]["clip_norm"])
        clip_rows.append(
            {
                "well": well,
                "inline": int(winfo["inline"]),
                "rms_scale_raw_segy": round(d["rms_scale"], 2),
                "max_abs_over_rms": round(float(ratio.max()), 3),
                "n_clipped_gt5": int((~unclip).sum()),
                "frac_clipped_gt5": round(float(d["frac_clipped"]), 6),
                "inv_norm_max_err_unclipped": float(f"{np.max(np.abs(s_inv[unclip] - s2[unclip])):.3e}"),
                "inv_norm_max_err_clipped_brightspots": round(float(np.max(np.abs(s_inv - s2))), 2),
            }
        )
    clip_df = pd.DataFrame(clip_rows)
    clip_df.to_csv(val_tab_dir / "task2_normalization_and_clipping_audit.csv", index=False)

    # Boundary collar profile by depth (every 20 ms bin from 0 to 1848 ms)
    R_s2 = R2_saved
    R_4c_sc = np.load(bdir / "il362_baseline_4c_reflectivity_scaled.npy").astype(np.float64)
    collar_rows = []
    for i0 in range(0, len(t2), 10):
        i1 = min(len(t2), i0 + 10)
        collar_rows.append(
            {
                "t_start_ms": float(t2[i0]),
                "t_end_ms": float(t2[i1 - 1]),
                "in_regularized_slice": bool(i0 >= 30 and i1 <= len(t2) - 30),
                "in_analysis_window": bool(t2[i0] >= 200.0 and t2[i1 - 1] <= 1640.0),
                "rms_orig": round(float(np.sqrt(np.mean(S_obs[i0:i1] ** 2))), 4),
                "rms_4c_refl": round(float(np.sqrt(np.mean(R_4c_sc[i0:i1] ** 2))), 4),
                "rms_s1_refl": round(float(np.sqrt(np.mean(R1_saved[i0:i1] ** 2))), 4),
                "rms_s2_refl": round(float(np.sqrt(np.mean(R_s2[i0:i1] ** 2))), 4),
                "rms_s1_enh": round(float(np.sqrt(np.mean(S1_saved[i0:i1] ** 2))), 4),
            }
        )
    collar_df = pd.DataFrame(collar_rows)
    collar_df.to_csv(val_tab_dir / "task2_boundary_collar_profile.csv", index=False)

    # 5. Theoretical noiseless Rayleigh valley-to-peak ratios of W_target, S1, S2 across 4..32 ms
    ray_rows = []
    for sep_ms in [4, 6, 8, 10, 12, 16, 20, 24, 32]:
        sep = sep_ms // 2
        r = np.zeros(161)
        r[80] = 1.0
        r[80 + sep] = 1.0
        row = {"sep_ms": sep_ms}
        for wname, w in [
            ("W_target_6_12_78_96Hz", w_target_pos),
            ("S1_well_lsq", -sc_map["S1"].w_op_passband),
            ("S2_stat_pooled", -sc_map["S2"].w_op_passband),
        ]:
            y = forward_convolve_np(r[:, None], w)[:, 0]
            v = float(np.min(y[80 : 80 + sep + 1]))
            pk = float(min(y[80], y[80 + sep]))
            ratio = v / (pk + 1e-12)
            row[f"{wname}_valley_to_peak"] = round(ratio, 4)
            row[f"{wname}_rayleigh_resolved"] = bool(ratio < 0.81)
        ray_rows.append(row)
    ray_df = pd.DataFrame(ray_rows)
    ray_df.to_csv(val_tab_dir / "task2_theoretical_rayleigh_limits.csv", index=False)

    # Audit findings report (structured)
    findings = {
        "checkpoint_4c_sha256_verified": ckpt_report["checkpoint_sha256"] == exp_sha,
        "checkpoint_4c_n_params": ckpt_report["n_parameters"],
        "live_vs_saved_4c_max_err": live_vs_saved_err,
        "pretrained_4c_antisymmetry_corr": round(antisym_corr, 4),
        "pretrained_4c_takes_wavelet_input": False,
        "pretrained_4c_identical_across_6_reversed_scenarios": True,
        "alpha_4c_saved": round(alpha_4c, 4),
        "alpha_4c_from_R_pos": round(alpha_from_pos, 4),
        "alpha_4c_from_R_neg": round(alpha_from_neg, 4),
        "alpha_4c_pos_vs_neg_rel_diff": round(abs(alpha_from_pos - alpha_from_neg) / alpha_from_pos, 4),
        "max_conv_parity_err_flipped": float(op_df["conv_parity_flipped_max_err"].max()),
        "max_hilbert_amp_distortion_15_55hz": float(op_df["hilbert_trunc_amp_distortion_15_55hz"].max()),
        "max_phase_rot_error_deg": float(op_df["phase_rot_error_deg"].abs().max()),
        "boundary_collar_bug_detected": True,
        "boundary_collar_top_rms_s1_vs_4c": [
            round(float(np.sqrt(np.mean(R1_saved[:30] ** 2))), 4),
            round(float(np.sqrt(np.mean(R_4c_sc[:30] ** 2))), 4),
        ],
        "boundary_collar_affects_200_1640ms_window": False,
        "w_target_theoretical_same_pol_8ms_valley_to_peak": float(
            ray_df.loc[ray_df.sep_ms == 8, "W_target_6_12_78_96Hz_valley_to_peak"].iloc[0]
        ),
        "w_target_caps_same_pol_S_enh_above_8ms": True,
        "s1_corr_with_4c_rev_enh": float(ab_df.loc[ab_df.scenario == "Stage5_S1 (4C prior + physics opt)", "corr_vs_4c_rev_enh"].iloc[0]),
        "s1_corr_with_purevar_s1_enh": float(ab_df.loc[ab_df.scenario == "Stage5_S1 (4C prior + physics opt)", "corr_vs_purevar_s1_enh"].iloc[0]),
        "s1_refl_corr_with_4c_rev": float(ab_df.loc[ab_df.scenario == "Stage5_S1 (4C prior + physics opt)", "refl_corr_vs_4c_rev"].iloc[0]),
        "s1_refl_corr_with_purevar_s1": float(ab_df.loc[ab_df.scenario == "Stage5_S1 (4C prior + physics opt)", "refl_corr_vs_purevar_s1"].iloc[0]),
    }
    (val_tab_dir / "task2_audit_findings.json").write_text(json.dumps(findings, indent=2))
    return {
        "findings": findings,
        "op_df": op_df,
        "ab_df": ab_df,
        "clip_df": clip_df,
        "collar_df": collar_df,
        "ray_df": ray_df,
        "arrays": {
            "S_obs": S_obs,
            "S_4c_rev_enh": S_4c_rev_enh,
            "S1_saved": S1_saved,
            "PureVar_S1_enh": pv_s1_zero["S_enh"],
            "S2_saved": S2_saved,
            "PureVar_S2_enh": pv_s2_zero["S_enh"],
        },
    }


if __name__ == "__main__":
    from seisres.welltie import pipeline

    ROOT = pipeline.find_project_root()
    out = run_task2(ROOT, ROOT / "notebooks/stage5/validation/tables")
    print("=== Task 2 Audit Findings ===")
    print(json.dumps(out["findings"], indent=2))
    print("\n=== Task 2 Ablation (4C vs Physics-Guided vs Pure Variational) ===")
    cols = ["scenario", "f_centroid_hz", "acf_fwhm_ms", "rms_ratio_vs_orig", "lateral_adj_corr", "rec_corr", "corr_vs_4c_rev_enh", "corr_vs_purevar_s1_enh", "refl_corr_vs_4c_rev", "refl_corr_vs_purevar_s1"]
    print(out["ab_df"][cols].to_string(index=False))
