"""Master deterministic runner for Stage 5: Scenario-Based Physics-Guided Seismic Resolution Enhancement.

Executes:
  1. Stage 4C checkpoint inspection & read-only SHA-256 lock.
  2. Verification of all 7 wavelet scenarios (S1, S2, S3_-30, S3_+30, S4_-30, S4_+30, S5).
  3. Frozen Stage 4C baseline + all 7 physics-guided scenarios across all 4 F3 well inlines
     (IL 362 [primary], IL 722, IL 442, IL 244).
  4. Quantitative validation (Section 8A-8D), controlled synthetic thin-bed wedge benchmark,
     4-well geological validation (Section 9, with LOWO leakage check), and cross-scenario
     uncertainty/robustness analysis (Section 11).
  5. All 12 publication-quality 300-DPI figures (including the 9-column × 2-interval Master Figure
     and 8-panel diagnostic sheets for Baseline 4C and every scenario).
"""

from __future__ import annotations

import datetime
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
import torch
import yaml

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from seisres.welltie import pipeline

from physics_guided_model import (
    compute_baseline_4c,
    load_4c_checkpoint,
    load_f3_inline,
    run_physics_guided_scenario,
    sha256_file,
)
from validation import (
    WELLS,
    compute_section_metrics,
    compute_uncertainty_and_robustness,
    run_multiwell_validation,
    run_synthetic_wedge_benchmark,
)
from visualization import (
    plot_master_comparison_figure,
    plot_scenario_8panel,
    plot_synthetic_wedge_figure,
    plot_uncertainty_and_robustness,
    plot_well_validation_4wells,
)
from wavelet_scenarios import (
    build_target_broadband_wavelet,
    load_all_scenarios,
    save_scenarios_summary,
)


def main() -> dict:
    t_all = time.time()
    root = pipeline.find_project_root()
    s5_dir = root / "notebooks/stage5"
    cfg = yaml.safe_load((s5_dir / "config/stage5_config.yaml").read_text())
    seed = int(cfg["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)

    out_dir = s5_dir / "outputs"
    fig_dir = s5_dir / "figures"
    tab_dir = s5_dir / "tables"
    for p in (out_dir, fig_dir, tab_dir):
        p.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ 1. Checkpoint inspection
    ckpt_path = root / cfg["paths"]["checkpoint_4c"]
    exp_sha = cfg["paths"]["checkpoint_4c_expected_sha256"]
    print("[1/7] Inspecting & strictly loading frozen Stage 4C checkpoint...")
    model, ckpt_report = load_4c_checkpoint(ckpt_path, expected_sha256=exp_sha)
    (tab_dir / "checkpoint_4c_inspection.json").write_text(json.dumps(ckpt_report, indent=2))
    print(f"      Loaded UNetSmall ({ckpt_report['n_parameters']:,} params), epoch {ckpt_report['epoch']}, SHA256 verified.")

    # ------------------------------------------------------------------ 2. Wavelet scenarios
    print("[2/7] Loading & verifying all 7 Stage 5 wavelet scenarios + target broadband wavelet...")
    tcfg = cfg["target_wavelet"]
    pb_hz = tuple(float(x) for x in tcfg["passband_norm_hz"])
    w_target_pos, t_wav_ms = build_target_broadband_wavelet(
        dt_ms=float(tcfg["dt_ms"]),
        length=int(tcfg["length_samples"]),
        f1=float(tcfg["f1_hz"]),
        f2=float(tcfg["f2_hz"]),
        f3=float(tcfg["f3_hz"]),
        f4=float(tcfg["f4_hz"]),
        passband_norm_hz=pb_hz,
    )
    scenarios = load_all_scenarios(root, passband_norm_hz=pb_hz)
    save_scenarios_summary(scenarios, w_target_pos, tab_dir / "wavelet_scenarios_summary.json")
    pd.DataFrame(json.loads((tab_dir / "wavelet_scenarios_summary.json").read_text())).to_csv(
        tab_dir / "wavelet_scenarios_summary.csv", index=False
    )
    w_s5_op = next(sc for sc in scenarios if sc.scenario_id == "S5").w_op_passband
    print(f"      Verified {len(scenarios)} scenarios (no double reversal / phase errors).")

    # ------------------------------------------------------------------ 3. Run all 4 well inlines
    print("[3/7] Running Baseline 4C + all 7 physics-guided scenarios across 4 F3 well inlines...")
    segy_path = root / cfg["paths"]["segy"]
    il362_npz = root / cfg["paths"]["il362_npz"]
    inf_cfg = cfg["inference_4c"]
    solver_cfg = cfg["physics_guided_solver"]
    val_cfg = cfg["validation"]

    well_inline_results = {}
    all_inline_metrics = []

    for well in WELLS:
        winfo = cfg["seismic"]["well_inlines"][well]
        il_num = int(winfo["inline"])
        w_xl = int(winfo["crossline"])
        print(f"  -> Inline {il_num} (well {well} at XL {w_xl})...")

        il_data = load_f3_inline(
            segy_path, il_num, clip_norm=float(cfg["seismic"]["clip_norm"]), il362_npz_path=il362_npz
        )
        S_obs = il_data["seismic_2ms_norm"]
        t2 = il_data["times_2ms_ms"]

        # Frozen Baseline 4C
        base = compute_baseline_4c(model, S_obs, w_target_pos, w_s5_op, inf_cfg)

        # Metrics for Original and Baseline 4C
        m_orig = compute_section_metrics(
            "Original", S_obs, S_obs, S_obs, None, t2,
            float(val_cfg["analysis_t_min_ms"]), float(val_cfg["analysis_t_max_ms"]),
        )
        m_base = compute_section_metrics(
            "Baseline_4C", S_obs, base["S_enh"], base["S_rec"], base["R_4c_scaled"], t2,
            float(val_cfg["analysis_t_min_ms"]), float(val_cfg["analysis_t_max_ms"]),
        )
        for row in (m_orig, m_base):
            row["inline"] = il_num
            row["well"] = well
            all_inline_metrics.append(row)

        # All 7 wavelet scenarios (identical input, identical weights, identical alpha_4c, identical solver)
        scen_results = {}
        for sc in scenarios:
            Rp = base["R_neg_raw"] if sc.polarity_sign < 0 else base["R_pos_raw"]
            sres = run_physics_guided_scenario(
                S_obs=S_obs,
                R_prior_raw=Rp,
                alpha_4c=base["alpha_4c"],
                w_op_passband=sc.w_op_passband,
                polarity_sign=sc.polarity_sign,
                w_target_pos=w_target_pos,
                solver_cfg=solver_cfg,
                seed=seed,
            )
            scen_results[sc.scenario_id] = sres
            ms = compute_section_metrics(
                sc.scenario_id, S_obs, sres["S_enh"], sres["S_rec"], sres["R_est"], t2,
                float(val_cfg["analysis_t_min_ms"]), float(val_cfg["analysis_t_max_ms"]),
            )
            ms["inline"] = il_num
            ms["well"] = well
            all_inline_metrics.append(ms)

        well_inline_results[well] = {
            "well": well,
            "well_xl": w_xl,
            "inline_data": il_data,
            "baseline": base,
            "scenarios": scen_results,
        }

        # Save complete primary IL 362 outputs into the exact Section 12 folder hierarchy
        if il_num == int(cfg["seismic"]["primary_inline"]):
            bdir = out_dir / "baseline"
            bdir.mkdir(parents=True, exist_ok=True)
            np.save(bdir / "il362_original_seismic_2ms_norm.npy", S_obs)
            np.save(bdir / "il362_baseline_4c_reflectivity_raw.npy", base["R_pos_raw"])
            np.save(bdir / "il362_baseline_4c_reflectivity_scaled.npy", base["R_4c_scaled"])
            np.save(bdir / "il362_baseline_4c_enhanced_seismic.npy", base["S_enh"])
            np.save(bdir / "il362_baseline_4c_forward_recon.npy", base["S_rec"])
            np.save(bdir / "il362_baseline_4c_difference.npy", base["S_diff"])
            np.savez_compressed(
                bdir / "il362_axes_and_metadata.npz",
                times_2ms_ms=t2,
                times_4ms_ms=il_data["times_4ms_ms"],
                crosslines=il_data["crosslines"],
                rms_scale=il_data["rms_scale"],
                alpha_4c=base["alpha_4c"],
                w_target_pos=w_target_pos,
                t_wav_ms=t_wav_ms,
            )
            (bdir / "baseline_metadata.json").write_text(
                json.dumps(
                    {
                        "inline": il_num,
                        "rms_scale": il_data["rms_scale"],
                        "alpha_4c": base["alpha_4c"],
                        "antisymmetry_corr": base["antisymmetry_corr"],
                        "checkpoint_sha256": ckpt_report["checkpoint_sha256"],
                        "metrics": m_base,
                    },
                    indent=2,
                )
            )

            for sc in scenarios:
                sdir = out_dir / sc.group_dir
                sdir.mkdir(parents=True, exist_ok=True)
                sr = scen_results[sc.scenario_id]
                prefix = f"il362_{sc.scenario_id}"
                np.save(sdir / f"{prefix}_reflectivity.npy", sr["R_est"])
                np.save(sdir / f"{prefix}_enhanced_seismic.npy", sr["S_enh"])
                np.save(sdir / f"{prefix}_forward_recon.npy", sr["S_rec"])
                np.save(sdir / f"{prefix}_difference.npy", sr["S_diff"])
                np.save(sdir / f"{prefix}_wavelet_peak_norm.npy", sc.w_peak_norm)
                np.save(sdir / f"{prefix}_wavelet_op_passband.npy", sc.w_op_passband)
                (sdir / f"{prefix}_metadata.json").write_text(
                    json.dumps(
                        {
                            "scenario_id": sc.scenario_id,
                            "description": sc.description,
                            "polarity": sc.polarity_name,
                            "polarity_sign": sc.polarity_sign,
                            "phase_rot_deg": sc.phase_rot_deg,
                            "source_wavelet_file": sc.source_file,
                            "wavelet_summary": sc.spectral_summary,
                            "conv_parity_err": sr["conv_parity_err"],
                            "elapsed_s": sr["elapsed_s"],
                            "loss_history": sr["loss_history"],
                        },
                        indent=2,
                    )
                )

    all_metrics_df = pd.DataFrame(all_inline_metrics)
    all_metrics_df.to_csv(tab_dir / "all_inlines_quantitative_metrics.csv", index=False)
    il362_metrics_df = all_metrics_df[all_metrics_df.inline == 362].reset_index(drop=True)
    il362_metrics_df.to_csv(tab_dir / "il362_quantitative_metrics.csv", index=False)

    # Cross-inline stability table (mean & std across the 4 well inlines per scenario)
    cross_il_df = (
        all_metrics_df.groupby("scenario", as_index=False)
        .agg(
            f_centroid_mean=("f_centroid_hz", "mean"),
            f_centroid_sd=("f_centroid_hz", "std"),
            rms_ratio_mean=("rms_ratio_vs_orig", "mean"),
            rms_ratio_sd=("rms_ratio_vs_orig", "std"),
            rec_corr_mean=("rec_corr", "mean"),
            rec_corr_sd=("rec_corr", "std"),
            lat_corr_mean=("lateral_adj_corr", "mean"),
            lat_corr_sd=("lateral_adj_corr", "std"),
            acf_fwhm_mean=("acf_fwhm_ms", "mean"),
            acf_fwhm_sd=("acf_fwhm_ms", "std"),
        )
    )
    cross_il_df.to_csv(tab_dir / "cross_inline_stability.csv", index=False)

    # ------------------------------------------------------------------ 4. Synthetic thin-bed wedge benchmark
    print("[4/7] Running controlled synthetic thin-bed wedge benchmark (opposite & same polarity)...")
    wedge_df, wedge_sections = run_synthetic_wedge_benchmark(
        model, scenarios, w_target_pos, inf_cfg, solver_cfg, seed=seed
    )
    wedge_df.to_csv(tab_dir / "synthetic_wedge_benchmark.csv", index=False)

    # ------------------------------------------------------------------ 5. 4-well geological validation
    print("[5/7] Running 4-well geological validation (F02-1, F03-2, F03-4, F06-1; dual TDR + LOWO check)...")
    well_val_df, well_plot_bundles = run_multiwell_validation(
        root, well_inline_results, scenarios, w_target_pos, solver_cfg, seed=seed
    )
    well_val_df.to_csv(tab_dir / "well_validation_4wells.csv", index=False)

    # ------------------------------------------------------------------ 6. Uncertainty & robustness
    print("[6/7] Computing cross-scenario uncertainty, phase/spectral sensitivity & robustness...")
    il362_res = well_inline_results["F02-1"]
    unc_res = compute_uncertainty_and_robustness(
        il362_res, scenarios, well_val_df,
        float(val_cfg["analysis_t_min_ms"]), float(val_cfg["analysis_t_max_ms"]),
    )
    unc_res["pair_seis_corr"].to_csv(tab_dir / "pairwise_seismic_corr_il362.csv")
    unc_res["pair_refl_corr"].to_csv(tab_dir / "pairwise_reflectivity_corr_il362.csv")
    pooled_well_frames = []
    for tdr_k, df_w in unc_res["well_summary"].items():
        d_tmp = df_w.copy()
        d_tmp.insert(0, "tdr_mode", tdr_k)
        pooled_well_frames.append(d_tmp)
    pd.concat(pooled_well_frames, ignore_index=True).to_csv(tab_dir / "well_validation_pooled_by_tdr.csv", index=False)
    (tab_dir / "uncertainty_robustness_summary.json").write_text(json.dumps(unc_res["stats"], indent=2))

    # ------------------------------------------------------------------ 7. Publication figures (300 DPI)
    print("[7/7] Rendering all 12 publication-quality 300-DPI figures...")
    S_orig_362 = il362_res["inline_data"]["seismic_2ms_norm"]
    t2_362 = il362_res["inline_data"]["times_2ms_ms"]
    xl_362 = il362_res["inline_data"]["crosslines"]
    # Fixed identical clip limit across ALL scenarios (P99.0 of original normalized IL 362; NO per-scenario AGC!)
    m_clip = (t2_362 >= 200.0) & (t2_362 <= 1640.0)
    c_lim = round(float(np.percentile(np.abs(S_orig_362[m_clip]), 99.0)), 2)

    zoom1 = cfg["seismic"]["zoom_intervals"]["interval_1_clinoforms_F021"]
    fig_paths = []

    # Master figure (MOST IMPORTANT)
    fig_paths.append(
        plot_master_comparison_figure(
            il362_res, scenarios, cfg["seismic"]["zoom_intervals"], c_lim,
            fig_dir / "fig_01_master_comparison_all_scenarios.png",
        )
    )
    # 4-well validation figure
    fig_paths.append(
        plot_well_validation_4wells(well_plot_bundles, well_val_df, fig_dir / "fig_02_well_validation_4wells.png")
    )
    # Synthetic thin-bed wedge figure
    fig_paths.append(
        plot_synthetic_wedge_figure(wedge_df, wedge_sections, fig_dir / "fig_03_synthetic_wedge_resolution.png")
    )
    # Uncertainty & robustness summary figure
    fig_paths.append(
        plot_uncertainty_and_robustness(
            il362_res, unc_res, il362_metrics_df, zoom1, c_lim,
            fig_dir / "fig_04_uncertainty_and_robustness.png",
        )
    )

    # 8-panel diagnostic figure for Baseline 4C and EVERY scenario (7 scenarios + Baseline = 8 sheets)
    m_map = il362_metrics_df.set_index("scenario").to_dict(orient="index")
    w_s5_peak = next(sc for sc in scenarios if sc.scenario_id == "S5").w_peak_norm
    fig_paths.append(
        plot_scenario_8panel(
            "Baseline_4C", "Baseline 4C (Frozen UNetSmall, no physics optimization)",
            S_orig_362, il362_res["baseline"]["S_enh"], il362_res["baseline"]["S_rec"],
            w_s5_peak, t_wav_ms, t2_362, xl_362, zoom1, c_lim, m_map["Baseline_4C"],
            fig_dir / "fig_scenario_Baseline_4C.png",
        )
    )
    for sc in scenarios:
        sr = il362_res["scenarios"][sc.scenario_id]
        fig_paths.append(
            plot_scenario_8panel(
                sc.scenario_id, sc.short_label,
                S_orig_362, sr["S_enh"], sr["S_rec"],
                sc.w_peak_norm, sc.t_ms, t2_362, xl_362, zoom1, c_lim, m_map[sc.scenario_id],
                fig_dir / f"fig_scenario_{sc.scenario_id}.png",
            )
        )

    # Re-verify Stage 4C checkpoint SHA-256 unchanged!
    sha_after = sha256_file(ckpt_path)
    assert sha_after == exp_sha, "Stage 4C checkpoint hash changed!"

    manifest = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_total_s": round(time.time() - t_all, 1),
        "seed": seed,
        "display_clip_fixed_identical": c_lim,
        "checkpoint_4c_sha256_before_and_after": sha_after,
        "checkpoint_4c_preserved_unmodified": True,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "torch": torch.__version__,
            "segyio": importlib.metadata.version("segyio"),
            "lasio": importlib.metadata.version("lasio"),
        },
        "figures": [str(p.relative_to(root)) for p in fig_paths],
        "tables": [str(p.relative_to(root)) for p in sorted(tab_dir.glob("*"))],
    }
    (s5_dir / "stage5_run_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nStage 5 complete in {manifest['elapsed_total_s']}s. 4C checkpoint SHA-256 preserved.")
    print(f"Generated {len(fig_paths)} figures (300 DPI) and {len(manifest['tables'])} tables.")
    return manifest


if __name__ == "__main__":
    main()
