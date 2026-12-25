"""Tasks 3 & 4: Dual-Output Retention (S_enh, R_est, R_uncertainty, R_mask) &
Complete Regression Suite comparing Corrected Stage 5 (v2) vs Previous Stage 5 (v1)
vs Frozen Stage 4C Baseline across all synthetic, noise, spectral, amplitude,
continuity, and four-well (TDR-A & TDR-B) benchmarks.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.ndimage import uniform_filter
from scipy.signal import butter, fftconvolve, find_peaks, sosfiltfilt, welch

HERE = Path(__file__).resolve().parent
STAGE5_SCRIPTS = HERE.parents[1] / "scripts"
VAL_SCRIPTS = HERE.parents[1] / "validation/scripts"
for p in (str(HERE), str(STAGE5_SCRIPTS), str(VAL_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from seisres.welltie import pipeline, tie
from seisres.welltie import wavelet as wt_wav
from physics_guided_model import forward_convolve_np, load_4c_checkpoint, tiled_inference_4c
from physics_guided_model_v2 import (
    compute_baseline_4c_v2,
    compute_reflectivity_uncertainty_and_mask,
    load_f3_inline_v2,
    run_physics_guided_scenario_v2,
)
from task1_scenario_sensitivity import SCENARIO_ORDER, load_saved_il362_outputs
from task3_synthetic_thinbed_benchmark import BED_TYPES, INTERIOR_SLICE_X, SEPARATIONS_MS, SNR_LEVELS_DB, TRACES_PER_SEP, _evaluate_panel
from task4_freq_amp_validation import FREQ_BANDS_HZ, _bandpass_4ms, _welch_psd
from task5_f3_well_validation import _paired_block_bootstrap_delta
from validation import WELLS, compute_section_metrics
from wavelet_scenarios import build_target_broadband_wavelet, load_all_scenarios, load_lowo_2ms_wavelets


def _loc_rms_corr(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    la = np.sqrt(np.maximum(uniform_filter(a.astype(np.float64) ** 2, size=(31, 25), mode="nearest"), 0.0))
    lb = np.sqrt(np.maximum(uniform_filter(b.astype(np.float64) ** 2, size=(31, 25), mode="nearest"), 0.0))
    v = la > 0.25 * float(np.median(la))
    return float(np.corrcoef(la[v], lb[v])[0, 1]), float(np.median(lb[v] / (la[v] + 1e-12)))


def run_tasks3_4_regression(
    root: Path,
    out_root: Path,
    boundary_mode: str,
    lam_tvt: float,
    clip_mode: str,
) -> dict:
    t0 = time.time()
    stage5_dir = root / "notebooks/stage5"
    cfg = yaml.safe_load((stage5_dir / "config/stage5_config.yaml").read_text())
    seed = int(cfg["seed"])

    tab_dir = out_root / "tables"
    arr_dir = out_root / "outputs"
    tab_dir.mkdir(parents=True, exist_ok=True)
    arr_dir.mkdir(parents=True, exist_ok=True)

    model, _ = load_4c_checkpoint(
        root / cfg["paths"]["checkpoint_4c"], expected_sha256=cfg["paths"]["checkpoint_4c_expected_sha256"]
    )
    scenarios = load_all_scenarios(root)
    sc_map = {sc.scenario_id: sc for sc in scenarios}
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
    w_tgt_4ms, _ = build_target_broadband_wavelet(dt_ms=4.0, length=31, f1=6.0, f2=12.0, f3=78.0, f4=96.0)
    w_s5_op = sc_map["S5"].w_op_passband
    lowo_2ms = load_lowo_2ms_wavelets(root)

    segy_path = root / cfg["paths"]["segy"]
    il362_npz = root / cfg["paths"]["il362_npz"]
    inf_cfg = cfg["inference_4c"]
    solver_cfg = cfg["physics_guided_solver"]
    syn_dir = root / "notebooks/audit/wavelet_calibration/synthetics"

    # =========================================================================
    # 1. Run Corrected Stage 5 (v2) across all 4 complete well inlines + Task 3 outputs on IL 362
    # =========================================================================
    print(f"  [4A] Running Corrected Stage 5 (v2: boundary={boundary_mode}, lam_tvt={lam_tvt}, clip={clip_mode}) across 4 well inlines...")
    v2_inlines = {}
    v2_all_rows = []
    unc_summary_rows = []
    il362_dual_outputs = {}

    for well in WELLS:
        winfo = cfg["seismic"]["well_inlines"][well]
        il_num = int(winfo["inline"])
        w_xl = int(winfo["crossline"])

        il_data = load_f3_inline_v2(segy_path, il_num, clip_mode=clip_mode, il362_npz_path=il362_npz)
        S_in = il_data["seismic_2ms_norm"]
        S_unclip = il_data["seismic_2ms_unclipped_norm"].astype(np.float64)
        t2 = il_data["times_2ms_ms"]
        mt = (t2 >= 200.0) & (t2 <= 1640.0)
        m_gt5 = np.abs(S_unclip[mt]) >= 5.0

        base = compute_baseline_4c_v2(model, S_in, w_target_pos, w_s5_op, inf_cfg)

        scen_res = {}
        for sc in scenarios:
            Rp = base["R_neg_raw"] if sc.polarity_sign < 0 else base["R_pos_raw"]
            sr = run_physics_guided_scenario_v2(
                S_in, Rp, base["alpha_4c"], sc.w_op_passband, sc.polarity_sign, w_target_pos,
                solver_cfg, boundary_mode=boundary_mode, lam_tvt=lam_tvt, seed=seed,
            )
            scen_res[sc.scenario_id] = sr

            m = compute_section_metrics(sc.scenario_id, S_unclip, sr["S_enh"], sr["S_rec"], sr["R_est"], t2, 200.0, 1640.0)
            loc_r, loc_med = _loc_rms_corr(S_unclip[mt], sr["S_enh"][mt])
            gt5_rat = (
                float(np.sqrt(np.mean(sr["S_enh"][mt][m_gt5] ** 2)) / (np.sqrt(np.mean(S_unclip[mt][m_gt5] ** 2)) + 1e-12))
                if m_gt5.any()
                else np.nan
            )
            gt5_nrmse = (
                float(
                    np.sqrt(np.mean((sr["S_enh"][mt][m_gt5] - S_unclip[mt][m_gt5]) ** 2))
                    / (np.sqrt(np.mean(S_unclip[mt][m_gt5] ** 2)) + 1e-12)
                )
                if m_gt5.any()
                else np.nan
            )
            m.update(
                {
                    "version": "Stage5_v2",
                    "inline": il_num,
                    "well": well,
                    "top_collar_R_rms": round(float(np.sqrt(np.mean(sr["R_est"][:30] ** 2))), 4),
                    "bot_collar_R_rms": round(float(np.sqrt(np.mean(sr["R_est"][-30:] ** 2))), 4),
                    "muted_top_S_max": round(float(np.max(np.abs(sr["S_enh"][:25]))), 4),
                    "local_rms_spatial_corr": round(loc_r, 4),
                    "local_rms_ratio_median": round(loc_med, 4),
                    "bright_gt5_amp_ratio": round(gt5_rat, 4),
                    "bright_gt5_S_enh_nrmse": round(gt5_nrmse, 4),
                }
            )
            v2_all_rows.append(m)

        # Also add Original, Baseline_4C_raw, Baseline_4C_aligned rows for this inline
        for bname, s_b, sr_b, r_b in [
            ("Original_unclipped", S_unclip, S_unclip, None),
            ("Baseline_4C_raw", base["S_enh"], base["S_rec"], base["R_4c_scaled"]),
            ("Baseline_4C_aligned", base["S_enh_aligned"], forward_convolve_np(base["R_4c_aligned_scaled"], sc_map["S1"].w_op_passband), base["R_4c_aligned_scaled"]),
        ]:
            mb = compute_section_metrics(bname, S_unclip, s_b, sr_b, r_b, t2, 200.0, 1640.0)
            loc_r, loc_med = _loc_rms_corr(S_unclip[mt], s_b[mt])
            gt5_rat = (
                float(np.sqrt(np.mean(s_b[mt][m_gt5] ** 2)) / (np.sqrt(np.mean(S_unclip[mt][m_gt5] ** 2)) + 1e-12))
                if m_gt5.any()
                else np.nan
            )
            gt5_nrmse = (
                float(
                    np.sqrt(np.mean((s_b[mt][m_gt5] - S_unclip[mt][m_gt5]) ** 2))
                    / (np.sqrt(np.mean(S_unclip[mt][m_gt5] ** 2)) + 1e-12)
                )
                if m_gt5.any()
                else np.nan
            )
            mb.update(
                {
                    "version": "Baseline",
                    "inline": il_num,
                    "well": well,
                    "top_collar_R_rms": round(float(np.sqrt(np.mean(r_b[:30] ** 2))), 4) if r_b is not None else np.nan,
                    "bot_collar_R_rms": round(float(np.sqrt(np.mean(r_b[-30:] ** 2))), 4) if r_b is not None else np.nan,
                    "muted_top_S_max": round(float(np.max(np.abs(s_b[:25]))), 4),
                    "local_rms_spatial_corr": round(loc_r, 4),
                    "local_rms_ratio_median": round(loc_med, 4),
                    "bright_gt5_amp_ratio": round(gt5_rat, 4),
                    "bright_gt5_S_enh_nrmse": round(gt5_nrmse, 4),
                }
            )
            v2_all_rows.append(mb)

        v2_inlines[well] = {"well": well, "well_xl": w_xl, "inline_data": il_data, "baseline": base, "scenarios": scen_res}

        # TASK 3: Retain S_enh, R_est, R_uncertainty, R_mask for IL 362 under corrected_validation/outputs/
        if il_num == 362:
            rev_ens = {sid: scen_res[sid]["R_est"] for sid in ["S1", "S2", "S3_m30", "S3_p30", "S4_m30", "S4_p30"]}
            bdir = arr_dir / "baseline"
            bdir.mkdir(parents=True, exist_ok=True)
            np.save(bdir / "il362_original_seismic_2ms_unclipped_norm.npy", S_unclip.astype(np.float32))
            np.save(bdir / "il362_conditioned_input_2ms.npy", S_in.astype(np.float32))
            np.save(bdir / "il362_baseline_4c_aligned_S_enh.npy", base["S_enh_aligned"])
            np.save(bdir / "il362_baseline_4c_aligned_R_est.npy", base["R_4c_aligned_scaled"])
            np.savez_compressed(
                bdir / "il362_axes_v2.npz",
                times_2ms_ms=t2,
                crosslines=il_data["crosslines"],
                rms_scale=il_data["rms_scale"],
                alpha_4c=base["alpha_4c"],
                w_target_pos=w_target_pos,
                t_wav_ms=t_wav_ms,
                clip_mode=clip_mode,
                boundary_mode=boundary_mode,
                lam_tvt=lam_tvt,
            )

            for sc in scenarios:
                sr = scen_res[sc.scenario_id]
                # For reversed scenarios compute uncertainty/mask vs reversed ensemble; for S5 compare against negated reversed ensemble to expose polarity mismatch cleanly
                unc = compute_reflectivity_uncertainty_and_mask(
                    R_est=sr["R_est"],
                    S_obs=S_in,
                    S_rec=sr["S_rec"],
                    rev_R_ensemble=rev_ens,
                    times_2ms=t2,
                )
                sdir = arr_dir / sc.group_dir
                sdir.mkdir(parents=True, exist_ok=True)
                p = f"il362_{sc.scenario_id}"
                np.save(sdir / f"{p}_S_enh.npy", sr["S_enh"])
                np.save(sdir / f"{p}_S_enh_geological.npy", sr["S_enh_geological"])
                np.save(sdir / f"{p}_R_est.npy", sr["R_est"])
                np.save(sdir / f"{p}_R_uncertainty.npy", unc["R_uncertainty"])
                np.save(sdir / f"{p}_R_confidence.npy", unc["R_confidence"])
                np.save(sdir / f"{p}_R_mask.npy", unc["R_mask"])
                np.save(sdir / f"{p}_S_rec.npy", sr["S_rec"])
                np.save(sdir / f"{p}_S_diff.npy", sr["S_diff"])
                (sdir / f"{p}_metadata.json").write_text(
                    json.dumps(
                        {
                            "scenario_id": sc.scenario_id,
                            "boundary_mode": boundary_mode,
                            "lam_tvt": lam_tvt,
                            "clip_mode": clip_mode,
                            "note_reflectivity_vs_seismic": "R_est is model-dependent inverted reflectivity; R_est resolution does NOT represent final band-limited seismic resolution (S_enh). Interpret R_est strictly inside R_mask alongside R_uncertainty and S_enh.",
                            "uncertainty_and_mask": unc["summary"],
                        },
                        indent=2,
                    )
                )
                unc_summary_rows.append({"scenario": sc.scenario_id, **unc["summary"]})
                if sc.scenario_id in ("S1", "S2"):
                    il362_dual_outputs[sc.scenario_id] = {
                        "S_orig": S_unclip,
                        "S_enh": sr["S_enh"],
                        "R_est": sr["R_est"],
                        "R_uncertainty": unc["R_uncertainty"],
                        "R_confidence": unc["R_confidence"],
                        "R_mask": unc["R_mask"],
                        "t2": t2,
                        "xl": il_data["crosslines"],
                    }

    # Build direct IL 362 Head-to-Head Regression Table: Stage5_v1 (read-only from existing outputs) vs Stage5_v2 vs Baseline 4C
    saved_v1 = load_saved_il362_outputs(stage5_dir)
    il362_unclip = v2_inlines["F02-1"]["inline_data"]["seismic_2ms_unclipped_norm"].astype(np.float64)
    t2_362 = v2_inlines["F02-1"]["inline_data"]["times_2ms_ms"]
    mt_362 = (t2_362 >= 200.0) & (t2_362 <= 1640.0)
    m_gt5_362 = np.abs(il362_unclip[mt_362]) >= 5.0

    v1_il362_rows = []
    for sid in SCENARIO_ORDER:
        s1_e = saved_v1["scenarios"][sid]["S_enh"]
        s1_r = saved_v1["scenarios"][sid]["S_rec"]
        r1 = saved_v1["scenarios"][sid]["R_est"]
        m = compute_section_metrics(sid, il362_unclip, s1_e, s1_r, r1, t2_362, 200.0, 1640.0)
        loc_r, loc_med = _loc_rms_corr(il362_unclip[mt_362], s1_e[mt_362])
        gt5_rat = float(np.sqrt(np.mean(s1_e[mt_362][m_gt5_362] ** 2)) / (np.sqrt(np.mean(il362_unclip[mt_362][m_gt5_362] ** 2)) + 1e-12))
        gt5_nrmse = float(np.sqrt(np.mean((s1_e[mt_362][m_gt5_362] - il362_unclip[mt_362][m_gt5_362]) ** 2)) / (np.sqrt(np.mean(il362_unclip[mt_362][m_gt5_362] ** 2)) + 1e-12))
        m.update(
            {
                "version": "Stage5_v1",
                "inline": 362,
                "well": "F02-1",
                "top_collar_R_rms": round(float(np.sqrt(np.mean(r1[:30] ** 2))), 4),
                "bot_collar_R_rms": round(float(np.sqrt(np.mean(r1[-30:] ** 2))), 4),
                "muted_top_S_max": round(float(np.max(np.abs(s1_e[:25]))), 4),
                "local_rms_spatial_corr": round(loc_r, 4),
                "local_rms_ratio_median": round(loc_med, 4),
                "bright_gt5_amp_ratio": round(gt5_rat, 4),
                "bright_gt5_S_enh_nrmse": round(gt5_nrmse, 4),
            }
        )
        v1_il362_rows.append(m)

    v2_all_df = pd.DataFrame(v2_all_rows)
    v2_all_df.to_csv(tab_dir / "task4_all_4inlines_v2_metrics.csv", index=False)

    il362_reg_df = pd.concat(
        [v2_all_df[v2_all_df.inline == 362], pd.DataFrame(v1_il362_rows)], ignore_index=True
    )
    il362_reg_df.to_csv(tab_dir / "task4_il362_regression_v1_vs_v2_vs_4c.csv", index=False)
    pd.DataFrame(unc_summary_rows).to_csv(tab_dir / "task3_reflectivity_uncertainty_and_mask_summary.csv", index=False)

    # Cross-inline stability for v2
    cross_v2 = (
        v2_all_df[v2_all_df.version == "Stage5_v2"]
        .groupby("scenario", as_index=False)
        .agg(
            f_cent_mean=("f_centroid_hz", "mean"),
            f_cent_sd=("f_centroid_hz", "std"),
            rms_ratio_mean=("rms_ratio_vs_orig", "mean"),
            bright_gt5_nrmse_mean=("bright_gt5_S_enh_nrmse", "mean"),
            rec_corr_mean=("rec_corr", "mean"),
            lat_corr_mean=("lateral_adj_corr", "mean"),
            top_collar_R_rms_mean=("top_collar_R_rms", "mean"),
            bot_collar_R_rms_mean=("bot_collar_R_rms", "mean"),
        )
        .round(4)
    )
    cross_v2.to_csv(tab_dir / "task4_cross_inline_stability_v2.csv", index=False)

    # =========================================================================
    # 2. Task 4B: Synthetic Thin-Bed Benchmark Regression (EXACT same seed 202605 as v1!)
    # =========================================================================
    print("  [4B] Running Synthetic Thin-Bed Benchmark Regression (4-32 ms, 4 bed types, 4 SNRs)...")
    bench_seed = 202605
    rng_b = np.random.default_rng(bench_seed)
    nt, nx, t_top = 256, len(SEPARATIONS_MS) * TRACES_PER_SEP, 116
    w_noise_filt = sc_map["S2"].w_op_passband

    tb_rows = []
    for gt_wav_id in ["S1", "S2"]:
        w_true = sc_map[gt_wav_id].w_op_passband
        unit_scale = float(np.max(np.abs(forward_convolve_np(np.eye(1, 61, 30).T, w_true)[:, 0])) / 2.5)
        for bed_name, r1_v, r2_v, same_pol in BED_TYPES:
            Rt = np.zeros((nt, nx), dtype=np.float64)
            for k, sep_ms in enumerate(SEPARATIONS_MS):
                x0, x1 = k * TRACES_PER_SEP, (k + 1) * TRACES_PER_SEP
                Rt[t_top, x0:x1] = r1_v
                Rt[t_top + sep_ms // 2, x0:x1] = r2_v
            Sc = forward_convolve_np(Rt, w_true).astype(np.float64) / unit_scale
            S_clean_gt = forward_convolve_np(Rt / unit_scale, w_target_pos).astype(np.float64)
            sig_rms_act = float(np.sqrt(np.mean(Sc[t_top - 16 : t_top + 36] ** 2)))

            for snr_db in SNR_LEVELS_DB:
                snr_label = "clean_inf" if not np.isfinite(snr_db) else f"{int(snr_db)}dB"
                if np.isfinite(snr_db):
                    n_band = forward_convolve_np(rng_b.normal(0.0, 1.0, size=(nt, nx)), w_noise_filt).astype(np.float64)
                    n_band = n_band / (float(np.std(n_band)) + 1e-12) * (sig_rms_act / (10.0 ** (snr_db / 20.0)))
                    Sw_raw = Sc + n_band
                else:
                    Sw_raw = Sc.copy()
                # Exact same input as v1 benchmark (no peak clipping)
                Sw = Sw_raw.astype(np.float32) if clip_mode == "no_clip" else np.clip(Sw_raw, -5.0, 5.0).astype(np.float32)

                R_pos, _ = tiled_inference_4c(model, Sw, 128, 64, 0.05, 16)
                R_neg, _ = tiled_inference_4c(model, -Sw, 128, 64, 0.05, 16)
                s4c_un = forward_convolve_np(R_pos, w_target_pos)
                a4c = float(np.sqrt(np.mean(Sw[t_top - 25 : t_top + 45] ** 2)) / (np.sqrt(np.mean(s4c_un[t_top - 25 : t_top + 45] ** 2)) + 1e-12))

                cands = []
                for sid in ["S1", "S2", "S3_p30", "S5"]:
                    sc = sc_map[sid]
                    Rp = R_neg if sc.polarity_sign < 0 else R_pos
                    res = run_physics_guided_scenario_v2(
                        Sw, Rp, a4c, sc.w_op_passband, sc.polarity_sign, w_target_pos,
                        solver_cfg, boundary_mode=boundary_mode, lam_tvt=lam_tvt, seed=bench_seed,
                    )
                    cands.append((f"Stage5_v2_{sid}", res["S_enh_geological"].astype(np.float64), res["S_rec"].astype(np.float64), False))
                    if sid == gt_wav_id:
                        cands.append(("Stage5_v2_matched_R_est", res["R_est"].astype(np.float64), res["S_rec"].astype(np.float64), True))

                for mname, sec_geo, s_rec, is_r in cands:
                    for k, sep_ms in enumerate(SEPARATIONS_MS):
                        x0 = k * TRACES_PER_SEP + INTERIOR_SLICE_X.start
                        x1 = k * TRACES_PER_SEP + INTERIOR_SLICE_X.stop
                        m = _evaluate_panel(
                            sec_geo[:, x0:x1], S_clean_gt[:, x0:x1], Sw[:, x0:x1], s_rec[:, x0:x1],
                            sep_ms, t_top, r1_v, r2_v, same_pol, is_raw_reflectivity=is_r,
                        )
                        tb_rows.append({"gt_wavelet": gt_wav_id, "bed_type": bed_name, "snr_label": snr_label, "method": mname, **m})

    tb_det_df = pd.DataFrame(tb_rows)
    tb_det_df.to_csv(tab_dir / "task4_thinbed_v2_detailed.csv", index=False)

    # Compute pooled v2 thin-bed summary and join with existing v1 validation pooled summary!
    tb_min_rows = []
    for (gw, bt, snr_l, meth), grp in tb_det_df.groupby(["gt_wavelet", "bed_type", "snr_label", "method"], sort=False):
        g = grp.sort_values("sep_ms")
        seps, rfs = g["sep_ms"].to_numpy(), g["resolved_frac"].to_numpy()
        min_s = np.nan
        for i_s, sv in enumerate(seps):
            if rfs[i_s] >= 0.75 and np.all(rfs[i_s:] >= 0.75):
                min_s = float(sv)
                break
        g12 = g[g.sep_ms >= 12]
        tb_min_rows.append(
            {
                "gt_wavelet": gw,
                "bed_type": bt,
                "snr_label": snr_l,
                "method": meth,
                "min_resolvable_ms": min_s,
                "mean_resolved_frac_all": float(g["resolved_frac"].mean()),
                "resolved_at_8ms": float(g.loc[g.sep_ms == 8, "resolved_frac"].iloc[0]),
                "resolved_at_12ms": float(g.loc[g.sep_ms == 12, "resolved_frac"].iloc[0]),
                "mean_loc_err_12_32_ms": float(g12["loc_error_all_ms"].mean()),
                "mean_amp_ratio_err_12_32": float(g12["amp_ratio_21_rel_err"].mean(skipna=True)) if g12["amp_ratio_21_rel_err"].notna().any() else np.nan,
                "mean_false_per_trace": float(g["false_reflectors_per_trace"].mean()),
                "mean_gt_snr_db": float(g["gt_broadband_snr_db"].mean(skipna=True)) if g["gt_broadband_snr_db"].notna().any() else np.nan,
                "mean_gt_nrmse": float(g["gt_broadband_nrmse"].mean(skipna=True)) if g["gt_broadband_nrmse"].notna().any() else np.nan,
            }
        )
    tb_min_df = pd.DataFrame(tb_min_rows)
    tb_min_df.to_csv(tab_dir / "task4_thinbed_v2_min_resolvable.csv", index=False)

    tb_v2_pool = (
        tb_min_df.groupby(["gt_wavelet", "method"], as_index=False)
        .agg(
            median_min_sep_ms=("min_resolvable_ms", "median"),
            mean_resolved_all=("mean_resolved_frac_all", "mean"),
            mean_res_8ms=("resolved_at_8ms", "mean"),
            mean_res_12ms=("resolved_at_12ms", "mean"),
            mean_loc_err_ms=("mean_loc_err_12_32_ms", "mean"),
            mean_amp_ratio_err=("mean_amp_ratio_err_12_32", "mean"),
            mean_false_per_tr=("mean_false_per_trace", "mean"),
            mean_gt_snr_db=("mean_gt_snr_db", "mean"),
            mean_gt_nrmse=("mean_gt_nrmse", "mean"),
        )
        .round(4)
    )
    tb_v1_pool = pd.read_csv(stage5_dir / "validation/tables/task3_pooled_method_summary.csv")
    tb_v1_pool["version"] = "Stage5_v1_or_Base"
    tb_v2_pool["version"] = "Stage5_v2"
    tb_reg_df = pd.concat([tb_v1_pool, tb_v2_pool], ignore_index=True)
    tb_reg_df.to_csv(tab_dir / "task4_thinbed_regression_v1_vs_v2.csv", index=False)

    # =========================================================================
    # 3. Task 4C: Noise-Only Falsification Regression (exact same seed 202604 as v1!)
    # =========================================================================
    print("  [4C] Running Pure-Noise Falsification Regression...")
    rng_n = np.random.default_rng(202604)
    noise_in = forward_convolve_np(rng_n.normal(0.0, 1.0, size=(256, 256)), sc_map["S2"].w_op_passband).astype(np.float64)
    noise_in = (noise_in / (float(np.sqrt(np.mean(noise_in[40:216] ** 2))) + 1e-12)).astype(np.float32)
    Rn_pos, _ = tiled_inference_4c(model, noise_in, 128, 64, 0.05, 16)
    Rn_neg, _ = tiled_inference_4c(model, -noise_in, 128, 64, 0.05, 16)
    alpha_fix = v2_inlines["F02-1"]["baseline"]["alpha_4c"]

    sl_n = slice(45, 211)
    fn_g, p_nin = _welch_psd(noise_in[sl_n], dt_ms=2.0)
    b15_55 = (fn_g >= 15.0) & (fn_g <= 55.0)
    b60_100 = (fn_g >= 60.0) & (fn_g <= 100.0)
    rms_nin = float(np.sqrt(np.mean(noise_in[sl_n] ** 2)))

    noise_v2_rows = []
    for sc in scenarios:
        Rp = Rn_neg if sc.polarity_sign < 0 else Rn_pos
        rn = run_physics_guided_scenario_v2(
            noise_in, Rp, alpha_fix, sc.w_op_passband, sc.polarity_sign, w_target_pos,
            solver_cfg, boundary_mode=boundary_mode, lam_tvt=lam_tvt, seed=seed,
        )
        arr = rn["S_enh"][sl_n].astype(np.float64)
        _, pn = _welch_psd(arr, dt_ms=2.0)
        pks = [len(find_peaks(np.abs(arr[:, j]), height=2.0 * rms_nin, distance=3)[0]) for j in range(arr.shape[1])]
        noise_v2_rows.append(
            {
                "version": "Stage5_v2",
                "scenario": sc.scenario_id,
                "total_noise_rms_gain": round(float(np.sqrt(np.mean(arr**2)) / rms_nin), 4),
                "noise_gain_15_55hz": round(float(np.sqrt((np.sum(pn[b15_55]) + 1e-30) / (np.sum(p_nin[b15_55]) + 1e-30))), 4),
                "noise_gain_60_100hz": round(float(np.sqrt((np.sum(pn[b60_100]) + 1e-30) / (np.sum(p_nin[b60_100]) + 1e-30))), 4),
                "noise_energy_gt125hz": round(float(np.sum(pn[fn_g > 125.0]) / (np.sum(pn) + 1e-30)), 6),
                "hallucinated_strong_peaks_per_trace": round(float(np.mean(pks)), 3),
                "top_collar_noise_R_rms": round(float(np.sqrt(np.mean(rn["R_est"][:30] ** 2))), 4),
            }
        )
    noise_v1_df = pd.read_csv(stage5_dir / "validation/tables/task4_pure_noise_amplification.csv")
    noise_v1_df.insert(0, "version", "Stage5_v1_or_Base")
    noise_reg_df = pd.concat([noise_v1_df, pd.DataFrame(noise_v2_rows)], ignore_index=True)
    noise_reg_df.to_csv(tab_dir / "task4_noise_falsification_regression.csv", index=False)

    # =========================================================================
    # 4. Task 4D & 4E: Band-by-Band Well Coherence + 4-Well Dual-TDR Independent Validation Regression
    # =========================================================================
    print("  [4D/4E] Running 4-Well Independent Validation & Band-by-Band Coherence Regression (TDR-A & TDR-B)...")
    well_rows = []
    band_rows = []
    for well in WELLS:
        tag = well.replace("-", "_")
        wres = v2_inlines[well]
        xl = wres["inline_data"]["crosslines"]
        ix = int(np.argmin(np.abs(xl - wres["well_xl"])))
        S_in = wres["inline_data"]["seismic_2ms_norm"]
        S_unclip = wres["inline_data"]["seismic_2ms_unclipped_norm"]
        base = wres["baseline"]

        # Strictly blind LOWO S1 on corridor
        x0, x1 = max(0, ix - 16), min(len(xl), ix + 17)
        ix_loc = ix - x0
        res_lowo = run_physics_guided_scenario_v2(
            S_in[:, x0:x1], base["R_neg_raw"][:, x0:x1], base["alpha_4c"], lowo_2ms[well], -1, w_target_pos,
            solver_cfg, boundary_mode=boundary_mode, lam_tvt=lam_tvt, seed=seed,
        )

        tr_orig = -S_unclip[:, ix][::2]
        cands_4ms = [
            ("Original_unclipped_rev", tr_orig),
            ("Baseline_4C_raw_v2", base["S_enh"][:, ix][::2]),
            ("Baseline_4C_aligned_v2", forward_convolve_np(base["R_4c_aligned_scaled"], w_target_pos)[:, ix][::2]),
            ("S1_LOWO_blind_v2", res_lowo["S_enh_geological"][:, ix_loc][::2]),
        ] + [(f"{sc.scenario_id}_v2", wres["scenarios"][sc.scenario_id]["S_enh_geological"][:, ix][::2]) for sc in scenarios]

        for tdr_mode in ["opendtect_wlt", "checkshot_sonic_drift"]:
            ws = np.load(syn_dir / f"{tag}_synthetics_{tdr_mode}.npz")
            t4 = ws["times_ms"]
            r_well = ws["reflectivity_zero_filled"].astype(np.float64)
            v_well = ws["valid_mask"].astype(bool)
            s_well_bb = fftconvolve(r_well, w_tgt_4ms, mode="same")
            M_ev = tie.energy_support(v_well, w_tgt_4ms, 0.05) & (t4 >= 600.0) & (t4 <= 1300.0)

            for cname, tr4 in cands_4ms:
                p_c, _, r_c = tie.circular_null(tr4, s_well_bb, M_ev, 2000, 31, np.random.default_rng(seed))
                ci95, _ = tie.block_bootstrap_corr(tr4, s_well_bb, M_ev, 31, 1000, np.random.default_rng(seed))
                dr, dlo, dhi = _paired_block_bootstrap_delta(tr4, tr_orig, s_well_bb, M_ev, 31, 1000, seed)
                well_rows.append(
                    {
                        "well": well,
                        "tdr_mode": tdr_mode,
                        "method": cname,
                        "corr_well_bb": round(float(r_c), 4),
                        "p_circular": round(float(p_c), 4),
                        "ci95_lo": round(float(ci95[0]), 4),
                        "ci95_hi": round(float(ci95[1]), 4),
                        "delta_r_vs_orig": round(float(dr), 4),
                        "delta_ci95_lo": round(float(dlo), 4),
                        "delta_ci95_hi": round(float(dhi), 4),
                    }
                )

            # Band-by-band well coherence on key methods
            M_bp = tie.energy_support(v_well, np.ones(15), 0.05) & (t4 >= 600.0) & (t4 <= 1300.0)
            bp_cands = [c for c in cands_4ms if c[0] in ("Original_unclipped_rev", "Baseline_4C_aligned_v2", "S1_v2", "S1_LOWO_blind_v2", "S2_v2", "S3_m30_v2", "S3_p30_v2", "S5_v2")]
            for bname, flo, fhi in FREQ_BANDS_HZ:
                rw_bp = _bandpass_4ms(r_well, flo, fhi, fs=250.0)
                for cname, tr4 in bp_cands:
                    tr_bp = _bandpass_4ms(tr4, flo, fhi, fs=250.0)
                    p_b, _, r_b = tie.circular_null(tr_bp, rw_bp, M_bp, 1000, 21, np.random.default_rng(seed))
                    band_rows.append({"well": well, "tdr_mode": tdr_mode, "band": bname, "method": cname, "corr": round(float(r_b), 4), "p_circular": round(float(p_b), 4)})

    well_df = pd.DataFrame(well_rows)
    well_df.to_csv(tab_dir / "task4_well_validation_v2_detailed.csv", index=False)

    # Pool v2 well validation and merge side-by-side with v1 pooled summary!
    w_v2_pool_frames = []
    for tdr in ["opendtect_wlt", "checkshot_sonic_drift"]:
        sub = well_df[well_df.tdr_mode == tdr]
        agg = sub.groupby("method", as_index=False).agg(
            mean_r=("corr_well_bb", "mean"),
            min_r=("corr_well_bb", "min"),
            max_r=("corr_well_bb", "max"),
            mean_delta_vs_orig=("delta_r_vs_orig", "mean"),
        )
        sig = sub.assign(ok=(sub.corr_well_bb > 0) & (sub.p_circular < 0.05)).groupby("method")["ok"].sum().to_dict()
        agg["n_sig_pos_4wells"] = agg["method"].map(sig).astype(int)
        agg.insert(0, "tdr_mode", tdr)
        agg.insert(0, "version", "Stage5_v2")
        w_v2_pool_frames.append(agg.sort_values("mean_r", ascending=False))
    w_v2_pool = pd.concat(w_v2_pool_frames, ignore_index=True).round(4)

    w_v1_pool = pd.read_csv(stage5_dir / "validation/tables/task5_well_tie_pooled_summary.csv")
    w_v1_pool.insert(0, "version", "Stage5_v1_or_Base")
    w_reg_df = pd.concat([w_v1_pool[["version", "tdr_mode", "method", "mean_r", "min_r", "max_r", "mean_delta_vs_orig", "n_sig_pos_4wells"]], w_v2_pool], ignore_index=True)
    w_reg_df.to_csv(tab_dir / "task4_well_validation_regression_v1_vs_v2.csv", index=False)

    band_df = pd.DataFrame(band_rows)
    band_v2_pool = band_df.groupby(["tdr_mode", "band", "method"], as_index=False).agg(mean_r=("corr", "mean")).round(4)
    band_v2_pool.insert(0, "version", "Stage5_v2")
    band_v1_pool = pd.read_csv(stage5_dir / "validation/tables/task4_band_by_band_well_coherence_pooled.csv")[["tdr_mode", "band", "method", "mean_r"]]
    band_v1_pool.insert(0, "version", "Stage5_v1_or_Base")
    band_reg_df = pd.concat([band_v1_pool, band_v2_pool], ignore_index=True)
    band_reg_df.to_csv(tab_dir / "task4_band_coherence_regression_v1_vs_v2.csv", index=False)

    return {
        "il362_reg_df": il362_reg_df,
        "v2_all_df": v2_all_df,
        "cross_v2": cross_v2,
        "unc_df": pd.DataFrame(unc_summary_rows),
        "tb_reg_df": tb_reg_df,
        "noise_reg_df": noise_reg_df,
        "well_reg_df": w_reg_df,
        "band_reg_df": band_reg_df,
        "il362_dual_outputs": il362_dual_outputs,
        "elapsed_s": round(time.time() - t0, 1),
    }
