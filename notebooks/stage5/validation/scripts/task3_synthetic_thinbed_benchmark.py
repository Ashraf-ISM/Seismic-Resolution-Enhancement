"""Task 3: Independent Controlled Synthetic Thin-Bed Benchmark.

Evaluates Stage 5 WITHOUT ANY PARAMETER TUNING (frozen stage5_config.yaml, fresh seed 202605)
across:
  - 7 reflector separations: 4, 8, 12, 16, 20, 24, 32 ms
  - 4 geological bed configurations (different amplitudes & polarities):
      * opp_equal    (+1.0, -1.0)
      * opp_unequal  (+1.0, -0.5)
      * same_equal   (+1.0, +1.0)
      * same_unequal (+1.0, +0.5)
  - 2 calibrated forward ground-truth wavelets: S1 (Well-LSQ) and S2 (Statistical)
  - 4 controlled band-limited SNR levels: inf (clean), 20 dB, 12 dB, 6 dB
  - Methods compared:
      1. Original (noisy synthetic seismic)
      2. Baseline_4C_raw (frozen 4C, unaligned normal polarity)
      3. Baseline_4C_aligned (frozen 4C, polarity-aligned -S, NO physics optimization)
      4. Stage5_S1 (Well-LSQ reversed 0 deg)
      5. Stage5_S2 (Statistical reversed 0 deg)
      6. Stage5_S3_p30 (phase-mismatched +30 deg control)
      7. Stage5_S5_ctrl (normal-polarity falsification control)
      8. PureVar_matched (lam_prior=0, zero-init ablation using matched wavelet)
      9. Stage5_matched_R_est (raw inverted reflectivity before W_target re-convolution)

Metrics computed per condition & separation:
  - Two-peak separability (Rayleigh criterion: valley/min_peak < 0.81 for same-pol; both extrema for opp-pol)
  - Peak-to-trough / valley-to-peak modulation ratio
  - Reflector localization error (ms)
  - Amplitude recovery (top, bottom, weak/strong ratio error, relative amplitude error)
  - False reflector generation (spurious events/trace outside true bed window)
  - Reconstruction error (forward NRMSE vs noisy seismic AND true NRMSE / SNR dB vs clean broadband GT)
  - Minimum resolvable reflector separation (ms) under each condition.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.signal import find_peaks

STAGE5_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(STAGE5_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STAGE5_SCRIPTS))

from physics_guided_model import (
    forward_convolve_np,
    load_4c_checkpoint,
    run_physics_guided_scenario,
    tiled_inference_4c,
)
from wavelet_scenarios import build_target_broadband_wavelet, load_all_scenarios

SEPARATIONS_MS = [4, 8, 12, 16, 20, 24, 32]
BED_TYPES = [
    ("opp_equal", +1.0, -1.0, False),
    ("opp_unequal", +1.0, -0.5, False),
    ("same_equal", +1.0, +1.0, True),
    ("same_unequal", +1.0, +0.5, True),
]
SNR_LEVELS_DB = [np.inf, 20.0, 12.0, 6.0]
TRACES_PER_SEP = 20
INTERIOR_SLICE_X = slice(4, 16)  # 12 interior traces per separation block


def _evaluate_panel(
    sec_geo: np.ndarray,
    clean_gt_geo: np.ndarray,
    S_obs: np.ndarray,
    S_rec: np.ndarray | None,
    sep_ms: int,
    t_top: int,
    r1: float,
    r2: float,
    same_pol: bool,
    is_raw_reflectivity: bool = False,
) -> dict:
    """Evaluate all 6 Task 3 metrics over the 12 interior traces of one separation block.

    ``sec_geo`` and ``clean_gt_geo`` are in GEOLOGICAL polarity (+R -> +peak).
    """
    sep = sep_ms // 2
    t_bot = t_top + sep
    nt, nx = sec_geo.shape

    # Ground-truth peak amplitudes on clean broadband target (geological convention)
    gt_tr = clean_gt_geo[:, nx // 2]
    a1_gt = float(gt_tr[t_top])
    a2_gt = float(gt_tr[t_bot])
    ref_amp = max(abs(a1_gt), abs(a2_gt), 1e-12)
    true_ratio_21 = abs(r2 / r1)

    resolved_list = []
    v2p_list = []
    pt_ratio_list = []
    loc_err_resolved = []
    loc_err_all = []
    amp1_rec_list = []
    amp2_rec_list = []
    amp_ratio_err_list = []
    false_counts = []

    for j in range(nx):
        tr = sec_geo[:, j].astype(np.float64)
        loc_max = float(np.max(np.abs(tr[t_top - 15 : t_bot + 15])) + 1e-12)
        min_ht = 0.20 if abs(r2) < 0.75 else 0.25
        pk_p, _ = find_peaks(tr / loc_max, height=min_ht, distance=1 if is_raw_reflectivity else 2)
        pk_n, _ = find_peaks(-tr / loc_max, height=min_ht, distance=1 if is_raw_reflectivity else 2)

        # Search tolerance +/- 1 sample (+/- 2 ms) for exact resolution, +/- 2 samples for general localization
        tol = 1
        near_t = [p for p in pk_p if abs(p - t_top) <= tol]
        if same_pol:
            near_b = [p for p in pk_p if abs(p - t_bot) <= tol and p != (near_t[0] if near_t else -999)]
        else:
            near_b = [p for p in pk_n if abs(p - t_bot) <= tol]

        # Pick closest candidate if multiple
        p1 = min(near_t, key=lambda p: abs(p - t_top)) if near_t else None
        p2 = min(near_b, key=lambda p: abs(p - t_bot)) if near_b else None

        ok = False
        v2p = 1.0
        pt_rat = 0.0
        if p1 is not None and p2 is not None and p2 > p1:
            if same_pol:
                min_pk = min(tr[p1], tr[p2])
                if p2 > p1 + 1:
                    valley = float(np.min(tr[p1 + 1 : p2]))
                    v2p = float(valley / (min_pk + 1e-12))
                    ok = bool(min_pk > 0 and v2p < 0.81)  # classical Rayleigh threshold
                elif is_raw_reflectivity:
                    # For raw reflectivity at 4 ms (sep=2), p2=p1+2 -> p1+1 exists; if p2=p1+1 check adjacent
                    valley = float(min(tr[p1], tr[p2]))
                    v2p = 1.0
                    ok = False
                pt_rat = float(1.0 - max(v2p, -1.0))  # modulation depth (higher = clearer trough)
            else:
                ok = bool(tr[p1] > 0 and tr[p2] < 0)
                # Peak-to-sidelobe ratio outside main lobe
                side_l = np.r_[tr[max(0, t_top - 25) : max(0, t_top - 3)], tr[min(nt, t_bot + 4) : min(nt, t_bot + 26)]]
                max_sl = float(np.max(np.abs(side_l)) + 1e-12) if len(side_l) else 1e-12
                pt_rat = float(0.5 * (abs(tr[p1]) + abs(tr[p2])) / max_sl)
                v2p = float(-min(abs(tr[p1]), abs(tr[p2])) / max(abs(tr[p1]), abs(tr[p2]), 1e-12))

            if ok:
                err_ms = 0.5 * (abs(p1 - t_top) + abs(p2 - t_bot)) * 2.0
                loc_err_resolved.append(err_ms)
                loc_err_all.append(err_ms)
                if not is_raw_reflectivity:
                    amp1_rec_list.append(tr[p1] / (a1_gt + 1e-12))
                    amp2_rec_list.append(tr[p2] / (a2_gt + 1e-12))
                else:
                    # For raw reflectivity compare directly to normalized spike amplitudes
                    amp1_rec_list.append(tr[p1] / (r1 + 1e-12))
                    amp2_rec_list.append(tr[p2] / (r2 + 1e-12))
                rec_ratio_21 = abs(tr[p2]) / (abs(tr[p1]) + 1e-12)
                amp_ratio_err_list.append(abs(rec_ratio_21 - true_ratio_21) / true_ratio_21)
        if not ok:
            # Measure fallback nearest-extremum error within +/- 3 samples (+/- 6 ms)
            nt3 = [p for p in pk_p if abs(p - t_top) <= 3]
            nb3 = [p for p in (pk_p if same_pol else pk_n) if abs(p - t_bot) <= 3]
            e1 = min((abs(p - t_top) * 2.0 for p in nt3), default=6.0)
            e2 = min((abs(p - t_bot) * 2.0 for p in nb3), default=6.0)
            loc_err_all.append(0.5 * (e1 + e2))

        resolved_list.append(ok)
        v2p_list.append(v2p)
        pt_ratio_list.append(pt_rat)

        # False reflector count outside true bed zone [t_top - 12, t_bot + 12], strictly inside [40, 216]
        # Threshold: 25% of clean ground-truth peak (or 25% of local max for raw reflectivity)
        f_thr = (0.25 * loc_max) if is_raw_reflectivity else (0.25 * ref_amp)
        fp_all, _ = find_peaks(np.abs(tr), height=f_thr, distance=2)
        far = [p for p in fp_all if (40 <= p < t_top - 12) or (t_bot + 12 < p < nt - 40)]
        false_counts.append(len(far))

    # Waveform reconstruction error in active bed window [t_top - 25 : t_bot + 25]
    w_sl = slice(t_top - 25, t_bot + 25)
    gt_w = clean_gt_geo[w_sl].astype(np.float64)
    pr_w = sec_geo[w_sl].astype(np.float64)
    gt_rms = float(np.sqrt(np.mean(gt_w**2)) + 1e-12)

    if is_raw_reflectivity:
        gt_nrmse = np.nan
        gt_snr_db = np.nan
        gt_corr = np.nan
    else:
        gt_nrmse = float(np.sqrt(np.mean((gt_w - pr_w) ** 2)) / gt_rms)
        gt_snr_db = float(10.0 * np.log10((np.sum(gt_w**2) + 1e-12) / (np.sum((gt_w - pr_w) ** 2) + 1e-12)))
        gt_corr = float(np.corrcoef(gt_w.ravel(), pr_w.ravel())[0, 1])

    fwd_nrmse = np.nan
    if S_rec is not None:
        obs_w = S_obs[w_sl].astype(np.float64)
        rec_w = S_rec[w_sl].astype(np.float64)
        fwd_nrmse = float(np.sqrt(np.mean((obs_w - rec_w) ** 2)) / (np.sqrt(np.mean(obs_w**2)) + 1e-12))

    return {
        "sep_ms": int(sep_ms),
        "resolved_frac": round(float(np.mean(resolved_list)), 4),
        "valley_to_peak_ratio": round(float(np.mean(v2p_list)), 4),
        "peak_to_trough_metric": round(float(np.mean(pt_ratio_list)), 4),
        "loc_error_resolved_ms": round(float(np.mean(loc_err_resolved)), 3) if loc_err_resolved else np.nan,
        "loc_error_all_ms": round(float(np.mean(loc_err_all)), 3),
        "amp1_recovery_ratio": round(float(np.mean(amp1_rec_list)), 4) if amp1_rec_list else np.nan,
        "amp2_recovery_ratio": round(float(np.mean(amp2_rec_list)), 4) if amp2_rec_list else np.nan,
        "amp_ratio_21_rel_err": round(float(np.mean(amp_ratio_err_list)), 4) if amp_ratio_err_list else np.nan,
        "false_reflectors_per_trace": round(float(np.mean(false_counts)), 3),
        "gt_broadband_nrmse": round(gt_nrmse, 4) if np.isfinite(gt_nrmse) else np.nan,
        "gt_broadband_snr_db": round(gt_snr_db, 2) if np.isfinite(gt_snr_db) else np.nan,
        "gt_broadband_corr": round(gt_corr, 4) if np.isfinite(gt_corr) else np.nan,
        "forward_recon_nrmse": round(fwd_nrmse, 4) if np.isfinite(fwd_nrmse) else np.nan,
    }


def run_task3(root: Path, val_tab_dir: Path) -> dict:
    t0 = time.time()
    stage5_dir = root / "notebooks/stage5"
    cfg = yaml.safe_load((stage5_dir / "config/stage5_config.yaml").read_text())
    val_tab_dir.mkdir(parents=True, exist_ok=True)

    # Fresh independent RNG seed (completely disjoint from Stage 5's seed=42!)
    bench_seed = 202605
    rng = np.random.default_rng(bench_seed)

    model, _ = load_4c_checkpoint(
        root / cfg["paths"]["checkpoint_4c"], expected_sha256=cfg["paths"]["checkpoint_4c_expected_sha256"]
    )
    scenarios = load_all_scenarios(root)
    sc_map = {sc.scenario_id: sc for sc in scenarios}
    tcfg = cfg["target_wavelet"]
    pb_hz = tuple(float(x) for x in tcfg["passband_norm_hz"])
    w_target_pos, _ = build_target_broadband_wavelet(
        dt_ms=float(tcfg["dt_ms"]),
        length=int(tcfg["length_samples"]),
        f1=float(tcfg["f1_hz"]),
        f2=float(tcfg["f2_hz"]),
        f3=float(tcfg["f3_hz"]),
        f4=float(tcfg["f4_hz"]),
        passband_norm_hz=pb_hz,
    )
    inf_cfg = cfg["inference_4c"]
    solver_cfg = cfg["physics_guided_solver"]
    solver_cfg_no_prior = dict(solver_cfg)
    solver_cfg_no_prior["lam_prior"] = 0.0

    nt = 256
    nx = len(SEPARATIONS_MS) * TRACES_PER_SEP  # 140 traces
    t_top = 116
    w_noise_filt = sc_map["S2"].w_op_passband

    detail_rows = []
    example_sections = {}  # save representative 12 dB sections for visualization
    max_clip_frac = 0.0

    for gt_wav_id in ["S1", "S2"]:
        w_true = sc_map[gt_wav_id].w_op_passband  # reversed polarity (-1)
        # Unit-spike clean peak amplitude -> scale so unit reflector peak = 2.5 (realistic F3 amplitude, 0% clipping!)
        unit_pulse = forward_convolve_np(np.eye(1, 61, 30).T, w_true)[:, 0]
        unit_scale = float(np.max(np.abs(unit_pulse)) / 2.5)

        for bed_name, r1, r2, same_pol in BED_TYPES:
            Rt = np.zeros((nt, nx), dtype=np.float64)
            for k, sep_ms in enumerate(SEPARATIONS_MS):
                sep = sep_ms // 2
                x0, x1 = k * TRACES_PER_SEP, (k + 1) * TRACES_PER_SEP
                Rt[t_top, x0:x1] = r1
                Rt[t_top + sep, x0:x1] = r2

            Sc_unnorm = forward_convolve_np(Rt, w_true).astype(np.float64)
            Sc = Sc_unnorm / unit_scale
            Rt_scaled = Rt / unit_scale
            # Clean zero-phase broadband ground truth in GEOLOGICAL polarity (+R -> +peak)
            S_clean_gt_geo = forward_convolve_np(Rt_scaled, w_target_pos).astype(np.float64)

            # Active signal RMS across the bed corridor for rigorous SNR calibration
            sig_rms_active = float(np.sqrt(np.mean(Sc[t_top - 16 : t_top + 36] ** 2)))

            for snr_db in SNR_LEVELS_DB:
                snr_label = "clean_inf" if not np.isfinite(snr_db) else f"{int(snr_db)}dB"
                if np.isfinite(snr_db):
                    n_raw = rng.normal(0.0, 1.0, size=(nt, nx))
                    n_band = forward_convolve_np(n_raw, w_noise_filt).astype(np.float64)
                    noise_rms_target = sig_rms_active / (10.0 ** (snr_db / 20.0))
                    n_band = n_band / (float(np.std(n_band)) + 1e-12) * noise_rms_target
                    Sw_raw = Sc + n_band
                else:
                    Sw_raw = Sc.copy()

                frac_clip = float(np.mean(np.abs(Sw_raw) > 5.0))
                max_clip_frac = max(max_clip_frac, frac_clip)
                Sw = np.clip(Sw_raw, -5.0, 5.0).astype(np.float32)

                # Frozen 4C priors (+Sw and -Sw) — exact Stage 5 pipeline
                R_pos, _ = tiled_inference_4c(
                    model, Sw, int(inf_cfg["patch_size"]), int(inf_cfg["stride"]), float(inf_cfg["hann_floor"]), int(inf_cfg["batch_size"])
                )
                R_neg, _ = tiled_inference_4c(
                    model, -Sw, int(inf_cfg["patch_size"]), int(inf_cfg["stride"]), float(inf_cfg["hann_floor"]), int(inf_cfg["batch_size"])
                )
                # Calibrate alpha_4c on active window (identical to Stage 5 scale logic without empty-trace bias)
                s4c_un = forward_convolve_np(R_pos, w_target_pos)
                act_sl = slice(t_top - 25, t_top + 45)
                alpha_4c = float(
                    np.sqrt(np.mean(Sw[act_sl] ** 2)) / (np.sqrt(np.mean(s4c_un[act_sl] ** 2)) + 1e-12)
                )
                S_4c_raw_geo = (s4c_un * alpha_4c).astype(np.float64)  # normal-polarity assumption -> sign-inverted!
                S_4c_aligned_geo = forward_convolve_np(R_neg * alpha_4c, w_target_pos).astype(np.float64)

                # Run Stage 5 scenarios (frozen config, zero tuning!)
                eval_candidates = [
                    ("Original", -Sw.astype(np.float64), Sw.astype(np.float64), False),
                    ("Baseline_4C_raw", S_4c_raw_geo, forward_convolve_np(R_pos * alpha_4c, sc_map["S5"].w_op_passband), False),
                    ("Baseline_4C_aligned", S_4c_aligned_geo, forward_convolve_np(R_neg * alpha_4c, w_true), False),
                ]

                for sid in ["S1", "S2", "S3_p30", "S5"]:
                    sc = sc_map[sid]
                    Rp = R_neg if sc.polarity_sign < 0 else R_pos
                    res = run_physics_guided_scenario(
                        Sw, Rp, alpha_4c, sc.w_op_passband, sc.polarity_sign, w_target_pos, solver_cfg, seed=bench_seed
                    )
                    eval_candidates.append((f"Stage5_{sid}", res["S_enh_geological"].astype(np.float64), res["S_rec"].astype(np.float64), False))
                    if sid == gt_wav_id:
                        eval_candidates.append(("Stage5_matched_R_est", res["R_est"].astype(np.float64), res["S_rec"].astype(np.float64), True))
                        if snr_label == "12dB":
                            example_sections[(gt_wav_id, bed_name)] = {
                                "R_true": Rt_scaled,
                                "S_clean_gt_geo": S_clean_gt_geo,
                                "Original_geo": -Sw.astype(np.float64),
                                "Baseline_4C_aligned_geo": S_4c_aligned_geo,
                                "Stage5_matched_geo": res["S_enh_geological"].astype(np.float64),
                                "Stage5_matched_R_est": res["R_est"].astype(np.float64),
                                "t_top": t_top,
                            }

                # Pure variational ablation (lam_prior=0, zero-init, matched wavelet)
                res_pv = run_physics_guided_scenario(
                    Sw, np.zeros_like(Sw), 1.0, w_true, -1, w_target_pos, solver_cfg_no_prior, seed=bench_seed
                )
                eval_candidates.append(("PureVar_matched", res_pv["S_enh_geological"].astype(np.float64), res_pv["S_rec"].astype(np.float64), False))
                if snr_label == "12dB" and (gt_wav_id, bed_name) in example_sections:
                    example_sections[(gt_wav_id, bed_name)]["PureVar_matched_geo"] = res_pv["S_enh_geological"].astype(np.float64)

                # Score every separation block on interior traces
                for mname, sec_geo, s_rec, is_r in eval_candidates:
                    for k, sep_ms in enumerate(SEPARATIONS_MS):
                        x0 = k * TRACES_PER_SEP + INTERIOR_SLICE_X.start
                        x1 = k * TRACES_PER_SEP + INTERIOR_SLICE_X.stop
                        m = _evaluate_panel(
                            sec_geo[:, x0:x1],
                            S_clean_gt_geo[:, x0:x1],
                            Sw[:, x0:x1],
                            s_rec[:, x0:x1] if s_rec is not None else None,
                            sep_ms,
                            t_top,
                            r1,
                            r2,
                            same_pol,
                            is_raw_reflectivity=is_r,
                        )
                        detail_rows.append(
                            {
                                "gt_wavelet": gt_wav_id,
                                "bed_type": bed_name,
                                "r1": r1,
                                "r2": r2,
                                "snr_label": snr_label,
                                "snr_db": snr_db if np.isfinite(snr_db) else 999.0,
                                "method": mname,
                                "frac_clipped_input": round(frac_clip, 6),
                                **m,
                            }
                        )

    detail_df = pd.DataFrame(detail_rows)
    detail_df.to_csv(val_tab_dir / "task3_thinbed_detailed_metrics.csv", index=False)

    # Compute minimum resolvable separation per (gt_wavelet, bed_type, snr_label, method)
    # Criterion: smallest separation s_min where resolved_frac >= 0.75 AND mean resolved_frac for sep >= s_min >= 0.75
    min_rows = []
    for (gw, bt, snr_l, meth), grp in detail_df.groupby(["gt_wavelet", "bed_type", "snr_label", "method"], sort=False):
        g = grp.sort_values("sep_ms")
        seps = g["sep_ms"].to_numpy()
        rfs = g["resolved_frac"].to_numpy()
        min_sep = np.nan
        for i_s, s_val in enumerate(seps):
            if rfs[i_s] >= 0.75 and np.all(rfs[i_s:] >= 0.75):
                min_sep = float(s_val)
                break
        # Summary over standard resolvable range (12-32 ms) + overall mean
        g12 = g[g.sep_ms >= 12]
        min_rows.append(
            {
                "gt_wavelet": gw,
                "bed_type": bt,
                "snr_label": snr_l,
                "method": meth,
                "min_resolvable_ms": min_sep,
                "mean_resolved_frac_all": round(float(g["resolved_frac"].mean()), 4),
                "resolved_at_8ms": round(float(g.loc[g.sep_ms == 8, "resolved_frac"].iloc[0]), 4),
                "resolved_at_12ms": round(float(g.loc[g.sep_ms == 12, "resolved_frac"].iloc[0]), 4),
                "mean_v2p_12ms": round(float(g.loc[g.sep_ms == 12, "valley_to_peak_ratio"].iloc[0]), 4),
                "mean_loc_err_12_32_ms": round(float(g12["loc_error_all_ms"].mean()), 3),
                "mean_amp_ratio_err_12_32": round(float(g12["amp_ratio_21_rel_err"].mean(skipna=True)), 4)
                if g12["amp_ratio_21_rel_err"].notna().any()
                else np.nan,
                "mean_false_per_trace": round(float(g["false_reflectors_per_trace"].mean()), 3),
                "mean_gt_snr_db": round(float(g["gt_broadband_snr_db"].mean(skipna=True)), 2)
                if g["gt_broadband_snr_db"].notna().any()
                else np.nan,
                "mean_gt_nrmse": round(float(g["gt_broadband_nrmse"].mean(skipna=True)), 4)
                if g["gt_broadband_nrmse"].notna().any()
                else np.nan,
                "mean_fwd_recon_nrmse": round(float(g["forward_recon_nrmse"].mean(skipna=True)), 4)
                if g["forward_recon_nrmse"].notna().any()
                else np.nan,
            }
        )
    min_df = pd.DataFrame(min_rows)
    min_df.to_csv(val_tab_dir / "task3_min_resolvable_summary.csv", index=False)

    # Pooled summary across bed types & SNRs per (gt_wavelet, method)
    pooled = (
        min_df.groupby(["gt_wavelet", "method"], as_index=False)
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
    pooled.to_csv(val_tab_dir / "task3_pooled_method_summary.csv", index=False)

    meta = {
        "bench_seed": bench_seed,
        "separations_ms": SEPARATIONS_MS,
        "bed_types": [b[0] for b in BED_TYPES],
        "snr_levels_db": ["inf" if not np.isfinite(s) else s for s in SNR_LEVELS_DB],
        "max_input_clip_frac": round(max_clip_frac, 6),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (val_tab_dir / "task3_benchmark_meta.json").write_text(json.dumps(meta, indent=2))
    return {"detail_df": detail_df, "min_df": min_df, "pooled_df": pooled, "examples": example_sections, "meta": meta}


if __name__ == "__main__":
    from seisres.welltie import pipeline

    ROOT = pipeline.find_project_root()
    out = run_task3(ROOT, ROOT / "notebooks/stage5/validation/tables")
    print(f"Task 3 finished in {out['meta']['elapsed_s']}s | max_clip_frac={out['meta']['max_input_clip_frac']}")
    print("\n=== Task 3 Pooled Method Summary ===")
    print(out["pooled_df"].to_string(index=False))
