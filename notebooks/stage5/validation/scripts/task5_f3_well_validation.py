"""Task 5: Rigorous Real F3 Multi-Well Validation (F02-1, F03-2, F03-4, F06-1).

Evaluates Stage 5 against ALL available physical well measurements:
  - Acoustic Impedance (AI), Density (RHOB), Sonic (DT & Vp), Gamma Ray (GR), Porosity (PHIE),
    Caliper (CALI where present), Formation Tops (.wlm & Well_tops), and Checkshots.
  - Explicitly audits and quantifies TDR uncertainty (|TDR_A - TDR_B| ms per well, F06-1
    checkshot termination at 1261.34 m, and F03-4 4.1 m KB datum conflict 30.0 vs 34.1 m).
  - Evaluates independent controls missing in basic runs:
      * Original_F3_rev_sign
      * Baseline_4C_raw (normal polarity, unaligned)
      * Baseline_4C_rev_aligned (polarity-aligned frozen 4C WITHOUT Stage 5 physics optimization!)
      * PureVar_S1_no4C (lam_prior=0, zero-init ablation)
      * S1_LOWO_blind_check (strictly out-of-well 3-well wavelet, zero leakage)
      * All 7 Stage 5 scenarios (S1, S2, S3_m30, S3_p30, S4_m30, S4_p30, S5)
  - Computes paired block-bootstrap delta_r = r(method) - r(Original) with 95% CIs to test
    whether any well-tie gain over original seismic is statistically significant!
  - Computes formation-top seismic alignment (ms offset to nearest peak/trough, local AI/GR/PHIE/RHOB/Vp).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.signal import fftconvolve, find_peaks

STAGE5_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(STAGE5_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STAGE5_SCRIPTS))

from seisres.welltie import io as wt_io
from seisres.welltie import logqc, pipeline, tie, timedepth
from physics_guided_model import (
    compute_baseline_4c,
    forward_convolve_np,
    load_4c_checkpoint,
    load_f3_inline,
    run_physics_guided_scenario,
)
from wavelet_scenarios import build_target_broadband_wavelet, load_all_scenarios, load_lowo_2ms_wavelets

WELLS = ["F02-1", "F03-2", "F03-4", "F06-1"]
KEY_MARKERS = ("FS8", "FS7", "Truncation", "Truncation 1", "Top Foresets", "FS6", "MFS4", "FS4")


def _paired_block_bootstrap_delta(
    tr_cand: np.ndarray,
    tr_ref: np.ndarray,
    tr_well: np.ndarray,
    mask: np.ndarray,
    block_len: int = 31,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired moving-block bootstrap of delta_r = corr(cand, well) - corr(ref, well)."""
    a = np.asarray(tr_cand, float)[mask]
    b = np.asarray(tr_ref, float)[mask]
    y = np.asarray(tr_well, float)[mask]
    n = len(y)
    r_cand = float(np.corrcoef(a, y)[0, 1])
    r_ref = float(np.corrcoef(b, y)[0, 1])
    obs_delta = r_cand - r_ref

    rng = np.random.default_rng(seed)
    L = min(block_len, max(5, n // 3))
    n_blocks = int(np.ceil(n / L))
    starts_max = max(1, n - L + 1)
    deltas = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        st = rng.integers(0, starts_max, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + L) for s in st])[:n]
        ra = np.corrcoef(a[idx], y[idx])[0, 1]
        rb = np.corrcoef(b[idx], y[idx])[0, 1]
        deltas[k] = ra - rb
    lo, hi = np.nanpercentile(deltas, [2.5, 97.5])
    return obs_delta, float(lo), float(hi)


def run_task5(root: Path, val_tab_dir: Path) -> dict:
    stage5_dir = root / "notebooks/stage5"
    cfg5 = yaml.safe_load((stage5_dir / "config/stage5_config.yaml").read_text())
    cfg_wt = pipeline.load_config(root=root)
    seed = int(cfg5["seed"])
    val_tab_dir.mkdir(parents=True, exist_ok=True)

    model, _ = load_4c_checkpoint(
        root / cfg5["paths"]["checkpoint_4c"], expected_sha256=cfg5["paths"]["checkpoint_4c_expected_sha256"]
    )
    scenarios = load_all_scenarios(root)
    sc_map = {sc.scenario_id: sc for sc in scenarios}
    tcfg = cfg5["target_wavelet"]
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
    w_tgt_4ms, _ = build_target_broadband_wavelet(dt_ms=4.0, length=31, f1=6.0, f2=12.0, f3=78.0, f4=96.0)
    lowo_2ms = load_lowo_2ms_wavelets(root)

    segy_path = root / cfg5["paths"]["segy"]
    il362_npz = root / cfg5["paths"]["il362_npz"]
    syn_dir = root / "notebooks/audit/wavelet_calibration/synthetics"
    inf_cfg = cfg5["inference_4c"]
    solver_cfg = cfg5["physics_guided_solver"]
    solver_cfg_pv = dict(solver_cfg)
    solver_cfg_pv["lam_prior"] = 0.0
    w_s5_op = sc_map["S5"].w_op_passband

    audit_rows = []
    well_tie_rows = []
    marker_rows = []
    tdr_diff_profiles = {}
    plot_bundles = {}

    for well in WELLS:
        tag = well.replace("-", "_")
        winfo = cfg5["seismic"]["well_inlines"][well]
        il_num = int(winfo["inline"])
        well_xl = int(winfo["crossline"])

        # 1. Inspect ALL physical LAS curves, checkshots, OpendTect WLT, and formation tops
        src = pipeline.well_sources(cfg_wt, well)
        d_las, meta_las, _ = pipeline._logs(cfg_wt, src)
        d_phie, _ = wt_io.read_las(src["las"], {"phie": "PHIE"})
        d_las["phie"] = d_phie["phie"]
        d_las, qrep = logqc.log_qc(d_las, cfg_wt.log_qc)

        cs_arr = wt_io.read_two_column(src["checkshot"])
        z_cs, t_cs_s, _ = timedepth.clean_knots(cs_arr[:, 0], cs_arr[:, 1])
        t_cs_ms = t_cs_s * 1e3
        wlt_arr = wt_io.read_opendtect_d2t(src["opendtect_wlt"])
        wlt_arr = wlt_arr[np.argsort(wlt_arr[:, 0])]
        _, ui = np.unique(wlt_arr[:, 0], return_index=True)
        wlt_arr = wlt_arr[ui]
        markers_tops = wt_io.read_markers(src["markers"])
        markers_od = wt_io.read_opendtect_markers(src["opendtect_wlm"])

        # Quantify |TDR_A - TDR_B| over common depth range inside 600-1300 ms
        z_common = np.linspace(max(z_cs.min(), wlt_arr[:, 0].min()), min(z_cs.max(), wlt_arr[:, 0].max()), 400)
        t_a_ms = np.interp(z_common, z_cs, t_cs_ms)
        t_b_ms = np.interp(z_common, wlt_arr[:, 0], wlt_arr[:, 1] * 1e3)
        dt_ab = t_a_ms - t_b_ms
        in_win = (t_b_ms >= 600.0) & (t_b_ms <= 1300.0)
        tdr_diff_profiles[well] = {
            "z_m": z_common,
            "t_tdr_a_ms": t_a_ms,
            "t_tdr_b_ms": t_b_ms,
            "diff_a_minus_b_ms": dt_ab,
            "cs_max_depth_m": float(z_cs.max()),
            "cs_max_twt_ms": float(t_cs_ms.max()),
            "las_max_depth_m": float(d_las.depth_m.max()),
        }

        good = d_las.good.to_numpy(bool)
        vp = 1e6 / d_las.dt.to_numpy(dtype=np.float64)
        audit_rows.append(
            {
                "well": well,
                "inline": il_num,
                "crossline": well_xl,
                "las_ekb_m": meta_las.get("ekb_m", np.nan),
                "depth_min_m": round(float(d_las.depth_m.min()), 1),
                "depth_max_m": round(float(d_las.depth_m.max()), 1),
                "qc_good_frac": round(float(np.mean(good)), 4),
                "caliper_present": bool(qrep["caliper_available"]),
                "ai_mean_1e6": round(float(np.nanmean(d_las.ai_calc[good]) / 1e6), 3),
                "rhob_mean_gcc": round(float(np.nanmean(d_las.rhob[good]) / 1000.0), 3),
                "vp_mean_ms": round(float(np.nanmean(vp[good])), 1),
                "gr_mean_api": round(float(np.nanmean(d_las.gr)), 1),
                "phie_mean_frac": round(float(np.nanmean(d_las.phie)), 3),
                "n_checkshot_knots": int(len(z_cs)),
                "cs_depth_range_m": f"{z_cs.min():.1f}-{z_cs.max():.1f}",
                "cs_twt_max_ms": round(float(t_cs_ms.max()), 1),
                "n_markers_od": int(len(markers_od)),
                "n_markers_tops": int(len(markers_tops)),
                "tdr_a_minus_b_mean_ms_600_1300": round(float(np.mean(dt_ab[in_win])), 2) if in_win.any() else np.nan,
                "tdr_a_minus_b_abs_max_ms_600_1300": round(float(np.max(np.abs(dt_ab[in_win]))), 2) if in_win.any() else np.nan,
                "datum_and_qc_notes": (
                    "CALI present; 48.6% QC-good washout filter"
                    if well == "F02-1"
                    else (
                        "NO CALI; 4.1m KB datum conflict (LAS 30.0m vs CS/WLT 34.1m ~4ms)"
                        if well == "F03-4"
                        else (
                            "NO CALI; checkshot terminates at 1261.3m / 1221ms (LAS to 1700m)"
                            if well == "F06-1"
                            else "NO CALI; ~21ms adjacent-knot checkshot velocity zigzag"
                        )
                    )
                ),
            }
        )

        # 2. Run inline 4C + corridor scenarios (exact Stage 5 alpha_4c and weights)
        il_data = load_f3_inline(segy_path, il_num, float(cfg5["seismic"]["clip_norm"]), il362_npz)
        xl = il_data["crosslines"]
        t2 = il_data["times_2ms_ms"]
        ix = int(np.argmin(np.abs(xl - well_xl)))
        S_il = il_data["seismic_2ms_norm"]
        base = compute_baseline_4c(model, S_il, w_target_pos, w_s5_op, inf_cfg)

        x0, x1 = max(0, ix - 16), min(len(xl), ix + 17)
        ix_loc = ix - x0
        S_cor = S_il[:, x0:x1]
        Rn_cor = base["R_neg_raw"][:, x0:x1]
        Rp_cor = base["R_pos_raw"][:, x0:x1]
        a4c = base["alpha_4c"]

        S_4c_aligned_geo = forward_convolve_np(Rn_cor * a4c, w_target_pos)
        res_lowo = run_physics_guided_scenario(S_cor, Rn_cor, a4c, lowo_2ms[well], -1, w_target_pos, solver_cfg, seed=seed)
        res_pv = run_physics_guided_scenario(S_cor, np.zeros_like(S_cor), 1.0, sc_map["S1"].w_op_passband, -1, w_target_pos, solver_cfg_pv, seed=seed)

        cand_list = [
            ("Original_F3_rev_sign", -S_cor[:, ix_loc][::2], "Reference (seismic negated for reversed convention)"),
            ("Baseline_4C_raw", base["S_enh"][:, ix][::2], "Frozen 4C unaligned (normal-polarity assumption)"),
            ("Baseline_4C_rev_aligned", S_4c_aligned_geo[:, ix_loc][::2], "100% blind (polarity-flipped frozen 4C, NO Stage 5 opt)"),
            ("PureVar_S1_no4C", res_pv["S_enh_geological"][:, ix_loc][::2], "4-well S1 wavelet; NO 4C prior (lam_prior=0)"),
            ("S1_LOWO_blind_check", res_lowo["S_enh_geological"][:, ix_loc][::2], "100% blind to this well (3-well LOWO wavelet)"),
        ]
        scen_traces = {}
        for sc in scenarios:
            Rp = Rn_cor if sc.polarity_sign < 0 else Rp_cor
            sr = run_physics_guided_scenario(S_cor, Rp, a4c, sc.w_op_passband, sc.polarity_sign, w_target_pos, solver_cfg, seed=seed)
            tr4 = sr["S_enh_geological"][:, ix_loc][::2]
            cand_list.append((sc.scenario_id, tr4, sc.well_calibration_leakage))
            scen_traces[sc.scenario_id] = tr4

        tr_orig_ref = cand_list[0][1]

        for tdr_mode in ["checkshot_sonic_drift", "opendtect_wlt"]:
            ws = np.load(syn_dir / f"{tag}_synthetics_{tdr_mode}.npz")
            t4 = ws["times_ms"]
            r_well = ws["reflectivity_zero_filled"]
            v_well = ws["valid_mask"].astype(bool)
            s_well_bb = fftconvolve(r_well, w_tgt_4ms, mode="same")
            M_ev = tie.energy_support(v_well, w_tgt_4ms, 0.05) & (t4 >= 600.0) & (t4 <= 1300.0)

            for cname, tr4, leak in cand_list:
                p_c, _, r_c = tie.circular_null(tr4, s_well_bb, M_ev, 2000, 31, np.random.default_rng(seed))
                ci95, _ = tie.block_bootstrap_corr(tr4, s_well_bb, M_ev, 31, 1000, np.random.default_rng(seed))
                delta_r, d_lo, d_hi = _paired_block_bootstrap_delta(tr4, tr_orig_ref, s_well_bb, M_ev, 31, 1000, seed)
                a_m = tr4[M_ev] - np.mean(tr4[M_ev])
                b_m = s_well_bb[M_ev] - np.mean(s_well_bb[M_ev])
                nrms = float(np.sqrt(np.mean((a_m / (np.std(a_m) + 1e-30) - b_m / (np.std(b_m) + 1e-30)) ** 2)))
                well_tie_rows.append(
                    {
                        "well": well,
                        "tdr_mode": tdr_mode,
                        "method": cname,
                        "n_eval_4ms": int(M_ev.sum()),
                        "corr_well_bb": round(float(r_c), 4),
                        "p_circular": round(float(p_c), 4),
                        "ci95_lo": round(float(ci95[0]), 4),
                        "ci95_hi": round(float(ci95[1]), 4),
                        "delta_r_vs_orig": round(float(delta_r), 4),
                        "delta_ci95_lo": round(float(d_lo), 4),
                        "delta_ci95_hi": round(float(d_hi), 4),
                        "delta_sig_pos_vs_orig": bool(d_lo > 0.0),
                        "nrms_std_matched": round(nrms, 4),
                        "leakage_status": leak,
                    }
                )

            if tdr_mode == "opendtect_wlt":
                z_log = d_las.depth_m.to_numpy(dtype=np.float64)
                t_log_ms = np.interp(z_log, wlt_arr[:, 0], wlt_arr[:, 1]) * 1e3

                def _to_t4(arr):
                    fin = np.isfinite(arr) & np.isfinite(t_log_ms)
                    return np.interp(t4, t_log_ms[fin], arr[fin], left=np.nan, right=np.nan) if fin.any() else np.full_like(t4, np.nan)

                # Formation-top alignment analysis
                mk_list = []
                for _, mr in markers_od.iterrows():
                    mname = str(mr["name"]).strip()
                    if mname not in KEY_MARKERS:
                        continue
                    md = float(mr["md_m"])
                    tb_mk = float(np.interp(md, wlt_arr[:, 0], wlt_arr[:, 1]) * 1e3)
                    ta_mk = float(np.interp(md, z_cs, t_cs_ms)) if (z_cs.min() <= md <= z_cs.max()) else np.nan
                    if not (605.0 <= tb_mk <= 1295.0):
                        continue
                    mk_list.append((mname, tb_mk))

                    # Local log values +/- 10 m around marker
                    m_win = (z_log >= md - 10.0) & (z_log <= md + 10.0)
                    m_above = (z_log >= md - 15.0) & (z_log < md) & good
                    m_below = (z_log > md) & (z_log <= md + 15.0) & good
                    d_ai = (
                        float((np.nanmean(d_las.ai_calc[m_below]) - np.nanmean(d_las.ai_calc[m_above])) / 1e6)
                        if (m_above.any() and m_below.any())
                        else np.nan
                    )
                    # Nearest seismic extremum offset (ms) within +/- 20 ms of TDR-B marker time
                    def _nearest_ext_ms(tr):
                        k0 = int(np.argmin(np.abs(t4 - tb_mk)))
                        lo_i, hi_i = max(0, k0 - 5), min(len(t4), k0 + 6)
                        seg = np.abs(tr[lo_i:hi_i])
                        pks, _ = find_peaks(seg)
                        if len(pks) > 0:
                            best = pks[int(np.argmin(np.abs((lo_i + pks) - k0)))]
                            k_ext = lo_i + best
                        else:
                            k_ext = lo_i + int(np.argmax(seg))
                        return round(float(t4[k_ext] - tb_mk), 1), round(float(tr[k_ext]), 3)

                    off_orig, amp_orig = _nearest_ext_ms(tr_orig_ref)
                    off_4ca, amp_4ca = _nearest_ext_ms(S_4c_aligned_geo[:, ix_loc][::2])
                    off_s1, amp_s1 = _nearest_ext_ms(scen_traces["S1"])
                    off_s2, amp_s2 = _nearest_ext_ms(scen_traces["S2"])
                    off_s5, amp_s5 = _nearest_ext_ms(scen_traces["S5"])
                    marker_rows.append(
                        {
                            "well": well,
                            "marker": mname,
                            "md_m": round(md, 1),
                            "twt_tdr_b_ms": round(tb_mk, 1),
                            "twt_tdr_a_ms": round(ta_mk, 1) if np.isfinite(ta_mk) else np.nan,
                            "tdr_a_minus_b_ms": round(ta_mk - tb_mk, 1) if np.isfinite(ta_mk) else np.nan,
                            "delta_ai_1e6": round(d_ai, 3) if np.isfinite(d_ai) else np.nan,
                            "gr_local_api": round(float(np.nanmean(d_las.gr[m_win])), 1) if m_win.any() else np.nan,
                            "phie_local": round(float(np.nanmean(d_las.phie[m_win])), 3) if m_win.any() else np.nan,
                            "rhob_local": round(float(np.nanmean(d_las.rhob[m_win]) / 1000.0), 3) if m_win.any() else np.nan,
                            "vp_local_ms": round(float(np.nanmean(vp[m_win])), 1) if m_win.any() else np.nan,
                            "orig_ext_offset_ms": off_orig,
                            "4c_aligned_ext_offset_ms": off_4ca,
                            "s1_ext_offset_ms": off_s1,
                            "s2_ext_offset_ms": off_s2,
                            "s1_amp_at_ext": amp_s1,
                            "s5_amp_at_ext": amp_s5,
                        }
                    )

                plot_bundles[well] = {
                    "t4": t4,
                    "valid_mask": v_well,
                    "gr_t4": _to_t4(d_las.gr.to_numpy()),
                    "phie_t4": _to_t4(d_las.phie.to_numpy()),
                    "rhob_t4": _to_t4(np.where(good, d_las.rhob.to_numpy() / 1000.0, np.nan)),
                    "vp_t4": _to_t4(np.where(good, vp, np.nan)),
                    "ai_t4": _to_t4(np.where(good, d_las.ai_calc.to_numpy() / 1e6, np.nan)),
                    "s_well_bb": s_well_bb,
                    "orig_rev": tr_orig_ref,
                    "4c_aligned": S_4c_aligned_geo[:, ix_loc][::2],
                    "S1_LOWO": res_lowo["S_enh_geological"][:, ix_loc][::2],
                    "S2": scen_traces["S2"],
                    "S5": scen_traces["S5"],
                    "markers_twt": mk_list,
                }

    audit_df = pd.DataFrame(audit_rows)
    tie_df = pd.DataFrame(well_tie_rows)
    mk_df = pd.DataFrame(marker_rows)
    audit_df.to_csv(val_tab_dir / "task5_well_data_and_tdr_audit.csv", index=False)
    tie_df.to_csv(val_tab_dir / "task5_well_tie_expanded.csv", index=False)
    mk_df.to_csv(val_tab_dir / "task5_formation_tops_alignment.csv", index=False)

    # Pooled summary by TDR mode
    pooled_frames = []
    for tdr in ["opendtect_wlt", "checkshot_sonic_drift"]:
        sub = tie_df[tie_df.tdr_mode == tdr]
        agg = (
            sub.groupby("method", as_index=False)
            .agg(
                mean_r=("corr_well_bb", "mean"),
                min_r=("corr_well_bb", "min"),
                max_r=("corr_well_bb", "max"),
                mean_delta_vs_orig=("delta_r_vs_orig", "mean"),
                n_wells_delta_sig_pos=("delta_sig_pos_vs_orig", "sum"),
                mean_nrms=("nrms_std_matched", "mean"),
            )
        )
        sig_pos = (
            sub.assign(ok=(sub.corr_well_bb > 0) & (sub.p_circular < 0.05))
            .groupby("method")["ok"]
            .sum()
            .to_dict()
        )
        agg["n_sig_pos_4wells"] = agg["method"].map(sig_pos).astype(int)
        agg.insert(0, "tdr_mode", tdr)
        pooled_frames.append(agg.sort_values("mean_r", ascending=False))
    pooled_df = pd.concat(pooled_frames, ignore_index=True).round(4)
    pooled_df.to_csv(val_tab_dir / "task5_well_tie_pooled_summary.csv", index=False)

    return {
        "audit_df": audit_df,
        "tie_df": tie_df,
        "pooled_df": pooled_df,
        "mk_df": mk_df,
        "tdr_diff_profiles": tdr_diff_profiles,
        "plot_bundles": plot_bundles,
    }


if __name__ == "__main__":
    from seisres.welltie import pipeline

    ROOT = pipeline.find_project_root()
    out = run_task5(ROOT, ROOT / "notebooks/stage5/validation/tables")
    print("=== Task 5 Well Data & TDR Audit ===")
    print(out["audit_df"][["well", "qc_good_frac", "caliper_present", "n_checkshot_knots", "cs_twt_max_ms", "tdr_a_minus_b_mean_ms_600_1300", "tdr_a_minus_b_abs_max_ms_600_1300", "datum_and_qc_notes"]].to_string(index=False))
    print("\n=== Task 5 Pooled Multi-Well Validation (Including 4C_aligned & PureVar Controls!) ===")
    print(out["pooled_df"].to_string(index=False))
