"""Stage 5: Quantitative seismic validation, synthetic thin-bed wedge benchmark,
4-well geological validation, and cross-scenario uncertainty/robustness analysis.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve, find_peaks, welch
from scipy.stats import kurtosis as scipy_kurtosis

from seisres.welltie import io as wt_io
from seisres.welltie import logqc, pipeline, tie
from seisres.welltie import wavelet as wt_wav

try:
    from scripts.physics_guided_model import (
        UNetSmall,
        forward_convolve_np,
        run_physics_guided_scenario,
        tiled_inference_4c,
    )
    from scripts.wavelet_scenarios import (
        WaveletScenario,
        build_target_broadband_wavelet,
        load_lowo_2ms_wavelets,
        scale_passband_unity,
    )
except ImportError:
    from physics_guided_model import (
        UNetSmall,
        forward_convolve_np,
        run_physics_guided_scenario,
        tiled_inference_4c,
    )
    from wavelet_scenarios import (
        WaveletScenario,
        build_target_broadband_wavelet,
        load_lowo_2ms_wavelets,
        scale_passband_unity,
    )

WELLS = ["F02-1", "F03-2", "F03-4", "F06-1"]
V_MEDIAN_F3_M_S = 2160.0  # median QC-good sonic velocity in F3 clinoform interval


# =============================================================================
# Section 8: Comprehensive Quantitative Section Metrics (A, B, C, D)
# =============================================================================
def _acf_fwhm_ms(sec: np.ndarray, dt_ms: float = 2.0, max_lag: int = 40) -> float:
    """Full-width at half-maximum (ms) of the mean trace autocorrelation main lobe.

    Measures effective wavelet temporal width directly from the seismic section.
    """
    X = sec - np.mean(sec, axis=0, keepdims=True)
    nt, nx = X.shape
    step = max(1, nx // 200)
    acf_sum = np.zeros(2 * max_lag + 1, dtype=np.float64)
    n_ok = 0
    for j in range(0, nx, step):
        tr = X[:, j]
        v = float(np.var(tr))
        if v <= 0 or not np.all(np.isfinite(tr)):
            continue
        full = np.correlate(tr, tr, mode="full")
        mid = nt - 1
        acf_sum += full[mid - max_lag : mid + max_lag + 1] / (nt * v)
        n_ok += 1
    acf = acf_sum / max(n_ok, 1)
    acf /= acf[max_lag] + 1e-30
    # Positive side from lag 0 until crossing 0.5
    pos = acf[max_lag:]
    idx = np.flatnonzero(pos <= 0.5)
    if len(idx) == 0 or idx[0] == 0:
        return np.nan
    k = int(idx[0])
    # Linear interpolation for sub-sample half-crossing
    frac = (pos[k - 1] - 0.5) / (pos[k - 1] - pos[k] + 1e-30)
    half_width_samples = (k - 1) + frac
    return float(2.0 * half_width_samples * dt_ms)


def _semblance_3trace(sec: np.ndarray) -> float:
    """Mean 3-trace local horizontal semblance (measures lateral reflector continuity)."""
    s0, s1, s2 = sec[:, :-2], sec[:, 1:-1], sec[:, 2:]
    num = np.sum((s0 + s1 + s2) ** 2, axis=0)
    den = 3.0 * np.sum(s0**2 + s1**2 + s2**2, axis=0) + 1e-30
    return float(np.mean(num / den))


def compute_section_metrics(
    name: str,
    S_orig: np.ndarray,
    S_enh: np.ndarray,
    S_rec: np.ndarray | None,
    R_est: np.ndarray | None,
    times_2ms: np.ndarray,
    t_min_ms: float = 200.0,
    t_max_ms: float = 1640.0,
    dt_ms: float = 2.0,
) -> dict:
    """Compute all Section 8A-8D metrics on the interior analysis time window."""
    m = (times_2ms >= t_min_ms) & (times_2ms <= t_max_ms)
    a = S_orig[m].astype(np.float64)
    b = S_enh[m].astype(np.float64)

    # 8A. Frequency-domain metrics (Welch PSD averaged across all traces)
    fs = 1000.0 / dt_ms
    f, po = welch(a, fs=fs, window="hann", nperseg=256, noverlap=128, axis=0)
    po = np.mean(po, axis=1)
    _, pe = welch(b, fs=fs, window="hann", nperseg=256, noverlap=128, axis=0)
    pe = np.mean(pe, axis=1)
    ao, ae = np.sqrt(np.maximum(po, 0.0)), np.sqrt(np.maximum(pe, 0.0))

    bm = wt_wav.band_metrics(f, ae, drop_db=6.0, fmin=4.0)
    f_cent = float(np.sum(f * pe) / (np.sum(pe) + 1e-30))
    hf_inband_60_100 = float(np.sum(pe[(f >= 60.0) & (f <= 100.0)]) / (np.sum(pe) + 1e-30))
    super_nyq_gt_125 = float(np.sum(pe[f > 125.0]) / (np.sum(pe) + 1e-30))
    b5_80 = (f >= 5.0) & (f <= 80.0)
    spec_corr = float(np.corrcoef(ao[b5_80], ae[b5_80])[0, 1])

    # 8B. Amplitude preservation
    rms_orig = float(np.sqrt(np.mean(a**2)))
    rms_enh = float(np.sqrt(np.mean(b**2)))
    std_enh = float(np.std(b))
    p995_enh = float(np.percentile(np.abs(b), 99.5))
    peak_enh = float(np.max(np.abs(b)))
    kurt_enh = float(scipy_kurtosis(b.ravel(), fisher=True))
    corr_orig = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    diff_rms_ratio = float(np.sqrt(np.mean((b - a) ** 2)) / (rms_orig + 1e-30))

    # 8C. Resolution-related & geological continuity metrics
    acf_fwhm = _acf_fwhm_ms(b, dt_ms=dt_ms)
    vert_res_proxy_m = float(V_MEDIAN_F3_M_S / (4.0 * max(f_cent, 1e-6)))
    event_sharpness = float(np.mean(np.abs(np.diff(b, axis=0))) / (std_enh + 1e-30))
    lat_adj_corr = float(np.corrcoef(b[:, :-1].ravel(), b[:, 1:].ravel())[0, 1])
    semb_3tr = _semblance_3trace(b)

    # 8D. Forward-model reconstruction metrics
    rec_corr = rec_rmse = rec_nrmse = rec_res_energy = np.nan
    if S_rec is not None:
        r_arr = S_rec[m].astype(np.float64)
        res = a - r_arr
        rec_corr = float(np.corrcoef(a.ravel(), r_arr.ravel())[0, 1])
        rec_rmse = float(np.sqrt(np.mean(res**2)))
        rec_nrmse = float(rec_rmse / (np.std(a) + 1e-30))
        rec_res_energy = float(np.sum(res**2) / (np.sum(a**2) + 1e-30))

    # Reflectivity stats
    refl_std = refl_p995 = refl_fpos = refl_fneg = refl_kurt = np.nan
    if R_est is not None:
        rm = R_est[m].astype(np.float64)
        refl_std = float(np.std(rm))
        refl_p995 = float(np.percentile(np.abs(rm), 99.5))
        thr = 0.05 * refl_p995
        refl_fpos = float(np.mean(rm > thr))
        refl_fneg = float(np.mean(rm < -thr))
        refl_kurt = float(scipy_kurtosis(rm.ravel(), fisher=True))

    return {
        "scenario": name,
        # 8A Frequency
        "f_peak_hz": round(float(bm["f_peak_hz"]), 2),
        "f_centroid_hz": round(f_cent, 2),
        "f_lo_6db_hz": round(float(bm["f_lo_hz"]), 2),
        "f_hi_6db_hz": round(float(bm["f_hi_hz"]), 2),
        "bw_6db_hz": round(float(bm["bandwidth_hz"]), 2),
        "hf_energy_60_100hz": round(hf_inband_60_100, 4),
        "super_nyq_gt125hz": round(super_nyq_gt_125, 6),
        "spec_amp_corr_5_80hz": round(spec_corr, 4),
        # 8B Amplitude
        "rms_amp": round(rms_enh, 4),
        "rms_ratio_vs_orig": round(rms_enh / (rms_orig + 1e-30), 4),
        "p995_abs_amp": round(p995_enh, 4),
        "peak_abs_amp": round(peak_enh, 4),
        "std_amp": round(std_enh, 4),
        "kurtosis_excess": round(kurt_enh, 3),
        "corr_with_orig": round(corr_orig, 4),
        "diff_rms_ratio": round(diff_rms_ratio, 4),
        # 8C Resolution & continuity
        "acf_fwhm_ms": round(acf_fwhm, 2),
        "vert_res_proxy_m": round(vert_res_proxy_m, 2),
        "event_sharpness": round(event_sharpness, 4),
        "lateral_adj_corr": round(lat_adj_corr, 4),
        "semblance_3trace": round(semb_3tr, 4),
        # 8D Reconstruction
        "rec_corr": round(rec_corr, 4) if np.isfinite(rec_corr) else np.nan,
        "rec_rmse": round(rec_rmse, 4) if np.isfinite(rec_rmse) else np.nan,
        "rec_nrmse": round(rec_nrmse, 4) if np.isfinite(rec_nrmse) else np.nan,
        "rec_res_energy": round(rec_res_energy, 4) if np.isfinite(rec_res_energy) else np.nan,
        # Reflectivity
        "refl_std": round(refl_std, 4) if np.isfinite(refl_std) else np.nan,
        "refl_p995": round(refl_p995, 4) if np.isfinite(refl_p995) else np.nan,
        "refl_frac_pos": round(refl_fpos, 4) if np.isfinite(refl_fpos) else np.nan,
        "refl_frac_neg": round(refl_fneg, 4) if np.isfinite(refl_fneg) else np.nan,
        "refl_kurtosis": round(refl_kurt, 3) if np.isfinite(refl_kurt) else np.nan,
    }


# =============================================================================
# Section 8C/8D: Controlled Ground-Truth Synthetic Thin-Bed Wedge Benchmark
# =============================================================================
def _eval_wedge_section(
    sec: np.ndarray,
    clean_target: np.ndarray,
    seps: np.ndarray,
    t_top: int,
    pol_sign: int,
    same_pol: bool,
) -> dict:
    sig = pol_sign * sec
    nt = sec.shape[0]
    res_flags, false_cnt, timing_errs = [], [], []
    for k, sep in enumerate(seps):
        tr = sig[:, k * 8 + 4]
        loc_max = float(np.max(np.abs(tr[t_top - 15 : t_top + sep + 15])) + 1e-12)
        pk_p, _ = find_peaks(tr / loc_max, height=0.25, distance=2)
        pk_n, _ = find_peaks(-tr / loc_max, height=0.25, distance=2)
        if same_pol:
            near_t = [p for p in pk_p if abs(p - t_top) <= 1]
            near_b = [p for p in pk_p if abs(p - (t_top + sep)) <= 1 and p != (near_t[0] if near_t else -1)]
            ok = False
            if near_t and near_b:
                p1, p2 = near_t[0], near_b[0]
                if p2 > p1 + 1:
                    valley = float(np.min(tr[p1 : p2 + 1]) / (min(tr[p1], tr[p2]) + 1e-12))
                    ok = valley < 0.85
                    if ok:
                        timing_errs.append(0.5 * (abs(p1 - t_top) + abs(p2 - (t_top + sep))) * 2.0)
        else:
            near_t = [p for p in pk_p if abs(p - t_top) <= 1]
            near_b = [p for p in pk_n if abs(p - (t_top + sep)) <= 1]
            ok = bool(near_t and near_b)
            if ok:
                timing_errs.append(0.5 * (abs(near_t[0] - t_top) + abs(near_b[0] - (t_top + sep))) * 2.0)
        res_flags.append(ok)
        far = [
            p for p in np.r_[pk_p, pk_n]
            if (35 <= p < t_top - 12) or (t_top + sep + 12 < p < nt - 35)
        ]
        false_cnt.append(len(far))

    # SNR & correlation against clean zero-phase broadband ground truth (interior [40:210])
    sl = slice(40, 210)
    gt = clean_target[sl].astype(np.float64)
    pr = sec[sl].astype(np.float64)
    # Match single global sign-preserving scale only for clean-target SNR reference
    g_sc = max(float(np.sum(gt * pr) / (np.sum(pr**2) + 1e-30)), 0.0)
    err = gt - g_sc * pr
    snr_db = float(10.0 * np.log10((np.sum(gt**2) + 1e-30) / (np.sum(err**2) + 1e-30)))
    corr_gt = float(np.corrcoef(gt.ravel(), pr.ravel())[0, 1])

    min_ms = min([int(seps[i] * 2) for i, r in enumerate(res_flags) if r], default=np.nan)
    return {
        "min_resolved_ms": float(min_ms) if np.isfinite(min_ms) else np.nan,
        "resolved_fraction": round(float(np.mean(res_flags)), 4),
        "false_reflectors_per_trace": round(float(np.mean(false_cnt)), 3),
        "mean_timing_error_ms": round(float(np.mean(timing_errs)), 3) if timing_errs else np.nan,
        "corr_vs_clean_broadband_gt": round(corr_gt, 4),
        "snr_vs_clean_broadband_gt_db": round(snr_db, 2),
    }


def run_synthetic_wedge_benchmark(
    model: UNetSmall,
    scenarios: list[WaveletScenario],
    w_target_pos: np.ndarray,
    inf_cfg: dict,
    solver_cfg: dict,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Controlled synthetic thin-bed wedge test (opposite-polarity & same-polarity) using
    the S1 well-based wavelet + realistic band-limited noise (~15.5 dB local SNR) as truth,
    evaluating Original, Baseline 4C, and all 7 Stage 5 scenarios (including wavelet mismatch!).
    """
    rng = np.random.default_rng(seed)
    seps = np.arange(2, 21)  # 4 ms to 40 ms
    nt, nx = 256, len(seps) * 8
    t_top = 120

    s1 = next(sc for sc in scenarios if sc.scenario_id == "S1")
    s2 = next(sc for sc in scenarios if sc.scenario_id == "S2")
    w_true = s1.w_op_passband
    w_noise_filt = s2.w_op_passband

    rows = []
    saved_sections = {}

    for same_pol, wtype in [(False, "opposite_polarity_pos_neg"), (True, "same_polarity_pos_pos")]:
        Rt = np.zeros((nt, nx), dtype=np.float32)
        for k, sep in enumerate(seps):
            Rt[t_top, k * 8 : (k + 1) * 8] = +1.0
            Rt[t_top + sep, k * 8 : (k + 1) * 8] = +1.0 if same_pol else -1.0

        Sc = forward_convolve_np(Rt, w_true)
        # Band-limited realistic seismic noise (~15.5 dB local SNR in active wedge window)
        n_raw = rng.normal(0.0, 1.0, size=Sc.shape)
        n_band = forward_convolve_np(n_raw, w_noise_filt)
        sig_rms = float(np.sqrt(np.mean(Sc[t_top - 20 : t_top + 40] ** 2)))
        n_band = n_band / (float(np.std(n_band)) + 1e-12) * (sig_rms / 6.0)
        Sw_raw = Sc + n_band
        scale = float(np.sqrt(np.mean(Sw_raw**2)))
        Sw = np.clip(Sw_raw / scale, -5.0, 5.0).astype(np.float32)

        # Clean zero-phase broadband ground truth in reversed F3 display polarity
        S_clean_gt = forward_convolve_np(Rt / scale, -w_target_pos)

        # 4C priors (+Sw and -Sw)
        R_pos, _ = tiled_inference_4c(
            model, Sw, int(inf_cfg["patch_size"]), int(inf_cfg["stride"]), float(inf_cfg["hann_floor"]), int(inf_cfg["batch_size"])
        )
        R_neg, _ = tiled_inference_4c(
            model, -Sw, int(inf_cfg["patch_size"]), int(inf_cfg["stride"]), float(inf_cfg["hann_floor"]), int(inf_cfg["batch_size"])
        )
        S_4c_unscaled = forward_convolve_np(R_pos, w_target_pos)
        alpha_4c = float(
            np.sqrt(np.mean(Sw[40:210] ** 2)) / (np.sqrt(np.mean(S_4c_unscaled[40:210] ** 2)) + 1e-12)
        )
        S_4c = (S_4c_unscaled * alpha_4c).astype(np.float32)

        saved_sections[wtype] = {
            "R_true": Rt,
            "S_clean_gt": S_clean_gt,
            "Original": Sw,
            "Baseline_4C": S_4c,
            "seps_ms": (seps * 2.0).astype(float),
            "t_top": t_top,
        }

        # Original & Baseline 4C
        rows.append(dict(wedge_type=wtype, scenario="Original", **_eval_wedge_section(Sw, S_clean_gt, seps, t_top, -1, same_pol)))
        rows.append(dict(wedge_type=wtype, scenario="Baseline_4C", **_eval_wedge_section(S_4c, S_clean_gt, seps, t_top, -1, same_pol)))

        # All 7 scenarios
        for sc in scenarios:
            Rp = R_neg if sc.polarity_sign < 0 else R_pos
            res = run_physics_guided_scenario(
                Sw, Rp, alpha_4c, sc.w_op_passband, sc.polarity_sign, w_target_pos, solver_cfg, seed=seed
            )
            saved_sections[wtype][sc.scenario_id] = res["S_enh"]
            rows.append(
                dict(
                    wedge_type=wtype,
                    scenario=sc.scenario_id,
                    **_eval_wedge_section(res["S_enh"], S_clean_gt, seps, t_top, -1, same_pol),
                )
            )

    return pd.DataFrame(rows), saved_sections


# =============================================================================
# Section 9: 4-Well Geological Validation (AI, Synthetic, GR, Porosity, Markers)
# =============================================================================
def run_multiwell_validation(
    root: Path,
    well_inline_results: dict[str, dict],
    scenarios: list[WaveletScenario],
    w_target_pos: np.ndarray,
    solver_cfg: dict,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Validate Original, Baseline 4C, all 7 scenarios, AND strictly out-of-well LOWO S1
    against F02-1, F03-2, F03-4, and F06-1 under BOTH TDR-A and TDR-B.
    """
    cfg = pipeline.load_config(root=root)
    syn_dir = root / "notebooks/audit/wavelet_calibration/synthetics"
    w_tgt_4ms, _ = build_target_broadband_wavelet(
        dt_ms=4.0, length=31, f1=6.0, f2=12.0, f3=78.0, f4=96.0
    )
    lowo_2ms = load_lowo_2ms_wavelets(root)

    rows = []
    well_plot_bundles = {}

    for well in WELLS:
        tag = well.replace("-", "_")
        ires = well_inline_results[well]
        xl = ires["inline_data"]["crosslines"]
        t2 = ires["inline_data"]["times_2ms_ms"]
        well_xl = int(ires["well_xl"])
        ix = int(np.argmin(np.abs(xl - well_xl)))
        assert int(xl[ix]) == well_xl, f"{well}: XL {well_xl} not exact match ({xl[ix]})"

        # Load LAS curves (GR, PHIE, AI) & markers for geological cross-check
        src = pipeline.well_sources(cfg, well)
        d_las, meta, _ = pipeline._logs(cfg, src)
        # Also read PHIE explicitly (pipeline._logs doesn't request PHIE)
        d_phie, _ = wt_io.read_las(src["las"], {"phie": "PHIE"})
        d_las["phie"] = d_phie["phie"]
        d_las, qrep = logqc.log_qc(d_las, cfg.log_qc)
        markers_tops = wt_io.read_markers(src["markers"])
        markers_od = wt_io.read_opendtect_markers(src["opendtect_wlm"])

        # Run strictly out-of-well LOWO S1 sensitivity on a 33-trace corridor centered on well_xl
        x0 = max(0, ix - 16)
        x1 = min(len(xl), ix + 17)
        ix_loc = ix - x0
        res_lowo_blind = run_physics_guided_scenario(
            ires["inline_data"]["seismic_2ms_norm"][:, x0:x1],
            ires["baseline"]["R_neg_raw"][:, x0:x1],
            ires["baseline"]["alpha_4c"],
            lowo_2ms[well],
            -1,
            w_target_pos,
            solver_cfg,
            seed=seed,
        )

        for tdr_mode in ["checkshot_sonic_drift", "opendtect_wlt"]:
            ws = np.load(syn_dir / f"{tag}_synthetics_{tdr_mode}.npz")
            t4 = ws["times_ms"]
            assert np.allclose(t2[::2], t4), "4 ms and 2 ms decimated grids misaligned!"
            r_well = ws["reflectivity_zero_filled"]
            v_well = ws["valid_mask"].astype(bool)

            # Target-bandpass well synthetic (positive AI jump -> positive peak)
            s_well_bb = fftconvolve(r_well, w_tgt_4ms, mode="same")
            M_ev = tie.energy_support(v_well, w_tgt_4ms, 0.05) & (t4 >= 600.0) & (t4 <= 1300.0)

            # Build candidate traces in GEOLOGICAL sign (positive AI jump -> peak) decimated to native 4 ms
            candidates = [
                ("Original_F3_rev_sign", -ires["inline_data"]["seismic_2ms_norm"][:, ix][::2], "none (seismic negated for reversed convention)"),
                ("Baseline_4C_raw_sign", ires["baseline"]["S_enh"][:, ix][::2], "none (4C trained on normal polarity)"),
                ("S1_LOWO_blind_check", res_lowo_blind["S_enh_geological"][:, ix_loc][::2], "100% blind to this well (3-well LOWO wavelet)"),
            ]
            for sc in scenarios:
                candidates.append(
                    (
                        sc.scenario_id,
                        ires["scenarios"][sc.scenario_id]["S_enh_geological"][:, ix][::2],
                        sc.well_calibration_leakage,
                    )
                )

            for cname, tr4, leak_note in candidates:
                p_c, _, r_c = tie.circular_null(tr4, s_well_bb, M_ev, 2000, 31, np.random.default_rng(seed))
                ci95, _ = tie.block_bootstrap_corr(tr4, s_well_bb, M_ev, 31, 1000, np.random.default_rng(seed))
                # Polarity-preserving NRMSE on M_ev (unit-std scaling)
                a_m = tr4[M_ev] - np.mean(tr4[M_ev])
                b_m = s_well_bb[M_ev] - np.mean(s_well_bb[M_ev])
                a_n = a_m / (np.std(a_m) + 1e-30)
                b_n = b_m / (np.std(b_m) + 1e-30)
                nrms_std = float(np.sqrt(np.mean((a_n - b_n) ** 2)))
                rows.append(
                    {
                        "well": well,
                        "inline": int(ires["inline_data"]["inline"]),
                        "crossline": well_xl,
                        "tdr_mode": tdr_mode,
                        "scenario": cname,
                        "n_eval_4ms": int(M_ev.sum()),
                        "corr_well_broadband": round(float(r_c), 4),
                        "p_circular_two_sided": round(float(p_c), 4),
                        "ci95_lo": round(float(ci95[0]), 4),
                        "ci95_hi": round(float(ci95[1]), 4),
                        "nrms_std_matched": round(nrms_std, 4),
                        "caliper_qc": bool(qrep["caliper_available"]),
                        "datum_warning": "F03-4 4.1m KB mismatch" if well == "F03-4" else "OK",
                        "leakage_disclosure": leak_note,
                    }
                )

            # Save geological curves mapped to TWT (for TDR-B visualization + marker tie table)
            if tdr_mode == "opendtect_wlt":
                wlt = wt_io.read_opendtect_d2t(src["opendtect_wlt"])
                o = np.argsort(wlt[:, 0])
                wlt = wlt[o]
                _, ui = np.unique(wlt[:, 0], return_index=True)
                wlt = wlt[ui]
                z_log = d_las.depth_m.to_numpy()
                t_log_ms = np.interp(z_log, wlt[:, 0], wlt[:, 1]) * 1e3
                # Bin GR, PHIE, AI onto 4 ms grid for plotting
                def _to_t4(arr):
                    fin = np.isfinite(arr) & np.isfinite(t_log_ms)
                    return np.interp(t4, t_log_ms[fin], arr[fin], left=np.nan, right=np.nan) if fin.any() else np.full_like(t4, np.nan)

                mk_twt = []
                for _, mr in markers_od.iterrows():
                    mname = str(mr["name"]).strip()
                    if mname in ("FS8", "FS7", "Truncation", "Truncation 1", "Top Foresets", "FS6", "MFS4", "FS4"):
                        tm = float(np.interp(mr["md_m"], wlt[:, 0], wlt[:, 1]) * 1e3)
                        if 605 <= tm <= 1295:
                            mk_twt.append((mname, tm))

                well_plot_bundles[well] = {
                    "t4": t4,
                    "valid_mask": v_well,
                    "M_ev": M_ev,
                    "gr_t4": _to_t4(d_las.gr.to_numpy()),
                    "phie_t4": _to_t4(d_las.phie.to_numpy()),
                    "ai_t4": _to_t4(np.where(d_las.good.to_numpy(bool), d_las.ai_calc.to_numpy() / 1e6, np.nan)),
                    "s_well_bb": s_well_bb,
                    "orig_rev": -ires["inline_data"]["seismic_2ms_norm"][:, ix][::2],
                    "baseline_4c": ires["baseline"]["S_enh"][:, ix][::2],
                    "S1": ires["scenarios"]["S1"]["S_enh_geological"][:, ix][::2],
                    "S2": ires["scenarios"]["S2"]["S_enh_geological"][:, ix][::2],
                    "S5": ires["scenarios"]["S5"]["S_enh_geological"][:, ix][::2],
                    "markers_twt": mk_twt,
                }

    return pd.DataFrame(rows), well_plot_bundles


# =============================================================================
# Section 11: Cross-Scenario Uncertainty & Robustness Analysis
# =============================================================================
def compute_uncertainty_and_robustness(
    il362_res: dict,
    scenarios: list[WaveletScenario],
    well_val_df: pd.DataFrame,
    t_min_ms: float = 200.0,
    t_max_ms: float = 1640.0,
) -> dict:
    """Quantify stable vs phase-dependent vs spectrum-dependent features across all 7 scenarios."""
    t2 = il362_res["inline_data"]["times_2ms_ms"]
    m = (t2 >= t_min_ms) & (t2 <= t_max_ms)
    S_orig = il362_res["inline_data"]["seismic_2ms_norm"]

    rev_ids = ["S1", "S2", "S3_m30", "S3_p30", "S4_m30", "S4_p30"]
    rev_stack = np.stack([il362_res["scenarios"][sid]["S_enh"] for sid in rev_ids], axis=0)
    ens_mean = np.mean(rev_stack, axis=0).astype(np.float32)
    ens_std = np.std(rev_stack, axis=0).astype(np.float32)

    S1 = il362_res["scenarios"]["S1"]["S_enh"]
    S2 = il362_res["scenarios"]["S2"]["S_enh"]
    S3m = il362_res["scenarios"]["S3_m30"]["S_enh"]
    S3p = il362_res["scenarios"]["S3_p30"]["S_enh"]
    S4m = il362_res["scenarios"]["S4_m30"]["S_enh"]
    S4p = il362_res["scenarios"]["S4_p30"]["S_enh"]
    S5 = il362_res["scenarios"]["S5"]["S_enh"]

    rms0 = float(np.sqrt(np.mean(S_orig[m] ** 2)))
    phase_diff_lsq = np.abs(S3p - S3m)
    phase_diff_stat = np.abs(S4p - S4m)
    spec_diff_s1_s2 = np.abs(S1 - S2)
    pol_diff_seismic_s2_s5 = np.abs(S2 - S5)

    # Pairwise correlation matrix of enhanced seismic across all 7 scenarios + Original + Baseline 4C
    labels = ["Original", "Baseline_4C"] + [sc.scenario_id for sc in scenarios]
    vecs = [S_orig[m].ravel(), il362_res["baseline"]["S_enh"][m].ravel()] + [
        il362_res["scenarios"][sc.scenario_id]["S_enh"][m].ravel() for sc in scenarios
    ]
    pair_seis_corr = pd.DataFrame(np.corrcoef(vecs), index=labels, columns=labels)

    # Pairwise correlation matrix of ESTIMATED REFLECTIVITY R_est across scenarios (exposes S5 polarity flip!)
    r_labels = ["Baseline_4C"] + [sc.scenario_id for sc in scenarios]
    r_vecs = [il362_res["baseline"]["R_4c_scaled"][m].ravel()] + [
        il362_res["scenarios"][sc.scenario_id]["R_est"][m].ravel() for sc in scenarios
    ]
    pair_refl_corr = pd.DataFrame(np.corrcoef(r_vecs), index=r_labels, columns=r_labels)

    # Well polarity discrimination summary (TDR-B opendtect_wlt & TDR-A checkshot_sonic_drift)
    well_summary = {}
    for tdr in ["checkshot_sonic_drift", "opendtect_wlt"]:
        sub = well_val_df[well_val_df.tdr_mode == tdr]
        agg = (
            sub.groupby("scenario", as_index=False)
            .agg(
                mean_r=("corr_well_broadband", "mean"),
                min_r=("corr_well_broadband", "min"),
                max_r=("corr_well_broadband", "max"),
                n_pos=("corr_well_broadband", lambda x: int((x > 0).sum())),
                n_sig_pos=("p_circular_two_sided", lambda s: 0),  # filled below
                mean_nrms=("nrms_std_matched", "mean"),
            )
        )
        # Count positive AND p < 0.05 properly
        sig_counts = (
            sub.assign(ok=(sub.corr_well_broadband > 0) & (sub.p_circular_two_sided < 0.05))
            .groupby("scenario")["ok"]
            .sum()
            .to_dict()
        )
        agg["n_sig_pos"] = agg["scenario"].map(sig_counts).astype(int)
        well_summary[tdr] = agg.sort_values("mean_r", ascending=False)

    # Stable reflector fraction: pixels where |ens_mean| > 2 * ens_std (strong SNR across all 6 reversed scenarios)
    strong_mask = np.abs(ens_mean[m]) > 0.5 * rms0
    stable_strong_frac = float(np.mean(ens_std[m][strong_mask] < 0.5 * np.abs(ens_mean[m][strong_mask])))

    stats = {
        "reversed_ensemble_mean_rms": round(float(np.sqrt(np.mean(ens_mean[m] ** 2))), 4),
        "reversed_ensemble_std_rms": round(float(np.sqrt(np.mean(ens_std[m] ** 2))), 4),
        "ensemble_uncertainty_to_signal_ratio": round(
            float(np.sqrt(np.mean(ens_std[m] ** 2)) / (rms0 + 1e-30)), 4
        ),
        "stable_strong_reflector_fraction": round(stable_strong_frac, 4),
        "phase_sensitivity_lsq_rms_ratio": round(float(np.sqrt(np.mean(phase_diff_lsq[m] ** 2)) / rms0), 4),
        "phase_sensitivity_stat_rms_ratio": round(float(np.sqrt(np.mean(phase_diff_stat[m] ** 2)) / rms0), 4),
        "spectrum_sensitivity_s1_vs_s2_rms_ratio": round(float(np.sqrt(np.mean(spec_diff_s1_s2[m] ** 2)) / rms0), 4),
        "polarity_seismic_diff_s2_vs_s5_rms_ratio": round(
            float(np.sqrt(np.mean(pol_diff_seismic_s2_s5[m] ** 2)) / rms0), 4
        ),
        "polarity_refl_corr_s2_vs_s5": round(float(pair_refl_corr.loc["S2", "S5"]), 4),
    }

    return {
        "stats": stats,
        "ens_mean": ens_mean,
        "ens_std": ens_std,
        "phase_diff_lsq": phase_diff_lsq.astype(np.float32),
        "spec_diff_s1_s2": spec_diff_s1_s2.astype(np.float32),
        "pair_seis_corr": pair_seis_corr,
        "pair_refl_corr": pair_refl_corr,
        "well_summary": well_summary,
    }
