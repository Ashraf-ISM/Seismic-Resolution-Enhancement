"""Task 4: Frequency and Amplitude Validation — Recovered Geology vs Artificial Sharpening.

Tests whether Stage 5's high-frequency energy (60-100 Hz) represents genuine recovered
geological information or artificial sharpening / noise amplification:
  1. Full spectral profile on IL 362 (f_peak, f_centroid, -6 dB AND -10 dB bandwidths,
     60-100 Hz ratio, >125 Hz artifact energy, RMS, P99.5, kurtosis).
  2. Acid Test A — Band-by-band geological correlation against all 4 real F3 wells
     (10-35 Hz, 35-60 Hz, 60-95 Hz, 95-120 Hz, strictly below native 125 Hz Nyquist)
     under both TDR-B (opendtect_wlt) and TDR-A (checkshot_sonic_drift).
  3. Acid Test B — Pure-noise injection audit (zero geology; F3-spectrum band-limited random
     noise fed through Baseline 4C and all 7 Stage 5 scenarios) measuring total noise gain,
     60-100 Hz noise amplification, and hallucinated reflectors per trace.
  4. Acid Test C — Local amplitude preservation (rolling 60 ms x 25-trace RMS ratio across
     IL 362) and amplitude-stratified preservation (weak vs medium vs strong vs bright-spot
     reflectors, testing whether Cauchy sparsity suppresses weak stratigraphic events).
  5. Acid Test D — Cross-spectral phase consistency (15-65 Hz amplitude-weighted phase lag
     between S_enh and S_orig).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.signal import butter, csd, find_peaks, sosfiltfilt, welch

STAGE5_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(STAGE5_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STAGE5_SCRIPTS))

from seisres.welltie import pipeline, tie
from seisres.welltie import wavelet as wt_wav
from physics_guided_model import (
    compute_baseline_4c,
    forward_convolve_np,
    load_4c_checkpoint,
    load_f3_inline,
    run_physics_guided_scenario,
    tiled_inference_4c,
)
from wavelet_scenarios import build_target_broadband_wavelet, load_all_scenarios, load_lowo_2ms_wavelets
from task1_scenario_sensitivity import SCENARIO_ORDER, load_saved_il362_outputs

WELLS = ["F02-1", "F03-2", "F03-4", "F06-1"]
FREQ_BANDS_HZ = [
    ("10_35Hz", 10.0, 35.0),
    ("35_60Hz", 35.0, 60.0),
    ("60_95Hz", 60.0, 95.0),
    ("95_120Hz", 95.0, 120.0),
]


def _bandpass_4ms(x: np.ndarray, flo: float, fhi: float, fs: float = 250.0) -> np.ndarray:
    sos = butter(4, [flo, fhi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, np.asarray(x, dtype=np.float64))


def _welch_psd(sec: np.ndarray, dt_ms: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    fs = 1000.0 / dt_ms
    nperseg = min(256, sec.shape[0])
    f, p = welch(sec.astype(np.float64), fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2, axis=0)
    return f, np.mean(p, axis=1)


def _cross_spectral_phase_deg(a: np.ndarray, b: np.ndarray, dt_ms: float = 2.0, band_hz=(15.0, 65.0)) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Amplitude-weighted mean cross-spectral phase angle(P_ab(f)) in degrees over band_hz.
    Here P_ab = E[A* B] -> positive angle means B leads A by +deg.
    """
    fs = 1000.0 / dt_ms
    f, pxy = csd(a.astype(np.float64), b.astype(np.float64), fs=fs, window="hann", nperseg=256, noverlap=128, axis=0)
    pxy_m = np.mean(pxy, axis=1)
    ph = np.angle(pxy_m, deg=True)
    amp = np.abs(pxy_m)
    m = (f >= band_hz[0]) & (f <= band_hz[1])
    # Circular weighted mean in degrees
    rad = np.deg2rad(ph[m])
    w = amp[m] / (np.sum(amp[m]) + 1e-30)
    mean_ang = float(np.rad2deg(np.arctan2(np.sum(w * np.sin(rad)), np.sum(w * np.cos(rad)))))
    # Weighted circular SD
    R = float(np.hypot(np.sum(w * np.cos(rad)), np.sum(w * np.sin(rad))))
    csd_deg = float(np.rad2deg(np.sqrt(max(0.0, -2.0 * np.log(max(R, 1e-12))))))
    return mean_ang, csd_deg, f, ph


def _rolling_local_rms_map(sec: np.ndarray, win_t: int = 31, win_x: int = 25) -> np.ndarray:
    """Fast box-smoothed local RMS map (60 ms x 25 traces)."""
    from scipy.ndimage import uniform_filter

    sq = uniform_filter(sec.astype(np.float64) ** 2, size=(win_t, win_x), mode="nearest")
    return np.sqrt(np.maximum(sq, 0.0))


def run_task4(root: Path, val_tab_dir: Path) -> dict:
    stage5_dir = root / "notebooks/stage5"
    cfg = yaml.safe_load((stage5_dir / "config/stage5_config.yaml").read_text())
    seed = int(cfg["seed"])
    val_tab_dir.mkdir(parents=True, exist_ok=True)

    saved = load_saved_il362_outputs(stage5_dir)
    scenarios = load_all_scenarios(root)
    sc_map = {sc.scenario_id: sc for sc in scenarios}
    w_target_pos = saved["w_target_pos"]
    t2 = saved["times_2ms_ms"]
    S_orig = saved["S_orig"]
    mt = (t2 >= 200.0) & (t2 <= 1640.0)

    # ------------------------------------------------------------------ 1. Spectral, Local Amp & Phase on IL 362
    model, _ = load_4c_checkpoint(
        root / cfg["paths"]["checkpoint_4c"], expected_sha256=cfg["paths"]["checkpoint_4c_expected_sha256"]
    )
    inf_cfg = cfg["inference_4c"]
    solver_cfg = cfg["physics_guided_solver"]
    R_neg_362, _ = tiled_inference_4c(
        model, -S_orig.astype(np.float32), int(inf_cfg["patch_size"]), int(inf_cfg["stride"]), float(inf_cfg["hann_floor"]), int(inf_cfg["batch_size"])
    )
    S_4c_rev_362 = forward_convolve_np(R_neg_362 * saved["alpha_4c"], -w_target_pos).astype(np.float64)

    candidates_362 = [
        ("Original", S_orig),
        ("Baseline_4C_raw", saved["Baseline_4C"]["S_enh"]),
        ("Baseline_4C_aligned", S_4c_rev_362),
    ] + [(sid, saved["scenarios"][sid]["S_enh"]) for sid in SCENARIO_ORDER]

    loc_rms_orig = _rolling_local_rms_map(S_orig[mt])
    valid_loc = loc_rms_orig > 0.25 * float(np.median(loc_rms_orig))
    rms0 = float(np.sqrt(np.mean(S_orig[mt] ** 2)))
    abs_orig = np.abs(S_orig[mt])
    m_weak = (abs_orig >= 0.15 * rms0) & (abs_orig < 0.50 * rms0)
    m_med = (abs_orig >= 0.50 * rms0) & (abs_orig < 1.50 * rms0)
    m_strong = (abs_orig >= 1.50 * rms0) & (abs_orig < 4.50 * rms0)
    m_bright = abs_orig >= 4.50 * rms0

    spec_amp_rows = []
    phase_curves = {}
    local_rms_maps = {}
    f_spec = None
    psd_curves = {}

    for name, sec in candidates_362:
        f, pwr = _welch_psd(sec[mt], dt_ms=2.0)
        f_spec = f
        psd_curves[name] = pwr
        amp = np.sqrt(np.maximum(pwr, 0.0))
        bm6 = wt_wav.band_metrics(f, amp, drop_db=6.0, fmin=4.0)
        bm10 = wt_wav.band_metrics(f, amp, drop_db=10.0, fmin=4.0)
        f_cent = float(np.sum(f * pwr) / (np.sum(pwr) + 1e-30))
        e_10_60 = float(np.sum(pwr[(f >= 10.0) & (f <= 60.0)]) / (np.sum(pwr) + 1e-30))
        e_60_100 = float(np.sum(pwr[(f >= 60.0) & (f <= 100.0)]) / (np.sum(pwr) + 1e-30))
        e_gt_125 = float(np.sum(pwr[f > 125.0]) / (np.sum(pwr) + 1e-30))

        # Local amplitude preservation
        lrm = _rolling_local_rms_map(sec[mt])
        lratio = lrm[valid_loc] / (loc_rms_orig[valid_loc] + 1e-12)
        loc_corr = float(np.corrcoef(loc_rms_orig[valid_loc], lrm[valid_loc])[0, 1])
        if name in ("S1", "S2", "Baseline_4C_aligned"):
            local_rms_maps[name] = (lrm / (loc_rms_orig + 1e-6)).astype(np.float32)

        # Stratified amplitude preservation (RMS ratio inside weak/med/strong/bright masks)
        s_in = sec[mt]
        def _rat(mask):
            if not np.any(mask):
                return np.nan
            return float(np.sqrt(np.mean(s_in[mask] ** 2)) / (np.sqrt(np.mean(S_orig[mt][mask] ** 2)) + 1e-12))

        # Cross-spectral phase consistency vs Original (15-65 Hz)
        ph_mean, ph_sd, f_ph, ph_vec = _cross_spectral_phase_deg(S_orig[mt], s_in, dt_ms=2.0, band_hz=(15.0, 65.0))
        phase_curves[name] = (f_ph, ph_vec)

        spec_amp_rows.append(
            {
                "scenario": name,
                "f_peak_hz": round(bm6["f_peak_hz"], 2),
                "f_centroid_hz": round(f_cent, 2),
                "bw_6db_hz": round(bm6["bandwidth_hz"], 2),
                "bw_10db_hz": round(bm10["bandwidth_hz"], 2),
                "energy_10_60hz": round(e_10_60, 4),
                "energy_60_100hz": round(e_60_100, 4),
                "energy_gt125hz": round(e_gt_125, 6),
                "global_rms_ratio": round(float(np.sqrt(np.mean(s_in**2)) / rms0), 4),
                "local_rms_ratio_median": round(float(np.median(lratio)), 4),
                "local_rms_ratio_p05": round(float(np.percentile(lratio, 5)), 4),
                "local_rms_ratio_p95": round(float(np.percentile(lratio, 95)), 4),
                "local_rms_spatial_corr": round(loc_corr, 4),
                "amp_ratio_weak_015_050": round(_rat(m_weak), 4),
                "amp_ratio_med_050_150": round(_rat(m_med), 4),
                "amp_ratio_strong_150_450": round(_rat(m_strong), 4),
                "amp_ratio_bright_gt450": round(_rat(m_bright), 4),
                "cross_spec_phase_15_65hz_deg": round(ph_mean, 2),
                "cross_spec_phase_sd_deg": round(ph_sd, 2),
            }
        )
    spec_amp_df = pd.DataFrame(spec_amp_rows)
    spec_amp_df.to_csv(val_tab_dir / "task4_freq_amp_phase_il362.csv", index=False)

    # ------------------------------------------------------------------ 2. Acid Test B: Pure-Noise Amplification Test
    # Feed pure F3-spectrum band-limited Gaussian noise (ZERO reflectors!) into 4C and Stage 5
    rng_n = np.random.default_rng(202604)
    raw_n = rng_n.normal(0.0, 1.0, size=(256, 256))
    # Shape noise with F3's statistical spectrum so it has realistic F3 input bandwidth!
    noise_in = forward_convolve_np(raw_n, sc_map["S2"].w_op_passband).astype(np.float64)
    noise_in = noise_in / (float(np.sqrt(np.mean(noise_in[40:216] ** 2))) + 1e-12)
    noise_in = np.clip(noise_in, -5.0, 5.0).astype(np.float32)

    Rn_pos, _ = tiled_inference_4c(
        model, noise_in, int(inf_cfg["patch_size"]), int(inf_cfg["stride"]), float(inf_cfg["hann_floor"]), int(inf_cfg["batch_size"])
    )
    Rn_neg, _ = tiled_inference_4c(
        model, -noise_in, int(inf_cfg["patch_size"]), int(inf_cfg["stride"]), float(inf_cfg["hann_floor"]), int(inf_cfg["batch_size"])
    )
    # Use the EXACT IL 362 alpha_4c (4.4586) — no retuning to noise!
    alpha_fixed = saved["alpha_4c"]
    Sn_4c_raw = forward_convolve_np(Rn_pos * alpha_fixed, w_target_pos)
    Sn_4c_aligned = forward_convolve_np(Rn_neg * alpha_fixed, -w_target_pos)

    sl_n = slice(45, 211)
    fn_grid, p_noise_in = _welch_psd(noise_in[sl_n], dt_ms=2.0)
    b15_55 = (fn_grid >= 15.0) & (fn_grid <= 55.0)
    b60_100 = (fn_grid >= 60.0) & (fn_grid <= 100.0)
    bgt125 = fn_grid > 125.0
    rms_nin = float(np.sqrt(np.mean(noise_in[sl_n] ** 2)))

    noise_candidates = [
        ("Noise_Input_F3_spectrum", noise_in),
        ("Baseline_4C_raw", Sn_4c_raw),
        ("Baseline_4C_aligned", Sn_4c_aligned),
    ]
    for sc in scenarios:
        Rp = Rn_neg if sc.polarity_sign < 0 else Rn_pos
        rn_res = run_physics_guided_scenario(
            noise_in, Rp, alpha_fixed, sc.w_op_passband, sc.polarity_sign, w_target_pos, solver_cfg, seed=seed
        )
        noise_candidates.append((sc.scenario_id, rn_res["S_enh"]))

    # Pure variational S1 on pure noise (shows 4C prior's denoising role!)
    cfg_pv = dict(solver_cfg)
    cfg_pv["lam_prior"] = 0.0
    pv_n = run_physics_guided_scenario(
        noise_in, np.zeros_like(noise_in), 1.0, sc_map["S1"].w_op_passband, -1, w_target_pos, cfg_pv, seed=seed
    )
    noise_candidates.append(("PureVar_S1_no4C", pv_n["S_enh"]))

    noise_rows = []
    noise_psd_curves = {}
    for nname, nsec in noise_candidates:
        arr = nsec[sl_n].astype(np.float64)
        _, pn = _welch_psd(arr, dt_ms=2.0)
        noise_psd_curves[nname] = pn
        rms_out = float(np.sqrt(np.mean(arr**2)))
        g_15_55 = float(np.sqrt((np.sum(pn[b15_55]) + 1e-30) / (np.sum(p_noise_in[b15_55]) + 1e-30)))
        g_60_100 = float(np.sqrt((np.sum(pn[b60_100]) + 1e-30) / (np.sum(p_noise_in[b60_100]) + 1e-30)))
        e_gt125 = float(np.sum(pn[bgt125]) / (np.sum(pn) + 1e-30))
        # Count hallucinated strong events (|S_out| > 2.0 * rms_nin) per trace
        hall = []
        for j in range(arr.shape[1]):
            pks, _ = find_peaks(np.abs(arr[:, j]), height=2.0 * rms_nin, distance=3)
            hall.append(len(pks))
        noise_rows.append(
            {
                "scenario": nname,
                "total_noise_rms_gain": round(rms_out / rms_nin, 4),
                "noise_gain_15_55hz": round(g_15_55, 4),
                "noise_gain_60_100hz": round(g_60_100, 4),
                "noise_energy_gt125hz": round(e_gt125, 6),
                "hallucinated_strong_peaks_per_trace": round(float(np.mean(hall)), 3),
                "output_lat_adj_corr": round(float(np.corrcoef(arr[:, :-1].ravel(), arr[:, 1:].ravel())[0, 1]), 4),
            }
        )
    noise_df = pd.DataFrame(noise_rows)
    noise_df.to_csv(val_tab_dir / "task4_pure_noise_amplification.csv", index=False)

    # ------------------------------------------------------------------ 3. Acid Test A: Band-by-Band Coherence with 4 Real Wells
    # Run each well's 33-trace corridor on native 4 ms decimated grid against well reflectivity R_well
    segy_path = root / cfg["paths"]["segy"]
    il362_npz = root / cfg["paths"]["il362_npz"]
    syn_dir = root / "notebooks/audit/wavelet_calibration/synthetics"
    lowo_2ms = load_lowo_2ms_wavelets(root)
    w_s5_op = sc_map["S5"].w_op_passband

    band_rows = []
    for well in WELLS:
        tag = well.replace("-", "_")
        winfo = cfg["seismic"]["well_inlines"][well]
        il_data = load_f3_inline(segy_path, int(winfo["inline"]), float(cfg["seismic"]["clip_norm"]), il362_npz)
        xl = il_data["crosslines"]
        ix = int(np.argmin(np.abs(xl - int(winfo["crossline"]))))
        S_il = il_data["seismic_2ms_norm"]

        # Full-inline frozen 4C baseline (exact same alpha_4c as Stage 5!)
        base = compute_baseline_4c(model, S_il, w_target_pos, w_s5_op, inf_cfg)
        x0, x1 = max(0, ix - 16), min(len(xl), ix + 17)
        ix_loc = ix - x0
        S_cor = S_il[:, x0:x1]
        Rn_cor = base["R_neg_raw"][:, x0:x1]
        Rp_cor = base["R_pos_raw"][:, x0:x1]
        a4c = base["alpha_4c"]

        traces_4ms_geo = {
            "Original_rev": -S_cor[:, ix_loc][::2],
            "Baseline_4C_aligned": forward_convolve_np(Rn_cor * a4c, w_target_pos)[:, ix_loc][::2],
        }
        for sid in ["S1", "S2", "S3_m30", "S3_p30", "S5"]:
            sc = sc_map[sid]
            Rp = Rn_cor if sc.polarity_sign < 0 else Rp_cor
            sr = run_physics_guided_scenario(S_cor, Rp, a4c, sc.w_op_passband, sc.polarity_sign, w_target_pos, solver_cfg, seed=seed)
            traces_4ms_geo[sid] = sr["S_enh_geological"][:, ix_loc][::2]

        sr_lowo = run_physics_guided_scenario(S_cor, Rn_cor, a4c, lowo_2ms[well], -1, w_target_pos, solver_cfg, seed=seed)
        traces_4ms_geo["S1_LOWO_blind"] = sr_lowo["S_enh_geological"][:, ix_loc][::2]

        sr_pv = run_physics_guided_scenario(S_cor, np.zeros_like(S_cor), 1.0, sc_map["S1"].w_op_passband, -1, w_target_pos, cfg_pv, seed=seed)
        traces_4ms_geo["PureVar_S1_no4C"] = sr_pv["S_enh_geological"][:, ix_loc][::2]

        for tdr_mode in ["opendtect_wlt", "checkshot_sonic_drift"]:
            ws = np.load(syn_dir / f"{tag}_synthetics_{tdr_mode}.npz")
            t4 = ws["times_ms"]
            r_well = ws["reflectivity_zero_filled"].astype(np.float64)
            v_well = ws["valid_mask"].astype(bool)
            # Conservative interior support mask for 4 ms bandpass filters
            w_dummy = np.ones(15)
            M_ev = tie.energy_support(v_well, w_dummy, 0.05) & (t4 >= 600.0) & (t4 <= 1300.0)

            for bname, flo, fhi in FREQ_BANDS_HZ:
                rw_bp = _bandpass_4ms(r_well, flo, fhi, fs=250.0)
                for mname, tr4 in traces_4ms_geo.items():
                    tr_bp = _bandpass_4ms(tr4, flo, fhi, fs=250.0)
                    p_c, _, r_c = tie.circular_null(tr_bp, rw_bp, M_ev, 1000, 21, np.random.default_rng(seed))
                    band_rows.append(
                        {
                            "well": well,
                            "tdr_mode": tdr_mode,
                            "band": bname,
                            "f_lo_hz": flo,
                            "f_hi_hz": fhi,
                            "method": mname,
                            "corr_with_well_refl": round(float(r_c), 4),
                            "p_circular": round(float(p_c), 4),
                        }
                    )

    band_df = pd.DataFrame(band_rows)
    band_df.to_csv(val_tab_dir / "task4_band_by_band_well_coherence.csv", index=False)

    band_pooled = (
        band_df.groupby(["tdr_mode", "band", "method"], as_index=False)
        .agg(
            mean_r=("corr_with_well_refl", "mean"),
            min_r=("corr_with_well_refl", "min"),
            max_r=("corr_with_well_refl", "max"),
            n_sig_pos=("p_circular", lambda x: 0),
        )
    )
    sig_cnt = (
        band_df.assign(ok=(band_df.corr_with_well_refl > 0) & (band_df.p_circular < 0.05))
        .groupby(["tdr_mode", "band", "method"])["ok"]
        .sum()
        .reset_index(name="n_sig_pos")
    )
    band_pooled = band_pooled.drop(columns=["n_sig_pos"]).merge(sig_cnt, on=["tdr_mode", "band", "method"]).round(4)
    band_pooled.to_csv(val_tab_dir / "task4_band_by_band_well_coherence_pooled.csv", index=False)

    return {
        "spec_amp_df": spec_amp_df,
        "noise_df": noise_df,
        "band_df": band_df,
        "band_pooled": band_pooled,
        "f_spec": f_spec,
        "psd_curves": psd_curves,
        "fn_grid": fn_grid,
        "noise_psd_curves": noise_psd_curves,
        "phase_curves": phase_curves,
        "local_rms_maps": local_rms_maps,
    }


if __name__ == "__main__":
    from seisres.welltie import pipeline

    ROOT = pipeline.find_project_root()
    out = run_task4(ROOT, ROOT / "notebooks/stage5/validation/tables")
    print("=== Task 4 Spectral, Amplitude & Phase (IL 362) ===")
    print(out["spec_amp_df"][["scenario", "f_centroid_hz", "bw_6db_hz", "bw_10db_hz", "energy_60_100hz", "local_rms_ratio_median", "amp_ratio_weak_015_050", "amp_ratio_strong_150_450", "cross_spec_phase_15_65hz_deg"]].to_string(index=False))
    print("\n=== Task 4 Pure-Noise Amplification ===")
    print(out["noise_df"].to_string(index=False))
    print("\n=== Task 4 Band-by-Band 4-Well Coherence (TDR-B opendtect_wlt) ===")
    sub = out["band_pooled"][out["band_pooled"].tdr_mode == "opendtect_wlt"]
    print(sub.pivot(index="method", columns="band", values="mean_r")[["10_35Hz", "35_60Hz", "60_95Hz", "95_120Hz"]].to_string())
