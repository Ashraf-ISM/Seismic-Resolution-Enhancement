"""Stage 1 Read-Only Numerical & Physical Audit of Existing Wavelet Stationarity.

Strictly read-only diagnostic script:
  - Reads existing validated Stage 5 v2, Stage 6, and Wavelet Calibration outputs.
  - NEVER modifies production scripts, configs, checkpoints, or validated outputs.
  - Quantifies:
      1. Depth-stratified observed vs reconstructed seismic, residual NRMSE, residual
         lateral coherence (structured mismatch vs random noise), and residual spectra.
      2. TWT variation of amplitude spectra across IL 362 and 4 survey-wide inlines
         (IL 244, 362, 442, 722) vs stationary S1/S2 wavelets and well-log reflectivity color.
      3. Phase variation with TWT: seismic kurtosis phase (+ spatial block bootstrap SD),
         residual Hilbert quadrature phase-mismatch projection, and depth-stratified 4-well
         phase/lag scans under both OpendTect TDR and Checkshot-Drift TDR.
      4. Systematic window-length suitability analysis (100-700 ms) quantifying the
         bias-variance trade-off (Rayleigh resolution, T_win / L_w, spatial estimation
         variance, local SNR, and within-window spectral drift).
      5. Depth-stratified 6-scenario wavelet stability & reflectivity sensitivity.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import hilbert, welch, windows

ROOT = Path(__file__).resolve().parents[3]
for p in (
    ROOT,
    ROOT / "notebooks/stage5/scripts",
    ROOT / "notebooks/stage5/corrected_validation/scripts",
    ROOT / "notebooks/audit/wavelet_calibration/scripts",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from physics_guided_model import forward_convolve_np
from statistical_wavelet import extract_acf_wavelet
from wavelet_scenarios import load_all_scenarios
from seisres.welltie import wavelet as wt_wav

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8,
        "figure.titlesize": 11.6,
        "figure.titleweight": "bold",
        "savefig.dpi": 300,
    }
)

OUT_DIR = ROOT / "notebooks/audit/wavelet_stationarity"
TAB_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

DEPTH_ZONES = [
    ("Shallow (200-600 ms)", 200.0, 600.0),
    ("Upper-Mid (600-1000 ms)", 600.0, 1000.0),
    ("Lower-Mid (1000-1300 ms)", 1000.0, 1300.0),
    ("Deep (1300-1640 ms)", 1300.0, 1640.0),
    ("Calib Window (600-1300 ms)", 600.0, 1300.0),
    ("Full Analysis (200-1640 ms)", 200.0, 1640.0),
]

SCEN_MAP = [
    ("S1", "S1_well_lsq", "il362_S1"),
    ("S2", "S2_statistical", "il362_S2"),
    ("S3_m30", "S3_well_phase", "il362_S3_m30"),
    ("S3_p30", "S3_well_phase", "il362_S3_p30"),
    ("S4_m30", "S4_statistical_phase", "il362_S4_m30"),
    ("S4_p30", "S4_statistical_phase", "il362_S4_p30"),
]


def _semblance_3tr(arr: np.ndarray) -> float:
    """Mean 3-adjacent-trace semblance across a (nt, nx) window."""
    if arr.shape[1] < 3:
        return float("nan")
    s3 = arr[:, :-2] + arr[:, 1:-1] + arr[:, 2:]
    e3 = arr[:, :-2] ** 2 + arr[:, 1:-1] ** 2 + arr[:, 2:] ** 2
    num = np.sum(s3**2, axis=0)
    den = 3.0 * np.sum(e3, axis=0) + 1e-30
    return float(np.mean(num / den))


def _adj_trace_corr(arr: np.ndarray) -> float:
    """Pooled adjacent-trace Pearson correlation across (nt, nx)."""
    if arr.shape[1] < 2:
        return float("nan")
    a = arr[:, :-1].ravel()
    b = arr[:, 1:].ravel()
    sa, sb = np.std(a), np.std(b)
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _welch_metrics(arr: np.ndarray, dt_ms: float = 2.0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute trace-averaged Welch PSD and spectral summary metrics."""
    fs = 1000.0 / dt_ms
    nt = arr.shape[0]
    nperseg = min(256 if dt_ms == 2.0 else 128, nt)
    nfft = max(512, 2 ** int(np.ceil(np.log2(max(nperseg * 2, 256)))))
    f, p = welch(arr.astype(np.float64), fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2, nfft=nfft, axis=0)
    p_mean = np.mean(p, axis=1)
    amp = np.sqrt(np.maximum(p_mean, 0.0))
    bm = wt_wav.band_metrics(f, amp, drop_db=6.0, fmin=5.0)
    # Energy shares in physical bands (strictly below 125 Hz)
    m_all = (f >= 5.0) & (f <= 125.0)
    etot = float(np.sum(p_mean[m_all])) + 1e-30
    e_10_35 = float(np.sum(p_mean[(f >= 10.0) & (f < 35.0)]) / etot)
    e_35_60 = float(np.sum(p_mean[(f >= 35.0) & (f < 60.0)]) / etot)
    e_60_95 = float(np.sum(p_mean[(f >= 60.0) & (f <= 95.0)]) / etot)
    e_95_125 = float(np.sum(p_mean[(f > 95.0) & (f <= 125.0)]) / etot)
    # Power-weighted centroid strictly within [5, 125] Hz
    f_cent_125 = float(np.sum(f[m_all] * p_mean[m_all]) / etot)
    out = dict(
        f_peak_hz=float(bm["f_peak_hz"]),
        f_lo_6db_hz=float(bm["f_lo_hz"]),
        f_hi_6db_hz=float(bm["f_hi_hz"]),
        bw_6db_hz=float(bm["bandwidth_hz"]),
        f_centroid_hz=f_cent_125,
        e_10_35=e_10_35,
        e_35_60=e_35_60,
        e_60_95=e_60_95,
        e_95_125=e_95_125,
    )
    return f, p_mean, out


def _kurtosis_phase_estimate(arr: np.ndarray, n_blocks: int = 10) -> dict:
    """Seismic-only constant-phase estimate (mod 180 deg) via fourth-moment kurtosis maximization.

    Because kurtosis is invariant to sign flips, phase is identifiable only modulo 180 deg
    (mapped into [-90, +90] deg). Spatial crossline blocks provide non-parametric uncertainty.
    """
    nt, nx = arr.shape
    # Analytic signal along time axis (zero-padded to avoid circular leakage)
    pad = nt
    x_pad = np.pad(arr.astype(np.float64), ((pad, pad), (0, 0)), mode="constant")
    an = hilbert(x_pad, axis=0)[pad : pad + nt, :]
    re = np.real(an)
    im = np.imag(an)

    phis = np.linspace(-90.0, 90.0, 181)
    rads = np.deg2rad(phis)

    def _best_phi(re_sub: np.ndarray, im_sub: np.ndarray) -> tuple[float, float, float]:
        kurts = np.empty(len(rads))
        for i, th in enumerate(rads):
            y = re_sub * np.cos(th) - im_sub * np.sin(th)
            m2 = float(np.mean(y**2)) + 1e-30
            m4 = float(np.mean(y**4))
            kurts[i] = m4 / (m2**2)
        k_best = int(np.argmax(kurts))
        return float(phis[k_best]), float(kurts[k_best]), float(kurts[k_best] - np.min(kurts))

    phi_all, k_max, k_span = _best_phi(re, im)

    # Spatial block uncertainty (10 contiguous crossline blocks)
    b_edges = np.linspace(0, nx, n_blocks + 1, dtype=int)
    block_phis = []
    for b in range(n_blocks):
        if b_edges[b + 1] - b_edges[b] < 10:
            continue
        pb, _, _ = _best_phi(re[:, b_edges[b] : b_edges[b + 1]], im[:, b_edges[b] : b_edges[b + 1]])
        block_phis.append(pb)
    # Circular statistics on doubled angle 2*phi (period 180 deg)
    ang2 = np.deg2rad(2.0 * np.asarray(block_phis))
    C = float(np.mean(np.cos(ang2)))
    S = float(np.mean(np.sin(ang2)))
    R_res = float(np.hypot(C, S))
    circ_mean = 0.5 * float(np.rad2deg(np.arctan2(S, C)))
    # Circular SD in deg for period 180 deg
    circ_sd = 0.5 * float(np.rad2deg(np.sqrt(max(-2.0 * np.log(max(R_res, 1e-12)), 0.0))))
    return {
        "phi_kurt_deg": round(phi_all, 1),
        "kurtosis_max": round(k_max, 3),
        "kurtosis_span": round(k_span, 4),
        "block_circ_mean_deg": round(circ_mean, 1),
        "block_circ_sd_deg": round(circ_sd, 1),
        "block_resultant_R": round(R_res, 3),
    }


def _quadrature_phase_mismatch(S_obs_w: np.ndarray, S_rec_w: np.ndarray) -> dict:
    """Estimate residual phase mismatch delta_phi between observed seismic and stationary
    reconstruction via projection onto the Hilbert quadrature component H[S_rec].

    If S_obs ~ S_rec * cos(dphi) - H[S_rec] * sin(dphi), then for small dphi:
      S_obs - S_rec ~ -dphi * H[S_rec]   =>  dphi ~ -<S_res, H[S_rec]> / ||H[S_rec]||^2.
    """
    nt, _ = S_rec_w.shape
    pad = nt
    an = hilbert(np.pad(S_rec_w.astype(np.float64), ((pad, pad), (0, 0)), mode="constant"), axis=0)[pad : pad + nt, :]
    H_rec = np.imag(an)
    S_res = S_obs_w.astype(np.float64) - S_rec_w.astype(np.float64)
    # Exact 2D projection of S_obs onto (S_rec, -H_rec)
    a_cos = float(np.sum(S_obs_w * S_rec_w) / (np.sum(S_rec_w**2) + 1e-30))
    b_sin = float(np.sum(S_obs_w * (-H_rec)) / (np.sum(H_rec**2) + 1e-30))
    dphi_deg = float(np.rad2deg(np.arctan2(b_sin, a_cos)))
    quad_corr = float(np.corrcoef(S_res.ravel(), (-H_rec).ravel())[0, 1])
    return {
        "quad_dphi_deg": round(dphi_deg, 2),
        "res_hilbert_corr": round(quad_corr, 4),
        "amp_gain_inphase": round(a_cos, 4),
    }


def _spectral_ratio_q(f: np.ndarray, p_shallow: np.ndarray, p_deep: np.ndarray, dt_sec: float, f_lo: float = 15.0, f_hi: float = 65.0) -> dict:
    """Classical log-spectral-ratio apparent Q estimator:
       ln(|S_deep(f)| / |S_shallow(f)|) = const - (pi * dt / Q_eff) * f.
    WARNING: Apparent Q mixes intrinsic anelastic absorption with reflectivity color changes!
    """
    m = (f >= f_lo) & (f <= f_hi) & (p_shallow > 0) & (p_deep > 0)
    if m.sum() < 5:
        return {"Q_eff": float("nan"), "slope_ln_per_hz": float("nan"), "r2": float("nan")}
    x = f[m]
    y = 0.5 * np.log((p_deep[m] + 1e-30) / (p_shallow[m] + 1e-30))  # amplitude ratio = 0.5 * power ratio
    w = np.sqrt(p_shallow[m] * p_deep[m])
    w /= np.sum(w) + 1e-30
    xm = float(np.sum(w * x))
    ym = float(np.sum(w * y))
    slope = float(np.sum(w * (x - xm) * (y - ym)) / (np.sum(w * (x - xm) ** 2) + 1e-30))
    yhat = ym + slope * (x - xm)
    ss_res = float(np.sum(w * (y - yhat) ** 2))
    ss_tot = float(np.sum(w * (y - ym) ** 2)) + 1e-30
    r2 = 1.0 - ss_res / ss_tot
    q_eff = float(-np.pi * dt_sec / slope) if slope < -1e-6 else float("inf")
    return {"Q_eff": round(q_eff, 1), "slope_ln_per_hz": round(slope, 5), "r2": round(r2, 3)}


def main() -> None:
    print("=== STAGE 1: WAVELET STATIONARITY AUDIT (READ-ONLY) ===")
    v2_out = ROOT / "notebooks/stage5/corrected_validation/outputs"
    axes_npz = np.load(v2_out / "baseline/il362_axes_v2.npz")
    t2 = axes_npz["times_2ms_ms"].astype(np.float64)
    xl = axes_npz["crosslines"].astype(np.int64)
    S_obs = np.load(v2_out / "baseline/il362_original_seismic_2ms_unclipped_norm.npy").astype(np.float64)
    nt, nx = S_obs.shape

    scenarios = {sc.scenario_id: sc for sc in load_all_scenarios(ROOT)}

    # Load all 6 reversed scenarios on IL 362
    scen_data = {}
    for sid, gdir, pref in SCEN_MAP:
        scen_data[sid] = {
            "R_est": np.load(v2_out / gdir / f"{pref}_R_est.npy").astype(np.float64),
            "S_rec": np.load(v2_out / gdir / f"{pref}_S_rec.npy").astype(np.float64),
            "S_enh": np.load(v2_out / gdir / f"{pref}_S_enh.npy").astype(np.float64),
            "R_unc": np.load(v2_out / gdir / f"{pref}_R_uncertainty.npy").astype(np.float64),
            "R_mask": np.load(v2_out / gdir / f"{pref}_R_mask.npy").astype(bool),
            "w_op": scenarios[sid].w_op_passband.astype(np.float64),
        }

    # Verify exact forward-model identity on loaded S1/S2 arrays
    for sid in ("S1", "S2"):
        s_chk = forward_convolve_np(scen_data[sid]["R_est"], scen_data[sid]["w_op"])
        err_chk = float(np.max(np.abs(s_chk - scen_data[sid]["S_rec"])))
        assert err_chk < 1e-4, f"{sid} S_rec parity mismatch: {err_chk}"

    # =========================================================================
    # 1. Depth-Stratified Residual & Phase-Mismatch Audit on IL 362 (6 scenarios)
    # =========================================================================
    rows_res = []
    for sid, _, _ in SCEN_MAP:
        S_rec = scen_data[sid]["S_rec"]
        S_res = S_obs - S_rec
        for zname, t0, t1 in DEPTH_ZONES:
            m = (t2 >= t0) & (t2 <= t1)
            obs_w = S_obs[m]
            rec_w = S_rec[m]
            res_w = S_res[m]
            obs_rms = float(np.sqrt(np.mean(obs_w**2)))
            res_rms = float(np.sqrt(np.mean(res_w**2)))
            nrmse = res_rms / (obs_rms + 1e-30)
            corr = float(np.corrcoef(obs_w.ravel(), rec_w.ravel())[0, 1])
            _, _, sp_obs = _welch_metrics(obs_w, dt_ms=2.0)
            _, _, sp_res = _welch_metrics(res_w, dt_ms=2.0)
            qm = _quadrature_phase_mismatch(obs_w, rec_w)
            rows_res.append(
                dict(
                    scenario=sid,
                    zone=zname,
                    t0_ms=t0,
                    t1_ms=t1,
                    obs_rms=round(obs_rms, 4),
                    res_rms=round(res_rms, 4),
                    nrmse=round(nrmse, 4),
                    corr=round(corr, 4),
                    obs_lat_corr=round(_adj_trace_corr(obs_w), 4),
                    res_lat_corr=round(_adj_trace_corr(res_w), 4),
                    obs_semb_3tr=round(_semblance_3tr(obs_w), 4),
                    res_semb_3tr=round(_semblance_3tr(res_w), 4),
                    obs_f_cent_hz=round(sp_obs["f_centroid_hz"], 2),
                    res_f_cent_hz=round(sp_res["f_centroid_hz"], 2),
                    res_f_peak_hz=round(sp_res["f_peak_hz"], 2),
                    **qm,
                )
            )
    df_res = pd.DataFrame(rows_res)
    df_res.to_csv(TAB_DIR / "table1_residuals_by_twt_il362.csv", index=False)

    # =========================================================================
    # 2. Survey-Wide 4-Inline Residual & Spectral Consistency (IL 244, 362, 442, 722)
    # =========================================================================
    tr_dir = ROOT / "notebooks/stage6_final/outputs/transects_survey_wide"
    inlines_4 = [244, 362, 442, 722]
    tr_data = {}
    rows_4il = []
    for il in inlines_4:
        z = np.load(tr_dir / f"il{il}_v2_3d_transect.npz")
        orig_raw = z["Orig"].astype(np.float64)
        live_col = np.all(np.isfinite(orig_raw), axis=0) & (np.std(orig_raw, axis=0) > 0)
        orig_il = orig_raw[:, live_col]
        r_s1_il = z["S1_v2_R"].astype(np.float64)[:, live_col]
        r_s2_il = z["S2_v2_R"].astype(np.float64)[:, live_col]
        rec_s1_il = forward_convolve_np(r_s1_il, scenarios["S1"].w_op_passband).astype(np.float64)
        rec_s2_il = forward_convolve_np(r_s2_il, scenarios["S2"].w_op_passband).astype(np.float64)
        tr_data[il] = dict(orig=orig_il, rec_s1=rec_s1_il, rec_s2=rec_s2_il, n_live=int(live_col.sum()))
        for sid, rec_il in [("S1", rec_s1_il), ("S2", rec_s2_il)]:
            res_il = orig_il - rec_il
            for zname, t0, t1 in DEPTH_ZONES[:4]:
                m = (t2 >= t0) & (t2 <= t1)
                ow, rw, ew = orig_il[m], rec_il[m], res_il[m]
                nrmse = float(np.sqrt(np.mean(ew**2)) / (np.sqrt(np.mean(ow**2)) + 1e-30))
                r_c = float(np.corrcoef(ow.ravel(), rw.ravel())[0, 1])
                _, _, spo = _welch_metrics(ow, dt_ms=2.0)
                qm = _quadrature_phase_mismatch(ow, rw)
                rows_4il.append(
                    dict(
                        inline=il,
                        n_live_traces=int(live_col.sum()),
                        scenario=sid,
                        zone=zname,
                        nrmse=round(nrmse, 4),
                        corr=round(r_c, 4),
                        res_lat_corr=round(_adj_trace_corr(ew), 4),
                        res_semb_3tr=round(_semblance_3tr(ew), 4),
                        obs_f_cent_hz=round(spo["f_centroid_hz"], 2),
                        obs_f_peak_hz=round(spo["f_peak_hz"], 2),
                        obs_e_60_95=round(spo["e_60_95"], 4),
                        quad_dphi_deg=qm["quad_dphi_deg"],
                    )
                )
    df_4il = pd.DataFrame(rows_4il)
    df_4il.to_csv(TAB_DIR / "table2_residuals_4inlines_by_twt.csv", index=False)

    # =========================================================================
    # 3. Rolling Time-Frequency, Local SNR, Kurtosis Phase & Apparent Q Profile
    # =========================================================================
    roll_centers = np.arange(250.0, 1601.0, 75.0)
    win_half = 150.0  # 300 ms sliding window for smooth local spectral profile
    rows_roll = []
    psd_roll_362 = []
    psd_roll_4il = []
    f_axis_roll = None

    for tc in roll_centers:
        m = (t2 >= tc - win_half) & (t2 <= tc + win_half)
        ow = S_obs[m]
        f_w, p362, sp362 = _welch_metrics(ow, dt_ms=2.0)
        f_axis_roll = f_w
        psd_roll_362.append(p362)

        # Average PSD across all 4 inlines
        p_4 = []
        for il in inlines_4:
            _, p_il, _ = _welch_metrics(tr_data[il]["orig"][m], dt_ms=2.0)
            p_4.append(p_il / (np.sum(p_il) + 1e-30))
        p4_mean = np.mean(p_4, axis=0)
        psd_roll_4il.append(p4_mean)
        m125 = (f_w >= 5.0) & (f_w <= 125.0)
        fc_4il = float(np.sum(f_w[m125] * p4_mean[m125]) / (np.sum(p4_mean[m125]) + 1e-30))

        # Local SNR estimate from 3-trace semblance: SNR_semblance ~ S / (1 - S)
        semb = _semblance_3tr(ow)
        snr_est_db = float(10.0 * np.log10(max(semb, 1e-4) / max(1.0 - semb, 1e-4)))

        # Kurtosis phase estimate on 300 ms window
        kp = _kurtosis_phase_estimate(ow, n_blocks=10)

        # Rolling NRMSE & quadrature mismatch for S1 and S2
        s1_r = scen_data["S1"]["S_rec"][m]
        s2_r = scen_data["S2"]["S_rec"][m]
        nrmse_s1 = float(np.sqrt(np.mean((ow - s1_r) ** 2)) / (np.sqrt(np.mean(ow**2)) + 1e-30))
        nrmse_s2 = float(np.sqrt(np.mean((ow - s2_r) ** 2)) / (np.sqrt(np.mean(ow**2)) + 1e-30))
        q_s1 = _quadrature_phase_mismatch(ow, s1_r)
        q_s2 = _quadrature_phase_mismatch(ow, s2_r)

        rows_roll.append(
            dict(
                t_center_ms=tc,
                t0_ms=tc - win_half,
                t1_ms=tc + win_half,
                f_peak_362_hz=round(sp362["f_peak_hz"], 2),
                f_cent_362_hz=round(sp362["f_centroid_hz"], 2),
                f_cent_4il_hz=round(fc_4il, 2),
                bw_6db_362_hz=round(sp362["bw_6db_hz"], 2),
                e_10_35=round(sp362["e_10_35"], 4),
                e_35_60=round(sp362["e_35_60"], 4),
                e_60_95=round(sp362["e_60_95"], 4),
                semb_3tr=round(semb, 4),
                snr_semb_db=round(snr_est_db, 2),
                nrmse_s1=round(nrmse_s1, 4),
                nrmse_s2=round(nrmse_s2, 4),
                res_lat_corr_s1=round(_adj_trace_corr(ow - s1_r), 4),
                res_lat_corr_s2=round(_adj_trace_corr(ow - s2_r), 4),
                quad_dphi_s1_deg=q_s1["quad_dphi_deg"],
                quad_dphi_s2_deg=q_s2["quad_dphi_deg"],
                **kp,
            )
        )
    df_roll = pd.DataFrame(rows_roll)
    df_roll.to_csv(TAB_DIR / "table3_spectral_evolution_by_twt.csv", index=False)

    # Compute zone-level PSDs and apparent spectral-ratio Q between Shallow/Mid and Deep
    zone_psds = {}
    zone_psds_4il = {}
    for zname, t0, t1 in DEPTH_ZONES[:4]:
        m = (t2 >= t0) & (t2 <= t1)
        f_z, p_z, _ = _welch_metrics(S_obs[m], dt_ms=2.0)
        zone_psds[zname] = (f_z, p_z)
        p4_z = np.mean([_welch_metrics(tr_data[il]["orig"][m], dt_ms=2.0)[1] for il in inlines_4], axis=0)
        zone_psds_4il[zname] = (f_z, p4_z)

    q_mid_deep_362 = _spectral_ratio_q(
        zone_psds["Upper-Mid (600-1000 ms)"][0],
        zone_psds["Upper-Mid (600-1000 ms)"][1],
        zone_psds["Deep (1300-1640 ms)"][1],
        dt_sec=0.67,  # 800 ms -> 1470 ms
    )
    q_mid_deep_4il = _spectral_ratio_q(
        zone_psds_4il["Upper-Mid (600-1000 ms)"][0],
        zone_psds_4il["Upper-Mid (600-1000 ms)"][1],
        zone_psds_4il["Deep (1300-1640 ms)"][1],
        dt_sec=0.67,
    )
    q_sh_deep_4il = _spectral_ratio_q(
        zone_psds_4il["Shallow (200-600 ms)"][0],
        zone_psds_4il["Shallow (200-600 ms)"][1],
        zone_psds_4il["Deep (1300-1640 ms)"][1],
        dt_sec=1.07,  # 400 ms -> 1470 ms
    )

    # =========================================================================
    # 4. Systematic Window-Length Suitability Study (100 - 700 ms)
    # =========================================================================
    # Use native 4 ms decimated IL 362 traces (exact match to native 4 ms extraction)
    S_obs_4ms = S_obs[::2, :]
    t4 = t2[::2]
    win_lengths_ms = [100, 150, 200, 250, 300, 400, 500, 700]
    test_centers = [
        ("Shallow (400 ms)", 450.0),
        ("Mid-Clinoform (950 ms)", 950.0),
        ("Deep-Salt (1420 ms)", 1420.0),
    ]
    rows_win = []
    # Split IL 362 into 10 disjoint crossline blocks (95 traces each) for spatial stability
    n_blk = 10
    blk_edges = np.linspace(0, nx, n_blk + 1, dtype=int)
    w_len_4ms = 31  # 124 ms standard wavelet length
    wav_showcase = {}

    for cname, tc in test_centers:
        for wms in win_lengths_ms:
            t0 = max(120.0, tc - wms / 2.0)
            t1 = min(1760.0, tc + wms / 2.0)
            m4 = (t4 >= t0) & (t4 <= t1)
            eff_ms = float(t4[m4][-1] - t4[m4][0])
            sub_all = S_obs_4ms[m4, :]
            nt_w = sub_all.shape[0]

            # Effective wavelet length limited if window too short
            max_lag_eff = min(nt_w // 2 - 1, 41)
            res_full = extract_acf_wavelet(sub_all, dt_ms=4.0, w_len=w_len_4ms, max_lag=max_lag_eff)
            w_full = res_full["wavelet"]
            bm_full = res_full["band_metrics"]

            if cname == "Mid-Clinoform (950 ms)" and wms in (100, 200, 300, 400, 700):
                wav_showcase[(cname, wms)] = w_full
            if cname == "Deep-Salt (1420 ms)" and wms in (100, 200, 300, 400):
                wav_showcase[(cname, wms)] = w_full

            # Spatial block estimation variance
            blk_wavs = []
            blk_fcs = []
            for b in range(n_blk):
                sb = sub_all[:, blk_edges[b] : blk_edges[b + 1]]
                rb = extract_acf_wavelet(sb, dt_ms=4.0, w_len=w_len_4ms, max_lag=max_lag_eff)
                blk_wavs.append(rb["wavelet"])
                blk_fcs.append(rb["band_metrics"]["f_centroid_hz"])
            blk_wavs = np.asarray(blk_wavs)
            C_blk = np.corrcoef(blk_wavs)
            iu = np.triu_indices(n_blk, 1)
            mean_pair_r = float(np.mean(C_blk[iu]))
            min_pair_r = float(np.min(C_blk[iu]))
            wav_rms_sd = float(np.sqrt(np.mean(np.var(blk_wavs, axis=0))))
            fc_blk_sd = float(np.std(blk_fcs))

            # Internal non-stationarity drift: first half vs second half centroid difference
            half = nt_w // 2
            if half >= 12:
                _, _, sp_top = _welch_metrics(sub_all[:half, :], dt_ms=4.0)
                _, _, sp_bot = _welch_metrics(sub_all[half:, :], dt_ms=4.0)
                internal_fc_drift = float(abs(sp_top["f_centroid_hz"] - sp_bot["f_centroid_hz"]))
                signed_fc_drift = float(sp_bot["f_centroid_hz"] - sp_top["f_centroid_hz"])
            else:
                internal_fc_drift = float("nan")
                signed_fc_drift = float("nan")

            # Correlation against 400 ms reference window at same center
            rows_win.append(
                dict(
                    center_label=cname,
                    t_center_ms=tc,
                    win_len_ms=wms,
                    eff_len_ms=round(eff_ms, 1),
                    n_samples_4ms=nt_w,
                    t_win_over_L_wav=round(eff_ms / 124.0, 2),
                    rayleigh_df_hz=round(1000.0 / max(eff_ms, 1.0), 2),
                    max_lag_used_ms=round(max_lag_eff * 4.0, 1),
                    acf_truncated=bool(max_lag_eff < 31),
                    f_peak_hz=round(bm_full["f_peak_hz"], 2),
                    f_cent_hz=round(bm_full["f_centroid_hz"], 2),
                    bw_6db_hz=round(bm_full["bandwidth_hz"], 2),
                    block_mean_corr=round(mean_pair_r, 4),
                    block_min_corr=round(min_pair_r, 4),
                    block_wav_rmse=round(wav_rms_sd, 4),
                    block_fcent_sd_hz=round(fc_blk_sd, 2),
                    internal_abs_fcent_drift_hz=round(internal_fc_drift, 2),
                    internal_signed_fcent_drift_hz=round(signed_fc_drift, 2),
                )
            )
    df_win = pd.DataFrame(rows_win)
    df_win.to_csv(TAB_DIR / "table4_window_length_tradeoff.csv", index=False)

    # =========================================================================
    # 5. Six-Scenario Wavelet Stability & Depth-Stratified Reflectivity Sensitivity
    # =========================================================================
    rows_sens = []
    sids_6 = [x[0] for x in SCEN_MAP]
    R_stack_6 = np.stack([scen_data[s]["R_est"] for s in sids_6], axis=0)
    sigma_wav_full = np.std(R_stack_6, axis=0)

    pair_mats_by_zone = {}
    for zname, t0, t1 in DEPTH_ZONES:
        m = (t2 >= t0) & (t2 <= t1)
        # 6x6 correlation matrix of R_est in this zone
        flat_6 = np.stack([scen_data[s]["R_est"][m].ravel() for s in sids_6], axis=0)
        C6 = np.corrcoef(flat_6)
        pair_mats_by_zone[zname] = C6
        iu6 = np.triu_indices(6, 1)

        def _nrms_diff(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.sqrt(np.mean((a - b) ** 2)) / (0.5 * (np.sqrt(np.mean(a**2)) + np.sqrt(np.mean(b**2))) + 1e-30))

        R_s1 = scen_data["S1"]["R_est"][m]
        R_s2 = scen_data["S2"]["R_est"][m]
        R_s3m = scen_data["S3_m30"]["R_est"][m]
        R_s3p = scen_data["S3_p30"]["R_est"][m]
        R_s4m = scen_data["S4_m30"]["R_est"][m]
        R_s4p = scen_data["S4_p30"]["R_est"][m]

        # Normalized epistemic spread: mean(sigma_wav) / RMS(R_s1)
        sw_m = float(np.mean(sigma_wav_full[m]))
        r1_rms = float(np.sqrt(np.mean(R_s1**2)))
        u1_m = float(np.mean(scen_data["S1"]["R_unc"][m]))
        u2_m = float(np.mean(scen_data["S2"]["R_unc"][m]))
        m1_cov = float(np.mean(scen_data["S1"]["R_mask"][m]))
        m2_cov = float(np.mean(scen_data["S2"]["R_mask"][m]))

        rows_sens.append(
            dict(
                zone=zname,
                t0_ms=t0,
                t1_ms=t1,
                mean_6scen_pair_corr=round(float(np.mean(C6[iu6])), 4),
                min_6scen_pair_corr=round(float(np.min(C6[iu6])), 4),
                corr_S1_vs_S2_spec=round(float(C6[0, 1]), 4),
                nrms_diff_S1_S2_spec=round(_nrms_diff(R_s1, R_s2), 4),
                corr_S1_vs_S3m30=round(float(C6[0, 2]), 4),
                corr_S1_vs_S3p30=round(float(C6[0, 3]), 4),
                nrms_diff_S3_pm30=round(_nrms_diff(R_s3m, R_s3p), 4),
                corr_S2_vs_S4m30=round(float(C6[1, 4]), 4),
                corr_S2_vs_S4p30=round(float(C6[1, 5]), 4),
                nrms_diff_S4_pm30=round(_nrms_diff(R_s4m, R_s4p), 4),
                mean_sigma_wav=round(sw_m, 4),
                rel_sigma_wav_over_R1_rms=round(sw_m / (r1_rms + 1e-30), 4),
                mean_R_unc_S1=round(u1_m, 4),
                mean_R_unc_S2=round(u2_m, 4),
                mask_cov_S1=round(m1_cov, 4),
                mask_cov_S2=round(m2_cov, 4),
            )
        )
    df_sens = pd.DataFrame(rows_sens)
    df_sens.to_csv(TAB_DIR / "table5_six_scenario_depth_sensitivity.csv", index=False)

    # =========================================================================
    # 6. Well-Log Depth-Stratified Reflectivity Color & Phase/Lag Audit (4 Wells)
    # =========================================================================
    syn_dir = ROOT / "notebooks/audit/wavelet_calibration/synthetics"
    w_stat4 = -np.load(ROOT / "notebooks/audit/wavelet_calibration/wavelets/stat_pooled_600_1300ms_4ms.npy").astype(np.float64)
    w_lsq4 = np.load(ROOT / "notebooks/audit/wavelet_calibration/wavelets/well_lsq_joint_opendtect_wlt_600_1300ms_4ms.npy").astype(np.float64)

    well_windows = [
        ("Upper-Mid (600-950 ms)", 600.0, 950.0),
        ("Lower-Mid (950-1300 ms)", 950.0, 1300.0),
        ("Deep (1300-1600 ms)", 1300.0, 1600.0),
        ("Primary (600-1300 ms)", 600.0, 1300.0),
    ]
    rows_well = []
    phase_grid = np.arange(-180.0, 180.0, 5.0)
    well_phase_curves = {}  # (well, wname) -> (phase_grid, corr_curve)

    for well in ["F02-1", "F03-2", "F03-4", "F06-1"]:
        wtag = well.replace("-", "_")
        for tdr in ["opendtect_wlt", "checkshot_sonic_drift"]:
            z = np.load(syn_dir / f"{wtag}_synthetics_{tdr}.npz")
            tw = z["times_ms"].astype(np.float64)
            obs_w = z["obs_demeaned"].astype(np.float64)
            r0_w = z["reflectivity_zero_filled"].astype(np.float64)
            val_w = z["valid_mask"].astype(bool)

            for wname, t0, t1 in well_windows:
                mw = (tw >= t0) & (tw <= t1)
                mv = mw & val_w & np.isfinite(obs_w)
                n_val = int(mv.sum())
                if n_val < 20:
                    rows_well.append(
                        dict(well=well, tdr=tdr, window=wname, n_valid_4ms=n_val, status="INSUFFICIENT")
                    )
                    continue

                # Reflectivity spectral centroid vs seismic spectral centroid in this window
                fs4 = 250.0
                nseg = min(48, int(mw.sum()))
                fr, pr = welch(r0_w[mw], fs=fs4, window="hann", nperseg=nseg, noverlap=nseg // 2, nfft=256)
                _, ps = welch(obs_w[mw], fs=fs4, window="hann", nperseg=nseg, noverlap=nseg // 2, nfft=256)
                m_b = (fr >= 5.0) & (fr <= 125.0)
                r_fc = float(np.sum(fr[m_b] * pr[m_b]) / (np.sum(pr[m_b]) + 1e-30))
                s_fc = float(np.sum(fr[m_b] * ps[m_b]) / (np.sum(ps[m_b]) + 1e-30))

                # Phase scan at fixed 0 ms shift using w_lsq4 (reversed, 0 deg)
                corrs = []
                for ph in phase_grid:
                    wp = wt_wav.rotate(w_lsq4, ph)
                    syn = np.convolve(r0_w, wp, mode="same")
                    cval = float(np.corrcoef(obs_w[mv], syn[mv])[0, 1]) if np.std(syn[mv]) > 1e-12 else 0.0
                    corrs.append(cval)
                corrs = np.asarray(corrs)
                i_best = int(np.argmax(corrs))
                r_zero = float(corrs[np.argmin(np.abs(phase_grid))])
                best_ph = float(phase_grid[i_best])
                best_r = float(corrs[i_best])

                # Also lag scan (-20..+20 ms) at 0 deg to check TDR drift vs phase
                lags = np.arange(-5, 6)  # +-20 ms in 4 ms steps
                syn0 = np.convolve(r0_w, w_lsq4, mode="same")
                lag_corrs = []
                for lg in lags:
                    sh = np.roll(syn0, lg)
                    lag_corrs.append(float(np.corrcoef(obs_w[mv], sh[mv])[0, 1]) if np.std(sh[mv]) > 1e-12 else 0.0)
                best_lag_ms = float(lags[int(np.argmax(lag_corrs))] * 4.0)
                best_lag_r = float(np.max(lag_corrs))

                if tdr == "opendtect_wlt":
                    well_phase_curves[(well, wname)] = corrs

                rows_well.append(
                    dict(
                        well=well,
                        tdr=tdr,
                        window=wname,
                        n_valid_4ms=n_val,
                        status="OK",
                        refl_f_cent_hz=round(r_fc, 2),
                        seis_f_cent_hz=round(s_fc, 2),
                        r_at_0deg_lsq=round(r_zero, 4),
                        best_rel_phase_deg=round(best_ph, 1),
                        r_at_best_phase=round(best_r, 4),
                        best_lag_ms_at_0deg=round(best_lag_ms, 1),
                        r_at_best_lag=round(best_lag_r, 4),
                    )
                )
    df_well = pd.DataFrame(rows_well)
    df_well.to_csv(TAB_DIR / "table6_well_depth_spectral_and_phase_audit.csv", index=False)

    # =========================================================================
    # FIGURES (5 Publication-Quality 300-DPI Stage 1 Audit Figures)
    # =========================================================================
    sl_disp = (t2 >= 200.0) & (t2 <= 1640.0)
    ext = [xl[0], xl[-1], t2[sl_disp][-1], t2[sl_disp][0]]

    # --- FIG 01: Residual Structure & Depth NRMSE Profile ---
    fig = plt.figure(figsize=(15.4, 8.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.25, 1.0])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[1, 0])
    ax5 = fig.add_subplot(gs[1, 1])
    ax6 = fig.add_subplot(gs[1, 2])

    im1 = ax1.imshow(S_obs[sl_disp], cmap="RdBu_r", vmin=-3.5, vmax=3.5, aspect="auto", extent=ext)
    ax1.set_title("A. Observed F3 Seismic (IL 362, Clip ±3.5)")
    ax1.set_ylabel("TWT (ms)"); fig.colorbar(im1, ax=ax1, fraction=0.035, pad=0.015)

    im2 = ax2.imshow(scen_data["S1"]["S_rec"][sl_disp], cmap="RdBu_r", vmin=-3.5, vmax=3.5, aspect="auto", extent=ext)
    ax2.set_title("B. Stationary Reconstruction (PG-Well, W_S1 * R)")
    fig.colorbar(im2, ax=ax2, fraction=0.035, pad=0.015)

    res_s1 = S_obs - scen_data["S1"]["S_rec"]
    res_s2 = S_obs - scen_data["S2"]["S_rec"]
    im4 = ax4.imshow(res_s1[sl_disp], cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto", extent=ext)
    ax4.set_title("D. Stationary Residual: PG-Well (Clip ±1.5)")
    ax4.set_xlabel("Crossline"); ax4.set_ylabel("TWT (ms)")
    for ymark in (600, 1300):
        ax4.axhline(ymark, color="#111111", ls="--", lw=0.9)
    fig.colorbar(im4, ax=ax4, fraction=0.035, pad=0.015)

    im5 = ax5.imshow(res_s2[sl_disp], cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto", extent=ext)
    ax5.set_title("E. Stationary Residual: PG-Stat (Clip ±1.5)")
    ax5.set_xlabel("Crossline")
    for ymark in (600, 1300):
        ax5.axhline(ymark, color="#111111", ls="--", lw=0.9)
    fig.colorbar(im5, ax=ax5, fraction=0.035, pad=0.015)

    # Panel C: Depth profile of local NRMSE (IL 362 + 4-inline means)
    ax3.plot(df_roll["nrmse_s1"], df_roll["t_center_ms"], "o-", color="#0055aa", lw=1.8, ms=4, label="PG-Well NRMSE (IL 362)")
    ax3.plot(df_roll["nrmse_s2"], df_roll["t_center_ms"], "s-", color="#d95f02", lw=1.8, ms=4, label="PG-Stat NRMSE (IL 362)")
    ax3.axhspan(600, 1300, color="#eef5ff", alpha=0.75, label="Calibration Window (600–1300 ms)")
    ax3.invert_yaxis(); ax3.set_ylim(1640, 200)
    ax3.set_xlabel("Local Forward Reconstruction NRMSE")
    ax3.set_ylabel("TWT (ms)")
    ax3.set_title("C. Reconstruction Error vs. TWT")
    ax3.grid(True, alpha=0.3); ax3.legend(loc="lower right", fontsize=7.4)

    # Panel F: Residual Lateral Coherence (Structured Mismatch vs Random Noise!)
    ax6.plot(df_roll["res_lat_corr_s1"], df_roll["t_center_ms"], "o-", color="#0055aa", lw=1.8, ms=4, label="PG-Well Residual Adj. Corr.")
    ax6.plot(df_roll["res_lat_corr_s2"], df_roll["t_center_ms"], "s-", color="#d95f02", lw=1.8, ms=4, label="PG-Stat Residual Adj. Corr.")
    ax6.axvline(0.0, color="#888888", ls=":", lw=1.0, label="Uncorrelated Noise (0.0)")
    ax6.axhspan(600, 1300, color="#eef5ff", alpha=0.75)
    ax6.invert_yaxis(); ax6.set_ylim(1640, 200)
    ax6.set_xlabel("Residual Adjacent-Trace Correlation")
    ax6.set_ylabel("TWT (ms)")
    ax6.set_title("F. Coherent Geological Signal in Residuals")
    ax6.grid(True, alpha=0.3); ax6.legend(loc="lower right", fontsize=7.4)

    fig.suptitle("Stage 1 Audit — Stationary Forward-Model Residuals: Magnitude & Coherent Structure vs. TWT")
    fig.savefig(FIG_DIR / "fig01_residual_structure_and_depth_nrmse.png", dpi=300)
    plt.close(fig)

    # --- FIG 02: Time-Frequency Evolution & Attenuation Audit ---
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 8.8), constrained_layout=True)

    # A. Normalized Time-Frequency Spectrogram (IL 362)
    P_mat = np.asarray(psd_roll_362)  # (n_tc, n_f)
    m_f100 = f_axis_roll <= 115.0
    P_norm_db = 10.0 * np.log10(P_mat[:, m_f100] / (np.max(P_mat[:, m_f100], axis=1, keepdims=True) + 1e-30) + 1e-6)
    im_tf = axes[0, 0].imshow(
        P_norm_db, cmap="inferno", vmin=-30, vmax=0, aspect="auto",
        extent=[f_axis_roll[m_f100][0], f_axis_roll[m_f100][-1], roll_centers[-1], roll_centers[0]],
    )
    axes[0, 0].plot(df_roll["f_cent_362_hz"], df_roll["t_center_ms"], "c-o", lw=1.8, ms=3.5, label="IL 362 Centroid")
    axes[0, 0].plot(df_roll["f_cent_4il_hz"], df_roll["t_center_ms"], "w--", lw=1.6, label="4-Inline Mean Centroid")
    axes[0, 0].axhline(600, color="lime", ls=":", lw=1.1); axes[0, 0].axhline(1300, color="lime", ls=":", lw=1.1)
    axes[0, 0].set_title("A. Normalized Time–Frequency Spectrogram (IL 362)")
    axes[0, 0].set_xlabel("Frequency (Hz)"); axes[0, 0].set_ylabel("TWT (ms)")
    axes[0, 0].legend(loc="lower right", fontsize=7.6)
    fig.colorbar(im_tf, ax=axes[0, 0], fraction=0.038, pad=0.015, label="Row-Normalized PSD (dB)")

    # B. Amplitude Spectra by TWT Zone vs Stationary S1/S2 Wavelets
    z_colors = ["#1b9e77", "#0055aa", "#7570b3", "#cc2222"]
    for (zname, _, _), col in zip(DEPTH_ZONES[:4], z_colors):
        fz, pz = zone_psds_4il[zname]
        az = np.sqrt(pz)
        az /= np.max(az) + 1e-30
        axes[0, 1].plot(fz, az, color=col, lw=1.9, label=f"4-IL Seismic: {zname}")
    for lbl, sid, ls, col in [("Stationary PG-Well Wavelet", "S1", "--", "#111111"), ("Stationary PG-Stat Wavelet", "S2", ":", "#555555")]:
        fw, Wf = wt_wav.spectrum(scenarios[sid].w_peak_norm, 2.0, nfft=1024)
        aw = np.abs(Wf) / (np.max(np.abs(Wf)) + 1e-30)
        axes[0, 1].plot(fw, aw, ls=ls, color=col, lw=1.8, label=lbl)
    axes[0, 1].set_xlim(0, 115); axes[0, 1].set_ylim(0, 1.08)
    axes[0, 1].set_title("B. Depth-Zone Spectra (4 Inlines) vs. Fixed Stationary Wavelets")
    axes[0, 1].set_xlabel("Frequency (Hz)"); axes[0, 1].set_ylabel("Normalized Amplitude")
    axes[0, 1].grid(True, alpha=0.3); axes[0, 1].legend(loc="upper right", fontsize=7.2)

    # C. Spectral Band Energy Shares & Centroid vs TWT
    axc = axes[1, 0]
    axc.plot(df_roll["e_10_35"], df_roll["t_center_ms"], "o-", color="#1b9e77", lw=1.7, ms=3.5, label="Low Band (10–35 Hz)")
    axc.plot(df_roll["e_35_60"], df_roll["t_center_ms"], "s-", color="#0055aa", lw=1.7, ms=3.5, label="Mid Band (35–60 Hz)")
    axc.plot(df_roll["e_60_95"], df_roll["t_center_ms"], "^-", color="#cc2222", lw=1.7, ms=3.5, label="High Band (60–95 Hz)")
    axc.axhspan(600, 1300, color="#eef5ff", alpha=0.7)
    axc.invert_yaxis(); axc.set_ylim(1640, 200)
    axc.set_xlabel("Fraction of Total 5–125 Hz Power"); axc.set_ylabel("TWT (ms)")
    axc.set_title("C. Frequency-Band Energy Shift with Depth (IL 362)")
    axc.grid(True, alpha=0.3); axc.legend(loc="lower right", fontsize=7.6)

    # D. Log-Spectral Ratio Apparent Q + Well Reflectivity Control
    axd = axes[1, 1]
    fz = zone_psds_4il["Upper-Mid (600-1000 ms)"][0]
    mf = (fz >= 10.0) & (fz <= 85.0)
    rat_md = 0.5 * np.log((zone_psds_4il["Deep (1300-1640 ms)"][1][mf] + 1e-30) / (zone_psds_4il["Upper-Mid (600-1000 ms)"][1][mf] + 1e-30))
    rat_sd = 0.5 * np.log((zone_psds_4il["Deep (1300-1640 ms)"][1][mf] + 1e-30) / (zone_psds_4il["Shallow (200-600 ms)"][1][mf] + 1e-30))
    axd.plot(fz[mf], rat_md, "o-", color="#cc2222", lw=1.7, ms=3.2, label=f"Deep / Upper-Mid (4-IL): Q_eff ≈ {q_mid_deep_4il['Q_eff']} (R²={q_mid_deep_4il['r2']})")
    axd.plot(fz[mf], rat_sd, "s--", color="#0055aa", lw=1.5, ms=3.0, label=f"Deep / Shallow (4-IL): Q_eff ≈ {q_sh_deep_4il['Q_eff']} (R²={q_sh_deep_4il['r2']})")
    axd.axvspan(15, 65, color="#f4f4f4", alpha=0.8, label="Linear Q-fit band (15–65 Hz)")
    axd.axhline(0, color="k", ls=":", lw=0.9)
    axd.set_xlabel("Frequency (Hz)"); axd.set_ylabel("ln(|S_deep(f)| / |S_ref(f)|)")
    axd.set_title("D. Log-Spectral Ratio (Apparent Q Includes Reflectivity Color!)")
    axd.grid(True, alpha=0.3); axd.legend(loc="lower left", fontsize=7.5)

    fig.suptitle("Stage 1 Audit — Non-Stationary Amplitude Spectrum Evolution Across F3 TWT")
    fig.savefig(FIG_DIR / "fig02_time_frequency_and_attenuation_audit.png", dpi=300)
    plt.close(fig)

    # --- FIG 03: Phase Spectrum & Apparent Constant-Phase Variation vs TWT ---
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.2), constrained_layout=True)

    # A. Seismic Kurtosis Phase vs TWT with spatial block SD
    ax = axes[0]
    ax.errorbar(
        df_roll["block_circ_mean_deg"], df_roll["t_center_ms"],
        xerr=df_roll["block_circ_sd_deg"], fmt="o-", color="#0055aa", ecolor="#88aacc",
        elinewidth=1.2, capsize=2.5, lw=1.6, ms=4, label="Kurtosis Phase (mod 180°, ±1 Block SD)"
    )
    ax.axvline(0.0, color="k", ls=":", lw=0.9)
    ax.axhspan(600, 1300, color="#eef5ff", alpha=0.7)
    ax.invert_yaxis(); ax.set_ylim(1640, 200); ax.set_xlim(-95, 95)
    ax.set_xlabel("Apparent Phase mod 180° (deg)"); ax.set_ylabel("TWT (ms)")
    ax.set_title("A. Seismic-Only Kurtosis Phase (High Variance)")
    ax.grid(True, alpha=0.3); ax.legend(loc="lower left", fontsize=7.2)

    # B. Residual Hilbert Quadrature Phase-Mismatch vs TWT
    ax = axes[1]
    ax.plot(df_roll["quad_dphi_s1_deg"], df_roll["t_center_ms"], "o-", color="#0055aa", lw=1.8, ms=4, label="PG-Well Quadrature δφ(t)")
    ax.plot(df_roll["quad_dphi_s2_deg"], df_roll["t_center_ms"], "s-", color="#d95f02", lw=1.8, ms=4, label="PG-Stat Quadrature δφ(t)")
    ax.axvline(0.0, color="k", ls=":", lw=1.0)
    ax.axhspan(600, 1300, color="#eef5ff", alpha=0.7)
    ax.invert_yaxis(); ax.set_ylim(1640, 200)
    ax.set_xlabel("Implied Residual Phase Mismatch δφ (deg)")
    ax.set_ylabel("TWT (ms)")
    ax.set_title("B. Residual Quadrature Phase-Mismatch Check")
    ax.grid(True, alpha=0.3); ax.legend(loc="lower left", fontsize=7.5)

    # C. Depth-Stratified Well-Tie Phase Scans (OpendTect TDR, 4-well mean)
    ax = axes[2]
    for wname, col, ls in [
        ("Upper-Mid (600-950 ms)", "#1b9e77", "-"),
        ("Lower-Mid (950-1300 ms)", "#0055aa", "-"),
        ("Deep (1300-1600 ms)", "#cc2222", "--"),
    ]:
        curves = [well_phase_curves[(w, wname)] for w in ["F02-1", "F03-2", "F03-4", "F06-1"] if (w, wname) in well_phase_curves]
        if curves:
            mean_c = np.mean(curves, axis=0)
            i_pk = int(np.argmax(mean_c))
            ax.plot(phase_grid, mean_c, color=col, ls=ls, lw=1.9, label=f"{wname} (N={len(curves)}; peak {phase_grid[i_pk]:+.0f}°)")
    ax.axvline(0.0, color="k", ls=":", lw=1.0, label="Stationary PG-Well (0°)")
    ax.axhline(0.0, color="#888888", lw=0.8)
    ax.set_xlim(-180, 180); ax.set_xlabel("Relative Phase Rotation vs. PG-Well (deg)")
    ax.set_ylabel("Mean Well-Tie Correlation (OpendTect TDR)")
    ax.set_title("C. Depth-Split Well-Tie Phase Scan (Fixed 0 ms Lag)")
    ax.grid(True, alpha=0.3); ax.legend(loc="lower left", fontsize=7.3)

    fig.suptitle("Stage 1 Audit — Phase Non-Stationarity Diagnostics Across Seismic & Four Wells")
    fig.savefig(FIG_DIR / "fig03_phase_variation_with_twt.png", dpi=300)
    plt.close(fig)

    # --- FIG 04: Window-Length Suitability Analysis (100 - 700 ms) ---
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 8.6), constrained_layout=True)

    # A. Estimation Stability (Spatial Block Correlation) vs Window Length
    ax = axes[0, 0]
    for (cname, _), col, mk in zip(test_centers, ["#1b9e77", "#0055aa", "#cc2222"], ["o", "s", "^"]):
        sub = df_win[df_win.center_label == cname]
        ax.plot(sub["win_len_ms"], sub["block_mean_corr"], marker=mk, color=col, lw=1.8, ms=5, label=cname)
    ax.axvline(200, color="#cc2222", ls="--", lw=1.1, label="200 ms (Only 1.6× L_w!)")
    ax.axvspan(300, 450, color="#eef8f2", alpha=0.8, label="Bias–Variance Sweet Spot (300–450 ms)")
    ax.set_xlabel("Extraction Window Length (ms)"); ax.set_ylabel("Mean Spatial-Block Wavelet Corr. (↑ Stable)")
    ax.set_title("A. Wavelet Estimation Stability vs. Window Length")
    ax.grid(True, alpha=0.3); ax.legend(loc="lower right", fontsize=7.5)

    # B. Bias-Variance Trade-off: Spatial Centroid SD vs Internal Spectral Drift
    ax = axes[0, 1]
    sub_m = df_win[df_win.center_label == "Mid-Clinoform (950 ms)"]
    sub_d = df_win[df_win.center_label == "Deep-Salt (1420 ms)"]
    ax.plot(sub_m["win_len_ms"], sub_m["block_fcent_sd_hz"], "o-", color="#0055aa", lw=1.8, label="Estimation Variance: Block SD (Mid)")
    ax.plot(sub_d["win_len_ms"], sub_d["block_fcent_sd_hz"], "s--", color="#0055aa", lw=1.5, label="Estimation Variance: Block SD (Deep)")
    ax.plot(sub_m["win_len_ms"], sub_m["internal_abs_fcent_drift_hz"], "^-", color="#d95f02", lw=1.8, label="Non-Stationarity Bias: Half-Win Drift (Mid)")
    ax.plot(sub_d["win_len_ms"], sub_d["internal_abs_fcent_drift_hz"], "D--", color="#d95f02", lw=1.5, label="Non-Stationarity Bias: Half-Win Drift (Deep)")
    ax.axvline(200, color="#cc2222", ls="--", lw=1.0)
    ax.axvspan(300, 450, color="#eef8f2", alpha=0.8)
    ax.set_xlabel("Window Length (ms)"); ax.set_ylabel("Frequency Spread / Drift (Hz)")
    ax.set_title("B. Bias–Variance Trade-Off (Variance Falls, Drift Rises)")
    ax.grid(True, alpha=0.3); ax.legend(loc="upper center", fontsize=7.2)

    # C. Extracted Wavelets Across Window Lengths (Mid-Clinoform & Deep)
    ax = axes[1, 0]
    tw4 = (np.arange(w_len_4ms) - w_len_4ms // 2) * 4.0
    for wms, col, ls in [(100, "#cc2222", ":"), (200, "#d95f02", "--"), (300, "#0055aa", "-"), (400, "#1b9e77", "-"), (700, "#222222", "-.")]:
        w = wav_showcase[("Mid-Clinoform (950 ms)", wms)]
        ax.plot(tw4, w, color=col, ls=ls, lw=1.6, label=f"Mid 950 ms: Win = {wms} ms")
    ax.set_xlim(-60, 60); ax.set_xlabel("Lag (ms)"); ax.set_ylabel("Normalized Amplitude")
    ax.set_title("C. Extracted Statistical Wavelet Sensitivity to Window Size")
    ax.grid(True, alpha=0.3); ax.legend(loc="upper right", fontsize=7.5)

    # D. Local Semblance SNR vs TWT (Shows Where Noise Threatens Short Windows)
    ax = axes[1, 1]
    ax.plot(df_roll["snr_semb_db"], df_roll["t_center_ms"], "o-", color="#0055aa", lw=1.9, ms=4.5, label="IL 362 Semblance SNR (3-Trace)")
    ax.axhspan(600, 1300, color="#eef5ff", alpha=0.7, label="Calibration Window")
    ax.invert_yaxis(); ax.set_ylim(1640, 200)
    ax.set_xlabel("Estimated Local Coherent SNR (dB)"); ax.set_ylabel("TWT (ms)")
    ax.set_title("D. Local Signal-to-Noise Ratio Profile vs. TWT")
    ax.grid(True, alpha=0.3); ax.legend(loc="lower left", fontsize=7.6)

    fig.suptitle("Stage 1 Audit — Window-Length Suitability Analysis (Why 200 ms Is Under-Sampled for 124 ms Wavelets)")
    fig.savefig(FIG_DIR / "fig04_window_length_suitability_analysis.png", dpi=300)
    plt.close(fig)

    # --- FIG 05: Six-Scenario Wavelet Stability & Reflectivity Sensitivity vs TWT ---
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.2), constrained_layout=True)

    # A. Depth-Stratified Sensitivity Bars (Spectral vs Phase)
    ax = axes[0]
    z_short = ["Shallow\n200–600", "Upper-Mid\n600–1000", "Lower-Mid\n1000–1300", "Deep\n1300–1640"]
    sub_s = df_sens.iloc[:4]
    xz = np.arange(4)
    ax.bar(xz - 0.24, sub_s["nrms_diff_S1_S2_spec"], width=0.23, color="#1b9e77", label="Spectral Diff |R_S1 − R_S2|")
    ax.bar(xz + 0.00, sub_s["nrms_diff_S3_pm30"], width=0.23, color="#0055aa", label="Phase ±30° Diff (PG-Well)")
    ax.bar(xz + 0.24, sub_s["nrms_diff_S4_pm30"], width=0.23, color="#d95f02", label="Phase ±30° Diff (PG-Stat)")
    ax.set_xticks(xz); ax.set_xticklabels(z_short)
    ax.set_ylim(0, 0.94)
    ax.set_ylabel("Normalized RMS Reflectivity Difference")
    ax.set_title("A. Reflectivity Sensitivity: Phase vs. Spectrum")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(loc="upper right", fontsize=7.3)

    # B. Epistemic Wavelet Spread vs Aleatoric Residual Spread Across Depth Zones
    ax = axes[1]
    res_s1_z = df_res[(df_res.scenario == "S1") & (df_res.zone.isin([z[0] for z in DEPTH_ZONES[:4]]))]
    res_s2_z = df_res[(df_res.scenario == "S2") & (df_res.zone.isin([z[0] for z in DEPTH_ZONES[:4]]))]
    ax.plot(xz, sub_s["mean_sigma_wav"], "o-", color="#1b9e77", lw=2.0, ms=6, label="Epistemic Wavelet Spread σ_wav")
    ax.plot(xz, sub_s["mean_R_unc_S1"], "s-", color="#0055aa", lw=2.0, ms=6, label="Total R Uncertainty (PG-Well)")
    ax.plot(xz, res_s1_z["nrmse"].to_numpy(), "^--", color="#cc2222", lw=1.8, ms=6, label="PG-Well Forward NRMSE")
    ax.plot(xz, res_s2_z["nrmse"].to_numpy(), "D:", color="#d95f02", lw=1.8, ms=5, label="PG-Stat Forward NRMSE")
    ax.set_xticks(xz); ax.set_xticklabels(z_short)
    ax.set_ylim(0.08, 0.52)
    ax.set_ylabel("Normalized Metric Value")
    ax.set_title("B. Uncertainty & Forward Error Across TWT Zones")
    ax.grid(True, alpha=0.3); ax.legend(loc="upper right", fontsize=7.2)

    # C. 6x6 Pairwise Reflectivity Correlation Matrix: Calib Window (upper) vs Deep Zone (lower)
    ax = axes[2]
    C_cal = pair_mats_by_zone["Calib Window (600-1300 ms)"]
    C_dep = pair_mats_by_zone["Deep (1300-1640 ms)"]
    C_mix = np.triu(C_cal) + np.tril(C_dep, -1)
    im = ax.imshow(C_mix, cmap="YlGnBu", vmin=0.50, vmax=1.00)
    lbls6 = ["S1", "S2", "S3−30", "S3+30", "S4−30", "S4+30"]
    ax.set_xticks(range(6)); ax.set_xticklabels(lbls6, rotation=30)
    ax.set_yticks(range(6)); ax.set_yticklabels(lbls6)
    for i in range(6):
        for j in range(6):
            val = C_mix[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.2, color="white" if val > 0.78 else "black")
    ax.set_title("C. R_est Corr: Calib (Upper) vs. Deep (Lower)")
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)

    fig.suptitle("Stage 1 Audit — Six-Scenario Wavelet Stability & Reflectivity Sensitivity by TWT")
    fig.savefig(FIG_DIR / "fig05_six_scenario_depth_sensitivity.png", dpi=300)
    plt.close(fig)

    # Verify all 20 protected files untouched
    prot = json.loads((ROOT / "notebooks/stage6_synthetic_validation/manifests/protected_files_sha256_before.json").read_text())
    n_ok = sum(1 for p, h in prot.items() if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h)

    summary = {
        "protected_files_verified": f"{n_ok}/{len(prot)}",
        "apparent_Q_4il_mid_to_deep": q_mid_deep_4il,
        "apparent_Q_362_mid_to_deep": q_mid_deep_362,
        "apparent_Q_4il_shallow_to_deep": q_sh_deep_4il,
        "s1_il362_nrmse_by_zone": dict(
            zip(
                df_res[df_res.scenario == "S1"]["zone"],
                df_res[df_res.scenario == "S1"]["nrmse"],
            )
        ),
        "s2_il362_nrmse_by_zone": dict(
            zip(
                df_res[df_res.scenario == "S2"]["zone"],
                df_res[df_res.scenario == "S2"]["nrmse"],
            )
        ),
        "s1_il362_res_lat_corr_by_zone": dict(
            zip(
                df_res[df_res.scenario == "S1"]["zone"],
                df_res[df_res.scenario == "S1"]["res_lat_corr"],
            )
        ),
        "s2_il362_res_lat_corr_by_zone": dict(
            zip(
                df_res[df_res.scenario == "S2"]["zone"],
                df_res[df_res.scenario == "S2"]["res_lat_corr"],
            )
        ),
        "centroid_4il_by_zone_hz": {
            zname: round(float(df_4il[(df_4il.scenario == "S1") & (df_4il.zone == zname)]["obs_f_cent_hz"].mean()), 2)
            for zname, _, _ in DEPTH_ZONES[:4]
        },
        "figures_generated": sorted([p.name for p in FIG_DIR.glob("*.png")]),
        "tables_generated": sorted([p.name for p in TAB_DIR.glob("*.csv")]),
    }
    (TAB_DIR / "stage1_audit_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
