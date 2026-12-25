"""Generate all 7 Publication-Quality (300-DPI) Stage 3 Diagnostic Figures.

Reads saved Stage 3 outputs & CSV tables under ``notebooks/stage5_nonstationary/``
and read-only validated Stage 5 v2 baseline outputs. Never runs inversion itself,
allowing rapid visual polish without recomputing experiments.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[3]
for p in (
    ROOT,
    ROOT / "notebooks/stage5/scripts",
    ROOT / "notebooks/stage5_nonstationary/scripts",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from seisres.welltie import wavelet as wt_wav
from nonstationary_physics_model import kolsky_futterman_transfer

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.5,
        "figure.titlesize": 11.4,
        "figure.titleweight": "bold",
        "savefig.dpi": 300,
    }
)

BASE_DIR = ROOT / "notebooks/stage5_nonstationary"
OUT_WAV = BASE_DIR / "outputs/wavelets"
OUT_IL362 = BASE_DIR / "outputs/il362"
TAB_DIR = BASE_DIR / "tables"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
V2_OUT = ROOT / "notebooks/stage5/corrected_validation/outputs"


def _amp_spec(arr_2ms: np.ndarray, fs: float = 500.0) -> tuple[np.ndarray, np.ndarray]:
    f, p = welch(arr_2ms.astype(np.float64), fs=fs, window="hann", nperseg=min(256, arr_2ms.shape[0]), nfft=512, axis=0)
    a = np.sqrt(np.maximum(np.mean(p, axis=1), 0.0))
    return f, a / (np.max(a) + 1e-30)


def main() -> None:
    axes_npz = np.load(V2_OUT / "baseline/il362_axes_v2.npz")
    t2 = axes_npz["times_2ms_ms"].astype(np.float64)
    xl = axes_npz["crosslines"].astype(np.int64)
    S_obs = np.load(V2_OUT / "baseline/il362_original_seismic_2ms_unclipped_norm.npy").astype(np.float32)

    # Load validated Stationary E0 (S1 & S2) and Non-Stationary E4-OneSided (S1 & S2)
    e0_s1 = {
        k: np.load(V2_OUT / f"S1_well_lsq/il362_S1_{k}.npy")
        for k in ("R_est", "S_rec", "S_enh", "R_uncertainty", "R_confidence", "R_mask")
    }
    e0_s2 = {
        k: np.load(V2_OUT / f"S2_statistical/il362_S2_{k}.npy")
        for k in ("R_est", "S_rec", "S_enh", "R_uncertainty", "R_confidence", "R_mask")
    }
    e4_s1 = dict(np.load(OUT_IL362 / "il362_S1_e4_onesided_outputs.npz"))
    e4_s2 = dict(np.load(OUT_IL362 / "il362_S2_e4_onesided_outputs.npz"))

    W_s1 = np.load(OUT_WAV / "il362_S1_W_t_e4_onesided.npy").astype(np.float64)
    W_s2 = np.load(OUT_WAV / "il362_S2_W_t_e4_onesided.npy").astype(np.float64)
    meta_s1 = json.loads((OUT_WAV / "il362_S1_W_t_metadata.json").read_text())

    df_il = pd.read_csv(TAB_DIR / "table1_il362_stationary_vs_nonstationary.csv")
    df_unc = pd.read_csv(TAB_DIR / "table2_uncertainty_and_mask_comparison.csv")
    df_spec = pd.read_csv(TAB_DIR / "table3_frequency_and_phase_by_depth.csv")
    df_well = pd.read_csv(TAB_DIR / "table4_fourwell_lowo_and_crossinline.csv")
    df_syn = pd.read_csv(TAB_DIR / "table5_synthetic_groundtruth_and_thinbed.csv")
    df_noise = pd.read_csv(TAB_DIR / "table6_pure_noise_and_boundary_audit.csv")

    # =========================================================================
    # FIG 01: Local Wavelets & Time-Varying E4-OneSided Operator
    # =========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.2), constrained_layout=True)
    lags = (np.arange(W_s1.shape[1]) - W_s1.shape[1] // 2) * 2.0
    m_d = (t2 >= 200.0) & (t2 <= 1640.0)
    ext_w = [lags[0], lags[-1], t2[m_d][-1], t2[m_d][0]]

    for ax, Wp, ttl in [
        (axes[0, 0], W_s1, "A. Well-Calibrated Base (PG-Well) — W(t, τ)"),
        (axes[0, 1], W_s2, "B. Statistical Base (PG-Stat) — W(t, τ)"),
    ]:
        Wn = Wp[m_d] / (np.max(np.abs(Wp[m_d]), axis=1, keepdims=True) + 1e-30)
        ax.imshow(Wn, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto", extent=ext_w)
        ax.axvline(0.0, color="k", ls=":", lw=0.8)
        ax.axhline(900.0, color="lime", ls="--", lw=1.0, label="900 ms (Ramp Start)")
        ax.axhline(1100.0, color="gold", ls="--", lw=1.0, label="1100 ms (Full E4)")
        ax.set_title(ttl); ax.set_xlabel("Lag τ (ms)"); ax.set_ylabel("TWT (ms)")
        ax.legend(loc="lower right", fontsize=7.0, framealpha=0.88)

    # C. Depth-slice waveforms (PG-Well E4-OneSided)
    ax = axes[0, 2]
    for ts, col, ls in [(400, "#555555", "-"), (900, "#1b9e77", "--"), (1250, "#d95f02", "-"), (1550, "#cc2222", "-")]:
        it = int(np.argmin(np.abs(t2 - ts)))
        w = W_s1[it] / (np.max(np.abs(W_s1[it])) + 1e-30)
        lbl = f"{ts} ms (Stationary Base)" if ts <= 900 else f"{ts} ms (Attenuated + KF)"
        ax.plot(lags, w, color=col, ls=ls, lw=1.7, label=lbl)
    ax.axvline(0.0, color="k", ls=":", lw=0.7)
    ax.set_xlim(-50, 50); ax.set_ylim(-1.15, 0.95)
    ax.set_xlabel("Lag τ (ms)"); ax.set_ylabel("Normalized Wavelet Amplitude")
    ax.set_title("C. Local Wavelet Snapshots by TWT (PG-Well Base)")
    ax.grid(True, alpha=0.3); ax.legend(loc="lower right", fontsize=7.2)

    # D. Local Wavelet Amplitude Spectra by TWT
    ax = axes[1, 0]
    for ts, col, ls in [(400, "#555555", "-"), (900, "#1b9e77", "--"), (1250, "#d95f02", "-"), (1550, "#cc2222", "-")]:
        it = int(np.argmin(np.abs(t2 - ts)))
        fw, Wf = wt_wav.spectrum(W_s1[it], 2.0, nfft=512)
        ax.plot(fw, np.abs(Wf) / (np.max(np.abs(Wf)) + 1e-30), color=col, ls=ls, lw=1.7, label=f"t = {ts} ms")
    ax.set_xlim(0, 110); ax.set_ylim(0, 1.12)
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Normalized |W(t, f)|")
    ax.set_title("D. Local Wavelet Amplitude Spectra (PG-Well Base)")
    ax.grid(True, alpha=0.3); ax.legend(loc="upper right", fontsize=7.5)

    # E. Causal Kolsky-Futterman Phase Dispersion Curves
    ax = axes[1, 1]
    Q_est = float(meta_s1["Q_used"])
    f_kf = np.linspace(5.0, 95.0, 181)
    for ts, col in [(900, "#1b9e77"), (1150, "#377eb8"), (1350, "#d95f02"), (1550, "#cc2222")]:
        dt_s = max(0.0, (ts - 950.0) / 1000.0)
        H = kolsky_futterman_transfer(f_kf, dt_s, Q=Q_est, f_ref_hz=40.0, include_dispersion=True)
        ax.plot(f_kf, np.rad2deg(np.angle(H)), color=col, lw=1.8, label=f"t = {ts} ms (Δt = {int(dt_s*1000)} ms)")
    ax.axhline(0.0, color="k", ls=":", lw=0.8); ax.axvline(40.0, color="#666666", ls="--", lw=0.8)
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Causal Phase Shift Δφ (degrees)")
    ax.set_title(f"E. Causal Kolsky–Futterman Dispersion (Q_eff = {Q_est:.1f})")
    ax.grid(True, alpha=0.3); ax.legend(loc="upper left", fontsize=7.3)

    # F. Centroid Tracking vs Observed F3 IL 362
    ax = axes[1, 2]
    df_st1 = pd.read_csv(ROOT / "notebooks/audit/wavelet_stationarity/tables/table3_spectral_evolution_by_twt.csv")
    t_samp = np.arange(200.0, 1641.0, 40.0)
    fc_s1 = [float(wt_wav.band_metrics(*((lambda f, W: (f, np.abs(W)))(*wt_wav.spectrum(W_s1[int(np.argmin(np.abs(t2 - ts)))], 2.0, nfft=512))))["f_centroid_hz"]) for ts in t_samp]
    fc_s2 = [float(wt_wav.band_metrics(*((lambda f, W: (f, np.abs(W)))(*wt_wav.spectrum(W_s2[int(np.argmin(np.abs(t2 - ts)))], 2.0, nfft=512))))["f_centroid_hz"]) for ts in t_samp]
    ax.plot(df_st1["f_cent_362_hz"], df_st1["t_center_ms"], "k--", lw=2.0, label="Observed F3 IL 362")
    ax.plot(fc_s1, t_samp, color="#0055aa", lw=2.0, label="E4-OneSided (PG-Well Base)")
    ax.plot(fc_s2, t_samp, color="#d95f02", lw=2.0, label="E4-OneSided (PG-Stat Base)")
    ax.axvline(fc_s1[0], color="#0055aa", ls=":", lw=1.0, alpha=0.6)
    ax.axhspan(900, 1100, color="#fff4cc", alpha=0.65, label="Onset Ramp (900–1100 ms)")
    ax.invert_yaxis(); ax.set_ylim(1640, 200); ax.set_xlim(24, 62)
    ax.set_xlabel("Spectral Centroid (Hz)"); ax.set_ylabel("TWT (ms)")
    ax.set_title("F. One-Sided Vertical Spectral Tracking")
    ax.grid(True, alpha=0.3); ax.legend(loc="lower right", fontsize=6.9, framealpha=0.92)

    fig.suptitle("Stage 3 Non-Stationary Wavelet Operator (E4-OneSided Hybrid-Q + Causal Kolsky–Futterman, F3 IL 362)")
    fig.savefig(FIG_DIR / "fig01_local_wavelets_and_time_varying_operator.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIG 02: Stationary vs Non-Stationary Seismic Reconstruction (Full & Deep Zoom)
    # =========================================================================
    fig, axes = plt.subplots(2, 4, figsize=(16.2, 8.6), constrained_layout=True)
    m_full = (t2 >= 200.0) & (t2 <= 1640.0)
    m_zoom = (t2 >= 1000.0) & (t2 <= 1600.0)
    mx_z = (xl >= 320) & (xl <= 720)
    ext_full = [xl[0], xl[-1], t2[m_full][-1], t2[m_full][0]]
    ext_zoom = [xl[mx_z][0], xl[mx_z][-1], t2[m_zoom][-1], t2[m_zoom][0]]

    # Top row: Full IL 362 (PG-Well Base)
    diff_s1 = e4_s1["S_enh"] - e0_s1["S_enh"]
    panels_top = [
        ("A. Original F3 Seismic (IL 362)", S_obs[m_full], 2.5),
        ("B. Stationary Baseline (PG-Well)", e0_s1["S_enh"][m_full], 2.5),
        ("C. Non-Stationary E4-OneSided (PG-Well)", e4_s1["S_enh"][m_full], 2.5),
        ("D. Difference (Non-Stat − Stat, ×2)", diff_s1[m_full], 1.25),
    ]
    for ax, (ttl, arr, vlim) in zip(axes[0], panels_top):
        im = ax.imshow(arr, cmap="RdBu_r", vmin=-vlim, vmax=vlim, aspect="auto", extent=ext_full)
        ax.axhline(1000.0, color="lime", ls="--", lw=0.9)
        ax.set_title(ttl); ax.set_xlabel("Crossline"); ax.set_ylabel("TWT (ms)")
        plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    # Bottom row: Deep Sub-Clinoform / Salt-Flank Zoom (1000-1600 ms, XL 320-720)
    panels_bot = [
        ("E. Deep Zoom: Original F3", S_obs[np.ix_(m_zoom, mx_z)], 2.5),
        ("F. Deep Zoom: Stationary (PG-Well)", e0_s1["S_enh"][np.ix_(m_zoom, mx_z)], 2.5),
        ("G. Deep Zoom: Non-Stat E4-OneSided", e4_s1["S_enh"][np.ix_(m_zoom, mx_z)], 2.5),
        ("H. Deep Zoom: Difference (E4 − E0)", diff_s1[np.ix_(m_zoom, mx_z)], 1.25),
    ]
    for ax, (ttl, arr, vlim) in zip(axes[1], panels_bot):
        im = ax.imshow(arr, cmap="RdBu_r", vmin=-vlim, vmax=vlim, aspect="auto", extent=ext_zoom)
        ax.set_title(ttl); ax.set_xlabel("Crossline"); ax.set_ylabel("TWT (ms)")
        plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    fig.suptitle("Stationary vs. Non-Stationary Enhanced Seismic Comparison — Real F3 Inline 362 (Identical Color Limits)")
    fig.savefig(FIG_DIR / "fig02_stationary_vs_nonstationary_reconstruction_il362.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIG 03: Stationary vs Non-Stationary Reflectivity & Forward Residuals
    # =========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.4), constrained_layout=True)
    res_e0_s1 = S_obs - e0_s1["S_rec"]
    res_e4_s1 = S_obs - e4_s1["S_rec"]
    diff_R_s1 = e4_s1["R_est"] - e0_s1["R_est"]

    for ax, ttl, arr, vlim in [
        (axes[0, 0], "A. Stationary Reflectivity R_est (Deep Zoom)", e0_s1["R_est"][np.ix_(m_zoom, mx_z)], 2.2),
        (axes[0, 1], "B. Non-Stationary E4-OneSided R_est (Deep Zoom)", e4_s1["R_est"][np.ix_(m_zoom, mx_z)], 2.2),
        (axes[0, 2], "C. Reflectivity Change (R_E4 − R_E0)", diff_R_s1[np.ix_(m_zoom, mx_z)], 1.0),
        (axes[1, 0], "D. Stationary Forward Residual (S_obs − S_rec)", res_e0_s1[np.ix_(m_zoom, mx_z)], 1.2),
        (axes[1, 1], "E. Non-Stationary Forward Residual (S_obs − S_rec)", res_e4_s1[np.ix_(m_zoom, mx_z)], 1.2),
    ]:
        im = ax.imshow(arr, cmap="RdBu_r", vmin=-vlim, vmax=vlim, aspect="auto", extent=ext_zoom)
        ax.set_title(ttl); ax.set_xlabel("Crossline"); ax.set_ylabel("TWT (ms)")
        plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    # F. Depth-zone NRMSE & Residual Lateral Coherence comparison (both S1 & S2)
    ax = axes[1, 2]
    z_ord = ["Shallow (200-600 ms)", "Upper-Mid (600-1000 ms)", "Lower-Mid (1000-1300 ms)", "Deep (1300-1640 ms)"]
    z_lbl = ["200–600", "600–1000", "1000–1300", "1300–1640"]
    xz = np.arange(len(z_ord))
    for i_m, (sc, mod, lbl, col) in enumerate([
        ("S1", "E0_Stationary", "PG-Well E0", "#555555"),
        ("S1", "E4_OneSided", "PG-Well E4-1S", "#0055aa"),
        ("S2", "E0_Stationary", "PG-Stat E0", "#999999"),
        ("S2", "E4_OneSided", "PG-Stat E4-1S", "#d95f02"),
    ]):
        sub = df_il[(df_il.scenario == sc) & (df_il.model == mod)].set_index("zone")
        ax.bar(xz + (i_m - 1.5) * 0.19, [float(sub.loc[z, "rec_nrmse"]) for z in z_ord], width=0.18, color=col, label=lbl)
    ax.set_xticks(xz); ax.set_xticklabels(z_lbl)
    ax.set_xlabel("TWT Depth Zone (ms)"); ax.set_ylabel("Forward-Model NRMSE (↓)")
    ax.set_title("F. Forward NRMSE by Depth Zone (IL 362)")
    ax.set_ylim(0.0, 0.44); ax.grid(True, axis="y", alpha=0.3); ax.legend(loc="upper right", ncol=2, fontsize=7.2)

    fig.suptitle("Stationary vs. Non-Stationary Reflectivity & Forward-Model Residuals (F3 Inline 362)")
    fig.savefig(FIG_DIR / "fig03_stationary_vs_nonstationary_reflectivity_and_residuals.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIG 04: Frequency & Phase Comparison Across Four TWT Zones
    # =========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.2), constrained_layout=True)
    z_defs = [
        ("A. Shallow (200–600 ms)", (t2 >= 200.0) & (t2 <= 600.0)),
        ("B. Upper-Mid (600–1000 ms)", (t2 >= 600.0) & (t2 <= 1000.0)),
        ("C. Lower-Mid (1000–1300 ms)", (t2 >= 1000.0) & (t2 <= 1300.0)),
        ("D. Deep (1300–1640 ms)", (t2 >= 1300.0) & (t2 <= 1640.0)),
    ]
    for idx_z, (ttl, mz) in enumerate(z_defs):
        ax = axes[idx_z // 2, idx_z % 2]
        f0, a_obs = _amp_spec(S_obs[mz])
        _, a_e0 = _amp_spec(e0_s1["S_enh"][mz])
        _, a_e4 = _amp_spec(e4_s1["S_enh"][mz])
        _, a_e4_s2 = _amp_spec(e4_s2["S_enh"][mz])
        ax.plot(f0, a_obs, "k--", lw=1.7, label="Original F3")
        ax.plot(f0, a_e0, color="#666666", lw=1.8, label="Stationary E0 (PG-Well)")
        ax.plot(f0, a_e4, color="#0055aa", lw=1.9, label="Non-Stat E4-1S (PG-Well)")
        ax.plot(f0, a_e4_s2, color="#d95f02", lw=1.5, ls="-.", label="Non-Stat E4-1S (PG-Stat)")
        ax.axvline(125.0, color="r", ls=":", lw=0.8)
        ax.set_xlim(0, 125); ax.set_ylim(0, 1.12)
        ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Normalized Amplitude")
        ax.set_title(ttl); ax.grid(True, alpha=0.3)
        if idx_z == 0:
            ax.legend(loc="upper right", fontsize=7.1)

    # E. Spectral Centroid & 60-95 Hz Energy Ratio by Depth Zone
    ax = axes[0, 2]
    for sc, mod, lbl, col, mk in [
        ("Original_F3", "Observed", "Original F3", "k", "o"),
        ("S1", "E0_Stationary", "PG-Well E0", "#666666", "s"),
        ("S1", "E4_OneSided", "PG-Well E4-1S", "#0055aa", "^"),
        ("S2", "E4_OneSided", "PG-Stat E4-1S", "#d95f02", "D"),
    ]:
        sub = df_spec[(df_spec.scenario == sc) & (df_spec.model == mod)].set_index("zone")
        ax.plot(xz, [float(sub.loc[z, "f_cent_hz"]) for z in z_ord], marker=mk, lw=1.9, color=col, label=lbl)
    ax.set_xticks(xz); ax.set_xticklabels(z_lbl)
    ax.set_xlabel("TWT Depth Zone (ms)"); ax.set_ylabel("Spectral Centroid (Hz)")
    ax.set_title("E. Enhanced Seismic Centroid by Depth")
    ax.set_ylim(28, 62); ax.grid(True, alpha=0.3); ax.legend(loc="lower left", fontsize=7.3)

    # F. 60-95 Hz High-Frequency Energy Fraction by Depth Zone
    ax = axes[1, 2]
    for i_m, (sc, mod, lbl, col) in enumerate([
        ("Original_F3", "Observed", "Original F3", "#222222"),
        ("S1", "E0_Stationary", "PG-Well E0", "#777777"),
        ("S1", "E4_OneSided", "PG-Well E4-1S", "#0055aa"),
        ("S2", "E4_OneSided", "PG-Stat E4-1S", "#d95f02"),
    ]):
        sub = df_spec[(df_spec.scenario == sc) & (df_spec.model == mod)].set_index("zone")
        ax.bar(xz + (i_m - 1.5) * 0.19, [100.0 * float(sub.loc[z, "hf_60_95_energy_frac"]) for z in z_ord], width=0.18, color=col, label=lbl)
    ax.set_xticks(xz); ax.set_xticklabels(z_lbl)
    ax.set_xlabel("TWT Depth Zone (ms)"); ax.set_ylabel("60–95 Hz Power Fraction (%)")
    ax.set_title("F. High-Frequency Energy Recovery by Depth")
    ax.set_ylim(0, 44); ax.grid(True, axis="y", alpha=0.3); ax.legend(loc="upper right", ncol=2, fontsize=7.1)

    fig.suptitle("Depth-Stratified Frequency & Phase Comparison — Original vs. Stationary E0 vs. Non-Stationary E4-OneSided")
    fig.savefig(FIG_DIR / "fig04_frequency_and_phase_comparison_by_depth.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIG 05: 6-Scenario Ensemble Uncertainty & Confidence Mask Comparison
    # =========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.2), constrained_layout=True)
    unc_diff = e4_s1["R_uncertainty"] - e0_s1["R_uncertainty"]
    for ax, ttl, arr, cmap, vmin, vmax in [
        (axes[0, 0], "A. Stationary R_uncertainty (6-Scenario, Deep Zoom)", e0_s1["R_uncertainty"][np.ix_(m_zoom, mx_z)], "magma", 0.0, 1.0),
        (axes[0, 1], "B. Non-Stationary E4-1S R_uncertainty (Deep Zoom)", e4_s1["R_uncertainty"][np.ix_(m_zoom, mx_z)], "magma", 0.0, 1.0),
        (axes[0, 2], "C. Uncertainty Difference (E4-1S − E0)", unc_diff[np.ix_(m_zoom, mx_z)], "RdBu_r", -0.35, 0.35),
        (axes[1, 0], "D. Stationary High-Confidence Mask (R_mask)", e0_s1["R_mask"][np.ix_(m_zoom, mx_z)].astype(float), "viridis", 0.0, 1.0),
        (axes[1, 1], "E. Non-Stationary High-Confidence Mask (R_mask)", e4_s1["R_mask"][np.ix_(m_zoom, mx_z)].astype(float), "viridis", 0.0, 1.0),
    ]:
        im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", extent=ext_zoom)
        ax.set_title(ttl); ax.set_xlabel("Crossline"); ax.set_ylabel("TWT (ms)")
        plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    ax = axes[1, 2]
    u_e0 = df_unc[(df_unc.scenario == "S1") & (df_unc.model == "E0_Stationary")].set_index("zone")
    u_e4 = df_unc[(df_unc.scenario == "S1") & (df_unc.model == "E4_OneSided")].set_index("zone")
    ax.bar(xz - 0.27, [float(u_e0.loc[z, "mean_R_uncertainty"]) for z in z_ord], width=0.17, color="#666666", label="E0 R_unc")
    ax.bar(xz - 0.09, [float(u_e4.loc[z, "mean_R_uncertainty"]) for z in z_ord], width=0.17, color="#0055aa", label="E4-1S R_unc")
    ax.bar(xz + 0.09, [float(u_e0.loc[z, "mask_coverage_frac"]) for z in z_ord], width=0.17, color="#999999", hatch="//", label="E0 Mask Frac")
    ax.bar(xz + 0.27, [float(u_e4.loc[z, "mask_coverage_frac"]) for z in z_ord], width=0.17, color="#1b9e77", hatch="//", label="E4-1S Mask Frac")
    ax.set_xticks(xz); ax.set_xticklabels(z_lbl)
    ax.set_xlabel("TWT Depth Zone (ms)"); ax.set_ylabel("Mean Uncertainty / Mask Fraction")
    ax.set_title("F. Ensemble Uncertainty & Mask Coverage by Depth")
    ax.set_ylim(0, 0.72); ax.grid(True, axis="y", alpha=0.3); ax.legend(loc="upper right", ncol=2, fontsize=7.0)

    fig.suptitle("6-Scenario Ensemble Uncertainty & Interpretation Mask — Stationary E0 vs. Non-Stationary E4-OneSided")
    fig.savefig(FIG_DIR / "fig05_uncertainty_and_confidence_mask_comparison.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIG 06: Four-Well Blind LOWO & Cross-Inline Generalization
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.2), constrained_layout=True)
    wells = ["F02-1", "F03-2", "F03-4", "F06-1"]
    xw = np.arange(len(wells))
    w_od = df_well[df_well.tdr == "opendtect_wlt"]

    # A. Per-well 600-1300 ms Broadband LOWO Tie (E0 vs E4-OneSided)
    ax = axes[0]
    for i_m, (m, lbl, col) in enumerate([
        ("E0_LOWO_Stationary", "PG-Well LOWO E0", "#555555"),
        ("E4_LOWO_OneSided_LocalIL", "PG-Well LOWO E4-1S", "#0055aa"),
        ("E0_Stat_Stationary", "PG-Stat E0", "#aaaaaa"),
        ("E4_Stat_OneSided_LocalIL", "PG-Stat E4-1S", "#d95f02"),
    ]):
        sub = w_od[w_od.model == m].set_index("well")
        ax.bar(xw + (i_m - 1.5) * 0.19, [float(sub.loc[w, "corr_600_1300"]) for w in wells], width=0.18, color=col, label=lbl)
    ax.set_xticks(xw); ax.set_xticklabels(wells)
    ax.set_ylabel("Blind Well Broadband r (600–1300 ms)")
    ax.set_title("A. Four-Well Blind LOWO Ties (OpendTect TDR)")
    ax.set_ylim(0.0, 0.62); ax.grid(True, axis="y", alpha=0.3); ax.legend(loc="upper left", ncol=2, fontsize=7.0)

    # B. Upper (600-1000 ms) vs Deep (1000-1500 ms) & 60-95 Hz Coherence (4-Well Mean)
    ax = axes[1]
    agg_m = w_od.groupby("model")[["corr_600_1000_upper", "corr_1000_1500_deep", "coh_60_95_full", "coh_60_95_deep"]].mean()
    metrics_b = [("corr_600_1000_upper", "Upper\n600–1000"), ("corr_1000_1500_deep", "Deep\n1000–1500"), ("coh_60_95_full", "60–95 Hz\nFull"), ("coh_60_95_deep", "60–95 Hz\nDeep")]
    xb = np.arange(len(metrics_b))
    for i_m, (m, lbl, col) in enumerate([
        ("E0_LOWO_Stationary", "PG-Well LOWO E0", "#555555"),
        ("E4_LOWO_OneSided_LocalIL", "PG-Well LOWO E4-1S", "#0055aa"),
        ("E0_Stat_Stationary", "PG-Stat E0", "#aaaaaa"),
        ("E4_Stat_OneSided_LocalIL", "PG-Stat E4-1S", "#d95f02"),
    ]):
        ax.bar(xb + (i_m - 1.5) * 0.19, [float(agg_m.loc[m, k]) for k, _ in metrics_b], width=0.18, color=col, label=lbl)
    ax.set_xticks(xb); ax.set_xticklabels([l for _, l in metrics_b], fontsize=7.8)
    ax.set_ylabel("4-Well Mean Correlation / Coherence")
    ax.set_title("B. Upper vs. Deep Well Ties & 60–95 Hz Coherence")
    ax.set_ylim(0.0, 0.54); ax.grid(True, axis="y", alpha=0.3); ax.legend(loc="upper right", ncol=2, fontsize=6.9)

    # C. Unseen 3-Inline Generalization (IL 244, 442, 722): Shallow vs Deep NRMSE & Deep Res. Coh.
    ax = axes[2]
    unseen = w_od[w_od.inline != 362].groupby("model")[["nrmse_shallow", "nrmse_deep", "res_lat_corr_deep", "R_lat_corr_deep"]].mean()
    m_c = [("E0_LOWO_Stationary", "Well\nE0"), ("E4_LOWO_OneSided_LocalIL", "Well\nE4-1S"), ("E0_Stat_Stationary", "Stat\nE0"), ("E4_Stat_OneSided_LocalIL", "Stat\nE4-1S")]
    xc = np.arange(len(m_c))
    ax.bar(xc - 0.25, [float(unseen.loc[m, "nrmse_shallow"]) for m, _ in m_c], width=0.22, color="#1b9e77", label="Shallow NRMSE (↓)")
    ax.bar(xc, [float(unseen.loc[m, "nrmse_deep"]) for m, _ in m_c], width=0.22, color="#0055aa", label="Deep NRMSE (↓)")
    ax.bar(xc + 0.25, [float(unseen.loc[m, "res_lat_corr_deep"]) for m, _ in m_c], width=0.22, color="#cc2222", label="Deep Res. Coh. (↓)")
    ax.set_xticks(xc); ax.set_xticklabels([l for _, l in m_c])
    ax.set_ylabel("3-Inline Mean (IL 244, 442, 722)")
    ax.set_title("C. Unseen 3-Inline Generalization (Shallow Preserved)")
    ax.set_ylim(0.0, 0.92); ax.grid(True, axis="y", alpha=0.3); ax.legend(loc="upper right", fontsize=7.2)

    fig.suptitle("Independent Four-Well Blind LOWO & Cross-Inline Validation (Stationary E0 vs. E4-OneSided)")
    fig.savefig(FIG_DIR / "fig06_fourwell_lowo_and_crossinline_validation.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIG 07: Synthetic Ground Truth, Attenuated Deep Thin-Bed Wedge & Pure-Noise Falsification
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 8.4), constrained_layout=True)

    # A. Synthetic 2D Ground Truth (Deep Broadband SNR across Stationary, Piecewise Q=70, Uniform Q=70)
    ax = axes[0, 0]
    syn2d = df_syn[(df_syn.benchmark == "synthetic_2d") & (df_syn.zone == "Deep")]
    c_ord = [
        ("Stationary_Qinf", "Stationary\n(Q = ∞)"),
        ("Piecewise_F3Like_Q70_GainBal", "Piecewise Q=70\n(Gain-Bal)"),
        ("Piecewise_F3Like_Q70_TrueAmp", "Piecewise Q=70\n(True Amp)"),
        ("Uniform_ConstQ_70_TrueAmp", "Uniform Q=70\n(True Amp)"),
    ]
    xs = np.arange(len(c_ord))
    for i_m, (m, lbl, col) in enumerate([("E0_Stationary", "Stationary E0", "#555555"), ("E4_OneSided", "E4-OneSided", "#0055aa"), ("E4_TwoSided", "E4-TwoSided", "#d95f02")]):
        vals = [float(syn2d[(syn2d.case == c) & (syn2d.model == m)]["bb_snr_db"].mean()) for c, _ in c_ord]
        ax.bar(xs + (i_m - 1) * 0.25, vals, width=0.23, color=col, label=lbl)
    ax.set_xticks(xs); ax.set_xticklabels([l for _, l in c_ord])
    ax.set_ylabel("Deep Broadband Target SNR (dB, ↑)")
    ax.set_title("A. Controlled Synthetic Ground Truth (Deep Zone)")
    ax.set_ylim(0, 14.5); ax.grid(True, axis="y", alpha=0.3); ax.legend(loc="upper right", fontsize=7.6)

    # B. Deep Attenuated Thin-Bed Wedge Image (E4-OneSided R_est at 1120 ms, 4-32 ms separation)
    ax = axes[0, 1]
    zw = np.load(OUT_IL362 / "synthetic_deep_thinbed_wedge_e0_vs_e4.npz")
    t_w = zw["times_2ms"]
    mw_img = (t_w >= 1040.0) & (t_w <= 1200.0)
    im = ax.imshow(zw["R_e4"][mw_img], cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto", extent=[0, 128, t_w[mw_img][-1], t_w[mw_img][0]])
    for idx_s, sep in enumerate([4, 8, 12, 16, 20, 24, 32]):
        ax.text(15 + idx_s * 16, 1054, f"{sep}ms", ha="center", va="top", fontsize=7.4, fontweight="bold", color="k", bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
    ax.set_xlabel("Synthetic Trace Index (7 Thin-Bed Separations)"); ax.set_ylabel("TWT (ms)")
    ax.set_title("B. Attenuated Deep Thin-Bed Recovery (E4-OneSided R_est, Q = 70)")
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    # C. Thin-Bed Doublet Correlation vs Separation (4-32 ms at 1120 ms)
    ax = axes[1, 0]
    tb = df_syn[df_syn.benchmark == "deep_thinbed_wedge"]
    for m, lbl, col, mk in [
        ("Original_Seismic", "Attenuated Seismic (Q = 70)", "#222222", "o"),
        ("E0_Stationary", "Stationary E0 (R_est)", "#777777", "s"),
        ("E4_OneSided", "Non-Stationary E4-OneSided (R_est)", "#0055aa", "^"),
    ]:
        sub = tb[tb.model == m].sort_values("sep_ms")
        ax.plot(sub["sep_ms"], sub["bb_corr"], marker=mk, lw=1.9, color=col, label=lbl)
    ax.set_xticks([4, 8, 12, 16, 20, 24, 32]); ax.set_xlabel("Reflector Separation (ms)")
    ax.set_ylabel("Broadband Target Correlation r (↑)")
    ax.set_title("C. Deep Attenuated Thin-Bed Accuracy (1120 ms, Q = 70)")
    ax.set_ylim(0.25, 1.04); ax.grid(True, alpha=0.3); ax.legend(loc="lower right", fontsize=7.5)

    # D. Pure-Noise Falsification & Boundary Control
    ax = axes[1, 1]
    z_n = ["Shallow (200-600 ms)", "Upper-Mid (600-1000 ms)", "Lower-Mid (1000-1300 ms)", "Deep (1300-1640 ms)"]
    xzn = np.arange(len(z_n))
    for i_m, (sc, m, lbl, col) in enumerate([
        ("S1", "E0_Stationary", "PG-Well E0", "#666666"),
        ("S1", "E4_OneSided", "PG-Well E4-1S", "#0055aa"),
        ("S2", "E0_Stationary", "PG-Stat E0", "#aaaaaa"),
        ("S2", "E4_OneSided", "PG-Stat E4-1S", "#d95f02"),
    ]):
        sub = df_noise[(df_noise.scenario == sc) & (df_noise.model == m)].set_index("zone")
        ax.bar(xzn + (i_m - 1.5) * 0.19, [float(sub.loc[z, "hf_60_100hz_gain"]) for z in z_n], width=0.18, color=col, label=lbl)
    ax.axhline(1.0, color="k", ls="--", lw=1.0, label="1.0× Amplification Limit")
    ax.set_xticks(xzn); ax.set_xticklabels(["200–600", "600–1000", "1000–1300", "1300–1640"])
    ax.set_xlabel("TWT Depth Zone (ms)"); ax.set_ylabel("Pure-Noise 60–100 Hz Gain (< 1.0 = Suppress)")
    ax.set_title("D. Pure-Noise Falsification (Zero Deep Noise Blow-Up)")
    ax.set_ylim(0.0, 1.15); ax.grid(True, axis="y", alpha=0.3); ax.legend(loc="upper right", ncol=2, fontsize=7.1)

    fig.suptitle("Stage 3 Anti-Overfitting Verification — Synthetic Ground Truth, Deep Thin Beds & Pure-Noise Falsification")
    fig.savefig(FIG_DIR / "fig07_synthetic_groundtruth_thinbed_and_noisefalsification.png", dpi=300)
    plt.close(fig)

    print("ALL 7 STAGE 3 300-DPI FIGURES GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
