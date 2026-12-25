"""Generate 7 Conference-Ready (300-DPI) Figures for the AGL Marmousi2 Zero-Shot Benchmark.

All titles, legends, and labels use clean geophysical conference terminology (no internal
stage/code identifiers). All seismic panels in direct comparisons share identical symmetric
color limits with zero independent AGC.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from scipy.signal import welch

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 9.7,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.4,
        "figure.titlesize": 11.4,
        "figure.titleweight": "bold",
        "savefig.dpi": 300,
    }
)

ROOT = Path(__file__).resolve().parents[3]
BASE_DIR = ROOT / "notebooks/stage6_marmousi_benchmark"
OUT_DIR = BASE_DIR / "outputs"
TAB_DIR = BASE_DIR / "tables"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _norm_amp_spec(arr_2ms: np.ndarray, fs: float = 500.0) -> tuple[np.ndarray, np.ndarray]:
    f, p = welch(arr_2ms.astype(np.float64), fs=fs, window="hann", nperseg=min(256, arr_2ms.shape[0]), nfft=512, axis=0)
    a = np.sqrt(np.maximum(np.mean(p, axis=1), 0.0))
    return f, a / (np.max(a) + 1e-30)


def main() -> None:
    zm = np.load(ROOT / "data/marmousi2/processed/marmousi2_twt_2ms_dx25m.npz")
    x_km = zm["x_m"].astype(np.float64) / 1000.0
    t2 = zm["t2_ms"].astype(np.float64)
    z5_km = zm["z5_m"].astype(np.float64) / 1000.0
    vp_z5 = zm["vp_z5"].astype(np.float64)
    rho_z5 = zm["rho_z5"].astype(np.float64)
    R_true = zm["R_true_2ms"].astype(np.float64)

    z1 = np.load(OUT_DIR / "marmousi2_track_m1_primary_12db.npz")
    z2 = np.load(OUT_DIR / "marmousi2_track_m2_prestm.npz")
    df_m1 = pd.read_csv(TAB_DIR / "table1_marmousi2_track_m1_metrics.csv")
    df_m1["wavelet_mode"] = df_m1["wavelet_mode"].fillna("None")
    df_unc = pd.read_csv(TAB_DIR / "table2_marmousi2_uncertainty_calibration.csv")
    df_nz = pd.read_csv(TAB_DIR / "table2b_mask_nonzero_reflector_accuracy.csv")
    df_m2 = pd.read_csv(TAB_DIR / "table4_marmousi2_track_m2_uh_prestm.csv")

    # =========================================================================
    # FIG 01: Marmousi2 Depth Model (Vp, Density) & Converted 2 ms TWT Reflectivity
    # =========================================================================
    fig, axes = plt.subplots(3, 1, figsize=(13.6, 8.8), constrained_layout=True)
    ext_z = [x_km[0], x_km[-1], z5_km[-1], z5_km[0]]
    im0 = axes[0].imshow(vp_z5, cmap="turbo", vmin=1450, vmax=4700, aspect="auto", extent=ext_z)
    axes[0].set_title("A. Marmousi2 P-Wave Velocity Model (Vp, m/s) — Native 1.25 m Resampled to dx = 25 m")
    axes[0].set_ylabel("Depth (km)"); plt.colorbar(im0, ax=axes[0], label="Vp (m/s)", fraction=0.025, pad=0.01)

    im1 = axes[1].imshow(rho_z5, cmap="viridis", vmin=1.0, vmax=2.65, aspect="auto", extent=ext_z)
    axes[1].set_title("B. Marmousi2 Bulk Density Model (ρ, g/cm³)")
    axes[1].set_ylabel("Depth (km)"); plt.colorbar(im1, ax=axes[1], label="ρ (g/cm³)", fraction=0.025, pad=0.01)

    m_t = (t2 >= 580.0) & (t2 <= 2640.0)
    ext_t = [x_km[0], x_km[-1], t2[m_t][-1], t2[m_t][0]]
    im2 = axes[2].imshow(R_true[m_t], cmap="RdBu_r", vmin=-0.06, vmax=0.06, aspect="auto", extent=ext_t)
    # Draw 4 geological evaluation zone boxes
    zone_boxes = [
        (2.0, 1180, 2.2, 370, "Gas Sand", "#ffdd00"),
        (6.0, 1200, 6.0, 850, "Steep Thrust-Fault Core", "#00ff88"),
        (3.5, 1900, 5.0, 680, "High-Vel. Salt Flank", "#00e5ff"),
        (9.0, 1950, 3.5, 600, "Deep Reservoir", "#ff33aa"),
    ]
    for x0, y0, w, h, lbl, col in zone_boxes:
        rect = patches.Rectangle((x0, y0), w, h, lw=1.6, ec=col, fc="none", ls="--")
        axes[2].add_patch(rect)
        axes[2].text(x0 + 0.12, y0 + 85, lbl, color="k", fontsize=7.6, fontweight="bold", bbox=dict(fc=col, ec="none", alpha=0.85, pad=1.2))
    axes[2].set_title("C. Exact Normal-Incidence Reflectivity in Time (2 ms TWT) & Evaluation Zones")
    axes[2].set_xlabel("Lateral Distance (km)"); axes[2].set_ylabel("TWT (ms)")
    plt.colorbar(im2, ax=axes[2], label="Reflectivity R", fraction=0.025, pad=0.01)

    fig.suptitle("External Benchmark Model: AGL Elastic Marmousi2 (Martin et al., 2006) — Exact Depth-to-Time Ground Truth")
    fig.savefig(FIG_DIR / "fig01_marmousi2_model_and_ground_truth.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIG 02: Full-Section Comparison — Piecewise-Q (Q = 70 below 1500 ms, 12 dB SNR)
    # =========================================================================
    fig, axes = plt.subplots(3, 2, figsize=(15.4, 10.2), constrained_layout=True)
    m_disp = (t2 >= 620.0) & (t2 <= 2620.0)
    ext_d = [x_km[0], x_km[-1], t2[m_disp][-1], t2[m_disp][0]]
    S_obs_b = z1["MB_Piecewise_Q70_GainBal_S_obs"]
    S_4c_b = z1["MB_Piecewise_Q70_GainBal_S_4c"]
    S_e0_b = z1["MB_Piecewise_Q70_GainBal_S_e0"]
    S_e4_b = z1["MB_Piecewise_Q70_GainBal_S_e4_1s"]
    S_tgt_b = z1["MB_Piecewise_Q70_GainBal_S_tgt"]
    vlim = 2.6

    panels_f2 = [
        (axes[0, 0], "A. Noisy Input Seismic (32 Hz Ricker, Q = 70 > 1500 ms, 12 dB)", S_obs_b[m_disp], vlim),
        (axes[0, 1], "B. Ground-Truth Broadband Target (Ormsby 6–12–78–96 Hz)", S_tgt_b[m_disp], vlim),
        (axes[1, 0], "C. Pretrained U-Net Baseline (Zero-Shot)", S_4c_b[m_disp], vlim),
        (axes[1, 1], "D. Stationary Physics-Guided Inversion", S_e0_b[m_disp], vlim),
        (axes[2, 0], "E. Hybrid-Q Non-Stationary Inversion (One-Sided)", S_e4_b[m_disp], vlim),
        (axes[2, 1], "F. Difference (Hybrid-Q − Stationary, ×2 Scale)", (S_e4_b - S_e0_b)[m_disp], vlim / 2.0),
    ]
    for ax, ttl, arr, vl in panels_f2:
        im = ax.imshow(arr, cmap="RdBu_r", vmin=-vl, vmax=vl, aspect="auto", extent=ext_d)
        ax.axhline(1500.0, color="lime", ls="--", lw=0.9)
        ax.set_title(ttl); ax.set_ylabel("TWT (ms)")
        plt.colorbar(im, ax=ax, fraction=0.028, pad=0.015)
    axes[2, 0].set_xlabel("Lateral Distance (km)"); axes[2, 1].set_xlabel("Lateral Distance (km)")
    fig.suptitle("Zero-Shot Marmousi2 Full-Section Comparison — Piecewise Viscoacoustic Attenuation (Identical Color Limits)")
    fig.savefig(FIG_DIR / "fig02_marmousi2_full_section_comparison_piecewiseQ.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIG 03: Critical Geological Zooms — Steep Thrust-Fault Core & Deep Reservoir
    # =========================================================================
    fig, axes = plt.subplots(2, 5, figsize=(16.8, 7.6), constrained_layout=True)
    zoom_specs = [
        ("Thrust-Fault Core", (t2 >= 1200.0) & (t2 <= 2050.0), (x_km >= 6.0) & (x_km <= 11.5)),
        ("Deep Reservoir", (t2 >= 1950.0) & (t2 <= 2550.0), (x_km >= 9.0) & (x_km <= 12.5)),
    ]
    for row_i, (zttl, mtz, mxz) in enumerate(zoom_specs):
        ext_z_i = [x_km[mxz][0], x_km[mxz][-1], t2[mtz][-1], t2[mtz][0]]
        cols = [
            (f"{zttl}: Noisy Input", S_obs_b[np.ix_(mtz, mxz)], 2.4),
            (f"{zttl}: Stationary PG", S_e0_b[np.ix_(mtz, mxz)], 2.4),
            (f"{zttl}: Hybrid-Q Non-Stat.", S_e4_b[np.ix_(mtz, mxz)], 2.4),
            (f"{zttl}: True Target", S_tgt_b[np.ix_(mtz, mxz)], 2.4),
            (f"{zttl}: Error (Hybrid-Q − True)", (S_e4_b - S_tgt_b)[np.ix_(mtz, mxz)], 1.4),
        ]
        for col_i, (ttl, arr, vl) in enumerate(cols):
            ax = axes[row_i, col_i]
            im = ax.imshow(arr, cmap="RdBu_r", vmin=-vl, vmax=vl, aspect="auto", extent=ext_z_i)
            ax.set_title(ttl, fontsize=8.8)
            if col_i == 0:
                ax.set_ylabel("TWT (ms)")
            if row_i == 1:
                ax.set_xlabel("Distance (km)")
            plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    fig.suptitle("Marmousi2 Structural Zooms — Steep Fault Preservation & Attenuated Deep Reservoir Recovery (Q = 70)")
    fig.savefig(FIG_DIR / "fig03_marmousi2_geological_zooms_faults_and_reservoir.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIG 04: Pseudo-Well Single-Trace Comparisons (Gas Sand & Deep Reservoir)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.2), constrained_layout=True)
    trace_specs = [
        ("A. Pseudo-Well: Gas-Sand Channel (x = 3.0 km, Stationary Zone)", 3.0, 1180.0, 1540.0),
        ("B. Pseudo-Well: Deep Reservoir (x = 10.75 km, Attenuated Q = 70 Zone)", 10.75, 1980.0, 2500.0),
    ]
    for ax, (ttl, x_loc, t0_z, t1_z) in zip(axes, trace_specs):
        jx = int(np.argmin(np.abs(x_km - x_loc)))
        mt_z = (t2 >= t0_z) & (t2 <= t1_z)
        tz = t2[mt_z]
        ax.plot(S_tgt_b[mt_z, jx], tz, "k-", lw=2.0, label="Ground-Truth Broadband Target")
        ax.plot(S_obs_b[mt_z, jx], tz, color="#aaaaaa", lw=1.1, ls=":", label="Noisy Input Seismic")
        ax.plot(S_4c_b[mt_z, jx], tz, color="#1b9e77", lw=1.3, ls="--", label="Pretrained U-Net Baseline")
        ax.plot(S_e0_b[mt_z, jx], tz, color="#d95f02", lw=1.5, ls="-.", label="Stationary Physics-Guided")
        ax.plot(S_e4_b[mt_z, jx], tz, color="#0055aa", lw=1.7, label="Hybrid-Q Non-Stationary")
        ax.invert_yaxis(); ax.set_ylim(t1_z, t0_z)
        ax.set_xlabel("Normalized Broadband Seismic Amplitude"); ax.set_ylabel("TWT (ms)")
        ax.set_title(ttl); ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right" if x_loc > 5.0 else "lower right", fontsize=7.5)
    fig.suptitle("Single-Trace Pseudo-Well Waveform Comparisons on Marmousi2 (Piecewise Q = 70, 12 dB SNR)")
    fig.savefig(FIG_DIR / "fig04_marmousi2_pseudo_well_traces.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIG 05: Spectra, Band Coherence, 3-Regime Comparison & SNR Robustness
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 8.6), constrained_layout=True)
    m_dp = (t2 >= 1600.0) & (t2 <= 2560.0)

    # A. Deep-zone amplitude spectra (M-B Piecewise Q=70)
    ax = axes[0, 0]
    f0, a_t = _norm_amp_spec(S_tgt_b[m_dp])
    _, a_in = _norm_amp_spec(S_obs_b[m_dp])
    _, a_u = _norm_amp_spec(S_4c_b[m_dp])
    _, a_e0 = _norm_amp_spec(S_e0_b[m_dp])
    _, a_e4 = _norm_amp_spec(S_e4_b[m_dp])
    ax.plot(f0, a_t, "k-", lw=2.0, label="Ground-Truth Target")
    ax.plot(f0, a_in, color="#888888", lw=1.5, ls=":", label="Noisy Input (Q = 70)")
    ax.plot(f0, a_u, color="#1b9e77", lw=1.5, ls="--", label="Pretrained U-Net")
    ax.plot(f0, a_e0, color="#d95f02", lw=1.7, label="Stationary Physics-Guided")
    ax.plot(f0, a_e4, color="#0055aa", lw=1.9, label="Hybrid-Q Non-Stationary")
    ax.set_xlim(0, 115); ax.set_ylim(0, 1.12)
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Normalized Amplitude")
    ax.set_title("A. Deep-Zone (1600–2560 ms) Amplitude Spectra (Q = 70)")
    ax.grid(True, alpha=0.3); ax.legend(loc="upper right", fontsize=7.5)

    # B. Deep-zone frequency-band coherence (M-B, KnownW)
    ax = axes[0, 1]
    sub_b = df_m1[(df_m1.regime == "MB_Piecewise_Q70_GainBal") & (df_m1.snr_db == 12.0) & (df_m1.zone == "Deep_Sub1500")]
    m_list = [
        ("Noisy_Input", "None", "Noisy Input", "#888888"),
        ("Frozen_UNet", "None", "U-Net Prior", "#1b9e77"),
        ("Classical_Sparse_NoPrior", "KnownW", "Sparse (No Prior)", "#7570b3"),
        ("Stationary_PG_E0", "KnownW", "Stationary PG", "#d95f02"),
        ("NonStat_PG_E4_OneSided", "KnownW", "Hybrid-Q Non-Stat.", "#0055aa"),
    ]
    xb = np.arange(3)
    for im_i, (mk, wm, lbl, col) in enumerate(m_list):
        r = sub_b[(sub_b.method == mk) & (sub_b.wavelet_mode == wm)]
        if len(r):
            vals = [float(r["coh_10_35"].iloc[0]), float(r["coh_35_60"].iloc[0]), float(r["coh_60_95"].iloc[0])]
            ax.bar(xb + (im_i - 2) * 0.16, vals, width=0.15, color=col, label=lbl)
    ax.set_xticks(xb); ax.set_xticklabels(["10–35 Hz\n(Low)", "35–60 Hz\n(Mid)", "60–95 Hz\n(High)"])
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_ylabel("Coherence vs. Ground-Truth Target (↑)")
    ax.set_title("B. Deep-Zone Band-by-Band Coherence (Piecewise Q = 70)")
    ax.set_ylim(-0.45, 1.22); ax.grid(True, axis="y", alpha=0.3); ax.legend(loc="upper right", ncol=2, fontsize=6.9)

    # C. Deep Broadband SNR across all 3 regimes (KnownW vs BlindStat)
    ax = axes[1, 0]
    regs = [
        ("MA_Stationary_Qinf", "Stationary\n(Q = ∞)"),
        ("MB_Piecewise_Q70_GainBal", "Piecewise Q=70\n(Gain-Balanced)"),
        ("MC_Uniform_Q65_TrueAmp", "Uniform Q=65\n(True Amp.)"),
    ]
    xr = np.arange(len(regs))
    sub_dp = df_m1[(df_m1.snr_db == 12.0) & (df_m1.zone == "Deep_Sub1500")]
    for im_i, (mk, wm, lbl, col) in enumerate([
        ("Noisy_Input", "None", "Noisy Input", "#999999"),
        ("Frozen_UNet", "None", "U-Net Prior", "#1b9e77"),
        ("Stationary_PG_E0", "KnownW", "Stationary PG (Known)", "#d95f02"),
        ("NonStat_PG_E4_OneSided", "KnownW", "Hybrid-Q 1-Sided (Known)", "#0055aa"),
        ("NonStat_PG_E4_TwoSided", "KnownW", "Hybrid-Q 2-Sided (Known)", "#002266"),
        ("NonStat_PG_E4_OneSided", "BlindStat", "Hybrid-Q 1-Sided (Blind)", "#66aadd"),
    ]):
        vals = [float(sub_dp[(sub_dp.regime == rg) & (sub_dp.method == mk) & (sub_dp.wavelet_mode == wm)]["bb_snr_db"].iloc[0]) for rg, _ in regs]
        ax.bar(xr + (im_i - 2.5) * 0.135, vals, width=0.125, color=col, label=lbl)
    ax.set_xticks(xr); ax.set_xticklabels([l for _, l in regs])
    ax.set_ylabel("Deep Broadband Target SNR (dB, ↑)")
    ax.set_title("C. Deep-Zone Accuracy Across Attenuation Regimes (12 dB)")
    ax.set_ylim(0.0, 9.6); ax.grid(True, axis="y", alpha=0.3); ax.legend(loc="upper right", ncol=2, fontsize=6.8)

    # D. SNR Robustness (M-B Piecewise Q=70, Deep Zone, 6 / 12 / 15 dB)
    ax = axes[1, 1]
    snrs = [6.0, 12.0, 15.0]
    sub_s = df_m1[(df_m1.regime == "MB_Piecewise_Q70_GainBal") & (df_m1.zone == "Deep_Sub1500")]
    for mk, wm, lbl, col, mkr in [
        ("Noisy_Input", "None", "Noisy Input", "#777777", "o"),
        ("Frozen_UNet", "None", "U-Net Prior", "#1b9e77", "s"),
        ("Stationary_PG_E0", "KnownW", "Stationary PG", "#d95f02", "D"),
        ("NonStat_PG_E4_OneSided", "KnownW", "Hybrid-Q Non-Stat.", "#0055aa", "^"),
    ]:
        vals = [float(sub_s[(sub_s.snr_db == s) & (sub_s.method == mk) & (sub_s.wavelet_mode == wm)]["bb_snr_db"].iloc[0]) for s in snrs]
        ax.plot(snrs, vals, marker=mkr, lw=1.9, color=col, label=lbl)
    ax.set_xticks(snrs); ax.set_xlabel("Input Seismic SNR (dB)")
    ax.set_ylabel("Deep Broadband Target SNR (dB, ↑)")
    ax.set_title("D. Noise-Level Robustness (Piecewise Q = 70, Deep Zone)")
    ax.set_ylim(2.4, 6.1); ax.grid(True, alpha=0.3); ax.legend(loc="lower right", fontsize=7.5)

    fig.suptitle("Marmousi2 Quantitative Frequency, Coherence & Noise-Robustness Evaluation (Known vs. Blind Wavelets)")
    fig.savefig(FIG_DIR / "fig05_marmousi2_spectra_coherence_and_snr_scorecard.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIG 06: Uncertainty Calibration vs Actual Ground-Truth Error & Zonal Scorecard
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 8.2), constrained_layout=True)
    m_zu = (t2 >= 1000.0) & (t2 <= 2560.0)
    mx_zu = (x_km >= 5.0) & (x_km <= 13.0)
    ext_zu = [x_km[mx_zu][0], x_km[mx_zu][-1], t2[m_zu][-1], t2[m_zu][0]]
    unc_e4 = z1["MB_Piecewise_Q70_GainBal_R_unc_e4"]
    err_e4 = np.abs(z1["MB_Piecewise_Q70_GainBal_R_e4_1s"] - z1["MB_Piecewise_Q70_GainBal_R_phys"])
    msk_e4 = z1["MB_Piecewise_Q70_GainBal_R_mask_e4"].astype(float)

    im_a = axes[0, 0].imshow(unc_e4[np.ix_(m_zu, mx_zu)], cmap="magma", vmin=0.0, vmax=1.2, aspect="auto", extent=ext_zu)
    u_full_row = df_unc[(df_unc.model == "NonStat_PG_E4_OneSided") & (df_unc.zone == "Full_SubSeafloor")].iloc[0]
    axes[0, 0].set_title(f"A. Predicted 6-Scenario Uncertainty (ρ_Spearman = {u_full_row['spearman_unc_vs_err']:.3f} vs. True Error)")
    axes[0, 0].set_ylabel("TWT (ms)"); plt.colorbar(im_a, ax=axes[0, 0], fraction=0.035, pad=0.015)

    im_b = axes[0, 1].imshow(err_e4[np.ix_(m_zu, mx_zu)], cmap="magma", vmin=0.0, vmax=1.8, aspect="auto", extent=ext_zu)
    axes[0, 1].set_title("B. Actual Pixel-Wise Ground-Truth Error |R_est − R_true|")
    plt.colorbar(im_b, ax=axes[0, 1], fraction=0.035, pad=0.015)

    im_c = axes[1, 0].imshow(msk_e4[np.ix_(m_zu, mx_zu)], cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto", extent=ext_zu)
    nz_full = df_nz[df_nz.zone == "Full_SubSeafloor"].iloc[0]
    axes[1, 0].set_title(
        f"C. Confidence Mask (|R|>1e-4 Sign: {100*nz_full['sign_acc_nz_in_mask']:.1f}% in vs {100*nz_full['sign_acc_nz_out_mask']:.1f}% out; "
        f"|R|>0.01: {100*nz_full['sign_acc_strong_in_mask']:.1f}%)",
        fontsize=8.4,
    )
    axes[1, 0].set_xlabel("Distance (km)"); axes[1, 0].set_ylabel("TWT (ms)")
    plt.colorbar(im_c, ax=axes[1, 0], fraction=0.035, pad=0.015)

    # D. Zonal Broadband Correlation Scorecard (M-B Piecewise Q=70, 12 dB)
    ax = axes[1, 1]
    z_ord = ["Shallow_Layered", "Gas_Sand_Channel", "Steep_Fault_Core", "Salt_HighVel_Flank", "Deep_Reservoir"]
    z_lbl = ["Shallow\nLayered", "Gas-Sand\nChannel", "Steep Fault\nCore", "Salt/Hi-Vel\nFlank", "Deep\nReservoir"]
    xz = np.arange(len(z_ord))
    sub_z = df_m1[(df_m1.regime == "MB_Piecewise_Q70_GainBal") & (df_m1.snr_db == 12.0)]
    for im_i, (mk, wm, lbl, col) in enumerate([
        ("Noisy_Input", "None", "Noisy Input", "#999999"),
        ("Frozen_UNet", "None", "U-Net Prior", "#1b9e77"),
        ("Stationary_PG_E0", "KnownW", "Stationary PG", "#d95f02"),
        ("NonStat_PG_E4_OneSided", "KnownW", "Hybrid-Q Non-Stat.", "#0055aa"),
    ]):
        vals = [float(sub_z[(sub_z.zone == z) & (sub_z.method == mk) & (sub_z.wavelet_mode == wm)]["bb_corr"].iloc[0]) for z in z_ord]
        ax.bar(xz + (im_i - 1.5) * 0.19, vals, width=0.18, color=col, label=lbl)
    ax.set_xticks(xz); ax.set_xticklabels(z_lbl, fontsize=7.8)
    ax.set_ylabel("Broadband Target Correlation r (↑)")
    ax.set_title("D. Performance Across 5 Marmousi2 Geological Zones (Q = 70)")
    ax.set_ylim(0.55, 1.09); ax.grid(True, axis="y", alpha=0.3); ax.legend(loc="upper right", ncol=2, fontsize=7.1)

    fig.suptitle("Marmousi2 Uncertainty Calibration & Geological-Zone Validation (Piecewise Q = 70, 12 dB SNR)")
    fig.savefig(FIG_DIR / "fig06_marmousi2_uncertainty_calibration_and_zones.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIG 07: Official UH 2D Elastic Kirchhoff PreSTM Real-Wave-Equation Stress Test
    # =========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.2), constrained_layout=True)
    xl_km = z2["x_live_m"].astype(np.float64) / 1000.0
    m_p = (t2 >= 720.0) & (t2 <= 2540.0)
    ext_p = [xl_km[0], xl_km[-1], t2[m_p][-1], t2[m_p][0]]
    p_in = z2["S_input"]; p_4c = z2["S_4c"]; p_e0 = z2["Stationary_PG_E0_PseudoWellLSQ"]; p_e4 = z2["NonStat_PG_E4_1S_PseudoWellLSQ"]; p_tg = z2["S_target"]
    # Normalize target visual scale to unit interior RMS for fair comparison
    p_tg_n = p_tg / (np.sqrt(np.mean(p_tg[m_p] ** 2)) + 1e-30)

    for ax, ttl, arr in [
        (axes[0, 0], "A. Official UH 2D Elastic Kirchhoff PreSTM", p_in[m_p]),
        (axes[0, 1], "B. Pretrained U-Net Baseline (Zero-Shot)", p_4c[m_p]),
        (axes[0, 2], "C. Ground-Truth Broadband Target (Ormsby)", p_tg_n[m_p]),
        (axes[1, 0], "D. Stationary PG (1 Pseudo-Well Wavelet)", p_e0[m_p]),
        (axes[1, 1], "E. Hybrid-Q Non-Stat. (1 Pseudo-Well Wavelet)", p_e4[m_p]),
    ]:
        im = ax.imshow(arr, cmap="RdBu_r", vmin=-2.8, vmax=2.8, aspect="auto", extent=ext_p)
        ax.axvline(5.0, color="lime", ls=":", lw=0.9)
        ax.set_title(ttl); ax.set_xlabel("Distance (km)"); ax.set_ylabel("TWT (ms)")
        plt.colorbar(im, ax=ax, fraction=0.035, pad=0.015)

    ax = axes[1, 2]
    fp, ap_in = _norm_amp_spec(p_in[m_p])
    _, ap_e0 = _norm_amp_spec(p_e0[m_p])
    _, ap_e4 = _norm_amp_spec(p_e4[m_p])
    _, ap_tg = _norm_amp_spec(p_tg_n[m_p])
    ax.plot(fp, ap_tg, "k-", lw=1.9, label="Ground-Truth Target")
    ax.plot(fp, ap_in, color="#888888", lw=1.5, ls=":", label="UH Kirchhoff PreSTM")
    ax.plot(fp, ap_e0, color="#d95f02", lw=1.7, label="Stationary PG")
    ax.plot(fp, ap_e4, color="#0055aa", lw=1.6, ls="--", label="Hybrid-Q Non-Stat.")
    ax.set_xlim(0, 115); ax.set_ylim(0, 1.12)
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Normalized Amplitude")
    ax.set_title("F. Elastic PreSTM Spectra (Lossless Q = ∞ Check)")
    ax.grid(True, alpha=0.3); ax.legend(loc="upper right", fontsize=7.4)

    fig.suptitle("Marmousi2 Real-Wave-Equation Stress Test — Official UH 2D Elastic Kirchhoff PreSTM (Zero-Shot)")
    fig.savefig(FIG_DIR / "fig07_marmousi2_uh_kirchhoff_prestm_stress_test.png", dpi=300)
    plt.close(fig)

    print("ALL 7 MARMOUSI2 300-DPI CONFERENCE FIGURES GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
