"""Generate Publication-Quality 300-DPI Figures for the Marmousi2 Resolution Study.

Outputs (strictly isolated under ``notebooks/stage6_marmousi_resolution_study/figures/``):
  - ``full_sections/``: 10 standalone full-section PNGs (5 sections x 2 regimes: Q=inf & Q=70)
  - ``comparisons/``:
      * fig01_acf_fwhm_shallow_mid_deep.png
      * fig02a_thinbed_waveforms_stationary_vs_nonstationary.png
      * fig02b_thinbed_quantitative_scorecard.png
      * fig03_full_comparison_lossless_Qinf.png
      * fig04_full_comparison_piecewise_Q70.png
      * fig05a_side_by_side_4panel_lossless_Qinf.png
      * fig05b_side_by_side_4panel_piecewise_Q70.png
      * fig06_geological_zooms_lossless_Qinf.png
      * fig07_geological_zooms_piecewise_Q70.png
      * fig08a_zooms_reflectivity_comparison_Q70.png
      * fig08b_zooms_single_trace_verification_Q70.png

All seismic panels share identical symmetric color limits (+/- 2.6, RdBu_r, SEG normal
polarity: +R -> positive red peak, zero independent AGC, zero cosmetic smoothing).
All reflectivity panels share identical symmetric color limits (+/- 0.06 dimensionless R).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.titlesize": 9.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 7.9,
        "legend.fontsize": 7.0,
        "figure.titlesize": 11.4,
        "figure.titleweight": "bold",
        "savefig.dpi": 300,
    }
)

ROOT = Path(__file__).resolve().parents[3]
STUDY_DIR = ROOT / "notebooks/stage6_marmousi_resolution_study"
OUT_DIR = STUDY_DIR / "outputs"
NPY_DIR = OUT_DIR / "npy"
TAB_DIR = STUDY_DIR / "tables"
FULL_DIR = STUDY_DIR / "figures/full_sections"
COMP_DIR = STUDY_DIR / "figures/comparisons"
for d in (FULL_DIR, COMP_DIR):
    d.mkdir(parents=True, exist_ok=True)

VLIM_SEIS = 2.6
VLIM_REFL = 0.06

ZOOM_SPECS = [
    ("Thinly Layered East Flank", 12.8, 15.8, 780.0, 1280.0, "#ffdd00"),
    ("Fault Boundaries Core", 7.0, 10.8, 1200.0, 1920.0, "#00ff88"),
    ("Deep Attenuated Reservoir", 9.5, 12.6, 1960.0, 2520.0, "#ff33aa"),
    ("Deep Thin-Bed Salt Flank", 4.2, 7.8, 1920.0, 2520.0, "#00e5ff"),
]


def _save_standalone_section(
    path: Path,
    arr: np.ndarray,
    x_km: np.ndarray,
    t2: np.ndarray,
    title: str,
    vlim: float,
    cbar_label: str,
    onset_ms: float | None = None,
    draw_boxes: bool = False,
) -> None:
    mt = (t2 >= 580.0) & (t2 <= 2640.0)
    ext = [x_km[0], x_km[-1], t2[mt][-1], t2[mt][0]]
    fig, ax = plt.subplots(1, 1, figsize=(12.6, 5.0), constrained_layout=True)
    im = ax.imshow(arr[mt], cmap="RdBu_r", vmin=-vlim, vmax=vlim, aspect="auto", extent=ext, interpolation="nearest")
    if onset_ms is not None:
        ax.axhline(onset_ms, color="lime", ls="--", lw=1.0, label=f"Q onset ({int(onset_ms)} ms)")
        ax.legend(loc="upper right", fontsize=7.6)
    if draw_boxes:
        for lbl, x0, x1, y0, y1, col in ZOOM_SPECS:
            ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, lw=1.4, ec=col, fc="none", ls="--"))
            ax.text(x0 + 0.10, y0 + 75, lbl, color="k", fontsize=6.6, fontweight="bold", bbox=dict(fc=col, ec="none", alpha=0.85, pad=1.0))
    ax.set_title(title, fontsize=10.8)
    ax.set_xlabel("Lateral Distance (km)")
    ax.set_ylabel("Two-Way Time (ms)")
    plt.colorbar(im, ax=ax, label=cbar_label, fraction=0.024, pad=0.012)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> None:
    x_km = np.load(NPY_DIR / "x_m.npy").astype(np.float64) / 1000.0
    t2 = np.load(NPY_DIR / "t2_ms.npy").astype(np.float64)
    R_dim = np.load(NPY_DIR / "marmousi2_R_true_dimensionless.npy").astype(np.float64)
    sf = json.loads((OUT_DIR / "scale_factors.json").read_text())

    data = {}
    for tag, rg in [("MA_lossless_Qinf", "MA_Stationary_Qinf"), ("MB_piecewise_Q70", "MB_Piecewise_Q70_GainBal")]:
        data[tag] = {
            "S_obs": np.load(NPY_DIR / f"{tag}_S_obs_noisy.npy").astype(np.float64),
            "S_tgt": np.load(NPY_DIR / f"{tag}_S_target_broadband.npy").astype(np.float64),
            "S_4c": np.load(NPY_DIR / f"{tag}_S_unet_frozen.npy").astype(np.float64),
            "S_e0": np.load(NPY_DIR / f"{tag}_S_stationary_pg.npy").astype(np.float64),
            "S_e4": np.load(NPY_DIR / f"{tag}_S_hybrid_q.npy").astype(np.float64),
            "R_4c": np.load(NPY_DIR / f"{tag}_R_unet_frozen_dim.npy").astype(np.float64),
            "R_e0": np.load(NPY_DIR / f"{tag}_R_stationary_pg_dim.npy").astype(np.float64),
            "R_e4": np.load(NPY_DIR / f"{tag}_R_hybrid_q_dim.npy").astype(np.float64),
            "sf": sf[rg],
        }

    # =========================================================================
    # 1. 10 STANDALONE FULL-SECTION PNGs (5 x 2 regimes)
    # =========================================================================
    for prefix, tag, rlbl, onset in [
        ("A_lossless_Qinf", "MA_lossless_Qinf", "Lossless Marmousi2 (Q = ∞, 32 Hz Ricker, 12 dB SNR)", None),
        ("B_piecewise_Q70", "MB_piecewise_Q70", "Piecewise Attenuated Marmousi2 (Q = 70 > 1500 ms, 12 dB SNR)", 1500.0),
    ]:
        d = data[tag]
        _save_standalone_section(
            FULL_DIR / f"{prefix}_01_ground_truth_reflectivity.png",
            R_dim, x_km, t2,
            f"Exact Ground-Truth Reflectivity (Noise-Free) — Marmousi2 Reference Grid (Clip ±{VLIM_REFL})",
            VLIM_REFL, "Reflectivity R (dimensionless)", onset_ms=onset, draw_boxes=(prefix.startswith("A")),
        )
        _save_standalone_section(
            FULL_DIR / f"{prefix}_02_original_noisy_seismic.png",
            d["S_obs"], x_km, t2,
            f"Original Noisy Seismic — {rlbl} (Clip ±{VLIM_SEIS})",
            VLIM_SEIS, "Normalized Seismic Amplitude", onset_ms=onset,
        )
        _save_standalone_section(
            FULL_DIR / f"{prefix}_03_frozen_unet_output.png",
            d["S_4c"], x_km, t2,
            f"Frozen U-Net Enhanced Seismic (Zero-Shot) — {rlbl} (Clip ±{VLIM_SEIS})",
            VLIM_SEIS, "Normalized Seismic Amplitude", onset_ms=onset,
        )
        _save_standalone_section(
            FULL_DIR / f"{prefix}_04_stationary_pg_enhanced.png",
            d["S_e0"], x_km, t2,
            f"Stationary PG Enhanced Seismic — {rlbl} (Clip ±{VLIM_SEIS})",
            VLIM_SEIS, "Normalized Seismic Amplitude", onset_ms=onset,
        )
        _save_standalone_section(
            FULL_DIR / f"{prefix}_05_hybrid_q_enhanced.png",
            d["S_e4"], x_km, t2,
            f"Hybrid-Q Non-Stationary Enhanced Seismic — {rlbl} (Clip ±{VLIM_SEIS})",
            VLIM_SEIS, "Normalized Seismic Amplitude", onset_ms=onset,
        )

    # =========================================================================
    # 2. FIG 01: ACF FWHM Analysis (Shallow / Middle / Deep, Seismic & Refl.)
    # =========================================================================
    df_acf = pd.read_csv(TAB_DIR / "table1_acf_fwhm_analysis.csv")
    za = np.load(OUT_DIR / "acf_curves_shallow_mid_deep.npz")
    lags = za["lags_ms"].astype(np.float64)

    fig, axes = plt.subplots(3, 3, figsize=(16.0, 10.2), constrained_layout=True)
    win_list = [
        ("Shallow_680_1200ms", "Shallow (680–1200 ms, Stationary)"),
        ("Middle_1200_1700ms", "Middle (1200–1700 ms, Onset Zone)"),
        ("Deep_1750_2560ms", "Deep (1750–2560 ms, Q = 70 Zone)"),
    ]
    seis_styles = [
        ("Original_Noisy_Seismic", "Noisy Input", "#777777", ":", 1.5),
        ("NoiseFree_Input_Seismic", "Clean Input", "#bbbbbb", "--", 1.3),
        ("Frozen_UNet", "Frozen U-Net", "#1b9e77", "--", 1.5),
        ("Stationary_PG", "Stationary PG", "#d95f02", "-.", 1.6),
        ("Hybrid_Q", "Hybrid-Q", "#0055aa", "-", 1.9),
        ("Broadband_Target_Ormsby", "Broadband Target", "#111111", "-", 1.6),
    ]
    refl_styles = [
        ("Frozen_UNet", "Frozen U-Net (R)", "#1b9e77", "--", 1.5),
        ("Stationary_PG", "Stationary PG (R)", "#d95f02", "-.", 1.6),
        ("Hybrid_Q", "Hybrid-Q (R)", "#0055aa", "-", 1.9),
        ("Ground_Truth_Reflectivity", "Ground Truth (R)", "#111111", "-", 1.6),
    ]
    for ri, (wk, wlbl) in enumerate(win_list):
        # Col 0: Seismic ACF (Q=70)
        ax0 = axes[ri, 0]
        for mk, lbl, col, ls, lw in seis_styles:
            c = za[f"MB_Piecewise_Q70_GainBal__{wk}__seismic__{mk}"]
            fw = float(df_acf[(df_acf.regime == "MB_Piecewise_Q70_GainBal") & (df_acf.window == wk) & (df_acf.domain == "seismic") & (df_acf.method == mk)]["acf_fwhm_all_ms"].iloc[0])
            ax0.plot(lags, c, color=col, ls=ls, lw=lw, label=f"{lbl} ({fw:.1f} ms)")
        ax0.axhline(0.5, color="k", ls=":", lw=0.7, alpha=0.6)
        ax0.set_xlim(-40, 40); ax0.set_ylim(-0.65, 1.08)
        ax0.set_title(f"{wlbl} — Seismic ACF (Q = 70)")
        ax0.set_ylabel("Normalized ACF"); ax0.grid(True, alpha=0.28)
        ax0.legend(loc="upper right", fontsize=6.4)
        if ri == 2:
            ax0.set_xlabel("Lag (ms)")

        # Col 1: Reflectivity ACF (Q=70)
        ax1 = axes[ri, 1]
        for mk, lbl, col, ls, lw in refl_styles:
            c = za[f"MB_Piecewise_Q70_GainBal__{wk}__reflectivity__{mk}"]
            fw = float(df_acf[(df_acf.regime == "MB_Piecewise_Q70_GainBal") & (df_acf.window == wk) & (df_acf.domain == "reflectivity") & (df_acf.method == mk)]["acf_fwhm_all_ms"].iloc[0])
            ax1.plot(lags, c, color=col, ls=ls, lw=lw, label=f"{lbl} ({fw:.1f} ms)")
        ax1.axhline(0.5, color="k", ls=":", lw=0.7, alpha=0.6)
        ax1.set_xlim(-24, 24); ax1.set_ylim(-0.35, 1.08)
        ax1.set_title(f"{wlbl} — Reflectivity ACF (Q = 70)")
        ax1.grid(True, alpha=0.28); ax1.legend(loc="upper right", fontsize=6.6)
        if ri == 2:
            ax1.set_xlabel("Lag (ms)")

        # Col 2: Seismic FWHM comparison Q=inf vs Q=70
        ax2 = axes[ri, 2]
        m_ord = [
            ("NoiseFree_Input_Seismic", "Clean\nInput"),
            ("Original_Noisy_Seismic", "Noisy\nInput"),
            ("Frozen_UNet", "Frozen\nU-Net"),
            ("Stationary_PG", "Stat.\nPG"),
            ("Hybrid_Q", "Hybrid-\nQ"),
            ("Broadband_Target_Ormsby", "Target\nOrmsby"),
        ]
        xb = np.arange(len(m_ord))
        va = [float(df_acf[(df_acf.regime == "MA_Stationary_Qinf") & (df_acf.window == wk) & (df_acf.domain == "seismic") & (df_acf.method == mk)]["acf_fwhm_all_ms"].iloc[0]) for mk, _ in m_ord]
        vb = [float(df_acf[(df_acf.regime == "MB_Piecewise_Q70_GainBal") & (df_acf.window == wk) & (df_acf.domain == "seismic") & (df_acf.method == mk)]["acf_fwhm_all_ms"].iloc[0]) for mk, _ in m_ord]
        b1 = ax2.bar(xb - 0.19, va, width=0.36, color="#66aadd", label="Lossless (Q = ∞)")
        b2 = ax2.bar(xb + 0.19, vb, width=0.36, color="#004488", label="Piecewise (Q = 70)")
        ax2.axhline(2.0, color="#cc3311", ls="--", lw=0.9, label="2 ms grid floor")
        for bar in (*b1, *b2):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.25, f"{h:.1f}", ha="center", va="bottom", fontsize=6.1)
        ax2.set_xticks(xb); ax2.set_xticklabels([l for _, l in m_ord], fontsize=7.2)
        ax2.set_ylabel("ACF FWHM (ms, ↓ narrower)")
        ax2.set_ylim(0, max(max(va), max(vb)) + 3.2)
        ax2.set_title(f"{wlbl} — Seismic FWHM Summary")
        ax2.grid(True, axis="y", alpha=0.28)
        if ri == 0:
            ax2.legend(loc="upper right", fontsize=6.6)

    fig.suptitle("Autocorrelation Function (ACF) & Central-Lobe FWHM Analysis Across Depth Windows (Marmousi2, 12 dB SNR)")
    fig.savefig(COMP_DIR / "fig01_acf_fwhm_shallow_mid_deep.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # 3. FIG 02a & FIG 02b: Controlled Thin-Bed Resolution Experiment
    # =========================================================================
    zt = np.load(OUT_DIR / "thinbed_controlled_results.npz")
    df_tb = pd.read_csv(TAB_DIR / "table2_thinbed_detailed_metrics.csv")

    fig, axes = plt.subplots(4, 4, figsize=(16.4, 10.6), constrained_layout=True)
    row_specs = [
        ("Stationary_Qinf", "opp_equal", "seismic", "Stationary (Q = ∞), Opp. Pol. (+, −), Seismic"),
        ("NonStat_Q70_Deep", "opp_equal", "seismic", "Non-Stat. (Q = 70), Opp. Pol. (+, −), Seismic"),
        ("NonStat_Q70_Deep", "same_equal", "seismic", "Non-Stat. (Q = 70), Same Pol. (+, +), Seismic"),
        ("NonStat_Q70_Deep", "opp_equal", "reflectivity", "Non-Stat. (Q = 70), Opp. Pol. (+, −), Reflectivity"),
    ]
    for ri, (rg, bt, dom, rlbl) in enumerate(row_specs):
        for ci, sep in enumerate([20, 12, 8, 4]):
            ax = axes[ri, ci]
            kp = f"{rg}__{bt}__sep{sep}__12db"
            tt = zt[f"{kp}__t"]
            ax.axvline(-sep / 2.0, color="#666666", ls=":", lw=0.9)
            ax.axvline(+sep / 2.0, color="#666666", ls=":", lw=0.9)
            if dom == "seismic":
                ax.plot(tt, zt[f"{kp}__S_tgt"], "k-", lw=1.7, label="Broadband Target")
                ax.plot(tt, zt[f"{kp}__S_obs"], color="#888888", ls=":", lw=1.2, label="Noisy Input")
                ax.plot(tt, zt[f"{kp}__S_4c"], color="#1b9e77", ls="--", lw=1.2, label="Frozen U-Net")
                ax.plot(tt, zt[f"{kp}__S_e0"], color="#d95f02", ls="-.", lw=1.4, label="Stationary PG")
                ax.plot(tt, zt[f"{kp}__S_e4"], color="#0055aa", lw=1.7, label="Hybrid-Q")
            else:
                ax.stem(tt, zt[f"{kp}__R_true"], linefmt="k-", markerfmt="ko", basefmt=" ", label="True Reflectivity")
                ax.plot(tt, zt[f"{kp}__R_4c"], color="#1b9e77", ls="--", lw=1.2, label="Frozen U-Net (R)")
                ax.plot(tt, zt[f"{kp}__R_e0"], color="#d95f02", ls="-.", lw=1.4, label="Stationary PG (R)")
                ax.plot(tt, zt[f"{kp}__R_e4"], color="#0055aa", lw=1.7, label="Hybrid-Q (R)")
            ax.set_xlim(-34, 34); ax.grid(True, alpha=0.25)
            ax.set_title(f"Sep. = {sep} ms" + (f" ({rlbl.split(',')[0]})" if ci == 0 else ""), fontsize=8.6)
            if ci == 0:
                ax.set_ylabel(rlbl.split(", ", 1)[1], fontsize=7.6)
            if ri == 3:
                ax.set_xlabel("Relative Time Δt (ms)")
            if ci == 3 and ri in (0, 3):
                ax.legend(loc="upper right", fontsize=6.1)
    fig.suptitle("Controlled Thin-Bed Doublet Waveforms (Mean of 16 Interior Traces, 12 dB Local SNR, 4 ms → 2 ms)")
    fig.savefig(COMP_DIR / "fig02a_thinbed_waveforms_stationary_vs_nonstationary.png", dpi=300)
    plt.close(fig)

    # Fig 02b: Quantitative 5-metric thin-bed scorecard (12 dB, NonStat Q=70, Seismic domain)
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.2), constrained_layout=True)
    snr_num = pd.to_numeric(df_tb["snr_db"], errors="coerce")
    sub = df_tb[(df_tb.regime == "NonStat_Q70_Deep") & (snr_num == 12.0) & (df_tb.domain == "seismic") & (df_tb.bed_type == "opp_equal")]
    sub_sp = df_tb[(df_tb.regime == "NonStat_Q70_Deep") & (snr_num == 12.0) & (df_tb.domain == "seismic") & (df_tb.bed_type == "same_equal")]
    m_tb = [
        ("Original_Noisy_Seismic", "Noisy Input", "#888888"),
        ("Frozen_UNet", "Frozen U-Net", "#1b9e77"),
        ("Stationary_PG", "Stationary PG", "#d95f02"),
        ("Hybrid_Q", "Hybrid-Q", "#0055aa"),
        ("Broadband_Target_Ormsby", "Target Ormsby", "#111111"),
    ]
    seps_plot = [4, 8, 12, 20]
    xs = np.arange(len(seps_plot))

    # A. Resolved % (Opp pol vs Same pol on Q=70 12 dB — show Opp pol)
    for mi, (mk, lbl, col) in enumerate(m_tb):
        vals = [100.0 * float(sub[(sub.method == mk) & (sub.sep_ms == s)]["resolved_frac"].iloc[0]) for s in seps_plot]
        axes[0, 0].bar(xs + (mi - 2) * 0.16, vals, width=0.15, color=col, label=lbl)
    axes[0, 0].axhline(50.0, color="k", ls=":", lw=0.8)
    axes[0, 0].set_xticks(xs); axes[0, 0].set_xticklabels([f"{s} ms" for s in seps_plot])
    axes[0, 0].set_ylabel("Resolved Traces (%)"); axes[0, 0].set_ylim(0, 122)
    axes[0, 0].set_title("A. Opposite-Polarity (+, −) Resolution Rate (Q = 70, 12 dB)")
    axes[0, 0].grid(True, axis="y", alpha=0.28); axes[0, 0].legend(loc="upper left", ncol=2, fontsize=6.6)

    # B. Resolved % Same-Polarity (Q=70 12 dB)
    for mi, (mk, lbl, col) in enumerate(m_tb):
        vals = [100.0 * float(sub_sp[(sub_sp.method == mk) & (sub_sp.sep_ms == s)]["resolved_frac"].iloc[0]) for s in seps_plot]
        axes[0, 1].bar(xs + (mi - 2) * 0.16, vals, width=0.15, color=col, label=lbl)
    axes[0, 1].axhline(50.0, color="k", ls=":", lw=0.8)
    axes[0, 1].set_xticks(xs); axes[0, 1].set_xticklabels([f"{s} ms" for s in seps_plot])
    axes[0, 1].set_ylabel("Resolved Traces (%) — Rayleigh < 0.81"); axes[0, 1].set_ylim(0, 122)
    axes[0, 1].set_title("B. Same-Polarity (+, +) Resolution Rate (Q = 70, 12 dB)")
    axes[0, 1].grid(True, axis="y", alpha=0.28)

    # C. Position Error (ms) — Opp Pol (Q=70, 12 dB)
    for mi, (mk, lbl, col) in enumerate(m_tb[:4]):
        vals = [float(sub[(sub.method == mk) & (sub.sep_ms == s)]["pos_err_all_ms"].iloc[0]) for s in seps_plot]
        axes[1, 0].bar(xs + (mi - 1.5) * 0.19, vals, width=0.18, color=col, label=lbl)
    axes[1, 0].set_xticks(xs); axes[1, 0].set_xticklabels([f"{s} ms" for s in seps_plot])
    axes[1, 0].set_ylabel("Mean Position Error (ms, ↓ better)")
    axes[1, 0].set_title("C. Reflector Localization Error — Opp. Pol. (Q = 70, 12 dB)")
    axes[1, 0].grid(True, axis="y", alpha=0.28); axes[1, 0].legend(loc="upper right", fontsize=6.8)

    # D. Amplitude Recovery Ratio (Opp Pol, Q=70, 12 dB) — mean recovered / true target
    for mi, (mk, lbl, col) in enumerate(m_tb[:4]):
        vals = [float(sub[(sub.method == mk) & (sub.sep_ms == s)]["amp_mean_recovery"].fillna(0.0).iloc[0]) for s in seps_plot]
        axes[1, 1].bar(xs + (mi - 1.5) * 0.19, vals, width=0.18, color=col, label=lbl)
    axes[1, 1].axhline(1.0, color="k", ls="--", lw=0.9, label="Ideal (1.0)")
    axes[1, 1].set_xticks(xs); axes[1, 1].set_xticklabels([f"{s} ms" for s in seps_plot])
    axes[1, 1].set_ylabel("Amplitude Recovery Ratio (0 = unresolved)")
    axes[1, 1].set_title("D. Amplitude Recovery vs. Broadband Target (Q = 70, 12 dB)")
    axes[1, 1].grid(True, axis="y", alpha=0.28); axes[1, 1].legend(loc="upper left", fontsize=6.6)

    fig.suptitle("Controlled Thin-Bed Quantitative Scorecard (Deep Attenuated Q = 70, 12 dB Local SNR, Seismic Domain)")
    fig.savefig(COMP_DIR / "fig02b_thinbed_quantitative_scorecard.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # 4. FIG 03 & FIG 04: Full 6-Panel Comparisons (Q=inf & Q=70)
    # =========================================================================
    mt = (t2 >= 580.0) & (t2 <= 2640.0)
    ext = [x_km[0], x_km[-1], t2[mt][-1], t2[mt][0]]
    for fname, tag, title_top, onset in [
        ("fig03_full_comparison_lossless_Qinf.png", "MA_lossless_Qinf", "Lossless Marmousi2 (Q = ∞, 32 Hz Ricker, 12 dB SNR) — Full-Section Comparison", None),
        ("fig04_full_comparison_piecewise_Q70.png", "MB_piecewise_Q70", "Piecewise Attenuated Marmousi2 (Q = 70 > 1500 ms, 12 dB SNR) — Full-Section Comparison", 1500.0),
    ]:
        d = data[tag]
        fig, axes = plt.subplots(3, 2, figsize=(15.6, 10.2), constrained_layout=True)
        panels = [
            (axes[0, 0], f"A. Ground-Truth Reflectivity (clip ±{VLIM_REFL})", R_dim[mt], VLIM_REFL, "R"),
            (axes[0, 1], f"B. Original Noisy Seismic (clip ±{VLIM_SEIS})", d["S_obs"][mt], VLIM_SEIS, "Amp."),
            (axes[1, 0], f"C. Frozen U-Net Enhanced Seismic (clip ±{VLIM_SEIS})", d["S_4c"][mt], VLIM_SEIS, "Amp."),
            (axes[1, 1], f"D. Broadband Target (Ormsby 6–12–78–96 Hz, clip ±{VLIM_SEIS})", d["S_tgt"][mt], VLIM_SEIS, "Amp."),
            (axes[2, 0], f"E. Stationary PG Enhanced Seismic (clip ±{VLIM_SEIS})", d["S_e0"][mt], VLIM_SEIS, "Amp."),
            (axes[2, 1], f"F. Hybrid-Q Non-Stationary Enhanced Seismic (clip ±{VLIM_SEIS})", d["S_e4"][mt], VLIM_SEIS, "Amp."),
        ]
        for ax, ttl, arr, vl, clbl in panels:
            im = ax.imshow(arr, cmap="RdBu_r", vmin=-vl, vmax=vl, aspect="auto", extent=ext, interpolation="nearest")
            if onset is not None:
                ax.axhline(onset, color="lime", ls="--", lw=0.9)
            ax.set_title(ttl); ax.set_ylabel("TWT (ms)")
            plt.colorbar(im, ax=ax, label=clbl, fraction=0.028, pad=0.014)
        axes[2, 0].set_xlabel("Lateral Distance (km)"); axes[2, 1].set_xlabel("Lateral Distance (km)")
        fig.suptitle(title_top)
        fig.savefig(COMP_DIR / fname, dpi=300)
        plt.close(fig)

    # =========================================================================
    # 5. FIG 05a & FIG 05b: Dedicated 4-Panel Side-by-Side (R_true | Input | Stat PG | Hybrid-Q)
    # =========================================================================
    for fname, tag, title_top, onset in [
        ("fig05a_side_by_side_4panel_lossless_Qinf.png", "MA_lossless_Qinf", "Side-by-Side Comparison — Lossless Marmousi2 (Q = ∞, 12 dB SNR)", None),
        ("fig05b_side_by_side_4panel_piecewise_Q70.png", "MB_piecewise_Q70", "Side-by-Side Comparison — Piecewise Attenuated Marmousi2 (Q = 70 > 1500 ms, 12 dB SNR)", 1500.0),
    ]:
        d = data[tag]
        fig, axes = plt.subplots(1, 4, figsize=(19.2, 5.2), sharey=True, constrained_layout=True)
        items = [
            (f"A. Ground-Truth Reflectivity\n(clip ±{VLIM_REFL})", R_dim[mt], VLIM_REFL),
            (f"B. Original Noisy Seismic\n(clip ±{VLIM_SEIS})", d["S_obs"][mt], VLIM_SEIS),
            (f"C. Stationary PG Enhanced\n(clip ±{VLIM_SEIS})", d["S_e0"][mt], VLIM_SEIS),
            (f"D. Hybrid-Q Non-Stationary\n(clip ±{VLIM_SEIS})", d["S_e4"][mt], VLIM_SEIS),
        ]
        ims = []
        for i, (ax, (ttl, arr, vl)) in enumerate(zip(axes, items)):
            im = ax.imshow(arr, cmap="RdBu_r", vmin=-vl, vmax=vl, aspect="auto", extent=ext, interpolation="nearest")
            ims.append(im)
            if onset is not None:
                ax.axhline(onset, color="lime", ls="--", lw=0.9)
            ax.set_title(ttl, fontsize=9.2); ax.set_xlabel("Distance (km)")
            if i == 0:
                ax.set_ylabel("Two-Way Time (ms)")
        fig.colorbar(ims[0], ax=axes[0], orientation="horizontal", label="Reflectivity R", fraction=0.055, pad=0.06, aspect=28)
        fig.colorbar(ims[1], ax=axes[1:], orientation="horizontal", label="Normalized Seismic Amplitude (Shared Scale, Zero AGC)", fraction=0.055, pad=0.06, aspect=65)
        fig.suptitle(title_top)
        fig.savefig(COMP_DIR / fname, dpi=300)
        plt.close(fig)

    # =========================================================================
    # 6. FIG 06 & FIG 07: 4-Region Geological Zooms (Q=inf & Q=70)
    # =========================================================================
    for fname, tag, title_top in [
        ("fig06_geological_zooms_lossless_Qinf.png", "MA_lossless_Qinf", "Marmousi2 Geological Zooms — Lossless (Q = ∞, 12 dB SNR)"),
        ("fig07_geological_zooms_piecewise_Q70.png", "MB_piecewise_Q70", "Marmousi2 Geological Zooms — Piecewise Attenuated (Q = 70 > 1500 ms, 12 dB SNR)"),
    ]:
        d = data[tag]
        fig, axes = plt.subplots(4, 5, figsize=(17.2, 12.6), constrained_layout=True)
        for ri, (zlbl, x0, x1, y0, y1, _) in enumerate(ZOOM_SPECS):
            mtz = (t2 >= y0) & (t2 <= y1)
            mxz = (x_km >= x0) & (x_km <= x1)
            extz = [x_km[mxz][0], x_km[mxz][-1], t2[mtz][-1], t2[mtz][0]]
            cols = [
                ("Original Noisy Seismic", d["S_obs"], VLIM_SEIS),
                ("Frozen U-Net", d["S_4c"], VLIM_SEIS),
                ("Stationary PG", d["S_e0"], VLIM_SEIS),
                ("Hybrid-Q Non-Stat.", d["S_e4"], VLIM_SEIS),
                ("Ground-Truth Refl. (R)", R_dim, VLIM_REFL),
            ]
            for ci, (clbl, arr, vl) in enumerate(cols):
                ax = axes[ri, ci]
                im = ax.imshow(arr[np.ix_(mtz, mxz)], cmap="RdBu_r", vmin=-vl, vmax=vl, aspect="auto", extent=extz, interpolation="nearest")
                if ri == 0:
                    ax.set_title(clbl, fontsize=9.1)
                if ci == 0:
                    zl_disp = zlbl.replace("Deep Attenuated Reservoir", "Deep Reservoir") if tag == "MA_lossless_Qinf" else zlbl
                    ax.set_ylabel(f"{zl_disp}\nTWT (ms)", fontsize=8.0, fontweight="bold")
                if ri == 3:
                    ax.set_xlabel("Distance (km)")
                plt.colorbar(im, ax=ax, fraction=0.045, pad=0.018)
        fig.suptitle(f"{title_top} (Seismic Clip ±{VLIM_SEIS}; Reflectivity Clip ±{VLIM_REFL})")
        fig.savefig(COMP_DIR / fname, dpi=300)
        plt.close(fig)

    # =========================================================================
    # 7. FIG 08a & FIG 08b: Reflectivity-Domain Zooms & Single-Trace Verification (Q=70)
    # =========================================================================
    db = data["MB_piecewise_Q70"]
    fig, axes = plt.subplots(3, 4, figsize=(16.4, 9.6), constrained_layout=True)
    for ri, (zlbl, x0, x1, y0, y1, _) in enumerate(ZOOM_SPECS[:3]):
        mtz = (t2 >= y0) & (t2 <= y1)
        mxz = (x_km >= x0) & (x_km <= x1)
        extz = [x_km[mxz][0], x_km[mxz][-1], t2[mtz][-1], t2[mtz][0]]
        for ci, (clbl, arr) in enumerate([
            ("Frozen U-Net (R_est)", db["R_4c"]),
            ("Stationary PG (R_est)", db["R_e0"]),
            ("Hybrid-Q (R_est)", db["R_e4"]),
            ("Ground Truth (R_true)", R_dim),
        ]):
            ax = axes[ri, ci]
            im = ax.imshow(arr[np.ix_(mtz, mxz)], cmap="RdBu_r", vmin=-VLIM_REFL, vmax=VLIM_REFL, aspect="auto", extent=extz, interpolation="nearest")
            if ri == 0:
                ax.set_title(clbl, fontsize=9.1)
            if ci == 0:
                ax.set_ylabel(f"{zlbl}\nTWT (ms)", fontsize=8.0, fontweight="bold")
            if ri == 2:
                ax.set_xlabel("Distance (km)")
            plt.colorbar(im, ax=ax, fraction=0.045, pad=0.018)
    fig.suptitle(f"Reflectivity-Domain Comparison Inside Marmousi2 Zooms (Q = 70, 12 dB; Dimensionless R, Clip ±{VLIM_REFL})")
    fig.savefig(COMP_DIR / "fig08a_zooms_reflectivity_comparison_Q70.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 6.4), constrained_layout=True)
    traces = [
        ("A. Thinly Layered East Flank\n(x = 14.25 km, Stationary Zone)", 14.25, 860.0, 1220.0, "lower right"),
        ("B. Fault Boundaries Core\n(x = 8.75 km, Across Q Onset)", 8.75, 1350.0, 1780.0, "upper right"),
        ("C. Deep Attenuated Reservoir\n(x = 11.25 km, Q = 70 Zone)", 11.25, 2020.0, 2460.0, "upper left"),
    ]
    for ax, (ttl, xl, y0, y1, lloc) in zip(axes, traces):
        jx = int(np.argmin(np.abs(x_km - xl)))
        mtz = (t2 >= y0) & (t2 <= y1)
        tz = t2[mtz]
        # Scale R_dim visually by 40x ONLY for spike-location overlay ticks (clearly noted in label)
        ax.plot(R_dim[mtz, jx] * 40.0, tz, color="#cc2244", lw=0.9, alpha=0.55, label="True R (×40 spike ref.)")
        ax.plot(db["S_tgt"][mtz, jx], tz, "k-", lw=1.7, label="Broadband Target")
        ax.plot(db["S_obs"][mtz, jx], tz, color="#888888", ls=":", lw=1.1, label="Noisy Input")
        ax.plot(db["S_e0"][mtz, jx], tz, color="#d95f02", ls="-.", lw=1.4, label="Stationary PG")
        ax.plot(db["S_e4"][mtz, jx], tz, color="#0055aa", lw=1.6, label="Hybrid-Q")
        ax.invert_yaxis(); ax.set_ylim(y1, y0)
        ax.set_xlabel("Normalized Seismic Amplitude")
        ax.set_title(ttl, fontsize=8.9); ax.grid(True, alpha=0.28)
        ax.legend(loc=lloc, fontsize=6.4)
    axes[0].set_ylabel("Two-Way Time (ms)")
    fig.suptitle("Single-Trace Spike-by-Spike Reflector Recovery Verification (Piecewise Q = 70, 12 dB SNR)")
    fig.savefig(COMP_DIR / "fig08b_zooms_single_trace_verification_Q70.png", dpi=300)
    plt.close(fig)

    print(f"GENERATED {len(list(FULL_DIR.glob('*.png')))} FULL-SECTION + {len(list(COMP_DIR.glob('*.png')))} COMPARISON 300-DPI PNGs.")


if __name__ == "__main__":
    main()
