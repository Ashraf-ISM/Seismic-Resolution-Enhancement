"""Stage 5: Publication-quality visualization suite (300 DPI).

Generates:
  1. Per-scenario 8-panel diagnostic figures for Baseline 4C and every one of the 7 scenarios.
  2. Master comparison figure: Original | Baseline 4C | S1 | S2 | S3 (-30/+30) | S4 (-30/+30) | S5
     across two representative geological intervals with IDENTICAL color limits & display convention.
  3. 4-well geological validation figure (GR, PHIE, AI, markers, well synthetic, Original, 4C, S1, S2, S5).
  4. Controlled synthetic thin-bed wedge benchmark figure (opposite-polarity & same-polarity).
  5. Cross-scenario uncertainty, phase/spectral sensitivity, and robustness summary figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

try:
    from scripts.wavelet_scenarios import WaveletScenario
except ImportError:
    from wavelet_scenarios import WaveletScenario


def set_pub_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.8,
            "axes.grid": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def _plot_wiggle(ax, t_ms, tr, x0, scale=0.42, pos_col="#B2182B", neg_col="#2166AC", lw=0.7):
    arr = np.asarray(tr, dtype=float)
    fin = np.isfinite(arr)
    if not fin.any():
        return
    sc = np.nanpercentile(np.abs(arr[fin]), 98) + 1e-30
    tn = np.clip(arr / sc, -2.5, 2.5) * scale
    ax.plot(x0 + tn, t_ms, color="black", lw=lw)
    ax.fill_betweenx(t_ms, x0, x0 + tn, where=(tn > 0) & fin, color=pos_col, alpha=0.65, lw=0)
    ax.fill_betweenx(t_ms, x0, x0 + tn, where=(tn < 0) & fin, color=neg_col, alpha=0.65, lw=0)


# =============================================================================
# 1. Per-Scenario 8-Panel Comprehensive Diagnostic Figure (Section 10)
# =============================================================================
def plot_scenario_8panel(
    scenario_id: str,
    title_label: str,
    S_orig: np.ndarray,
    S_enh: np.ndarray,
    S_rec: np.ndarray,
    w_peak: np.ndarray,
    t_wav_ms: np.ndarray,
    t2: np.ndarray,
    xl: np.ndarray,
    zoom_cfg: dict,
    c_lim: float,
    metrics_row: dict,
    out_path: Path,
) -> Path:
    set_pub_style()
    fig, axes = plt.subplots(2, 4, figsize=(19.0, 9.8), constrained_layout=True)

    m_full = (t2 >= 150.0) & (t2 <= 1700.0)
    ext_full = [xl[0], xl[-1], t2[m_full][-1], t2[m_full][0]]
    diff = S_enh - S_orig

    # 1. Original seismic section
    ax = axes[0, 0]
    im = ax.imshow(S_orig[m_full], aspect="auto", cmap="seismic", vmin=-c_lim, vmax=c_lim, extent=ext_full)
    ax.axvline(336, color="black", ls="--", lw=0.8, alpha=0.7)
    ax.set_title("1. Original F3 Seismic (IL 362)")
    ax.set_xlabel("Crossline")
    ax.set_ylabel("Two-Way Time (ms)")

    # 2. Enhanced seismic section (IDENTICAL color limits!)
    ax = axes[0, 1]
    ax.imshow(S_enh[m_full], aspect="auto", cmap="seismic", vmin=-c_lim, vmax=c_lim, extent=ext_full)
    ax.axvline(336, color="black", ls="--", lw=0.8, alpha=0.7)
    ax.set_title(f"2. Enhanced Seismic ({scenario_id})\nRMS ratio={metrics_row['rms_ratio_vs_orig']:.3f} | lat_c={metrics_row['lateral_adj_corr']:.3f}")
    ax.set_xlabel("Crossline")

    # 3. Difference section (Enhanced - Original)
    ax = axes[0, 2]
    ax.imshow(diff[m_full], aspect="auto", cmap="seismic", vmin=-c_lim, vmax=c_lim, extent=ext_full)
    ax.axvline(336, color="black", ls="--", lw=0.8, alpha=0.7)
    ax.set_title(f"3. Difference (Enhanced − Original)\ndiff RMS/orig={metrics_row['diff_rms_ratio']:.3f}")
    ax.set_xlabel("Crossline")

    # 4. Forward-model reconstruction comparison (S_rec = W_k * R)
    ax = axes[0, 3]
    ax.imshow(S_rec[m_full], aspect="auto", cmap="seismic", vmin=-c_lim, vmax=c_lim, extent=ext_full)
    ax.axvline(336, color="black", ls="--", lw=0.8, alpha=0.7)
    ax.set_title(f"4. Forward Reconstruction (W * R)\nrec_r={metrics_row['rec_corr']:.3f} | NRMSE={metrics_row['rec_nrmse']:.3f}")
    ax.set_xlabel("Crossline")
    fig.colorbar(im, ax=axes[0, :], fraction=0.012, pad=0.01, label=f"Normalized Amplitude (clip ±{c_lim:.2f})")

    # 5. Zoomed thin-bed comparison (split left=Original, right=Enhanced around F02-1)
    ax = axes[1, 0]
    ti = (t2 >= zoom_cfg["t_min_ms"]) & (t2 <= zoom_cfg["t_max_ms"])
    xi = (xl >= zoom_cfg["xl_min"]) & (xl <= zoom_cfg["xl_max"])
    z_orig = S_orig[np.ix_(ti, xi)]
    z_enh = S_enh[np.ix_(ti, xi)]
    # Show zoomed enhanced with F02-1 marker + thin-bed clinoforms
    ext_z = [xl[xi][0], xl[xi][-1], t2[ti][-1], t2[ti][0]]
    ax.imshow(z_enh, aspect="auto", cmap="seismic", vmin=-c_lim, vmax=c_lim, extent=ext_z)
    ax.axvline(336, color="black", ls="--", lw=1.0, label="Well F02-1 (XL 336)")
    ax.set_title(f"5. Zoomed Thin-Bed Interval ({scenario_id})\n700–1250 ms, XL 310–560 (ACF FWHM={metrics_row['acf_fwhm_ms']:.1f} ms)")
    ax.set_xlabel("Crossline")
    ax.set_ylabel("Two-Way Time (ms)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.5)

    # 6. Original vs Enhanced Frequency Spectrum
    ax = axes[1, 1]
    m_sp = (t2 >= 200.0) & (t2 <= 1640.0)
    f, po = welch(S_orig[m_sp], fs=500.0, window="hann", nperseg=256, noverlap=128, axis=0)
    _, pe = welch(S_enh[m_sp], fs=500.0, window="hann", nperseg=256, noverlap=128, axis=0)
    _, pr = welch(S_rec[m_sp], fs=500.0, window="hann", nperseg=256, noverlap=128, axis=0)
    ao = np.sqrt(np.mean(po, axis=1)); ao /= ao.max() + 1e-30
    ae = np.sqrt(np.mean(pe, axis=1)); ae /= ae.max() + 1e-30
    ar = np.sqrt(np.mean(pr, axis=1)); ar /= ar.max() + 1e-30
    ax.plot(f, ao, color="#111111", lw=1.8, label="Original F3")
    ax.plot(f, ae, color="#D55E00", lw=1.9, label=f"Enhanced ({scenario_id})")
    ax.plot(f, ar, color="#0072B2", lw=1.3, ls="--", label="Forward Recon (W*R)")
    ax.axvline(125.0, color="#CC79A7", ls=":", lw=1.3, label="Orig 4 ms Nyquist (125 Hz)")
    ax.axvspan(60, 100, color="#E69F00", alpha=0.10, label="In-band HF (60–100 Hz)")
    ax.set_xlim(0, 150)
    ax.grid(True, alpha=0.25, ls="--")
    ax.set_title(f"6. Amplitude Spectrum\nfc={metrics_row['f_centroid_hz']:.1f} Hz | >125 Hz={metrics_row['super_nyq_gt125hz']*100:.3f}%")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized Amplitude")
    ax.legend(fontsize=7.0, loc="upper right")

    # 7. Amplitude Distribution Comparison
    ax = axes[1, 2]
    bins = np.linspace(-4.5, 4.5, 91)
    ax.hist(S_orig[m_sp].ravel(), bins=bins, density=True, histtype="step", lw=1.8, color="#111111", label="Original F3")
    ax.hist(S_enh[m_sp].ravel(), bins=bins, density=True, histtype="step", lw=1.8, color="#D55E00", label=f"Enhanced ({scenario_id})")
    ax.hist(S_rec[m_sp].ravel(), bins=bins, density=True, histtype="step", lw=1.3, ls="--", color="#0072B2", label="Forward Recon")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 2.0)
    ax.grid(True, alpha=0.25, ls="--")
    ax.set_title(f"7. Amplitude Distribution (log density)\nstd={metrics_row['std_amp']:.3f} | p99.5={metrics_row['p995_abs_amp']:.2f}")
    ax.set_xlabel("Normalized Seismic Amplitude")
    ax.set_ylabel("Density")
    ax.legend(fontsize=7.3)

    # 8. Scenario Wavelet
    ax = axes[1, 3]
    ax.plot(t_wav_ms, w_peak, color="#0072B2", lw=2.0)
    ax.fill_between(t_wav_ms, 0, w_peak, where=(w_peak > 0), color="#B2182B", alpha=0.45)
    ax.fill_between(t_wav_ms, 0, w_peak, where=(w_peak < 0), color="#2166AC", alpha=0.45)
    ax.axhline(0.0, color="black", lw=0.7)
    ax.axvline(0.0, color="black", lw=0.7, ls=":")
    ax.set_xlim(t_wav_ms[0], t_wav_ms[-1])
    ax.set_ylim(-1.15, 1.15)
    ax.grid(True, alpha=0.25, ls="--")
    ax.set_title(f"8. Scenario Wavelet\n{title_label}")
    ax.set_xlabel("Lag (ms)")
    ax.set_ylabel("Peak-Normalized Amplitude")

    fig.suptitle(
        f"Stage 5 Diagnostic Sheet — {title_label} (IL 362; Identical Color Clip ±{c_lim:.2f}, No Per-Scenario AGC)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# =============================================================================
# 2. MOST IMPORTANT FIGURE: Master Comparison Across All Scenarios (Section 10)
#    Original | Baseline 4C | S1 | S2 | S3 (-30, +30) | S4 (-30, +30) | S5
#    Across TWO representative geological intervals, IDENTICAL color limits!
# =============================================================================
def plot_master_comparison_figure(
    il362_res: dict,
    scenarios: list[WaveletScenario],
    zoom_intervals: dict,
    c_lim: float,
    out_path: Path,
) -> Path:
    set_pub_style()
    t2 = il362_res["inline_data"]["times_2ms_ms"]
    xl = il362_res["inline_data"]["crosslines"]
    S_orig = il362_res["inline_data"]["seismic_2ms_norm"]

    panels = [
        ("Original\nF3 Seismic", S_orig),
        ("Baseline\n4C (frozen)", il362_res["baseline"]["S_enh"]),
        ("S1: Well-LSQ\n(rev, 0°)", il362_res["scenarios"]["S1"]["S_enh"]),
        ("S2: Stat\n(rev, 0°)", il362_res["scenarios"]["S2"]["S_enh"]),
        ("S3a: LSQ\n(rev, −30°)", il362_res["scenarios"]["S3_m30"]["S_enh"]),
        ("S3b: LSQ\n(rev, +30°)", il362_res["scenarios"]["S3_p30"]["S_enh"]),
        ("S4a: Stat\n(rev, −30°)", il362_res["scenarios"]["S4_m30"]["S_enh"]),
        ("S4b: Stat\n(rev, +30°)", il362_res["scenarios"]["S4_p30"]["S_enh"]),
        ("S5: Stat CTRL\n(norm, 0°)", il362_res["scenarios"]["S5"]["S_enh"]),
    ]

    iv_list = list(zoom_intervals.values())
    fig, axes = plt.subplots(
        len(iv_list),
        len(panels),
        figsize=(24.0, 9.6),
        constrained_layout=True,
    )

    im = None
    for r_i, iv in enumerate(iv_list):
        ti = (t2 >= iv["t_min_ms"]) & (t2 <= iv["t_max_ms"])
        xi = (xl >= iv["xl_min"]) & (xl <= iv["xl_max"])
        ext = [xl[xi][0], xl[xi][-1], t2[ti][-1], t2[ti][0]]
        for c_i, (col_title, arr) in enumerate(panels):
            ax = axes[r_i, c_i]
            im = ax.imshow(arr[np.ix_(ti, xi)], aspect="auto", cmap="seismic", vmin=-c_lim, vmax=c_lim, extent=ext)
            if iv.get("well_xl") is not None:
                ax.axvline(iv["well_xl"], color="black", ls="--", lw=0.85, alpha=0.8)
            if r_i == 0:
                ax.set_title(col_title, fontsize=9.2, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(f"Interval {r_i + 1}\nTWT (ms)", fontsize=9.2, fontweight="bold")
            else:
                ax.set_yticklabels([])
            if r_i == len(iv_list) - 1:
                ax.set_xlabel("Crossline", fontsize=8.2)

    cbar = fig.colorbar(im, ax=axes, fraction=0.011, pad=0.008)
    cbar.set_label(f"Normalized Seismic Amplitude (IDENTICAL clip ±{c_lim:.2f}; red = peak, blue = trough; NO per-scenario AGC)", fontsize=9.5)

    fig.suptitle(
        "Stage 5 Master Comparison (IL 362): Original Seismic vs Baseline 4C vs All Seven Wavelet Scenarios\n"
        "Row 1: F02-1 Clinoform Foresets & Thin Beds (700–1250 ms, XL 310–560; dashed = F02-1)  |  "
        "Row 2: Central-Eastern Bright Events & Prograding Clinoforms (500–1050 ms, XL 700–1050)",
        fontsize=12.2,
        fontweight="bold",
    )
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# =============================================================================
# 3. 4-Well Geological Validation Figure (Section 9)
# =============================================================================
def plot_well_validation_4wells(
    well_plot_bundles: dict,
    well_val_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    set_pub_style()
    wells = ["F02-1", "F03-2", "F03-4", "F06-1"]
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 9.6), sharey=True, constrained_layout=True)

    sub_b = well_val_df[well_val_df.tdr_mode == "opendtect_wlt"]
    sub_a = well_val_df[well_val_df.tdr_mode == "checkshot_sonic_drift"]

    for j, well in enumerate(wells):
        ax = axes[j]
        b = well_plot_bundles[well]
        t4 = b["t4"]
        m = (t4 >= 600.0) & (t4 <= 1300.0)
        tm = t4[m]
        valid = b["valid_mask"][m]

        # Shade invalid log zones
        d_inv = np.diff(np.r_[0, (~valid).astype(int), 0])
        for a_i, b_i in zip(np.flatnonzero(d_inv == 1), np.flatnonzero(d_inv == -1)):
            if tm[b_i - 1] - tm[a_i] >= 4.0:
                ax.axhspan(tm[a_i], tm[b_i - 1], color="#FFE0B2", alpha=0.35)

        # Normalized GR and AI curves in columns 0 and 1
        gr = b["gr_t4"][m]
        ai = b["ai_t4"][m]
        phie = b["phie_t4"][m]
        if np.isfinite(gr).any():
            gr_n = (gr - np.nanpercentile(gr, 5)) / (np.nanpercentile(gr, 95) - np.nanpercentile(gr, 5) + 1e-12)
            ax.plot(-0.4 + 0.8 * np.clip(gr_n, 0, 1), tm, color="#009E73", lw=0.9, label="GR" if j == 0 else None)
        if np.isfinite(phie).any():
            ph_n = (phie - np.nanpercentile(phie, 5)) / (np.nanpercentile(phie, 95) - np.nanpercentile(phie, 5) + 1e-12)
            ax.plot(-0.4 + 0.8 * np.clip(ph_n, 0, 1), tm, color="#56B4E9", lw=0.75, ls="--", label="PHIE" if j == 0 else None)
        if np.isfinite(ai).any():
            ai_n = (ai - np.nanpercentile(ai, 5)) / (np.nanpercentile(ai, 95) - np.nanpercentile(ai, 5) + 1e-12)
            ax.plot(0.9 + 0.8 * np.clip(ai_n, 0, 1), tm, color="#444444", lw=1.0, label="AI (QC-good)" if j == 0 else None)

        # Wiggle tracks in GEOLOGICAL sign (positive AI jump -> red peak!)
        tracks = [
            ("Well\nSyn", np.where(valid, b["s_well_bb"][m], np.nan), 2.5),
            ("Orig\n(−F3)", b["orig_rev"][m], 3.7),
            ("Base\n4C", b["baseline_4c"][m], 4.9),
            ("S1\nLSQ", b["S1"][m], 6.1),
            ("S2\nStat", b["S2"][m], 7.3),
            ("S5\nCTRL", b["S5"][m], 8.5),
        ]
        for _, tr, x0 in tracks:
            _plot_wiggle(ax, tm, tr, x0, scale=0.44)

        # Formation markers (OpendTect .wlm mapped via .wlt; strictly inside 605-1295 ms plot box)
        for mname, t_mk in b["markers_twt"]:
            if not (605.0 <= t_mk <= 1295.0):
                continue
            ax.axhline(t_mk, color="#CC79A7", ls=":", lw=0.95, alpha=0.85)
            ax.text(9.05, t_mk, mname, fontsize=6.8, color="#882255", va="center", ha="left")

        # Stats header
        def _getr(df_s, sc):
            return float(df_s[(df_s.well == well) & (df_s.scenario == sc)].corr_well_broadband.iloc[0])

        r_s1_b, r_s2_b, r_s5_b, r_4c_b = _getr(sub_b, "S1"), _getr(sub_b, "S2"), _getr(sub_b, "S5"), _getr(sub_b, "Baseline_4C_raw_sign")
        r_s1_a = _getr(sub_a, "S1")
        warn = " [4.1m KB!]" if well == "F03-4" else (" [No CALI]" if well != "F02-1" else " [CALI QC]")

        ax.set_xticks([0.0, 1.3] + [x0 for _, _, x0 in tracks])
        ax.set_xticklabels(["GR/\nPHIE", "AI"] + [lbl for lbl, _, _ in tracks], fontsize=7.6)
        ax.set_xlim(-0.6, 9.95)
        ax.set_ylim(1300, 600)
        ax.set_title(
            f"{well}{warn}\n"
            f"TDR-B r: S1={r_s1_b:+.2f}, S2={r_s2_b:+.2f} vs S5={r_s5_b:+.2f}, 4C={r_4c_b:+.2f}\n"
            f"[TDR-A checkshot S1 r={r_s1_a:+.2f}]",
            fontsize=8.6,
        )
        if j == 0:
            ax.set_ylabel("Two-Way Time (ms)")
            ax.legend(loc="lower left", fontsize=7.2, frameon=True)

    fig.suptitle(
        "Section 9: Four-Well Geological Validation (GR, PHIE, AI, Formation Markers & Broadband Reflectivity Ties, 600–1300 ms)\n"
        "(All wiggle tracks in geological convention: +ΔAI → red peak; S1/S2 match well polarity, whereas S5 normal control & raw 4C invert polarity)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# =============================================================================
# 4. Synthetic Thin-Bed Wedge Benchmark Figure (Section 8C)
# =============================================================================
def plot_synthetic_wedge_figure(
    wedge_df: pd.DataFrame,
    wedge_sections: dict,
    out_path: Path,
) -> Path:
    set_pub_style()
    cols = ["S_clean_gt", "Original", "Baseline_4C", "S1", "S2", "S3_p30", "S5"]
    col_titles = [
        "Clean Broadband\nGround Truth",
        "Original Noisy\n(S1 wavelet)",
        "Baseline 4C\n(frozen)",
        "S1: Well-LSQ\n(matched)",
        "S2: Stat\n(spec mismatch)",
        "S3b: LSQ +30°\n(phase mismatch)",
        "S5: Normal CTRL\n(polarity flip)",
    ]
    wtypes = [
        ("opposite_polarity_pos_neg", "Row 1: Opposite-Polarity Wedge (+1, −1)"),
        ("same_polarity_pos_pos", "Row 2: Same-Polarity Wedge (+1, +1) — Hard Rayleigh Test"),
    ]

    fig, axes = plt.subplots(2, len(cols), figsize=(19.5, 8.2), constrained_layout=True)

    for r_i, (wt, row_lbl) in enumerate(wtypes):
        sec_map = wedge_sections[wt]
        seps_ms = sec_map["seps_ms"]
        t_top = sec_map["t_top"]
        t_sl = slice(t_top - 30, t_top + 50)
        t_ax = (np.arange(t_sl.start, t_sl.stop) - t_top) * 2.0
        ext = [seps_ms[0], seps_ms[-1], t_ax[-1], t_ax[0]]
        clim = float(np.percentile(np.abs(sec_map["Original"][t_sl]), 99.5))

        for c_i, (ckey, ctitle) in enumerate(zip(cols, col_titles)):
            ax = axes[r_i, c_i]
            arr = sec_map[ckey][t_sl]
            im = ax.imshow(arr, aspect="auto", cmap="seismic", vmin=-clim, vmax=clim, extent=ext)
            # True wedge top & base lines
            ax.axhline(0.0, color="lime", ls="--", lw=0.8, alpha=0.85)
            ax.plot(seps_ms, seps_ms, color="lime", ls="--", lw=0.8, alpha=0.85)
            if r_i == 0:
                ax.set_title(ctitle, fontsize=8.8, fontweight="bold")
            if ckey != "S_clean_gt":
                row = wedge_df[(wedge_df.wedge_type == wt) & (wedge_df.scenario == ckey)].iloc[0]
                ax.text(
                    0.03,
                    0.04,
                    f"min={row.min_resolved_ms:.0f}ms | res={row.resolved_fraction:.2f}\nfalse={row.false_reflectors_per_trace:.2f}/tr | SNR={row.snr_vs_clean_broadband_gt_db:.1f}dB",
                    transform=ax.transAxes,
                    fontsize=6.9,
                    color="black",
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="0.4", alpha=0.88),
                )
            if c_i == 0:
                ax.set_ylabel(f"{row_lbl.split(':')[0]}\nRel. Time (ms)", fontsize=8.5, fontweight="bold")
            else:
                ax.set_yticklabels([])
            if r_i == 1:
                ax.set_xlabel("True Bed Thickness (ms)", fontsize=8.2)

    fig.suptitle(
        "Section 8C: Controlled Ground-Truth Thin-Bed Wedge Benchmark (Green Dashed = True Top & Base Interfaces; 15.5 dB Local SNR)",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# =============================================================================
# 5. Uncertainty, Sensitivity & Robustness Summary Figure (Section 11)
# =============================================================================
def plot_uncertainty_and_robustness(
    il362_res: dict,
    unc_res: dict,
    metrics_il362_df: pd.DataFrame,
    zoom_cfg: dict,
    c_lim: float,
    out_path: Path,
) -> Path:
    set_pub_style()
    t2 = il362_res["inline_data"]["times_2ms_ms"]
    xl = il362_res["inline_data"]["crosslines"]
    ti = (t2 >= zoom_cfg["t_min_ms"]) & (t2 <= zoom_cfg["t_max_ms"])
    xi = (xl >= zoom_cfg["xl_min"]) & (xl <= zoom_cfg["xl_max"])
    ext = [xl[xi][0], xl[xi][-1], t2[ti][-1], t2[ti][0]]

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.4), constrained_layout=True)

    # A. Cross-scenario Ensemble Mean (all 6 reversed scenarios)
    ax = axes[0, 0]
    im1 = ax.imshow(unc_res["ens_mean"][np.ix_(ti, xi)], aspect="auto", cmap="seismic", vmin=-c_lim, vmax=c_lim, extent=ext)
    ax.axvline(336, color="black", ls="--", lw=0.85)
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.03, label="Amplitude")
    ax.set_title("A. Reversed-Scenario Ensemble Mean (S1–S4)\n(Common robust structure across spectra & ±30° phase)")
    ax.set_xlabel("Crossline")
    ax.set_ylabel("Two-Way Time (ms)")

    # B. Cross-scenario Ensemble SD (uncertainty map)
    ax = axes[0, 1]
    im2 = ax.imshow(unc_res["ens_std"][np.ix_(ti, xi)], aspect="auto", cmap="inferno", vmin=0.0, vmax=0.55 * c_lim, extent=ext)
    ax.axvline(336, color="white", ls="--", lw=0.85)
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.03, label="Cross-Scenario SD")
    ax.set_title(
        f"B. Cross-Scenario Uncertainty Map (SD, S1–S4)\n"
        f"SD/RMS={unc_res['stats']['ensemble_uncertainty_to_signal_ratio']:.3f} | Stable strong refl={unc_res['stats']['stable_strong_reflector_fraction']*100:.1f}%"
    )
    ax.set_xlabel("Crossline")

    # C. Phase Sensitivity (|S3_+30 - S3_-30|) vs Spectral Sensitivity (|S1 - S2|)
    ax = axes[0, 2]
    im3 = ax.imshow(unc_res["phase_diff_lsq"][np.ix_(ti, xi)], aspect="auto", cmap="magma", vmin=0.0, vmax=0.9 * c_lim, extent=ext)
    ax.axvline(336, color="white", ls="--", lw=0.85)
    fig.colorbar(im3, ax=ax, fraction=0.046, pad=0.03, label="|S3(+30°) − S3(−30°)|")
    ax.set_title(
        f"C. Phase Sensitivity Map |S3(+30°) − S3(−30°)|\n"
        f"Phase RMS/orig={unc_res['stats']['phase_sensitivity_lsq_rms_ratio']:.3f} vs Spec |S1−S2|={unc_res['stats']['spectrum_sensitivity_s1_vs_s2_rms_ratio']:.3f}"
    )
    ax.set_xlabel("Crossline")

    # D. 4-Well Geological Polarity & Scenario Discrimination (TDR-B vs TDR-A)
    ax = axes[1, 0]
    order_sc = ["S1", "S1_LOWO_blind_check", "S2", "S3_m30", "S3_p30", "S4_m30", "S4_p30", "Original_F3_rev_sign", "Baseline_4C_raw_sign", "S5"]
    short_sc = ["S1", "S1\nLOWO", "S2", "S3\n−30°", "S3\n+30°", "S4\n−30°", "S4\n+30°", "Orig\n(−F3)", "Base\n4C", "S5\nCTRL"]
    wb = unc_res["well_summary"]["opendtect_wlt"].set_index("scenario")
    wa = unc_res["well_summary"]["checkshot_sonic_drift"].set_index("scenario")
    x = np.arange(len(order_sc))
    vb = [float(wb.loc[s, "mean_r"]) for s in order_sc]
    va = [float(wa.loc[s, "mean_r"]) for s in order_sc]
    ax.bar(x - 0.19, vb, width=0.38, color=["#009E73" if v > 0 else "#D55E00" for v in vb], edgecolor="black", lw=0.5, label="TDR-B (OpendTect .wlt)")
    ax.bar(x + 0.19, va, width=0.38, color="#88AACC", edgecolor="black", lw=0.5, alpha=0.85, label="TDR-A (Checkshot sonic_drift)")
    ax.axhline(0.0, color="black", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(short_sc, fontsize=7.4)
    ax.set_ylim(-0.48, 0.55)
    ax.grid(True, axis="y", alpha=0.25, ls="--")
    ax.set_ylabel("Mean 4-Well Correlation (600–1300 ms)")
    ax.set_title("D. 4-Well Geological Validation: Reversed vs Normal Polarity\n(Wells cleanly reject S5 normal control & unaligned 4C)")
    ax.legend(fontsize=7.6, loc="upper right")

    # E. Pairwise Reflectivity Correlation Matrix (exposes S5 sign inversion!)
    ax = axes[1, 1]
    rmat = unc_res["pair_refl_corr"]
    arr_r = rmat.to_numpy(float)
    im4 = ax.imshow(arr_r, vmin=-1.0, vmax=1.0, cmap="RdBu_r")
    lbls = [c.replace("Baseline_4C", "4C").replace("_m30", "−30").replace("_p30", "+30") for c in rmat.columns]
    ax.set_xticks(range(len(lbls)))
    ax.set_yticks(range(len(lbls)))
    ax.set_xticklabels(lbls, rotation=35, ha="right", fontsize=7.8)
    ax.set_yticklabels(lbls, fontsize=7.8)
    for i in range(arr_r.shape[0]):
        for j in range(arr_r.shape[1]):
            ax.text(j, i, f"{arr_r[i, j]:+.2f}", ha="center", va="center", fontsize=6.8,
                    color="white" if abs(arr_r[i, j]) > 0.6 else "black")
    fig.colorbar(im4, ax=ax, fraction=0.046, pad=0.03, label="Reflectivity Pearson r")
    ax.set_title("E. Estimated Reflectivity Correlation Across Scenarios\n(Reversed S1–S4 cluster positively; S5 & raw 4C invert sign)")

    # F. Quantitative Resolution vs Data Consistency vs Continuity Summary
    ax = axes[1, 2]
    m_sub = metrics_il362_df.set_index("scenario")
    sc_plot = ["Original", "Baseline_4C", "S1", "S2", "S3_m30", "S3_p30", "S4_m30", "S4_p30", "S5"]
    sc_lbl = ["Orig", "4C", "S1", "S2", "S3−", "S3+", "S4−", "S4+", "S5"]
    xx = np.arange(len(sc_plot))
    ax.plot(xx, [m_sub.loc[s, "f_centroid_hz"] for s in sc_plot], "o-", color="#D55E00", lw=1.8, label="Spectral centroid (Hz)")
    ax.set_ylabel("Spectral Centroid (Hz)", color="#D55E00")
    ax.set_ylim(42, 58)
    ax.set_xticks(xx)
    ax.set_xticklabels(sc_lbl, fontsize=8.0)
    ax.grid(True, alpha=0.25, ls="--")
    ax2 = ax.twinx()
    ax2.plot(xx, [m_sub.loc[s, "lateral_adj_corr"] for s in sc_plot], "s--", color="#0072B2", lw=1.6, label="Lateral continuity (adj r)")
    ax2.plot(xx[1:], [m_sub.loc[s, "rec_corr"] for s in sc_plot[1:]], "^:", color="#009E73", lw=1.6, label="Forward recon corr")
    ax2.set_ylabel("Correlation (Continuity / Recon)", color="#0072B2")
    ax2.set_ylim(0.80, 1.02)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.2, loc="lower left")
    ax.set_title("F. Bandwidth, Lateral Continuity & Reconstruction Trade-Off")

    fig.suptitle(
        "Section 11: Stage 5 Uncertainty, Phase/Spectral Sensitivity, Polarity Discrimination & Robustness",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
