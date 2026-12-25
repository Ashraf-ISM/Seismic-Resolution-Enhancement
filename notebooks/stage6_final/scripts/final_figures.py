"""Phase 7 (Task 5): Publication-Quality 300-DPI Figure Suite (All 12 Required Stage 6 Figures).

Enforces strict geophysical visualization standards:
  - Identical fixed symmetric amplitude clip across compared seismic panels (NO per-scenario AGC!).
  - Consistent time (ms) and inline/crossline axes and aspect ratios.
  - Explicit visual and textual separation of Seismic Amplitude (S_enh) vs Reflectivity (R_est).
  - All 12 figures saved at 300 DPI in notebooks/stage6_final/figures/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.ndimage import uniform_filter
from scipy.signal import fftconvolve, welch

ROOT_CAND = Path(__file__).resolve().parents[3]
for p in (
    ROOT_CAND / "notebooks/stage5/corrected_validation/scripts",
    ROOT_CAND / "notebooks/stage5/scripts",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from seisres.welltie import io as wt_io
from seisres.welltie import logqc, pipeline
from wavelet_scenarios import build_target_broadband_wavelet


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.3,
        "figure.titlesize": 12.0,
        "figure.titleweight": "bold",
        "savefig.dpi": 300,
    }
)


def _local_disc(sec: np.ndarray, win_t: int = 11) -> np.ndarray:
    X = sec.astype(np.float64)
    s0, s1, s2 = X[:, :-2], X[:, 1:-1], X[:, 2:]
    num = uniform_filter((s0 + s1 + s2) ** 2, size=(win_t, 1), mode="nearest")
    den = 3.0 * uniform_filter(s0**2 + s1**2 + s2**2, size=(win_t, 1), mode="nearest") + 1e-8
    return 1.0 - np.clip(num / den, 0.0, 1.0)


def _welch_psd(sec: np.ndarray, t2: np.ndarray, tmin: float = 200.0, tmax: float = 1640.0) -> tuple[np.ndarray, np.ndarray]:
    mt = (t2 >= tmin) & (t2 <= tmax)
    f, p = welch(sec[mt].astype(np.float64), fs=500.0, nperseg=256, noverlap=128, axis=0)
    return f, np.mean(p, axis=1)


def generate_all_stage6_figures(root: Path) -> list[str]:
    s5_out = root / "notebooks/stage5/corrected_validation/outputs"
    s5_tab = root / "notebooks/stage5/corrected_validation/tables"
    s6_dir = root / "notebooks/stage6_final"
    fig_dir = s6_dir / "figures"
    tab_dir = s6_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)

    cfg6 = yaml.safe_load((s6_dir / "config/stage6_config.yaml").read_text())
    cfg_wt = pipeline.load_config(root=root)

    # Load Stage 5 v2 exact full-precision IL 362 outputs (including R_est, R_uncertainty, R_confidence, R_mask)
    ax_npz = np.load(s5_out / "baseline/il362_axes_v2.npz")
    t2 = ax_npz["times_2ms_ms"].astype(np.float64)
    xl = ax_npz["crosslines"].astype(np.int64)
    S_orig = np.load(s5_out / "baseline/il362_original_seismic_2ms_unclipped_norm.npy").astype(np.float64)
    S_4c = np.load(s5_out / "baseline/il362_baseline_4c_aligned_S_enh.npy").astype(np.float64)
    S_s1 = np.load(s5_out / "S1_well_lsq/il362_S1_S_enh.npy").astype(np.float64)
    S_s2 = np.load(s5_out / "S2_statistical/il362_S2_S_enh.npy").astype(np.float64)
    R_s1 = np.load(s5_out / "S1_well_lsq/il362_S1_R_est.npy").astype(np.float64)
    R_s2 = np.load(s5_out / "S2_statistical/il362_S2_R_est.npy").astype(np.float64)
    U_s1 = np.load(s5_out / "S1_well_lsq/il362_S1_R_uncertainty.npy").astype(np.float64)
    U_s2 = np.load(s5_out / "S2_statistical/il362_S2_R_uncertainty.npy").astype(np.float64)
    C_s1 = np.load(s5_out / "S1_well_lsq/il362_S1_R_confidence.npy").astype(np.float64)
    C_s2 = np.load(s5_out / "S2_statistical/il362_S2_R_confidence.npy").astype(np.float64)
    M_s1 = np.load(s5_out / "S1_well_lsq/il362_S1_R_mask.npy").astype(bool)
    M_s2 = np.load(s5_out / "S2_statistical/il362_S2_R_mask.npy").astype(bool)
    C_s5 = np.load(s5_out / "S5_normal_polarity/il362_S5_R_confidence.npy").astype(np.float64)
    M_s5 = np.load(s5_out / "S5_normal_polarity/il362_S5_R_mask.npy").astype(bool)

    # Load contiguous 3D cube (IL 352-372)
    cube = np.load(s6_dir / "outputs/cube_3d_il352_372/f3_3d_subvolume_il352_372_float16.npz")
    cube_ils = cube["inlines"].astype(np.int64)
    cube_xls = cube["crosslines"].astype(np.int64)
    cube_t2 = cube["times_2ms_ms"].astype(np.float64)

    # Load tables
    hz_df = pd.read_csv(root / cfg6["paths"]["horizons_csv"])
    stab_all = pd.read_csv(tab_dir / "task1_3d_all_32_inlines_metrics.csv")
    bench_df = pd.read_csv(tab_dir / "task3_unified_quantitative_benchmark.csv")
    fals_piv = pd.read_csv(tab_dir / "task4_falsification_summary_pivot.csv")
    band_df = pd.read_csv(s5_tab / "task4_band_coherence_regression_v1_vs_v2.csv")
    well_det = pd.read_csv(s5_tab / "task4_well_validation_v2_detailed.csv")
    well_reg = pd.read_csv(s5_tab / "task4_well_validation_regression_v1_vs_v2.csv")
    tb_df = pd.read_csv(s5_tab / "task4_thinbed_regression_v1_vs_v2.csv")

    saved = []
    VCLIP = 3.5  # Fixed symmetric display clip across ALL compared seismic sections (NO per-panel AGC!)

    # =========================================================================
    # FIG 01 — Original vs Frozen 4C vs Stage 5 v2 (S1 & S2) Seismic Sections
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.8), sharex=True, sharey=True, constrained_layout=True)
    mt_i = (t2 >= 200.0) & (t2 <= 1640.0)
    ext_i = [xl[0], xl[-1], t2[mt_i][-1], t2[mt_i][0]]
    panels1 = [
        ("A. Original F3 Seismic (IL 362, 2 ms, unclipped)", S_orig[mt_i]),
        ("B. Pretrained U-Net Baseline (polarity-aligned, no wavelet opt.)", S_4c[mt_i]),
        ("C. Physics-Guided (Well Wavelet) (Well-LSQ Wavelet, no_clip, full reg.)", S_s1[mt_i]),
        ("D. Physics-Guided (Statistical Wavelet)", S_s2[mt_i]),
    ]
    for ax, (title, arr) in zip(axes.ravel(), panels1):
        im = ax.imshow(arr, cmap="RdBu_r", vmin=-VCLIP, vmax=VCLIP, aspect="auto", extent=ext_i, interpolation="bilinear")
        ax.axvline(336, color="#111111", ls="--", lw=1.1, alpha=0.85)
        ax.text(342, 265, "F02-1\n(XL 336)", color="#111111", fontsize=8, fontweight="bold",
                bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.5))
        ax.set_title(title)
    for ax in axes[1, :]:
        ax.set_xlabel("Crossline (25 m spacing)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Two-Way Time (ms)")
    cbar = fig.colorbar(im, ax=axes, fraction=0.018, pad=0.015)
    cbar.set_label("Normalized Seismic Amplitude (Fixed Symmetric Clip ±3.5, No Per-Panel AGC)")
    fig.suptitle("F3 IL 362 Seismic Comparison: Original vs Frozen 4C Baseline vs Stage 5 v2 (S1 & S2)")
    p1 = fig_dir / "fig01_orig_vs_4c_vs_stage5v2_sections.png"
    fig.savefig(p1, dpi=300); plt.close(fig); saved.append(str(p1))

    # =========================================================================
    # FIG 02 — Full Inline Comparison (0-1848 ms) + Differences + 12-IL Survey Stability
    # =========================================================================
    fig = plt.figure(figsize=(15.0, 10.2), constrained_layout=True)
    gs = gridspec.GridSpec(3, 2, height_ratios=[1.0, 1.0, 0.85], figure=fig)
    ext_full = [xl[0], xl[-1], t2[-1], t2[0]]
    p2_specs = [
        (0, 0, "A. Original F3 Full Inline (IL 362, 4–1848 ms)", S_orig, VCLIP),
        (0, 1, "B. Physics-Guided (Well Wavelet) Full Inline (clean top/bottom collars)", S_s1, VCLIP),
        (1, 0, "C. Difference: Stage 5 v2 S1 − Original (fixed clip ±2.0)", S_s1 - S_orig, 2.0),
        (1, 1, "D. Difference: Stage 5 v2 S2 − Original (fixed clip ±2.0)", S_s2 - S_orig, 2.0),
    ]
    for r, c, ttl, arr, vc in p2_specs:
        ax = fig.add_subplot(gs[r, c])
        im = ax.imshow(arr, cmap="RdBu_r", vmin=-vc, vmax=vc, aspect="auto", extent=ext_full, interpolation="bilinear")
        ax.axhline(60.0, color="#00aa55", ls=":", lw=0.9, alpha=0.8)
        ax.axhline(1788.0, color="#00aa55", ls=":", lw=0.9, alpha=0.8)
        ax.axvline(336, color="k", ls="--", lw=0.9, alpha=0.7)
        ax.set_title(ttl)
        ax.set_ylabel("TWT (ms)")
        ax.set_xlabel("Crossline")
        fig.colorbar(im, ax=ax, fraction=0.024, pad=0.015)

    # Bottom row: Survey-wide 12-inline N-S stability (IL 150..722)
    tr12 = stab_all[stab_all.in_survey_transect].sort_values("inline")
    colors_m = {"Original": "#333333", "Frozen_4C_aligned": "#888888", "Stage5_v2_S1": "#0055aa", "Stage5_v2_S2": "#d95f02"}
    ax_s1 = fig.add_subplot(gs[2, 0])
    ax_s2 = fig.add_subplot(gs[2, 1])
    for m in ["Original", "Frozen_4C_aligned", "Stage5_v2_S1", "Stage5_v2_S2"]:
        sub = tr12[tr12.scenario == m]
        ax_s1.plot(sub.inline, sub.acf_fwhm_ms, "o-", label=m, color=colors_m[m], lw=1.7, ms=4.5)
        ax_s2.plot(sub.inline, sub.lateral_adj_corr, "s-", label=m, color=colors_m[m], lw=1.7, ms=4.5)
    for w_il, w_lbl in [(244, "F06-1"), (362, "F02-1"), (442, "F03-4"), (722, "F03-2*")]:
        ax_s1.axvline(w_il, color="#cc3333", ls=":", lw=0.9, alpha=0.7)
        y_txt = 8.45 if w_il != 722 else 7.25
        ax_s1.text(w_il + 6, y_txt, w_lbl, fontsize=7.5, color="#aa2222", rotation=90, va="center",
                   bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=0.8))
        ax_s2.axvline(w_il, color="#cc3333", ls=":", lw=0.9, alpha=0.7)
    ax_s1.set_title("E. Survey-Wide Vertical Resolution (ACF FWHM, 12 Inlines IL 150–722)")
    ax_s1.set_xlabel("Inline Number (*IL 722 has 587/951 XL masked)"); ax_s1.set_ylabel("ACF FWHM (ms)")
    ax_s1.grid(True, alpha=0.3); ax_s1.legend(loc="best", ncol=2)
    ax_s2.set_title("F. Survey-Wide Lateral Continuity (Adjacent-Trace Corr, IL 150–722)")
    ax_s2.set_xlabel("Inline Number (Fixed Global Survey RMS = 2482.72)"); ax_s2.set_ylabel("Lateral Adj. Correlation")
    ax_s2.grid(True, alpha=0.3); ax_s2.legend(loc="best", ncol=2)
    fig.suptitle("Full-Inline Inspection (IL 362) & N–S Survey-Wide Spatial Stability Across 12 Representative Inlines")
    p2 = fig_dir / "fig02_full_inline_comparison_il362.png"
    fig.savefig(p2, dpi=300); plt.close(fig); saved.append(str(p2))

    # =========================================================================
    # FIG 03 — 3D Crossline (XL 336 & XL 830) & Horizontal Time Slices (IL 352-372)
    # =========================================================================
    fig = plt.figure(figsize=(15.0, 9.6), constrained_layout=True)
    gs = gridspec.GridSpec(3, 4, height_ratios=[1.15, 0.85, 0.85], figure=fig)
    c_keys = [("Original", "Orig"), ("Frozen 4C (aligned)", "Frozen_4C_aligned"), ("Physics-Guided (Well Wavelet)", "Stage5_v2_S1"), ("Physics-Guided (Statistical Wavelet", "Stage5_v2_S2")]
    ix_336 = int(np.argmin(np.abs(cube_xls - 336)))
    mt_xl = (cube_t2 >= 400.0) & (cube_t2 <= 1400.0)
    ext_xl = [cube_ils[0], cube_ils[-1], cube_t2[mt_xl][-1], cube_t2[mt_xl][0]]
    it_810 = int(np.argmin(np.abs(cube_t2 - 810.0)))
    it_1080 = int(np.argmin(np.abs(cube_t2 - 1080.0)))
    ext_ts = [cube_xls[0], cube_xls[-1], cube_ils[-1], cube_ils[0]]

    for col, (lbl, k) in enumerate(c_keys):
        vol = cube[k].astype(np.float64)
        # Row 0: Crossline XL 336 (passing through F02-1 at IL 362!)
        ax0 = fig.add_subplot(gs[0, col])
        im0 = ax0.imshow(vol[:, mt_xl, ix_336].T, cmap="RdBu_r", vmin=-VCLIP, vmax=VCLIP, aspect="auto", extent=ext_xl, interpolation="bilinear")
        ax0.axvline(362, color="k", ls="--", lw=1.0)
        ax0.set_title(f"{lbl}\nCrossline XL 336 (F02-1 at IL 362)")
        ax0.set_xlabel("Inline (IL 352–372)")
        if col == 0:
            ax0.set_ylabel("TWT (ms)")

        # Row 1: Time slice 810 ms (FS8)
        ax1 = fig.add_subplot(gs[1, col])
        ax1.imshow(vol[:, it_810, :], cmap="RdBu_r", vmin=-VCLIP, vmax=VCLIP, aspect="auto", extent=ext_ts, interpolation="bilinear")
        ax1.plot(336, 362, "ko", ms=4.5, mfc="yellow")
        ax1.set_title("Time Slice 810 ms (FS8 Level)")
        ax1.set_xlabel("Crossline (300–1250)")
        if col == 0:
            ax1.set_ylabel("Inline (352–372)")

        # Row 2: Time slice 1080 ms (clinoform / MFS4 package)
        ax2 = fig.add_subplot(gs[2, col])
        im2 = ax2.imshow(vol[:, it_1080, :], cmap="RdBu_r", vmin=-VCLIP, vmax=VCLIP, aspect="auto", extent=ext_ts, interpolation="bilinear")
        ax2.plot(336, 362, "ko", ms=4.5, mfc="yellow")
        ax2.set_title("Time Slice 1080 ms (Clinoform Package)")
        ax2.set_xlabel("Crossline (300–1250)")
        if col == 0:
            ax2.set_ylabel("Inline (352–372)")

    cbar3 = fig.colorbar(im0, ax=fig.axes, fraction=0.015, pad=0.012)
    cbar3.set_label("Normalized Seismic Amplitude (Fixed ±3.5 Clip, Single Global Survey RMS)")
    fig.suptitle("True 3D Subvolume Demonstration (IL 352–372, 21 Contiguous Inlines): Crossline XL 336 & Horizontal Time Slices")
    p3 = fig_dir / "fig03_3d_crossline_and_timeslice_comparison.png"
    fig.savefig(p3, dpi=300); plt.close(fig); saved.append(str(p3))

    # =========================================================================
    # FIG 04 — Thin-Bed Interval Zoom (Clinoform Package 700-1250 ms, XL 310-560)
    # =========================================================================
    mt_z = (t2 >= 700.0) & (t2 <= 1250.0)
    mx_z = (xl >= 310) & (xl <= 560)
    ext_z = [xl[mx_z][0], xl[mx_z][-1], t2[mt_z][-1], t2[mt_z][0]]
    hz_f02 = hz_df[(hz_df.well == "F02-1") & (hz_df.n_points > 0)]

    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.8), sharex=True, sharey=True, constrained_layout=True)
    z_specs = [
        ("A. Original F3 Seismic (clip ±3.5)", S_orig[np.ix_(mt_z, mx_z)], "RdBu_r", VCLIP, "Seismic"),
        ("B. Frozen 4C Aligned Baseline (clip ±3.5)", S_4c[np.ix_(mt_z, mx_z)], "RdBu_r", VCLIP, "Seismic"),
        ("C. Physics-Guided (Well Wavelet) Enhanced Seismic (clip ±3.5)", S_s1[np.ix_(mt_z, mx_z)], "RdBu_r", VCLIP, "Seismic"),
        ("D. Physics-Guided (Statistical Wavelet Enhanced Seismic (clip ±3.5)", S_s2[np.ix_(mt_z, mx_z)], "RdBu_r", VCLIP, "Seismic"),
        ("E. Physics-Guided (Well Wavelet) Reflectivity R_est (NOT seismic, ±3.0)", R_s1[np.ix_(mt_z, mx_z)], "seismic", 3.0, "Reflectivity"),
        ("F. Difference: S1 Enhanced − Original (±2.0)", (S_s1 - S_orig)[np.ix_(mt_z, mx_z)], "RdBu_r", 2.0, "Diff"),
    ]
    for ax, (ttl, arr, cmap, vc, kind) in zip(axes.ravel(), z_specs):
        im = ax.imshow(arr, cmap=cmap, vmin=-vc, vmax=vc, aspect="auto", extent=ext_z, interpolation="bilinear")
        ax.axvline(336, color="#111111", ls="--", lw=1.0, alpha=0.85)
        for _, hr in hz_f02.iterrows():
            th = float(hr["twt_idw_ms"])
            if 710 <= th <= 1240:
                ax.plot([322, 350], [th, th], color="#009944", lw=1.6)
                ax.text(353, th + 3, str(hr["horizon"]), color="#006622", fontsize=7.5, fontweight="bold",
                        va="center", bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=0.8))
        ax.set_title(ttl)
        fig.colorbar(im, ax=ax, fraction=0.032, pad=0.015)
    for ax in axes[1, :]:
        ax.set_xlabel("Crossline (25 m spacing; 6.25 km section)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Two-Way Time (ms)")
    fig.suptitle("Thin-Bed Clinoform Zoom Around Well F02-1 (IL 362, 700–1250 ms, XL 310–560) with OpendTect Horizon TWTs")
    p4 = fig_dir / "fig04_thinbed_interval_zoom.png"
    fig.savefig(p4, dpi=300); plt.close(fig); saved.append(str(p4))

    # =========================================================================
    # FIG 05 — Frequency Spectrum Comparison & Band-by-Band 4-Well Coherence
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9), constrained_layout=True)
    f_o, p_o = _welch_psd(S_orig, t2)
    _, p_4c = _welch_psd(S_4c, t2)
    _, p_s1 = _welch_psd(S_s1, t2)
    _, p_s2 = _welch_psd(S_s2, t2)
    p_ref = np.max(p_o) + 1e-30

    for lbl, p, col, ls in [
        ("Original F3", p_o, "#222222", "-"),
        ("Frozen 4C (aligned)", p_4c, "#777777", "--"),
        ("Physics-Guided (Well Wavelet)", p_s1, "#0055aa", "-"),
        ("Physics-Guided (Statistical Wavelet", p_s2, "#d95f02", "-"),
    ]:
        axes[0].plot(f_o, 10.0 * np.log10(p / p_ref + 1e-12), label=lbl, color=col, ls=ls, lw=1.8)
        axes[1].plot(f_o, np.sqrt(p / p_ref), label=lbl, color=col, ls=ls, lw=1.8)

    for ax in (axes[0], axes[1]):
        ax.axvline(125.0, color="#cc2222", ls=":", lw=1.4, label="4 ms Nyquist (125 Hz)")
        ax.axvspan(60.0, 95.0, color="#eef5ff", alpha=0.8)
        ax.set_xlim(0, 155)
        ax.set_xlabel("Frequency (Hz)")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylim(-65, 5); axes[0].set_ylabel("Relative Power Spectral Density (dB)")
    axes[0].set_title("A. Welch PSD (IL 362, 200–1640 ms)")
    axes[0].legend(loc="lower left", fontsize=8)
    axes[1].set_ylim(0, 1.15); axes[1].set_ylabel("Normalized Amplitude Spectrum")
    axes[1].set_title("B. Linear Amplitude Spectrum (0% >125 Hz)")
    axes[1].text(62, 1.04, "60–95 Hz\nwell-verified\nband", fontsize=7.8, color="#004488")

    # Panel C: Band-by-band 4-well TDR-B coherence (Stage 5 v2)
    bands = ["10_35Hz", "35_60Hz", "60_95Hz", "95_120Hz"]
    b_labels = ["10–35 Hz", "35–60 Hz", "60–95 Hz", "95–120 Hz\n(noise)"]
    b_sub = band_df[(band_df.version == "Stage5_v2") & (band_df.tdr_mode == "opendtect_wlt")]
    m_map = [
        ("Original", "Original_unclipped_rev", "#333333"),
        ("Frozen 4C", "Baseline_4C_aligned_v2", "#888888"),
        ("S1 (v2)", "S1_v2", "#0055aa"),
        ("Physics-Guided (Blind Leave-One-Well-Out)", "S1_LOWO_blind_v2", "#2ca02c"),
        ("S2 (v2)", "S2_v2", "#d95f02"),
    ]
    x_pos = np.arange(len(bands))
    bw = 0.155
    for idx_m, (lbl, mk, col) in enumerate(m_map):
        vals = [float(b_sub[(b_sub.band == b) & (b_sub.method == mk)]["mean_r"].iloc[0]) for b in bands]
        axes[2].bar(x_pos + (idx_m - 2) * bw, vals, width=bw, label=lbl, color=col, alpha=0.9)
    axes[2].axhline(0, color="k", lw=0.8)
    axes[2].set_xticks(x_pos); axes[2].set_xticklabels(b_labels)
    axes[2].set_ylabel("Mean 4-Well Correlation (TDR-B)")
    axes[2].set_title("C. 4-Well Band Coherence (60–95 Hz Gain)")
    axes[2].grid(True, axis="y", alpha=0.3); axes[2].legend(loc="upper right", fontsize=7.6)
    fig.suptitle("Frequency-Domain Validation: Bandwidth Extension Bounded Below 125 Hz & Verified by 4-Well Spectral Coherence")
    p5 = fig_dir / "fig05_frequency_spectrum_comparison.png"
    fig.savefig(p5, dpi=300); plt.close(fig); saved.append(str(p5))

    # =========================================================================
    # FIG 06 — Amplitude Distribution & Bright-Spot Fidelity Comparison
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9), constrained_layout=True)
    bins = np.linspace(-10.5, 10.5, 120)
    for lbl, arr, col, ls in [
        ("Original F3 (unclipped)", S_orig[mt_i], "#222222", "-"),
        ("Frozen 4C (aligned)", S_4c[mt_i], "#777777", "--"),
        ("Physics-Guided (Well Wavelet) (no_clip)", S_s1[mt_i], "#0055aa", "-"),
        ("Physics-Guided (Statistical Wavelet (no_clip)", S_s2[mt_i], "#d95f02", "-"),
    ]:
        hist, edges = np.histogram(arr.ravel(), bins=bins, density=True)
        axes[0].semilogy(0.5 * (edges[:-1] + edges[1:]), hist + 1e-7, label=lbl, color=col, ls=ls, lw=1.7)
    axes[0].axvline(-5.0, color="#cc2222", ls=":", lw=1.1); axes[0].axvline(5.0, color="#cc2222", ls=":", lw=1.1, label="Old v1 ±5.0 hard clip")
    axes[0].set_ylim(1e-6, 1.5); axes[0].set_xlabel("Normalized Seismic Amplitude"); axes[0].set_ylabel("Probability Density (log)")
    axes[0].set_title("A. Full Amplitude Distribution (IL 362, 200–1640 ms)")
    axes[0].grid(True, alpha=0.3); axes[0].legend(loc="lower center", fontsize=7.6)

    # Panel B: Quantile-Quantile plot against Original (0.01% to 99.99%)
    qs = np.concatenate([np.linspace(0.01, 1.0, 40), np.linspace(1.0, 99.0, 60), np.linspace(99.0, 99.99, 40)])
    q_o = np.percentile(S_orig[mt_i], qs)
    axes[1].plot([-10, 10], [-10, 10], "k--", lw=1.0, label="1:1 Exact Preservation")
    for lbl, arr, col in [("Frozen 4C", S_4c[mt_i], "#777777"), ("Physics-Guided (Well Wavelet)", S_s1[mt_i], "#0055aa"), ("Physics-Guided (Statistical Wavelet", S_s2[mt_i], "#d95f02")]:
        axes[1].plot(q_o, np.percentile(arr, qs), lw=1.9, label=lbl, color=col)
    axes[1].set_xlim(-10, 10); axes[1].set_ylim(-10, 10)
    axes[1].set_xlabel("Original Seismic Quantiles (0.01%–99.99%)"); axes[1].set_ylabel("Processed Seismic Quantiles")
    axes[1].set_title("B. Q–Q Fidelity Including Extreme Bright Spots (|S|>5)")
    axes[1].grid(True, alpha=0.3); axes[1].legend(loc="upper left", fontsize=8)

    # Panel C: Bright-spot ablation bar chart (v1 hard_clip vs v2 no_clip vs soft_clip, pooled 4 inlines)
    clip_p = pd.read_csv(s5_tab / "task2_clipping_ablation_pooled.csv")
    c_modes = ["hard_clip_5", "soft_clip", "no_clip"]
    c_lbls = ["v1 Hard Clip\n(±5.0)", "Soft Clip\n(5–7 tanh)", "v2 No Clip\n(Selected)"]
    x_c = np.arange(len(c_modes))
    s1_nrmse = [float(clip_p[(clip_p.clip_mode == cm) & (clip_p.scenario == "S1")]["mean_gt50_enh_nrmse"].iloc[0]) for cm in c_modes]
    s2_nrmse = [float(clip_p[(clip_p.clip_mode == cm) & (clip_p.scenario == "S2")]["mean_gt50_enh_nrmse"].iloc[0]) for cm in c_modes]
    axes[2].bar(x_c - 0.18, s1_nrmse, width=0.34, color="#0055aa", label="Stage 5 S1 (|S|≥5 NRMSE)")
    axes[2].bar(x_c + 0.18, s2_nrmse, width=0.34, color="#d95f02", label="Stage 5 S2 (|S|≥5 NRMSE)")
    for i, (v1, v2) in enumerate(zip(s1_nrmse, s2_nrmse)):
        axes[2].text(i - 0.18, v1 + 0.005, f"{v1:.3f}", ha="center", fontsize=8)
        axes[2].text(i + 0.18, v2 + 0.005, f"{v2:.3f}", ha="center", fontsize=8)
    axes[2].set_xticks(x_c); axes[2].set_xticklabels(c_lbls)
    axes[2].set_ylabel("Bright-Spot (|S| ≥ 5.0) NRMSE vs Original")
    axes[2].set_title("C. Bright-Spot (|S|≥5) NRMSE (4 Well ILs)")
    axes[2].set_ylim(0, 0.28); axes[2].grid(True, axis="y", alpha=0.3); axes[2].legend(loc="upper right", fontsize=8)
    fig.suptitle("Amplitude Preservation & Bright-Spot Fidelity Validation (Stage 5 v2 No-Clipping)")
    p6 = fig_dir / "fig06_amplitude_distribution_comparison.png"
    fig.savefig(p6, dpi=300); plt.close(fig); saved.append(str(p6))

    # =========================================================================
    # FIG 07 — Reflectivity Estimation (R_est — Explicitly Distinguished from S_enh)
    # =========================================================================
    fig = plt.figure(figsize=(15.0, 8.8), constrained_layout=True)
    gs = gridspec.GridSpec(2, 3, width_ratios=[1.25, 1.25, 0.9], figure=fig)
    ax_r1 = fig.add_subplot(gs[0, 0])
    im_r = ax_r1.imshow(R_s1[mt_i], cmap="seismic", vmin=-3.0, vmax=3.0, aspect="auto", extent=ext_i, interpolation="nearest")
    ax_r1.axvline(336, color="k", ls="--", lw=0.9)
    ax_r1.set_title("A. Stage 5 v2 S1 Reflectivity R_est (IL 362, NOT seismic)")
    ax_r1.set_ylabel("TWT (ms)"); ax_r1.set_xlabel("Crossline")
    fig.colorbar(im_r, ax=ax_r1, fraction=0.03, pad=0.015, label="Estimated Reflectivity (norm.)")

    ax_r2 = fig.add_subplot(gs[0, 1])
    im_r2 = ax_r2.imshow(R_s2[mt_i], cmap="seismic", vmin=-3.0, vmax=3.0, aspect="auto", extent=ext_i, interpolation="nearest")
    ax_r2.axvline(336, color="k", ls="--", lw=0.9)
    ax_r2.set_title("B. Stage 5 v2 S2 Reflectivity R_est (IL 362, NOT seismic)")
    ax_r2.set_xlabel("Crossline")
    fig.colorbar(im_r2, ax=ax_r2, fraction=0.03, pad=0.015, label="Estimated Reflectivity (norm.)")

    ax_r3 = fig.add_subplot(gs[0, 2])
    rbins = np.linspace(-4.0, 4.0, 90)
    h1, re = np.histogram(R_s1[mt_i].ravel(), bins=rbins, density=True)
    h2, _ = np.histogram(R_s2[mt_i].ravel(), bins=rbins, density=True)
    ax_r3.semilogy(0.5 * (re[:-1] + re[1:]), h1 + 1e-6, color="#0055aa", lw=1.8, label="S1 R_est (pos 36.6%, neg 36.9%)")
    ax_r3.semilogy(0.5 * (re[:-1] + re[1:]), h2 + 1e-6, color="#d95f02", lw=1.8, label="S2 R_est (pos 36.5%, neg 36.5%)")
    ax_r3.axvline(0, color="k", ls=":", lw=0.9)
    ax_r3.set_title("C. Balanced R_est Polarity")
    ax_r3.set_xlabel("Estimated Reflectivity (norm.)"); ax_r3.set_ylabel("Density (log)")
    ax_r3.grid(True, alpha=0.3); ax_r3.legend(loc="lower center", fontsize=7.6)

    # Bottom row: Zoom comparison R_est vs S_enh + single-trace wiggle at F02-1 (XL 336)
    ax_r4 = fig.add_subplot(gs[1, 0])
    im_z1 = ax_r4.imshow(R_s1[np.ix_(mt_z, mx_z)], cmap="seismic", vmin=-3.0, vmax=3.0, aspect="auto", extent=ext_z, interpolation="nearest")
    ax_r4.axvline(336, color="k", ls="--", lw=1.0)
    ax_r4.set_title("D. Zoom: S1 Raw Reflectivity R_est (8 ms thin-bed sharp)")
    ax_r4.set_ylabel("TWT (ms)"); ax_r4.set_xlabel("Crossline")
    fig.colorbar(im_z1, ax=ax_r4, fraction=0.03, pad=0.015)

    ax_r5 = fig.add_subplot(gs[1, 1])
    im_z2 = ax_r5.imshow(S_s1[np.ix_(mt_z, mx_z)], cmap="RdBu_r", vmin=-VCLIP, vmax=VCLIP, aspect="auto", extent=ext_z, interpolation="bilinear")
    ax_r5.axvline(336, color="k", ls="--", lw=1.0)
    ax_r5.set_title("E. Zoom: S1 Enhanced Seismic S_enh = W_target * R_est")
    ax_r5.set_xlabel("Crossline")
    fig.colorbar(im_z2, ax=ax_r5, fraction=0.03, pad=0.015)

    ax_r6 = fig.add_subplot(gs[1, 2])
    ix336 = int(np.argmin(np.abs(xl - 336)))
    mt_w = (t2 >= 750.0) & (t2 <= 1150.0)
    ax_r6.plot(S_orig[mt_w, ix336], t2[mt_w], color="#444444", lw=1.1, label="Original S_obs")
    ax_r6.plot(S_s1[mt_w, ix336] + 4.0, t2[mt_w], color="#0055aa", lw=1.2, label="S1 S_enh (+4)")
    ax_r6.plot(R_s1[mt_w, ix336] + 8.0, t2[mt_w], color="#cc2222", lw=1.1, label="S1 R_est (+8)")
    ax_r6.invert_yaxis()
    ax_r6.set_title("F. F02-1 Trace: S_obs, S_enh, R_est")
    ax_r6.set_xlabel("Offset Amplitude"); ax_r6.set_ylabel("TWT (ms)")
    ax_r6.grid(True, alpha=0.3); ax_r6.legend(loc="lower right", fontsize=7.5)
    fig.suptitle("Dual-Output Architecture: Sparse Reflectivity Estimation (R_est) Explicitly Separated from Band-Limited Enhanced Seismic (S_enh)")
    p7 = fig_dir / "fig07_reflectivity_estimation.png"
    fig.savefig(p7, dpi=300); plt.close(fig); saved.append(str(p7))

    # =========================================================================
    # FIG 08 — Reflectivity Uncertainty Map (Wavelet Epistemic + Residual Aleatoric)
    # =========================================================================
    # Compute ensemble std across the 6 reversed wavelet scenarios (epistemic sigma_wav) directly from saved R_est
    r_stack = np.stack([
        R_s1, R_s2,
        np.load(s5_out / "S3_well_phase/il362_S3_m30_R_est.npy").astype(np.float64),
        np.load(s5_out / "S3_well_phase/il362_S3_p30_R_est.npy").astype(np.float64),
        np.load(s5_out / "S4_statistical_phase/il362_S4_m30_R_est.npy").astype(np.float64),
        np.load(s5_out / "S4_statistical_phase/il362_S4_p30_R_est.npy").astype(np.float64),
    ], axis=0)
    sigma_wav = np.std(r_stack, axis=0)
    sigma_res_s1 = np.sqrt(np.maximum(U_s1**2 - sigma_wav**2, 0.0))

    fig = plt.figure(figsize=(15.0, 8.6), constrained_layout=True)
    gs = gridspec.GridSpec(2, 3, width_ratios=[1.15, 1.15, 0.9], figure=fig)
    u_panels = [
        (0, 0, "A. Total Reflectivity Uncertainty R_uncertainty (S1)", U_s1[mt_i], 1.2),
        (0, 1, "B. Total Reflectivity Uncertainty R_uncertainty (S2)", U_s2[mt_i], 1.2),
        (1, 0, "C. Epistemic Wavelet-Ensemble Spread (σ_wav, 6 scenarios)", sigma_wav[mt_i], 1.0),
        (1, 1, "D. Local Forward-Residual Uncertainty (σ_res, S1)", sigma_res_s1[mt_i], 1.0),
    ]
    for r, c, ttl, arr, vm in u_panels:
        ax = fig.add_subplot(gs[r, c])
        im = ax.imshow(arr, cmap="magma", vmin=0.0, vmax=vm, aspect="auto", extent=ext_i, interpolation="bilinear")
        ax.axvline(336, color="cyan", ls="--", lw=0.9)
        ax.set_title(ttl)
        if c == 0:
            ax.set_ylabel("TWT (ms)")
        if r == 1:
            ax.set_xlabel("Crossline")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.015, label="Uncertainty σ (norm.)")

    ax_p1 = fig.add_subplot(gs[:, 2])
    ax_p1.plot(np.mean(U_s1, axis=1), t2, color="#0055aa", lw=1.9, label="S1 Total R_uncertainty")
    ax_p1.plot(np.mean(U_s2, axis=1), t2, color="#d95f02", lw=1.9, label="S2 Total R_uncertainty")
    ax_p1.plot(np.mean(sigma_wav, axis=1), t2, color="#2ca02c", ls="--", lw=1.5, label="Epistemic σ_wav")
    ax_p1.plot(np.mean(sigma_res_s1, axis=1), t2, color="#9467bd", ls=":", lw=1.5, label="Aleatoric σ_res (S1)")
    ax_p1.axhline(200, color="k", ls=":", lw=0.9); ax_p1.axhline(1640, color="k", ls=":", lw=0.9)
    ax_p1.invert_yaxis()
    ax_p1.set_title("E. Depth-Time Uncertainty Profile\n(Mean Across XL 300–1250)")
    ax_p1.set_xlabel("Mean Uncertainty σ (norm.)"); ax_p1.set_ylabel("Two-Way Time (ms)")
    ax_p1.grid(True, alpha=0.3); ax_p1.legend(loc="lower right", fontsize=8)
    fig.suptitle("Reflectivity Uncertainty Quantification on IL 362: Total σ = √(σ_wavelet² + σ_residual²)")
    p8 = fig_dir / "fig08_reflectivity_uncertainty_map.png"
    fig.savefig(p8, dpi=300); plt.close(fig); saved.append(str(p8))

    # =========================================================================
    # FIG 09 — Confidence Score & Uncertainty Mask (S1, S2, & S5 Polarity Control)
    # =========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.6), constrained_layout=True)
    c_specs = [
        (0, 0, "A. S1 Confidence (in-mask 0.545)", C_s1[mt_i], "viridis", 0, 1),
        (0, 1, "B. S2 Confidence (in-mask 0.614)", C_s2[mt_i], "viridis", 0, 1),
        (0, 2, "C. S5 Control (mean 0.033 — REJECTED)", C_s5[mt_i], "viridis", 0, 1),
        (1, 0, "D. S1 Mask (45.0% cov., 98.4% strong)", M_s1[mt_i].astype(float), "Greens", 0, 1),
        (1, 1, "E. S2 Mask (52.7% cov., 98.9% strong)", M_s2[mt_i].astype(float), "Greens", 0, 1),
    ]
    for r, c, ttl, arr, cmap, vmin, vmax in c_specs:
        ax = axes[r, c]
        im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", extent=ext_i, interpolation="nearest")
        ax.axvline(336, color="white" if cmap == "viridis" else "k", ls="--", lw=0.9)
        ax.set_title(ttl)
        if c == 0:
            ax.set_ylabel("TWT (ms)")
        if r == 1:
            ax.set_xlabel("Crossline")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.015)

    # Panel F: Masked High-Confidence S1 Reflectivity Zoom around F02-1
    ax_f = axes[1, 2]
    R_masked = np.where(M_s1, R_s1, np.nan)
    ax_f.set_facecolor("#e6e6e6")
    im_mf = ax_f.imshow(R_masked[np.ix_(mt_z, mx_z)], cmap="seismic", vmin=-3.0, vmax=3.0, aspect="auto", extent=ext_z, interpolation="nearest")
    ax_f.axvline(336, color="k", ls="--", lw=1.0)
    ax_f.set_title("F. Masked S1 R_est (gray = uncertain)")
    ax_f.set_xlabel("Crossline (F02-1 clinoform zoom)"); ax_f.set_ylabel("TWT (ms)")
    fig.colorbar(im_mf, ax=ax_f, fraction=0.03, pad=0.015)
    fig.suptitle("Uncertainty-Aware Interpretation Gating: Confidence Maps, Masks & S5 Wrong-Polarity Rejection")
    p9 = fig_dir / "fig09_confidence_and_uncertainty_mask.png"
    fig.savefig(p9, dpi=300); plt.close(fig); saved.append(str(p9))

    # =========================================================================
    # FIG 10 — Four-Well Validation (F02-1, F03-2, F03-4, F06-1: Logs, Synthetics, TDR-B vs TDR-A)
    # =========================================================================
    fig = plt.figure(figsize=(15.5, 9.8), constrained_layout=True)
    gs = gridspec.GridSpec(2, 4, height_ratios=[1.55, 0.9], figure=fig)
    syn_dir = root / "notebooks/audit/wavelet_calibration/synthetics"
    tr_dir = s6_dir / "outputs/transects_survey_wide"
    w_tgt_4ms, _ = build_target_broadband_wavelet(dt_ms=4.0, length=31, f1=6.0, f2=12.0, f3=78.0, f4=96.0)
    well_list = ["F02-1", "F03-2", "F03-4", "F06-1"]

    for idx_w, well in enumerate(well_list):
        ax = fig.add_subplot(gs[0, idx_w])
        tag = well.replace("-", "_")
        il_num = int(cfg6["wells"][well]["inline"])
        w_xl = int(cfg6["wells"][well]["crossline"])

        # Load well synthetic on TDR-B (opendtect_wlt) & processed traces from Stage 6 transect
        ws = np.load(syn_dir / f"{tag}_synthetics_opendtect_wlt.npz")
        t4 = ws["times_ms"].astype(np.float64)
        s_well_bb = fftconvolve(ws["reflectivity_zero_filled"], w_tgt_4ms, mode="same")
        mw = (t4 >= 600.0) & (t4 <= 1300.0)
        s_well_n = s_well_bb[mw] / (np.std(s_well_bb[mw]) + 1e-12)

        npz = np.load(tr_dir / f"il{il_num:03d}_v2_3d_transect.npz")
        ix_w = int(np.argmin(np.abs(npz["xl_present"] - w_xl)))
        tr_o = -npz["Orig"][::2, ix_w].astype(np.float64)[mw]
        tr_4c = -npz["Frozen_4C_aligned"][::2, ix_w].astype(np.float64)[mw]
        tr_s1 = -npz["S1_v2_enh"][::2, ix_w].astype(np.float64)[mw]
        tr_o /= (np.std(tr_o) + 1e-12)
        tr_4c /= (np.std(tr_4c) + 1e-12)
        tr_s1 /= (np.std(tr_s1) + 1e-12)

        # Load AI log mapped via TDR-B
        src = pipeline.well_sources(cfg_wt, well)
        d_las, _, _ = pipeline._logs(cfg_wt, src)
        d_las, _ = logqc.log_qc(d_las, cfg_wt.log_qc)
        wlt = wt_io.read_opendtect_d2t(src["opendtect_wlt"])
        wlt = wlt[np.argsort(wlt[:, 0])]
        _, ui = np.unique(wlt[:, 0], return_index=True)
        wlt = wlt[ui]
        t_log = np.interp(d_las.depth_m.to_numpy(float), wlt[:, 0], wlt[:, 1]) * 1e3
        ai = d_las.ai_calc.to_numpy(float) / 1e6
        fin = np.isfinite(ai) & np.isfinite(t_log)
        ai_t4 = np.interp(t4[mw], t_log[fin], ai[fin], left=np.nan, right=np.nan)
        ai_z = (ai_t4 - np.nanmean(ai_t4)) / (np.nanstd(ai_t4) + 1e-12)

        # Wiggle tracks side by side: AI, Well Syn, Orig, 4C, S1
        ax.plot(ai_z * 0.65 - 4.0, t4[mw], color="#1b9e77", lw=1.1, label="AI (z-score)")
        ax.plot(s_well_n * 0.75 + 0.0, t4[mw], color="k", lw=1.3, label="Well BB Syn")
        ax.fill_betweenx(t4[mw], 0.0, s_well_n * 0.75, where=s_well_n > 0, color="#cc3333", alpha=0.25)
        ax.plot(tr_o * 0.75 + 3.5, t4[mw], color="#444444", lw=1.1, label="Original F3")
        ax.plot(tr_4c * 0.75 + 7.0, t4[mw], color="#888888", lw=1.1, label="Frozen 4C")
        ax.plot(tr_s1 * 0.75 + 10.5, t4[mw], color="#0055aa", lw=1.25, label="Stage 5 v2 S1")
        ax.fill_betweenx(t4[mw], 10.5, tr_s1 * 0.75 + 10.5, where=tr_s1 > 0, color="#0055aa", alpha=0.25)

        # Overlay OpendTect horizon TWTs
        hz_w = hz_df[(hz_df.well == well) & (hz_df.n_points > 0)]
        for _, hr in hz_w.iterrows():
            th = float(hr["twt_idw_ms"])
            if 610 <= th <= 1290:
                ax.axhline(th, color="#aa6600", ls=":", lw=0.9, alpha=0.75)
                ax.text(-5.8, th - 4, str(hr["horizon"]), fontsize=7.0, color="#884400")

        # Annotate TDR-B correlation from verified Stage 5 v2 table
        r_o = float(well_det[(well_det.well == well) & (well_det.tdr_mode == "opendtect_wlt") & (well_det.method == "Original_unclipped_rev")]["corr_well_bb"].iloc[0])
        r_s1 = float(well_det[(well_det.well == well) & (well_det.tdr_mode == "opendtect_wlt") & (well_det.method == "S1_v2")]["corr_well_bb"].iloc[0])
        r_lo = float(well_det[(well_det.well == well) & (well_det.tdr_mode == "opendtect_wlt") & (well_det.method == "S1_LOWO_blind_v2")]["corr_well_bb"].iloc[0])
        ax.set_xticks([-4.0, 0.0, 3.5, 7.0, 10.5])
        ax.set_xticklabels(["AI", "Well", "Orig", "4C", "S1"], fontsize=8)
        ax.set_xlim(-6.2, 13.0); ax.invert_yaxis()
        ax.set_title(f"{well} (IL {il_num}, XL {w_xl})\nr_orig={r_o:.3f} | S1={r_s1:.3f} (LOWO={r_lo:.3f})")
        if idx_w == 0:
            ax.set_ylabel("Two-Way Time (ms, TDR-B)")
        ax.grid(True, axis="y", alpha=0.25)

    # Bottom left (cols 0-1): Per-well TDR-B correlation grouped bars
    ax_b1 = fig.add_subplot(gs[1, :2])
    m_bars = [
        ("Original", "Original_unclipped_rev", "#333333"),
        ("Frozen 4C", "Baseline_4C_aligned_v2", "#888888"),
        ("Stage 5 v2 S1", "S1_v2", "#0055aa"),
        ("Physics-Guided (Blind Leave-One-Well-Out)", "S1_LOWO_blind_v2", "#2ca02c"),
        ("Stage 5 v2 S2", "S2_v2", "#d95f02"),
    ]
    xw = np.arange(len(well_list))
    for i_m, (lbl, mk, col) in enumerate(m_bars):
        vals = [float(well_det[(well_det.well == w) & (well_det.tdr_mode == "opendtect_wlt") & (well_det.method == mk)]["corr_well_bb"].iloc[0]) for w in well_list]
        ax_b1.bar(xw + (i_m - 2) * 0.155, vals, width=0.15, label=lbl, color=col)
    ax_b1.set_xticks(xw); ax_b1.set_xticklabels(["F02-1\n(CALI ok)", "F03-2\n(IL 722*)", "F03-4\n(4.1m KB!)", "F06-1\n(CS<1221ms)"])
    ax_b1.set_ylabel("Well-to-Seismic Correlation (TDR-B)")
    ax_b1.set_title("Per-Well TDR-B Validation (4/4 p<0.05; 0/4 Boot Δr>0 vs Orig)")
    ax_b1.grid(True, axis="y", alpha=0.3); ax_b1.legend(loc="upper left", ncol=3, fontsize=7.6)

    # Bottom right (cols 2-3): TDR-B vs TDR-A Sensitivity Comparison (4-well means)
    ax_b2 = fig.add_subplot(gs[1, 2:])
    wr_v2 = well_reg[well_reg.version == "Stage5_v2"]
    m_sens = [
        ("Original", "Original_unclipped_rev"),
        ("Frozen 4C", "Baseline_4C_aligned_v2"),
        ("S1 (v2)", "S1_v2"),
        ("S1 LOWO", "S1_LOWO_blind_v2"),
        ("S2 (v2)", "S2_v2"),
        ("S5 CTRL", "S5_v2"),
    ]
    xs = np.arange(len(m_sens))
    vb = [float(wr_v2[(wr_v2.tdr_mode == "opendtect_wlt") & (wr_v2.method == mk)]["mean_r"].iloc[0]) for _, mk in m_sens]
    va = [float(wr_v2[(wr_v2.tdr_mode == "checkshot_sonic_drift") & (wr_v2.method == mk)]["mean_r"].iloc[0]) for _, mk in m_sens]
    ax_b2.bar(xs - 0.18, vb, width=0.35, color="#0055aa", label="TDR-B (OpendTect .wlt, mean)")
    ax_b2.bar(xs + 0.18, va, width=0.35, color="#e6ab02", label="TDR-A (Checkshot+Sonic Drift, mean)")
    ax_b2.axhline(0, color="k", lw=0.9)
    ax_b2.set_xticks(xs); ax_b2.set_xticklabels([x[0] for x in m_sens])
    ax_b2.set_ylabel("4-Well Mean Correlation")
    ax_b2.set_title("TDR Uncertainty Sensitivity: TDR-B vs TDR-A (10.8–36.5 ms Shift)")
    ax_b2.grid(True, axis="y", alpha=0.3); ax_b2.legend(loc="lower left", fontsize=8)
    fig.suptitle("Four-Well Independent Validation (F02-1, F03-2, F03-4, F06-1): Waveform Alignment, Blind LOWO Check & TDR Sensitivity")
    p10 = fig_dir / "fig10_four_well_validation.png"
    fig.savefig(p10, dpi=300); plt.close(fig); saved.append(str(p10))

    # =========================================================================
    # FIG 11 — Geological Interpretation Comparison (3 Structural Zones + Fault/Discontinuity)
    # =========================================================================
    fig, axes = plt.subplots(3, 4, figsize=(15.2, 10.2), constrained_layout=True)
    # Row 0: Zone 2 Eastern Bright-Spot & Faulted Package (500-1050 ms, XL 700-1050)
    mt_z2 = (t2 >= 500.0) & (t2 <= 1050.0); mx_z2 = (xl >= 700) & (xl <= 1050)
    ext_z2 = [xl[mx_z2][0], xl[mx_z2][-1], t2[mt_z2][-1], t2[mt_z2][0]]
    # Row 1: Local Discontinuity Attribute D = 1 - Semblance_3tr on Zone 2 (Fault/Edge Preservation!)
    # Row 2: Zone 3 Deep Salt-Related Deformation & Bright Anomalies (1300-1640 ms, XL 600-1000)
    mt_z3 = (t2 >= 1300.0) & (t2 <= 1640.0); mx_z3 = (xl >= 600) & (xl <= 1000)
    ext_z3 = [xl[mx_z3][0], xl[mx_z3][-1], t2[mt_z3][-1], t2[mt_z3][0]]

    g_cols = [("Original F3", S_orig), ("Frozen 4C (aligned)", S_4c), ("Physics-Guided (Well Wavelet)", S_s1), ("Physics-Guided (Statistical Wavelet", S_s2)]
    for col, (lbl, sec) in enumerate(g_cols):
        sub2 = sec[np.ix_(mt_z2, mx_z2)]
        im_a = axes[0, col].imshow(sub2, cmap="RdBu_r", vmin=-VCLIP, vmax=VCLIP, aspect="auto", extent=ext_z2, interpolation="bilinear")
        axes[0, col].set_title(f"{lbl}\nZone 2: Bright-Spot/Fault (500–1050 ms)", fontsize=9.5)
        axes[0, col].set_xlabel("Crossline (700–1050)")
        if col == 0:
            axes[0, col].set_ylabel("TWT (ms)")

        D2 = _local_disc(sub2)
        im_d = axes[1, col].imshow(D2, cmap="inferno", vmin=0.0, vmax=0.55, aspect="auto", extent=ext_z2, interpolation="bilinear")
        axes[1, col].set_title("Zone 2 Discontinuity D = 1 − Semblance", fontsize=9.5)
        axes[1, col].set_xlabel("Crossline (700–1050)")
        if col == 0:
            axes[1, col].set_ylabel("TWT (ms)")

        sub3 = sec[np.ix_(mt_z3, mx_z3)]
        im_b = axes[2, col].imshow(sub3, cmap="RdBu_r", vmin=-VCLIP, vmax=VCLIP, aspect="auto", extent=ext_z3, interpolation="bilinear")
        axes[2, col].set_title("Zone 3: Deep Salt (1300–1640 ms)", fontsize=9.5)
        axes[2, col].set_xlabel("Crossline (600–1000)")
        if col == 0:
            axes[2, col].set_ylabel("TWT (ms)")

    fig.colorbar(im_a, ax=axes[0, :], fraction=0.015, pad=0.012, label="Seismic Amp (±3.5)")
    fig.colorbar(im_d, ax=axes[1, :], fraction=0.015, pad=0.012, label="Discontinuity (1−S)")
    fig.colorbar(im_b, ax=axes[2, :], fraction=0.015, pad=0.012, label="Seismic Amp (±3.5)")
    fig.suptitle("Geological Interpretation Comparison (IL 362): Eastern Bright-Spot/Fault Package, Discontinuity Preservation & Deep Deformation")
    p11 = fig_dir / "fig11_geological_interpretation_comparison.png"
    fig.savefig(p11, dpi=300); plt.close(fig); saved.append(str(p11))

    # =========================================================================
    # FIG 12 — Quantitative Performance Scorecard & Scientific Falsification Summary
    # =========================================================================
    fig = plt.figure(figsize=(15.5, 9.2), constrained_layout=True)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.05, 1.0], figure=fig)

    # Panel A: Normalized Scorecard Heatmap (Original, Frozen 4C, S1 v2, S2 v2)
    ax_h = fig.add_subplot(gs[0, 0])
    m_order = ["Original", "Frozen_4C_aligned", "Stage5_v2_S1", "Stage5_v2_S2"]
    b_sub4 = bench_df.set_index("method").loc[m_order]
    score_specs = [
        ("A. ACF FWHM (ms, ↓ better)", "A_il362_acf_fwhm_ms", False),
        ("A. Syn Min-Sep S1 (ms, ↓)", "A_syn_thinbed_min_sep_S1_ms", False),
        ("A. Syn Min-Sep S2 (ms, ↓)", "A_syn_thinbed_min_sep_S2_ms", False),
        ("B. Syn Thin-Bed SNR S1 (dB, ↑)", "B_syn_thinbed_snr_S1_db", True),
        ("B. Syn Thin-Bed SNR S2 (dB, ↑)", "B_syn_thinbed_snr_S2_db", True),
        ("B. Bright >5 NRMSE (↓)", "B_bright_gt5_nrmse", False),
        ("B. Forward Rec. Corr (↑)", "B_il362_rec_corr", True),
        ("C. 3D Inline Adj. Corr (↑)", "C_3d_inline_adj_corr", True),
        ("C. 3D 3×3 Semblance (↑)", "C_3d_semblance_3x3", True),
        ("D. 4-Well TDR-B Mean r (↑)", "D_4well_tdrB_mean_r", True),
        ("D. 4-Well 60–95 Hz Coh (↑)", "D_4well_tdrB_coh_60_95hz", True),
    ]
    mat_raw = np.zeros((len(score_specs), len(m_order)))
    mat_norm = np.zeros_like(mat_raw)
    for i, (_, col, higher_better) in enumerate(score_specs):
        vals = b_sub4[col].to_numpy(dtype=float)
        mat_raw[i] = vals
        lo, hi = np.nanmin(vals), np.nanmax(vals)
        if hi - lo < 1e-12:
            mat_norm[i] = 0.5
        else:
            mat_norm[i] = (vals - lo) / (hi - lo) if higher_better else (hi - vals) / (hi - lo)
    im_h = ax_h.imshow(mat_norm, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax_h.set_yticks(range(len(score_specs))); ax_h.set_yticklabels([s[0] for s in score_specs], fontsize=8.3)
    ax_h.set_xticks(range(len(m_order))); ax_h.set_xticklabels(["Original\nF3", "Frozen 4C\n(Aligned)", "Stage 5 v2\nS1 (Well)", "Stage 5 v2\nS2 (Stat)"])
    for i, (s_lbl, _, _) in enumerate(score_specs):
        for j in range(len(m_order)):
            v = mat_raw[i, j]
            if "(ms," in s_lbl or "(dB," in s_lbl:
                txt = f"{v:.2f}"
            else:
                txt = f"{v:.3f}"
            ax_h.text(j, i, txt, ha="center", va="center", fontsize=8.0, fontweight="bold",
                      color="black" if 0.22 <= mat_norm[i, j] <= 0.85 else "white")
    ax_h.set_title("A. Unified Multi-Domain Scorecard (Green = Best in Row)")
    fig.colorbar(im_h, ax=ax_h, fraction=0.03, pad=0.015, label="Row-Normalized Rank (0=Worst, 1=Best)")

    # Panel B: Synthetic Thin-Bed SNR & False-Peak Trade-off
    ax_tb = fig.add_subplot(gs[0, 1])
    tb_s1_m = [
        ("Original", "Original", "Stage5_v1_or_Base", "#333333"),
        ("Frozen 4C", "Baseline_4C_aligned", "Stage5_v1_or_Base", "#888888"),
        ("PureVar (no 4C)", "PureVar_matched", "Stage5_v1_or_Base", "#9467bd"),
        ("Stage 5 v2 S1", "Stage5_v2_S1", "Stage5_v2", "#0055aa"),
        ("Stage 5 v2 S2", "Stage5_v2_S2", "Stage5_v2", "#d95f02"),
    ]
    for lbl, mn, ver, col in tb_s1_m:
        r1 = tb_df[(tb_df.gt_wavelet == "S1") & (tb_df.method == mn) & (tb_df.version == ver)].iloc[0]
        r2 = tb_df[(tb_df.gt_wavelet == "S2") & (tb_df.method == mn) & (tb_df.version == ver)].iloc[0]
        ax_tb.scatter(r1["mean_false_per_tr"], r1["mean_gt_snr_db"], s=110, color=col, marker="o", edgecolors="k", label=f"{lbl} (W=S1)")
        ax_tb.scatter(r2["mean_false_per_tr"], r2["mean_gt_snr_db"], s=110, color=col, marker="^", edgecolors="k")
        ax_tb.annotate(lbl, (r1["mean_false_per_tr"] + 0.04, r1["mean_gt_snr_db"] + 0.15), fontsize=7.8, color=col, fontweight="bold")
    ax_tb.set_xlabel("False Reflector Peaks / Trace (↓ Better)"); ax_tb.set_ylabel("Ground-Truth Thin-Bed SNR (dB, ↑ Better)")
    ax_tb.set_title("B. Synthetic Thin-Bed: SNR vs False Peaks\n(Circles = W_S1, Triangles = W_S2; Upper-Left = Best)")
    ax_tb.grid(True, alpha=0.3); ax_tb.set_xlim(0.1, 2.45); ax_tb.set_ylim(0.5, 12.5)

    # Panel C: Task 4 Scientific Falsification — 11 Adversarial Failure-Mode Tests (Bottom Spanning Both Columns!)
    ax_f = fig.add_subplot(gs[1, :])
    fp = fals_piv.copy()
    y_pos = np.arange(len(fp))
    ax_f.barh(y_pos - 0.25, fp["Original"], height=0.24, color="#444444", label="Original Seismic")
    ax_f.barh(y_pos, fp["Frozen_4C_aligned"], height=0.24, color="#999999", label="Frozen 4C (Aligned)")
    ax_f.barh(y_pos + 0.25, fp["Stage5_v2_S1"], height=0.24, color="#0055aa", label="Physics-Guided (Well Wavelet)")
    ax_f.axvline(0.0, color="k", lw=0.9)
    ax_f.axvline(2.0, color="#cc2222", ls="--", lw=1.1, label="Failure Threshold (2 dB)")
    ax_f.set_yticks(y_pos)
    ax_f.set_yticklabels([f"{r['test_id']}  [{r['status']}]" for _, r in fp.iterrows()], fontsize=7.6)
    ax_f.invert_yaxis()
    ax_f.set_xlabel("Ground-Truth Reconstruction SNR (dB) Under Adversarial Stress Conditions")
    ax_f.set_title("C. Task 4 Scientific Falsification Suite (11 Stress Categories — Explicit Failure Modes Documented)")
    ax_f.grid(True, axis="x", alpha=0.3); ax_f.legend(loc="upper right", ncol=2, fontsize=8.2, framealpha=0.95)
    fig.suptitle("Stage 6 Final Quantitative Performance Scorecard & Scientific Falsification Summary")
    p12 = fig_dir / "fig12_quantitative_performance_scorecard.png"
    fig.savefig(p12, dpi=300); plt.close(fig); saved.append(str(p12))

    print(f"Generated {len(saved)}/12 publication-quality 300-DPI figures in {fig_dir}:")
    for s in saved:
        print(f"  - {Path(s).name}")
    return saved


if __name__ == "__main__":
    ROOT = pipeline.find_project_root()
    generate_all_stage6_figures(ROOT)

