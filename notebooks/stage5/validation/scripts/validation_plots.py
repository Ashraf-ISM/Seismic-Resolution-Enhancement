"""Publication-quality 300 DPI visualization suite for Stage 5 Scientific Validation (Tasks 1-6)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.8,
        "figure.titlesize": 12,
        "figure.titleweight": "bold",
    }
)


def _annot_heatmap(ax, df: pd.DataFrame, cmap: str, vmin: float, vmax: float, title: str, cbar_label: str, fmt: str = ".3f", highlight_diag_min: bool = False):
    arr = df.to_numpy(dtype=float)
    im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    n = len(df)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(df.columns, rotation=30, ha="right")
    ax.set_yticklabels(df.index)
    ax.set_title(title)
    mid = 0.5 * (vmin + vmax)
    for i in range(n):
        row_min_j = int(np.argmin(arr[i]))
        for j in range(n):
            val = arr[i, j]
            frac = (val - vmin) / (vmax - vmin + 1e-12)
            if cmap in ("RdBu_r", "coolwarm"):
                txt_col = "white" if abs(val) > 0.65 * max(abs(vmin), abs(vmax)) else "black"
            elif cmap in ("magma", "viridis", "inferno", "plasma"):
                txt_col = "white" if frac < 0.62 else "black"
            else:  # light-to-dark e.g. YlOrRd
                txt_col = "white" if frac > 0.58 else "black"
            lbl = f"{val:{fmt}}"
            if highlight_diag_min and j == row_min_j:
                lbl = f"*{lbl}*"
            ax.text(j, i, lbl, ha="center", va="center", fontsize=7.5, color=txt_col, fontweight="bold" if (highlight_diag_min and j == row_min_j) else "normal")
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(cbar_label, fontsize=8)
    return im


def plot_val_fig01_sensitivity(t1: dict, out_path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.0))
    _annot_heatmap(
        axes[0, 0], t1["corr_S"], "viridis", 0.65, 1.00,
        "(A) Pairwise Enhanced Seismic Correlation (S_enh, IL 362)", "Pearson r", ".3f"
    )
    _annot_heatmap(
        axes[0, 1], t1["corr_R"], "RdBu_r", -1.00, 1.00,
        "(B) Pairwise Reflectivity Correlation (R_est — exposes S5 flip!)", "Pearson r", ".3f"
    )
    _annot_heatmap(
        axes[1, 0], t1["rms_diff_S_norm"], "magma", 0.0, 0.75,
        "(C) Pairwise Normalized RMS Difference (||S_i - S_j|| / RMS_orig)", "Norm. RMS Diff", ".3f"
    )
    _annot_heatmap(
        axes[1, 1], t1["cross_wav_nrmse"], "YlOrRd", 0.10, 1.00,
        "(D) Cross-Wavelet Forward Residual NRMSE(W_j * R_i, S_obs)\n(*row minimum strictly on diagonal j=i for 7/7 scenarios*)",
        "Forward NRMSE", ".3f", highlight_diag_min=True
    )
    axes[1, 1].set_xlabel("Forward Test Wavelet W_j")
    axes[1, 1].set_ylabel("Saved Scenario Reflectivity R_i")

    fig.suptitle("Task 1: Stage 5 Scenario Sensitivity Matrices & Independent Wavelet Provenance Proof (IL 362)", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_val_fig02_model_physics_audit(t2: dict, t2_ms: np.ndarray, xl: np.ndarray, out_path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))

    # (A) Trace comparison at F02-1 (XL 336) over 700-1150 ms: Original vs 4C_rev vs Stage5_S1 vs PureVar_S1
    ax = axes[0, 0]
    ix = int(np.argmin(np.abs(xl - 336)))
    mt = (t2_ms >= 750.0) & (t2_ms <= 1100.0)
    tt = t2_ms[mt]
    arrs = t2["arrays"]
    tracks = [
        ("Original\nF3", arrs["S_obs"][mt, ix], "#222222"),
        ("4C_rev\n(no opt)", arrs["S_4c_rev_enh"][mt, ix], "#3b82f6"),
        ("Stage5 S1\n(4C+phys)", arrs["S1_saved"][mt, ix], "#059669"),
        ("PureVar S1\n(no 4C)", arrs["PureVar_S1_enh"][mt, ix], "#dc2626"),
        ("Stage5 S2\n(stat)", arrs["S2_saved"][mt, ix], "#7c3aed"),
    ]
    for k, (lbl, tr, col) in enumerate(tracks):
        x0 = k * 3.8
        tr_s = tr / (np.percentile(np.abs(arrs["S_obs"][mt, ix]), 99) + 1e-12) * 1.4
        ax.plot(x0 + tr_s, tt, color=col, lw=1.0)
        ax.fill_betweenx(tt, x0, x0 + np.maximum(tr_s, 0), color=col, alpha=0.30)
        ax.axvline(x0, color="#cccccc", lw=0.5, ls="--")
    ax.set_xticks([k * 3.8 for k in range(len(tracks))])
    ax.set_xticklabels([t[0] for t in tracks])
    ax.invert_yaxis()
    ax.set_ylabel("Two-Way Time (ms)")
    ax.set_title("(A) Pretrained 4C vs Stage 5 vs Pure Variational (IL 362, XL 336)")
    ax.grid(axis="y", alpha=0.25)

    # (B) Ablation metric comparison
    ax = axes[0, 1]
    ab = t2["ab_df"]
    pick = [
        ("Original", "Orig"),
        ("Baseline_4C_rev_aligned (flipped 4C, no opt, W=S1)", "4C_rev\n(W=S1)"),
        ("Stage5_S1 (4C prior + physics opt)", "Stage5\nS1"),
        ("PureVar_S1_zeroinit (lam_prior=0, NO 4C)", "PureVar\nS1"),
        ("Stage5_S2 (4C prior + physics opt)", "Stage5\nS2"),
        ("PureVar_S2_zeroinit (lam_prior=0, NO 4C)", "PureVar\nS2"),
    ]
    sub = pd.DataFrame([ab.loc[ab.scenario == full].iloc[0] for full, _ in pick])
    x = np.arange(len(pick))
    w = 0.24
    ax.bar(x - w, sub["rec_corr"], width=w, label="Forward Recon r", color="#2563eb")
    ax.bar(x, sub["rms_ratio_vs_orig"], width=w, label="RMS Ratio vs Orig", color="#10b981")
    ax.bar(x + w, sub["lateral_adj_corr"], width=w, label="Lateral Adj. r", color="#f59e0b")
    ax.axhline(1.0, color="black", ls="--", lw=0.8, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([short for _, short in pick])
    ax.set_ylim(0.70, 1.20)
    ax.set_ylabel("Metric Value")
    ax.set_title("(B) Ablation: 4C Prior Stabilizes RMS & Continuity; Physics Drives Forward Fit")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # (C) Boundary Collar Bug Audit (0-1848 ms RMS profile)
    ax = axes[1, 0]
    col_df = t2["collar_df"]
    t_mid = 0.5 * (col_df["t_start_ms"] + col_df["t_end_ms"])
    ax.plot(t_mid, col_df["rms_4c_refl"], label="Frozen 4C Reflectivity", color="#3b82f6", lw=1.4)
    ax.plot(t_mid, col_df["rms_s1_refl"], label="Stage 5 S1 Reflectivity (R_est)", color="#dc2626", lw=1.6)
    ax.plot(t_mid, col_df["rms_s2_refl"], label="Stage 5 S2 Reflectivity (R_est)", color="#7c3aed", lw=1.2, ls="--")
    ax.axvspan(0, 64, color="#ef4444", alpha=0.16, label="Unregularized 60 ms Collar (BUG!)")
    ax.axvspan(1788, 1848, color="#ef4444", alpha=0.16)
    ax.axvspan(200, 1640, color="#10b981", alpha=0.08, label="Analysis Window (200–1640 ms, unaffected)")
    ax.set_xlabel("Two-Way Time (ms)")
    ax.set_ylabel("20 ms Bin Reflectivity RMS")
    ax.set_title("(C) Implementation Bug Exposed: Unregularized Top/Bottom 60 ms Boundary Collar")
    ax.legend(loc="upper center", ncol=2, fontsize=7.5)
    ax.grid(alpha=0.25)

    # (D) Theoretical Noiseless Rayleigh Resolution Cap of W_target vs S1 vs S2
    ax = axes[1, 1]
    ray = t2["ray_df"]
    ax.plot(ray["sep_ms"], ray["S1_well_lsq_valley_to_peak"], "o-", label="S1 Well-LSQ Wavelet (noiseless)", color="#f59e0b", lw=1.8)
    ax.plot(ray["sep_ms"], ray["S2_stat_pooled_valley_to_peak"], "s-", label="S2 Statistical Wavelet (noiseless)", color="#7c3aed", lw=1.8)
    ax.plot(ray["sep_ms"], ray["W_target_6_12_78_96Hz_valley_to_peak"], "D-", label="W_target Ormsby 6–12–78–96 Hz", color="#059669", lw=2.2)
    ax.axhline(0.81, color="#dc2626", ls="--", lw=1.4, label="Classical Rayleigh Limit (valley/peak = 0.81)")
    ax.axhline(0.0, color="#555555", ls=":", lw=0.9)
    ax.annotate("W_target at 8 ms = 0.912\n(>0.81: caps S_enh above 8 ms!)", xy=(8, 0.912), xytext=(12.2, 0.91),
                arrowprops=dict(arrowstyle="->", color="#dc2626"), fontsize=8, fontweight="bold", color="#b91c1c",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#dc2626", alpha=0.9))
    ax.set_xlabel("Same-Polarity (+1, +1) Reflector Separation (ms)")
    ax.set_ylabel("Noiseless Valley-to-Peak Ratio (lower = sharper)")
    ax.set_title("(D) Physical Cap: W_target Limits Same-Polarity S_enh Separation > 8 ms")
    ax.set_xlim(3, 33)
    ax.set_ylim(-1.0, 1.15)
    ax.legend(loc="lower right", fontsize=7.6)
    ax.grid(alpha=0.25)

    fig.suptitle("Task 2: Model Architecture, Physics-Guided Ablation & Implementation Audit", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_val_fig03_thinbed_benchmark(t3: dict, out_path: Path) -> Path:
    fig = plt.figure(figsize=(15.5, 11.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], hspace=0.32, wspace=0.24)

    min_df = t3["min_df"]
    det_df = t3["detail_df"]

    # (A) Clean Broadband GT SNR (dB) vs SNR level across methods (W_true = S1 & S2 pooled across 4 bed types)
    ax = fig.add_subplot(gs[0, 0])
    snr_ord = ["clean_inf", "20dB", "12dB", "6dB"]
    snr_lbl = ["Clean", "20 dB", "12 dB", "6 dB"]
    x = np.arange(len(snr_ord))
    plot_specs = [
        ("S1", "Original", "Orig (W=S1)", "#555555", "--", "o"),
        ("S1", "Baseline_4C_aligned", "4C_aligned (W=S1)", "#3b82f6", "--", "s"),
        ("S1", "Stage5_S1", "Stage5 S1 matched", "#059669", "-", "D"),
        ("S1", "Stage5_S3_p30", "Stage5 S3_+30° (mismatch)", "#f59e0b", ":", "^"),
        ("S1", "PureVar_matched", "PureVar matched (no 4C)", "#dc2626", "-.", "v"),
        ("S2", "Original", "Orig (W=S2)", "#9ca3af", "--", "o"),
        ("S2", "Stage5_S2", "Stage5 S2 matched", "#7c3aed", "-", "D"),
    ]
    for gw, meth, lbl, col, ls, mk in plot_specs:
        sub = min_df[(min_df.gt_wavelet == gw) & (min_df.method == meth)]
        ys = [float(sub[sub.snr_label == s]["mean_gt_snr_db"].mean()) for s in snr_ord]
        ax.plot(x, ys, ls=ls, marker=mk, color=col, lw=1.7, ms=5.5, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(snr_lbl)
    ax.set_ylim(-0.5, 14.2)
    ax.set_ylabel("Broadband Ground-Truth SNR (dB)")
    ax.set_title("(A) Broadband Waveform Recovery SNR vs Noise Level (4 Bed Types Pooled)")
    ax.legend(loc="lower left", ncol=2, fontsize=7.0, framealpha=0.92)
    ax.grid(alpha=0.25)

    # (B) False Reflectors per Trace vs SNR (Exposing PureVar noise blowup vs Stage 5 stability!)
    ax = fig.add_subplot(gs[0, 1])
    for gw, meth, lbl, col, ls, mk in [
        ("S1", "Original", "Original (W=S1)", "#333333", "--", "o"),
        ("S1", "Baseline_4C_aligned", "4C_aligned (W=S1)", "#3b82f6", "--", "s"),
        ("S1", "Stage5_S1", "Stage5 S1 matched", "#059669", "-", "D"),
        ("S1", "PureVar_matched", "PureVar matched (no 4C)", "#dc2626", "-.", "v"),
        ("S2", "Stage5_S2", "Stage5 S2 matched", "#7c3aed", "-", "D"),
        ("S2", "Stage5_matched_R_est", "Stage5 S2 raw R_est", "#0d9488", ":", "*"),
    ]:
        sub = min_df[(min_df.gt_wavelet == gw) & (min_df.method == meth)]
        ys = [float(sub[sub.snr_label == s]["mean_false_per_trace"].mean()) for s in snr_ord]
        ax.plot(x, ys, ls=ls, marker=mk, color=col, lw=1.8, ms=6, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(snr_lbl)
    ax.set_ylabel("False Reflectors / Trace (outside bed zone)")
    ax.set_title("(B) False Reflector Generation vs Noise Level (4C Prior Prevents Noise Blowup)")
    ax.legend(loc="upper left", fontsize=7.6)
    ax.grid(alpha=0.25)

    # (C) Separability (resolved_frac) vs Separation (4..32 ms) at 12 dB for Same-Polarity & Opposite-Polarity
    ax = fig.add_subplot(gs[1, 0])
    seps = [4, 8, 12, 16, 20, 24, 32]
    d12 = det_df[(det_df.snr_label == "12dB") & (det_df.gt_wavelet == "S2") & (det_df.bed_type == "same_unequal")]
    for meth, lbl, col, ls, mk in [
        ("Original", "Original (S2, +1/+0.5)", "#444444", "--", "o"),
        ("Baseline_4C_aligned", "4C_aligned (no opt)", "#3b82f6", "--", "s"),
        ("Stage5_S2", "Stage5 S2 (S_enh = W_tgt*R)", "#7c3aed", "-", "D"),
        ("Stage5_matched_R_est", "Stage5 S2 raw R_est (breaks 8 ms!)", "#059669", "-", "*"),
    ]:
        sub = d12[d12.method == meth].sort_values("sep_ms")
        ax.plot(sub["sep_ms"], sub["resolved_frac"], ls=ls, marker=mk, color=col, lw=2.0, ms=7, label=lbl)
    ax.axhline(0.75, color="#dc2626", ls=":", lw=1.2, label="75% Resolution Threshold")
    ax.set_xticks(seps)
    ax.set_xlabel("Reflector Separation (ms)")
    ax.set_ylabel("Resolved Trace Fraction (Rayleigh < 0.81)")
    ax.set_ylim(-0.05, 1.08)
    ax.set_title("(C) Hardest Case: Same-Polarity Unequal (+1, +0.5) at 12 dB (W_true=S2)\nR_est Resolves 8 ms (92%), While W_target Re-Merges 8 ms in S_enh")
    ax.legend(loc="lower right", fontsize=7.5)
    ax.grid(alpha=0.25)

    # (D) Visual Waveform Proof on same_unequal (+1, +0.5) at 12 dB (W_true=S2), comparing 8 ms, 12 ms, 16 ms!
    ax = fig.add_subplot(gs[1, 1])
    ex = t3["examples"][("S2", "same_unequal")]
    t_top = ex["t_top"]
    t_rel = (np.arange(t_top - 12, t_top + 28) - t_top) * 2.0  # -24 to +54 ms relative to top reflector
    sl_t = slice(t_top - 12, t_top + 28)
    # Show sep = 8 ms (index 1) and sep = 12 ms (index 2), middle trace of block
    col_offset = 0.0
    xt, xl_lbls = [], []
    for sep_idx, sep_ms in [(1, 8), (2, 12)]:
        jx = sep_idx * 20 + 10
        for lbl, key, col in [
            (f"Orig\n{sep_ms}ms", "Original_geo", "#444444"),
            (f"4C_al\n{sep_ms}ms", "Baseline_4C_aligned_geo", "#3b82f6"),
            (f"S2 S_enh\n{sep_ms}ms", "Stage5_matched_geo", "#7c3aed"),
            (f"S2 R_est\n{sep_ms}ms", "Stage5_matched_R_est", "#059669"),
        ]:
            tr = ex[key][sl_t, jx]
            tr_n = tr / (np.max(np.abs(tr)) + 1e-12) * 1.15
            ax.plot(col_offset + tr_n, t_rel, color=col, lw=1.3)
            ax.fill_betweenx(t_rel, col_offset, col_offset + np.maximum(tr_n, 0), color=col, alpha=0.30)
            ax.axvline(col_offset, color="#cccccc", lw=0.5)
            xt.append(col_offset)
            xl_lbls.append(lbl)
            col_offset += 2.7
        col_offset += 0.9
    ax.axhline(0.0, color="#dc2626", ls="--", lw=1.1, label="True Top (+1.0, 0 ms)")
    ax.axhline(8.0, color="#ea580c", ls=":", lw=1.2, label="True Bot (+0.5, 8 ms)")
    ax.axhline(12.0, color="#0284c7", ls=":", lw=1.2, label="True Bot (+0.5, 12 ms)")
    ax.set_xticks(xt)
    ax.set_xticklabels(xl_lbls, fontsize=7.3)
    ax.invert_yaxis()
    ax.set_ylabel("Time Relative to Top Reflector (ms)")
    ax.set_title("(D) Waveform Proof: Same-Polarity (+1.0, +0.5) at 12 dB (8 ms & 12 ms)")
    ax.legend(loc="lower right", fontsize=7.2)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Task 3: Independent Controlled Synthetic Thin-Bed Benchmark (4–32 ms, 4 Bed Types, 4 SNRs, Zero Clipping)", y=0.985)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_val_fig04_freq_amp(t4: dict, out_path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))

    # (A) Acid Test A: Band-by-band 4-well geological coherence (TDR-B opendtect_wlt)
    ax = axes[0, 0]
    bp = t4["band_pooled"]
    sub = bp[bp.tdr_mode == "opendtect_wlt"]
    bands = ["10_35Hz", "35_60Hz", "60_95Hz", "95_120Hz"]
    b_lbl = ["10–35 Hz\n(Low)", "35–60 Hz\n(Core)", "60–95 Hz\n(High In-Band)", "95–120 Hz\n(Near Nyquist)"]
    methods = [
        ("Original_rev", "Original (-F3)", "#444444"),
        ("Baseline_4C_aligned", "4C_aligned (no opt)", "#3b82f6"),
        ("S1", "Stage5 S1", "#059669"),
        ("S1_LOWO_blind", "S1 LOWO (100% blind)", "#10b981"),
        ("S2", "Stage5 S2 (blind)", "#7c3aed"),
        ("PureVar_S1_no4C", "PureVar S1 (no 4C)", "#f59e0b"),
        ("S5", "S5 Normal CTRL", "#dc2626"),
    ]
    x = np.arange(len(bands))
    w = 0.115
    for k, (m, lbl, col) in enumerate(methods):
        ys = [float(sub[(sub.method == m) & (sub.band == b)]["mean_r"].iloc[0]) for b in bands]
        ax.bar(x + (k - 3) * w, ys, width=w, label=lbl, color=col, alpha=0.9)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(b_lbl)
    ax.set_ylabel("4-Well Mean Pearson r vs Well Reflectivity")
    ax.set_title("(A) Acid Test A: Band-by-Band 4-Well Geological Coherence (TDR-B)\nS1 & Blind LOWO Boost 60–95 Hz (+0.244 → +0.306 / +0.292); >95 Hz = Noise")
    ax.legend(loc="upper right", ncol=2, fontsize=7.0)
    ax.grid(axis="y", alpha=0.25)

    # (B) Acid Test B: Pure-Noise Amplification Test
    ax = axes[0, 1]
    ndf = t4["noise_df"]
    pick_n = [
        ("Noise_Input_F3_spectrum", "Noise\nInput"),
        ("Baseline_4C_aligned", "4C\naligned"),
        ("S1", "S1"),
        ("S2", "S2"),
        ("S3_p30", "S3_+30"),
        ("S5", "S5"),
        ("PureVar_S1_no4C", "PureVar\n(no 4C)"),
    ]
    sub_n = pd.DataFrame([ndf.loc[ndf.scenario == k].iloc[0] for k, _ in pick_n])
    xn = np.arange(len(pick_n))
    wn = 0.34
    ax.bar(xn - wn / 2, sub_n["noise_gain_15_55hz"], width=wn, label="15–55 Hz Noise Gain", color="#3b82f6")
    ax.bar(xn + wn / 2, sub_n["noise_gain_60_100hz"], width=wn, label="60–100 Hz Noise Gain", color="#ef4444")
    ax.axhline(1.0, color="black", ls="--", lw=1.0, label="Unity (1.0 = no amplification)")
    for i_b, v in enumerate(sub_n["hallucinated_strong_peaks_per_trace"]):
        ax.text(i_b, max(sub_n["noise_gain_15_55hz"].iloc[i_b], sub_n["noise_gain_60_100hz"].iloc[i_b]) + 0.03,
                f"{v:.2f}\npks", ha="center", va="bottom", fontsize=7.0, color="#333333")
    ax.set_xticks(xn)
    ax.set_xticklabels([lbl for _, lbl in pick_n])
    ax.set_ylim(0, 1.38)
    ax.set_ylabel("Output / Input Noise RMS Gain")
    ax.set_title("(B) Acid Test B: Pure-Noise Injection (Zero Geology)\nStage 5 Suppresses 60–100 Hz Noise (0.69–0.72×); PureVar Amplifies (1.18×)")
    ax.legend(loc="upper left", fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    # (C) Acid Test C: Amplitude Preservation Stratified by Reflector Strength (IL 362)
    ax = axes[1, 0]
    sdf = t4["spec_amp_df"]
    strata = ["amp_ratio_weak_015_050", "amp_ratio_med_050_150", "amp_ratio_strong_150_450", "amp_ratio_bright_gt450"]
    st_lbl = ["Weak\n(0.15–0.5 RMS)", "Medium\n(0.5–1.5 RMS)", "Strong\n(1.5–4.5 RMS)", "Bright Spots\n(>4.5 RMS)"]
    xs = np.arange(len(strata))
    ws = 0.14
    for k, (sc, lbl, col) in enumerate([
        ("Baseline_4C_aligned", "4C_aligned", "#3b82f6"),
        ("S1", "S1 (Well-LSQ)", "#059669"),
        ("S2", "S2 (Stat)", "#7c3aed"),
        ("S3_p30", "S3_+30°", "#f59e0b"),
        ("S5", "S5 (Normal)", "#dc2626"),
    ]):
        row = sdf.loc[sdf.scenario == sc].iloc[0]
        ax.bar(xs + (k - 2) * ws, [row[c] for c in strata], width=ws, label=lbl, color=col)
    ax.axhline(1.0, color="black", ls="--", lw=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(st_lbl)
    ax.set_ylim(0.55, 1.65)
    ax.set_ylabel("Output / Original RMS Amplitude Ratio")
    ax.set_title("(C) Acid Test C: Amplitude Preservation by Reflector Strength (IL 362)")
    ax.legend(loc="upper right", ncol=2, fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    # (D) Acid Test D: Cross-Spectral Phase Consistency (15-65 Hz)
    ax = axes[1, 1]
    for sc, lbl, col, ls in [
        ("Baseline_4C_aligned", "4C_aligned (−1.1°)", "#3b82f6", "--"),
        ("S1", "S1 (−10.6° de-phasing)", "#059669", "-"),
        ("S2", "S2 (−0.3°)", "#7c3aed", "-"),
        ("S3_m30", "S3_−30° (+11.3°)", "#14b8a6", ":"),
        ("S3_p30", "S3_+30° (−32.8°)", "#f59e0b", ":"),
        ("S4_m30", "S4_−30° (+23.2°)", "#6366f1", "-."),
        ("S4_p30", "S4_+30° (−23.7°)", "#ec4899", "-."),
        ("S5", "S5 (−0.3°)", "#dc2626", "--"),
    ]:
        fph, ph = t4["phase_curves"][sc]
        m = (fph >= 12.0) & (fph <= 75.0)
        ax.plot(fph[m], ph[m], label=lbl, color=col, ls=ls, lw=1.6)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.axhline(30.0, color="#888888", lw=0.7, ls=":")
    ax.axhline(-30.0, color="#888888", lw=0.7, ls=":")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Cross-Spectral Phase vs Original (deg)")
    ax.set_ylim(-60, 60)
    ax.set_title("(D) Acid Test D: Cross-Spectral Phase Consistency (15–65 Hz)")
    ax.legend(loc="lower left", ncol=2, fontsize=7.0)
    ax.grid(alpha=0.25)

    fig.suptitle("Task 4: Frequency & Amplitude Validation — Recovered Geology vs Artificial Sharpening", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_val_fig05_f3_wells(t5: dict, out_path: Path) -> Path:
    fig = plt.figure(figsize=(15.5, 11.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.15], hspace=0.34, wspace=0.24)

    # (A) Dual-TDR Multi-Well Correlation Bar Plot (with 4C_aligned, PureVar, LOWO controls!)
    ax = fig.add_subplot(gs[0, 0])
    pdf = t5["pooled_df"]
    meth_ord = [
        ("Original_F3_rev_sign", "Orig (-F3)"),
        ("Baseline_4C_raw", "4C raw"),
        ("Baseline_4C_rev_aligned", "4C aligned"),
        ("PureVar_S1_no4C", "PureVar S1"),
        ("S1", "S1"),
        ("S1_LOWO_blind_check", "S1 LOWO"),
        ("S2", "S2"),
        ("S3_m30", "S3 -30°"),
        ("S3_p30", "S3 +30°"),
        ("S4_m30", "S4 -30°"),
        ("S4_p30", "S4 +30°"),
        ("S5", "S5 CTRL"),
    ]
    x = np.arange(len(meth_ord))
    w = 0.36
    yb = [float(pdf[(pdf.tdr_mode == "opendtect_wlt") & (pdf.method == m)]["mean_r"].iloc[0]) for m, _ in meth_ord]
    ya = [float(pdf[(pdf.tdr_mode == "checkshot_sonic_drift") & (pdf.method == m)]["mean_r"].iloc[0]) for m, _ in meth_ord]
    ax.bar(x - w / 2, yb, width=w, label="TDR-B (opendtect_wlt)", color="#059669", alpha=0.9)
    ax.bar(x + w / 2, ya, width=w, label="TDR-A (checkshot_sonic_drift)", color="#f59e0b", alpha=0.85)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in meth_ord], rotation=32, ha="right", fontsize=7.6)
    ax.set_ylabel("4-Well Mean Broadband Correlation (r)")
    ax.set_title("(A) Independent 4-Well Ties Including 4C_aligned & PureVar Controls")
    ax.legend(loc="lower left", fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    # (B) TDR-A minus TDR-B Discrepancy Curves across all 4 wells
    ax = fig.add_subplot(gs[0, 1])
    wcols = {"F02-1": "#059669", "F03-2": "#3b82f6", "F03-4": "#dc2626", "F06-1": "#7c3aed"}
    for well, prof in t5["tdr_diff_profiles"].items():
        lbl = f"{well}"
        if well == "F03-4":
            lbl += " (4.1 m KB conflict!)"
        elif well == "F06-1":
            lbl += f" (CS stops {prof['cs_max_twt_ms']:.0f} ms)"
        elif well == "F02-1":
            lbl += " (CALI QC)"
        ax.plot(prof["diff_a_minus_b_ms"], prof["t_tdr_b_ms"], label=lbl, color=wcols[well], lw=1.8)
    ax.axvline(0.0, color="black", ls="--", lw=0.9)
    ax.axhspan(600, 1300, color="#10b981", alpha=0.07, label="Well-Tie Window (600–1300 ms)")
    ax.invert_yaxis()
    ax.set_ylim(1450, 300)
    ax.set_xlabel("TDR-A (Checkshot) minus TDR-B (OpendTect WLT) [ms]")
    ax.set_ylabel("TDR-B Two-Way Time (ms)")
    ax.set_title("(B) Documented TDR Uncertainty Across All Four F3 Wells")
    ax.legend(loc="lower left", fontsize=7.4)
    ax.grid(alpha=0.25)

    # (C) & (D) Multi-Curve Lithology, Markers & Independent Blind Seismic Ties at F02-1 (CALI QC) and F06-1
    for panel_idx, well in enumerate(["F02-1", "F06-1"]):
        ax = fig.add_subplot(gs[1, panel_idx])
        b = t5["plot_bundles"][well]
        t4 = b["t4"]
        mt = (t4 >= 600.0) & (t4 <= 1300.0)
        tt = t4[mt]

        # Plot GR, PHIE, RHOB, Vp/AI normalized into narrow side tracks + wiggle seismic tracks
        def _norm01(arr):
            v = arr[mt]
            fin = np.isfinite(v)
            if not fin.any():
                return np.full_like(v, np.nan)
            lo, hi = np.nanpercentile(v[fin], [2, 98])
            return np.clip((v - lo) / (hi - lo + 1e-12), 0, 1)

        ax.plot(0.0 + 1.4 * _norm01(b["gr_t4"]), tt, color="#16a34a", lw=0.9, label="GR")
        ax.plot(0.0 + 1.4 * _norm01(b["phie_t4"]), tt, color="#0ea5e9", lw=0.8, ls="--", label="PHIE")
        ax.plot(1.8 + 1.4 * _norm01(b["rhob_t4"]), tt, color="#9333ea", lw=0.9, label="RHOB")
        ax.plot(1.8 + 1.4 * _norm01(b["vp_t4"]), tt, color="#d97706", lw=0.8, ls=":", label="Vp")
        ax.plot(3.6 + 1.4 * _norm01(b["ai_t4"]), tt, color="#111111", lw=1.0, label="AI")

        wtracks = [
            (6.0, "Well\nSyn", b["s_well_bb"][mt]),
            (8.2, "Orig\n(-F3)", b["orig_rev"][mt]),
            (10.4, "4C\nalign", b["4c_aligned"][mt]),
            (12.6, "S1\nLOWO", b["S1_LOWO"][mt]),
            (14.8, "S2\nblind", b["S2"][mt]),
            (17.0, "S5\nCTRL", b["S5"][mt]),
        ]
        for x0, lbl, tr in wtracks:
            sc = np.nanpercentile(np.abs(tr), 99) + 1e-12
            tn = tr / sc * 0.9
            ax.plot(x0 + tn, tt, color="#1f2937", lw=0.75)
            ax.fill_betweenx(tt, x0, x0 + np.maximum(tn, 0), color="#dc2626", alpha=0.55)
            ax.fill_betweenx(tt, x0, x0 + np.minimum(tn, 0), color="#2563eb", alpha=0.55)
            ax.axvline(x0, color="#d1d5db", lw=0.4)

        # Declutter closely spaced markers (e.g., Top Foresets / FS6 / MFS4) with >=18 ms vertical spacing
        mk_sorted = sorted(b["markers_twt"], key=lambda z: z[1])
        placed_y = []
        for mname, tm in mk_sorted:
            ax.axhline(tm, color="#9d174d", ls=":", lw=0.8, alpha=0.75)
            yt = tm
            if placed_y and yt - placed_y[-1] < 18.0:
                yt = placed_y[-1] + 18.0
            placed_y.append(yt)
            ax.plot([17.9, 18.35], [tm, yt], color="#9d174d", lw=0.7, alpha=0.8)
            ax.text(18.45, yt, mname, va="center", ha="left", fontsize=6.9, color="#9d174d", fontweight="bold")

        ax.set_xticks([0.7, 2.5, 4.3, 6.0, 8.2, 10.4, 12.6, 14.8, 17.0])
        ax.set_xticklabels(["GR/\nPHIE", "RHOB/\nVp", "AI", "Well\nSyn", "Orig\n(-F3)", "4C\nalign", "S1\nLOWO", "S2\nblind", "S5\nCTRL"], fontsize=7.2)
        ax.set_xlim(-0.2, 20.6)
        ax.invert_yaxis()
        ax.set_ylim(1300, 600)
        ax.set_ylabel("TDR-B Two-Way Time (ms)")
        tag_lbl = "CALI QC'd" if well == "F02-1" else "No CALI; CS stops 1221 ms"
        ax.set_title(f"({'C' if panel_idx == 0 else 'D'}) {well} ({tag_lbl}): Logs, Tops & Strictly Blind Seismic Ties")
        if panel_idx == 0:
            ax.legend(loc="lower left", ncol=3, fontsize=6.8)

    fig.suptitle("Task 5: Real F3 Four-Well Validation, TDR Discrepancies & Independent Controls", y=0.985)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_val_fig06_scorecard(t1: dict, t2: dict, t3: dict, t4: dict, t5: dict, out_path: Path) -> Path:
    """Executive synthesis scorecard summarizing quantitative performance across methods."""
    methods = ["Original", "Baseline_4C_raw", "Baseline_4C_aligned", "PureVar_S1", "Stage5_S1 (LOWO)", "Stage5_S2", "Stage5_S3/S4 ±30°", "Stage5_S5 (CTRL)"]

    # Pull verified exact numbers from Tasks 1-5
    p3 = t3["pooled_df"]
    p3_s1 = p3[p3.gt_wavelet == "S1"].set_index("method")
    p4_b = t4["band_pooled"][(t4["band_pooled"].tdr_mode == "opendtect_wlt") & (t4["band_pooled"].band == "60_95Hz")].set_index("method")
    n4 = t4["noise_df"].set_index("scenario")
    a2 = t2["ab_df"].set_index("scenario")
    p5_b = t5["pooled_df"][t5["pooled_df"].tdr_mode == "opendtect_wlt"].set_index("method")
    p5_a = t5["pooled_df"][t5["pooled_df"].tdr_mode == "checkshot_sonic_drift"].set_index("method")

    cols = [
        "Wedge SNR\n(W=S1, dB)",
        "Wedge False\n/ trace ↓",
        "Pure-Noise\n60-100Hz ↓",
        "F3 Lat. Adj.\nCont. r ↑",
        "F3 60-95Hz\nWell r ↑",
        "4-Well TDR-B\nMean r ↑",
        "4-Well TDR-A\nMean r ↑",
    ]
    data = [
        [p3_s1.loc["Original", "mean_gt_snr_db"], p3_s1.loc["Original", "mean_false_per_tr"], 1.00,
         a2.loc["Original", "lateral_adj_corr"], p4_b.loc["Original_rev", "mean_r"],
         p5_b.loc["Original_F3_rev_sign", "mean_r"], p5_a.loc["Original_F3_rev_sign", "mean_r"]],
        [p3_s1.loc["Baseline_4C_raw", "mean_gt_snr_db"], p3_s1.loc["Baseline_4C_raw", "mean_false_per_tr"],
         n4.loc["Baseline_4C_raw", "noise_gain_60_100hz"], a2.loc["Baseline_4C_raw (normal-pol 4C, no opt)", "lateral_adj_corr"],
         -p4_b.loc["Baseline_4C_aligned", "mean_r"], p5_b.loc["Baseline_4C_raw", "mean_r"], p5_a.loc["Baseline_4C_raw", "mean_r"]],
        [p3_s1.loc["Baseline_4C_aligned", "mean_gt_snr_db"], p3_s1.loc["Baseline_4C_aligned", "mean_false_per_tr"],
         n4.loc["Baseline_4C_aligned", "noise_gain_60_100hz"], a2.loc["Baseline_4C_rev_aligned (flipped 4C, no opt, W=S1)", "lateral_adj_corr"],
         p4_b.loc["Baseline_4C_aligned", "mean_r"], p5_b.loc["Baseline_4C_rev_aligned", "mean_r"], p5_a.loc["Baseline_4C_rev_aligned", "mean_r"]],
        [p3_s1.loc["PureVar_matched", "mean_gt_snr_db"], p3_s1.loc["PureVar_matched", "mean_false_per_tr"],
         n4.loc["PureVar_S1_no4C", "noise_gain_60_100hz"], a2.loc["PureVar_S1_zeroinit (lam_prior=0, NO 4C)", "lateral_adj_corr"],
         p4_b.loc["PureVar_S1_no4C", "mean_r"], p5_b.loc["PureVar_S1_no4C", "mean_r"], p5_a.loc["PureVar_S1_no4C", "mean_r"]],
        [p3_s1.loc["Stage5_S1", "mean_gt_snr_db"], p3_s1.loc["Stage5_S1", "mean_false_per_tr"],
         n4.loc["S1", "noise_gain_60_100hz"], a2.loc["Stage5_S1 (4C prior + physics opt)", "lateral_adj_corr"],
         p4_b.loc["S1_LOWO_blind", "mean_r"], p5_b.loc["S1_LOWO_blind_check", "mean_r"], p5_a.loc["S1_LOWO_blind_check", "mean_r"]],
        [p3_s1.loc["Stage5_S2", "mean_gt_snr_db"], p3_s1.loc["Stage5_S2", "mean_false_per_tr"],
         n4.loc["S2", "noise_gain_60_100hz"], a2.loc["Stage5_S2 (4C prior + physics opt)", "lateral_adj_corr"],
         p4_b.loc["S2", "mean_r"], p5_b.loc["S2", "mean_r"], p5_a.loc["S2", "mean_r"]],
        [p3_s1.loc["Stage5_S3_p30", "mean_gt_snr_db"], p3_s1.loc["Stage5_S3_p30", "mean_false_per_tr"],
         n4.loc["S3_p30", "noise_gain_60_100hz"], 0.908,
         0.5 * (p4_b.loc["S3_m30", "mean_r"] + p4_b.loc["S3_p30", "mean_r"]),
         0.5 * (p5_b.loc["S3_m30", "mean_r"] + p5_b.loc["S3_p30", "mean_r"]),
         0.5 * (p5_a.loc["S3_m30", "mean_r"] + p5_a.loc["S3_p30", "mean_r"])],
        [p3_s1.loc["Stage5_S5", "mean_gt_snr_db"], p3_s1.loc["Stage5_S5", "mean_false_per_tr"],
         n4.loc["S5", "noise_gain_60_100hz"], 0.910,
         p4_b.loc["S5", "mean_r"], p5_b.loc["S5", "mean_r"], p5_a.loc["S5", "mean_r"]],
    ]
    mat = np.array(data, dtype=float)
    # Normalize each column to [0, 1] (higher=better; invert cols 1 and 2)
    norm = np.zeros_like(mat)
    for j in range(mat.shape[1]):
        col = mat[:, j]
        if j in (1, 2):
            norm[:, j] = (np.max(col) - col) / (np.max(col) - np.min(col) + 1e-12)
        else:
            norm[:, j] = (col - np.min(col)) / (np.max(col) - np.min(col) + 1e-12)

    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    im = ax.imshow(norm, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=8.8, fontweight="bold")
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=8.8, fontweight="bold")
    fmts = [".2f", ".2f", ".2f", ".3f", "+.3f", "+.3f", "+.3f"]
    for i in range(len(methods)):
        for j in range(len(cols)):
            v = mat[i, j]
            c = "black" if 0.22 < norm[i, j] < 0.82 else "white"
            ax.text(j, i, f"{v:{fmts[j]}}", ha="center", va="center", fontsize=8.8, fontweight="bold", color=c)
    cb = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Relative Performance (Column-Normalized: Red = Worst, Green = Best)", fontsize=8.5)
    ax.set_title("Task 6: Stage 5 Scientific Validation Scorecard Across Independent Synthetic, Noise & Real-Well Benchmarks", pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path
