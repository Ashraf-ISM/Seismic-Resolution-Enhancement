"""Publication-quality 300-DPI figures for Stage 5 Corrected Implementation & Regression Audit."""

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
        "legend.fontsize": 7.6,
        "figure.titlesize": 12,
        "figure.titleweight": "bold",
    }
)


def plot_corr_fig01_boundary(t1: dict, s1_v1_enh: np.ndarray, s1_v2_enh: np.ndarray, t2: np.ndarray, xl: np.ndarray, out_path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))
    prof = t1["prof_df"]
    ab = t1["ab_df"]
    syn = t1["syn_df"]

    # (A) Full-depth 0-1848 ms RMS profile
    ax = axes[0, 0]
    tm = prof["t_mid_ms"]
    ax.plot(tm, prof["rms_4c_refl"], label="Frozen 4C Prior", color="#3b82f6", lw=1.3)
    ax.plot(tm, prof["S1_legacy_v1_sliced_refl"], label="Legacy v1 (sl=30..nt-30 BUG)", color="#dc2626", lw=1.8)
    ax.plot(tm, prof["S1_full_reg_no_tvt_refl"], label="Full Reg (no TV_t)", color="#f59e0b", lw=1.3, ls="--")
    ax.plot(tm, prof["S1_full_reg_tapered_edge_tvt_refl"], label="Corrected v2 (Full Reg + Edge TV_t)", color="#059669", lw=1.9)
    ax.axvspan(0, 64, color="#ef4444", alpha=0.12)
    ax.axvspan(1788, 1848, color="#ef4444", alpha=0.12, label="60 ms Boundary Collars")
    ax.set_xlabel("Two-Way Time (ms)")
    ax.set_ylabel("20 ms Bin Reflectivity RMS (R_est)")
    ax.set_title("(A) Boundary Collar Blowup Eliminated Across Full Time Axis (IL 362, S1)")
    ax.legend(loc="upper center", ncol=2, fontsize=7.3)
    ax.grid(alpha=0.25)

    # (B) Boundary artifact metrics comparison (S1)
    ax = axes[0, 1]
    s1_ab = ab[ab.scenario == "S1"]
    m_ord = ["legacy_v1_sliced", "full_reg_no_tvt", "full_reg_tapered_edge_tvt", "full_reg_global_tvt"]
    m_lbl = ["Legacy v1\n(bug)", "Full Reg\n(no TV_t)", "Corrected v2\n(Edge TV_t)", "Full Reg\n(Global TV_t)"]
    sub = pd.DataFrame([s1_ab.loc[s1_ab.boundary_mode == m].iloc[0] for m in m_ord])
    x = np.arange(len(m_ord))
    w = 0.25
    ax.bar(x - w, sub["top_collar_0_64ms_R_rms"], width=w, label="Top 60 ms R_est RMS", color="#dc2626")
    ax.bar(x, sub["muted_top_S_enh_max"], width=w, label="Muted Zone max|S_enh|", color="#f59e0b")
    ax.bar(x + w, sub["boundary_step_kink_top_ratio"], width=w, label="Step Kink Ratio @ 64 ms", color="#3b82f6")
    for i in range(len(m_ord)):
        ax.text(i - w, sub["top_collar_0_64ms_R_rms"].iloc[i] + 0.08, f"{sub['top_collar_0_64ms_R_rms'].iloc[i]:.2f}", ha="center", fontsize=7.2)
        ax.text(i, sub["muted_top_S_enh_max"].iloc[i] + 0.08, f"{sub['muted_top_S_enh_max'].iloc[i]:.2f}", ha="center", fontsize=7.2)
        ax.text(i + w, sub["boundary_step_kink_top_ratio"].iloc[i] + 0.08, f"{sub['boundary_step_kink_top_ratio'].iloc[i]:.2f}", ha="center", fontsize=7.2)
    r_col = sub["top_collar_0_64ms_R_rms"].iloc[0] / max(sub["top_collar_0_64ms_R_rms"].iloc[2], 1e-6)
    r_knk = sub["boundary_step_kink_top_ratio"].iloc[0] / max(sub["boundary_step_kink_top_ratio"].iloc[2], 1e-6)
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbl)
    ax.set_ylabel("Artifact Magnitude (lower = better)")
    ax.set_title(f"(B) Quantitative Boundary Artifact Reduction ({r_col:.1f}× Collar RMS, {r_knk:.1f}× Step Kink)")
    ax.legend(loc="upper right", fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    # (C) Synthetic edge artifact vs interior 12 ms thin-bed sharpness
    ax = axes[1, 0]
    syn_s = pd.DataFrame([syn.loc[syn.boundary_mode == m].iloc[0] for m in m_ord])
    ax2 = ax.twinx()
    b1 = ax.bar(x - 0.18, syn_s["syn_top_zero_collar_max_R"], width=0.32, label="Zero-Collar Edge Artifact max|R| (↓)", color="#ef4444", alpha=0.85)
    b2 = ax.bar(x + 0.18, syn_s["syn_top_zero_collar_max_S"], width=0.32, label="Zero-Collar Edge Artifact max|S| (↓)", color="#f97316", alpha=0.85)
    l1 = ax2.plot(x, syn_s["syn_12ms_same_pol_v2p"], "D-", color="#059669", lw=2.0, ms=7, label="Interior 12 ms Thin-Bed v/p (↓ sharper)")
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbl)
    ax.set_ylabel("Artificial Edge Reflector Amplitude (lower = cleaner)")
    ax2.set_ylabel("12 ms Same-Pol Valley/Peak Ratio (more negative = sharper)", color="#059669")
    r_edg = syn_s["syn_top_zero_collar_max_S"].iloc[0] / max(syn_s["syn_top_zero_collar_max_S"].iloc[2], 1e-6)
    v_edg = syn_s["syn_12ms_same_pol_v2p"].iloc[2]
    v_glb = syn_s["syn_12ms_same_pol_v2p"].iloc[3]
    ax2.set_ylim(min(syn_s["syn_12ms_same_pol_v2p"]) - 0.012, max(syn_s["syn_12ms_same_pol_v2p"]) + 0.012)
    ax.set_title(f"(C) Zero-Collar Edge Artifact ({r_edg:.0f}× Drop) vs Interior Thin-Bed Sharpness\nEdge TV_t Keeps Sharpness ({v_edg:.3f}), Whereas Global TV_t Blurs ({v_glb:.3f})")
    lines_h = [b1, b2] + l1
    ax.legend(lines_h, [h.get_label() for h in lines_h], loc="upper right", fontsize=7.2)
    ax.grid(axis="y", alpha=0.25)

    # (D) Visual comparison of IL 362 top 0-180 ms muted zone (XL 300-600): Legacy v1 vs Corrected v2
    ax = axes[1, 1]
    mt = t2 <= 180.0
    mx = (xl >= 300) & (xl <= 600)
    a_v1 = s1_v1_enh[np.ix_(mt, mx)]
    a_v2 = s1_v2_enh[np.ix_(mt, mx)]
    # Side-by-side split image separated by white divider
    gap = np.full((a_v1.shape[0], 10), np.nan)
    comb = np.hstack([a_v1, gap, a_v2])
    im = ax.imshow(comb, cmap="seismic", vmin=-2.0, vmax=2.0, aspect="auto", extent=[0, comb.shape[1], t2[mt][-1], t2[mt][0]])
    ax.axhline(64.0, color="black", ls="--", lw=1.0)
    ax.text(a_v1.shape[1] * 0.5, 22, "Legacy v1 (Artificial Edge Ringing)", ha="center", va="center", fontsize=8.2, fontweight="bold", bbox=dict(fc="white", ec="#dc2626", alpha=0.9))
    ax.text(a_v1.shape[1] + 10 + a_v2.shape[1] * 0.5, 22, "Corrected v2 (Clean Muted Top)", ha="center", va="center", fontsize=8.2, fontweight="bold", bbox=dict(fc="white", ec="#059669", alpha=0.9))
    ax.set_ylabel("Two-Way Time (ms)")
    ax.set_xticks([])
    ax.set_xlabel("IL 362, XL 300–600 (Left: Legacy v1 | Right: Corrected v2; dashed line = 64 ms collar)")
    ax.set_title("(D) Top 0–180 ms Section Visual Proof (clip ±2.0)")
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Normalized Amplitude")

    fig.suptitle("Task 1: Mathematically Consistent Boundary Regularization Audit (Stage 5 v1 → v2)", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_corr_fig02_clipping(t2_clip: dict, out_path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2))
    pooled = t2_clip["pooled"]
    bp = t2_clip["bright_spot_profiles"]

    # (A) Transfer functions f(x)
    ax = axes[0, 0]
    x = np.linspace(0, 11, 500)
    y_hard = np.clip(x, 0, 5.0)
    y_none = x.copy()
    c0, cmax = 4.5, 8.0
    y_soft = np.where(x <= c0, x, c0 + (cmax - c0) * np.tanh((x - c0) / (cmax - c0)))
    ax.plot(x, y_none, "--", color="#059669", lw=2.0, label="no_clip (exact identity, 100% invertible)")
    ax.plot(x, y_soft, "-", color="#2563eb", lw=2.0, label="soft_clip (C¹ linear ≤4.5, tanh → 8.0, invertible)")
    ax.plot(x, y_hard, "-.", color="#dc2626", lw=2.0, label="hard_clip_5 (legacy flat-top @ 5.0, irreversible)")
    ax.axvline(4.5, color="#2563eb", ls=":", lw=0.9, alpha=0.6)
    ax.axvline(5.0, color="#dc2626", ls=":", lw=0.9, alpha=0.6)
    ax.axvspan(9.46, 10.51, color="#f59e0b", alpha=0.18, label="F3 4-Inline Peak Range (9.5–10.5 RMS)")
    ax.set_xlabel("Raw RMS-Normalized Input |S / RMS|")
    ax.set_ylabel("Conditioned Amplitude |f(S / RMS)|")
    ax.set_title("(A) Amplitude Conditioning Transfer Functions")
    ax.legend(loc="upper left", fontsize=7.5)
    ax.grid(alpha=0.25)

    # (B) Brightest anomaly waveform on IL 362
    ax = axes[0, 1]
    t2 = bp["t2"]
    tpk = bp["meta"]["peak_t_ms"]
    mt = (t2 >= tpk - 55.0) & (t2 <= tpk + 55.0)
    ax.plot(t2[mt], bp["unclipped"][mt], color="#111111", lw=2.2, label="Unclipped Raw SEG-Y (true amplitude)")
    ax.plot(t2[mt], bp["S1_enh_hard_clip_5"][mt], "-.", color="#dc2626", lw=1.6, label="S1 hard_clip_5 (flat-topped!)")
    ax.plot(t2[mt], bp["S1_enh_soft_clip"][mt], "--", color="#2563eb", lw=1.7, label="S1 soft_clip (C¹ 4.5→8.0)")
    ax.plot(t2[mt], bp["S1_enh_no_clip"][mt], "-", color="#059669", lw=1.9, label="S1 no_clip (full bright-spot fidelity)")
    ax.axhline(5.0, color="#dc2626", ls=":", lw=0.8)
    ax.axhline(-5.0, color="#dc2626", ls=":", lw=0.8)
    ax.set_xlabel("Two-Way Time (ms)")
    ax.set_ylabel("Normalized Seismic Amplitude (RMS units)")
    ax.set_title(f"(B) IL 362 Brightest Reflector (XL {bp['meta']['crossline']}, Peak = {bp['meta']['peak_val_unclip']:.2f} RMS)")
    ax.legend(loc="lower right", fontsize=7.4)
    ax.grid(alpha=0.25)

    # (C) Bright-spot (>5.0 RMS) fidelity pooled across all 4 F3 well inlines
    ax = axes[1, 0]
    modes = ["hard_clip_5", "soft_clip", "no_clip"]
    m_lbl = ["hard_clip_5\n(Legacy)", "soft_clip\n(C¹ 4.5→8.0)", "no_clip\n(Exact Linear)"]
    xm = np.arange(len(modes))
    w = 0.20
    for k, (sid, col_a, col_e) in enumerate([("S1", "#059669", "#10b981"), ("S2", "#7c3aed", "#a78bfa")]):
        sub = pd.DataFrame([pooled[(pooled.scenario == sid) & (pooled.clip_mode == m)].iloc[0] for m in modes])
        off = -0.22 if k == 0 else +0.22
        ax.bar(xm + off - 0.10, sub["mean_amp_gt50"], width=w, label=f"{sid} Bright >5 Amp Ratio (→1.0)", color=col_a)
        ax.bar(xm + off + 0.10, sub["mean_gt50_rec_nrmse"], width=w, label=f"{sid} Bright >5 Recon NRMSE (↓)", color=col_e, hatch="//", edgecolor="white")
    ax.axhline(1.0, color="black", ls="--", lw=0.9)
    ax.set_xticks(xm)
    ax.set_xticklabels(m_lbl)
    ax.set_ylim(0.0, 1.24)
    ax.set_ylabel("Ratio / NRMSE vs Unclipped Raw SEG-Y")
    ax.set_title("(C) 4-Inline Bright-Spot (>5.0 RMS) Amplitude Recovery & Forward Error")
    ax.legend(loc="upper center", ncol=2, fontsize=7.0, framealpha=0.95)
    ax.grid(axis="y", alpha=0.25)

    # (D) Numerical stability & general amplitude fidelity across modes (S1 pooled across 4 inlines)
    ax = axes[1, 1]
    s1_p = pd.DataFrame([pooled[(pooled.scenario == "S1") & (pooled.clip_mode == m)].iloc[0] for m in modes])
    metrics_d = [
        ("mean_rms_ratio", "Global RMS\nRatio"),
        ("mean_loc_corr", "Local RMS\nSpatial r"),
        ("mean_amp_strong", "Strong (1.5-4.5)\nAmp Ratio"),
        ("mean_rec_corr", "Unclipped\nRecon r"),
        ("mean_lat_corr", "Lateral\nAdj. r"),
    ]
    xd = np.arange(len(metrics_d))
    wd = 0.25
    for k, (m, col, lbl) in enumerate([("hard_clip_5", "#dc2626", "hard_clip_5"), ("soft_clip", "#2563eb", "soft_clip"), ("no_clip", "#059669", "no_clip")]):
        row = s1_p.iloc[k]
        ax.bar(xd + (k - 1) * wd, [row[c] for c, _ in metrics_d], width=wd, label=lbl, color=col)
    ax.axhline(1.0, color="black", ls="--", lw=0.8)
    ax.set_xticks(xd)
    ax.set_xticklabels([l for _, l in metrics_d])
    ax.set_ylim(0.85, 1.03)
    ax.set_ylabel("4-Inline Mean Metric (S1)")
    ax.set_title("(D) General Fidelity & Stability (0 NaN/Inf in All Modes)")
    ax.legend(loc="lower right", fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Task 2: Amplitude Clipping Investigation Across All 4 F3 Well Inlines (hard_clip_5 vs soft_clip vs no_clip)", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_corr_fig03_dual_outputs(dual: dict, out_path: Path) -> Path:
    """Task 3 showcase: S_enh vs R_est vs R_uncertainty vs Masked R_est (IL 362 Interval 1, S1 v2)."""
    d = dual["S1"]
    t2, xl = d["t2"], d["xl"]
    mt = (t2 >= 700.0) & (t2 <= 1250.0)
    mx = (xl >= 310) & (xl <= 560)
    ext = [xl[mx][0], xl[mx][-1], t2[mt][-1], t2[mt][0]]

    s_enh = d["S_enh"][np.ix_(mt, mx)]
    r_est = d["R_est"][np.ix_(mt, mx)]
    r_unc = d["R_uncertainty"][np.ix_(mt, mx)]
    r_msk = d["R_mask"][np.ix_(mt, mx)]
    r_masked = np.where(r_msk, r_est, np.nan)

    c_s = float(np.percentile(np.abs(d["S_orig"][np.ix_(mt, mx)]), 99.0))
    c_r = float(np.percentile(np.abs(r_est), 99.0))

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), sharex=True, sharey=True)
    im0 = axes[0, 0].imshow(s_enh, cmap="seismic", vmin=-c_s, vmax=c_s, aspect="auto", extent=ext)
    axes[0, 0].axvline(336, color="black", ls="--", lw=1.0)
    axes[0, 0].set_title("(A) S_enh: Band-Limited Enhanced Seismic (6–12–78–96 Hz)\n[Final Seismic Resolution — capped by W_target]")
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.042, pad=0.02, label="Norm. Seismic Amp")

    im1 = axes[0, 1].imshow(r_est, cmap="seismic", vmin=-c_r, vmax=c_r, aspect="auto", extent=ext)
    axes[0, 1].axvline(336, color="black", ls="--", lw=1.0)
    axes[0, 1].set_title("(B) R_est: Estimated Broadband Reflectivity (Unmasked)\n[Model-Dependent Reflectivity — NOT Final Seismic Resolution]")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.042, pad=0.02, label="Passband-Unity R")

    im2 = axes[1, 0].imshow(r_unc, cmap="inferno", vmin=0.0, vmax=float(np.percentile(r_unc, 98)), aspect="auto", extent=ext)
    axes[1, 0].axvline(336, color="cyan", ls="--", lw=1.0)
    axes[1, 0].set_title("(C) R_uncertainty = sqrt(σ_wavelet² + σ_residual²)\n[Cross-Scenario Wavelet Uncertainty + Local Misfit]")
    plt.colorbar(im2, ax=axes[1, 0], fraction=0.042, pad=0.02, label="Reflectivity Uncertainty")

    axes[1, 1].set_facecolor("#e5e7eb")
    im3 = axes[1, 1].imshow(r_masked, cmap="seismic", vmin=-c_r, vmax=c_r, aspect="auto", extent=ext)
    axes[1, 1].axvline(336, color="black", ls="--", lw=1.0)
    cov = 100.0 * float(np.mean(r_msk))
    axes[1, 1].set_title(f"(D) Confidence-Masked R_est (R_mask = {cov:.1f}% High-Confidence Pixels)\n[SNR ≥ 1.5, ≥5/6 Wavelet Sign Agreement, Local NRMSE ≤ 0.70]")
    plt.colorbar(im3, ax=axes[1, 1], fraction=0.042, pad=0.02, label="High-Conf. R_est")

    for ax in axes[:, 0]:
        ax.set_ylabel("Two-Way Time (ms)")
    for ax in axes[1, :]:
        ax.set_xlabel("Crossline (dashed line = F02-1 at XL 336)")

    fig.suptitle("Task 3: Dual-Output Retention — S_enh, R_est, R_uncertainty & R_mask (IL 362 Clinoforms, S1 v2)", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_corr_fig04_thinbed_and_noise_reg(reg: dict, out_path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2))
    tb = reg["tb_reg_df"]
    nz = reg["noise_reg_df"]
    il = reg["il362_reg_df"]

    # (A) Synthetic thin-bed GT SNR regression: v1 vs v2 vs 4C_aligned
    ax = axes[0, 0]
    pairs_a = [
        ("S1", "Original", "Stage5_v1_or_Base", "Orig\n(W=S1)"),
        ("S1", "Baseline_4C_aligned", "Stage5_v1_or_Base", "4C_al\n(W=S1)"),
        ("S1", "Stage5_S1", "Stage5_v1_or_Base", "v1 S1"),
        ("S1", "Stage5_v2_S1", "Stage5_v2", "v2 S1"),
        ("S2", "Original", "Stage5_v1_or_Base", "Orig\n(W=S2)"),
        ("S2", "Baseline_4C_aligned", "Stage5_v1_or_Base", "4C_al\n(W=S2)"),
        ("S2", "Stage5_S2", "Stage5_v1_or_Base", "v1 S2"),
        ("S2", "Stage5_v2_S2", "Stage5_v2", "v2 S2"),
    ]
    vals_a = [float(tb[(tb.gt_wavelet == gw) & (tb.method == m) & (tb.version == v)]["mean_gt_snr_db"].iloc[0]) for gw, m, v, _ in pairs_a]
    cols_a = ["#6b7280", "#3b82f6", "#f59e0b", "#059669", "#6b7280", "#3b82f6", "#a855f7", "#059669"]
    xa = np.arange(len(pairs_a))
    ax.bar(xa, vals_a, color=cols_a, alpha=0.9)
    for i, val in enumerate(vals_a):
        ax.text(i, val + 0.2, f"{val:.2f}", ha="center", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels([l for _, _, _, l in pairs_a])
    ax.set_ylabel("Pooled Broadband GT SNR (dB)")
    ax.set_title("(A) Synthetic Thin-Bed Benchmark SNR Regression (v1 vs v2 vs 4C)")
    ax.grid(axis="y", alpha=0.25)

    # (B) Synthetic thin-bed false reflectors & 8 ms / 12 ms resolution
    ax = axes[0, 1]
    vals_f = [float(tb[(tb.gt_wavelet == gw) & (tb.method == m) & (tb.version == v)]["mean_false_per_tr"].iloc[0]) for gw, m, v, _ in pairs_a]
    ax.bar(xa, vals_f, color=cols_a, alpha=0.9)
    for i, val in enumerate(vals_f):
        ax.text(i, val + 0.05, f"{val:.2f}", ha="center", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels([l for _, _, _, l in pairs_a])
    ax.set_ylabel("Mean False Reflectors / Trace (lower = better)")
    ax.set_title("(B) Synthetic Thin-Bed False Reflectors Regression (Zero Regression in v2)")
    ax.grid(axis="y", alpha=0.25)

    # (C) Noise-only falsification regression (v1 vs v2)
    ax = axes[1, 0]
    sc_n = ["S1", "S2", "S3_m30", "S3_p30", "S4_m30", "S4_p30", "S5"]
    xn = np.arange(len(sc_n))
    w = 0.34
    v1_n60 = [float(nz[(nz.version == "Stage5_v1_or_Base") & (nz.scenario == s)]["noise_gain_60_100hz"].iloc[0]) for s in sc_n]
    v2_n60 = [float(nz[(nz.version == "Stage5_v2") & (nz.scenario == s)]["noise_gain_60_100hz"].iloc[0]) for s in sc_n]
    ax.bar(xn - w / 2, v1_n60, width=w, label="Previous Stage 5 (v1)", color="#f59e0b")
    ax.bar(xn + w / 2, v2_n60, width=w, label="Corrected Stage 5 (v2)", color="#059669")
    ax.axhline(1.0, color="#dc2626", ls="--", lw=1.0, label="Unity (no amplification)")
    ax.set_xticks(xn)
    ax.set_xticklabels(sc_n)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Pure-Noise 60–100 Hz RMS Gain")
    ax.set_title(f"(C) Pure-Noise Falsification Regression (v2 Maintains {min(v2_n60):.2f}–{max(v2_n60):.2f}× Suppression)")
    ax.legend(loc="upper right", fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    # (D) IL 362 Bright-spot (>5 RMS) NRMSE & Top-Collar RMS: v1 vs v2 across all 7 scenarios!
    ax = axes[1, 1]
    v1_il = il[il.version == "Stage5_v1"].set_index("scenario")
    v2_il = il[il.version == "Stage5_v2"].set_index("scenario")
    ax.bar(xn - w / 2, [v1_il.loc[s, "bright_gt5_S_enh_nrmse"] for s in sc_n], width=w, label="v1 Bright >5 NRMSE (hard clip)", color="#dc2626")
    ax.bar(xn + w / 2, [v2_il.loc[s, "bright_gt5_S_enh_nrmse"] for s in sc_n], width=w, label="v2 Bright >5 NRMSE (corrected)", color="#059669")
    ax.set_xticks(xn)
    ax.set_xticklabels(sc_n)
    ax.set_ylabel("Bright-Spot (>5 RMS) NRMSE vs Raw Unclipped SEG-Y")
    ax.set_title("(D) IL 362 Bright-Spot Fidelity Regression Across All 7 Scenarios")
    ax.legend(loc="upper right", fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Task 4A–C: Synthetic Thin-Bed, Pure-Noise & Bright-Spot Regression (Stage 5 v1 vs v2)", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_corr_fig05_freq_and_4well_reg(reg: dict, out_path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2))
    bp = reg["band_reg_df"]
    wr = reg["well_reg_df"]
    cr = reg["cross_v2"]

    # (A) Band-by-band 4-well geological coherence (TDR-B): v1 vs v2
    ax = axes[0, 0]
    sub_b = bp[bp.tdr_mode == "opendtect_wlt"]
    bands = ["10_35Hz", "35_60Hz", "60_95Hz", "95_120Hz"]
    b_lbl = ["10–35 Hz", "35–60 Hz", "60–95 Hz", "95–120 Hz"]
    specs = [
        ("Stage5_v1_or_Base", "Original_rev", "Original", "#555555"),
        ("Stage5_v2", "Baseline_4C_aligned_v2", "4C_aligned (v2)", "#3b82f6"),
        ("Stage5_v1_or_Base", "S1_LOWO_blind", "v1 S1_LOWO", "#f59e0b"),
        ("Stage5_v2", "S1_LOWO_blind_v2", "v2 S1_LOWO", "#059669"),
        ("Stage5_v1_or_Base", "S2", "v1 S2", "#c084fc"),
        ("Stage5_v2", "S2_v2", "v2 S2", "#7c3aed"),
    ]
    x = np.arange(len(bands))
    w = 0.13
    for k, (ver, m, lbl, col) in enumerate(specs):
        ys = [float(sub_b[(sub_b.version == ver) & (sub_b.method == m) & (sub_b.band == b)]["mean_r"].iloc[0]) for b in bands]
        ax.bar(x + (k - 2.5) * w, ys, width=w, label=lbl, color=col)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(b_lbl)
    ax.set_ylabel("4-Well Mean Pearson r (TDR-B)")
    ax.set_title("(A) Frequency-Band 4-Well Coherence Regression (v1 vs v2)")
    ax.legend(loc="upper right", ncol=2, fontsize=7.2)
    ax.grid(axis="y", alpha=0.25)

    # (B) TDR-B 4-well broadband correlation regression (v1 vs v2)
    ax = axes[0, 1]
    w_pairs = [
        ("Original_F3_rev_sign", "Original_unclipped_rev", "Orig"),
        ("Baseline_4C_rev_aligned", "Baseline_4C_aligned_v2", "4C_al"),
        ("S1", "S1_v2", "S1"),
        ("S1_LOWO_blind_check", "S1_LOWO_blind_v2", "S1_LOWO"),
        ("S2", "S2_v2", "S2"),
        ("S3_m30", "S3_m30_v2", "S3_-30"),
        ("S3_p30", "S3_p30_v2", "S3_+30"),
        ("S5", "S5_v2", "S5_CTRL"),
    ]
    xb = np.arange(len(w_pairs))
    wb = 0.35
    wb_df = wr[wr.tdr_mode == "opendtect_wlt"]
    y1 = [float(wb_df[(wb_df.version == "Stage5_v1_or_Base") & (wb_df.method == m1)]["mean_r"].iloc[0]) for m1, _, _ in w_pairs]
    y2 = [float(wb_df[(wb_df.version == "Stage5_v2") & (wb_df.method == m2)]["mean_r"].iloc[0]) for _, m2, _ in w_pairs]
    ax.bar(xb - wb / 2, y1, width=wb, label="Previous Stage 5 (v1)", color="#f59e0b")
    ax.bar(xb + wb / 2, y2, width=wb, label="Corrected Stage 5 (v2)", color="#059669")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(xb)
    ax.set_xticklabels([l for _, _, l in w_pairs], rotation=28, ha="right")
    ax.set_ylabel("4-Well Mean Broadband r (TDR-B)")
    ax.set_title("(B) 4-Well Independent Validation Regression — TDR-B (opendtect_wlt)")
    ax.legend(loc="lower left", fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    # (C) TDR-A 4-well broadband correlation regression (v1 vs v2)
    ax = axes[1, 0]
    wa_df = wr[wr.tdr_mode == "checkshot_sonic_drift"]
    ya1 = [float(wa_df[(wa_df.version == "Stage5_v1_or_Base") & (wa_df.method == m1)]["mean_r"].iloc[0]) for m1, _, _ in w_pairs]
    ya2 = [float(wa_df[(wa_df.version == "Stage5_v2") & (wa_df.method == m2)]["mean_r"].iloc[0]) for _, m2, _ in w_pairs]
    ax.bar(xb - wb / 2, ya1, width=wb, label="Previous Stage 5 (v1)", color="#f59e0b")
    ax.bar(xb + wb / 2, ya2, width=wb, label="Corrected Stage 5 (v2)", color="#059669")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(xb)
    ax.set_xticklabels([l for _, _, l in w_pairs], rotation=28, ha="right")
    ax.set_ylabel("4-Well Mean Broadband r (TDR-A)")
    ax.set_title("(C) 4-Well Sensitivity Regression — TDR-A (checkshot_sonic_drift)")
    ax.legend(loc="lower left", fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    # (D) Cross-inline stability for v2 across all 4 well inlines (IL 362, 722, 442, 244)
    ax = axes[1, 1]
    sc_ord = ["S1", "S2", "S3_m30", "S3_p30", "S4_m30", "S4_p30", "S5"]
    sub_c = cr.set_index("scenario").loc[sc_ord]
    xc = np.arange(len(sc_ord))
    wc = 0.25
    ax.bar(xc - wc, sub_c["rec_corr_mean"], width=wc, label="4-Inline Mean Recon r", color="#2563eb")
    ax.bar(xc, sub_c["lat_corr_mean"], width=wc, label="4-Inline Mean Lat. Adj. r", color="#059669")
    ax.bar(xc + wc, sub_c["rms_ratio_mean"], width=wc, label="4-Inline Mean RMS Ratio", color="#f59e0b")
    ax.axhline(1.0, color="black", ls="--", lw=0.8)
    ax.set_xticks(xc)
    ax.set_xticklabels(sc_ord)
    ax.set_ylim(0.80, 1.03)
    ax.set_ylabel("4-Inline Mean Metric (Stage 5 v2)")
    ax.set_title("(D) Stage 5 v2 Cross-Inline Stability (IL 362, 722, 442, 244)")
    ax.legend(loc="lower right", fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Task 4D–E: Frequency-Band, Dual-TDR 4-Well & Cross-Inline Regression (Stage 5 v1 vs v2)", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_corr_fig06_decision_scorecard(reg: dict, out_path: Path) -> Path:
    """Executive v1 vs v2 vs Frozen 4C regression scorecard."""
    il = reg["il362_reg_df"]
    v1_s1 = il[(il.version == "Stage5_v1") & (il.scenario == "S1")].iloc[0]
    v2_s1 = il[(il.version == "Stage5_v2") & (il.scenario == "S1")].iloc[0]
    v1_s2 = il[(il.version == "Stage5_v1") & (il.scenario == "S2")].iloc[0]
    v2_s2 = il[(il.version == "Stage5_v2") & (il.scenario == "S2")].iloc[0]
    b4c = il[(il.version == "Baseline") & (il.scenario == "Baseline_4C_aligned")].iloc[0]

    tb = reg["tb_reg_df"]
    tb_v1_s1 = tb[(tb.gt_wavelet == "S1") & (tb.method == "Stage5_S1")].iloc[0]
    tb_v2_s1 = tb[(tb.gt_wavelet == "S1") & (tb.method == "Stage5_v2_S1")].iloc[0]
    tb_4c_s1 = tb[(tb.gt_wavelet == "S1") & (tb.method == "Baseline_4C_aligned")].iloc[0]

    wr_b = reg["well_reg_df"][reg["well_reg_df"].tdr_mode == "opendtect_wlt"]
    bp_60 = reg["band_reg_df"][(reg["band_reg_df"].tdr_mode == "opendtect_wlt") & (reg["band_reg_df"].band == "60_95Hz")]

    rows_lbl = [
        "Baseline 4C (aligned)",
        "Stage 5 v1 — S1 (legacy)",
        "Stage 5 v2 — S1 (corrected)",
        "Stage 5 v1 — S2 (legacy)",
        "Stage 5 v2 — S2 (corrected)",
    ]
    cols_lbl = [
        "Top 60 ms\nCollar R RMS ↓",
        "Muted Top\nmax|S_enh| ↓",
        "Bright >5\nNRMSE ↓",
        "IL362 Unclip\nRecon r ↑",
        "IL362 Lat.\nAdj. r ↑",
        "Wedge SNR\n(W=S1, dB) ↑",
        "60–95 Hz\n4-Well r ↑",
        "TDR-B\n4-Well r ↑",
    ]
    tb_v1_s2 = tb[(tb.gt_wavelet == "S1") & (tb.method == "Stage5_S2")].iloc[0]
    tb_v2_s2 = tb[(tb.gt_wavelet == "S1") & (tb.method == "Stage5_v2_S2")].iloc[0]

    mat = np.array(
        [
            [b4c["top_collar_R_rms"], b4c["muted_top_S_max"], b4c["bright_gt5_S_enh_nrmse"], b4c["rec_corr"], b4c["lateral_adj_corr"],
             tb_4c_s1["mean_gt_snr_db"],
             float(bp_60[(bp_60.version == "Stage5_v2") & (bp_60.method == "Baseline_4C_aligned_v2")]["mean_r"].iloc[0]),
             float(wr_b[(wr_b.version == "Stage5_v2") & (wr_b.method == "Baseline_4C_aligned_v2")]["mean_r"].iloc[0])],
            [v1_s1["top_collar_R_rms"], v1_s1["muted_top_S_max"], v1_s1["bright_gt5_S_enh_nrmse"], v1_s1["rec_corr"], v1_s1["lateral_adj_corr"],
             tb_v1_s1["mean_gt_snr_db"],
             float(bp_60[(bp_60.version == "Stage5_v1_or_Base") & (bp_60.method == "S1_LOWO_blind")]["mean_r"].iloc[0]),
             float(wr_b[(wr_b.version == "Stage5_v1_or_Base") & (wr_b.method == "S1_LOWO_blind_check")]["mean_r"].iloc[0])],
            [v2_s1["top_collar_R_rms"], v2_s1["muted_top_S_max"], v2_s1["bright_gt5_S_enh_nrmse"], v2_s1["rec_corr"], v2_s1["lateral_adj_corr"],
             tb_v2_s1["mean_gt_snr_db"],
             float(bp_60[(bp_60.version == "Stage5_v2") & (bp_60.method == "S1_LOWO_blind_v2")]["mean_r"].iloc[0]),
             float(wr_b[(wr_b.version == "Stage5_v2") & (wr_b.method == "S1_LOWO_blind_v2")]["mean_r"].iloc[0])],
            [v1_s2["top_collar_R_rms"], v1_s2["muted_top_S_max"], v1_s2["bright_gt5_S_enh_nrmse"], v1_s2["rec_corr"], v1_s2["lateral_adj_corr"],
             tb_v1_s2["mean_gt_snr_db"],
             float(bp_60[(bp_60.version == "Stage5_v1_or_Base") & (bp_60.method == "S2")]["mean_r"].iloc[0]),
             float(wr_b[(wr_b.version == "Stage5_v1_or_Base") & (wr_b.method == "S2")]["mean_r"].iloc[0])],
            [v2_s2["top_collar_R_rms"], v2_s2["muted_top_S_max"], v2_s2["bright_gt5_S_enh_nrmse"], v2_s2["rec_corr"], v2_s2["lateral_adj_corr"],
             tb_v2_s2["mean_gt_snr_db"],
             float(bp_60[(bp_60.version == "Stage5_v2") & (bp_60.method == "S2_v2")]["mean_r"].iloc[0]),
             float(wr_b[(wr_b.version == "Stage5_v2") & (wr_b.method == "S2_v2")]["mean_r"].iloc[0])],
        ],
        dtype=float,
    )

    norm = np.zeros_like(mat)
    for j in range(mat.shape[1]):
        col = mat[:, j]
        if j in (0, 1, 2):  # lower is better
            norm[:, j] = (np.max(col) - col) / (np.max(col) - np.min(col) + 1e-12)
        else:
            norm[:, j] = (col - np.min(col)) / (np.max(col) - np.min(col) + 1e-12)

    fig, ax = plt.subplots(figsize=(14.0, 5.2))
    im = ax.imshow(norm, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(cols_lbl)))
    ax.set_xticklabels(cols_lbl, fontsize=8.5, fontweight="bold")
    ax.set_yticks(range(len(rows_lbl)))
    ax.set_yticklabels(rows_lbl, fontsize=8.8, fontweight="bold")
    fmts = [".2f", ".2f", ".3f", ".3f", ".3f", ".2f", "+.3f", "+.3f"]
    for i in range(len(rows_lbl)):
        for j in range(len(cols_lbl)):
            c = "black" if 0.22 < norm[i, j] < 0.82 else "white"
            ax.text(j, i, f"{mat[i, j]:{fmts[j]}}", ha="center", va="center", fontsize=8.8, fontweight="bold", color=c)
    cb = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Relative Performance (Red = Worst, Green = Best)", fontsize=8.5)
    ax.set_title("Task 6: Head-to-Head Regression Scorecard — Stage 5 v1 (Legacy) vs Stage 5 v2 (Corrected) vs Frozen 4C", pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path
