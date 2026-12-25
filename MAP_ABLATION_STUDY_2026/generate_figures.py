"""Generate all 5 Publication-Quality 300-DPI Figures for MAP_ABLATION_STUDY_2026.

Figures saved strictly inside ``MAP_ABLATION_STUDY_2026/figures/``:
  1. ``reflectivity_comparison.png``   — True R vs A1..A5, B1, B2 (identical clip ±0.06 dim. R)
  2. ``reconstruction_comparison.png`` — Observed, Reconstructed & Residual for A1..A5, B1, B2
  3. ``metric_comparison.png``         — Bar charts (Corr, MAE, NRMSE, Amp Ratio, ACF FWHM, False Peaks)
  4. ``thin_bed_comparison.png``       — Marmousi2 M-B closely spaced thin-bed zoom (R_est, S_rec & trace overlays)
  5. ``loss_comparison.png``           — 110-iter convergence (Total + individual components; warns not to equate total loss scales)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.6,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.6,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 6.8,
        "figure.titlesize": 11.4,
        "figure.titleweight": "bold",
        "savefig.dpi": 300,
    }
)

STUDY_DIR = Path(__file__).resolve().parent
ROOT = STUDY_DIR.parent
RES_DIR = STUDY_DIR / "results"
MET_DIR = STUDY_DIR / "metrics"
FIG_DIR = STUDY_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    cfg = json.loads((STUDY_DIR / "configs/ablation_configs.json").read_text())
    exps = cfg["experiments"]
    pds = cfg["primary_dataset"]
    sf = float(json.loads((ROOT / pds["scale_factors_json"]).read_text())[pds["regime_prefix"]])

    z1 = np.load(ROOT / pds["benchmark_npz"])
    t2 = z1["t2_ms"].astype(np.float64)
    x_km = z1["x_m"].astype(np.float64) / 1000.0
    S_obs = z1[f"{pds['regime_prefix']}_S_obs"].astype(np.float64)
    R_true_dim = z1[f"{pds['regime_prefix']}_R_phys"].astype(np.float64) / sf

    df_m = pd.read_csv(MET_DIR / "ablation_metrics.csv")
    df_full = df_m[df_m.region == "Full_SubSeafloor"].copy()
    df_p = pd.read_csv(MET_DIR / "thinbed_pair_recovery.csv")

    R_map = {e["id"]: np.load(RES_DIR / e["slug"] / "R_est.npy").astype(np.float64) / sf for e in exps}
    Sr_map = {e["id"]: np.load(RES_DIR / e["slug"] / "S_rec.npy").astype(np.float64) for e in exps}
    Res_map = {e["id"]: np.load(RES_DIR / e["slug"] / "S_res.npy").astype(np.float64) for e in exps}
    H_map = {e["id"]: pd.read_csv(RES_DIR / e["slug"] / "loss_history.csv") for e in exps}

    mt = (t2 >= 580.0) & (t2 <= 2640.0)
    ext = [x_km[0], x_km[-1], t2[mt][-1], t2[mt][0]]
    vlim_r = 0.06
    vlim_s = 2.6

    # =========================================================================
    # FIGURE 1: Reflectivity Comparison (True R + A1..A5, B1, B2) — 4 x 2
    # =========================================================================
    fig, axes = plt.subplots(4, 2, figsize=(15.4, 12.6), constrained_layout=True)
    panels = [("1. Ground-Truth Reflectivity (R_true)", R_true_dim)] + [
        (f"{i + 2}. {e['label']}", R_map[e["id"]]) for i, e in enumerate(exps)
    ]
    ims = []
    for i, (ax, (ttl, arr)) in enumerate(zip(axes.ravel(), panels)):
        im = ax.imshow(arr[mt], cmap="RdBu_r", vmin=-vlim_r, vmax=vlim_r, aspect="auto", extent=ext, interpolation="nearest")
        ims.append(im)
        ax.axhline(1500.0, color="lime", ls="--", lw=0.75, alpha=0.8)
        ax.set_title(ttl)
        if i % 2 == 0:
            ax.set_ylabel("TWT (ms)")
        if i >= 6:
            ax.set_xlabel("Lateral Distance (km)")
    fig.colorbar(ims[0], ax=axes.ravel().tolist(), orientation="horizontal", label=f"Dimensionless Reflectivity R (Shared Clip ±{vlim_r}, Zero AGC)", fraction=0.022, pad=0.02, aspect=60)
    fig.suptitle("Figure 1. Marmousi2 M-B (Piecewise Q = 70, 12 dB) — Reflectivity Comparison Across All 7 MAP Ablation Configurations")
    fig.savefig(FIG_DIR / "reflectivity_comparison.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: Seismic Reconstruction Comparison (Obs | S_rec | Residual) — 7 x 3
    # =========================================================================
    fig, axes = plt.subplots(7, 3, figsize=(15.8, 16.0), constrained_layout=True)
    for ri, e in enumerate(exps):
        eid = e["id"]
        rn = float(df_full[df_full.exp_id == eid]["rec_nrmse"].iloc[0])
        cols = [
            (f"Observed Seismic S_obs" if ri == 0 else "", S_obs[mt], vlim_s),
            (f"Reconstructed S_rec = W * R_est" if ri == 0 else "", Sr_map[eid][mt], vlim_s),
            (f"Residual (S_obs − S_rec)" if ri == 0 else "", Res_map[eid][mt], vlim_s * 0.5),
        ]
        for ci, (cttl, arr, vl) in enumerate(cols):
            ax = axes[ri, ci]
            im = ax.imshow(arr, cmap="RdBu_r", vmin=-vl, vmax=vl, aspect="auto", extent=ext, interpolation="nearest")
            if ri == 0:
                ax.set_title(cttl, fontsize=9.4)
            if ci == 0:
                ax.set_ylabel(f"{e['label']}\n(NRMSE={rn:.3f})\nTWT (ms)", fontsize=7.5, fontweight="bold")
            if ri == 6:
                ax.set_xlabel("Distance (km)")
            plt.colorbar(im, ax=ax, fraction=0.032, pad=0.012)
    fig.suptitle(f"Figure 2. Seismic Reconstruction & Residual Comparison — Marmousi2 M-B (S_obs/S_rec Clip ±{vlim_s}; Residual Clip ±{vlim_s*0.5:.1f})")
    fig.savefig(FIG_DIR / "reconstruction_comparison.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 3: Quantitative Metric Comparison (2 x 3 bar charts)
    # =========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(15.8, 8.2), constrained_layout=True)
    order = [e["id"] for e in exps]
    xlbls = ["A1\nData", "A2\n+Prior", "A3\n+Cauchy", "A4\n+TVx", "A5\nFull MAP", "B1\nL1 Sparse", "B2\nL1 Data"]
    colors = ["#888888", "#66aadd", "#3388cc", "#0066bb", "#003388", "#d95f02", "#7570b3"]
    xb = np.arange(len(order))

    metric_specs = [
        ("refl_corr", "A. Reflectivity Correlation r (↑ better)", None, "{:.4f}"),
        ("refl_mae_dim", "B. Reflectivity MAE (dim. R, ↓ better)", None, "{:.5f}"),
        ("refl_nrmse", "C. Reflectivity NRMSE (↓ better)", None, "{:.4f}"),
        ("amp_ratio_rms", "D. Amplitude Ratio — RMS (1.0 = ideal)", 1.0, "{:.3f}"),
        ("refl_acf_fwhm_ms", "E. Reflectivity ACF FWHM (ms, ↓ narrower)", float(df_full["true_refl_acf_fwhm_ms"].iloc[0]), "{:.2f}"),
        ("pk_tol2ms_false_per_trace", "F. False Peaks / Trace (|R|>0.015, ±2 ms, ↓)", 0.0, "{:.2f}"),
    ]
    for ax, (col, ttl, ref_y, fmt) in zip(axes.ravel(), metric_specs):
        vals = [float(df_full[df_full.exp_id == eid][col].iloc[0]) for eid in order]
        bars = ax.bar(xb, vals, color=colors, width=0.66, edgecolor="#222222", lw=0.5)
        if ref_y is not None and ref_y > 0:
            rlbl = "Ideal (1.0)" if col == "amp_ratio_rms" else f"True R ({ref_y:.2f} ms)"
            ax.axhline(ref_y, color="#cc3311", ls="--", lw=1.0, label=rlbl)
            ax.legend(loc="upper right", fontsize=6.9)
        ymax = max(vals + ([ref_y] if ref_y is not None else [0.0]))
        ymin = min(0.0, min(vals))
        span = max(ymax - ymin, 1e-6)
        ax.set_ylim(ymin, ymax + 0.19 * span)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.025 * span, fmt.format(v), ha="center", va="bottom", fontsize=6.7, fontweight="bold")
        ax.set_xticks(xb); ax.set_xticklabels(xlbls, fontsize=7.6)
        ax.set_title(ttl, fontsize=9.0); ax.grid(True, axis="y", alpha=0.28)
    fig.suptitle("Figure 3. Quantitative Metric Comparison on Full Sub-Seafloor (680–2580 ms, x = 0.5–16.5 km) — Marmousi2 M-B")
    fig.savefig(FIG_DIR / "metric_comparison.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 4: Thin-Bed Comparison (Deep Salt Flank zoom + trace overlays)
    # =========================================================================
    # Top 2 rows (4 cols each): True R + A1..A5, B1, B2 reflectivity zoom on Deep Salt Flank (4.2-6.2 km, 2240-2520 ms)
    # Row 3 (4 cols): 2 representative single-trace reflectivity overlays + 2 reconstructed seismic overlays
    fig = plt.figure(figsize=(16.2, 11.4), constrained_layout=True)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.0, 1.15])
    mtz = (t2 >= 2240.0) & (t2 <= 2520.0)
    mxz = (x_km >= 4.2) & (x_km <= 6.2)
    extz = [x_km[mxz][0], x_km[mxz][-1], t2[mtz][-1], t2[mtz][0]]

    z_items = [("True R (dim.)", R_true_dim)] + [(e["label"], R_map[e["id"]]) for e in exps]
    for idx, (ttl, arr) in enumerate(z_items):
        ax = fig.add_subplot(gs[idx // 4, idx % 4])
        im = ax.imshow(arr[np.ix_(mtz, mxz)], cmap="RdBu_r", vmin=-vlim_r, vmax=vlim_r, aspect="auto", extent=extz, interpolation="nearest")
        ax.set_title(ttl, fontsize=8.8)
        if idx % 4 == 0:
            ax.set_ylabel("TWT (ms)")
        ax.set_xlabel("Distance (km)", fontsize=7.8)
        plt.colorbar(im, ax=ax, fraction=0.045, pad=0.018)

    # Trace-level reflectivity & reconstructed seismic comparisons on 2 verified thin-bed pairs:
    # (1) GasSand_Pinchout_12ms at x=2.6 km (1336-1348 ms, stationary), (2) SaltFlank_Deep_16ms/12ms at x=4.2 km (2000-2060 & 2260-2320 ms)
    t_specs = [
        (0, "Gas-Sand Pinch-Out (x=2.6 km, 12 ms)\nReflectivity R (dim.)", 2.6, 1300.0, 1385.0, (1336, 1348), "refl"),
        (1, "Gas-Sand Pinch-Out (x=2.6 km, 12 ms)\nReconstructed Seismic", 2.6, 1300.0, 1385.0, (1336, 1348), "seis"),
        (2, "Deep Salt Flank (x=4.2 km, 16 ms)\nReflectivity R (dim.)", 4.2, 1985.0, 2065.0, (2016, 2032), "refl"),
        (3, "Deep Salt Flank (x=4.2 km, 16 ms)\nReconstructed Seismic", 4.2, 1985.0, 2065.0, (2016, 2032), "seis"),
    ]
    st_styles = [
        ("A1", "A1 Data-only", "#888888", ":", 1.2),
        ("A2", "A2 +Prior", "#66aadd", "--", 1.2),
        ("A3", "A3 +Cauchy", "#1b9e77", "--", 1.2),
        ("A5", "A5 Full MAP", "#003388", "-", 1.7),
        ("B1", "B1 L1 Sparse", "#d95f02", "-.", 1.5),
        ("B2", "B2 L1 Data", "#7570b3", "-.", 1.4),
    ]
    for ci, ttl, xloc, y0, y1, (ta, tbv), kind in t_specs:
        ax = fig.add_subplot(gs[2, ci])
        jx = int(np.argmin(np.abs(x_km - xloc)))
        mtt = (t2 >= y0) & (t2 <= y1)
        tt = t2[mtt]
        ax.axhline(ta, color="#cc3311", ls=":", lw=0.85, alpha=0.8)
        ax.axhline(tbv, color="#cc3311", ls=":", lw=0.85, alpha=0.8)
        if kind == "refl":
            ax.plot(R_true_dim[mtt, jx], tt, "k-", lw=1.6, label="True R")
            for eid, lbl, col, ls, lw in st_styles:
                ax.plot(R_map[eid][mtt, jx], tt, color=col, ls=ls, lw=lw, label=lbl)
            ax.set_xlabel("Reflectivity R (dim.)")
        else:
            ax.plot(S_obs[mtt, jx], tt, "k-", lw=1.6, label="Observed S_obs")
            for eid, lbl, col, ls, lw in st_styles:
                ax.plot(Sr_map[eid][mtt, jx], tt, color=col, ls=ls, lw=lw, label=lbl)
            ax.set_xlabel("Seismic Amplitude")
        ax.invert_yaxis(); ax.set_ylim(y1, y0)
        ax.set_title(ttl, fontsize=8.4); ax.grid(True, alpha=0.28)
        if ci == 0:
            ax.set_ylabel("TWT (ms)")
        if ci in (0, 1):
            ax.legend(loc="lower right", fontsize=5.8)
    fig.suptitle("Figure 4. Thin-Bed Recovery Comparison — Deep Salt Flank Zoom (clip ±0.06) & Trace-Level Overlays (Marmousi2 M-B)")
    fig.savefig(FIG_DIR / "thin_bed_comparison.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 5: Loss Convergence (2 x 3: Total + 5 individual components)
    # =========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 8.2), constrained_layout=True)
    line_specs = [
        ("A1", "A1 Data-only", "#888888", ":", 1.5),
        ("A2", "A2 Data + Prior", "#66aadd", "--", 1.5),
        ("A3", "A3 + Cauchy", "#1b9e77", "--", 1.5),
        ("A4", "A4 + TVx", "#0066bb", "-.", 1.5),
        ("A5", "A5 Full MAP", "#002266", "-", 2.0),
        ("B1", "B1 L1 sparsity", "#d95f02", "-.", 1.6),
        ("B2", "B2 L1 data", "#7570b3", "-", 1.6),
    ]
    comp_specs = [
        ("total_loss", "A. Active Total Loss (Not Directly Comparable Across Objectives!)", True),
        ("data_loss_l2_diag", "B. Tapered L2 Data Residual (Common Scale, All Runs)", True),
        ("prior_loss", "C. Unweighted Prior Loss ||R − R_prior||²", False),
        ("sparsity_loss_active", "D. Active Sparsity Term (Cauchy vs. B1 L1; Diff. Scales)", True),
        ("tvx_loss", "E. Unweighted Lateral TV (Charbonnier)", False),
        ("tvt_loss", "F. Unweighted Tapered-Edge Temporal TV (Collars Only)", False),
    ]
    for ax, (col, ttl, use_log) in zip(axes.ravel(), comp_specs):
        for eid, lbl, clr, ls, lw in line_specs:
            h = H_map[eid]
            y = h[col].to_numpy(dtype=np.float64)
            if use_log:
                y = np.maximum(y, 1e-8)
            ax.plot(h["iter"], y, color=clr, ls=ls, lw=lw, label=lbl)
        if use_log:
            ax.set_yscale("log")
        ax.set_title(ttl, fontsize=8.4)
        ax.set_xlabel("Adam Iteration (lr = 0.04)")
        ax.set_ylabel("Loss Value")
        ax.set_xlim(1, 110); ax.grid(True, alpha=0.28)
    axes[0, 1].legend(loc="upper right", fontsize=6.4, ncol=2)
    fig.suptitle("Figure 5. Optimization Convergence Histories (110 Iterations) — Marmousi2 M-B (Interpret Total Loss Per-Objective Only)")
    fig.savefig(FIG_DIR / "loss_comparison.png", dpi=300)
    plt.close(fig)

    print("ALL 5 MAP ABLATION 300-DPI FIGURES GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
