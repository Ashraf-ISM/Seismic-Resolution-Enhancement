"""Publication-quality plotting suite (300 DPI) for multi-well F3 wavelet calibration."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seisres.welltie import pipeline, tie
from seisres.welltie import wavelet as wt_wavelet

try:
    from scripts.statistical_wavelet import EXTRACTION_WINDOWS, WAVELET_LENGTHS
    from scripts.synthetic_well_tie import PRIMARY_WIN, TDR_MODES, WELLS, build_tdr, prepare_well_data
except ImportError:
    from statistical_wavelet import EXTRACTION_WINDOWS, WAVELET_LENGTHS
    from synthetic_well_tie import PRIMARY_WIN, TDR_MODES, WELLS, build_tdr, prepare_well_data

# Colorblind-friendly Okabe-Ito-inspired palette
WELL_COLORS = {
    "F02-1": "#0072B2",
    "F03-2": "#E69F00",
    "F03-4": "#009E73",
    "F06-1": "#D55E00",
    "POOLED": "#111111",
}


def set_pub_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def plot_01_well_logs_qc_and_tdr(root: Path, out_dir: Path) -> Path:
    set_pub_style()
    cfg = pipeline.load_config(root=root)
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 8.8), constrained_layout=True)

    for j, well in enumerate(WELLS):
        wd = prepare_well_data(well, cfg, tdr_mode="checkshot_sonic_drift", clip_to_checkshot=True)
        d = wd["logs_df"]
        z = d.depth_m.to_numpy()
        ai = d.ai_calc.to_numpy() / 1e6  # 10^6 (m/s)*(kg/m3)
        good = d.good.to_numpy(bool)

        # Row 0: AI log & QC status vs MD
        ax = axes[0, j]
        ax.plot(ai, z, color="#B8B8B8", lw=0.65, label="Excluded (QC flag)")
        ai_good = np.where(good, ai, np.nan)
        ax.plot(ai_good, z, color=WELL_COLORS[well], lw=0.85, label="QC-good AI")
        # Mark washout / fill / checkshot max
        if d.flag_washout.any():
            for a_i, b_i in _runs(z, d.flag_washout.to_numpy(bool)):
                ax.axhspan(a_i, b_i, color="#D55E00", alpha=0.14)
        ax.axhline(wd["kz"][-1], color="#CC79A7", ls="--", lw=1.2, label=f"Max CS knot ({wd['kz'][-1]:.0f} m)")
        ax.invert_yaxis()
        ax.set_xlim(2.0, min(11.0, float(np.nanpercentile(ai, 99.5) * 1.1)))
        ax.set_ylim(min(2150.0, float(z.max()) + 40.0), 0.0)
        cal_tag = "Caliper YES" if wd["qrep"]["caliper_available"] else "NO Caliper"
        ax.set_title(f"{well} ({cal_tag})\nQC-good: {wd['qrep']['frac_good']*100:.1f}%")
        ax.set_xlabel("Acoustic Impedance ($10^6$ kg$\\cdot$m$^{-2}$s$^{-1}$)")
        if j == 0:
            ax.set_ylabel("Measured Depth (m)")
        if j == 0:
            ax.legend(loc="lower right", frameon=True, fontsize=7.5)

        # Row 1: TDR differences relative to checkshot_sonic_drift
        ax2 = axes[1, j]
        ekb = wd["ekb_m"]
        td_cs, kz, kt, _ = build_tdr(well, cfg, d, ekb, "checkshot_sonic_drift")
        td_wl, _, _, _ = build_tdr(well, cfg, d, ekb, "opendtect_wlt")
        td_dt, _, _, _ = build_tdr(well, cfg, d, ekb, "DT_model")
        td_ln, _, _, _ = build_tdr(well, cfg, d, ekb, "checkshot_linear")

        z_eval = np.linspace(max(300.0, float(z.min())), min(1800.0, float(z.max()), float(kz[-1])), 200)
        t_ref = td_cs(z_eval) * 1e3
        ax2.axhline(0.0, color="black", lw=0.9, ls=":")
        for lbl, td_alt, col, ls in [
            ("OpendTect .wlt", td_wl, "#009E73", "-"),
            ("DT_model", td_dt, "#D55E00", "--"),
            ("Checkshot linear", td_ln, "#0072B2", "-."),
        ]:
            dt_diff = td_alt(z_eval) * 1e3 - t_ref
            ax2.plot(z_eval, dt_diff, color=col, ls=ls, lw=1.5, label=lbl)
        # Shade 600-1300 m approx target interval
        ax2.axvspan(600, min(1300, float(kz[-1])), color="#CCCCCC", alpha=0.22, label="Target ~600-1300 m")
        ax2.set_title(f"{well}: TDR − Checkshot Sonic-Drift")
        ax2.set_xlabel("Measured Depth (m)")
        if j == 0:
            ax2.set_ylabel("$\\Delta$TWT (ms)")
            ax2.legend(loc="best", frameon=True, fontsize=7.3)

    fig.suptitle(
        "F3 Multi-Well Log QC (Density/Sonic/Washout/Checkshot Bounds) and Time–Depth Model Discrepancies",
        fontsize=12.5,
        fontweight="bold",
    )
    out_path = out_dir / "figures/01_well_logs_qc_and_tdr.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _runs(z: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return [(float(z[a]), float(z[b - 1])) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if z[b - 1] - z[a] >= 3.0]


def plot_02_statistical_wavelet_analysis(out_dir: Path) -> Path:
    set_pub_style()
    b = np.load(out_dir / "wavelets/statistical_wavelets_bundle.npz")
    sim_df = pd.read_csv(out_dir / "tables/task2_statistical_wavelet_similarity_matrix.csv", index_col=0)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), constrained_layout=True)

    # A. Mean trace autocorrelations
    ax = axes[0, 0]
    lags = b["acf_lags_ms"]
    for w in WELLS:
        ax.plot(lags, b[f"acf_{w}_600_1300"], lw=1.1, alpha=0.85, color=WELL_COLORS[w], label=w)
    ax.plot(lags, b["acf_pooled_mean"], lw=2.0, color="black", label="POOLED (484 tr)")
    ax.set_xlim(-100, 100)
    ax.set_title("A. Mean Trace Autocorrelation (600–1300 ms)")
    ax.set_xlabel("Lag (ms)")
    ax.set_ylabel("Normalized ACF")
    ax.legend(fontsize=7.5, ncol=2)

    # B. Statistical wavelets across wells vs external references
    ax = axes[0, 1]
    t31 = b["t_ms_31"]
    for w in WELLS:
        ax.plot(t31, b[f"w_{w}_600_1300"], lw=1.1, alpha=0.8, color=WELL_COLORS[w], label=w)
    ax.plot(t31, b["w_pooled_600_1300_31"], lw=2.2, color="black", label="POOLED ACF")
    ax.plot(t31, b["w_od_stat120_pospeak"], lw=1.4, ls="--", color="#CC79A7", label="−stat_120 (OpendTect)")
    ax.set_title("B. Zero-Phase Statistical Wavelets (L = 124 ms)")
    ax.set_xlabel("Lag (ms)")
    ax.set_ylabel("Normalized Amplitude")
    ax.legend(fontsize=7.3, ncol=2)

    # C. Raw vs smoothed amplitude spectrum (pooled) + per-well spectra
    ax = axes[0, 2]
    f = b["freqs_hz"]
    ax.plot(f, b["amp_pooled_raw"] / b["amp_pooled_raw"].max(), color="#888888", lw=1.0, ls=":", label="POOLED raw")
    for w in WELLS:
        a = b[f"amp_{w}_600_1300"]
        ax.plot(f, a / a.max(), lw=1.1, alpha=0.8, color=WELL_COLORS[w], label=w)
    ax.plot(f, b["amp_pooled_smooth"] / b["amp_pooled_smooth"].max(), color="black", lw=2.0, label="POOLED smoothed")
    ax.axhline(10 ** (-6 / 20), color="#CC79A7", ls="--", lw=0.9, label="−6 dB threshold")
    ax.set_xlim(0, 125)
    ax.set_title("C. Amplitude Spectra (600–1300 ms)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized Amplitude")
    ax.legend(fontsize=7.2, ncol=2)

    # D. Extraction-window nonstationarity (pooled spectra across 5 windows)
    ax = axes[1, 0]
    wcols = ["#111111", "#0072B2", "#009E73", "#E69F00", "#D55E00"]
    for (wname, t0, t1), col in zip(EXTRACTION_WINDOWS, wcols):
        a = b[f"amp_pooled_{wname}"]
        ax.plot(f, a / a.max(), lw=1.5, color=col, label=f"{int(t0)}–{int(t1)} ms")
    ax.set_xlim(0, 125)
    ax.set_title("D. Window-Length & Depth Nonstationarity")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized Amplitude")
    ax.legend(fontsize=7.8)

    # E. Wavelet-length sensitivity (21, 31, 41, 51 samples)
    ax = axes[1, 1]
    lcols = ["#0072B2", "#111111", "#009E73", "#D55E00"]
    for L, col in zip(WAVELET_LENGTHS, lcols):
        ax.plot(b[f"t_ms_len{L}"], b[f"w_pooled_len{L}"], lw=1.4 if L != 31 else 2.2, color=col, label=f"L={L} ({L*4} ms)")
    ax.set_xlim(-104, 104)
    ax.set_title("E. Wavelet-Length Sensitivity (POOLED 600–1300 ms)")
    ax.set_xlabel("Lag (ms)")
    ax.set_ylabel("Normalized Amplitude")
    ax.legend(fontsize=7.8)

    # F. Cross-well & reference similarity matrix
    ax = axes[1, 2]
    mat = sim_df.to_numpy(float)
    im = ax.imshow(mat, vmin=0.88, vmax=1.0, cmap="YlGnBu")
    ax.set_xticks(range(len(sim_df.columns)))
    ax.set_yticks(range(len(sim_df.index)))
    short = [c.replace("OpendTect_-stat120", "-stat_120").replace("Prev_stat_F3", "Prev_F3") for c in sim_df.columns]
    ax.set_xticklabels(short, rotation=35, ha="right", fontsize=7.8)
    ax.set_yticklabels(short, fontsize=7.8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=7.0,
                    color="white" if mat[i, j] > 0.965 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Waveform Pearson r")
    ax.set_title("F. Cross-Well Statistical Wavelet Similarity")

    fig.suptitle(
        "Task 2: Autocorrelation-Based Zero-Phase Statistical Wavelet Analysis Across F3 Wells & Windows",
        fontsize=12.5,
        fontweight="bold",
    )
    out_path = out_dir / "figures/02_statistical_wavelet_analysis.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_03_well_reflectivity_and_spectra(out_dir: Path) -> Path:
    set_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.6), constrained_layout=True)

    # Panel A & B: Time-domain reflectivity traces (600-1300 ms) for both TDRs
    for col_i, (tdr_mode, title_tag) in enumerate(
        [("checkshot_sonic_drift", "TDR-A: Checkshot Sonic-Drift"), ("opendtect_wlt", "TDR-B: OpendTect .wlt")]
    ):
        ax = axes[0, col_i]
        for k, w in enumerate(WELLS):
            tag = w.replace("-", "_")
            d = np.load(out_dir / f"synthetics/{tag}_synthetics_{tdr_mode}.npz")
            t = d["times_ms"]
            m = (t >= 600.0) & (t <= 1300.0)
            r = d["reflectivity_zero_filled"][m]
            v = d["valid_mask"][m]
            sc = np.nanpercentile(np.abs(r[v]), 99) if v.any() else 1.0
            rn = r / (sc + 1e-30)
            offset = k * 2.6
            ax.plot(t[m], rn + offset, lw=0.8, color=WELL_COLORS[w], label=f"{w} (n_valid={int(v.sum())})")
            # Shade invalid segments
            inv = ~v
            if inv.any():
                for a_t, b_t in _runs(t[m], inv):
                    ax.fill_between([a_t, b_t], offset - 0.9, offset + 0.9, color="#D55E00", alpha=0.14)
        ax.set_yticks([k * 2.6 for k in range(len(WELLS))])
        ax.set_yticklabels(WELLS)
        ax.set_xlim(600, 1300)
        ax.set_xlabel("Two-Way Time (ms)")
        ax.set_ylabel("Well (normalized $R$)")
        ax.set_title(f"QC-Filtered Sinc-Resampled Reflectivity — {title_tag}\n(orange shading = excluded washout/fill/gap)")

    # Panel C: Blue reflectivity amplitude spectra vs seismic amplitude spectra
    ax = axes[1, 0]
    r_specs, s_specs = [], []
    f_ref = None
    for w in WELLS:
        tag = w.replace("-", "_")
        d = np.load(out_dir / f"synthetics/{tag}_synthetics_opendtect_wlt.npz")
        f = d["spec_f_hz"]
        f_ref = f
        ar = d["spec_r_amp"] / (d["spec_r_amp"].max() + 1e-30)
        as_ = d["spec_s_amp"] / (d["spec_s_amp"].max() + 1e-30)
        r_specs.append(ar)
        s_specs.append(as_)
        ax.plot(f, ar, lw=1.0, alpha=0.6, color=WELL_COLORS[w], label=f"{w} |R(f)|")
    mean_r = np.mean(r_specs, axis=0)
    mean_s = np.mean(s_specs, axis=0)
    ax.plot(f_ref, mean_r / mean_r.max(), lw=2.3, color="#111111", label="Mean Well |R(f)| (BLUE)")
    ax.plot(f_ref, mean_s / mean_s.max(), lw=2.2, ls="--", color="#CC79A7", label="Mean Seismic |S(f)|")
    ax.set_xlim(0, 125)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized Amplitude Spectrum")
    ax.set_title("C. Blue Reflectivity Spectrum Explains Statistical Wavelet Bias\n(|R(f)| rises toward Nyquist -> biases |S(f)| peak upward)")
    ax.legend(fontsize=7.5, ncol=2, loc="lower right")

    # Panel D: Spectral ratio |S(f)| / |R(f)| vs Statistical vs Joint LSQ wavelet spectra
    ax = axes[1, 1]
    ratio = mean_s / (mean_r + 0.08 * mean_r.max())
    ratio /= ratio.max() + 1e-30
    w_stat = np.load(out_dir / "wavelets/stat_pooled_600_1300ms_4ms.npy")
    w_lsq = np.load(out_dir / "wavelets/well_lsq_joint_opendtect_wlt_600_1300ms_4ms.npy")
    w_r35 = np.load(out_dir / "wavelets/ricker_35Hz_pos_4ms.npy")
    for lbl, ww, col, ls in [
        ("Statistical pooled (|S| ~ |W||R|)", w_stat, "#111111", "-"),
        ("Well-based Joint LSQ (TDR-B)", w_lsq, "#009E73", "-"),
        ("Ricker 35 Hz reference", w_r35, "#0072B2", "--"),
    ]:
        fw, Wf = wt_wavelet.spectrum(ww, 4.0)
        ax.plot(fw, np.abs(Wf) / np.abs(Wf).max(), lw=1.9, color=col, ls=ls, label=lbl)
    ax.plot(f_ref, ratio, lw=1.5, ls=":", color="#D55E00", label="Regularized |S(f)| / |R(f)| ratio")
    ax.set_xlim(0, 110)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized Amplitude Spectrum")
    ax.set_title("D. Deconvolving Blue Reflectivity Recovers ~35 Hz Wavelet Peak")
    ax.legend(fontsize=7.8)

    fig.suptitle(
        "Task 3: Well-Derived Reflectivity, Blue-Spectrum Verification, and Spectral Bias Diagnosis",
        fontsize=12.5,
        fontweight="bold",
    )
    out_path = out_dir / "figures/03_well_reflectivity_and_spectra.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_04_wavelet_comparison(out_dir: Path) -> Path:
    set_pub_style()
    w_stat = np.load(out_dir / "wavelets/stat_pooled_600_1300ms_4ms.npy")
    w_r35 = np.load(out_dir / "wavelets/ricker_35Hz_pos_4ms.npy")
    b_stat = np.load(out_dir / "wavelets/statistical_wavelets_bundle.npz")
    w_od120 = b_stat["w_od_stat120_raw_negpeak"]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), constrained_layout=True)

    for row_i, (tdr_mode, tdr_title) in enumerate(
        [("checkshot_sonic_drift", "TDR-A: Checkshot Sonic-Drift"), ("opendtect_wlt", "TDR-B: OpendTect .wlt")]
    ):
        bl = np.load(out_dir / f"wavelets/well_lsq_bundle_{tdr_mode}.npz")
        t_ms = bl["t_ms"]
        wj = bl["w_joint"]

        # Col 0: Waveforms
        ax = axes[row_i, 0]
        for w in WELLS:
            key = f"w_single_{w}"
            if key in bl:
                ax.plot(t_ms, bl[key], lw=0.95, alpha=0.55, color=WELL_COLORS[w], label=f"LSQ {w}")
        ax.plot(t_ms, wj, lw=2.3, color="#111111", label="LSQ Joint 4-well")
        ax.plot(t_ms, -w_stat, lw=1.6, ls="--", color="#CC79A7", label="−Stat pooled")
        ax.plot(t_ms, w_od120, lw=1.2, ls=":", color="#7F7F7F", label="OpendTect stat_120")
        ax.plot(t_ms, -w_r35, lw=1.4, ls="-.", color="#0072B2", label="−Ricker 35 Hz")
        ax.axvline(0.0, color="black", lw=0.6, alpha=0.4)
        ax.set_title(f"{tdr_title} — Waveforms")
        ax.set_xlabel("Lag (ms)")
        ax.set_ylabel("Normalized Amplitude")
        if row_i == 0:
            ax.legend(fontsize=6.9, ncol=2, loc="lower right")

        # Col 1: Amplitude spectra
        ax = axes[row_i, 1]
        for w in WELLS:
            key = f"w_single_{w}"
            if key in bl:
                fw, Wf = wt_wavelet.spectrum(bl[key], 4.0)
                ax.plot(fw, np.abs(Wf) / np.abs(Wf).max(), lw=0.95, alpha=0.5, color=WELL_COLORS[w])
        for lbl, ww, col, ls in [
            ("LSQ Joint 4-well", wj, "#111111", "-"),
            ("−Stat pooled", -w_stat, "#CC79A7", "--"),
            ("−Ricker 35 Hz", -w_r35, "#0072B2", "-."),
        ]:
            fw, Wf = wt_wavelet.spectrum(ww, 4.0)
            ax.plot(fw, np.abs(Wf) / np.abs(Wf).max(), lw=2.0, color=col, ls=ls, label=lbl)
        ax.set_xlim(0, 100)
        ax.set_title(f"{tdr_title} — Amplitude Spectra")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Normalized Amplitude")
        ax.legend(fontsize=7.6)

        # Col 2: Phase spectra (10-70 Hz)
        ax = axes[row_i, 2]
        for w in WELLS:
            key = f"w_lowo_holdout_{w}"
            if key in bl:
                fw, Wf = wt_wavelet.spectrum(bl[key], 4.0)
                m = (fw >= 10) & (fw <= 70)
                ph_deg = np.rad2deg(np.angle(Wf[m]))
                ax.plot(fw[m], ph_deg, lw=1.1, alpha=0.7, color=WELL_COLORS[w], label=f"LOWO (excl {w})")
        fw, Wf = wt_wavelet.spectrum(wj, 4.0)
        m = (fw >= 10) & (fw <= 70)
        ax.plot(fw[m], np.rad2deg(np.angle(Wf[m])), lw=2.2, color="#111111", label="LSQ Joint")
        ax.axhline(180, color="#CC79A7", ls="--", lw=1.0, label="±180° (reversed 0-phase)")
        ax.axhline(-180, color="#CC79A7", ls="--", lw=1.0)
        ax.axhline(0, color="#999999", ls=":", lw=0.8)
        ax.set_ylim(-195, 195)
        ax.set_yticks([-180, -90, 0, 90, 180])
        short_tag = "TDR-A" if row_i == 0 else "TDR-B"
        ax.set_title(f"{short_tag} — Phase Spectra (10–70 Hz)")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Phase (deg)")
        ax.legend(fontsize=7.0, loc="center right")

    fig.suptitle(
        "Task 4: Statistical vs Well-Based Regularized LSQ vs Ricker Reference Wavelets (600–1300 ms)",
        fontsize=12.5,
        fontweight="bold",
    )
    out_path = out_dir / "figures/04_wavelet_comparison_stat_lsq_ricker.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_05_phase_polarity_heatmaps(out_dir: Path) -> Path:
    set_pub_style()
    scen = pd.read_csv(out_dir / "tables/task5_scenario_evaluation_all_wells.csv")
    circ = pd.read_csv(out_dir / "tables/task5_full_phase_circle_curves.csv")
    pi = pd.read_csv(out_dir / "tables/task6_phase_polarity_uncertainty.csv")

    fig = plt.figure(figsize=(16.0, 8.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.45, 1.15, 0.85])

    scen_order = [f"+{p}°" for p in [0, 15, 30, 45, 60, 90]] + [f"−{p}°" for p in [0, 15, 30, 45, 60, 90]]

    for row_i, (tdr_mode, tdr_title) in enumerate(
        [("checkshot_sonic_drift", "TDR-A: Checkshot Sonic-Drift"), ("opendtect_wlt", "TDR-B: OpendTect .wlt")]
    ):
        # Col 0: Requested Phase x Polarity Heatmap (statistical_pooled, fixed 0 ms shift)
        ax = fig.add_subplot(gs[row_i, 0])
        sub = scen[(scen.tdr_mode == tdr_mode) & (scen.wavelet_family == "statistical_pooled")]
        mat = np.zeros((len(WELLS) + 1, len(scen_order)))
        for wi, w in enumerate(WELLS):
            for ci, (pol, ph) in enumerate([(p, a) for p in ("+", "-") for a in [0, 15, 30, 45, 60, 90]]):
                val = sub[(sub.well == w) & (sub.polarity == pol) & (sub.phase_rot_deg == ph)]["pearson_r"].iloc[0]
                mat[wi, ci] = val
        mat[-1, :] = mat[:-1, :].mean(axis=0)

        im = ax.imshow(mat, vmin=-0.55, vmax=0.55, cmap="RdBu_r", aspect="auto")
        ax.set_xticks(range(len(scen_order)))
        ax.set_xticklabels(scen_order, rotation=35, ha="right", fontsize=8.0)
        ax.set_yticks(range(len(WELLS) + 1))
        ax.set_yticklabels(WELLS + ["MEAN"])
        ax.axvline(5.5, color="black", lw=1.6)
        ax.axhline(3.5, color="black", lw=1.4)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", fontsize=7.0,
                        color="white" if abs(mat[i, j]) > 0.36 else "black")
        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="Pearson r (0 ms shift)")
        ax.set_title(f"{tdr_title}\nA. Phase × Polarity Grid (Statistical Pooled, 0 ms)")

        # Col 1: Full-circle (-180..+180 deg) phase correlation curves
        ax2 = fig.add_subplot(gs[row_i, 1])
        csub = circ[circ.tdr_mode == tdr_mode]
        mean_curve = None
        for w in WELLS:
            cw = csub[csub.well == w].sort_values("phase_deg")
            ph = np.r_[cw.phase_deg.to_numpy(), 180.0]
            rr = np.r_[cw.pearson_r.to_numpy(), cw.pearson_r.iloc[0]]
            ax2.plot(ph, rr, lw=1.5, color=WELL_COLORS[w], label=w)
            mean_curve = rr if mean_curve is None else mean_curve + rr
        mean_curve /= len(WELLS)
        ax2.plot(ph, mean_curve, lw=2.3, color="#111111", ls="--", label="4-well mean")
        ax2.axhline(0.0, color="black", lw=0.7, alpha=0.5)
        ax2.axvline(0.0, color="#999999", lw=0.8, ls=":")
        ax2.axvline(-180.0, color="#CC79A7", lw=1.1, ls="--")
        ax2.axvline(180.0, color="#CC79A7", lw=1.1, ls="--")
        ax2.set_xlim(-180, 180)
        ax2.set_xticks([-180, -135, -90, -45, 0, 45, 90, 135, 180])
        ax2.set_ylim(-0.62, 0.74)
        ax2.set_xlabel("Wavelet Constant Phase (deg; ±180° = reversed)")
        ax2.set_ylabel("Pearson r (0 ms shift)")
        ax2.set_title("B. Full-Circle Phase Scan (600–1300 ms)")
        ax2.legend(fontsize=7.2, ncol=3, loc="upper center", frameon=True)

        # Col 2: Polar plot of best phase per well & cross-well resultant R
        ax3 = fig.add_subplot(gs[row_i, 2], projection="polar")
        psub = pi[(pi.tdr_mode == tdr_mode) & (pi.well != "CROSS_WELL_SUMMARY")]
        pcw = pi[(pi.tdr_mode == tdr_mode) & (pi.well == "CROSS_WELL_SUMMARY")].iloc[0]
        for _, r in psub.iterrows():
            ang = np.deg2rad(r.best_phase_deg)
            ax3.annotate(
                "",
                xy=(ang, r.best_phase_r),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", lw=2.0, color=WELL_COLORS[r.well]),
            )
            ax3.scatter([ang], [r.best_phase_r], color=WELL_COLORS[r.well], s=32, zorder=5, label=f"{r.well} ({r.best_phase_deg:+.0f}°)")
        # Resultant vector (scaled to 0.55 radius for visibility)
        R_val = float(pcw.boot_phase_resultant_R)
        mu_rad = np.deg2rad(float(pcw.boot_phase_circ_mean_deg))
        ax3.annotate(
            "",
            xy=(mu_rad, 0.58 * R_val),
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", lw=2.8, color="black"),
        )
        ax3.set_ylim(0, 0.65)
        ax3.set_yticks([0.2, 0.4, 0.6])
        ax3.set_theta_zero_location("E")
        ax3.set_title(
            f"C. Best-Phase Consistency\nMean={pcw.boot_phase_circ_mean_deg:+.0f}°, R={R_val:.2f} (p={pcw.p_fw_phase_scan:.3f})",
            pad=12,
        )
        ax3.legend(loc="upper right", bbox_to_anchor=(1.32, 1.05), fontsize=7.0, frameon=True)

    fig.suptitle(
        "Task 5: Multi-Well Phase and Polarity Consistency at Fixed Zero Time Shift (600–1300 ms)",
        fontsize=12.5,
        fontweight="bold",
    )
    out_path = out_dir / "figures/05_phase_polarity_heatmaps.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_wiggle(ax, t_ms, trace, x0, scale=0.42, pos_color="#B2182B", neg_color="#2166AC", lw=0.75):
    tr = np.asarray(trace, float)
    fin = np.isfinite(tr)
    if not fin.any():
        return
    s = np.nanpercentile(np.abs(tr[fin]), 98) + 1e-30
    tn = np.clip(tr / s, -2.5, 2.5) * scale
    ax.plot(x0 + tn, t_ms, color="black", lw=lw)
    ax.fill_betweenx(t_ms, x0, x0 + tn, where=(tn > 0) & fin, color=pos_color, alpha=0.65, linewidth=0)
    ax.fill_betweenx(t_ms, x0, x0 + tn, where=(tn < 0) & fin, color=neg_color, alpha=0.65, linewidth=0)


def plot_06_synthetic_vs_observed_ties(out_dir: Path) -> Path:
    set_pub_style()
    scen = pd.read_csv(out_dir / "tables/task5_scenario_evaluation_all_wells.csv")
    lowo_df = pd.read_csv(out_dir / "tables/task4_lsq_lowo_fixed_reg.csv")
    pi = pd.read_csv(out_dir / "tables/task6_phase_polarity_uncertainty.csv")

    fig, axes = plt.subplots(1, 4, figsize=(16.0, 9.2), sharey=True, constrained_layout=True)

    for j, well in enumerate(WELLS):
        ax = axes[j]
        tag = well.replace("-", "_")
        d = np.load(out_dir / f"synthetics/{tag}_synthetics_opendtect_wlt.npz")
        t = d["times_ms"]
        m = (t >= 600.0) & (t <= 1300.0)
        tm = t[m]
        valid = d["valid_mask"][m]

        # Shade invalid log zones (washout / gaps / below checkshot)
        for a_t, b_t in _runs(tm, ~valid):
            ax.axhspan(a_t, b_t, color="#FFCC99", alpha=0.35)

        tracks = [
            ("Obs\nF3", d["obs_demeaned"][m], 0.0),
            ("−Stat\n(0°)", np.where(valid, d["syn_stat_neg"][m], np.nan), 1.3),
            ("LOWO\nLSQ", np.where(valid, d["syn_lsq_lowo_outofwell"][m], np.nan), 2.6),
            ("−Ricker\n35 Hz", np.where(valid, d["syn_ricker35_neg"][m], np.nan), 3.9),
        ]
        for _, tr, x0 in tracks:
            _plot_wiggle(ax, tm, tr, x0, scale=0.45)

        # Fetch exact stats for subtitle
        r_stat_b = pi[(pi.tdr_mode == "opendtect_wlt") & (pi.well == well)].iloc[0]
        r_lowo_b = lowo_df[(lowo_df.tdr_mode == "opendtect_wlt") & (lowo_df.held_out_well == well)].iloc[0]
        r_stat_a = pi[(pi.tdr_mode == "checkshot_sonic_drift") & (pi.well == well)].iloc[0]
        r_r35_b = scen[
            (scen.tdr_mode == "opendtect_wlt")
            & (scen.well == well)
            & (scen.wavelet_family == "ricker_35Hz")
            & (scen.polarity == "-")
            & (scen.phase_rot_deg == 0)
        ].iloc[0]

        ax.set_xticks([x0 for _, _, x0 in tracks])
        ax.set_xticklabels([lbl for lbl, _, _ in tracks], fontsize=8.5)
        ax.set_xlim(-0.7, 4.6)
        ax.set_ylim(1300, 600)
        ax.set_title(
            f"{well} (TDR-B: OpendTect .wlt)\n"
            f"−Stat: r={r_stat_b.r_rev_zero_phase:+.2f} (p={r_stat_b.p_rev0_two_sided:.3f})\n"
            f"LOWO: r={r_lowo_b.r_lowo:+.2f} (p={r_lowo_b.p_circular:.3f}) | −R35: {r_r35_b.pearson_r:+.2f}\n"
            f"[TDR-A −Stat r={r_stat_a.r_rev_zero_phase:+.2f}]",
            fontsize=8.7,
        )
        if j == 0:
            ax.set_ylabel("Two-Way Time (ms)")

    fig.suptitle(
        "Task 5: Multi-Well Observed F3 vs Zero-Shift Synthetic Seismograms (600–1300 ms; LOWO Strictly Out-of-Well)\n"
        "(Red = positive peak, Blue = negative trough; orange bands = QC-excluded log intervals / outside checkshot bounds)",
        fontsize=11.5,
        fontweight="bold",
    )
    out_path = out_dir / "figures/06_synthetic_vs_observed_ties.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_07_uncertainty_and_sensitivity(out_dir: Path) -> Path:
    set_pub_style()
    pi = pd.read_csv(out_dir / "tables/task6_phase_polarity_uncertainty.csv")
    lowo = pd.read_csv(out_dir / "tables/task4_lsq_lowo_fixed_reg.csv")
    win_df = pd.read_csv(out_dir / "tables/task6_time_window_sensitivity.csv")
    tdr_df = pd.read_csv(out_dir / "tables/task6_tdr_sensitivity.csv")
    p_a = pd.read_csv(out_dir / "tables/task4_lsq_pairwise_corr_checkshot_sonic_drift.csv", index_col=0)
    p_b = pd.read_csv(out_dir / "tables/task4_lsq_pairwise_corr_opendtect_wlt.csv", index_col=0)

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2), constrained_layout=True)

    # A. Bootstrap 95% CIs of −Stat (0°) and LOWO LSQ across wells for both TDRs
    ax = axes[0, 0]
    x = np.arange(len(WELLS))
    w_bar = 0.19
    series = [
        ("TDR-A: −Stat (0°)", pi[(pi.tdr_mode == "checkshot_sonic_drift") & (pi.well != "CROSS_WELL_SUMMARY")],
         "r_rev_zero_phase", "r_rev0_ci95_lo", "r_rev0_ci95_hi", "p_rev0_two_sided", "#88AACC", -1.5 * w_bar),
        ("TDR-A: LOWO LSQ", lowo[lowo.tdr_mode == "checkshot_sonic_drift"],
         "r_lowo", "ci95_lo", "ci95_hi", "p_circular", "#D55E00", -0.5 * w_bar),
        ("TDR-B: −Stat (0°)", pi[(pi.tdr_mode == "opendtect_wlt") & (pi.well != "CROSS_WELL_SUMMARY")],
         "r_rev_zero_phase", "r_rev0_ci95_lo", "r_rev0_ci95_hi", "p_rev0_two_sided", "#0072B2", +0.5 * w_bar),
        ("TDR-B: LOWO LSQ", lowo[lowo.tdr_mode == "opendtect_wlt"],
         "r_lowo", "ci95_lo", "ci95_hi", "p_circular", "#009E73", +1.5 * w_bar),
    ]
    for lbl, df_s, c_val, c_lo, c_hi, c_p, col, dx in series:
        vals = df_s[c_val].to_numpy(float)
        lo = np.maximum(vals - df_s[c_lo].to_numpy(float), 0.0)
        hi = np.maximum(df_s[c_hi].to_numpy(float), vals) - vals
        ps = df_s[c_p].to_numpy(float)
        ax.bar(x + dx, vals, width=w_bar, color=col, alpha=0.88, label=lbl, edgecolor="black", lw=0.5)
        ax.errorbar(x + dx, vals, yerr=[lo, hi], fmt="none", ecolor="black", elinewidth=1.0, capsize=2.5)
        for xi, vi, pv in zip(x + dx, vals, ps):
            if pv < 0.05 and vi > 0:
                ax.text(xi, max(vi, 0) + hi[int(round(xi - dx))] + 0.03, "*", ha="center", va="bottom",
                        fontsize=12, fontweight="bold", color=col)
    ax.axhline(0.0, color="black", lw=1.0)
    ax.axhline(0.5, color="#999999", ls="--", lw=0.9, label="Calibration gate (r = 0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(WELLS)
    ax.set_ylim(-0.48, 0.98)
    ax.set_ylabel("Out-of-Sample / Fixed-Wavelet Pearson r")
    ax.set_title("A. Independent-Well Significance & Block-Bootstrap 95% CIs\n(* circular-shift p < 0.05; fixed 0 ms shift, 600–1300 ms)")
    ax.legend(fontsize=7.3, ncol=2, loc="upper left")

    # B. Time-window sensitivity (TDR-B −Stat at 0 ms shift)
    ax = axes[0, 1]
    w_order = ["full_cs_bounded", "600_1300ms", "600_1000ms", "1000_1450ms", "1300_1800ms"]
    w_labels = ["Full CS\nbounded", "600–1300\n(target)", "600–1000\n(upper)", "1000–1450\n(mid-deep)", "1300–1800\n(deep)"]
    sub_w = win_df[win_df.tdr_mode == "opendtect_wlt"]
    xw = np.arange(len(w_order))
    bw = 0.19
    for k, well in enumerate(WELLS):
        vals = []
        for wn in w_order:
            row = sub_w[(sub_w.well == well) & (sub_w.window == wn)]
            vals.append(float(row.r_rev0_shift0.iloc[0]) if len(row) else np.nan)
        ax.bar(xw + (k - 1.5) * bw, vals, width=bw, color=WELL_COLORS[well], alpha=0.88, label=well, edgecolor="black", lw=0.5)
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(xw)
    ax.set_xticklabels(w_labels, fontsize=8.0)
    ax.set_ylim(-0.35, 0.80)
    ax.set_ylabel("Pearson r (−Stat 0°, 0 ms shift)")
    ax.set_title("B. Time-Window Sensitivity (TDR-B OpendTect .wlt)\n(Strong in 600–1300 ms; breaks down in deep 1300–1800 ms)")
    ax.legend(fontsize=8.0, ncol=4, loc="upper right")

    # C. TDR sensitivity heatmap (4 TDR models x 4 wells, 600-1300 ms, 0 ms shift)
    ax = axes[1, 0]
    tdr_order = ["checkshot_sonic_drift", "checkshot_linear", "opendtect_wlt", "DT_model"]
    tdr_labels = ["Checkshot\nsonic_drift", "Checkshot\nlinear", "OpendTect\n.wlt", "DT_model\n(TVDSS+EKB)"]
    mat = np.zeros((len(tdr_order), len(WELLS) + 1))
    for i, tm in enumerate(tdr_order):
        for j, w in enumerate(WELLS):
            mat[i, j] = float(tdr_df[(tdr_df.tdr_model == tm) & (tdr_df.well == w)].r_rev0_shift0.iloc[0])
        mat[i, -1] = mat[i, :-1].mean()
    im = ax.imshow(mat, vmin=-0.55, vmax=0.55, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(len(WELLS) + 1))
    ax.set_xticklabels(WELLS + ["MEAN"])
    ax.set_yticks(range(len(tdr_order)))
    ax.set_yticklabels(tdr_labels, fontsize=8.3)
    ax.axvline(3.5, color="black", lw=1.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if abs(mat[i, j]) > 0.36 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Pearson r (−Stat 0°, 0 ms)")
    ax.set_title("C. TDR Model Sensitivity (600–1300 ms, Fixed 0 ms Shift)\n(TDR choice is the dominant source of uncertainty)")

    # D. Cross-well single-well LSQ wavelet stability (TDR-A lower triangle vs TDR-B upper triangle)
    ax = axes[1, 1]
    comb = np.eye(len(WELLS))
    ma = p_a.to_numpy(float)
    mb = p_b.to_numpy(float)
    for i in range(len(WELLS)):
        for j in range(len(WELLS)):
            if i < j:
                comb[i, j] = mb[i, j]  # upper triangle = TDR-B
            elif i > j:
                comb[i, j] = ma[i, j]  # lower triangle = TDR-A
    im2 = ax.imshow(comb, vmin=-0.6, vmax=1.0, cmap="RdYlGn")
    ax.set_xticks(range(len(WELLS)))
    ax.set_yticks(range(len(WELLS)))
    ax.set_xticklabels(WELLS)
    ax.set_yticklabels(WELLS)
    ax.plot([-0.5, 3.5], [-0.5, 3.5], color="black", lw=1.6)
    for i in range(len(WELLS)):
        for j in range(len(WELLS)):
            txt = "—" if i == j else f"{comb[i, j]:+.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9.0, fontweight="bold" if i != j else "normal")
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.03, label="Single-Well LSQ Wavelet Corr")
    ax.set_title("D. Single-Well LSQ Wavelet Stability Across Wells\n(Upper: TDR-B mean +0.56 | Lower: TDR-A mean +0.07)")

    fig.suptitle(
        "Task 6: Uncertainty, TDR Sensitivity, Window Dependence, and Cross-Well Wavelet Stability",
        fontsize=12.5,
        fontweight="bold",
    )
    out_path = out_dir / "figures/07_uncertainty_and_sensitivity.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_figures(root: Path, out_dir: Path) -> list[Path]:
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    paths = [
        plot_01_well_logs_qc_and_tdr(root, out_dir),
        plot_02_statistical_wavelet_analysis(out_dir),
        plot_03_well_reflectivity_and_spectra(out_dir),
        plot_04_wavelet_comparison(out_dir),
        plot_05_phase_polarity_heatmaps(out_dir),
        plot_06_synthetic_vs_observed_ties(out_dir),
        plot_07_uncertainty_and_sensitivity(out_dir),
    ]
    return paths


if __name__ == "__main__":
    ROOT = pipeline.find_project_root()
    OUT = ROOT / "notebooks/audit/wavelet_calibration"
    figs = generate_all_figures(ROOT, OUT)
    print("Generated figures:")
    for p in figs:
        print(" ", p)
