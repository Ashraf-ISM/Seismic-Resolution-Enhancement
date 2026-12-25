"""Conference-Presentation-Ready 300-DPI Synthetic Ground-Truth Figure Suite (6 Figures).

Saves clean, jargon-free figures into:
  notebooks/stage6_synthetic_validation/conference_figures/

Preserves all original audit figures and data untouched. Uses unified conference
terminology across all 6 figures:
  - Ground-Truth Reflectivity / Clean Broadband Target / Noisy Input Seismic
  - Pretrained U-Net Baseline (short: U-Net Baseline)
  - PG-KnownW (Oracle Wavelet) / PG-BlindStat (Blind Wavelet)
  - In-Domain Synthetic Benchmark (50 Models) / Cross-Domain Thin-Bed Benchmark (30 Models)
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

ROOT_CAND = Path(__file__).resolve().parents[3]
if str(ROOT_CAND) not in sys.path:
    sys.path.insert(0, str(ROOT_CAND))

from seisres.welltie import pipeline

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3,
        "legend.fontsize": 8.0,
        "figure.titlesize": 11.8,
        "figure.titleweight": "bold",
        "savefig.dpi": 300,
    }
)


def _welch_psd(sec: np.ndarray, sl: slice) -> tuple[np.ndarray, np.ndarray]:
    f, p = welch(sec[sl].astype(np.float64), fs=500.0, nperseg=256, noverlap=128, axis=0)
    return f, np.mean(p, axis=1)


STRATA_LABELS = {
    "SNR_Low (<8 dB)": "Low SNR (< 8 dB)",
    "SNR_Mid (8-14 dB)": "Medium SNR (8–14 dB)",
    "SNR_High (>=14 dB)": "High SNR (≥ 14 dB)",
    "Q_Off (Stationary)": "No Q-Attenuation (Stationary)",
    "Q_On (Non-Stationary Atten.)": "Q-Attenuation Active",
    "Phase_Zero (|phi|<1 deg)": "Zero-Phase Wavelet",
    "Phase_Rotated (|phi|>=1 deg)": "Phase-Rotated Wavelet",
    "Geology_Unfaulted": "Unfaulted Geology",
    "Geology_Faulted (>=1 fault)": "Faulted Geology (≥ 1 Fault)",
}


def _clean_stratum(s: str) -> str:
    if s in STRATA_LABELS:
        return STRATA_LABELS[s]
    if s.startswith("Freq_Lower"):
        return s.replace("Freq_Lower", "Lower Bandwidth").replace("(<", "(< ")
    if s.startswith("Freq_Higher"):
        return s.replace("Freq_Higher", "Higher Bandwidth").replace("(>=", "(≥ ")
    return s


def generate_conference_synthetic_figures(root: Path) -> list[str]:
    base = root / "notebooks/stage6_synthetic_validation"
    tab_dir = base / "tables"
    out_dir = base / "outputs"
    fig_dir = base / "conference_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    sh_A = np.load(out_dir / "trackA_showcase_sections.npz")
    sh_B = np.load(out_dir / "trackB_showcase_thinbed.npz")
    df_A = pd.read_csv(tab_dir / "trackA_50models_per_section_metrics.csv")
    strat_A = pd.read_csv(tab_dir / "trackA_stratified_analysis.csv")
    unc_A = pd.read_csv(tab_dir / "trackA_uncertainty_vs_true_error.csv")
    cal_A = pd.read_csv(tab_dir / "trackA_uncertainty_calibration_deciles.csv")
    tb_B = pd.read_csv(tab_dir / "trackB_thinbed_by_spacing.csv")
    tb_C = pd.read_csv(root / "notebooks/stage5/corrected_validation/tables/task4_thinbed_v2_detailed.csv")
    tb_C_v1 = pd.read_csv(root / "notebooks/stage5/validation/tables/task3_thinbed_detailed_metrics.csv")

    sd_key = "seed_700000"
    meta0 = json.loads(str(sh_A["meta_700000"]))
    t2 = sh_A[f"{sd_key}__times_2ms_ms"].astype(np.float64)
    nt, nx = sh_A[f"{sd_key}__R_true"].shape
    sl = slice(56, nt - 56)
    ext = [0, nx - 1, t2[sl.stop - 1], t2[sl.start]]

    R_true = sh_A[f"{sd_key}__R_true"].astype(np.float64)
    S_noisy = sh_A[f"{sd_key}__S_noisy"].astype(np.float64)
    S_clean = sh_A[f"{sd_key}__S_clean"].astype(np.float64)
    S_tgt = sh_A[f"{sd_key}__S_target_true"].astype(np.float64)
    R_4c = sh_A[f"{sd_key}__R_4c"].astype(np.float64)
    S_4c = sh_A[f"{sd_key}__S_4c_enh"].astype(np.float64)
    R_kw = sh_A[f"{sd_key}__R_knownW"].astype(np.float64)
    S_kw = sh_A[f"{sd_key}__S_enh_knownW"].astype(np.float64)
    R_bl = sh_A[f"{sd_key}__R_blindStat"].astype(np.float64)
    S_bl = sh_A[f"{sd_key}__S_enh_blindStat"].astype(np.float64)
    U_bl = sh_A[f"{sd_key}__R_uncertainty_phys"].astype(np.float64)
    M_bl = sh_A[f"{sd_key}__R_mask"].astype(bool)

    saved = []

    # =========================================================================
    # FIG 01 — Complete Synthetic Comparison
    # =========================================================================
    r_clip = float(np.percentile(np.abs(R_true[sl]), 99.5))
    s_clip = float(np.percentile(np.abs(S_tgt[sl]), 99.5))

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 8.6), sharex=True, sharey=True, constrained_layout=True)
    r_panels = [
        ("A. Ground-Truth Reflectivity", R_true[sl]),
        ("B. Pretrained U-Net Baseline", R_4c[sl]),
        ("C. PG-KnownW (Oracle Wavelet)", R_kw[sl]),
        ("D. PG-BlindStat (Blind Wavelet)", R_bl[sl]),
    ]
    s_panels = [
        ("E. Noisy Input Seismic", S_noisy[sl]),
        ("F. Clean Broadband Target Seismic", S_tgt[sl]),
        ("G. Enhanced Seismic (PG-KnownW)", S_kw[sl]),
        ("H. Enhanced Seismic (PG-BlindStat)", S_bl[sl]),
    ]
    for col, (ttl, arr) in enumerate(r_panels):
        im_r = axes[0, col].imshow(arr, cmap="seismic", vmin=-r_clip, vmax=r_clip, aspect="auto", extent=ext, interpolation="nearest")
        axes[0, col].set_title(ttl, fontsize=9.4)
        if col == 0:
            axes[0, col].set_ylabel("TWT (ms) — Reflectivity Domain")
    for col, (ttl, arr) in enumerate(s_panels):
        im_s = axes[1, col].imshow(arr, cmap="RdBu_r", vmin=-s_clip, vmax=s_clip, aspect="auto", extent=ext, interpolation="bilinear")
        axes[1, col].set_title(ttl, fontsize=9.4)
        axes[1, col].set_xlabel("Trace Index")
        if col == 0:
            axes[1, col].set_ylabel("TWT (ms) — Seismic Domain")

    fig.colorbar(im_r, ax=axes[0, :], fraction=0.015, pad=0.012, label=f"Reflectivity (norm., Fixed Clip ±{r_clip:.2f})")
    fig.colorbar(im_s, ax=axes[1, :], fraction=0.015, pad=0.012, label=f"Seismic Amplitude (norm., Fixed Clip ±{s_clip:.2f})")
    fig.suptitle(
        f"Synthetic Ground-Truth Comparison: Reflectivity Recovery (Top) & Broadband Seismic Enhancement (Bottom) "
        f"[SNR = {meta0['snr_db']:.1f} dB, Centroid = {meta0['f_cent_in_hz']:.1f} Hz]"
    )
    p1 = fig_dir / "fig01_synthetic_complete_comparison.png"
    fig.savefig(p1, dpi=300); plt.close(fig); saved.append(str(p1))

    # =========================================================================
    # FIG 02 — Single-Trace Waveform Comparison
    # =========================================================================
    jx_A = int(np.argmax(np.sum(R_true[sl] ** 2, axis=0)))
    b_meta_keys = [k for k in sh_B.files if k.startswith("meta_")]
    sid_tb12 = None
    for mk in b_meta_keys:
        mb = json.loads(str(sh_B[mk]))
        if abs(float(mb["thin_bed_spacing_ms"]) - 12.0) < 0.5:
            sid_tb12 = int(mb["model_id"])
            meta_b12 = mb
            break
    if sid_tb12 is None:
        sid_tb12 = int(b_meta_keys[0].split("_")[1])
        meta_b12 = json.loads(str(sh_B[b_meta_keys[0]]))

    kb = f"sec_{sid_tb12}"
    t2_b = sh_B[f"{kb}__times_2ms_ms"].astype(np.float64)
    R_b_tru = sh_B[f"{kb}__R_true"].astype(np.float64)
    R_b_4c = sh_B[f"{kb}__R_4c"].astype(np.float64)
    R_b_kw = sh_B[f"{kb}__R_knownW"].astype(np.float64)
    R_b_bl = sh_B[f"{kb}__R_blindStat"].astype(np.float64)
    S_b_ns = sh_B[f"{kb}__S_noisy"].astype(np.float64)
    S_b_tg = sh_B[f"{kb}__S_target_true"].astype(np.float64)
    S_b_4c = sh_B[f"{kb}__S_4c_enh"].astype(np.float64)
    S_b_kw = sh_B[f"{kb}__S_enh_knownW"].astype(np.float64)
    S_b_bl = sh_B[f"{kb}__S_enh_blindStat"].astype(np.float64)
    tb_top = sh_B[f"{kb}__tb_top"]
    tb_bot = sh_B[f"{kb}__tb_bot"]
    jx_B = 128
    t0_ms, t1_ms = float(t2_b[int(tb_top[jx_B])]), float(t2_b[int(tb_bot[jx_B])])

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.0), constrained_layout=True)

    mA = (t2 >= 250.0) & (t2 <= 650.0)
    ax = axes[0, 0]
    ax.plot(t2[mA], R_true[mA, jx_A], "k-", lw=1.6, label="Ground-Truth Reflectivity")
    ax.plot(t2[mA], R_4c[mA, jx_A], color="#888888", ls="--", lw=1.3, label="U-Net Baseline")
    ax.plot(t2[mA], R_kw[mA, jx_A], color="#0055aa", lw=1.35, label="PG-KnownW (Oracle)")
    ax.plot(t2[mA], R_bl[mA, jx_A], color="#d95f02", ls=":", lw=1.4, label="PG-BlindStat (Blind)")
    ax.set_title("A. Complex Synthetic Section — Reflectivity Trace")
    ax.set_xlabel("Two-Way Time (ms)"); ax.set_ylabel("Reflectivity (norm.)")
    ax.grid(True, alpha=0.3); ax.legend(loc="upper right", ncol=2, fontsize=7.8)

    mB = (t2_b >= t0_ms - 80.0) & (t2_b <= t1_ms + 80.0)
    ax = axes[0, 1]
    ax.axvline(t0_ms, color="#2ca02c", ls="--", lw=1.2, label=f"True Top/Base ({t0_ms:.0f}/{t1_ms:.0f} ms)")
    ax.axvline(t1_ms, color="#2ca02c", ls="--", lw=1.2)
    ax.plot(t2_b[mB], R_b_tru[mB, jx_B], "k-", lw=1.7, label="Ground-Truth Reflectivity")
    ax.plot(t2_b[mB], R_b_4c[mB, jx_B], color="#888888", ls="--", lw=1.3, label="U-Net Baseline")
    ax.plot(t2_b[mB], R_b_kw[mB, jx_B], color="#0055aa", lw=1.4, label="PG-KnownW (Oracle)")
    ax.plot(t2_b[mB], R_b_bl[mB, jx_B], color="#d95f02", ls=":", lw=1.45, label="PG-BlindStat (Blind)")
    ax.set_title(f"B. 12 ms Thin-Bed Model — Reflectivity Trace (Peak = {meta_b12['dominant_freq_hz']:.1f} Hz)")
    ax.set_xlabel("Two-Way Time (ms)"); ax.set_ylabel("Reflectivity (norm.)")
    ax.grid(True, alpha=0.3); ax.legend(loc="upper right", fontsize=7.6)

    ax = axes[1, 0]
    ax.plot(t2[mA], S_tgt[mA, jx_A], "k-", lw=1.6, label="Clean Broadband Target")
    ax.plot(t2[mA], S_noisy[mA, jx_A], color="#bbbbbb", lw=1.0, label="Noisy Input Seismic")
    ax.plot(t2[mA], S_4c[mA, jx_A], color="#666666", ls="--", lw=1.25, label="U-Net Baseline")
    ax.plot(t2[mA], S_kw[mA, jx_A], color="#0055aa", lw=1.35, label="PG-KnownW (Oracle)")
    ax.plot(t2[mA], S_bl[mA, jx_A], color="#d95f02", ls=":", lw=1.4, label="PG-BlindStat (Blind)")
    ax.set_title("C. Complex Synthetic Section — Band-Limited Seismic Trace")
    ax.set_xlabel("Two-Way Time (ms)"); ax.set_ylabel("Seismic Amplitude (norm.)")
    ax.grid(True, alpha=0.3); ax.legend(loc="upper right", ncol=2, fontsize=7.6)

    ax = axes[1, 1]
    ax.axvline(t0_ms, color="#2ca02c", ls="--", lw=1.2, label="True Top/Base")
    ax.axvline(t1_ms, color="#2ca02c", ls="--", lw=1.2)
    ax.plot(t2_b[mB], S_b_tg[mB, jx_B], "k-", lw=1.7, label="Clean Broadband Target")
    ax.plot(t2_b[mB], S_b_ns[mB, jx_B], color="#bbbbbb", lw=1.1, label="Noisy Input Seismic")
    ax.plot(t2_b[mB], S_b_4c[mB, jx_B], color="#666666", ls="--", lw=1.25, label="U-Net Baseline")
    ax.plot(t2_b[mB], S_b_kw[mB, jx_B], color="#0055aa", lw=1.4, label="PG-KnownW (Oracle)")
    ax.plot(t2_b[mB], S_b_bl[mB, jx_B], color="#d95f02", ls=":", lw=1.45, label="PG-BlindStat (Blind)")
    ax.set_title("D. 12 ms Thin-Bed Model — Band-Limited Seismic Trace")
    ax.set_xlabel("Two-Way Time (ms)"); ax.set_ylabel("Seismic Amplitude (norm.)")
    ax.grid(True, alpha=0.3); ax.legend(loc="upper right", ncol=2, fontsize=7.6)

    fig.suptitle("Single-Trace Waveform Comparison: Complex Synthetic Section & 12 ms Thin-Bed Model")
    p2 = fig_dir / "fig02_synthetic_single_trace_comparison.png"
    fig.savefig(p2, dpi=300); plt.close(fig); saved.append(str(p2))

    # =========================================================================
    # FIG 03 — Frequency Spectrum & 50-Model Ground-Truth Band Coherence
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9), constrained_layout=True)
    f_w, p_ns = _welch_psd(S_noisy, sl)
    _, p_cl = _welch_psd(S_clean, sl)
    _, p_tg = _welch_psd(S_tgt, sl)
    _, p_4c = _welch_psd(S_4c, sl)
    _, p_kw = _welch_psd(S_kw, sl)
    _, p_bl = _welch_psd(S_bl, sl)
    p_ref = np.max(p_tg) + 1e-30

    spec_lines = [
        ("Clean Broadband Target", p_tg, "#111111", "-"),
        ("Clean Input Seismic", p_cl, "#2ca02c", ":"),
        ("Noisy Input Seismic", p_ns, "#aaaaaa", "-"),
        ("U-Net Baseline", p_4c, "#666666", "--"),
        ("PG-KnownW (Oracle)", p_kw, "#0055aa", "-"),
        ("PG-BlindStat (Blind)", p_bl, "#d95f02", "-."),
    ]
    for lbl, p, col, ls in spec_lines:
        axes[0].plot(f_w, 10.0 * np.log10(p / p_ref + 1e-12), label=lbl, color=col, ls=ls, lw=1.7)
        axes[1].plot(f_w, np.sqrt(p / p_ref), label=lbl, color=col, ls=ls, lw=1.7)

    for ax in (axes[0], axes[1]):
        ax.axvline(125.0, color="#cc2222", ls=":", lw=1.3, label="4 ms Nyquist (125 Hz)")
        ax.axvspan(60.0, 95.0, color="#eef5ff", alpha=0.8)
        ax.set_xlim(0, 155); ax.set_xlabel("Frequency (Hz)"); ax.grid(True, alpha=0.3)
    axes[0].set_ylim(-65, 5); axes[0].set_ylabel("Relative Welch PSD (dB)")
    axes[0].set_title("A. Welch Power Spectral Density")
    axes[0].legend(loc="lower left", fontsize=7.4)
    axes[1].set_ylim(0, 1.15); axes[1].set_ylabel("Normalized Amplitude Spectrum")
    axes[1].set_title("B. Normalized Amplitude Spectrum (0% > 125 Hz)")
    axes[1].text(62, 1.03, "60–95 Hz\nextension band", fontsize=7.6, color="#004488")

    b_cols = ["bb_coh_10_35Hz", "bb_coh_35_60Hz", "bb_coh_60_95Hz", "bb_coh_95_120Hz"]
    b_lbls = ["10–35 Hz", "35–60 Hz", "60–95 Hz", "95–120 Hz"]
    m_specs = [
        ("Noisy Input", "Noisy_Input", "#999999"),
        ("U-Net Baseline", "Frozen_4C", "#555555"),
        ("PG-KnownW (Oracle)", "Stage5_v2_KnownW", "#0055aa"),
        ("PG-BlindStat (Blind)", "Stage5_v2_BlindStat", "#d95f02"),
    ]
    xb = np.arange(len(b_cols))
    bw = 0.19
    for im, (lbl, mk, col) in enumerate(m_specs):
        sub = df_A[df_A.method == mk]
        means = [float(sub[c].mean()) for c in b_cols]
        sds = [float(sub[c].std()) for c in b_cols]
        axes[2].bar(xb + (im - 1.5) * bw, means, yerr=sds, width=bw, label=lbl, color=col, capsize=2.5, error_kw={"lw": 0.9})
    axes[2].axhline(0, color="k", lw=0.8)
    axes[2].set_xticks(xb); axes[2].set_xticklabels(b_lbls)
    axes[2].set_ylabel("Mean Coherence vs Clean Target (±1 SD)")
    axes[2].set_title("C. Band-by-Band Coherence (50 Models)")
    axes[2].grid(True, axis="y", alpha=0.3); axes[2].legend(loc="upper right", fontsize=7.5)
    fig.suptitle("Synthetic Frequency-Domain Validation: Power Spectra & 50-Model Ground-Truth Band Coherence")
    p3 = fig_dir / "fig03_synthetic_frequency_and_coherence.png"
    fig.savefig(p3, dpi=300); plt.close(fig); saved.append(str(p3))

    # =========================================================================
    # FIG 04 — Amplitude Preservation Audit
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 8.6), constrained_layout=True)

    rbins = np.linspace(-3.5, 3.5, 100)
    for lbl, arr, col, ls in [
        ("Ground-Truth Reflectivity", R_true[sl], "#111111", "-"),
        ("U-Net Baseline", R_4c[sl], "#777777", "--"),
        ("PG-KnownW (Oracle)", R_kw[sl], "#0055aa", "-"),
        ("PG-BlindStat (Blind)", R_bl[sl], "#d95f02", "-."),
    ]:
        h, e = np.histogram(arr.ravel(), bins=rbins, density=True)
        axes[0, 0].semilogy(0.5 * (e[:-1] + e[1:]), h + 1e-6, label=lbl, color=col, ls=ls, lw=1.7)
    axes[0, 0].set_title("A. Reflectivity Amplitude Distribution")
    axes[0, 0].set_xlabel("Reflectivity (norm.)"); axes[0, 0].set_ylabel("Density (log)")
    axes[0, 0].grid(True, alpha=0.3); axes[0, 0].legend(loc="lower center", fontsize=7.8)

    qs = np.linspace(0.2, 99.8, 120)
    qt_r = np.percentile(R_true[sl], qs)
    axes[0, 1].plot([-r_clip, r_clip], [-r_clip, r_clip], "k--", lw=1.0, label="1:1 Ideal Preservation")
    for lbl, arr, col in [("U-Net Baseline", R_4c[sl], "#777777"), ("PG-KnownW (Oracle)", R_kw[sl], "#0055aa"), ("PG-BlindStat (Blind)", R_bl[sl], "#d95f02")]:
        axes[0, 1].plot(qt_r, np.percentile(arr, qs), lw=1.8, label=lbl, color=col)
    axes[0, 1].set_title("B. Reflectivity Q–Q Plot vs Ground Truth (0.2%–99.8%)")
    axes[0, 1].set_xlabel("True Reflectivity Quantiles"); axes[0, 1].set_ylabel("Predicted Reflectivity Quantiles")
    axes[0, 1].grid(True, alpha=0.3); axes[0, 1].legend(loc="upper left", fontsize=8.0)

    sbins = np.linspace(-4.5, 4.5, 100)
    for lbl, arr, col, ls in [
        ("Clean Broadband Target", S_tgt[sl], "#111111", "-"),
        ("Noisy Input Seismic", S_noisy[sl], "#aaaaaa", ":"),
        ("U-Net Baseline", S_4c[sl], "#777777", "--"),
        ("PG-KnownW (Oracle)", S_kw[sl], "#0055aa", "-"),
        ("PG-BlindStat (Blind)", S_bl[sl], "#d95f02", "-."),
    ]:
        h, e = np.histogram(arr.ravel(), bins=sbins, density=True)
        axes[1, 0].semilogy(0.5 * (e[:-1] + e[1:]), h + 1e-6, label=lbl, color=col, ls=ls, lw=1.7)
    axes[1, 0].set_title("C. Broadband Seismic Amplitude Distribution")
    axes[1, 0].set_xlabel("Seismic Amplitude (norm.)"); axes[1, 0].set_ylabel("Density (log)")
    axes[1, 0].grid(True, alpha=0.3); axes[1, 0].legend(loc="lower center", fontsize=7.6)

    reg_cols = ["amp_ratio_weak", "amp_ratio_mod", "amp_ratio_strong"]
    reg_lbls = ["Weak\n(0.25–0.75 RMS)", "Moderate\n(0.75–1.5 RMS)", "Strong\n(> 1.5 RMS)"]
    xr = np.arange(len(reg_cols))
    for idx_m, (lbl, mk, col) in enumerate([("U-Net Baseline", "Frozen_4C", "#777777"), ("PG-KnownW (Oracle)", "Stage5_v2_KnownW", "#0055aa"), ("PG-BlindStat (Blind)", "Stage5_v2_BlindStat", "#d95f02")]):
        sub = df_A[df_A.method == mk]
        m_vals = [float(sub[c].mean()) for c in reg_cols]
        s_vals = [float(sub[c].std()) for c in reg_cols]
        axes[1, 1].bar(xr + (idx_m - 1) * 0.24, m_vals, yerr=s_vals, width=0.23, label=lbl, color=col, capsize=3)
    axes[1, 1].axhline(1.0, color="k", ls="--", lw=1.1, label="Exact 1.0 Preservation")
    axes[1, 1].set_xticks(xr); axes[1, 1].set_xticklabels(reg_lbls)
    axes[1, 1].set_ylabel("Least-Squares Amplitude Ratio vs Ground Truth")
    axes[1, 1].set_title("D. Amplitude Fidelity by Reflector Strength (50 Models)")
    axes[1, 1].grid(True, axis="y", alpha=0.3); axes[1, 1].legend(loc="lower right", fontsize=7.8)

    fig.suptitle("Synthetic Amplitude Preservation Audit Across Reflectivity & Broadband Seismic Domains")
    p4 = fig_dir / "fig04_synthetic_amplitude_audit.png"
    fig.savefig(p4, dpi=300); plt.close(fig); saved.append(str(p4))

    # =========================================================================
    # FIG 05 — Uncertainty Calibration Against Actual Ground-Truth Error
    # =========================================================================
    true_err = np.abs(R_bl - R_true)
    emax = float(np.percentile(np.concatenate([U_bl[sl].ravel(), true_err[sl].ravel()]), 98.5))

    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.8), constrained_layout=True)

    im1 = axes[0, 0].imshow(R_bl[sl], cmap="seismic", vmin=-r_clip, vmax=r_clip, aspect="auto", extent=ext, interpolation="nearest")
    axes[0, 0].set_title("A. Estimated Reflectivity (PG-BlindStat)")
    axes[0, 0].set_ylabel("TWT (ms)"); fig.colorbar(im1, ax=axes[0, 0], fraction=0.032, pad=0.015)

    im2 = axes[0, 1].imshow(U_bl[sl], cmap="magma", vmin=0.0, vmax=emax, aspect="auto", extent=ext, interpolation="bilinear")
    axes[0, 1].set_title("B. Predicted Uncertainty (Wavelet + Residual)")
    fig.colorbar(im2, ax=axes[0, 1], fraction=0.032, pad=0.015)

    im3 = axes[0, 2].imshow(true_err[sl], cmap="magma", vmin=0.0, vmax=emax, aspect="auto", extent=ext, interpolation="bilinear")
    axes[0, 2].set_title("C. Actual Ground-Truth Error |Predicted − True|")
    fig.colorbar(im3, ax=axes[0, 2], fraction=0.032, pad=0.015)

    ax_m = axes[1, 0]
    ax_m.set_facecolor("#e0e0e0")
    R_masked = np.where(M_bl, R_bl, np.nan)
    im4 = ax_m.imshow(R_masked[sl], cmap="seismic", vmin=-r_clip, vmax=r_clip, aspect="auto", extent=ext, interpolation="nearest")
    r_in = float(unc_A["corr_in_mask"].mean())
    r_out = float(unc_A["corr_out_mask"].mean())
    ax_m.set_title(f"D. Masked Reflectivity (Inside r = {r_in:.2f} vs Outside r = {r_out:.2f})")
    ax_m.set_xlabel("Trace Index"); ax_m.set_ylabel("TWT (ms)")
    fig.colorbar(im4, ax=ax_m, fraction=0.032, pad=0.015)

    ax_c = axes[1, 1]
    px = cal_A["pred_R_unc_mean"].to_numpy(float)
    py = cal_A["true_abs_err_mean"].to_numpy(float)
    py_sd = cal_A["true_abs_err_sd"].to_numpy(float)
    ax_c.plot(px, py, "o-", color="#0055aa", lw=2.0, ms=5.5, label="Actual Mean |Error| (±1 SD)")
    ax_c.fill_between(px, np.maximum(0, py - py_sd), py + py_sd, color="#0055aa", alpha=0.18)
    lim_c = max(float(px.max()), float((py + py_sd).max())) * 1.05
    ax_c.plot([0, lim_c], [0, lim_c], "k--", lw=1.0, label="1:1 Ideal Reference")
    sp_m = float(unc_A["spearman_R_unc_vs_true_err"].mean())
    ax_c.set_title(f"E. 10-Decile Calibration (50 Models; ρ = {sp_m:.3f})")
    ax_c.set_xlabel("Predicted Reflectivity Uncertainty (norm.)"); ax_c.set_ylabel("Actual Mean |Predicted − True|")
    ax_c.grid(True, alpha=0.3); ax_c.legend(loc="upper left", fontsize=7.8)

    ax_d = axes[1, 2]
    comps = [
        "Phase\n($\\sigma_{\\mathrm{phase}}$)",
        "Spectrum\n($\\sigma_{\\mathrm{spec}}$)",
        "Residual\n($\\sigma_{\\mathrm{res}}$)",
        "Total\n($\\sigma_{\\mathrm{total}}$)",
    ]
    mag_means = [
        float(unc_A["mean_sigma_phase_phys"].mean()),
        float(unc_A["mean_sigma_spec_blind_phys"].mean()),
        float(unc_A["mean_sigma_res_phys"].mean()),
        float(unc_A["mean_R_unc_phys"].mean()),
    ]
    sp_means = [
        float(unc_A["spearman_sigma_phase_vs_true_err"].mean()),
        float(unc_A["spearman_sigma_spec_vs_true_err"].mean()),
        float(unc_A["spearman_sigma_res_vs_true_err"].mean()),
        float(unc_A["spearman_R_unc_vs_true_err"].mean()),
    ]
    xd = np.arange(len(comps))
    ax_d.bar(xd - 0.18, mag_means, width=0.34, color="#1b9e77", label="Mean Magnitude σ (norm.)")
    ax_d.bar(xd + 0.18, sp_means, width=0.34, color="#7570b3", label="Spearman ρ vs |True Error|")
    for i, (mv, sv) in enumerate(zip(mag_means, sp_means)):
        ax_d.text(i - 0.18, mv + 0.012, f"{mv:.3f}", ha="center", fontsize=7.6)
        ax_d.text(i + 0.18, sv + 0.012, f"{sv:.3f}", ha="center", fontsize=7.6)
    ax_d.set_xticks(xd); ax_d.set_xticklabels(comps)
    ax_d.set_ylim(0, max(max(mag_means), max(sp_means)) * 1.25)
    ax_d.set_title("F. Phase vs Spectrum vs Residual (50 Models)")
    ax_d.set_ylabel("Magnitude / Spearman Rank Corr. ρ")
    ax_d.grid(True, axis="y", alpha=0.3); ax_d.legend(loc="upper left", fontsize=7.6)

    fig.suptitle("Validation of Blind Reflectivity Uncertainty & Confidence Mask Against Actual Ground-Truth Error")
    p5 = fig_dir / "fig05_synthetic_uncertainty_vs_error.png"
    fig.savefig(p5, dpi=300); plt.close(fig); saved.append(str(p5))

    # =========================================================================
    # FIG 06 — Thin-Bed Resolution (4-32 ms) & Regime Sensitivity
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.0), constrained_layout=True)

    ax = axes[0, 0]
    seps_c = [4, 8, 12, 16, 20, 24, 32]
    for lbl, src_df, mn, col, mk, ls in [
        ("Original Seismic", tb_C_v1, "Original", "#333333", "o", "-"),
        ("U-Net Baseline (Seismic)", tb_C_v1, "Baseline_4C_aligned", "#888888", "s", "--"),
        ("PG-Well (Enhanced Seismic)", tb_C, "Stage5_v2_S1", "#0055aa", "^", "-"),
        ("PG-Well (Raw Reflectivity)", tb_C, "Stage5_v2_matched_R_est", "#cc2222", "D", "-."),
    ]:
        sub = src_df[(src_df.gt_wavelet == "S1") & (src_df.method == mn)].groupby("sep_ms")["resolved_frac"].mean()
        ax.plot(seps_c, [float(sub.loc[s]) for s in seps_c], marker=mk, ls=ls, color=col, lw=1.8, ms=5.5, label=lbl)
    ax.axhline(0.75, color="k", ls=":", lw=0.9)
    ax.set_xticks(seps_c); ax.set_ylim(-0.03, 1.06)
    ax.set_title("A. Controlled Thin-Bed Separability (Well Wavelet, 4–32 ms)")
    ax.set_xlabel("Bed Separation (ms)"); ax.set_ylabel("Mean Resolved Fraction")
    ax.grid(True, alpha=0.3); ax.legend(loc="lower right", fontsize=7.8)

    ax = axes[0, 1]
    for lbl, src_df, mn, col, mk, ls in [
        ("Original Seismic", tb_C_v1, "Original", "#333333", "o", "-"),
        ("U-Net Baseline (Seismic)", tb_C_v1, "Baseline_4C_aligned", "#888888", "s", "--"),
        ("PG-Stat (Enhanced Seismic)", tb_C, "Stage5_v2_S2", "#d95f02", "^", "-"),
        ("PG-Stat (Raw Reflectivity)", tb_C, "Stage5_v2_matched_R_est", "#cc2222", "D", "-."),
    ]:
        sub = src_df[(src_df.gt_wavelet == "S2") & (src_df.method == mn)].groupby("sep_ms")["resolved_frac"].mean()
        ax.plot(seps_c, [float(sub.loc[s]) for s in seps_c], marker=mk, ls=ls, color=col, lw=1.8, ms=5.5, label=lbl)
    ax.axhline(0.75, color="k", ls=":", lw=0.9)
    ax.set_xticks(seps_c); ax.set_ylim(-0.03, 1.06)
    ax.set_title("B. Controlled Thin-Bed Separability (Stat. Wavelet, 4–32 ms)")
    ax.set_xlabel("Bed Separation (ms)"); ax.set_ylabel("Mean Resolved Fraction")
    ax.grid(True, alpha=0.3); ax.legend(loc="lower right", fontsize=7.8)

    ax = axes[1, 0]
    seps_b = sorted(tb_B["thin_bed_spacing_ms"].unique().tolist())
    for lbl, mn, col_name, col, mk, ls in [
        ("Noisy Input (Seismic r)", "Noisy_Input", "bb_corr", "#aaaaaa", "o", ":"),
        ("U-Net Baseline (Seismic r)", "Frozen_4C", "bb_corr", "#666666", "^", "--"),
        ("PG-KnownW (Seismic r)", "Stage5_v2_KnownW", "bb_corr", "#0055aa", "^", "-"),
        ("PG-BlindStat (Seismic r)", "Stage5_v2_BlindStat", "bb_corr", "#d95f02", "^", "-."),
        ("U-Net Baseline (Refl. r)", "Frozen_4C", "refl_corr", "#666666", "s", ":"),
        ("PG-KnownW (Refl. r)", "Stage5_v2_KnownW", "refl_corr", "#0055aa", "D", "--"),
        ("PG-BlindStat (Refl. r)", "Stage5_v2_BlindStat", "refl_corr", "#d95f02", "D", ":"),
    ]:
        sub = tb_B[tb_B.method == mn].set_index("thin_bed_spacing_ms")
        ax.plot(seps_b, [float(sub.loc[s, col_name]) for s in seps_b], marker=mk, ls=ls, color=col, lw=1.65, ms=5.0, label=lbl)
    ax.set_xticks(seps_b); ax.set_ylim(0.28, 0.96)
    ax.set_title("C. Cross-Domain Thin-Bed Benchmark (24 Models: Seismic vs Refl.)")
    ax.set_xlabel("True Bed Separation (ms)"); ax.set_ylabel("Mean Correlation vs Ground Truth")
    ax.grid(True, alpha=0.3); ax.legend(loc="lower right", ncol=2, fontsize=6.9)

    ax = axes[1, 1]
    strata_order = strat_A["stratum"].drop_duplicates().tolist()
    y_st = np.arange(len(strata_order))
    for offset, (lbl, mk, col) in [
        (-0.25, ("U-Net Baseline", "Frozen_4C", "#777777")),
        (0.0, ("PG-KnownW (Oracle)", "Stage5_v2_KnownW", "#0055aa")),
        (0.25, ("PG-BlindStat (Blind)", "Stage5_v2_BlindStat", "#d95f02")),
    ]:
        vals = [float(strat_A[(strat_A.stratum == st) & (strat_A.method == mk)]["refl_corr"].iloc[0]) for st in strata_order]
        ax.barh(y_st + offset, vals, height=0.24, label=lbl, color=col)
    ax.set_yticks(y_st); ax.set_yticklabels([_clean_stratum(s) for s in strata_order], fontsize=7.9)
    ax.invert_yaxis()
    ax.set_xlim(0.55, 0.83)
    ax.set_xlabel("Mean Reflectivity Correlation vs Ground Truth (0.55–0.83)")
    ax.set_title("D. Regime Sensitivity: SNR, Q-Attenuation, Phase & Faults (50 Models)")
    ax.grid(True, axis="x", alpha=0.3); ax.legend(loc="upper right", fontsize=7.6, framealpha=0.95)

    fig.suptitle("Thin-Bed Resolution (4–32 ms: Reflectivity vs Seismic) & Performance Across Geological Regimes")
    p6 = fig_dir / "fig06_synthetic_thinbed_and_regimes.png"
    fig.savefig(p6, dpi=300); plt.close(fig); saved.append(str(p6))

    print(f"Generated {len(saved)}/6 conference-ready synthetic figures in {fig_dir}:")
    for s in saved:
        print(f"  - {Path(s).name}")
    return saved


if __name__ == "__main__":
    ROOT = pipeline.find_project_root()
    generate_conference_synthetic_figures(ROOT)
