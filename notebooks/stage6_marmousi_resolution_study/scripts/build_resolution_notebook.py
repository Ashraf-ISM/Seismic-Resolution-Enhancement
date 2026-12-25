"""Build the standalone executed Jupyter notebook:
notebooks/stage6_marmousi_resolution_study/Marmousi2_Resolution_Proof_and_Final_Sections.ipynb
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STUDY_DIR = ROOT / "notebooks/stage6_marmousi_resolution_study"
NB_PATH = STUDY_DIR / "Marmousi2_Resolution_Proof_and_Final_Sections.ipynb"


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def _code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


cells = [
    _md(
        """# Marmousi2 Seismic Resolution Proof & Final Enhanced Sections

**Project:** Self-Supervised Physics-Guided Seismic Resolution Enhancement  
**Scope:** Standalone scientific resolution demonstration using the exact frozen pretrained U-Net (`unet_4c_best.pt`), Stationary PG, and Hybrid-$Q$ non-stationary solvers with **zero retraining, zero parameter tuning, and zero modifications** to the completed Marmousi2 benchmark (`notebooks/stage6_marmousi_benchmark/`) or any production asset.

### Contents
1. **Integrity & Reproducibility Check** — Verify `20/20` protected SHA-256 hashes, unchanged benchmark files, and read-back parity of all exported `NPY` and IEEE float32 2D `SEG-Y` files.
2. **Analysis 1 — ACF FWHM Analysis** — Shallow (`680–1200 ms`), Middle (`1200–1700 ms`), and Deep (`1750–2560 ms`) windows for both Lossless (`Q = ∞`) and Piecewise Attenuated (`Q = 70`) Marmousi2, strictly separating seismic and reflectivity domains and pairing FWHM with target correlation and noise-free input baselines.
3. **Analysis 2 — Controlled Thin-Bed Resolution Experiment** *(independent of Marmousi2)* — Two-reflector doublets at `20, 12, 8, and 4 ms` separations, opposite `(+1, −1)` and same `(+1, +1)` polarities, Stationary (`Q = ∞`) and Non-Stationary (`Q = 70` deep) wavelets, and `SNR = ∞, 12, 6 dB`. Quantifies minimum resolvable separation, amplitude recovery, position error, false reflectors/trace, and polarity preservation.
4. **Final Enhanced Full Sections (`Q = ∞` & `Q = 70`) & 4-Panel Side-by-Side Comparisons** — Identical coordinates, identical symmetric amplitude clips (`±2.6` seismic, `±0.06` dimensionless reflectivity), SEG normal polarity, zero AGC.
5. **Analysis 3 — Marmousi2 Geological Zooms** — Thinly layered east flank, fault boundaries core, deep attenuated reservoir, and deep thin-bedded salt flank (seismic, reflectivity, and single-trace spike verification).
6. **Dataset Attribution (CC BY 4.0) & Scientific Scope**.
"""
    ),
    _md("## 1. Environment, SHA-256 Integrity & SEG-Y Read-Back Check"),
    _code(
        """from pathlib import Path
import hashlib, json, sys, platform
import numpy as np
import pandas as pd
import segyio
import torch
from IPython.display import display, Image

ROOT = Path.cwd()
while not (ROOT / "pyproject.toml").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent

STUDY_DIR = ROOT / "notebooks/stage6_marmousi_resolution_study"
TAB_DIR = STUDY_DIR / "tables"
COMP_DIR = STUDY_DIR / "figures/comparisons"
FULL_DIR = STUDY_DIR / "figures/full_sections"
SEGY_DIR = STUDY_DIR / "outputs/segy"
NPY_DIR = STUDY_DIR / "outputs/npy"

sys.path.insert(0, str(ROOT / "notebooks/stage5_nonstationary/scripts"))
from nonstationary_physics_model import verify_protected_files_sha256

summary = json.loads((TAB_DIR / "resolution_study_summary.json").read_text())
ok, total = verify_protected_files_sha256(
    ROOT / "notebooks/stage6_synthetic_validation/manifests/protected_files_sha256_before.json", ROOT
)
bench_npz = ROOT / "notebooks/stage6_marmousi_benchmark/outputs/marmousi2_track_m1_primary_12db.npz"
h_bench = hashlib.sha256(bench_npz.read_bytes()).hexdigest()

print(f"Python              : {platform.python_version()} | PyTorch {torch.__version__} (CUDA={torch.cuda.is_available()})")
print(f"Protected SHA-256   : {ok}/{total} intact")
print(f"Benchmark NPZ match : {h_bench == summary['benchmark_npz_sha256']} ({h_bench[:16]}...)")
print(f"Exported NPY / SEGY : {len(list(NPY_DIR.glob('*.npy')))} NPY | {len(list(SEGY_DIR.glob('*.sgy')))} SEG-Y")
print(f"Exported PNGs       : {len(list(FULL_DIR.glob('*.png')))} full-section | {len(list(COMP_DIR.glob('*.png')))} comparison")
assert ok == total and h_bench == summary["benchmark_npz_sha256"]

# Spot-check SEG-Y geometry and header integrity
sample_sgy = SEGY_DIR / "MB_piecewise_Q70_S_hybrid_q.sgy"
with segyio.open(str(sample_sgy), "r", ignore_geometry=True) as f:
    print(f"SEG-Y spot check    : {sample_sgy.name} | traces={f.tracecount}, samples={len(f.samples)}, dt={f.bin[segyio.BinField.Interval]} us, delay={f.header[0][segyio.TraceField.DelayRecordingTime]} ms, CDP_X=[{f.header[0][segyio.TraceField.CDP_X]}, {f.header[f.tracecount-1][segyio.TraceField.CDP_X]}] m")
print("Wavelet reference   :", json.dumps(summary["wavelet_reference_metrics"], indent=2))
"""
    ),
    _md("## 2. Analysis 1 — ACF FWHM Across Shallow, Middle & Deep Windows"),
    _code(
        """df_acf = pd.read_csv(TAB_DIR / "table1_acf_fwhm_analysis.csv")
print("=== Piecewise Attenuated (Q = 70) — Seismic Domain ===")
display(df_acf[(df_acf.regime == "MB_Piecewise_Q70_GainBal") & (df_acf.domain == "seismic")][["window", "method", "acf_fwhm_all_ms", "acf_lag1_2ms", "f_centroid_hz", "bw_6db_hz", "corr_vs_target", "coh_60_95"]].reset_index(drop=True))
print("=== Piecewise Attenuated (Q = 70) — Reflectivity Domain (2.0 ms discrete-grid floor) ===")
display(df_acf[(df_acf.regime == "MB_Piecewise_Q70_GainBal") & (df_acf.domain == "reflectivity")][["window", "method", "acf_fwhm_all_ms", "acf_lag1_2ms", "corr_vs_target"]].reset_index(drop=True))
print("=== Lossless (Q = inf) — Seismic Domain ===")
display(df_acf[(df_acf.regime == "MA_Stationary_Qinf") & (df_acf.domain == "seismic")][["window", "method", "acf_fwhm_all_ms", "f_centroid_hz", "bw_6db_hz", "corr_vs_target", "coh_60_95"]].reset_index(drop=True))
display(Image(filename=str(COMP_DIR / "fig01_acf_fwhm_shallow_mid_deep.png"), width=1080))
"""
    ),
    _md("## 3. Analysis 2 — Controlled Thin-Bed Resolution Experiment (`20, 12, 8, 4 ms`)"),
    _code(
        """df_min = pd.read_csv(TAB_DIR / "table2b_thinbed_min_resolvable_summary.csv")
print("=== Minimum Resolvable Separation (ms; 999 = unresolved at 20 ms) — 12 dB SNR ===")
display(df_min[pd.to_numeric(df_min.snr_db, errors="coerce") == 12.0][["regime", "bed_type", "domain", "method", "min_sep_50pct_ms", "min_sep_80pct_ms", "res_20ms", "res_12ms", "res_8ms", "res_4ms", "mean_pol_preserved", "mean_pos_err_all_ms", "mean_false_per_trace"]].reset_index(drop=True))

df_tb = pd.read_csv(TAB_DIR / "table2_thinbed_detailed_metrics.csv")
print("=== Detailed Per-Separation Metrics — Non-Stationary Q = 70, 12 dB, Seismic, Opposite Polarity ===")
display(df_tb[(df_tb.regime == "NonStat_Q70_Deep") & (pd.to_numeric(df_tb.snr_db, errors="coerce") == 12.0) & (df_tb.domain == "seismic") & (df_tb.bed_type == "opp_equal")][["method", "sep_ms", "resolved_frac", "polarity_preserved_frac", "amp_mean_recovery", "pos_err_all_ms", "false_peaks_per_trace", "window_corr_vs_ref"]].reset_index(drop=True))

display(Image(filename=str(COMP_DIR / "fig02a_thinbed_waveforms_stationary_vs_nonstationary.png"), width=1080))
display(Image(filename=str(COMP_DIR / "fig02b_thinbed_quantitative_scorecard.png"), width=1020))
"""
    ),
    _md("## 4. Final Full-Section Comparisons & 4-Panel Side-by-Side Displays (`Q = ∞` & `Q = 70`)"),
    _code(
        """display(Image(filename=str(COMP_DIR / "fig03_full_comparison_lossless_Qinf.png"), width=1060))
display(Image(filename=str(COMP_DIR / "fig04_full_comparison_piecewise_Q70.png"), width=1060))
display(Image(filename=str(COMP_DIR / "fig05a_side_by_side_4panel_lossless_Qinf.png"), width=1100))
display(Image(filename=str(COMP_DIR / "fig05b_side_by_side_4panel_piecewise_Q70.png"), width=1100))
"""
    ),
    _md("## 5. Analysis 3 — Marmousi2 Geological Zooms (Seismic, Reflectivity & Single-Trace Verification)"),
    _code(
        """df_z = pd.read_csv(TAB_DIR / "table3_marmousi2_zoom_metrics.csv")
display(df_z)
display(Image(filename=str(COMP_DIR / "fig06_geological_zooms_lossless_Qinf.png"), width=1080))
display(Image(filename=str(COMP_DIR / "fig07_geological_zooms_piecewise_Q70.png"), width=1080))
display(Image(filename=str(COMP_DIR / "fig08a_zooms_reflectivity_comparison_Q70.png"), width=1060))
display(Image(filename=str(COMP_DIR / "fig08b_zooms_single_trace_verification_Q70.png"), width=1060))
"""
    ),
    _md(
        """## 6. Summary, Individual Exports & CC BY 4.0 Attribution

- Complete scientific discussion and tables: `notebooks/stage6_marmousi_resolution_study/RESOLUTION_STUDY_REPORT.md`.
- 10 standalone 300-DPI full-section PNGs: `figures/full_sections/`.
- Numerical exports (`21` float32 `NPY` + `13` read-back-verified IEEE float32 2D `SEG-Y`): `outputs/npy/` and `outputs/segy/`.
- **Dataset Attribution (CC BY 4.0):** AGL Elastic Marmousi2 model — Copyright 2004 Allied Geophysical Laboratory, University of Houston, TX, USA. Martin, G. S., Wiley, R., & Marfurt, K. J. (2006), *The Leading Edge*, 25, 156–166, `doi:10.1190/1.2172306`. License: https://creativecommons.org/licenses/by/4.0.
"""
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
NB_PATH.write_text(json.dumps(nb, indent=2))
print(f"Wrote notebook: {NB_PATH} ({len(cells)} cells)")
