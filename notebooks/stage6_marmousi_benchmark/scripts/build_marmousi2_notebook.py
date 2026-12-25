"""Build the clean, modular Stage 6 External Benchmark Jupyter Notebook:
notebooks/stage6_marmousi_benchmark/notebooks/Marmousi2_ZeroShot_External_Benchmark.ipynb

Loads all verified Marmousi2 zero-shot benchmark tables, preparation manifests, and
compact outputs, runs live 20/20 protected SHA-256 and physical sanity assertions,
displays all comparative tables and 7 conference-ready 300-DPI figures, and presents
an objective, reproducible scientific evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NB_DIR = ROOT / "notebooks/stage6_marmousi_benchmark/notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)
NB_PATH = NB_DIR / "Marmousi2_ZeroShot_External_Benchmark.ipynb"


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def _code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


cells = [
    _md(
        """# Zero-Shot External Structural & Viscoacoustic Benchmark: AGL Elastic Marmousi2

**Project:** Self-Supervised Physics-Guided Seismic Resolution Enhancement  
**External Dataset:** Official AGL/SEG Elastic Marmousi2 Model (Martin, Wiley, & Marfurt, 2006, *The Leading Edge*, 25, 156–166; Allied Geophysical Laboratories, University of Houston; **CC BY 4.0**).  
**Protocol:** **Strictly zero-shot / blind external evaluation.** The pretrained U-Net prior (`unet_4c_best.pt`), stationary physics-guided solver, and non-stationary Hybrid-$Q$ physics-guided solver (one-sided & two-sided with causal Kolsky–Futterman dispersion) are evaluated **without retraining or hyperparameter tuning** on Marmousi2.  
**Preservation Guarantee:** Strictly isolated under `notebooks/stage6_marmousi_benchmark/` and `data/marmousi2/`. All `20/20` protected production checkpoints, wavelets, scripts, and outputs remain **bit-for-bit untouched** via SHA-256.

### Benchmark Tracks & Structure
1. **Environment, Provenance & SHA-256 Integrity Check** — Verify exact download hash, prepared `2 ms × 25 m` ground-truth grid (`1061 × 681`), and `20/20` protected file hashes.
2. **Model Overview & Exact Depth-to-Time Ground Truth** — Inspect $V_p$, $\\rho$, exact normal-incidence reflectivity $R_{\\text{true}}$, and the 5 geological evaluation zones.
3. **Track M1 — Controlled Exact-Ground-Truth Regimes (`12 dB` Primary + `6 / 12 / 15 dB` Sweep):**
   - `M-A`: Stationary (`Q = ∞`, 32 Hz Ricker, simulated native 4 ms → 2 ms polyphase).
   - `M-B`: Piecewise F3-like attenuation (`Q = 70` below `1500 ms`, causal KF dispersion, gain-balanced).
   - `M-C`: Uniform strong attenuation (`Q = 65` from seafloor `605 ms`, causal KF dispersion, true-amplitude).
   - Evaluated under both **`KnownW`** (oracle shallow base wavelet) and **`BlindStat`** (blind autocorrelation-based wavelet), comparing Input, Pretrained U-Net Prior, Classical Sparse (no U-Net prior), Stationary PG, Hybrid-$Q$ One-Sided, and Hybrid-$Q$ Two-Sided.
4. **Geological Zooms & Pseudo-Well Single-Trace Comparisons** — Steep thrust-fault core, gas-sand channel, and attenuated deep reservoir.
5. **Frequency Spectra, Band Coherence & Noise-Level Robustness (`6 / 12 / 15 dB`)** — Domain-separated broadband & reflectivity validation.
6. **Six-Scenario Ensemble Uncertainty Calibration & Zonal Scorecard** — Validate predicted `R_uncertainty` and `R_mask` against actual pixel-wise $|R_{\\text{est}} - R_{\\text{true}}|$.
7. **Steep-Dip Ablation & Polarity-Flip Symmetry Check** — Diagnostic `lam_tvx = 0.02` vs. default `0.08`, plus `-S_obs` antisymmetry verification.
8. **Track M2 — Official UH 2D Elastic Wave-Equation Stress Test** — Blind evaluation on `SYNTHETIC_time.segy` and `Kirchhoff_PreSTM_time.segy` (`x = 4–13 km`, single pseudo-well LSQ wavelet at `x = 5 km` vs. blind statistical wavelet).
9. **Honest Scientific Verdict & Scope Boundaries** — Link to complete `MARMOUSI2_BENCHMARK_REPORT.md` and CC BY 4.0 attribution.
"""
    ),
    _md("## 1. Environment, Data Provenance & Protected SHA-256 Verification"),
    _code(
        """from pathlib import Path
import json, sys, platform
import numpy as np
import pandas as pd
import torch
import yaml
from IPython.display import display, Image

ROOT = Path.cwd()
while not (ROOT / "pyproject.toml").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent

BASE_DIR = ROOT / "notebooks/stage6_marmousi_benchmark"
TAB_DIR = BASE_DIR / "tables"
FIG_DIR = BASE_DIR / "figures"
OUT_DIR = BASE_DIR / "outputs"
DATA_DIR = ROOT / "data/marmousi2"

sys.path.insert(0, str(ROOT / "notebooks/stage5_nonstationary/scripts"))
from nonstationary_physics_model import verify_protected_files_sha256

cfg = yaml.safe_load((BASE_DIR / "config/marmousi2_benchmark_config.yaml").read_text())
dl_manifest = json.loads((DATA_DIR / "raw/download_manifest.json").read_text())
prep_summary = json.loads((DATA_DIR / "processed/marmousi2_preparation_summary.json").read_text())
bench_summary = json.loads((TAB_DIR / "marmousi2_benchmark_summary.json").read_text())

ok, total = verify_protected_files_sha256(ROOT / cfg["paths"]["protected_sha256_manifest"], ROOT)
print(f"Python              : {platform.python_version()} | PyTorch {torch.__version__} (CUDA={torch.cuda.is_available()})")
print(f"Project root        : {ROOT}")
print(f"Archive SHA-256     : {dl_manifest['sha256']} ({dl_manifest['bytes'] / 1e6:.1f} MB)")
print(f"Prepared TWT grid   : {prep_summary['grid_twt_shape']} (dt={prep_summary['dt_ms']} ms, dx={prep_summary['dx_m']} m)")
print(f"Protected SHA-256   : {ok}/{total} verified intact")
print(f"Benchmark runtime   : {bench_summary['elapsed_total_s']} s")
assert ok == total, f"Protected file mismatch: {ok}/{total}"

# Verify all saved NPZ outputs are finite
zm = np.load(DATA_DIR / "processed/marmousi2_twt_2ms_dx25m.npz")
z1 = np.load(OUT_DIR / "marmousi2_track_m1_primary_12db.npz")
z2 = np.load(OUT_DIR / "marmousi2_track_m2_prestm.npz")
for label, zobj in [("prepared", zm), ("track_m1_12db", z1), ("track_m2_prestm", z2)]:
    for k in zobj.files:
        assert np.all(np.isfinite(zobj[k])), f"Non-finite values in {label}[{k}]"
print(f"Finiteness check    : PASS ({len(zm.files)} + {len(z1.files)} + {len(z2.files)} arrays verified finite)")
"""
    ),
    _md("## 2. Marmousi2 Depth Model & Exact Depth-to-Time Ground Truth"),
    _code(
        """print(json.dumps(prep_summary, indent=2))
display(Image(filename=str(FIG_DIR / "fig01_marmousi2_model_and_ground_truth.png"), width=1050))
"""
    ),
    _md(
        """## 3. Track M1 — Primary Quantitative Comparison (`12 dB` SNR, Full Sub-Seafloor & Deep Zone)

All metrics strictly separate the **reflectivity domain** (`refl_corr`, `refl_nrmse`, `refl_snr_db`, `refl_sign_acc_p85`, `refl_amp_ratio`, evaluated against scaled $R_{\\text{true}}$) from the **broadband seismic domain** (`bb_corr`, `bb_nrmse`, `bb_snr_db`, evaluated against $R_{\\text{true}} * W_{\\text{Ormsby}}$ with `6–12–78–96 Hz` corners) and the **forward-model data-fit domain** (`rec_nrmse`, `clean_rec_snr_db`)."""
    ),
    _code(
        """df_m1 = pd.read_csv(TAB_DIR / "table1_marmousi2_track_m1_metrics.csv")
df_m1["wavelet_mode"] = df_m1["wavelet_mode"].fillna("None")
cols_show = [
    "regime", "wavelet_mode", "method", "Q_blind_est",
    "refl_corr", "refl_snr_db", "refl_sign_acc_p85",
    "bb_corr", "bb_snr_db", "coh_35_60", "coh_60_95", "rec_nrmse", "wav_corr_vs_true",
]
print("=== Full Sub-Seafloor (680–2580 ms, x = 0.5–16.5 km) — 12 dB SNR ===")
display(df_m1[(df_m1.snr_db == 12.0) & (df_m1.zone == "Full_SubSeafloor")][cols_show].reset_index(drop=True))

print("=== Deep Zone (1580–2580 ms, x = 0.5–16.5 km) — 12 dB SNR ===")
display(df_m1[(df_m1.snr_db == 12.0) & (df_m1.zone == "Deep_Sub1500")][cols_show].reset_index(drop=True))

display(Image(filename=str(FIG_DIR / "fig02_marmousi2_full_section_comparison_piecewiseQ.png"), width=1080))
"""
    ),
    _md("## 4. Critical Geological Zooms & Single-Trace Pseudo-Well Waveforms"),
    _code(
        """display(Image(filename=str(FIG_DIR / "fig03_marmousi2_geological_zooms_faults_and_reservoir.png"), width=1100))
display(Image(filename=str(FIG_DIR / "fig04_marmousi2_pseudo_well_traces.png"), width=1020))
"""
    ),
    _md("## 5. Frequency Spectra, Band Coherence & SNR Robustness (`6 / 12 / 15 dB`)"),
    _code(
        """print("=== SNR Sweep (Deep Zone, KnownW / None) ===")
display(
    df_m1[(df_m1.zone == "Deep_Sub1500") & (df_m1.wavelet_mode.isin(["None", "KnownW"])) & (df_m1.method.isin(["Noisy_Input", "Frozen_UNet", "Stationary_PG_E0", "NonStat_PG_E4_OneSided"]))]
    [["regime", "snr_db", "method", "refl_corr", "bb_corr", "bb_snr_db", "coh_60_95"]]
    .sort_values(["regime", "snr_db", "method"])
    .reset_index(drop=True)
)
display(Image(filename=str(FIG_DIR / "fig05_marmousi2_spectra_coherence_and_snr_scorecard.png"), width=1040))
"""
    ),
    _md("## 6. Six-Scenario Ensemble Uncertainty Calibration & Five-Zone Breakdown"),
    _code(
        """df_unc = pd.read_csv(TAB_DIR / "table2_marmousi2_uncertainty_calibration.csv")
print("=== 6-Scenario Uncertainty Calibration vs. Actual |R_est - R_true| (M-B Piecewise Q=70, 12 dB) ===")
display(df_unc)

df_nz = pd.read_csv(TAB_DIR / "table2b_mask_nonzero_reflector_accuracy.csv")
print("=== Non-Zero (|R|>1e-4) & Strong (|R|>0.01) Reflector Sign Accuracy (Hybrid-Q Mask, Separating Exact-Zero Layers) ===")
display(df_nz)

print("=== Geological-Zone Breakdown (M-B Piecewise Q=70, 12 dB, KnownW / None) ===")
z_ord = ["Shallow_Layered", "Gas_Sand_Channel", "Steep_Fault_Core", "Salt_HighVel_Flank", "Deep_Reservoir"]
sub_z = df_m1[(df_m1.regime == "MB_Piecewise_Q70_GainBal") & (df_m1.snr_db == 12.0) & (df_m1.zone.isin(z_ord)) & (df_m1.wavelet_mode.isin(["None", "KnownW"]))]
display(sub_z[["zone", "method", "refl_corr", "bb_corr", "bb_snr_db", "coh_60_95", "refl_lat_corr"]].reset_index(drop=True))

display(Image(filename=str(FIG_DIR / "fig06_marmousi2_uncertainty_calibration_and_zones.png"), width=1050))
"""
    ),
    _md("## 7. Steep-Dip Lateral TV Ablation & Polarity-Flip Symmetry Check"),
    _code(
        """df_abl = pd.read_csv(TAB_DIR / "table3_marmousi2_ablations_and_polarity.csv")
display(df_abl)

print("=== Reference Default (lam_tvx = 0.08) on M-A Stationary 12 dB KnownW ===")
ref_a = df_m1[(df_m1.regime == "MA_Stationary_Qinf") & (df_m1.snr_db == 12.0) & (df_m1.wavelet_mode == "KnownW") & (df_m1.method == "Stationary_PG_E0") & (df_m1.zone.isin(["Full_SubSeafloor", "Steep_Fault_Core", "Deep_Reservoir"]))]
display(ref_a[["zone", "refl_corr", "bb_corr", "bb_snr_db"]].reset_index(drop=True))
"""
    ),
    _md(
        """## 8. Track M2 — Official UH 2D Elastic Wave-Equation Stress Test

Evaluates blind generalization (`x = 4–13 km`, `356` blind traces excluding `±50 m` around the single pseudo-well at `x = 5.0 km`) on University of Houston's official lossless 2D elastic `SYNTHETIC_time.segy` and `Kirchhoff_PreSTM_time.segy` (which contain causal ghosted wavelets, elastic AVO/mode-conversion effects, and migration/imaging imperfections absent from convolutional synthetics)."""
    ),
    _code(
        """df_m2 = pd.read_csv(TAB_DIR / "table4_marmousi2_track_m2_uh_prestm.csv")
display(df_m2)
display(Image(filename=str(FIG_DIR / "fig07_marmousi2_uh_kirchhoff_prestm_stress_test.png"), width=1060))
"""
    ),
    _md(
        """## 9. Honest Scientific Verdict & Attribution

- Full scientific interpretation, direct comparison with Stage 3 real F3 results, failure-case audit, and strict scope statement are documented in `notebooks/stage6_marmousi_benchmark/MARMOUSI2_BENCHMARK_REPORT.md`.
- **Dataset Attribution (CC BY 4.0):** The AGL Elastic Marmousi model (Marmousi2) was created at the University of Houston and released by Gary S. Martin, Robert Wiley, and Kurt J. Marfurt (Allied Geophysical Laboratories). Copyright 2004 Allied Geophysical Laboratory, University of Houston, TX, USA. Citation: Martin, G. S., Wiley, R., & Marfurt, K. J. (2006), *Marmousi2: An elastic upgrade for Marmousi*, **The Leading Edge**, 25, 156–166, `doi:10.1190/1.2172306`. Licensed under CC BY 4.0: https://creativecommons.org/licenses/by/4.0.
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
print(f"Wrote Marmousi2 notebook: {NB_PATH} ({len(cells)} cells)")
