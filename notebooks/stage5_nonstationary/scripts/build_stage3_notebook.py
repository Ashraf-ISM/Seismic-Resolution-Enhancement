"""Build the clean, modular Stage 3 Jupyter Notebook:
notebooks/stage5_nonstationary/notebooks/F3_Stage3_NonStationary_Wavelet_Evaluation.ipynb

The notebook loads all verified Stage 3 tables, wavelets, and outputs, executes
live integrity & parity assertions, displays all comparative tables and 300-DPI
figures, and presents an objective, honest scientific assessment.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NB_DIR = ROOT / "notebooks/stage5_nonstationary/notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)
NB_PATH = NB_DIR / "F3_Stage3_NonStationary_Wavelet_Evaluation.ipynb"


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def _code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


cells = [
    _md(
        """# Stage 3: Isolated Non-Stationary Wavelet Implementation & Scientific Evaluation (`E4-OneSided`)

**Project:** Self-Supervised Physics-Guided Seismic Resolution Enhancement — F3 North Sea Dataset  
**Method Implemented:** `E4-OneSided` — Hybrid $Q$-Regularized Non-Stationary Wavelet with Causal Kolsky–Futterman Dispersion and $C^1$-Smooth One-Sided Onset (`t_onset = 1000 ms`, ramp `900–1100 ms`).  
**Preservation Guarantee:** Strictly isolated under `notebooks/stage5_nonstationary/`. Production Stage 4E, Stage 5 v1/v2, Stage 6 scripts, configs, and `unet_4c_best.pt` remain **bit-for-bit untouched** (`20/20` SHA-256 verified).

### Workflow Summary
1. Verify environment, config, SHA-256 locks, and unit-test numerical parity.
2. Inspect local time-varying wavelet estimates `W(t, tau)` and causal Kolsky–Futterman dispersion.
3. Compare Stationary (`E0`) vs. Non-Stationary (`E4-OneSided`) full-inline (`923 × 951`) reconstruction, reflectivity, and residuals on F3 `IL 362`.
4. Evaluate depth-stratified frequency & phase behavior across Shallow, Upper-Mid, Lower-Mid, and Deep zones.
5. Compare 6-scenario ensemble uncertainty (`R_uncertainty`, `R_confidence`, `R_mask`).
6. Audit independent blind 4-well `LOWO` ties (split into Upper `600–1000 ms` vs. Deep `1000–1500 ms`) and unseen 3-inline cross-inline generalization (`IL 244, 442, 722`).
7. Verify anti-overfitting criteria on controlled synthetics (`Q = ∞`, piecewise `Q = 70`, uniform `Q = 70`), deep attenuated thin beds (`4–32 ms`), pure-noise falsification, and boundary artifacts.
"""
    ),
    _code(
        """from pathlib import Path
import json, sys, subprocess
import numpy as np
import pandas as pd
import yaml
from IPython.display import display, Image

ROOT = Path.cwd()
while not (ROOT / "pyproject.toml").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent

BASE_DIR = ROOT / "notebooks/stage5_nonstationary"
TAB_DIR = BASE_DIR / "tables"
FIG_DIR = BASE_DIR / "figures"
WAV_DIR = BASE_DIR / "outputs/wavelets"
sys.path.insert(0, str(BASE_DIR / "scripts"))

from nonstationary_physics_model import verify_protected_files_sha256

cfg = yaml.safe_load((BASE_DIR / "config/stage5_nonstationary_config.yaml").read_text())
ok, total = verify_protected_files_sha256(ROOT / cfg["paths"]["protected_sha256_manifest"], ROOT)
print(f"Project root        : {ROOT}")
print(f"Selected Stage 3    : {cfg['experiment']['selected_model']}")
print(f"Protected SHA-256   : {ok}/{total} verified intact")
assert ok == total

summary = json.loads((TAB_DIR / "stage3_experiment_summary.json").read_text())
print(json.dumps(summary, indent=2))
"""
    ),
    _md("## 1. Unit Tests & Numerical Validation Parity Check"),
    _code(
        """res = subprocess.run(
    [sys.executable, str(BASE_DIR / "tests/test_nonstationary_physics_model.py")],
    capture_output=True, text=True, check=True,
)
print(res.stdout)
"""
    ),
    _md("## 2. Local Time-Varying Wavelet Estimates & Causal Kolsky–Futterman Dispersion"),
    _code(
        """for sid in ("S1", "S2"):
    meta = json.loads((WAV_DIR / f"il362_{sid}_W_t_metadata.json").read_text())
    W_t = np.load(WAV_DIR / f"il362_{sid}_W_t_e4_onesided.npy")
    print(f"=== {sid} Local Wavelet Table: shape={W_t.shape}, Q_used={meta['Q_used']}, gain_bal={meta['gain_balanced']} ===")
    print("   Centroids by TWT:", meta["centroids_hz_by_twt"])

display(Image(filename=str(FIG_DIR / "fig01_local_wavelets_and_time_varying_operator.png"), width=1000))
"""
    ),
    _md("## 3. Full F3 Inline `IL 362` (`923 × 951`) — Stationary (`E0`) vs. Non-Stationary (`E4-OneSided`) Reconstruction, Reflectivity & Residuals"),
    _code(
        """df_il = pd.read_csv(TAB_DIR / "table1_il362_stationary_vs_nonstationary.csv")
display(df_il)
display(Image(filename=str(FIG_DIR / "fig02_stationary_vs_nonstationary_reconstruction_il362.png"), width=1050))
display(Image(filename=str(FIG_DIR / "fig03_stationary_vs_nonstationary_reflectivity_and_residuals.png"), width=1000))
"""
    ),
    _md("## 4. Depth-Stratified Frequency & Phase Comparison"),
    _code(
        """df_spec = pd.read_csv(TAB_DIR / "table3_frequency_and_phase_by_depth.csv")
display(df_spec)
display(Image(filename=str(FIG_DIR / "fig04_frequency_and_phase_comparison_by_depth.png"), width=1000))
"""
    ),
    _md("## 5. Six-Scenario Ensemble Uncertainty (`R_uncertainty`, `R_confidence`, `R_mask`) Comparison"),
    _code(
        """df_unc = pd.read_csv(TAB_DIR / "table2_uncertainty_and_mask_comparison.csv")
display(df_unc)
display(Image(filename=str(FIG_DIR / "fig05_uncertainty_and_confidence_mask_comparison.png"), width=1000))
"""
    ),
    _md("## 6. Independent Four-Well Blind `LOWO` Validation (Upper vs. Deep Split) & Unseen 3-Inline Generalization"),
    _code(
        """df_well = pd.read_csv(TAB_DIR / "table4_fourwell_lowo_and_crossinline.csv")
print("=== 4-Well Mean by TDR & Model ===")
display(
    df_well.groupby(["tdr", "model"])[
        ["corr_600_1300", "corr_600_1000_upper", "corr_1000_1500_deep", "coh_60_95_full", "coh_60_95_deep"]
    ].mean().round(4)
)
print("=== Unseen 3-Inline Mean (IL 244, 442, 722) ===")
display(
    df_well[(df_well.tdr == "opendtect_wlt") & (df_well.inline != 362)]
    .groupby("model")[["nrmse_shallow", "nrmse_upper_mid", "nrmse_deep", "nrmse_full", "res_lat_corr_deep", "R_lat_corr_deep"]]
    .mean().round(4)
)
display(Image(filename=str(FIG_DIR / "fig06_fourwell_lowo_and_crossinline_validation.png"), width=1050))
"""
    ),
    _md("## 7. Anti-Overfitting Verification — Synthetic Ground Truth, Attenuated Deep Thin Beds (`4–32 ms`) & Pure-Noise Falsification"),
    _code(
        """df_syn = pd.read_csv(TAB_DIR / "table5_synthetic_groundtruth_and_thinbed.csv")
print("=== Controlled 2D Synthetic Ground Truth (Deep Zone Mean) ===")
display(
    df_syn[(df_syn.benchmark == "synthetic_2d") & (df_syn.zone == "Deep")]
    .groupby(["case", "model"])[["refl_corr", "refl_snr_db", "bb_corr", "bb_snr_db", "wav_corr_vs_true"]]
    .mean().round(4)
)
print("=== Attenuated Deep Thin-Bed Wedge (1120 ms, Q = 70) — Separability & False Reflectors ===")
display(
    df_syn[df_syn.benchmark == "deep_thinbed_wedge"][
        ["model", "sep_ms", "refl_corr", "bb_corr", "two_peak_resolved", "false_reflectors_outside"]
    ]
)
df_noise = pd.read_csv(TAB_DIR / "table6_pure_noise_and_boundary_audit.csv")
print("=== Pure-Noise Falsification & Boundary Artifact Control ===")
display(df_noise)
display(Image(filename=str(FIG_DIR / "fig07_synthetic_groundtruth_thinbed_and_noisefalsification.png"), width=1000))
"""
    ),
    _md(
        """## 8. Final Stage 3 Scientific Verdict

See the complete interpretation and acceptance-criteria audit in `notebooks/stage5_nonstationary/STAGE3_NONSTATIONARY_IMPLEMENTATION_REPORT.md`. Every quantitative metric above is reported without selective filtering or post-hoc threshold weakening.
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
print(f"Wrote Stage 3 notebook: {NB_PATH}")
