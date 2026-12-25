"""Build (and optionally execute) the authoritative Stage 5 Jupyter notebook:
``notebooks/stage5/notebooks/F3_Stage5_Physics_Guided_Resolution_Enhancement.ipynb``
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


def build_notebook() -> nbformat.NotebookNode:
    cells = []

    # ------------------------------------------------------------------ Section 0
    cells.append(new_markdown_cell("""# Stage 5 — Scenario-Based Physics-Guided Seismic Resolution Enhancement (F3 North Sea)

**Project:** Self-Supervised Seismic Resolution Enhancement Using Deep Learning-Based Reflectivity Estimation  
**Pretrained Checkpoint:** `notebooks/outputs/stage4c/unet_4c_best.pt` (**frozen / unmodified**)  
**Wavelet Calibration Inputs:** `notebooks/audit/wavelet_calibration/wavelets/` (Stage 4E)

---

## Scientific Objective & Design
Because our Stage 4D/4E multi-well audit demonstrated that **no single survey-wide wavelet is definitively calibrated** (reversed polarity is strongly favoured provisionally, constant phase is only bounded to $\\sim 180^\\circ \\pm 30^\\circ$ under unstretched sonic TDR, and statistical vs well-based spectra differ by $\\sim 25\\,\\text{Hz}$ in peak frequency due to blue reflectivity), Stage 5 runs a **7-scenario physics-guided experiment**:

| Scenario | Group | Base Wavelet (2 ms) | Polarity | Phase Rot | Role |
|---|---|---|---|---:|---|
| **S1** | `S1_well_lsq` | `well_lsq_joint_opendtect_wlt_600_1300ms_2ms.npy` (~35 Hz peak) | Reversed | $0^\\circ$ | Primary well-based wavelet |
| **S2** | `S2_statistical` | `-stat_pooled_600_1300ms_2ms.npy` (~60 Hz peak) | Reversed | $0^\\circ$ | Statistical broadband wavelet |
| **S3a / S3b** | `S3_well_phase` | S1 rotated | Reversed | $-30^\\circ, +30^\\circ$ | Well-based phase uncertainty |
| **S4a / S4b** | `S4_statistical_phase` | S2 rotated | Reversed | $-30^\\circ, +30^\\circ$ | Statistical phase uncertainty |
| **S5** | `S5_normal_polarity` | `+stat_pooled_600_1300ms_2ms.npy` (~60 Hz peak) | **Normal** | $0^\\circ$ | Polarity falsification control |

### Explicit Methodological Distinction
1. **Frozen Pretrained Model Inference (`Baseline 4C`):** Uses `unet_4c_best.pt` (483,153 parameters, trained supervised on normal-polarity F3-like synthetic data) with **identical weights, normalization, tiling (`128×128`, stride `64`, Hann floor `0.05`), and fixed passband scaling** across all scenarios. No checkpoint weights are modified or overwritten.
2. **Scenario-Specific Physics-Guided Variational Inversion (Stage 5):** Starting from the polarity-aligned frozen 4C prior $R_{\\text{prior}}^{(k)} = f_{\\theta_{\\text{4C}}}(p_k S_{\\text{obs}})$, solves for reflectivity $R^{(k)}$ minimizing:
   $$\\mathcal{J}_k(R) = \\lambda_{\\text{data}}\\|W_k * R - S_{\\text{obs}}\\|_2^2 + \\lambda_{\\text{prior}}\\|R - \\alpha_{\\text{4C}} R_{\\text{prior}}^{(k)}\\|_2^2 + \\lambda_{\\text{sparse}}\\,\\mathbb{E}\\!\\left[\\sigma_s^2 \\ln\\!\\left(1 + \\frac{R^2}{\\sigma_s^2}\\right)\\right] + \\lambda_{\\text{tv}_x}\\,\\mathbb{E}\\!\\left[\\sqrt{(\\nabla_x R)^2 + \\epsilon}\\right]$$
   - **Data consistency & wavelet forward model** ($W_k * R \\approx S_{\\text{obs}}$, verified flipped PyTorch `conv1d` vs SciPy `fftconvolve`).
   - **Cauchy reflectivity sparsity** (suppresses small noise/sidelobes while preserving strong reflector amplitudes better than L1).
   - **Anisotropic lateral TV** (enforces geological reflector continuity along crosslines without vertically smearing thin beds).
   - **Band-limited zero-phase broadband synthesis** $S_{\\text{enh}}^{(k)} = (p_k W_{\\text{target}}) * R^{(k)}$ using a single fixed Ormsby wavelet ($6$–$12$–$78$–$96\\,\\text{Hz}$, strictly below the $125\\,\\text{Hz}$ original $4\\,\\text{ms}$ Nyquist) scaled to unity gain in the $15$–$55\\,\\text{Hz}$ core band — **no per-scenario AGC**.
"""))

    # ------------------------------------------------------------------ Section 1
    cells.append(new_markdown_cell("## 1. Environment, Configuration & Read-Only Checkpoint Verification"))
    cells.append(new_code_cell("""import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
import torch
import yaml
from IPython.display import Image, Markdown, display

from seisres.welltie import pipeline

ROOT = pipeline.find_project_root()
STAGE5_DIR = ROOT / "notebooks/stage5"
SCRIPTS_DIR = STAGE5_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_stage5
from physics_guided_model import (
    forward_convolve_np,
    load_4c_checkpoint,
    load_f3_inline,
    sha256_file,
    tiled_inference_4c,
)
from wavelet_scenarios import build_target_broadband_wavelet, load_all_scenarios

CFG = yaml.safe_load((STAGE5_DIR / "config/stage5_config.yaml").read_text())
RECOMPUTE_ALL = False  # Set True to re-run the full ~3 min 4-inline pipeline from scratch inside this notebook

if RECOMPUTE_ALL or not (STAGE5_DIR / "stage5_run_manifest.json").exists():
    run_stage5.main()

manifest = json.loads((STAGE5_DIR / "stage5_run_manifest.json").read_text())
print(f"Project root : {ROOT}")
print(f"Seed         : {CFG['seed']} | Fixed display clip: ±{manifest['display_clip_fixed_identical']}")
print(
    f"Environment  : Python {platform.python_version()} | NumPy {np.__version__} | "
    f"SciPy {scipy.__version__} | PyTorch {torch.__version__} | pandas {pd.__version__} | "
    f"matplotlib {matplotlib.__version__} | segyio {importlib.metadata.version('segyio')}"
)
"""))

    # ------------------------------------------------------------------ Section 2
    cells.append(new_markdown_cell("## 2. Stage 4C Checkpoint Inspection & Live Inference Compatibility Check"))
    cells.append(new_code_cell("""ckpt_path = ROOT / CFG["paths"]["checkpoint_4c"]
exp_sha = CFG["paths"]["checkpoint_4c_expected_sha256"]
model_4c, ckpt_report = load_4c_checkpoint(ckpt_path, expected_sha256=exp_sha)

print("=== Frozen Stage 4C Checkpoint Inspection ===")
print(json.dumps({k: v for k, v in ckpt_report.items() if k != "generator"}, indent=2))
assert sha256_file(ckpt_path) == exp_sha, "4C checkpoint hash mismatch!"

# Live compatibility verification on IL 362: reproduce saved Baseline 4C reflectivity bit-for-bit
il362 = load_f3_inline(
    ROOT / CFG["paths"]["segy"],
    inline_num=362,
    clip_norm=float(CFG["seismic"]["clip_norm"]),
    il362_npz_path=ROOT / CFG["paths"]["il362_npz"],
)
R_live, wmap = tiled_inference_4c(
    model_4c,
    il362["seismic_2ms_norm"],
    patch_size=int(CFG["inference_4c"]["patch_size"]),
    stride=int(CFG["inference_4c"]["stride"]),
    hann_floor=float(CFG["inference_4c"]["hann_floor"]),
    batch_size=int(CFG["inference_4c"]["batch_size"]),
)
R_saved = np.load(STAGE5_DIR / "outputs/baseline/il362_baseline_4c_reflectivity_raw.npy")
R_stage4c_orig = np.load(ROOT / "notebooks/outputs/stage4c/il362_4c_predicted_reflectivity_unit-inputRMS.npy")
print(f"\\nLive IL 362 4C shape          : {R_live.shape} | NaN/Inf: {int((~np.isfinite(R_live)).sum())}")
print(f"Max |diff vs Stage 5 baseline|: {float(np.max(np.abs(R_live - R_saved))):.2e}")
print(f"Max |diff vs Stage 4C archive|: {float(np.max(np.abs(R_live - R_stage4c_orig))):.2e}")
assert np.max(np.abs(R_live - R_saved)) < 1e-5
assert np.max(np.abs(R_live - R_stage4c_orig)) < 1e-5
print("PASS: Exact compatibility with original Stage 4C inference pipeline verified.")
"""))

    # ------------------------------------------------------------------ Section 3
    cells.append(new_markdown_cell("""## 3. Verification of All Seven Wavelet Scenarios

Crucial check against double-reversal: `well_lsq_joint_opendtect_wlt_600_1300ms_2ms.npy` is **already reversed polarity** (`w[30] = -1.0`), whereas `stat_pooled_600_1300ms_2ms.npy` has a **positive central peak** (`w[30] = +1.0`) and is negated for S2/S4 while kept positive for the normal-polarity control S5.
"""))
    cells.append(new_code_cell("""scenarios = load_all_scenarios(ROOT, passband_norm_hz=tuple(CFG["target_wavelet"]["passband_norm_hz"]))
w_tgt, t_wav = build_target_broadband_wavelet(
    dt_ms=float(CFG["target_wavelet"]["dt_ms"]),
    length=int(CFG["target_wavelet"]["length_samples"]),
    f1=float(CFG["target_wavelet"]["f1_hz"]),
    f2=float(CFG["target_wavelet"]["f2_hz"]),
    f3=float(CFG["target_wavelet"]["f3_hz"]),
    f4=float(CFG["target_wavelet"]["f4_hz"]),
    passband_norm_hz=tuple(CFG["target_wavelet"]["passband_norm_hz"]),
)
wav_df = pd.read_csv(STAGE5_DIR / "tables/wavelet_scenarios_summary.csv")
display(wav_df[[
    "scenario_id", "polarity", "polarity_sign", "phase_rot_deg", "center_val_peak_norm",
    "f_peak_hz", "f_lo_6db_hz", "f_hi_6db_hz", "f_centroid_hz", "phi0_deg", "polarity_reversed_detected"
]])
"""))

    # ------------------------------------------------------------------ Section 4
    cells.append(new_markdown_cell("""## 4. Quantitative Validation on F3 Seismic (Section 8A–8D)

All metrics are computed over the interior analysis window `200–1640 ms` across all four complete well inlines (`IL 362`, `IL 722`, `IL 442`, `IL 244`).
Note:
- `hf_energy_60_100hz` measures **in-band high-frequency recovery** below the original $125\\,\\text{Hz}$ Nyquist.
- `super_nyq_gt125hz` is explicitly tracked as an **artifact/hallucination guardrail** (verified $\\approx 0.000\\%$).
- `vert_res_proxy_m` ($v_{\\text{med}}/(4 f_{\\text{centroid}})$) is a spectral proxy only — genuine thin-bed separability is tested independently in Section 5.
"""))
    cells.append(new_code_cell("""m362 = pd.read_csv(STAGE5_DIR / "tables/il362_quantitative_metrics.csv")
print("=== Primary Inline IL 362 — Frequency, Amplitude, Resolution, Continuity & Reconstruction Metrics ===")
cols_a = ["scenario", "f_peak_hz", "f_centroid_hz", "bw_6db_hz", "hf_energy_60_100hz", "super_nyq_gt125hz", "spec_amp_corr_5_80hz"]
cols_b = ["scenario", "rms_ratio_vs_orig", "p995_abs_amp", "corr_with_orig", "diff_rms_ratio", "acf_fwhm_ms", "event_sharpness", "lateral_adj_corr", "semblance_3trace"]
cols_d = ["scenario", "rec_corr", "rec_nrmse", "rec_res_energy", "refl_std", "refl_frac_pos", "refl_frac_neg", "refl_kurtosis"]
display(m362[cols_a])
display(m362[cols_b])
display(m362[cols_d])

print("\\n=== Cross-Inline Stability Across All 4 F3 Well Inlines (IL 362, 722, 442, 244) ===")
display(pd.read_csv(STAGE5_DIR / "tables/cross_inline_stability.csv").round(4))
"""))

    # ------------------------------------------------------------------ Section 5
    cells.append(new_markdown_cell("""## 5. Controlled Synthetic Thin-Bed Wedge Resolution Benchmark

To separate genuine thin-bed separability from cosmetic spectral sharpening, we test Original, Baseline 4C, and all 7 Stage 5 scenarios on controlled ground-truth 2D wedges (`4–40 ms` bed thickness, S1 well-based wavelet + 15.5 dB band-limited noise) for both opposite-polarity `(+1, -1)` and hard Rayleigh same-polarity `(+1, +1)` pairs.
"""))
    cells.append(new_code_cell("""wedge_df = pd.read_csv(STAGE5_DIR / "tables/synthetic_wedge_benchmark.csv")
display(wedge_df)
display(Image(filename=str(STAGE5_DIR / "figures/fig_03_synthetic_wedge_resolution.png"), width=1050))
"""))

    # ------------------------------------------------------------------ Section 6
    cells.append(new_markdown_cell("""## 6. Master Visual Comparison Across All Scenarios (Most Important Figure)

**Original Seismic | Baseline 4C | S1 | S2 | S3 (−30°, +30°) | S4 (−30°, +30°) | S5 (Normal Control)**  
Displayed across two representative geological intervals on IL 362 with **identical symmetric color limits**, **identical axes**, **consistent seismic display convention**, and **no per-scenario AGC**.
"""))
    cells.append(new_code_cell("""display(Image(filename=str(STAGE5_DIR / "figures/fig_01_master_comparison_all_scenarios.png"), width=1150))
"""))

    # ------------------------------------------------------------------ Section 7
    cells.append(new_markdown_cell("""## 7. Multi-Well Geological Validation (`F02-1`, `F03-2`, `F03-4`, `F06-1`)

Each scenario's estimated geological reflectivity (convolved with the fixed zero-phase broadband target wavelet, positive $\\Delta AI \\to$ peak) is validated against QC-filtered well reflectivity at the exact `(IL, XL)` trace of all four F3 wells over `600–1300 ms` under **both** TDR-A (`checkshot_sonic_drift`, strictly checkshot-bounded) and TDR-B (`opendtect_wlt`).

- **Leakage transparency:** `S2`, `S4`, and `S5` are **100% blind** to all wells. `S1` and `S3` use the 4-well calibrated wavelet, so `S1_LOWO_blind_check` (using each well's strictly held-out 3-well LOWO wavelet) is reported alongside `S1` to verify zero inflation.
- **Limitations kept visible:** `F03-4` carries a $4.1\\,\\text{m}$ KB datum conflict (`34.1` vs `30.0 m`); `F03-2`, `F03-4`, and `F06-1` lack caliper logs.
"""))
    cells.append(new_code_cell("""well_pooled = pd.read_csv(STAGE5_DIR / "tables/well_validation_pooled_by_tdr.csv")
print("=== Pooled 4-Well Geological Validation Summary (600-1300 ms) ===")
display(well_pooled.round(4))

well_all = pd.read_csv(STAGE5_DIR / "tables/well_validation_4wells.csv")
print("\\n=== Per-Well Breakdown under TDR-B (opendtect_wlt) for Key Scenarios ===")
key_sc = ["S1", "S1_LOWO_blind_check", "S2", "S3_m30", "S3_p30", "S5", "Baseline_4C_raw_sign", "Original_F3_rev_sign"]
display(
    well_all[(well_all.tdr_mode == "opendtect_wlt") & (well_all.scenario.isin(key_sc))]
    .pivot(index="scenario", columns="well", values="corr_well_broadband")
    .loc[key_sc]
    .round(3)
)
display(Image(filename=str(STAGE5_DIR / "figures/fig_02_well_validation_4wells.png"), width=1050))
"""))

    # ------------------------------------------------------------------ Section 8
    cells.append(new_markdown_cell("## 8. Cross-Scenario Uncertainty, Phase/Spectral Sensitivity & Robustness"))
    cells.append(new_code_cell("""unc_stats = json.loads((STAGE5_DIR / "tables/uncertainty_robustness_summary.json").read_text())
print("=== Cross-Scenario Uncertainty & Sensitivity Ratios (IL 362) ===")
print(json.dumps(unc_stats, indent=2))

print("\\n=== Pairwise Estimated Reflectivity Correlation (Exposes S5 & Raw 4C Polarity Inversion) ===")
display(pd.read_csv(STAGE5_DIR / "tables/pairwise_reflectivity_corr_il362.csv", index_col=0).round(3))

display(Image(filename=str(STAGE5_DIR / "figures/fig_04_uncertainty_and_robustness.png"), width=1050))
"""))

    # ------------------------------------------------------------------ Section 9
    cells.append(new_markdown_cell("## 9. Per-Scenario 8-Panel Diagnostic Sheets (Baseline 4C & All Seven Scenarios)"))
    cells.append(new_code_cell("""sheet_ids = ["Baseline_4C", "S1", "S2", "S3_m30", "S3_p30", "S4_m30", "S4_p30", "S5"]
for sid in sheet_ids:
    p = STAGE5_DIR / f"figures/fig_scenario_{sid}.png"
    assert p.exists(), f"Missing figure: {p}"
    display(Markdown(f"### Diagnostic Sheet: `{sid}`"))
    display(Image(filename=str(p), width=1050))
"""))

    # ------------------------------------------------------------------ Section 10
    cells.append(new_markdown_cell("## 10. Final Checkpoint Integrity Verification & Conclusions"))
    cells.append(new_code_cell("""sha_now = sha256_file(ROOT / CFG["paths"]["checkpoint_4c"])
assert sha_now == CFG["paths"]["checkpoint_4c_expected_sha256"]
print("VERIFIED: Stage 4C checkpoint unet_4c_best.pt is 100% unmodified.")
print("SHA-256 :", sha_now)
print("Manifest:", STAGE5_DIR / "stage5_run_manifest.json")
"""))

    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3 (.venv)",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.11"}
    return nb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    s5_dir = Path(__file__).resolve().parent.parent
    nb_path = s5_dir / "notebooks/F3_Stage5_Physics_Guided_Resolution_Enhancement.ipynb"
    nb_path.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    nbformat.write(nb, nb_path)
    print(f"Wrote notebook: {nb_path}")

    if args.execute:
        from nbclient import NotebookClient

        os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
        client = NotebookClient(
            nb,
            timeout=600,
            kernel_name="python3",
            resources={"metadata": {"path": str(nb_path.parent)}},
        )
        client.execute()
        nbformat.write(nb, nb_path)
        print(f"Executed and saved notebook with all outputs: {nb_path}")


if __name__ == "__main__":
    main()
