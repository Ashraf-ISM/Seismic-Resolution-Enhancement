"""Build and execute the authoritative Synthetic vs Real F3 Validation Notebook.

Creates and executes:
  notebooks/stage6_synthetic_validation/notebooks/Synthetic_vs_Real_F3_Validation.ipynb

Runs live SHA-256 verification of all 20 locked project assets, displays all model-level
statistical tables (Tracks A, B, C, D + paired bootstrap 95% CIs + uncertainty calibration
against actual error + Synthetic vs Real F3 comparison), and embeds all 6 visually verified
300-DPI figures with 0 execution errors.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT_CAND = Path(__file__).resolve().parents[3]
if str(ROOT_CAND) not in sys.path:
    sys.path.insert(0, str(ROOT_CAND))

from seisres.welltie import pipeline


def _md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def _code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def build_and_execute_synthetic_notebook(root: Path) -> Path:
    base = root / "notebooks/stage6_synthetic_validation"
    nb_path = base / "notebooks/Synthetic_vs_Real_F3_Validation.ipynb"
    nb_path.parent.mkdir(parents=True, exist_ok=True)

    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3 (.venv)",
        "language": "python",
        "name": "python3",
    }

    cells = [
        _md(
            """
# Synthetic Ground-Truth Validation vs Real F3 Validation: Frozen Stage 4C & Stage 5 v2

**Project:** Self-Supervised Physics-Guided Seismic Resolution Enhancement with Wavelet Adaptation and Uncertainty-Aware Reflectivity Estimation  
**Frozen Checkpoint:** `notebooks/outputs/stage4c/unet_4c_best.pt` (UNetSmall, 483,153 params, unmodified)  
**Active Physics Solver:** Stage 5 v2 (`full_reg_tapered_edge_tvt`, `lam_tvt = 0.25`, `no_clip`, unmodified)

### Validation Architecture (Four Strictly Independent Tracks)
1. **Track A (Primary In-Domain, N = 50 independent RGT + Q geological models, seeds `700,000–700,049`):** Bit-exact held-out Stage 4C test distribution (disjoint from train `2,000,000+` and val `500,000+`). Keeps **KnownW** (oracle/upper-bound wavelet) and **BlindStat** (blind autocorrelation wavelet from `S_noisy` alone) strictly separate, and validates 6-member blind uncertainty (`σ_phase`, `σ_spectrum`, `σ_residual`) directly against **actual ground-truth error `|R_est - R_true|`**.
2. **Track B (Cross-Domain Generalization & Blind Thin-Bed, N = 30 sections from `data/synthetic/corrected_dataset/`):** `6` ordinary + `24` thin-bed models (`4, 8, 12, 16, 24, 32 ms`), 100% unseen by Stage 4C.
3. **Track C (Reused Controlled `4–32 ms` Thin-Bed Benchmark):** Directly reuses existing Stage 5 v2 `1,120`-row table (`4, 8, 12, 16, 20, 24, 32 ms`) without redundant recomputation.
4. **Track D (Out-of-Distribution Stress Test, N = 10 existing models in `test_ood_sections.npz`, seeds `900,000–900,009`):** Extreme low-frequency (`14–20 Hz`), strong Q (`20–50`), low SNR (`0.3–6.3 dB`), and large phase rotation (`±45°`).

> **Strict Physical Conventions:** Reflectivity predictions (`R_4c`, `R_est`) are evaluated ONLY against ground-truth `R_true` inside the unattenuated valid interior `[56 : nt-56]` (112–912 ms); band-limited seismic outputs (`S_enh`, `S_rec`) are evaluated ONLY against clean broadband target `S_target_true = W_target * R_true_op` and noise-free input seismic `S_clean`. All paired bootstrap CIs (10,000 resamples) operate strictly at the independent geological-model level.
"""
        ),
        _code(
            """
import hashlib, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().resolve()
while not (ROOT / "pyproject.toml").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
assert (ROOT / "pyproject.toml").exists()

BASE = ROOT / "notebooks/stage6_synthetic_validation"
TAB = BASE / "tables"
FIG = BASE / "figures"
MAN = BASE / "manifests"

print(f"Project Root : {ROOT}")
print(f"Python       : {platform.python_version()} | NumPy {np.__version__} | Pandas {pd.__version__}")
"""
        ),
        _md("## Section 1 — Asset Preservation Verification (SHA-256 Lock)"),
        _code(
            """
locked = json.loads((MAN / "protected_files_sha256_before.json").read_text())
rows = []
for rel, exp in locked.items():
    p = ROOT / rel
    assert p.exists(), f"Missing protected file: {rel}"
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    cur = h.hexdigest()
    assert cur == exp, f"SHA-256 mismatch on {rel}"
    rows.append({"protected_file": rel, "sha256_prefix": cur[:16], "status": "VERIFIED_UNMODIFIED"})
print(f"Verified {len(rows)}/{len(locked)} protected project files: ALL UNMODIFIED.")
display(pd.DataFrame(rows))
"""
        ),
        _md(
            """
## Section 2 — Track A: Primary In-Domain Ground-Truth Validation (N = 50 Independent RGT + Q Models)

Evaluates Frozen Stage 4C, Stage 5 v2 **KnownW (Oracle/Upper Bound)**, and Stage 5 v2 **BlindStat (Blind Autocorrelation Wavelet)** strictly in separate physical domains:
- **Reflectivity Domain** (`R_4c`, `R_est` vs `R_true`)
- **Band-Limited Seismic Domain** (`Noisy Input`, `S_4c_enh`, `S_enh` vs clean broadband target `S_target_true` and `S_rec` vs `S_clean`)

All paired bootstrap 95% confidence intervals (10,000 resamples) are computed across the `N = 50` independent geological models.
"""
        ),
        _code(
            """
sum_A = pd.read_csv(TAB / "trackA_summary_and_paired_bootstrap.csv")
print("=== Track A: Reflectivity Domain vs Ground-Truth R_true (N=50 Independent Models) ===")
display(sum_A[sum_A.domain == "Reflectivity_vs_R_true"][[
    "metric", "method", "mean", "median", "sd", "iqr",
    "vs_4C_delta_mean", "vs_4C_ci95_lo", "vs_4C_ci95_hi", "vs_4C_frac_models_improved", "vs_4C_p_boot_two_sided"
]])

print("\\n=== Track A: Band-Limited Seismic Domain vs Clean Target S_target_true & S_clean (N=50 Models) ===")
display(sum_A[sum_A.domain == "Seismic_vs_CleanTarget"][[
    "metric", "method", "mean", "median", "sd",
    "vs_4C_delta_mean", "vs_4C_ci95_lo", "vs_4C_ci95_hi",
    "vs_Noisy_delta_mean", "vs_Noisy_ci95_lo", "vs_Noisy_ci95_hi"
]])

for fname in [
    "fig01_complete_synthetic_comparison.png",
    "fig02_single_trace_comparison.png",
    "fig03_frequency_spectrum_comparison.png",
    "fig04_amplitude_distribution_comparison.png",
]:
    display(Image(filename=str(FIG / fname), width=980))
"""
        ),
        _md(
            """
## Section 3 — Uncertainty Calibration Against Actual Ground-Truth Error (Phase vs Spectrum vs Residual)

Directly validates Stage 5 v2's blind uncertainty (`R_uncertainty = √(σ_wavelet² + σ_residual²)`, `R_confidence`, `R_mask`) against **actual pixel-wise ground-truth reflectivity error `|R_est − R_true|`** across all `N = 50` independent Track A geological models, explicitly decomposing epistemic spread into **phase uncertainty (`σ_phase`)** vs **blind spectral-estimation uncertainty (`σ_spectrum`)** vs **aleatoric residual uncertainty (`σ_residual`)**.
"""
        ),
        _code(
            """
unc_A = pd.read_csv(TAB / "trackA_uncertainty_vs_true_error.csv")
cal_A = pd.read_csv(TAB / "trackA_uncertainty_calibration_deciles.csv")
u_cols = [
    "spearman_R_unc_vs_true_err", "spearman_sigma_phase_vs_true_err",
    "spearman_sigma_spec_vs_true_err", "spearman_sigma_res_vs_true_err",
    "mean_sigma_phase_phys", "mean_sigma_spec_blind_phys", "mean_sigma_res_phys",
    "mean_R_unc_phys", "mean_true_abs_err", "mask_coverage", "strong_refl_in_mask",
    "corr_in_mask", "corr_out_mask", "nrmse_in_mask", "nrmse_out_mask",
    "sign_agree_in_mask", "sign_agree_out_mask",
]
u_tbl = pd.DataFrame({
    "metric": u_cols,
    "mean_50models": [round(float(unc_A[c].mean()), 4) for c in u_cols],
    "median_50models": [round(float(unc_A[c].median()), 4) for c in u_cols],
    "sd_50models": [round(float(unc_A[c].std()), 4) for c in u_cols],
})
display(u_tbl)
print("\\n10-Decile Calibration Table (Predicted R_uncertainty vs Actual Mean |R_est - R_true|):")
display(cal_A)

display(Image(filename=str(FIG / "fig05_uncertainty_confidence_vs_true_error.png"), width=980))
"""
        ),
        _md(
            """
## Section 4 — Track B (Cross-Domain Thin-Bed N=30), Track C (Reused 4–32 ms Suite), Track D (OOD N=10) & Stratified Analysis

Reports:
1. **Track B** (`data/synthetic/corrected_dataset/`: `6` ordinary + `24` blind thin-bed sections at `4, 8, 12, 16, 24, 32 ms`) separating reflectivity-domain resolution from band-limited seismic resolution.
2. **Track C** (reused `1,120`-row controlled `4–32 ms` benchmark from Stage 5 v2 — zero recomputation).
3. **Track D** (`10` existing OOD stress-test sections: `14–20 Hz`, `Q ∈ [20, 50]`, `SNR 0.3–6.3 dB`, `±45°` phase) reported separately with explicit small-N caveat.
4. **Track A Stratified Breakdown** by SNR, Q attenuation, phase rotation, wavelet frequency, and faulting.
"""
        ),
        _code(
            """
sum_B = pd.read_csv(TAB / "trackB_summary_and_paired_bootstrap.csv")
tb_B = pd.read_csv(TAB / "trackB_thinbed_by_spacing.csv")
sum_D = pd.read_csv(TAB / "trackD_ood_summary.csv")
strat_A = pd.read_csv(TAB / "trackA_stratified_analysis.csv")

print("=== Track B Cross-Domain Generalization Summary (N=30 Models, 100% Unseen by 4C) ===")
display(sum_B[sum_B.metric.isin(["refl_corr", "refl_snr_db", "refl_det_f1", "bb_corr", "bb_snr_db", "bb_coh_60_95Hz", "rec_snr_db"])][[
    "domain", "metric", "method", "mean", "median", "vs_4C_delta_mean", "vs_4C_ci95_lo", "vs_4C_ci95_hi", "vs_4C_p_boot_two_sided"
]])

print("\\n=== Track B Thin-Bed Resolution by Spacing (Reflectivity Domain vs Seismic Domain) ===")
display(tb_B)

print("\\n=== Track D OOD Stress Test Summary (N=10 Extreme OOD Models — Small-N Stress Check) ===")
display(sum_D[sum_D.metric.isin(["refl_corr", "refl_nrmse", "refl_snr_db", "bb_corr", "bb_snr_db", "rec_snr_db"])][[
    "domain", "metric", "method", "mean", "median", "sd", "vs_4C_delta_mean", "vs_4C_ci95_lo", "vs_4C_ci95_hi"
]])

print("\\n=== Track A Stratified Dependence (SNR, Q Attenuation, Phase, Frequency, Faults) ===")
display(strat_A)

display(Image(filename=str(FIG / "fig06_thinbed_resolution_4_to_32ms.png"), width=980))
"""
        ),
        _md(
            """
## Section 5 — Combined Synthetic Ground-Truth vs Real F3 Validation Scorecard

Compares synthetic ground-truth results directly against our verified real F3 Stage 6 results (`task3_unified_quantitative_benchmark.csv`), explicitly noting that **synthetic validation evaluates against exact known `R_true` and clean broadband targets**, whereas **real F3 validation relies on TDR-uncertain 4-well synthetics (`10.8–36.5 ms` TDR-A vs TDR-B divergence) and forward-model reconstruction consistency**.
"""
        ),
        _code(
            """
comp_df = pd.read_csv(TAB / "synthetic_vs_real_f3_comparison.csv")
display(comp_df)

figs_expected = [
    "fig01_complete_synthetic_comparison.png",
    "fig02_single_trace_comparison.png",
    "fig03_frequency_spectrum_comparison.png",
    "fig04_amplitude_distribution_comparison.png",
    "fig05_uncertainty_confidence_vs_true_error.png",
    "fig06_thinbed_resolution_4_to_32ms.png",
]
for fn in figs_expected:
    fp = FIG / fn
    assert fp.exists() and fp.stat().st_size > 20_000, f"Missing figure {fp}"
print(f"ALL {len(figs_expected)}/6 synthetic validation figures verified. Notebook complete.")
"""
        ),
    ]

    nb.cells = cells
    nbf.write(nb, nb_path)

    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    env.setdefault("JUPYTER_DATA_DIR", "/tmp/jup/data")
    env.setdefault("JUPYTER_RUNTIME_DIR", "/tmp/jup/runtime")
    env.setdefault("JUPYTER_CONFIG_DIR", "/tmp/jup/config")
    env.setdefault("IPYTHONDIR", "/tmp/jup/ipython")
    for k in ("MPLCONFIGDIR", "JUPYTER_DATA_DIR", "JUPYTER_RUNTIME_DIR", "JUPYTER_CONFIG_DIR", "IPYTHONDIR"):
        Path(env[k]).mkdir(parents=True, exist_ok=True)
    os.environ.update(env)

    client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(nb_path.parent)}})
    client.execute()
    nbf.write(nb, nb_path)

    n_err = sum(1 for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error")
    n_png = sum(1 for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if "data" in o and "image/png" in o["data"])
    assert n_err == 0 and n_png == 6, f"Notebook errors={n_err}, pngs={n_png}"
    print(f"Executed {nb_path.relative_to(root)} cleanly: 0 errors, {n_png} embedded PNG figures.")
    return nb_path


if __name__ == "__main__":
    ROOT = pipeline.find_project_root()
    build_and_execute_synthetic_notebook(ROOT)
