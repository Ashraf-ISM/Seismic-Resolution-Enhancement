"""Build (and optionally execute) the authoritative F3 multi-well wavelet calibration notebook.

Outputs
-------
``notebooks/audit/wavelet_calibration/F3_Multiwell_Wavelet_Extraction_and_Calibration.ipynb``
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
    cells.append(new_markdown_cell("""# F3 North Sea Multi-Well Wavelet Extraction, Calibration & Uncertainty Audit

**Project:** Self-Supervised Seismic Resolution Enhancement Using Deep Learning-Based Reflectivity Estimation  
**Scope:** Independent multi-well wavelet extraction, synthetic seismogram generation, phase/polarity evaluation, and uncertainty quantification across all four F3 wells (`F02-1`, `F03-2`, `F03-4`, `F06-1`) prior to Stage 5 physics-guided adaptation.

## Scientific Objectives
1. **Task 1 — Data & Provenance Audit:** Inspect the F3 SEG-Y volume, all physical LAS files (checking presence/absence of every requested curve without assumptions), checkshot/time–depth models, well markers, seismic horizons, and existing wavelet files.
2. **Task 2 — Autocorrelation-Based Statistical Wavelet Extraction:** Extract zero-phase statistical wavelets from trace autocorrelations around all four wells across multiple time windows and wavelet lengths, and diagnose spectral nonstationarity and blue-reflectivity bias.
3. **Task 3 — Log QC & Synthetic Seismogram Generation:** Apply strict borehole/fill QC without fabricating missing intervals, enforce checkshot depth bounds (no silent extrapolation), compute acoustic impedance $AI = \\rho V_p$ and normal-incidence reflection coefficients, and resample onto the native 4 ms seismic grid with band-limited windowed-sinc interpolation.
4. **Task 4 — Well-Based Regularized Least-Squares Wavelet Estimation:** Estimate single-well, joint 4-well, and **Leave-One-Well-Out (LOWO)** cross-validated wavelets (including nested LOWO hyperparameter selection with zero leakage) and compare against statistical and Ricker reference wavelets.
5. **Task 5 — Quantitative Multi-Well Evaluation:** Evaluate phase rotations $\\{0^\\circ, 15^\\circ, 30^\\circ, 45^\\circ, 60^\\circ, 90^\\circ\\} \\times$ polarity $\\{+, -\\}$ (plus the full $[-180^\\circ, +180^\\circ)$ circle) at **fixed 0 ms shift** (no arbitrary per-scenario time-shift cherry-picking).
6. **Task 6 — Uncertainty Analysis & Stage 5 Recommendations:** Quantify phase identifiability, polarity significance (exact circular-shift nulls, block bootstrap, Fisher combined multi-well tests), time-window dependence, TDR dependence, and cross-well stability to answer questions **A–D** transparently.

> **Key Scientific Safeguard — Dual TDR Reporting:**  
> Our Task 1 forensic audit revealed major discrepancies between `Checkshot/*_TD.txt` (which contains a 4.1 m KB datum conflict at `F03-4`, terminates at 1261.34 m in `F06-1`, and shows non-physical $\\pm 30$–$40\\,\\text{ms}$ velocity zigzags) and OpendTect's stored `Integrated Depth/Time Model` (`WellInfo/*.wlt`, which we verify is unstretched sonic integration over 600–1300 m with $\\sigma = 0.00$–$2.75\\,\\text{ms}$, but whose top anchor originates from OpendTect). We therefore report **both** TDR-A (`checkshot_sonic_drift`, strictly checkshot-bounded) and TDR-B (`opendtect_wlt`) side by side throughout this notebook — never hiding TDR uncertainty.
"""))

    # ------------------------------------------------------------------ Section 1
    cells.append(new_markdown_cell("""## 1. Environment, Reproducibility & Configuration"""))
    cells.append(new_code_cell("""import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import lasio
import matplotlib
import numpy as np
import pandas as pd
import scipy
import segyio
from IPython.display import Image, Markdown, display

from seisres.welltie import pipeline

ROOT = pipeline.find_project_root()
CAL_DIR = ROOT / "notebooks/audit/wavelet_calibration"
SCRIPTS_DIR = CAL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from data_audit import run_task1_audit
from statistical_wavelet import run_task2_statistical
from synthetic_well_tie import run_tasks3_and_4
from evaluation_and_uncertainty import run_tasks5_and_6
from plotting import generate_all_figures

SEED = 42
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 140)

print(f"Project root : {ROOT}")
print(f"Output dir   : {CAL_DIR}")
print(f"Random seed  : {SEED}")
print(
    f"Versions     : Python {platform.python_version()} | NumPy {np.__version__} | "
    f"SciPy {scipy.__version__} | pandas {pd.__version__} | "
    f"matplotlib {matplotlib.__version__} | segyio {importlib.metadata.version('segyio')} | "
    f"lasio {importlib.metadata.version('lasio')}"
)
"""))

    # ------------------------------------------------------------------ Section 2 (Task 1)
    cells.append(new_markdown_cell("""## 2. Task 1 — Inspection of Existing Seismic, Well-Log, Checkshot & Wavelet Data

We inspect every physical file directly without assuming that any requested curve (`Density`, `Sonic`, `GR`, `Porosity`, `P-Impedance`, `P-Impedance_rel`, `Vp`, `Vp_BLI`, `Vs_BLI`, `Density_BLI`, `Litholog`, `Caliper`) exists until verified.
"""))
    cells.append(new_code_cell("""t1_audit = run_task1_audit(ROOT, CAL_DIR / "tables")

print("=== SEG-Y Summary ===")
segy_summary = {k: v for k, v in t1_audit["segy"].items() if k != "well_locations"}
print(json.dumps(segy_summary, indent=2))

print("\\n=== Requested Curves Presence/Absence Matrix ===")
curve_matrix = pd.read_csv(CAL_DIR / "tables/task1_requested_curves_matrix.csv")
display(curve_matrix)

print("\\nMissing curves note:", t1_audit["missing_requested_curves_note"])
"""))
    cells.append(new_code_cell("""well_audit = pd.read_csv(CAL_DIR / "tables/task1_well_and_tdr_audit.csv")
print("=== Per-Well Geometry, Datum, Log QC, Checkshot Bounds & .wlt Verification ===")
display(well_audit)

print("\\n=== Existing Wavelet Files in Project ===")
display(pd.DataFrame(t1_audit["existing_wavelets"]))

misfits = pd.read_csv(CAL_DIR / "tables/task1_marker_horizon_misfits.csv")
print("\\n=== Maximum |Marker - Horizon TWT Misfit| (ms) by Well, Marker Set & TDR ===")
display(
    misfits.groupby(["well", "marker_source", "tdr_model"], as_index=False)["misfit_ms"]
    .agg(max_abs_ms=lambda s: float(np.abs(s).max()), median_ms="median", n_markers="count")
    .pivot(index=["well", "marker_source"], columns="tdr_model", values="max_abs_ms")
    .round(1)
)
"""))

    cells.append(new_markdown_cell("""### Key Task 1 Findings
- **SEG-Y:** 600,515 traces, 462 samples at $\\Delta t = 4\\,\\text{ms}$ ($4$–$1848\\,\\text{ms}$, Nyquist $125\\,\\text{Hz}$, int16). Polarity header fields (`ImpulseSignalPolarity`, `VibratoryPolarity`) are `0` (undocumented). Traces are top-muted above $\\sim 52\\,\\text{ms}$, so the seabed reflection cannot be read directly.
- **Curve availability:** All four primary 2015 LAS files contain `RHOB` (kg/m³), `DT` (µs/m), `GR` (API), `AI`, `AI_REL`, and `PHIE`. Explicit `Vp`, `Vp_BLI`, `Vs_BLI`, `Density_BLI`, and `Litholog` curves are **absent** from all physical LAS files in the repository ($V_p = 10^6/\\text{DT}$ is computed directly from sonic). Caliper (`CALI`) and raw/corrected sonic (`DT:1`, `DT:2`) exist **only** in `legacy_2006/F02-01_logs.las` (SHA-256 identical to the user-supplied `F02-01_logs.las`). `F03-2`, `F03-4`, and `F06-1` have no caliper log, so washout screening cannot be performed on them. No raw VSP waveform file is present.
- **Time–depth findings:**
  1. `F06-1` logs extend to $1700\\,\\text{m}$ while `Checkshot/F06-1_TD.txt` ends at **$1261.34\\,\\text{m}$** ($1221\\,\\text{ms}$); previous workflows silently extrapolated past this knot, introducing $8$–$12\\,\\text{ms}$ timing errors over deep high-amplitude reflectors.
  2. `F03-4` has a **$4.1\\,\\text{m}$ KB datum conflict**: `F03-4_logs.las` and `F03-4.track` use $\\text{EKB} = 30.0\\,\\text{m}$, whereas `Checkshot/F03-4_TD.txt`, `F03-4.well`, and `F03-4.wlt` use $\\text{KB} = 34.1\\,\\text{m}$ ($\\approx 4\\,\\text{ms} \\approx 85^\\circ$ phase shift at $60\\,\\text{Hz}$).
  3. `Checkshot/*_TD.txt` knots coincide with formation marker depths and exhibit large non-monotonic sonic–checkshot velocity zigzags (`cs_max_abs_d_drift_ms` = $18.1\\,\\text{ms}$ in `F02-1`, $25.2\\,\\text{ms}$ in `F06-1`). By contrast, OpendTect's stored `WellInfo/*.wlt` matches pure integrated sonic over $600$–$1300\\,\\text{m}$ with $\\sigma = 0.003$–$0.31\\,\\text{ms}$ in `F02-1`/`F03-2`/`F03-4` and a smooth $6.5\\,\\text{ms}$ drift in `F06-1` (no stretch-and-squeeze), though its top anchor originates from OpendTect.
- **Stored OpendTect wavelet:** `data/f3/raw/opendtect/Seismics/stat_120.wvlt` ($L = 31$, $4\\,\\text{ms}$) has a **negative central peak** (`-170389`), indicating reversed polarity inside the demo project.
"""))

    # ------------------------------------------------------------------ Section 3 (Task 2)
    cells.append(new_markdown_cell("""## 3. Task 2 — Autocorrelation-Based Statistical Wavelet Extraction

By the Wiener–Khinchin theorem, the Fourier transform of the windowed mean trace autocorrelation $R_{xx}(\\tau)$ estimates the seismic power spectrum $P_s(f) = |W(f)|^2 |R(f)|^2 + P_n(f)$. Taking the square root of the smoothed PSD and inverse FFT yields a zero-phase statistical wavelet.

**Explicit assumptions & limitations:**
1. **Zero-phase assumption:** Second-order statistics (autocorrelation/PSD) contain *zero* phase or polarity information.
2. **White-reflectivity assumption:** If subsurface reflectivity is *blue* ($|R(f)|$ increases with $f$), the statistical wavelet peak is biased upward relative to the true seismic wavelet.
3. **Stationarity assumption:** Earth attenuation ($Q$) shifts the spectrum downward with depth/TWT.
"""))
    cells.append(new_code_cell("""t2_res = run_task2_statistical(ROOT, CAL_DIR)
print("=== Primary Statistical Wavelet Metadata (600-1300 ms, POOLED 484 traces) ===")
print(json.dumps(t2_res["meta"], indent=2))

print("\\n=== Summary Across Wells, Extraction Windows & Wavelet Lengths ===")
display(t2_res["summary"].round(3))

print("\\n=== Cross-Well & Reference Similarity Matrix (600-1300 ms, L=31) ===")
display(t2_res["similarity"].round(4))
"""))

    # ------------------------------------------------------------------ Section 4 (Tasks 3 & 4)
    cells.append(new_markdown_cell("""## 4. Tasks 3 & 4 — Synthetic Seismograms & Well-Based Regularized LSQ Wavelets

### Task 3 Policy
- Logs are QC-filtered without fabricating/repairing bad zones (`seisres.welltie.logqc`).
- Interfaces outside checkshot depth bounds `[kz_min, kz_max]` are explicitly excluded (excluding **2,924** interfaces in `F06-1` below $1261.34\\,\\text{m}$ and **1,384** in `F03-2` below $1932\\,\\text{m}$).
- Reflectivity is transferred to the native $4\\,\\text{ms}$ seismic grid using Hann-windowed sinc resampling (`coverage_min = 0.90`) and verified against exact continuous-time convolution (`aliasing_rel_l2 < 0.002`).

### Task 4 Regularized Least-Squares Estimation
We solve the Tikhonov-regularized normal equations
$$(X^\\top X + \\lambda_{\\text{ridge}} D_{\\text{edge}} + \\lambda_{\\text{smooth}} D_2^\\top D_2) w = X^\\top y$$
for: (i) individual wells (in-sample + within-well purged blocked CV), (ii) pooled 4-well joint LSQ (in-sample), (iii) **Leave-One-Well-Out (LOWO)** fixed-regularization LSQ (`L=31, ridge=0.5, smooth=0.5`), and (iv) **Nested LOWO** where `(ridge, smooth)` is selected solely inside the 3 training wells before evaluating on the 4th independent well (zero leakage).
"""))
    cells.append(new_code_cell("""t34_res = run_tasks3_and_4(ROOT, CAL_DIR, seed=SEED)

print("=== Task 3: Reflectivity QC, Aliasing Verification & Blue Reflectivity Spectrum ===")
display(pd.read_csv(CAL_DIR / "tables/task3_reflectivity_and_aliasing_summary.csv").round(4))

print("\\n=== Task 4A: Single-Well LSQ Wavelets & Within-Well Purged Blocked CV (600-1300 ms) ===")
display(pd.read_csv(CAL_DIR / "tables/task4_lsq_single_well.csv").round(3))

print("\\n=== Task 4B: Leave-One-Well-Out (LOWO) Independent-Well Validation (Fixed Reg) ===")
display(pd.read_csv(CAL_DIR / "tables/task4_lsq_lowo_fixed_reg.csv").round(3))

print("\\n=== Task 4C: Nested LOWO Validation (Zero Hyperparameter Leakage) ===")
display(pd.read_csv(CAL_DIR / "tables/task4_lsq_lowo_nested_reg.csv").round(3))

print("\\n=== Task 4D: Wavelet Family Comparison (Statistical vs LSQ vs OpendTect stat_120 vs Ricker) ===")
display(pd.read_csv(CAL_DIR / "tables/task4_wavelet_family_comparison.csv").round(3))
"""))

    # ------------------------------------------------------------------ Section 5 (Tasks 5 & 6)
    cells.append(new_markdown_cell("""## 5. Tasks 5 & 6 — Multi-Well Phase/Polarity Evaluation & Uncertainty Analysis

All primary scenario evaluations use the common target window **$600$–$1300\\,\\text{ms}$** and **FIXED $0\\,\\text{ms}$ time shift** (never optimizing a separate arbitrary time shift per scenario). RMSE/NRMSE uses non-negative least-squares amplitude scaling ($\\alpha_+ = \\max(\\frac{o\\cdot s}{s\\cdot s}, 0)$) so that a wrong-polarity wavelet cannot be artificially rescued by a negative gain.
"""))
    cells.append(new_code_cell("""t56_res = run_tasks5_and_6(ROOT, CAL_DIR, seed=SEED)

print("=== Task 5: Top Pooled Scenarios Across All 4 Wells (600-1300 ms, Fixed 0 ms Shift) ===")
for tdr in ["checkshot_sonic_drift", "opendtect_wlt"]:
    print(f"\\n--- {tdr} ---")
    sub = t56_res["pool_df"][t56_res["pool_df"].tdr_mode == tdr].head(12)
    display(sub.round(3))

print("\\n=== Task 6A: Phase & Polarity Significance (Exact Circular-Shift Nulls & Block Bootstrap) ===")
display(t56_res["phase_ident_df"].round(3))
"""))
    cells.append(new_code_cell("""print("=== Task 6B: Time-Window Sensitivity (Fixed 0 ms Shift, -Stat Pooled) ===")
display(t56_res["win_df"].round(3))

print("\\n=== Task 6C: TDR Model Sensitivity (600-1300 ms, Fixed 0 ms Shift, -Stat Pooled) ===")
display(t56_res["tdr_sens_df"].round(3))

print("\\n=== Task 6D: LSQ Regularization & Wavelet-Length Sensitivity (Mean LOWO r) ===")
display(pd.read_csv(CAL_DIR / "tables/task4_lsq_regularization_sensitivity.csv").round(3))
"""))

    # ------------------------------------------------------------------ Section 6 (Figures)
    cells.append(new_markdown_cell("""## 6. Publication-Quality Diagnostic & Comparison Figures

All seven figures are rendered at 300 DPI and saved under `notebooks/audit/wavelet_calibration/figures/`.
"""))
    cells.append(new_code_cell("""fig_paths = generate_all_figures(ROOT, CAL_DIR)
for p in fig_paths:
    display(Markdown(f"### `{p.name}`"))
    display(Image(filename=str(p), width=980))
"""))

    # ------------------------------------------------------------------ Section 7 (Conclusions A-D)
    cells.append(new_markdown_cell("""## 7. Final Scientific Recommendations (A, B, C, D) & Provenance"""))
    cells.append(new_code_cell("""unc = json.loads((CAL_DIR / "tables/task6_uncertainty_summary.json").read_text())
conc = unc["conclusions"]

md_lines = [
    "### A. Can a common survey-wide wavelet be established?",
    conc["A_common_wavelet"],
    "",
    "### B. Can phase and polarity be resolved?",
    conc["B_phase_and_polarity"],
    "",
    "### C. Scenarios retained for Stage 5 physics-guided adaptation",
]
for item in conc["C_stage5_scenarios"]:
    md_lines.append(f"- {item}")
md_lines.extend(["", "### D. Additional data needed to reduce uncertainty"])
for item in conc["D_additional_data_needed"]:
    md_lines.append(f"- {item}")

display(Markdown("\\n".join(md_lines)))

print("\\n=== Physical Time-to-Phase Trade-Off (delta_phi = 360 * f * delta_t) ===")
print(json.dumps(unc["time_to_phase_tradeoff_deg"], indent=2))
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
    parser.add_argument("--execute", action="store_true", help="Execute notebook in-place via nbclient")
    args = parser.parse_args()

    here = Path(__file__).resolve()
    cal_dir = here.parent.parent
    nb_path = cal_dir / "F3_Multiwell_Wavelet_Extraction_and_Calibration.ipynb"

    nb = build_notebook()
    nbformat.write(nb, nb_path)
    print(f"Wrote notebook: {nb_path}")

    if args.execute:
        from nbclient import NotebookClient

        os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
        client = NotebookClient(
            nb,
            timeout=300,
            kernel_name="python3",
            resources={"metadata": {"path": str(cal_dir)}},
        )
        client.execute()
        nbformat.write(nb, nb_path)
        print(f"Executed and saved notebook with all outputs: {nb_path}")


if __name__ == "__main__":
    main()
