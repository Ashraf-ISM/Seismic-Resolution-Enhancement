"""Build and execute the authoritative Stage 6 Final Validation & 3D Demonstration Notebook.

Creates and executes:
  notebooks/stage6_final/notebooks/F3_Stage6_Final_Validation_and_3D_Demo.ipynb

Embeds all 12 verified 300-DPI Stage 6 figures, runs live SHA-256 verification of all 13
protected project assets, displays all consolidated Stage 6 quantitative tables, and verifies
0 execution errors via nbclient.
"""

from __future__ import annotations

import hashlib
import json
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


def build_and_execute_stage6_notebook(root: Path) -> Path:
    s6_dir = root / "notebooks/stage6_final"
    nb_path = s6_dir / "notebooks/F3_Stage6_Final_Validation_and_3D_Demo.ipynb"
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
# Stage 6: Final Geophysical Validation, 3D Demonstration & Project Completion

**Project:** Self-Supervised Physics-Guided Seismic Resolution Enhancement with Wavelet Adaptation and Uncertainty-Aware Reflectivity Estimation  
**Dataset:** F3 Netherlands 3D Offshore Seismic Survey (`Seismic_data.sgy`, 4 ms, 651 IL × 951 XL, 4 wells: F02-1, F03-2, F03-4, F06-1)  
**Active Engine Validated:** Stage 5 v2 (`full_reg_tapered_edge_tvt`, `lam_tvt=0.25`, `no_clip`, dual outputs `S_enh`, `R_est`, `R_uncertainty`, `R_confidence`, `R_mask`) on top of frozen pretrained `unet_4c_best.pt`.

> **Scientific Integrity & Scope Disclosure**
> 1. `unet_4c_best.pt` is trained with supervised L1 loss on synthetic RGT+Q pairs `(S_syn, R_syn)`; Stage 5 v2 performs self-supervised / physics-guided field adaptation (`W_k * R ≈ S_obs`) with zero field labels.
> 2. Full 651-inline 3D volume processing requires **3.67 hours CPU** and **8.52–17.03 GB float32** storage vs **5.9 GB** available disk space on this workstation. Consequently, Stage 6 executes a rigorously scoped **representative 3D validation** (contiguous 21-inline 3D cube `IL 352–372` + 12 survey-wide N–S transects `IL 150–722` covering 100% of wells and irregular missing-trace masking on `IL 722`) while providing a production chunked-memmap CLI (`process_3d_volume.py --mode full`) for GPU/high-storage workstations.
> 3. Zero Stage 5B training is performed in this notebook. All protected checkpoints, SEG-Y files, and historical outputs remain byte-for-byte unmodified (verified below).
"""
        ),
        _code(
            """
import hashlib, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd().resolve()
while not (ROOT / "pyproject.toml").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
assert (ROOT / "pyproject.toml").exists(), "Could not locate repository root"

S6 = ROOT / "notebooks/stage6_final"
TAB = S6 / "tables"
FIG = S6 / "figures"
MAN = S6 / "manifests"

print(f"Project Root : {ROOT}")
print(f"Python       : {platform.python_version()}")
print(f"NumPy/Pandas : {np.__version__} / {pd.__version__}")
"""
        ),
        _md(
            """
## Section 1 — Asset Preservation Lock (SHA-256 Verification)

Verify byte-for-byte integrity of all 13 locked project assets (`unet_4c_best.pt`, `Seismic_data.sgy`, Stage 4B/5/5v2 checkpoints and validation reports) against the pre-Stage-6 manifest.
"""
        ),
        _code(
            """
locked = json.loads((MAN / "protected_files_sha256_before.json").read_text())
rows = []
for rel, exp_sha in locked.items():
    p = ROOT / rel
    assert p.exists(), f"Missing protected file: {rel}"
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    cur = h.hexdigest()
    assert cur == exp_sha, f"SHA-256 MISMATCH on {rel}!"
    rows.append({"file": rel, "sha256_prefix": cur[:16], "status": "VERIFIED_UNMODIFIED"})

prot_df = pd.DataFrame(rows)
print(f"Verified {len(prot_df)}/{len(locked)} protected files: ALL BYTE-FOR-BYTE UNMODIFIED.")
display(prot_df)
"""
        ),
        _md(
            """
## Section 2 — Phase 2: SEG-Y 3D Geometry Audit & Full-Volume Feasibility

Inspect exact SEG-Y headers, missing traces (all 18,586 missing traces occur in the northern 50 incomplete inlines `IL 701–750`, including well `F03-2` on `IL 722`), global survey RMS (`2482.72`), and objective hardware feasibility limits.
"""
        ),
        _code(
            """
geom = json.loads((TAB / "phase2_segy_3d_geometry_audit.json").read_text())
feas = json.loads((TAB / "phase2_full_volume_feasibility.json").read_text())

summary_tbl = pd.DataFrame([
    ("SEG-Y File Size", f"{geom['file_size_mb']} MB (int16, 4 ms)"),
    ("3D Grid Geometry", f"{geom['n_unique_inlines']} IL ({geom['inline_range'][0]}-{geom['inline_range'][1]}) x {geom['n_unique_crosslines']} XL ({geom['crossline_range'][0]}-{geom['crossline_range'][1]}) x {geom['n_samples_4ms']} samp (923 @ 2 ms)"),
    ("Live vs Missing Traces", f"{geom['n_traces_actual']:,} live / {geom['missing_traces']:,} missing ({100*geom['missing_trace_frac']:.2f}%, all in IL 701-750; 0 dead in 10% sample)"),
    ("Global Survey RMS", f"{geom['global_rms_10pct_sample']:.2f} (used as ONE fixed global constant across 3D volume)"),
    ("Measured CPU Time / Inline", f"{feas['total_per_complete_inline_s']} s (4C + S1 + S2) -> {feas['extrapolated_full_651_inlines_hours_cpu']} h for 651 inlines"),
    ("Full 651-IL Float32 Footprint", f"{feas['extrapolated_4volumes_float32_gb']} GB (4 vols) / {feas['extrapolated_full_dual_outputs_float32_gb']} GB (dual) vs {feas['workspace_free_gb']} GB free"),
    ("Full 651-IL Feasible Here?", f"{feas['full_volume_feasible_on_this_workstation']} -> Executed 32-inline representative 3D plan (4.9% of survey, 100% of wells)"),
], columns=["Property", "Measured Value"])
display(summary_tbl)
"""
        ),
        _md(
            """
## Section 3 — Task 1: 3D Subvolume (`IL 352–372`) & Survey-Wide Spatial Stability (`IL 150–722`)

Processing all 21 contiguous inlines (`IL 352–372`, centered on well `F02-1` at `IL 362 / XL 336`) and 12 survey-wide N–S transects (`IL 150..722`) with ONE global survey RMS (`2482.72`) and ONE fixed `alpha_4c` ensures zero inline-to-inline normalization striping along crosslines and horizontal time slices.
"""
        ),
        _code(
            """
cube3d_df = pd.read_csv(TAB / "task1_3d_subvolume_continuity_il352_372.csv")
stab12_df = pd.read_csv(TAB / "task1_survey_wide_spatial_stability_12inlines.csv")
t1_sum = json.loads((TAB / "task1_3d_processing_summary.json").read_text())

print(f"3D Processing Runtime: {t1_sum['elapsed_s']} s | 21-IL Float16 Cube Size: {t1_sum['cube_file_mb']} MB | Fixed alpha_4c: {t1_sum['alpha_4c_global']}")
print("\\nTrue 3D Subvolume Continuity (IL 352-372, 21 Contiguous Inlines):")
display(cube3d_df)
print("\\nSurvey-Wide N-S Spatial Stability (12 Inlines IL 150-722, including incomplete IL 722):")
display(stab12_df)

for fname in [
    "fig01_orig_vs_4c_vs_stage5v2_sections.png",
    "fig02_full_inline_comparison_il362.png",
    "fig03_3d_crossline_and_timeslice_comparison.png",
]:
    display(Image(filename=str(FIG / fname), width=980))
"""
        ),
        _md(
            """
## Section 4 — Task 2: Geological Interpretation Validation

Evaluates Original, Frozen 4C (aligned), Stage 5 v2 S1, and Stage 5 v2 S2 using ONLY real available F3 geological data (`F02-1, F03-2, F03-4, F06-1` LAS logs, OpendTect `.wlm` markers, and `horizon_twt_at_wells.csv`). Because full 3D interpreted horizon grids and fault-stick polygons are unavailable in the dataset, fault and discontinuity preservation is quantified via local structural discontinuity `D = 1 - Semblance_3tr` and dip-vector orientation preservation across three distinct geological intervals on `IL 362`.
"""
        ),
        _code(
            """
hz_df = pd.read_csv(TAB / "task2_horizon_and_top_alignment_4wells.csv")
vic_df = pd.read_csv(TAB / "task2_well_vicinity_continuity_4wells.csv")
zone_df = pd.read_csv(TAB / "task2_geological_zones_structural_audit.csv")
geo_sum = json.loads((TAB / "task2_geological_validation_summary.json").read_text())

print("Mean |Horizon TWT - Nearest Seismic Extremum| across 4 wells (ms):", geo_sum["mean_abs_horizon_offset_ms"])
print("Unavailable inputs explicitly documented:")
for item in geo_sum["unavailable_geological_inputs_explicitly_documented"]:
    print("  -", item)

print("\\nThree Geological Zones Structural & Discontinuity Preservation (IL 362):")
display(zone_df[["zone", "method", "f_centroid_hz", "acf_fwhm_ms", "lateral_adj_corr", "dip_orientation_preservation", "discontinuity_loc_corr", "fault_edge_contrast_ratio"]])

print("\\nHorizon vs Well-Marker Alignment at All 4 Wells:")
display(hz_df)

for fname in [
    "fig04_thinbed_interval_zoom.png",
    "fig11_geological_interpretation_comparison.png",
]:
    display(Image(filename=str(FIG / fname), width=980))
"""
        ),
        _md(
            """
## Section 5 — Task 3: Unified Quantitative Benchmark (Domains A–E) & Uncertainty Maps

Consolidates all verified metrics across Vertical Resolution (A), Signal Quality (B), Geological Continuity (C), Four-Well Validation including blind LOWO and TDR-A/B sensitivity (D), and Dual-Output Reflectivity Reliability & Uncertainty (E).
"""
        ),
        _code(
            """
bench_df = pd.read_csv(TAB / "task3_unified_quantitative_benchmark.csv")
bench_sum = json.loads((TAB / "task3_unified_benchmark_summary.json").read_text())

display(bench_df.set_index("method").T)
print("Blind LOWO S1 check (zero test-well wavelet leakage):", bench_sum["blind_lowo_s1_check"])
print("Raw R_est vs S_enh thin-bed note:", bench_sum["raw_R_est_resolution_note"])

for fname in [
    "fig05_frequency_spectrum_comparison.png",
    "fig06_amplitude_distribution_comparison.png",
    "fig07_reflectivity_estimation.png",
    "fig08_reflectivity_uncertainty_map.png",
    "fig09_confidence_and_uncertainty_mask.png",
    "fig10_four_well_validation.png",
]:
    display(Image(filename=str(FIG / fname), width=980))
"""
        ),
        _md(
            """
## Section 6 — Task 4: Final Scientific Falsification Suite (11 Adversarial Stress Tests)

Explicitly tests where Stage 5 v2 **fails or degrades** across 11 physical stress conditions: low SNR (`6/3/0 dB`), weak reflectors (`0.25x/0.15x`), sub-tuning ultra-thin beds (`2/4/6 ms`), asymmetric opposite/same-polarity tuning, corrupted `15x/25x` amplitude spikes (`no_clip` vs `soft_clip`), wavelet phase mismatch (`+30°` to `+90°`), deep 15 Hz Q-attenuated spectral mismatch, shallow boundary-collar reflectors (`16/40 ms`), sharp vertical fault throw (`12 ms`) & steep dip, and high-frequency colored noise (`70–120 Hz` vs `130–220 Hz`).
"""
        ),
        _code(
            """
fals_piv = pd.read_csv(TAB / "task4_falsification_summary_pivot.csv")
fals_full = pd.read_csv(TAB / "task4_falsification_11_stress_tests.csv")

display(fals_piv)
print("\\nFailure/Degradation Breakdown:")
print(fals_piv["status"].value_counts().to_string())

display(Image(filename=str(FIG / "fig12_quantitative_performance_scorecard.png"), width=980))
"""
        ),
        _md(
            """
## Section 7 — Task 6: Stage 5B Readiness Assessment & Final Verdict

- **Is Stage 5B justified?** **YES — scientifically and computationally justified**, specifically targeting the exact failure modes revealed by Task 4 falsification: (1) stationary-wavelet failure on deep 15 Hz Q-attenuated zones, (2) phase-mismatch collapse at `>=45°`, (3) horizontal lateral TV blurring across vertical faults & steep dips, (4) corrupted outlier spike bleed under `no_clip`, and (5) `4C` prior wavelet-agnosticism (`W_target` fixed prior).
- **No Stage 5B training was executed here.** See `reports/Stage6_Final_Validation_Report.md` for the full Stage 5B architecture proposal and `reports/Conference_Presentation_Outline_12Slides.md` for the 12-slide conference deck outline.
"""
        ),
        _code(
            """
# Final sanity check: verify all 12 figures exist and are non-empty PNGs
figs_expected = [
    "fig01_orig_vs_4c_vs_stage5v2_sections.png",
    "fig02_full_inline_comparison_il362.png",
    "fig03_3d_crossline_and_timeslice_comparison.png",
    "fig04_thinbed_interval_zoom.png",
    "fig05_frequency_spectrum_comparison.png",
    "fig06_amplitude_distribution_comparison.png",
    "fig07_reflectivity_estimation.png",
    "fig08_reflectivity_uncertainty_map.png",
    "fig09_confidence_and_uncertainty_mask.png",
    "fig10_four_well_validation.png",
    "fig11_geological_interpretation_comparison.png",
    "fig12_quantitative_performance_scorecard.png",
]
for f in figs_expected:
    fp = FIG / f
    assert fp.exists() and fp.stat().st_size > 20_000, f"Missing or invalid figure: {fp}"
print(f"ALL {len(figs_expected)}/12 Stage 6 figures verified on disk. Stage 6 validation notebook complete.")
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

    # Verify zero cell errors
    n_err = 0
    n_png = 0
    for c in nb.cells:
        if c.cell_type == "code":
            for out in c.get("outputs", []):
                if out.get("output_type") == "error":
                    n_err += 1
                if "data" in out and "image/png" in out["data"]:
                    n_png += 1
    assert n_err == 0, f"Notebook execution had {n_err} errors!"
    print(f"Executed {nb_path.relative_to(root)} cleanly: 0 errors, {n_png} embedded PNG figures.")
    return nb_path


if __name__ == "__main__":
    ROOT = pipeline.find_project_root()
    build_and_execute_stage6_notebook(ROOT)

