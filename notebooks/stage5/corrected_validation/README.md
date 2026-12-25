# Stage 5 Corrected Validation (`notebooks/stage5/corrected_validation/`)

Isolated remediation and full regression validation of Stage 5 (v2) addressing the boundary-regularization and amplitude-clipping defects identified during the independent Stage 5 scientific audit, while retaining dual outputs (`S_enh`, `R_est`, `R_uncertainty`, `R_mask`).

**Zero existing files overwritten:** `unet_4c_best.pt`, Stage 4 checkpoints, original SEG-Y data, existing Stage 5 v1 scripts/outputs, and previous `notebooks/stage5/validation/` results are verified byte-for-byte unmodified via SHA-256 locks.

## Directory Layout

- **[Stage5_Corrected_Validation.ipynb](Stage5_Corrected_Validation.ipynb)** — Executed end-to-end Jupyter notebook with live SHA-256 verification, tables, and all 6 embedded 300-DPI figures.
- **[Stage5_Corrected_Validation_Report.md](Stage5_Corrected_Validation_Report.md)** — Full scientific validation report, v1 vs v2 vs 4C regression tables, and objective final decision.
- **[CHANGELOG.md](CHANGELOG.md)** — Exact mathematical and engineering change log (v1 → v2).
- **[corrected_validation_manifest.json](corrected_validation_manifest.json)** — Reproducibility manifest and SHA-256 lock verification of all protected files.
- **`scripts/`** — `physics_guided_model_v2.py`, `task1_boundary_audit.py`, `task2_clipping_ablation.py`, `task3_4_regression_suite.py`, `corrected_plots.py`, `run_corrected_validation.py`, `build_corrected_notebook.py`.
- **`outputs/`** — IL 362 corrected v2 dual outputs (`S_enh`, `S_enh_geological`, `R_est`, `R_uncertainty`, `R_confidence`, `R_mask`, `S_rec`, `S_diff`, metadata) for baseline and all 7 scenarios.
- **`tables/`** — Complete ablation and v1-vs-v2 regression CSV tables.
- **`figures/`** — 6 publication-quality 300-DPI PNG figures (`corr_fig_01` through `corr_fig_06`).

## Reproduction

```bash
cd /home/ashraf/Desktop/seismic_resolution_enhance
MPLCONFIGDIR=/tmp/mpl .venv/bin/python \
  notebooks/stage5/corrected_validation/scripts/run_corrected_validation.py \
  --boundary-mode full_reg_tapered_edge_tvt --lam-tvt 0.25 --clip-mode no_clip
.venv/bin/python notebooks/stage5/corrected_validation/scripts/build_corrected_notebook.py
```
