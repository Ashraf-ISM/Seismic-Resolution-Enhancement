# Stage 5 Scientific Validation Audit (`notebooks/stage5/validation/`)

Independent, read-only scientific validation of Stage 5 (Scenario-Based Physics-Guided Seismic Resolution Enhancement) on the F3 North Sea dataset.

## Contents

- **[Stage5_Scientific_Validation.ipynb](Stage5_Scientific_Validation.ipynb)** — Executed validation notebook presenting Tasks 1–6 tables, assertions, embedded 300 DPI figures, and scientific interpretation.
- **[Stage5_Validation_Report.md](Stage5_Validation_Report.md)** — Full technical validation report answering all 8 core scientific questions and documenting implementation findings and next-stage recommendations.
- **`scripts/`** — Reproducible Python validation modules:
  - `task1_scenario_sensitivity.py` — 7×7 sensitivity matrices (`S_enh`, `R_est`, RMS, max diff, spectrum, local/thin-bed intervals) + 7×7 cross-wavelet forward residual provenance proof.
  - `task2_model_physics_audit.py` — 4C vs physics ablation, operator/convolution/Hilbert rotation checks, clipping & boundary collar audit, theoretical `W_target` Rayleigh limits.
  - `task3_synthetic_thinbed_benchmark.py` — Independent zero-clipping thin-bed benchmark (`4, 8, 12, 16, 20, 24, 32 ms` × 4 bed types × 2 wavelets × 4 SNRs, frozen Stage 5 config, fresh seed `202605`).
  - `task4_freq_amp_validation.py` — Band-by-band 4-well geological coherence (`10–35`, `35–60`, `60–95`, `95–120 Hz`), pure-noise amplification injection test, stratified amplitude preservation, cross-spectral phase consistency.
  - `task5_f3_well_validation.py` — All 4 F3 wells (`AI`, `RHOB`, `DT`/`Vp`, `GR`, `PHIE`, `CALI`, tops, checkshots), dual-TDR discrepancies, `Baseline_4C_rev_aligned` & `PureVar_S1` controls, paired block-bootstrap `Δr`.
  - `validation_plots.py` — Renders all 6 publication-quality 300 DPI figures.
  - `run_validation.py` — Master deterministic runner executing Tasks 1–5 and generating all figures and `validation_manifest.json`.
  - `build_validation_notebook.py` — Builds and executes `Stage5_Scientific_Validation.ipynb` via `nbclient`.
- **`tables/`** — Structured CSV and JSON outputs from Tasks 1–5.
- **`figures/`** — 6 publication-quality 300 DPI PNG figures (`val_fig_01` through `val_fig_06`).

## Reproducing

```bash
MPLCONFIGDIR=/tmp/mpl /home/ashraf/Desktop/seismic_resolution_enhance/.venv/bin/python \
  notebooks/stage5/validation/scripts/run_validation.py
/home/ashraf/Desktop/seismic_resolution_enhance/.venv/bin/python \
  notebooks/stage5/validation/scripts/build_validation_notebook.py
```

All scripts preserve `notebooks/outputs/stage4c/unet_4c_best.pt` and all existing Stage 5 outputs unmodified.
