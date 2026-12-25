# F3 before/after seismic reconstruction and validation

Notebook: [`F3_Before_After_Seismic_Reconstruction_and_Validation.ipynb`](F3_Before_After_Seismic_Reconstruction_and_Validation.ipynb)
Builder (assembles the cells; every number is computed when the notebook runs): `notebooks/audit/build_before_after_notebook.py`
Outputs: `notebooks/outputs/f3_reconstruction/` (new folder; nothing from Stage 3/4/5 or the baseline field-inference run is written to).

## Run

```bash
cd ~/Desktop/seismic_resolution_enhance
.venv/bin/jupyter execute --inplace notebooks/unet-on-f3/F3_Before_After_Seismic_Reconstruction_and_Validation.ipynb
```
CPU only, about 1.5 minutes. If your home directory is read-only for Jupyter, set `JUPYTER_DATA_DIR`, `JUPYTER_RUNTIME_DIR`, `JUPYTER_CONFIG_DIR`, `IPYTHONDIR` and `MPLCONFIGDIR` to writable folders first.
Inputs: SEG-Y `data/f3/raw/Seismic_data.sgy` (override with `F3_SEGY_PATH`); `SEISRES_ROOT` overrides the project root.

## Sections (all executed)

1 background and pre-declared decision rule | 2 environment, paths, output-collision guard | 3 SEG-Y load, `01_original_f3_seismic.png` | 4 4->2 ms resampling, global survey normalization, histograms | 5 checkpoint loading (strict, SHA-256, metadata, normalization keys, reproduction of saved synthetic predictions) | 6 tiled inference, reproduction of the baseline array | 7 `02_predicted_reflectivity.png` | 8 wavelet inventory and analysis, `03_f3_wavelet_analysis.png` | 9 forward modelling, polarity matrix | 10 `04_f3_before_after_four_panel.png` (300 dpi) | 11 `05_f3_zoomed_comparison.png` | 12 `06_single_trace_comparison.png` | 13 `07_frequency_spectrum_comparison.png` | 14 QC metrics (tagged by validation level) | 15 thin-bed wedge test, `08_thin_bed_wedge_test.png` | 16 well validation, `09_well_validation.png` | extra `04b_..._s641.png` (comparison checkpoint) | 17 saving | 18 automatic interpretation.

## Re-used from the baseline notebook (unchanged)
`UNetSmall`/`ConvBlock`/`group_count`, `compute_tile_origins`, `make_2d_taper`, `run_tiled_inference`, the 4->2 ms `resample_poly(up=2, padtype="line")` step, the global survey P99.5 normalization (1 % strided traces), the polarity-flip run (`pred_flip`), variable names (`sec_4ms`, `sec_2ms`, `f3_norm`, `pred_norm`, `pred_stage3_scale`, `times_2ms`, `xl_axis`, `weight_map`, `pred_flip`). From the project: `seisres.welltie.analyze_well` and `reflectivity.to_seismic_grid` (audited well processing). The two scratch cells of the baseline notebook that error (`candidate_paths`, `train_data`, a shell line) are not reused.

## New dependencies
None (numpy, scipy, pandas, matplotlib, segyio, torch, `seisres`, all already in `.venv`).

## Files that could not be located
None of the inputs this notebook needs is missing. Not available anywhere in the project: a calibrated well-tied wavelet, a documented SEG-Y polarity convention, wells that pass the calibration gate, thin-bed ground truth on F3.

## Output folder
`il362_*` arrays (`.npy`, float32, normalized units: predicted reflectivity, reconstruction with fitted and with fixed training gain, residual, wavelet at 2 ms and 4 ms), `il362_original_seismic.npz`, `il362_comparison_stage4.npz`, `qc_metrics.csv`, `spectral_summary.csv`, `wavelet_sensitivity.csv`, `thin_bed_wedge_results.csv`, `well_validation_summary.csv`, `well_thin_bed_pairs_exploratory.csv`, `reconstruction_metadata.json` (checkpoint SHA-256, inline, sampling, normalization, wavelet source and status, configs, timestamp), `final_interpretation.txt`, `figures/` (11 PNG).

## Scientific limitations (also printed by the notebook)
* The wavelet is a **provisional statistical zero-phase wavelet** (phase assumed, spectrum biased high, peak 58 Hz). No wavelet in the project is calibrated; every reconstruction metric depends on it. The Stage 4 in-sample correlation ranges from 0.36 (Ricker 20 Hz) to 0.61 (selected wavelet) depending on the wavelet.
* Polarity is unresolved: only F02-1 gives a significant pre-specified tie (r = -0.31, p = 0.037, reversed); the other three wells are inconclusive.
* The reconstruction correlation is an **in-sample** data-consistency number. The U-Net saw the same seismic.
* The well comparison is independent but weak: well time-depth misfit is 9-54 ms, only F02-1 has caliper QC, none of the wells passes the calibration gate.
* The wedge test is synthetic (provisional wavelet, 15 dB white noise, equal-amplitude pair) and exploratory.
* The 6.4.1 checkpoint is shown for comparison only. Its provenance was audited but it is not validated on F3. The Unified-experiment checkpoints are not used (no stored normalization).
