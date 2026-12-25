# Well-tie notebooks (F3)

## Authoritative notebook

| Notebook | Status | Purpose |
|---|---|---|
| `F3_F02-1_Synthetic_Seismogram_and_Wavelet_Estimation_FINAL.ipynb` | **Authoritative** (audited 2026-11-20, executed end-to-end) | F02-1 log QC, time–depth calibration, reflectivity, tie significance/polarity, wavelet status, decision gate, and the multi-well runner (F02-1, F03-2, F03-4, F06-1) |

All numerical code lives in the tested package `seisres.welltie` (`tests/test_welltie.py`); parameters in `configs/well_tie_f3.yaml`.

## Superseded (kept for history, do not use for results)

| File | Note |
|---|---|
| `archive/F3_F02-1_Synthetic_Seismogram_and_Wavelet_Estimation_FINAL__pre-audit-2026-11-20.ipynb` | Byte-identical copy of the previous FINAL (with its original outputs). Its metrics were reproduced exactly before correction; see `docs/well_tie/audit_report.md` |
| `F3_F02-1_Synthetic_Seismogram_and_Wavelet_Estimation.ipynb` | First version (point-sampled reflectivity, autocorrelation-as-wavelet) |
| `F3_F02-1_Synthetic_Seismogram_and_Wavelet_Estimation_Upgraded.ipynb` | Second version |
| `OUTPUT/` | Outputs of the first version |

## Execution order

1. *(once, only if `data/f3/` is empty and the original F3 package is available)*
   `python scripts/extract_f3_well_seismic.py --f3-root "<path>/F3_Demo_2023"`
   — copies the small raw well files (with SHA-256 manifest) and extracts traces around each well from the SEG-Y. The interpreted-horizon times at the wells are in `data/f3/raw/horizons/horizon_twt_at_wells.csv`.
2. Run `F3_F02-1_Synthetic_Seismogram_and_Wavelet_Estimation_FINAL.ipynb` top to bottom (kernel: project `.venv`, Python ≥ 3.11). Runtime ≈ 15 s. Outputs: `outputs/well_tie/F02-1/` and `outputs/well_tie/multi_well/`.

The upstream `../F3_F02-1_Seismic_Well_Calibration_Diagnostics.ipynb` is **no longer required**: its products (NPZ files on the external drive) are superseded by the staged raw data; copies used for the reproduction of the old notebook are in `data/f3/processed/legacy/`.

## Results in one paragraph

No well yields a calibrated wavelet. At F02-1, after excluding washout-corrupted density (caliper pegged 262–691 m) and gap-filled sonic, and after calibrating the sonic to the TD knots, the pre-specified zero-phase tie is r = −0.31 (p = 0.037): evidence for **reversed polarity**, but far below calibration quality and with phase/shift not identifiable. See `docs/well_tie/validation_report.md`.
