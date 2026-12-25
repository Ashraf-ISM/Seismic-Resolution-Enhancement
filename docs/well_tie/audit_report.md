# Technical audit — F3 F02-1 seismic–well tie and wavelet calibration

*Audit date: 2026-11-20. Scope: `notebooks/well_tie/F3_F02-1_Synthetic_Seismogram_and_Wavelet_Estimation_FINAL.ipynb` (pre-audit version, archived unchanged in `notebooks/well_tie/archive/…__pre-audit-2026-11-20.ipynb`) and its upstream inputs from `notebooks/F3_F02-1_Seismic_Well_Calibration_Diagnostics.ipynb`.*

## 1. Method of the audit

1. **Inventory.** Related material in the repository: three F02-1 wavelet notebooks (original, *Upgraded*, *FINAL*), the calibration-diagnostics notebook, two older well-tie diagnostic notebooks, and `notebooks/well_tie/OUTPUT/` (outputs of the first version). Raw data were outside the repository, on the external F3 package (`F3_Demo_2023`). That package also contains material none of the notebooks used: a **2006 raw LAS for F02-1 with a caliper**, raw and "corrected" sonic, a sonic TD model (`DT_model`, TVDSS), OpendTect well files (integrated D2T model, marker set, tie set-up, a stored statistical wavelet) and **interpreted horizons** (`Rawdata/Surface_data`).
2. **Reproduction first.** The pre-audit FINAL notebook was re-executed from its own inputs (copies, output redirected) in its original environment (Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3). **Every reported metric was reproduced exactly** (pooled OOF r = 0.16863, R² = 0.01352, CI [0.0509, 0.3215], p = 0.1084, 90° / 24 ms, fold similarity 0.8634; verdict "7 checks failed"). Evidence: `outputs/well_tie/legacy_reproduction/`.
3. **Independent checks** of each processing step against the raw files, then corrections, then tests (`tests/test_welltie.py`, 14 tests) and a full re-run (`docs/well_tie/validation_report.md`).

## 2. Findings by severity

### 2.1 Critical scientific errors

| ID | Existing implementation | Why it is a problem | Consequence | Correction | Validation |
|---|---|---|---|---|---|
| C1 | Reflectivity computed from RHOB × (10⁶/DT) wherever both are finite (262–1500 m). The primary 2015 LAS has no caliper. | The 2006 raw LAS of the same well (same RHOB, r = 0.9997) has a caliper **pegged at its 16.1 in maximum from 262 m to ~691 m** (bit ≈ 12¼ in). RHOB there is 1.35–1.6 g/cc (medians 1.37–1.52 g/cc over 250–550 m) — physically impossible for these sediments: the pad read mud. | The shallow ~40 % of the tie window is washout artefact; the largest "reflection coefficients" (449, 456, 613 m) are artefacts. Any wavelet fitted to them is meaningless. | Caliper transferred from the 2006 LAS; samples with caliper − bit > 2 in, caliper ≥ 16 in, or RHOB < 1.6 g/cc are **excluded** (never edited). | `test_fill_and_washout_flags`; QC figure; ablation row B. |
| C2 | DT treated as measured over 48–1500 m. | DT is a straight line over 48–305 m (2nd difference ≈ 0; the OpendTect sonic log of this well starts at 305.1 m) and constant 483.1253 µs/m over 698.25–760.5 m (gap in raw `P-wave_1`). | Reflectivity in these intervals is density-only or fabricated by the fill; timing there is approximate. | Objective fill detectors (constant runs ≥ 3 m; straight-line runs ≥ 3 m) exclude these samples from reflectivity. | Same as above. |

### 2.2 Major methodological issues

| ID | Existing implementation | Problem | Consequence | Correction | Validation |
|---|---|---|---|---|---|
| M1 | TDR = linear interpolation between the 25 TD knots. | Constant velocity between knots ignores the sonic; F02-1 has a single knot interval spanning 30–553.6 m and sparse knots below 1285 m. | Reflector times differ from a sonic-based TDR by up to 14.5 ms (7.6 ms ≈ 2 samples within the usable interval). | Sonic-integrated TDR, drift-corrected linearly in depth between knots (honours every knot). Legacy TDR kept as sensitivity. | `test_sonic_drift_honours_knots…`; ablation row C. |
| M2 | Reflectivity bin-summed into 4 ms bins. | Bin-summing keeps every coefficient but quantises its time to ±2 ms. | For the seismic-band (statistical) wavelet the synthetic differs from the exact continuous-time synthetic by 56–69 % (L2). | Band-limited windowed-sinc resampling: error 0.07–0.14 % on real data. | `test_sinc_resampling_preserves_subsample_timing`; `aliasing_check` in every run. |
| M3 | Hyper-parameters (80 settings) chosen by the one-SE rule on the same six folds whose OOF score is reported. | Selection on the reported folds inflates the OOF score. | Nested CV of the legacy configuration gives OOF r = 0.07, not 0.17. | Nested, purged, blocked CV; the LS wavelet is estimated only if ≥ 150 scoreable samples exist. | `test_nested_cv_oof_is_out_of_fold` (validation targets cannot influence their own predictions). |
| M4 | The selected LS wavelet had smooth = 10 (largest value on the grid). | A strong second-difference penalty is a low-pass filter on the wavelet. | The reported "dominant frequency 25 Hz, band 20–31 Hz" is imposed by regularisation; the seismic spectrum is flat 7–78 Hz. | Spectra reported with the selected penalty; no LS wavelet for F02-1 (insufficient data). | Spectrum comparison in the notebook. |
| M5 | Phase (24) × shift (21) scan of a zero-phase wavelet; best (90°, 24 ms) reported; gate counted \|90°\| as "normal polarity". | No null for the *maximum* of 504 trials; 90° is exactly the polarity-ambiguous case; reversed-polarity best (165°, 28 ms, r = 0.174) was statistically identical. | 90° / 24 ms has no physical meaning. Not reproduced by any corrected variant. | Family-wise (scan-max) circular-shift null; polarity only from a single pre-specified hypothesis (zero phase, zero shift) with p ≤ 0.05 and a bootstrap interval excluding zero. | `test_scan_finds_reversed_polarity…`, `test_scan_on_noise_is_not_significant`. |
| M6 | Decision gate. | "Interval velocities plausible" was computed from the checkshot interpolation itself (tautological); no datum check; no borehole check; amplitude/robustness checks with ad-hoc rules. | Gate could not detect C1/C2/M1. | Rebuilt gate (`seisres/welltie/gate.py`): distance to trace, datum, caliper availability, valid fraction of the window, marker–horizon misfit, pre-specified tie, family-wise scan, polarity, nested OOF, fold stability, lateral. Thresholds documented in the config; none relaxed. | Gate table in every run. |

### 2.3 Computational bugs / statistical implementation errors

| ID | Issue | Effect | Fix |
|---|---|---|---|
| B1 | Circular-shift null drew 2000 shifts *with replacement* from ~130 admissible values (and up to n/3 only). | p-values have a false resolution of 1/2001; a statistic above all distinct nulls would be reported as p = 0.0005 instead of ≥ 1/(1+n_shifts). Reported p = 0.108 itself is approximately right. | Exact enumeration of admissible shifts (`admissible_shifts`). |
| B2 | Block bootstrap block = 2 × first lag where ACF < 0.2 = **4 samples**. | Band-limited series stay correlated over a wavelet length; CI too narrow — the CI excluded 0 while p = 0.108. | Block = wavelet length (documented). |
| B3 | Calibration-diagnostics notebook, last cell: `NameError: name 'dt' is not defined`. | Cell fails (diagnostic only). | Not used by the corrected workflow; noted. |
| B4 | Hard-coded external path `/media/…/F3_Demo_2023` for inputs and outputs; outputs written next to raw data. | Not reproducible from the repository; risk of mixing products with raw data. | Inputs staged into `data/f3/` with hashes; outputs to `outputs/well_tie/`. |

### 2.4 Minor improvements

* Statistical wavelet now uses only the tie window (was full trace incl. muted 4–48 ms).
* Reflectivity validity uses a coverage rule (≥ 90 % QC-good interfaces) instead of "≥ 50 % of expected samples".
* Input hashes, environment and configuration are written to the JSON report.

### 2.5 Components verified as correct

* **Units:** RHOB kg/m³ and DT µs/m in the primary LAS (g/cc and µs/ft in the 2006 LAS, converted explicitly); $AI = \rho\cdot10^6/DT$ matches the LAS `AI` curve (median relative error 2.7×10⁻⁶, max 0.26 %).
* **Reflection coefficient** formula and midpoint assignment; coefficients only between adjacent valid samples.
* **Well location:** F02-1 is 3.4 m from trace IL 362 / XL 336 (located independently from SEG-Y CDP coordinates; affine IL/XL→X/Y fit residual 0.05 m).
* **Seismic time axis:** first sample at 4 ms (textual header, delay header and segyio agree), dt = 4 ms, 462 samples, int16.
* **Datum:** checkshot TWT = 0 at MD = 30 m = EKB; SRD = MSL (survey file) → consistent, no shift needed. Wells are vertical (track files): MD = TVD below KB.
* **Design matrix / convolution convention**, purged blocked CV logic, OOF bookkeeping (the legacy OOF predictions were genuinely out-of-fold; only the hyper-parameter selection leaked).

## 3. Open issues that cannot be resolved from the data package

1. **Checkshot provenance.** In all four wells the "checkshot" depths are identical to the formation-marker depths (F02-1: all 25 knots; also the 2006 well-track stations). Interpreted horizons agree with the knots to ≤ 2 ms at FS8 and the Truncation but differ by −9.1 ms (FS7) and −8.0 ms (MFS4) at F02-1, and by up to −31 ms (F03-2) and −54 ms (F06-1, FS7). The two marker sets in the package also disagree (FS7 at 927.28 m vs 942.28 m in OpendTect). The sonic–checkshot drift at F02-1 changes sign (−7 → +39 → +18 ms). These knots may be a marker–time table, not a checkshot survey.
2. **Polarity convention** is not stated in the SEG-Y headers. Data evidence (this audit) indicates reversed polarity at F02-1; the OpendTect project's stored statistical wavelet (`stat_120.wvlt`) also has a negative central peak. Confirm with the processing report.
3. **F03-4 datum:** first TD knot at 34.1 m vs EKB = 30 m in the LAS and track (≈ 5 ms ambiguity).
4. **No caliper** for F03-2, F03-4, F06-1; their density cannot be screened for washout.

## 4. Decisions recorded

| Decision | Rationale |
|---|---|
| Exclude, never repair, bad log intervals (no pseudo-density, no Gardner fill). | Task constraint: no fabricated measurements; repairs would create the reflectivity we are trying to test. |
| Sonic-drift TDR as primary; fixed before comparing tie scores. | Standard checkshot calibration; preserves sonic timing between knots. |
| Sinc resampling as primary. | Exact sub-sample timing for band-limited wavelets (verified). |
| Polarity from a pre-specified hypothesis only. | Avoids circular use of a selected scan maximum. |
| No LS wavelet below 150 scoreable samples. | 21–41 coefficients on fewer correlated samples cannot be validated. |
| Distance gate = 17.7 m (half bin diagonal), not 12.5 m. | The nearest trace of any well is ≤ 17.7 m away; 12.5 m would fail correctly located wells near bin corners. This was a mis-specified rule, corrected before results were assessed. |
