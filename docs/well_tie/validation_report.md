# Validation report — F3 seismic–well tie and wavelet calibration

*Generated from the executed notebook `notebooks/well_tie/F3_F02-1_Synthetic_Seismogram_and_Wavelet_Estimation_FINAL.ipynb` (2026-11-20; Python 3.11.16, NumPy 2.4.6, SciPy 1.17.1, pandas 3.0.6). Machine-readable version: `outputs/well_tie/F02-1/F02_1_validation_report.json`. Every number below is reproduced by re-running the notebook (deterministic seed 42; a repeated run gives an identical summary).*

## 1. Execution and test evidence

| Item | Result |
|---|---|
| Notebook execution (clean kernel, project data only) | 21 / 21 code cells, no errors, 13.5 s |
| Unit tests `tests/test_welltie.py` | 14 passed |
| Full test suite | 266 passed, 4 skipped (GPU) |
| Determinism | two consecutive runs → identical summary; identical to the notebook's JSON report |
| Pre-audit notebook reproduction | all reported metrics reproduced exactly (`outputs/well_tie/legacy_reproduction/`) |

## 2. Original versus corrected metrics (F02-1)

| Metric | Previous FINAL (reproduced) | Corrected |
|---|---:|---:|
| Usable reflectivity | 306 samples, 241–1466 ms (all finite logs, incl. washout) | 154 valid samples, 688–1452 ms (QC-good only) |
| Pooled OOF correlation (LS wavelet) | 0.169 (hyper-parameters selected on the reported folds) | not estimated: 62 scoreable samples < 150 |
| Same, nested CV, legacy inputs | — | 0.074 |
| OOF R² | 0.014 | — |
| Bootstrap 95 % CI | [0.051, 0.321] (block 4 samples) | — |
| Circular-shift p | 0.108 | — |
| In-sample correlation | 0.377 | — (not a validation metric) |
| Pre-specified tie (zero phase, zero shift) | not tested (r = −0.129 with contaminated reflectivity) | **r = −0.309**, exact circular-shift p = 0.037 (53 shifts; min. attainable p = 0.019), 90 % CI [−0.44, −0.10] |
| Best scan phase / shift | 90° / 24 ms, \|r\| = 0.179, no null | 180° / 0 ms, \|r\| = 0.309, family-wise p = 0.54 |
| Polarity | "normal" (90° counted as normal) | **reversed** (AI increase → trough), from the pre-specified test |
| Fold-wavelet similarity | 0.863 | — |
| Wavelet dominant frequency | 25 Hz (imposed by smoothness penalty) | statistical wavelet 58 Hz, −6 dB 23–67 Hz (biased high; seismic spectrum flat ~7–78 Hz) |
| Gate verdict | PRELIMINARY ESTIMATE – 7 failed | **NOT CALIBRATED – 5 failed, 1 unknown** |

### Effect of each correction (ablation)

| Variant | Valid | Scored | r₀₀ | p₀₀ | Best (phase, shift) | Best \|r\| | p family-wise | Bin-vs-exact synthetic error |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| A legacy inputs (no QC, linear TDR, bin-sum) | 307 | 286 | −0.112 | 0.204 | 15°, 20 ms | 0.175 | 0.76 | 0.667 |
| B + log QC | 156 | 131 | −0.194 | 0.078 | 60°, −20 ms | 0.236 | 0.71 | 0.645 |
| C + sonic-drift TDR | 154 | 129 | −0.268 | 0.020 | 135°, 36 ms | 0.334 | 0.02 | 0.694 |
| D + sinc resampling (final) | 154 | 134 | −0.309 | 0.037 | 180°, 0 ms | 0.309 | 0.54 | 0.001 |

The correlation sign is negative in every variant; it becomes significant only after the washout/fill exclusion and the sonic-based TDR. The best scan phase/shift jumps between variants — it is not identifiable from these data.

### Sensitivity to QC thresholds (final configuration otherwise)

| Washout threshold | Coverage | Valid | Scored | r₀₀ | p₀₀ | Polarity |
|---|---|---:|---:|---:|---:|---|
| 2 in | 0.90 | 154 | 134 | −0.309 | 0.037 | reversed |
| 2 in | 0.75 | 161 | 136 | −0.334 | 0.018 | reversed |
| 3 in | 0.90 | 163 | 145 | −0.331 | 0.046 | reversed |
| 3 in | 0.75 | 167 | 146 | −0.366 | 0.015 | reversed |

## 3. Well-log QC (F02-1)

* 9680 samples (48–1500 m, 0.15 m); QC-good 4702 (48.6 %).
* Excluded: RHOB missing 48–262 m; DT straight-line fill 48–305 m (+ 3.9 m at 1469 m); DT constant fill 698–761 m; washout 262–691 m, 783–804 m, 1045 m, 1495–1500 m; RHOB < 1.6 g/cc in 25 intervals within 266–538 m.
* Usable intervals: 691–698, 761–782, 808–1045, 1051–1495 m (with sub-metre interruptions).
* Units and AI identity verified (median relative error 2.7×10⁻⁶).

## 4. Time–depth QC (F02-1)

* Datum: TWT = 0 at MD 30 m = EKB; SRD = MSL → consistent.
* 25 knots, monotonic, no duplicates. Sonic-drift TDR honours all knots; it differs from the linear TDR by ≤ 14.5 ms (≤ 7.6 ms in the usable interval).
* Checkshot − sonic drift (anchored at 553.6 m): −7 ms (683 m) → +39 ms (1069 m) → +18 ms (1285 m); max change between adjacent knots 18 ms. Non-monotonic → sonic and/or knot problems.
* Marker–horizon misfit: FS8 +0.3 ms, Truncation −1.8 ms, MFS4 −8.0 ms, FS7 −9.1 ms (gate ≤ 8 ms → FAIL).
* External TDRs at knots (minus knot time): OpendTect integrated model −17.6 to +28.6 ms (18 knots); `DT_model` (TVDSS + EKB) +2.1 to +30.1 ms (24 knots). Neither is consistent with the knots, confirming that the absolute time–depth relation is uncertain at the ±2-sample level or worse.

## 5. Well-tie diagnostics and wavelet characteristics

* Statistical zero-phase wavelet (25 traces, tie window): peak 58 Hz, −6 dB band 23–67 Hz, centroid 46 Hz. Biased high by the blue reflectivity spectrum; the true wavelet spectrum is not identifiable from this tie.
* Coherence ≥ 0.5 between observed and best-scan synthetic only at 16–23 Hz (coarse; ~130 samples).
* Lateral 5×5: centre trace best \|r\| = 0.309, neighbour median 0.308 (percentile 0.5): no evidence of mis-positioning, and no neighbour ties better.
* Resolution numbers (λ/4 ≈ 9 m at v ≈ 2160 m/s, 58 Hz) use the biased statistical peak frequency and are indicative only.

## 6. Decision gate (F02-1)

| Check | Value | Status |
|---|---|---|
| Well-to-trace distance | 3.4 m | PASS |
| Datum consistency | consistent | PASS |
| Caliper QC available | yes (2006 LAS) | PASS |
| QC-good fraction of tie window | 0.50 (≥ 0.6) | FAIL |
| Max marker–horizon misfit | 9.1 ms (≤ 8) | FAIL |
| Differential drift | 18 ms | INFO |
| Pre-specified \|r\| | 0.31 (≥ 0.5) | FAIL |
| Pre-specified p | 0.037 (≤ 0.05) | PASS |
| Scan best \|r\| | 0.31 (≥ 0.5) | FAIL |
| Scan family-wise p | 0.54 (≤ 0.05) | FAIL |
| Scan bulk shift | 0 ms | PASS |
| Polarity determinable | reversed | PASS |
| LS wavelet | not run (62 < 150) | UNKNOWN |
| Centre vs 5×5 neighbours | 0.5 | PASS |

**Verdict: NOT CALIBRATED.** Exported product: `F02_1_wavelet_provisional.csv` — the statistical zero-phase wavelet with reversed sign, labelled *provisional, uncalibrated*.

## 7. Multi-well results (identical pipeline)

| Well | IL/XL (dist.) | Caliper | Datum | Max marker misfit | Valid fraction | r₀₀ (p) | Best scan (phase, shift, \|r\|, p_FW) | LS nested OOF r | Verdict |
|---|---|---|---|---:|---:|---|---|---:|---|
| F02-1 | 362/336 (3.4 m) | yes | consistent | 9.1 ms | 0.50 | −0.31 (0.037) | 180°, 0 ms, 0.31, 0.54 | not run | NOT CALIBRATED |
| F03-2 | 722/848 (9.6 m) | no | consistent | 31.0 ms | 0.81 | −0.05 (0.39) | 150°, 4 ms, 0.27, 0.004 | 0.03 | NOT CALIBRATED |
| F03-4 | 442/1007 (13.9 m) | no | **inconsistent** (34.1 vs 30 m) | 16.6 ms | 0.66 | +0.005 (0.98) | −90°, 0 ms, 0.36, 0.006 | 0.30 | NOT CALIBRATED |
| F06-1 | 244/387 (6.8 m) | no | consistent | 54.2 ms | 0.64 | +0.05 (0.51) | −165°, 12 ms, 0.48, 0.006 | 0.07 | NOT CALIBRATED |

Statistical-wavelet peaks: 58, 11, 61 and 59 Hz (F03-2's window extends to 1830 ms and its spectrum is dominated by low frequencies). The best-scan phases (180°, 150°, −90°, −165°) are mutually inconsistent and three of four pre-specified ties are not significant: there is no evidence yet for a single survey-wide wavelet phase.

## 8. Remaining limitations

1. Checkshot provenance unknown (knots = marker depths; horizon misfits up to 54 ms).
2. Caliper missing for three wells; their reflectivity may contain washout artefacts.
3. F02-1 usable interval short (~130 scored samples): polarity rests on one pre-specified test (p ≈ 0.04), consistent across thresholds but not strong.
4. Wavelet amplitude spectrum and phase are not identified by any well; no calibrated wavelet exists.
5. SEG-Y polarity convention undocumented.

## 9. Next-stage readiness

* **Multi-well calibration:** the *workflow* is ready (one module, one configuration, all four wells run). The *data* are not: before a field-wide wavelet can be claimed, (i) the origin of the TD tables must be established or real checkshots obtained, (ii) the F03-4 KB/datum discrepancy resolved, (iii) borehole-quality information for F03-2/F03-4/F06-1 found, (iv) marker/horizon equivalences (notably FS7) reviewed.
* **Resolution enhancement:** do not use any wavelet from this stage as calibrated. Treat polarity (reversed, provisional) and the seismic amplitude spectrum as uncertain parameters in synthetic experiments; keep QC-good well reflectivity for *held-out validation*, not as training labels, if the method is to remain self-supervised.
