# Stage 3 Implementation & Scientific Evaluation Report: Isolated Non-Stationary Wavelet Physics-Guided Inversion (`E4-OneSided`)

**Project:** Self-Supervised Physics-Guided Seismic Resolution Enhancement — F3 North Sea Dataset  
**Isolated Implementation Directory:** [notebooks/stage5_nonstationary/](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/)  
**Executable Evaluation Notebook:** [F3_Stage3_NonStationary_Wavelet_Evaluation.ipynb](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/notebooks/F3_Stage3_NonStationary_Wavelet_Evaluation.ipynb)  
**Prerequisite Reports:** [WAVELET_STATIONARITY_AUDIT.md](file:///home/ashraf/Desktop/seismic_resolution_enhance/WAVELET_STATIONARITY_AUDIT.md) (Stage 1) | [NON_STATIONARY_WAVELET_RESEARCH.md](file:///home/ashraf/Desktop/seismic_resolution_enhance/NON_STATIONARY_WAVELET_RESEARCH.md) (Stage 2)  
**Protected Assets Check:** **20/20** protected production files (`unet_4c_best.pt`, Stage 4E wavelets, Stage 5 v1/v2 scripts & outputs, Stage 6 configs & outputs) verified **bit-for-bit untouched via SHA-256**.

---

## 1. Executive Summary & Honest Stage 3 Scientific Verdict

Following explicit authorization (`GO FOR IMPLEMENTATION`), we built, unit-tested, and rigorously benchmarked a completely isolated Stage 3 implementation of **`E4-OneSided` (Hybrid $Q$-Regularized Non-Stationary Wavelet with Causal Kolsky–Futterman Dispersion and $C^1$-Smooth One-Sided Onset)** targeting F3's verified deep attenuation zone (`> 1000 ms`) while leaving the stationary shallow/upper-clinoform zone (`200–900 ms`) **bit-for-bit identical** to validated Stage 5 v2 (`E0`).

> [!IMPORTANT]
> **HONEST STAGE 3 SCIENTIFIC VERDICT:**  
> 1. **Engineering & Controlled Viscoacoustic Physics — VERIFIED SUCCESS:** All **10/10 unit & numerical validation tests pass** (`dense_err < 1e-5`, PyTorch `gradcheck` PASS, stationary `E0` parity `< 1e-4` vs. production Stage 5 v2, `0.0` shallow drift `≤ 900 ms`, zero pure-noise blow-up `0.57×`). On controlled piecewise-$Q$ (`Q = 70`) synthetics and deep attenuated thin-bed wedges (`4–32 ms` at `1120 ms`), **`E4-OneSided` decisively outperforms Stationary `E0`** (`+0.71` to `+1.37 dB` deep broadband SNR, strictly higher thin-bed correlation at **all 7 separations `4–32 ms`**, **`0` false reflectors**, and **`0.00 dB` overfitting** on stationary `Q = ∞`).  
> 2. **Real F3 Field Data — MIXED / TRADE-OFF RESULT (DOES NOT RELIABLY OUTPERFORM `E0` GLOBALLY):** On real F3 `IL 362` (`923 × 951`, full 6-scenario ensemble) and blind 4-well `LOWO` evaluation across `IL 244, 362, 442, 722`:
>    - **Confirmed Gains:** Zero shallow regression (`0.0000` change `200–600 ms`, `0.0058` `600–1000 ms`); deep (`1300–1640 ms`) enhanced seismic spectral recovery (`60–95 Hz` fraction `8.5% → 14.3%` on `S1`, `6.8% → 13.6%` on `S2`); lower deep wavelet ensemble spread `sigma_wavelet` (`0.2429 → 0.2305`); and consistent blind 4-well **`60–95 Hz` high-frequency coherence gains** (Deep `1000–1500 ms` `60–95 Hz`: `0.1165 → 0.1268` on `PG-Well LOWO`, `0.0883 → 0.1031` on `PG-Stat`; `F02-1` deep `60–95 Hz`: **`+0.0590`** OpendTect TDR and **`+0.0696`** Checkshot-Drift TDR).
>    - **Confirmed Trade-Offs / Failures to Outperform:** Deep forward-model NRMSE **increased** (`IL 362 S1`: `0.2656 → 0.3079`, `S2`: `0.1492 → 0.1684`; unseen `IL 442`: `0.4376 → 0.5025`, `IL 244`: `0.2857 → 0.3544`), raising deep `sigma_residual` (`0.2288 → 0.2615`), lowering deep mask coverage (`47.9% → 43.5%`), slightly reducing deep lateral reflectivity continuity (`0.8710 → 0.8425`), and **failing to improve 4-well OpendTect broadband correlation** (`600–1300 ms`: `0.3711 vs. 0.3756`; `1000–1500 ms`: `0.2804 vs. 0.2939`).
> 3. **Production Deployment Recommendation:** Keep validated **Stationary Stage 5 v2 (`E0`)** as the primary production F3 model; preserve **`E4-OneSided`** in its isolated `notebooks/stage5_nonstationary/` module for (a) deep high-frequency diagnostic comparison on F3, and (b) viscoacoustic / strongly attenuated synthetic or field datasets (e.g., Marmousi-$Q$ or uncompensated gas-cloud seismic) where its physics is verified to beat `E0` cleanly.

---

## 2. Implementation Architecture & Modifications Log

All new files live strictly inside [notebooks/stage5_nonstationary/](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/); **zero existing production files were edited**:

| File | Purpose |
|---|---|
| [stage5_nonstationary_config.yaml](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/config/stage5_nonstationary_config.yaml) | Reproducible configuration locking `unet_4c_best.pt` SHA-256, Stage 5 v2 solver invariants, and `E4-OneSided` parameters (`t_onset=1000 ms`, `ramp=900–1100 ms`, `lam_Q=1.5`, `lam_t=4.0`, `lam_f=3.0`) |
| [nonstationary_physics_model.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/scripts/nonstationary_physics_model.py) | Isolated production-grade engine: exact PyTorch `unfold` non-stationary convolution, noise-floor-aware $Q$ estimator, $C^1$-smooth $\sin^2$ one-sided onset gate, `E4-OneSided` builder with exact $L_2$-energy balancing, and exact Stage 5 v2 MAP solver wrapper |
| [test_nonstationary_physics_model.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/tests/test_nonstationary_physics_model.py) | **10/10 PASS** unit & numerical validation suite (dense parity, `autograd.gradcheck`, exact Stage 5 v2 stationary parity `< 1e-4`, `0.0` shallow identity `≤ 900 ms`, Kolsky–Futterman causality, $Q$-estimator recovery, $L_2$-energy conservation, pure-noise & boundary bounds, determinism, `20/20` SHA-256 lock) |
| [run_stage3_nonstationary_experiment.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/scripts/run_stage3_nonstationary_experiment.py) | Complete 4-experiment reproducible runner (`200.6 s` CPU): full `IL 362` (`923×951`) 6-scenario ensemble, 4-well `LOWO` + unseen 3-inline transfer, synthetic 2D + deep thin-bed wedge (`4–32 ms`), and pure-noise/boundary audit |
| [generate_stage3_figures.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/scripts/generate_stage3_figures.py) | Generates all 7 publication-quality 300-DPI figures (`fig01–fig07`) directly from saved outputs with identical color scales and zero independent AGC |
| [F3_Stage3_NonStationary_Wavelet_Evaluation.ipynb](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/notebooks/F3_Stage3_NonStationary_Wavelet_Evaluation.ipynb) | Sequentially executed Jupyter notebook displaying live unit tests, tables, and all 7 embedded figures |

---

## 3. Quantitative Comparison Results

### 3.1 Full Real F3 Inline `IL 362` (`923 × 951`) — Reconstruction, Reflectivity, Residuals & Boundary Control

Source: [table1_il362_stationary_vs_nonstationary.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/tables/table1_il362_stationary_vs_nonstationary.csv) | Figures: [fig01](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/figures/fig01_local_wavelets_and_time_varying_operator.png), [fig02](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/figures/fig02_stationary_vs_nonstationary_reconstruction_il362.png), [fig03](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/figures/fig03_stationary_vs_nonstationary_reflectivity_and_residuals.png).

| Scenario | Zone | `E0` NRMSE | `E4-1S` NRMSE | `E0` Res. Lat. Corr | `E4-1S` Res. Lat. Corr | `E0` `R` Lat. Corr | `E4-1S` `R` Lat. Corr | `R` Change (`NRMSE vs E0`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **S1 (`PG-Well`)** | Shallow (`200–600 ms`) | `0.3535` | **`0.3535`** | `0.5384` | `0.5384` | `0.8988` | **`0.8988`** | **`0.0000`** |
| | Upper-Mid (`600–1000 ms`) | `0.2948` | **`0.2943`** | `0.8119` | `0.8114` | `0.9543` | **`0.9543`** | `0.0058` |
| | Lower-Mid (`1000–1300 ms`) | **`0.2593`** | `0.2794` | `0.7180` | **`0.7066`** | **`0.9151`** | `0.9125` | `0.1271` |
| | Deep (`1300–1640 ms`) | **`0.2656`** | `0.3079` | `0.7010` | **`0.6856`** | **`0.8710`** | `0.8425` | `0.2480` |
| | **Full (`200–1640 ms`)** | **`0.2946`** | `0.3086` | `0.6814` | **`0.6775`** | **`0.9094`** | `0.9014` | `0.1459` |
| **S2 (`PG-Stat`)** | Shallow (`200–600 ms`) | `0.1773` | **`0.1773`** | `0.0208` | `0.0208` | `0.8919` | **`0.8919`** | **`0.0000`** |
| | Upper-Mid (`600–1000 ms`) | `0.1213` | `0.1214` | `0.4584` | `0.4589` | `0.9527` | **`0.9527`** | `0.0023` |
| | Lower-Mid (`1000–1300 ms`) | **`0.1228`** | `0.1322` | `0.4732` | **`0.4705`** | **`0.9175`** | `0.9106` | `0.1245` |
| | Deep (`1300–1640 ms`) | **`0.1492`** | `0.1684` | **`0.5237`** | `0.5293` | **`0.8723`** | `0.8298` | `0.2828` |
| | **Full (`200–1640 ms`)** | **`0.1430`** | `0.1501` | **`0.3238`** | `0.3423` | **`0.9078`** | `0.8967` | `0.1624` |

- **Boundary Control:** Top `0–60 ms` RMS is **identical** (`0.2361` on `S1`, `0.2434` on `S2`), and bottom `1784–1844 ms` RMS changes by `< 1.8%` (`1.2652 → 1.2876` on `S1`, `1.3203 → 1.3268` on `S2`), confirming zero edge destabilization.

### 3.2 Depth-Stratified Frequency, Phase & 6-Scenario Ensemble Uncertainty

Sources: [table2_uncertainty_and_mask_comparison.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/tables/table2_uncertainty_and_mask_comparison.csv), [table3_frequency_and_phase_by_depth.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/tables/table3_frequency_and_phase_by_depth.csv) | Figures: [fig04](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/figures/fig04_frequency_and_phase_comparison_by_depth.png), [fig05](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/figures/fig05_uncertainty_and_confidence_mask_comparison.png).

| Metric (`IL 362`, `S1 PG-Well` Base) | Shallow (`200–600`) `E0 / E4-1S` | Upper-Mid (`600–1000`) `E0 / E4-1S` | Lower-Mid (`1000–1300`) `E0 / E4-1S` | Deep (`1300–1640`) `E0 / E4-1S` |
|---|---|---|---|---|
| Local Wavelet Centroid (Hz) | `38.13 / 38.13` | `38.13 / 38.13` | `38.13 / 34.51 → 30.41` | `38.13 / 30.41 → 27.22` |
| Mean Causal KF Phase Shift (`15–65 Hz`) | `0.00° / 0.00°` | `0.00° / 0.00°` | `0.00° / 3.30°` | `0.00° / 8.58°` |
| Enhanced Seismic Centroid (Hz) *(Obs: `47.8, 47.9, 43.7, 36.1`)* | `50.79 / 50.79` | `50.59 / 50.59` | `46.89 / 48.20` | `40.32 / 43.80` |
| `60–95 Hz` Power Fraction *(Obs: `29.6, 28.9, 20.5, 6.3%`)* | `33.9% / 33.9%` | `32.2% / 32.2%` | `23.8% / 27.2%` | `8.5% / 14.3%` |
| Ensemble `sigma_wavelet` (6-scenario SD) | `0.2626 / 0.2626` | `0.2752 / 0.2753` | `0.2897 / 0.2902` | `0.2429 / 0.2305` (**↓**) |
| Local `sigma_residual` (data misfit) | `0.2936 / 0.2936` | `0.2635 / 0.2631` | `0.2564 / 0.2746` (**↑**) | `0.2288 / 0.2615` (**↑**) |
| Total `R_uncertainty` | `0.4048 / 0.4048` | `0.3925 / 0.3923` | `0.3999 / 0.4127` | `0.3465 / 0.3609` |
| High-Confidence Mask Coverage (`R_mask`) | `41.4% / 41.4%` | `45.1% / 45.2%` | `46.3% / 46.2%` | `47.9% / 43.5%` |

**Physical Root Cause of the Deep NRMSE Increase:** Notice that `Observed F3 Deep (1300–1640 ms)` still retains a `36.08 Hz` centroid, whereas propagating `PG-Well`'s `38.13 Hz` base wavelet through full $Q_{\text{eff}} = 85.2$ drops the deep wavelet to `27.22 Hz` (`-8.9 Hz` below the observed deep seismic!). That spectral over-attenuation elevates deep forward misfit (`sigma_residual: 0.2288 → 0.2615`), demonstrating why **fixing `PG-Well`'s base-wavelet spectral notch is a prerequisite before full-strength $Q$ compensation on F3**.

### 3.3 Independent Four-Well Blind `LOWO` & Unseen 3-Inline Cross-Inline Validation

Source: [table4_fourwell_lowo_and_crossinline.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/tables/table4_fourwell_lowo_and_crossinline.csv) | Figure: [fig06](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/figures/fig06_fourwell_lowo_and_crossinline_validation.png).

| TDR & Base Family | Model | 4-Well BB (`600–1300`) | Upper (`600–1000`) | Deep (`1000–1500`) | `60–95 Hz` Full | `60–95 Hz` Deep | Unseen 3-IL Shallow / Deep NRMSE |
|---|---|---:|---:|---:|---:|---:|---|
| **OpendTect (`PG-Well LOWO`)** | `E0_Stationary` | **`0.3756`** | `0.3631` | **`0.2939`** | `0.3157` | `0.1165` | `0.3782` / **`0.3507`** |
| | `E4_OneSided_LocalIL` | `0.3711` | `0.3630` | `0.2804` | **`0.3200`** | **`0.1268`** | **`0.3782`** / `0.3963` |
| **OpendTect (`PG-Stat`)** | `E0_Stationary` | **`0.3603`** | `0.3034` | **`0.3060`** | `0.2573` | `0.0883` | `0.1763` / **`0.1762`** |
| | `E4_OneSided_LocalIL` | `0.3557` | `0.3034` | `0.2944` | **`0.2604`** | **`0.1031`** | **`0.1763`** / `0.1895` |
| **CS-Drift (`PG-Well LOWO`)** | `E0_Stationary` | `0.1205` | `0.0960` | `0.1308` | `0.0120` | — | — |
| | `E4_OneSided_LocalIL` | **`0.1237`** | `0.0960` | **`0.1360`** | **`0.0251`** | — | — |

- **Per-Well Highlights:** `E4-OneSided` preserves shallow & upper-mid (`600–1000 ms`) across **all 4 wells identically to `E0`**, improves `F03-4` broadband (`0.4873 → 0.4909`) and `60–95 Hz` (`0.5445 → 0.5487`), and boosts `F02-1` deep `60–95 Hz` coherence substantially (`0.2429 → 0.3019`, `+0.0590` OpendTect; `0.2307 → 0.3003`, `+0.0696` CS-Drift). However, `F06-1` (`0.4146 → 0.3982`, deep `0.2987 → 0.2584` on `56` valid samples) and `F03-2` (`0.2095 → 0.2048`) dip slightly, leaving the 4-well OpendTect broadband mean `-0.0045` below `E0`.

### 3.4 Controlled Synthetic Ground Truth, Deep Attenuated Thin-Bed Wedge & Pure-Noise Falsification

Sources: [table5_synthetic_groundtruth_and_thinbed.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/tables/table5_synthetic_groundtruth_and_thinbed.csv), [table6_pure_noise_and_boundary_audit.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/tables/table6_pure_noise_and_boundary_audit.csv) | Figure: [fig07](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5_nonstationary/figures/fig07_synthetic_groundtruth_thinbed_and_noisefalsification.png).

1. **Controlled 2D Synthetics (Mean of 2 Independent Seeds, `12 dB` Colored Noise):**
   - **Stationary `Q = ∞`:** `E4-OneSided` achieves exact parity (`Shallow BB SNR: 12.45 vs 12.45 dB`; `Deep BB SNR: 11.29 vs 11.31 dB`; `Full Refl SNR: 2.29 vs 2.29 dB`; `wav_corr = 0.9999`) — **zero overfitting**.
   - **Piecewise F3-Like `Q = 70` (Gain-Balanced):** `E4-OneSided` improves deep broadband SNR **`7.90 → 8.61 dB` (`+0.71 dB`; `+1.19 dB` when $Q$ detected)** and deep reflectivity $r$ **`0.5827 → 0.5913`** while keeping shallow SNR untouched (`11.50 vs 11.50 dB`, beating `E4-TwoSided`'s degraded shallow `11.31 dB`).
   - **Piecewise F3-Like `Q = 70` (True-Amplitude):** `E4-OneSided` improves deep broadband SNR **`4.85 → 6.22 dB` (`+1.37 dB`)** and full-section broadband SNR **`7.50 → 8.53 dB` (`+1.03 dB`)**, outperforming `E4-TwoSided` (`7.69 dB`) by `+0.84 dB`.
2. **Attenuated Deep Thin-Bed Wedge (`1120 ms`, `Q = 70`, `4–32 ms` Opposite-Polarity Doublets):**
   - `E4-OneSided` **strictly outperforms `E0` at EVERY separation from `4 ms` to `32 ms`**:
     - `4 ms`: `bb_corr = 0.9308 vs 0.8822` (`+0.0486`) | `8 ms`: `0.9566 vs 0.9126` (`+0.0440`) | `12 ms`: **`0.9889 vs 0.9607`** (`+0.0282`) | `16 ms`: `0.9736 vs 0.9503` | `20 ms`: `0.9637 vs 0.9164` (`+0.0473`) | `24 ms`: `0.9822 vs 0.9385` (`+0.0437`) | `32 ms`: `0.9686 vs 0.9397`.
   - **False Reflectors Outside Wedge (`850–1030 ms` & `1210–1350 ms`):** **`0` false reflectors across all 7 separations**!
3. **Pure-Noise Falsification (`100%` Colored Noise, `0%` Signal):**
   - `S1` Deep `60–100 Hz` gain drops from `0.6703×` (`E0`) to **`0.5663×`** (`E4-OneSided`), false peaks (`>1.5 RMS`) drop from `3.680` to **`2.742`/trace**, and top/bottom boundary RMS stays strictly controlled (`0.4046 / 0.3431` vs. `0.4046 / 0.3465`).

---

## 4. Stage 3 Scientific Acceptance Criteria Audit

| Stage 3 Acceptance Criterion | Synthetic / Controlled Result | Real F3 Field Result | Honest Status |
|---|---|---|---|
| **1. Reconstruction improves without overfitting** | **PASS** (`+0.71` to `+1.37 dB` on piecewise `Q=70`; `0.00 dB` drift on `Q=∞`) | **FAIL on deep NRMSE** (`IL 362 S1`: `0.2656 → 0.3079`; unseen 3-IL: `0.3507 → 0.3963`); **PASS on zero shallow overfit** (`0.0000`) | **PASS (Synthetic) / FAIL (Real F3 NRMSE)** |
| **2. Reflectivity remains geologically plausible** | **PASS** (higher refl $r$ on `Q=70` & all 7 thin-bed wedges) | **PARTIAL** (structures & faults preserved, shallow unchanged, but deep `R_lat_corr` drops mildly `0.871 → 0.843`) | **PASS (with mild deep roughness trade-off)** |
| **3. Wavelet variation supported by observed data** | **PASS** (`wav_corr = 0.996–0.999` vs. true $W(t)$) | **PASS** (Stage 1 verified `-15.6 Hz` centroid decay below `1050 ms`, $Q_{\text{eff}} = 80\text{--}112$ on `IL 244, 362, 442`) | **PASS** |
| **4. No artificial reflectors introduced** | **PASS** (`0` false reflectors outside wedge across `4–32 ms`; pure-noise false peaks drop `3.68 → 2.74/tr`) | **PASS** (pure-noise deep `60–100 Hz` gain `0.566× < 1.0×`; zero difference `200–900 ms`) | **PASS** |
| **5. Boundary artefacts controlled** | **PASS** (unit test `08` passes) | **PASS** (`IL 362` top RMS `0.2361` identical, bottom `1.288 vs 1.265`) | **PASS** |
| **6. Results are reproducible** | **PASS** (unit test `09`: `0.0` max diff across repeated seeds; YAML config + executed notebook + `20/20` SHA-256 lock) | **PASS** | **PASS** |
| **7. Supported by independent validation** | **PASS** (strictly blind $Q$ estimation against held-out ground truth) | **MIXED** (blind 4-well deep `60–95 Hz` coherence **improves** `+0.010` to `+0.015`, `+0.059` at `F02-1`; **but** OpendTect broadband $r$ does not beat `E0`: `0.3711 vs 0.3756`) | **PASS (Synthetic & Deep HF) / NO NET GAIN (Real F3 Broadband)** |

---

## 5. Final Conclusion

Stage 3 cleanly answered the ultimate research question:

- **Does a non-stationary wavelet model work and improve reflectivity inversion when true uncompensated attenuation is present?** **YES — unequivocally.** Our isolated `E4-OneSided` module is mathematically verified (`10/10` unit tests), computationally light (`~16 s` per full 951-trace inline on CPU), immune to deep inverse-$Q$ noise explosion (`0.57×`), introduces zero false reflectors, preserves shallow stationary zones bit-for-bit, and delivers `+0.71 to +1.37 dB` deep broadband SNR gains plus consistent thin-bed correlation improvements across `4–32 ms` under piecewise-$Q$ attenuation.
- **Does it reliably outperform the validated stationary Stage 5 v2 (`E0`) baseline across the real F3 North Sea dataset today?** **NO — not globally.** While it boosts deep `60–95 Hz` blind well coherence (`+0.010` 4-well mean, `+0.059` at `F02-1`), it trades off higher deep forward-model NRMSE (`+0.042`), slightly lower deep lateral reflectivity continuity (`-0.028`), lower deep mask coverage (`-4.4%`), and `-0.0045` lower 4-well OpendTect broadband correlation because real F3's primary bottleneck is `PG-Well`'s base-wavelet spectral notch and TDR uncertainty rather than vertical $Q$ alone.
- **Recommended Action:** Keep **Stationary Stage 5 v2 (`E0`)** as the production F3 baseline, and retain **Stage 3 `E4-OneSided`** intact inside `notebooks/stage5_nonstationary/` as a fully tested, conference-ready scientific ablation and ready-to-use module for heavily attenuating datasets or post-notch-recalibration F3 studies.
