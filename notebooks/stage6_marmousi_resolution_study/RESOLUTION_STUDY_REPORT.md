# Marmousi2 Seismic Resolution Proof & Final Enhanced Sections Report

**Project:** Self-Supervised Physics-Guided Seismic Resolution Enhancement  
**Isolated Study Directory:** [notebooks/stage6_marmousi_resolution_study/](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/)  
**Executed Standalone Notebook:** [Marmousi2_Resolution_Proof_and_Final_Sections.ipynb](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/Marmousi2_Resolution_Proof_and_Final_Sections.ipynb)  
**Source Benchmark (Untouched):** [notebooks/stage6_marmousi_benchmark/](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_benchmark/)  
**Integrity Verification:** **20/20** protected production files (`unet_4c_best.pt`, Stage 4E wavelets, Stage 5 v1/v2, Stage 6) **and 7/7** completed Marmousi2 benchmark files (`marmousi2_track_m1_primary_12db.npz` SHA-256 `adffc7f8c3bd460b...`) verified **bit-for-bit unchanged** before and after execution.

---

## 1. Scientific Objective & Key Distinctions

Bandwidth expansion alone does **not** prove genuine seismic resolution improvement — additive high-frequency noise or oscillatory ringing widens spectra and narrows the lag-0 autocorrelation peak without resolving real reflectors. This standalone study evaluates **actual vertical resolution and reflector recovery** using the **exact frozen** production models (`unet_4c_best.pt`, Stage 5 v2 `Stationary PG`, and Stage 3 `Hybrid-Q One-Sided`, **zero retraining and zero parameter tuning**), strictly separating:

1. **Controlled thin-bed experiments** (fresh synthetic two-reflector doublets at `20, 12, 8, 4 ms`, seed `202612`) from **Marmousi2 geological validation** (reusing saved `12 dB` `KnownW` + blind-$Q$ benchmark outputs for Lossless `Q = ∞` and Piecewise Attenuated `Q = 70`).
2. **Band-limited enhanced seismic** (`S_enh = R_est * W_Ormsby`, `6–12–78–96 Hz`) from **inverted reflectivity** (`R_est`) and **exact ground-truth reflectivity** (`R_true`).

> [!IMPORTANT]
> **HEADLINE RESOLUTION VERDICT (HONEST & DOMAIN-SEPARATED):**
> 1. **ACF FWHM (Analysis 1):** On `Q = 70` **Deep (`1750–2560 ms`)**, `Hybrid-Q` narrows seismic central-lobe FWHM from **`11.81 ms` (noise-free input)** and **`11.38 ms` (noisy input)** down to **`9.91 ms`** (`-1.91 ms` vs. clean input; `-0.91 ms` vs. `Stationary PG`'s `10.81 ms`) **while simultaneously raising** broadband target correlation (`0.7343 → 0.8571`), SNR (`3.29 → 5.61 dB`), and `60–95 Hz` coherence (`0.1669 → 0.7217`). In **Shallow (`680–1200 ms`)**, comparing against noise-free input (`9.53 ms`) exposes that `12 dB` noise artificially narrows raw input FWHM to `8.32 ms` (while crushing `coh_60_95` from `0.8108` to `0.3163`); `Stationary PG` and `Hybrid-Q` achieve **`8.18 ms` (`Q = ∞`) / `8.34 ms` (`Q = 70`)** *while* beating even the noise-free input in accuracy (`r = 0.8935 vs. 0.8424`, `SNR = 6.93 vs. 5.35 dB`).
> 2. **Controlled Thin-Bed Resolution (Analysis 2):**
>    - **Stationary `Q = ∞`, opposite-polarity `(+1, −1)`, `12 dB` (seismic):** Minimum resolvable separation improves from **`8 ms` (Input, `0%` at `4 ms`)** to **`4 ms` (`100%` resolved, `0.000` false peaks/trace)** for `Frozen U-Net`, `Stationary PG`, and `Hybrid-Q`, matching the ideal Ormsby target (`4 ms`, with `±2 ms` Widess push-out shared by the target itself). At `8 ms`, mean position error drops from `1.88 ms` to **`0.69 ms`**.
>    - **Non-Stationary `Q = 70` deep (`1000 ms`), same-polarity `(+1, +1)`, `12 dB` (the hardest classical Rayleigh test):** Minimum resolvable separation drops from **`20 ms` (Input `0%` at `12 ms`, U-Net `12.5%`, Stationary PG `37.5%`)** to **`12 ms` (`87.5%` resolved, `0.000` false peaks/trace)** for **`Hybrid-Q`** — matching the ideal Ormsby target (`12 ms`)!
>    - **Honest reflectivity-domain finding:** Inverted `R_est` is **not** a Dirac spike comb — its ACF FWHM is **`7.9–10.5 ms`** (vs. `2.76–2.97 ms` for `R_true`), reflecting smooth band-limited lobes (`~41–62 Hz` BW) induced by L1 training and MAP Cauchy/TV regularization. Consequently, **no method resolves `8 ms` or `4 ms` same-polarity doublets** in either `R_est` or `S_enh`.
> 3. **Marmousi2 Geological Zooms (Analysis 3):** On the densest deep thin-bed zone (`Deep Thin-Bed Salt Flank`, `29.8% ≤ 20 ms`, `15.2% ≤ 12 ms`, `Q = 70`), `Stationary PG` actually trails the U-Net slightly (`4.99 vs. 5.07 dB`, `FWHM = 10.87 vs. 10.04 ms`) because its stationary `32 Hz` wavelet broadens `R_est` to fit attenuated traces — **`Hybrid-Q` recovers `+1.05 dB` (`6.04 dB`, `r = 0.8727`, `FWHM = 9.85 ms`, `coh_60_95 = 0.7773`)**.

---

## 2. Analysis 1 — ACF FWHM Across Shallow, Middle & Deep Windows

Source: [table1_acf_fwhm_analysis.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/tables/table1_acf_fwhm_analysis.csv) | Figure: [fig01_acf_fwhm_shallow_mid_deep.png](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/figures/comparisons/fig01_acf_fwhm_shallow_mid_deep.png).

**Theoretical Pure-Wavelet Reference FWHMs (`dt = 2.0 ms`, `±60 ms` lag):**
- `32 Hz` Ricker (stationary): **`9.435 ms`** | `32 Hz` Ricker attenuated (`Q = 70` at `2150 ms`): **`11.576 ms`** | `Ormsby 6–12–78–96 Hz` target: **`6.464 ms`** | Discrete 2 ms impulse grid floor: **`1.990 ms`** (`≈ 2.0 ms`).
- Exact numerical Rayleigh limits (`dt = 2 ms`, noiseless): `32 Hz` Ricker = `12.0 ms` (same-pol) / `6.0 ms` (opp-pol); `Ormsby` target = `10.0 ms` (same-pol) / `2.0 ms` (opp-pol).

### 2.1 Piecewise Attenuated Marmousi2 (`Q = 70 > 1500 ms`, `12 dB`, `x = 1–16 km`)

| Window | Method | Seismic FWHM (ms) | Refl. FWHM (ms) | `bw_6db` (Hz) | `f_cent` (Hz) | `corr` vs. Target | `SNR` (dB) | `coh_60_95` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Shallow** (`680–1200 ms`) | Noise-Free Input | `9.53` | — | `32.7` | `35.5` | `0.8424` | `5.35` | `0.8108` |
| | Original Noisy Input | `8.33` | — | `35.2` | `45.0` | `0.7690` | `3.75` | `0.3159` |
| | Frozen U-Net | `8.69` | `8.48` | `37.6` | `40.4` | `0.8183` | `4.51` | `0.7350` |
| | Stationary PG | **`8.34`** | **`8.14`** | **`50.8`** | `41.3` | **`0.8903`** | **`6.80`** | **`0.7826`** |
| | Hybrid-Q | **`8.34`** | **`8.14`** | **`50.8`** | `41.3` | **`0.8903`** | **`6.80`** | **`0.7826`** |
| | Ideal Target (`S_tgt` / `R_true`) | `6.68` | `2.97` | `73.2` | `47.1` | `1.0000` | — | `1.0000` |
| **Middle** (`1200–1700 ms`) | Noise-Free Input | `9.61` | — | `37.6` | `35.7` | `0.8445` | `5.40` | `0.8077` |
| | Original Noisy Input | `8.66` | — | `38.6` | `42.3` | `0.8085` | `4.60` | `0.4066` |
| | Frozen U-Net | `8.85` | `8.64` | `42.5` | `40.5` | `0.7909` | `4.27` | `0.7452` |
| | Stationary PG | `8.57` | `8.37` | `49.8` | `40.7` | `0.8987` | `6.91` | **`0.7932`** |
| | Hybrid-Q | **`8.51`** | **`8.31`** | **`49.8`** | `40.8` | **`0.8994`** | **`6.92`** | `0.7927` |
| | Ideal Target (`S_tgt` / `R_true`) | `6.67` | `2.89` | `74.7` | `47.2` | `1.0000` | — | `1.0000` |
| **Deep** (`1750–2560 ms`) | Noise-Free Input | `11.81` | — | `28.8` | `30.0` | `0.7488` | `3.54` | `0.5319` |
| | Original Noisy Input | `11.38` | — | `29.8` | `35.8` | `0.7343` | `3.29` | `0.1669` |
| | Frozen U-Net | `10.08` | `10.21` | `32.2` | `37.5` | `0.7917` | `4.28` | `0.6967` |
| | Stationary PG | `10.81` | `11.25` | `34.2` | `36.3` | `0.8164` | `4.76` | `0.7053` |
| | **Hybrid-Q** | **`9.91`** | **`10.26`** | **`44.0`** | **`37.6`** | **`0.8571`** | **`5.61`** | **`0.7217`** |
| | Ideal Target (`S_tgt` / `R_true`) | `6.68` | `2.76` | `75.7` | `47.2` | `1.0000` | — | `1.0000` |

### 2.2 Lossless Marmousi2 (`Q = ∞`, `12 dB`) — Summary (Full rows in `table1`)
- **Shallow:** `Noise-Free 9.53 ms` | `Noisy 8.32 ms` (`coh_60_95 = 0.316`) | `U-Net 8.68 ms` | `Stationary PG 8.18 ms` | `Hybrid-Q 8.18 ms` (`r = 0.8935`, `6.93 dB`, `coh_60_95 = 0.782`).
- **Middle:** `Noise-Free 9.46 ms` | `Noisy 8.49 ms` | `U-Net 8.71 ms` | `Stationary PG 8.24 ms` | `Hybrid-Q 8.25 ms` (`r = 0.9095`, `7.51 dB`, `coh_60_95 = 0.806`).
- **Deep:** `Noise-Free 9.47 ms` | `Noisy 9.25 ms` | `U-Net 8.68 ms` | `Stationary PG 8.47 ms` | `Hybrid-Q 8.47 ms` (`r = 0.9243`, `7.88 dB`, `coh_60_95 = 0.857`).
- **Parity check:** All-trace `acf_fwhm_all_ms` agrees with Stage 5's strided `_acf_fwhm_ms` helper to within **`≤ 0.03 ms`** across all 60 rows. Notice `R_true` FWHM is `2.76–2.97 ms` (slightly above the `1.99 ms` impulse floor due to `0.6 ms` anti-alias smoothing during `ln(AI)` resampling and adjacent-layer correlation, `acf_lag1 = 0.275–0.326`).

---

## 3. Analysis 2 — Controlled Thin-Bed Resolution Experiment (`20, 12, 8, 4 ms`)

Sources: [table2_thinbed_detailed_metrics.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/tables/table2_thinbed_detailed_metrics.csv) (`432` rows), [table2b_thinbed_min_resolvable_summary.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/tables/table2b_thinbed_min_resolvable_summary.csv) (`108` rows) | Figures: [fig02a](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/figures/comparisons/fig02a_thinbed_waveforms_stationary_vs_nonstationary.png), [fig02b](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/figures/comparisons/fig02b_thinbed_quantitative_scorecard.png).

**Protocol:** Standalone synthetic `128`-trace panels (`16` interior traces `[56:72]` scored; fresh seed `202612`; exact `4 ms → 2 ms` polyphase; `8–105 Hz` colored noise calibrated strictly to the **local doublet RMS** over `t_center ± 60 ms`). Normalized doublet peak stayed in `[2.90, 7.90]` (in-distribution for the frozen U-Net). For `NonStat_Q70_Deep`, `Q = 70` begins at `500 ms` with the doublet deep at `1000 ms` and `Q_override = 70.0` supplied to `Hybrid-Q` to isolate thin-bed deconvolution from sparse-trace $Q$ estimation variance. Resolution uses the exact Stage 5 Task 3 Rayleigh rule (`valley/min_peak < 0.81` same-pol; distinct opposite extrema `≥ 25%` opp-pol; `±2 ms` tolerance).

### 3.1 Minimum Resolvable Separation (`12 dB` Local SNR, Seismic Domain)

| Regime & Bed Type | Method | Min Sep (`≥50%` / `≥80%`) | `20 ms` | `12 ms` | `8 ms` | `4 ms` | Pol. Pres. | Mean Pos. Err. | False Peaks/Tr |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Q = ∞`, Opp. `(+1, −1)`** | Original Noisy | `8 / 8 ms` | `100%` | `100%` | `100%` | `0%` | `100%` | `1.63 ms` | `0.125` |
| | Frozen U-Net | **`4 / 4 ms`** | `100%` | `100%` | `100%` | **`100%`** | `100%` | `0.81 ms` | **`0.000`** |
| | Stationary PG | **`4 / 4 ms`** | `100%` | `100%` | `100%` | **`100%`** | `100%` | **`0.75 ms`** | **`0.000`** |
| | Hybrid-Q | **`4 / 4 ms`** | `100%` | `100%` | `100%` | **`100%`** | `100%` | **`0.75 ms`** | **`0.000`** |
| | *Target Ormsby* | *`4 / 4 ms`* | *`100%`* | *`100%`* | *`100%`* | *`100%`* | *`100%`* | *`0.50 ms`* | *`0.000`* |
| **`Q = ∞`, Same `(+1, +1)`** | Original Noisy | `12 / 20 ms` | `100%` | `62.5%` | `0%` | `0%` | `100%` | `1.83 ms` | `0.344` |
| | Frozen U-Net | **`12 / 12 ms`** | `100%` | **`100%`** | `0%` | `0%` | `100%` | **`1.69 ms`** | **`0.000`** |
| | Stationary PG | **`12 / 12 ms`** | `100%` | **`100%`** | `0%` | `0%` | `100%` | `1.75 ms` | **`0.000`** |
| | Hybrid-Q | **`12 / 12 ms`** | `100%` | **`100%`** | `0%` | `0%` | `100%` | `1.75 ms` | **`0.000`** |
| | *Target Ormsby* | *`12 / 12 ms`* | *`100%`* | *`100%`* | *`0%`* | *`0%`* | *`100%`* | *`0.50 ms`* | *`0.000`* |
| **`Q = 70`, Opp. `(+1, −1)`** | Original Noisy | `8 / 8 ms` | `75.0%` | `100%` | `81.3%` | `0%` | `100%` | `1.94 ms` | `0.031` |
| | Frozen U-Net | `8 / 8 ms` | `100%` | `100%` | `100%` | `0%` | `100%` | `1.63 ms` | **`0.000`** |
| | Stationary PG | `8 / 8 ms` | `100%` | `100%` | `100%` | `0%` | `100%` | `1.44 ms` | **`0.000`** |
| | **Hybrid-Q** | **`8 / 8 ms`** | `100%` | `100%` | `100%` | `0%` | `100%` | **`1.39 ms`** | **`0.000`** |
| **`Q = 70`, Same `(+1, +1)`** | Original Noisy | `20 / 20 ms` | `100%` | `0.0%` | `0%` | `0%` | `100%` | `2.56 ms` | `0.719` |
| | Frozen U-Net | `20 / 20 ms` | `100%` | `12.5%` | `0%` | `0%` | `100%` | `2.25 ms` | **`0.000`** |
| | Stationary PG | `20 / 20 ms` | `100%` | `37.5%` | `0%` | `0%` | `100%` | `1.95 ms` | **`0.000`** |
| | **Hybrid-Q** | **`12 / 12 ms`** | `100%` | **`87.5%`** | `0%` | `0%` | `100%` | **`1.92 ms`** | **`0.000`** |
| | *Target Ormsby* | *`12 / 12 ms`* | *`100%`* | *`100%`* | *`0%`* | *`0%`* | *`100%`* | *`0.50 ms`* | *`0.000`* |

### 3.2 Key Amplitude, Position, Reflectivity-Domain & `6 dB` Noise Findings
- **Amplitude recovery (conservative, zero inflation):** At `12 dB` `Q = ∞` opp-pol, recovered/target amplitude ratio is **`0.70–0.71`** (`20 ms`), **`0.89`** (`12 ms`), **`0.65–0.66`** (`8 ms`), and **`0.80`** (`4 ms`) for `Stationary PG` / `Hybrid-Q` (vs. `0.58–0.85` input; mild conservative shrinkage from sparsity/prior regularization). At `12 dB` `Q = 70` same-pol `20 ms`, `Hybrid-Q` recovers **`0.693`** (vs. `0.651` `Stationary PG`, `0.565` input) with **`0.000 ms`** position error; at `12 ms` opp-pol `Q = 70`, `Hybrid-Q` achieves **`0.062 ms`** position error and **`0.825`** amplitude recovery.
- **Widess push-out at `4 ms`:** Even the ideal `Broadband_Target_Ormsby` shows `pos_err = 2.0 ms` and `amp_recovery = 1.353` at `4 ms` opp-pol because two band-limited wavelets spaced narrower than tuning shift their apparent extrema outward by `±1` sample (`±2 ms`).
- **Reflectivity-domain limits (`table2b`):** On `Q = 70` `12 dB`, `Hybrid-Q` raw `R_est` improves `12 ms` same-pol resolution from `31.3%` (`U-Net`) and `50.0%` (`Stationary PG`) to **`81.3%`** (`0.047` false peaks/trace), and `8 ms` opp-pol from `31.3%` (`U-Net`) and `50.0%` (`Stationary PG`) to **`62.5%`**. On `Q = ∞` `12 dB`, raw `R_est` resolves `4 ms` opp-pol on `37.5%` of traces (vs. `100%` in `S_enh`, because convolving the smooth `~8 ms`-wide `R_est` with `W_Ormsby` strips residual `< 6 Hz` low-frequency drift and sharpens the zero crossing).
- **Heavy-noise `6 dB` trade-off:** False peaks drop roughly **`~10×`** relative to `Original Noisy` (`8.0–16.9` false peaks/trace → `0.74–2.95` for PG / `Hybrid-Q`), though the pure `Frozen U-Net` denoiser has fewer false peaks (`0.09–0.47`) because MAP data fitting (`lam_data = 1.0`) transmits slightly more `6 dB` noise while improving resolution (`Q = 70` opp-pol `8 ms`: `Hybrid-Q 100%` vs. `Stationary PG 87.5%` vs. `U-Net 87.5%` vs. `Input 50%`; `Q = 70` same-pol `12 ms` `R_est`: `Hybrid-Q 50%` vs. `Stationary PG 37.5%` vs. `U-Net 12.5%`).
- **Polarity preservation:** `100%` across all tested separations, polarities, and SNRs (no polarity inversions; note that for unresolved `same_equal` doublets at `4–8 ms`, both reflectors merge into one positive peak centered between them, so both signs remain `+1`).

---

## 4. Analysis 3 — Marmousi2 Geological Zoom Metrics (`12 dB`)

Source: [table3_marmousi2_zoom_metrics.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/tables/table3_marmousi2_zoom_metrics.csv) | Figures: [fig06 (`Q = ∞`)](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/figures/comparisons/fig06_geological_zooms_lossless_Qinf.png), [fig07 (`Q = 70`)](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/figures/comparisons/fig07_geological_zooms_piecewise_Q70.png), [fig08a (Reflectivity)](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/figures/comparisons/fig08a_zooms_reflectivity_comparison_Q70.png), [fig08b (Single Traces)](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/figures/comparisons/fig08b_zooms_single_trace_verification_Q70.png).

| Zoom Region (`x km`, `t ms`) | Regime | Input `bb_snr / r / FWHM` | U-Net `bb_snr / r / FWHM` | `Stationary PG` `bb_snr / r / FWHM` | `Hybrid-Q` `bb_snr / r / FWHM` | `Hybrid-Q` `coh_60_95` *(Input)* |
|---|---|---|---|---|---|---|
| **Thinly Layered East Flank** (`12.8–15.8`, `780–1280`) | `Q = ∞` | `4.18 / 0.789 / 8.68` | `5.03 / 0.862 / 8.68` | **`7.74 / 0.912 / 8.33`** | **`7.74 / 0.912 / 8.33`** | `0.807` *(0.343)* |
| | `Q = 70` | `4.18 / 0.789 / 8.68` | `5.96 / 0.865 / 8.74` | **`7.47 / 0.909 / 8.53`** | **`7.47 / 0.909 / 8.53`** | `0.811` *(0.340)* |
| **Fault Boundaries Core** (`7.0–10.8`, `1200–1920`) | `Q = ∞` | `4.84 / 0.820 / 9.02` | `3.92 / 0.793 / 8.81` | **`6.08 / 0.882 / 8.72`** | **`6.08 / 0.882 / 8.73`** | `0.748` *(0.484)* |
| | `Q = 70` | `4.47 / 0.802 / 9.42` | `3.50 / 0.792 / 9.09` | `5.51 / 0.864 / 9.24` | **`5.55 / 0.867 / 9.14`** | `0.717` *(0.390)* |
| **Deep Attenuated Reservoir** (`9.5–12.6`, `1960–2520`) | `Q = ∞` | `5.06 / 0.830 / 9.33` | `4.89 / 0.861 / 8.83` | **`6.90 / 0.908 / 8.77`** | **`6.90 / 0.908 / 8.78`** | `0.835` *(0.601)* |
| | `Q = 70` | `3.24 / 0.731 / 11.56` | `3.98 / 0.784 / 10.27` | `4.42 / 0.800 / 11.34` | **`5.13 / 0.841 / 10.45`** | `0.715` *(0.165)* |
| **Deep Thin-Bed Salt Flank** (`4.2–7.8`, `1920–2520`) | `Q = ∞` | `5.33 / 0.841 / 9.21` | `7.41 / 0.914 / 8.51` | `8.85 / 0.940 / 8.31` | **`8.87 / 0.940 / 8.31`** | `0.896` *(0.601)* |
| | `Q = 70` | `3.30 / 0.734 / 11.47` | `5.07 / 0.830 / 10.04` | `4.99 / 0.827 / 10.87` | **`6.04 / 0.873 / 9.85`** | `0.777` *(0.131)* |

*(Units: `bb_snr` in dB, `FWHM` in ms. Notice how in `Fault Boundaries Core`, `Frozen U-Net` alone drops SNR below the input (`3.92 vs. 4.84 dB` on `Q = ∞`) due to amplitude attenuation on steep dips, and physics-guided inversion rescues it to `6.08 dB` (`+2.16 dB`).)*

---

## 5. Final Full-Section Figures & Numerical Exports

- **Display convention:** `RdBu_r`, SEG normal polarity (`+R → red positive peak`), `interpolation='nearest'` (zero cosmetic smoothing), zero independent AGC, identical seismic clip **`±2.6`**, identical dimensionless reflectivity clip **`±0.06`**.
- **10 Standalone Full-Section 300-DPI PNGs** ([figures/full_sections/](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/figures/full_sections/)):
  - Lossless `Q = ∞`: `A_lossless_Qinf_{01_ground_truth_reflectivity, 02_original_noisy_seismic, 03_frozen_unet_output, 04_stationary_pg_enhanced, 05_hybrid_q_enhanced}.png`
  - Piecewise `Q = 70`: `B_piecewise_Q70_{01_ground_truth_reflectivity, 02_original_noisy_seismic, 03_frozen_unet_output, 04_stationary_pg_enhanced, 05_hybrid_q_enhanced}.png`
- **11 Multi-Panel Comparison 300-DPI PNGs** ([figures/comparisons/](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/figures/comparisons/)):
  - [fig03_full_comparison_lossless_Qinf.png](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/figures/comparisons/fig03_full_comparison_lossless_Qinf.png) | [fig04_full_comparison_piecewise_Q70.png](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/figures/comparisons/fig04_full_comparison_piecewise_Q70.png)
  - Side-by-side 4-panel (`R_true | Input | Stationary PG | Hybrid-Q`): [fig05a (`Q = ∞`)](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/figures/comparisons/fig05a_side_by_side_4panel_lossless_Qinf.png) | [fig05b (`Q = 70`)](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/figures/comparisons/fig05b_side_by_side_4panel_piecewise_Q70.png)
- **Numerical Exports (`21` float32 `NPY` + `13` IEEE float32 2D `SEG-Y`, read-back parity verified with `np.allclose`):**
  - [outputs/npy/](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/outputs/npy/) — `t2_ms.npy`, `x_m.npy`, `marmousi2_R_true_dimensionless.npy`, plus `R_true_phys_unit_rms_scale`, `S_obs_noisy`, `S_target_broadband`, `S_unet_frozen`, `S_stationary_pg`, `S_hybrid_q`, and dimensionless-scaled `R_unet_frozen_dim`, `R_stationary_pg_dim`, `R_hybrid_q_dim` for both `MA_lossless_Qinf` (`÷ 131.7353`) and `MB_piecewise_Q70` (`÷ 132.2390`).
  - [outputs/segy/](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_marmousi_resolution_study/outputs/segy/) — `dt = 2000 μs`, `DelayRecordingTime = 560 ms`, `681` traces (`CDP_X = 0..17,000 m`), EBCDIC textual header with polarity, scale factor, and CC BY 4.0 notice.

---

## 6. Dataset Attribution (CC BY 4.0)

AGL Elastic Marmousi (Marmousi2) model — **Copyright 2004 Allied Geophysical Laboratory, University of Houston, TX, USA**. Licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0). Citation: Martin, G. S., Wiley, R., & Marfurt, K. J. (2006), *Marmousi2: An elastic upgrade for Marmousi*, **The Leading Edge**, 25, 156–166, https://doi.org/10.1190/1.2172306.
