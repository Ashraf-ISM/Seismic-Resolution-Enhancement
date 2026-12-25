# Technical Investigation Report: Reflectivity Estimation (`R_est`) in the F3 North Sea Seismic Resolution Enhancement Pipeline

**Date:** 2026-12-20  
**Scope:** Independent, read-only code audit, mathematical formulation analysis, quantitative diagnostics, forward-modelling validation, and applied-geophysics interpretation of `R_est` on F3 North Sea Inline `IL 362` (with particular focus on the `S1_HQ` Hybrid-Q model and the observed shallow window `204–498 ms, XL 373–791`).  
**Repository Integrity:** Strictly read-only on all production scripts, checkpoints, SEG-Y data, and Stage 4–6 outputs. Protected SHA-256 verification: **20/20 intact** before and after execution ([config_manifest.json](config_manifest.json)).  
**Reproducible Driver:** [`run_reflectivity_investigation.py`](run_reflectivity_investigation.py)

---

## Executive Verdict

**Answer to your central question — *"Is `R_est` genuinely recovering subsurface reflection coefficients, or is it merely a sharper/modified version of the seismic waveform?"*:**

`R_est` is **NOT** a trivially sharpened copy of `S_obs` or a post-processed version of `S_enh`, **AND** there is **NO** convolution bug, wavelet-centering error, or inverse-operator failure in the pipeline (`max |S_rec_recomputed - S_rec_saved| = 0.00e+00`).

Instead, **`R_est` is a genuinely deconvolved, band-limited (`~10–85 Hz`), passband-normalized reflectivity estimate — NOT a broadband sparse spike train.** The reason `R_est` looked visually almost identical to polarity-flipped `S_enh` (`corr(R_est, -S_enh) = +0.9663` full interior; `+0.9759` in `204–498 ms`) is the **exact mathematical consequence of four verified properties of the current pipeline**:

1. **Flat-top passband resynthesis (`S_enh = R_est * (-W_target)`):** `R_est` already has **`88.91%`** of its power inside `12–78 Hz` (`85.11%` in `204–498 ms`). Because `W_target` is a zero-phase Ormsby (`6–12–78–96 Hz`) filter scaled to **unit gain (`|W_target(f)| = 1.0`) across `12–78 Hz`**, convolving `R_est` with `-W_target` leaves `~96%` of `R_est`'s waveform untouched—mainly flipping its sign (matching F3's provisional reversed polarity) and trimming the `<12 Hz` and `>80 Hz` tails (`NRMSE(-S_enh, R_est) = 0.229` in `204–498 ms`).
2. **Dense, band-limited U-Net prior dominance (`37.6%` of MAP gradient):** Stage 4C (`unet_4c_best.pt`) was trained in `build_stage4c_notebook.py` on **dense geostatistical reflectivity** (`seismic_synth.py`, continuous log-impedance fields where `~66%` of samples are non-zero), using `L1` loss on noisy band-limited seismic (`58–72 Hz` roll-off). Its output `R_prior` carries `88.0%` of its power in `12–78 Hz` and only `0.93%` above `125 Hz`. Inside MAP optimization, `lam_prior = 0.35` accounts for **`37.6%`** of the converged gradient norm and strongly damps out-of-band frequencies toward zero.
3. **Under-scaled Cauchy sparsity penalty (`4.7%` of MAP gradient):** The solver implements `lam_sparse * mean(sigma_s^2 * log(1 + (R/sigma_s)^2))` with `lam_sparse = 0.15` and `sigma_s = 0.35`. Multiplying by `sigma_s^2 = 0.1225` reduces the effective sparsity weight to **`0.018375`**, yielding only **`4.68%`** of the converged gradient norm (`0.000040` vs `0.000362` for `L_data` and `0.000320` for `L_prior`). It cannot synthesize broadband sparse impulses (`>85 Hz`).
4. **Passband-unity wavelet scaling (`|W(f)| = 1` over `15–55 Hz`):** `R_est` is estimated in **passband-normalized seismic RMS units** (`RMS = 1.005`, range `-10.34` to `+14.06`), **not** dimensionless physical reflection coefficients (`F02-1` real well reflectivity has `RMS = 0.0259`, `~39×` smaller).
5. **Crucial real-earth context (F02-1 well log):** Comparing against the actual F02-1 well-log reflectivity (`600–1300 ms`, `123` valid 4 ms samples) reveals that real North Sea clastic reflectivity is **not** sparse in amplitude either (`Hoyer = 0.324`, `Gini = 0.509` vs `R_est` `Hoyer = 0.326`, `Gini = 0.518`). What separates real well reflectivity from `R_est` is **vertical bandwidth** (`ACF FWHM = 3.18 ms` raw well vs `6.33 ms` `R_est` vs `5.72 ms` for 12–78 Hz band-limited well reflectivity) and **physical amplitude scale** (`0.026` vs `1.005`). Furthermore, `R_est` genuinely improves correlation with the independent F02-1 well log over both raw seismic and the frozen U-Net prior (`r = 0.375` vs `0.341` for `-S_obs` and `0.324` for `R_prior` against band-limited well reflectivity; `0.253` vs `0.228` and `0.214` against raw 4 ms well reflectivity).

---

## Deliverable 1: Implementation Audit & Complete Pipeline Trace

Every step below was verified directly from source code (no inference from filenames).

### 1.1 Exact Source-Code Map

| Stage | File & Exact Function / Lines | Operation Performed |
|---|---|---|
| **1. Raw SEG-Y → 2 ms Normalized `S_obs`** | `notebooks/stage5/scripts/physics_guided_model.py` (`load_f3_inline`, L142–195); Stage 5 v2 unclipped save (`notebooks/stage5/corrected_validation/outputs/baseline/il362_original_seismic_2ms_unclipped_norm.npy`); Viewer live reader: `F3_INTERACTIVE_VIEWER/f3_enhancement_engine.py` (`get_original_section`, L269–326) | Reads native `4 ms` (`462` samples) F3 SEG-Y, upsamples `4 ms → 2 ms` (`923` samples) via `scipy.signal.resample_poly(..., up=2, down=1, padtype='line')`, divides by ONE global RMS constant (`2504.405` on IL 362 Stage 5 v2 / Stage 3; `2482.72` survey-wide in `F3_INTERACTIVE_VIEWER`). `no_clip` in Stage 5 v2 & Stage 3. |
| **2. Wavelet Extraction & Passband Scaling** | `notebooks/stage5/scripts/wavelet_scenarios.py` (`load_all_scenarios`, L105–217; `scale_passband_unity`, L38–48; `build_target_broadband_wavelet`, L51–80) | Loads 61-sample (`120 ms`) `well_lsq_joint_opendtect_wlt_600_1300ms_2ms.npy` (`S1`, already reversed polarity, `w[30] < -0.9`) and `stat_pooled_600_1300ms_2ms.npy` (`S2`, negated to reversed). Scales each operator `w_op_passband` so mean `|W(f)| = 1.0` over `15–55 Hz`. Builds zero-phase Ormsby `w_target_pos` (`6–12–78–96 Hz`, 61 samples, `|W_target| = 1.0` over `15–55 Hz`). |
| **3. Non-Stationary Wavelet Table `W_t`** | `notebooks/stage5_nonstationary/scripts/nonstationary_physics_model.py` (`estimate_effective_q`, L120–200; `smooth_onset_gate`, L230–240; `build_e4_onesided_wavelet_table`, L259–395) | Estimates `Q_eff = 85.2` (`r² = 0.816`) on IL 362 (`600–1000 ms` vs `1250–1600 ms`). Applies smooth one-sided `sin²` onset gate (`t_onset = 1000 ms`, half-width `100 ms`): **`W_t[t] == w_s1_op` bit-for-bit for `t ≤ 900 ms`**, smoothly activating constant-$Q$ attenuation + causal Kolsky–Futterman dispersion + Tikhonov-shrunk local Welch spectral residual (`lam_Q = 1.5, lam_t = 4.0, lam_f = 3.0`, L2 energy conserved) below `900 ms`. |
| **4. Frozen Stage 4C U-Net Prior `R_prior`** | `notebooks/audit/build_stage4c_notebook.py` (training); `notebooks/stage5/scripts/physics_guided_model.py` (`load_4c_checkpoint`, L93–136; `tiled_inference_4c`, L209–239; `compute_baseline_4c`, L250–305) | Loads frozen `UNetSmall` (`483,153` params, SHA-256 locked). Runs tiled inference (`128×128`, stride `64`, Hann floor `0.05`) on `-S_obs` (negated to convert F3 reversed polarity to normal polarity). Multiplies by fixed global scale `alpha_4c = 4.5050` (IL 362) / `4.4920` (survey global), derived once from `RMS(S_obs) / RMS(R_4c * w_target_pos)`. |
| **5. Physics-Guided MAP Solver (`R_est`)** | `notebooks/stage5_nonstationary/scripts/nonstationary_physics_model.py` (`nonstationary_convolve_torch`, L46–61; `run_nonstationary_physics_guided`, L430–515); Stationary: `notebooks/stage5/corrected_validation/scripts/physics_guided_model_v2.py` (`run_physics_guided_scenario_v2`, L258–395) | Initializes `R = R_prior` and minimizes the 5-term MAP objective via **110 Adam steps (`lr = 0.04`)** directly against **`S_obs`** (NOT `S_enh`). No post-optimization smoothing, filtering, or clipping is applied to `R_est`. |
| **6. Forward Reconstruction & Enhanced Seismic** | `nonstationary_physics_model.py` (L500–503) and `physics_guided_model_v2.py` (L375–380) | Computes exact forward model `S_rec = W_t ★ R_est` and synthesizes enhanced seismic via **`S_enh = (-W_target) * R_est`** (reversed polarity for F3 display) and `S_enh_geological = (+W_target) * R_est`. |
| **7. Caching & Dashboard Loading** | `notebooks/stage5_nonstationary/scripts/run_stage3_nonstationary_experiment.py` (L243–325) → `il362_S1_e4_onesided_outputs.npz`; `F3_INTERACTIVE_VIEWER/f3_enhancement_engine.py` (`_try_load_precomputed_or_disk`, L430–465); `app_web.py` | On IL 362 (`S1_HQ`), the dashboard loads the exact precomputed `R_est`, `S_enh`, `S_rec`, and `R_mask` saved by Stage 3 (`0.0 s`). In the original screenshot (before our 4-mode display upgrade), the 3rd panel plotted raw `R_est` at `clip = ±2.55` (`0.85 × 3.0`) while `S_enh` was plotted at `clip = ±3.0`. |

### 1.2 Exact Data-Flow Diagram

```text
F3 SEG-Y (4 ms, 462 samples, raw int16)
   │  resample_poly(up=2, down=1, padtype='line') → 2 ms (923 samples)
   │  divide by global RMS (2504.41 on IL 362 Stage 5; 2482.72 survey-wide), no_clip
   ▼
S_obs (2 ms, unit RMS, reversed polarity: +AI jump → trough)
   │
   ├──────────────────────────┐
   │ negate (-S_obs)          │ Welch log-spectral-ratio Q_eff = 85.2
   ▼                          ▼
Frozen Stage 4C UNetSmall    E4-OneSided Wavelet Table W_t (923 × 61)
(trained on dense RGT+Q       • t ≤ 900 ms: strictly stationary S1 Well-LSQ (w_s1_op)
 synth reflectivity, L1)      • 900–1100 ms: sin² onset ramp
   │ × alpha_4c (4.505)       • t ≥ 1100 ms: Q=85.2 + causal KF dispersion + Tikhonov Welch
   ▼                          │
R_prior (band-limited,        │
 88.0% power in 12–78 Hz)     │
   │                          │
   └──────────► MAP Optimizer (110 Adam iters, lr=0.04) ◄──────┘
                min_R  1.00 ||W_t ★ R - S_obs||²          [42.6% grad]
                     + 0.35 ||R - R_prior||²              [37.6% grad]
                     + 0.15 · 0.35² · mean(ln(1+(R/0.35)²)) [ 4.7% grad]
                     + 0.08 TV_x(R)                       [11.3% grad]
                     + 0.25 TV_t,edge(R) [collar only]    [ 3.9% grad]
                             │
                             ▼
                  R_est (923 × 951, NO post-filtering/clipping)
                  [88.9% power in 12–78 Hz; RMS = 1.005]
                   │                         │
    W_t ★ R_est    │                         │  (-W_target) * R_est
   (forward check) │                         │  [Ormsby 6–12–78–96 Hz, |W|=1 in 12–78 Hz]
                   ▼                         ▼
             S_rec (r=0.952 vs S_obs)   S_enh (corr(-S_enh, R_est) = 0.966–0.979)
```

### 1.3 Direct Answers to the 10 Code-Audit Questions (Section 2)

1. **Function generating `R_est`:** `run_nonstationary_physics_guided` (`nonstationary_physics_model.py`, L430–515) for `S1_HQ`/`S2_HQ`, and `run_physics_guided_scenario_v2` (`physics_guided_model_v2.py`, L258–395) for stationary `S1`/`S2`.
2. **Mathematical formulation:** 5-term Plug-and-Play (PnP) MAP variational deconvolution minimizing weighted data misfit + quadratic U-Net prior anchor + Cauchy sparsity + lateral TV + boundary-collar temporal TV.
3. **Estimated from original or enhanced seismic?** Estimated **directly from `S_obs`** (never from `S_enh`); `S_enh` is computed *afterward* from `R_est`.
4. **Method:** Hybrid **neural prior (`UNetSmall`) + iterative physics-guided MAP deconvolution** (`Adam` on `R`, weights frozen).
5. **Stationary or non-stationary wavelet?** For `S1_HQ` (`E4-OneSided`): **strictly stationary for `t ≤ 900 ms`** (including the entire `204–498 ms` user zoom window!) and **non-stationary for `t > 900 ms`** (`Q_eff = 85.2`, causal Kolsky–Futterman dispersion).
6. **Wavelet used for reflectivity estimation:** `W_t` anchored to `well_lsq_joint_opendtect_wlt_600_1300ms_2ms.npy` (`S1_HQ`/`S1`) or `-stat_pooled_600_1300ms_2ms.npy` (`S2_HQ`/`S2`), 61 samples (`120 ms`), unit mean `|W(f)|` on `15–55 Hz`.
7. **Same wavelet for forward modelling?** **Yes** for `S_rec = W_t ★ R_est` (verified to `0.00e+00` bit-level parity). **No** for `S_enh`, which uses the broadband zero-phase target wavelet `-W_target` (Ormsby `6–12–78–96 Hz`).
8. **Normalization timing:** Global RMS normalization is applied **before** U-Net inference and MAP optimization; `alpha_4c` rescales `R_4c` to passband-unity seismic RMS units before MAP. No per-trace or post-hoc gain is applied to `R_est`.
9. **Post-processing on `R_est`?** **None.** No smoothing, filtering, or clipping is applied to `R_est` after iteration 110.
10. **Dashboard display:** The dashboard loads the exact saved `R_est` array from `il362_S1_e4_onesided_outputs.npz` (zero alteration in raw mode). One minor scale discrepancy exists between cached `IL 362` outputs (normalized by IL 362 RMS `2504.41`) and viewer-loaded `Orig` (normalized by survey-wide RMS `2482.72`), a `0.87%` ratio (`1.00873`) that does not affect waveform character.

---

## Deliverable 2 & 3: Quantitative Diagnostics & Figures

All CSV tables reside in [`tables/`](tables/) and all 200-DPI figures reside in [`figures/`](figures/).

### 3.1 Master Quantitative Comparison Table (F3 IL 362 Interior `200–1640 ms` & User Zoom `204–498 ms` + Real F02-1 Well)

*(Full metrics across all 12 rows and 27 columns in [`table1_amplitude_and_sparsity.csv`](tables/table1_amplitude_and_sparsity.csv) and [`table2_spectral_and_deconv_metrics.csv`](tables/table2_spectral_and_deconv_metrics.csv).)*

| Signal / Region | RMS | Excess Kurtosis | Hoyer Sparsity | Gini Index | `L1/(√N·L2)` | `% < 0.10 RMS` | `f_cent` (Hz) | `BW_6dB` (Hz) | `% Pwr 12–78 Hz` | `% Pwr >125 Hz` | ACF FWHM (ms) | Lat. Corr (`1-tr`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Original F3 `S_obs` (Full)** | 0.9593 | 2.91 | 0.2697 | 0.4706 | 0.7307 | 10.40% | 46.09 | 41.50 | 95.99% | 0.000% | 7.006 | 0.8566 |
| **Enhanced `S_enh` (`S1_HQ`, Full)** | 0.9407 | 4.48 | 0.2996 | 0.4983 | 0.7008 | 12.32% | 49.50 | 53.22 | 96.09% | 0.000% | 6.240 | 0.9021 |
| **Frozen 4C Prior `R_prior` (Full)** | 1.0335 | 10.28 | 0.3447 | 0.5314 | 0.6557 | 15.35% | 51.20 | 71.29 | 87.97% | 0.930% | 6.779 | 0.9348 |
| **Estimated `R_est` (`S1_HQ`, Full)** | 1.0048 | 8.16 | 0.3258 | 0.5183 | 0.6746 | 14.73% | 52.45 | 71.78 | 88.91% | 0.986% | 6.329 | 0.9014 |
| **Estimated `R_est` (`S1 Stat`, Full)** | 1.0023 | 7.67 | 0.3220 | 0.5159 | 0.6783 | 14.51% | 52.02 | 72.27 | 88.20% | 1.007% | 6.645 | 0.9094 |
| **Confidence-Masked `R_mask` (`S1_HQ`)** | 0.9677 | 9.92 | 0.4563 | 0.7077 | 0.5442 | 56.07% | — | — | — | — | 5.825 | 0.8671 |
| **User Zoom: `S_obs` (`204–498 ms`)** | 0.7592 | 0.33 | 0.2180 | 0.4295 | 0.7829 | 8.43% | 48.21 | 60.06 | 93.11% | 0.000% | 6.189 | 0.6406 |
| **User Zoom: `S_enh` (`S1_HQ`)** | 0.7033 | 0.88 | 0.2418 | 0.4531 | 0.7592 | 9.66% | 50.69 | 59.57 | 94.23% | 0.000% | 5.868 | 0.8314 |
| **User Zoom: `R_est` (`S1_HQ`)** | 0.7336 | 1.36 | 0.2665 | 0.4807 | 0.7346 | 11.95% | 53.42 | 74.71 | 85.11% | 0.838% | 5.884 | 0.8342 |
| **F02-1 Real Well `R` (4 ms raw)** | **0.0259** | 1.76 | **0.3236** | **0.5091** | 0.7055 | 13.01% | — | — | — | — | **3.177** | — |
| **F02-1 Real Well `R` (`12–78 Hz` BL)** | **0.0171** | 0.87 | **0.2818** | **0.4743** | 0.7436 | 13.01% | — | — | — | — | **5.724** | — |

### 3.2 Pairwise Waveform Similarity & Real F02-1 Well-Log Ground-Truth Check

*(Source: [`table3_cross_correlations_and_traces.csv`](tables/table3_cross_correlations_and_traces.csv) and [`config_manifest.json`](config_manifest.json).)*

| Region | `corr(R_est, -S_obs)` | `corr(R_est, -S_enh)` | `NRMSE(R_est, -S_enh)` | `corr(R_est, R_prior)` | `NRMSE(R_est, R_prior)` | `corr(R_est_HQ, R_est_Stat)` |
|---|---:|---:|---:|---:|---:|---:|
| **Full Interior (`200–1640 ms`)** | +0.8964 | **+0.9663** | 0.2773 | +0.9175 | 0.4015 | +0.9894 |
| **User Zoom (`204–498 ms, XL 373–791`)** | +0.8783 | **+0.9759** | 0.2289 | +0.8708 | 0.5078 | **+1.0000** (`NRMSE=0.0`) |
| **Clinoform Zoom (`700–1250 ms, XL 310–560`)** | +0.9147 | **+0.9785** | 0.2167 | +0.9408 | 0.3403 | +0.9974 |
| **Deep (`1300–1640 ms`)** | +0.8781 | **+0.9412** | 0.3922 | +0.9215 | 0.3881 | +0.9688 (`NRMSE=0.248`) |

**Independent F02-1 Well-Log Check (`XL 336`, `600–1300 ms`, `123` valid 4 ms samples):**
- Against **raw 4 ms well reflectivity**: `-S_obs` = `0.2280`, `R_prior` (4C) = `0.2138`, **`R_est (S1_HQ)` = `0.2527`** (`+0.025` over seismic, `+0.039` over U-Net prior).
- Against **12–78 Hz band-limited well reflectivity**: `-S_obs` = `0.3407`, `R_prior` (4C) = `0.3236`, **`R_est (S1_HQ)` = `0.3748`**, **`S_enh_geological` = `0.3984`** (because `-W_target` strips noisy `<12 Hz` and `>85 Hz` tails from `R_est`).

### 3.3 MAP Objective Gradient Budget (Converged `Iter 110`)

*(Source: [`table6_loss_gradient_and_nullspace.csv`](tables/table6_loss_gradient_and_nullspace.csv).)*

| MAP Term | Weighted Loss | Share of Total Loss | Gradient Norm `‖∇_R‖₂` | Share of Gradient Norm | Physical Role Observed |
|---|---:|---:|---:|---:|---|
| `L_data` (`λ = 1.00`) | 0.086607 | 43.18% | 0.000362 | **42.55%** | Drives genuine passband deconvolution (`12–80 Hz`) |
| `L_prior` (`λ = 0.35`) | 0.064138 | 31.98% | 0.000320 | **37.59%** | Anchors to band-limited, dense 4C prior; damps out-of-band energy |
| `L_TVx` (`λ = 0.08`) | 0.021346 | 10.64% | 0.000096 | **11.26%** | Lateral denoising (`lat_corr` `0.641 → 0.834` in shallow zone) |
| `L_Cauchy` (`λ = 0.15, σ_s = 0.35`) | 0.024213 | 12.07% | 0.000040 | **4.68%** | Effective weight `0.15 × 0.35² = 0.0184` — **too weak to sparsify** |
| `L_TVt_edge` (`λ = 0.25`) | 0.004279 | 2.13% | 0.000033 | **3.92%** | Boundary collar stabilization only (`0` inside interior) |

### 3.4 Forward-Modelling Validation & Non-Uniqueness Proof (Section 5)

*(Source: [`table4_forward_model_validation.csv`](tables/table4_forward_model_validation.csv) and [`table5_frequency_band_recon_error.csv`](tables/table5_frequency_band_recon_error.csv).)*

| Depth Zone | Forward Model | `corr(S_rec, S_obs)` | `NRMSE` | Rel. Energy Error | RMS Ratio | Residual Lat. Corr |
|---|---|---:|---:|---:|---:|---:|
| **Full Interior (`200–1640 ms`)** | `W_t ★ R_hq` (matched non-stat) | **0.9523** | **0.3086** | 9.52% | 0.9071 | 0.6775 |
| **Full Interior (`200–1640 ms`)** | `W_0 * R_hq` (mismatched stat) | 0.9427 | 0.3338 | 11.14% | 0.9348 | 0.7177 |
| **Full Interior (`200–1640 ms`)** | `W_0 * R_stat` (matched stat) | 0.9566 | 0.2946 | 8.68% | 0.9138 | 0.6814 |
| **User Zoom (`204–498 ms`)** | `W_t ★ R_hq` == `W_0 * R_stat` | 0.9312 | 0.3735 | 13.95% | 0.8490 | 0.3616 |
| **Deep (`1300–1640 ms`)** | `W_t ★ R_hq` (matched non-stat) | **0.9517** | **0.3079** | 9.48% | 0.9356 | 0.6856 |
| **Deep (`1300–1640 ms`)** | `W_0 * R_hq` (mismatched stat) | 0.9212 | 0.3938 | 15.51% | 0.9823 | 0.7719 |

**Frequency-Band Reconstruction Coherence (`Full Interior`, `S1_HQ`):**
- `12–35 Hz`: `NRMSE = 0.1026`, coherence = **`0.9957`**
- `35–60 Hz`: `NRMSE = 0.3009`, coherence = **`0.9612`**
- `60–85 Hz`: `NRMSE = 0.3565`, coherence = **`0.9406`**
- `0–12 Hz`: `NRMSE = 0.3280`, coherence = **`0.9703`**
- **`85–125 Hz`: `NRMSE = 1.8479`, coherence = `0.0335`** — virtually zero data constraint above `85 Hz`!

**Critical Distinction — Reconstruction Accuracy vs. Physical Correctness (Null-Space Proof):**
- Adding an arbitrary `50%` RMS high-frequency perturbation strictly inside `95–250 Hz` drops `corr(R_perturbed, R_est)` to `0.8944` (`NRMSE = 0.5000`), **yet `S_rec = W_t ★ R_perturbed` changes by only `NRMSE = 0.0069` (`corr = 0.999976`)**, keeping `corr(S_rec, S_obs) = 0.9523` completely unchanged!
- Equally, in `MAP_ABLATION_STUDY_2026`, removing `L_prior` (`A1 Data-only`) drove F3 reconstruction `NRMSE` down from `0.2946` to `0.0407` (`r ≈ 0.999`), **yet on Marmousi2 ground truth it degraded reflectivity correlation from `0.645` to `0.534` and multiplied false peaks `7×` (`2.4 → 17.0 / trace`)**. High reconstruction correlation confirms **data consistency**, never **unique physical reflectivity**.
- Meanwhile, the coherent residual structure (`residual_lat_corr = 0.678` overall; `0.362` in noisy shallow `204–498 ms`, `0.686` in deep `1300–1640 ms`) reflects both intentional regularization bias (`L_prior` + `L_TVx` leaving `~9.5%` seismic energy unmodeled to prevent noise blow-up) and unmodeled lateral/spatial wavelet and phase variations.

### 3.5 Diagnostic Figures Index (All Visually Verified)

1. [**Figure 1 (`fig1_three_section_comparison.png`)**](figures/fig1_three_section_comparison.png): Three-section comparison (`S_obs`, `S_enh`, `R_est`) plus the polarity-aligned difference `(-S_enh) - R_est` on both the User Zoom (`204–498 ms`) and Clinoform Zoom (`700–1250 ms`), visually proving that `(-S_enh) - R_est` contains almost exclusively the `<12 Hz` and `>80 Hz` out-of-band tails.
2. [**Figure 2 (`fig2_amplitude_histograms_and_sparsity.png`)**](figures/fig2_amplitude_histograms_and_sparsity.png): Log-scale unit-RMS amplitude densities (with Gaussian reference and smooth F02-1 real well KDE), amplitude survival curves, and quantitative sparsity bars (`Hoyer`, `Gini`, `1 - L1/(√N·L2)`) comparing `S_obs`, `S_enh`, `R_prior`, `R_est`, `R_mask`, and real F02-1 well reflectivity (raw & 12–78 Hz band-limited).
3. [**Figure 3 (`fig3_frequency_spectra_and_deconv_ratio.png`)**](figures/fig3_frequency_spectra_and_deconv_ratio.png): Normalized amplitude spectra overlaid with `W_target`, empirical deconvolution transfer ratio `|R_est(f)| / |S_obs(f)|` proving genuine passband wavelet inversion (`50 Hz` notch boost `1.35×`, `66–80 Hz` roll-off boost `1.4×`, `20–40 Hz` attenuation `0.73×`), and the converged MAP loss/gradient share bar chart showing `L_Cauchy = 4.7%`.
4. [**Figure 4 (`fig4_individual_trace_comparisons.png`)**](figures/fig4_individual_trace_comparisons.png): Trace overlays on `XL 582` (raw & polarity-aligned), `XL 336` directly against F02-1 real well-log reflectivity (band-limited & raw 4 ms stems), `XL 850` deep Stationary vs Hybrid-Q comparison, and zero-lag cross-correlation verification (exact `0.0 ms` peak, proving zero centering/phase shift bug).
5. [**Figure 5 (`fig5_forward_model_reconstruction.png`)**](figures/fig5_forward_model_reconstruction.png): Full IL 362 forward reconstruction `S_rec = W_t ★ R_est`, residual section `S_obs - S_rec`, frequency-band NRMSE & complex coherence, and the `95–250 Hz` null-space non-uniqueness demonstration.
6. [**Figure 6 (`fig6_depth_local_spectra_and_nonstationarity.png`)**](figures/fig6_depth_local_spectra_and_nonstationarity.png): Observed vs `R_est` spectra across 4 depth zones (`200–600`, `600–1000`, `1000–1300`, `1300–1640 ms`) and the exact depth profile of `RMS(R_HQ - R_Stat)` vs `W_t` spectral centroid (showing `0.0000` difference in `204–498 ms` and strong activation below `1000 ms`).

---

## Deliverable 4: Audit of Non-Stationarity (Section 6) & All 10 Implementation Hypotheses (Section 7)

### 4.1 Role of Non-Stationary Wavelets (`Table 7` & `Figure 6`)

- **Survey-wide non-stationarity is real and spatially variable:** Estimated `Q_eff` varies cleanly across the four well inlines: `IL 244: Q = 80.0 (r² = 0.834)`, `IL 362: Q = 85.2 (r² = 0.816)`, `IL 442: Q = 112.1 (r² = 0.729)`, `IL 722: Q = 284.0 (r² = 0.350)`.
- **Does non-stationarity explain the oscillatory waveform in `204–498 ms`?** **No.** By design (`stage5_nonstationary_config.yaml`), `E4-OneSided` holds `g(t) == 0` for `t ≤ 900 ms`, so in `204–498 ms` `R_est (S1_HQ)` and `R_est (S1 Stat)` are identical (`corr = 1.00000`, `max|diff| = 5e-6`).
- **Does non-stationarity meaningfully change `R_est` at depth (`1100–1640 ms`)?** **Yes** (`NRMSE(R_HQ, R_Stat) = 0.248` in `1300–1640 ms`, lifting deep `R_est` centroid from `43.62 Hz` to `47.03 Hz` and `6 dB` bandwidth from `49.80 Hz` to `58.11 Hz`), **and** matching the non-stationary forward model cuts deep reconstruction `NRMSE` from `0.3938` (mismatched stationary `W_0 * R_hq`) to `0.3079`. However, even in `1300–1640 ms`, `R_est` remains band-limited and oscillatory (`corr(R_est, -S_enh) = +0.9412`) because the dominant controls are still the `12–80 Hz` wavelet support, `L_prior` (`37.6%`), and weak `L_Cauchy` (`4.7%`).

### 4.2 Systematic Verdict on All 10 Implementation Hypotheses (Section 7)

| # | Hypothesis | Verdict | Verified Quantitative / Code Evidence |
|---|---|---|---|
| 1 | `R_est` is derived from `S_enh` without deconvolution | **REFUTED** | `R_est` is solved directly from `S_obs` (`run_nonstationary_physics_guided`, L473); `S_enh` is computed *afterward* from `R_est` (L502). `|R_est(f)|/|S_obs(f)|` genuinely boosts the `50 Hz` notch (`1.35×`) and `66–80 Hz` roll-off (`1.4×`). |
| 2 | Inverse wavelet operator is incorrectly implemented | **REFUTED** | Exact PyTorch vs SciPy parity (`max diff = 0.00e+00`); zero-lag cross-correlation peaks at `0.0 ms`; `W_t` flip in `nonstationary_convolve_torch` (L60) matches true convolution. |
| 3 | Wavelet normalization is inconsistent | **PARTIALLY CONFIRMED (Units Convention, Not a Bug)** | `W_t` and `W_target` are mutually consistent (`mean |W(f)| = 1.0` over `15–55 Hz`), which keeps `S_enh` amplitude-faithful—**but** this places `R_est` in seismic RMS units (`RMS = 1.005`) rather than dimensionless reflection coefficients (`~0.026` at F02-1), and `R_est` has a minor `0.87%` RMS-constant difference between IL 362 cached outputs (`2504.41`) and viewer survey-wide `Orig` (`2482.72`). |
| 4 | Incorrect wavelet centering introduces phase shifts | **REFUTED** | Odd 61-sample wavelets centered strictly at index `30` (`t = 0 ms`); lag cross-correlation peaks sharply at `0.0 ms` (`Figure 4F`). |
| 5 | Reflectivity is calculated from an already band-limited representation | **CONFIRMED (Physical & Prior Cause)** | Two distinct mechanisms: (a) `S_obs` itself has `96.0%` power inside `12–78 Hz` and zero energy above `90 Hz`; (b) the frozen 4C prior `R_prior` (carrying `37.6%` of MAP gradient) was trained on band-limited inputs with L1 loss and carries `88.0%` of its power in `12–78 Hz`, suppressing out-of-band reconstruction. |
| 6 | Sparsity regularization is insufficient or incorrectly applied | **CONFIRMED (Primary Algorithmic Cause of Low Sparsity)** | `l_sparse = lam_sparse * mean(sigma_s^2 * log(1 + (R/sigma_s)^2))` with `lam_sparse = 0.15, sigma_s = 0.35` has effective weight `0.15 × 0.1225 = 0.0184`, contributing only **`4.68%`** of the converged MAP gradient norm—nearly an order of magnitude smaller than `L_prior` (`37.59%`). |
| 7 | Noise is being interpreted as reflectivity | **PARTIALLY CONFIRMED (Out-of-Band & Weak Low-Freq Only)** | Inside `12–80 Hz`, `L_prior + L_TVx` suppresses noise strongly (`lat_corr` jumps `0.641 → 0.834` in `204–498 ms`). However, `R_est` retains ~`1.0%` super-Nyquist (`>125 Hz`) leakage from the U-Net prior and a weak `6–8 Hz` low-frequency rumble (`~7–19%` power below `12 Hz`), plus incoherent `85–125 Hz` energy (`coh = 0.034`). |
| 8 | Misleading independent display normalization | **PARTIALLY CONFIRMED (Visual Contributor)** | In the original viewer screenshot, `R_est` was displayed raw at `clip = ±2.55` (`0.85 × 3.0`) next to `S_enh` at `±3.0` on the same `RdBu_r` colormap, making `R_est` (with `corr(R_est, -S_enh) = 0.976`) visually indistinguishable from polarity-inverted `S_enh`! (Already mitigated in `F3_INTERACTIVE_VIEWER` via the 4 display modes.) |
| 9 | Cached intermediate results loaded instead of newly computed outputs | **PARTIALLY CONFIRMED (Intentional & Verified Identical)** | On `IL 362`, the viewer intentionally loads `il362_S1_e4_onesided_outputs.npz` (`0.0 s`) rather than recomputing; bit-level forward parity (`0.00e+00`) confirms it is the exact Stage 3 solver output (not a stale or wrong file). |
| 10 | Dashboard displays a different reflectivity array than the pipeline | **REFUTED** | Verified in `f3_enhancement_engine.py` (L439): raw mode displays the exact `z["R_est"]` array produced by `run_nonstationary_physics_guided`. |

---

## Deliverable 5: Scientific Interpretation (Applied Geophysics Perspective)

1. **What should physically be expected from an earth reflectivity section?**
   In a clastic shelf-to-slope basin like the Dutch North Sea F3 block (Neogene Eridanos delta clinoforms), real acoustic impedance logs vary continuously at fine lithologic scales (sand–silt–shale intercalations) with sharper jumps at sequence boundaries, condensed marine shales, bright gas sands, and the Zechstein salt top. Therefore, real F3 reflectivity at `2–4 ms` sampling is **weakly super-Gaussian / moderately spiky**, *not* 99% zeros—as proven directly by the F02-1 well log (`Hoyer = 0.324`, `Gini = 0.509`, `excess kurtosis = 1.76`, `75.6%` of samples `> 5%` of `P99.5`). The key physical signature of true broadband reflectivity is **spectral whiteness** (`ACF FWHM ≈ 2–3 ms`, flat spectrum out to Nyquist) and **dimensionless reflection-coefficient magnitude** (`|r| ~ 0.01–0.15`, `RMS ≈ 0.026`).
2. **Why should seismic and reflectivity preserve identical geological geometry, yet differ in waveform character?**
   Convolution with a zero- or small-phase wavelet is a **vertical temporal operator**; it preserves lateral dip, faults, prograding clinoform geometry, and horizon continuity. However, whereas seismic traces are **band-limited oscillatory wavelets** (`ACF FWHM ≈ 7 ms`, zero DC, roll-off above `~75 Hz`), true earth reflectivity has **no wavelet sidelobes** (`ACF FWHM ≈ 2–3 ms`).
3. **Why does `R_est` retain oscillatory waveform character here?**
   Because **any** L2/quadratic-prior inversion of a `12–80 Hz` seismic trace without strong sparse-spike (`L1` / `L0` / basis-pursuit) spectral extrapolation can only recover the **band-limited projection of reflectivity** inside the wavelet passband (`~10–85 Hz`). A band-limited reflectivity series is mathematically identical to a zero-phase broadband seismic trace—hence `ACF FWHM(R_est) = 6.33 ms` closely matches `ACF FWHM(F02-1 band-limited well R) = 5.72 ms`, and convolving it with a flat-top `12–78 Hz` Ormsby filter (`-W_target`) barely alters its waveform (`r = 0.966–0.979`).
4. **Can a unique broadband earth reflectivity be recovered from F3 seismic alone?**
   **No.** As proven quantitatively by our null-space experiment (`Figure 5F`), frequencies below `~8 Hz` and above `~85 Hz` lie in the **null space of the F3 seismic wavelet `W_t`** (and above `125 Hz` do not even exist in the native `4 ms` SEG-Y data!). Recovering true broadband spikes (`>85 Hz`) or absolute impedance (`<8 Hz`) requires **external prior assumptions**: either sparse-spike regularization (e.g., strong `L1` / IRLS / matching pursuit, which assumes blocky layered geology) or low-frequency well-log background models. Because Stage 4C was trained on dense geostatistical impedance (not blocky spikes) and `L_Cauchy` contributes only `4.7%` of the MAP gradient, the current pipeline deliberately stays **conservative and faithful to the seismic passband**, trading away aggressive spike extrapolation in exchange for low false-reflector rates (`2.4/trace` vs `17.0/trace` without prior).
5. **Scientific honesty & terminology:** Calling `R_est` **"band-limited relative reflectivity (passband-normalized)"** is 100% scientifically defensible and accurate. Calling it **"broadband earth reflection coefficients"** without qualification would overclaim both bandwidth (`>85 Hz`) and physical amplitude calibration (`~39×` scale factor).

---

## Deliverable 6: Prioritized Recommendations & Proposed Implementation Plan

*(No production code has been modified. Recommendations are ordered by scientific impact vs. risk, and do **not** alter `UNetSmall` architecture—our audit confirmed the architecture is not the cause.)*

### Priority Classification

| Priority | Action | Scientific Rationale & Expected Benefit | Risk / Trade-Off |
|---|---|---|---|
| **P1 — Critical (Zero-Risk, High Scientific Clarity)** | **Formalize terminology, dual-domain evaluation & physical calibration reporting** | Label `R_est` explicitly as **band-limited relative reflectivity (passband-normalized RMS units)** in reports/slides/UI; report reflectivity accuracy separately from broadband seismic `S_enh` accuracy; optionally document the empirical F02-1 physical scale conversion (`× 0.026 / 1.005 ≈ 0.0258` for approximate dimensionless reflection coefficients) with uncertainty bounds. | Zero risk to validated metrics. Eliminates overclaiming in conference/thesis defense. |
| **P2 — High (Targeted, Isolated Experiment)** | **Fix Cauchy scaling (`remove σ_s²` prefactor or adopt `L1` sparsity) & sweep `λ_prior` / `λ_sparse` in an isolated sparse-spike branch** | Our gradient audit proved `lam_sparse * sigma_s^2 = 0.0184` limits Cauchy to `4.7%` of MAP gradient. In `MAP_ABLATION_STUDY_2026`, even moderate `L1` (`B1`) already improved Marmousi2 `refl_corr` (`0.6448 → 0.6535`), `bb_snr_db` (`5.24 → 5.37 dB`), and lowered false peaks (`2.36 → 2.16/trace`). Testing properly scaled Cauchy (`λ · ln(1 + (R/σ_s)²)`, removing the `σ_s²` attenuation) or `L1` with slightly lower `λ_prior ∈ {0.15, 0.25, 0.35}` will test whether genuine thin-bed spike sharpening improves well ties and Marmousi2 ground-truth recovery without noise hallucination. | Too strong sparsity on noisy F3 clastics can erase real fine-scale stratigraphic variations and inflate false peaks if `λ_prior` drops too low. Must pass strict Marmousi2 + 4-well LOWO + pure-noise falsification gates! |
| **P3 — Medium (Cleanliness & Band-Limit Hygiene)** | **Suppress `<10 Hz` DC/low-freq drift and `>115 Hz` super-Nyquist prior leakage inside `R_est`** | `R_est` currently contains `~1.0%` super-Nyquist (`>125 Hz`) leakage from Stage 4C and a `6–8 Hz` low-frequency bulge (`~19%` power below `12 Hz` at depth), which causes `S_enh_geological` (`r = 0.398`) to tie F02-1 better than raw `R_est` (`r = 0.375`). Adding a light zero-mean / out-of-band spectral penalty above `115 Hz` (below `125 Hz` native Nyquist) removes unphysical leakage without imposing artificial spikes. | Minimal risk if cutoff stays strictly outside active passband (`<6 Hz` and `>115 Hz`). |
| **P4 — Medium (Viewer Scale Consistency)** | **Harmonize `IL 362` RMS normalization constant in `F3_INTERACTIVE_VIEWER`** | Currently cached `IL 362` uses inline RMS (`2504.41`) while viewer `Orig` uses survey RMS (`2482.72`) — a `0.87%` mismatch (`1.00873`). Rescaling loaded `IL 362` cached outputs by `2504.41 / 2482.72` (or displaying `Orig` from the matching cached file) makes `S_diff` exact on `IL 362`. | Zero scientific risk; pure numerical hygiene inside `F3_INTERACTIVE_VIEWER/`. |
| **P5 — Do NOT Change** | **Keep `UNetSmall` architecture, wavelet centering, convolution operator, and one-sided `E4` non-stationary model** | Architecture (`483,153` params), convolution alignment (`0.00e+00` parity, `0.0 ms` lag), and one-sided `E4` onset (`t > 900 ms`, `Q_eff = 85.2`) are all mathematically verified and physically consistent. Replacing them is unwarranted. | Avoiding unnecessary retraining protects reproducibility and validated Stage 5 v2 / Stage 3 benchmarks. |

### Proposed Step-by-Step Implementation Plan (Pending Your Approval)

1. **Step 1 (Isolated Sparsity & Prior-Weight Sensitivity Study — e.g. `notebooks/audit/sparsity_recalibration/`):**
   - Test a small 2D grid (`λ_prior ∈ {0.15, 0.25, 0.35}` × `{current Cauchy, unscaled Cauchy ln(1+(R/σ)²), L1}` with `λ_sparse ∈ {0.05, 0.10, 0.15, 0.25}`) on:
     - **Marmousi2 piecewise `Q=70` ground truth** (true reflectivity correlation, MAE, thin-bed resolution, false-peak rate);
     - **F3 4-well blind LOWO validation** (`F02-1, F03-2, F03-4, F06-1` against BOTH raw 4 ms well reflectivity and 12–78 Hz band-limited well reflectivity);
     - **Pure-noise falsification** (must reject noise rather than turning noise into fake spikes!).
2. **Step 2 (Spectral Leakage Hygiene Test):**
   - Evaluate adding a gentle out-of-band spectral guard (`f > 115 Hz` and `f < 6 Hz`) to `R_est` and verify zero degradation in thin-bed separability while bringing `R_est` super-Nyquist power from `0.99%` to `<0.01%` and closing the `0.375 → 0.398` F02-1 tie gap.
3. **Step 3 (Gate Decision Before Any Production Change):**
   - Promote a revised MAP weighting **only if** it simultaneously improves (a) Marmousi2 ground-truth reflectivity correlation & thin-bed separability without increasing false-peak rate, (b) F3 4-well blind LOWO correlation, and (c) pure-noise stability. Otherwise, retain the validated Stage 5 v2 / Stage 3 `S1_HQ` parameters as the locked production baseline and explicitly present `R_est` as **band-limited relative reflectivity** alongside the sparse-peak & relative-impedance interpretation views.
