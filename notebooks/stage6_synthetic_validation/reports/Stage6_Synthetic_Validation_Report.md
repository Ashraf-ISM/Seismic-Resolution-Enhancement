# Synthetic Ground-Truth Validation vs Real F3 Validation Report

**Project:** Self-Supervised Physics-Guided Seismic Resolution Enhancement with Wavelet Adaptation and Uncertainty-Aware Reflectivity Estimation  
**Validated Models (Strictly Unmodified):**
- **Frozen Stage 4C:** `notebooks/outputs/stage4c/unet_4c_best.pt` (`UNetSmall`, 483,153 params, SHA-256 `a69f2d108ffb29bb...`)
- **Stage 5 v2:** `full_reg_tapered_edge_tvt`, `lam_tvt = 0.25`, `no_clip`, dual outputs `(S_enh, R_est, R_uncertainty, R_confidence, R_mask)`

**Scope:** Controlled ground-truth validation across 90 independent synthetic geological models (`Track A`, `Track B`, `Track D`) plus reused controlled thin-bed benchmarks (`Track C`, 1,120 rows), paired directly against verified real F3 Stage 6 validation results. All 20 protected project assets are SHA-256 verified unmodified.

---

## 1. Experimental Design & Strict Physical Conventions

### Four Independent Synthetic Validation Tracks (Zero Training Overlap)

| Track | Source & Sample Size | Independence from Stage 4C Train (`seeds 2,000,000–2,000,399`) | Scientific Role |
|---|---|---|---|
| **Track A (Primary In-Domain)** | [seismic_synth.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage-1-synthetic-data/seismic_synth.py) (`F3L` config), **`N = 50`** independent `512 × 256` RGT + Q sections (`seeds 700,000–700,049`) | 100% seed-disjoint held-out test models (forward-operator parity `< 1e-4`) | Primary model-level statistical test (`SNR 2–20 dB`, `30% Q`, `phase ±20°`, folds/faults) + 6-member blind uncertainty calibration vs actual error |
| **Track B (Cross-Domain & Thin-Bed)** | [data/synthetic/corrected_dataset/](file:///home/ashraf/Desktop/seismic_resolution_enhance/data/synthetic/corrected_dataset), **`N = 30`** independent `512 × 256` sections (`6` ordinary + `24` thin-bed at `4, 8, 12, 16, 24, 32 ms`) | 100% unseen dataset (Stage 4C never trained on `corrected_dataset`) | Cross-domain generalization (`f_dom 15–40 Hz`, sparse reflectors) — closest synthetic analog to real-field domain shift |
| **Track C (Reused Controlled `4–32 ms`)** | [task4_thinbed_v2_detailed.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5/corrected_validation/tables/task4_thinbed_v2_detailed.csv) (`1,120` rows, NOT rerun) | Analytical 2-reflector ground truth (`4, 8, 12, 16, 20, 24, 32 ms`) | Exact Rayleigh two-peak separability across 4 bed polarities × 4 SNRs × 2 wavelets (`S1, S2`) for both `S_enh` and `R_est` |
| **Track D (OOD Stress Test)** | [test_ood_sections.npz](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage-1-synthetic-data/data/test_ood_sections.npz), **`N = 10`** sections (`seeds 900,000–900,009`; verified forward parity `3.28e-08`) | 100% unseen extreme OOD (`14–20 Hz`, `Q ∈ [20, 50]`, `SNR 0.3–6.3 dB`, `±45°` phase) | Stress-testing failure ceilings (reported separately with explicit small-N caveat) |

### Consistent Physical Conventions & Domain Separation
- **Normal polarity (`+1`):** All synthetic sections satisfy `S_clean = W_true * R_true` with positive central peak on `W_true` (contrasting explicitly with F3's reversed polarity `-1`).
- **Identical prior scaling (`alpha_4c_blind`):** Frozen 4C, **KnownW (oracle wavelet upper bound)**, and **BlindStat (blind autocorrelation wavelet from `S_noisy` alone)** receive the exact same unmodified Stage 5 v2 blind prior `R_prior = alpha_4c_blind * R_4c_raw` — ensuring the wavelet operator is the sole experimental difference between `KnownW` and `BlindStat`.
- **Exact analytical reflectivity scaling:** `W_op = c_w * W_peak` (`|W_op(f)| = 1` over active passband matching `W_target` flat passband `12–78 Hz`), so `R_est_phys = c_w * R_est` converts back to exact `R_true` units with zero fitted gain.
- **Strict domain separation & interior evaluation:** Reflectivity predictions (`R_4c`, `R_est`) are evaluated ONLY against `R_true`; seismic predictions (`S_enh`, `S_rec`) are evaluated ONLY against clean broadband target `S_target_true = W_target * (R_true / c_known)` and noise-free input `S_clean`, strictly inside the unattenuated valid interior `[56 : nt - 56]` (`112–912 ms`).
- **Statistical inference:** All paired bootstrap 95% confidence intervals (`10,000` resamples) are computed across **independent geological models** (never pixels or traces).

---

## 2. Track A Results — Primary In-Domain Ground-Truth Validation (`N = 50` Models)

| Domain | Metric | Noisy Input | Frozen 4C | Stage 5 v2 `KnownW` (Oracle) | Stage 5 v2 `BlindStat` (Blind) | `KnownW − 4C` [95% Boot CI] | `BlindStat − 4C` [95% Boot CI] |
|---|---|---:|---:|---:|---:|---|---|
| **Reflectivity (`vs R_true`)** | Pearson `r` (↑) | — | 0.7116 | **0.7155** | 0.7046 | `+0.0039 [-0.0025, +0.0102]` | `-0.0070 [-0.0129, -0.0013]` |
| | NRMSE (↓) | — | 0.7024 | **0.6942** | 0.7200 | `-0.0082 [-0.0254, +0.0073]` | `+0.0176 [-0.0002, +0.0345]` |
| | MAE (↓) | — | 0.1910 | **0.1908** | 0.1986 | `-0.0002 [-0.0051, +0.0043]` | `+0.0076 [+0.0031, +0.0122]` |
| | SNR (dB, ↑) | — | 3.17 | **3.35** | 3.00 | `+0.18 [-0.05, +0.44]` | `-0.17 [-0.39, +0.07]` |
| | Amp Ratio (`1.0` ideal) | — | **0.5386** | 0.5028 | 0.5176 | `-0.0358 [-0.0632, -0.0106]` | `-0.0211 [-0.0571, +0.0129]` |
| | Detector `F1` (`±2 ms`, ↑) | — | **0.6332** | 0.6136 | 0.6045 | `-0.0196 [-0.0337, -0.0064]` | `-0.0287 [-0.0438, -0.0144]` |
| | False Peak Rate (↓) | — | 0.3455 | **0.3436** | 0.3688 | `-0.0019 [-0.0230, +0.0184]` | `+0.0233 [-0.0007, +0.0474]` |
| | Missed Reflector Rate (↓) | — | **0.3537** | 0.3683 | 0.3645 | `+0.0145 [+0.0011, +0.0296]` | `+0.0108 [-0.0018, +0.0250]` |
| | Peak Loc. Error (ms, ↓) | — | 1.085 | **1.070** | 1.082 | `-0.015 [-0.024, -0.007]` | `-0.003 [-0.009, +0.003]` |
| **Broadband Seismic (`vs S_target`)** | Pearson `r` (↑) | 0.8380 | 0.8801 | **0.8844** | 0.8732 | `+0.0043 [-0.0036, +0.0120]` | `-0.0069 [-0.0138, -0.0004]` |
| | NRMSE (↓) | 0.5575 | 0.4978 | **0.4727** | 0.4995 | **`-0.0251 [-0.0421, -0.0092]`** | `+0.0017 [-0.0098, +0.0133]` |
| | SNR (dB, ↑) | 5.42 | 6.31 | **7.08** | 6.44 | **`+0.77 [+0.38, +1.20]`** | `+0.13 [-0.10, +0.37]` |
| | Coherence `60–95 Hz` (↑) | 0.6301 | 0.7044 | **0.7207** | 0.7079 | **`+0.0163 [+0.0079, +0.0244]`** | `+0.0035 [-0.0047, +0.0115]` |
| | Coherence `95–120 Hz` (↑) | 0.2176 | 0.5127 | **0.5264** | 0.5124 | **`+0.0137 [+0.0071, +0.0201]`** | `-0.0004 [-0.0086, +0.0072]` |
| **Input-Band Denoising (`vs S_clean`)** | Forward `rec_snr` (dB, ↑) | 10.65 | 9.03 | **11.92** | **11.98** | **`+2.90 [+2.09, +3.73]`** | **`+2.96 [+2.15, +3.79]`** |

### Track A Stratified Regime Dependence (`trackA_stratified_analysis.csv`)
Pooling all 50 in-domain models masks a crisp physical crossover:
- **SNR Crossover:** At **Low SNR (`< 8 dB`, `N = 19`)**, supervised Frozen 4C beats stationary Stage 5 v2 (`refl_r 0.696 vs 0.682 / 0.667`; `bb_snr 5.34 vs 5.08 / 4.66 dB`). At **Medium SNR (`8–14 dB`, `N = 15`)** and **High SNR (`≥ 14 dB`, `N = 16`)**, **BOTH `KnownW` and `BlindStat` beat Frozen 4C** (`bb_snr` at High SNR: `8.96 dB` KnownW / `8.06 dB` BlindStat vs `7.23 dB` 4C; `60–95 Hz` coherence `0.767 / 0.757` vs `0.733`; `rec_snr 17.02 / 17.01` vs `11.00 dB`).
- **Q-Attenuation Crossover:** On **stationary models (`Q = off`, `N = 36`)**, `KnownW` clearly outperforms Frozen 4C (`bb_snr 8.27 vs 7.08 dB`, `+1.19 dB`; `refl_r 0.745 vs 0.734`; `60–95 Hz` coherence `0.762 vs 0.736`). On **attenuated models (`Q = on`, `N = 14`)**, Frozen 4C outperforms stationary Stage 5 v2 (`bb_snr 4.32 vs 4.03 / 4.07 dB`; `refl_r 0.653 vs 0.640 / 0.638`) because Frozen 4C learned Q-compensation during supervised training while Stage 5 v2 assumes a stationary wavelet.
- **Wavelet Phase Sensitivity (`|φ| ≥ 1°`, `N = 20`):** Knowing true phase (`KnownW`) delivers a **`+1.46 dB`** broadband SNR gain over 4C (`7.98 vs 6.52 dB`, `refl_r 0.727 vs 0.713`), whereas zero-phase `BlindStat` cannot undo unknown phase (`refl_r 0.706`), directly quantifying the value of phase calibration.

---

## 3. Track B Results — Cross-Domain Generalization & Blind Thin-Bed Validation (`N = 30` Models)

On completely unseen cross-domain sections (`data/synthetic/corrected_dataset/`: `6` ordinary + `24` thin-bed models, `f_dom 15–40 Hz`, sparse interfaces — **the closest synthetic analog to real F3 domain shift**), **BOTH `KnownW` and `BlindStat` outperform Frozen 4C on 30/30 (`100%`) independent models** across every core waveform & resolution metric (paired bootstrap `p < 0.0001`):

| Domain | Metric | Noisy Input | Frozen 4C | Stage 5 v2 `KnownW` | Stage 5 v2 `BlindStat` | `KnownW − 4C` [95% CI] | `BlindStat − 4C` [95% CI] |
|---|---|---:|---:|---:|---:|---|---|
| **Reflectivity (`vs R_true`)** | Pearson `r` (↑) | — | 0.4708 | **0.5376** | **0.5185** | **`+0.0668 [+0.0598, +0.0737]`** | **`+0.0477 [+0.0427, +0.0529]`** |
| | NRMSE (↓) | — | 1.5368 | **0.8414** | **0.9245** | **`-0.6954 [-0.8835, -0.5144]`** | **`-0.6123 [-0.7660, -0.4611]`** |
| | SNR (dB, ↑) | — | -3.15 | **+1.53** | **+0.80** | **`+4.67 [+3.65, +5.66]`** | **`+3.94 [+3.16, +4.70]`** |
| | Detector `F1` (↑) | — | 0.4028 | **0.6058** | **0.5800** | **`+0.2030 [+0.1117, +0.2885]`** | **`+0.1773 [+0.1122, +0.2390]`** |
| | False Peaks / Trace (↓) | — | 39.50 | **2.52** | **12.04** | **`-36.98 [-48.26, -26.14]`** | **`-27.46 [-35.24, -20.03]`** |
| **Broadband Seismic (`vs S_target`)** | Pearson `r` (↑) | 0.7404 | 0.7358 | **0.8215** | **0.8003** | **`+0.0857 [+0.0754, +0.0960]`** | **`+0.0645 [+0.0575, +0.0714]`** |
| | SNR (dB, ↑) | 3.86 | 3.79 | **5.82** | **5.23** | **`+2.03 [+1.59, +2.53]`** | **`+1.44 [+1.12, +1.79]`** |
| | Coherence `60–95 Hz` (↑) | 0.4823 | 0.4717 | **0.5153** | **0.5091** | **`+0.0436 [+0.0290, +0.0569]`** | **`+0.0374 [+0.0251, +0.0490]`** |
| | Amp Ratio (`1.0` ideal) | 0.5703 | 0.5669 | **0.6237** | **0.6084** | **`+0.0569 [+0.0469, +0.0667]`** | **`+0.0415 [+0.0333, +0.0496]`** |
| **Input-Band (`vs S_clean`)** | Forward `rec_snr` (dB, ↑) | 14.70 | 6.76 | **14.43** | **14.92** | **`+7.67 [+7.16, +8.15]`** | **`+8.15 [+7.35, +8.95]`** |

**Thin-Bed Separation Summary (`Track B` + Reused `Track C` `4–32 ms`, Figure 6):**
- **Track C (Reused Controlled `4, 8, 12, 16, 20, 24, 32 ms`, 1,120 rows):**
  - *Band-limited seismic (`S_enh`):* Min separation improves `20 → 12 ms` (`W=S1`, SNR `1.68 → 7.61 dB`) and `12 → 8 ms` (`W=S2`, SNR `3.05 → 10.48 dB`).
  - *Reflectivity domain (`R_est`):* Resolves **`72.9%`** of `8 ms` beds (`0.048` false/tr) under `W=S2` — demonstrating higher resolution in `R_est` before re-convolution with `W_target` (which imposes an `8 ms` same-polarity Rayleigh cap `valley/peak = 0.912`).
- **Track B (`24` blind thin-bed sections at `4, 8, 12, 16, 24, 32 ms`):** Across **every spacing**, `KnownW > BlindStat > Frozen 4C` in both reflectivity correlation (`+0.05 to +0.09`) and broadband seismic correlation (`+0.06 to +0.11`) / SNR (`+0.55 to +2.59 dB`), while `KnownW` lowers 16 ms localization error from `2.24 → 1.76 ms` (reflectivity) and `1.75 → 1.25 ms` (seismic). *(Note: Track B contains only opposite-polarity thin beds, so simple sign-reversal separation saturates near `1.00`; Track C provides the strict multi-polarity Rayleigh separability metric.)*

---

## 4. Track D Results — Out-of-Distribution Stress Test (`N = 10` Extreme OOD Models, Reported Separately)

On `test_ood_sections.npz` (`14–20 Hz`, `Q ∈ [20, 50]`, `SNR 0.3–6.3 dB`, `±45°` phase — **small `N = 10` stress check**):
- **All methods degrade severely** (`refl_corr`: `0.226` 4C, `0.252` KnownW, `0.221` BlindStat; `bb_snr`: `0.38`, `0.44`, `0.35 dB`; coherent recovery above `35 Hz` collapses to `~0.01`).
- Even under extreme OOD stress, `KnownW` outperforms Frozen 4C in `refl_corr` (`+0.026`), `refl_snr` (`+0.27 vs -1.53 dB`), `10–35 Hz` coherence (`0.639 vs 0.575`), and `rec_snr` (`4.89 vs 1.94 dB`, `10/10` models), whereas zero-phase `BlindStat` loses `refl_corr` (`-0.005`) due to uncorrected `±45°` phase errors — cleanly confirming Stage 6 Task 4 falsification (`F07`, `F08`).

---

## 5. Uncertainty Validation Against Actual Ground-Truth Error (`Track A`, `N = 50` Models)

Directly validating Stage 5 v2's blind 6-member uncertainty (`R_uncertainty`, `R_confidence`, `R_mask`) against **actual pixel-wise ground-truth error `|R_est − R_true|`** (Figure 5) reveals three critical findings:
1. **High-Confidence Mask (`R_mask`) Strongly Separates Accurate vs Inaccurate Predictions:** Covering `54.2%` of interior pixels and retaining `82.7%` of strong reflectors (`≥ 85th pct`), **`R_mask` elevates reflectivity correlation from `0.339` (outside mask) to `0.763` (inside mask)**, reduces NRMSE from `0.943` to `0.666`, and lifts polarity sign agreement from `62.2%` to **`84.7%`**.
2. **Phase Uncertainty Dominates Spectral Uncertainty (`~10×`):** Across 50 independent models, **phase uncertainty (`mean σ_phase = 0.0595`)** is `9.8×` larger than blind spectral-window spread (`mean σ_spectrum = 0.0061`), alongside aleatoric residual uncertainty (`mean σ_residual = 0.0402`).
3. **Monotonic Ranking, Under-Dispersed Absolute Scale (Honest Calibration Finding):** Across 10 uncertainty deciles, actual mean `|R_est − R_true|` rises **strictly monotonically** from `0.138` (decile 1) to `0.267` (decile 10) with positive pixel-wise rank correlation (`Spearman ρ = 0.212` for `R_uncertainty`, `0.215` for `σ_phase`, `0.133` for `σ_residual`). However, predicted `R_uncertainty` (`mean 0.077`) under-estimates total absolute error (`mean 0.199`) because it captures wavelet + residual uncertainty rather than unrecoverable bandwidth-loss nullspace error.

---

## 6. Combined Synthetic Ground-Truth vs Real F3 Validation Scorecard

> **Critical Methodological Distinction:** Synthetic validation evaluates against **exact noise-free `R_true` and clean broadband targets (`S_target_true`)** with zero TDR error. Real F3 validation has **no noise-free ground truth** and relies on **TDR-uncertain 4-well synthetics (`10.8–36.5 ms` TDR-A vs TDR-B divergence)** and forward-model reconstruction consistency (`S_rec` vs `S_obs`). Do not equate absolute numbers across these two columns; compare **directional behavior and cross-domain consistency**.

| Metric | Syn. Track A (`N=50`) 4C | Syn. Track A `KnownW` / `BlindStat` | Syn. Track B (`N=30`) 4C | Syn. Track B `KnownW` / `BlindStat` | Real F3 Stage 4C (Aligned) | Real F3 Stage 5 v2 (`S1` / `S2`) |
|---|---:|---:|---:|---:|---:|---:|
| **Reflectivity `r` (Syn) / 4-Well TDR-B `r` (F3)** | 0.712 | **0.716** / 0.705 | 0.471 | **0.538** / **0.519** | 0.362 | **0.395** (LOWO `0.391`) / 0.376 |
| **Broadband `r` (Syn) / Forward Recon `r` (F3)** | 0.880 | **0.884** / 0.873 | 0.736 | **0.822** / **0.800** | 0.825 | **0.957** / **0.990** |
| **NRMSE (Broadband Syn / Recon F3, ↓)** | 0.498 | **0.473** / 0.500 | 0.659 | **0.539** / **0.571** | 0.609 | **0.295** / **0.143** |
| **SNR (dB) (Broadband Syn / Track C Thin-Bed)** | 6.31 | **7.08** / 6.44 | 3.79 | **5.82** / **5.23** | 1.68 (`W=S1`) | **7.61** (`S1`) / **10.48** (`S2`) |
| **High-Freq Coherence (`60–95 Hz`, ↑)** | 0.704 | **0.721** / 0.708 | 0.472 | **0.515** / **0.509** | 0.231 | **0.305** (LOWO `0.291`) / 0.219 |
| **Thin-Bed Min Sep (Track C, ms) / ACF FWHM (F3)** | 7.58 ms (FWHM) | 7.69 / 7.54 ms | 20.0 ms (Track C S1) | **12.0 ms** (`S1`) / **8.0 ms** (`S2`) | 6.60 ms (FWHM) | **6.41** / 6.75 ms |
| **Amplitude Preservation (`1.0` ideal)** | **0.764** | 0.746 / 0.740 | 0.567 | **0.624** / **0.608** | 1.167 (`>5` bright) | **0.992** / **0.972** |

---

## 7. Objective Answers to the 8 Core Scientific Questions

1. **Does Stage 5 v2 outperform Frozen Stage 4C?** **Yes decisively under domain shift (`Track B`: 30/30 models, `+4.67 dB` KnownW / `+3.94 dB` BlindStat reflectivity SNR, `+2.03 / +1.44 dB` broadband SNR) and on Track A medium/high SNR (`≥ 8 dB`), stationary (`Q=off`), and phase-rotated (`KnownW`) regimes.** Conversely, **Frozen 4C outperforms Stage 5 v2 on in-domain low-SNR (`< 8 dB`) and non-stationary `Q=on` models**, as well as Track A detector `F1` (`0.633 vs 0.614 / 0.605`) and reflectivity amplitude ratio (`0.539 vs 0.503`).
2. **Does it recover reflector locations more accurately?** **Yes modestly (`KnownW` Track A `1.070 vs 1.085 ms`, `p = 0.0004`; Track B `BlindStat` `1.038 vs 1.060 ms`, `p = 0.027`; Track B 16 ms thin beds `2.24 → 1.76 ms` refl / `1.75 → 1.25 ms` seismic).**
3. **Does it preserve true amplitudes?** **No artificial amplitude inflation occurs (Figure 4).** On cross-domain Track B seismic, Stage 5 v2 improves amplitude fidelity (`0.567 → 0.624` KnownW / `0.608` BlindStat). On in-domain Track A, both 4C and Stage 5 v2 exhibit conservative amplitude damping (`refl_amp_ratio 0.50–0.54`, `bb_amp_ratio 0.74–0.76`), slightly stronger in Stage 5 v2 under Q attenuation.
4. **Does it improve thin-bed detection?** **Yes — in both reflectivity and seismic domains** (`Track C`: `20 → 12 ms` S1, `12 → 8 ms` S2, `72.9%` at `8 ms` in raw `R_est`; `Track B`: consistent gains across all `4–32 ms` spacings).
5. **Does it recover useful high-frequency information?** **Yes — verified statistically against ground truth in `60–95 Hz` (`+0.016` Track A KnownW, `+0.044 / +0.037` Track B, all `p ≤ 0.0002`) and `95–120 Hz` (`+0.014` Track A KnownW, `+0.036 / +0.024` Track B) with `0.0%` energy above `125 Hz`.**
6. **Does it introduce false reflectors or amplify noise?** **On cross-domain Track B, it eliminates `94%` of Frozen 4C's false peaks (`39.50 → 2.52` KnownW, `12.04` BlindStat).** On in-domain Track A, `KnownW` matches 4C (`34.4% vs 34.6%`), while zero-phase **`BlindStat` slightly increases false peaks (`15.76 vs 13.64 / trace`, `p = 0.028`)** when true phase is non-zero or SNR `< 8 dB`.
7. **Are improvements consistent across independent geological models?** **100% consistent (`30/30` models) on cross-domain Track B; regime-dependent on in-domain Track A (`76%` win `rec_snr`, `72%` win `60–95 Hz` coherence, split cleanly by SNR ≥ 8 dB and Q=off vs Q=on).**
8. **Do synthetic improvements support the real F3 validation conclusions?** **Yes — strongly.** Real F3 sits in the cross-domain wavelet/geology regime mirrored by Track B (where Frozen 4C suffers domain shift and Stage 5 v2 delivers large physics-consistency, `60–95 Hz` coherence, and false-peak suppression gains), while Track A `Q=on` and Track D OOD directly confirm F3's documented deep-Q and phase-mismatch limits — completing a unified, conference-ready scientific narrative.
