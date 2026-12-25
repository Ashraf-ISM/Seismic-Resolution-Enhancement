# Stage 2 Research Report: Non-Stationary Wavelet Investigation, Mathematical Formulation, and Anti-Overfitting Evaluation (E0 vs. E1–E4)

**Project:** Self-Supervised Physics-Guided Seismic Resolution Enhancement — F3 North Sea Dataset  
**Stage:** Stage 2 — Research, Literature Investigation, Mathematical Formulation, Prototype Benchmarking & Experimental Design (**Strictly Read-Only w.r.t. Production; 20/20 Protected Files SHA-256 Verified**)  
**Prerequisite Audit:** [WAVELET_STATIONARITY_AUDIT.md](file:///home/ashraf/Desktop/seismic_resolution_enhance/WAVELET_STATIONARITY_AUDIT.md)  
**Research Directory:** [notebooks/audit/non_stationary_wavelet/](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/)

---

## Executive Summary & Final Stage 2 Scientific Verdict

> [!IMPORTANT]
> **FINAL STAGE 2 DECISION: RETAIN THE VALIDATED STATIONARY BASELINE (`E0`, Stage 5 v2) FOR PRODUCTION F3 PROCESSING.**  
> Across all ten anti-overfitting validation pillars and five pre-registered acceptance gates, **no non-stationary candidate (`E1–E4`) demonstrates a statistically and physically defensible net improvement over stationary `E0` on real F3 field data.**  
> - **Why non-stationary physics works in theory (and on controlled synthetics):** On controlled un-gained constant-$Q$ synthetics (`Q = 70` with causal Kolsky–Futterman dispersion, `12 dB` colored noise), our hybrid $Q$-regularized model **`E4_HybridQ_CausalKF`** decisively beats stationary `E0` (`+1.20 dB` full-section broadband SNR, `+0.39 dB` deep broadband SNR, `wav_corr` rising from `0.9651` to `0.9964`) with **zero stationary overfitting** on `Q = ∞` (`0.00 dB` reflectivity SNR loss) and **zero deep noise blow-up** on pure noise (`0.57×` deep `60–100 Hz` suppression).  
> - **Why real F3 does NOT justify replacing `E0` in production today:** On real F3 blind Leave-One-Well-Out (LOWO) 4-well ties (`600–1300 ms`, fixed `0 ms` shift) and unseen 3-inline transfer (`IL 244, 442, 722`), **zero** candidates improve 4-well broadband correlation over `E0_LOWO_Stationary` (`0.3756`), **all** `E2–E4` candidates increase unseen-inline deep forward NRMSE (`0.3507 → 0.3789–0.3950`) and slightly decrease deep lateral reflectivity continuity (`0.8767 → 0.8514–0.8670`), and the temporal smoothness sweep ($\lambda_t: 0 \to 10 \to \infty$) improves monotonically as the model approaches the stationary limit!  
> - **Sole Conditional Stage 3 Candidate (Optional Deep-Zone Research Only):** If the project later chooses to open an **isolated experimental deep-section (`> 1000 ms`) or low-$Q$ research track**, **`E4` (Hybrid $Q$-Regularized + Causal Kolsky–Futterman Dispersion, locally estimated per inline and restricted to a one-sided onset below `t_onset = 1000 ms`)** is unambiguously the strongest and safest candidate—matching `E0` in blind 4-well broadband correlation (`0.3756`) while raising `60–95 Hz` blind well coherence (`0.3157 → 0.3247`, including `+0.0375` at `F02-1` and `+0.0175` at `F06-1`).

---

## 1. Scientific Motivation Grounded in Stage 1 Audit

Our Stage 1 audit ([WAVELET_STATIONARITY_AUDIT.md](file:///home/ashraf/Desktop/seismic_resolution_enhance/WAVELET_STATIONARITY_AUDIT.md)) established five verified physical facts about the F3 North Sea dataset and existing Stage 5 v2 pipeline:

1. **Current Pipeline Is 100% Globally Stationary:** `physics_guided_model_v2.py` applies a single fixed 61-sample (`120 ms` at `2 ms`) kernel via `F.conv1d` across every TWT sample, crossline, and inline.
2. **Real Vertical Spectral Attenuation Occurs Below `~1050 ms`:** Across `IL 244, 362, 442, 722`, seismic spectral centroid stays nearly flat from `200–1000 ms` (`48.11 → 46.20 Hz`) and then drops sharply to **`32.48 Hz`** at `1300–1640 ms` (`-15.63 Hz`, `5×` drop in `60–95 Hz` energy). Because deep well reflectivity in `F03-2` and `F03-4` remains strongly blue (`88–90 Hz` centroid at `1300–1600 ms`), this softening cannot be explained away solely by thicker deep layering—it reflects genuine effective attenuation ($1/Q_{\text{eff}} = 1/Q_{\text{intr}} + 1/Q_{\text{strat}}$, O'Doherty & Anstey, 1971) with noise-floor-aware spectral-ratio estimates:
   - `IL 244` (`F06-1`): $Q_{\text{eff}} = 79.9$ ($R^2 = 0.834$)
   - `IL 362` (`F02-1`): $Q_{\text{eff}} = 83.0\text{--}85.2$ ($R^2 = 0.816\text{--}0.827$)
   - `IL 442` (`F03-4`): $Q_{\text{eff}} = 109.8$ ($R^2 = 0.738$)
   - `IL 722` (`F03-2`): $Q_{\text{eff}} = 292.6$ ($R^2 = 0.351$, confirming lateral heterogeneity!)
3. **Post-Stack Gain Recovery Equalizes F3 Trace RMS Across Depth:** Stage 2 measured F3 seismic RMS across `[200–600, 600–1000, 1000–1300, 1300–1640] ms`: `IL 362` = `[0.887, 0.971, 1.057, 0.982]`, `IL 244` = `[1.012, 0.924, 1.029, 1.150]`, `IL 442` = `[0.968, 0.958, 1.106, 0.841]`, `IL 722` = `[0.955, 0.904, 1.073, 0.983]`. Unlike raw un-gained seismic, migrated F3 traces do **not** decay exponentially in overall amplitude; attenuation manifests strictly as **spectral-shape tilt + potential phase dispersion**, requiring constant-$L_2$-energy (`gain_balanced=True`) wavelet normalization on field data.
4. **Phase Non-Stationarity Is NOT Identifiable From Seismic Alone:** Stage 1 measured `±19°–69°` kurtosis-phase block scatter, and deep well-tie apparent phase is confounded with `8–12 ms` checkshot/TDR drift. Consequently, **free per-window phase estimation is scientifically disqualified**.
5. **Base-Wavelet Error vs. Non-Stationarity Error:** Stage 1 proved `PG-Well` (`S1`) leaves large coherent residuals (`res_lat_corr = 0.54–0.81`) primarily due to its global `~50 Hz` spectral notch (low centroid `34.4 Hz`), whereas `PG-Stat` (`S2`) carries a blue-reflectivity spectral bias (`59.8 Hz`). Stage 2 tests whether non-stationary wavelet adaptation overcomes these limitations or collides with them.

---

## 2. Literature Foundation & Candidate Models (E0–E4)

Full literature review with verified citations (Kolsky 1956; Futterman 1962; O'Doherty & Anstey 1971; Kjartansson 1979; Tonn 1991; Stockwell et al. 1996; Margrave 1998; Walden & White 1998; Wang 2006; Zhang & Ulrych 2007; van der Baan 2008; Margrave et al. 2011; Chai et al. 2014; Gholami 2015) is documented in [LITERATURE_REVIEW.md](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/LITERATURE_REVIEW.md). Full mathematical equations, operators, regularizers, identifiability limits, and complexity bounds are documented in [MATHEMATICAL_FORMULATION.md](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/MATHEMATICAL_FORMULATION.md).

All five operators share the exact unit-tested differentiable non-stationary convolution engine [nonstationary_models.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/scripts/nonstationary_models.py) (`max_err = 9.54e-7` vs. exact dense matrix $\mathbf{G}\mathbf{r}$; `5.36e-7` vs. stationary Stage 5 v2 `fftconvolve`; `Q_causality = OK`) and the exact Stage 5 v2 MAP solver with frozen Stage 4C prior (`unet_4c_best.pt`):

| Model | Physical Mechanism | Effective Wavelet DOF | Phase Treatment (Task 5) | Key Risk / Limitation |
|---|---|---:|---|---|
| **E0** | Stationary calibrated base $w_0$ | `0` | Fixed calibrated | Ignores deep attenuation (`>1050 ms`) |
| **E1** | Overlapping sliding-window ACF (`200/300/400 ms`) | `~60–180` | Fixed zero-phase | Blue-reflectivity bias in every window; short-window lag truncation |
| **E2** | Smooth 2D-Tikhonov log-amplitude drift anchored to $w_0$ | `~15–30` | Fixed (or bounded $\pm 15^\circ$ tested) | Can absorb local stratigraphic reflectivity color changes |
| **E3** | Parametric Constant-$Q$ + optional Kolsky–Futterman dispersion | **`1` ($Q_{\text{eff}}$)** | Fixed or causal KF (0 free phase DOF) | Uniform $Q$ over-boosts shallow (`<950 ms`) on piecewise-stationary F3; falls back to `E0` if noise-dominated $Q$ fails |
| **E4** | Hybrid Constant-$Q$ Prior + shrunk Tikhonov residual $\delta(t,f)$ | **`~8–15`** | Fixed or causal KF (0 free phase DOF) | Still amplifies `PG-Well`'s low-centroid notch below `1000 ms` unless base wavelet is improved |

---

## 3. Comprehensive Quantitative Results (10 Anti-Overfitting Validation Pillars)

All results below are exact, apples-to-apples measurements from [run_stage2_research_benchmarks.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/scripts/run_stage2_research_benchmarks.py) (`279.9 s` CPU runtime; `20/20` protected files SHA-256 verified before & after).

### 3.1 Pillars 1–3: Controlled Stationary (`Q = ∞`) & Non-Stationary Constant-$Q$ Ground-Truth Benchmarks

Full per-seed and per-zone data: [table1_synthetic_stationary_and_Q_benchmarks.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/tables/table1_synthetic_stationary_and_Q_benchmarks.csv) | Diagnostic visualization: [fig01_synthetic_stationary_vs_nonstationary_Q.png](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/figures/fig01_synthetic_stationary_vs_nonstationary_Q.png).

Every anchored method (`E0`, `E2`, `E3`, `E4`) receives the **exact same calibrated base wavelet** at $t_{\text{ref}} = 700\,\text{ms}$ and is **strictly blind** to $Q_{\text{true}}$.

#### A. Stationary Anti-Overfitting Check (`Q = ∞`, Mean of 3 Independent Models, Full `160–1320 ms`)

| Method | Full Refl. $r$ | Full Refl. SNR (dB) | Full BB Target SNR (dB) | Wavelet Corr vs. $W_{\text{true}}$ | Gate 1 Status |
|---|---:|---:|---:|---:|---|
| **`E0_Stationary` (Ref.)** | **`0.6572`** | **`2.303`** | **`11.827`** | **`1.0000`** | Reference |
| `E0_BlindStat` | `0.6569` | `2.293` | `11.610` | `0.9970` | Statistical Ref. |
| `E1_SlidingWin300` | `0.6564` | `2.287` | `11.403` (`-0.42 dB`) | `0.9946` | **FAIL (BB SNR)** |
| `E2_SmoothAmp_FixedPh` | `0.6531` (`-0.0041`) | `2.293` | `11.537` (`-0.29 dB`) | `0.9980` | Borderline |
| `E2_SmoothAmp_SmoothPh` | `0.6497` (`-0.0075`) | `2.267` | `10.777` (`-1.05 dB`) | `0.9827` | **HARD FAIL** |
| **`E3_ConstQ` (ZeroPh & KF)** | **`0.6572` (`0.0000`)** | **`2.303` (`0.000`)** | **`11.827` (`0.000`)** | **`1.0000`** | **STRONG PASS** |
| **`E4_HybridQ` (Fixed & KF)** | **`0.6561` (`-0.0011`)** | **`2.303` (`0.000`)** | **`11.810` (`-0.017`)** | **`0.9998`** | **STRONG PASS** |

#### B. Controlled Non-Stationary Constant-$Q$ Ground Truth (Mean of 2 Independent Models per Case)

| Case (`Q_true`, Dispersion) | Method | Full Refl. $r$ | Full Refl. SNR (dB) | Full BB SNR (dB) | Deep Refl. $r$ (`920–1320 ms`) | Deep BB SNR (dB) | Deep Wav. Corr |
|---|---|---:|---:|---:|---:|---:|---:|
| **F3-Like `Q = 70` (Causal KF)** | `E0_Stationary` | `0.5023` | `1.260` | `4.810` | `0.4269` | `3.730` | `0.9651` |
| | `E1_SlidingWin300` | `0.4926` | `1.205` | `4.455` | `0.4097` | `3.340` | `0.9021` |
| | `E2_SmoothAmp_FixedPh` | `0.5204` | `1.365` | `5.720` | `0.4302` | `3.980` | `0.9806` |
| | `E2_SmoothAmp_SmoothPh` | `0.5176` | `1.345` | `5.575` | `0.4255` | `3.835` | `0.9399` |
| | `E3_ConstQ_ZeroPh` | `0.5231` | `1.380` | `5.875` | `0.4302` | `3.925` | `0.9888` |
| | `E3_ConstQ_CausalKF` | `0.5249` | `1.390` | `5.980` | `0.4344` | `4.080` | **`0.9974`** |
| | **`E4_HybridQ_CausalKF`** | **`0.5256`** | **`1.395`** | **`6.005`** | **`0.4348`** | **`4.120`** | `0.9964` |
| **Mild `Q = 100` (Causal KF)** | `E0_Stationary` | `0.5533` | `1.580` | `6.290` | `0.4958` | `5.165` | `0.9803` |
| | `E2_SmoothAmp_FixedPh` | **`0.5729`** | **`1.685`** | **`7.515`** | `0.4891` | **`5.585`** | `0.9892` |
| | `E3_ConstQ_CausalKF` | `0.5646` | `1.645` | `7.065` | `0.4922` | `5.305` | `0.9901` |
| | `E4_HybridQ_CausalKF` | `0.5692` | `1.670` | `7.335` | `0.4926` | `5.560` | **`0.9922`** |
| **Severe `Q = 40` (Causal KF)** | `E0_Stationary` | `0.4212` | `0.015` | `-0.665` | `0.2897` | `1.440` | `0.9155` |
| *(Blind $Q$-est fell back to $\infty$)* | `E1_SlidingWin300` | `0.4161` | `0.005` | `-0.620` | `0.2602` | `1.145` | `0.6744` |
| | **`E2_SmoothAmp_FixedPh`** | **`0.4532`** | **`0.835`** | **`+2.400`** | **`0.3122`** | **`1.660`** | **`0.9412`** |
| | `E3_ConstQ_CausalKF` | `0.4212` | `0.010` | `-0.665` | `0.2897` | `1.440` | `0.9155` |
| | `E4_HybridQ_CausalKF` | `0.4328` | `0.325` | `+0.310` | `0.3002` | `1.560` | `0.9280` |
| **Zero-Phase `Q = 70` (No Disp.)** | `E0_Stationary` | `0.5194` | `1.295` | `3.880` | `0.4814` | `4.630` | `0.9742` |
| | `E3_ConstQ_ZeroPh` | `0.5525` | `1.575` | `6.210` | **`0.4818`** | **`5.180`** | `0.9943` |
| | `E4_HybridQ_FixedPh` | `0.5559` | `1.600` | `6.460` | `0.4812` | `5.170` | `0.9936` |
| | `E4_HybridQ_CausalKF` | `0.5552` | `1.595` | `6.405` | `0.4810` | `5.160` | `0.9914` |

**Key Synthetic Takeaways:**
1. **`E1` fails synthetic ground truth completely** — performing worse than stationary `E0` on `Q = 100`, `Q = 70`, and `Q = 40` deep reflectivity recovery (`0.4097` vs. `0.4269` at `Q = 70`) because unanchored local ACF wavelets lose phase fidelity (`wav_corr = 0.674–0.902`) and inherit noise/blue-reflectivity bias.
2. **Causal Kolsky–Futterman dispersion (`CausalKF`) is mathematically verified and low-risk:** It strictly beats zero-phase attenuation whenever dispersion exists (`Q = 70`: `+0.0044` deep $r$, `+0.15 dB` deep bb SNR, `wav_corr = 0.9974 vs 0.9888`) and costs only `0.01 dB` when true dispersion is absent (`ConstQ_70_AmpOnly`). By contrast, heuristic linear smooth phase (`E2_SmoothAmp_SmoothPh`) degrades BOTH stationary and dispersive synthetics.
3. **`E4_HybridQ_CausalKF` is the dominant synthetic non-stationary architecture:** It wins F3-like `Q = 70` (`+1.20 dB` full bb SNR, `+0.39 dB` deep bb SNR), stays essentially identical to `E0` on `Q = ∞` (`-0.017 dB`), and gracefully rescues `+0.98 dB` on noise-limited `Q = 40` where pure parametric `E3` collapses back to `E0`.

---

### 3.2 Pillar 7: Pure-Noise Falsification (`100%` Colored Noise, `0%` Geological Signal)

Full data: [table2_pure_noise_falsification.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/tables/table2_pure_noise_falsification.csv) | Figure: [fig02_pure_noise_and_deep_stability.png](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/figures/fig02_pure_noise_and_deep_stability.png).

| Method | Shallow `60–100 Hz` Gain | Mid `60–100 Hz` Gain | **Deep `60–100 Hz` Gain** | Deep False Peaks (`>1.5 RMS`)/tr | Gate 3 Verdict (`< 1.0×`) |
|---|---:|---:|---:|---:|---|
| `E0_PGWell` | `0.6741×` | `0.6700×` | `0.6703×` | `3.680` | **PASS** |
| `E0_PGStat` | `0.6912×` | `0.6883×` | `0.6918×` | `4.211` | **PASS** |
| `E1_Sliding300` | `0.6871×` | `0.6833×` | `0.6845×` | `4.359` | **PASS** (noisiest) |
| `E2_SmoothAmp_Well` | `0.6986×` | `0.6579×` | **`0.5416×`** | **`2.633`** | **PASS** |
| `E3_ConstQ_ZeroPh` | `0.6729×` | `0.6572×` | `0.5658×` | `2.797` | **PASS** |
| `E3_ConstQ_CausalKF` | `0.6407×` | `0.6552×` | `0.5789×` | `2.812` | **PASS** |
| `E4_HybridQ_FixedPh` | `0.6833×` | `0.6565×` | `0.5572×` | `2.727` | **PASS** |
| `E4_HybridQ_CausalKF` | `0.6515×` | `0.6541×` | **`0.5698×`** | **`2.781`** | **PASS** |

**Physical Stabilization Finding:** Unlike classical direct inverse-$Q$ filtering (which exponentially amplifies deep high-frequency noise), embedding a non-stationary wavelet inside our Stage 5 v2 MAP solver with the frozen Stage 4C structural prior **actually suppresses deep `60–100 Hz` pure noise even more strongly than stationary `E0` (`0.54–0.58×` vs. `0.67×`, and `2.63–2.81` vs. `3.68` false peaks/trace)**. Because the attenuated deep operator $W_{\text{deep}}(f)$ has near-zero gain at `60–100 Hz`, the MAP data gradient $\mathbf{G}^T(\mathbf{G}R - S_{\text{noise}})$ refuses to chase deep high-frequency noise, letting `R_prior` + Cauchy sparsity damp it cleanly.

---

### 3.3 Pillars 4, 5, 6, 8, 9, 10: Real F3 Independent Four-Well LOWO Validation & Cross-Inline Generalization

Full per-well tables: [table4_f3_fourwell_lowo_validation.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/tables/table4_f3_fourwell_lowo_validation.csv), [table5_f3_crossinline_generalization.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/tables/table5_f3_crossinline_generalization.csv), [table6_f3_fourwell_summary_by_method.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/tables/table6_f3_fourwell_summary_by_method.csv) | Figures: [fig04_f3_time_varying_wavelets_E0_to_E4.png](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/figures/fig04_f3_time_varying_wavelets_E0_to_E4.png), [fig05_f3_fourwell_and_crossinline_generalization.png](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/figures/fig05_f3_fourwell_and_crossinline_generalization.png).

#### A. Strictly Blind 4-Well LOWO Ties (`600–1300 ms`, Fixed `0 ms` Shift) + Unseen 3-Inline Generalization (`IL 244, 442, 722`)

| Method | Transfer Mode | **OpendTect 4-Well BB $r$** | **OpendTect `60–95 Hz` Coh.** | **CS-Drift 4-Well BB $r$** | Unseen 3-IL Shallow NRMSE | Unseen 3-IL Deep NRMSE | Unseen 3-IL Deep Res. Coh. | Unseen 3-IL Deep `R` Lat. Corr |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`E0_LOWO_Stationary` (Ref.)** | Global | **`0.3756`** | `0.3157` | `0.1205` | `0.3782` | **`0.3507`** | `0.6967` | **`0.8767`** |
| `E0_Stat_Stationary` | Global | `0.3603` | `0.2573` | `0.1435` | `0.1763` | `0.1762` | `0.4905` | `0.8725` |
| `E1_Sliding300_IL362` | Frozen `IL 362` | `0.3598` | `0.2532` | `0.1462` | `0.1782` | `0.1858` | `0.4353` | `0.8440` |
| `E2_LOWO_SmoothAmp_IL362` | Frozen `IL 362` | `0.3707` | `0.3134` | `0.1164` | **`0.3684`** | `0.3790` | `0.6768` | `0.8575` |
| `E3_LOWO_ConstQ_ZeroPh_IL362` | Frozen `IL 362` | `0.3698` | `0.3161` | `0.1182` | `0.3741` | `0.3789` | **`0.6575`** | `0.8534` |
| `E3_LOWO_ConstQ_CausalKF_IL362` | Frozen `IL 362` | `0.3738` | **`0.3260`** | **`0.1230`** | `0.4023` | `0.3914` | `0.6716` | `0.8514` |
| `E4_LOWO_HybridQ_FixedPh_IL362` | Frozen `IL 362` | `0.3688` | `0.3112` | `0.1173` | `0.3792` | `0.3793` | `0.6628` | `0.8548` |
| `E4_LOWO_HybridQ_CausalKF_IL362` | Frozen `IL 362` | `0.3730` | `0.3219` | `0.1222` | `0.4074` | `0.3908` | `0.6763` | `0.8530` |
| `E4_LOWO_HybridQ_FixedPh_LocalIL` | Local Inline | `0.3712` | `0.3144` | `0.1192` | `0.3741` | `0.3875` | `0.7012` | `0.8670` |
| **`E4_LOWO_HybridQ_CausalKF_LocalIL`** | **Local Inline** | **`0.3756`** | **`0.3247`** | **`0.1230`** | `0.4004` | `0.3950` | `0.7067` | `0.8662` |
| `E4_Stat_HybridQ_FixedPh_LocalIL` | Local Inline | `0.3553` | `0.2550` | `0.1418` | `0.1747` | `0.1813` | `0.4696` | `0.8446` |

#### B. Per-Well LOWO Breakdown (OpendTect TDR, `600–1300 ms`) Explaining Spatial Heterogeneity

| Well (Inline, Local $Q_{\text{eff}}$) | `E0_LOWO` (BB $r$ / `60–95 Hz`) | `E3_CausalKF_IL362` | `E4_CausalKF_IL362` | `E4_CausalKF_LocalIL` | Physical Interpretation |
|---|---|---|---|---|---|
| **`F02-1`** (`IL 362`, $Q=83.0$) | `0.3908 / 0.3426` | `0.3878 / 0.3789` | `0.3885 / 0.3801` | `0.3885 / 0.3801` | Strong `60–95 Hz` gain (`+0.0375`), tiny BB dip (`-0.0023`) |
| **`F03-2`** (`IL 722`, $Q=292.6$) | **`0.2095 / 0.1566`** | `0.1922 / 0.1349` | `0.1941 / 0.1305` | `0.2041 / 0.1412` | `IL 362` $Q=85$ transfer hurts (`-0.017`); local $Q=293$ recovers most, still below `E0` |
| **`F03-4`** (`IL 442`, $Q=109.8$) | `0.4873 / 0.5445` | `0.4859 / 0.5409` | `0.4881 / 0.5408` | `0.4875 / 0.5410` | Essentially flat (`+0.0002` BB, `-0.0035` HF); note `F03-4` datum conflict remains visible |
| **`F06-1`** (`IL 244`, $Q=79.9$) | `0.4146 / 0.2190` | **`0.4295 / 0.2494`** | `0.4215 / 0.2361` | `0.4221 / 0.2365` | Genuine gain (`+0.0075` to `+0.0149` BB, `+0.0175` to `+0.0304` HF) on high-attenuation inline! |

### 3.4 Why Non-Stationary Models Do NOT Beat Stationary `E0` Globally on Real F3

Four verified empirical mechanisms explain the contrast between clear synthetic constant-$Q$ gains and neutral/mixed real-F3 results:
1. **The Main Reservoir & Well-Tie Window (`600–1050 ms`) Is Nearly Stationary:** F3 spectral centroid drops only `1.9 Hz` from `200–600 ms` (`48.1 Hz`) to `600–1000 ms` (`46.2 Hz`), with rapid attenuation occurring primarily **below `1050 ms`** (`46.2 → 32.5 Hz`). Symmetric $Q$ extrapolation above `950 ms` (`E3` and to a lesser degree `E4`) slightly degrades shallow/upper-mid fit (`unseen shallow NRMSE: 0.3782 → 0.4004–0.4074`).
2. **Base-Wavelet Spectral Notch Dominates Over Depth Attenuation:** `PG-Well` (`S1` / `LOWO`) already has a low centroid (`34.4 Hz`) and a `~50 Hz` spectral notch inherited from 4-well LSQ averaging under TDR uncertainty. Applying an additional $Q \approx 83$ roll-off below `950 ms` drives the deep wavelet centroid down to **`26–28 Hz`** ([fig04](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/figures/fig04_f3_time_varying_wavelets_E0_to_E4.png) Panel F)—**over-attenuating** it relative to real deep F3 data (`32.5 Hz`) and raising deep NRMSE (`0.3507 → 0.3789–0.3950`).
3. **Lateral $Q$ Heterogeneity Breaks Global Single-$Q$ Transfer:** Transferring `IL 362`'s $Q = 85$ wavelet onto laterally softer `IL 722` (where vertical attenuation is weak, $Q_{\text{eff}} = 292.6$) degrades `F03-2` by `-0.0173` in broadband correlation. Local inline adaptation (`E4_LocalIL`) fixes most of this cross-inline damage, proving any future non-stationary model must adapt locally—yet even with local adaptation, 4-well broadband correlation merely **ties** stationary `E0` (`0.3756` vs. `0.3756`).
4. **Monotonic Preference for Stationarity in Regularization Sweep:** On real F3 `IL 362` ([fig03](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/figures/fig03_f3_hyperparameter_design_grid.png) Panel B), increasing temporal smoothness $\lambda_t$ from `0.0 → 10.0 → ∞` (`E0`) improves deep NRMSE (`0.2802 → 0.2431 → 0.2382`), deep reflectivity continuity (`0.9396 → 0.9419 → 0.9496`), and `F02-1` well tie (`0.3861 → 0.3901 → 0.4017`) monotonically.

---

## 4. Comparative Scorecard Against Pre-Registered Go / No-Go Acceptance Gates

Evaluated strictly against the five mandatory gates defined in [VALIDATION_PROTOCOL.md](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/VALIDATION_PROTOCOL.md):

| Acceptance Gate | E0 (Stationary) | E1 (Sliding ACF) | E2 (Smooth Amp) | E3 (Const-Q KF) | E4 (Hybrid-Q KF) |
|---|---|---|---|---|---|
| **Gate 1: No Stationary Overfitting (`Q = ∞`)** | Baseline (`2.30 dB`) | **FAIL** (`bb_SNR -0.42 dB`) | **BORDERLINE** (`-0.29 dB`; SmoothPh **FAIL** `-1.05 dB`) | **PASS** (exact `E0` parity) | **PASS** (`-0.017 dB`, `0.9998`) |
| **Gate 2: Non-Stationary Synthetic Gain (`Q = 40, 70, 100`)** | Baseline | **FAIL** (worse on `Q=70, 100`) | **PASS** (`+0.9–3.1 dB` bb SNR) | **PARTIAL** (strong `Q=70, 100`; collapses to `E0` at `Q=40`) | **STRONG PASS** (best `Q=70` `+1.20 dB`; rescues `Q=40`) |
| **Gate 3: Pure-Noise Stability (`< 1.0×` deep HF)** | **PASS** (`0.67×`) | **PASS** (`0.68×`) | **PASS** (`0.54×`) | **PASS** (`0.58×`) | **PASS** (`0.57×`) |
| **Gate 4: Real F3 Blind 4-Well & Cross-Inline Generalization** | **Baseline** (`r=0.3756`, `60–95=0.3157`, 3-IL `NRMSE_dp=0.351`) | **FAIL** (`r=0.3598`, `60–95=0.2532`) | **FAIL** (`r=0.3707`, `NRMSE_dp=0.379`) | **FAIL** (`r=0.3738`, `NRMSE_sh/dp +0.024/+0.041`, hurts `IL 722`) | **FAIL (Partial)** (`r=0.3756` tie, `60–95 +0.009` on LocalIL, but 3-IL `NRMSE_dp +0.044`, `res_lat_dp +0.010`) |
| **Gate 5: Parsimony & Phase Safety** | **PASS** (`0` extra DOF) | **FAIL** (`60–180` DOF, blue bias) | **PARTIAL** (`15–30` DOF; smooth phase fails) | **PASS** (`1` DOF; shallow reverse-$Q$ distortion) | **PASS** (`8–15` DOF, causal KF, flat shallow) |
| **FINAL GATE VERDICT** | **RETAIN FOR PRODUCTION** | **REJECT** | **REJECT (Diagnostic Only)** | **DO NOT DEPLOY** | **DO NOT DEPLOY TO PROD; SOLE CONDITIONAL STAGE 3 CANDIDATE** |

---

## 5. Risks, Limitations & Honest Scientific Recommendations

### Principal Risks & Limitations
1. **Unknown Field Processing History:** Post-stack migrated F3 seismic has undergone proprietary spherical-divergence/AGC gain recovery and possibly partial $Q$/phase filtering; assuming pure uncompensated Kolsky–Futterman physics throughout `200–1640 ms` risks double-compensating shallow sections.
2. **Shallow-Biased Well Calibration Coverage:** Most reliable sonic/density/TDR tie intervals lie inside `600–1300 ms`, leaving `> 1350 ms` (where attenuation is strongest) sparsely constrained by independent well ground truth.
3. **Noise-Limited $Q$ Estimation Below `Q ≈ 45`:** Under severe attenuation + broadband noise (`Q = 40`, `12 dB`), two-window spectral-ratio regression can still drop below $R^2 = 0.30$ and fall back to stationary `Q = ∞` (which `E4` mitigates gracefully via $\delta(t, f)$, whereas `E3` cannot).

### Actionable Scientific Recommendations
1. **Primary Recommendation (Production & Conference Presentation): Retain Stationary Stage 5 v2 (`E0`) as the Authoritative F3 Baseline.**  
   Presenting both the Stage 1 stationarity audit and Stage 2 anti-overfitting benchmark directly strengthens the conference presentation: it demonstrates scientific maturity by proving **quantitatively** why a stationary physics-guided wavelet (`PG-Well` + `PG-Stat` envelope) remains the optimal parsimonious choice across F3's `600–1300 ms` primary reservoir window, even after rigorous testing of sliding-window, smooth-spectral, constant-$Q$, and hybrid-$Q$ alternatives.
2. **Higher-Leverage Scientific Priority Before Any Non-Stationary Upgrade:** The single largest remaining bottleneck on F3 is **NOT** vertical attenuation—it is the **`~50 Hz` spectral notch and `8–12 ms` TDR uncertainty in the global `PG-Well` base wavelet** (`NRMSE 0.345` vs. `PG-Stat`'s `0.151`, a `0.194` gap compared to `0.000–0.010` from non-stationarity!). Improving multi-well TDR alignment (including resolving the `F03-4` datum conflict) or constructing a notch-regularized hybrid well/statistical base wavelet will yield far larger real-F3 gains than non-stationary operators alone.
3. **Optional Conditional Stage 3 Track (ONLY Upon Explicit User `"GO FOR IMPLEMENTATION"`):** If you explicitly decide to explore non-stationary enhancement for **deep sub-clinoform / salt-flank targets (`> 1000 ms`)** or **heavily attenuating external datasets (e.g., low-$Q$ gas clouds or Marmousi viscoacoustic synthetics)**, implement an isolated experimental module (`notebooks/stage5_nonstationary/`) based solely on **`E4` (Hybrid $Q$-Regularized + Causal Kolsky–Futterman Dispersion, locally estimated per inline, with a strictly one-sided piecewise onset below `t_onset = 1000 ms`)** so `200–1000 ms` stays bit-for-bit identical to validated `E0`.

---

## 6. Complete Stage 2 Deliverables Index & Preservation Check

All **20/20 protected project files** (`unet_4c_best.pt`, Stage 4E wavelets, Stage 5 v1/v2 scripts & outputs, Stage 6 configs & outputs) passed pre- and post-execution **SHA-256 verification (`20/20` untouched)**.

1. **Master Research Report:** [NON_STATIONARY_WAVELET_RESEARCH.md](file:///home/ashraf/Desktop/seismic_resolution_enhance/NON_STATIONARY_WAVELET_RESEARCH.md)
2. **Literature Review:** [LITERATURE_REVIEW.md](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/LITERATURE_REVIEW.md)
3. **Mathematical Formulation:** [MATHEMATICAL_FORMULATION.md](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/MATHEMATICAL_FORMULATION.md)
4. **Experimental Design & Sweep Analysis:** [EXPERIMENTAL_DESIGN.md](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/EXPERIMENTAL_DESIGN.md)
5. **10-Pillar Validation Protocol:** [VALIDATION_PROTOCOL.md](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/VALIDATION_PROTOCOL.md)
6. **Reproducible Isolated Research Scripts:**
   - [nonstationary_models.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/scripts/nonstationary_models.py)
   - [run_stage2_research_benchmarks.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/scripts/run_stage2_research_benchmarks.py)
7. **Comparative Numerical Tables (`6` CSVs + JSON Manifest):**
   - [table1_synthetic_stationary_and_Q_benchmarks.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/tables/table1_synthetic_stationary_and_Q_benchmarks.csv)
   - [table2_pure_noise_falsification.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/tables/table2_pure_noise_falsification.csv)
   - [table3_f3_task3_parameter_design_grid.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/tables/table3_f3_task3_parameter_design_grid.csv)
   - [table4_f3_fourwell_lowo_validation.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/tables/table4_f3_fourwell_lowo_validation.csv)
   - [table5_f3_crossinline_generalization.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/tables/table5_f3_crossinline_generalization.csv)
   - [table6_f3_fourwell_summary_by_method.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/tables/table6_f3_fourwell_summary_by_method.csv)
   - [stage2_benchmarks_summary.json](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/tables/stage2_benchmarks_summary.json)
8. **Diagnostic Figures (`5` Visually Verified 300-DPI PNGs):**
   - [fig01_synthetic_stationary_vs_nonstationary_Q.png](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/figures/fig01_synthetic_stationary_vs_nonstationary_Q.png)
   - [fig02_pure_noise_and_deep_stability.png](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/figures/fig02_pure_noise_and_deep_stability.png)
   - [fig03_f3_hyperparameter_design_grid.png](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/figures/fig03_f3_hyperparameter_design_grid.png)
   - [fig04_f3_time_varying_wavelets_E0_to_E4.png](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/figures/fig04_f3_time_varying_wavelets_E0_to_E4.png)
   - [fig05_f3_fourwell_and_crossinline_generalization.png](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/figures/fig05_f3_fourwell_and_crossinline_generalization.png)

---

**STAGE 2 COMPLETE — STOPPED AS INSTRUCTED.** No production scripts, checkpoints, or validated results have been modified. Proceeding to Stage 3 requires explicit user authorization (`"GO FOR IMPLEMENTATION"`).
