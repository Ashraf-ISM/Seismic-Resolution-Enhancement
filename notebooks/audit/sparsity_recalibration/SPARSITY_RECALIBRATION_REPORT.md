# Controlled Sparsity & Prior–Sparsity Recalibration Study (Under E4-OneSided Non-Stationary Inversion)

**Date:** 2026-12-20  
**Directory:** `notebooks/audit/sparsity_recalibration/` (strictly isolated; zero modifications to production scripts, checkpoints, SEG-Y data, or Stage 4–6 outputs)  
**Reproducibility & Integrity:** Deterministic `seed = 42`; protected SHA-256 checksums **20/20 intact** before and after execution; exact **`0.000e+00`** bit-level parity verified for `C0_BASE` against both saved Marmousi2 `MB_Piecewise_Q70_GainBal_R_e4_1s` and saved Stage 3 F3 `il362_S1_e4_onesided_outputs.npz` ([reproducibility_manifest.json](validation/reproducibility_manifest.json)).  
**Design & Execution Artifacts:** [EXPERIMENTAL_DESIGN.md](EXPERIMENTAL_DESIGN.md) · [experiment_grid.json](configs/experiment_grid.json) · [run_sparsity_experiments.py](run_sparsity_experiments.py)

---

## Executive Summary & Best Scientifically Defensible Configuration

Across **11 controlled configurations** spanning existing scaled Cauchy (`σ_s²·ln(1+(R/σ_s)²)`), modified unscaled Cauchy (`ln(1+(R/σ_s)²)`), convex `L1` (`|R|`), and relaxed Stage 4C prior weights (`lam_prior ∈ {0.35, 0.20, 0.10}`)—all strictly preserving the **Stage 3 `E4-OneSided` non-stationary wavelet framework**—**only 5 configurations passed all 5 scientific safeguard gates (`C0_BASE`, `L2_MID`, `M1_MOD_LO`, `C1_CAUCHY_3X`, `L1_LO`)**.

### Headline Scientific Verdict

1. **Best Overall Scientifically Defensible Configuration: `L2_MID` (`L1` sparsity, `lam_sparse = 0.15`, `lam_prior = 0.35`, `E4-OneSided`)** — passes **5/5 safeguard gates** and simultaneously improves:
   - **Marmousi2 ground-truth reflectivity:** `corr = 0.6648 → 0.6734` (`+0.0086`), deep `Q=70` `corr = 0.6530 → 0.6605`, dimensionless `MAE = 0.003859 → 0.003529` (**−8.6%**), false peaks per trace `1.919 → 1.768` (**−7.9%**), quiet-bed artificial spikes `1.921% → 1.803%`, broadband seismic `SNR = 5.91 → 6.05 dB`, thin-bed pairs `5/6` preserved, weak-reflector erasure kept safely within limit (`22.34% → 25.19%`, `+2.85%`, weak retention `83.8%`).
   - **Real F3 4-Well Blind LOWO (`TDR-B = opendtect_wlt`):** **Highest 4-well mean reflectivity correlation of all 11 configurations** (`0.3541 → 0.3559`), higher enhanced seismic well tie (`0.3711 → 0.3745`), and stable F02-1 correlation (`r_bl = 0.3648`, `r_raw = 0.2468`).
   - **Pure-noise falsification (strongest among 5/5 passers):** F3-colored noise `R_rms` drops `0.7691 → 0.7259` (**−5.6%**), deep noise drops `0.7602 → 0.7128` (**−6.2%**), and artificial isolated noise spikes (`|R| > 1.5`) drop from `42.4 → 36.8 / trace` (**−13.1%**).
   - **Meaningful, controlled sparsity & forward consistency:** Sparsity gradient share rises `4.7% → 16.1%`, F3 `Hoyer` rises `0.3258 → 0.3656`, lateral continuity holds (`0.9014 → 0.8988`), super-Nyquist (`>125 Hz`) stays tiny (`1.52%`), and F3 forward `rec_nrmse` rises by only `+0.0168` (`0.3086 → 0.3254`, `rec_corr = 0.9482`).
   - *Documented minor trade-off:* Convex `L1` induces a tiny `−1.5%` relative dip in strong-reflector amplitude ratio (`0.4176 → 0.4112`).

2. **Strongest Amplitude-Preserving Alternative: `M1_MOD_LO` (Modified Cauchy without `σ_s²`, `lam_sparse = 0.05`, `lam_prior = 0.35`)** — passes **5/5 safeguard gates**, achieves **zero strong-reflector amplitude shrinkage** (`0.4182` vs `0.4176` baseline), slightly higher weak-reflector amplitude retention (`85.8%` vs `83.8%`), and tighter F3 reconstruction (`rec_nrmse = 0.3174`), with slightly smaller Marmousi2 false-peak (`1.880`) and pure-noise spike (`42.0/trace`) reductions than `L2_MID`. (`L1_LO` at `lam_sparse = 0.08` is the most conservative choice and achieves the single highest F02-1 well correlation: `r_raw = 0.2496`, `r_bl = 0.3681`.)

3. **Why Aggressive Sparsity (`M2_MOD_MID`, `M3_MOD_HI`, `L3_HI`) & Relaxed 4C Prior (`P1`, `P2`, `P3`) FAIL Safeguards — Critical Scientific Discovery:**
   - **The Marmousi2-Only Optimization Trap:** Aggressive non-convex Cauchy (`M3_MOD_HI`, `λ=0.30`) and very loose prior (`P3_MOD_LP10`, `lp=0.10`) score the *highest* Marmousi2 `refl_corr` (`0.6939` and `0.6919`) and narrowest F3 `ACF FWHM` (`5.64` and `5.28 ms`). **However, on real F3 clastic geology and our Phase 3 safeguards they fail severely:**
     - `M3_MOD_HI` **erases `51.6%` of genuine weak reflectors**, degrades F3 forward `rec_nrmse` from `0.3086 → 0.3978`, injects **`7.76%` unphysical super-Nyquist (`>125 Hz`) energy** (`9.61%` shallow), increases pure-noise isolated spikes (`42.4 → 43.4/trace`), and **drops F02-1 real well-log correlation from `0.2480 → 0.1912` (raw) and `0.3676 → 0.3204` (band-limited)** while dropping 4-well `TDR-B` reflectivity correlation from `0.3541 → 0.3388`!
     - Relaxing `lam_prior` (`0.35 → 0.20 → 0.10`) improves F3 `rec_nrmse` (`0.3086 → 0.2822`), **but explodes pure-noise artificial spikes `2.5×` (`42.4 → 107.9 / trace`)**, drives `R_rms` on pure noise to `0.921`, injects **`10.7%` super-Nyquist (`>125 Hz`) leakage** (`14.1%` shallow), drops F3 lateral continuity (`0.901 → 0.854`), and drops 4-well `TDR-B` reflectivity correlation (`0.3541 → 0.3313`).
   - **Proof of Why Reflectivity and Enhanced Seismic Must Be Evaluated Separately:** On `M3_MOD_HI`, 4-well `TDR-B` **enhanced seismic** correlation rises (`0.3711 → 0.3815`) even as actual **reflectivity** correlation *plunges* (`0.3541 → 0.3388`)—because `W_target` smooths away the `7.8%` super-Nyquist spike distortion that corrupted `R_est`!

---

## Phase 5 Master Comparison Table (All 11 Configurations, Separated Domains)

*(Full multi-zone and per-well CSVs in [`tables/table1`–`table7`](tables/table7_master_decision_scorecard.csv). `TDR-B = opendtect_wlt` (authoritative 4-well TDR); `TDR-A = checkshot_sonic_drift` reported separately in [`table3_f3_fourwell_blind_lowo.csv`](tables/table3_f3_fourwell_blind_lowo.csv).)*

| Config ID | Penalty (`lp`, `ls`) | M2 Refl Corr | M2 Deep Q Corr | M2 MAE (dim) | M2 Str Amp | M2 Wk Erased | M2 FP/tr | M2 BB SNR (dB) | F02-1 `R_raw` | F02-1 `R_BL` | 4W `TDR-B` `R_BL` | 4W `TDR-B` `S_enh` | F3 `rec` NRMSE | F3 `R` Hoyer | F3 `R` FWHM | F3 `R` >125Hz | F3 `R` LatC | Noise `R` RMS | Noise Spikes | Gates (of 5) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`C0_BASE`** | `cauchy_s` (`0.35, 0.15`) | 0.6648 | 0.6530 | 0.00386 | 0.4176 | 22.3% | 1.92 | 5.91 | 0.2480 | 0.3676 | 0.3541 | 0.3711 | **0.3086** | 0.326 | 6.33 | 0.99% | 0.901 | 0.769 | 42.4 | **5/5** |
| **`L1_LO`** | `l1` (`0.35, 0.08`) | 0.6681 | 0.6560 | 0.00371 | 0.4139 | 23.0% | 1.84 | 5.96 | **0.2496** | **0.3681** | 0.3551 | 0.3723 | 0.3148 | 0.341 | 6.33 | 1.12% | 0.901 | 0.751 | 39.3 | **5/5** |
| **`L2_MID` ★** | `l1` (`0.35, 0.15`) | **0.6734** | **0.6605** | **0.00353** | 0.4112 | **25.2%** | **1.77** | 6.05 | 0.2468 | 0.3648 | **0.3559** | **0.3745** | 0.3254 | **0.366** | 6.30 | 1.52% | 0.899 | **0.726** | **36.8** | **5/5** |
| **`M1_MOD_LO`** | `cauchy_u` (`0.35, 0.05`) | 0.6709 | 0.6580 | 0.00365 | **0.4182** | 25.7% | 1.88 | 6.05 | 0.2460 | 0.3647 | 0.3543 | 0.3735 | 0.3174 | 0.353 | 6.29 | 1.39% | 0.900 | 0.747 | 42.0 | **5/5** |
| **`C1_CAUCHY_3X`** | `cauchy_s` (`0.35, 0.45`) | 0.6718 | 0.6587 | 0.00362 | **0.4182** | 26.4% | 1.88 | 6.06 | 0.2455 | 0.3641 | 0.3543 | 0.3738 | 0.3189 | 0.357 | 6.28 | 1.47% | 0.900 | 0.744 | 42.0 | **5/5** |
| `L3_HI` | `l1` (`0.35, 0.30`) | 0.6823 | 0.6683 | 0.00326 | 0.4053 | *30.0%* | 1.60 | 6.18 | 0.2399 | 0.3557 | 0.3548 | 0.3782 | *0.3500* | 0.410 | 6.21 | 2.58% | 0.894 | 0.678 | 32.4 | 3/5 (`Wk,Rc`) |
| `M2_MOD_MID` | `cauchy_u` (`0.35, 0.15`) | 0.6838 | 0.6687 | 0.00325 | 0.4193 | *36.5%* | 1.81 | 6.33 | 0.2281 | 0.3503 | 0.3517 | 0.3793 | *0.3485* | 0.423 | 6.07 | 3.50% | 0.892 | 0.692 | 41.8 | 3/5 (`Wk,Rc`) |
| `M3_MOD_HI` | `cauchy_u` (`0.35, 0.30`) | 0.6939 | 0.6774 | 0.00295 | 0.4183 | **51.6%** | 1.76 | 6.54 | **0.1912** | **0.3204** | **0.3388** | 0.3815 | **0.3978** | 0.500 | 5.64 | **7.76%** | 0.876 | 0.635 | *43.4* | 1/5 (`Wk,N,Wl,Rc`) |
| `P2_L1_LP20` | `l1` (`0.20, 0.15`) | 0.6780 | 0.6646 | 0.00344 | 0.4166 | 26.0% | 1.56 | 6.30 | 0.2450 | 0.3645 | 0.3540 | 0.3734 | 0.2845 | 0.375 | 6.20 | 2.03% | 0.889 | *0.817* | *58.6* | 4/5 (`N`) |
| `P1_MOD_LP20` | `cauchy_u` (`0.20, 0.10`) | 0.6840 | 0.6687 | 0.00330 | 0.4295 | *33.9%* | 1.67 | 6.53 | 0.2305 | 0.3532 | 0.3497 | 0.3758 | 0.2932 | 0.408 | 6.01 | 3.73% | 0.884 | *0.817* | *68.7* | 3/5 (`Wk,N`) |
| `P3_MOD_LP10` | `cauchy_u` (`0.10, 0.15`) | 0.6919 | 0.6743 | 0.00301 | 0.4528 | **47.8%** | 1.74 | 7.04 | **0.1981** | **0.3206** | **0.3313** | 0.3734 | 0.2822 | 0.480 | 5.28 | **10.70%** | 0.854 | **0.921** | **107.9** | 2/5 (`Wk,N,Wl`) |

*(All 11 configurations resolved `5/6` Marmousi2 thin-bed pairs, failing only the sub-tuning `6 ms` same-polarity salt-flank pair.)*

---

## Detailed Phase 3 Safeguard Analysis

### 1. Does increasing sparsity remove weak-but-genuine reflectors?
**Yes—dramatically for aggressive modified Cauchy, mildly for moderate `L1`.** Because modified Cauchy's gradient peaks steeply at $|R| = \sigma_s = 0.35$ with slope $2.86 \lambda_s$, increasing `lam_sparse` to `0.15` (`M2`) or `0.30` (`M3`) pushes `36.5%` to `51.6%` of genuine Marmousi2 weak reflectors (`0.005 ≤ |R_true| < 0.015`) below `25%` of their true amplitude or flips their sign, and visually blanks out faint F3 clinoform foresets ([Figure 5F](figures/fig5_f3_il362_depth_behaviour_and_sections.png)). By contrast, convex `L1` (`L1_LO`, `L2_MID`) keeps weak-reflector erasure within `23.0–25.2%` (`+0.6%` to `+2.9%` over baseline `22.3%`).

### 2. Does it create artificial isolated events or amplify noise?
- **Under `lam_prior = 0.35`:** Convex `L1` (`L1_LO`, `L2_MID`, `L3_HI`) monotonically **suppresses** both Marmousi2 false peaks (`1.92 → 1.77 → 1.60 / trace`), quiet-bed spikes (`1.92% → 1.80% → 1.69%`), and pure-noise isolated spikes (`42.4 → 36.8 → 32.4 / trace`). Modified Cauchy (`M3_MOD_HI`), however, lowers mean noise RMS (`0.769 → 0.635`) while **increasing** isolated pure-noise spikes (`42.4 → 43.4 / trace`, `max |R_noise| = 4.94`) due to its non-convex redescending tail!
- **Under relaxed Stage 4C prior (`lam_prior = 0.20` or `0.10`):** Noise amplification is severe (`P1`/`P2` jump to `58.6–68.7` noise spikes/trace; `P3` explodes to **`107.9 spikes/trace`** and `Noise_R_rms = 0.921`). The Stage 4C structural prior at `lam_prior = 0.35` is indispensable for real-data noise immunity.

### 3. Does it improve or degrade independent well correlation?
- **Moderate convex `L1` (`L1_LO`, `L2_MID`) and gentle Cauchy (`M1_MOD_LO`, `C1_CAUCHY_3X`) preserve or modestly improve** independent 4-well blind LOWO correlation (`TDR-B`: `0.3541 → 0.3559` for `L2_MID`; `F02-1 raw`: `0.2480 → 0.2496` for `L1_LO`).
- **Strong non-convex sparsity (`M2`, `M3`) or weak prior (`P1`, `P3`) steadily degrades real well correlation** (`F02-1 raw` drops to `0.1912`; 4-well `TDR-B` drops to `0.3313–0.3388`), proving that real North Sea clastic reflectivity cannot tolerate blocky spike-forcing without sacrificing real stratigraphic interfaces.

### 4. Does it change vertical resolution or forward-model consistency?
- Genuine passband resolution improvement from sparsity alone at fixed `lam_prior = 0.35` is **modest** (`F3 R_acf_fwhm_ms`: `6.33 → 6.30 ms` for `L2_MID`, `6.29 ms` for `M1_MOD_LO`; Marmousi2 `9.57 → 9.42 ms`). The much narrower FWHMs of `M3_MOD_HI` (`5.64 ms`) and `P3_MOD_LP10` (`5.28 ms`) are **largely artificial super-Nyquist spike energy** (`7.76–10.70%` power `>125 Hz`, where F3 has zero native Nyquist data!).
- Forward-model consistency (`Figure 4C`, [`table5_f3_il362_freq_band_recon_error.csv`](tables/table5_f3_il362_freq_band_recon_error.csv)) remains tightly controlled for `L1_LO` (`0.3148`), `M1_MOD_LO` (`0.3174`), and `L2_MID` (`0.3254`), across `12–35 Hz` (`0.10–0.11`), `35–60 Hz` (`0.30–0.32`), and `60–85 Hz` (`0.36–0.37`), but degrades sharply for `M3_MOD_HI` (`0.3978`, spiking to `0.185` even inside `12–35 Hz`).

---

## Phase 4: Depth-Dependent Behaviour Under `E4-OneSided` Non-Stationary Modelling

*(Source: [`table4_f3_il362_depth_stratified.csv`](tables/table4_f3_il362_depth_stratified.csv) and [Figure 5](figures/fig5_f3_il362_depth_behaviour_and_sections.png).)*

1. **Shallow/Mid Stationary Zone (`200–1000 ms`, `g(t) = 0`):** Sparsity rises steadily with `lam_sparse` (`L2_MID`: `Hoyer = 0.326` shallow, `0.337` upper-mid vs `0.284 / 0.298` baseline), while `M3_MOD_HI` and `P3_MOD_LP10` inject their **worst** unphysical super-Nyquist leakage in the shallow zone (`9.61%` and `14.15%` power `>125 Hz`) where signal bandwidth is already highest (`f_cent ≈ 53 Hz`).
2. **Deep Q-Compensated Zone (`1300–1640 ms`, `Q_eff = 85.2` + causal Kolsky–Futterman dispersion):**
   - Deep reflections are naturally sparser (`C0_BASE Hoyer = 0.413`, `L2_MID = 0.454`) due to strong isolated Zechstein salt/basal interfaces separated by quieter intervals, and vertical `ACF FWHM` is naturally wider (`7.31 ms` baseline, `7.27 ms` `L2_MID`) due to physical attenuation.
   - Critically, in pure-noise falsification ([`table6_noise_only_falsification.csv`](tables/table6_noise_only_falsification.csv)), **`L2_MID` reduces deep Q-compensated noise RMS by `−6.2%` (`0.7602 → 0.7128`, deep-to-shallow ratio `0.963`)**, proving that moderate convex `L1` pairs cleanly with `E4-OneSided` without triggering deep Q-compensation noise blow-up—whereas relaxing `lam_prior` to `0.10` (`P3`) pushes deep noise RMS to `0.9251` (`deep/shallow = 0.995`).

---

## Diagnostic Figures (All Visually Verified)

1. [**Figure 1 (`fig1_marmousi2_tradeoff_and_safeguards.png`)**](figures/fig1_marmousi2_tradeoff_and_safeguards.png) — Marmousi2 ground-truth Pareto frontier, strong-amplitude vs. weak-reflector erasure safeguard, false peaks & quiet-bed spikes, and deep `Q=70` reflectivity vs. enhanced seismic SNR.
2. [**Figure 2 (`fig2_marmousi2_visual_zoom_comparison.png`)**](figures/fig2_marmousi2_visual_zoom_comparison.png) — Side-by-side reflectivity zoom on Marmousi2 Deep Salt-Flank thin beds (`1920–2520 ms`).
3. [**Figure 3 (`fig3_f3_wells_and_f021_validation.png`)**](figures/fig3_f3_wells_and_f021_validation.png) — Real F3 4-well blind LOWO (`TDR-B opendtect_wlt`, showing `R_est` vs `S_enh` divergence on aggressive sparsity!), F02-1 direct raw & band-limited reflectivity correlation, and F02-1 trace overlay.
4. [**Figure 4 (`fig4_noise_falsification_and_recon_spectrum.png`)**](figures/fig4_noise_falsification_and_recon_spectrum.png) — Pure F3-colored noise falsification (shallow vs deep RMS + isolated spikes `>1.5 RMS`) and frequency-dependent F3 reconstruction NRMSE.
5. [**Figure 5 (`fig5_f3_il362_depth_behaviour_and_sections.png`)**](figures/fig5_f3_il362_depth_behaviour_and_sections.png) — Depth-stratified `E4-OneSided` Hoyer sparsity, ACF FWHM, and reconstruction NRMSE across `200–1640 ms`, plus F3 clinoform reflectivity zoom (`C0_BASE` vs `L2_MID` vs `M3_MOD_HI`).

---

## Recommendation (No Production Changes Applied Yet)

- **Primary Upgrade Candidate (if updating MAP sparsity):** **`L2_MID`** (`L1` sparsity, `lam_sparse = 0.15`, keeping locked `lam_prior = 0.35`, `lam_tvx = 0.08`, `lam_tvt = 0.25`, and `E4-OneSided`). It is the only configuration that simultaneously improves Marmousi2 ground-truth reflectivity (`+0.0086` corr, `−8.6%` MAE, `−7.9%` false peaks), achieves the **highest** real F3 4-well blind LOWO reflectivity correlation (`0.3559`), reduces pure-noise spikes by `−13.1%`, and preserves weak geological reflectors and forward-model consistency.
- **Ultra-Conservative Amplitude-Faithful Alternative:** **`M1_MOD_LO`** (unscaled Cauchy `lam_sparse = 0.05`, `lam_prior = 0.35`) if strict zero strong-reflector amplitude shrinkage (`0.4182`) and minimal `rec_nrmse` shift (`+0.0088`) are prioritized over noise-spike suppression.
- **Do NOT adopt:** `M2_MOD_MID`, `M3_MOD_HI`, `L3_HI`, or any relaxed prior (`lam_prior < 0.35`), and do **not** modify `UNetSmall`.
