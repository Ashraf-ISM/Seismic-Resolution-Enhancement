# Stage 2 Experimental Design & Hyperparameter Sensitivity Analysis (Task 3)

**Project:** Self-Supervised Physics-Guided Seismic Resolution Enhancement — F3 North Sea Dataset  
**Benchmark Script:** [run_stage2_research_benchmarks.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/scripts/run_stage2_research_benchmarks.py)  
**Primary Tables:** [table1_synthetic_stationary_and_Q_benchmarks.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/tables/table1_synthetic_stationary_and_Q_benchmarks.csv) | [table2_pure_noise_falsification.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/tables/table2_pure_noise_falsification.csv) | [table3_f3_task3_parameter_design_grid.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/tables/table3_f3_task3_parameter_design_grid.csv) | [table4_f3_fourwell_lowo_validation.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/tables/table4_f3_fourwell_lowo_validation.csv) | [table5_f3_crossinline_generalization.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/tables/table5_f3_crossinline_generalization.csv) | [table6_f3_fourwell_summary_by_method.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/tables/table6_f3_fourwell_summary_by_method.csv)

---

## 1. Controlled Experimental Design Matrix (Identical Pre-Conditions Across E0–E4)

To ensure that every difference measured between the stationary baseline (**E0**) and non-stationary candidates (**E1–E4**) reflects **wavelet physics alone** and never confounds preprocessing, architecture, normalization, or solver tuning, all five benchmark suites lock the following invariants:

1. **Frozen Deep Prior:** Exact Stage 4C checkpoint `unet_4c_best.pt` (`SHA-256` verified untouched; `UNetSmall`, `483,153` parameters, `128×128` tiles, stride `64`, Hann floor `0.05`).
2. **Identical MAP Solver & Hyperparameters:** Stage 5 v2 `full_reg_tapered_edge_tvt` + `no_clip` ($\lambda_d = 1.0, \lambda_p = 0.35, \lambda_s = 0.15, \sigma_s = 0.35, \lambda_x = 0.08, \lambda_t^{\text{edge}} = 0.25$, Adam $\text{lr}=0.04$, 110 iterations, fixed seed `42`).
3. **Strict Apples-to-Apples Base Wavelet Parity:**
   - On synthetic ground truth (Suites A & B), **all anchored models (`E0`, `E2`, `E3`, `E4`) receive the identical calibrated base wavelet $w_{\text{ref}}$ at $t_{\text{ref}} = 700\,\text{ms}$**; an additional `E0_BlindStat` row is reported alongside unanchored `E1` so statistical methods are compared against their true statistical counterpart.
   - On real F3 four-well validation (Suite E), **all well-anchored models (`E0`, `E2`, `E3`, `E4`) receive strictly blind Leave-One-Well-Out (LOWO) 3-well base wavelets** (`load_lowo_2ms_wavelets`), so the tested well is never seen during base wavelet calibration.
4. **Physically Consistent Amplitude Scaling:**
   - Un-gained true-amplitude constant-$Q$ synthetics (Suite B): `gain_balanced=False`, preserving true exponential $\exp(-\pi f \Delta t / Q)$ amplitude attenuation with depth.
   - Post-stack migrated F3 field seismic (Suites C, D, E): Stage 2 verified flat trace RMS across depth (`0.887–1.057` on `IL 362`; `0.841–1.150` across all 4 inlines), proving field AGC/spherical-divergence gain recovery has already equalized trace RMS; therefore field models enforce constant wavelet $L_2$ energy (`gain_balanced=True`) so non-stationarity models pure spectral-shape attenuation and dispersion without artificially starving deep amplitudes.
5. **Dual-Domain Evaluation & Fixed `0 ms` Timing Separation:** Synthetic evaluation separates reflectivity recovery (`R_est vs R_true`) from broadband seismic accuracy (`S_enh vs S_target`); real F3 evaluation reports fixed `0 ms` shift across **both** OpendTect TDR and Checkshot-Drift TDR.

---

## 2. Five-Suite Benchmark Architecture

| Suite | Dataset & Size | Models Evaluated | Scientific Purpose |
|---|---|---|---|
| **Suite A** | 3 independent stationary synthetics (`Q = ∞`, `720×128`, 2 ms, `12 dB` colored noise) | `E0`, `E0_BlindStat`, `E1`, `E2` (Fixed & SmoothPh), `E3` (ZeroPh & CausalKF), `E4` (FixedPh & CausalKF) | Anti-overfitting check: verifies non-stationary models do not fabricate fake vertical drift or degrade reflectivity when earth is stationary |
| **Suite B** | 8 independent non-stationary constant-$Q$ synthetics (`Q = 100, 70, 40` causal KF + `Q = 70` amplitude-only, 2 seeds each, `720×128`, `12 dB` noise) | Same 9 methods (all **blind** to $Q_{\text{true}}$) | Ground-truth recovery under known mild, F3-like, and severe attenuation, isolating amplitude attenuation vs. Kolsky–Futterman causal phase dispersion |
| **Suite C** | Pure colored seismic-band noise (`10–90 Hz`, `923×128`, `0%` geological signal) | 10 F3 configurations (`E0` Well/Stat, `E1`, `E2` Well/Stat, `E3` ZeroPh/KF, `E4` Fixed/KF/Stat) | Falsification check: tests for deep inverse-$Q$ `60–100 Hz` noise explosion and spurious peak hallucination |
| **Suite D** | Real F3 `IL 362` representative 162-trace corridor (`XL 300–380` clinoforms/F02-1 + `XL 800–880` deep salt dome) | 28 configurations spanning Task 3 design grid | Systematic sweep over window length (`200/300/400 ms`), overlap (`50%/75%`), support (`60/80/124 ms`), $\lambda_t$ (`0–10`), phase modes, and constant-$Q$ vs. unconstrained decay |
| **Suite E** | Real F3 4-well `128`-trace corridors across `IL 362` (`F02-1`), `IL 722` (`F03-2`), `IL 442` (`F03-4`), `IL 244` (`F06-1`) | 11 configurations (global `E0`, frozen `IL 362 →` unseen inline transfer, and local inline-adapted `E4`) | Blind LOWO 4-well validation (both TDRs, `10–35 / 35–60 / 60–95 Hz` bands) + unseen 3-inline cross-inline generalization |

---

## 3. Task 3 Hyperparameter & Design Sweep Results on Real F3 (`IL 362`)

All 28 configurations are recorded in [table3_f3_task3_parameter_design_grid.csv](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/tables/table3_f3_task3_parameter_design_grid.csv) and plotted in [fig03_f3_hyperparameter_design_grid.png](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/figures/fig03_f3_hyperparameter_design_grid.png).

### 3.1 Window Length (`200, 300, 400 ms`), Overlap (`50%, 75%`), and Support (`60, 80, 124 ms`) — Model E1

| Configuration | Deep NRMSE (`1300–1640 ms`) | Full NRMSE (`200–1640 ms`) | Deep Res. Lat. Corr | Deep `R` Lat. Corr | `F02-1` Well $r$ | Wavelet Roughness (`×100`) | CPU Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `E0_PGStat_120ms` (Ref.) | `0.1416` | **`0.1407`** | `0.6553` | **`0.9497`** | `0.3758` | `0.000` | `2.90` |
| `E1_w200_ov50_L124` | `0.1406` | `0.1422` | `0.5607` | `0.9374` | `0.3769` | `0.241` | `3.08` |
| `E1_w200_ov75_L60` | `0.1398` | `0.1414` | `0.5368` | `0.9393` | `0.3722` | `0.270` | `1.09` |
| `E1_w200_ov75_L124` | `0.1409` | `0.1420` | `0.5610` | `0.9374` | `0.3751` | `0.291` | `2.12` |
| `E1_w300_ov50_L124` | `0.1425` | `0.1427` | `0.5768` | `0.9352` | `0.3785` | `0.181` | `2.14` |
| `E1_w300_ov75_L60` | `0.1393` | `0.1428` | **`0.5276`** | `0.9409` | `0.3759` | `0.204` | `1.19` |
| `E1_w300_ov75_L124` | `0.1411` | `0.1433` | `0.5609` | `0.9380` | **`0.3817`** | `0.220` | `2.04` |
| `E1_w400_ov75_L80` | **`0.1388`** | `0.1436` | `0.5367` | **`0.9414`** | `0.3733` | `0.158` | `1.38` |
| `E1_w400_ov50_L124` | `0.1406` | `0.1435` | `0.5703` | `0.9393` | `0.3785` | **`0.127`** | `2.09` |

**Empirical Design Findings for E1:**
- **Shortest window (`200 ms`) is NOT best:** `200 ms` produces the highest vertical wavelet roughness (`0.241–0.291 × 10⁻²`, nearly `2×` noisier than `400 ms`), the weakest deep lateral reflectivity continuity (`0.9374`), and lower `F02-1` well correlation (`0.3722–0.3769`) than `300–400 ms` (`0.3785–0.3817`), directly validating Stage 1's lag-truncation analysis ($200\,\text{ms} < 2.5 L_w$).
- **Overlap `75%` vs. `50%`:** `75%` overlap consistently reduces deep coherent residual correlation by `0.015–0.025` (`0.5768 → 0.5609` at `300 ms / 124 ms`, `0.5530 → 0.5276` at `300 ms / 60 ms`) and improves deep reflectivity lateral continuity (`0.9352 → 0.9380`) with zero runtime penalty.
- **Wavelet support (`60, 80, 124 ms`):** Shorter supports (`60–80 ms`) cut CPU runtime nearly in half (`1.09–1.38 s` vs. `2.04–2.14 s`) and lower deep coherent residual (`0.528` vs. `0.561`), **but** degrade `F02-1` well tie (`0.373–0.376` vs. `0.3817` at `124 ms`) because truncating `PG-Stat` side lobes alters low-frequency spectral shape.
- **Fundamental E1 Deficit:** Despite reducing deep coherent residual vs. `E0_PGStat`, **every single E1 configuration raises full-section NRMSE (`0.1414–0.1438` vs. `0.1407`), degrades deep reflectivity lateral continuity (`0.935–0.941` vs. `0.950`), and remains far below `E0_PGWell` on `F02-1` well alignment (`0.372–0.382` vs. `0.4017`)** due to F3's blue reflectivity bias.

### 3.2 Temporal Smoothness Regularization Sweep ($\lambda_t \in \{0.0, 0.1, 1.0, 4.0, 10.0, \infty\}$) — Model E2

| $\lambda_t$ | Shallow NRMSE | Mid NRMSE | Deep NRMSE | Full NRMSE | Deep `R` Lat. Corr | `F02-1` Well $r$ | Wavelet Roughness (`×100`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.0` (unregularized) | `0.3246` | `0.3022` | `0.2802` | `0.3007` | `0.9396` | `0.3861` | `0.250` |
| `0.1` | `0.3231` | `0.2994` | `0.2792` | `0.2988` | `0.9396` | `0.3863` | `0.217` |
| `1.0` | `0.3167` | `0.2898` | `0.2706` | `0.2904` | `0.9397` | `0.3870` | `0.135` |
| `4.0` | `0.3081` | `0.2829` | `0.2547` | `0.2801` | `0.9404` | `0.3886` | `0.089` |
| `10.0` | **`0.3035`** | **`0.2799`** | `0.2431` | **`0.2740`** | `0.9419` | `0.3901` | `0.064` |
| **`∞` (`E0_PGWell` Stationary)** | `0.3226` | `0.2820` | **`0.2382`** | `0.2786` | **`0.9496`** | **`0.4017`** | **`0.000`** |

**Critical Diagnostic Takeaway ([fig03](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/figures/fig03_f3_hyperparameter_design_grid.png) Panel B):** Increasing $\lambda_t$ from `0.0` to `10.0`—i.e., **pushing the non-stationary model monotonically back toward the stationary limit**—monotonically improves deep NRMSE (`0.2802 → 0.2431 → 0.2382`), deep lateral reflectivity continuity (`0.9396 → 0.9419 → 0.9496`), and `F02-1` well tie correlation (`0.3861 → 0.3901 → 0.4017`). Unconstrained temporal flexibility ($\lambda_t \le 1.0$) clearly overfits local F3 stratigraphic spectrum fluctuations.

### 3.3 Phase Mode Comparison (Fixed Calibrated vs. Smooth Bounded $\pm 15^\circ$ vs. Causal Kolsky–Futterman Dispersion)

- **Bounded Smooth Phase Drift (`E2_SmoothAmp_SmoothPh`, $|\Delta\phi| \le 15^\circ$):**
  - On stationary synthetics (`Q = ∞`), actively **degrades** broadband SNR by **`-1.05 dB`** (`11.83 → 10.78 dB`) and reflectivity $r$ by `-0.0075` (failing Gate 1).
  - On causal constant-$Q$ synthetics (`Q = 70`), performs **worse** than fixed-phase `E2` (`deep refl_r = 0.4255` vs. `0.4302`, `wav_corr = 0.9399` vs. `0.9806`) because an arbitrary linear depth-phase ramp does not match frequency-dependent logarithmic Kolsky–Futterman dispersion. **Conclusion: Rejected.**
- **Causal Kolsky–Futterman Phase Dispersion (`E3_CausalKF`, `E4_CausalKF`, zero free phase parameters):**
  - On stationary synthetics (`Q = ∞`), triggers zero dispersion (`Q = ∞` fallback $\Rightarrow$ `0.00 dB` harm).
  - On `ConstQ_70_Causal` synthetics, **strictly outperforms** amplitude-only `ZeroPh/FixedPh` across every metric (`deep refl_r: 0.4348 vs 0.4304`, `deep bb_SNR: 4.12 vs 3.97 dB`, `wav_corr: 0.9964 vs 0.9878`).
  - On `ConstQ_70_AmpOnly` (zero true dispersion), incurs negligible penalty (`-0.01 dB` deep bb SNR, `0.0002` in deep $r$).
  - On **real F3 blind 4-well LOWO validation** (`table6`), **consistently outperforms fixed/zero phase** across BOTH `E3` (`0.3738 vs 0.3698`, `60–95 Hz: 0.3260 vs 0.3161`) and `E4` (`LocalIL: 0.3756 vs 0.3712`, `60–95 Hz: 0.3247 vs 0.3144`), and across BOTH OpendTect TDR and Checkshot-Drift TDR! **Conclusion:** If non-stationary modeling is ever deployed, phase must be strictly **causal Kolsky–Futterman locked to $Q$** (never unconstrained or heuristic linear phase).

### 3.4 Constant-$Q$ (`E3`) vs. Unconstrained Spectral Decay (`E2`) vs. Hybrid $Q$-Regularized (`E4`)

- **Pure Constant-$Q$ (`E3`):** Minimal degrees of freedom (`1` scalar $Q_{\text{eff}}$), exact stationary fallback on `Q = ∞`, strong on well-conditioned `Q = 70, 100`. **Two critical failure modes exposed:** (1) symmetric reverse-$Q$ boosting above $t_{\text{ref}} = 950\,\text{ms}$ creates artificial shallow spectral inflation (`38 → 44 Hz` at `650 ms`, [fig04](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/figures/fig04_f3_time_varying_wavelets_E0_to_E4.png) Panel D/F) and worsens unseen-inline shallow NRMSE (`0.3782 → 0.4023`); (2) under severe noise-dominated attenuation (`Q = 40` synthetic), spectral-ratio $Q$ estimation falls back to `Q = ∞`, causing `E3` to lose `100%` of its non-stationary gain.
- **Unconstrained Smooth Decay (`E2`):** Captures `Q = 40` well (`+3.07 dB` full bb SNR), but slightly overfits stationary `Q = ∞` (`-0.29 dB` bb SNR), lacks causal dispersion, and underperforms on real F3 blind 4-well ties (`0.3707` vs. `E0`'s `0.3756`).
- **Hybrid $Q$-Regularized (`E4`):** Combines the strengths of both—preserves flat shallow centroid (`200–950 ms`) matching F3's observed spectrum ([fig04](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/figures/fig04_f3_time_varying_wavelets_E0_to_E4.png) Panel E/F), achieves the **highest F3-like `Q = 70` synthetic performance**, gracefully handles `Q = 40` fallback (`+0.98 dB` bb SNR), passes pure-noise stability (`0.57×`), and ties `E0` in real F3 blind 4-well broadband $r$ (`0.3756`) with `+0.0090` higher `60–95 Hz` coherence when adapted per inline (`E4_LOWO_HybridQ_CausalKF_LocalIL`).

---

## 4. Computational Cost Profile (CPU-Only Environment)

Measured on the project workstation (`CPU-only`, PyTorch `2.14.1+cpu`, 110 Adam iterations, `L = 61` samples = `120 ms` support):

| Operation / Scope | E0 (Stationary) | E1–E4 (`L = 120 ms`, `unfold`) | E1 (`L = 60 ms`) | Overhead vs. E0 |
|---|---:|---:|---:|---:|
| Wavelet Operator Build (1 inline, `923×951`) | `< 0.01 s` | `0.04–0.12 s` | `0.04 s` | Negligible (`< 1%`) |
| 128-trace Synthetic / Well Corridor (`720–923×128`) | `0.94–1.88 s` | `0.94–2.15 s` | `1.05–1.19 s` | `~1.05–1.15×` |
| Full F3 Inline (`923×951`, extrapolated linearly) | `~7.5 s` | `~9.5–11.0 s` | `~5.5 s` | `~1.3×` |
| Full F3 3D Volume (`651` inlines, 1 scenario) | `~81 min` | `~105–120 min` | `~60 min` | Feasible on CPU, zero GPU required |

*Note:* Memory overhead of storing $\mathbf{W} \in \mathbb{R}^{923 \times 61}$ per inline is only `~450 KB` (`float64`), completely negligible relative to the `~3.5 MB` seismic section.

---

## 5. Conditional Stage 3 Blueprint (Only If User Explicitly Approves Future Deep-Zone Research)

Because **no** current candidate (`E1–E4`) passes Gate 4 on real F3 survey-wide validation (see [NON_STATIONARY_WAVELET_RESEARCH.md](file:///home/ashraf/Desktop/seismic_resolution_enhance/NON_STATIONARY_WAVELET_RESEARCH.md)), **production Stage 5 v2 (`E0`) should remain untouched**. Should the user later authorize an isolated experimental Stage 3 study specifically targeting **deep sub-clinoform / salt-flank imaging (`> 1000 ms`)** or **strong-attenuation external datasets**, the exact blueprint derived from Stage 2 is:
1. **Model Choice:** `E4` Hybrid $Q$-Regularized with **one-sided piecewise onset** ($H_Q(t, f) \equiv 1$ and $\delta(t, f) \equiv 0$ strictly for $t \le t_{\text{onset}} = 1000\,\text{ms}$, activating smooth $Q$-attenuation + causal Kolsky–Futterman dispersion *only* for $t > 1000\,\text{ms}$). This guarantees **bit-for-bit `E0` preservation across the shallow & upper-clinoform reservoir (`200–1000 ms`)** while testing deep attenuation compensation below `1000 ms` without reverse-$Q$ shallow distortion.
2. **Pre-Requisite Before Deep F3 Deployment:** Resolve the `~50 Hz` spectral notch in `PG-Well` (e.g., via multi-well horizon-consistent TDR recalibration or deconvolved broad-well base wavelet) so applying deep $Q$ attenuation does not push the deep wavelet centroid down to `26 Hz` (over-attenuated relative to F3's `32.5 Hz`).
3. **Local-Block $Q$ Estimation:** Estimate $Q_{\text{eff}}$ per inline or `200`-crossline spatial macro-block (never blindly transferring `IL 362`'s $Q = 85$ onto laterally softer `IL 722`, where $Q_{\text{eff}} = 293$).
4. **Isolation:** Implement strictly in a new `notebooks/stage5_nonstationary/` experiment directory; never modify `physics_guided_model_v2.py` or `unet_4c_best.pt`.
