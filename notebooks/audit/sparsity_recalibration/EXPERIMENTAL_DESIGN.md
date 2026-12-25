# Experimental Design: Controlled Sparsity & Prior–Sparsity Recalibration Under E4-OneSided Non-Stationary Inversion

**Directory:** `notebooks/audit/sparsity_recalibration/` (strictly isolated; read-only on all production files)  
**Triggering Finding:** Our read-only reflectivity audit (`notebooks/audit/reflectivity_investigation/`) proved that under the locked Stage 3 `E4-OneSided` MAP solver, the current Cauchy penalty `lam_sparse * mean(sigma_s^2 * log(1 + (R / sigma_s)^2))` (`lam_sparse = 0.15, sigma_s = 0.35`) has effective weight `0.15 × 0.35² = 0.018375`, contributing only **4.68%** of the converged MAP gradient norm versus **42.55%** for data fidelity and **37.59%** for the dense, band-limited Stage 4C U-Net prior (`lam_prior = 0.35`).

---

## 1. Mathematical Formulations Compared

All experiments preserve the locked Stage 3 **E4-OneSided Non-Stationary Hybrid-Q** forward model (`W_t ★ R`, causal Kolsky–Futterman dispersion, `t_onset = 1000 ms`, `ramp_halfwidth = 100 ms`), frozen Stage 4C `UNetSmall` (`483,153` params, SHA-256 verified), boundary weighting (`full_reg_tapered_edge_tvt`, `lam_tvt = 0.25`, `data_ramp = 16`), lateral TV (`lam_tvx = 0.08`, `eps_tv = 1e-4`), optimizer (`Adam`, `lr = 0.04`, `110` iterations, `seed = 42`), `no_clip`, and target Ormsby (`6–12–78–96 Hz`) synthesis.

The generalized MAP objective is:
$$J(R) = \lambda_{\text{data}} \|W_t \star R - S_{\text{obs}}\|_{w_{\text{data}}}^2 + \lambda_{\text{prior}} \|R - R_{\text{prior}}\|_2^2 + \lambda_{\text{sparse}} \, \Phi(R) + \lambda_{\text{tvx}} \, \text{TV}_x(R) + \lambda_{\text{tvt}} \, \text{TV}_{t,\text{edge}}(R)$$

We compare **three sparsity penalty families** $\Phi(R)$:

1. **Existing Scaled Cauchy (`cauchy_scaled`, baseline):**
   $$\Phi_{\text{scaled}}(R) = \sigma_s^2 \ln\!\left(1 + \frac{R^2}{\sigma_s^2}\right), \qquad \frac{\partial (\lambda_s \Phi_{\text{scaled}})}{\partial R} = \frac{2 \lambda_s \sigma_s^2 R}{\sigma_s^2 + R^2}$$
   Peak gradient magnitude occurs at $|R| = \sigma_s = 0.35$ and equals $\lambda_s \sigma_s = 0.0525$ (for $\lambda_s = 0.15$).

2. **Modified Unscaled Cauchy (`cauchy_unscaled`, removing $\sigma_s^2$ attenuation):**
   $$\Phi_{\text{mod}}(R) = \ln\!\left(1 + \frac{R^2}{\sigma_s^2}\right), \qquad \frac{\partial (\lambda_s \Phi_{\text{mod}})}{\partial R} = \frac{2 \lambda_s R}{\sigma_s^2 + R^2}$$
   Peak gradient magnitude at $|R| = \sigma_s = 0.35$ equals $\lambda_s / \sigma_s = 2.857 \, \lambda_s$ (**8.16×** stronger than scaled Cauchy at equal $\lambda_s$), while redescending as $2 \lambda_s / R \to 0$ for large bright reflectors $|R| \gg \sigma_s$.

3. **Convex $L_1$ Sparsity (`l1`, smooth-subgradient `abs(R)`):**
   $$\Phi_{L_1}(R) = |R|, \qquad \frac{\partial (\lambda_s \Phi_{L_1})}{\partial R} = \lambda_s \, \text{sign}(R)$$
   Constant gradient magnitude $\lambda_s$ for all $R \neq 0$, imposing uniform soft-thresholding shrinkage on both weak and strong reflectors.

---

## 2. Controlled 11-Configuration Experimental Grid

| Config ID | Group | Penalty $\Phi(R)$ | $\lambda_{\text{prior}}$ | $\lambda_{\text{sparse}}$ | Peak $|\nabla (\lambda_s \Phi)|$ | Scientific Purpose |
|---|---|---|---:|---:|---:|---|
| **`C0_BASE`** | Baseline | `cauchy_scaled` | 0.35 | 0.15 | 0.053 | Exact locked Stage 3 `E4-OneSided` baseline (assert `0.00e+00` parity) |
| **`C1_CAUCHY_3X`** | Scaled Cauchy | `cauchy_scaled` | 0.35 | 0.45 | 0.158 | Moderate boost to existing Cauchy without changing penalty form |
| **`M1_MOD_LO`** | Modified Cauchy | `cauchy_unscaled` | 0.35 | 0.05 | 0.143 | Gentle unscaled Cauchy at baseline prior |
| **`M2_MOD_MID`** | Modified Cauchy | `cauchy_unscaled` | 0.35 | 0.15 | 0.429 | Direct removal of $\sigma_s^2$ factor at baseline `lam_sparse = 0.15` |
| **`M3_MOD_HI`** | Modified Cauchy | `cauchy_unscaled` | 0.35 | 0.30 | 0.857 | Stress test: strong non-convex sparsity (weak-event & noise-spike test) |
| **`L1_LO`** | Convex $L_1$ | `l1` | 0.35 | 0.08 | 0.080 | Gentle convex sparsity at baseline prior |
| **`L2_MID`** | Convex $L_1$ | `l1` | 0.35 | 0.15 | 0.150 | Direct Stage 5 / Ablation `B1` weight under `E4-OneSided` |
| **`L3_HI`** | Convex $L_1$ | `l1` | 0.35 | 0.30 | 0.300 | Stress test: strong convex shrinkage (bright-amplitude & weak-bed test) |
| **`P1_MOD_LP20`** | Prior–Sparsity | `cauchy_unscaled` | **0.20** | 0.10 | 0.286 | Trade-off: moderate modified Cauchy + relaxed dense 4C prior |
| **`P2_L1_LP20`** | Prior–Sparsity | `l1` | **0.20** | 0.15 | 0.150 | Trade-off: moderate $L_1$ + relaxed dense 4C prior |
| **`P3_MOD_LP10`** | Prior–Sparsity Stress | `cauchy_unscaled` | **0.10** | 0.15 | 0.429 | Stress test: very weak 4C prior (exposes noise/false-peak cliff) |

---

## 3. Expected Scientific Trade-Offs & Hypotheses

1. **Bright-Amplitude Preservation vs. Convex Shrinkage (`cauchy_unscaled` vs. `L1`):**
   - **$L_1$** applies constant pull $\lambda_s$ even to bright reflectors (`|R| = 2–5`), systematically shrinking peak amplitudes (`amp_ratio_strong` drops as $\lambda_s$ increases) and increasing forward reconstruction `NRMSE`.
   - **Modified Cauchy** redescends for $|R| \gg 0.35$, so it should preserve bright-reflector amplitudes and forward reconstruction better than $L_1$ at comparable sparsity.
2. **Weak-Reflector Erasure & Non-Convex Isolated Spike Risk (Safeguard Focus):**
   - Around $|R| \approx \sigma_s = 0.35$, modified Cauchy's pull ($2.86 \lambda_s$) is **much steeper** than $L_1$'s ($\lambda_s$). Therefore, aggressive modified Cauchy (`M2`, `M3`, `P3`) risks **erasing genuine weak geological reflectors** (`0.005 ≤ |R_true| < 0.015` on Marmousi2) while leaving any noise fluctuation above $\sigma_s$ unpenalized—potentially creating **artificial isolated spikes**!
3. **Dense Stage 4C Prior vs. Sparsity Tension (`lam_prior` = `0.35` vs `0.20` vs `0.10`):**
   - Lowering `lam_prior` allows the solver to fit `S_obs` more tightly (`rec_nrmse` decreases) and narrow vertical ACF FWHM, **but** weakens the learned 2D structural denoising of Stage 4C, risking higher false-peak rates on Marmousi2 and noise amplification in pure-noise falsification!
4. **Depth-Dependent Non-Stationary Interaction (`E4-OneSided`):**
   - Below `1000 ms`, `E4-OneSided` boosts high frequencies to compensate `Q_eff = 85.2` attenuation (raising deep noise sensitivity). Consequently, sparsity penalties and relaxed `lam_prior` will behave differently in shallow (`200–600 ms`, stationary) versus deep (`1300–1640 ms`, Q-compensated) zones—requiring explicit depth-stratified reporting.

---

## 4. Eight-Pillar Evaluation & Strict Scientific Selection Gates

Reflectivity metrics (`R_est`) and enhanced seismic metrics (`S_enh`) are evaluated and tabulated **strictly separately**.

1. **Marmousi2 Ground Truth (`MB_Piecewise_Q70_GainBal`, `1061 × 681`, `12 dB`, blind `E4-OneSided` wavelets `W_e4_1s`):**
   - Full subseafloor (`680–2580 ms`), Shallow stationary (`680–1250 ms`), Deep Q-attenuated (`1580–2580 ms`).
   - Strong reflectors (`|R_true| ≥ 0.015`): correlation, amplitude ratio, peak precision/recall/FDR/false-peaks-per-trace (`±2 ms`).
   - **Weak-but-genuine reflectors (`0.005 ≤ |R_true| < 0.015`):** correlation, amplitude retention ratio, sign accuracy, and **weak-reflector erasure rate** (`%` shrunk `< 25%` of `|R_true|`).
   - **Quiet background beds (`|R_true| < 0.002`):** artificial isolated spike rate (`|R_est| ≥ 0.015` in quiet beds).
   - Exact Marmousi2 thin-bed pairs (`4–16 ms` resolution count).
2. **Real F3 Four-Well Blind LOWO Validation (`F02-1, F03-2, F03-4, F06-1` under local `E4-OneSided`):**
   - TDR-A (`opendtect_wlt`) and TDR-B (`checkshot_sonic_drift`), separating `R_est` vs well reflectivity (raw & 12–78 Hz band-limited) from `S_enh_geological` vs broadband well synthetic across Full (`600–1300 ms`), Upper (`600–1000 ms`), and Deep (`1000–1500 ms`).
3. **F02-1 Direct Well-Log Reflectivity (`XL 336`, `600–1300 ms`):** Raw 4 ms and 12–78 Hz band-limited correlation, weak-vs-strong reflector correlation.
4. **Pure-Noise Falsification (`923 × 128` F3-colored + band-limited white noise under `E4-OneSided`):** Output RMS, `P99.5 |R|`, isolated spike count (`|R| > 1.5` per trace), and deep-vs-shallow noise amplification ratio.
5. **Full Real F3 `IL 362` (`923 × 951`, `E4-OneSided`) Forward Reconstruction & Frequency-Band Error:** `corr(S_rec, S_obs)`, `rec_nrmse`, residual lateral correlation, and band-wise NRMSE (`0–12, 12–35, 35–60, 60–85, 85–125 Hz`) across 4 depth zones (`200–600, 600–1000, 1000–1300, 1300–1640 ms`).
6. **Spatial Continuity (`IL 362` & Marmousi2):** Adjacent-trace correlation and 3-trace semblance of `R_est` and `S_enh`.
7. **Vertical Resolution (`IL 362` & Marmousi2):** `R_est` ACF FWHM, `S_enh` ACF FWHM, spectral centroid, `6 dB` bandwidth, and Marmousi2 thin-bed pair separability.
8. **Decision Gate (No Blind Metric Chasing):** A candidate replaces `C0_BASE` **only if** it improves (or holds neutral on) Marmousi2 ground-truth reflectivity correlation/MAE **without** increasing false peaks per trace, **without** erasing weak genuine reflectors (`erasure increase < 5%`), **without** amplifying pure noise, **without** degrading 4-well blind LOWO correlation, and **without** violating forward-model consistency (`F3 rec_nrmse` well controlled).
