# MAP Loss Ablation Study — Scientific Interpretation Report

**Study ID:** `MAP_ABLATION_STUDY_2026`  
**Framework:** Stage 5 v2 Plug-and-Play (PnP) Physics-Guided MAP Reflectivity Inversion  
**Primary Dataset (with ground truth):** Marmousi2 `M-B` (`MB_Piecewise_Q70_GainBal`, 12 dB, stationary `KnownW` at $t_{\text{ref}} = 1150\text{ ms}$)  
**Secondary Dataset (field data, no ground truth):** Dutch North Sea F3 `IL 362` (`S1 PG-Well`, reversed polarity, `no_clip`)  
**Execution Date:** 2026-12-18 (`20:57:10` – `20:58:33`, `83.1 s` total on CPU)  
**Integrity & Parity Status:** `PASS` — `20/20` protected files unchanged, `A5` matches unmodified Stage 5 v2 bit-for-bit (`max |diff| = 0.000e+00`), `max |A5 − saved R_e0| = 3.958e-05` (`RMSE = 1.265e-07`).

---

## Executive Summary

This isolated, reproducible ablation evaluates **seven** configurations (`A1–A5`, `B1`, `B2`) of the Stage 5 v2 MAP reflectivity inversion objective while holding the input seismic, wavelet, frozen 2D Stage 4C `UNetSmall` checkpoint (`483,153` parameters), warm-start initialization, normalization, optimizer (`Adam`, `lr = 0.04`, `110` iterations), random seed (`42`), boundary handling, and evaluation masks strictly identical. No existing source file, checkpoint, configuration, or benchmark output was modified.

### Key Findings (Objective Verdict)

1. **The U-Net prior (`L_prior`, `A1 → A2`) is by far the dominant component.** Warm-started data-only inversion (`A1`) severely overfits the additive 12 dB noise (`rec_nrmse = 0.1322`, nearly 2× below the Morozov noise floor of `0.2418`), **degrading** the frozen Stage 4C prior from $r = 0.6146$ to $r = 0.5337$ and inflating false peaks `5.2×` (`3.271 → 16.981` peaks/trace). Adding `0.35 × L_prior` (`A2`) raises correlation to `0.6404` (`+0.1067` over `A1`, `+0.0258` over the frozen 4C prior), cuts reflectivity MAE by `38.8%` (`0.007112 → 0.004351`), and eliminates `84.6%` of `A1`'s false peaks (`16.981 → 2.612`/trace).
2. **Cauchy sparsity (`A2 → A3`) delivers modest, amplitude-safe background cleanup.** It lifts correlation `0.6404 → 0.6449` (highest among `A1–A5` on `Full_SubSeafloor`), cuts background MAE by `6.3%`, and preserves bright reflectors (`|R_true| ≥ 0.10`: `0.3406` vs `0.3402`) without attenuation.
3. **Lateral TV (`A3 → A4`) trades a negligible `−0.0001` in global correlation for tangible structural and denoising gains.** It increases lateral correlation (`0.6595 → 0.6800`) and 3-trace semblance (`0.7162 → 0.7276`), raises `Fault_Boundaries_Core` correlation (`0.6295 → 0.6385`, `+0.0090`), boosts 60–95 Hz coherence (`0.6996 → 0.7220`), cuts false peaks by `8.8%` (`2.583 → 2.356`/trace), achieves the **lowest clean-seismic reconstruction NRMSE** of all seven runs (`0.2123`), and snaps `SaltFlank_Deep_12ms` to its exact `12 ms` separation (`0 ms` error). The cost is slightly wider ACF FWHM (`10.11 → 10.30 ms`), lower peak recall (`0.3552 → 0.3389`), and a slight drop in strong-reflector amplitude ratio (`0.4260 → 0.4174`).
4. **Tapered-edge temporal TV (`A4 → A5`) is strictly a boundary stabilizer, not an interior regularizer.** Its weight is zero inside the interior, leaving all five interior evaluation metrics identical to `A4` to four decimal places (`max |diff| = 0.0` at the interior trace-overlay windows; `6.626e-04` beyond `[76:-76]`), while damping top/bottom boundary-collar RMS by `−3.1% / −5.8%` and ramp vertical oscillation `mean|Δ_t R|` by `−8.5% / −26.5%` on Marmousi2 `M-B` (and collar RMS by `−6.6% / −7.3%` on real F3 `IL 362`).
5. **Fixed-weight L1 sparsity (`B1`, `λ_sparse = 0.15`) outperforms `A5` on global correlation, MAE, NRMSE, broadband SNR, and false peaks — but with an important caveat.** `B1` achieves the highest correlation (`0.6535` vs `0.6448`), lowest MAE (`0.003725` vs `0.004064`), lowest NRMSE (`0.7619` vs `0.7669`), and fewest false peaks (`2.161` vs `2.356`/trace). However, this is a **fixed-weight comparison (not independently tuned)**: at identical `λ_sparse = 0.15`, the L1 derivative is strictly larger than the Cauchy derivative everywhere (at least `2.86×` larger, and `10×–175×` larger in the background and bright-reflector tails), producing `4.53×` larger sparsity loss at convergence (`0.4733` vs `0.1045`). Consequently, `B1` suppresses more of the `92.0%` near-zero background samples (`bg_mae_dim −14.2%`) at the expense of lower strong-reflector amplitude (`0.4097` vs `0.4174`), lower peak recall (`0.3268` vs `0.3389`, `253` fewer true peaks detected), higher `rec_nrmse` (`0.2551` vs `0.2423`), and `10×` larger final gradient norm (`1.0e-04` vs `1.0e-05`).
6. **Fixed-weight L1 data loss (`B2`, `λ_data = 1.0`) slightly underperforms `A5` on Gaussian-noise `M-B`** (`r = 0.6406` vs `0.6448`, `MAE = 0.004249` vs `0.004064`, `clean_rec_nrmse = 0.2379` vs `0.2123`), consistent with L2 being the maximum-likelihood estimator for Gaussian noise, while exhibiting a `2.59×` larger final unweighted data-loss value and `20×` larger final gradient norm (`2.0e-04` vs `1.0e-05`). Notably, `B2` attains the highest peak precision (`0.8327` at `±2 ms`) and lowest thin-bed separation error (`1.20 ms` across 5 resolved pairs), though true outlier robustness cannot be claimed because no impulsive/non-Gaussian spikes were injected into `M-B`.
7. **Is `A5 Full MAP` justified?** **Yes, with one honest caveat.** Every progressive term (`L_prior`, `L_Cauchy`, `L_TVx`, `L_TVt`) performs its intended physical role cleanly with zero interior thin-bed smearing from `L_TVt`, and `A5` sits directly on the Morozov noise floor (`rec_nrmse = 0.2423` vs `0.2418`). However, `A5` is **not** the highest-scoring configuration on every metric (`A3` edges `A5` in global correlation by `+0.0001` and amplitude ratio; fixed-weight `B1` beats `A5` by `+0.0087` in correlation and `−8.3%` in MAE because Stage 5 v2's `λ_sparse = 0.15` under-weights Cauchy relative to L1). The strong `B1` showing motivates a future matched-strength Cauchy vs. L1 Pareto sweep rather than blind replacement.

---

## 1. Audit of the Existing Stage 5 v2 Implementation

Before writing any ablation code, the production Stage 5 v2 solver (`notebooks/stage5/corrected_validation/scripts/physics_guided_model_v2.py`, lines 230–375) and Stage 5 configuration (`notebooks/stage5/config/stage5_config.yaml`) were inspected directly.

### 1.1 Exact Mathematical Formulation

For an observed seismic section $S_{\text{obs}} \in \mathbb{R}^{n_t \times n_x}$, stationary wavelet $W \in \mathbb{R}^{2c+1}$ (here $2c+1 = 61$, $c = 30$, i.e. $60\text{ ms}$ half-width at $\Delta t = 2\text{ ms}$), and amplitude-scaled frozen Stage 4C prior $R_p = \alpha_{\text{4C}} R_{\text{prior}}^{\text{raw}}$, Stage 5 v2 (`boundary_mode = "full_reg_tapered_edge_tvt"`) minimizes:

$$
\mathcal{L}_{\text{total}}(R)
= \lambda_{\text{data}} \mathcal{L}_{\text{data}}(R)
+ \lambda_{\text{prior}} \mathcal{L}_{\text{prior}}(R)
+ \lambda_{\text{sparse}} \mathcal{L}_{\text{Cauchy}}(R)
+ \lambda_{\text{TV}_x} \mathcal{L}_{\text{TV}_x}(R)
+ \lambda_{\text{TV}_t} \mathcal{L}_{\text{TV}_t}(R)
$$

where (with $r_{t,x} = (W * R)_{t,x} - S_{\text{obs},t,x}$ computed via `F.conv1d` with zero-padding `padding=c` and flipped kernel `W[::-1]`):

- **Tapered data consistency ($\mathcal{L}_{\text{data}}$):**
  $$\mathcal{L}_{\text{data}}^{\text{L2}} = \frac{1}{n_x n_t} \sum_{x,t} w_{\text{data}}(t)\, r_{t,x}^2, \qquad \mathcal{L}_{\text{data}}^{\text{L1}}\text{ (B2 only)} = \frac{1}{n_x n_t} \sum_{x,t} w_{\text{data}}(t)\, |r_{t,x}|$$
  Here $w_{\text{data}}(t) = 0$ on the truncated convolution collars $[0, c)$ and $[n_t - c, n_t)$, transitions smoothly $0 \to 1$ and $1 \to 0$ over `data_ramp = 16` interior cosine-taper samples using $u_k = \frac{1}{2}\left(1 - \cos\!\left(\frac{\pi k}{r_{\text{eff}}+1}\right)\right)$ for $k = 1, \dots, 16$, and equals $1$ across $[c + 16, n_t - c - 16)$.
- **U-Net learned prior ($\mathcal{L}_{\text{prior}}$):**
  $$\mathcal{L}_{\text{prior}} = \frac{1}{n_x n_t} \sum_{x,t} (R_{t,x} - R_{p,t,x})^2$$
- **Sparsity regularization ($\mathcal{L}_{\text{sparse}}$):**
  $$\mathcal{L}_{\text{Cauchy}} = \frac{1}{n_x n_t} \sum_{x,t} \sigma_s^2 \ln\!\left(1 + \frac{R_{t,x}^2}{\sigma_s^2}\right), \qquad \mathcal{L}_{\text{L1}}\text{ (B1 only)} = \frac{1}{n_x n_t} \sum_{x,t} |R_{t,x}|$$
- **Anisotropic lateral TV ($\mathcal{L}_{\text{TV}_x}$, Charbonnier-smoothed):**
  $$\mathcal{L}_{\text{TV}_x} = \frac{1}{(n_x - 1) n_t} \sum_{x=0}^{n_x-2} \sum_{t=0}^{n_t-1} \sqrt{(R_{t,x+1} - R_{t,x})^2 + \varepsilon_{\text{tv}}}$$
- **Tapered-edge temporal TV ($\mathcal{L}_{\text{TV}_t}$, Charbonnier-smoothed):**
  $$\mathcal{L}_{\text{TV}_t} = \frac{1}{n_x n_t} \sum_{x=0}^{n_x-1} \sum_{t=0}^{n_t-2} w_{\text{edge}}(t) \sqrt{(R_{t+1,x} - R_{t,x})^2 + \varepsilon_{\text{tv}}}$$
  where $w_{\text{edge}}(t) = 1 - \frac{1}{2}\big(w_{\text{data}}(t) + w_{\text{data}}(t+1)\big)$ on adjacent sample pairs $(t, t+1)$.

### 1.2 Verified Settings, Additional Code Parameters & Discrepancies

All seven weights and optimizer settings stated in the task prompt (`1.0, 0.35, 0.15, 0.08, 0.25`, Adam, `lr = 0.04`, `110` iterations) **match the actual Stage 5 v2 code exactly**. The following additional parameters and minor specification discrepancies were verified in the code and preserved verbatim:

| Item | Prompt / YAML Statement | Actual Stage 5 v2 Code (`physics_guided_model_v2.py`) | Impact on Ablation |
|---|---|---|---|
| `sigma_s` (Cauchy scale) | Not listed in prompt; `0.35` in `stage5_config.yaml:69` | `0.35` (`sigma_s² = 0.1225`, line 299) | Preserved; causes large penalty/gradient scale gap vs. `B1` L1. |
| `eps_tv` (Charbonnier TV) | Not listed in prompt; `1.0e-4` in YAML:71 | `1.0e-4` (line 301) | Preserved verbatim. |
| `Adam` extra defaults | Not listed | `betas=(0.9, 0.999)`, `eps=1e-8`, `weight_decay=0.0` (line 310) | Preserved verbatim. |
| `lam_tvt`, `data_ramp`, `boundary_mode` | Not present in `stage5_config.yaml` | Python defaults in `run_physics_guided_scenario_v2` (lines 266–268): `0.25`, `16`, `"full_reg_tapered_edge_tvt"` | Preserved verbatim (`A5` uses all three). |
| `clip_norm` (F3 input) | `clip_norm: 5.0` in `stage5_config.yaml:18` (legacy v1) | Stage 5 v2 uses `clip_mode="no_clip"` in `load_f3_inline_v2` | `no_clip` used for F3 secondary evaluation (matches Stage 5 v2 & Stage 6). |
| Initialization $R_0$ | "Existing initialization" | **Warm start:** `R = Rp_t.clone()` $= \alpha_{\text{4C}} R_{\text{prior}}^{\text{raw}}$ (line 292), **not** zeros | Held identical for all 7 runs, including `A1`, so only the loss changes. |
| `L_TVt` spatial support | "Including the existing tapered-edge treatment" | $w_{\text{edge}}(t) = 0$ for all $t \in [46, n_t - 47]$ (`652–2588 ms` on M-B); note $w_{\text{edge}}[45] = 0.00426$ touches $R[46]$ | `L_TVt` only directly acts on the top/bottom `92 ms` collar + ramp; weak coupling penetrates `~60 ms` inward via `W * R`. |
| `L_TVx` denominator | Trace-length-invariant comment says `nx * nt` | `torch.mean` over `diff_x` uses `(nx − 1) * nt` (line 335); `l_data` and `l_tvt` use `nx * nt` | Preserved verbatim (`680/681 = 0.9985` on M-B; bit-for-bit parity). |
| History logging | All components | Original logs `it == 1`, multiples of `10`, and `110` (line 358) | `run_ablation.py` logs **all 110** iterations + common-scale L2/L1 data diagnostics + gradient norm, without altering gradients. |
| Ambiguity 1: "F3 Track A input" | Mentioned in Section 10 | Stage 6 "Track A" was 50 synthetic models; real F3 field data is `IL 362` (`il362_original_seismic.npz`) | Evaluated on real F3 `IL 362` (field data, no ground-truth $R$). |
| Ambiguity 2: M-B wavelet | Stage 5 v2 uses stationary wavelet | `M-B` has a piecewise `Q = 70` non-stationary forward model, but Stage 5 v2 (`Stationary_PG_E0`) uses stationary `w_known = scale_passband_unity(W_true[295], 2.0, (15, 55))` at `t_ref = 1150 ms` | Exact stationary `w_known` reused (matches saved `MB_Piecewise_Q70_GainBal_R_e0`). |

---

## 2. Experimental Design & Fairness Controls

### 2.1 Primary Dataset: Marmousi2 `M-B`

- **Source:** Saved `notebooks/stage6_marmousi_benchmark/outputs/marmousi2_track_m1_primary_12db.npz` (regime `MB_Piecewise_Q70_GainBal`, **not regenerated**).
- **Grid:** `1061 × 681` ($t \in [560, 2680]\text{ ms}$, $\Delta t = 2\text{ ms}$; $x \in [0, 17000]\text{ m}$, $\Delta x = 25\text{ m}$).
- **Physics:** Lossless shallow overburden ($t < 1500\text{ ms}$), attenuated deeper section ($Q = 70$ for $t \ge 1500\text{ ms}$, gain-balanced), plus additive white Gaussian noise.
- **Measured noise floor (`Full_SubSeafloor`):**
  - $\|S_{\text{obs}} - S_{\text{clean}}\|_2 / \|S_{\text{clean}}\|_2 = \mathbf{0.2492}$ (`12.07 dB` SNR; `12.92 dB` across the entire `1061 × 681` grid).
  - Morozov noise ratio $\|S_{\text{obs}} - S_{\text{clean}}\|_2 / \|S_{\text{obs}}\|_2 = \mathbf{0.2418}$. Any reconstruction NRMSE below `0.2418` necessarily fits additive noise.
- **Measured stationary wavelet mismatch** $\|W_{\text{known}} * R_{\text{phys}} - S_{\text{clean}}\|_2 / \|S_{\text{clean}}\|_2$: `0.0002` in `Shallow_Layered` ($Q = \infty$), **`0.3909`** in `Deep_Sub1500` ($Q = 70$), and **`0.3483`** over `Full_SubSeafloor`. Thus deep residuals contain real deterministic attenuation mismatch in addition to Gaussian noise.
- **Scaling & prior constants (identical for all 7 runs):**
  - $\alpha_{\text{4C}} = \mathbf{3.999628}$ (`max |α_4C R_4c_raw − saved R_4c| = 0.000e+00`).
  - `scale_factor` $= R_{\text{phys}} / R_{\text{true,dim}} = \mathbf{132.238983}$ (from `notebooks/stage6_marmousi_resolution_study/outputs/scale_factors.json`). MAE is reported in both dimensionless $R$ (`refl_mae_dim`) and solver/physical unit-RMS units (`refl_mae_phys`).
  - Reference `R_phys` stats in `Full_SubSeafloor` (`951 × 641 = 609,591` samples): `max |R| = 42.882`, `RMS = 1.8412`, `P99 = 6.785`. Sample breakdown: `560,996` (`92.03%`) background (`|R_true| < 0.005`), `21,727` (`3.56%`) moderate (`0.015 ≤ |R_true| < 0.05`), and `3,036` (`0.50%`) bright (`|R_true| ≥ 0.10`).
  - Target broadband wavelet $W_{\text{target}}$ for `S_enh = W_target * R_est`: zero-phase Ormsby `6–12–78–96 Hz`, length `61`, $\Delta t = 2\text{ ms}$, passband-normalized to unity on `15–55 Hz`.
- **Evaluation regions:**
  - `Full_SubSeafloor`: `680–2580 ms`, `x = 0.5–16.5 km` (`951 × 641`, `641` traces, `20,919` true peaks above `0.015`).
  - `Shallow_Layered`: `680–1250 ms`, `x = 1.0–16.0 km`.
  - `Deep_Sub1500`: `1580–2580 ms`, `x = 0.5–16.5 km`.
  - `Deep_ThinBed_Salt_Flank`: `1920–2520 ms`, `x = 4.2–7.8 km`.
  - `Fault_Boundaries_Core`: `1200–1920 ms`, `x = 7.0–10.8 km`.
- **Fixed false-peak protocol:** `scipy.signal.find_peaks(|R_dim|, height=0.015, distance=2)` (`4 ms` minimum spacing), greedy one-to-one nearest match requiring **identical polarity** within `±1 sample (±2 ms)` primary (`±2 samples = ±4 ms` secondary). Threshold and tolerances are strictly identical across all seven runs.

### 2.2 Seven Ablation Configurations

| ID | Folder Slug | Label | Data Loss | Sparsity | $\lambda_{\text{data}}$ | $\lambda_{\text{prior}}$ | $\lambda_{\text{sparse}}$ | $\lambda_{\text{TV}_x}$ | $\lambda_{\text{TV}_t}$ |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| `A1` | `data_only` | A1 Data-only | Tapered L2 | — | `1.0` | `0.0` | `0.0` | `0.0` | `0.0` |
| `A2` | `data_prior` | A2 Data + Prior | Tapered L2 | — | `1.0` | `0.35` | `0.0` | `0.0` | `0.0` |
| `A3` | `data_prior_cauchy` | A3 + Cauchy | Tapered L2 | Cauchy | `1.0` | `0.35` | `0.15` | `0.0` | `0.0` |
| `A4` | `data_prior_cauchy_tvx` | A4 + TVx | Tapered L2 | Cauchy | `1.0` | `0.35` | `0.15` | `0.08` | `0.0` |
| `A5` | `full_map` | A5 Full MAP *(ref.)* | Tapered L2 | Cauchy | `1.0` | `0.35` | `0.15` | `0.08` | `0.25` |
| `B1` | `l1_sparsity` | B1 L1 sparsity *(fixed wt.)* | Tapered L2 | **L1** | `1.0` | `0.35` | `0.15` | `0.08` | `0.25` |
| `B2` | `l1_data` | B2 L1 data *(fixed wt.)* | **Tapered L1** | Cauchy | `1.0` | `0.35` | `0.15` | `0.08` | `0.25` |

---

## 3. Primary Marmousi2 `M-B` Quantitative Results

### 3.1 Required Summary Table (`Full_SubSeafloor`, `680–2580 ms`, `x = 0.5–16.5 km`)

| Experiment | Correlation (↑) | MAE (dim. $R$, ↓) | NRMSE (↓) | Amplitude ratio (RMS, →1)* | ACF FWHM (ms, ↓ narrower) | False peaks (/trace, ↓) |
|---|---:|---:|---:|---:|---:|---:|
| A1 Data-only | 0.5337 | 0.007112 | 0.8772 | 0.7677* | 7.957* | 16.981 |
| A2 Data + Prior | 0.6404 | 0.004351 | 0.7693 | 0.5911 | 10.154 | 2.612 |
| A3 + Cauchy | 0.6449 | 0.004179 | 0.7662 | 0.5872 | 10.112 | 2.583 |
| A4 + TVx | 0.6448 | 0.004064 | 0.7669 | 0.5790 | 10.300 | 2.356 |
| A5 Full MAP | 0.6448 | 0.004064 | 0.7669 | 0.5790 | 10.300 | 2.356 |
| B1 L1 sparsity | **0.6535** | **0.003725** | **0.7619** | 0.5644 | 10.121 | **2.161** |
| B2 L1 data | 0.6406 | 0.004249 | 0.7702 | 0.5780 | 10.170 | 2.234 |

*\*Caution on `A1`: `A1`'s seemingly closer-to-1 RMS amplitude ratio (`0.7677`) and narrower ACF FWHM (`7.957 ms`) are **noise-inflation artifacts**, not superior amplitude recovery or resolution — high-frequency additive noise boosts $\sqrt{\sigma_{\text{sig}}^2 + \sigma_{\text{noise}}^2}$ and narrows the zero-lag autocorrelation peak, at the cost of `16.981` false peaks/trace (`52.8%` FDR). Reference ACF FWHMs: `R_true = 2.794 ms`, `S_obs = 10.592 ms`.*

**External context references (same `M-B`, `12 dB`, `Full_SubSeafloor`, from existing benchmark outputs):**
- **Frozen Stage 4C prior (`R_4c`, before MAP, initialization $R_0$):** `corr = 0.6146`, `MAE = 0.004241`, `NRMSE = 0.7890`, `amp_ratio_rms = 0.5879`, `amp_ratio_strong = 0.4163`, `ACF FWHM = 9.684 ms`, `lat_corr = 0.7232`, `false peaks = 3.271/trace` (`prec = 0.7896`, `rec = 0.3763`).
- **Zero-initialized `Classical_Sparse_NoPrior` (from `table1_marmousi2_track_m1_metrics.csv`):** `corr = 0.3241`, `NRMSE = 0.9755`, `bb_snr_db = 2.52 dB`, `coh_60_95 = −0.2353`, `rec_nrmse = 0.2863`. Comparing `0.3241` vs. warm-started `A1` (`0.5337`) shows that even `A1` benefits substantially from sharing the Stage 4C warm start!
- **Saved `Stationary_PG_E0` (from `table1_marmousi2_track_m1_metrics.csv`):** `corr = 0.6448`, `NRMSE = 0.7669`, `refl_snr_db = 2.31 dB`, `amp_ratio = 0.5790`, `lat_corr = 0.6800`, `bb_corr = 0.8381`, `bb_snr_db = 5.24 dB`, `coh_60_95 = 0.7220`, `rec_nrmse = 0.2423` — **exact 4-decimal match with `A5 Full MAP`**.
- **Saved `NonStat_PG_E4_OneSided` (Stage 3 Hybrid-$Q$):** `corr = 0.6648`, `NRMSE = 0.7536`, `bb_snr_db = 5.91 dB` (showing that fixing the stationary wavelet mismatch below `1500 ms` adds even more correlation than changing Cauchy to fixed-weight L1 sparsity).

### 3.2 Extended Multi-Metric Breakdown (`Full_SubSeafloor`)

| Exp | MAE (phys) | SNR (dB) | PSNR (dB) | `rec_nrmse` (vs $S_{\text{obs}}$) | `clean_rec_nrmse` (vs $S_{\text{clean}}$) | `res_std` | `res_lat_corr` | Amp strong (`>0.015`) | Amp P95 strong | Amp bright (`≥0.10`) | Amp med (`0.015–0.05`) | Bg MAE (`<0.005`, dim.) | Sign acc (`>0.015`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 | 0.9404 | 1.14 | 28.48 | **0.1322** | 0.2155 | 0.1331 | 0.1370 | 0.4734 | 0.4361 | 0.3632 | 0.5502 | 0.006077 | 0.9616 |
| A2 | 0.5754 | 2.28 | 29.62 | 0.2283 | 0.2206 | 0.2298 | 0.3543 | **0.4262** | 0.4031 | 0.3402 | **0.4799** | 0.003051 | 0.9856 |
| A3 | 0.5526 | 2.31 | 29.66 | 0.2315 | 0.2185 | 0.2331 | 0.3485 | 0.4260 | **0.4033** | **0.3406** | 0.4790 | 0.002860 | 0.9860 |
| A4 | 0.5374 | 2.31 | 29.65 | 0.2423 | **0.2123** | 0.2440 | 0.2803 | 0.4174 | 0.4008 | 0.3372 | 0.4653 | 0.002717 | **0.9869** |
| A5 | 0.5374 | 2.31 | 29.65 | 0.2423 | **0.2123** | 0.2440 | 0.2803 | 0.4174 | 0.4008 | 0.3372 | 0.4653 | 0.002717 | 0.9868 |
| B1 | **0.4926** | **2.36** | **29.71** | 0.2551 | 0.2149 | 0.2568 | 0.2836 | 0.4097 | 0.3975 | 0.3350 | 0.4524 | **0.002331** | 0.9868 |
| B2 | 0.5619 | 2.27 | 29.61 | 0.2442 | 0.2379 | 0.2459 | 0.2972 | 0.4181 | 0.3946 | 0.3323 | 0.4710 | 0.002928 | 0.9858 |

*(Bold in amplitude columns denotes best among regularized runs `A2–B2`; `A1` is excluded from amplitude bolding due to noise overfitting.)*

| Exp | `S_enh` FWHM (ms) | `refl_lat_corr` (true=0.3382) | Semblance (3-tr) | Hoyer sparsity | `bb_corr` | `bb_snr_db` | `coh_60_95` | Prec `±2 ms` | Rec `±2 ms` | FDR `±2 ms` | Prec `±4 ms` | Rec `±4 ms` | FP/tr `±4 ms` | NRMSE vs `A5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 | 7.880 | 0.5347 | 0.6554 | 0.3446 | 0.7217 | 2.52 | 0.2768 | 0.4724 | **0.4659** | 0.5276 | 0.5217 | **0.5146** | 15.395 | 0.68441 |
| A2 | 9.976 | 0.6597 | 0.7165 | 0.5078 | 0.8313 | 5.10 | 0.6833 | 0.8156 | 0.3540 | 0.1844 | 0.8379 | 0.3636 | 2.296 | 0.07708 |
| A3 | 9.966 | 0.6595 | 0.7162 | 0.5273 | 0.8352 | 5.18 | 0.6996 | 0.8177 | 0.3552 | 0.1823 | 0.8390 | 0.3644 | 2.282 | 0.06180 |
| A4 | 10.076 | **0.6800** | **0.7276** | 0.5406 | 0.8381 | 5.24 | 0.7220 | 0.8244 | 0.3389 | 0.1756 | 0.8435 | 0.3467 | 2.100 | 0.00019 |
| A5 | 10.076 | **0.6800** | **0.7276** | 0.5406 | 0.8381 | 5.24 | 0.7220 | 0.8244 | 0.3389 | 0.1756 | 0.8435 | 0.3467 | 2.100 | 0.00000 |
| B1 | 9.997 | 0.6749 | 0.7240 | **0.5853** | **0.8452** | **5.37** | **0.7443** | 0.8315 | 0.3268 | 0.1685 | 0.8497 | 0.3340 | **1.928** | 0.06605 |
| B2 | **9.938** | 0.6708 | 0.7217 | 0.5142 | 0.8317 | 5.09 | 0.6932 | **0.8327** | 0.3408 | **0.1673** | **0.8540** | 0.3495 | 1.950 | 0.11095 |

### 3.3 Sub-Region Comparison (Reflectivity Correlation `r` / Dim. MAE / `rec_nrmse` / `coh_60_95`)

| Exp | `Shallow_Layered` ($Q=\infty$) | `Deep_Sub1500` ($Q=70$) | `Deep_ThinBed_Salt_Flank` | `Fault_Boundaries_Core` |
|---|---|---|---|---|
| A1 | `0.4964` / `0.005283` / `0.2010` / `0.3383` | `0.5386` / `0.008538` / `0.1170` / `0.2711` | `0.5580` / `0.010092` / `0.0993` / `0.2992` | `0.4760` / `0.007473` / `0.1384` / `0.2116` |
| A2 | `0.6840` / `0.002682` / `0.3075` / `0.7121` | `0.6259` / `0.005733` / `0.2135` / `0.6738` | `0.6344` / `0.007030` / `0.1842` / `0.7466` | `0.6234` / `0.004188` / `0.2409` / `0.6307` |
| A3 | `0.6956` / `0.002512` / `0.3126` / `0.7453` | `0.6293` / `0.005557` / `0.2163` / `0.6864` | `0.6365` / `0.006872` / `0.1871` / `0.7525` | `0.6295` / `0.004026` / `0.2458` / `0.6622` |
| A4 | `0.7005` / `0.002362` / `0.3348` / `0.7801` | `0.6282` / `0.005470` / `0.2243` / `0.7051` | `0.6342` / `0.006820` / `0.1928` / `0.7609` | `0.6385` / `0.003821` / `0.2635` / `0.7160` |
| A5 | `0.7005` / `0.002362` / `0.3348` / `0.7801` | `0.6282` / `0.005470` / `0.2243` / `0.7051` | `0.6342` / `0.006820` / `0.1928` / `0.7609` | `0.6385` / `0.003821` / `0.2635` / `0.7160` |
| B1 | **`0.7163`** / **`0.002062`** / `0.3533` / **`0.8131`** | **`0.6358`** / **`0.005093`** / `0.2357` / **`0.7255`** | **`0.6400`** / **`0.006457`** / `0.2044` / **`0.7716`** | **`0.6491`** / **`0.003531`** / `0.2821` / **`0.7544`** |
| B2 | `0.6901` / `0.002584` / `0.3045` / `0.7349` | `0.6251` / `0.005625` / `0.2326` / `0.6834` | `0.6344` / `0.006956` / `0.1996` / `0.7453` | `0.6325` / `0.004024` / `0.2806` / `0.6640` |

Two structural insights emerge from the sub-regions:
- In `Shallow_Layered` (where `W_known` is exact to `0.0002`), every regularizer (`A2 → A3 → A4/A5 → B1`) yields crisp monotonic gains in correlation (`0.6840 → 0.6956 → 0.7005 → 0.7163`) and 60–95 Hz coherence (`0.7121 → 0.7453 → 0.7801 → 0.8131`), with virtually zero false peaks (`0.028–0.047`/trace vs. `2.486` for `A1`).
- In `Fault_Boundaries_Core` (steeply dipping/faulted events), adding `L_TVx` (`A3 → A4`) does **not** smear away the faults — correlation rises `+0.0090` (`0.6295 → 0.6385`), `MAE` drops `−5.1%`, and `res_lat_corr` drops from `0.0850` to `0.0079` (removing almost all residual lateral structure). By contrast, in `Deep_Sub1500` (where dipping `Q=70` salt-flank reflectors dominate), `A3 → A4` slightly lowers correlation by `−0.0011` (`0.6293 → 0.6282`) and `clean_rec_nrmse` improves `0.2072 → 0.2036`.

### 3.4 Boundary-Collar Diagnostics (`L_TVt` Isolation)

| Exp | Top collar RMS (`[0:30]`, `560–618 ms`) | Bottom collar RMS (`[-30:]`, `2622–2680 ms`) | Top ramp `mean\|Δ_t R\|` (`[0:46]`) | Bottom ramp `mean\|Δ_t R\|` (`[-46:]`) |
|---|---:|---:|---:|---:|
| A1 | 4.1581 | 1.2679 | 1.1231 | 0.3532 |
| A2 | 4.1436 | 1.0604 | 1.0425 | 0.2498 |
| A3 | 4.1354 | 1.0384 | 1.0384 | 0.2387 |
| A4 | 4.1332 | 0.9950 | 1.0311 | 0.2142 |
| **A5** | **4.0061** (`−3.1%` vs A4) | **0.9370** (`−5.8%` vs A4) | **0.9436** (`−8.5%` vs A4) | **0.1575** (`−26.5%` vs A4) |
| B1 | 3.8982 | 0.8637 | 0.9196 | 0.1404 |
| B2 | 4.0066 | 0.9378 | 0.9480 | 0.1600 |

Exact `|A5 − A4|` spatial localization confirms zero interior degradation:
- Inside top collar + ramp (`[0:46]`): `max |A5 − A4| = 0.7197`.
- Inside bottom collar + ramp (`[-46:]`): `max |A5 − A4| = 0.7227`.
- Inside `[46:-46]` (`652–2588 ms`): `max |A5 − A4| = 2.388e-02`, occurring **strictly at index `46` (`t = 652.0 ms`, `x = 6075 m`)** — the exact sample touching the final ramp weight $w_{\text{edge}}[45] = 0.00426$ and coupled to the damped collar across the 61-sample (`±60 ms`) wavelet support.
- Inside `[76:-76]` (`712–2528 ms`, beyond one wavelet half-width from the ramp): `max |A5 − A4| = 6.626e-04`, `RMSE = 1.463e-05`.
- Inside the two deep/mid-depth Figure 4 trace windows (`1300–1385 ms` at `2.6 km` and `1985–2065 ms` at `4.2 km`): **`max |A5 − A4| = 0.0`**.

---

## 4. Thin-Bed Recovery (`6` Verified Marmousi2 `M-B` Pairs)

Each pair uses exact reflector positions from `R_true_2ms` (`thinbed_pair_recovery.csv`), with local polarity-matched peak detection (`|R| ≥ 0.20 × local_max`, search tolerance `±2 samples = ±4 ms`; Rayleigh dip `< 0.81` for same-polarity pairs).

| Pair (`x`, true TWT, polarity) | True sep | A1 (`est / a1, a2`) | A2 (`est / a1, a2`) | A3 (`est / a1, a2`) | A4 (`est / a1, a2`) | A5 (`est / a1, a2`) | B1 (`est / a1, a2`) | B2 (`est / a1, a2`) |
|---|---:|---|---|---|---|---|---|---|
| `GasSand_Pinchout_12ms` (`2.6 km`, `1336–1348 ms`, `−/+`) | 12 ms | 12 / `0.465, 0.488` | 12 / `0.451, 0.472` | 12 / `0.452, 0.472` | 12 / `0.450, 0.471` | 12 / `0.450, 0.471` | 12 / `0.451, 0.470` | 12 / `0.409, 0.435` |
| `EastFlank_Shallow_16ms` (`12.8 km`, `1048–1064 ms`, `−/+`) | 16 ms | 22 / `0.421, 0.769` | 20 / `0.402, 0.515` | 20 / `0.403, 0.510` | 20 / `0.396, 0.491` | 20 / `0.396, 0.491` | 20 / `0.389, 0.462` | 20 / `0.417, 0.528` |
| `SaltFlank_Deep_16ms` (`4.2 km`, `2016–2032 ms`, `−/+`) | 16 ms | 14 / `0.680, 0.346` | 14 / `0.686, 0.352` | 14 / `0.686, 0.352` | 14 / `0.667, 0.354` | 14 / `0.667, 0.354` | 14 / `0.660, 0.350` | 14 / `0.663, 0.331` |
| `SaltFlank_Deep_12ms` (`4.2 km`, `2282–2294 ms`, `+/−`) | 12 ms | 6 / `0.464, 0.764` | 10 / `0.424, 0.379` | 10 / `0.419, 0.379` | **12** / `0.414, 0.357` | **12** / `0.414, 0.357` | **12** / `0.394, 0.344` | **12** / `0.408, 0.385` |
| `DeepReservoir_14ms` (`10.0 km`, `2014–2028 ms`, `+/−`) | 14 ms | **MERGED** | **14** / `0.298, 0.161` | 16 / `0.302, 0.161` | 16 / `0.298, 0.155` | 16 / `0.298, 0.155` | 16 / `0.299, 0.154` | **14** / `0.358, 0.214` |
| `SaltFlank_Deep_6ms_same` (`4.2 km`, `2488–2494 ms`, `−/−`) | 6 ms | **MERGED** | **MERGED** | **MERGED** | **MERGED** | **MERGED** | **MERGED** | **MERGED** |
| **Summary (resolved / mean `|sep err|`)** | — | **4/6** (`3.50 ms`) | **5/6** (`1.60 ms`) | **5/6** (`2.00 ms`) | **5/6** (`1.60 ms`) | **5/6** (`1.60 ms`) | **5/6** (`1.60 ms`) | **5/6** (**`1.20 ms`**) |

- All regularized models (`A2–B2`) resolve **5/6** pairs (all opposite-polarity `12–16 ms` pairs), whereas `A1` fails on `DeepReservoir_14ms` (`4/6` resolved) and suffers severe `6 ms` timing distortion on `EastFlank_Shallow_16ms` and `SaltFlank_Deep_12ms`.
- The deep attenuated same-polarity `6 ms` doublet (`SaltFlank_Deep_6ms_same`, `t ≈ 2490 ms`) merges across **all** seven configurations — below the practical `~8–12 ms` resolution limit at `2 ms` sampling under `Q = 70` attenuation.
- Adding `L_TVx` (`A3 → A4`) improved `SaltFlank_Deep_12ms` (`10 → 12 ms`, exact), bringing mean separation error down from `2.00` to `1.60 ms` without merging a single resolved pair.
- Adding `L_TVt` (`A4 → A5`) produced **zero** change in separation or amplitude ratio on all 6 pairs.
- `B1` preserved `5/6` resolved (`1.60 ms`), with the lowest mean amplitude recovery (`0.439 / 0.356` vs. `0.445 / 0.366` for `A5`).
- `B2` achieved the lowest mean separation error (`1.20 ms`) by matching `DeepReservoir_14ms` exactly (`14 ms`), at the expense of greater amplitude shrinkage on the bright `GasSand_Pinchout_12ms` pair (`0.409 / 0.435` vs. `0.450 / 0.471` for `A5`).

---

## 5. Fixed-Weight Scale Analysis (`B1` & `B2`) and Convergence

### 5.1 Why `B1` (L1 Sparsity) Is Not Directly Comparable at Fixed `λ_sparse = 0.15`

Because Cauchy sparsity is parameterized as $\phi_C(r) = \sigma_s^2 \ln(1 + r^2/\sigma_s^2)$ with $\sigma_s = 0.35$ ($\sigma_s^2 = 0.1225$), its derivative is $\phi_C'(r) = \frac{2r}{1 + (r/\sigma_s)^2}$, which attains a **global maximum** of only $\phi_C'(\sigma_s) = \sigma_s = \mathbf{0.35}$ — whereas L1 has $|\phi_{\text{L1}}'(r)| = \mathbf{1.0}$ for all $r \neq 0$:

| $\|R\|$ (solver units) | Physical regime (dim. $R$) | $\phi_C(R)$ | $\phi_{\text{L1}}(R)$ | Ratio $\text{L1}/\text{Cauchy}$ | $\|\phi_C'(R)\|$ | $\|\phi_{\text{L1}}'(R)\|$ | Slope ratio |
|---:|---|---:|---:|---:|---:|---:|---:|
| `0.05` | Background (`0.0004`) | `0.00247` | `0.05000` | `20.2×` | `0.0980` | `1.0000` | **`10.2×`** |
| `0.35` | Cauchy peak (`0.0026`) | `0.08491` | `0.35000` | `4.1×` | **`0.3500`** | `1.0000` | **`2.86×`** *(min)* |
| `1.00` | Weak reflector (`0.0076`) | `0.27136` | `1.00000` | `3.7×` | `0.2183` | `1.0000` | **`4.58×`** |
| `5.00` | Moderate (`0.0378`) | `0.65212` | `5.00000` | `7.7×` | `0.0488` | `1.0000` | **`20.5×`** |
| `10.00` | Strong (`0.0756`) | `0.82149` | `10.00000` | `12.2×` | `0.0245` | `1.0000` | **`40.9×`** |
| `42.88` | Peak M-B (`0.3243`) | `1.17802` | `42.88000` | `36.4×` | `0.0057` | `1.0000` | **`175.0×`** |

Hence, at `λ_sparse = 0.15`, `B1` exerts a **strictly stronger** shrinkage gradient at **every** amplitude (`2.86×` to `175×`), producing `5.10×` larger sparsity loss at iteration 1 (`0.5713` vs `0.1120`) and `4.53×` at iteration 110 (`0.4733` vs `0.1045`). Its edge on correlation and MAE therefore demonstrates that **stronger background suppression helps at 12 dB** — NOT that L1 is inherently superior to an equivalently weighted Cauchy penalty (e.g., `λ_sparse ≈ 0.45–0.70` or smaller `σ_s`).

### 5.2 Scale & Gradient Differences in `B2` (L1 Data Loss)

At fixed `λ_data = 1.0`, the unweighted L1 data term starts `1.37×` larger than L2 (`0.32255` vs `0.23532`) and ends **`2.59×` larger** (`0.14471` vs `0.05583`). Because the regularization weights are unchanged, `B2` effectively increases data fidelity relative to the prior and lateral TV for small/moderate residuals (`|r| < 0.5`, where `d|r|/dr = 1 > 2|r|`), while **capping** the gradient on large residuals (`|r| > 0.5`) such as bright reflectors (`GasSand_Pinchout_12ms`). Consequently, `B2` drifts `20.3%` further from the U-Net prior (`final_prior_loss = 0.1279` vs `0.1063`) and increases unweighted `L_TVx` by `14.1%` (`0.3803` vs `0.3333`). Both `B1` and `B2` also retain larger final gradient norms due to the non-smooth kink at zero (`|·|`).

### 5.3 Optimization Convergence Summary (Iteration 1 → 110)

> *Note: Total loss values belong to different objective functions and must **not** be compared directly across runs. Interpret each curve relative to its own initial value and compare the common-scale unweighted components.*

| Exp | Active total (`1 → 110`) | Common L2 data (`1 → 110`) | Common L1 data (`1 → 110`) | Prior MSE (`1 → 110`) | Active sparsity (`1 → 110`) | Lateral TV (`1 → 110`) | Edge TVt (`1 → 110`) | `‖∇L‖₂` (`1 → 110`) | Time (s) |
|---|---|---|---|---|---|---|---|---|---:|
| A1 | `0.23532 → 0.01642` | `0.23532 → 0.01642` | `0.32255 → 0.09602` | `0.00000 → 0.75099` | `0.11198 → 0.20550` | `0.33600 → 0.90918` | `0.05295 → 0.05605` | `1.12e-3 → 3.0e-5` | 4.23 |
| A2 | `0.23532 → 0.08830` | `0.23532 → 0.04971` | `0.32255 → 0.16003` | `0.00000 → 0.11026` | `0.11198 → 0.11728` | `0.33600 → 0.42809` | `0.05295 → 0.05245` | `1.12e-3 → 1.0e-5` | 4.07 |
| A3 | `0.25212 → 0.10532` | `0.23532 → 0.05109` | `0.32255 → 0.16261` | `0.00000 → 0.10783` | `0.11198 → 0.10994` | `0.33600 → 0.41358` | `0.05295 → 0.05188` | `1.13e-3 → 1.0e-5` | 4.06 |
| A4 | `0.27900 → 0.13478` | `0.23532 → 0.05588` | `0.32255 → 0.17148` | `0.00000 → 0.10386` | `0.11198 → 0.10497` | `0.33600 → 0.33502` | `0.05295 → 0.05076` | `1.13e-3 → 1.0e-5` | 4.12 |
| A5 | `0.29224 → 0.14664` | `0.23532 → 0.05583` | `0.32255 → 0.17145` | `0.00000 → 0.10630` | `0.11198 → 0.10446` | `0.33600 → 0.33329` | `0.05295 → 0.04509` | `1.13e-3 → 1.0e-5` | 4.20 |
| B1 | `0.36114 → 0.20747` | `0.23532 → 0.06161` | `0.32255 → 0.18048` | `0.00000 → 0.11138` | `0.57134 → 0.47330` | `0.33600 → 0.31268` | `0.05295 → 0.04347` | `1.18e-3 → 1.0e-4` | 3.95 |
| B2 | `0.37947 → 0.24796` | `0.23532 → 0.05624` | `0.32255 → 0.14471` | `0.00000 → 0.12790` | `0.11198 → 0.11182` | `0.33600 → 0.38026` | `0.05295 → 0.04516` | `9.00e-4 → 2.0e-4` | 4.21 |

All regularized runs (`A2–B2`) converge cleanly within `~50–60` iterations with zero NaNs/Infs; `A1` never plateaus, drifting continuously away from the prior (`0 → 0.751`) and climbing in lateral TV (`0.336 → 0.909`).

---

## 6. Secondary Field-Data Evaluation: Real F3 `IL 362`

> **Important:** True subsurface reflectivity is **unavailable** on real F3 field data. Therefore **no correlation, MAE, or false-peak rate against true reflectivity is computed or reported**. This is strictly a field-data stability, reconstruction, and sensitivity assessment.

- **Input:** `notebooks/outputs/f3_reconstruction/il362_original_seismic.npz` (`923 × 951`, $t \in [4, 1848]\text{ ms}$, $\Delta t = 2\text{ ms}$, `XL 300–1250`, global survey scale `9717.0`, `clip_mode = "no_clip"`).
- **Wavelet:** Stage 5 `S1 PG-Well` (`well_lsq_joint_opendtect_wlt_600_1300ms_2ms.npy`, reversed polarity `−1`, length `61`).
- **Analysis window:** `200–1640 ms` (matching `stage5_config.yaml`). Outputs saved separately under `results/F3_secondary/`.

| Exp | `rec_nrmse` | `res_std` | `res_lat_corr` | `refl_rms` | `refl_p995_abs` | `refl_lat_corr` | Semblance (3-tr) | `R` FWHM (ms) | `S_enh` FWHM (ms) | Hoyer sparsity | Top collar RMS | Bot collar RMS | NRMSE vs `A5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 | 0.0407 | 0.0390 | 0.6670 | 1.4060 | 4.7362 | 0.7964 | 0.8368 | 5.689 | 5.998 | 0.2472 | 0.9386 | 1.8737 | 0.7545 |
| A2 | 0.2778 | 0.2665 | 0.7612 | 1.0246 | 3.9296 | 0.8926 | 0.9047 | 6.593 | 6.386 | 0.3023 | 0.2895 | 1.4016 | 0.0733 |
| A3 | 0.2826 | 0.2711 | 0.7585 | 1.0129 | 3.9346 | 0.8924 | 0.9044 | 6.572 | 6.392 | 0.3198 | 0.2600 | 1.3794 | 0.0616 |
| A4 | 0.2946 | 0.2826 | 0.6813 | 1.0010 | 3.8887 | **0.9093** | **0.9163** | 6.603 | 6.409 | 0.3220 | 0.2517 | 1.3605 | 0.0002 |
| A5 | 0.2946 | 0.2826 | 0.6813 | 1.0010 | 3.8885 | **0.9093** | **0.9163** | 6.603 | 6.409 | 0.3220 | 0.2351 | 1.2607 | 0.0000 |
| B1 | 0.3115 | 0.2988 | 0.6858 | 0.9573 | 3.8325 | 0.9063 | 0.9137 | 6.549 | 6.438 | **0.3615** | 0.1713 | 1.1555 | 0.0778 |
| B2 | 0.2845 | 0.2729 | 0.6737 | 1.0418 | 3.9061 | 0.8896 | 0.9025 | 6.570 | 6.347 | 0.2918 | 0.2336 | 1.2834 | 0.1908 |

**Field-data takeaways (remarkably consistent with Marmousi2 `M-B`):**
- Relative sensitivities `nrmse_vs_A5_R` mirror Marmousi2 `M-B` almost identically across `A1–A5` and `B1`: `A1 = 0.7545` (vs `0.6844`), `A2 = 0.0733` (`0.0771`), `A3 = 0.0616` (`0.0618`), `A4 = 0.0002` (`0.00019`), `B1 = 0.0778` (`0.0661`).
- `A1` drives F3 `rec_nrmse` down to `0.0407` (extreme overfitting of field noise & wavelet mismatch), inflating `refl_rms` by `+40.5%` (`1.406` vs `1.001`) and cutting lateral continuity (`0.7964` vs `0.9093`).
- `A3 → A4` (`L_TVx`) lowers residual lateral correlation (`0.7585 → 0.6813`) while raising reflector continuity (`0.8924 → 0.9093`) and 3-trace semblance (`0.9044 → 0.9163`).
- `A4 → A5` (`L_TVt`) keeps the `200–1640 ms` interior unchanged (`max |A5 − A4| = 3.354e-03` in `[100:820]`, `0.7515` overall) while reducing top/bottom collar RMS by **`−6.6%` / `−7.3%`**.
- `B1` reduces `refl_rms` by `−4.4%` (`1.001 → 0.957`), trims extreme amplitudes (`p99.5: 3.8885 → 3.8325`), increases Hoyer sparsity (`0.3220 → 0.3615`), and lifts `rec_nrmse` by `+5.7%` (`0.2946 → 0.3115`).
- `B2` diverges nearly twice as much on real F3 (`nrmse_vs_A5_R = 0.1908` vs `0.1110` on `M-B`), with lower `rec_nrmse` (`0.2845`) and higher `refl_rms` (`1.0418`), reflecting higher real-data residual weight sensitivity under the heavier-tailed/coherent field residuals (`res_lat_corr ≈ 0.68`).

---

## 7. Direct Answers to the Nine Scientific Questions

Throughout these answers, four distinct quantities are kept strictly separate: **(i)** observed seismic reconstruction (`rec_nrmse`), **(ii)** reference reflectivity recovery (`corr`, `MAE`, `NRMSE`, amplitude ratios), **(iii)** visual appearance / smoothness (`lat_corr`, `semblance`), and **(iv)** thin-bed resolution (pair separability and `ACF FWHM`).

### 1. How much improvement does the U-Net prior provide over data-only inversion?
**Massive — it is the single most impactful term in the entire objective.** Moving from `A1` to `A2` improves `Full_SubSeafloor` reflectivity correlation by **`+0.1067`** (`0.5337 → 0.6404`), reduces dimensionless MAE by **`−38.8%`** (`0.007112 → 0.004351`), reduces NRMSE by **`−0.1079`** (`0.8772 → 0.7693`), cuts false peaks by **`−84.6%`** (`16.981 → 2.612`/trace; FDR `0.5276 → 0.1844`), lifts broadband SNR by **`+2.58 dB`** (`2.52 → 5.10 dB`) and `60–95 Hz` coherence by **`+0.4065`** (`0.2768 → 0.6833`), and increases resolved thin-bed pairs from `4/6` to `5/6`. Equally important, `A1` *degraded* the frozen 4C initialization (`0.6146 → 0.5337`), whereas `A2` *improves* upon it (`0.6146 → 0.6404`, `+0.0258`), proving that data consistency plus the U-Net prior outperforms either alone. Note that `A1` still enjoyed the Stage 4C warm start (zero-initialized `Classical_Sparse_NoPrior` reached only `0.3241`).

### 2. Does Cauchy sparsity improve thin-bed recovery and amplitude preservation?
**Amplitude preservation: yes (for bright events). Thin-bed pair recovery: essentially neutral (slightly mixed).** Adding `0.15 × L_Cauchy` (`A2 → A3`) increases Hoyer sparsity (`0.5078 → 0.5273`), trims background MAE (`−6.3%`), raises `Full_SubSeafloor` correlation (`0.6404 → 0.6449`), and **preserves** strong/bright reflector amplitudes (`amp_ratio_strong`: `0.4262 → 0.4260`; `amp_ratio_bright`: `0.3402 → 0.3406`, essentially zero shrinkage) and peak recall (`0.3540 → 0.3552`). On thin beds, `ACF FWHM` tightens marginally (`10.154 → 10.112 ms`), both `A2` and `A3` resolve `5/6` pairs, and `DeepReservoir_14ms` shifts by 1 sample (`14 → 16 ms`, mean `|sep err|` `1.60 → 2.00 ms`).

### 3. Does lateral TV improve geological continuity?
**Yes, cleanly, on both synthetic Marmousi2 and real F3.** Adding `0.08 × L_TVx` (`A3 → A4`) raises `Full_SubSeafloor` adjacent-trace correlation (`0.6595 → 0.6800`) and 3-trace semblance (`0.7162 → 0.7276`), while on real F3 `IL 362` it raises lateral correlation (`0.8924 → 0.9093`) and semblance (`0.9044 → 0.9163`) and reduces residual lateral correlation (`0.7585 → 0.6813`). Critically, it does **not** harm `Fault_Boundaries_Core` — correlation there increases `+0.0090` (`0.6295 → 0.6385`) and `res_lat_corr` drops to `0.0079` — and it cuts global false peaks by `−8.8%` (`2.583 → 2.356`/trace). Note that `R_true`'s raw sample-wise adjacent-trace correlation is only `0.3382` (dipping spike trains shift by `1–2` samples across `Δx = 25 m`), so higher `refl_lat_corr` reflects smoother, laterally coherent band-limited reflectivity events rather than literal sample-identical spikes.

### 4. Does temporal TV reduce unstable reflectivity variations?
**Yes, specifically where Stage 5 v2 places it — in the boundary collars and ramps — with zero interior penalty.** Because `w_edge_tvt` is localized to the top/bottom `92 ms` collar + ramp, `A4 → A5` cuts Marmousi2 `M-B` bottom-ramp vertical variation `mean|Δ_t R|` by **`−26.5%`** (`0.2142 → 0.1575`), top-ramp by **`−8.5%`** (`1.0311 → 0.9436`), and collar RMS by `−3.1% / −5.8%` (and F3 `IL 362` top/bottom collar RMS by `−6.6% / −7.3%`). It does **not** test *global* interior temporal TV (which was already shown in Stage 5 v2 design to risk smearing interior thin beds); within the interior `[76:-76]`, `max |A5 − A4|` is only `6.626e-04`.

### 5. Which configuration provides the best balance between reflectivity accuracy and seismic reconstruction?
- **Between observed/clean reconstruction and amplitude-faithful reflectivity (`A1–A5`):** **`A5 Full MAP`** (tied with `A4` in the interior, plus boundary protection) achieves the **best clean-seismic reconstruction** (`clean_rec_nrmse = 0.2123`), sits right on the `0.2418` Morozov noise floor (`rec_nrmse = 0.2423`), preserves bright-reflector amplitudes (`0.3372`), and retains strong correlation (`0.6448`), continuity (`0.6800`), and `60–95 Hz` coherence (`0.7220`). If boundary collars are discarded and peak recall/amplitude matter most, `A3` is a close runner-up (`r = 0.6449`, `rec = 0.3552`, `amp_str = 0.4260`, `rec_nrmse = 0.2315`).
- **Strictly on global reflectivity accuracy (`corr`, `MAE`, `NRMSE`, `bb_snr_db`, `fp/tr`):** **`B1` (fixed-weight L1 sparsity)** is #1 (`r = 0.6535`, `MAE = 0.003725`, `NRMSE = 0.7619`, `2.161` fp/tr), trading slightly worse observed reconstruction (`0.2551` vs `0.2423`), slightly worse clean reconstruction (`0.2149` vs `0.2123`), and slightly lower amplitude recovery (`0.4097` vs `0.4174`).

### 6. Does L1 sparsity outperform or underperform Cauchy sparsity?
**At the fixed weight `λ_sparse = 0.15`, L1 (`B1`) outperforms Cauchy (`A5`) on denoising-dominated global metrics, and underperforms on amplitude retention, recall, reconstruction, and optimization smoothness.**
- `B1` wins: `corr` (`0.6535` vs `0.6448`, and in all 5 sub-regions), `MAE` (`−8.3%`), `NRMSE` (`0.7619` vs `0.7669`), `bb_snr_db` (`5.37` vs `5.24 dB`), `coh_60_95` (`0.7443` vs `0.7220`), `fp/tr` (`−8.3%`), `ACF FWHM` (`10.12` vs `10.30 ms`), and collar RMS (`−2.7% / −7.8%`).
- `A5` (Cauchy) wins: `amp_ratio_rms` (`0.5790` vs `0.5644`), `amp_ratio_strong` (`0.4174` vs `0.4097`), `amp_ratio_bright` (`0.3372` vs `0.3350`), `amp_ratio_med` (`0.4653` vs `0.4524`), thin-bed pair amplitude ratios (`0.445/0.366` vs `0.439/0.356`), peak recall (`0.3389` vs `0.3268`, `+253` true peaks), `rec_nrmse` (`0.2423` vs `0.2551`), `clean_rec_nrmse` (`0.2123` vs `0.2149`), `refl_lat_corr` (`0.6800` vs `0.6749`), and `10×` smaller final gradient norm (`1e-5` vs `1e-4`).
- **Crucial caveat:** Because L1's effective gradient is `2.86×–175×` stronger than Cauchy's at `λ_sparse = 0.15` (Section 5.1), this result reflects **effective regularization strength**, not a scale-matched comparison.

### 7. Does L1 data loss improve robustness compared with L2 data loss?
**No improvement on Gaussian-noise `M-B`; mixed/inconclusive for real outliers.** On `M-B`, `B2` scores lower than `A5` on `corr` (`0.6406` vs `0.6448`), `MAE` (`0.004249` vs `0.004064`), `NRMSE` (`0.7702` vs `0.7669`), `clean_rec_nrmse` (`0.2379` vs `0.2123`), `bb_snr_db` (`5.09` vs `5.24 dB`), `coh_60_95` (`0.6932` vs `0.7220`), and bright-reflector amplitude (`0.3323` vs `0.3372`), and shows `20×` larger final gradient norm (`2e-4` vs `1e-5`). Its two minor bright spots are highest peak precision (`0.8327` at `±2 ms`, `2.234` fp/tr) and exact `14 ms` separation on `DeepReservoir_14ms` (mean `|sep err| = 1.20 ms`). On real F3 `IL 362`, `B2` lowers `rec_nrmse` (`0.2845` vs `0.2946`) but reduces lateral continuity (`0.8896` vs `0.9093`) and shifts substantially from `A5` (`nrmse_vs_A5_R = 0.1908`) due to the `2.59×` effective data-term scale shift. Because `M-B` uses Gaussian noise without impulsive outliers, L1's theoretical outlier advantage remains untested here.

### 8. Are any improvements obtained at the expense of excessive smoothing or false reflectors?
**Yes — modest, quantifiable trade-offs exist at both ends of the regularization spectrum:**
- **`A1` (under-regularized):** Its low `rec_nrmse` (`0.1322`) and narrow `ACF FWHM` (`7.96 ms`) are entirely bought at the expense of **extreme false reflectors** (`16.981`/trace, `52.8%` FDR, `bg_mae_dim = 0.006077`).
- **`A4/A5` (`+ L_TVx`):** Its `−8.8%` false-peak reduction and `+0.0205` lateral-continuity gain come with slight vertical/amplitude damping: `ACF FWHM` widens `10.11 → 10.30 ms` (`+0.19 ms`), peak recall drops `0.3552 → 0.3389` (`−1.63` pp), and `amp_ratio_strong` dips `0.4260 → 0.4174`. However, it is **not** excessive smoothing: `5/6` thin-bed pairs stay resolved and `Fault_Boundaries_Core` correlation *improves*.
- **`B1` (stronger L1 sparsity):** Its `+0.0087` correlation and `−8.3%` MAE gains come with measurable shrinkage of weaker/moderate events (`med_rat: 0.4653 → 0.4524`, recall `0.3389 → 0.3268`), pushing `rec_nrmse` (`0.2551`) slightly above the `0.2418` noise floor.
- **Global amplitude bias (all regularized models):** Every model (`A2–B2`, plus frozen 4C prior `0.4163`) recovers only `~0.41–0.43` of strong-reflector peak amplitude (`~0.33–0.34` on bright spikes `|R| ≥ 0.10`) and `~0.56–0.59` of total RMS, because spike reflectivity energy above `~80–90 Hz` cannot be recovered purely from band-limited seismic without introducing false spikes.

### 9. Is the full MAP formulation justified by quantitative results?
**Yes — as a clean, well-balanced reference formulation, every single term earns its place; however, `A5` is not globally optimal on every metric.**
- `L_data` alone fails (`r = 0.5337`).
- `L_prior` provides the indispensable leap (`+0.1067` in `r`, `−84.6%` false peaks).
- `L_Cauchy` improves `r` (`+0.0045`) and background cleanliness without shrinking bright reflectors.
- `L_TVx` strengthens continuity, faults (`+0.0090`), clean-seismic fidelity (`0.2123`), `60–95 Hz` coherence (`+0.0224`), and `SaltFlank_Deep_12ms` recovery, with only tiny global-`r` cost (`−0.0001`).
- `L_TVt` cleanly protects the `92 ms` boundaries (`−26.5%` bottom-ramp oscillation on M-B; `−7.3%` collar RMS on F3) at zero interior thin-bed cost.
- **Honest caveat:** The ablation also reveals that Stage 5 v2's `λ_sparse = 0.15` for Cauchy is **conservative** (under-penalized relative to `B1` L1 at `0.15`), and that **replacing the stationary wavelet with a non-stationary Hybrid-$Q$ wavelet** (`r = 0.6648` in the existing benchmark) provides a larger correlation gain (`+0.0200`) than any individual regularization tweak after `L_prior`.

---

## 8. Visual Comparisons Index

All five publication-quality 300-DPI figures reside in `MAP_ABLATION_STUDY_2026/figures/` with shared color scales and zero AGC:

1. [`figures/reflectivity_comparison.png`](figures/reflectivity_comparison.png) — True reflectivity plus all 7 ablation configurations (`clip ±0.06` dimensionless $R$; dashed green line marks the `t = 1500 ms` $Q = \infty \to Q = 70$ transition). Clearly illustrates `A1`'s pervasive noise speckle vs. the clean structure of `A2–B2`.
2. [`figures/reconstruction_comparison.png`](figures/reconstruction_comparison.png) — Observed $S_{\text{obs}}$, reconstructed $S_{\text{rec}} = W_{\text{known}} * R_{\text{est}}$ (`clip ±2.6`), and residual $S_{\text{obs}} - S_{\text{rec}}$ (`clip ±1.3`) for all 7 configurations. Shows `A1`'s near-blank residual (noise overfitting) vs. the expected Gaussian-noise residual plus coherent deep salt-flank attenuation mismatch in `A2–B2`.
3. [`figures/metric_comparison.png`](figures/metric_comparison.png) — Six-panel bar chart (`Correlation ↑`, `MAE ↓`, `NRMSE ↓`, `Amplitude ratio → 1.0`, `ACF FWHM ↓` with True $R = 2.79\text{ ms}$ dashed line, `False peaks/trace ↓`) on `Full_SubSeafloor`.
4. [`figures/thin_bed_comparison.png`](figures/thin_bed_comparison.png) — Top/middle rows: `Deep Salt Flank` zoom (`2240–2520 ms`, `4.2–6.2 km`, `clip ±0.06`) for True $R$ and all 7 configs. Bottom row: 1D trace overlays of reflectivity and reconstructed seismic for `Gas-Sand Pinch-Out` (`x = 2.6 km`, `12 ms`) and `Deep Salt Flank` (`x = 4.2 km`, `16 ms`). *Note: `A4` is omitted from the 1D trace-overlay legend because it is strictly identical to `A5` in both windows (`max |A5 − A4| = 0.0`).*
5. [`figures/loss_comparison.png`](figures/loss_comparison.png) — 110-iteration convergence histories: active total loss (log scale; do not compare magnitudes across objectives), common-scale tapered L2 data residual (log scale), unweighted prior MSE, active sparsity term (Cauchy vs. `B1` L1 on different scales), unweighted lateral TV, and unweighted tapered-edge temporal TV.

---

## 9. Limitations & Recommended Future Experiments (Not Run Here)

1. **No independent weight tuning for `B1`/`B2`:** Required by the ablation protocol. A follow-up Pareto sweep varying Cauchy `λ_sparse ∈ [0.15, 0.30, 0.45, 0.60, 0.90]` and `σ_s ∈ [0.10, 0.20, 0.35]` against L1 `λ_sparse ∈ [0.02, 0.05, 0.10, 0.15]` would separate functional-form differences from effective-weight differences.
2. **Stationary wavelet on a `Q = 70` dataset:** Stationary `w_known` leaves a `0.3909` deterministic forward-model mismatch below `1500 ms`. Repeating this ablation on lossless `M-A` (`Q = ∞`) and on the Stage 3 non-stationary `E4-OneSided` Hybrid-$Q$ solver would isolate regularization effects from attenuation mismatch.
3. **Warm-start coupling in `A1`:** Holding `R_0 = α_4C R_prior_raw` fixed guarantees strict fairness across loss objectives, but `A1` retains partial Stage 4C benefit (compare `0.5337` vs. `0.3241` zero-initialized).
4. **No impulsive/non-Gaussian outlier test for `B2`:** To rigorously test `B2`'s robustness, add a Laplace/spike-noise variant of `M-B` (e.g., `2%` corrupted traces/samples).
5. **Single SNR (`12 dB`) and single synthetic realization:** No bootstrap confidence intervals across multiple noise seeds or SNR levels (`6, 12, 18 dB`) were computed in this primary ablation.

---

## 10. Dataset Attribution

- **AGL Elastic Marmousi2:** Copyright 2004 Allied Geophysical Laboratory, University of Houston, TX, USA. Licensed under Creative Commons Attribution 4.0 International (CC BY 4.0: https://creativecommons.org/licenses/by/4.0). Reference: Martin, G. S., Wiley, R., & Marfurt, K. J. (2006), *Marmousi2: An elastic upgrade for Marmousi*, *The Leading Edge*, 25(2), 156–166, `doi:10.1190/1.2172306`.
- **F3 Demo 2023:** Dutch North Sea 3D seismic volume and well data (dGB Earth Sciences / OpendTect).
