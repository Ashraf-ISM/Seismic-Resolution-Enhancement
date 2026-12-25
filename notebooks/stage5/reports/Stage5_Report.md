# Stage 5 Technical Report — Scenario-Based Physics-Guided Seismic Resolution Enhancement (F3 North Sea)

*Date: 2026-12-12 | Seed: 42 | Pretrained Checkpoint: `notebooks/outputs/stage4c/unet_4c_best.pt` (preserved read-only, SHA-256 `a69f2d108ffb29bbc84386dc386bdec283451370e9f820f2528e5bc382bae70a`)*

---

## 1. Scientific Motivation

In Stage 4C, a 2D `UNetSmall` model trained on F3-like synthetic data (dense geostatistical impedance, $Q$-attenuation, coloured noise) resolved the severe sparsity and negative-polarity collapse of earlier Stage 4/4B checkpoints, achieving high in-sample seismic reconstruction ($r = 0.907$). However, two fundamental gaps remained before claiming genuine seismic resolution enhancement on the F3 North Sea field dataset:

1. **Wavelet & Polarity Uncertainty (Stages 4D–4E):** Our multi-well calibration audit (`notebooks/audit/wavelet_calibration/`) established that **no single survey-wide F3 wavelet is definitively calibrated**. Reversed polarity (positive AI jump $\to$ trough) is strongly favoured provisionally across four independent wells (under unstretched sonic TDR `opendtect_wlt`, 4/4 wells $p \le 0.035$; 4/4 independent LOWO LSQ wavelets $p \le 0.021$, mean $r = +0.426$) and matches OpendTect's stored `stat_120.wvlt`, while constant phase is only bounded near $180^\circ \pm 30^\circ$ and statistical vs well-based spectra diverge by $\sim 25\,\text{Hz}$ in peak frequency due to F3's blue reflectivity spectrum.
2. **Normal-Polarity Training Mismatch & Lack of Field Forward-Model Enforcement:** `unet_4c_best.pt` was trained on **normal-polarity** synthetic data and never enforces an explicit field-wavelet forward model $S(t) = W(t) * R(t) + N(t)$ during inference. Feeding reversed-polarity F3 seismic directly into frozen 4C produces sign-inverted geological reflectivity ($r = -0.350$ across 4 wells under TDR-B).

Stage 5 therefore implements a **scenario-based physics-guided framework** spanning seven wavelet configurations (`S1`–`S5`) to evaluate whether physics-guided enhancement improves thin-bed visibility and vertical resolution while preserving geological continuity, amplitude fidelity, and well-log consistency under explicit wavelet uncertainty.

---

## 2. Wavelet Scenario Selection

All seven scenarios use 61-sample ($122\,\text{ms}$) wavelets at $\Delta t = 2\,\text{ms}$ from Stage 4E (`notebooks/audit/wavelet_calibration/wavelets/`). Polarity signs and phase rotations were verified programmatically to eliminate double polarity reversal (`well_lsq_joint_opendtect_wlt` is already reversed with $w[30] = -1.0$, whereas `stat_pooled` has a positive central peak $w[30] = +1.0$ and is negated for reversed scenarios):

| Scenario | Group Directory | Source Wavelet (2 ms) | Polarity | Phase Rot | $w[0]$ | $f_{\text{peak}}$ (Hz) | $f_{\text{centroid}}$ (Hz) | $\phi_0$ (deg) | Well Leakage Disclosure |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| **S1** | `S1_well_lsq` | `well_lsq_joint_opendtect_wlt_600_1300ms_2ms.npy` | Reversed ($-1$) | $0^\circ$ | $-1.000$ | 34.4 | 38.1 | $+174.6^\circ$ | Wavelet fitted on 4 wells (LOWO blind check included) |
| **S2** | `S2_statistical` | `-stat_pooled_600_1300ms_2ms.npy` | Reversed ($-1$) | $0^\circ$ | $-1.000$ | 59.8 | 44.6 | $+180.0^\circ$ | 100% blind to all wells |
| **S3_m30** | `S3_well_phase` | S1 rotated $-30^\circ$ | Reversed ($-1$) | $-30^\circ$ | $-0.891$ | 34.7 | 38.1 | $+145.8^\circ$ | Base wavelet on 4 wells; phase perturbed |
| **S3_p30** | `S3_well_phase` | S1 rotated $+30^\circ$ | Reversed ($-1$) | $+30^\circ$ | $-0.894$ | 34.7 | 38.2 | $-155.6^\circ$ | Base wavelet on 4 wells; phase perturbed |
| **S4_m30** | `S4_statistical_phase` | S2 rotated $-30^\circ$ | Reversed ($-1$) | $-30^\circ$ | $-0.899$ | 59.8 | 44.6 | $+149.9^\circ$ | 100% blind to all wells |
| **S4_p30** | `S4_statistical_phase` | S2 rotated $+30^\circ$ | Reversed ($-1$) | $+30^\circ$ | $-0.899$ | 59.8 | 44.6 | $-149.9^\circ$ | 100% blind to all wells |
| **S5** | `S5_normal_polarity` | `+stat_pooled_600_1300ms_2ms.npy` | **Normal ($+1$)** | $0^\circ$ | $+1.000$ | 59.8 | 44.6 | $0.0^\circ$ | 100% blind (polarity falsification control) |

---

## 3. Model Architecture & Checkpoint Verification

- **Architecture:** Exact `UNetSmall` (`in_channels=1`, `out_channels=1`, `base=16`, GroupNorm, ReLU, `ConvTranspose2d`, linear $1\times 1$ output, no output activation; **483,153 parameters**, 64 tensors).
- **Checkpoint:** `notebooks/outputs/stage4c/unet_4c_best.pt` (selected at epoch 22, validation Pearson $r = 0.6688$, val L1 $= 0.2217$).
- **Read-Only Integrity:** Loaded with `strict=True`, parameters frozen (`requires_grad=False`), and SHA-256 hash (`a69f2d108f...2bae70a`) verified identical before and after Stage 5 execution. Live tiled inference on IL 362 reproduced the archived Stage 4C reflectivity array with max absolute difference `0.00e+00`.
- **Preprocessing (identical across all scenarios):** Native $4\,\text{ms}$ SEG-Y inlines upsampled to $2\,\text{ms}$ via polyphase band-limited resampling (`scipy.signal.resample_poly(..., padtype='line')`, 923 samples spanning $4$–$1848\,\text{ms}$ with exact alignment at even indices to native $4\,\text{ms}$ samples), globally scaled by one RMS constant per inline (IL 362 RMS $= 2504.41$), clipped to $\pm 5.0$, tiled in $128\times 128$ patches with stride $64$ and Hann floor $0.05$.

---

## 4. Physics-Guided Methodology

Stage 5 explicitly separates **frozen neural inference** from **scenario-specific physics-guided variational optimization** (never pretending that `unet_4c_best.pt` weights were trained with these scenario wavelets):

1. **Polarity-Aligned Frozen 4C Prior:** For scenario $k$ with polarity sign $p_k \in \{-1, +1\}$, the frozen 4C network generates the structural reflectivity prior $R_{\text{prior}}^{(k)} = f_{\theta_{\text{4C}}}(p_k S_{\text{obs}})$ using identical weights across all seven configurations. One fixed global passband calibration scalar ($\alpha_{\text{4C}} = 4.4586$ on IL 362, computed once from Baseline 4C) maps 4C training units to passband-unity reflectivity units.
2. **Physics-Guided Variational Reflectivity Inversion:** Starting from $\alpha_{\text{4C}} R_{\text{prior}}^{(k)}$, Adam (`lr = 0.04`, `110` iterations) minimizes over the interior time domain:
   $$\mathcal{J}_k(R) = \lambda_{\text{data}} \|W_k * R - S_{\text{obs}}\|_2^2 + \lambda_{\text{prior}} \|R - \alpha_{\text{4C}} R_{\text{prior}}^{(k)}\|_2^2 + \lambda_{\text{sparse}}\,\mathbb{E}\!\left[\sigma_s^2 \ln\!\left(1 + \frac{R^2}{\sigma_s^2}\right)\right] + \lambda_{\text{tv}_x}\,\mathbb{E}\!\left[\sqrt{(\nabla_x R)^2 + \epsilon}\right]$$
   with physically justified weights ($\lambda_{\text{data}}=1.0, \lambda_{\text{prior}}=0.35, \lambda_{\text{sparse}}=0.15, \sigma_s=0.35, \lambda_{\text{tv}_x}=0.08, \epsilon=10^{-4}$):
   - *Data consistency & wavelet forward model:* Exact 1D convolution with flipped PyTorch `F.conv1d` kernel verified against `scipy.signal.fftconvolve` (`max_err < 2e-6`).
   - *4C structural prior:* Stabilizes inversion across wavelet spectral notches (e.g., S1's ~49 Hz trough) without losing data fidelity.
   - *Cauchy reflectivity sparsity:* Suppresses small background noise/sidelobes while preserving strong reflector amplitudes without L1 amplitude shrinkage bias.
   - *Anisotropic lateral TV:* Enforces lateral geological continuity along crosslines while avoiding vertical smoothing that would degrade thin-bed resolution.
3. **Amplitude-Preserving Broadband Zero-Phase Synthesis:** Both $W_k$ and the fixed broadband target wavelet $W_{\text{target}}$ (zero-phase Ormsby $6$–$12$–$78$–$96\,\text{Hz}$, strictly below the $125\,\text{Hz}$ original $4\,\text{ms}$ Nyquist) are scaled to unity mean amplitude in the core $15$–$55\,\text{Hz}$ passband. Enhanced seismic is $S_{\text{enh}}^{(k)} = (p_k W_{\text{target}}) * R^{(k)}$ (preserving native F3 display polarity and passband amplitude scale with **no per-scenario AGC**), while geological-convention broadband reflectivity is $S_{\text{enh, geo}}^{(k)} = W_{\text{target}} * R^{(k)}$ ($+\Delta AI \to$ positive peak) for direct well comparison.

---

## 5. Experimental Configuration

- **Executed Inlines:** All four complete F3 well inlines: `IL 362` (primary, 951 traces, well `F02-1` at XL 336), `IL 722` (587 traces, `F03-2` at XL 848), `IL 442` (951 traces, `F03-4` at XL 1007), and `IL 244` (951 traces, `F06-1` at XL 387).
- **Analysis Window:** `200–1640 ms` (full interior section avoiding top mute and boundary padding); well ties evaluated strictly on the audited `600–1300 ms` target interval.
- **Display Convention:** Fixed identical symmetric clip `±2.98` (99th percentile of normalized original IL 362) across all scenarios.
- **Environment:** Python 3.11.16, PyTorch 2.14.1+cpu, NumPy 2.4.6, SciPy 1.17.1, pandas 3.0.6, matplotlib 3.11.2, segyio 1.9.14; total end-to-end runtime 240.8 s on CPU (`seed = 42`).

---

## 6. Quantitative Results

### A. Primary Inline IL 362 (`200–1640 ms`)

| Scenario | $f_{\text{centroid}}$ (Hz) | −6 dB BW (Hz) | 60–100 Hz Energy | $>125$ Hz Artifact | RMS Ratio | $r_{\text{orig}}$ | ACF FWHM (ms) | Sharpness | Lat. Adj. $r$ | 3-Tr Semb. | Recon $r$ | Recon NRMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Original** | 47.30 | 42.97 | 0.2782 | 0.000004 | 1.000 | 1.000 | 6.95 | 0.431 | 0.857 | 0.878 | 1.000 | 0.000 |
| **Baseline 4C** | 49.47 | 13.67 | 0.3326 | 0.000000 | 1.000 | 0.915 | 6.55 | 0.418 | 0.945 | 0.944 | 0.914 | 0.446 |
| **S1 (Well-LSQ, rev 0°)** | **50.90** | 39.06 | 0.3147 | **0.000000** | **0.959** | 0.917 | **6.41** | **0.444** | **0.909** | **0.914** | 0.956 | 0.296 |
| **S2 (Stat, rev 0°)** | 48.39 | **60.55** | 0.3192 | **0.000000** | 0.929 | **0.968** | 6.75 | 0.426 | 0.908 | 0.915 | **0.990** | **0.144** |
| **S3_m30 (LSQ, −30°)** | 49.49 | 37.11 | 0.2685 | 0.000000 | 0.936 | 0.893 | 6.58 | 0.436 | 0.907 | 0.912 | 0.944 | 0.332 |
| **S3_p30 (LSQ, +30°)** | 52.35 | 41.02 | 0.3632 | 0.000000 | 0.935 | 0.819 | 6.24 | 0.454 | 0.910 | 0.914 | 0.949 | 0.322 |
| **S4_m30 (Stat, −30°)** | 48.42 | 60.55 | 0.3183 | 0.000000 | 0.903 | 0.897 | 6.75 | 0.427 | 0.906 | 0.913 | 0.980 | 0.204 |
| **S4_p30 (Stat, +30°)** | 48.37 | 60.55 | 0.3183 | 0.000000 | 0.906 | 0.892 | 6.75 | 0.426 | 0.907 | 0.914 | 0.981 | 0.197 |
| **S5 (Stat, norm 0° CTRL)** | 48.41 | 60.55 | 0.3205 | 0.000000 | 0.930 | 0.968 | 6.73 | 0.428 | 0.910 | 0.916 | 0.990 | 0.143 |

- **Cross-inline stability (IL 362, 722, 442, 244):** S1 consistently raises spectral centroid from $43.88 \pm 5.85\,\text{Hz}$ (Original) to $47.73 \pm 5.53\,\text{Hz}$, narrows ACF FWHM from $7.45 \to 6.85\,\text{ms}$, preserves RMS ($0.945 \pm 0.031$), maintains high forward reconstruction ($0.959 \pm 0.006$), and raises lateral continuity from $0.841 \to 0.898$. S2 achieves near-exact data consistency across all four inlines (`rec_corr` $= 0.989 \pm 0.001$).
- **Zero super-Nyquist hallucination:** Every scenario maintains `>125 Hz` energy $= 0.0000\%$.

### B. Controlled Synthetic Thin-Bed Wedge Benchmark (Ground Truth Known, 15.5 dB Local SNR)

| Wedge Type | Metric | Original | Baseline 4C | **S1 (matched)** | S2 (stat) | S3_m30 | S3_p30 | S5 (norm CTRL) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Opposite (+1, −1)** | Min resolved (ms) / Frac | 4 / 1.00 | 4 / 1.00 | **4 / 1.00** | 6 / 0.95 | 4 / 1.00 | 6 / 0.95 | 6 / 0.95 |
| | False reflectors / trace | 1.74 | 0.84 | **0.05** | 0.95 | 0.11 | 0.05 | 0.58 |
| | Timing error (ms) / SNR (dB) | 0.58 / 4.06 | 0.47 / 5.15 | **0.32 / 7.98** | 0.44 / 4.59 | 0.90 / 5.65 | 1.67 / 5.48 | 0.61 / 4.52 |
| **Same (+1, +1) Rayleigh** | Min resolved (ms) / Frac | 12 / 0.79 | 10 / 0.84 | **10 / 0.84** | 10 / 0.84 | 10 / 0.84 | 10 / 0.84 | 10 / 0.84 |
| | False reflectors / trace | 1.63 | 1.21 | **0.00** | 0.63 | 0.21 | 0.00 | 0.90 |
| | Timing error (ms) / SNR (dB) | 0.53 / 3.74 | 0.56 / 4.20 | **0.50 / 6.75** | 0.75 / 4.11 | 0.31 / 5.33 | 1.69 / 5.24 | 0.81 / 3.99 |

When the wavelet is accurately matched (`S1`), Stage 5 genuinely improves Rayleigh thin-bed separability on same-polarity beds ($12\,\text{ms} \to 10\,\text{ms}$), cuts timing error ($0.58 \to 0.32\,\text{ms}$), eliminates false noise reflectors ($1.74/1.63 \to 0.05/0.00$ per trace), and boosts SNR by $+3.0$ to $+3.9\,\text{dB}$. Critically, phase mismatch (`S3_p30`, `S4_p30`) degrades timing error to $1.47$–$1.69\,\text{ms}$, demonstrating why wavelet uncertainty must be tracked explicitly.

---

## 7. Visual Comparisons

- **Master Comparison (`figures/fig_01_master_comparison_all_scenarios.png`):** Across both geological intervals (F02-1 dipping clinoform foresets at `700–1250 ms` and central-eastern prograding bright events at `500–1050 ms`) under fixed clip `±2.98`, **S1** and **S2** sharpen internal clinoform bedding and suppress random inter-trace noise while preserving structural dip, reflector geometry, and amplitude balance. Phase rotations (`S3 ±30°`, `S4 ±30°`) visibly shift peak–trough symmetry on strong events.
- **Per-Scenario 8-Panel Diagnostic Sheets (`figures/fig_scenario_*.png`):** Show clean, geologically coherent difference sections (no salt-diapir blowup or tile seams), broadened in-band spectra tapering smoothly to zero before $125\,\text{Hz}$, and nearly identical log-density amplitude distributions vs Original F3.

---

## 8. Multi-Well Geological Validation (`F02-1`, `F03-2`, `F03-4`, `F06-1`)

Evaluated over `600–1300 ms` against QC-filtered well reflectivity convolved with $W_{\text{target}}$ (`figures/fig_02_well_validation_4wells.png`, `tables/well_validation_4wells.csv`):

| Scenario | TDR-B (`opendtect_wlt`) F02-1 / F03-2 / F03-4 / F06-1 | TDR-B Mean $r$ (# sig +) | TDR-A (`checkshot_sonic_drift`) Mean $r$ (# sig +) | Leakage Status |
|---|---|---:|---:|---|
| **S1** | `+0.426* / +0.202* / +0.493* / +0.461*` | **`+0.395`** (**4/4**) | `+0.114` (2/4) | 4-well wavelet (see LOWO below) |
| **S1_LOWO_blind_check** | `+0.415* / +0.211* / +0.520* / +0.420*` | **`+0.392`** (**4/4**) | `+0.128` (2/4) | **100% blind to validation well** |
| **S3_m30** | `+0.349* / +0.188* / +0.498* / +0.486*` | `+0.380` (4/4) | `+0.112` (2/4) | Base wavelet on 4 wells |
| **S2** | `+0.410* / +0.235* / +0.476* / +0.385*` | `+0.376` (**4/4**) | **`+0.158`** (2/4) | **100% blind to all wells** |
| **Original (−F3)** | `+0.368* / +0.213* / +0.504* / +0.418*` | `+0.376` (4/4) | `+0.149` (2/4) | Baseline reference |
| **S3_p30** | `+0.441* / +0.188 / +0.420* / +0.358*` | `+0.352` (3/4) | `+0.106` (1/4) | Base wavelet on 4 wells |
| **S4_m30 / S4_p30** | `+0.333*..+0.492*` / `+0.218*..+0.430*` | `+0.360` / `+0.339` (4/4) | `+0.150` / `+0.144` | **100% blind to all wells** |
| **Baseline 4C (raw)** | `-0.367 / -0.152 / -0.458 / -0.424` | **`-0.350`** (**0/4**) | `-0.124` (0/4) | Unaligned normal-polarity 4C |
| **S5 (Normal CTRL)** | `-0.418 / -0.218 / -0.475 / -0.394` | **`-0.376`** (**0/4**) | **`-0.160`** (0/4) | **100% blind (falsification control)** |

Key geological validation insights:
1. **Reversed polarity decisively outperforms normal polarity at all four wells:** Under TDR-B, all reversed scenarios (`S1`–`S4`) achieve significant positive ties (`+0.339` to `+0.395`, 4/4 wells $p \le 0.035$ for S1/S2), whereas normal-polarity control **S5** (`-0.376`) and unaligned **Baseline 4C** (`-0.350`) invert geological polarity (`0/4` positive).
2. **Zero wavelet-leakage inflation in S1:** `S1_LOWO_blind_check` (`+0.392`, 4/4 wells $p \le 0.019$) virtually matches `S1` (`+0.395`).
3. **Honest field-validation nuance:** S1 improves 4-well correlation modestly over Original F3 (`+0.395` vs `+0.376` under TDR-B, driven by gains at F02-1 `+0.368 -> +0.426` and F06-1 `+0.418 -> +0.461`), while under TDR-A (`checkshot_sonic_drift`), S2 (`+0.158`) slightly leads Original (`+0.149`) and S1 (`+0.114`) due to the unresolved F03-4 4.1 m datum error and F03-2 checkshot offset. Formation markers (`FS8`, `FS7`, `Truncation`, `Top Foresets`, `FS6`, `MFS4`, `FS4`), AI, GR, and porosity transitions align coherently with the enhanced reflectors.

---

## 9. Uncertainty & Robustness Analysis (`figures/fig_04_uncertainty_and_robustness.png`)

- **Robust vs Scenario-Dependent Features:** Across all six reversed-polarity scenarios (`S1`, `S2`, `S3 ±30°`, `S4 ±30°`), **81.7%** of strong reflectors remain structurally stable (`cross-scenario SD < 0.5 |mean|`; ensemble `SD/RMS = 0.324`). Major clinoform sequences, unconformities, and bright horizons are robust.
- **Phase uncertainty dominates spectral uncertainty (~1.85× larger):** Changing phase by $\pm 30^\circ$ produces `RMS(S3_+30 - S3_-30) / RMS_orig = 0.668` (and `0.675` for S4), nearly twice the spectral difference `RMS(S1 - S2) / RMS_orig = 0.362`.
- **Polarity blindness of seismic-only metrics:** `S2` and `S5` differ by only `0.081` RMS in seismic display (`rec_corr = 0.990` for both), yet their estimated reflectivities are **anti-correlated (`r = -0.983`)**. Only independent well validation separates true polarity from its mirror image.
- **Artificial high-frequency events:** Suppressed completely above the original Nyquist (`>125 Hz = 0.000%`), and synthetic wedge false-reflector rates drop to `0.00–0.05/trace` for S1.

---

## 10. Remaining Scientific Limitations

1. **No definitively certified field wavelet:** S1's superiority over S2 depends on TDR-B (`opendtect_wlt`); raw checkshot provenance (`Checkshot/*_TD.txt`), F03-4's 4.1 m KB mismatch, and missing caliper logs for F03-2, F03-4, and F06-1 remain unresolved.
2. **Stationary wavelet per scenario:** A single wavelet is applied across `200–1640 ms`, whereas Stage 4E showed $\sim 10\,\text{Hz}$ spectral attenuation below $1000\,\text{ms}$. Depth/time-variant $Q$-aware wavelets are a natural next step.
3. **Variational inference vs retrained self-supervised network:** Stage 5 kept `unet_4c_best.pt` strictly frozen as a structural prior and solved the physics-guided objective via per-inline variational optimization. This guarantees checkpoint preservation and exact forward consistency, but is slower than single-pass amortized inference if scaled to the entire 651-inline 3D volume.
4. **Real-data sub-tuning ground truth:** While controlled synthetic wedges prove genuine thin-bed resolution gain (`12 ms -> 10 ms` same-polarity, `+3.0 to +3.9 dB` SNR, `0.00–0.05` false reflectors/trace), real-F3 well ties are band-limited by TDR accuracy ($\pm 2$–$4\,\text{ms}$) and can verify polarity and macro-geological consistency better than sub-2 ms thin-bed separation.

---

## 11. Final Conclusions

1. **Best Overall Quantitative Scenario — `S1` (Well-based LSQ, reversed, $0^\circ$) with `S2` (Statistical reversed, $0^\circ$) as conservative data-fidelity reference:**
   - **S1** leads on **4-well geological validation under TDR-B** (`mean r = +0.395`, `4/4` significant, verified leakage-free by `S1_LOWO = +0.392`), **spectral broadening** (`f_centroid`: $47.3 \to 50.9\,\text{Hz}$, ACF FWHM $6.95 \to 6.41\,\text{ms}$), **amplitude preservation** (`RMS ratio = 0.959`), and **controlled thin-bed wedge performance** (`SNR = 7.98 / 6.75 dB`, `0.00–0.05` false reflectors/trace).
   - **S2** leads on **strict seismic data consistency** (`rec_corr = 0.990`, `NRMSE = 0.144`), **100% well-blindness**, and **TDR-A checkshot well mean** (`+0.158`), while providing gentler bandwidth extension (`48.4 Hz`).
2. **Genuine Resolution Improvement:** Demonstrated quantitatively on controlled ground-truth thin-bed wedges (narrower Rayleigh limit, half the timing error, near-zero false reflectors) and supported on F3 by consistent temporal narrowing (`ACF FWHM -7.8%`), in-band `60–100 Hz` recovery with `0.000%` super-Nyquist artifacts, higher lateral continuity (`+0.052` adjacent trace correlation), and preserved/modestly improved 4-well geological correlation under TDR-B. Because real-F3 sub-tuning ground truth is constrained by TDR/caliper gaps, field resolution gains should be reported as **physically consistent, well-supported enhancement pending full checkshot/caliper certification**.
3. **Polarity Conclusion:** Independent 4-well validation decisively confirms **reversed polarity** (`S1`–`S4`) over both normal-polarity control **S5** and unaligned **Baseline 4C**.

---

## 12. Independent Scientific Validation Audit (`notebooks/stage5/validation/`)

Following initial Stage 5 completion, a dedicated read-only validation audit was executed under `notebooks/stage5/validation/` (executed notebook: `Stage5_Scientific_Validation.ipynb`, full report: `Stage5_Validation_Report.md`, 6 publication-quality 300-DPI figures, 35 tables) preserving `unet_4c_best.pt` and all existing outputs unmodified:

- **Task 1 (Scenario Sensitivity & Wavelet Provenance):** All 7 saved scenario outputs strictly minimize cross-wavelet forward residual NRMSE on the diagonal `j = i` (`0.0` error vs Stage 4E wavelets). Wavelet phase perturbation (`±30°`: `0.668–0.675` RMS diff, `0.837–0.847` on strong reflectors) is ~`1.85×` larger than spectral difference (`S1 vs S2`: `0.362`), while polarity (`S2 vs S5`) is nearly invisible in display seismic (`r = +0.996`) yet completely inverted in reflectivity (`r = -0.983`).
- **Task 2 (Model vs Physics Audit & Implementation Bugs):** Confirmed frozen `UNetSmall` takes no wavelet input (`R_prior = f_4C(-S)` is identical across all 6 reversed scenarios; 100% of phase/spectral adaptation comes from variational optimization). Exposing polarity-aligned frozen 4C (`Baseline_4C_rev_aligned`) and pure physics-only deconvolution (`PureVar_S1`, `lam_prior = 0`) confirmed genuine synergy: 4C alone has weak forward consistency on `S1` (`rec_corr = 0.824`), while `PureVar_S1` inflates RMS by `+10.8–22.2%` across `S1`'s spectral notch. Two implementation issues were identified for next-stage remediation: (i) an unregularized top/bottom 60 ms boundary collar inflating `R_est` edge RMS `9.8×` (strictly outside `200–1640 ms`, zero effect on reported metrics) and (ii) upstream `clip_norm = 5.0` compression of `0.06–0.33%` extreme bright spots (`max |S/RMS| = 9.46–10.51`). Also proved that `W_target` (`6–12–78–96 Hz`) mathematically caps same-polarity `S_enh` Rayleigh resolution above `8 ms` (`valley/peak = 0.912 > 0.81`).
- **Task 3 (Independent Synthetic Thin-Bed Benchmark, Zero Clipping, 4–32 ms × 4 Bed Types × 2 Wavelets × 4 SNRs):** Matched Stage 5 beats both Original and `Baseline_4C_aligned` (`S1`: median min sep `16→12 ms`, `+3.81 dB` GT SNR, `4.7×` fewer false peaks; `S2`: `12→8 ms`, `+2.53 dB` GT SNR, `3.3×` fewer false peaks). Raw `R_est` resolves `8 ms` same-polarity unequal `(+1, +0.5)` beds across all 4 SNRs (`75–100%`, `0.00` false/tr) on `W=S2` before `W_target` re-merges them.
- **Task 4 (Frequency & Amplitude Falsification Tests):** Under TDR-B, strictly blind `S1_LOWO_blind` improves real four-well `60–95 Hz` coherence from `+0.244` (Original) and `+0.230` (`4C_aligned`) to **`+0.292`** (`S1 = +0.306`), while `>95 Hz` drops to noise (`-0.03`). On pure F3-spectrum noise (zero geology), Stage 5 suppresses `60–100 Hz` noise (`0.69–0.72×`, `6×` fewer false peaks), whereas `PureVar_S1` amplifies noise (`1.179×`).
- **Task 5 (Expanded Real-Well Validation with Paired Bootstrap):** Isolating `Baseline_4C_rev_aligned` (`+0.361`) shows that Stage 5 adds `+0.031–0.034` over polarity-aligned 4C and `+0.016–0.020` over Original (`+0.376`) under TDR-B, outperforming both `4C_aligned` and `PureVar_S1` (`+0.368`). However, `0/4` wells reach 95% paired block-bootstrap significance for `Δr > 0` vs Original, and `10.8–36.5 ms` TDR-A vs TDR-B discrepancies (`F03-4` 4.1 m KB conflict, `F06-1` checkshot end at 1221 ms, missing calipers on 3/4 wells) remain the overriding field-validation bottleneck.
- **Updated Scientific Verdict:** Genuine thin-bed resolution gain is **demonstrated on controlled synthetics** and **physically consistent / `60–95 Hz` well-supported on F3 under TDR-B**, while full-band field validation remains **modest and provisional** pending checkshot/caliper certification and boundary-collar / bright-spot clipping fixes.
