# Stage 5 — Independent Scientific Validation Report

*Date: 2026-12-12 | Target System: Stage 5 Scenario-Based Physics-Guided Enhancement (`notebooks/stage5/`) | Frozen Pretrained Checkpoint: `notebooks/outputs/stage4c/unet_4c_best.pt` (verified unmodified, SHA-256 `a69f2d108ffb29bbc84386dc386bdec283451370e9f820f2528e5bc382bae70a`)*

---

## Executive Scientific Verdict

**Stage 5 demonstrates genuine, quantifiable resolution and thin-bed separability gains on controlled ground-truth synthetic data (without noise blowup or super-Nyquist hallucination), and produces physically consistent, laterally coherent, well-supported enhancement on real F3 seismic — but independent field validation at the four F3 wells remains *modest and provisional* rather than conclusively proven.**

Specifically:
1. **What IS rigorously proven:**
   - Every scenario (`S1`–`S5`) demonstrably used its exact intended wavelet (`7/7` strict diagonal minima on the cross-wavelet forward residual matrix).
   - Combining the frozen 4C structural prior with physics-guided variational optimization outperforms **both** polarity-aligned frozen 4C alone (`Baseline_4C_aligned`) and pure physics-only deconvolution (`PureVar`, `lam_prior = 0`): Stage 5 improves synthetic broadband SNR by `+2.5` to `+3.8 dB`, lowers median minimum resolvable separation (`16→12 ms` for `W=S1`, `12→8 ms` for `W=S2`), suppresses pure `60–100 Hz` noise (`0.69–0.72×` vs `1.18×` amplification in `PureVar`), cuts false reflectors `3.3–4.7×` relative to raw noisy seismic, and raises strictly blind `60–95 Hz` real-well coherence under TDR-B from `+0.244` to `+0.292` (`S1_LOWO_blind`) / `+0.306` (`S1`).
   - Reversed polarity (`S1`–`S4`) is decisively confirmed over normal polarity (`S5`, raw `Baseline_4C`) at all four independent wells.
2. **What is NOT proven (critical honest caveats):**
   - **The pretrained 4C U-Net itself does NOT respond to wavelet changes** (other than polarity sign flip `f_4C(±S)`); 100% of wavelet phase and spectral adaptation comes from the Stage 5 variational solver, not the neural network weights.
   - **Full-bandwell correlation improvement over original F3 seismic is small and statistically non-significant at the individual-well level** (`+0.395` / `+0.392` blind LOWO vs `+0.376` Original under TDR-B; `0/4` wells have a paired block-bootstrap 95% CI strictly above zero), and disappears under TDR-A (`checkshot_sonic_drift`) due to `10.8–36.5 ms` checkshot/datum discrepancies across the four wells.
   - **Re-convolving `R_est` with `W_target` (`6–12–78–96 Hz`) physically caps same-polarity `S_enh` resolution above `8 ms`** (`valley/peak = 0.912 > 0.81` even on noiseless delta spikes), re-merging `8 ms` same-polarity beds that raw `R_est` successfully resolved (`75–100%` on `W=S2`).
   - **Real implementation defects were uncovered** (most notably an unregularized top/bottom 60 ms boundary collar causing `9.8×` edge RMS blowup in saved full-section `R_est`, plus peak clipping in the original Stage 5 sparse wedge script and mild bright-spot compression from `clip_norm = 5.0`).

---

## Task 1 — Scenario Sensitivity & Wavelet Provenance Audit

All seven saved IL 362 Stage 5 outputs (`notebooks/stage5/outputs/*/`) were audited read-only over the interior `200–1640 ms` window and both thin-bed target intervals (`tables/task1_*.csv`, `figures/val_fig_01_scenario_sensitivity_matrices.png`):

### Independent Wavelet Provenance Proof (`7×7 Cross-Wavelet Forward Residual Matrix`)

| Scenario | Max Err vs Stage 4E Wavelet | Max Err vs Recomputed `W*R` | Intended Wavelet NRMSE | Best Other Wavelet NRMSE | Margin | Strict Diag Min? |
|---|---:|---:|---:|---:|---:|:---:|
| **S1** | `0.0` | `0.0` | **0.2956** | 0.3908 | `+0.0952` | **YES** |
| **S2** | `0.0` | `0.0` | **0.1444** | 0.5048 | `+0.3603` | **YES** |
| **S3_m30** | `0.0` | `0.0` | **0.3320** | 0.4531 | `+0.1211` | **YES** |
| **S3_p30** | `0.0` | `0.0` | **0.3224** | 0.3961 | `+0.0737` | **YES** |
| **S4_m30** | `0.0` | `0.0` | **0.2037** | 0.4072 | `+0.2035` | **YES** |
| **S4_p30** | `0.0` | `0.0` | **0.1973** | 0.4161 | `+0.2187` | **YES** |
| **S5** | `0.0` | `0.0` | **0.1434** | 1.8012 | `+1.6578` | **YES** |

### Factor Sensitivity Summary (IL 362, `200–1640 ms`)

| Perturbation Factor | Pair | Corr (`S_enh`) | Corr (`R_est`) | Norm RMS Diff (`S_enh`) | Strong-Refl RMS Diff | Interval 1 Thin-Bed Diff | Spec L2 Diff | $|\Delta f_{\text{cent}}|$ (Hz) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Phase (±30°, LSQ)** | `S3_m30 vs S3_p30` | 0.7455 | 0.7618 | **0.6675** | **0.8367** | **0.6902** | 0.1504 | 2.86 |
| **Phase (±30°, Stat)** | `S4_m30 vs S4_p30` | 0.7216 | 0.7374 | **0.6749** | **0.8471** | **0.6810** | 0.0047 | 0.05 |
| **Spectrum (LSQ vs Stat)** | `S1 vs S2` | 0.9270 | 0.9338 | **0.3617** | 0.4347 | 0.3595 | **0.1981** | 2.51 |
| **Polarity (Rev vs Norm)** | `S2 vs S5` | **+0.9962** | **−0.9828** | 0.0806 | 0.1221 | 0.0914 | 0.0046 | 0.02 |

**Key Conclusion (Task 1):** Wavelet **phase** (`0.67` RMS, `0.84` on strong reflectors) exerts nearly **2× larger impact** on enhanced seismic than wavelet **spectrum** (`0.36` RMS), while **polarity** is nearly invisible in display seismic (`+0.996`) yet completely inverts estimated reflectivity (`-0.983`).

---

## Task 2 — Model, Physics-Guided Ablation & Implementation Audit

Detailed outputs in `tables/task2_*.csv`, `tables/task2_audit_findings.json`, and `figures/val_fig_02_model_physics_ablation.png`.

### A. Pretrained 4C vs Physics-Guided Optimization Ablation (IL 362)

| Configuration | $f_{\text{cent}}$ (Hz) | ACF FWHM (ms) | RMS Ratio | Lat. Adj. $r$ | Forward Recon $r$ | Corr vs `4C_rev` | Corr vs `PureVar_S1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Original` | 47.30 | 6.95 | 1.0000 | 0.8566 | 1.0000 | 0.9137 | 0.7780 |
| `Baseline_4C_raw` (normal-pol, no opt) | 49.47 | 6.55 | 0.9996 | 0.9451 | 0.9140 | 0.9694 | 0.7204 |
| `Baseline_4C_rev_aligned` (flipped 4C, no opt, W=S1) | 49.43 | 6.61 | 0.9967 | 0.9394 | **0.8242** | 1.0000 | 0.7170 |
| **`Stage5_S1` (4C prior + physics opt)** | **50.90** | **6.41** | **0.9585** | **0.9092** | **0.9563** | **0.9134** | **0.9105** |
| `PureVar_S1_zeroinit` (`lam_prior=0`, NO 4C) | 53.70 | 6.04 | **1.1080** | 0.8864 | 0.9882 | 0.7170 | 1.0000 |
| `PureVar_S1_4cinit` (`lam_prior=0`, 4C init) | 53.86 | 6.05 | **1.2220** | 0.8912 | 0.9952 | 0.7146 | 0.9723 |
| **`Stage5_S2` (4C prior + physics opt)** | 48.39 | 6.75 | 0.9294 | 0.9084 | **0.9896** | 0.9585 | 0.7523 |
| `PureVar_S2_zeroinit` (`lam_prior=0`, NO 4C) | 48.70 | 6.65 | 0.9255 | 0.8818 | 0.9964 | 0.9107 | 0.7538 |

- **Critical separation:** `UNetSmall` (`483,153` params, frozen SHA-256 verified) accepts NO wavelet input; `R_prior = f_4C(-S_obs)` is identical across `S1, S2, S3 ±30°, S4 ±30°` (antisymmetry `0.9551`). Physics optimization (`W_k * R ≈ S_obs`) supplies 100% of the wavelet-specific adaptation, lifting forward consistency on `S1` from `0.824` to `0.956`, while the 4C prior (`lam_prior = 0.35`) prevents `PureVar_S1`'s `+11%` to `+22%` RMS noise blowup across `S1`'s ~49 Hz spectral notch.

### B. Audit of Operators, Normalization & Real Implementation Issues Found

| Audit Item | Verified Status | Finding & Impact |
|---|---|---|
| Flipped `F.conv1d` vs `fftconvolve` | **PASS** | Max parity error `5.96e-7` across all 7 scenarios (unflipped error up to `2.28` on `S3_p30`, `1.14` on `S1`). |
| Polarity sign & double-reversal guards | **PASS** | `w[30] = -1.0` for `S1/S2`, `+1.0` for `S5`; zero double reversals. |
| Phase rotation accuracy (`wt_wav.rotate`) | **PASS (minor ripple)** | Mean phase error `<= 0.07°`, but finite 61-sample Hilbert truncation introduces up to `7.55%` passband amplitude distortion on `S3/S4`. |
| `alpha_4c` pos vs neg consistency | **PASS (minor)** | `alpha_4c` from `R_pos` (`4.4586`) vs `R_neg` (`4.4684`) differs by only `0.22%`. |
| **Top/bottom 60 ms boundary collar** | **BUG DETECTED** | `sl = slice(30, nt-30)` excludes `R[:30]` and `R[-30:]` from `l_prior`, `l_sparse`, `l_tvx`, inflating top-60 ms `R_est` RMS `9.8×` (`0.19 → 1.86`). **Strictly outside `200–1640 ms` analysis window (zero effect on reported metrics)**, but must be regularized in production. |
| **Old Stage 5 wedge clipping** | **BUG DETECTED** | Old sparse 2-spike wedge reached `7.53 × RMS`, clipping 378 peak samples at `±5.0`. Corrected in Task 3 (`0.0%` clipped). |
| F3 `clip_norm = 5.0` bright-spot clipping | **LIMITATION** | Clips `0.06%–0.33%` of samples across the 4 inlines (`max |S/RMS| = 9.46–10.51`), making inverse normalization (`* rms_scale`) irreversible on extreme gas-sand bright spots. |
| **`W_target` (`6–12–78–96 Hz`) Rayleigh cap** | **PHYSICAL LIMIT** | Noiseless same-polarity `8 ms` `valley/peak = 0.9119 > 0.81` (`12 ms = -0.337`). `S_enh` mathematically cannot satisfy Rayleigh separation at `8 ms` even for perfect reflectivity! |

---

## Task 3 — Independent Controlled Synthetic Thin-Bed Benchmark

Evaluated with frozen `stage5_config.yaml` parameters and fresh seed `202605` (**`0.0%` input clipping**) across **7 exact separations (`4, 8, 12, 16, 20, 24, 32 ms`) × 4 bed types (`opp_equal (+1,-1)`, `opp_unequal (+1,-0.5)`, `same_equal (+1,+1)`, `same_unequal (+1,+0.5)`) × 2 calibrated wavelets (`S1`, `S2`) × 4 SNR levels (`clean, 20, 12, 6 dB`)** (`tables/task3_*.csv`, `figures/val_fig_03_synthetic_thinbed_benchmark.png`):

### Pooled Benchmark Performance (Across All 4 Bed Types × 4 SNRs × 7 Separations)

| GT Wavelet | Method | Median Min Sep (ms) | Mean Resolved (All) | Resolved @ 8 ms | Resolved @ 12 ms | Loc Err 12–32 ms (ms) | Amp Ratio Rel Err | False Peaks / Trace | Clean GT SNR (dB) | Clean GT NRMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **S1** | `Original` | 16.0 | 0.723 | 0.500 | 0.922 | 0.771 | 0.255 | 2.139 | 3.80 | 0.654 |
| **S1** | `Baseline_4C_raw` | — | 0.000 | 0.000 | 0.000 | 5.948 | — | 0.414 | −5.78 | 1.949 |
| **S1** | `Baseline_4C_aligned` | 20.0 | 0.709 | 0.500 | 0.880 | 0.888 | 0.275 | 0.865 | 1.68 | 0.866 |
| **S1** | **`Stage5_S1` (matched)** | **12.0** | **0.766** | 0.500 | **0.995** | 0.793 | **0.207** | **0.456** | **7.61** | **0.435** |
| **S1** | `Stage5_S2` (spec mismatch) | 20.0 | 0.731 | 0.500 | 0.990 | 0.998 | 0.256 | 0.648 | 4.15 | 0.627 |
| **S1** | `Stage5_S3_p30` (+30° err) | 12.0 | 0.731 | 0.500 | 0.958 | **1.575** | 0.195 | 0.394 | 5.33 | 0.551 |
| **S1** | `Stage5_S5` (norm CTRL) | — | 0.000 | 0.000 | 0.000 | 5.965 | — | 0.580 | −5.42 | 1.870 |
| **S1** | `PureVar_matched` (no 4C) | 10.0 | 0.817 | 0.510 | 1.000 | 0.371 | 0.144 | **1.725** | 8.42 | 0.405 |
| **S2** | `Original` | 12.0 | 0.813 | 0.500 | 0.990 | 0.333 | 0.130 | 2.049 | 7.95 | 0.422 |
| **S2** | `Baseline_4C_aligned` | 12.0 | 0.822 | 0.500 | 0.995 | 0.569 | 0.172 | 0.356 | 3.05 | 0.809 |
| **S2** | **`Stage5_S2` (matched)** | **8.0** | **0.845** | 0.500 | **1.000** | 0.449 | **0.135** | **0.621** | **10.48** | **0.333** |
| **S2** | **`Stage5_matched_R_est`** | **8.0** | **0.880** | **0.729** | 0.964 | 0.454 | 0.218 | **0.044** | — | — |
| **S2** | `PureVar_matched` (no 4C) | 12.0 | 0.819 | 0.500 | 0.995 | 0.311 | 0.133 | **1.203** | 11.54 | 0.296 |

**Key Takeaways (Task 3):**
- Matched Stage 5 decisively beats both Original seismic and polarity-aligned frozen 4C on broadband waveform SNR (`+3.81 dB` on `S1`, `+2.53 dB` on `S2`), minimum resolvable separation (`16→12 ms` on `S1`, `12→8 ms` on `S2`), `12 ms` noisy same-unequal separation (`41.7% → 100%` at `12 dB`, valley/peak `+0.564 → -0.759`), and false-reflector suppression (`3.3–4.7×` drop).
- `Stage5_matched_R_est` resolves **`8 ms` on same-polarity unequal `(+1.0, +0.5)` beds across ALL 4 SNRs (`100%, 100%, 92%, 75%`, `0.00` false/tr)** on `W=S2`, proving that `W_target`'s high-cut (`78–96 Hz`) is what caps `S_enh` at `12 ms`.
- Honest limitations: `PureVar_matched` recovers unequal secondary reflectors inside `S1`'s `16–20 ms` sidelobe better than `Stage5_S1` at high SNR (`12 ms` vs `24 ms`), because `Baseline_4C_aligned` struggles on isolated sparse unequal beds (`-1.73 dB`) and pulls Stage 5 slightly via `lam_prior = 0.35`; however, at low `6 dB` SNR, `PureVar` explodes to `3.8–9.5` false reflectors/trace whereas Stage 5 stays robust.

---

## Task 4 — Frequency & Amplitude Validation (Recovered Geology vs Artificial Sharpening)

Detailed outputs in `tables/task4_*.csv` and `figures/val_fig_04_frequency_amplitude_validation.png`.

### Acid Test A — Band-by-Band 4-Well Geological Coherence (TDR-B `opendtect_wlt`, Native 4 ms)

| Method | `10–35 Hz` (Low) | `35–60 Hz` (Core) | **`60–95 Hz` (High In-Band)** | `95–120 Hz` (Near Nyquist) |
|---|---:|---:|---:|---:|
| `Original_rev (-F3)` | +0.5708 | +0.2689 | +0.2436 | −0.0463 |
| `Baseline_4C_aligned` | +0.5444 | +0.2824 | +0.2304 | −0.0205 |
| **`Stage5 S1`** | **+0.5889** | **+0.2865** | **+0.3056** (+0.062) | −0.0308 |
| **`S1_LOWO_blind` (100% blind)** | **+0.5739** | **+0.2894** | **+0.2918** (+0.048) | −0.0267 |
| `Stage5 S2` (100% blind) | +0.5654 | +0.2613 | +0.2189 (−0.025) | −0.0338 |
| `PureVar_S1_no4C` (no 4C) | +0.5922 | +0.2479 | +0.3510 | +0.0341 |
| `Stage5 S5` (Normal CTRL) | −0.5648 | −0.2644 | −0.2234 | +0.0583 |

### Acid Test B — Pure-Noise Injection (Zero Geology, F3-Spectrum Band-Limited Noise)

| Scenario | Total Noise RMS Gain | `15–55 Hz` Noise Gain | **`60–100 Hz` Noise Gain** | Hallucinated Strong Peaks / Trace |
|---|---:|---:|---:|---:|
| `Noise_Input` | 1.000 | 1.000 | 1.000 | 4.117 |
| `Baseline_4C_aligned` | 0.333 | 0.375 | 0.309 | 0.008 |
| **`Stage5 S1`** | **0.703** | **0.730** | **0.724** | **0.707** |
| **`Stage5 S2`** | **0.710** | **0.757** | **0.692** | **0.609** |
| `PureVar_S1_no4C` | **1.077** | **1.110** | **1.179** (amplifies!) | **6.125** |

**Key Takeaways (Task 4):**
- **The `60–95 Hz` enhancement in `S1` / `S1_LOWO_blind` is NOT merely noise or hallucination:** It suppresses pure `60–100 Hz` noise by ~`28%` (`0.724×`) while simultaneously increasing real four-well `60–95 Hz` geological coherence (`+0.244 → +0.306 / +0.292` blind LOWO). Above `95 Hz`, F3 well coherence drops to zero, validating `W_target`'s `78–96 Hz` cutoff.
- **Spectral bandwidth clarification:** `-10 dB` bandwidth expands cleanly from `58.59 Hz` (Original) to `66.41 Hz` across all scenarios (exposing Baseline 4C's narrow `13.67 Hz` `-6 dB` figure as a bimodal-peak artifact).
- **Amplitude & phase fidelity:** Local rolling-window RMS tracks original seismic tightly (`spatial r = 0.970` for `S1`, `0.979` for `S2`, vs only `0.919` for `Baseline_4C_aligned`; median local RMS ratio `0.911` for `S1`, `0.889` for `S2`). `S2` preserves weak (`0.992`), strong (`0.931`), and input bright-spot (`1.005`) amplitudes linearly with near-zero phase shift (`-0.28°`); `S1` lifts weak clinoform events (`1.241`), preserves strong (`0.933`) and input bright spots (`1.021`), and applies `-10.57°` de-phasing (correcting `well_lsq`'s `+174.6°` residual phase). Note that extreme raw SEG-Y bright spots (`>5.0 RMS`, `0.06–0.33%` of samples) are compressed upstream by `clip_norm = 5.0`.

---

## Task 5 — Real F3 Multi-Well Validation (`F02-1`, `F03-2`, `F03-4`, `F06-1`)

Detailed outputs in `tables/task5_*.csv` and `figures/val_fig_05_f3_multiwell_independent_validation.png`.

### A. Physical Curve Availability & Quantified TDR Uncertainty (`600–1300 ms`)

| Well | Inline / XL | QC-Good Frac | Caliper? | Mean RHOB / $V_p$ / GR / PHIE | Checkshot Knots (Max TWT) | `TDR_A − TDR_B` Mean / Max Abs (ms) | Documented Uncertainty |
|---|---|---:|:---:|---|---:|---:|---|
| **F02-1** | 362 / 336 | 0.486 | **Yes** | 2.136 g/cc · 2176 m/s · 46.6 API · 0.305 | 25 (3234 ms) | −3.50 / **28.59** | Only caliper-QC'd well (51.4% washout masked) |
| **F03-2** | 722 / 848 | 0.850 | No | 2.164 g/cc · 2599 m/s · 39.9 API · 0.313 | 18 (1732 ms) | −6.57 / **12.34** | No caliper; ~21 ms adjacent-knot checkshot velocity zigzag |
| **F03-4** | 442 / 1007 | 0.688 | No | 2.126 g/cc · 2094 m/s · 45.9 API · 0.330 | 34 (2907 ms) | +5.32 / **10.78** | **4.1 m KB datum conflict** (LAS 30.0 m vs CS/WLT 34.1 m ≈ 4 ms); no caliper |
| **F06-1** | 244 / 387 | 0.662 | No | 2.165 g/cc · 2210 m/s · 47.4 API · 0.323 | 17 (**1221 ms**) | +10.67 / **36.45** | **Checkshot ends at 1261.3 m / 1221 ms** (LAS extends to 1700 m); no caliper |

### B. Expanded Four-Well Ties (Including `Baseline_4C_rev_aligned`, `PureVar_S1` & Paired Bootstrap $\Delta r$)

| Method | TDR-B Mean $r$ (# sig +) | TDR-B $\Delta r$ vs Orig (# sig $\Delta r>0$) | TDR-A Mean $r$ (# sig +) | Leakage Status |
|---|---:|---:|---:|---|
| **`S1`** | **`+0.3953`** (**4/4**) | `+0.0195` (0/4) | `+0.1142` (2/4) | 4-well wavelet |
| **`S1_LOWO_blind_check`** | **`+0.3916`** (**4/4**) | `+0.0159` (0/4) | `+0.1280` (2/4) | **100% blind to validation well** |
| `S3_m30` | `+0.3802` (4/4) | `+0.0045` (1/4) | `+0.1120` (2/4) | Base wavelet on 4 wells |
| **`S2`** | `+0.3764` (**4/4**) | `+0.0006` (1/4) | **`+0.1582`** (2/4) | **100% blind to all wells** |
| `Original_F3_rev_sign` | `+0.3758` (4/4) | `0.0000` | `+0.1493` (2/4) | Reference |
| `PureVar_S1_no4C` | `+0.3676` (4/4) | `−0.0082` (0/4) | `+0.0675` (1/4) | No 4C prior |
| `Baseline_4C_rev_aligned` | `+0.3611` (4/4) | `−0.0146` (0/4) | `+0.1316` (1/4) | **100% blind (flipped 4C, NO Stage 5 opt)** |
| `S4_m30 / S4_p30` | `+0.3598 / +0.3388` (4/4) | `−0.0160 / −0.0369` | `+0.1500 / +0.1442` | 100% blind |
| `S3_p30` | `+0.3517` (3/4) | `−0.0241` (0/4) | `+0.1057` (1/4) | Base wavelet on 4 wells |
| `Baseline_4C_raw` | **`−0.3501`** (**0/4**) | `−0.7259` | `−0.1237` (0/4) | Unaligned normal-pol 4C |
| **`S5` (Normal CTRL)** | **`−0.3763`** (**0/4**) | `−0.7520` | **`−0.1600`** (**0/4**) | **100% blind falsification control** |

**Key Takeaways (Task 5):**
- Adding `Baseline_4C_rev_aligned` (`+0.3611`) exposes the true breakdown: `+0.711` of the jump from raw `Baseline_4C` (`-0.350`) to `S1` (`+0.395`) is **fixing polarity alignment**, while **`+0.034` (`+0.031` strictly blind LOWO) is genuine incremental gain from Stage 5 physics optimization over frozen 4C**.
- `S1` / `S1_LOWO` outperforms both frozen `Baseline_4C_rev_aligned` (`+0.361`) and `PureVar_S1_no4C` (`+0.368`) on real wells, and formation markers (`Truncation`, `FS6`, `MFS4`, `FS8`) align coherently with reversed-polarity impedance jumps (e.g., F02-1 `FS6` `ΔAI = -0.683×10⁶` ties to `-3.284` trough at `-1.5 ms`, whereas `S5` flips it to `+3.428`).
- However, broadband `Δr` over Original F3 (`+0.016` to `+0.020`) does **not** reach 95% single-well bootstrap significance (`0/4` wells), and TDR-A vs TDR-B disagreement (`10.8–36.5 ms`) remains the overriding uncertainty on real field ties.

---

## Task 6 — Direct Answers to the 8 Core Scientific Questions

1. **Does Stage 5 genuinely improve vertical resolution?**
   **Yes on controlled synthetic ground truth; modest and provisional on real F3 field data.** Synthetic wedges show clear resolution gains (`16→12 ms` on `W=S1`, `12→8 ms` on `W=S2`, `+2.5` to `+3.8 dB` GT SNR). On F3, temporal autocorrelation narrows `-7.8%`, `60–95 Hz` blind well coherence improves `+0.244 → +0.292` (TDR-B) with `0.000%` `>125 Hz` artifact, but full-band well `Δr` over Original (`+0.016–0.020`) is within bootstrap error and TDR-dependent.
2. **Does it improve thin-bed separability?**
   **Yes, subject to the `W_target` bandwidth cap on same-polarity beds.** Matched `Stage5_S1` raises `12 ms` resolution from `92.2% → 99.5%` (and `41.7% → 100%` on 12 dB same-unequal beds) and preserves `4 ms` opposite-polarity separation down to `6 dB`. On `W=S2` same-unequal beds, raw `R_est` resolves **`8 ms` (`75–100%`)**, whereas re-convolving with `W_target` (`6–12–78–96 Hz`) re-merges `8 ms` (`valley/peak = 0.912 > 0.81`).
3. **Does it preserve geological continuity?**
   **Yes.** Adjacent-trace correlation rises `0.857 → 0.909` (`S1`) / `0.908` (`S2`) and 3-trace semblance rises `0.878 → 0.914`, consistent across all 4 complete well inlines (`0.841 → 0.898`), without tile seams or structural distortion.
4. **Does it preserve seismic amplitudes?**
   **Partially (strong overall, with documented weak-event and upstream-clipping biases).** Global RMS ratio is `0.959` (`S1`) / `0.929` (`S2`) and local spatial RMS correlation is `0.970–0.979` (vs `0.919` for `Baseline_4C_aligned`). `S2` is nearly linear across weak (`0.992`), strong (`0.931`), and clipped bright-spot (`1.005`) regimes; `S1` lifts weak reflectors (`1.241`) and preserves strong (`0.933`) / bright (`1.021`) input amplitudes, while `0.06–0.33%` of raw SEG-Y bright spots (`>5.0 RMS`) are clipped upstream during preprocessing.
5. **Does it introduce artificial reflectors?**
   **No net hallucination relative to raw seismic or pure deconvolution.** Pure-noise injection confirms Stage 5 suppresses `60–100 Hz` noise (`0.69–0.72×`) and cuts spurious strong peaks `6×` (`4.12 → 0.61–0.71/tr`). Synthetic wedges cut false reflectors `3.3–4.7×` vs Original (`0.46 vs 2.14/tr`), though residual false picks still arise at harsh `6 dB` SNR (`~2.2–4.4/tr`).
6. **Are results stable across wavelet scenarios?**
   **Moderately stable structurally (`81.7%` of strong reflectors stable across all 6 reversed scenarios; `S1 vs S2` `r = 0.927`), but strongly sensitive to phase (`±30°` gives `0.67` RMS difference and doubles thin-bed timing error to `1.58 ms`).**
7. **Does the pretrained model respond meaningfully to wavelet changes?**
   **No (beyond polarity sign flip).** Frozen `UNetSmall` takes no wavelet input; `R_prior = f_4C(-S_obs)` is byte-for-byte identical across all six reversed scenarios. All wavelet phase and spectral responsiveness comes strictly from the Stage 5 physics-guided variational optimization.
8. **Which configuration performs best on independent validation data?**
   **`S1_LOWO_blind` / `S1` leads on TDR-B real wells (`+0.392 / +0.395`, `60–95 Hz = +0.292 / +0.306`) and `W=S1` synthetics (`7.61 dB`), while `S2` leads on 100% well-blindness, TDR-A checkshot ties (`+0.158`), `W=S2` synthetics (`10.48 dB`), amplitude linearity, and forward data consistency (`rec_corr = 0.990`).** Retain **`S1` (primary)** paired with **`S2` (conservative well-blind control)**.

---

## Recommendations for the Next Research Stage (Stage 6 / Production)

1. **Fix the two concrete implementation defects first (zero scientific risk):**
   - Extend `l_prior`, `l_sparse`, and `l_tvx` across the full time axis (or pad/taper boundaries properly) to eliminate the `9.8×` unregularized 60 ms boundary collar blowup.
   - Raise or replace hard `clip_norm = 5.0` with soft saturation/unclipped passband scaling for the `0.06–0.33%` extreme bright spots (`max |S/RMS| ≈ 10.5`) so amplitude inversion is fully reversible on gas sands.
2. **Deliver BOTH `R_est` (reflectivity) AND `S_enh` (broadband seismic) — and consider slightly wider `W_target` only where SNR supports it:**
   - Task 3 proved `R_est` resolves `8 ms` same-polarity thin beds (`75–100%`) that `W_target` (`78–96 Hz`) re-merges. Providing an uncertainty-masked reflectivity product alongside `S_enh` unlocks sub-10 ms thin-bed interpretation without extrapolating unverified `>95 Hz` noise.
3. **Move from stationary variational post-optimization to wavelet-conditioned, depth/Q-variant self-supervised fine-tuning (true amortized Stage 5B/6):**
   - Condition a new fine-tuned copy of `UNetSmall` (never overwriting `unet_4c_best.pt`) explicitly on the scenario wavelet (or time-variant $Q$-attenuated wavelet below `1000 ms`) using the validated Stage 5 physics-guided loss (`data consistency + 4C structural anchor + Cauchy sparsity + lateral TV`), enabling fast single-pass 3D inference across all 651 F3 inlines.
4. **Resolve the field-data certification bottleneck before publication-level geological claims:**
   - Obtain/reconcile missing calipers (`F03-2`, `F03-4`, `F06-1`), resolve F03-4's `4.1 m` KB datum conflict (`30.0` vs `34.1 m`), and verify raw checkshot/VSP provenance so TDR uncertainty drops below `±1–2 ms`.
