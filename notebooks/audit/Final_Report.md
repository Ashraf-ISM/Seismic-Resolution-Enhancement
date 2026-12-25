# Final Report - audit of the 6.4.1 supervised U-Net on F3 (Phases 0-3)

Date: 2026-12-12. All numbers come from files produced in this audit (paths in brackets). Units: normalized reflectivity (divided by the checkpoint's training target scale) unless stated. Nothing here is calibrated reflectivity.

## (a) Hypotheses

| # | Hypothesis | Verdict | Key numbers |
|---|---|---|---|
| H1 | Single-signed patches make the model learn "one sign per patch" | **Rejected** | Pre-declared rule: >= 25 % single-signed training patches AND minority-sign recall < 0.7 x majority recall. Data: 23.1 % single-signed (76 % mixed). Model, mixed test patches: pos_recall 0.923 / neg_recall 0.949 (ratio 0.97). Sign agreement 0.95. [`audit/phase1_results.json`] |
| H2 | L1 is a poor model-selection metric | **Rejected on comparable evidence** | For the 6.4.1 family, best epoch by L1, by Pearson and by the signed composite is the same (epoch 19); Spearman(val L1, corr) = -0.85, (val L1, S) = -0.72. The old Stage 4's better L1 (0.0082 vs 0.0170) was on a *different* dataset; on the same 6.4.1 test data it is worse (L1 0.0261 vs 0.0156). [`outputs/stage4b/selection_analysis.json`, `final_test_metrics.csv`] |
| H3 | 6.4.1 is under-trained | **Mostly rejected** | Resumed run stopped by early stopping at epoch 29 (best epoch 19, plateau). Validation corr 0.799 -> 0.813. Ordinary test corr 0.813 -> 0.822, R2 0.659 -> 0.663; thin-bed test corr 0.608 -> 0.617. Differences are small and rest on 6 ordinary-test sections, so they are within the noise of this test set. |
| H4 | Spiky output alone gives broadband spectra; >125 Hz energy is not verified resolution | **Supported** | Power share > 125 Hz: synthetic *true* reflectivity 34.4 % (6.4.1 dataset), model prediction on synthetic 33.1 %, prediction on F3 30.1 % (4B: 29.9 %). Old Stage 4: 49.8 % / 49.3 % / 48.8 % (white-like). The F3 input has ~0 % above 125 Hz. The prediction reproduces the spectrum of the training targets, i.e. the prior, not measured information. [`field_inference_v2/spectral_shares.csv`] |
| H5 | Forward-model reconstruction fails for collapsed models, improves for signed models | **Supported (qualified)** | IL 362, provisional wavelet, fitted global gain: Stage 4 corr 0.609 / residual 63 %; 6.4.1 0.750 / 44 %; 4B 0.756 / 43 %. Strong seismic troughs that receive a reflector: Stage 4 2 %, 6.4.1 52 %, 4B 59 %. Stage 4 still correlates at 0.61 because positive spikes convolved with this wavelet have negative side lobes. [`outputs/f3_reconstruction/diagnosis/`] |

## (b) Recommended baseline checkpoint

**`notebooks/outputs/stage4b/unet_4b_best_signed.pt`** (6.4.1 resumed, epoch 19 of the resumed run) as the working baseline; `unet_stage6_4_1_best.pt` as an equivalent fallback; `unet_synthetic_best.pt` (Stage 4) only as a documented failure baseline.

Why: it keeps both signs (F3 IL 362: 8.4 % positive, 9.2 % negative samples; three complete inlines 244/362/442 give consistent statistics), best validation and test correlation, best negative-reflector recall (test neg_recall 0.966 with +/-1 sample tolerance), and trained only on the audited 6.4.1 data with its own stored normalization. Honest limit: 4B and 6.4.1 are practically equivalent (reconstruction corr 0.756 vs 0.750; difference not tested for significance). Its stored metadata is complete (normalization, training config, dataset SHA-256). No F3 data was used in training.

| Model | ordinary-test corr | R2 | pos / neg recall (+/-1) | thin-bed corr | F3 reconstruction corr |
|---|---|---|---|---|---|
| old Stage 4 (rescaled to 6.4.1 data) | 0.359 | 0.028 | 0.735 / 0.000 | 0.322 | 0.609 |
| 6.4.1, 40 epochs | 0.813 | 0.659 | 0.920 / 0.944 | 0.608 | 0.750 |
| 4B best_signed | 0.822 | 0.663 | 0.918 / 0.966 | 0.617 | 0.756 |

## (c) Validation status (kept separate)

1. **Synthetic validation - achieved for ordinary data, weak for thin beds.** Ordinary test corr 0.82, sign agreement 0.95. Thin-bed test (6 spacings x 4 sections): pair success 0.33 / 0.24 / 0.43 / 0.41 / 0.59 / 0.60 for 2/4/6/8/12/16-sample spacing; fraction with both events resolved 0.08 at 2 samples, 0.38 at 8, 0.48 at 12. Section-level standard deviations are 0.05-0.2 with 4 sections per spacing. Worst ordinary-test patches are closely spaced same-sign events (shifted by one sample or merged), not sign errors.
2. **Physical validation (forward model) - only in-sample consistency.** R_pred * W vs the seismic it came from: corr 0.76 for 4B, strongly wavelet-dependent (20/30/40 Hz Ricker: 0.47 / 0.69 / 0.76; a laterally rolled control gives about 0.0). The wavelet is a provisional statistical zero-phase wavelet (peak 58 Hz). The "-W" rows of the sensitivity table are anti-correlated *by construction* (the model assumes normal polarity for its +S input), so they say nothing about F3 polarity. Wedge test (synthetic, run for Stage 4 and 6.4.1 only, not 4B): the signed 6.4.1 model separates a (+,-) pair down to about 8 ms vs 15 ms for the seismic but is worse for the (-,+) pair and with a 30 Hz Ricker, and produces about 0.1-0.2 false reflectors per trace with the provisional wavelet. No consistent resolution gain. [`outputs/f3_reconstruction/`]
3. **Geological validation (wells) - NOT achieved.** Event hit rates (+/-8 ms) at all four wells are at or below chance for Stage 4 and 6.4.1 (one nominal p = 0.04 among 8 tests); signed correlation of predicted and well reflectivity in the seismic band is between -0.17 and +0.12. This well comparison was **not run for 4B**. No well passes the calibration gate (caliper only at F02-1, F03-4 datum inconsistent, marker misfit 9-54 ms); polarity is "reversed" only at F02-1 (r = -0.31, p = 0.037) and inconclusive at the other three.

## Other findings
* Domain shift is real but first-order amplitude is matched: normalized input std 0.263 (6.4.1 training) vs 0.258 (F3), vs 0.195 for the old Stage 3 data. Sign-antisymmetry corr(pred(-x), -pred(x)): 0.91 synthetic ordinary test, 0.84 thin-bed test, 0.71-0.75 on F3 IL 244/362/442. This is a network-consistency measure, not a polarity test.
* Tile blending matters at the 10 % level: against a stride-32 central-crop reference the RMSE is 0.016 (6.4.1) / 0.019 (4B) for stride-64 Hann (about 12-13 % of the prediction std), 0.028 / 0.033 for stride-64 uniform (about 22-23 %), and 0.010 / 0.012 for stride-32 Hann (about 8 %). The default was not changed. Event dropouts are not related to the tile grid (edge rate 0.95-1.16x; stride-32 or uniform blending changes the reconstruction correlation by <= 0.003).
* The prediction is sparse for all checkpoints: only 52-59 % of strong seismic extrema (|S| > 0.25) coincide with a predicted reflector in the signed checkpoints (38-46 % for weak events, 87-92 % for the strongest). Extrema include wavelet side lobes, so this is not a miss rate for real reflectors.

## (d) Remaining risks and next experiment

Risks: provisional wavelet and unresolved polarity; no independent validation of the predicted reflectivity (4B not yet compared with wells); synthetic training data much sparser and cleaner than F3 (10-19 interfaces per section, white noise, no attenuation) which explains the gaps; 6-section ordinary test set; thin-bed evaluation uses a local-pick protocol that cannot prove the picked event is the inserted interface; blending uncertainty of about 10 % of the prediction std.

Next experiment (in order):
1. Regenerate the synthetic set with F3-like properties from the existing RGT + Q generator (`stage1_v3_data`, `seismic_synth.py`): dense weak reflectivity, laterally varying amplitudes, F3 bandwidth, coloured noise, attenuation, thin beds in training sections with a held-out set. Retrain the same `UNetSmall` and repeat the checks above (trough detection, reconstruction, wedge, well hit rate vs chance).
2. Run the well comparison for 4B and use stride-32 Hann tiling for final figures (cost about 4x compute, a few tens of seconds).
3. Resolve wavelet and polarity (checkshot provenance, calipers for F03-2/F03-4/F06-1, F03-4 datum) before any Stage 5 physics-guided adaptation from the signed checkpoint; Stage 5 should replace the fixed 30 Hz Ricker with the per-section wavelet convention used in the Unified experiment (flipped kernel).
4. Only then claim anything about resolution, using blind wells and wedge tests with the calibrated wavelet.

## Provenance and files
Provenance: `audit/Provenance_Audit.md`. Phase 1: `audit/Dataset_and_Prediction_Diagnostics.ipynb`, `audit/figures/`. Phase 2: `Stage_4B_Resume_and_Audit_Training_6_4_1.ipynb`, `outputs/stage4b/` (an interrupted first run is preserved in `outputs/stage4b_interrupted_run_13ep/`). Phase 3: `unet-on-f3/F3_Field_Inference_Baseline_QC_v2.ipynb` (its results are in `unet-on-f3/field_inference_v2/`; the saved .ipynb currently contains no outputs because it was run in the editor without saving). Reconstruction: `unet-on-f3/F3_Before_After_Seismic_Reconstruction_and_Validation.ipynb`, `outputs/f3_reconstruction/`.

---

# Addendum (after Stage 4B well test and Stage 4C) — 2026-12-12

## A1. Well comparison for all checkpoints (`outputs/f3_reconstruction/well_comparison_all_models/`)
Metric: corr(R_pred*W, R_well*W) in the seismic band vs a circular-shift null (all four wells uncalibrated; only F02-1 has caliper QC).

| Model | pooled corr_band | wells with p<0.05 | hit rate vs null | in-sample recon corr |
|---|---|---|---|---|
| Stage 4 (collapsed) | +0.004 | 0/4 | 0.61 vs 0.53 | 0.64 |
| 6.4.1 (40 ep) | −0.027 | 0/4 | 0.56 vs 0.50 | 0.77 |
| 4B best_signed | −0.032 | 0/4 | 0.52 vs 0.49 | 0.77 |
| 4C (F3-like synthetic) | −0.053 | 0/4 | 0.38 vs 0.30 | 0.91 |

**No model shows independent skill against the wells.** The "recommended baseline = 4B" in section (b) is a statement about synthetic-domain behaviour and sign balance only, not about geological accuracy. Isolated p<0.05 hit-rate results (6.4.1 at F03-4; 4C hit-rate p≈0.00 at F03-4) are 2 out of ~16 hit-rate tests with uncorrected multiplicity, and the corresponding band correlations are ≈0 — not treated as evidence.
The well ties themselves are uncalibrated (no calibrated wavelet, uncertain polarity, checkshot/datum issues), so this null result limits both the models and the test.

## A2. Stage 4C (F3-like synthetic data, `outputs/stage4c/`)
- Same UNetSmall (483,153 params). Trained on the project's RGT+Q generator (dense geostatistical reflectivity, Q attenuation, coloured noise), bandwidth configured from an F3 spectrum summary (disclosed; no F3 samples used for training/selection). Section-RMS normalisation. 25-epoch cap reached; best val corr 0.669 at epoch 22 (still near plateau: 0.666 at ep 25).
- Synthetic F3-like test set: corr 0.627, R² 0.392, pos/neg recall 0.756/0.737, sign agreement 0.90, antisymmetry 0.959. 4B on the same set: corr 0.233 (cross-domain failure: sparse-data models do not transfer to dense/attenuated data).
- F3 IL362: reconstruction corr 0.907 (4B: 0.756), residual energy 17.7% (4B: 43%), pos/neg fraction 34%/32%, power >125 Hz 1.0% (4B: 31%), antisymmetry 0.951.
- **Caveat:** 4C's output is a dense, smooth, band-limited "pseudo-reflectivity" ≈ S deconvolved by W. Its high in-sample reconstruction corr follows almost by construction and is NOT evidence of geological accuracy or resolution gain. The well test (A1) shows no skill. 4C should be treated as a better-behaved *seismic-consistent* baseline (signed, dense, no HF hallucination), not a validated reflectivity estimator.

## A3. Hypothesis status (unchanged verdicts) and updated recommendation
H1 rejected, H2 rejected, H3 mostly rejected, H4 supported, H5 supported — unchanged. Validation levels: synthetic = achieved (in-domain only); physical (forward model) = in-sample only; geological (wells) = **not achieved**.
Recommended path: (1) fix the wavelet/polarity/checkshot problem before any further model claims (calibrate at least one well with caliper QC: F03-2, F03-4, F06-1 caliper curves; F03-4 datum); (2) use 4C as the starting checkpoint for Stage 5 physics-guided adaptation, with the data-consistency loss using a per-section wavelet and the correct (flipped) conv kernel, keeping 4B as sparse-prior reference; (3) evaluate with wedge tests (resolved fraction, false reflectors) and chance-corrected well metrics, never reconstruction corr alone.

## A4. Wavelet/polarity investigation (2026-12-12) — see `polarity/README.md`
Seabed polarity unreadable (SEG-Y muted above ~52 ms); F03-2/F03-4/F06-1 LAS have no caliper; seismic-only kurtosis phase estimate validated on synthetics (error ≤1.4°) but weakly identifiable on F3 (+23° to +48°, p≈0.07, block SD 30–65°), polarity not identifiable. Stage 5 therefore runs as a scenario set (polarity ± × phase 0°/+45°), not with a single assumed wavelet.


## A5. Multi-well wavelet extraction and calibration audit (2026-12-12) — see `wavelet_calibration/`

Authoritative notebook: `wavelet_calibration/F3_Multiwell_Wavelet_Extraction_and_Calibration.ipynb`; scripts: `wavelet_calibration/scripts/`; outputs: `wavelet_calibration/{wavelets,synthetics,tables,figures}/`, `wavelet_calibration/README.md`.

### Investigation & methodology
- **Curve & data provenance:** Verified all physical LAS files across F02-1, F03-2, F03-4, and F06-1. Primary 2015 LAS files contain `RHOB`, `DT`, `GR`, `PHIE`, `AI`, `AI_REL`. Explicit `Vp`, `Vp_BLI`, `Vs_BLI`, `Density_BLI`, and `Litholog` curves are **absent** from all repository LAS files ($V_p = 10^6/\text{DT}$ computed directly). Caliper (`CALI`) and raw/corrected sonic (`DT:1`, `DT:2`) exist only in `legacy_2006/F02-01_logs.las` (SHA-256 identical to the uploaded `F02-01_logs.las`). No raw VSP waveform file exists.
- **Forensic TDR discovery:** Previous runs silently extrapolated `F06-1` below its deepest checkshot knot ($1261.34\,\text{m} / 1221\,\text{ms}$) down to $1700\,\text{m}$, causing $8$–$12\,\text{ms}$ deep misalignment over strong reflectors. `F03-4` carries a $4.1\,\text{m}$ KB datum conflict (`30.0 m` in LAS vs `34.1 m` in `Checkshot/F03-4_TD.txt`, `.well`, `.wlt` $\approx 4\,\text{ms}$). `Checkshot/*_TD.txt` also shows non-physical $\pm 18$–$25\,\text{ms}$ adjacent-knot velocity zigzags, whereas OpendTect's stored `WellInfo/*.wlt` matches pure unstretched sonic integration over $600$–$1300\,\text{m}$ ($\sigma = 0.003$–$0.313\,\text{ms}$ in F02-1/F03-2/F03-4; smooth $6.5\,\text{ms}$ drift in F06-1), though its top anchor originates from OpendTect. Both **TDR-A (`checkshot_sonic_drift`, strictly checkshot-bounded)** and **TDR-B (`opendtect_wlt`)** are reported side by side.
- **Statistical & well-based wavelets:** Autocorrelation-based zero-phase statistical wavelets ($L=31$, $124\,\text{ms}$, 484 traces across 4 well neighborhoods in `600–1300 ms`) agree closely across wells ($r = 0.92$–$0.99$), with Welch PSD ($r = 0.995$), and with OpendTect `-stat_120.wvlt` ($r = 0.977$; stored `stat_120.wvlt` has a negative central peak). Well reflectivity is strongly **blue** (centroid $67$–$88\,\text{Hz}$ vs $62.5\,\text{Hz}$ white), biasing the statistical peak high ($59.8\,\text{Hz}$ vs $35.2\,\text{Hz}$ for multi-well LSQ). All well-tie scenarios were evaluated on the native $4\,\text{ms}$ grid (windowed-sinc aliasing error $<0.2\%$) at **fixed $0\,\text{ms}$ shift** with non-negative amplitude scaling for NRMSE, exact circular-shift nulls, block bootstrap, and **Leave-One-Well-Out (LOWO)** cross-validation (fixed and nested regularization, zero leakage).

### Quantitative results (`600–1300 ms`, fixed $0\,\text{ms}$ shift)

| Metric | TDR-A (`checkshot_sonic_drift`) | TDR-B (`opendtect_wlt`) |
|---|---:|---:|
| `-Stat pooled (0°)` per-well $r$ (F02-1 / F03-2 / F03-4 / F06-1) | `+0.270* / -0.066 / -0.006 / +0.422*` | **`+0.396* / +0.216* / +0.530* / +0.478*`** |
| `-Stat pooled (0°)` mean $r$ / Fisher two-sided $p$ | `+0.155` / `0.0254` (2/4 wells $p<0.05$) | **`+0.405`** / **`7.02e-5`** (4/4 wells $p\le 0.035$) |
| Cross-well best phase circular mean / $R$ / Rayleigh $p$ | `+172.5°` / `0.430` / `0.504` | **`+175.8°`** / **`0.943`** / **`0.017`** (circ SD `19.5°`) |
| Single-well LSQ pairwise wavelet corr (mean [range]) | `+0.073` [`-0.37`, `+0.49`] | **`+0.561`** [`+0.31`, `+0.85`] |
| **LOWO LSQ** (strictly out-of-well, fixed reg) mean $r$ | `-0.026` (fails transfer) | **`+0.426`** (`+0.418*, +0.243*, +0.543*, +0.503*`; 4/4 $p\le 0.021$) |
| **Nested LOWO LSQ** (zero hyperparam leakage) mean $r$ | `-0.051` | **`+0.427`** (`+0.418*, +0.280*, +0.513*, +0.497*`; 4/4 $p\le 0.021$) |
| LOWO wavelet pairwise stability (mean [range]) | `0.677` [`0.40`, `0.94`] | **`0.940`** [`0.89`, `0.96`] |

### Limitations & conclusions (A–D)
- **A. Common wavelet:** Provisional / conditional only (not fully calibrated). Lateral amplitude spectra are stable in `600–1300 ms`, and under `opendtect_wlt` a well-based LSQ wavelet (~$35\,\text{Hz}$ peak, $r = 0.873$ vs `-stat_pooled`, $r = 0.859$ vs `-Ricker 35 Hz`) generalizes to all four independent wells. However, generalization fails under raw `Checkshot/*_TD.txt`, deep sections (`1300–1800 ms`) attenuate (~$10\,\text{Hz}$ lower centroid) and lose alignment, and 3/4 wells lack caliper QC.
- **B. Phase & polarity:** Multiple independent lines of evidence favour **reversed polarity** (positive AI jump $\to$ trough: checkshot-bounded F02-1 & F06-1, `opendtect_wlt` 4/4 wells & 4/4 LOWO wavelets, and OpendTect `stat_120.wvlt`), still labelled **provisional** due to undocumented SEG-Y headers, top-muted seabed, and missing calipers. Constant phase is bounded near **$180^\circ \pm 30^\circ$** under `opendtect_wlt` but unidentifiable under `checkshot_sonic_drift` because $\pm 2$–$4\,\text{ms}$ TDR error maps directly to $\pm 29$–$84^\circ$ phase rotation at $40$–$58\,\text{Hz}$.
- **C. Updated Stage 5 scenarios (replacing A4's broad grid with well-informed scenarios):**
  1. Primary reversed $0^\circ$ with well-based LSQ spectrum (`well_lsq_joint_opendtect_wlt_600_1300ms_2ms.npy`, ~$35\,\text{Hz}$ peak).
  2. Primary reversed $0^\circ$ with statistical broadband spectrum (`-stat_pooled_600_1300ms_2ms.npy`, ~$60\,\text{Hz}$ peak — tests blue-reflectivity spectral bias).
  3. Phase-uncertainty bracket: reversed $-30^\circ$ and $+30^\circ$ rotations.
  4. Polarity-flip falsification control: normal polarity $+0^\circ$ (`+stat_pooled_600_1300ms_2ms.npy`).
- **D. Missing data to close uncertainty:** Calipers for F03-2/F03-4/F06-1, raw checkshot/VSP provenance, F03-4 KB datum clarification ($34.1$ vs $30.0\,\text{m}$), seismic processing polarity/phase report, unmuted seabed traces, and reconciled marker–horizon tables.

---

## A6. Stage 5: Scenario-Based Physics-Guided Seismic Resolution Enhancement (2026-12-12) — see `../stage5/`

Authoritative notebook: `notebooks/stage5/notebooks/F3_Stage5_Physics_Guided_Resolution_Enhancement.ipynb`; full report: `notebooks/stage5/reports/Stage5_Report.md`; scripts: `notebooks/stage5/scripts/`; config: `notebooks/stage5/config/stage5_config.yaml`; figures & tables: `notebooks/stage5/{figures,tables}/`.

### 1. Scientific motivation
Stage 4C resolved negative-reflector collapse on F3-like synthetic data, but two scientific gaps prevented claiming genuine field resolution enhancement: (i) Stages 4D–4E proved that no single F3 wavelet is definitively calibrated (reversed polarity is provisionally favoured, constant phase is bounded near $180^\circ \pm 30^\circ$, and statistical vs well-based LSQ peaks differ by $\sim 25\,\text{Hz}$ due to F3's blue reflectivity), and (ii) `unet_4c_best.pt` was trained on **normal-polarity** synthetics and does not enforce an explicit field forward model $S(t) = W(t)*R(t)+N(t)$ during inference, yielding sign-inverted reflectivity on reversed-polarity F3 seismic (4-well mean $r = -0.350$ under TDR-B). Stage 5 therefore executes a controlled, scenario-based physics-guided enhancement study spanning seven wavelet configurations to separate robust, geologically consistent resolution gains from wavelet-dependent artifacts.

### 2. Wavelet scenario selection (7 configurations, 61 samples at $\Delta t = 2\,\text{ms}$)
Programmatic polarity/phase guards verify zero double polarity reversal (`well_lsq_joint_opendtect_wlt` already has $w[30] = -1.0$; `stat_pooled` has $w[30] = +1.0$ and is negated for reversed scenarios):
- **S1 (`S1_well_lsq`):** Well-based joint LSQ (`well_lsq_joint_opendtect_wlt_600_1300ms_2ms.npy`), reversed ($-1$), $0^\circ$ ($f_{\text{peak}} = 34.4\,\text{Hz}$, $f_{\text{cent}} = 38.1\,\text{Hz}$; evaluated with an additional strictly blind Leave-One-Well-Out check `S1_LOWO_blind_check`).
- **S2 (`S2_statistical`):** Pooled statistical (`-stat_pooled_600_1300ms_2ms.npy`), reversed ($-1$), $0^\circ$ ($f_{\text{peak}} = 59.8\,\text{Hz}$, $f_{\text{cent}} = 44.6\,\text{Hz}$; 100% blind to all wells).
- **S3 (`S3_well_phase` — `S3_m30`, `S3_p30`):** S1 rotated $-30^\circ$ and $+30^\circ$ (reversed).
- **S4 (`S4_statistical_phase` — `S4_m30`, `S4_p30`):** S2 rotated $-30^\circ$ and $+30^\circ$ (reversed; 100% well-blind).
- **S5 (`S5_normal_polarity`):** `+stat_pooled_600_1300ms_2ms.npy`, **normal ($+1$)**, $0^\circ$ (100% blind polarity falsification control).

### 3. Model architecture & checkpoint preservation
Exact Stage 4C `UNetSmall` (`in=1, out=1, base=16`, GroupNorm, ReLU, `ConvTranspose2d`, linear $1\times 1$ head, **483,153 parameters**). Loaded from `notebooks/outputs/stage4c/unet_4c_best.pt` with `strict=True` and frozen (`requires_grad=False`). SHA-256 (`a69f2d108ffb29bbc84386dc386bdec283451370e9f820f2528e5bc382bae70a`) is verified unchanged before and after execution; live tiled inference on IL 362 reproduces archived Stage 4C reflectivity to `0.00e+00` max diff.

### 4. Physics-guided methodology
Frozen neural inference is kept strictly separate from physics-guided variational optimization (no weight modification or hidden fine-tuning):
1. **Polarity-aligned 4C structural prior:** $R_{\text{prior}}^{(k)} = f_{\theta_{\text{4C}}}(p_k S_{\text{obs}})$ using identical frozen 4C weights ($p_k \in \{-1, +1\}$) and one fixed passband scalar ($\alpha_{\text{4C}} = 4.4586$ on IL 362).
2. **Variational reflectivity inversion:** Adam (`lr = 0.04`, `110` iterations) minimizes
   $$\mathcal{J}_k(R) = \lambda_{\text{data}} \|W_k * R - S_{\text{obs}}\|_2^2 + \lambda_{\text{prior}} \|R - \alpha_{\text{4C}} R_{\text{prior}}^{(k)}\|_2^2 + \lambda_{\text{sparse}}\,\mathbb{E}\!\left[\sigma_s^2 \ln\!\left(1 + R^2/\sigma_s^2\right)\right] + \lambda_{\text{tv}_x}\,\mathbb{E}\!\left[\sqrt{(\nabla_x R)^2 + \epsilon}\right]$$
   with $\lambda_{\text{data}}=1.0$, $\lambda_{\text{prior}}=0.35$, $\lambda_{\text{sparse}}=0.15$, $\sigma_s=0.35$, $\lambda_{\text{tv}_x}=0.08$, $\epsilon=10^{-4}$, and flipped `F.conv1d` forward operator verified `< 2e-6` against `scipy.signal.fftconvolve`.
3. **Amplitude-preserving broadband synthesis:** Both $W_k$ and the fixed zero-phase Ormsby target wavelet $W_{\text{target}}$ ($6$–$12$–$78$–$96\,\text{Hz}$, strictly below the $125\,\text{Hz}$ native $4\,\text{ms}$ Nyquist) are unity-normalized in the $15$–$55\,\text{Hz}$ core passband. Display seismic is $S_{\text{enh}}^{(k)} = (p_k W_{\text{target}})*R^{(k)}$ (no per-scenario AGC); geological-convention reflectivity is $S_{\text{enh,geo}}^{(k)} = W_{\text{target}}*R^{(k)}$.

### 5. Experimental configuration
Identical input pipeline across all 7 scenarios and 4 complete well inlines (`IL 362 / F02-1`, `IL 722 / F03-2`, `IL 442 / F03-4`, `IL 244 / F06-1`): native $4\,\text{ms}$ SEG-Y upsampled to $2\,\text{ms}$ via `resample_poly(..., padtype='line')` (923 samples, exact alignment at native $4\,\text{ms}$ samples), global inline RMS normalization (clip $\pm 5.0$), $128\times 128$ tiles with stride $64$ and Hann floor $0.05$, analysis window `200–1640 ms`, well-tie window `600–1300 ms`, fixed display clip `±2.98`, `seed = 42`, CPU runtime `240.8 s`.

### 6. Quantitative results

**Primary Inline IL 362 (`200–1640 ms`):**

| Scenario | $f_{\text{cent}}$ (Hz) | −6 dB BW (Hz) | 60–100 Hz | $>125$ Hz | RMS Ratio | $r_{\text{orig}}$ | ACF FWHM (ms) | Lat. Adj. $r$ | 3-Tr Semb. | Recon $r$ | Recon NRMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Original** | 47.30 | 42.97 | 0.2782 | 0.000004 | 1.000 | 1.000 | 6.95 | 0.857 | 0.878 | 1.000 | 0.000 |
| **Baseline 4C** | 49.47 | 13.67 | 0.3326 | 0.000000 | 1.000 | 0.915 | 6.55 | 0.945 | 0.944 | 0.914 | 0.446 |
| **S1 (Well-LSQ, rev 0°)** | **50.90** | 39.06 | 0.3147 | **0.000000** | **0.959** | 0.917 | **6.41** | **0.909** | **0.914** | 0.956 | 0.296 |
| **S2 (Stat, rev 0°)** | 48.39 | **60.55** | 0.3192 | **0.000000** | 0.929 | **0.968** | 6.75 | 0.908 | 0.915 | **0.990** | **0.144** |
| **S3_m30 / S3_p30** | 49.49 / 52.35 | 37.11 / 41.02 | 0.269 / 0.363 | 0.000000 | 0.936 / 0.935 | 0.893 / 0.819 | 6.58 / 6.24 | 0.907 / 0.910 | 0.912 / 0.914 | 0.944 / 0.949 | 0.332 / 0.322 |
| **S4_m30 / S4_p30** | 48.42 / 48.37 | 60.55 / 60.55 | 0.318 / 0.318 | 0.000000 | 0.903 / 0.906 | 0.897 / 0.892 | 6.75 / 6.75 | 0.906 / 0.907 | 0.913 / 0.914 | 0.980 / 0.981 | 0.204 / 0.197 |
| **S5 (Stat, norm 0° CTRL)** | 48.41 | 60.55 | 0.3205 | 0.000000 | 0.930 | 0.968 | 6.73 | 0.910 | 0.916 | 0.990 | 0.143 |

- **Cross-inline stability (`IL 362, 722, 442, 244`):** S1 raises mean $f_{\text{cent}}$ from $43.88 \to 47.73\,\text{Hz}$, narrows ACF FWHM $7.45 \to 6.85\,\text{ms}$, preserves RMS ($0.945 \pm 0.031$), maintains `rec_corr` $= 0.959 \pm 0.006$, and improves lateral continuity $0.841 \to 0.898$; S2 achieves `rec_corr` $= 0.989 \pm 0.001$.
- **Controlled synthetic thin-bed wedge benchmark (15.5 dB local SNR, S1 wavelet):** On opposite-polarity `(+1, -1)` beds, S1 achieves `4 ms` resolution (`1.00` resolved), drops false reflectors from `1.74` (Original) / `0.84` (Baseline 4C) to **`0.05/trace`**, halves timing error (`0.58 -> 0.32 ms`), and lifts SNR from `4.06` to **`7.98 dB`**. On hard same-polarity `(+1, +1)` Rayleigh beds, S1 improves minimum resolvable thickness **`12 -> 10 ms`** (`0.79 -> 0.84`), drops false reflectors **`1.63 -> 0.00/trace`**, and boosts SNR `3.74 -> 6.75 dB`. Phase mismatch (`S3_p30` / `S4_p30`) degrades timing error to `1.47–1.69 ms`.

### 7. Visual comparisons
Twelve 300 DPI figures (`notebooks/stage5/figures/`) include the master comparison (`Original | Baseline 4C | S1 | S2 | S3_m30 | S3_p30 | S4_m30 | S4_p30 | S5` over two clinoform/bright-spot intervals at fixed clip `±2.98` without per-scenario AGC) and 8-panel diagnostic sheets for Baseline 4C and every scenario (`S1`–`S5`). Visual inspection confirms preserved dipping clinoform geometry, sharper internal bedding without tile seams or super-Nyquist noise, and clear peak–trough asymmetry under $\pm 30^\circ$ phase perturbations.

### 8. Four-well geological validation (`F02-1`, `F03-2`, `F03-4`, `F06-1`, `600–1300 ms`)
- **TDR-B (`opendtect_wlt`):** **S1** leads with mean $r = \mathbf{+0.395}$ (`+0.426*, +0.202*, +0.493*, +0.461*`; 4/4 wells $p \le 0.026$), corroborated with zero leakage by **`S1_LOWO_blind_check` = `+0.392`** (4/4 $p \le 0.019$). **S2** (100% well-blind) achieves `+0.376` (4/4 $p \le 0.019$, matching Original `−F3` `+0.376`), `S3_m30` `+0.380`, `S4_m30/p30` `+0.360/+0.339`, `S3_p30` `+0.352`. Both **Baseline 4C (raw)** (`-0.350`, 0/4) and **S5 normal-polarity control** (`-0.376`, 0/4) invert geological polarity.
- **TDR-A (`checkshot_sonic_drift`):** **S2** leads (`+0.158`, 2/4 sig: F02-1 `+0.265`, F06-1 `+0.364`), followed by Original (`+0.149`), `S1_LOWO` (`+0.128`), and `S1` (`+0.114`), reflecting unresolved F03-4 $4.1\,\text{m}$ KB datum conflict and F03-2 checkshot drift; `S5` (`-0.160`) and `Baseline 4C` (`-0.124`) again invert polarity. Formation markers (`FS8`, `FS7`, `Truncation`, `Top Foresets`, `FS6`, `MFS4`, `FS4`), AI, GR, and PHIE align coherently with reversed-polarity enhanced reflectors.

### 9. Uncertainty & robustness analysis
- **81.7%** of strong reflectors remain structurally stable across all six reversed scenarios (`SD < 0.5 |mean|`; ensemble `SD/RMS = 0.324`).
- **Phase uncertainty dominates spectral uncertainty ($\sim 1.85\times$):** $\pm 30^\circ$ rotation yields `0.668` (S3) / `0.675` (S4) normalized RMS difference vs `0.362` for spectral difference `|S1 - S2|`.
- **Polarity blindness of seismic-only metrics:** `S2` and `S5` differ by only `0.081` RMS in seismic space (`rec_corr = 0.990` for both), while their reflectivities are anti-correlated (`r = -0.983`). Only independent wells distinguish polarity.

### 10. Limitations
(1) No definitively certified F3 wavelet (missing calipers on F03-2/F03-4/F06-1, unresolved F03-4 $4.1\,\text{m}$ KB conflict, unverified raw checkshot provenance); (2) stationary wavelet per scenario despite $\sim 10\,\text{Hz}$ attenuation below $1000\,\text{ms}$; (3) per-inline variational optimization around frozen `unet_4c_best.pt` is slower than single-pass amortized 3D inference; (4) real-F3 well ties are limited by $\pm 2$–$4\,\text{ms}$ TDR uncertainty and therefore confirm polarity and macro-geological consistency rather than sub-2 ms thin-bed ground truth.

### 11. Final conclusions
- **Recommended primary scenario:** **`S1` (well-based LSQ, reversed, $0^\circ$)** achieves the best overall quantitative balance (highest TDR-B 4-well tie `+0.395` / blind LOWO `+0.392`, strongest in-band broadening `47.3 -> 50.9 Hz`, sharpest ACF `6.95 -> 6.41 ms`, best RMS preservation `0.959`, and best synthetic thin-bed wedge SNR `7.98 / 6.75 dB` with `0.00–0.05` false reflectors/trace), with **`S2` (statistical reversed, $0^\circ$)** retained as the conservative, 100% well-blind, highest-data-consistency (`rec_corr = 0.990`, TDR-A `+0.158`) companion.
- **Validation status updated:** Controlled synthetic thin-bed resolution gain is **demonstrated** (`12 -> 10 ms` Rayleigh separation, `+3.0 to +3.9 dB` SNR, near-zero false reflectors); F3 field enhancement is **physically consistent (`0.000%` $>125\,\text{Hz}$ artifact), laterally coherent, and polarity-validated across 4 wells under TDR-B**, remaining **provisional pending full checkshot/caliper certification**.
- **Follow-up independent validation audit (`notebooks/stage5/validation/`):** Executed `Stage5_Scientific_Validation.ipynb` & `Stage5_Validation_Report.md` (Tasks 1–6: 7×7 cross-wavelet provenance proof, 4C vs physics ablation, zero-clipping `4–32 ms` thin-bed benchmark across 4 bed types & 4 SNRs, band-by-band 4-well coherence showing strictly blind `S1_LOWO` improves `60–95 Hz` well coherence `+0.244 -> +0.292` while suppressing pure `60–100 Hz` noise `0.72×`, and expanded dual-TDR well validation isolating `Baseline_4C_rev_aligned` `+0.361` vs `S1_LOWO` `+0.392`). Identified two concrete engineering fixes for Stage 6: regularizing the top/bottom `60 ms` boundary collar (`9.8×` edge RMS inflation outside `200–1640 ms`) and replacing hard `clip_norm = 5.0` bright-spot clipping.
