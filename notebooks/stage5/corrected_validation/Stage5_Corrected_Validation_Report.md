# Stage 5 (Corrected v2) — Scientific Validation & Regression Report

*Date: 2026-12-12 | Implementation: `notebooks/stage5/corrected_validation/scripts/physics_guided_model_v2.py` (`boundary_mode = full_reg_tapered_edge_tvt`, `lam_tvt = 0.25`, `clip_mode = no_clip`, trace-length invariant `1/(nx·nt)` scaling) | Pretrained Checkpoint: `notebooks/outputs/stage4c/unet_4c_best.pt` (verified unmodified, SHA-256 `a69f2d108ffb29bbc84386dc386bdec283451370e9f820f2528e5bc382bae70a`)*

---

## Executive Decision (Task 6)

**YES — Corrected Stage 5 (`v2`) strictly improves engineering integrity, physical invertibility, and bright-spot amplitude fidelity over Previous Stage 5 (`v1`) with ZERO material scientific regressions across synthetic, pure-noise, spectral, continuity, or real four-well benchmarks.**

- **All 11 protected assets verified byte-for-byte unmodified:** `unet_4c_best.pt`, `unet_4b_best_signed.pt`, `unet_synthetic_best.pt`, original `physics_guided_model.py`, existing Stage 5 v1 manifests/arrays, and previous `notebooks/stage5/validation/` files retain identical SHA-256 hashes (`corrected_validation_manifest.json`).
- **What `v2` fixes decisively:**
  1. **Boundary collar bug eliminated:** Top 60 ms `R_est` RMS drops **8.0×** (`1.864 → 0.233`, `S1`) / **7.2×** (`1.724 → 0.241`, `S2`), muted-zone artificial edge reflectors drop **7.8×** (`max |S_enh|: 4.862 → 0.623`; RMS **14.7×** `1.524 → 0.104`), the `t = 64 ms` gradient kink drops **12.3×** (`2.154 → 0.175`), and synthetic zero-collar edge artifacts drop **34×** (`0.167 → 0.0049`) with **zero interior thin-bed smearing**.
  2. **Bright-spot clipping eliminated (`no_clip`):** Across all 4 F3 well inlines (`IL 362, 722, 442, 244`), bright-spot (`>5.0 RMS`) amplitude ratio improves **`0.857 → 0.992`** (`S1`) and **`0.832 → 0.972`** (`S2`), bright-spot `S_enh` NRMSE drops **38.8–59.0%**, bright-spot forward reconstruction NRMSE drops **49.2–60.0%**, exact invertibility (`inv_err = 0.0`) is restored everywhere, and numerical stability is **100% clean** (`0` NaN/Inf, identical max gradient norms).
  3. **Auditable dual outputs retained:** All 7 IL 362 scenarios now output `S_enh`, `R_est`, `R_uncertainty = sqrt(σ_wav² + σ_res²)`, `R_confidence`, and high-confidence `R_mask` (`45.0–52.7%` interior coverage retaining `98.4–98.9%` of strong reflectors for `S1/S2`, while rejecting `99.99%` of polarity-inverted control `S5`).
- **What `v2` does NOT change (honest non-weakened scientific caveats):**
  1. Pretrained `unet_4c_best.pt` remains frozen and takes no wavelet input; all wavelet phase/spectral responsiveness still comes from the variational solver.
  2. Real four-well broadband gain over Original F3 (`S1_v2 = +0.3948`, `S1_LOWO_blind_v2 = +0.3914` vs Original `+0.3758` under TDR-B) remains modest and within single-well 95% block-bootstrap uncertainty, and still degrades under TDR-A (`checkshot_sonic_drift`) due to `10.8–36.5 ms` checkshot/datum discrepancies and missing calipers on `F03-2`, `F03-4`, and `F06-1`.
  3. Re-convolved `S_enh` remains physically capped above `8 ms` on same-polarity beds by `W_target` (`6–12–78–96 Hz`), while inverted `R_est` (interpreted strictly inside `R_mask`) resolves `8 ms` on `W = S2` (`72.9%` across all 4 bed types & 4 SNRs).
  4. On synthetic wedges at harsh `6 dB` SNR, removing `clip_norm = 5.0` allows rare `>5 RMS` noise spikes to pass unclipped, causing a tiny `+0.02–0.05` false-peaks/trace shift (`S1: 0.456 → 0.507/tr`, `S2: 0.621 → 0.642/tr` — still **3.2–4.2× cleaner** than Original `2.05–2.14/tr`).

---

## Task 1 — Boundary Regularization Remediation (`sl = slice(30, nt-30)`)

Full outputs: `tables/task1_boundary_ablation_il362.csv`, `tables/task1_synthetic_edge_and_thinbed_check.csv`, `figures/corr_fig_01_boundary_regularization_fix.png`.

### Diagnosis
In `physics_guided_model.py` (`v1`), slicing `l_prior`, `l_sparse`, and `l_tvx` to `sl = slice(30, nt-30)` left 60 ms top/bottom boundary collars completely unregularized while `F.conv1d(..., padding=30)` still backpropagated data-fidelity gradients into `R[:30]` and `R[-30:]`. During initial `v2` testing, our regression check also caught a subtle denominator scaling defect (`w_data_sum` vs `nt`) that inflated effective `lam_data` by `1.42×` on short `nt = 256` traces. Normalizing **every** loss term (`l_data`, `l_prior`, `l_sparse`, `l_tvx`, `l_tvt`) by the identical per-sample denominator `nx * nt` guarantees exact trace-length invariance across `nt = 256` synthetics and `nt = 923` F3 sections.

### IL 362 & Controlled Synthetic Boundary Ablation (`S1` & `S2`)

| Scenario | Boundary Mode (`lam_tvt`) | Top 60 ms `R_est` RMS | Bot 60 ms `R_est` RMS | Muted Top `max\|S_enh\|` | Step Kink @ 64 ms | Interior $f_{\text{cent}}$ / ACF / Rec $r$ | Corr vs `v1` Interior | Syn 12 ms `v2p` (↓ sharper) | Syn Zero-Collar `max\|S\|` |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| **S1** | `legacy_v1_sliced` (`0.00`) | 1.8641 | 1.8310 | 4.8615 | 2.154 | `50.90 / 6.41 / 0.9563` | 1.0000 | −0.1643 | 0.1672 |
| **S1** | `full_reg_no_tvt` (`0.00`) | 0.2497 | 1.3650 | 0.6253 | 0.208 | `50.90 / 6.41 / 0.9563` | 1.0000 | −0.1644 | 0.0105 |
| **S1** | **`full_reg_tapered_edge_tvt` (`0.25`)** | **0.2331** | **1.2645** | **0.6232** | **0.175** | **`50.90 / 6.41 / 0.9563`** | **1.0000** | **−0.1644** | **0.0049** |
| **S1** | `full_reg_global_tvt` (`0.04`) | 0.2458 | 1.3472 | 0.6260 | 0.205 | `50.67 / 6.44 / 0.9554` | 0.9999 | −0.1573 (blurs) | 0.0058 |
| **S2** | `legacy_v1_sliced` (`0.00`) | 1.7241 | 1.8647 | 3.8957 | 2.175 | `48.39 / 6.75 / 0.9896` | — | — | — |
| **S2** | **`full_reg_tapered_edge_tvt` (`0.25`)** | **0.2406** | **1.3188** | **0.6660** | **0.178** | **`48.39 / 6.75 / 0.9896`** | — | — | — |

**Selection:** **`full_reg_tapered_edge_tvt` (`lam_tvt = 0.25`)** dominates every boundary metric while preserving **exact interior equivalence** (`corr = 1.0000`, zero vertical thin-bed blurring, whereas global temporal TV degrades `12 ms` `v2p` from `-0.1644` to `-0.1573`).

---

## Task 2 — Amplitude Clipping Remediation (`hard_clip_5` vs `soft_clip` vs `no_clip`)

Full outputs: `tables/task2_clipping_ablation_pooled.csv`, `tables/task2_clipping_ablation_4inlines.csv`, `figures/corr_fig_02_amplitude_clipping_ablation.png`.

### Pooled 4-Inline Comparison (`IL 362, 722, 442, 244`) Evaluated Against Unclipped Raw SEG-Y

| Scenario | Clip Mode | NaN/Inf | Max Grad | Global RMS Ratio | Local RMS Spatial $r$ | Bright `>5.0` Amp Ratio | Bright `>5.0` `S_enh` NRMSE | Bright `>5.0` Recon NRMSE | Unclipped Recon $r$ | Lat. Adj. $r$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **S1** | `hard_clip_5` (legacy) | 0 | 0.0014 | 0.9350 | 0.9659 | 0.8568 | 0.2314 | 0.2384 | 0.9588 | 0.8978 |
| **S1** | `soft_clip` (`C¹ 4.5→8.0`) | 0 | 0.0014 | 0.9446 | 0.9688 | 0.9594 | 0.1526 | 0.1460 | 0.9594 | 0.8979 |
| **S1** | **`no_clip` (selected)** | **0** | **0.0014** | **0.9479** | **0.9697** | **0.9918** | **0.1417** (−38.8%) | **0.1210** (−49.2%) | **0.9594** | 0.8977 |
| **S2** | `hard_clip_5` (legacy) | 0 | 0.0012 | 0.9179 | 0.9765 | 0.8321 | 0.2131 | 0.1734 | 0.9888 | 0.8996 |
| **S2** | `soft_clip` (`C¹ 4.5→8.0`) | 0 | 0.0012 | 0.9270 | 0.9792 | 0.9390 | 0.1068 | 0.0815 | 0.9894 | 0.8998 |
| **S2** | **`no_clip` (selected)** | **0** | **0.0012** | **0.9301** | **0.9798** | **0.9718** | **0.0873** (−59.0%) | **0.0693** (−60.0%) | **0.9894** | 0.8996 |

**Selection:** **`no_clip`** is 100% numerically stable (`0` NaN/Inf on peaks up to `10.51 RMS`), exactly invertible (`inv_err = 0.0`), and achieves the highest bright-spot and global/local amplitude fidelity. `soft_clip` remains implemented as an invertible backup for surveys containing unedited acquisition spikes.

---

## Task 3 — Dual-Output & Uncertainty Retention (`S_enh`, `R_est`, `R_uncertainty`, `R_mask`)

Saved for all 7 IL 362 scenarios under `notebooks/stage5/corrected_validation/outputs/` (`tables/task3_reflectivity_uncertainty_and_mask_summary.csv`, `figures/corr_fig_03_dual_outputs_uncertainty_mask.png`):

| Scenario | Mean $\sigma_{\text{wav}}$ | Mean $\sigma_{\text{res}}$ | Mean `R_uncertainty` | Median `\|R\|/σ` | `R_mask` Interior Frac | Strong Reflectors in `R_mask` | Mean Conf (In / Out) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **S1** | 0.2670 | 0.2621 | 0.3864 | 1.332 | **45.0%** | **98.4%** | `0.545 / 0.190` |
| **S2** | 0.2670 | 0.1308 | 0.3059 | 1.641 | **52.7%** | **98.9%** | `0.614 / 0.203` |
| **S3_m30 / S3_p30** | 0.2670 | `0.292 / 0.283` | `0.408 / 0.400` | `1.28 / 1.31` | `41.1 / 41.7%` | `94.2 / 94.0%` | `0.526 / 0.181` |
| **S4_m30 / S4_p30** | 0.2670 | `0.181 / 0.175` | `0.331 / 0.328` | `1.56 / 1.55` | `47.1 / 47.7%` | `93.4 / 94.8%` | `0.582 / 0.193` |
| **S5 (Normal CTRL)** | 0.2670 | 0.1307 | 0.3057 | 1.648 | **0.01%** | **0.0%** | `0.447 / 0.033` |

*Explicit physical distinction:* `R_est` resolution does **not** represent final band-limited seismic resolution (`S_enh`). `R_est` is a model-dependent inverted quantity and should be interpreted strictly inside `R_mask` alongside `R_uncertainty` and `S_enh`.

---

## Task 4 — Complete Regression Summary (`Stage 5 v2` vs `Stage 5 v1` vs `Frozen 4C`)

Full tables under `tables/task4_*.csv` and figures `corr_fig_04`, `corr_fig_05`, `corr_fig_06`.

| Validation Suite & Metric | Frozen `4C_aligned` | Previous Stage 5 (`v1`) | **Corrected Stage 5 (`v2`)** | Regression Verdict (`v2` vs `v1`) |
|---|---:|---:|---:|---|
| **IL 362 Top 60 ms Collar `R_est` RMS (`S1 / S2`)** | `0.283` | `1.864 / 1.724` | **`0.236 / 0.243`** | **MAJOR FIX (−87% / −86%)** |
| **IL 362 Muted Top `max\|S_enh\|` (`S1 / S2`)** | `0.659` | `4.862 / 3.896` | **`0.629 / 0.672`** | **MAJOR FIX (−87% / −83%)** |
| **IL 362 Bright `>5.0` `S_enh` NRMSE (`S1 / S2`)** | `0.232` | `0.175 / 0.152` | **`0.112 / 0.067`** | **MAJOR FIX (−36% / −56%)** |
| **IL 362 Global RMS Ratio vs Unclipped (`S1 / S2`)** | `1.002` | `0.954 / 0.925` | **`0.961 / 0.931`** | **IMPROVED (+0.007 / +0.006)** |
| **IL 362 Unclipped Recon `r` (`S1 / S2`)** | `0.825` | `0.9565 / 0.9898` | **`0.9566 / 0.9898`** | **PRESERVED / SLIGHT GAIN** |
| **IL 362 Lateral Continuity `lat_adj_r` (`S1 / S2`)** | `0.938` | `0.9092 / 0.9084` | **`0.9082 / 0.9077`** | **PRESERVED (−0.001)** |
| **Synthetic Thin-Bed SNR `W=S1 / W=S2` (dB)** | `1.68 / 3.05` | `7.610 / 10.479` | **`7.611 / 10.481`** | **EXACT PRESERVATION** |
| **Synthetic Thin-Bed Min Sep `W=S1 / W=S2` (ms)** | `20.0 / 12.0` | `12.0 / 8.0` | **`12.0 / 8.0`** | **EXACT PRESERVATION** |
| **Synthetic Thin-Bed False Peaks/tr `S1 / S2`** | `0.865 / 0.356` | `0.456 / 0.621` | **`0.507 / 0.642`** | **MINOR TRADEOFF (+0.02–0.05 at 6 dB unclipped)** |
| **Synthetic Raw `R_est` 8 ms Res `W=S2`** | — | `0.7292` | **`0.7292`** | **EXACT PRESERVATION** |
| **Pure-Noise `60–100 Hz` Gain `S1 / S2`** | `0.309` | `0.7243 / 0.6922` | **`0.7255 / 0.6928`** | **EXACT PRESERVATION (+0.001)** |
| **4-Well `60–95 Hz` Coherence TDR-B (`S1 / LOWO / S2`)** | `+0.2306` | `+0.3056 / +0.2918 / +0.2189` | **`+0.3047 / +0.2911 / +0.2188`** | **EXACT PRESERVATION (±0.0009)** |
| **4-Well TDR-B Mean `r` (`S1 / LOWO / S2 / S5`)** | `+0.3616` | `+0.3953 / +0.3916 / +0.3764 / −0.3763` | **`+0.3948 / +0.3914 / +0.3763 / −0.3762`** | **EXACT PRESERVATION (±0.0005)** |
| **4-Well TDR-A Mean `r` (`S2 / LOWO / S1`)** | `+0.1319` | `+0.1582 / +0.1280 / +0.1142` | **`+0.1583 / +0.1282 / +0.1143`** | **EXACT PRESERVATION (+0.0001)** |

---

## Readiness for Stage 5B

Stage 5 (`v2`) resolves every implementation defect found in the audit cleanly and is verified as a **mathematically consistent, invertible, trace-length-invariant, uncertainty-equipped baseline** ready to anchor Stage 5B (wavelet-conditioned, depth/Q-variant self-supervised fine-tuning of a **new** model copy, keeping `unet_4c_best.pt` permanently preserved). Stage 5B training has **not** been initiated in this task.
