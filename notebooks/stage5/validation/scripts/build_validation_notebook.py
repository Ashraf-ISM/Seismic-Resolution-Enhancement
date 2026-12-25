"""Build and execute ``notebooks/stage5/validation/Stage5_Scientific_Validation.ipynb`` end-to-end."""

from __future__ import annotations

import os
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient


def build_notebook(val_dir: Path) -> Path:
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(src: str):
        cells.append(nbf.v4.new_code_cell(src.strip()))

    md(
        """
# Stage 5 — Rigorous Scientific Validation Audit (F3 North Sea)

**Objective:** Independently test whether Stage 5 (Scenario-Based Physics-Guided Seismic Resolution Enhancement) achieves **genuine vertical resolution improvement**, or merely visual sharpening / wavelet-prior artifacts.

**Strict Audit Rules:**
- Frozen Stage 4C checkpoint (`unet_4c_best.pt`) and all existing Stage 5 outputs are read-only and verified unmodified.
- Synthetic thin-bed benchmark uses fresh independent realizations (`seed = 202605`) with zero parameter tuning against frozen `stage5_config.yaml`.
- All failure modes, implementation bugs, amplitude tradeoffs, and TDR/datum limitations are reported explicitly without fabrication.

**Sections:**
1. Environment, Checkpoint Integrity & Provenance Lock
2. Task 1 — Scenario Sensitivity Matrices & Independent Wavelet Provenance Proof
3. Task 2 — Model, Physics-Guided Ablation & Implementation Bug Audit
4. Task 3 — Independent Controlled Synthetic Thin-Bed Benchmark (4–32 ms, 4 Bed Types, 4 SNRs)
5. Task 4 — Frequency & Amplitude Validation (Band-by-Band Well Coherence & Pure-Noise Injection)
6. Task 5 — Real F3 Multi-Well Validation (F02-1, F03-2, F03-4, F06-1; Dual TDR & Independent Controls)
7. Task 6 — Final Scientific Assessment (8 Core Questions) & Next-Stage Recommendations
        """
    )

    code(
        """
import json
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import Image, display

from seisres.welltie import pipeline
import sys

ROOT = pipeline.find_project_root()
VAL_DIR = ROOT / "notebooks/stage5/validation"
TAB_DIR = VAL_DIR / "tables"
FIG_DIR = VAL_DIR / "figures"
sys.path.insert(0, str(ROOT / "notebooks/stage5/scripts"))
from physics_guided_model import sha256_file

manifest = json.loads((VAL_DIR / "validation_manifest.json").read_text())
ckpt_path = ROOT / "notebooks/outputs/stage4c/unet_4c_best.pt"
sha_live = sha256_file(ckpt_path)
assert sha_live == manifest["checkpoint_4c_sha256_verified"], "4C checkpoint SHA-256 mismatch!"
print("Stage 4C checkpoint SHA-256 verified unchanged:", sha_live)
print("Validation runtime:", manifest["elapsed_total_s"], "s | Environment:", manifest["environment"])
        """
    )

    md(
        """
## Task 1 — Scenario Sensitivity & Wavelet Provenance Proof

We compare all seven saved IL 362 Stage 5 outputs (`S1`, `S2`, `S3_m30`, `S3_p30`, `S4_m30`, `S4_p30`, `S5`) across both enhanced seismic (`S_enh`) and inverted reflectivity (`R_est`) spaces, and compute a **7×7 Cross-Wavelet Forward Residual Matrix** `NRMSE(W_j * R_i, S_obs)` to prove independently that each saved scenario inverted using its exact intended wavelet.
        """
    )

    code(
        """
t1_sum = json.loads((TAB_DIR / "task1_summary.json").read_text())
wav_chk = pd.read_csv(TAB_DIR / "task1_wavelet_provenance_verification.csv")
corr_S = pd.read_csv(TAB_DIR / "task1_pairwise_corr_seismic.csv", index_col=0)
corr_R = pd.read_csv(TAB_DIR / "task1_pairwise_corr_reflectivity.csv", index_col=0)
rms_S = pd.read_csv(TAB_DIR / "task1_pairwise_rms_diff_seismic_norm.csv", index_col=0)
pairs_21 = pd.read_csv(TAB_DIR / "task1_all_21_pairs_summary.csv")

assert t1_sum["all_7_wavelets_match_stage4e_exact"]
assert t1_sum["all_7_scenarios_strict_diagonal_forward_minimum"]

print("=== 7/7 Wavelet Provenance & Strict Diagonal Forward Residual Proof ===")
display(wav_chk[["scenario", "saved_vs_stage4e_wavelet_max_err", "intended_wavelet_nrmse", "best_other_wavelet_nrmse", "margin_vs_best_other", "strict_diagonal_minimum_verified"]])

print("\\n=== Key Factor Sensitivity Decomposition ===")
print(json.dumps({k: t1_sum[k] for k in ["phase_effect_S3_m30_vs_p30", "phase_effect_S4_m30_vs_p30", "spectrum_effect_S1_vs_S2", "polarity_effect_S2_vs_S5"]}, indent=2))

print("\\n=== Selected Pairwise Comparisons (Full Interior, Strong Reflectors, Interval 1 & 2 Thin Beds) ===")
key_pairs = ["S1 vs S2", "S3_m30 vs S3_p30", "S4_m30 vs S4_p30", "S2 vs S5", "S1 vs S3_m30", "S1 vs S3_p30"]
display(pairs_21[pairs_21.pair.isin(key_pairs)])

display(Image(filename=str(FIG_DIR / "val_fig_01_scenario_sensitivity_matrices.png"), width=1050))
        """
    )

    md(
        """
### Task 1 Interpretation
- **Wavelet fidelity verified 7/7:** Every saved wavelet matches Stage 4E to `0.0` error, every saved forward reconstruction matches recomputed `W_k * R_k` to `0.0`, and **all 7 scenarios strictly minimize forward residual NRMSE on the diagonal `j = i`** (margins `+0.074` to `+1.658`).
- **Wavelet phase dominates output sensitivity (~1.85× spectral sensitivity):** Perturbing phase by `±30°` drives normalized RMS difference `0.668` (`S3`) / `0.675` (`S4`) (`0.837–0.847` on strong reflectors, `corr = 0.72–0.75`), nearly double the spectral difference `S1 vs S2` (`0.362`, `corr = 0.927`, `Δf_cent = 2.51 Hz`).
- **Polarity blindness of display seismic:** `S2` vs `S5` display seismic correlates at `+0.996` (`RMS diff = 0.081`), yet their underlying reflectivities are **anti-correlated (`r = -0.983`)**.
        """
    )

    md(
        """
## Task 2 — Model, Physics-Guided Ablation & Implementation Audit

Here we strictly separate what comes from the **frozen pretrained 4C U-Net** versus the **Stage 5 physics-guided variational optimization**, and expose real implementation subtleties and physical caps found during code inspection.
        """
    )

    code(
        """
t2_find = json.loads((TAB_DIR / "task2_audit_findings.json").read_text())
t2_op = pd.read_csv(TAB_DIR / "task2_wavelet_operator_audit.csv")
t2_ab = pd.read_csv(TAB_DIR / "task2_ablation_4c_vs_physics.csv")
t2_clip = pd.read_csv(TAB_DIR / "task2_normalization_and_clipping_audit.csv")
t2_ray = pd.read_csv(TAB_DIR / "task2_theoretical_rayleigh_limits.csv")

print("=== Key Audit Findings ===")
print(json.dumps(t2_find, indent=2))

print("\\n=== Wavelet Operator, Convolution Parity & Hilbert Truncation Audit ===")
display(t2_op)

print("\\n=== Critical Ablation: Pretrained 4C vs Full Stage 5 vs Pure Variational (lam_prior=0) ===")
ab_cols = ["scenario", "f_centroid_hz", "acf_fwhm_ms", "rms_ratio_vs_orig", "lateral_adj_corr", "rec_corr", "corr_vs_4c_rev_enh", "corr_vs_purevar_s1_enh"]
display(t2_ab[ab_cols])

print("\\n=== Normalization, Bright-Spot Clipping & Theoretical W_target Rayleigh Limits ===")
display(t2_clip)
display(t2_ray)

display(Image(filename=str(FIG_DIR / "val_fig_02_model_physics_ablation.png"), width=1050))
        """
    )

    md(
        """
### Task 2 Interpretation & Identified Implementation Issues
1. **Pretrained 4C does NOT respond to wavelets:** `UNetSmall` accepts no wavelet conditioning. `R_prior = f_4C(-S_obs)` is **byte-for-byte identical across all 6 reversed scenarios**; only polarity flips (`+S` vs `-S`, 95.5% antisymmetric). **100% of wavelet phase and spectral adaptation comes from the Stage 5 variational solver.**
2. **Synergy of 4C prior + physics optimization:** Without Stage 5 physics (`Baseline_4C_rev_aligned`), forward consistency with `S1` is weak (`rec_corr = 0.824`). Conversely, without the 4C prior (`PureVar_S1`, `lam_prior = 0`), inverting `S1`'s spectral notch inflates IL 362 RMS by `+10.8%` to `+22.2%` and degrades continuity (`0.886`). Combining both (`Stage5_S1`) achieves `rec_corr = 0.956`, `RMS ratio = 0.959`, and `lat_adj_r = 0.909`.
3. **Implementation Issues Caught:**
   - **Bug 1 (Boundary Collar):** Excluding `[:30]` and `[-30:]` (`sl = slice(30, nt-30)`) from `l_prior`, `l_sparse`, and `l_tvx` leaves a 60 ms unregularized top/bottom collar where `R_est` RMS inflates `9.8×` (`0.19 → 1.86`). Verified strictly outside the `200–1640 ms` analysis window (zero impact on interior metrics), but must be fixed before full-section deployment.
   - **Bug 2 (Old Stage 5 Wedge Clipping):** The original sparse wedge benchmark scaled 2-spike traces by full-trace RMS, pushing peaks to `7.53 × RMS` and clipping 378 peak samples at `±5.0` (corrected in Task 3 below: `0.0%` clipping).
   - **Subtlety 3 (F3 Bright-Spot Clipping):** `clip_norm = 5.0` clips `0.06%–0.33%` of F3 samples (`max |S/RMS| = 9.46–10.51`), slightly compressing extreme gas-sand bright spots (irreversible under inverse normalization).
   - **Subtlety 4 (Finite Hilbert Truncation):** 61-sample Hilbert rotation introduces up to `7.55%` amplitude ripple in `15–55 Hz` on `S3/S4` while keeping phase accurate to `<= 0.07°`.
   - **Physical Cap 5 (`W_target` Bandwidth Limit):** Even for noiseless delta spikes, `W_target` (`6–12–78–96 Hz`) has `8 ms` same-polarity `valley/peak = 0.912 > 0.81`, mathematically capping `S_enh` same-polarity Rayleigh separation above `8 ms`.
        """
    )

    md(
        """
## Task 3 — Independent Controlled Synthetic Thin-Bed Benchmark

Evaluates frozen Stage 5 parameters (zero tuning, fresh seed `202605`, **0% peak clipping**) across 7 exact separations (`4, 8, 12, 16, 20, 24, 32 ms`), 4 amplitude/polarity bed types (`opp_equal`, `opp_unequal`, `same_equal`, `same_unequal`), 2 calibrated ground-truth wavelets (`S1`, `S2`), and 4 band-limited SNR levels (`clean, 20, 12, 6 dB`).
        """
    )

    code(
        """
t3_meta = json.loads((TAB_DIR / "task3_benchmark_meta.json").read_text())
t3_pool = pd.read_csv(TAB_DIR / "task3_pooled_method_summary.csv")
t3_min = pd.read_csv(TAB_DIR / "task3_min_resolvable_summary.csv")

assert t3_meta["max_input_clip_frac"] == 0.0, "Unexpected input clipping in Task 3!"
print("Task 3 Benchmark Meta:", t3_meta)
print("\\n=== Pooled Method Summary (Across 4 Bed Types x 4 SNRs x 7 Separations) ===")
display(t3_pool)

print("\\n=== Minimum Resolvable Separation (ms) Pivot at 12 dB SNR ===")
p12 = t3_min[t3_min.snr_label == "12dB"].pivot_table(
    index=["gt_wavelet", "bed_type"], columns="method", values="min_resolvable_ms"
)[["Original", "Baseline_4C_aligned", "Stage5_S1", "Stage5_S2", "Stage5_S3_p30", "PureVar_matched", "Stage5_matched_R_est"]]
display(p12)

display(Image(filename=str(FIG_DIR / "val_fig_03_synthetic_thinbed_benchmark.png"), width=1080))
        """
    )

    md(
        """
### Task 3 Interpretation
- **Matched Stage 5 genuinely improves thin-bed recovery & noise suppression over BOTH Original and Polarity-Aligned 4C:**
  - Under `W_true = S1` (34.4 Hz peak): `Stage5_S1` improves median minimum resolvable separation `16 → 12 ms`, boosts 12 ms resolution `92.2% → 99.5%`, cuts false reflectors `4.7×` (`2.14 → 0.46/tr`), reduces amplitude ratio error (`0.255 → 0.207`), and lifts broadband GT SNR by `+3.81 dB` (`3.80 → 7.61 dB`). Polarity-aligned `Baseline_4C_aligned` degrades SNR (`1.68 dB`) and resolution (`20 ms`).
  - Under `W_true = S2` (59.8 Hz peak): `Stage5_S2` improves median min separation `12 → 8 ms`, cuts false reflectors `3.3×` (`2.05 → 0.62/tr`), and boosts GT SNR `+2.53 dB` (`7.95 → 10.48 dB`).
- **Crucial Physical Discovery (`R_est` vs `S_enh`):** On the hardest same-polarity unequal bed `(+1.0, +0.5)` (`W_true = S2`), raw inverted reflectivity `Stage5_matched_R_est` resolves **`8 ms` across ALL FOUR SNRs (`100%, 100%, 92%, 75%`, `0.00` false/tr)**, whereas re-convolving with `W_target` re-merges `8 ms` (`0%`) due to `W_target`'s `78–96 Hz` roll-off.
- **Honest Failure Modes:** Wavelet phase mismatch (`S3_p30`) doubles timing error (`0.79 → 1.58 ms`); polarity error (`Baseline_4C_raw`, `S5`) causes `0%` resolution (`-5.4` to `-6.3 dB`); `PureVar_matched` (`lam_prior = 0`) beats Stage 5 in clean unequal beds (`16 ms` sidelobe interference) but explodes to `3.8–9.5` false reflectors/trace at `6 dB` SNR!
        """
    )

    md(
        """
## Task 4 — Frequency & Amplitude Validation (Recovered Geology vs Artificial Sharpening)

Tests whether Stage 5's `60–100 Hz` energy carries **real geological information** using two decisive falsification experiments:
1. **Acid Test A:** Band-by-band correlation (`10–35`, `35–60`, `60–95`, `95–120 Hz`) against real well reflectivity across all 4 F3 wells.
2. **Acid Test B:** Pure band-limited F3-spectrum Gaussian noise injection (zero geology) measuring `60–100 Hz` noise gain and hallucinated reflectors.
        """
    )

    code(
        """
t4_sa = pd.read_csv(TAB_DIR / "task4_freq_amp_phase_il362.csv")
t4_noise = pd.read_csv(TAB_DIR / "task4_pure_noise_amplification.csv")
t4_bp = pd.read_csv(TAB_DIR / "task4_band_by_band_well_coherence_pooled.csv")

print("=== Acid Test A: 4-Well Band-by-Band Geological Coherence (TDR-B opendtect_wlt) ===")
display(t4_bp[t4_bp.tdr_mode == "opendtect_wlt"].pivot(index="method", columns="band", values="mean_r")[["10_35Hz", "35_60Hz", "60_95Hz", "95_120Hz"]])

print("\\n=== Acid Test B: Pure-Noise Amplification Audit (Zero Geology Input) ===")
display(t4_noise)

print("\\n=== Spectral Bandwidth (-6/-10 dB), Stratified Amplitude & Cross-Spectral Phase (IL 362) ===")
display(t4_sa[["scenario", "f_centroid_hz", "bw_6db_hz", "bw_10db_hz", "energy_60_100hz", "global_rms_ratio", "local_rms_ratio_median", "amp_ratio_weak_015_050", "amp_ratio_strong_150_450", "amp_ratio_bright_gt450", "cross_spec_phase_15_65hz_deg"]])

display(Image(filename=str(FIG_DIR / "val_fig_04_frequency_amplitude_validation.png"), width=1080))
        """
    )

    md(
        """
### Task 4 Interpretation
- **High-frequency `60–95 Hz` energy in `S1` / `S1_LOWO` contains verified geological signal (under TDR-B):** Real 4-well coherence in `60–95 Hz` rises from `+0.244` (Original) and `+0.230` (`Baseline_4C_aligned`) to **`+0.306` (`S1`) and `+0.292` (`S1_LOWO_blind`, 100% blind to validation well)**, whereas `S2` slightly decreases it (`+0.219`). Above `95 Hz` (`95–120 Hz`), well coherence collapses to noise (`~ -0.03`), confirming `W_target`'s `78–96 Hz` roll-off matches F3's true geological information ceiling.
- **No noise amplification in Stage 5 (unlike Pure Variational):** On pure F3-spectrum noise, `S1` and `S2` **suppress** `60–100 Hz` noise (`0.724×` and `0.692×` gain) and cut hallucinated peaks `6×` (`4.12 → 0.61–0.71/tr`), whereas removing the 4C prior (`PureVar_S1_no4C`) **amplifies** `60–100 Hz` noise (`1.179×`) and inflates false peaks to `6.13/tr`.
- **Amplitude & phase nuance:** `S2` preserves weak (`0.992`), strong (`0.931`), and input bright-spot (`1.005`) amplitudes almost linearly with zero phase drift (`-0.28°`). `S1` modestly lifts weak clinoform events (`1.241`), preserves strong (`0.933`) and input bright-spot (`1.021`) amplitudes, and de-phases IL 362 by `-10.6°` (reflecting `well_lsq`'s residual `+174.6°` phase). Extreme raw SEG-Y bright spots (`>5.0 RMS`, `0.06–0.33%` of samples) are compressed upstream by `clip_norm = 5.0`.
        """
    )

    md(
        """
## Task 5 — Real F3 Multi-Well Validation (`F02-1`, `F03-2`, `F03-4`, `F06-1`)

Audits all available well curves (`AI`, `RHOB`, `DT`/`Vp`, `GR`, `PHIE`, `CALI`), formation tops, and checkshot vs OpendTect TDR discrepancies, and adds two critical independent controls: **`Baseline_4C_rev_aligned`** (polarity-flipped 4C with NO Stage 5 optimization) and **`PureVar_S1_no4C`** (no 4C prior), plus **paired block-bootstrap 95% CIs on `Δr = r(method) - r(Original)`**.
        """
    )

    code(
        """
t5_aud = pd.read_csv(TAB_DIR / "task5_well_data_and_tdr_audit.csv")
t5_pool = pd.read_csv(TAB_DIR / "task5_well_tie_pooled_summary.csv")
t5_tie = pd.read_csv(TAB_DIR / "task5_well_tie_expanded.csv")
t5_mk = pd.read_csv(TAB_DIR / "task5_formation_tops_alignment.csv")

print("=== Well Curve Availability, Quality & TDR Discrepancy Audit ===")
display(t5_aud[["well", "las_ekb_m", "qc_good_frac", "caliper_present", "rhob_mean_gcc", "vp_mean_ms", "gr_mean_api", "phie_mean_frac", "n_checkshot_knots", "tdr_a_minus_b_mean_ms_600_1300", "tdr_a_minus_b_abs_max_ms_600_1300", "datum_and_qc_notes"]])

print("\\n=== Pooled 4-Well Validation (Including 4C_aligned, PureVar & Paired Bootstrap Delta vs Original) ===")
display(t5_pool)

print("\\n=== Major Formation-Top Alignment Summary (F02-1 & F06-1 Excerpt) ===")
display(t5_mk[t5_mk.well.isin(["F02-1", "F06-1"])][["well", "marker", "md_m", "twt_tdr_b_ms", "tdr_a_minus_b_ms", "delta_ai_1e6", "orig_ext_offset_ms", "s1_ext_offset_ms", "s1_amp_at_ext", "s5_amp_at_ext"]])

display(Image(filename=str(FIG_DIR / "val_fig_05_f3_multiwell_independent_validation.png"), width=1080))
        """
    )

    md(
        """
### Task 5 Interpretation
- **Polarity alignment explains most of the raw 4C gap, while Stage 5 adds real incremental gain:** Simply flipping 4C input sign (`Baseline_4C_rev_aligned`) lifts TDR-B mean `r` from `-0.350` to `+0.361` (still `-0.015` below Original `+0.376`). Stage 5 physics optimization lifts this further to **`+0.395` (`S1`) and `+0.392` (`S1_LOWO_blind`, strictly zero leakage)** — outperforming BOTH `4C_aligned` (`+0.361`) and `PureVar_S1_no4C` (`+0.368`)!
- **Crucial statistical honesty (`paired Δr 95% CI`):** While `S1` (`+0.020`) and `S1_LOWO` (`+0.016`) show consistent positive gains over Original under TDR-B, **`0/4` wells have a 95% block-bootstrap CI for `Δr = r(S1) - r(Original)` strictly above zero** (wide sampling variance on 112–175 sample 4 ms traces). Thus, real-well improvement over Original seismic is **modest and statistically non-significant at the single-well broadband level**, though clearest in the `60–95 Hz` high-frequency band (Task 4).
- **TDR Uncertainty Remains the Primary Field Bottleneck:** `TDR-A minus TDR-B` reaches `10.8–36.5 ms` across the four wells (driven by F03-4's `4.1 m` KB datum mismatch, F06-1's checkshot termination at `1261.3 m / 1221 ms`, F03-2's checkshot velocity zigzags, and missing calipers on 3/4 wells). Under TDR-A, strictly blind `S2` (`+0.158`) marginally leads Original (`+0.149`) and `S1_LOWO` (`+0.128`).
        """
    )

    md(
        """
## Task 6 — Final Scientific Assessment & Executive Scorecard

Synthesizing Tasks 1–5 across synthetic thin-bed ground truth, pure-noise injection, IL 362 physics/amplitude/phase audits, and dual-TDR four-well validation.
        """
    )

    code(
        """
display(Image(filename=str(FIG_DIR / "val_fig_06_scientific_verdict_scorecard.png"), width=1080))
        """
    )

    md(
        """
### Concise Answers to the 8 Core Scientific Questions (Task 6)

| # | Question | Scientific Verdict | Evidence Summary |
|---|---|---|---|
| 1 | Does Stage 5 genuinely improve vertical resolution? | **YES on controlled synthetics; MODEST / PROVISIONAL on F3 field data** | Synthetic wedges: `+2.5` to `+3.8 dB` GT SNR, `16→12 ms` (`W=S1`) & `12→8 ms` (`W=S2`), `4.7×` fewer false peaks. F3 field: ACF FWHM `-7.8%`, `60–95 Hz` blind well coherence `+0.244 → +0.292` (TDR-B), `0.000%` `>125 Hz` artifact, but full-bandwell `Δr` (`+0.016–0.020`) is within 95% bootstrap CI and depends on TDR-B. |
| 2 | Does it improve thin-bed separability? | **YES (with physical cap from `W_target` on same-polarity beds)** | `Stage5_S1` improves 12 ms resolution `92.2% → 99.5%` (and `41.7% → 100%` on 12 dB same-unequal beds) and keeps opposite-equal beds resolved to `4 ms` even at `6 dB`. Raw `R_est` breaks `8 ms` on `S2` same-unequal beds (`75–100%`), whereas `W_target` (`78–96 Hz`) re-merges `8 ms` in `S_enh`. |
| 3 | Does it preserve geological continuity? | **YES** | Adjacent-trace correlation rises `0.857 → 0.909` (`S1`) / `0.908` (`S2`), 3-trace semblance `0.878 → 0.914`, consistent across all 4 well inlines (`0.841 → 0.898`). |
| 4 | Does it preserve seismic amplitudes? | **PARTIALLY (strong overall, mild weak-event & upstream clipping bias)** | Global RMS ratio `0.959` (`S1`) / `0.929` (`S2`), local spatial RMS correlation `0.970–0.979` (vs `0.919` for `4C_aligned`). `S2` is near-linear (`weak 0.992, strong 0.931, bright 1.005`); `S1` lifts weak events (`1.241`), while `0.06–0.33%` of raw SEG-Y bright spots (`>5.0 RMS`) are clipped upstream. |
| 5 | Does it introduce artificial reflectors? | **NO net hallucination (strongly suppresses noise vs raw seismic & PureVar)** | Pure-noise injection cuts `60–100 Hz` noise (`0.69–0.72×`) and reduces strong false peaks `6×` (`4.12 → 0.61–0.71/tr`). Synthetic wedges cut false peaks `3.3–4.7×` vs Original (`0.46 vs 2.14/tr` on `W=S1`), though residual false peaks appear at very low `6 dB` SNR (`~2.2–4.4/tr`). |
| 6 | Are results stable across wavelet scenarios? | **MODERATELY (structurally stable, but phase-sensitive)** | `81.7%` of strong reflectors remain stable across all 6 reversed scenarios, and `S1 vs S2` correlate at `0.927`. However, `±30°` phase error shifts outputs by `0.67` RMS (`0.84` on strong events) and doubles thin-bed timing error (`0.79 → 1.58 ms`). |
| 7 | Does the pretrained 4C model respond meaningfully to wavelet changes? | **NO (except polarity sign flip)** | `UNetSmall` has no wavelet input; `R_prior = f_4C(-S)` is 100% identical across `S1, S2, S3 ±30°, S4 ±30°`. All wavelet-specific phase and spectral response is driven entirely by the Stage 5 physics-guided variational solver. |
| 8 | Which configuration performs best on independent validation data? | **`S1` / `S1_LOWO_blind` (under TDR-B & `W=S1` synthetics); `S2` (under TDR-A, `W=S2` synthetics, & strict well-blindness)** | **`S1_LOWO_blind`** achieves the best strictly blind TDR-B tie (`+0.392`, `60–95 Hz = +0.292`) and **`S1`** leads `W=S1` wedges (`7.61 dB`). **`S2`** is 100% blind to all wells, leads TDR-A (`+0.158`), leads `W=S2` wedges (`10.48 dB`), and has the cleanest amplitude linearity & forward fit (`rec_corr = 0.990`). |
        """
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
    nb_path = val_dir / "Stage5_Scientific_Validation.ipynb"
    nbf.write(nb, nb_path)

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    os.environ.setdefault("JUPYTER_DATA_DIR", "/tmp/jup/data")
    os.environ.setdefault("JUPYTER_RUNTIME_DIR", "/tmp/jup/runtime")
    os.environ.setdefault("JUPYTER_CONFIG_DIR", "/tmp/jup/config")
    os.environ.setdefault("IPYTHONDIR", "/tmp/jup/ipy")
    for k in ("MPLCONFIGDIR", "JUPYTER_DATA_DIR", "JUPYTER_RUNTIME_DIR", "JUPYTER_CONFIG_DIR", "IPYTHONDIR"):
        Path(os.environ[k]).mkdir(parents=True, exist_ok=True)

    client = NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(val_dir)}})
    client.execute()
    nbf.write(nb, nb_path)
    return nb_path


if __name__ == "__main__":
    from seisres.welltie import pipeline

    ROOT = pipeline.find_project_root()
    p = build_notebook(ROOT / "notebooks/stage5/validation")
    print("Built and executed validation notebook:", p)
