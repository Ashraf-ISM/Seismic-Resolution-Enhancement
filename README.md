# Self-Supervised Physics-Guided Seismic Resolution Enhancement

**Physics-guided seismic reflectivity inversion and resolution enhancement combining a frozen pretrained U-Net prior, Plug-and-Play (PnP) MAP optimization, stationary and non-stationary Hybrid-Q wavelets, uncertainty quantification, and multi-well validation on the Dutch North Sea F3 3D survey and AGL Elastic Marmousi2.**

- **Author:** Md Ashraf — M.Sc. (Tech.) Applied Geophysics, IIT (ISM) Dhanbad
- **Final Technical Report:** [`reports/Final_Project_Report_Rewritten/Seismic_Resolution_Enhancement_Report_IITISM.pdf`](reports/Final_Project_Report_Rewritten/Seismic_Resolution_Enhancement_Report_IITISM.pdf)
- **Conference Deck:** [`PRESENTATION/Conference_Deck_Dec2026/Seismic_Resolution_Enhancement_MdAshraf_IITISM.pptx`](PRESENTATION/Conference_Deck_Dec2026/Seismic_Resolution_Enhancement_MdAshraf_IITISM.pptx)
- **Interactive F3 Browser & Zoom Studio:** [`F3_INTERACTIVE_VIEWER/`](F3_INTERACTIVE_VIEWER/README.md)

---

## 1. Scientific Overview & Method

Post-stack seismic traces are band-limited convolutions of subsurface reflectivity $R(t)$ with a source/earth wavelet $W(t)$ plus noise $N(t)$. Purely supervised neural networks suffer synthetic-to-field domain shift, while classical sparse deconvolution without a learned prior collapses out-of-band frequencies and amplifies noise.

This project uses a **two-stage Plug-and-Play (PnP) Physics-Guided MAP framework** (with **zero retraining** on field data):

```text
Observed Seismic S_obs (4 ms → 2 ms polyphase, global RMS normalized, no_clip)
   │
   ├──────────────────────────────┐
   │ (-S_obs for reversed F3)     │ Wavelet Model W_t:
   ▼                              │ • Stationary Stage 5 v2 (PG-Well S1 / PG-Stat S2)
Frozen Stage 4C UNetSmall         │ • Non-Stationary Hybrid-Q E4-OneSided
(483,153 params, SHA-256 locked)  │   (stationary ≤ 900 ms; Q_eff + causal Kolsky–Futterman
   │ × global scale alpha_4c      │    dispersion + Tikhonov Welch residual > 1000 ms)
   ▼                              ▼
Neural Prior R_prior ──► Physics-Guided MAP Solver (110 Adam iters, lr = 0.04)
                         min_R  1.00 ||W_t ★ R - S_obs||²        (Data consistency)
                              + 0.35 ||R - R_prior||²            (Frozen U-Net prior)
                              + 0.15 · ρ_sparse(R)               (Cauchy / L1 sparsity)
                              + 0.08 TV_x(R)                     (Lateral continuity)
                              + 0.25 TV_t,edge(R)                (Tapered boundary collar)
                                         │
                  ┌──────────────────────┴───────────────────────┐
                  │ W_t ★ R_est                                  │ (-W_target) * R_est
                  ▼                                              ▼
        Forward Check S_rec                         Enhanced Seismic S_enh (display)
        + 6-Scenario Uncertainty (R_unc, R_mask)    Zero-phase Ormsby (6–12–78–96 Hz)
```

> **Domain-Separation Discipline:** Reflectivity estimates (`R_est`) are evaluated strictly against ground-truth or well-log reflectivity, while enhanced seismic (`S_enh`) is evaluated against broadband seismic targets. Bandwidth expansion alone is never treated as proof of true resolution recovery.

---

## 2. Headline Verified Results

### A. Real F3 North Sea 3D Survey (Stage 6 Final Validation)
Evaluated across a contiguous 21-inline 3D subvolume (`IL 352–372`), 12 survey-wide transects (`IL 150–722`), and 4 independent wells (`F02-1`, `F03-2`, `F03-4`, `F06-1`) with blind Leave-One-Well-Out (`LOWO`) validation ([Stage 6 README](notebooks/stage6_final/README.md)):

| Metric | Original F3 | Frozen 4C U-Net | Stage 5 v2 — S1 (`PG-Well`) | Stage 5 v2 — S2 (`PG-Stat`) |
|---|---:|---:|---:|---:|
| **Synthetic Thin-Bed Min Sep (`W=S1 / W=S2`)** | 16 / 12 ms | 20 / 12 ms | **12 / 8 ms** | 20 / **8 ms** |
| **Synthetic Thin-Bed SNR (`W=S1 / W=S2`)** | 3.80 / 7.95 dB | 1.68 / 3.05 dB | **7.61** / 5.60 dB | 4.15 / **10.48 dB** |
| **3D Cube (`IL 352–372`) Inline Adj. Corr** | 0.863 | 0.920 | **0.894** | **0.898** |
| **3D Cube (`IL 352–372`) 3×3 Semblance** | 0.818 | 0.883 | **0.853** | **0.858** |
| **Bright-Spot (`\|S\| ≥ 5`) NRMSE (4-IL Pooled)** | 0.000 | 0.232 | 0.142 | **0.087** |
| **Zone 2 Fault Discontinuity Corr (`D = 1 − S`)** | 1.000 | 0.663 | **0.797** | **0.902** |
| **4-Well `TDR-B` Mean Corr (`LOWO = 0.391`)** | 0.376 | 0.362 | **0.395** | 0.376 |
| **4-Well `TDR-B` `60–95 Hz` Coherence (`LOWO = 0.291`)** | 0.244 | 0.231 | **0.305** | 0.219 |
| **High-Confidence Mask Coverage / Strong Retention** | — | — | **45.0% / 98.4%** | **52.7% / 98.9%** |

### B. Zero-Shot External Benchmark — AGL Elastic Marmousi2 (`12 dB`, Zero Retraining)
Evaluated strictly zero-shot on the unseen `17 km × 3.5 km`, 199-layer Elastic Marmousi2 structural model ([Marmousi2 Report](notebooks/stage6_marmousi_benchmark/MARMOUSI2_BENCHMARK_REPORT.md)):

| Experiment / Regime | Method | `refl_corr` | Broadband SNR (`6–12–78–96 Hz`) | `60–95 Hz` Coherence | Deep `rec_nrmse` |
|---|---|---:|---:|---:|---:|
| **`M-A` Stationary (`Q = ∞`, Full)** | Noisy Input | — | 4.93 dB | 0.4902 | — |
| | Frozen U-Net (Zero-Shot) | 0.6732 | 5.28 dB | 0.7998 | — |
| | Classical Sparse (`lam_prior = 0`) | 0.3498 | 3.86 dB | 0.0627 | 0.2819 |
| | Stationary PG (`E0`, `KnownW`) | 0.7218 | 7.69 dB | **0.8336** | 0.2276 |
| | Hybrid-Q One-Sided (`E4-1S`, `KnownW`) | **0.7220** | **7.70 dB** | 0.8332 | 0.2298 |
| **`M-B` Piecewise `Q = 70` (Deep `>1580 ms`)** | Stationary PG (`E0`, `KnownW`) | — | 4.88 dB | — | 0.2243 |
| | Hybrid-Q One-Sided (`E4-1S`, `KnownW`) | — | **5.67 dB** (`+0.79 dB`) | — | **0.2052** |
| | **100% Blind `Hybrid-Q` (`BlindStat`)** | — | **5.65 dB** (beats oracle `E0`!) | — | **0.1823** |
| **Track M2 Official UH `Kirchhoff_PreSTM`** | Input → Stationary PG (`4–6 km` quiet flank) | — | `-6 dB` BW: `28.3 → 44.9 Hz` (`+58.7%`) | Blind `r`: `0.6481 → 0.7243` | — |

### C. Non-Stationary Wavelet Audit (`E4-OneSided`) — Honest Field vs. Controlled Verdict
- **Stationarity & Literature Audit:** [`WAVELET_STATIONARITY_AUDIT.md`](WAVELET_STATIONARITY_AUDIT.md), [`NON_STATIONARY_WAVELET_RESEARCH.md`](NON_STATIONARY_WAVELET_RESEARCH.md), and [`STAGE3_NONSTATIONARY_IMPLEMENTATION_REPORT.md`](notebooks/stage5_nonstationary/STAGE3_NONSTATIONARY_IMPLEMENTATION_REPORT.md).
- On controlled viscoacoustic synthetics (`Q = 70` and Marmousi2 `M-B`), `E4-OneSided` cleanly outperforms stationary `E0` (`+0.79` to `+1.37 dB` deep SNR, lower deep `rec_nrmse`, zero shallow drift, and `0.00 dB` overfitting when `Q = ∞`).
- On real F3 `IL 362`, `E4-OneSided` improves deep `60–95 Hz` well coherence (`0.1165 → 0.1268` LOWO) and lowers deep ensemble spread (`0.2429 → 0.2305`), **but** raises deep forward NRMSE (`0.2656 → 0.3079`) because the `PG-Well` base wavelet has a `~50 Hz` spectral notch that over-attenuates (`38.1 → 27.2 Hz` vs. `36.1 Hz` observed). Stationary Stage 5 v2 (`E0`) therefore remains the primary production F3 model until the base wavelet notch is resolved.

### D. MAP Ablation, Reflectivity Audit & Controlled Sparsity Recalibration
- **MAP Loss Ablation (`MAP_ABLATION_STUDY_2026/`):** Comparing 7 loss subsets (`A1–A5`, `B1–B2`) proves that the frozen U-Net prior (`A1 → A2`) delivers the dominant gain (`refl_corr: 0.5337 → 0.6404`, `bb_snr: 2.52 → 5.10 dB`, false peaks `16.98 → 2.61 / trace`), lateral `TV_x` raises continuity (`0.6595 → 0.6800`), and tapered-edge `TV_t` suppresses boundary ringing without distorting interior reflectors ([`ABLATION_REPORT.md`](MAP_ABLATION_STUDY_2026/ABLATION_REPORT.md)).
- **Reflectivity Technical Audit (`notebooks/audit/reflectivity_investigation/`):** Verified bit-level forward parity (`0.00e+00`) and showed that `R_est` is a genuine deconvolved band-limited reflectivity (`corr(R_est, -S_enh) = 0.966` due to the flat-top `12–78 Hz` Ormsby resynthesis wavelet and under-scaled Cauchy gradient share of `4.68%`), improving F02-1 well-log correlation over both raw seismic and the frozen prior ([`REFLECTIVITY_INVESTIGATION_REPORT.md`](notebooks/audit/reflectivity_investigation/REFLECTIVITY_INVESTIGATION_REPORT.md)).
- **Sparsity Recalibration (`notebooks/audit/sparsity_recalibration/`):** Across 11 configurations under `E4-OneSided`, **`L2_MID` (`L1`, `lam_sparse = 0.15`, `lam_prior = 0.35`)** passed `5/5` scientific safeguard gates (improving Marmousi2 `refl_corr: 0.6648 → 0.6734`, reducing pure-noise spikes `−13.1%`, and achieving the highest 4-well `TDR-B` reflectivity correlation `0.3559`), while aggressive non-convex sparsity (`M3_MOD_HI`) or relaxed U-Net prior (`lam_prior < 0.35`) erased `48–52%` of weak reflectors and degraded real F3 well correlation ([`SPARSITY_RECALIBRATION_REPORT.md`](notebooks/audit/sparsity_recalibration/SPARSITY_RECALIBRATION_REPORT.md)).

---

## 3. Repository Structure

```text
seismic_resolution_enhance/
├── seisres/                                 # Reusable Python package (physics, wavelets, Q, welltie, utils)
├── configs/                                 # YAML experiment configurations (base, f3, synthetic, stages)
├── tests/                                   # Unit test suite (pytest -q)
├── docs/                                    # Architecture, methodology, dataset notes, audit & validation docs
├── notebooks/
│   ├── outputs/stage4c/unet_4c_best.pt      # Locked 1.9 MB frozen Stage 4C UNetSmall checkpoint (included)
│   ├── audit/
│   │   ├── polarity/                        # Stage 4D wavelet phase & polarity audit
│   │   ├── wavelet_calibration/             # Stage 4E multi-well wavelet extraction & calibration
│   │   ├── non_stationary_wavelet/          # Stage 2 literature, math formulation & validation protocol
│   │   ├── reflectivity_investigation/      # Read-only technical investigation of R_est vs S_enh
│   │   └── sparsity_recalibration/          # 11-config sparsity & prior–sparsity safeguard study
│   ├── stage5/                              # Stage 5 v1 & corrected Stage 5 v2 stationary MAP inversion
│   ├── stage5_nonstationary/                # Stage 3 isolated Hybrid-Q (E4-OneSided) engine, tests & report
│   ├── stage6_final/                        # Stage 6 3D F3 demo, 4-well validation & 11-cat falsification
│   ├── stage6_synthetic_validation/         # Synthetic vs. real F3 validation (Tracks A/B/C + OOD)
│   ├── stage6_marmousi_benchmark/           # Zero-shot AGL Elastic Marmousi2 benchmark (Tracks M1 & M2)
│   └── stage6_marmousi_resolution_study/    # ACF FWHM, controlled thin-bed wedges & Marmousi2 zooms
├── MAP_ABLATION_STUDY_2026/                 # Isolated 7-config Stage 5 v2 MAP loss ablation study
├── F3_INTERACTIVE_VIEWER/                   # Browser/Desktop/CLI interactive F3 inline/crossline zoom studio
├── reports/Final_Project_Report_Rewritten/  # Complete M.Sc. (Tech.) report (PDF, DOCX, LaTeX)
├── PRESENTATION/Conference_Deck_Dec2026/    # Conference presentation deck (PPTX) + reproducible builder
├── WAVELET_STATIONARITY_AUDIT.md            # Stage 1 wavelet stationarity audit report
└── NON_STATIONARY_WAVELET_RESEARCH.md       # Stage 2 non-stationary wavelet research report
```

---

## 4. Installation & Quick Start

Requires **Python ≥ 3.11**.

```bash
uv venv --python 3.11 .venv            # or: python3.11 -m venv .venv
source .venv/bin/activate
# Install PyTorch matching your hardware first:
uv pip install torch --index-url https://download.pytorch.org/whl/cpu     # CPU
# uv pip install torch --index-url https://download.pytorch.org/whl/cu121 # CUDA
uv pip install -e ".[dev,notebooks]"
pytest -q
```

### Launch the Interactive F3 Resolution Viewer (Web Studio)
Requires the F3 3D SEG-Y file (`Seismic_data.sgy`, see Section 5 below):

```bash
.venv/bin/python F3_INTERACTIVE_VIEWER/app_web.py --port 8765
# Open http://127.0.0.1:8765 to browse any Inline (100–750) or Crossline (300–1250),
# compare Stationary vs. Hybrid-Q (E4-OneSided), drag-zoom any region, and switch
# reflectivity display modes (Sparse Peaks, Confidence-Masked, Relative AI, Raw R_est).
```

### Configuration System (`seisres`)
All package parameters live in [`configs/`](configs/) (`base.yaml`, `synthetic.yaml`, `f3.yaml`, `stage_a.yaml`, `stage_b.yaml`, `stage_c.yaml`). Write YAML floats with a decimal point and signed exponent (`1.0e-5`, `3.0e+6`); relative paths resolve against `$SEISRES_ROOT` or the current working directory.

```python
from seisres.utils import load_config, create_run_dir, set_seed

cfg = load_config("configs/stage_b.yaml", overrides=["train.lr=3.0e-5", "physics.attenuation.q=80.0"])
set_seed(cfg["experiment"]["seed"], cfg["experiment"]["deterministic"])
run_dir = create_run_dir(cfg)
```

---

## 5. Data Availability & Excluded Large Files (`> 24 MB`)

To keep this Git repository clean, fast to clone, and compliant with GitHub file-size limits, **raw seismic datasets, binary array caches (`*.sgy`, `*.npz`, `*.npy`), and individual files larger than `24 MB`** are excluded via [`.gitignore`](.gitignore):

1. **External Datasets (Not Bundled):**
   - **F3 Demo 2023 (Dutch North Sea, dGB Earth Sciences / OpendTect):** Place `Seismic_data.sgy` (`~667 MB`) and the four well LAS/checkshot directories (`F02-1`, `F03-2`, `F03-4`, `F06-1`) locally and update paths in `configs/f3.yaml` or `notebooks/stage6_final/config/stage6_config.yaml`. See [`docs/dataset_notes.md`](docs/dataset_notes.md).
   - **AGL Elastic Marmousi2 (CC BY 4.0; Martin, Wiley, & Marfurt, 2006):** Automatically downloadable and convertible to 2 ms TWT via:
     ```bash
     .venv/bin/python notebooks/stage6_marmousi_benchmark/scripts/download_marmousi2.py
     .venv/bin/python notebooks/stage6_marmousi_benchmark/scripts/prepare_marmousi2_model.py
     ```
2. **Included Frozen Checkpoint:** `notebooks/outputs/stage4c/unet_4c_best.pt` (`1.9 MB`, SHA-256 locked) is explicitly included so every inference, ablation, and benchmark script can be reproduced without retraining.
3. **Excluded `> 24 MB` Artifacts:** Six heavy embedded-image executed notebooks (`24–173 MB` each), two legacy presentation decks, and one 300-DPI composite figure (`25.7 MB`) are excluded from Git tracking (all corresponding Python scripts, configs, CSV/JSON metrics, reports, and figures `≤ 24 MB` are included in full).

---

## 6. Attribution & License

- **F3 Demo 2023 Dataset:** dGB Earth Sciences / OpendTect Open Seismic Repository (CC BY-SA).
- **AGL Elastic Marmousi2 Model:** Copyright 2004 Allied Geophysical Laboratory, University of Houston, TX, USA (CC BY 4.0). Martin, G. S., Wiley, R., & Marfurt, K. J. (2006), *The Leading Edge*, 25, 156–166, `doi:10.1190/1.2172306`.
