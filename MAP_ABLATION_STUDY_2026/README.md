# MAP_ABLATION_STUDY_2026 — Isolated Stage 5 v2 MAP Loss Ablation

A completely isolated, reproducible 7-configuration ablation experiment quantifying the contribution of each loss component in the Stage 5 v2 **Plug-and-Play (PnP) Physics-Guided MAP Reflectivity Inversion** framework.

> **Preservation Guarantee:** No existing project files, trained checkpoints (`unet_4c_best.pt`), Stage 3/4/5/6 scripts or configs, or benchmark outputs are modified, overwritten, or deleted. All outputs reside strictly inside `MAP_ABLATION_STUDY_2026/`.

---

## 1. Directory Structure

```text
MAP_ABLATION_STUDY_2026/
├── README.md                          # This guide (how to inspect & rerun)
├── ABLATION_REPORT.md                 # Full scientific interpretation & 9-question audit
├── REPRODUCIBILITY_AND_INTEGRITY.md   # SHA-256 locks, parity proofs & environment record
├── run_ablation.py                    # Standalone reproducible runner (--dry-run, --skip-f3)
├── generate_figures.py                # Generates all 5 publication-quality 300-DPI PNGs
├── configs/
│   └── ablation_configs.json          # Exact weights, invariants & dataset paths
├── results/
│   ├── data_only/                     # A1: R_est.npy, S_rec.npy, S_enh.npy, S_res.npy, loss_history.csv, config.json
│   ├── data_prior/                    # A2
│   ├── data_prior_cauchy/             # A3
│   ├── data_prior_cauchy_tvx/         # A4
│   ├── full_map/                      # A5 (Stage 5 v2 reference)
│   ├── l1_sparsity/                   # B1 (fixed-weight L1 sparsity)
│   ├── l1_data/                       # B2 (fixed-weight L1 data)
│   └── F3_secondary/                  # Secondary real F3 IL 362 (S1 PG-Well) outputs
├── metrics/
│   ├── ablation_metrics.csv           # 35 rows (7 configs x 5 Marmousi2 M-B regions)
│   ├── thinbed_pair_recovery.csv      # 42 rows (7 configs x 6 verified M-B thin-bed pairs)
│   ├── f3_secondary_metrics.csv       # 7 rows (real F3 IL 362; no ground-truth R)
│   └── summary.json                   # Machine-readable headline summary
├── figures/
│   ├── reflectivity_comparison.png    # Fig. 1 (True R + 7 configs, clip ±0.06 dim. R)
│   ├── reconstruction_comparison.png  # Fig. 2 (Obs, S_rec, Residual for all 7 configs)
│   ├── metric_comparison.png          # Fig. 3 (6 bar charts with improvement directions)
│   ├── thin_bed_comparison.png        # Fig. 4 (Deep Salt Flank zoom + trace overlays)
│   └── loss_comparison.png            # Fig. 5 (110-iter convergence curves)
├── logs/
│   ├── dry_run.log                    # Phase 3 small-crop check log
│   └── execution.log                  # Phase 4 full-experiment log
└── validation/
    ├── input_manifest.json            # Exact SHA-256 hashes of inputs, arrays & env
    ├── mb_w_known_stationary_2ms.npy  # Exact 61-sample stationary M-B wavelet used
    └── reproducibility_check.json     # Before/after integrity & parity proof
```

---

## 2. How to Rerun

Run from the repository root (`/home/ashraf/Desktop/seismic_resolution_enhance`):

```bash
# 1. Optional quick dry run on a 256 x 64 crop (~5 s)
MPLCONFIGDIR=/tmp/mpl .venv/bin/python MAP_ABLATION_STUDY_2026/run_ablation.py --dry-run

# 2. Full 7-configuration experiment (Marmousi2 M-B primary + F3 IL 362 secondary, ~90 s CPU)
MPLCONFIGDIR=/tmp/mpl .venv/bin/python MAP_ABLATION_STUDY_2026/run_ablation.py

#    (Add --skip-f3 to run Marmousi2 M-B only)

# 3. Regenerate all 5 publication-quality 300-DPI figures (~20 s)
MPLCONFIGDIR=/tmp/mpl .venv/bin/python MAP_ABLATION_STUDY_2026/generate_figures.py
```

---

## 3. Exact Stage 5 v2 Reference Implementation Notes

All 7 experiments reuse `_build_boundary_weights`, `load_4c_checkpoint`, `tiled_inference_4c`, `forward_convolve_np`, `scale_passband_unity`, `build_target_broadband_wavelet`, `load_f3_inline_v2`, `_acf_fwhm_ms`, `_semblance_3trace`, and `verify_protected_files_sha256` verbatim without modifying any source file.

Important verified parameters from `physics_guided_model_v2.py` (all held identical across A1–A5, B1, B2):
- **Optimizer:** `Adam(lr=0.04, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)`, `110` iterations, `seed=42`.
- **Initialization:** `R_0 = alpha_4c * R_prior_raw` (matching `physics_guided_model_v2.py:292`) for all 7 runs — including `A1` — so only the loss objective changes.
- **Hidden regularization parameters:** `sigma_s = 0.35` (Cauchy), `eps_tv = 1e-4` (Charbonnier TV), `boundary_mode = "full_reg_tapered_edge_tvt"`, `c = 30` (`60 ms` collar), `data_ramp = 16` (`32 ms` $C^1$ cosine ramp).
- **Tapered-edge temporal TV (`L_TVt`):** Weight `w_edge_tvt` is active in the top/bottom `92 ms` collar + ramp (`[0, 46)` and `[nt-46, nt-1)`) and identically `0.0` across interior pairs `[46, nt-47]`, with weak convolution coupling fading to `≤ 6.6e-4` beyond `[76, nt-76)`.
- **Primary dataset:** Saved `MB_Piecewise_Q70_GainBal` (`12 dB`, `KnownW` stationary base wavelet at `t_ref = 1150 ms`, `1061 × 681`) from `notebooks/stage6_marmousi_benchmark/outputs/marmousi2_track_m1_primary_12db.npz` (NOT regenerated).
- **Secondary dataset:** Real F3 `IL 362` (`notebooks/outputs/f3_reconstruction/il362_original_seismic.npz`, `S1 PG-Well` wavelet, `polarity = -1`, `clip_mode = "no_clip"`).

---

## 4. Dataset Attribution

- **AGL Elastic Marmousi2:** Copyright 2004 Allied Geophysical Laboratory, University of Houston, TX, USA. CC BY 4.0 (https://creativecommons.org/licenses/by/4.0). Martin, G. S., Wiley, R., & Marfurt, K. J. (2006), *The Leading Edge*, 25, 156–166, `doi:10.1190/1.2172306`.
- **F3 Demo 2023:** Dutch North Sea 3D seismic volume and wells (dGB Earth Sciences / OpendTect).
