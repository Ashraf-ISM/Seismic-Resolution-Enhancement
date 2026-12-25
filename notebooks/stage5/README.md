# Stage 5 — Scenario-Based Physics-Guided Seismic Resolution Enhancement (F3 North Sea)

Self-supervised / physics-guided seismic resolution enhancement study on the F3 North Sea 3D dataset, built directly on:
- **Stage 4C** frozen pretrained U-Net (`notebooks/outputs/stage4c/unet_4c_best.pt`, 483,153 parameters, SHA-256 verified read-only),
- **Stage 4D/4E** multi-well wavelet extraction and uncertainty audit (`notebooks/audit/wavelet_calibration/`).

Because no single survey-wide F3 wavelet is definitively calibrated, Stage 5 evaluates **seven explicit wavelet scenarios** (`S1`, `S2`, `S3_m30`, `S3_p30`, `S4_m30`, `S4_p30`, `S5`) alongside the unmodified **Original F3 seismic** and **Baseline 4C** across all four complete F3 well inlines (`IL 362 / F02-1`, `IL 722 / F03-2`, `IL 442 / F03-4`, `IL 244 / F06-1`).

---

## 1. Directory Structure

```text
notebooks/stage5/
├── README.md
├── stage5_run_manifest.json              # Seed, package versions, SHA-256 lock of unet_4c_best.pt
├── config/
│   └── stage5_config.yaml                # Centralized experiment configuration
├── notebooks/
│   └── F3_Stage5_Physics_Guided_Resolution_Enhancement.ipynb  # Executed end-to-end notebook
├── scripts/
│   ├── wavelet_scenarios.py              # 7 wavelet scenarios + target broadband wavelet + LOWO check
│   ├── physics_guided_model.py           # Frozen 4C UNetSmall, F3 inline loader & variational solver
│   ├── validation.py                     # Section 8A-D metrics, synthetic wedge, 4-well & uncertainty
│   ├── visualization.py                  # 12 publication-quality 300-DPI figures
│   ├── run_stage5.py                     # Deterministic end-to-end CLI pipeline
│   └── build_stage5_notebook.py          # Builds & executes the Jupyter notebook via nbclient
├── outputs/
│   ├── baseline/                         # Original IL 362 & frozen Baseline 4C arrays + metadata
│   ├── S1_well_lsq/                      # Scenario S1 (well-based LSQ, reversed, 0 deg)
│   ├── S2_statistical/                   # Scenario S2 (statistical pooled, reversed, 0 deg)
│   ├── S3_well_phase/                    # Scenarios S3_m30 & S3_p30 (S1 rotated -30/+30 deg)
│   ├── S4_statistical_phase/             # Scenarios S4_m30 & S4_p30 (S2 rotated -30/+30 deg)
│   └── S5_normal_polarity/               # Scenario S5 (normal-polarity control, +stat, 0 deg)
├── figures/                              # 12 publication-quality 300-DPI PNG figures
├── tables/                               # Quantitative, wedge, 4-well & uncertainty CSV/JSON tables
├── reports/
│   └── Stage5_Report.md                  # Full technical report (Sections 1-12)
└── validation/                           # Independent rigorous validation audit (Tasks 1-6)
    ├── README.md
    ├── Stage5_Scientific_Validation.ipynb
    ├── Stage5_Validation_Report.md
    ├── scripts/
    ├── tables/
    └── figures/
```

---

## 2. How to Reproduce

Run the full deterministic pipeline (all 4 well inlines × 7 scenarios + synthetic wedges + 4-well validation + 12 figures at 300 DPI):

```bash
cd /home/ashraf/Desktop/seismic_resolution_enhance
MPLCONFIGDIR=/tmp/mpl .venv/bin/python notebooks/stage5/scripts/run_stage5.py
```

Rebuild and execute the authoritative Jupyter notebook end to end:

```bash
cd /home/ashraf/Desktop/seismic_resolution_enhance
mkdir -p /tmp/jup/{data,rt,cfg,ipy} /tmp/mpl
JUPYTER_DATA_DIR=/tmp/jup/data JUPYTER_RUNTIME_DIR=/tmp/jup/rt \
JUPYTER_CONFIG_DIR=/tmp/jup/cfg IPYTHONDIR=/tmp/jup/ipy MPLCONFIGDIR=/tmp/mpl \
.venv/bin/python notebooks/stage5/scripts/build_stage5_notebook.py --execute
```

---

## 3. Physics-Guided Framework (Distinguishing Frozen Inference vs Optimization)

1. **Frozen Pretrained Inference (`Baseline 4C`):** Loads `unet_4c_best.pt` strictly (`strict=True`, read-only, SHA-256 verified before & after). Preprocesses each F3 inline identically to Stage 4C (4 ms → 2 ms polyphase resampling `padtype='line'`, single global inline RMS normalization, clip $\pm 5.0$, 128×128 tiled inference, stride 64, Hann taper floor 0.05).
2. **Physics-Guided Variational Reflectivity Solver (Stage 5):** Initializes from the polarity-aligned frozen 4C prior $R_{\text{prior}}^{(k)} = f_{\theta_{\text{4C}}}(p_k S_{\text{obs}})$ (identical frozen weights across all 7 scenarios!) and optimizes reflectivity $R^{(k)}$ via Adam (110 iterations) under six physically justified terms:
   $$\mathcal{J}_k(R) = \lambda_{\text{data}} \|W_k * R - S_{\text{obs}}\|_2^2 + \lambda_{\text{prior}} \|R - \alpha_{\text{4C}} R_{\text{prior}}^{(k)}\|_2^2 + \lambda_{\text{sparse}} \,\mathbb{E}\!\left[\sigma_s^2 \ln\!\left(1 + \frac{R^2}{\sigma_s^2}\right)\right] + \lambda_{\text{tv}_x} \,\mathbb{E}\!\left[\sqrt{(\nabla_x R)^2 + \epsilon}\right]$$
   - **Data consistency & forward model** ($\lambda_{\text{data}} = 1.0$): enforces $W_k * R \approx S_{\text{obs}}$ with properly flipped PyTorch 1D convolution verified against `scipy.signal.fftconvolve` ($< 10^{-5}$).
   - **Pretrained 4C prior anchor** ($\lambda_{\text{prior}} = 0.35$): stabilizes inversion across wavelet spectral notches and anchors structure to the pretrained network.
   - **Cauchy sparsity** ($\lambda_{\text{sparse}} = 0.15, \sigma_s = 0.35$): suppresses small background noise/sidelobes without biasing large reflector amplitudes downward.
   - **Anisotropic lateral TV** ($\lambda_{\text{tv}_x} = 0.08$): enforces lateral geological reflector continuity along crosslines while avoiding vertical thin-bed smearing.
   - **Amplitude-preserving broadband synthesis:** $S_{\text{enh}}^{(k)} = (p_k W_{\text{target}}) * R^{(k)}$ using a single fixed zero-phase Ormsby target wavelet (`6–12–78–96 Hz`, strictly below the 125 Hz original 4 ms Nyquist) with unity passband gain over `15–55 Hz` (matching $W_k$) — **no per-scenario AGC**.

See `reports/Stage5_Report.md` for complete quantitative results, 4-well validation, thin-bed wedge benchmarks, uncertainty analysis, and scientific conclusions.
