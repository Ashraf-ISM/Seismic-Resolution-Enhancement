# Stage 6 Synthetic Ground-Truth Validation (`notebooks/stage6_synthetic_validation/`)

Isolated synthetic ground-truth validation suite pairing **Frozen Stage 4C (`unet_4c_best.pt`)** and **Stage 5 v2 (`physics_guided_model_v2.py`)** against exact ground-truth reflectivity (`R_true`) and clean broadband/input-band seismic (`S_target_true`, `S_clean`), bridged directly to our verified real F3 validation (`notebooks/stage6_final/`).

All 20 protected project files (`unet_4c_best.pt`, `Seismic_data.sgy`, Stage 5 v2 scripts/outputs, Stage 6 F3 reports, and raw synthetic datasets) remain **100% unmodified** (verified via SHA-256 in `manifests/synthetic_validation_manifest.json`).

---

## Directory Structure

```text
notebooks/stage6_synthetic_validation/
├── README.md
├── manifests/
│   ├── protected_files_sha256_before.json          # Pre-run SHA-256 lock (20 protected assets)
│   └── synthetic_validation_manifest.json          # Post-run verification & full deliverable inventory
├── scripts/
│   ├── run_synthetic_validation.py                 # Tracks A (N=50), B (N=30), D (N=10 OOD) + Track C & Real F3 consolidation
│   ├── synthetic_figures.py                        # Generates Figures 1-6 (300 DPI)
│   └── build_synthetic_notebook.py                 # Builds & executes Synthetic_vs_Real_F3_Validation.ipynb
├── notebooks/
│   └── Synthetic_vs_Real_F3_Validation.ipynb       # Executed notebook (0 errors, 6 embedded figures)
├── figures/                                        # 6 publication-quality 300-DPI PNG figures (fig01-fig06)
├── tables/                                         # Per-model metrics, paired model-level bootstrap CIs, uncertainty & F3 tables
├── outputs/                                        # Showcase Track A & Track B full-array NPZ files
└── reports/
    └── Stage6_Synthetic_Validation_Report.md       # Complete scientific interpretation & 8-question synthesis
```

---

## Reproduction Commands

Run from repository root `/home/ashraf/Desktop/seismic_resolution_enhance`:

```bash
# 1. Execute Tracks A (50 models + 6-member uncertainty), B (30 models), D (10 OOD) & consolidate Track C + F3 (~9.5 min CPU)
.venv/bin/python notebooks/stage6_synthetic_validation/scripts/run_synthetic_validation.py

# 2. Generate all 6 publication-quality 300-DPI figures (~10 s)
MPLCONFIGDIR=/tmp/mpl .venv/bin/python notebooks/stage6_synthetic_validation/scripts/synthetic_figures.py

# 3. Build and execute the final Jupyter validation notebook
MPLCONFIGDIR=/tmp/mpl JUPYTER_DATA_DIR=/tmp/jup/data JUPYTER_RUNTIME_DIR=/tmp/jup/runtime \
  JUPYTER_CONFIG_DIR=/tmp/jup/config IPYTHONDIR=/tmp/jup/ipython \
  .venv/bin/python notebooks/stage6_synthetic_validation/scripts/build_synthetic_notebook.py
```
