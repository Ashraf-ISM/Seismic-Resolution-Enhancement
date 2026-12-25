"""End-to-end deterministic runner for the F3 multi-well wavelet extraction & calibration workflow.

Executes Tasks 1 through 6, saves all intermediate wavelets, synthetics, tables, metadata,
and publication-quality figures under ``notebooks/audit/wavelet_calibration/``.
Does NOT modify any existing project data, notebooks, or checkpoints.
"""

from __future__ import annotations

import datetime
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import lasio
import matplotlib
import numpy as np
import pandas as pd
import scipy
import segyio

# Ensure scripts directory is importable regardless of cwd
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from seisres.welltie import pipeline

from data_audit import file_sha256, run_task1_audit
from evaluation_and_uncertainty import run_tasks5_and_6
from plotting import generate_all_figures
from statistical_wavelet import run_task2_statistical
from synthetic_well_tie import run_tasks3_and_4


def main(seed: int = 42) -> dict:
    root = pipeline.find_project_root()
    out_dir = root / "notebooks/audit/wavelet_calibration"
    tab_dir = out_dir / "tables"

    print("[1/5] Task 1: Auditing F3 SEG-Y, LAS logs, checkshots, and existing wavelets...")
    t1 = run_task1_audit(root, tab_dir)

    print("[2/5] Task 2: Autocorrelation-based statistical wavelet extraction...")
    t2 = run_task2_statistical(root, out_dir)

    print("[3/5] Tasks 3 & 4: Well-log QC, synthetic seismograms, and regularized LSQ wavelets...")
    t34 = run_tasks3_and_4(root, out_dir, seed=seed)

    print("[4/5] Tasks 5 & 6: Multi-well phase/polarity evaluation and uncertainty analysis...")
    t56 = run_tasks5_and_6(root, out_dir, seed=seed)

    print("[5/5] Generating publication-quality figures (300 DPI)...")
    figs = generate_all_figures(root, out_dir)

    # Record full provenance manifest
    wav_hashes = {
        p.name: file_sha256(p)
        for p in sorted((out_dir / "wavelets").glob("*.npy"))
    }
    manifest = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "seed": seed,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "segyio": importlib.metadata.version("segyio"),
            "lasio": importlib.metadata.version("lasio"),
        },
        "wavelet_npy_sha256": wav_hashes,
        "figures": [str(p.relative_to(root)) for p in figs],
        "tables": [str(p.relative_to(root)) for p in sorted(tab_dir.glob("*"))],
        "synthetics": [str(p.relative_to(root)) for p in sorted((out_dir / "synthetics").glob("*.npz"))],
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Done. Generated {len(figs)} figures, {len(manifest['tables'])} tables, {len(wav_hashes)} wavelets.")
    return manifest


if __name__ == "__main__":
    main(seed=42)
