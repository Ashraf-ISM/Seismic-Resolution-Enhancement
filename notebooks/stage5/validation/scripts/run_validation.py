"""Master deterministic runner for Stage 5 Rigorous Scientific Validation (Tasks 1-6).

Executes Tasks 1-5 read-only against existing Stage 5 outputs and frozen Stage 4C checkpoint,
generates all CSV/JSON tables under ``notebooks/stage5/validation/tables/`` and all 6
publication-quality 300-DPI figures under ``notebooks/stage5/validation/figures/``, and
verifies Stage 4C checkpoint SHA-256 remains unmodified.
"""

from __future__ import annotations

import datetime
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
import torch

HERE = Path(__file__).resolve().parent
STAGE5_SCRIPTS = HERE.parents[1] / "scripts"
for p in (str(HERE), str(STAGE5_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from seisres.welltie import pipeline
from physics_guided_model import sha256_file
from task1_scenario_sensitivity import load_saved_il362_outputs, run_task1
from task2_model_physics_audit import run_task2
from task3_synthetic_thinbed_benchmark import run_task3
from task4_freq_amp_validation import run_task4
from task5_f3_well_validation import run_task5
from validation_plots import (
    plot_val_fig01_sensitivity,
    plot_val_fig02_model_physics_audit,
    plot_val_fig03_thinbed_benchmark,
    plot_val_fig04_freq_amp,
    plot_val_fig05_f3_wells,
    plot_val_fig06_scorecard,
)


def main() -> dict:
    t0 = time.time()
    root = pipeline.find_project_root()
    val_dir = root / "notebooks/stage5/validation"
    tab_dir = val_dir / "tables"
    fig_dir = val_dir / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = root / "notebooks/outputs/stage4c/unet_4c_best.pt"
    expected_sha = "a69f2d108ffb29bbc84386dc386bdec283451370e9f820f2528e5bc382bae70a"
    sha_before = sha256_file(ckpt_path)
    assert sha_before == expected_sha, f"4C checkpoint hash mismatch before run: {sha_before}"

    print("[1/6] Running Task 1: Scenario Sensitivity & Wavelet Provenance Proof...")
    t1 = run_task1(root, tab_dir)

    print("[2/6] Running Task 2: Model, Physics-Guided Ablation & Implementation Audit...")
    t2 = run_task2(root, tab_dir)

    print("[3/6] Running Task 3: Independent Controlled Synthetic Thin-Bed Benchmark...")
    t3 = run_task3(root, tab_dir)

    print("[4/6] Running Task 4: Frequency & Amplitude Validation (Band Coherence + Pure Noise)...")
    t4 = run_task4(root, tab_dir)

    print("[5/6] Running Task 5: Real F3 Multi-Well Validation (Dual TDR + Blind Controls)...")
    t5 = run_task5(root, tab_dir)

    print("[6/6] Rendering all 6 publication-quality 300-DPI validation figures...")
    saved = load_saved_il362_outputs(root / "notebooks/stage5")
    figs = [
        plot_val_fig01_sensitivity(t1, fig_dir / "val_fig_01_scenario_sensitivity_matrices.png"),
        plot_val_fig02_model_physics_audit(
            t2, saved["times_2ms_ms"], saved["crosslines"], fig_dir / "val_fig_02_model_physics_ablation.png"
        ),
        plot_val_fig03_thinbed_benchmark(t3, fig_dir / "val_fig_03_synthetic_thinbed_benchmark.png"),
        plot_val_fig04_freq_amp(t4, fig_dir / "val_fig_04_frequency_amplitude_validation.png"),
        plot_val_fig05_f3_wells(t5, fig_dir / "val_fig_05_f3_multiwell_independent_validation.png"),
        plot_val_fig06_scorecard(t1, t2, t3, t4, t5, fig_dir / "val_fig_06_scientific_verdict_scorecard.png"),
    ]

    sha_after = sha256_file(ckpt_path)
    assert sha_after == expected_sha, f"4C checkpoint hash changed: {sha_after}"

    manifest = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_total_s": round(time.time() - t0, 1),
        "checkpoint_4c_sha256_verified": sha_after,
        "checkpoint_4c_preserved": True,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "torch": torch.__version__,
            "segyio": importlib.metadata.version("segyio"),
        },
        "figures": [str(p.relative_to(root)) for p in figs],
        "tables": [str(p.relative_to(root)) for p in sorted(tab_dir.glob("*"))],
    }
    (val_dir / "validation_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nValidation complete in {manifest['elapsed_total_s']}s. 6 figures & {len(manifest['tables'])} tables written.")
    return manifest


if __name__ == "__main__":
    main()
