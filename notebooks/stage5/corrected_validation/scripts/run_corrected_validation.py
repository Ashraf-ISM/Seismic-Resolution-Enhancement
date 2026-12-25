"""Master deterministic runner for Stage 5 Corrected Implementation & Regression Validation.

Executes Tasks 1-4 (boundary regularization audit, amplitude clipping ablation, dual-output
retention with uncertainty & confidence mask, and complete regression against Stage 5 v1
and frozen Stage 4C), renders all 6 publication-quality 300-DPI figures, and asserts that
ALL protected files (unet_4c_best.pt, Stage 4 checkpoints, existing Stage 5 outputs, and
previous validation results) remain byte-for-byte unmodified.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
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
VAL_SCRIPTS = HERE.parents[1] / "validation/scripts"
for p in (str(HERE), str(STAGE5_SCRIPTS), str(VAL_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from seisres.welltie import pipeline
from corrected_plots import (
    plot_corr_fig01_boundary,
    plot_corr_fig02_clipping,
    plot_corr_fig03_dual_outputs,
    plot_corr_fig04_thinbed_and_noise_reg,
    plot_corr_fig05_freq_and_4well_reg,
    plot_corr_fig06_decision_scorecard,
)
from task1_boundary_audit import run_task1_boundary_audit
from task1_scenario_sensitivity import load_saved_il362_outputs
from task2_clipping_ablation import run_task2_clipping_ablation
from task3_4_regression_suite import run_tasks3_4_regression


def _verify_protected_files(root: Path, snapshot_path: Path) -> dict:
    before = json.loads(snapshot_path.read_text())
    results = {}
    for rel, exp_sha in before.items():
        p = root / rel
        assert p.exists(), f"Protected file disappeared: {rel}"
        cur = hashlib.sha256(p.read_bytes()).hexdigest()
        assert cur == exp_sha, f"PROTECTED FILE MODIFIED: {rel} ({cur} != {exp_sha})"
        results[rel] = {"sha256": cur, "unmodified": True}
    return results


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boundary-mode", default="full_reg_tapered_edge_tvt")
    ap.add_argument("--lam-tvt", type=float, default=0.25)
    ap.add_argument("--clip-mode", default="no_clip")
    ap.add_argument("--skip-t1", action="store_true", help="Reuse Task 1 tables already on disk")
    ap.add_argument("--skip-t2", action="store_true", help="Reuse Task 2 tables already on disk")
    args = ap.parse_args()

    t0 = time.time()
    root = pipeline.find_project_root()
    out_root = root / "notebooks/stage5/corrected_validation"
    tab_dir = out_root / "tables"
    fig_dir = out_root / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    snap_path = out_root / "protected_files_sha256_before.json"
    _verify_protected_files(root, snap_path)

    # Task 1
    if args.skip_t1 and (tab_dir / "task1_boundary_ablation_il362.csv").exists():
        print("[1/4] Loading cached Task 1 boundary audit tables...")
        t1 = {
            "ab_df": pd.read_csv(tab_dir / "task1_boundary_ablation_il362.csv"),
            "prof_df": pd.read_csv(tab_dir / "task1_boundary_rms_profiles.csv"),
            "syn_df": pd.read_csv(tab_dir / "task1_synthetic_edge_and_thinbed_check.csv"),
        }
    else:
        print("[1/4] Running Task 1: Boundary Regularization Audit...")
        t1 = run_task1_boundary_audit(root, tab_dir)

    # Task 2
    print(f"[2/4] Running Task 2: Amplitude Clipping Ablation (final selected clip_mode={args.clip_mode})...")
    if args.skip_t2 and (tab_dir / "task2_clipping_ablation_pooled.csv").exists():
        # Still regenerate bright_spot_profiles quickly on IL 362 ONLY for plotting
        from physics_guided_model import load_4c_checkpoint
        from physics_guided_model_v2 import compute_baseline_4c_v2, load_f3_inline_v2, run_physics_guided_scenario_v2
        from wavelet_scenarios import build_target_broadband_wavelet, load_all_scenarios
        import yaml

        cfg = yaml.safe_load((root / "notebooks/stage5/config/stage5_config.yaml").read_text())
        model, _ = load_4c_checkpoint(root / cfg["paths"]["checkpoint_4c"], expected_sha256=cfg["paths"]["checkpoint_4c_expected_sha256"])
        sc_map = {sc.scenario_id: sc for sc in load_all_scenarios(root)}
        wtgt, _ = build_target_broadband_wavelet()
        ref_d = load_f3_inline_v2(root / cfg["paths"]["segy"], 362, "no_clip", il362_npz_path=root / cfg["paths"]["il362_npz"])
        t2_arr = ref_d["times_2ms_ms"]
        mt = (t2_arr >= 200.0) & (t2_arr <= 1640.0)
        S_u = ref_d["seismic_2ms_unclipped_norm"].astype(np.float64)
        idx_t_rel, idx_x = np.unravel_index(np.argmax(np.abs(S_u[mt])), S_u[mt].shape)
        t_idx_full = np.flatnonzero(mt)[idx_t_rel]
        bp = {
            "meta": {"inline": 362, "crossline": int(ref_d["crosslines"][idx_x]), "peak_t_ms": float(t2_arr[t_idx_full]), "peak_val_unclip": float(S_u[t_idx_full, idx_x])},
            "t2": t2_arr,
            "unclipped": S_u[:, idx_x],
        }
        for cm in ["hard_clip_5", "no_clip", "soft_clip"]:
            d_c = load_f3_inline_v2(root / cfg["paths"]["segy"], 362, cm, il362_npz_path=root / cfg["paths"]["il362_npz"])
            b_c = compute_baseline_4c_v2(model, d_c["seismic_2ms_norm"], wtgt, sc_map["S5"].w_op_passband, cfg["inference_4c"])
            r_c = run_physics_guided_scenario_v2(
                d_c["seismic_2ms_norm"], b_c["R_neg_raw"], b_c["alpha_4c"], sc_map["S1"].w_op_passband, -1, wtgt,
                cfg["physics_guided_solver"], boundary_mode=args.boundary_mode, lam_tvt=args.lam_tvt, seed=int(cfg["seed"]),
            )
            bp[f"in_{cm}"] = d_c["seismic_2ms_norm"][:, idx_x].astype(np.float64)
            bp[f"S1_enh_{cm}"] = r_c["S_enh"][:, idx_x].astype(np.float64)
        t2_clip = {
            "df": pd.read_csv(tab_dir / "task2_clipping_ablation_4inlines.csv"),
            "pooled": pd.read_csv(tab_dir / "task2_clipping_ablation_pooled.csv"),
            "bright_spot_profiles": bp,
        }
    else:
        t2_clip = run_task2_clipping_ablation(root, tab_dir, boundary_mode=args.boundary_mode, lam_tvt=args.lam_tvt)

    # Tasks 3 & 4
    print("[3/4] Running Tasks 3 & 4: Dual-Output Retention + Full Regression Suite (v2 vs v1 vs 4C)...")
    reg = run_tasks3_4_regression(
        root, out_root, boundary_mode=args.boundary_mode, lam_tvt=args.lam_tvt, clip_mode=args.clip_mode
    )

    # Figures
    print("[4/4] Rendering all 6 publication-quality 300-DPI figures...")
    saved_v1 = load_saved_il362_outputs(root / "notebooks/stage5")
    figs = [
        plot_corr_fig01_boundary(
            t1, saved_v1["scenarios"]["S1"]["S_enh"], reg["il362_dual_outputs"]["S1"]["S_enh"],
            saved_v1["times_2ms_ms"], saved_v1["crosslines"], fig_dir / "corr_fig_01_boundary_regularization_fix.png"
        ),
        plot_corr_fig02_clipping(t2_clip, fig_dir / "corr_fig_02_amplitude_clipping_ablation.png"),
        plot_corr_fig03_dual_outputs(reg["il362_dual_outputs"], fig_dir / "corr_fig_03_dual_outputs_uncertainty_mask.png"),
        plot_corr_fig04_thinbed_and_noise_reg(reg, fig_dir / "corr_fig_04_thinbed_and_noise_regression.png"),
        plot_corr_fig05_freq_and_4well_reg(reg, fig_dir / "corr_fig_05_freq_and_4well_regression.png"),
        plot_corr_fig06_decision_scorecard(reg, fig_dir / "corr_fig_06_v1_vs_v2_decision_scorecard.png"),
    ]

    # Strict final SHA-256 verification of ALL protected files!
    protected_check = _verify_protected_files(root, snap_path)

    manifest = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_total_s": round(time.time() - t0, 1),
        "selected_v2_config": {
            "boundary_mode": args.boundary_mode,
            "lam_tvt": args.lam_tvt,
            "clip_mode": args.clip_mode,
        },
        "all_protected_files_verified_unmodified": True,
        "protected_files_sha256": protected_check,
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
    (out_root / "corrected_validation_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nCorrected Stage 5 validation complete in {manifest['elapsed_total_s']}s. ALL protected files verified unmodified.")
    return manifest


if __name__ == "__main__":
    main()
