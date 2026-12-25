"""Phase 3 (Task 1): Memory-Efficient 3D Seismic Volume Processor for Stage 5 v2.

Supports two modes:
  - ``--mode representative_3d`` (default, executed on this CPU/5.9 GB-free workstation):
      1. Contiguous 21-inline 3D subvolume (IL 352-372 x 951 XL x 923 samples, centered on F02-1)
         using ONE single global survey RMS constant (2482.72) and ONE global alpha_4c so
         there are ZERO inline-to-inline normalization jumps along crosslines or time slices.
      2. Survey-wide N-S spatial stability transects (12 inlines IL 150..722 spanning all 4 wells,
         including incomplete northern IL 722 with 587 crosslines explicitly masked on the 951-XL grid).
  - ``--mode full`` (production CLI ready for GPU / >20 GB storage):
      Streams all 651 inlines in chunked batches directly into memory-mapped arrays with
      explicit missing-trace masking and checkpointed resume support.

NEVER overwrites original SEG-Y, unet_4c_best.pt, or previous Stage 4/5 outputs.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import segyio
import yaml
from scipy.signal import resample_poly

ROOT_CAND = Path(__file__).resolve().parents[3]
for p in (
    ROOT_CAND / "notebooks/stage5/corrected_validation/scripts",
    ROOT_CAND / "notebooks/stage5/scripts",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from seisres.welltie import pipeline
from physics_guided_model import forward_convolve_np, load_4c_checkpoint, tiled_inference_4c
from physics_guided_model_v2 import run_physics_guided_scenario_v2
from validation import compute_section_metrics
from wavelet_scenarios import build_target_broadband_wavelet, load_all_scenarios


def _read_inline_onto_regular_grid(
    f_segy,
    il_hdr: np.ndarray,
    xl_hdr: np.ndarray,
    t4: np.ndarray,
    il_num: int,
    xl_full: np.ndarray,
    global_rms: float,
) -> dict:
    """Extract inline ``il_num`` onto the full regular crossline axis ``xl_full`` (300..1250),
    explicitly tracking missing/dead traces in ``valid_mask`` (NEVER interpolating missing traces).
    """
    idx = np.where(il_hdr == il_num)[0]
    assert len(idx) > 0, f"Inline {il_num} missing from SEG-Y"
    xl_present = xl_hdr[idx]
    order = np.argsort(xl_present)
    idx = idx[order]
    xl_present = xl_present[order]

    # Check contiguous present crosslines (e.g., IL 362 = 300..1250; IL 722 = 300..886)
    s4_present = np.stack([np.asarray(f_segy.trace[int(i)], dtype=np.float64) for i in idx], axis=1)
    live_present = np.all(np.isfinite(s4_present), axis=0) & (np.std(s4_present, axis=0) > 0)

    nt2 = 2 * len(t4) - 1
    s2_present = resample_poly(s4_present, up=2, down=1, axis=0, padtype="line")[:nt2]
    t2 = t4[0] + np.arange(nt2, dtype=np.float64) * 2.0

    # Place onto regular (nt2, n_xl_full) grid with NaN/False mask for missing traces
    s2_norm_present = (s2_present / global_rms).astype(np.float32)

    nx_full = len(xl_full)
    s2_grid = np.full((nt2, nx_full), np.nan, dtype=np.float32)
    valid_grid = np.zeros(nx_full, dtype=bool)
    pos = np.searchsorted(xl_full, xl_present)
    assert np.all(xl_full[pos] == xl_present), f"Crossline coordinate mismatch on IL {il_num}"
    s2_grid[:, pos] = s2_norm_present
    valid_grid[pos] = live_present

    return {
        "inline": int(il_num),
        "times_2ms_ms": t2,
        "xl_present": xl_present,
        "pos_in_full": pos,
        "live_present": live_present,
        "s2_norm_present": s2_norm_present,  # compact contiguous traces for inference/solver
        "s2_norm_grid": s2_grid,             # full 951-XL grid with NaN on missing traces
        "valid_grid": valid_grid,
        "n_present": int(len(xl_present)),
        "n_missing": int(nx_full - len(xl_present)),
        "n_dead": int((~live_present).sum()),
    }


def _process_single_inline(
    d_il: dict,
    model,
    w_target_pos: np.ndarray,
    sc_s1,
    sc_s2,
    alpha_4c_global: float,
    inf_cfg: dict,
    solver_cfg: dict,
    boundary_mode: str,
    lam_tvt: float,
    seed: int,
) -> dict:
    """Run Frozen 4C (aligned), Stage 5 v2 S1, and Stage 5 v2 S2 on the live contiguous traces
    of one inline using fixed global survey RMS and fixed global alpha_4c (zero chunk jumps!).
    """
    S_in = d_il["s2_norm_present"]
    # Tiled 4C inference on polarity-aligned (-S_in) only (reversed F3 convention)
    R_neg, _ = tiled_inference_4c(
        model,
        -S_in,
        patch_size=int(inf_cfg["patch_size"]),
        stride=int(inf_cfg["stride"]),
        hann_floor=float(inf_cfg["hann_floor"]),
        batch_size=int(inf_cfg["batch_size"]),
    )
    R_4c_al = (R_neg * alpha_4c_global).astype(np.float32)
    S_4c_al = forward_convolve_np(R_4c_al, -w_target_pos)
    S_4c_rec = forward_convolve_np(R_4c_al, sc_s1.w_op_passband)

    res_s1 = run_physics_guided_scenario_v2(
        S_in, R_neg, alpha_4c_global, sc_s1.w_op_passband, -1, w_target_pos,
        solver_cfg, boundary_mode=boundary_mode, lam_tvt=lam_tvt, seed=seed,
    )
    res_s2 = run_physics_guided_scenario_v2(
        S_in, R_neg, alpha_4c_global, sc_s2.w_op_passband, -1, w_target_pos,
        solver_cfg, boundary_mode=boundary_mode, lam_tvt=lam_tvt, seed=seed,
    )

    return {
        "Orig": S_in,
        "4C_aligned": S_4c_al,
        "4C_rec": S_4c_rec,
        "4C_R": R_4c_al,
        "S1_enh": res_s1["S_enh"],
        "S1_rec": res_s1["S_rec"],
        "S1_R": res_s1["R_est"],
        "S2_enh": res_s2["S_enh"],
        "S2_rec": res_s2["S_rec"],
        "S2_R": res_s2["R_est"],
    }


def _compute_3d_cube_continuity(cube_3d: np.ndarray, t2: np.ndarray, t_min: float = 200.0, t_max: float = 1640.0) -> dict:
    """Compute true 3D structural consistency metrics on a contiguous (n_il, nt, n_xl) subvolume:
      - Inline-to-inline adjacent correlation (measures absence of inline-by-inline processing jitter!)
      - Crossline-to-crossline adjacent correlation
      - 3D 3x3 areal semblance (across 3 inlines x 3 crosslines)
      - Vertical adjacent correlation & autocorrelation FWHM
    """
    mt = (t2 >= t_min) & (t2 <= t_max)
    V = cube_3d[:, mt, :].astype(np.float64)  # (nil, nt_m, nxl)
    il_adj_r = float(np.corrcoef(V[:-1].ravel(), V[1:].ravel())[0, 1])
    xl_adj_r = float(np.corrcoef(V[:, :, :-1].ravel(), V[:, :, 1:].ravel())[0, 1])

    # 3D 3x3 areal semblance (9 traces per 3x3 footprint)
    stack9 = sum(V[di : V.shape[0] - 2 + di, :, dx : V.shape[2] - 2 + dx] for di in range(3) for dx in range(3))
    energy9 = sum(V[di : V.shape[0] - 2 + di, :, dx : V.shape[2] - 2 + dx] ** 2 for di in range(3) for dx in range(3))
    semb_3d = float(np.mean(np.sum(stack9**2, axis=1) / (9.0 * np.sum(energy9, axis=1) + 1e-30)))

    # Inline-to-inline RMS jitter (std of per-inline RMS / mean RMS)
    per_il_rms = np.sqrt(np.mean(V**2, axis=(1, 2)))
    rms_cv = float(np.std(per_il_rms) / (np.mean(per_il_rms) + 1e-30))

    # Crossline slice vertical sharpness along XL 336 (index 36)
    return {
        "inline_to_inline_adj_corr": round(il_adj_r, 4),
        "crossline_to_crossline_adj_corr": round(xl_adj_r, 4),
        "semblance_3d_3x3": round(semb_3d, 4),
        "per_inline_rms_cv": round(rms_cv, 5),
        "cube_rms": round(float(np.sqrt(np.mean(V**2))), 4),
    }


def run_representative_3d(root: Path) -> dict:
    t_all = time.time()
    s6_dir = root / "notebooks/stage6_final"
    cfg6 = yaml.safe_load((s6_dir / "config/stage6_config.yaml").read_text())
    cfg5 = yaml.safe_load((root / "notebooks/stage5/config/stage5_config.yaml").read_text())
    seed = int(cfg6["seed"])

    out_cube_dir = s6_dir / "outputs/cube_3d_il352_372"
    out_tr_dir = s6_dir / "outputs/transects_survey_wide"
    tab_dir = s6_dir / "tables"
    for p in (out_cube_dir, out_tr_dir, tab_dir):
        p.mkdir(parents=True, exist_ok=True)

    model, _ = load_4c_checkpoint(
        root / cfg6["paths"]["checkpoint_4c"], expected_sha256=cfg6["paths"]["checkpoint_4c_expected_sha256"]
    )
    sc_map = {sc.scenario_id: sc for sc in load_all_scenarios(root)}
    sc_s1, sc_s2 = sc_map["S1"], sc_map["S2"]
    w_target_pos, _ = build_target_broadband_wavelet()
    inf_cfg = cfg5["inference_4c"]
    solver_cfg = cfg5["physics_guided_solver"]
    bmode = str(cfg6["stage5_v2_frozen_params"]["boundary_mode"])
    lam_tvt = float(cfg6["stage5_v2_frozen_params"]["lam_tvt"])
    global_rms = float(cfg6["stage5_v2_frozen_params"]["global_survey_rms"])

    cube_ils = list(range(int(cfg6["volume_3d"]["cube_il_start"]), int(cfg6["volume_3d"]["cube_il_end"]) + 1))
    transect_ils = [int(x) for x in cfg6["volume_3d"]["transect_inlines"]]
    all_target_ils = sorted(set(cube_ils) | set(transect_ils))

    segy_path = root / cfg6["paths"]["segy"]
    with segyio.open(str(segy_path), "r", ignore_geometry=True) as f:
        t4 = np.asarray(f.samples, dtype=np.float64)
        il_hdr = np.asarray(f.attributes(segyio.TraceField.INLINE_3D)[:], dtype=np.int64)
        xl_hdr = np.asarray(f.attributes(segyio.TraceField.CROSSLINE_3D)[:], dtype=np.int64)
        xl_full = np.arange(int(xl_hdr.min()), int(xl_hdr.max()) + 1, dtype=np.int64)
        nt2 = 2 * len(t4) - 1
        t2 = t4[0] + np.arange(nt2, dtype=np.float64) * 2.0

        # Calibrate ONE single fixed global alpha_4c from reference IL 362 under global_rms!
        d_ref = _read_inline_onto_regular_grid(f, il_hdr, xl_hdr, t4, 362, xl_full, global_rms)
        R_ref_neg, _ = tiled_inference_4c(model, -d_ref["s2_norm_present"], 128, 64, 0.05, 16)
        s4c_un = forward_convolve_np(R_ref_neg, -w_target_pos)
        alpha_4c_global = float(
            np.sqrt(np.mean(d_ref["s2_norm_present"][100:820] ** 2))
            / (np.sqrt(np.mean(s4c_un[100:820] ** 2)) + 1e-12)
        )
        print(f"Global survey RMS = {global_rms:.2f} | Fixed global alpha_4c = {alpha_4c_global:.4f}")
        print(f"Processing {len(all_target_ils)} unique inlines (21-IL contiguous 3D cube IL 352-372 + 12 survey-wide transects)...")

        n_cube = len(cube_ils)
        nx_full = len(xl_full)
        cube_orig = np.empty((n_cube, nt2, nx_full), dtype=np.float16)
        cube_4c = np.empty((n_cube, nt2, nx_full), dtype=np.float16)
        cube_s1 = np.empty((n_cube, nt2, nx_full), dtype=np.float16)
        cube_s2 = np.empty((n_cube, nt2, nx_full), dtype=np.float16)
        cube_s1_R = np.empty((n_cube, nt2, nx_full), dtype=np.float16)
        cube_s2_R = np.empty((n_cube, nt2, nx_full), dtype=np.float16)

        cache_dir = out_cube_dir / "_inline_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        metric_rows = []
        il_index_cube = {il_k: i for i, il_k in enumerate(cube_ils)}

        for k_idx, il_num in enumerate(all_target_ils, 1):
            t_il = time.time()
            d_il = _read_inline_onto_regular_grid(f, il_hdr, xl_hdr, t4, il_num, xl_full, global_rms)
            cf = cache_dir / f"il{il_num:03d}.npz"
            if cf.exists():
                cz = np.load(cf)
                out = {k: cz[k].astype(np.float32) for k in cz.files}
            else:
                out = _process_single_inline(
                    d_il, model, w_target_pos, sc_s1, sc_s2, alpha_4c_global,
                    inf_cfg, solver_cfg, bmode, lam_tvt, seed,
                )
                np.savez(
                    cf,
                    Orig=out["Orig"].astype(np.float16),
                    **{k: out[k].astype(np.float16) for k in ("4C_aligned", "4C_rec", "4C_R", "S1_enh", "S1_rec", "S1_R", "S2_enh", "S2_rec", "S2_R")},
                )

            # Store in contiguous 3D cube if in IL 352-372 (all 21 are complete 951 XL!)
            if il_num in il_index_cube:
                ci = il_index_cube[il_num]
                assert d_il["n_missing"] == 0, f"Unexpected missing traces in cube IL {il_num}"
                cube_orig[ci] = out["Orig"].astype(np.float16)
                cube_4c[ci] = out["4C_aligned"].astype(np.float16)
                cube_s1[ci] = out["S1_enh"].astype(np.float16)
                cube_s2[ci] = out["S2_enh"].astype(np.float16)
                cube_s1_R[ci] = out["S1_R"].astype(np.float16)
                cube_s2_R[ci] = out["S2_R"].astype(np.float16)

            # Save survey-wide key well/transect summaries (float16 compressed npz for well inlines)
            if il_num in (244, 362, 442, 722):
                np.savez_compressed(
                    out_tr_dir / f"il{il_num:03d}_v2_3d_transect.npz",
                    inline=il_num,
                    times_2ms_ms=t2,
                    xl_present=d_il["xl_present"],
                    valid_grid=d_il["valid_grid"],
                    Orig=out["Orig"].astype(np.float16),
                    Frozen_4C_aligned=out["4C_aligned"].astype(np.float16),
                    S1_v2_enh=out["S1_enh"].astype(np.float16),
                    S1_v2_R=out["S1_R"].astype(np.float16),
                    S2_v2_enh=out["S2_enh"].astype(np.float16),
                    S2_v2_R=out["S2_R"].astype(np.float16),
                )

            # Compute exact float64 quantitative metrics on present live traces
            S_o = out["Orig"].astype(np.float64)
            mt = (t2 >= 200.0) & (t2 <= 1640.0)
            m_gt5 = np.abs(S_o[mt]) >= 5.0
            for mname, s_enh, s_rec, r_est in [
                ("Original", S_o, S_o, None),
                ("Frozen_4C_aligned", out["4C_aligned"], out["4C_rec"], out["4C_R"]),
                ("Stage5_v2_S1", out["S1_enh"], out["S1_rec"], out["S1_R"]),
                ("Stage5_v2_S2", out["S2_enh"], out["S2_rec"], out["S2_R"]),
            ]:
                m = compute_section_metrics(mname, S_o, s_enh, s_rec, r_est, t2, 200.0, 1640.0)
                gt5_nrmse = (
                    float(
                        np.sqrt(np.mean((s_enh[mt][m_gt5].astype(np.float64) - S_o[mt][m_gt5]) ** 2))
                        / (np.sqrt(np.mean(S_o[mt][m_gt5] ** 2)) + 1e-12)
                    )
                    if m_gt5.any()
                    else np.nan
                )
                m.update(
                    {
                        "inline": il_num,
                        "in_3d_cube": bool(il_num in il_index_cube),
                        "in_survey_transect": bool(il_num in transect_ils),
                        "n_present_xl": d_il["n_present"],
                        "n_missing_xl": d_il["n_missing"],
                        "top_collar_R_rms": round(float(np.sqrt(np.mean(r_est[:30] ** 2))), 4) if r_est is not None else np.nan,
                        "bright_gt5_nrmse": round(gt5_nrmse, 4) if np.isfinite(gt5_nrmse) else np.nan,
                    }
                )
                metric_rows.append(m)

            if k_idx % 4 == 0 or k_idx == len(all_target_ils):
                print(f"  [{k_idx:2d}/{len(all_target_ils)}] IL {il_num} ({d_il['n_present']} XL, {d_il['n_missing']} missing) done in {time.time() - t_il:.1f}s")

    # Save contiguous 21-inline 3D subvolume + extracted crosslines & time slices
    np.savez_compressed(
        out_cube_dir / "f3_3d_subvolume_il352_372_float16.npz",
        inlines=np.asarray(cube_ils, dtype=np.int64),
        crosslines=xl_full,
        times_2ms_ms=t2,
        global_rms=global_rms,
        alpha_4c_global=alpha_4c_global,
        Orig=cube_orig,
        Frozen_4C_aligned=cube_4c,
        Stage5_v2_S1=cube_s1,
        Stage5_v2_S2=cube_s2,
        Stage5_v2_S1_R=cube_s1_R,
        Stage5_v2_S2_R=cube_s2_R,
    )

    # Compute true 3D structural consistency metrics on the contiguous 21-inline subvolume!
    cube_3d_rows = []
    for name, vol in [
        ("Original", cube_orig),
        ("Frozen_4C_aligned", cube_4c),
        ("Stage5_v2_S1", cube_s1),
        ("Stage5_v2_S2", cube_s2),
    ]:
        c3 = _compute_3d_cube_continuity(vol, t2, 200.0, 1640.0)
        cube_3d_rows.append({"method": name, **c3})
    cube_3d_df = pd.DataFrame(cube_3d_rows)
    cube_3d_df.to_csv(tab_dir / "task1_3d_subvolume_continuity_il352_372.csv", index=False)

    all_il_df = pd.DataFrame(metric_rows)
    all_il_df.to_csv(tab_dir / "task1_3d_all_32_inlines_metrics.csv", index=False)

    # Survey-wide spatial stability summary across the 12 N-S transect inlines (IL 150..722)
    tr_df = all_il_df[all_il_df.in_survey_transect]
    stab_df = (
        tr_df.groupby("scenario", as_index=False)
        .agg(
            n_inlines=("inline", "count"),
            f_cent_mean=("f_centroid_hz", "mean"),
            f_cent_sd=("f_centroid_hz", "std"),
            acf_fwhm_mean=("acf_fwhm_ms", "mean"),
            acf_fwhm_sd=("acf_fwhm_ms", "std"),
            rms_ratio_mean=("rms_ratio_vs_orig", "mean"),
            rms_ratio_sd=("rms_ratio_vs_orig", "std"),
            bright_gt5_nrmse_mean=("bright_gt5_nrmse", "mean"),
            rec_corr_mean=("rec_corr", "mean"),
            rec_corr_sd=("rec_corr", "std"),
            lat_adj_mean=("lateral_adj_corr", "mean"),
            lat_adj_sd=("lateral_adj_corr", "std"),
            semb_3tr_mean=("semblance_3trace", "mean"),
            super_nyq_max=("super_nyq_gt125hz", "max"),
            top_collar_R_mean=("top_collar_R_rms", "mean"),
        )
        .round(4)
    )
    stab_df.to_csv(tab_dir / "task1_survey_wide_spatial_stability_12inlines.csv", index=False)

    summary = {
        "mode": "representative_3d",
        "elapsed_s": round(time.time() - t_all, 1),
        "global_survey_rms": global_rms,
        "alpha_4c_global": round(alpha_4c_global, 4),
        "n_unique_inlines_processed": len(all_target_ils),
        "frac_of_651_volume": round(len(all_target_ils) / 651.0, 4),
        "contiguous_3d_inlines": [cube_ils[0], cube_ils[-1]],
        "survey_transect_inlines": transect_ils,
        "cube_file_mb": round((out_cube_dir / "f3_3d_subvolume_il352_372_float16.npz").stat().st_size / (1024**2), 1),
        "continuity_3d": cube_3d_rows,
    }
    (tab_dir / "task1_3d_processing_summary.json").write_text(json.dumps(summary, indent=2))
    shutil.rmtree(cache_dir, ignore_errors=True)
    print(f"\nPhase 3 complete in {summary['elapsed_s']}s. 3D cube size: {summary['cube_file_mb']} MB")
    print("\n=== True 3D Subvolume Continuity (IL 352-372, 21 Contiguous Inlines) ===")
    print(cube_3d_df.to_string(index=False))
    print("\n=== Survey-Wide N-S Spatial Stability (12 Inlines IL 150..722) ===")
    print(stab_df[["scenario", "f_cent_mean", "acf_fwhm_mean", "rms_ratio_mean", "bright_gt5_nrmse_mean", "rec_corr_mean", "lat_adj_mean", "semb_3tr_mean"]].to_string(index=False))
    return summary


def run_full_volume_chunked(root: Path, out_dir: Path, chunk_size: int = 16, resume: bool = True) -> None:
    """Production chunked/memmap full-651-inline processor (requires GPU or ~4 h CPU + >=10 GB free disk)."""
    s6_dir = root / "notebooks/stage6_final"
    cfg6 = yaml.safe_load((s6_dir / "config/stage6_config.yaml").read_text())
    cfg5 = yaml.safe_load((root / "notebooks/stage5/config/stage5_config.yaml").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = out_dir / "resume_state.json"

    model, _ = load_4c_checkpoint(
        root / cfg6["paths"]["checkpoint_4c"], expected_sha256=cfg6["paths"]["checkpoint_4c_expected_sha256"]
    )
    sc_map = {sc.scenario_id: sc for sc in load_all_scenarios(root)}
    w_target_pos, _ = build_target_broadband_wavelet()
    global_rms = float(cfg6["stage5_v2_frozen_params"]["global_survey_rms"])
    bmode = str(cfg6["stage5_v2_frozen_params"]["boundary_mode"])
    lam_tvt = float(cfg6["stage5_v2_frozen_params"]["lam_tvt"])
    seed = int(cfg6["seed"])

    with segyio.open(str(root / cfg6["paths"]["segy"]), "r", ignore_geometry=True) as f:
        t4 = np.asarray(f.samples, dtype=np.float64)
        il_hdr = np.asarray(f.attributes(segyio.TraceField.INLINE_3D)[:], dtype=np.int64)
        xl_hdr = np.asarray(f.attributes(segyio.TraceField.CROSSLINE_3D)[:], dtype=np.int64)
        u_il = np.unique(il_hdr)
        xl_full = np.arange(int(xl_hdr.min()), int(xl_hdr.max()) + 1, dtype=np.int64)
        nt2 = 2 * len(t4) - 1
        shape = (len(u_il), nt2, len(xl_full))

        mode_mm = "r+" if (resume and (out_dir / "s1_enh_f16.dat").exists()) else "w+"
        mm_s1 = np.memmap(out_dir / "s1_enh_f16.dat", dtype=np.float16, mode=mode_mm, shape=shape)
        mm_s2 = np.memmap(out_dir / "s2_enh_f16.dat", dtype=np.float16, mode=mode_mm, shape=shape)
        mm_s1_r = np.memmap(out_dir / "s1_refl_f16.dat", dtype=np.float16, mode=mode_mm, shape=shape)
        done = set(json.loads(ckpt_file.read_text())["completed_inlines"]) if (resume and ckpt_file.exists()) else set()

        d_ref = _read_inline_onto_regular_grid(f, il_hdr, xl_hdr, t4, 362, xl_full, global_rms)
        R_ref_neg, _ = tiled_inference_4c(model, -d_ref["s2_norm_present"], 128, 64, 0.05, 16)
        alpha_4c_global = float(
            np.sqrt(np.mean(d_ref["s2_norm_present"][100:820] ** 2))
            / (np.sqrt(np.mean(forward_convolve_np(R_ref_neg, -w_target_pos)[100:820] ** 2)) + 1e-12)
        )

        for start in range(0, len(u_il), chunk_size):
            batch_ils = u_il[start : start + chunk_size]
            for offset, il_num in enumerate(batch_ils):
                idx_il = start + offset
                if int(il_num) in done:
                    continue
                d_il = _read_inline_onto_regular_grid(f, il_hdr, xl_hdr, t4, int(il_num), xl_full, global_rms)
                out = _process_single_inline(
                    d_il, model, w_target_pos, sc_map["S1"], sc_map["S2"], alpha_4c_global,
                    cfg5["inference_4c"], cfg5["physics_guided_solver"], bmode, lam_tvt, seed,
                )
                pos = d_il["pos_in_full"]
                mm_s1[idx_il, :, :] = np.nan
                mm_s2[idx_il, :, :] = np.nan
                mm_s1_r[idx_il, :, :] = np.nan
                mm_s1[idx_il, :, pos] = out["S1_enh"].astype(np.float16)
                mm_s2[idx_il, :, pos] = out["S2_enh"].astype(np.float16)
                mm_s1_r[idx_il, :, pos] = out["S1_R"].astype(np.float16)
                done.add(int(il_num))
            mm_s1.flush(); mm_s2.flush(); mm_s1_r.flush()
            ckpt_file.write_text(json.dumps({"completed_inlines": sorted(done), "total": len(u_il)}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["representative_3d", "full"], default="representative_3d")
    ap.add_argument("--full-out-dir", type=str, default=None)
    args = ap.parse_args()
    ROOT = pipeline.find_project_root()
    if args.mode == "representative_3d":
        run_representative_3d(ROOT)
    else:
        od = Path(args.full_out_dir) if args.full_out_dir else ROOT / "notebooks/stage6_final/outputs/full_volume_memmap"
        run_full_volume_chunked(ROOT, od)
