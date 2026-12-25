"""Phase 4 (Task 2): Geological Interpretation Validation on Real F3 Data.

Uses ONLY real available F3 geological data (4 wells, LAS logs, OpendTect .wlm markers,
horizon_twt_at_wells.csv, and Stage 6 processed 3D/transect sections). Explicitly documents
missing 3D interpreted horizon/fault polygon grids without fabricating picks.

Evaluates Original, Frozen 4C (aligned), Stage 5 v2 S1, and Stage 5 v2 S2 across:
  1. OpendTect horizon TWT vs well-marker TWT vs seismic reflector extremum alignment at all 4 wells.
  2. Well-vicinity reflector continuity & resolution (+/-25 XL = +/-625 m around each well, 600-1300 ms).
  3. Three distinct geological zones on IL 362:
       - Zone 1: Dipping clinoform foresets & truncation unconformity (700-1250 ms, XL 310-560)
       - Zone 2: Eastern prograding bright-spot & faulted package (500-1050 ms, XL 700-1050)
       - Zone 3: Deep salt-related deformation & bright anomalies (1300-1640 ms, XL 600-1000)
  4. Quantitative fault & structural discontinuity preservation (local discontinuity attribute
     D = 1 - S_3tr_local correlation & edge contrast ratio on top-5% discontinuity pixels).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.ndimage import sobel, uniform_filter
from scipy.signal import find_peaks

ROOT_CAND = Path(__file__).resolve().parents[3]
for p in (
    ROOT_CAND / "notebooks/stage5/corrected_validation/scripts",
    ROOT_CAND / "notebooks/stage5/scripts",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from seisres.welltie import io as wt_io
from seisres.welltie import logqc, pipeline, timedepth
from validation import WELLS, compute_section_metrics


def _local_discontinuity_map(sec: np.ndarray, win_t: int = 11) -> np.ndarray:
    """Local 3-trace structural discontinuity attribute D(t, x) = 1 - Semblance_3tr(t, x).

    High values identify faults, truncations, pinch-outs, and lateral structural breaks.
    """
    X = sec.astype(np.float64)
    s0, s1, s2 = X[:, :-2], X[:, 1:-1], X[:, 2:]
    num = uniform_filter((s0 + s1 + s2) ** 2, size=(win_t, 1), mode="nearest")
    den = 3.0 * uniform_filter(s0**2 + s1**2 + s2**2, size=(win_t, 1), mode="nearest") + 1e-8
    semb = np.clip(num / den, 0.0, 1.0)
    return 1.0 - semb


def _dip_angle_preservation(orig: np.ndarray, cand: np.ndarray) -> float:
    """Correlation of normalized local structural gradient orientation (dip preservation)."""
    gt_o, gx_o = sobel(orig.astype(np.float64), axis=0), sobel(orig.astype(np.float64), axis=1)
    gt_c, gx_c = sobel(cand.astype(np.float64), axis=0), sobel(cand.astype(np.float64), axis=1)
    # Cosine similarity of gradient vectors weighted by strong gradient magnitude
    mag_o = np.hypot(gt_o, gx_o)
    mag_c = np.hypot(gt_c, gx_c)
    mask = mag_o > np.percentile(mag_o, 60)
    cos_sim = (gt_o[mask] * gt_c[mask] + gx_o[mask] * gx_c[mask]) / (mag_o[mask] * mag_c[mask] + 1e-12)
    return float(np.mean(cos_sim))


def run_geological_validation(root: Path) -> dict:
    s6_dir = root / "notebooks/stage6_final"
    cfg6 = yaml.safe_load((s6_dir / "config/stage6_config.yaml").read_text())
    cfg_wt = pipeline.load_config(root=root)
    tab_dir = s6_dir / "tables"
    tr_dir = s6_dir / "outputs/transects_survey_wide"
    tab_dir.mkdir(parents=True, exist_ok=True)

    hz_df = pd.read_csv(root / cfg6["paths"]["horizons_csv"])
    hz_alias = {
        "FS8": "FS8",
        "FS7": "FS7",
        "FS6": "FS6",
        "MFS4": "MFS4",
        "Truncation": "Truncation",
        "Top-Foresets": "Top Foresets",
    }

    # 1. Horizon TWT & Well Marker Alignment + Local Well-Vicinity Continuity across all 4 wells
    hz_rows = []
    vicinity_rows = []

    for well in WELLS:
        il_num = int(cfg6["wells"][well]["inline"])
        w_xl = int(cfg6["wells"][well]["crossline"])
        npz = np.load(tr_dir / f"il{il_num:03d}_v2_3d_transect.npz")
        t2 = npz["times_2ms_ms"].astype(np.float64)
        xl = npz["xl_present"].astype(np.int64)
        ix = int(np.argmin(np.abs(xl - w_xl)))
        assert int(xl[ix]) == w_xl

        secs = {
            "Original": npz["Orig"].astype(np.float64),
            "Frozen_4C_aligned": npz["Frozen_4C_aligned"].astype(np.float64),
            "Stage5_v2_S1": npz["S1_v2_enh"].astype(np.float64),
            "Stage5_v2_S2": npz["S2_v2_enh"].astype(np.float64),
        }

        # Well-vicinity corridor (+/- 25 crosslines = +/- 625 m) over 600-1300 ms
        x0, x1 = max(0, ix - 25), min(len(xl), ix + 26)
        S_orig_v = secs["Original"][:, x0:x1]
        D_orig_v = _local_discontinuity_map(S_orig_v[(t2 >= 600.0) & (t2 <= 1300.0)])
        top5_d = D_orig_v >= np.percentile(D_orig_v, 95)

        for mname, sec in secs.items():
            sub = sec[:, x0:x1]
            m = compute_section_metrics(mname, S_orig_v, sub, None, None, t2, 600.0, 1300.0)
            mt = (t2 >= 600.0) & (t2 <= 1300.0)
            D_c = _local_discontinuity_map(sub[mt])
            d_corr = float(np.corrcoef(D_orig_v.ravel(), D_c.ravel())[0, 1])
            d_edge_rat = float(np.mean(D_c[top5_d]) / (np.mean(D_orig_v[top5_d]) + 1e-12))
            dip_sim = _dip_angle_preservation(S_orig_v[mt], sub[mt])
            vicinity_rows.append(
                {
                    "well": well,
                    "inline": il_num,
                    "crossline": w_xl,
                    "method": mname,
                    "f_centroid_hz": m["f_centroid_hz"],
                    "acf_fwhm_ms": m["acf_fwhm_ms"],
                    "event_sharpness": m["event_sharpness"],
                    "rms_ratio_vs_orig": m["rms_ratio_vs_orig"],
                    "lateral_adj_corr": m["lateral_adj_corr"],
                    "semblance_3trace": m["semblance_3trace"],
                    "dip_orientation_preservation": round(dip_sim, 4),
                    "discontinuity_loc_corr": round(d_corr, 4),
                    "fault_edge_contrast_ratio": round(d_edge_rat, 4),
                }
            )

        # Horizon TWT vs Well Marker TWT vs Seismic Event Alignment at exact well trace
        src = pipeline.well_sources(cfg_wt, well)
        d_las, _, _ = pipeline._logs(cfg_wt, src)
        d_las, _ = logqc.log_qc(d_las, cfg_wt.log_qc)
        wlt = wt_io.read_opendtect_d2t(src["opendtect_wlt"])
        wlt = wlt[np.argsort(wlt[:, 0])]
        _, ui = np.unique(wlt[:, 0], return_index=True)
        wlt = wlt[ui]
        cs = wt_io.read_two_column(src["checkshot"])
        z_cs, t_cs_s, _ = timedepth.clean_knots(cs[:, 0], cs[:, 1])
        mk_od = wt_io.read_opendtect_markers(src["opendtect_wlm"])
        mk_map = {str(r["name"]).strip(): float(r["md_m"]) for _, r in mk_od.iterrows()}

        hz_w = hz_df[(hz_df.well == well) & (hz_df.n_points > 0)]
        for _, hrow in hz_w.iterrows():
            hname = str(hrow["horizon"]).strip()
            t_hz = float(hrow["twt_idw_ms"])
            if not (450.0 <= t_hz <= 1300.0):
                continue
            m_key = hz_alias.get(hname)
            md_mk = mk_map.get(m_key, np.nan) if m_key else np.nan
            t_mk_b = float(np.interp(md_mk, wlt[:, 0], wlt[:, 1]) * 1e3) if np.isfinite(md_mk) else np.nan
            t_mk_a = (
                float(np.interp(md_mk, z_cs, t_cs_s * 1e3))
                if (np.isfinite(md_mk) and z_cs.min() <= md_mk <= z_cs.max())
                else np.nan
            )

            # Nearest seismic extremum offset (ms) relative to interpreted seismic horizon TWT (t_hz)
            k0 = int(np.argmin(np.abs(t2 - t_hz)))
            lo_i, hi_i = max(0, k0 - 10), min(len(t2), k0 + 11)  # +/- 20 ms
            row = {
                "well": well,
                "horizon": hname,
                "seismic_horizon_twt_ms": round(t_hz, 2),
                "well_marker_md_m": round(md_mk, 1) if np.isfinite(md_mk) else np.nan,
                "well_marker_tdr_b_ms": round(t_mk_b, 2) if np.isfinite(t_mk_b) else np.nan,
                "well_marker_tdr_a_ms": round(t_mk_a, 2) if np.isfinite(t_mk_a) else np.nan,
                "horizon_minus_tdr_b_ms": round(t_hz - t_mk_b, 2) if np.isfinite(t_mk_b) else np.nan,
            }
            for mname, sec in secs.items():
                # Use geological sign (-sec) for positive AI -> peak consistency
                tr = -sec[:, ix]
                seg = np.abs(tr[lo_i:hi_i])
                pks, _ = find_peaks(seg)
                k_ext = lo_i + (pks[int(np.argmin(np.abs((lo_i + pks) - k0)))] if len(pks) else int(np.argmax(seg)))
                row[f"{mname}_offset_ms"] = round(float(t2[k_ext] - t_hz), 1)
                row[f"{mname}_amp"] = round(float(tr[k_ext]), 3)
            hz_rows.append(row)

    # 2. Geological Zone Structural & Discontinuity Preservation on IL 362
    npz362 = np.load(tr_dir / "il362_v2_3d_transect.npz")
    t2_362 = npz362["times_2ms_ms"].astype(np.float64)
    xl_362 = npz362["xl_present"].astype(np.int64)
    secs_362 = {
        "Original": npz362["Orig"].astype(np.float64),
        "Frozen_4C_aligned": npz362["Frozen_4C_aligned"].astype(np.float64),
        "Stage5_v2_S1": npz362["S1_v2_enh"].astype(np.float64),
        "Stage5_v2_S2": npz362["S2_v2_enh"].astype(np.float64),
    }

    zones = [
        ("Zone1_Clinoforms_F021", 700.0, 1250.0, 310, 560),
        ("Zone2_Eastern_Bright_Faulted", 500.0, 1050.0, 700, 1050),
        ("Zone3_Deep_Salt_Deformed", 1300.0, 1640.0, 600, 1000),
    ]
    zone_rows = []
    for zname, tmin, tmax, xmin, xmax in zones:
        mt = (t2_362 >= tmin) & (t2_362 <= tmax)
        mx = (xl_362 >= xmin) & (xl_362 <= xmax)
        orig_z = secs_362["Original"][np.ix_(mt, mx)]
        D_orig = _local_discontinuity_map(orig_z)
        top5 = D_orig >= np.percentile(D_orig, 95)

        for mname, sec in secs_362.items():
            sub_z = sec[np.ix_(mt, mx)]
            m = compute_section_metrics(mname, secs_362["Original"][:, mx], sec[:, mx], None, None, t2_362, tmin, tmax)
            D_c = _local_discontinuity_map(sub_z)
            zone_rows.append(
                {
                    "zone": zname,
                    "t_window_ms": f"{int(tmin)}-{int(tmax)}",
                    "xl_window": f"{xmin}-{xmax}",
                    "method": mname,
                    "f_centroid_hz": m["f_centroid_hz"],
                    "acf_fwhm_ms": m["acf_fwhm_ms"],
                    "event_sharpness": m["event_sharpness"],
                    "rms_ratio_vs_orig": m["rms_ratio_vs_orig"],
                    "lateral_adj_corr": m["lateral_adj_corr"],
                    "semblance_3trace": m["semblance_3trace"],
                    "dip_orientation_preservation": round(_dip_angle_preservation(orig_z, sub_z), 4),
                    "discontinuity_loc_corr": round(float(np.corrcoef(D_orig.ravel(), D_c.ravel())[0, 1]), 4),
                    "fault_edge_contrast_ratio": round(float(np.mean(D_c[top5]) / (np.mean(D_orig[top5]) + 1e-12)), 4),
                }
            )

    hz_out = pd.DataFrame(hz_rows)
    vic_out = pd.DataFrame(vicinity_rows)
    zone_out = pd.DataFrame(zone_rows)
    hz_out.to_csv(tab_dir / "task2_horizon_and_top_alignment_4wells.csv", index=False)
    vic_out.to_csv(tab_dir / "task2_well_vicinity_continuity_4wells.csv", index=False)
    zone_out.to_csv(tab_dir / "task2_geological_zones_structural_audit.csv", index=False)

    # Pooled geological limitation & summary JSON
    lim_doc = {
        "available_geological_inputs": [
            "4 wells (F02-1, F03-2, F03-4, F06-1): AI, RHOB, DT/Vp, GR, PHIE; CALI on F02-1 only",
            "OpendTect well markers (.wlm) & Tops/*_markers.txt",
            "Well-intersection OpendTect seismic horizon TWTs (horizon_twt_at_wells.csv: Shallow, FS8, FS7, FS6, Truncation, Top-Foresets, MFS4)",
            "Checkshot tables (Checkshot/*_TD.txt) and OpendTect sonic-integrated TDRs (WellInfo/*.wlt)",
        ],
        "unavailable_geological_inputs_explicitly_documented": [
            "Full 3D interpreted seismic horizon surface grids (only well-point TWT intersections exist)",
            "3D interpreted fault sticks / fault polygon files (fault/discontinuity preservation evaluated via local structural discontinuity attribute D = 1 - Semblance_3tr and dip-vector orientation preservation)",
            "Caliper logs (CALI) for F03-2, F03-4, and F06-1",
            "Verified raw checkshot/VSP provenance and resolved F03-4 4.1 m KB datum conflict",
        ],
        "mean_abs_horizon_offset_ms": {
            m: round(float(np.mean(np.abs(hz_out[f"{m}_offset_ms"]))), 2)
            for m in ["Original", "Frozen_4C_aligned", "Stage5_v2_S1", "Stage5_v2_S2"]
        },
        "mean_abs_horizon_vs_tdr_b_ms": round(float(np.nanmean(np.abs(hz_out["horizon_minus_tdr_b_ms"]))), 2),
    }
    (tab_dir / "task2_geological_validation_summary.json").write_text(json.dumps(lim_doc, indent=2))
    print("=== Task 2 Geological Zone Structural & Discontinuity Audit (IL 362) ===")
    print(zone_out[["zone", "method", "f_centroid_hz", "acf_fwhm_ms", "lateral_adj_corr", "dip_orientation_preservation", "discontinuity_loc_corr", "fault_edge_contrast_ratio"]].to_string(index=False))
    print("\n=== Horizon Event Alignment Summary ===")
    print(json.dumps(lim_doc["mean_abs_horizon_offset_ms"], indent=2))
    return {"hz_df": hz_out, "vic_df": vic_out, "zone_df": zone_out, "summary": lim_doc}


if __name__ == "__main__":
    ROOT = pipeline.find_project_root()
    run_geological_validation(ROOT)

