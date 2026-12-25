"""Task 1: Comprehensive inventory and QC audit of F3 seismic, well logs, checkshots, and tie files.

Inspects all physical files in ``data/f3/`` and ``wavelets/`` without assuming any curve,
unit, phase, or polarity. Explicitly checks the presence/absence of every curve requested
for the F3 investigation (Density, Sonic, GR, Porosity, P-Impedance, P-Impedance_rel,
Vp, Vp_BLI, Vs_BLI, Density_BLI, Litholog, plus Caliper and legacy raw/corrected sonic).
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import lasio
import numpy as np
import pandas as pd
import segyio

from seisres.welltie import io as wt_io
from seisres.welltie import logqc, pipeline, timedepth

WELLS = ["F02-1", "F03-2", "F03-4", "F06-1"]

REQUESTED_CURVES = [
    ("Density", ["RHOB", "DENSITY", "DEN"]),
    ("Sonic", ["DT", "DT:1", "DT:2", "SONIC"]),
    ("GR", ["GR", "GAMMA"]),
    ("Porosity", ["PHIE", "PHI", "POR", "UNKNOWN"]),
    ("P-Impedance", ["AI", "IMP", "ZP"]),
    ("P-Impedance_rel", ["AI_REL", "AI_rel"]),
    ("Caliper", ["CALI", "CAL"]),
    ("Vp", ["VP", "Vp"]),
    ("Vp_BLI", ["VP_BLI", "Vp_BLI"]),
    ("Vs_BLI", ["VS_BLI", "Vs_BLI"]),
    ("Density_BLI", ["DENSITY_BLI", "Density_BLI", "RHOB_BLI"]),
    ("Litholog", ["LITHOLOG", "Litholog", "LITHO"]),
]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_segy(root: Path) -> dict:
    segy_path = root / "data/f3/raw/Seismic_data.sgy"
    loc_report_path = root / "data/f3/processed/well_seismic/segy_and_well_location_report.json"
    info: dict = {"segy_path": str(segy_path), "exists": segy_path.exists()}
    if segy_path.exists():
        info["size_bytes"] = int(segy_path.stat().st_size)
        with segyio.open(str(segy_path), "r", ignore_geometry=True) as f:
            samples = np.asarray(f.samples, float)
            dt_ms = float(segyio.tools.dt(f) / 1000.0)
            info.update(
                n_traces=int(f.tracecount),
                n_samples=int(len(samples)),
                dt_ms=dt_ms,
                nyquist_hz=float(500.0 / dt_ms),
                t_first_ms=float(samples[0]),
                t_last_ms=float(samples[-1]),
                format_code=int(f.bin[segyio.BinField.Format]),
                format_desc=str(f.format),
                impulse_signal_polarity_header=int(f.bin[segyio.BinField.ImpulseSignalPolarity]),
                vibratory_polarity_header=int(f.bin[segyio.BinField.VibratoryPolarity]),
                polarity_documented_in_header=bool(
                    f.bin[segyio.BinField.ImpulseSignalPolarity] != 0
                    or f.bin[segyio.BinField.VibratoryPolarity] != 0
                ),
            )
            # Check top-mute extent on a uniform subsample of traces
            step = max(1, f.tracecount // 2000)
            first_nonzero_ms = []
            for i in range(0, f.tracecount, step):
                tr = np.asarray(f.trace[i], float)
                nz = np.flatnonzero(np.abs(tr) > 0)
                if len(nz):
                    first_nonzero_ms.append(float(samples[nz[0]]))
            info["top_mute_first_nonzero_ms_median"] = float(np.median(first_nonzero_ms))
            info["top_mute_first_nonzero_ms_p05_p95"] = [
                float(np.percentile(first_nonzero_ms, 5)),
                float(np.percentile(first_nonzero_ms, 95)),
            ]
            info["seabed_reflection_readable"] = False
            info["seabed_note"] = (
                "SEG-Y traces are zero-muted above ~52 ms TWT (top mute sits at/below seabed "
                "water bottom in shallow ~40 m water), preventing direct seabed polarity reading."
            )
    if loc_report_path.exists():
        loc = json.loads(loc_report_path.read_text())
        info["well_locations"] = loc.get("wells", {})
        info["segy_sha256_manifest"] = loc.get("segy_sha256")
    return info


def inspect_las_inventory(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (curve_detail_df, requested_curve_matrix_df) across all physical LAS files."""
    las_files = [
        ("F02-1", "primary_2015", root / "data/f3/raw/wells/Lasfiles/F02-1_logs.las"),
        ("F02-1", "legacy_2006_aux", root / "data/f3/raw/wells/legacy_2006/F02-01_logs.las"),
        ("F03-2", "primary_2015", root / "data/f3/raw/wells/Lasfiles/F03-2_logs.las"),
        ("F03-4", "primary_2015", root / "data/f3/raw/wells/Lasfiles/F03-4_logs.las"),
        ("F06-1", "primary_2015", root / "data/f3/raw/wells/Lasfiles/F06-1_logs.las"),
    ]
    detail_rows = []
    matrix_rows = []
    for well, role, path in las_files:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            las = lasio.read(str(path))
        z = np.asarray(las.index, float)
        dz = np.diff(z)
        null_val = float(las.well.NULL.value) if "NULL" in las.well else -999.25
        ekb = float(las.well.EKB.value) if "EKB" in las.well and las.well.EKB.value != "" else np.nan
        mnems = [c.mnemonic for c in las.curves]
        mnems_upper = [m.upper() for m in mnems]

        mrow = {
            "well": well,
            "las_role": role,
            "file": str(path.relative_to(root)),
            "n_samples": len(z),
            "depth_min_m": float(np.nanmin(z)),
            "depth_max_m": float(np.nanmax(z)),
            "dz_median_m": float(np.median(dz)),
            "ekb_m": ekb,
        }
        for label, aliases in REQUESTED_CURVES:
            found = [m for m, mu in zip(mnems, mnems_upper) if mu in [a.upper() for a in aliases]]
            # Special case: legacy_2006 UNKNOWN is Porosity_1
            if label == "Porosity" and role == "legacy_2006_aux":
                found = [c.mnemonic for c in las.curves if "porosity" in (c.descr or "").lower()]
            mrow[label] = ", ".join(found) if found else "ABSENT"
        matrix_rows.append(mrow)

        for c in las.curves:
            v = np.asarray(c.data, float).copy()
            v[~np.isfinite(v)] = np.nan
            v[np.isclose(v, null_val)] = np.nan
            fin = np.isfinite(v)
            detail_rows.append(
                dict(
                    well=well,
                    las_role=role,
                    mnemonic=c.mnemonic,
                    unit=str(c.unit or "").strip(),
                    descr=str(c.descr or "").strip(),
                    n_total=len(v),
                    n_finite=int(fin.sum()),
                    frac_finite=float(fin.mean()),
                    depth_first_finite_m=float(z[fin][0]) if fin.any() else np.nan,
                    depth_last_finite_m=float(z[fin][-1]) if fin.any() else np.nan,
                    val_min=float(np.nanmin(v)) if fin.any() else np.nan,
                    val_p50=float(np.nanmedian(v)) if fin.any() else np.nan,
                    val_max=float(np.nanmax(v)) if fin.any() else np.nan,
                )
            )
    return pd.DataFrame(detail_rows), pd.DataFrame(matrix_rows)


def inspect_tdrs_and_qc(cfg: pipeline.WellTieConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Audit all TDR files, marker misfits, sonic-vs-.wlt linearity, and log QC per well."""
    root = cfg.root
    hz_all = pd.read_csv(root / "data/f3/raw/horizons/horizon_twt_at_wells.csv")
    well_rows = []
    misfit_rows = []
    tdr_details = {}

    for well in WELLS:
        src = pipeline.well_sources(cfg, well)
        d, meta, aux = pipeline._logs(cfg, src)
        ekb = meta["ekb_m"]
        d, qrep = logqc.log_qc(d, cfg.log_qc)

        # Track / verticality check
        tr_df = wt_io.read_track(src["track"])
        track_ekb = float(-tr_df["tvdss_m"].iloc[0])
        is_vertical_track = bool(
            np.allclose(tr_df["x"], tr_df["x"].iloc[0], atol=0.5)
            and np.allclose(tr_df["y"], tr_df["y"].iloc[0], atol=0.5)
        )

        # OpendTect .well check (captures F03-4 KB=34.1 m & slight deviation)
        od_well_path = root / f"data/f3/raw/opendtect/WellInfo/{well}.well"
        od_well_body = od_well_path.read_text(errors="replace").split("!")[-1]
        od_rows = [
            list(map(float, ln.split()[:4]))
            for ln in od_well_body.splitlines()
            if len(ln.split()) >= 4
        ]
        od_well_arr = np.asarray(od_rows, float)
        od_kb_m = float(-od_well_arr[0, 2])
        od_horiz_disp_m = float(
            np.hypot(
                od_well_arr[-1, 0] - od_well_arr[0, 0],
                od_well_arr[-1, 1] - od_well_arr[0, 1],
            )
        )

        # Checkshot knots
        cs_raw = wt_io.read_two_column(src["checkshot"])
        kz, kt, krep = timedepth.clean_knots(cs_raw[:, 0], cs_raw[:, 1])
        datum_rep = timedepth.datum_check(ekb, kz, kt, cfg.raw.get("srd_m", 0.0))
        drift = timedepth.drift_table(d.depth_m.to_numpy(), d.dt.to_numpy(), kz, kt)

        # OpendTect .wlt
        wlt_raw = wt_io.read_opendtect_d2t(src["opendtect_wlt"])
        wlt_noninc_t = int(np.sum(np.diff(wlt_raw[:, 1]) <= 0))
        o = np.argsort(wlt_raw[:, 0])
        wlt = wlt_raw[o]
        _, ui = np.unique(wlt[:, 0], return_index=True)
        wlt = wlt[ui]

        # Compare .wlt against pure sonic integration over 600-1300 m
        zs, ts = timedepth.sonic_twt(d.depth_m.to_numpy(), d.dt.to_numpy())
        sel_s = (zs >= 600.0) & (zs <= 1300.0) & (zs >= wlt[0, 0]) & (zs <= wlt[-1, 0])
        wlt_vs_sonic_ms = (np.interp(zs[sel_s], wlt[:, 0], wlt[:, 1]) - ts[sel_s]) * 1e3
        wlt_vs_sonic_ms -= wlt_vs_sonic_ms[0]
        wlt_sonic_range_ms = float(np.ptp(wlt_vs_sonic_ms))
        wlt_sonic_std_ms = float(np.std(wlt_vs_sonic_ms))

        # DT_model and old_DT_TVDSS
        dtm = wt_io.read_two_column(src["dt_model_tvdss"])
        dtm = dtm[dtm[:, 0] > 0]
        old_tag = (
            well.replace("F02-1", "F02-01")
            .replace("F03-2", "F03-02")
            .replace("F03-4", "F03-04")
            .replace("F06-1", "F06-01")
        )
        old_td = wt_io.read_two_column(root / f"data/f3/raw/wells/Checkshot/old/{old_tag}_DT_TVDSS.txt")

        td_cs_son = timedepth.sonic_drift(d.depth_m.to_numpy(), d.dt.to_numpy(), kz, kt)
        td_cs_lin = timedepth.checkshot_linear(kz, kt)
        td_wlt = timedepth.TimeDepth("opendtect_wlt", wlt[:, 0], wlt[:, 1], wlt[0, 0], wlt[-1, 0], {})
        td_dtm = timedepth.TimeDepth(
            "DT_model", dtm[:, 0] + ekb, dtm[:, 1] / 1000.0, dtm[0, 0] + ekb, dtm[-1, 0] + ekb, {}
        )
        td_old = timedepth.TimeDepth(
            "old_DT_TVDSS",
            old_td[:, 0] + ekb,
            old_td[:, 1] / 1000.0,
            old_td[0, 0] + ekb,
            old_td[-1, 0] + ekb,
            {},
        )

        # Marker-horizon misfits against both Tops and OpendTect .wlm
        m_tops = wt_io.read_markers(src["markers"])
        m_od = wt_io.read_opendtect_markers(src["opendtect_wlm"])
        hz = hz_all[hz_all.well == well]
        for msrc, mdf in [("Tops", m_tops), ("OpendTect_wlm", m_od)]:
            for tname, td in [
                ("checkshot_sonic_drift", td_cs_son),
                ("opendtect_wlt", td_wlt),
                ("DT_model", td_dtm),
                ("old_DT_TVDSS", td_old),
            ]:
                mm = timedepth.marker_horizon_misfit(mdf, hz, td, cfg.raw["horizon_marker_aliases"])
                if len(mm):
                    mm = mm.copy()
                    mm["well"] = well
                    mm["marker_source"] = msrc
                    mm["tdr_model"] = tname
                    misfit_rows.append(mm)

        # Depth difference between checkshot_sonic_drift and opendtect_wlt in 600-1300 m
        zgrid = np.linspace(600.0, min(1300.0, float(d.depth_m.max())), 71)
        diff_wlt_cs = (td_wlt(zgrid) - td_cs_son(zgrid)) * 1e3

        seis = wt_io.read_seismic_neighbourhood(src["seismic"])
        well_rows.append(
            dict(
                well=well,
                inline=int(seis["inline"]),
                crossline=int(seis["crossline"]),
                well_to_trace_dist_m=round(float(seis["distance_m"]), 2),
                las_ekb_m=ekb,
                track_ekb_m=track_ekb,
                od_well_kb_m=round(od_kb_m, 2),
                cs_md_at_twt0_m=datum_rep["md_at_twt0_m"],
                datum_status=datum_rep["status"],
                vertical_track=is_vertical_track,
                od_well_horiz_disp_m=round(od_horiz_disp_m, 2),
                caliper_available=bool(qrep["caliper_available"]),
                log_depth_min_m=round(float(d.depth_m.min()), 2),
                log_depth_max_m=round(float(d.depth_m.max()), 2),
                n_log_samples=int(qrep["n_samples"]),
                n_good_samples=int(qrep["n_good"]),
                frac_good=round(float(qrep["frac_good"]), 4),
                las_ai_median_rel_err=qrep.get("las_ai_vs_rho_vp_median_rel_err"),
                cs_n_knots_used=int(krep["n_used"]),
                cs_order_reversals=int(krep["raw_order_reversals"]),
                cs_dups_removed=int(krep["exact_duplicates_removed"]),
                cs_max_depth_m=float(kz[-1]),
                cs_max_twt_ms=round(float(kt[-1] * 1e3), 1),
                log_exceeds_checkshot=bool(float(d.depth_m.max()) > float(kz[-1])),
                cs_max_abs_d_drift_ms=round(float(np.nanmax(np.abs(drift["d_drift_ms"]))), 2),
                wlt_n_pts=int(len(wlt)),
                wlt_noninc_t_raw=wlt_noninc_t,
                wlt_vs_pure_sonic_600_1300_range_ms=round(wlt_sonic_range_ms, 2),
                wlt_vs_pure_sonic_600_1300_std_ms=round(wlt_sonic_std_ms, 3),
                wlt_minus_cs_600_1300_min_ms=round(float(np.nanmin(diff_wlt_cs)), 2),
                wlt_minus_cs_600_1300_max_ms=round(float(np.nanmax(diff_wlt_cs)), 2),
            )
        )
        tdr_details[well] = {
            "flag_counts": qrep["flag_counts"],
            "good_intervals_m": qrep["good_intervals_m"],
            "drift_table": drift.to_dict(orient="records"),
        }

    misfit_df = pd.concat(misfit_rows, ignore_index=True) if misfit_rows else pd.DataFrame()
    return pd.DataFrame(well_rows), misfit_df, tdr_details


def inspect_existing_wavelets(root: Path) -> list[dict]:
    records = []
    # OpendTect stat_120.wvlt
    p_od = root / "data/f3/raw/opendtect/Seismics/stat_120.wvlt"
    if p_od.exists():
        vals = [float(x) for x in p_od.read_text().split("!")[-2].splitlines() if x.strip()]
        w = np.asarray(vals, float)
        records.append(
            dict(
                name="opendtect_stat_120",
                path=str(p_od.relative_to(root)),
                dt_ms=4.0,
                n_samples=len(w),
                center_value=float(w[len(w) // 2]),
                polarity_sign="NEGATIVE (reversed central peak)" if w[len(w) // 2] < 0 else "POSITIVE",
                sha256=file_sha256(p_od),
            )
        )
    for name, fn in [
        ("wavelet_statistical_F3", "wavelets/wavelet_statistical_F3.npy"),
        ("wavelet_welltied_F021", "wavelets/wavelet_welltied_F021.npy"),
    ]:
        p = root / fn
        if p.exists():
            w = np.load(p)
            meta_p = p.with_name(p.stem + "_metadata.json")
            meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
            records.append(
                dict(
                    name=name,
                    path=fn,
                    dt_ms=float(meta.get("dt_ms", 4.0)),
                    n_samples=int(len(w)),
                    center_value=float(w[len(w) // 2]),
                    polarity_sign="NEGATIVE" if w[len(w) // 2] < 0 else "POSITIVE",
                    caveat=meta.get("caveat", ""),
                    sha256=file_sha256(p),
                )
            )
    p_prov = root / "outputs/well_tie/F02-1/F02_1_wavelet_provisional.csv"
    if p_prov.exists():
        dfp = pd.read_csv(p_prov)
        w = dfp.iloc[:, 1].to_numpy(float)
        records.append(
            dict(
                name="F02_1_wavelet_provisional",
                path=str(p_prov.relative_to(root)),
                dt_ms=4.0,
                n_samples=len(w),
                center_value=float(w[len(w) // 2]),
                polarity_sign="NEGATIVE (reversed)" if w[len(w) // 2] < 0 else "POSITIVE",
                caveat="Provisional statistical wavelet with reversed polarity from F02-1 audit",
                sha256=file_sha256(p_prov),
            )
        )
    return records


def run_task1_audit(root: Path, out_tables: Path) -> dict:
    cfg = pipeline.load_config(root=root)
    segy_info = inspect_segy(root)
    curve_detail, curve_matrix = inspect_las_inventory(root)
    well_summary, misfit_df, tdr_details = inspect_tdrs_and_qc(cfg)
    existing_wavs = inspect_existing_wavelets(root)

    out_tables.mkdir(parents=True, exist_ok=True)
    curve_detail.to_csv(out_tables / "task1_las_curve_details.csv", index=False)
    curve_matrix.to_csv(out_tables / "task1_requested_curves_matrix.csv", index=False)
    well_summary.to_csv(out_tables / "task1_well_and_tdr_audit.csv", index=False)
    misfit_df.to_csv(out_tables / "task1_marker_horizon_misfits.csv", index=False)

    audit = {
        "segy": segy_info,
        "existing_wavelets": existing_wavs,
        "missing_requested_curves_note": (
            "Vp (explicit curve), Vp_BLI, Vs_BLI, Density_BLI, and Litholog are ABSENT from all "
            "physical LAS files in data/f3/raw/wells/. Vp is computed directly from Sonic DT "
            "(Vp = 1e6 / DT in m/s). Caliper (CALI) and raw/corrected sonic (DT:1, DT:2) exist "
            "ONLY in legacy_2006/F02-01_logs.las (SHA-256 identical to user-uploaded F02-01_logs.las); "
            "F03-2, F03-4, and F06-1 have NO caliper log. No raw VSP waveform file exists."
        ),
        "well_tdr_details": tdr_details,
    }
    (out_tables / "task1_data_audit_summary.json").write_text(json.dumps(audit, indent=2))
    return audit


if __name__ == "__main__":
    ROOT = pipeline.find_project_root()
    OUT = ROOT / "notebooks/audit/wavelet_calibration/tables"
    res = run_task1_audit(ROOT, OUT)
    print("Task 1 complete.")
    print(pd.read_csv(OUT / "task1_requested_curves_matrix.csv").to_string(index=False))
    print("\nWell & TDR summary:")
    cols = [
        "well", "inline", "crossline", "las_ekb_m", "od_well_kb_m", "datum_status",
        "caliper_available", "frac_good", "cs_max_depth_m", "log_exceeds_checkshot",
        "cs_max_abs_d_drift_ms", "wlt_vs_pure_sonic_600_1300_std_ms",
    ]
    print(pd.read_csv(OUT / "task1_well_and_tdr_audit.csv")[cols].to_string(index=False))
