"""Stage F3 well-tie inputs into the project: copy small raw well files and extract
seismic traces around each well from the SEG-Y volume.

Why this script exists
----------------------
The F3 raw data live outside the repository (external drive). The well-tie
notebook must run reproducibly from the repository, so this one-off staging
step

1. copies the *small* raw well files (LAS, checkshot/TD tables, sonic TD models,
   markers, well tracks) and the relevant OpendTect project metadata, byte for
   byte, into ``data/f3/raw/`` and records SHA-256 hashes and source paths;
2. reads the SEG-Y headers (textual, binary, trace), locates each well by its
   surface coordinate using the trace-header CDP coordinates (independently of
   any previously assumed inline/crossline), and extracts an (2R+1) x (2R+1)
   trace neighbourhood plus the inline and crossline sections through the well
   into ``data/f3/processed/well_seismic/``.

The SEG-Y file itself is NOT copied (≈700 MB). Raw files are only read.

Usage
-----
    python scripts/extract_f3_well_seismic.py \
        --f3-root "/media/<user>/<drive>/Seismic-data/F3_Demo_2023" \
        [--project-root .] [--radius 5] [--section-half-width 60]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import segyio

WELLS = ("F02-1", "F03-2", "F03-4", "F06-1")
RAW_WELL_SUBDIR = Path("Rawdata/Well_data/All_wells_RawData_extracted/All_wells_RawData")
SEGY_REL = Path("Rawdata/Seismic_data.sgy")


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def copy_raw(src: Path, dst: Path, manifest: list[dict], root: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and sha256(dst) == sha256(src):
        pass  # identical copy already present
    elif dst.exists():
        raise FileExistsError(f"{dst} exists and differs from {src}; refusing to overwrite.")
    else:
        shutil.copy2(src, dst)
    manifest.append({"source": str(src), "copy": str(dst.relative_to(root)), "bytes": src.stat().st_size,
                     "sha256": sha256(dst)})


def stage_well_files(f3_root: Path, project: Path) -> list[dict]:
    manifest: list[dict] = []
    raw_wells = f3_root / RAW_WELL_SUBDIR
    out = project / "data/f3/raw/wells"
    for sub in ("Checkshot", "Checkshot/old", "DT_model", "Lasfiles", "Tops", "Track"):
        d = raw_wells / sub
        for f in sorted(p for p in d.iterdir() if p.is_file()):
            copy_raw(f, out / sub / f.name, manifest, project)
    od = project / "data/f3/raw/opendtect"
    for well in WELLS:
        for ext in (".well", ".csmdl", ".wlt", ".wlm", ".tie"):
            f = f3_root / "WellInfo" / f"{well}{ext}"
            if f.exists():
                copy_raw(f, od / "WellInfo" / f.name, manifest, project)
    for rel in ("Seismics/stat_120.wvlt", ".survey"):
        f = f3_root / rel
        if f.exists():
            copy_raw(f, od / rel.replace(".survey", "survey.txt"), manifest, project)
    # Historic (pre-audit) intermediate products, kept read-only so the original notebook can be reproduced.
    legacy = project / "data/f3/processed/legacy"
    for sub in ("F02_1_calibration_diagnostics", "F02_1_synthetic_seismogram_wavelet_final"):
        d = f3_root / sub
        if d.is_dir():
            for f in sorted(p for p in d.iterdir() if p.is_file() and p.suffix in (".npz", ".json", ".csv")):
                copy_raw(f, legacy / sub / f.name, manifest, project)
    return manifest


def read_track(path: Path) -> np.ndarray:
    rows = [list(map(float, ln.split())) for ln in path.read_text().splitlines() if ln.strip()]
    return np.asarray(rows, float)  # x, y, tvdss, md


def segy_report(f) -> dict:
    raw = f.text[0]
    s = raw.decode("ascii", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
    th = "\n".join(s[i:i + 80] for i in range(0, len(s), 80))
    bh = {str(k): int(v) for k, v in f.bin.items()}
    h0 = f.header[0]
    return {
        "textual_header": th,
        "binary_header": bh,
        "n_traces": int(f.tracecount),
        "n_samples": int(len(f.samples)),
        "dt_us_binary": int(f.bin[segyio.BinField.Interval]),
        "format_code": int(f.bin[segyio.BinField.Format]),
        "samples_ms_first_last": [float(f.samples[0]), float(f.samples[-1])],
        "trace0_delay_recording_time_ms": int(h0[segyio.TraceField.DelayRecordingTime]),
        "trace0_coordinate_scalar": int(h0[segyio.TraceField.SourceGroupScalar]),
        "trace0_coordinate_units": int(h0[segyio.TraceField.CoordinateUnits]),
    }


def scaled(v: np.ndarray, scalar: np.ndarray) -> np.ndarray:
    s = scalar.astype(float)
    fac = np.where(s > 0, s, np.where(s < 0, -1.0 / np.where(s == 0, 1, s), 1.0))
    return v.astype(float) * fac


def extract(f3_root: Path, project: Path, radius: int, half_width: int) -> dict:
    segy_path = f3_root / SEGY_REL
    out_dir = project / "data/f3/processed/well_seismic"
    out_dir.mkdir(parents=True, exist_ok=True)
    track_dir = project / "data/f3/raw/wells/Track"
    with segyio.open(str(segy_path), "r", ignore_geometry=True) as f:
        rep = segy_report(f)
        il = f.attributes(segyio.TraceField.INLINE_3D)[:].astype(int)
        xl = f.attributes(segyio.TraceField.CROSSLINE_3D)[:].astype(int)
        sc = f.attributes(segyio.TraceField.SourceGroupScalar)[:]
        cx = scaled(f.attributes(segyio.TraceField.CDP_X)[:], sc)
        cy = scaled(f.attributes(segyio.TraceField.CDP_Y)[:], sc)
        delay = f.attributes(segyio.TraceField.DelayRecordingTime)[:]
        rep["delay_recording_time_unique_ms"] = sorted(map(int, np.unique(delay)))
        rep["coordinate_scalar_unique"] = sorted(map(int, np.unique(sc)))
        lut = {(a, b): i for i, (a, b) in enumerate(zip(il, xl))}
        if len(lut) != len(il):
            raise ValueError("Duplicate inline/crossline pairs in SEG-Y.")
        # least-squares affine IL/XL -> X/Y from the headers (independent check of the survey definition)
        A = np.column_stack([np.ones(len(il)), il, xl])
        coef_x, *_ = np.linalg.lstsq(A, cx, rcond=None)
        coef_y, *_ = np.linalg.lstsq(A, cy, rcond=None)
        rep["affine_from_headers"] = {"x": coef_x.tolist(), "y": coef_y.tolist(),
                                      "max_abs_residual_m": float(max(np.abs(A @ coef_x - cx).max(),
                                                                      np.abs(A @ coef_y - cy).max()))}
        samples = np.asarray(f.samples, float)
        wells = {}
        for well in WELLS:
            trk = read_track(track_dir / f"{well}.track")
            x0, y0 = trk[0, 0], trk[0, 1]
            vertical = bool(np.allclose(trk[:, 0], x0) and np.allclose(trk[:, 1], y0))
            d = np.hypot(cx - x0, cy - y0)
            k = int(np.argmin(d))
            il0, xl0 = int(il[k]), int(xl[k])
            # fractional bin position from the affine model
            M = np.array([[coef_x[1], coef_x[2]], [coef_y[1], coef_y[2]]])
            frac = np.linalg.solve(M, np.array([x0 - coef_x[0], y0 - coef_y[0]]))
            neigh, keys = {}, []
            for a in range(il0 - radius, il0 + radius + 1):
                for b in range(xl0 - radius, xl0 + radius + 1):
                    i = lut.get((a, b))
                    if i is not None:
                        neigh[f"trace_IL{a}_XL{b}"] = np.asarray(f.trace[i], np.float64)
                        keys.append((a, b))
            def section(fixed_il: int | None, fixed_xl: int | None):
                tr, pos = [], []
                rng = range(-half_width, half_width + 1)
                for o in rng:
                    a, b = (fixed_il, xl0 + o) if fixed_il is not None else (il0 + o, fixed_xl)
                    i = lut.get((a, b))
                    tr.append(np.asarray(f.trace[i], np.float64) if i is not None else np.full(len(samples), np.nan))
                    pos.append(b if fixed_il is not None else a)
                return np.array(tr).T, np.array(pos)
            il_sec, il_sec_xl = section(il0, None)
            xl_sec, xl_sec_il = section(None, xl0)
            np.savez_compressed(
                out_dir / f"{well.replace('-', '_')}_seismic_neighbourhood.npz",
                times_ms=samples, dt_ms=float(samples[1] - samples[0]),
                inline=il0, crossline=xl0, well_x=x0, well_y=y0,
                trace_x=cx[k], trace_y=cy[k], distance_m=float(d[k]),
                inline_section=il_sec, inline_section_crosslines=il_sec_xl,
                crossline_section=xl_sec, crossline_section_inlines=xl_sec_il,
                center_trace=neigh[f"trace_IL{il0}_XL{xl0}"], **neigh)
            wells[well] = {"x": x0, "y": y0, "vertical_track": vertical, "nearest_inline": il0,
                           "nearest_crossline": xl0, "fractional_inline_crossline": frac.tolist(),
                           "distance_to_trace_m": float(d[k]), "n_neighbourhood_traces": len(keys)}
    rep["wells"] = wells
    rep["segy_path"] = str(segy_path)
    rep["segy_bytes"] = segy_path.stat().st_size
    rep["segy_sha256"] = sha256(segy_path)
    rep["created_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    (out_dir / "segy_and_well_location_report.json").write_text(json.dumps(rep, indent=2))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--f3-root", required=True, type=Path)
    ap.add_argument("--project-root", default=Path("."), type=Path)
    ap.add_argument("--radius", type=int, default=5)
    ap.add_argument("--section-half-width", type=int, default=60)
    a = ap.parse_args()
    project = a.project_root.resolve()
    manifest = stage_well_files(a.f3_root, project)
    rep = extract(a.f3_root, project, a.radius, a.section_half_width)
    man_path = project / "data/f3/raw/RAW_DATA_MANIFEST.json"
    man_path.write_text(json.dumps({"created_utc": rep["created_utc"], "f3_root": str(a.f3_root),
                                    "files": manifest,
                                    "segy": {"path": rep["segy_path"], "bytes": rep["segy_bytes"],
                                             "sha256": rep["segy_sha256"], "copied": False}}, indent=2))
    print(json.dumps({k: rep[k] for k in ("n_traces", "n_samples", "dt_us_binary", "format_code",
                                          "samples_ms_first_last", "delay_recording_time_unique_ms",
                                          "coordinate_scalar_unique", "affine_from_headers", "wells")}, indent=2))
    print("Staged", len(manifest), "raw files ->", man_path)


if __name__ == "__main__":
    main()
