"""Input readers with explicit unit handling.

Nothing here edits values. Units are converted only when the unit string is
recognised; unknown units raise instead of being assumed.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

DENSITY_TO_KG_M3 = {"kg/m3": 1.0, "kg/m^3": 1.0, "g/cc": 1000.0, "g/cm3": 1000.0, "g/cm^3": 1000.0}
SONIC_TO_US_M = {"us/m": 1.0, "us/ft": 1.0 / 0.3048}
CALIPER_TO_IN = {"in": 1.0, "inch": 1.0, "mm": 1.0 / 25.4, "cm": 1.0 / 2.54}


def _unit_factor(unit: str, table: dict[str, float], what: str) -> float:
    key = unit.strip().lower().replace(" ", "")
    if key not in table:
        raise ValueError(f"Unrecognised {what} unit {unit!r}; add it explicitly (never assumed).")
    return table[key]


def read_las(path: str | Path, curves: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    """Read a LAS file and return ``depth_m`` plus the requested curves in SI-like units.

    ``curves`` maps an output name to a LAS mnemonic, e.g. ``{"rhob": "RHOB", "dt": "DT"}``.
    Output units: rhob kg/m3, dt and dt_* us/m, cali in, others unchanged.
    Null values (header NULL and non-finite) become NaN. Depth must be metres.
    """
    import lasio

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        las = lasio.read(str(path))
    idx_unit = (las.curves[0].unit or "").strip().upper()
    if idx_unit not in ("M", "METRE", "METER", "METERS", "METRES"):
        raise ValueError(f"{path}: depth unit {idx_unit!r} is not metres.")
    null = las.well.NULL.value if "NULL" in las.well else None
    out = pd.DataFrame({"depth_m": np.asarray(las.index, float)})
    units = {}
    mnems = [c.mnemonic for c in las.curves]
    for name, mnem in curves.items():
        if mnem not in mnems:
            continue
        c = las.curves[mnems.index(mnem)]
        v = np.asarray(c.data, float).copy()
        v[~np.isfinite(v)] = np.nan
        if null is not None:
            v[np.isclose(v, float(null))] = np.nan
        unit = (c.unit or "").strip()
        if name == "rhob":
            v *= _unit_factor(unit, DENSITY_TO_KG_M3, "density")
            unit = "kg/m3"
        elif name.startswith("dt"):
            v *= _unit_factor(unit, SONIC_TO_US_M, "sonic")
            unit = "us/m"
        elif name == "cali":
            v *= _unit_factor(unit, CALIPER_TO_IN, "caliper")
            unit = "in"
        out[name] = v
        units[name] = {"mnemonic": mnem, "unit_in_file": c.unit, "unit_out": unit, "descr": c.descr}
    meta = {"path": str(path), "units": units,
            "ekb_m": float(las.well.EKB.value) if "EKB" in las.well and las.well.EKB.value != "" else None,
            "well": str(las.well.WELL.value) if "WELL" in las.well else None,
            "loc": str(las.well.LOC.value) if "LOC" in las.well else None,
            "depth_step_header": float(las.well.STEP.value) if "STEP" in las.well else None}
    return out, meta


def read_two_column(path: str | Path) -> np.ndarray:
    """Read a whitespace-separated two-column numeric table (comments '#')."""
    rows = []
    for ln in Path(path).read_text(errors="replace").splitlines():
        ln = ln.split("#")[0].strip()
        if not ln:
            continue
        parts = ln.split()
        try:
            rows.append([float(parts[0]), float(parts[1])])
        except (ValueError, IndexError):
            continue
    return np.asarray(rows, float)


def read_track(path: str | Path) -> pd.DataFrame:
    """Well track rows: x, y, tvdss (m, positive down), md (m)."""
    a = np.asarray([list(map(float, ln.split()[:4])) for ln in Path(path).read_text().splitlines() if ln.strip()])
    return pd.DataFrame(a, columns=["x", "y", "tvdss_m", "md_m"])


def read_markers(path: str | Path) -> pd.DataFrame:
    rows = []
    for ln in Path(path).read_text(errors="replace").splitlines():
        ln = ln.replace("\r", "").strip()
        if not ln:
            continue
        parts = re.split(r"\t+|\s{2,}", ln, maxsplit=1)
        if len(parts) < 2:
            parts = ln.split(None, 1)
        try:
            rows.append((float(parts[0]), parts[1].strip()))
        except ValueError:
            continue
    return pd.DataFrame(rows, columns=["md_m", "name"])


def read_opendtect_d2t(path: str | Path) -> np.ndarray:
    """OpendTect depth-to-time model (.wlt / .csmdl): rows (MD m, TWT s) after the last '!' line."""
    body = Path(path).read_text(errors="replace").split("!")[-1]
    rows = []
    for ln in body.splitlines():
        p = ln.split()
        if len(p) >= 2:
            try:
                rows.append([float(p[0]), float(p[1])])
            except ValueError:
                pass
    return np.asarray(rows, float)


def read_opendtect_markers(path: str | Path) -> pd.DataFrame:
    txt = Path(path).read_text(errors="replace")
    names = dict(re.findall(r"^(\d+)\.Name:\s*(.+)$", txt, flags=re.M))
    depths = dict(re.findall(r"^(\d+)\.Depth along hole:\s*([\d.]+)", txt, flags=re.M))
    rows = [(float(depths[k]), names[k].strip()) for k in names if k in depths]
    return pd.DataFrame(rows, columns=["md_m", "name"]).sort_values("md_m").reset_index(drop=True)


def read_seismic_neighbourhood(path: str | Path) -> dict:
    with np.load(path) as s:
        d = {k: np.asarray(s[k]) for k in s.files}
    t = d["times_ms"].astype(float)
    if not np.all(np.diff(t) > 0) or not np.allclose(np.diff(t), np.diff(t)[0]):
        raise ValueError("Seismic time axis must be uniform and increasing.")
    traces = {k: d[k].astype(float) for k in d if k.startswith("trace_IL")}
    return dict(times_ms=t, dt_ms=float(np.diff(t)[0]), center=d["center_trace"].astype(float),
                inline=int(d["inline"]), crossline=int(d["crossline"]), traces=traces,
                distance_m=float(d.get("distance_m", np.nan)),
                inline_section=d.get("inline_section"), inline_section_crosslines=d.get("inline_section_crosslines"),
                crossline_section=d.get("crossline_section"), crossline_section_inlines=d.get("crossline_section_inlines"))


def parse_trace_key(key: str) -> tuple[int, int]:
    m = re.search(r"IL(-?\d+)\D*?XL(-?\d+)", key)
    if not m:
        raise ValueError(f"Cannot parse inline/crossline from {key!r}")
    return int(m.group(1)), int(m.group(2))
