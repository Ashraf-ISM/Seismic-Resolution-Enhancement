"""Time-depth relations.

Conventions
-----------
* Depth: measured depth below KB (MD, m). The F3 wells are vertical (track files), so MD = TVD below KB
  and TVDSS = MD - EKB.
* Time: two-way time (TWT, s) below the seismic reference datum (SRD). For F3, SRD = MSL (survey file),
  and the checkshot tables start at (MD = EKB, TWT = 0), i.e. their time zero is MSL, so no datum shift
  is needed. This is checked, not assumed (`datum_check`).

Methods
-------
checkshot_linear   piecewise-linear interpolation between checkshot knots (legacy; constant velocity
                   between knots, so fine-scale reflector timing inside an interval ignores the sonic).
sonic_drift        sonic-integrated TWT plus a drift correction that is linear in depth between knots
                   (standard checkshot calibration of the sonic): honours every knot exactly and keeps
                   the relative timing of reflectors from the sonic between knots.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def clean_knots(depth: np.ndarray, twt_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Sort knots by depth, drop *exact* duplicates, and refuse contradictory or non-monotonic data."""
    depth, twt_s = np.asarray(depth, float), np.asarray(twt_s, float)
    ok = np.isfinite(depth) & np.isfinite(twt_s)
    rep = {"n_raw": int(len(depth)), "n_nonfinite": int((~ok).sum()),
           "raw_order_reversals": int(np.sum(np.diff(depth[ok]) < 0))}
    depth, twt_s = depth[ok], twt_s[ok]
    o = np.lexsort((twt_s, depth))
    depth, twt_s = depth[o], twt_s[o]
    pairs = np.c_[depth, twt_s]
    _, ui = np.unique(pairs, axis=0, return_index=True)
    ui = np.sort(ui)
    rep["exact_duplicates_removed"] = int(len(depth) - len(ui))
    depth, twt_s = depth[ui], twt_s[ui]
    if np.any(np.diff(depth) == 0):
        raise ValueError("Checkshot has the same depth with different times; resolve in the raw file.")
    if np.any(np.diff(twt_s) <= 0):
        raise ValueError("Checkshot TWT is not strictly increasing with depth after sorting.")
    rep["n_used"] = int(len(depth))
    rep["depth_range_m"] = [float(depth.min()), float(depth.max())]
    return depth, twt_s, rep


def interval_velocity(depth: np.ndarray, twt_s: np.ndarray) -> np.ndarray:
    return 2.0 * np.diff(depth) / np.diff(twt_s)


def sonic_twt(z: np.ndarray, dt_us_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Relative TWT (s) by trapezoidal integration of slowness over finite DT samples.

    Returns (z_used, twt_rel) with twt_rel[0] = 0. NaN DT samples are skipped (the trapezoid then spans
    the gap with linearly interpolated slowness); report gaps separately.
    """
    ok = np.isfinite(dt_us_m) & np.isfinite(z)
    zs, s = z[ok], dt_us_m[ok] * 1e-6
    t = 2.0 * np.r_[0.0, np.cumsum(0.5 * (s[1:] + s[:-1]) * np.diff(zs))]
    return zs, t


class TimeDepth:
    """Callable depth (MD, m) -> TWT (s). NaN outside the supported depth range (no silent extrapolation)."""

    def __init__(self, method: str, z_nodes: np.ndarray, t_nodes: np.ndarray, zmin: float, zmax: float, info: dict):
        self.method, self.z, self.t, self.zmin, self.zmax, self.info = method, z_nodes, t_nodes, zmin, zmax, info

    def __call__(self, zq) -> np.ndarray:
        zq = np.asarray(zq, float)
        t = np.interp(zq, self.z, self.t)
        return np.where((zq >= self.zmin) & (zq <= self.zmax), t, np.nan)


def checkshot_linear(kz: np.ndarray, kt: np.ndarray) -> TimeDepth:
    return TimeDepth("checkshot_linear", kz, kt, kz[0], kz[-1], {"n_knots": int(len(kz))})


def sonic_drift(z_log: np.ndarray, dt_us_m: np.ndarray, kz: np.ndarray, kt: np.ndarray) -> TimeDepth:
    """Sonic-integrated TWT, drift-corrected to the knots (linear drift in depth between knots).

    Between the shallowest knot inside the log and the log top (and below the deepest knot) the drift is
    held constant at the nearest knot value; the extent of this extrapolation is reported.
    """
    zs, ts = sonic_twt(z_log, dt_us_m)
    inside = (kz >= zs[0]) & (kz <= zs[-1])
    if inside.sum() < 1:
        raise ValueError("No checkshot knot inside the sonic interval; cannot calibrate the sonic.")
    kzi, kti = kz[inside], kt[inside]
    drift = kti - np.interp(kzi, zs, ts)
    t = ts + np.interp(zs, kzi, drift)
    info = {"n_knots_inside_log": int(inside.sum()), "drift_at_knots_ms": (drift * 1e3).tolist(),
            "knot_depths_m": kzi.tolist(),
            "extrapolated_above_m": [float(zs[0]), float(kzi[0])] if zs[0] < kzi[0] else None,
            "extrapolated_below_m": [float(kzi[-1]), float(zs[-1])] if zs[-1] > kzi[-1] else None}
    return TimeDepth("sonic_drift", zs, t, zs[0], zs[-1], info)


def drift_table(z_log, dt_us_m, kz, kt) -> pd.DataFrame:
    """Checkshot minus sonic-integrated TWT at knots (sonic anchored at the shallowest knot inside the log).

    A smooth, monotonic drift of a few ms per 100 m is normal (sonic frequency dispersion, borehole effects);
    abrupt sign changes or tens of ms between neighbouring knots indicate a sonic or checkshot problem.
    """
    zs, ts = sonic_twt(z_log, dt_us_m)
    inside = (kz >= zs[0]) & (kz <= zs[-1])
    kzi, kti = kz[inside], kt[inside]
    son = np.interp(kzi, zs, ts)
    son = son - son[0] + kti[0]
    dr = (kti - son) * 1e3
    v_cs = np.r_[np.nan, interval_velocity(kzi, kti)]
    v_son = np.r_[np.nan, 2.0 * np.diff(kzi) / np.diff(son)]
    return pd.DataFrame({"md_m": kzi, "twt_checkshot_ms": kti * 1e3, "twt_sonic_ms": son * 1e3,
                         "drift_ms": dr, "d_drift_ms": np.r_[np.nan, np.diff(dr)],
                         "v_int_checkshot_m_s": v_cs, "v_int_sonic_m_s": v_son})


def datum_check(ekb_m: float | None, kz: np.ndarray, kt: np.ndarray, srd_m: float = 0.0, tol_m: float = 0.5) -> dict:
    """The knot with TWT = 0 should sit at MD = EKB + SRD elevation offset (MSL datum => MD = EKB)."""
    zero = kz[np.isclose(kt, 0.0)]
    res = {"ekb_m": ekb_m, "srd_m": srd_m, "md_at_twt0_m": float(zero[0]) if len(zero) else None}
    if ekb_m is None or not len(zero):
        res["status"] = "UNKNOWN"
        return res
    res["status"] = "CONSISTENT" if abs(zero[0] - (ekb_m - srd_m)) <= tol_m else "INCONSISTENT"
    return res


def marker_horizon_misfit(markers: pd.DataFrame, horizons: pd.DataFrame, td: TimeDepth, aliases: dict) -> pd.DataFrame:
    """Compare interpreted horizon TWT at the well with the TDR-predicted TWT of the equivalent marker depth.

    ``aliases`` maps horizon name -> marker name (equivalence is an interpretation, reported as such).
    """
    rows = []
    for hname, mname in aliases.items():
        h = horizons[horizons.horizon == hname]
        m = markers[markers.name.str.replace(" ", "").str.lower() == mname.replace(" ", "").lower()]
        if h.empty or m.empty or not np.isfinite(h.twt_idw_ms.iloc[0]):
            continue
        md = float(m.md_m.iloc[0])
        t_pred = float(td(md)) * 1e3
        rows.append(dict(horizon=hname, marker=mname, marker_md_m=md, horizon_twt_ms=float(h.twt_idw_ms.iloc[0]),
                         tdr_twt_ms=t_pred, misfit_ms=t_pred - float(h.twt_idw_ms.iloc[0])))
    return pd.DataFrame(rows)
