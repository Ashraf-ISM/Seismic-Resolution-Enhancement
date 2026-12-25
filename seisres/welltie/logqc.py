"""Log quality control, acoustic impedance and depth-domain reflectivity.

Policy: values are never edited or invented. Samples that fail a QC rule are
*excluded* from reflectivity; the exclusion reasons are kept per sample so the
effect of every rule can be reported.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def long_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    """True where ``mask`` is True inside a run of at least ``min_len`` consecutive samples."""
    mask = np.asarray(mask, bool)
    out = np.zeros_like(mask)
    d = np.diff(np.r_[0, mask.astype(int), 0])
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if b - a >= min_len:
            out[a:b] = True
    return out


def constant_fill(x: np.ndarray, min_len: int) -> np.ndarray:
    """Runs of >= ``min_len`` identical finite values (typical of gap filling)."""
    x = np.asarray(x, float)
    same = np.r_[False, (np.diff(x) == 0) & np.isfinite(x[1:])]
    # a run of k equal steps covers k+1 samples
    run = long_runs(same, max(min_len - 1, 1))
    return run | np.r_[run[1:], False]


def linear_fill(x: np.ndarray, min_len: int, tol: float) -> np.ndarray:
    """Runs of >= ``min_len`` samples whose second difference is below ``tol`` (straight-line interpolation)."""
    x = np.asarray(x, float)
    d2 = np.abs(np.diff(x, 2))
    flat = np.r_[False, (d2 < tol) & np.isfinite(d2), False]
    return long_runs(flat, min_len) & ~constant_fill(x, min_len)


def map_aux_curve(depth: np.ndarray, aux_depth: np.ndarray, aux_val: np.ndarray, max_dist: float) -> np.ndarray:
    """Nearest-sample transfer of an auxiliary curve (e.g. caliper) onto ``depth``; NaN if no sample within ``max_dist``."""
    ok = np.isfinite(aux_val) & np.isfinite(aux_depth)
    ad, av = aux_depth[ok], aux_val[ok]
    o = np.argsort(ad)
    ad, av = ad[o], av[o]
    k = np.clip(np.searchsorted(ad, depth), 1, len(ad) - 1)
    left_closer = np.abs(depth - ad[k - 1]) <= np.abs(ad[k] - depth)
    j = np.where(left_closer, k - 1, k)
    out = av[j].astype(float)
    out[np.abs(ad[j] - depth) > max_dist] = np.nan
    return out


def log_qc(df: pd.DataFrame, cfg) -> tuple[pd.DataFrame, dict]:
    """Add QC flag columns and the final ``good`` mask.

    Expects columns depth_m, rhob (kg/m3), dt (us/m); optional cali (in), ai (LAS impedance).
    ``cfg`` provides: fill_min_len_m, linear_tol_us_m, sonic_valid_top_m (optional),
    rhob_range, vp_range, bit_size_in, max_washout_in, caliper_peg_in.
    """
    d = df.copy()
    z = d.depth_m.to_numpy()
    step = float(np.median(np.diff(z)))
    n_fill = max(int(round(cfg.fill_min_len_m / step)), 3)
    rho, dt = d.rhob.to_numpy(), d.dt.to_numpy()
    d["vp"] = 1e6 / dt
    d["ai_calc"] = rho * d.vp
    d["flag_rhob_missing"] = ~np.isfinite(rho)
    d["flag_dt_missing"] = ~np.isfinite(dt)
    d["flag_dt_constant_fill"] = constant_fill(dt, n_fill)
    d["flag_dt_linear_fill"] = linear_fill(dt, n_fill, cfg.linear_tol_us_m)
    if cfg.sonic_valid_top_m is not None:  # documented external evidence (e.g. OpendTect sonic start)
        d["flag_dt_linear_fill"] |= z < cfg.sonic_valid_top_m
    d["flag_rhob_constant_fill"] = constant_fill(rho, n_fill)
    lo, hi = cfg.rhob_range
    d["flag_rhob_implausible"] = np.isfinite(rho) & ((rho < lo) | (rho > hi))
    vlo, vhi = cfg.vp_range
    d["flag_vp_implausible"] = np.isfinite(dt) & ((d.vp < vlo) | (d.vp > vhi))
    if "cali" in d and np.isfinite(d.cali).any():
        cal = d.cali.to_numpy()
        d["flag_washout"] = np.isfinite(cal) & ((cal - cfg.bit_size_in > cfg.max_washout_in) | (cal >= cfg.caliper_peg_in))
        d["flag_caliper_missing"] = ~np.isfinite(cal)
        caliper_available = True
    else:
        d["flag_washout"] = False
        d["flag_caliper_missing"] = True
        caliper_available = False
    excl = ["flag_rhob_missing", "flag_dt_missing", "flag_dt_constant_fill", "flag_dt_linear_fill",
            "flag_rhob_constant_fill", "flag_rhob_implausible", "flag_vp_implausible", "flag_washout"]
    if caliper_available and cfg.exclude_caliper_missing:
        excl.append("flag_caliper_missing")
    d["good"] = ~np.any(d[excl].to_numpy(bool), axis=1)
    rep = {"n_samples": int(len(d)), "depth_range_m": [float(z.min()), float(z.max())], "step_m": step,
           "caliper_available": caliper_available,
           "n_good": int(d.good.sum()), "frac_good": float(d.good.mean()),
           "flag_counts": {c: int(d[c].sum()) for c in excl + ["flag_caliper_missing"]}}
    if "ai" in d:
        m = np.isfinite(d.ai) & np.isfinite(d.ai_calc) & (d.ai_calc > 0)
        rel = np.abs(d.ai[m] / d.ai_calc[m] - 1.0)
        rep["las_ai_vs_rho_vp_max_rel_err"] = float(rel.max()) if m.any() else None
        rep["las_ai_vs_rho_vp_median_rel_err"] = float(rel.median()) if m.any() else None
    good_runs = intervals(z, d.good.to_numpy())
    rep["good_intervals_m"] = [(round(a, 2), round(b, 2)) for a, b in good_runs if b - a >= 2.0]
    return d, rep


def intervals(z: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    d = np.diff(np.r_[0, np.asarray(mask, int), 0])
    return [(float(z[a]), float(z[b - 1])) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def flag_intervals(d: pd.DataFrame, min_len_m: float = 1.0) -> pd.DataFrame:
    rows = []
    z = d.depth_m.to_numpy()
    for c in [c for c in d.columns if c.startswith("flag_")]:
        for a, b in intervals(z, d[c].to_numpy(bool)):
            if b - a >= min_len_m:
                rows.append(dict(flag=c, top_m=a, base_m=b, thickness_m=b - a))
    return pd.DataFrame(rows)


def reflectivity_depth(d: pd.DataFrame, use_mask: np.ndarray | None = None, max_gap_factor: float = 1.5):
    """Normal-incidence reflection coefficients between *adjacent* usable samples.

    R_i = (AI_{i+1} - AI_i) / (AI_{i+1} + AI_i), assigned to the midpoint depth. A coefficient is
    formed only when both samples are usable and their spacing is <= max_gap_factor * step,
    so no coefficient ever spans a gap.
    Returns (z_interface, rc, ok_interface) for every adjacent pair.
    """
    z = d.depth_m.to_numpy()
    ai = d.ai_calc.to_numpy()
    use = d.good.to_numpy(bool) if use_mask is None else np.asarray(use_mask, bool)
    use = use & np.isfinite(ai) & (ai > 0)
    step = np.median(np.diff(z))
    zi = 0.5 * (z[1:] + z[:-1])
    ok = use[1:] & use[:-1] & (np.diff(z) <= max_gap_factor * step)
    rc = np.full(len(zi), np.nan)
    rc[ok] = (ai[1:][ok] - ai[:-1][ok]) / (ai[1:][ok] + ai[:-1][ok])
    return zi, rc, ok
