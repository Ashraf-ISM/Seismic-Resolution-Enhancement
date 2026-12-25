"""Tests for seisres.welltie (seismic-well tie and wavelet calibration). CPU only, synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.signal import fftconvolve

from seisres.welltie import logqc, reflectivity, tie, timedepth, wavelet


# --------------------------------------------------------------------------- log QC / reflectivity
class _Q:
    fill_min_len_m = 3.0
    linear_tol_us_m = 0.05
    rhob_range = (1600.0, 3000.0)
    vp_range = (1400.0, 7000.0)
    bit_size_in = 12.25
    max_washout_in = 2.0
    caliper_peg_in = 16.0
    exclude_caliper_missing = False
    sonic_valid_top_m = None


def _logs(n=400, step=0.15, seed=0):
    rng = np.random.default_rng(seed)
    z = 500.0 + step * np.arange(n)
    dt = 450.0 + 20 * rng.standard_normal(n)
    rho = 2100.0 + 50 * rng.standard_normal(n)
    return pd.DataFrame({"depth_m": z, "rhob": rho, "dt": dt, "cali": np.full(n, 12.5)})


def test_reflection_coefficient_formula_and_no_gap_spanning():
    d = _logs()
    d.loc[100:105, "rhob"] = np.nan
    q, _ = logqc.log_qc(d, _Q)
    zi, rc, ok = logqc.reflectivity_depth(q)
    ai = q.ai_calc.to_numpy()
    k = 10
    assert np.isclose(rc[k], (ai[k + 1] - ai[k]) / (ai[k + 1] + ai[k]))
    assert np.isclose(zi[k], 0.5 * (q.depth_m[k] + q.depth_m[k + 1]))
    assert not ok[99:106].any()            # no coefficient touches the gap
    assert ok[110]


def test_fill_and_washout_flags():
    d = _logs()
    d.loc[50:89, "dt"] = 480.0                                  # 6 m constant fill
    d.loc[200:260, "dt"] = np.linspace(400, 410, 61)            # straight-line fill
    d.loc[300:320, "cali"] = 16.1                               # pegged caliper
    d.loc[330:335, "rhob"] = 1450.0                             # implausible density
    q, rep = logqc.log_qc(d, _Q)
    assert q.flag_dt_constant_fill[50:90].all() and not q.flag_dt_constant_fill[:49].any()
    assert q.flag_dt_linear_fill[205:255].all()
    assert q.flag_washout[300:321].all()
    assert q.flag_rhob_implausible[330:336].all()
    assert not q.good[300:321].any() and q.good[150]
    assert rep["caliper_available"]


# --------------------------------------------------------------------------- time-depth
def test_clean_knots_sorting_duplicates_and_contradictions():
    z, t, rep = timedepth.clean_knots([30, 600, 500, 500, 700], [0, 0.6, 0.5, 0.5, 0.7])
    assert np.all(np.diff(z) > 0) and rep["exact_duplicates_removed"] == 1 and rep["raw_order_reversals"] == 1
    with pytest.raises(ValueError):
        timedepth.clean_knots([30, 500, 500], [0, 0.5, 0.51])


def test_sonic_drift_honours_knots_and_constant_velocity():
    z = np.arange(300.0, 1200.0, 0.15)
    v = 2000.0
    dt = np.full(len(z), 1e6 / v)
    kz = np.array([30.0, 400.0, 800.0, 1100.0])
    kt = 2 * (kz - 30.0) / v + np.array([0, 0.004, -0.002, 0.006])   # knots with some "drift"
    td = timedepth.sonic_drift(z, dt, kz, kt)
    assert np.allclose(td(kz[1:]), kt[1:], atol=1e-9)
    # between knots the relative timing follows the sonic (constant v) plus a linear drift
    assert np.isnan(td(np.array([100.0, 1300.0]))).all()
    lin = timedepth.checkshot_linear(kz, kt)
    assert np.allclose(lin(kz), kt) and np.isnan(lin(np.array([20.0, 1200.0]))).all()


def test_datum_check():
    assert timedepth.datum_check(30.0, np.array([30.0, 500.0]), np.array([0.0, 0.5]))["status"] == "CONSISTENT"
    assert timedepth.datum_check(30.0, np.array([34.1, 500.0]), np.array([0.0, 0.5]))["status"] == "INCONSISTENT"


# --------------------------------------------------------------------------- reflectivity on the grid
def test_sinc_resampling_preserves_subsample_timing():
    rng = np.random.default_rng(1)
    t_if = np.sort(rng.uniform(100, 900, 3000))         # dense, irregular interface times (ms)
    rc = 0.02 * rng.standard_normal(len(t_if))
    ok = np.ones(len(t_if), bool)
    grid = np.arange(0, 1000, 4.0)
    w = wavelet.ricker(45.0, 4.0, 41)
    exact = reflectivity.exact_synthetic(t_if, rc, grid, w, 4.0)
    errs = {}
    for m in ("sinc", "bin_sum"):
        r, valid, _ = reflectivity.to_seismic_grid(t_if, rc, ok, grid, 0.9, method=m)
        s = fftconvolve(np.where(valid, r, 0), w, "same")
        sup = tie.support(valid, len(w))
        errs[m] = np.linalg.norm(s[sup] - exact[sup]) / np.linalg.norm(exact[sup])
    assert errs["sinc"] < 0.02
    assert errs["bin_sum"] > 5 * errs["sinc"]


def test_grid_validity_respects_coverage():
    t_if = np.arange(100, 300, 0.2)
    rc = np.full(len(t_if), 0.01)
    ok = np.ones(len(t_if), bool)
    ok[(t_if > 200) & (t_if < 220)] = False
    _, valid, _ = reflectivity.to_seismic_grid(t_if, rc, ok, np.arange(0, 400, 4.0), 0.9, method="bin_sum")
    g = np.arange(0, 400, 4.0)
    assert not valid[(g > 204) & (g < 216)].any() and valid[(g > 120) & (g < 180)].all()


# --------------------------------------------------------------------------- estimation
def test_design_matrix_equals_convolution():
    rng = np.random.default_rng(2)
    r = rng.standard_normal(200)
    w = rng.standard_normal(31)
    assert np.allclose(tie.design(r, 15) @ w, fftconvolve(r, w, "same"))


def test_least_squares_recovers_wavelet():
    rng = np.random.default_rng(3)
    r = rng.standard_normal(600) * 0.02
    w = wavelet.ricker(30.0, 4.0, 31)
    y = fftconvolve(r, w, "same")
    X = tie.design(r, 15)
    rows = tie.support(np.ones(600, bool), 31)
    est = tie.fit_wavelet(X, y, rows, 1e-8, 1e-8)
    assert np.corrcoef(est, w)[0, 1] > 0.999


def test_nested_cv_oof_is_out_of_fold():
    rng = np.random.default_rng(4)
    n = 500
    r = rng.standard_normal(n) * 0.02
    w = wavelet.ricker(30.0, 4.0, 21)
    obs = fftconvolve(r, w, "same") + 0.002 * rng.standard_normal(n)
    valid = np.ones(n, bool)
    grid = [(21, 1e-2, 1e-1), (21, 1.0, 1.0)]
    a = tie.nested_cv(r, valid, obs, grid, n_outer=5, n_inner=4)
    common = tie.support(valid, 21)
    blocks = tie.contiguous_blocks(common, 5)
    obs2 = obs.copy()
    obs2[blocks[2]] += 5.0 * rng.standard_normal(blocks[2].sum())   # corrupt one validation block's targets
    b = tie.nested_cv(r, valid, obs2, grid, n_outer=5, n_inner=4)
    assert np.allclose(a["oof"][blocks[2]], b["oof"][blocks[2]])     # its own predictions cannot see them
    assert a["pooled"] > 0.9


def test_scan_finds_reversed_polarity_and_is_significant():
    rng = np.random.default_rng(5)
    n = 400
    r = rng.standard_normal(n) * 0.02
    w = wavelet.ricker(30.0, 4.0, 31)
    obs = fftconvolve(r, wavelet.rotate(w, 180.0), "same") + 0.003 * rng.standard_normal(n)
    M = tie.energy_support(np.ones(n, bool), w, 0.0)
    sc = tie.phase_shift_scan(w, r, M, obs, np.arange(-180, 180, 15), np.arange(-5, 6), 300, 200, 31, 31, rng)
    assert abs(abs(sc["best_phase_deg"]) - 180) <= 15 and sc["best_shift_samples"] == 0
    assert sc["p_familywise"] <= 0.05 and sc["corr_zero_phase_zero_shift"] < -0.8
    assert tie.polarity_verdict(sc).startswith("REVERSED")


def test_scan_on_noise_is_not_significant():
    rng = np.random.default_rng(6)
    n = 300
    r = rng.standard_normal(n) * 0.02
    obs = fftconvolve(rng.standard_normal(n), wavelet.ricker(30.0, 4.0, 31), "same")
    w = wavelet.ricker(30.0, 4.0, 31)
    M = tie.energy_support(np.ones(n, bool), w, 0.0)
    sc = tie.phase_shift_scan(w, r, M, obs, np.arange(-180, 180, 15), np.arange(-10, 11), 500, 50, 31, 31, rng)
    assert sc["p_familywise"] > 0.05


def test_admissible_shifts_exact_enumeration():
    ks = tie.admissible_shifts(100, 30, 1000, np.random.default_rng(0))
    assert ks.min() == 30 and ks.max() == 70 and len(ks) == 41 and len(np.unique(ks)) == 41


def test_rotation_convention():
    w = wavelet.ricker(30.0, 4.0, 41)
    assert np.allclose(wavelet.rotate(w, 180.0), -w, atol=1e-6)
    assert np.allclose(wavelet.rotate(w, 0.0), w, atol=1e-9)
