"""Wavelet estimation and statistical validation of a well tie.

Model: s(t) = (w * r)(t) + n(t), r = well reflectivity on the seismic grid.

Two complementary estimators are provided.

1. ``phase_shift_scan`` - a *low-dimensional* tie: a fixed zero-phase wavelet (statistical, from the
   seismic spectrum) is rotated through constant phases and shifted in time. Because the maximum over
   the scan is itself selected from many trials, significance is assessed with a *scan-aware* null:
   the observed trace is circularly shifted and the **maximum |r| over the whole scan** is recomputed
   (family-wise p-value). The best phase/shift is a diagnostic, not a setting to adopt blindly.
2. ``nested_cv`` - a *data-driven* penalised least-squares wavelet (Wiener-type) with purged, blocked
   cross-validation. Hyper-parameters are selected *inside* each outer training set (nested CV), so the
   pooled out-of-fold (OOF) score is not inflated by selection on the same data.

All correlation statistics respect autocorrelation: block bootstrap with a documented block length and a
circular-shift null with a minimum shift of one wavelet length.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.signal import coherence, fftconvolve, welch

from seisres.welltie.wavelet import rotate


# --------------------------------------------------------------------------- basics
def support(valid: np.ndarray, length: int) -> np.ndarray:
    """Samples whose whole length-``length`` window lies on valid reflectivity."""
    return binary_erosion(np.asarray(valid, bool), structure=np.ones(length, bool), border_value=0)


def energy_support(valid: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    """Samples where at most ``eps`` of the (known) wavelet energy falls on invalid reflectivity.

    For a fixed wavelet this bounds the part of the synthetic that is missing because of log gaps
    (assuming similar reflectivity variance inside and outside the gaps). eps = 0 is full support.
    """
    e = np.asarray(w, float) ** 2
    e = e / e.sum()
    bad = np.convolve((~np.asarray(valid, bool)).astype(float), e[::-1], mode="same")
    return np.asarray(valid, bool) & (bad <= eps + 1e-12)


def synth(r0: np.ndarray, w: np.ndarray) -> np.ndarray:
    return fftconvolve(r0, w, mode="same")


def ncorr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if mask is not None:
        m &= np.asarray(mask, bool)
    if m.sum() < 10:
        return np.nan
    x, y = a[m] - a[m].mean(), b[m] - b[m].mean()
    den = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / den) if den > 0 else np.nan


def shift_series(x: np.ndarray, lag: int) -> np.ndarray:
    """Positive lag moves the series to later time."""
    out = np.full(len(x), np.nan)
    if lag > 0:
        out[lag:] = x[:-lag]
    elif lag < 0:
        out[:lag] = x[-lag:]
    else:
        out[:] = x
    return out


def design(r0: np.ndarray, half: int) -> np.ndarray:
    """X[t, j] = r0[t - lag_j], lag_j = -half..half, so X @ w == fftconvolve(r0, w, 'same') for odd len(w)."""
    n = len(r0)
    X = np.zeros((n, 2 * half + 1))
    for j, lag in enumerate(range(-half, half + 1)):
        if lag > 0:
            X[lag:, j] = r0[:n - lag]
        elif lag < 0:
            X[:n + lag, j] = r0[-lag:]
        else:
            X[:, j] = r0
    return X


def fit_wavelet(X: np.ndarray, y: np.ndarray, rows: np.ndarray, ridge: float, smooth: float) -> np.ndarray:
    """Penalised least squares; penalties are relative to the Gram-matrix scale (trace(G)/L).

    ridge  - edge-weighted L2 (tails pulled to zero, centre lightly penalised)
    smooth - second-difference roughness (acts as a low-pass on the wavelet; large values *impose*
             a low dominant frequency, so the selected value must be reported with the spectrum).
    """
    m = np.asarray(rows, bool) & np.isfinite(y)
    L = X.shape[1]
    if m.sum() < max(30, 2 * L):
        raise RuntimeError(f"Too few training rows ({int(m.sum())}) for a {L}-sample wavelet.")
    Xt, yt = X[m], y[m]
    G, b = Xt.T @ Xt, Xt.T @ yt
    sc = np.trace(G) / L
    lags = np.arange(L) - L // 2
    edge = 1.0 + 4.0 * (np.abs(lags) / max(L // 2, 1)) ** 2
    D2 = np.diff(np.eye(L), n=2, axis=0)
    return np.linalg.solve(G + sc * (ridge * np.diag(edge) + smooth * (D2.T @ D2) / 16.0), b)


def contiguous_blocks(mask: np.ndarray, k: int) -> list[np.ndarray]:
    idx = np.flatnonzero(mask)
    out = []
    for ch in np.array_split(idx, k):
        v = np.zeros(len(mask), bool)
        v[ch] = True
        out.append(v)
    return out


# --------------------------------------------------------------------------- cross-validation
def cv_run(r0, valid, obs, L, ridge, smooth, train_mask, val_blocks, purge_factor=1.0):
    """Blocked CV: each validation block is predicted by a wavelet fitted on ``train_mask`` minus a purge
    buffer of ``purge_factor * L//2`` samples on each side of the block."""
    h = L // 2
    X = design(r0, h)
    sup = support(valid, L) & np.isfinite(obs)
    pw = int(round(h * purge_factor))
    oof = np.full(len(obs), np.nan)
    fold_r, wavs = [], []
    for v in val_blocks:
        v = v & sup
        if v.sum() < 10:
            continue
        purge = binary_dilation(v, structure=np.ones(2 * pw + 1, bool))
        try:
            w = fit_wavelet(X, obs, sup & train_mask & ~purge, ridge, smooth)
        except RuntimeError:
            return None
        s = X @ w
        oof[v] = s[v]
        fold_r.append(ncorr(obs, s, v))
        wavs.append(w)
    if len(fold_r) < 2:
        return None
    fold_r = np.array(fold_r)
    return dict(oof=oof, fold_r=fold_r, mean=float(np.nanmean(fold_r)),
                se=float(np.nanstd(fold_r, ddof=1) / np.sqrt(len(fold_r))), wavelets=np.array(wavs))


def grid_search(r0, valid, obs, grid, train_mask, val_blocks, purge_factor=1.0) -> pd.DataFrame:
    rows = []
    for L, ridge, sm in grid:
        res = cv_run(r0, valid, obs, L, ridge, sm, train_mask, val_blocks, purge_factor)
        rows.append(dict(length=L, ridge=ridge, smooth=sm,
                         mean_fold_corr=np.nan if res is None else res["mean"],
                         se_fold_corr=np.nan if res is None else res["se"],
                         pooled_corr=np.nan if res is None else ncorr(obs, res["oof"])))
    return pd.DataFrame(rows)


def select_one_se(df: pd.DataFrame):
    ok = df.dropna(subset=["mean_fold_corr"])
    if ok.empty:
        return None, None
    best = ok.loc[ok.mean_fold_corr.idxmax()]
    cand = ok[ok.mean_fold_corr >= best.mean_fold_corr - best.se_fold_corr]
    cand = cand.sort_values(["length", "ridge", "smooth"], ascending=[True, False, False])
    return cand.iloc[0], best


def nested_cv(r0, valid, obs, grid, n_outer=6, n_inner=5, purge_factor=1.0) -> dict | None:
    """Nested, purged, blocked CV. Returns pooled OOF and the per-fold selected settings."""
    Lmax = max(g[0] for g in grid)
    common = support(valid, Lmax) & np.isfinite(obs)
    outer = contiguous_blocks(common, n_outer)
    hmax = int(round(Lmax // 2 * purge_factor))
    oof = np.full(len(obs), np.nan)
    rows, wavs = [], []
    for k, v in enumerate(outer):
        trainm = common & ~binary_dilation(v, structure=np.ones(2 * hmax + 1, bool))
        inner = contiguous_blocks(trainm, n_inner)
        g = grid_search(r0, valid, obs, grid, trainm, inner, purge_factor)
        sel, _ = select_one_se(g)
        if sel is None:
            return None
        L, ridge, sm = int(sel.length), float(sel.ridge), float(sel.smooth)
        X = design(r0, L // 2)
        sup = support(valid, L) & np.isfinite(obs)
        try:
            w = fit_wavelet(X, obs, sup & trainm, ridge, sm)
        except RuntimeError:
            return None
        s = X @ w
        oof[v] = s[v]
        rows.append(dict(fold=k + 1, n_val=int(v.sum()), n_train=int((sup & trainm).sum()), length=L, ridge=ridge,
                         smooth=sm, inner_mean_corr=float(sel.mean_fold_corr), outer_corr=ncorr(obs, s, v)))
        wavs.append((L, w))
    folds = pd.DataFrame(rows)
    return dict(oof=oof, pooled=ncorr(obs, oof), folds=folds, wavelets=wavs, n_scored=int(np.isfinite(oof).sum()))


# --------------------------------------------------------------------------- uncertainty / significance
def acf(x: np.ndarray, nlags: int) -> np.ndarray:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)] - np.nanmean(x)
    full = np.correlate(x, x, "full")[len(x) - 1:]
    return full[:nlags + 1] / full[0]


def effective_n(a: np.ndarray, b: np.ndarray) -> float:
    """Bartlett-type effective sample size for the correlation of two autocorrelated series."""
    n = len(a)
    K = max(2, n // 4)
    ra, rb = acf(a, K)[1:], acf(b, K)[1:]
    return float(np.clip(n / (1.0 + 2.0 * np.sum(ra * rb)), 3.0, n))


def block_bootstrap_corr(a, b, mask, block, n_boot, rng):
    idx = np.flatnonzero(np.asarray(mask, bool) & np.isfinite(a) & np.isfinite(b))
    x, y, n = a[idx], b[idx], len(idx)
    block = int(np.clip(block, 2, max(2, n // 2)))
    nb = int(np.ceil(n / block))
    vals = np.empty(n_boot)
    for i in range(n_boot):
        st = rng.integers(0, n - block + 1, size=nb)
        ii = (st[:, None] + np.arange(block)[None, :]).ravel()[:n]
        vals[i] = np.corrcoef(x[ii], y[ii])[0, 1]
    return tuple(np.nanpercentile(vals, [2.5, 97.5])), vals


def admissible_shifts(n: int, min_shift: int, n_max: int, rng) -> np.ndarray:
    """Circular shifts k with min_shift <= k <= n - min_shift. All of them are used when there are at most
    ``n_max`` (exact test); otherwise ``n_max`` are drawn without replacement. Drawing *with* replacement
    from a small set (as the legacy code did) makes p-values look smaller than the null allows."""
    ks = np.arange(min_shift, n - min_shift + 1)
    if len(ks) > n_max:
        ks = rng.choice(ks, size=n_max, replace=False)
    return ks


def circular_null(obs, syn, mask, n_perm, min_shift, rng):
    """Two-sided p-value of corr(obs, syn) against circular shifts of obs within the scored samples."""
    idx = np.flatnonzero(np.asarray(mask, bool) & np.isfinite(obs) & np.isfinite(syn))
    x = obs[idx] - obs[idx].mean()
    y = syn[idx] - syn[idx].mean()
    x /= np.linalg.norm(x)
    y /= np.linalg.norm(y)
    n = len(idx)
    c0 = float(x @ y)
    if n <= 2 * min_shift + 1:
        return np.nan, np.array([]), c0
    ks = admissible_shifts(n, min_shift, n_perm, rng)
    nulls = np.array([np.roll(x, k) @ y for k in ks])
    return float((1 + np.sum(np.abs(nulls) >= abs(c0))) / (1 + len(ks))), nulls, c0


def residual_stats(obs, pred, mask) -> dict:
    m = np.asarray(mask, bool) & np.isfinite(obs) & np.isfinite(pred)
    o, s = obs[m], pred[m]
    res = o - s
    return dict(n=int(m.sum()), corr=ncorr(obs, pred, m),
                amp_ratio_ls=float(o @ s / (s @ s)) if (s @ s) > 0 else np.nan,
                rmse=float(np.sqrt(np.mean(res ** 2))), nrms=float(np.sqrt(np.mean(res ** 2)) / np.std(o)),
                r2=float(1 - np.sum(res ** 2) / np.sum((o - o.mean()) ** 2)))


# --------------------------------------------------------------------------- scans
def phase_shift_scan(w0, r0, M, obs, phases, shifts, n_perm, n_boot, block, min_shift, rng) -> dict:
    """Constant-phase x bulk-shift scan of a fixed wavelet with family-wise (scan-max) null and bootstrap.

    ``M`` marks samples where the synthetic is trustworthy (see ``energy_support``). A positive shift moves
    the synthetic to later time; it is applied by reading the observed trace at t + shift, so the set of
    synthetic samples (and hence n) is the same for every shift.
    """
    M = np.asarray(M, bool) & np.isfinite(obs)
    smax = int(np.max(np.abs(shifts)))
    idx0 = np.flatnonzero(M)
    # every shifted read obs[t + s] must exist
    keep = np.array([np.all(np.isfinite(obs[np.clip(i + np.asarray(shifts), 0, len(obs) - 1)]))
                     and (i - smax >= 0) and (i + smax < len(obs)) for i in idx0], bool)
    idx = idx0[keep]
    n = len(idx)
    out = dict(phases=np.asarray(phases), shifts=np.asarray(shifts), n=n)
    if n < 30:
        out.update(grid=np.full((len(phases), len(shifts)), np.nan), p_familywise=np.nan, insufficient=True)
        return out
    S = np.asarray([synth(r0, rotate(w0, ph))[idx] for ph in phases])          # (P, n)
    S = S - S.mean(1, keepdims=True)
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    Y = np.asarray([obs[idx + int(sh)] for sh in shifts])                       # (Sh, n)
    Y = Y - Y.mean(1, keepdims=True)
    Y /= np.linalg.norm(Y, axis=1, keepdims=True)
    grid = S @ Y.T                                                              # (P, Sh)
    i, j = np.unravel_index(np.argmax(np.abs(grid)), grid.shape)
    i0, j0 = int(np.argmin(np.abs(np.asarray(phases)))), int(np.argmin(np.abs(np.asarray(shifts))))
    # family-wise null: circularly shift the observed samples, recompute max |r| over the whole scan;
    # the same shifts give the null of the single pre-specified hypothesis (0 deg, 0 shift)
    ks = admissible_shifts(n, min_shift, n_perm, rng) if n_perm > 0 else np.array([], int)
    null_max, null_00 = [], []
    for k in ks:
        gk = S @ np.roll(Y, k, axis=1).T
        null_max.append(np.max(np.abs(gk)))
        null_00.append(gk[i0, j0])
    null_max, null_00 = np.array(null_max), np.array(null_00)
    p_fw = float((1 + np.sum(null_max >= abs(grid[i, j]))) / (1 + len(ks))) if len(ks) else np.nan
    p_00 = float((1 + np.sum(np.abs(null_00) >= abs(grid[i0, j0]))) / (1 + len(ks))) if len(ks) else np.nan
    p_min = 1.0 / (1 + len(ks)) if len(ks) else np.nan
    # block bootstrap of the arg-max (stability of the selected phase / shift)
    block = int(np.clip(block, 2, max(2, n // 2)))
    nb = int(np.ceil(n / block))
    bp, bs, bc, b00 = [], [], [], []
    for _ in range(n_boot):
        st = rng.integers(0, n - block + 1, size=nb)
        ii = (st[:, None] + np.arange(block)[None, :]).ravel()[:n]
        Sb = S[:, ii] - S[:, ii].mean(1, keepdims=True)
        Yb = Y[:, ii] - Y[:, ii].mean(1, keepdims=True)
        gb = (Sb @ Yb.T) / (np.linalg.norm(Sb, axis=1)[:, None] * np.linalg.norm(Yb, axis=1)[None, :] + 1e-30)
        ib, jb = np.unravel_index(np.argmax(np.abs(gb)), gb.shape)
        # report as a positive correlation: a negative max is the same tie rotated by 180 deg
        ph_b = phases[ib] + (180 if gb[ib, jb] < 0 else 0)
        bp.append((ph_b + 180) % 360 - 180)
        bs.append(shifts[jb])
        bc.append(abs(gb[ib, jb]))
        b00.append(gb[i0, j0])
    best_phase = phases[i] + (180 if grid[i, j] < 0 else 0)
    best_phase = (best_phase + 180) % 360 - 180
    bp = np.array(bp)
    frac_rev = float(np.mean(np.abs(bp) > 90)) if len(bp) else np.nan
    b00 = np.array(b00)
    mask = np.zeros(len(obs), bool)
    mask[idx] = True
    out.update(grid=grid, best_phase_deg=float(best_phase), best_shift_samples=int(shifts[j]), best_abs_corr=float(abs(grid[i, j])),
               corr_zero_phase_zero_shift=float(grid[i0, j0]),
               p_familywise=p_fw, p_zero_phase_zero_shift=p_00, p_min_attainable=p_min, n_null_shifts=int(len(ks)),
               null_max=null_max, null_00=null_00,
               ci90_corr_zero_phase_zero_shift=list(np.percentile(b00, [5, 95])) if len(b00) else [np.nan, np.nan],
               boot_phase=bp, boot_shift=np.array(bs), boot_corr=np.array(bc),
               frac_boot_reversed=frac_rev, insufficient=False, mask=mask)
    return out


def polarity_verdict(scan: dict, alpha: float = 0.05) -> str:
    """Polarity from the single pre-specified hypothesis (zero-phase wavelet, zero residual shift).

    REVERSED / NORMAL only if that correlation is significant (circular-shift p <= alpha) *and* its 90 %
    block-bootstrap interval excludes zero. The scan arg-max is not used for polarity (it is selected).
    """
    if scan.get("insufficient"):
        return "INCONCLUSIVE (insufficient data)"
    p = scan.get("p_zero_phase_zero_shift", np.nan)
    lo, hi = scan.get("ci90_corr_zero_phase_zero_shift", [np.nan, np.nan])
    if not np.isfinite(p) or scan.get("p_min_attainable", 1.0) > alpha:
        return "INCONCLUSIVE (null distribution too coarse)"
    if p > alpha or (lo <= 0 <= hi):
        return "INCONCLUSIVE (zero-phase tie not significant)"
    return "REVERSED (AI increase -> trough)" if hi < 0 else "NORMAL (AI increase -> peak)"


def coherence_summary(obs, pred, dt_ms, nper=32, thr=0.5) -> dict | None:
    m = np.isfinite(obs) & np.isfinite(pred)
    d = np.diff(np.r_[0, m.astype(int), 0])
    runs = [(a, b) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]
    if not runs:
        return None
    a, b = max(runs, key=lambda ab: ab[1] - ab[0])
    o, s = obs[a:b], pred[a:b]
    if len(o) < 2 * nper:
        return None
    fs = 1000.0 / dt_ms
    f, c = coherence(o, s, fs=fs, nperseg=nper, noverlap=nper * 3 // 4)
    k = int(np.argmax(c))
    band = (np.nan, np.nan)
    if c[k] >= thr:
        lo = hi = k
        while lo > 0 and c[lo - 1] >= thr:
            lo -= 1
        while hi < len(c) - 1 and c[hi + 1] >= thr:
            hi += 1
        band = (float(f[lo]), float(f[hi]))
    kw = dict(fs=fs, window="hann", nperseg=nper, noverlap=nper // 2, detrend="constant")
    fp, po = welch(o, **kw)
    _, ps = welch(s, **kw)
    _, pr = welch(o - s, **kw)
    return dict(f=f, coh=c, band=band, f_psd=fp, psd_obs=po, psd_syn=ps, psd_res=pr, n=len(o))
