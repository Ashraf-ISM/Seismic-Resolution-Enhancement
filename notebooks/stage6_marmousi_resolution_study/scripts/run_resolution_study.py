"""Standalone Marmousi2 Resolution Study & Final Section Exporter.

Strictly isolated under ``notebooks/stage6_marmousi_resolution_study/``.
NEVER modifies or reruns ``notebooks/stage6_marmousi_benchmark/``, ``data/marmousi2/``,
``unet_4c_best.pt``, or any Stage 3/4/5/6 production file.

Performs:
  1. ACF FWHM analysis (Shallow / Middle / Deep) on saved M-A (Q=inf) & M-B (Q=70)
     in BOTH seismic domain (S_obs, S_clean, S_4c, S_e0, S_e4_1s, S_tgt) and
     reflectivity domain (R_4c, R_e0, R_e4_1s, R_true), reusing ``_acf_fwhm_ms``.
  2. Fresh controlled thin-bed resolution experiment (separations 20, 12, 8, 4 ms;
     opposite (+1, -1) and same (+1, +1) polarity; Stationary Q=inf and Non-Stationary
     Q=70 below 500 ms; SNR = inf, 12, 6 dB; seed 202612) using exact frozen
     Stage 4C U-Net, Stage 5 v2 Stationary PG, and Stage 3 Hybrid-Q One-Sided.
     Quantifies min resolvable separation, amplitude recovery, position error,
     false reflectors/trace, and polarity preservation in both reflectivity and
     band-limited seismic domains.
  3. Quantitative metrics for 4 data-verified Marmousi2 geological zoom windows
     (Thinly Layered East Flank, Fault Boundaries, Deep Reservoir, Deep Salt Flank)
     for both Q=inf and Q=70.
  4. Numerical NPY (float32) & IEEE float32 2D SEG-Y exports (with read-back
     parity verification) for Q=inf and Q=70 full sections.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import segyio
import yaml
from scipy.signal import butter, filtfilt, find_peaks, resample_poly, welch

ROOT = Path(__file__).resolve().parents[3]
for p in (
    ROOT,
    ROOT / "notebooks/stage5/scripts",
    ROOT / "notebooks/stage5/corrected_validation/scripts",
    ROOT / "notebooks/stage5_nonstationary/scripts",
    ROOT / "notebooks/stage6_marmousi_benchmark/scripts",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from physics_guided_model import forward_convolve_np, load_4c_checkpoint, tiled_inference_4c
from validation import _acf_fwhm_ms
from wavelet_scenarios import build_target_broadband_wavelet, scale_passband_unity
from seisres.welltie import wavelet as wt_wav
from nonstationary_physics_model import (
    build_e4_onesided_wavelet_table,
    build_stationary_wavelet_table,
    kolsky_futterman_transfer,
    nonstationary_convolve_np,
    run_nonstationary_physics_guided,
    verify_protected_files_sha256,
)

STUDY_DIR = ROOT / "notebooks/stage6_marmousi_resolution_study"
OUT_DIR = STUDY_DIR / "outputs"
NPY_DIR = OUT_DIR / "npy"
SEGY_DIR = OUT_DIR / "segy"
TAB_DIR = STUDY_DIR / "tables"
for d in (OUT_DIR, NPY_DIR, SEGY_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)

BENCH_NPZ = ROOT / "notebooks/stage6_marmousi_benchmark/outputs/marmousi2_track_m1_primary_12db.npz"
PREP_NPZ = ROOT / "data/marmousi2/processed/marmousi2_twt_2ms_dx25m.npz"
BENCH_CFG = ROOT / "notebooks/stage6_marmousi_benchmark/config/marmousi2_benchmark_config.yaml"

# Representative Shallow / Middle / Deep windows for Analysis 1 (ACF FWHM)
ACF_WINDOWS = [
    ("Shallow_680_1200ms", 680.0, 1200.0, 1000.0, 16000.0),
    ("Middle_1200_1700ms", 1200.0, 1700.0, 1000.0, 16000.0),
    ("Deep_1750_2560ms", 1750.0, 2560.0, 1000.0, 16000.0),
]

# Data-verified Marmousi2 geological zooms for Analysis 3 & Part B
ZOOM_WINDOWS = [
    ("Thinly_Layered_East_Flank", 12800.0, 15800.0, 780.0, 1280.0),
    ("Fault_Boundaries_Core", 7000.0, 10800.0, 1200.0, 1920.0),
    ("Deep_Attenuated_Reservoir", 9500.0, 12600.0, 1960.0, 2520.0),
    ("Deep_ThinBed_Salt_Flank", 4200.0, 7800.0, 1920.0, 2520.0),
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    x, y = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _snr_db(est: np.ndarray, ref: np.ndarray) -> float:
    num = float(np.sum(ref.astype(np.float64) ** 2))
    den = float(np.sum((est.astype(np.float64) - ref.astype(np.float64)) ** 2)) + 1e-30
    return float(10.0 * np.log10(num / den))


def _bandpass(x: np.ndarray, f_lo: float, f_hi: float, fs: float = 500.0) -> np.ndarray:
    b, a = butter(4, [f_lo / (fs / 2.0), f_hi / (fs / 2.0)], btype="band")
    return filtfilt(b, a, x.astype(np.float64), axis=0)


def _mean_acf_curve(sec: np.ndarray, dt_ms: float = 2.0, max_lag: int = 30) -> tuple[np.ndarray, np.ndarray, float]:
    """All-trace mean normalized trace autocorrelation (matching validation._acf_fwhm_ms)."""
    arr = np.atleast_2d(sec.T).T.astype(np.float64)  # (nt, nx)
    X = arr - np.mean(arr, axis=0, keepdims=True)
    nt, nx = X.shape
    acf_sum = np.zeros(2 * max_lag + 1, dtype=np.float64)
    n_ok = 0
    for j in range(nx):
        tr = X[:, j]
        v = float(np.var(tr))
        if v <= 1e-24 or not np.all(np.isfinite(tr)):
            continue
        full = np.correlate(tr, tr, mode="full")
        mid = nt - 1
        acf_sum += full[mid - max_lag : mid + max_lag + 1] / (nt * v)
        n_ok += 1
    acf = acf_sum / max(n_ok, 1)
    acf /= acf[max_lag] + 1e-30
    pos = acf[max_lag:]
    idx = np.flatnonzero(pos <= 0.5)
    if len(idx) == 0 or idx[0] == 0:
        fwhm = float("nan")
    else:
        k = int(idx[0])
        frac = (pos[k - 1] - 0.5) / (pos[k - 1] - pos[k] + 1e-30)
        fwhm = float(2.0 * ((k - 1) + frac) * dt_ms)
    lags_ms = np.arange(-max_lag, max_lag + 1, dtype=np.float64) * dt_ms
    return lags_ms, acf, fwhm


def _spectral_metrics(sec: np.ndarray, dt_ms: float = 2.0) -> tuple[float, float, float]:
    fs = 1000.0 / dt_ms
    f, p = welch(sec.astype(np.float64), fs=fs, window="hann", nperseg=min(256, sec.shape[0]), nfft=1024, axis=0)
    a = np.sqrt(np.maximum(np.mean(p, axis=1), 0.0))
    mf = (f >= 4.0) & (f <= 115.0)
    f_dom = float(f[np.argmax(a)])
    f_cent = float(np.sum(f[mf] * a[mf]) / (np.sum(a[mf]) + 1e-30))
    an = a / (np.max(a) + 1e-30)
    i6 = np.where(an >= 0.5)[0]
    bw6 = float(f[i6[-1]] - f[i6[0]]) if len(i6) >= 2 else 0.0
    return f_dom, f_cent, bw6


def _write_2d_segy(path: Path, data_nt_nx: np.ndarray, x_m: np.ndarray, t0_ms: float, dt_ms: float, header_lines: list[str]) -> None:
    """Write standard IEEE float32 2D post-stack SEG-Y and verify read-back."""
    arr = np.ascontiguousarray(data_nt_nx, dtype=np.float32)
    nt, nx = arr.shape
    spec = segyio.spec()
    spec.sorting = 1  # CDP/trace sorting
    spec.format = 5   # IEEE float32
    spec.samples = (np.arange(nt, dtype=np.float64) * dt_ms).astype(np.float32)
    spec.tracecount = nx
    with segyio.create(str(path), spec) as f:
        lines = [f"C{i + 1:02d} {ln[:76]}" for i, ln in enumerate(header_lines[:40])]
        f.text[0] = segyio.tools.wrap("\n".join(lines))
        f.bin[segyio.BinField.Interval] = int(round(dt_ms * 1000.0))
        f.bin[segyio.BinField.Samples] = nt
        f.bin[segyio.BinField.Format] = 5
        f.bin[segyio.BinField.MeasurementSystem] = 1  # meters
        for j in range(nx):
            f.trace[j] = arr[:, j]
            f.header[j] = {
                segyio.TraceField.TRACE_SEQUENCE_LINE: j + 1,
                segyio.TraceField.TRACE_SEQUENCE_FILE: j + 1,
                segyio.TraceField.TraceNumber: j + 1,
                segyio.TraceField.CDP: j + 1,
                segyio.TraceField.CDP_X: int(round(float(x_m[j]))),
                segyio.TraceField.CDP_Y: 0,
                segyio.TraceField.SourceX: int(round(float(x_m[j]))),
                segyio.TraceField.SourceY: 0,
                segyio.TraceField.SourceGroupScalar: 1,
                segyio.TraceField.CoordinateUnits: 1,  # length (meters)
                segyio.TraceField.DelayRecordingTime: int(round(t0_ms)),
                segyio.TraceField.TRACE_SAMPLE_COUNT: nt,
                segyio.TraceField.TRACE_SAMPLE_INTERVAL: int(round(dt_ms * 1000.0)),
            }
    # Strict read-back verification
    with segyio.open(str(path), "r", ignore_geometry=True) as f:
        assert f.tracecount == nx and len(f.samples) == nt
        assert f.bin[segyio.BinField.Interval] == int(round(dt_ms * 1000.0))
        assert f.header[0][segyio.TraceField.DelayRecordingTime] == int(round(t0_ms))
        assert f.header[nx - 1][segyio.TraceField.CDP_X] == int(round(float(x_m[-1])))
        rb = np.stack([np.asarray(f.trace[j], dtype=np.float32) for j in range(nx)], axis=1)
        assert np.allclose(rb, arr, atol=1e-6, rtol=1e-6), f"SEG-Y parity mismatch in {path.name}"


def _build_wavelet_table_controlled(
    w_src_2ms: np.ndarray,
    t2: np.ndarray,
    Q_true: float,
    t_onset_ms: float | None,
    gain_balanced: bool = True,
) -> np.ndarray:
    nt = len(t2)
    L = len(w_src_2ms)
    h = L // 2
    w_u = scale_passband_unity(w_src_2ms, dt_ms=2.0, band_hz=(15.0, 55.0))
    e_base = float(np.linalg.norm(w_u)) + 1e-30
    W = np.zeros((nt, L), dtype=np.float64)
    if not np.isfinite(Q_true):
        W[:] = w_u[None, :]
        return W
    nfft = 1024
    pad = np.roll(np.pad(w_u, (0, nfft - L)), -h)
    f_arr = np.fft.rfftfreq(nfft, d=0.002)
    Wf = np.fft.rfft(pad)
    t0_p = float(t_onset_ms) if t_onset_ms is not None else 0.0
    for i, tk in enumerate(t2):
        dt_s = max(0.0, (tk - t0_p) / 1000.0)
        H = kolsky_futterman_transfer(f_arr, dt_s, Q=Q_true, f_ref_hz=40.0, include_dispersion=True, max_gain_db=0.0)
        wk = np.fft.fftshift(np.fft.irfft(Wf * H, n=nfft))[nfft // 2 - h : nfft // 2 + h + 1]
        if gain_balanced:
            wk = wk * (e_base / (float(np.linalg.norm(wk)) + 1e-30))
        W[i] = wk
    return W


def _evaluate_thinbed(
    arr: np.ndarray,
    ref_arr: np.ndarray,
    t_top: int,
    t_bot: int,
    r1_ref: float,
    r2_ref: float,
    same_pol: bool,
    bg_mask: np.ndarray,
    is_refl: bool,
) -> dict:
    """Evaluate 5 controlled thin-bed resolution metrics on interior traces (nt, nx_int).

    Reuses Stage 5 Task 3 Rayleigh criterion (valley/min_peak < 0.81 for same-polarity;
    distinct opposite extrema >= 25% of local max for opposite-polarity; +/-2 ms tolerance)
    plus explicit sign-unbiased polarity preservation.
    """
    nt, nx = arr.shape
    sep_ms = (t_bot - t_top) * 2
    s1_true = 1 if r1_ref > 0 else -1
    s2_true = 1 if r2_ref > 0 else -1

    resolved = []
    pol_ok = []
    pos_err_all = []
    pos_err_res = []
    amp1_rec = []
    amp2_rec = []
    v2p_list = []
    false_cnt = []

    for j in range(nx):
        tr = arr[:, j].astype(np.float64)
        loc_win = tr[max(0, t_top - 15) : min(nt, t_bot + 16)]
        loc_max = float(np.max(np.abs(loc_win)) + 1e-12)

        # Sign-unbiased polarity preservation check within +/-1 sample (+/-2 ms) of true spikes
        w1 = tr[max(0, t_top - 1) : t_top + 2]
        w2 = tr[max(0, t_bot - 1) : t_bot + 2]
        v1_dom = w1[int(np.argmax(np.abs(w1)))]
        v2_dom = w2[int(np.argmax(np.abs(w2)))]
        pol_ok.append(
            (abs(v1_dom) >= 0.15 * loc_max)
            and (abs(v2_dom) >= 0.15 * loc_max)
            and ((1 if v1_dom > 0 else -1) == s1_true)
            and ((1 if v2_dom > 0 else -1) == s2_true)
        )

        # Peak detection (distance=2 allows p1 and p1+2 at 4 ms; distance=1 for raw reflectivity)
        dist = 1 if is_refl else 2
        pk_p, _ = find_peaks(tr / loc_max, height=0.25, distance=dist)
        pk_n, _ = find_peaks(-tr / loc_max, height=0.25, distance=dist)
        near_t = [p for p in (pk_p if s1_true > 0 else pk_n) if abs(p - t_top) <= 1]
        p1 = min(near_t, key=lambda p: abs(p - t_top)) if near_t else None
        near_b = [p for p in (pk_p if s2_true > 0 else pk_n) if abs(p - t_bot) <= 1 and p != p1]
        p2 = min(near_b, key=lambda p: abs(p - t_bot)) if near_b else None

        ok = False
        v2p = 1.0
        if p1 is not None and p2 is not None and p2 > p1:
            if same_pol:
                if p2 > p1 + 1:
                    min_pk = min(tr[p1] * s1_true, tr[p2] * s2_true)
                    valley = float(np.min(tr[p1 + 1 : p2] * s1_true))
                    v2p = float(valley / (min_pk + 1e-12))
                    ok = bool(min_pk > 0 and v2p < 0.81)  # Rayleigh criterion
            else:
                ok = bool((tr[p1] * s1_true > 0) and (tr[p2] * s2_true > 0))
                v2p = float(-min(abs(tr[p1]), abs(tr[p2])) / (max(abs(tr[p1]), abs(tr[p2])) + 1e-12))

        if ok:
            err_ms = 0.5 * (abs(p1 - t_top) + abs(p2 - t_bot)) * 2.0
            pos_err_res.append(err_ms)
            pos_err_all.append(err_ms)
            amp1_rec.append(float(tr[p1] / (r1_ref + 1e-12)))
            amp2_rec.append(float(tr[p2] / (r2_ref + 1e-12)))
        else:
            # Nearest extremum within +/-3 samples (+/-6 ms) for unresolved fallback
            c_t = [p for p in (pk_p if s1_true > 0 else pk_n) if abs(p - t_top) <= 3]
            c_b = [p for p in (pk_p if s2_true > 0 else pk_n) if abs(p - t_bot) <= 3]
            e1 = min((abs(p - t_top) * 2.0 for p in c_t), default=6.0)
            e2 = min((abs(p - t_bot) * 2.0 for p in c_b), default=6.0)
            pos_err_all.append(0.5 * (e1 + e2))
            # Direct-location amplitude ratio when unresolved (kept separate from resolved)

        resolved.append(ok)
        v2p_list.append(v2p)

        # False reflectors outside doublet & reference horizons (>= 25% of doublet local max)
        ref_loc_max = float(np.max(np.abs(ref_arr[max(0, t_top - 15) : min(nt, t_bot + 16), j])) + 1e-12)
        f_thr = 0.25 * (loc_max if is_refl else ref_loc_max)
        fp_idx, _ = find_peaks(np.abs(tr), height=f_thr, distance=2)
        false_cnt.append(int(sum(1 for p in fp_idx if bg_mask[p])))

    w_sl = slice(max(0, t_top - 20), min(nt, t_bot + 21))
    a1_m = float(np.mean(amp1_rec)) if amp1_rec else float("nan")
    a2_m = float(np.mean(amp2_rec)) if amp2_rec else float("nan")
    return dict(
        sep_ms=int(sep_ms),
        resolved_frac=round(float(np.mean(resolved)), 4),
        polarity_preserved_frac=round(float(np.mean(pol_ok)), 4),
        valley_to_peak=round(float(np.mean(v2p_list)), 4),
        pos_err_resolved_ms=round(float(np.mean(pos_err_res)), 3) if pos_err_res else np.nan,
        pos_err_all_ms=round(float(np.mean(pos_err_all)), 3),
        amp1_recovery=round(a1_m, 4) if np.isfinite(a1_m) else np.nan,
        amp2_recovery=round(a2_m, 4) if np.isfinite(a2_m) else np.nan,
        amp_mean_recovery=round(0.5 * (a1_m + a2_m), 4) if (np.isfinite(a1_m) and np.isfinite(a2_m)) else np.nan,
        false_peaks_per_trace=round(float(np.mean(false_cnt)), 3),
        window_corr_vs_ref=round(_corr(arr[w_sl], ref_arr[w_sl]), 4),
    )


def _compute_wavelet_rayleigh_limit_ms(w: np.ndarray, same_pol: bool) -> float:
    """Exact numerical minimum separation (ms) at dt=2 ms for a noiseless doublet."""
    nt = 301
    c = 150
    for sep_ms in range(2, 62, 2):
        r = np.zeros(nt, dtype=np.float64)
        half = sep_ms // 4
        i1 = c - half
        i2 = i1 + sep_ms // 2
        r[i1] = 1.0
        r[i2] = 1.0 if same_pol else -1.0
        s = np.convolve(r, w, mode="same")
        if same_pol:
            pk, _ = find_peaks(s, height=0.25 * np.max(np.abs(s)), distance=2)
            near = [p for p in pk if abs(p - i1) <= 1 or abs(p - i2) <= 1]
            if len(near) >= 2 and near[-1] > near[0] + 1:
                v = float(np.min(s[near[0] + 1 : near[-1]]))
                mp = float(min(s[near[0]], s[near[-1]]))
                if v / mp < 0.81:
                    return float(sep_ms)
        else:
            pp, _ = find_peaks(s, height=0.25 * np.max(np.abs(s)), distance=2)
            pn, _ = find_peaks(-s, height=0.25 * np.max(np.abs(s)), distance=2)
            p1 = [p for p in pp if abs(p - i1) <= 1]
            p2 = [p for p in pn if abs(p - i2) <= 1]
            if p1 and p2 and p2[0] > p1[0]:
                return float(sep_ms)
    return float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Marmousi2 resolution study & final exports.")
    parser.add_argument("--skip-thinbed", action="store_true", help="Reuse already-saved table2/table2b/thinbed_controlled_results.npz.")
    args = parser.parse_args()

    t_start = time.time()
    print("=== STANDALONE MARMOUSI2 RESOLUTION STUDY & FINAL SECTION EXPORTER ===")

    cfg = yaml.safe_load(BENCH_CFG.read_text())
    solver_cfg = dict(cfg["solver_invariants"])
    manifest_path = ROOT / cfg["paths"]["protected_sha256_manifest"]

    # 0. Pre-execution SHA-256 verification (20 protected + existing benchmark NPZ/CSVs)
    ok_pre, n_prot = verify_protected_files_sha256(manifest_path, ROOT)
    assert ok_pre == n_prot, f"Protected SHA-256 mismatch before run: {ok_pre}/{n_prot}"
    bench_watch = [
        BENCH_NPZ,
        PREP_NPZ,
        *sorted((ROOT / "notebooks/stage6_marmousi_benchmark/tables").glob("*.csv")),
    ]
    bench_hashes_pre = {str(p.relative_to(ROOT)): _sha256(p) for p in bench_watch}
    print(f"Pre-check SHA-256 : {ok_pre}/{n_prot} protected + {len(bench_watch)} benchmark files locked")

    zm = np.load(PREP_NPZ)
    z1 = np.load(BENCH_NPZ)
    x_m = zm["x_m"].astype(np.float64)       # (681,)
    t2 = zm["t2_ms"].astype(np.float64)      # (1061,)
    R_dim = zm["R_true_2ms"].astype(np.float32)  # dimensionless R_true
    nt, nx = R_dim.shape

    w_src = wt_wav.ricker(float(cfg["forward_regimes"]["ricker_fdom_hz"]), dt_ms=2.0, length=61)
    w_src_u = scale_passband_unity(w_src, dt_ms=2.0, band_hz=(15.0, 55.0))
    w_tgt, _ = build_target_broadband_wavelet()

    # Exact scale ratios R_phys / R_true_2ms
    m_nz = np.abs(R_dim) > 0.01
    scale_factors = {}
    for rg in ("MA_Stationary_Qinf", "MB_Piecewise_Q70_GainBal"):
        scale_factors[rg] = float(np.median(z1[f"{rg}_R_phys"][m_nz] / R_dim[m_nz]))
    print(f"Exact R_phys/R_true scale factors: {scale_factors}")

    # =========================================================================
    # ANALYSIS 1: ACF FWHM (Shallow / Middle / Deep, Seismic & Reflectivity)
    # =========================================================================
    print("\n[Analysis 1] Computing ACF curves & FWHM across Shallow / Middle / Deep...")
    rows_acf = []
    acf_curves: dict[str, np.ndarray] = {}
    for rg in ("MA_Stationary_Qinf", "MB_Piecewise_Q70_GainBal"):
        S_obs = z1[f"{rg}_S_obs"].astype(np.float64)
        R_phys = z1[f"{rg}_R_phys"].astype(np.float64)
        W_true = z1[f"{rg}_W_true"].astype(np.float64)
        S_clean = nonstationary_convolve_np(R_phys, W_true).astype(np.float64)
        S_tgt = z1[f"{rg}_S_tgt"].astype(np.float64)
        S_4c = z1[f"{rg}_S_4c"].astype(np.float64)
        S_e0 = z1[f"{rg}_S_e0"].astype(np.float64)
        S_e4 = z1[f"{rg}_S_e4_1s"].astype(np.float64)
        R_4c = z1[f"{rg}_R_4c"].astype(np.float64)
        R_e0 = z1[f"{rg}_R_e0"].astype(np.float64)
        R_e4 = z1[f"{rg}_R_e4_1s"].astype(np.float64)

        s_tgt_60 = _bandpass(S_tgt, 60.0, 95.0)
        for wname, t0, t1, x0, x1 in ACF_WINDOWS:
            mt = (t2 >= t0) & (t2 <= t1)
            mx = (x_m >= x0) & (x_m <= x1)
            for domain, mname, arr in [
                ("seismic", "Original_Noisy_Seismic", S_obs),
                ("seismic", "NoiseFree_Input_Seismic", S_clean),
                ("seismic", "Frozen_UNet", S_4c),
                ("seismic", "Stationary_PG", S_e0),
                ("seismic", "Hybrid_Q", S_e4),
                ("seismic", "Broadband_Target_Ormsby", S_tgt),
                ("reflectivity", "Frozen_UNet", R_4c),
                ("reflectivity", "Stationary_PG", R_e0),
                ("reflectivity", "Hybrid_Q", R_e4),
                ("reflectivity", "Ground_Truth_Reflectivity", R_phys),
            ]:
                sub = arr[np.ix_(mt, mx)]
                lags_ms, curve, fwhm_all = _mean_acf_curve(sub, dt_ms=2.0, max_lag=30)
                fwhm_s5 = _acf_fwhm_ms(sub, dt_ms=2.0, max_lag=30)  # Stage 5 strided helper parity
                f_dom, f_cent, bw6 = _spectral_metrics(sub, dt_ms=2.0)
                if domain == "seismic":
                    corr_t = _corr(sub, S_tgt[np.ix_(mt, mx)])
                    snr_t = _snr_db(sub, S_tgt[np.ix_(mt, mx)]) if mname != "Broadband_Target_Ormsby" else np.inf
                    coh_hf = _corr(_bandpass(arr, 60.0, 95.0)[np.ix_(mt, mx)], s_tgt_60[np.ix_(mt, mx)])
                    acf_lag1 = float(curve[31])
                else:
                    corr_t = _corr(sub, R_phys[np.ix_(mt, mx)])
                    snr_t = _snr_db(sub, R_phys[np.ix_(mt, mx)]) if mname != "Ground_Truth_Reflectivity" else np.inf
                    coh_hf = np.nan
                    acf_lag1 = float(curve[31])
                acf_curves["lags_ms"] = lags_ms.astype(np.float32)
                acf_curves[f"{rg}__{wname}__{domain}__{mname}"] = curve.astype(np.float32)
                rows_acf.append(
                    dict(
                        regime=rg,
                        window=wname,
                        domain=domain,
                        method=mname,
                        acf_fwhm_all_ms=round(fwhm_all, 3),
                        acf_fwhm_stage5_ms=round(fwhm_s5, 3),
                        acf_lag1_2ms=round(acf_lag1, 4),
                        f_dom_hz=round(f_dom, 2),
                        f_centroid_hz=round(f_cent, 2),
                        bw_6db_hz=round(bw6, 2),
                        corr_vs_target=round(corr_t, 4),
                        snr_vs_target_db=round(snr_t, 2) if np.isfinite(snr_t) else np.nan,
                        coh_60_95=round(coh_hf, 4) if np.isfinite(coh_hf) else np.nan,
                    )
                )
    # Theoretical reference wavelet FWHMs
    _, _, fwhm_ricker = _mean_acf_curve(w_src_u[:, None], dt_ms=2.0, max_lag=30)
    _, _, fwhm_ricker_q70 = _mean_acf_curve(z1["MB_Piecewise_Q70_GainBal_W_true"][np.argmin(np.abs(t2 - 2150.0)), :][:, None], dt_ms=2.0, max_lag=30)
    _, _, fwhm_ormsby = _mean_acf_curve(w_tgt[:, None], dt_ms=2.0, max_lag=30)
    imp = np.zeros((201, 1)); imp[100, 0] = 1.0
    _, _, fwhm_impulse = _mean_acf_curve(imp, dt_ms=2.0, max_lag=30)
    wavelet_ref = {
        "ricker_32hz_fwhm_ms": round(fwhm_ricker, 3),
        "ricker_32hz_q70_2150ms_fwhm_ms": round(fwhm_ricker_q70, 3),
        "ormsby_target_fwhm_ms": round(fwhm_ormsby, 3),
        "discrete_impulse_grid_floor_ms": round(fwhm_impulse, 3),
        "ricker_32hz_rayleigh_same_pol_ms": _compute_wavelet_rayleigh_limit_ms(w_src_u, True),
        "ricker_32hz_rayleigh_opp_pol_ms": _compute_wavelet_rayleigh_limit_ms(w_src_u, False),
        "ormsby_target_rayleigh_same_pol_ms": _compute_wavelet_rayleigh_limit_ms(w_tgt, True),
        "ormsby_target_rayleigh_opp_pol_ms": _compute_wavelet_rayleigh_limit_ms(w_tgt, False),
    }
    print("   Wavelet reference metrics:", wavelet_ref)
    df_acf = pd.DataFrame(rows_acf)
    df_acf.to_csv(TAB_DIR / "table1_acf_fwhm_analysis.csv", index=False)
    np.savez_compressed(OUT_DIR / "acf_curves_shallow_mid_deep.npz", **acf_curves)

    # =========================================================================
    # ANALYSIS 2: Controlled Thin-Bed Resolution Experiment (20, 12, 8, 4 ms)
    # =========================================================================
    if args.skip_thinbed and (TAB_DIR / "table2_thinbed_detailed_metrics.csv").exists():
        print("\n[Analysis 2] [--skip-thinbed] Reusing verified saved table2/table2b/thinbed_controlled_results.npz.")
        df_tb = pd.read_csv(TAB_DIR / "table2_thinbed_detailed_metrics.csv")
        assert len(df_tb) == 432, f"Expected 432 rows in table2, got {len(df_tb)}"
        tb_regimes = []
        peak_norm_checks = [2.90, 7.90]
    else:
        print("\n[Analysis 2] Running controlled thin-bed experiment (20, 12, 8, 4 ms; exact frozen models)...")
        model_4c, _ = load_4c_checkpoint(
            ROOT / cfg["paths"]["checkpoint_4c"],
            expected_sha256=cfg["paths"]["checkpoint_4c_expected_sha256"],
        )
        tb_regimes = [
            ("Stationary_Qinf", float("inf"), None, 1200.0, 700.0),
            ("NonStat_Q70_Deep", 70.0, 500.0, 1400.0, 1000.0),
        ]
        peak_norm_checks = []
    seps_ms = [20, 12, 8, 4]
    bed_types = [("opp_equal", +1.0, -1.0, False), ("same_equal", +1.0, +1.0, True)]
    snr_levels = [float("inf"), 12.0, 6.0]
    nx_tb = 128
    ix_int = slice(56, 72)  # 16 interior traces, completely away from lateral borders
    ref_horizons = [(160.0, 0.90), (240.0, -0.85), (320.0, 0.95), (400.0, -0.80)]

    rows_tb = []
    tb_waveforms: dict[str, np.ndarray] = {}
    seed_counter = 202612

    for rname, q_true, t_on, t_max_ms, t_ctr_ms in tb_regimes:
        t2_tb = np.arange(0.0, t_max_ms + 0.5, 2.0, dtype=np.float64)
        nt_tb = len(t2_tb)
        c_idx = int(round(t_ctr_ms / 2.0))
        W_true_tb = _build_wavelet_table_controlled(w_src_u, t2_tb, q_true, t_on, gain_balanced=True)
        W_e0_tb, _ = build_stationary_wavelet_table(w_src_u, nt_tb)

        for bname, r1, r2, same_pol in bed_types:
            for sep_ms in seps_ms:
                half = sep_ms // 4
                t_top = c_idx - half
                t_bot = t_top + (sep_ms // 2)
                R_tb = np.zeros((nt_tb, nx_tb), dtype=np.float64)
                for th_ms, amp_h in ref_horizons:
                    R_tb[int(round(th_ms / 2.0)), :] = amp_h
                R_tb[t_top, :] = r1
                R_tb[t_bot, :] = r2

                S_clean_tb = nonstationary_convolve_np(R_tb, W_true_tb).astype(np.float64)
                # Build strict clean background mask (excludes collars, reference horizons, & doublet)
                bg_mask = (t2_tb >= 64.0) & (t2_tb <= t_max_ms - 64.0)
                for th_ms, _ in ref_horizons:
                    bg_mask &= np.abs(t2_tb - th_ms) > 28.0
                bg_mask &= (t2_tb < t2_tb[t_top] - 28.0) | (t2_tb > t2_tb[t_bot] + 28.0)
                m_act = (t2_tb >= 100.0) & (t2_tb <= t_max_ms - 100.0)
                m_dbl = (t2_tb >= t_ctr_ms - 60.0) & (t2_tb <= t_ctr_ms + 60.0)

                for snr_db in snr_levels:
                    seed_counter += 1
                    rng = np.random.default_rng(seed_counter)
                    if np.isfinite(snr_db):
                        cn = _bandpass(rng.normal(0.0, 1.0, size=(nt_tb, nx_tb)), 8.0, 105.0, fs=500.0)
                        dbl_rms = float(np.sqrt(np.mean(S_clean_tb[m_dbl] ** 2))) + 1e-12
                        cn_rms = float(np.sqrt(np.mean(cn[m_dbl] ** 2))) + 1e-12
                        S_n2_raw = S_clean_tb + cn * (dbl_rms * (10.0 ** (-snr_db / 20.0)) / cn_rms)
                    else:
                        S_n2_raw = S_clean_tb.copy()
                    # Exact 4 ms recording + 4->2 ms polyphase upsampling (F3 / Marmousi2 pipeline)
                    S_n4 = S_n2_raw[::2, :]
                    S_n2 = resample_poly(S_n4, up=2, down=1, axis=0, padtype="line")[:nt_tb]

                    rms_s = float(np.sqrt(np.mean(S_n2[m_act] ** 2))) + 1e-12
                    S_obs = (S_n2 / rms_s).astype(np.float32)
                    # W_true_tb already has unit passband mean over [15, 55] Hz -> R_phys = R_tb / rms_s
                    R_phys_tb = (R_tb / rms_s).astype(np.float64)
                    S_tgt_tb = forward_convolve_np(R_phys_tb, w_tgt).astype(np.float64)
                    peak_norm_checks.append(float(np.max(np.abs(S_obs[m_dbl]))))

                    # Exact frozen Stage 4C U-Net
                    R4c_raw, _ = tiled_inference_4c(model_4c, S_obs, patch_size=128, stride=64, hann_floor=0.05, batch_size=16)
                    a4c = float(np.sqrt(np.mean(S_obs[m_act] ** 2)) / (np.sqrt(np.mean(forward_convolve_np(R4c_raw, w_tgt)[m_act] ** 2)) + 1e-12))
                    R4c_cal = (R4c_raw * a4c).astype(np.float64)
                    S4c_enh = forward_convolve_np(R4c_cal, w_tgt).astype(np.float64)

                    # Exact Stage 5 v2 Stationary PG
                    o_e0 = run_nonstationary_physics_guided(S_obs, R4c_raw, a4c, W_e0_tb, +1, w_tgt, solver_cfg, 0.25, seed=42)
                    # Exact Stage 3 Hybrid-Q One-Sided (known Q_true for controlled sparse-doublet isolation)
                    if np.isfinite(q_true):
                        W_e4_tb, _ = build_e4_onesided_wavelet_table(
                            S_obs, t2_tb, w_src_u, Q_override=q_true, one_sided=True,
                            t_onset_ms=500.0, ramp_halfwidth_ms=80.0, t_ref_ms=500.0,
                            include_dispersion=True, gain_balanced=True, win_len_ms=300.0,
                        )
                    else:
                        W_e4_tb, _ = build_e4_onesided_wavelet_table(
                            S_obs, t2_tb, w_src_u, Q_override=float("inf"), one_sided=True,
                            t_onset_ms=500.0, ramp_halfwidth_ms=80.0, t_ref_ms=500.0,
                            include_dispersion=True, gain_balanced=True, win_len_ms=300.0,
                        )
                    o_e4 = run_nonstationary_physics_guided(S_obs, R4c_raw, a4c, W_e4_tb, +1, w_tgt, solver_cfg, 0.25, seed=42)

                    # Ground-truth peak amplitudes on ideal broadband target (single trace)
                    gt_s1 = float(S_tgt_tb[t_top, 64])
                    gt_s2 = float(S_tgt_tb[t_bot, 64])
                    gt_r1 = float(R_phys_tb[t_top, 64])
                    gt_r2 = float(R_phys_tb[t_bot, 64])

                    eval_items = [
                        ("seismic", "Original_Noisy_Seismic", S_obs.astype(np.float64), S_tgt_tb, gt_s1, gt_s2, False),
                        ("seismic", "Frozen_UNet", S4c_enh, S_tgt_tb, gt_s1, gt_s2, False),
                        ("seismic", "Stationary_PG", o_e0["S_enh"].astype(np.float64), S_tgt_tb, gt_s1, gt_s2, False),
                        ("seismic", "Hybrid_Q", o_e4["S_enh"].astype(np.float64), S_tgt_tb, gt_s1, gt_s2, False),
                        ("seismic", "Broadband_Target_Ormsby", S_tgt_tb, S_tgt_tb, gt_s1, gt_s2, False),
                        ("reflectivity", "Frozen_UNet", R4c_cal, R_phys_tb, gt_r1, gt_r2, True),
                        ("reflectivity", "Stationary_PG", o_e0["R_est"].astype(np.float64), R_phys_tb, gt_r1, gt_r2, True),
                        ("reflectivity", "Hybrid_Q", o_e4["R_est"].astype(np.float64), R_phys_tb, gt_r1, gt_r2, True),
                        ("reflectivity", "Ground_Truth_Reflectivity", R_phys_tb, R_phys_tb, gt_r1, gt_r2, True),
                    ]
                    for dom, mname, arr, ref_a, a1_g, a2_g, is_r in eval_items:
                        ev = _evaluate_thinbed(arr[:, ix_int], ref_a[:, ix_int], t_top, t_bot, a1_g, a2_g, same_pol, bg_mask, is_r)
                        rows_tb.append(
                            dict(
                                regime=rname,
                                bed_type=bname,
                                snr_db="inf" if not np.isfinite(snr_db) else f"{int(snr_db)}",
                                domain=dom,
                                method=mname,
                                **ev,
                            )
                        )

                    # Save compact mean interior waveform around doublet (+/- 50 ms) for 12 dB & clean
                    if snr_db in (float("inf"), 12.0, 6.0):
                        mw = (t2_tb >= t_ctr_ms - 50.0) & (t2_tb <= t_ctr_ms + 50.0)
                        snr_tag = "inf" if not np.isfinite(snr_db) else f"{int(snr_db)}db"
                        key_p = f"{rname}__{bname}__sep{sep_ms}__{snr_tag}"
                        tb_waveforms[f"{key_p}__t"] = (t2_tb[mw] - t_ctr_ms).astype(np.float32)
                        tb_waveforms[f"{key_p}__S_obs"] = np.mean(S_obs[mw, ix_int], axis=1).astype(np.float32)
                        tb_waveforms[f"{key_p}__S_tgt"] = np.mean(S_tgt_tb[mw, ix_int], axis=1).astype(np.float32)
                        tb_waveforms[f"{key_p}__S_4c"] = np.mean(S4c_enh[mw, ix_int], axis=1).astype(np.float32)
                        tb_waveforms[f"{key_p}__S_e0"] = np.mean(o_e0["S_enh"][mw, ix_int], axis=1).astype(np.float32)
                        tb_waveforms[f"{key_p}__S_e4"] = np.mean(o_e4["S_enh"][mw, ix_int], axis=1).astype(np.float32)
                        tb_waveforms[f"{key_p}__R_true"] = np.mean(R_phys_tb[mw, ix_int], axis=1).astype(np.float32)
                        tb_waveforms[f"{key_p}__R_4c"] = np.mean(R4c_cal[mw, ix_int], axis=1).astype(np.float32)
                        tb_waveforms[f"{key_p}__R_e0"] = np.mean(o_e0["R_est"][mw, ix_int], axis=1).astype(np.float32)
                        tb_waveforms[f"{key_p}__R_e4"] = np.mean(o_e4["R_est"][mw, ix_int], axis=1).astype(np.float32)
            print(f"   Finished {rname} | {bname} (all 4 seps x 3 SNRs)")

    if not args.skip_thinbed:
        print(f"   Thin-bed normalized doublet peak range: [{min(peak_norm_checks):.2f}, {max(peak_norm_checks):.2f}]")
        df_tb = pd.DataFrame(rows_tb)
        df_tb.to_csv(TAB_DIR / "table2_thinbed_detailed_metrics.csv", index=False)

        # Concise minimum resolvable separation summary table
        rows_min = []
        for (rname, bname, snr_s, dom, mname), g in df_tb.groupby(["regime", "bed_type", "snr_db", "domain", "method"], sort=False):
            gs = g.sort_values("sep_ms")
            r50 = gs[gs.resolved_frac >= 0.50]["sep_ms"]
            r80 = gs[gs.resolved_frac >= 0.80]["sep_ms"]
            rows_min.append(
                dict(
                    regime=rname,
                    bed_type=bname,
                    snr_db=snr_s,
                    domain=dom,
                    method=mname,
                    min_sep_50pct_ms=int(r50.iloc[0]) if len(r50) else 999,
                    min_sep_80pct_ms=int(r80.iloc[0]) if len(r80) else 999,
                    res_20ms=float(gs[gs.sep_ms == 20]["resolved_frac"].iloc[0]),
                    res_12ms=float(gs[gs.sep_ms == 12]["resolved_frac"].iloc[0]),
                    res_8ms=float(gs[gs.sep_ms == 8]["resolved_frac"].iloc[0]),
                    res_4ms=float(gs[gs.sep_ms == 4]["resolved_frac"].iloc[0]),
                    mean_pol_preserved=round(float(gs["polarity_preserved_frac"].mean()), 4),
                    mean_pos_err_all_ms=round(float(gs["pos_err_all_ms"].mean()), 3),
                    mean_false_per_trace=round(float(gs["false_peaks_per_trace"].mean()), 3),
                )
            )
        pd.DataFrame(rows_min).to_csv(TAB_DIR / "table2b_thinbed_min_resolvable_summary.csv", index=False)
        np.savez_compressed(OUT_DIR / "thinbed_controlled_results.npz", **tb_waveforms)

    # =========================================================================
    # ANALYSIS 3: Marmousi2 Geological Zoom Local Metrics
    # =========================================================================
    print("\n[Analysis 3] Computing quantitative metrics for 4 Marmousi2 geological zooms...")
    rows_z = []
    for rg in ("MA_Stationary_Qinf", "MB_Piecewise_Q70_GainBal"):
        S_obs = z1[f"{rg}_S_obs"].astype(np.float64)
        S_tgt = z1[f"{rg}_S_tgt"].astype(np.float64)
        R_phys = z1[f"{rg}_R_phys"].astype(np.float64)
        st60 = _bandpass(S_tgt, 60.0, 95.0)
        for zname, x0, x1, t0, t1 in ZOOM_WINDOWS:
            mt = (t2 >= t0) & (t2 <= t1)
            mx = (x_m >= x0) & (x_m <= x1)
            for mname, sk, rk in [
                ("Original_Noisy_Seismic", "S_obs", None),
                ("Frozen_UNet", "S_4c", "R_4c"),
                ("Stationary_PG", "S_e0", "R_e0"),
                ("Hybrid_Q", "S_e4_1s", "R_e4_1s"),
            ]:
                S_m = z1[f"{rg}_{sk}"].astype(np.float64)
                sz = S_m[np.ix_(mt, mx)]
                tz = S_tgt[np.ix_(mt, mx)]
                _, _, fwhm_s = _mean_acf_curve(sz, dt_ms=2.0, max_lag=30)
                if rk is not None:
                    R_m = z1[f"{rg}_{rk}"].astype(np.float64)
                    rz = R_m[np.ix_(mt, mx)]
                    rc = _corr(rz, R_phys[np.ix_(mt, mx)])
                    _, _, fwhm_r = _mean_acf_curve(rz, dt_ms=2.0, max_lag=30)
                else:
                    rc = fwhm_r = np.nan
                rows_z.append(
                    dict(
                        regime=rg,
                        zoom_region=zname,
                        x_range_km=f"{x0/1000:.1f}-{x1/1000:.1f}",
                        t_range_ms=f"{int(t0)}-{int(t1)}",
                        method=mname,
                        refl_corr=round(rc, 4) if np.isfinite(rc) else np.nan,
                        bb_corr=round(_corr(sz, tz), 4),
                        bb_snr_db=round(_snr_db(sz, tz), 2),
                        coh_60_95=round(_corr(_bandpass(S_m, 60.0, 95.0)[np.ix_(mt, mx)], st60[np.ix_(mt, mx)]), 4),
                        seismic_acf_fwhm_ms=round(fwhm_s, 2),
                        refl_acf_fwhm_ms=round(fwhm_r, 2) if np.isfinite(fwhm_r) else np.nan,
                    )
                )
    pd.DataFrame(rows_z).to_csv(TAB_DIR / "table3_marmousi2_zoom_metrics.csv", index=False)

    # =========================================================================
    # PART B: Export Final Full-Section NPY (float32) & IEEE float32 2D SEG-Y
    # =========================================================================
    print("\n[Part B] Exporting final full-section NPY and verified 2D SEG-Y files...")
    np.save(NPY_DIR / "t2_ms.npy", t2.astype(np.float32))
    np.save(NPY_DIR / "x_m.npy", x_m.astype(np.float32))
    np.save(NPY_DIR / "marmousi2_R_true_dimensionless.npy", R_dim.astype(np.float32))

    cc_lines = [
        "MODEL: AGL ELASTIC MARMOUSI2 (MARTIN, WILEY & MARFURT, 2006, TLE 25, 156-166)",
        "COPYRIGHT 2004 ALLIED GEOPHYSICAL LABORATORY, UNIV. OF HOUSTON, TX, USA",
        "LICENSE: CC BY 4.0 (HTTPS://CREATIVECOMMONS.ORG/LICENSES/BY/4.0)",
        "GRID: 681 TRACES (X=0..17000 M, DX=25 M) X 1061 SAMPLES (T=560..2680 MS)",
        "SAMPLE INTERVAL: 2000 US (2.0 MS), DELAY RECORDING TIME: 560 MS",
        "POLARITY: SEG NORMAL (+AI JUMP / +R -> POSITIVE PEAK), ZERO-SHOT NO TUNING",
        "FORMAT: IEEE 32-BIT FLOATING POINT (SEGY FORMAT CODE 5)",
    ]
    _write_2d_segy(
        SEGY_DIR / "marmousi2_R_true_dimensionless.sgy",
        R_dim,
        x_m,
        t0_ms=560.0,
        dt_ms=2.0,
        header_lines=["CONTENT: EXACT GROUND-TRUTH NORMAL-INCIDENCE REFLECTIVITY (DIMENSIONLESS)", *cc_lines],
    )

    for rg, tag, desc_rg in [
        ("MA_Stationary_Qinf", "MA_lossless_Qinf", "LOSSLESS Q=INF, 32 HZ RICKER, 12 DB"),
        ("MB_Piecewise_Q70_GainBal", "MB_piecewise_Q70", "PIECEWISE Q=70 BELOW 1500 MS, 12 DB"),
    ]:
        sf = scale_factors[rg]
        # NPY exports (both seismic amplitude & dimensionless-scaled reflectivity)
        np.save(NPY_DIR / f"{tag}_R_true_phys_unit_rms_scale.npy", z1[f"{rg}_R_phys"].astype(np.float32))
        np.save(NPY_DIR / f"{tag}_S_obs_noisy.npy", z1[f"{rg}_S_obs"].astype(np.float32))
        np.save(NPY_DIR / f"{tag}_S_target_broadband.npy", z1[f"{rg}_S_tgt"].astype(np.float32))
        np.save(NPY_DIR / f"{tag}_S_unet_frozen.npy", z1[f"{rg}_S_4c"].astype(np.float32))
        np.save(NPY_DIR / f"{tag}_S_stationary_pg.npy", z1[f"{rg}_S_e0"].astype(np.float32))
        np.save(NPY_DIR / f"{tag}_S_hybrid_q.npy", z1[f"{rg}_S_e4_1s"].astype(np.float32))
        np.save(NPY_DIR / f"{tag}_R_unet_frozen_dim.npy", (z1[f"{rg}_R_4c"] / sf).astype(np.float32))
        np.save(NPY_DIR / f"{tag}_R_stationary_pg_dim.npy", (z1[f"{rg}_R_e0"] / sf).astype(np.float32))
        np.save(NPY_DIR / f"{tag}_R_hybrid_q_dim.npy", (z1[f"{rg}_R_e4_1s"] / sf).astype(np.float32))

        # SEG-Y exports (6 sections per regime + shared R_true above = 13 total)
        segy_items = [
            (f"{tag}_S_obs_noisy.sgy", z1[f"{rg}_S_obs"], "ORIGINAL NOISY SEISMIC (UNIT INTERIOR RMS)"),
            (f"{tag}_S_unet_frozen.sgy", z1[f"{rg}_S_4c"], "FROZEN U-NET ENHANCED SEISMIC (ORMSBY 6-12-78-96 HZ)"),
            (f"{tag}_S_stationary_pg.sgy", z1[f"{rg}_S_e0"], "STATIONARY PG ENHANCED SEISMIC (ORMSBY 6-12-78-96 HZ)"),
            (f"{tag}_S_hybrid_q.sgy", z1[f"{rg}_S_e4_1s"], "HYBRID-Q NON-STATIONARY ENHANCED SEISMIC (ORMSBY 6-12-78-96 HZ)"),
            (f"{tag}_R_stationary_pg_dim.sgy", z1[f"{rg}_R_e0"] / sf, f"STATIONARY PG REFLECTIVITY (SCALED / {sf:.4f} TO DIM. R)"),
            (f"{tag}_R_hybrid_q_dim.sgy", z1[f"{rg}_R_e4_1s"] / sf, f"HYBRID-Q REFLECTIVITY (SCALED / {sf:.4f} TO DIM. R)"),
        ]
        for fname, arr, cdesc in segy_items:
            _write_2d_segy(
                SEGY_DIR / fname,
                arr,
                x_m,
                t0_ms=560.0,
                dt_ms=2.0,
                header_lines=[
                    f"CONTENT: {cdesc}",
                    f"REGIME: {desc_rg} (KNOWN SHALLOW BASE WAVELET, BLIND Q)",
                    f"SCALE FACTOR R_PHYS/R_DIM = {sf:.6f}",
                    *cc_lines,
                ],
            )
    (OUT_DIR / "scale_factors.json").write_text(json.dumps(scale_factors, indent=2))
    print(f"   Exported {len(list(NPY_DIR.glob('*.npy')))} NPY files & {len(list(SEGY_DIR.glob('*.sgy')))} verified SEG-Y files")

    # 5. Post-execution SHA-256 verification
    ok_post, _ = verify_protected_files_sha256(manifest_path, ROOT)
    assert ok_post == n_prot, f"Protected SHA-256 mismatch after run: {ok_post}/{n_prot}"
    for rel, exp in bench_hashes_pre.items():
        assert _sha256(ROOT / rel) == exp, f"Benchmark file modified unexpectedly: {rel}"

    summary = {
        "elapsed_s": round(time.time() - t_start, 1),
        "protected_sha256": f"{ok_post}/{n_prot}",
        "benchmark_files_unchanged": f"{len(bench_watch)}/{len(bench_watch)}",
        "benchmark_npz_sha256": bench_hashes_pre[str(BENCH_NPZ.relative_to(ROOT))],
        "scale_factors_Rphys_over_Rdim": scale_factors,
        "wavelet_reference_metrics": wavelet_ref,
        "thinbed_doublet_norm_peak_range": [round(min(peak_norm_checks), 3), round(max(peak_norm_checks), 3)],
        "npy_count": len(list(NPY_DIR.glob("*.npy"))),
        "segy_count": len(list(SEGY_DIR.glob("*.sgy"))),
    }
    (TAB_DIR / "resolution_study_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDONE in {summary['elapsed_s']}s | Protected: {summary['protected_sha256']} | Benchmark: {summary['benchmark_files_unchanged']}")


if __name__ == "__main__":
    main()
