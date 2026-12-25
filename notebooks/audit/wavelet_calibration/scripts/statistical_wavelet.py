"""Task 2: Autocorrelation-based statistical wavelet extraction across all four F3 wells.

Method
------
By the Wiener-Khinchin theorem, the Fourier transform of the trace autocorrelation is the
power spectral density:
    P_s(f) = |W(f)|^2 |R(f)|^2 + P_n(f).
Under the *white-reflectivity* (|R(f)| = const), *zero-phase* (arg W(f) = 0), and
*high-SNR* assumptions, the statistical wavelet amplitude spectrum is proportional to
sqrt(P_s(f)).

Limitations (documented explicitly in outputs):
  1. Phase is ASSUMED zero — true wavelet phase and polarity are NOT recoverable from
     second-order statistics (autocorrelation / power spectrum).
  2. Real North Sea clastic reflectivity is typically *blue* (|R(f)| increases with f),
     which biases the statistical wavelet peak/centroid frequency HIGH relative to the true
     source wavelet.
  3. Seismic attenuation (Q) makes the effective wavelet non-stationary with time/depth.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly, windows

from seisres.welltie import io as wt_io
from seisres.welltie import pipeline, wavelet as wt_wavelet

WELLS = ["F02-1", "F03-2", "F03-4", "F06-1"]

EXTRACTION_WINDOWS = [
    ("600_1300ms", 600.0, 1300.0),   # Primary: clinoform target & checkshot-bounded overlap
    ("400_1200ms", 400.0, 1200.0),   # Shallow-to-mid
    ("600_1500ms", 600.0, 1500.0),   # Mid-to-deep
    ("400_1600ms", 400.0, 1600.0),   # Broad full section
    ("1000_1700ms", 1000.0, 1700.0), # Deep (attenuation diagnostic)
]

WAVELET_LENGTHS = [21, 31, 41, 51]  # 84, 124, 164, 204 ms at dt = 4 ms


def extract_acf_wavelet(
    traces_2d: np.ndarray,
    dt_ms: float = 4.0,
    w_len: int = 31,
    max_lag: int | None = None,
    smooth_hz: float = 6.0,
    taper_alpha: float = 0.25,
    nfft: int = 512,
) -> dict:
    """Autocorrelation-based zero-phase statistical wavelet extraction.

    Parameters
    ----------
    traces_2d : ndarray, shape (nt, ntr)
        Windowed seismic traces around the well(s).
    dt_ms : float
        Sampling interval in milliseconds (4.0 ms native for F3).
    w_len : int
        Odd wavelet length in samples.
    max_lag : int, optional
        Half-length of autocorrelation lag window in samples.
    smooth_hz : float
        Frequency-domain Hanning smoothing bandwidth (Hz) applied to the amplitude spectrum.
    """
    assert w_len % 2 == 1, f"w_len must be odd, got {w_len}"
    X = np.asarray(traces_2d, float)
    if X.ndim == 1:
        X = X[:, None]
    nt, ntr = X.shape
    if max_lag is None:
        max_lag = min(nt // 2 - 1, max(w_len, 41))

    # Detrend (mean remove) and Tukey-taper each trace before computing biased ACF
    Xm = X - np.mean(X, axis=0, keepdims=True)
    trace_win = windows.tukey(nt, alpha=0.2)[:, None]
    Xw = Xm * trace_win

    acf_sum = np.zeros(2 * max_lag + 1, dtype=float)
    n_used = 0
    for j in range(ntr):
        tr = Xw[:, j]
        if not np.all(np.isfinite(tr)):
            continue
        v = float(np.var(tr))
        if v <= 0.0:
            continue
        full = np.correlate(tr, tr, mode="full")
        mid = nt - 1
        acf_sum += full[mid - max_lag : mid + max_lag + 1] / (nt * v)
        n_used += 1
    if n_used == 0:
        raise RuntimeError("No finite non-zero traces for autocorrelation wavelet extraction.")

    acf_mean = acf_sum / n_used
    acf_mean /= acf_mean[max_lag]
    acf_lags_ms = (np.arange(2 * max_lag + 1) - max_lag) * dt_ms

    # Window ACF with Hann lag window (Blackman-Tukey spectral estimator -> smooth PSD >= 0)
    lag_win = windows.hann(len(acf_mean))
    acf_tapered = acf_mean * lag_win

    # Zero-pad with lag 0 at index 0
    pad = np.zeros(nfft, dtype=float)
    pad[: max_lag + 1] = acf_tapered[max_lag:]
    pad[nfft - max_lag :] = acf_tapered[:max_lag]
    psd_raw = np.maximum(np.real(np.fft.rfft(pad)), 0.0)
    freqs_hz = np.fft.rfftfreq(nfft, d=dt_ms / 1000.0)
    amp_raw = np.sqrt(psd_raw)

    # Frequency-domain smoothing of amplitude spectrum
    amp_smooth = amp_raw.copy()
    if smooth_hz and smooth_hz > 0:
        df = freqs_hz[1] - freqs_hz[0]
        k = max(1, int(round(smooth_hz / df)))
        if k % 2 == 0:
            k += 1
        if k >= 3:
            ker = np.hanning(k + 2)[1:-1]
            ker /= ker.sum()
            amp_smooth = np.convolve(np.pad(amp_raw, k // 2, mode="edge"), ker, mode="valid")

    # Zero-phase inverse FFT + edge taper + peak normalization
    wf = np.fft.fftshift(np.fft.irfft(amp_smooth, n=nfft))
    c, h = nfft // 2, w_len // 2
    w = wf[c - h : c + h + 1] * windows.tukey(w_len, alpha=taper_alpha)
    w /= np.max(np.abs(w)) + 1e-30

    # Spectral metrics of the final truncated/tapered wavelet
    f_w, W_f = wt_wavelet.spectrum(w, dt_ms, nfft=1024)
    bm = wt_wavelet.band_metrics(f_w, np.abs(W_f), drop_db=6.0)
    t_ms = (np.arange(w_len) - h) * dt_ms

    return {
        "wavelet": w,
        "t_ms": t_ms,
        "dt_ms": dt_ms,
        "n_traces": n_used,
        "acf_mean": acf_mean,
        "acf_tapered": acf_tapered,
        "acf_lags_ms": acf_lags_ms,
        "freqs_hz": freqs_hz,
        "amp_raw": amp_raw,
        "amp_smooth": amp_smooth,
        "spec_freqs_hz": f_w,
        "spec_amp": np.abs(W_f) / (np.max(np.abs(W_f)) + 1e-30),
        "band_metrics": bm,
    }


def resample_wavelet_4ms_to_2ms(w_4ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Band-limited polyphase upsampling from 4 ms (length L) to 2 ms (length 2*L - 1),
    preserving exact zero-lag centre alignment (no half-sample shift).
    """
    L = len(w_4ms)
    assert L % 2 == 1
    # Pad symmetrically so edge transients stay away from wavelet support
    pad = L
    wp = np.pad(w_4ms, (pad, pad))
    up = resample_poly(wp, up=2, down=1)
    # Sample k at 4 ms maps to sample 2*k at 2 ms
    c2 = 2 * (pad + L // 2)
    h2 = L - 1  # yields 2*L - 1 samples spanning exact same time range [-(L//2)*4, +(L//2)*4]
    w_2ms = up[c2 - h2 : c2 + h2 + 1]
    w_2ms = w_2ms / (np.max(np.abs(w_2ms)) + 1e-30)
    t_2ms = (np.arange(len(w_2ms)) - h2) * 2.0
    return w_2ms, t_2ms


def load_well_traces(cfg: pipeline.WellTieConfig, well: str, t0_ms: float, t1_ms: float, radius: int = 5) -> np.ndarray:
    """Extract (nt, ntr) matrix of traces within +-radius IL/XL around well."""
    src = pipeline.well_sources(cfg, well)
    seis = wt_io.read_seismic_neighbourhood(src["seismic"])
    st = seis["times_ms"]
    m = (st >= t0_ms) & (st <= t1_ms)
    ic, xc = seis["inline"], seis["crossline"]
    cols = []
    for k, tr in sorted(seis["traces"].items()):
        il, xl = wt_io.parse_trace_key(k)
        if abs(il - ic) <= radius and abs(xl - xc) <= radius:
            cols.append(tr[m])
    return np.column_stack(cols)


def run_task2_statistical(root: Path, out_dir: Path) -> dict:
    cfg = pipeline.load_config(root=root)
    wav_dir = out_dir / "wavelets"
    tab_dir = out_dir / "tables"
    wav_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    # Reference external statistical wavelets for comparison
    p_od = root / "data/f3/raw/opendtect/Seismics/stat_120.wvlt"
    w_od_raw = np.array([float(x) for x in p_od.read_text().split("!")[-2].splitlines() if x.strip()])
    w_od_norm = w_od_raw / np.max(np.abs(w_od_raw))  # negative central peak (reversed)
    w_od_pos = -w_od_norm

    w_prev_f3 = np.load(root / "wavelets/wavelet_statistical_F3.npy")
    w_prev_f3 = w_prev_f3 / np.max(np.abs(w_prev_f3))

    rows = []
    extracted: dict[tuple, dict] = {}

    # 1. All wells + POOLED across all extraction windows at primary L=31 (124 ms)
    for wname, t0, t1 in EXTRACTION_WINDOWS:
        per_well_mats = []
        for well in WELLS:
            mat = load_well_traces(cfg, well, t0, t1, radius=5)  # 11x11 = 121 traces
            per_well_mats.append(mat)
            res = extract_acf_wavelet(mat, dt_ms=4.0, w_len=31)
            extracted[(well, wname, 31)] = res
            bm = res["band_metrics"]
            rows.append(
                dict(
                    group=well,
                    window=wname,
                    t_start_ms=t0,
                    t_end_ms=t1,
                    win_len_ms=t1 - t0,
                    w_len_samples=31,
                    w_len_ms=124.0,
                    aperture="11x11 (121 tr)",
                    n_traces=res["n_traces"],
                    f_peak_hz=bm["f_peak_hz"],
                    f_lo_6db_hz=bm["f_lo_hz"],
                    f_hi_6db_hz=bm["f_hi_hz"],
                    bandwidth_6db_hz=bm["bandwidth_hz"],
                    f_centroid_hz=bm["f_centroid_hz"],
                    corr_vs_neg_stat120=float(np.corrcoef(res["wavelet"], w_od_pos)[0, 1]),
                    corr_vs_prev_statF3=float(np.corrcoef(res["wavelet"], w_prev_f3)[0, 1]),
                )
            )
        pooled_mat = np.hstack(per_well_mats)
        res_p = extract_acf_wavelet(pooled_mat, dt_ms=4.0, w_len=31)
        extracted[("POOLED", wname, 31)] = res_p
        bm = res_p["band_metrics"]
        rows.append(
            dict(
                group="POOLED",
                window=wname,
                t_start_ms=t0,
                t_end_ms=t1,
                win_len_ms=t1 - t0,
                w_len_samples=31,
                w_len_ms=124.0,
                aperture="4x11x11 (484 tr)",
                n_traces=res_p["n_traces"],
                f_peak_hz=bm["f_peak_hz"],
                f_lo_6db_hz=bm["f_lo_hz"],
                f_hi_6db_hz=bm["f_hi_hz"],
                bandwidth_6db_hz=bm["bandwidth_hz"],
                f_centroid_hz=bm["f_centroid_hz"],
                corr_vs_neg_stat120=float(np.corrcoef(res_p["wavelet"], w_od_pos)[0, 1]),
                corr_vs_prev_statF3=float(np.corrcoef(res_p["wavelet"], w_prev_f3)[0, 1]),
            )
        )

    # 2. Wavelet-length sensitivity on primary window (600-1300 ms, POOLED)
    pooled_prim = np.hstack([load_well_traces(cfg, w, 600.0, 1300.0, radius=5) for w in WELLS])
    for L in WAVELET_LENGTHS:
        if L == 31:
            continue
        res_L = extract_acf_wavelet(pooled_prim, dt_ms=4.0, w_len=L)
        extracted[("POOLED", "600_1300ms", L)] = res_L
        bm = res_L["band_metrics"]
        # Compare central 31 samples to L=31 pooled
        w31_ref = extracted[("POOLED", "600_1300ms", 31)]["wavelet"]
        c_min = min(L, 31)
        wA = res_L["wavelet"][L // 2 - c_min // 2 : L // 2 + c_min // 2 + 1]
        wB = w31_ref[31 // 2 - c_min // 2 : 31 // 2 + c_min // 2 + 1]
        rows.append(
            dict(
                group="POOLED",
                window="600_1300ms",
                t_start_ms=600.0,
                t_end_ms=1300.0,
                win_len_ms=700.0,
                w_len_samples=L,
                w_len_ms=float(L * 4.0),
                aperture="4x11x11 (484 tr)",
                n_traces=res_L["n_traces"],
                f_peak_hz=bm["f_peak_hz"],
                f_lo_6db_hz=bm["f_lo_hz"],
                f_hi_6db_hz=bm["f_hi_hz"],
                bandwidth_6db_hz=bm["bandwidth_hz"],
                f_centroid_hz=bm["f_centroid_hz"],
                corr_vs_neg_stat120=float(np.corrcoef(wA, w_od_pos[15 - c_min // 2 : 15 + c_min // 2 + 1])[0, 1]),
                corr_vs_prev_statF3=float(np.corrcoef(wA, wB)[0, 1]),
            )
        )

    # 3. Spatial aperture check: 5x5 (25 tr/well = 100 tr) vs 11x11 (484 tr) on 600-1300 ms
    pooled_5x5 = np.hstack([load_well_traces(cfg, w, 600.0, 1300.0, radius=2) for w in WELLS])
    res_5x5 = extract_acf_wavelet(pooled_5x5, dt_ms=4.0, w_len=31)
    corr_5x5_vs_11x11 = float(
        np.corrcoef(res_5x5["wavelet"], extracted[("POOLED", "600_1300ms", 31)]["wavelet"])[0, 1]
    )

    # 4. Cross-check ACF method vs Welch PSD method (seisres.welltie.wavelet.stat_wavelet)
    w_welch = wt_wavelet.stat_wavelet([pooled_prim[:, j] for j in range(pooled_prim.shape[1])], 4.0, 31, nperseg=64)
    corr_acf_vs_welch = float(
        np.corrcoef(extracted[("POOLED", "600_1300ms", 31)]["wavelet"], w_welch)[0, 1]
    )

    # 5. Cross-well similarity matrix (600-1300 ms, L=31)
    labels = WELLS + ["POOLED", "OpendTect_-stat120", "Prev_stat_F3"]
    vecs = [extracted[(w, "600_1300ms", 31)]["wavelet"] for w in WELLS] + [
        extracted[("POOLED", "600_1300ms", 31)]["wavelet"],
        w_od_pos,
        w_prev_f3,
    ]
    sim_df = pd.DataFrame(np.corrcoef(vecs), index=labels, columns=labels)

    # Save tables
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(tab_dir / "task2_statistical_wavelet_summary.csv", index=False)
    sim_df.to_csv(tab_dir / "task2_statistical_wavelet_similarity_matrix.csv")

    # Save primary pooled statistical wavelet (4 ms and 2 ms) + per-well & per-window archive
    prim = extracted[("POOLED", "600_1300ms", 31)]
    w_prim_4ms = prim["wavelet"]
    w_prim_2ms, t_prim_2ms = resample_wavelet_4ms_to_2ms(w_prim_4ms)

    np.save(wav_dir / "stat_pooled_600_1300ms_4ms.npy", w_prim_4ms)
    np.save(wav_dir / "stat_pooled_600_1300ms_2ms.npy", w_prim_2ms)
    pd.DataFrame({"lag_ms": prim["t_ms"], "amplitude_zero_phase_pos_peak": w_prim_4ms}).to_csv(
        wav_dir / "stat_pooled_600_1300ms_4ms.csv", index=False
    )
    pd.DataFrame({"lag_ms": t_prim_2ms, "amplitude_zero_phase_pos_peak": w_prim_2ms}).to_csv(
        wav_dir / "stat_pooled_600_1300ms_2ms.csv", index=False
    )

    # Save full NPZ bundle for plotting & downstream scripts
    bundle = {
        "t_ms_31": prim["t_ms"],
        "w_pooled_600_1300_31": w_prim_4ms,
        "w_pooled_600_1300_2ms": w_prim_2ms,
        "t_2ms": t_prim_2ms,
        "w_welch_600_1300_31": w_welch,
        "w_od_stat120_raw_negpeak": w_od_norm,
        "w_od_stat120_pospeak": w_od_pos,
        "w_prev_stat_F3": w_prev_f3,
        "acf_lags_ms": prim["acf_lags_ms"],
        "acf_pooled_mean": prim["acf_mean"],
        "acf_pooled_tapered": prim["acf_tapered"],
        "freqs_hz": prim["freqs_hz"],
        "amp_pooled_raw": prim["amp_raw"],
        "amp_pooled_smooth": prim["amp_smooth"],
    }
    for well in WELLS:
        r = extracted[(well, "600_1300ms", 31)]
        bundle[f"w_{well}_600_1300"] = r["wavelet"]
        bundle[f"acf_{well}_600_1300"] = r["acf_mean"]
        bundle[f"amp_{well}_600_1300"] = r["amp_smooth"]
    for wname, _, _ in EXTRACTION_WINDOWS:
        r = extracted[("POOLED", wname, 31)]
        bundle[f"w_pooled_{wname}"] = r["wavelet"]
        bundle[f"amp_pooled_{wname}"] = r["amp_smooth"]
    for L in WAVELET_LENGTHS:
        r = extracted[("POOLED", "600_1300ms", L)]
        bundle[f"w_pooled_len{L}"] = r["wavelet"]
        bundle[f"t_ms_len{L}"] = r["t_ms"]
    np.savez_compressed(wav_dir / "statistical_wavelets_bundle.npz", **bundle)

    meta = {
        "method": "Autocorrelation-based zero-phase statistical wavelet (Blackman-Tukey / Wiener-Khinchin)",
        "primary_window_ms": [600.0, 1300.0],
        "primary_length_samples": 31,
        "primary_length_ms": 124.0,
        "dt_ms": 4.0,
        "n_traces_pooled": int(prim["n_traces"]),
        "spectrum_smooth_hz": 6.0,
        "primary_band_metrics": prim["band_metrics"],
        "corr_acf_vs_welch_method": round(corr_acf_vs_welch, 5),
        "corr_5x5_vs_11x11_aperture": round(corr_5x5_vs_11x11, 5),
        "corr_vs_opendtect_neg_stat120": round(float(np.corrcoef(w_prim_4ms, w_od_pos)[0, 1]), 5),
        "corr_vs_prev_stat_F3": round(float(np.corrcoef(w_prim_4ms, w_prev_f3)[0, 1]), 5),
        "assumptions_and_limitations": [
            "Zero phase is ASSUMED; autocorrelation is completely phase-blind and sign-blind (polarity unidentifiable).",
            "White reflectivity is ASSUMED; F3 clastic reflectivity is blue (amplitude rises with frequency), biasing the statistical peak frequency (~58-60 Hz) higher than the true source wavelet (~35 Hz).",
            "Stationarity is ASSUMED within each window; deeper windows (1000-1700 ms) show ~10 Hz lower spectral centroid due to attenuation and stratigraphy.",
            "Saved with positive central peak by mathematical convention; polarity MUST be calibrated independently from wells or processing metadata.",
        ],
    }
    (wav_dir / "statistical_wavelet_metadata.json").write_text(json.dumps(meta, indent=2))
    return {"meta": meta, "summary": summary_df, "similarity": sim_df, "extracted": extracted}


if __name__ == "__main__":
    ROOT = pipeline.find_project_root()
    OUT = ROOT / "notebooks/audit/wavelet_calibration"
    out = run_task2_statistical(ROOT, OUT)
    print("Task 2 complete.")
    print(json.dumps(out["meta"], indent=2))
    print("\nCross-well similarity matrix (600-1300 ms, L=31):")
    print(out["similarity"].round(4).to_string())
