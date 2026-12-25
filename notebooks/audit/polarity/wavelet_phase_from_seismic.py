"""Data-driven constant-phase estimate of the F3 seismic wavelet (no wells needed).

Method (Levy & Oldenburg 1987, kurtosis/varimax phase): rotate each trace by a constant phase
phi (cos(phi)*s - sin(phi)*H[s]); reflectivity is sparse/non-Gaussian, a wavelet-phase error
makes the data "more Gaussian", so the rotation that MAXIMISES excess kurtosis estimates the
residual constant phase. Identifiable only mod 180 deg (kurtosis is invariant to sign flip)
-> this says NOTHING about polarity.

Validation: synthetic sparse-reflectivity data with KNOWN wavelet phase (positive control) and a
Gaussian-reflectivity negative control. Then apply to the four well inlines of F3.
Output: notebooks/audit/polarity/phase_estimates.csv, phase_scan.png, summary.json
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.signal import hilbert
import segyio

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SEGY = ROOT / "data/f3/raw/Seismic_data.sgy"
PH = np.arange(-90, 91, 5)  # degrees; period of the metric is 180
rng = np.random.default_rng(20261212)


def rotate(S, deg):
    """S: (nt, ntr). Constant-phase rotation by deg (applies to analytic signal)."""
    A = hilbert(S, axis=0)
    ph = np.deg2rad(deg)
    return A.real * np.cos(ph) - A.imag * np.sin(ph)


def ex_kurt(x):
    x = x - x.mean()
    v = (x**2).mean()
    return float((x**4).mean() / v**2 - 3.0)


def phase_scan(S, t0=60, t1=-60):
    """Return kurtosis for each rotation phi; S: (nt, ntr). Edges trimmed to avoid Hilbert wrap."""
    S = S / (np.abs(S).std(axis=0, keepdims=True) + 1e-12)
    k = []
    A = hilbert(S, axis=0)
    for d in PH:
        r = A.real * np.cos(np.deg2rad(d)) - A.imag * np.sin(np.deg2rad(d))
        k.append(ex_kurt(r[t0:t1]))
    return np.array(k)


def peak_phase(k):
    """Phase rotation maximising kurtosis, parabolic refinement. The data are rotated by +phi to
    reach max kurtosis => residual wavelet phase = -phi (wavelet phase relative to zero phase)."""
    i = int(np.argmax(k))
    if 0 < i < len(k) - 1:
        a, b, c = k[i - 1], k[i], k[i + 1]
        den = a - 2 * b + c
        off = 0.5 * (a - c) / den if den != 0 else 0.0
    else:
        off = 0.0
    return float(PH[i] + off * (PH[1] - PH[0]))


def ricker(f, dt, n=129):
    t = (np.arange(n) - n // 2) * dt
    a = (np.pi * f * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def rot_wavelet(w, deg):
    A = hilbert(w)
    ph = np.deg2rad(deg)
    return A.real * np.cos(ph) - A.imag * np.sin(ph)


def synth(nt, ntr, w, kind, snr=8.0):
    if kind == "laplace_sparse":  # sparse, heavy-tailed
        r = rng.laplace(size=(nt, ntr)) * (rng.random((nt, ntr)) < 0.25)
    elif kind == "laplace_dense":
        r = rng.laplace(size=(nt, ntr))
    else:
        r = rng.normal(size=(nt, ntr))
    s = np.apply_along_axis(lambda a: np.convolve(a, w, mode="same"), 0, r)
    s += rng.normal(size=s.shape) * s.std() / snr
    return s


def main():
    rows = []
    # ---------------- validation on synthetics (dt = 4 ms, F3-like band) ----------------
    for kind in ["laplace_sparse", "laplace_dense", "gaussian"]:
        for f in (30.0, 45.0):
            for true_ph in (-60, -30, 0, 30, 60, 90):
                w = rot_wavelet(ricker(f, 0.004), true_ph)
                est = []
                for rep in range(5):
                    S = synth(400, 100, w, kind)
                    k = phase_scan(S)
                    est.append(-peak_phase(k))  # wavelet phase = - rotation needed
                est = np.array(est)
                # fold to (-90, 90] (mod 180)
                est = (est + 90) % 180 - 90
                tp = (true_ph + 90) % 180 - 90
                err = (est - tp + 90) % 180 - 90
                rows.append(dict(kind="synthetic:" + kind, f_peak=f, true_phase=true_ph,
                                 est_mean=float(est.mean()), err_mean=float(err.mean()),
                                 err_sd=float(err.std()), kurt_range=float(np.ptp(k))))
    # ---------------- F3 real data ----------------
    wells = {"F02-1": 362, "F03-2": 722, "F03-4": 442, "F06-1": 244}
    xl_ranges = {362: (300, 1250), 722: (664, 1250), 442: (300, 1250), 244: (300, 1250)}
    res_real = []
    with segyio.open(str(SEGY), "r", ignore_geometry=True) as f:
        il = f.attributes(segyio.TraceField.INLINE_3D)[:]
        xlh = f.attributes(segyio.TraceField.CROSSLINE_3D)[:]
        dt = segyio.tools.dt(f) / 1000.0
        assert abs(dt - 4.0) < 1e-6, dt
        for well, line in wells.items():
            idx = np.where(il == line)[0]
            idx = idx[np.argsort(xlh[idx])]
            S = np.stack([f.trace[i] for i in idx], axis=1).astype(float)  # (462, ntr)
            xl = xlh[idx]
            tt = np.arange(S.shape[0]) * dt
            for (ta, tb) in [(400, 1200), (600, 1000), (1000, 1500)]:
                m = (tt >= ta) & (tt < tb)
                Sw = S[m]
                ok = np.abs(Sw).max(axis=0) > 0
                Sw = Sw[:, ok]
                xlw = xl[ok]
                k = phase_scan(Sw, t0=3, t1=-3)
                full = -peak_phase(k)
                # spatial blocks of 100 traces -> spread
                blocks = []
                for s0 in range(0, Sw.shape[1] - 99, 100):
                    kb = phase_scan(Sw[:, s0:s0 + 100], t0=3, t1=-3)
                    blocks.append(-peak_phase(kb))
                blocks = (np.array(blocks) + 90) % 180 - 90
                full = (full + 90) % 180 - 90
                res_real.append(dict(kind="F3", well=well, inline=line, win_ms=f"{ta}-{tb}",
                                     n_traces=int(Sw.shape[1]), wavelet_phase_est_deg=float(full),
                                     block_median=float(np.median(blocks)),
                                     block_sd=float(blocks.std()), n_blocks=len(blocks),
                                     kurt_at_0=float(k[list(PH).index(0)]),
                                     kurt_max=float(k.max()), kurt_range=float(np.ptp(k))))
                np.save(OUT / f"_scan_{well}_{ta}_{tb}.npy", k)
    import pandas as pd
    pd.DataFrame(rows).to_csv(OUT / "phase_validation_synthetic.csv", index=False)
    pd.DataFrame(res_real).to_csv(OUT / "phase_estimates_f3.csv", index=False)
    print(pd.DataFrame(rows).groupby(["kind", "f_peak"])[["err_mean", "err_sd"]].agg(
        lambda x: np.abs(x).mean()).round(1))
    print(pd.DataFrame(res_real).round(2).to_string())


if __name__ == "__main__":
    main()

