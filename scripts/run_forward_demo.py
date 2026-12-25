"""Phase 3 diagnostic: reflectivity -> stationary vs. Q-attenuated seismic.

Usage:
    python scripts/run_forward_demo.py --config configs/base.yaml \
        [--nt 512] [--nx 128] [--overwrite] [key.path=value ...]

A simple dipping layered reflectivity section (seeded from
``experiment.seed``) is convolved with

* the stationary source wavelet ``W0`` (no attenuation), and
* the windowed Q wavelets from ``physics`` (non-stationary operator).

The figure shows both sections on one colour scale, a trace comparison and
amplitude spectra in shallow and deep time gates. The relative error of the
windowed operator against the exact per-reflector Q model is also logged.

This is a forward-operator diagnostic only. The reflectivity model is a
placeholder until the Phase 4 synthetic generator exists.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from seisres.physics.attenuation import attenuate_wavelet  # noqa: E402
from seisres.physics.forward import forward_setup_from_config, nonstationary_convolve  # noqa: E402
from seisres.physics.wavelets import wavelet_from_config  # noqa: E402
from seisres.utils import get_logger, load_config, resolve_path, set_seed  # noqa: E402


def dipping_layers(nt: int, nx: int, rng: np.random.Generator, n_layers: int = 40) -> np.ndarray:
    """Layered impedance with gentle linear dips -> reflectivity ``(nt, nx)``."""
    t = np.arange(nt)[:, None]
    x = np.arange(nx)[None, :]
    tops = np.sort(rng.uniform(0.02 * nt, 0.98 * nt, n_layers))
    dips = rng.uniform(-0.08, 0.08, n_layers)                 # samples per trace
    log_ai = np.full((nt, nx), np.log(5.0e6))
    for top, dip, step in zip(tops, dips, rng.normal(0.0, 0.08, n_layers)):
        log_ai = log_ai + step * (t >= top + dip * (x - nx / 2))
    ai = np.exp(log_ai)
    r = np.zeros_like(ai)
    r[1:] = (ai[1:] - ai[:-1]) / (ai[1:] + ai[:-1])
    return r


def exact_q_trace(r: np.ndarray, w0: np.ndarray, dt: float, q: float) -> np.ndarray:
    """Exact non-stationary model: each reflector s gets W(f, tau = s dt)."""
    nt, L = len(r), len(w0)
    c = L // 2                      # wavelet time zero (any parity)
    out = np.zeros(nt + L)
    idx = np.flatnonzero(r)
    if idx.size:
        ws = attenuate_wavelet(w0, dt, idx * dt, q)
        for s, w in zip(idx, ws):
            out[s : s + L] += r[s] * w  # sample m of w lands at output s - c + m
    return out[c : c + nt]


def gate_spectrum(sec: np.ndarray, i0: int, i1: int, dt: float, nfft: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Mean amplitude spectrum of a Hann-tapered time gate ``[i0, i1)`` over all traces."""
    g = sec[i0:i1] * np.hanning(i1 - i0)[:, None]
    return np.fft.rfftfreq(nfft, dt), np.abs(np.fft.rfft(g, n=nfft, axis=0)).mean(axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--nt", type=int, default=512)
    parser.add_argument("--nx", type=int, default=128)
    parser.add_argument("--out", default="outputs/figures/phase3_forward.png")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing figure")
    parser.add_argument("overrides", nargs="*", help="config overrides, e.g. physics.window_ms=40.0")
    args = parser.parse_args()

    log = get_logger("seisres.forward_demo")
    cfg = load_config(args.config, overrides=args.overrides)
    out = resolve_path(args.out)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    set_seed(cfg["experiment"]["seed"])
    rng = np.random.default_rng(cfg["experiment"]["seed"])

    nt, nx = args.nt, args.nx
    setup = forward_setup_from_config(cfg, nt)
    dt, q = setup["dt"], cfg["physics"]["attenuation"]["q"]
    w0 = wavelet_from_config(cfg["wavelet"], dt)

    r = dipping_layers(nt, nx, rng)
    r_t = torch.from_numpy(r)[None, None]                       # (1, 1, T, X)
    d_stat = nonstationary_convolve(r_t, torch.from_numpy(w0)[None], setup["window_len"], setup["overlap"])
    d_q = nonstationary_convolve(r_t, torch.from_numpy(setup["wavelets"]), setup["window_len"], setup["overlap"],
                                 blend=setup["blend"])
    d_stat, d_q = d_stat[0, 0].numpy(), d_q[0, 0].numpy()

    ix = nx // 2
    exact = exact_q_trace(r[:, ix], w0, dt, q)
    rel_err = np.linalg.norm(d_q[:, ix] - exact) / np.linalg.norm(exact)
    log.info("windows: N=%d, window=%g ms, overlap=%g, blend=%s, Q=%g", len(setup["wavelets"]),
             cfg["physics"]["window_ms"], setup["overlap"], setup["blend"], q)
    log.info("windowed vs exact per-reflector Q model (trace %d): relative error %.2e", ix, rel_err)

    t_ms = np.arange(nt) * dt * 1000
    ext = (0, nx - 1, t_ms[-1], 0)
    clip = np.percentile(np.abs(d_stat), 99)
    rclip = np.percentile(np.abs(r), 99.5)

    fig = plt.figure(figsize=(16, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 4)
    panels = [
        (r, rclip, "1. Reflectivity", "gray_r"),
        (d_stat, clip, "2. Stationary seismic (W0)", "seismic"),
        (d_q, clip, f"3. Q-attenuated seismic (Q = {q:g})", "seismic"),
        (d_q - d_stat, clip, "Difference (3 - 2)", "seismic"),
    ]
    for i, (sec, vmax, title, cmap) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        im = ax.imshow(sec, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax, extent=ext, interpolation="none")
        ax.set(title=title, xlabel="Trace", ylabel="TWT (ms)")
        fig.colorbar(im, ax=ax, shrink=0.8)

    ax = fig.add_subplot(gs[1, 0:2])
    ax.plot(t_ms, d_stat[:, ix], lw=1, label="stationary")
    ax.plot(t_ms, d_q[:, ix], lw=1, label="Q-attenuated (windowed operator)")
    ax.plot(t_ms, exact, "k:", lw=0.8, label=f"exact per-reflector Q (rel. err {rel_err:.1e})")
    ax.set(title=f"Trace {ix}", xlabel="TWT (ms)", ylabel="Amplitude", xlim=(0, t_ms[-1]))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    gates = [(0, nt // 4, "shallow"), (3 * nt // 4, nt, "deep")]
    ax = fig.add_subplot(gs[1, 2:4])
    for (i0, i1, name), ls in zip(gates, ("-", "--")):
        label = f"{name} {t_ms[i0]:.0f}-{t_ms[i1 - 1]:.0f} ms"
        f, a_s = gate_spectrum(d_stat, i0, i1, dt)
        _, a_q = gate_spectrum(d_q, i0, i1, dt)
        ax.plot(f, a_s, ls, color="C0", label=f"stationary, {label}")
        ax.plot(f, a_q, ls, color="C1", label=f"Q-attenuated, {label}")
    ax.set(title="4. Mean amplitude spectra by time gate", xlabel="Frequency (Hz)", ylabel="Amplitude",
           xlim=(0, 120))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle(
        f"Phase 3: forward operator  (dt = {dt * 1000:g} ms, window = {cfg['physics']['window_ms']:g} ms, "
        f"overlap = {setup['overlap']:g}, blend = {setup['blend']}, Q = {q:g}; same colour scale for 2-4)"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    log.info("Saved %s", out)


if __name__ == "__main__":
    main()
