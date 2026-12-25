"""Phase 2 diagnostic: stationary vs. Q-attenuated source wavelets and their spectra.

Usage:
    python scripts/plot_attenuation.py --config configs/base.yaml \
        [--times 0.2 0.5 1.0] [--overwrite] [key.path=value ...]

The source wavelet comes from ``wavelet``, and Q, tau convention and
normalization from ``physics.attenuation``. ``--times`` are two-way recording
times (s) for the shallow / middle / deep wavelets.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from seisres.physics.attenuation import attenuation_filter, q_wavelets_from_config  # noqa: E402
from seisres.physics.wavelets import amplitude_spectrum, dominant_frequency, time_axis, wavelet_from_config  # noqa: E402
from seisres.utils import get_logger, load_config, resolve_path  # noqa: E402

EDGE_WARN = 0.01  # warn if |w| at the wavelet ends exceeds 1% of its peak


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--times", type=float, nargs="+", default=[0.2, 0.5, 1.0],
                        help="two-way times (s) of the attenuated wavelets")
    parser.add_argument("--out", default="outputs/figures/phase2_attenuation.png")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing figure")
    parser.add_argument("overrides", nargs="*", help="config overrides, e.g. physics.attenuation.q=50.0")
    args = parser.parse_args()

    log = get_logger("seisres.plot_attenuation")
    cfg = load_config(args.config, overrides=args.overrides)
    out = resolve_path(args.out)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")

    dt = cfg["data"]["dt_ms"] / 1000.0
    att = cfg["physics"]["attenuation"]
    q = att["q"]
    w0 = wavelet_from_config(cfg["wavelet"], dt)
    wq = q_wavelets_from_config(cfg, args.times)
    t_ms = time_axis(len(w0), dt) * 1000.0

    curves = [("stationary (tau = 0)", w0, None)] + [
        (f"t = {t * 1000:g} ms", w, t) for t, w in zip(args.times, wq)
    ]
    colors = plt.cm.viridis(np.linspace(0.0, 0.85, len(curves)))
    a0_max = amplitude_spectrum(w0, dt)[1].max()

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    (ax_w, ax_wn), (ax_s, ax_db) = axes
    for (label, w, t), col in zip(curves, colors):
        freqs, amp = amplitude_spectrum(w, dt)
        fc = dominant_frequency(w, dt, "centroid")
        peak = np.max(np.abs(w))
        edge = max(abs(w[0]), abs(w[-1])) / peak
        if edge > EDGE_WARN:
            log.warning("%s: edge amplitude %.1f%% of peak - wavelet length %g ms may truncate it",
                        label, 100 * edge, cfg["wavelet"]["length_ms"])
        log.info("%-22s peak=%.3f  energy=%.3f  centroid=%.1f Hz  edge=%.2e",
                 label, peak, np.sum(w**2), fc, edge)
        full = f"{label} (peak {peak:.2f}, centroid {fc:.1f} Hz)"
        ax_w.plot(t_ms, w, color=col, label=full)
        ax_wn.plot(t_ms, w / peak, color=col, label=label)
        ax_s.plot(freqs, amp / a0_max, color=col, label=label)
        ax_db.plot(freqs, 20 * np.log10(np.maximum(amp / a0_max, 1e-12)), color=col, label=label)
        if t is not None:  # model filter exp(-pi f tau / Q), scaled for reference
            ax_s.plot(freqs, attenuation_filter(freqs, t, q), color=col, ls=":", lw=1)

    ax_w.set(title="Wavelets (true amplitude)", xlabel="Time (ms)", ylabel="Amplitude", xlim=(-100, 100))
    ax_wn.set(title="Wavelets (peak-normalized): broadening with depth", xlabel="Time (ms)",
              ylabel="Normalized amplitude", xlim=(-100, 100))
    ax_s.set(title="Amplitude spectra (dotted: exp(-pi f tau / Q))", xlabel="Frequency (Hz)",
             ylabel="Amplitude (re. stationary peak)", xlim=(0, 120), ylim=(0, 1.05))
    ax_db.set(title="Amplitude spectra (dB re. stationary peak)", xlabel="Frequency (Hz)",
              ylabel="dB", xlim=(0, 0.5 / dt), ylim=(-100, 3))
    ax_db.axhline(cfg["evaluation"]["bandwidth_db"], color="k", lw=0.8, ls="--", label="-10 dB")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    ax_w.legend(fontsize=8)
    ax_db.legend(fontsize=8)
    fig.suptitle(
        f"Phase 2: constant-Q amplitude attenuation  (Q = {q:g}, tau convention = {att['tau_convention']}, "
        f"dt = {dt * 1000:g} ms, wavelet length = {cfg['wavelet']['length_ms']:g} ms)"
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    log.info("Saved %s", out)


if __name__ == "__main__":
    main()
