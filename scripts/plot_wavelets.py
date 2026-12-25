"""Phase 1 diagnostic: plot the configured source and target wavelets and their spectra.

Usage:
    python scripts/plot_wavelets.py --config configs/base.yaml [--overwrite] [key.path=value ...]

Wavelet parameters come from the ``wavelet`` (observed-data source wavelet)
and ``target_wavelet`` (broadband display wavelet) config sections.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from seisres.physics.wavelets import (  # noqa: E402
    amplitude_spectrum,
    dominant_frequency,
    time_axis,
    wavelet_from_config,
)
from seisres.utils import get_logger, load_config, resolve_path  # noqa: E402


def build_wavelet(section: dict[str, Any], kind: str, dt: float) -> tuple[np.ndarray, str]:
    """Peak-normalized wavelet of the requested kind, plus a plot label."""
    w = wavelet_from_config(section, dt, kind=kind)
    if kind == "ricker":
        label = f"Ricker {section['ricker']['frequency_hz']:g} Hz"
    else:
        c = section["ormsby"]
        label = f"Ormsby {c['f1']:g}-{c['f2']:g}-{c['f3']:g}-{c['f4']:g} Hz"
    phase = section.get("phase_deg", 0.0)
    return w, (f"{label}, {phase:g} deg" if phase else label)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--out", default="outputs/figures/phase1_wavelets.png")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing figure")
    parser.add_argument("overrides", nargs="*", help="config overrides, e.g. wavelet.ricker.frequency_hz=25.0")
    args = parser.parse_args()

    log = get_logger("seisres.plot_wavelets")
    cfg = load_config(args.config, overrides=args.overrides)
    dt = cfg["data"]["dt_ms"] / 1000.0
    out = resolve_path(args.out)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")

    entries = []
    for section_name in ("wavelet", "target_wavelet"):
        section = cfg[section_name]
        for kind in ("ricker", "ormsby"):
            w, label = build_wavelet(section, kind, dt)
            role = "source" if section_name == "wavelet" else "target"
            entries.append((f"{role}: {label}", w, section_name == "wavelet"))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for label, w, is_source in entries:
        ls = "-" if is_source else "--"
        t_ms = time_axis(len(w), dt) * 1000.0
        freqs, amp = amplitude_spectrum(w, dt)
        _, amp_db = amplitude_spectrum(w, dt, db=True)
        fpk = dominant_frequency(w, dt, "peak")
        fc = dominant_frequency(w, dt, "centroid")
        axes[0].plot(t_ms, w, ls, label=label)
        axes[1].plot(freqs, amp / amp.max(), ls, label=f"{label}\n(peak {fpk:.1f} Hz, centroid {fc:.1f} Hz)")
        axes[2].plot(freqs, amp_db, ls, label=label)
        log.info("%-40s n=%d  peak=%.2f Hz  centroid=%.2f Hz", label, len(w), fpk, fc)

    axes[0].set(xlabel="Time (ms)", ylabel="Amplitude (peak-normalized)", title="Wavelets", xlim=(-80, 80))
    axes[1].set(xlabel="Frequency (Hz)", ylabel="Normalized amplitude", title="Amplitude spectra", xlim=(0, 150))
    axes[2].set(xlabel="Frequency (Hz)", ylabel="Amplitude (dB re. max)", title="Amplitude spectra (dB)",
                xlim=(0, 1 / (2 * dt)), ylim=(-80, 3))
    axes[2].axhline(cfg["evaluation"]["bandwidth_db"], color="k", lw=0.8, ls=":", label="-10 dB")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7)
    axes[2].legend(fontsize=7)
    fig.suptitle(f"Phase 1 wavelet diagnostics (dt = {dt * 1000:g} ms; solid = source, dashed = target)")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    log.info("Saved %s", Path(out))


if __name__ == "__main__":
    main()
