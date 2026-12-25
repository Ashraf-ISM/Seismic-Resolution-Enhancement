"""Seismic wavelets: generation, phase rotation, normalization and spectra.

Each operation has a NumPy reference implementation (``float64``) and a
PyTorch counterpart (suffix ``_torch``) that is differentiable with respect to
its continuous parameters (frequency, corner frequencies, phase) and inputs.

Conventions
-----------
Units
    Time in seconds, frequency in Hz. ``dt`` is always an explicit argument;
    configs store milliseconds and callers convert.
Length and centring
    A wavelet of ``length`` seconds has ``n = round(length / dt)`` samples.
    Time zero is at sample index ``c = n // 2`` for both parities, i.e.
    ``t_k = (k - n // 2) * dt``:

    * odd ``n``: ``t`` runs from ``-(n-1)/2 * dt`` to ``+(n-1)/2 * dt`` and a
      zero-phase wavelet is exactly symmetric about ``c``;
    * even ``n``: ``t`` runs from ``-n/2 * dt`` to ``(n/2 - 1) * dt``; the
      first sample has no mirror partner.

    Downstream convolution must use the same centre index ``n // 2``.
Phase rotation
    A constant phase rotation by ``phi`` is
    ``w_phi(t) = w(t) cos(phi) - H[w](t) sin(phi)``, with ``H`` the Hilbert
    transform (``H[cos] = sin``). Equivalently, positive-frequency Fourier
    coefficients are multiplied by ``exp(+i phi)``. Under this convention a
    ``+90`` deg rotation maps ``cos(2 pi f t)`` to ``-sin(2 pi f t)``.
    The zero-frequency (and Nyquist) components are real and are scaled by
    ``cos(phi)``. Geophysical sign conventions for "positive" rotation vary
    between authors; this module's convention is fixed by the tests.
Spectrum scaling
    ``amplitude_spectrum`` returns ``|DFT(w)| * dt``, which approximates the
    magnitude of the continuous Fourier transform.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import torch

NormMethod = Literal["peak", "energy"]
FreqMethod = Literal["peak", "centroid"]

# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------


def nyquist(dt: float) -> float:
    """Nyquist frequency (Hz) for sample interval ``dt`` (s)."""
    _check_dt(dt)
    return 0.5 / dt


def n_samples(length: float, dt: float) -> int:
    """Number of samples for a wavelet of ``length`` seconds at interval ``dt``.

    Uses ``round(length / dt)``. Warns if ``length`` is not an integer
    multiple of ``dt``.
    """
    _check_dt(dt)
    if length <= 0:
        raise ValueError(f"length must be positive, got {length}")
    ratio = length / dt
    n = int(round(ratio))
    if n < 1:
        raise ValueError(f"length={length} s is shorter than one sample at dt={dt} s")
    if abs(ratio - n) > 1e-6 * max(1.0, ratio):
        warnings.warn(
            f"length={length} s is not a multiple of dt={dt} s; using {n} samples",
            stacklevel=2,
        )
    return n


def time_axis(n: int, dt: float) -> np.ndarray:
    """Wavelet time axis ``t_k = (k - n // 2) * dt`` in seconds (see module notes)."""
    _check_dt(dt)
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return (np.arange(n) - n // 2) * dt


def time_axis_torch(
    n: int, dt: float, dtype: torch.dtype = torch.float32, device: torch.device | str | None = None
) -> torch.Tensor:
    """PyTorch version of :func:`time_axis`."""
    _check_dt(dt)
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return (torch.arange(n, dtype=dtype, device=device) - n // 2) * dt


def default_nfft(n: int) -> int:
    """FFT length used for spectra: a power of two >= max(8 n, 4096)."""
    return 1 << int(math.ceil(math.log2(max(8 * n, 4096))))


# ---------------------------------------------------------------------------
# Ricker
# ---------------------------------------------------------------------------


def ricker(frequency: float, dt: float, length: float) -> np.ndarray:
    """Zero-phase Ricker wavelet with peak value 1 at ``t = 0``.

    .. math:: w(t) = (1 - 2\\pi^2 f_p^2 t^2)\\, e^{-\\pi^2 f_p^2 t^2}

    Its amplitude spectrum is proportional to ``(f/f_p)^2 exp(-(f/f_p)^2)``,
    which peaks at ``f = f_p`` and has centroid ``2 f_p / sqrt(pi)``.

    Args:
        frequency: peak frequency ``f_p`` of the amplitude spectrum (Hz).
        dt: sample interval (s).
        length: wavelet length (s); see module notes on centring.

    Returns:
        Array of shape ``(n_samples(length, dt),)``.
    """
    _check_ricker_frequency(float(frequency), dt)
    t = time_axis(n_samples(length, dt), dt)
    a = (np.pi * frequency * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def ricker_torch(
    frequency: float | torch.Tensor,
    dt: float,
    length: float,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """PyTorch Ricker wavelet, differentiable w.r.t. ``frequency``.

    ``frequency`` may be a scalar tensor, or a tensor of shape ``(B,)`` giving
    a batch of wavelets of shape ``(B, n)``.
    """
    f = torch.as_tensor(frequency, dtype=dtype, device=device)
    if f.numel() == 1:
        _check_ricker_frequency(float(f.detach()), dt)
    t = time_axis_torch(n_samples(length, dt), dt, dtype=dtype, device=f.device)
    a = (math.pi * f.unsqueeze(-1) * t) ** 2
    return (1.0 - 2.0 * a) * torch.exp(-a)


def _check_ricker_frequency(frequency: float, dt: float) -> None:
    if frequency <= 0:
        raise ValueError(f"frequency must be positive, got {frequency}")
    fn = nyquist(dt)
    if frequency >= fn:
        raise ValueError(f"Ricker frequency {frequency} Hz >= Nyquist {fn} Hz")
    # The Ricker spectrum is ~1e-3 of its peak at ~3.3 f_p.
    if 3.3 * frequency > fn:
        warnings.warn(
            f"Ricker {frequency} Hz has significant energy above Nyquist {fn} Hz (aliased)",
            stacklevel=3,
        )


# ---------------------------------------------------------------------------
# Ormsby
# ---------------------------------------------------------------------------


def ormsby(f1: float, f2: float, f3: float, f4: float, dt: float, length: float) -> np.ndarray:
    """Zero-phase Ormsby wavelet with a trapezoidal amplitude spectrum.

    The spectrum is 0 below ``f1``, ramps linearly to 1 at ``f2``, is flat to
    ``f3`` and ramps to 0 at ``f4``. Its exact inverse Fourier transform is

    .. math::
        w(t) \\propto \\frac{\\pi f_4^2 S(f_4 t) - \\pi f_3^2 S(f_3 t)}{f_4 - f_3}
               - \\frac{\\pi f_2^2 S(f_2 t) - \\pi f_1^2 S(f_1 t)}{f_2 - f_1},
        \\qquad S(x) = \\mathrm{sinc}^2(x) = \\left(\\frac{\\sin \\pi x}{\\pi x}\\right)^2

    normalized here so that ``w(0) = 1``; ``w(0)`` is the maximum of ``|w|``.
    Truncating the wavelet to ``length`` causes spectral ripple, which shrinks
    as ``length`` grows.

    Args:
        f1, f2, f3, f4: corner frequencies (Hz), ``0 <= f1 < f2 <= f3 < f4 <= Nyquist``.
        dt: sample interval (s).
        length: wavelet length (s).
    """
    _check_ormsby(f1, f2, f3, f4, dt)
    t = time_axis(n_samples(length, dt), dt)

    def term(f: float) -> np.ndarray:
        return np.pi * f**2 * np.sinc(f * t) ** 2

    w = (term(f4) - term(f3)) / (f4 - f3) - (term(f2) - term(f1)) / (f2 - f1)
    return w / (np.pi * (f4 + f3 - f2 - f1))


def ormsby_torch(
    f1: float | torch.Tensor,
    f2: float | torch.Tensor,
    f3: float | torch.Tensor,
    f4: float | torch.Tensor,
    dt: float,
    length: float,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """PyTorch Ormsby wavelet (scalar corners), differentiable w.r.t. the corners."""
    fs = [torch.as_tensor(f, dtype=dtype, device=device) for f in (f1, f2, f3, f4)]
    _check_ormsby(*(float(f.detach()) for f in fs), dt)
    f1_, f2_, f3_, f4_ = fs
    t = time_axis_torch(n_samples(length, dt), dt, dtype=dtype, device=f1_.device)

    def term(f: torch.Tensor) -> torch.Tensor:
        return math.pi * f**2 * torch.sinc(f * t) ** 2

    w = (term(f4_) - term(f3_)) / (f4_ - f3_) - (term(f2_) - term(f1_)) / (f2_ - f1_)
    return w / (math.pi * (f4_ + f3_ - f2_ - f1_))


def _check_ormsby(f1: float, f2: float, f3: float, f4: float, dt: float) -> None:
    if not (0.0 <= f1 < f2 <= f3 < f4):
        raise ValueError(f"Ormsby corners must satisfy 0 <= f1 < f2 <= f3 < f4, got {(f1, f2, f3, f4)}")
    fn = nyquist(dt)
    if f4 > fn:
        raise ValueError(f"Ormsby f4={f4} Hz exceeds Nyquist {fn} Hz")


# ---------------------------------------------------------------------------
# Phase rotation
# ---------------------------------------------------------------------------


def _centred_layout(n: int, pad_factor: int) -> tuple[int, int]:
    if n < 1:
        raise ValueError(f"wavelet must have at least one sample, got {n}")
    if pad_factor < 1:
        raise ValueError(f"pad_factor must be >= 1, got {pad_factor}")
    return n // 2, pad_factor * n


def centred_rfft(wavelet: np.ndarray, pad_factor: int = 4) -> tuple[np.ndarray, int]:
    """One-sided spectrum of a wavelet whose time zero is at index ``n // 2``.

    The wavelet is placed in a zero-padded buffer of length ``pad_factor * n``
    with its centre sample at buffer index 0 (negative times wrap to the end),
    so a zero-phase wavelet has a real spectrum. Use :func:`centred_irfft` to
    return to the original ``n``-sample layout after spectral filtering.

    Returns:
        ``(spectrum, nfft)`` with ``spectrum`` of shape ``(..., nfft // 2 + 1)``.
    """
    w = np.asarray(wavelet, dtype=np.float64)
    n = w.shape[-1]
    c, nfft = _centred_layout(n, pad_factor)
    buf = np.zeros(w.shape[:-1] + (nfft,))
    buf[..., : n - c] = w[..., c:]
    if c:
        buf[..., nfft - c :] = w[..., :c]
    return np.fft.rfft(buf, axis=-1), nfft


def centred_irfft(spectrum: np.ndarray, nfft: int, n: int) -> np.ndarray:
    """Inverse of :func:`centred_rfft`, cropped back to ``n`` samples centred at ``n // 2``."""
    c = n // 2
    out = np.fft.irfft(spectrum, n=nfft, axis=-1)
    return np.concatenate([out[..., nfft - c :], out[..., : n - c]], axis=-1)


def centred_rfft_torch(wavelet: torch.Tensor, pad_factor: int = 4) -> tuple[torch.Tensor, int]:
    """PyTorch :func:`centred_rfft` (differentiable)."""
    n = wavelet.shape[-1]
    c, nfft = _centred_layout(n, pad_factor)
    pad = wavelet.new_zeros(wavelet.shape[:-1] + (nfft - n,))
    buf = torch.cat([wavelet[..., c:], pad, wavelet[..., :c]], dim=-1)
    return torch.fft.rfft(buf, dim=-1), nfft


def centred_irfft_torch(spectrum: torch.Tensor, nfft: int, n: int) -> torch.Tensor:
    """PyTorch :func:`centred_irfft` (differentiable)."""
    c = n // 2
    out = torch.fft.irfft(spectrum, n=nfft, dim=-1)
    return torch.cat([out[..., nfft - c :], out[..., : n - c]], dim=-1)


def _real_bin_mask(n_bins: int, nfft: int) -> np.ndarray:
    """1 for complex rfft bins, 0 for the real-valued DC and (even nfft) Nyquist bins."""
    sign = np.ones(n_bins)
    sign[0] = 0.0
    if nfft % 2 == 0:
        sign[-1] = 0.0
    return sign


def phase_rotate(wavelet: np.ndarray, phase_deg: float | np.ndarray, pad_factor: int = 4) -> np.ndarray:
    """Constant phase rotation ``w cos(phi) - H[w] sin(phi)`` (see module notes).

    The wavelet is placed in a zero-padded buffer of length
    ``pad_factor * n`` with its centre sample (index ``n // 2``) at time zero,
    rotated in the frequency domain and cropped back to ``n`` samples. Because
    the Hilbert transform has slowly decaying ``1/t`` tails, the cropped result
    is an approximation; rotations by multiples of 180 deg are exact.

    Args:
        wavelet: array ``(..., n)``; rotation acts on the last axis.
        phase_deg: rotation angle in degrees; scalar or broadcastable to the
            leading (batch) dimensions.
        pad_factor: zero-padding factor (>= 1).

    Returns:
        Rotated wavelet(s), same shape as ``wavelet``.
    """
    n = np.shape(wavelet)[-1]
    spec, nfft = centred_rfft(wavelet, pad_factor)
    phi = np.deg2rad(np.asarray(phase_deg, dtype=np.float64))[..., None]
    mult = np.cos(phi) + 1j * np.sin(phi) * _real_bin_mask(spec.shape[-1], nfft)
    return centred_irfft(spec * mult, nfft, n)


def phase_rotate_torch(
    wavelet: torch.Tensor, phase_deg: float | torch.Tensor, pad_factor: int = 4
) -> torch.Tensor:
    """PyTorch :func:`phase_rotate`, differentiable w.r.t. ``wavelet`` and ``phase_deg``."""
    n = wavelet.shape[-1]
    spec, nfft = centred_rfft_torch(wavelet, pad_factor)
    phi = torch.deg2rad(torch.as_tensor(phase_deg, dtype=wavelet.dtype, device=wavelet.device)).unsqueeze(-1)
    sign = torch.as_tensor(_real_bin_mask(spec.shape[-1], nfft), dtype=wavelet.dtype, device=wavelet.device)
    mult = torch.complex(torch.cos(phi) * torch.ones_like(sign), torch.sin(phi) * sign)
    return centred_irfft_torch(spec * mult, nfft, n)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def normalize(wavelet: np.ndarray, method: NormMethod = "peak") -> np.ndarray:
    """Normalize along the last axis.

    * ``"peak"``: divide by ``max |w|`` (polarity preserved, so a
      180-deg-rotated wavelet keeps a peak of -1);
    * ``"energy"``: divide by ``sqrt(sum w^2)`` (unit L2 norm over samples,
      independent of ``dt``).
    """
    w = np.asarray(wavelet, dtype=np.float64)
    scale = _norm_scale_np(w, method)
    if np.any(scale == 0):
        raise ValueError("Cannot normalize an all-zero wavelet")
    return w / scale


def normalize_torch(wavelet: torch.Tensor, method: NormMethod = "peak") -> torch.Tensor:
    """PyTorch :func:`normalize`."""
    if method == "peak":
        scale = wavelet.abs().amax(dim=-1, keepdim=True)
    elif method == "energy":
        scale = torch.sqrt((wavelet**2).sum(dim=-1, keepdim=True))
    else:
        raise ValueError(f"Unknown normalization method: {method!r}")
    if bool((scale == 0).any()):
        raise ValueError("Cannot normalize an all-zero wavelet")
    return wavelet / scale


def _norm_scale_np(w: np.ndarray, method: str) -> np.ndarray:
    if method == "peak":
        return np.max(np.abs(w), axis=-1, keepdims=True)
    if method == "energy":
        return np.sqrt(np.sum(w**2, axis=-1, keepdims=True))
    raise ValueError(f"Unknown normalization method: {method!r}")


# ---------------------------------------------------------------------------
# Spectra and dominant frequency
# ---------------------------------------------------------------------------


def amplitude_spectrum(
    wavelet: np.ndarray, dt: float, nfft: int | None = None, db: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """One-sided amplitude spectrum along the last axis.

    Args:
        wavelet: array ``(..., n)``.
        dt: sample interval (s).
        nfft: FFT length (zero-padding); default :func:`default_nfft`.
        db: if True return ``20 log10(A / max A)`` (per trace), floored at -300 dB.

    Returns:
        ``(freqs, amp)`` with ``freqs`` of shape ``(nfft // 2 + 1,)`` in Hz and
        ``amp = |DFT(w)| * dt``.
    """
    w = np.asarray(wavelet, dtype=np.float64)
    nfft = nfft or default_nfft(w.shape[-1])
    freqs = np.fft.rfftfreq(nfft, d=dt)
    amp = np.abs(np.fft.rfft(w, n=nfft, axis=-1)) * dt
    if db:
        ref = np.max(amp, axis=-1, keepdims=True)
        amp = 20.0 * np.log10(np.maximum(amp / np.where(ref > 0, ref, 1.0), 1e-15))
    return freqs, amp


def amplitude_spectrum_torch(
    wavelet: torch.Tensor, dt: float, nfft: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch :func:`amplitude_spectrum` (linear scale only)."""
    nfft = nfft or default_nfft(wavelet.shape[-1])
    freqs = torch.fft.rfftfreq(nfft, d=dt, dtype=wavelet.dtype, device=wavelet.device)
    amp = torch.fft.rfft(wavelet, n=nfft, dim=-1).abs() * dt
    return freqs, amp


def dominant_frequency(
    wavelet: np.ndarray, dt: float, method: FreqMethod = "peak", nfft: int | None = None
) -> float | np.ndarray:
    """Dominant frequency (Hz) of the amplitude spectrum, along the last axis.

    "Dominant frequency" is used ambiguously in the literature, so the
    definition must be explicit:

    * ``"peak"``: frequency of maximum amplitude, refined by parabolic
      interpolation over the three bins around the maximum;
    * ``"centroid"``: amplitude-weighted mean frequency ``sum(f A) / sum(A)``.

    For a Ricker wavelet: peak = ``f_p``, centroid = ``2 f_p / sqrt(pi)``.
    Returns a float for 1-D input, otherwise an array of the leading shape.
    """
    freqs, amp = amplitude_spectrum(wavelet, dt, nfft=nfft)
    if method == "centroid":
        out = np.sum(freqs * amp, axis=-1) / np.sum(amp, axis=-1)
    elif method == "peak":
        out = _parabolic_peak_np(amp) * (freqs[1] - freqs[0])
    else:
        raise ValueError(f"Unknown dominant-frequency method: {method!r}")
    return float(out) if np.ndim(out) == 0 else out


def dominant_frequency_torch(
    wavelet: torch.Tensor, dt: float, method: FreqMethod = "peak", nfft: int | None = None
) -> torch.Tensor:
    """PyTorch :func:`dominant_frequency`.

    ``"centroid"`` is differentiable everywhere; ``"peak"`` is differentiable
    w.r.t. the amplitudes of the three bins used for interpolation.
    """
    freqs, amp = amplitude_spectrum_torch(wavelet, dt, nfft=nfft)
    if method == "centroid":
        return (freqs * amp).sum(-1) / amp.sum(-1)
    if method != "peak":
        raise ValueError(f"Unknown dominant-frequency method: {method!r}")
    m = amp.shape[-1]
    k = amp.argmax(dim=-1, keepdim=True).clamp(1, m - 2)
    a0, a1, a2 = (amp.gather(-1, k + o).squeeze(-1) for o in (-1, 0, 1))
    k = k.squeeze(-1).to(amp.dtype)
    denom = a0 - 2.0 * a1 + a2
    delta = torch.where(denom != 0, 0.5 * (a0 - a2) / torch.where(denom != 0, denom, 1.0), 0.0)
    return (k + delta) * (freqs[1] - freqs[0])


def _parabolic_peak_np(amp: np.ndarray) -> np.ndarray:
    """Fractional bin index of the spectral maximum (parabolic interpolation)."""
    m = amp.shape[-1]
    k = np.clip(np.argmax(amp, axis=-1), 1, m - 2)[..., None]
    a0, a1, a2 = (np.take_along_axis(amp, k + o, axis=-1)[..., 0] for o in (-1, 0, 1))
    denom = a0 - 2.0 * a1 + a2
    delta = np.where(denom != 0, 0.5 * (a0 - a2) / np.where(denom != 0, denom, 1.0), 0.0)
    return k[..., 0] + delta


def _check_dt(dt: float) -> None:
    if not dt > 0:
        raise ValueError(f"dt must be positive, got {dt}")


# ---------------------------------------------------------------------------
# Config interface
# ---------------------------------------------------------------------------


def wavelet_from_config(section: Mapping[str, Any], dt: float, kind: str | None = None) -> np.ndarray:
    """Build a peak-normalized wavelet from a ``wavelet``/``target_wavelet`` config section.

    Args:
        section: config mapping with ``type``, ``length_ms``, ``phase_deg`` and
            per-type parameters (``ricker.frequency_hz`` or ``ormsby.f1..f4``).
        dt: sample interval (s).
        kind: override ``section["type"]`` (``"ricker"`` or ``"ormsby"``).
    """
    kind = kind or section["type"]
    length = section["length_ms"] / 1000.0
    if kind == "ricker":
        w = ricker(section["ricker"]["frequency_hz"], dt, length)
    elif kind == "ormsby":
        c = section["ormsby"]
        w = ormsby(c["f1"], c["f2"], c["f3"], c["f4"], dt, length)
    else:
        raise ValueError(f"Cannot build wavelet of type {kind!r} from config")
    phase = section.get("phase_deg", 0.0) or 0.0
    if phase:
        w = phase_rotate(w, phase)
    return normalize(w, "peak")
