"""Constant-Q amplitude attenuation of seismic wavelets.

Model (amplitude only, no dispersion)
-------------------------------------
.. math:: W(f, \\tau) = W_0(f)\\, \\exp\\!\\left(-\\frac{\\pi f \\tau}{Q}\\right)

* ``W0`` is the reference wavelet spectrum at ``tau = 0``.
* Units: ``f`` in Hz, ``tau`` in seconds, ``Q`` dimensionless.
* **Time convention (project decision):** ``tau`` is the **two-way time
  (TWT)** of the reflector, measured from the seismic trace origin (absolute
  sample 0). The reflection path goes down and up, so the total attenuating
  travel time *is* the TWT. **No factor of 2 is applied**, and ``Q`` is an
  effective, path-averaged Q. For patches, the TWT is absolute:
  ``absolute_time = t0 + local_sample_time`` (see :mod:`seisres.physics.forward`).
  :func:`q_wavelets_from_config` accepts only ``tau_convention: twt`` and
  rejects any other value (docs/methodology.md, section 2).
* The filter is real and non-negative, so a zero-phase ``W0`` stays zero-phase.
  Real constant-Q attenuation is causal and dispersive (Kjartansson,
  Futterman). Dispersion can be added later through the ``phase_model`` hook
  without changing call sites.
* The attenuated wavelet keeps its physical amplitude loss. The optional
  ``normalize`` argument re-normalizes each wavelet, which may be appropriate
  for gain-corrected post-stack data. That is a per-dataset decision.

Numerical stability
-------------------
The exponent ``-pi f tau / Q`` is never positive for ``f >= 0``, ``tau >= 0``
and ``Q > 0``, so the forward filter cannot overflow; it can only underflow to
0 for extreme attenuation, which is the correct limit. ``Q = inf`` is accepted
and means no attenuation. Inverse-Q (``exp(+...)``) is *not* provided here; it
belongs to the baselines, which need a gain limit.

Shapes and broadcasting
-----------------------
``wavelet`` has shape ``(..., n)``. ``tau`` and ``q`` are scalars or arrays
that broadcast against each other. Their broadcast shape ``S`` is then
broadcast against the wavelet's leading dimensions, giving output shape
``broadcast(wavelet.shape[:-1], S) + (n,)``. Examples:

=================  ===========  ===========  ===============
wavelet            tau          q            output
=================  ===========  ===========  ===============
``(n,)``           ``(K,)``     scalar       ``(K, n)``
``(n,)``           ``(K,)``     ``(K,)``     ``(K, n)``  (per-window Q)
``(B, 1, n)``      ``(K,)``     ``(B, 1)``   ``(B, K, n)``
=================  ===========  ===========  ===============

The wavelet length ``n`` is preserved and its time zero stays at index
``n // 2``. Attenuation broadens the wavelet, so ``n`` must be long enough for
the deepest ``tau`` used, otherwise the result is truncated.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Protocol

import numpy as np
import torch

from seisres.physics.wavelets import (
    centred_irfft,
    centred_irfft_torch,
    centred_rfft,
    centred_rfft_torch,
    normalize,
    normalize_torch,
    wavelet_from_config,
)

NormMethod = Literal["peak", "energy"]


class PhaseModel(Protocol):
    """Hook for future dispersion: returns a phase (radians) to apply to ``W(f, tau)``.

    Called with ``(freqs, tau, q)``, where ``freqs`` has shape ``(F,)`` and
    ``tau``/``q`` are already broadcast to shape ``S + (1,)``. It must return
    an array/tensor broadcastable to ``S + (F,)``. The phase must vanish at
    ``f = 0`` (and at the Nyquist bin) so the time-domain wavelet stays real.
    """

    def __call__(self, freqs: Any, tau: Any, q: Any) -> Any: ...


# ---------------------------------------------------------------------------
# Attenuation filter
# ---------------------------------------------------------------------------


def attenuation_filter(freqs: np.ndarray, tau: float | np.ndarray, q: float | np.ndarray) -> np.ndarray:
    """Amplitude attenuation ``exp(-pi f tau / Q)``.

    Args:
        freqs: frequencies ``(F,)`` in Hz, ``>= 0``.
        tau: travel time(s) in s, ``>= 0``; any shape broadcastable with ``q``.
        q: quality factor(s), ``> 0`` (``inf`` allowed).

    Returns:
        Array of shape ``broadcast(tau, q).shape + (F,)`` with values in ``[0, 1]``.
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    _check_np(freqs, tau, q)
    return np.exp(-np.pi * freqs * (tau / q)[..., None])


def attenuation_filter_torch(
    freqs: torch.Tensor, tau: float | torch.Tensor, q: float | torch.Tensor
) -> torch.Tensor:
    """PyTorch :func:`attenuation_filter`, differentiable w.r.t. ``tau`` and ``q``."""
    tau = torch.as_tensor(tau, dtype=freqs.dtype, device=freqs.device)
    q = torch.as_tensor(q, dtype=freqs.dtype, device=freqs.device)
    _check_torch(freqs, tau, q)
    return torch.exp(-math.pi * freqs * (tau / q).unsqueeze(-1))


# ---------------------------------------------------------------------------
# Attenuated wavelets
# ---------------------------------------------------------------------------


def attenuate_wavelet(
    wavelet: np.ndarray,
    dt: float,
    tau: float | np.ndarray,
    q: float | np.ndarray,
    *,
    pad_factor: int = 4,
    normalize_method: NormMethod | None = None,
    phase_model: PhaseModel | None = None,
) -> np.ndarray:
    """NumPy reference: apply ``exp(-pi f tau / Q)`` to a centred wavelet.

    Args:
        wavelet: ``(..., n)`` reference wavelet(s) ``W0`` with time zero at ``n // 2``.
        dt: sample interval (s).
        tau: attenuation travel time(s) (s); see module notes on broadcasting.
        q: quality factor(s).
        pad_factor: zero-padding factor of the FFT buffer.
        normalize_method: optional per-wavelet re-normalization (``"peak"``/``"energy"``).
        phase_model: optional dispersion hook (default: amplitude only).

    Returns:
        Attenuated wavelets, shape ``broadcast(wavelet.shape[:-1], S) + (n,)``.
    """
    _check_dt(dt)
    w = np.asarray(wavelet, dtype=np.float64)
    n = w.shape[-1]
    spec, nfft = centred_rfft(w, pad_factor)
    freqs = np.fft.rfftfreq(nfft, d=dt)
    tau_b, q_b = np.broadcast_arrays(np.asarray(tau, dtype=np.float64), np.asarray(q, dtype=np.float64))
    mult: np.ndarray = attenuation_filter(freqs, tau_b, q_b)
    if phase_model is not None:
        mult = mult * np.exp(1j * phase_model(freqs, tau_b[..., None], q_b[..., None]))
    out = centred_irfft(spec * mult, nfft, n)
    return normalize(out, normalize_method) if normalize_method else out


def attenuate_wavelet_torch(
    wavelet: torch.Tensor,
    dt: float,
    tau: float | torch.Tensor,
    q: float | torch.Tensor,
    *,
    pad_factor: int = 4,
    normalize_method: NormMethod | None = None,
    phase_model: PhaseModel | None = None,
) -> torch.Tensor:
    """PyTorch :func:`attenuate_wavelet`; differentiable w.r.t. ``wavelet``, ``tau`` and ``q``.

    Pass ``q`` as a tensor with ``requires_grad=True`` to learn Q. Positivity
    is checked but not enforced; a learnable Q should be parameterized as
    positive (e.g. ``q = exp(log_q)`` or ``q = 1 / inv_q`` with ``inv_q >= 0``).
    """
    _check_dt(dt)
    n = wavelet.shape[-1]
    spec, nfft = centred_rfft_torch(wavelet, pad_factor)
    freqs = torch.fft.rfftfreq(nfft, d=dt, dtype=wavelet.dtype, device=wavelet.device)
    tau_t = torch.as_tensor(tau, dtype=wavelet.dtype, device=wavelet.device)
    q_t = torch.as_tensor(q, dtype=wavelet.dtype, device=wavelet.device)
    tau_b, q_b = torch.broadcast_tensors(tau_t, q_t)
    mult = attenuation_filter_torch(freqs, tau_b, q_b)
    if phase_model is not None:
        phase = phase_model(freqs, tau_b.unsqueeze(-1), q_b.unsqueeze(-1))
        mult = torch.polar(mult, torch.as_tensor(phase, dtype=mult.dtype, device=mult.device).expand_as(mult))
    out = centred_irfft_torch(spec * mult, nfft, n)
    return normalize_torch(out, normalize_method) if normalize_method else out


# ---------------------------------------------------------------------------
# Config interface
# ---------------------------------------------------------------------------


def tau_from_time(times: float | Sequence[float] | np.ndarray, convention: str) -> np.ndarray:
    """Map absolute two-way recording times (s) to attenuation times ``tau`` (s).

    Only ``"twt"`` is defined (project convention): ``tau = TWT`` measured from
    the trace origin, with no factor of 2. Any other convention is rejected
    (docs/methodology.md, section 2).
    """
    t = np.asarray(times, dtype=np.float64)
    if convention != "twt":
        raise ValueError(
            f"tau_convention={convention!r} is not implemented; only 'twt' "
            "(tau = two-way reflection time) is defined. See docs/methodology.md section 2."
        )
    if np.any(t < 0):
        raise ValueError("times must be non-negative")
    return t


def q_wavelets_from_config(cfg: Mapping[str, Any], times: float | Sequence[float] | np.ndarray) -> np.ndarray:
    """Q-attenuated source wavelets at the given recording times, from a full config.

    Uses ``cfg["wavelet"]`` for ``W0``, ``cfg["data"]["dt_ms"]`` and
    ``cfg["physics"]["attenuation"]`` (``enabled``, ``q``, ``tau_convention``,
    ``normalize``). If attenuation is disabled the stationary wavelet is
    returned for every time.

    Returns:
        Array ``(len(times), n)`` (or ``(n,)`` for a scalar time).
    """
    dt = cfg["data"]["dt_ms"] / 1000.0
    att = cfg["physics"]["attenuation"]
    w0 = wavelet_from_config(cfg["wavelet"], dt)
    tau = tau_from_time(times, att["tau_convention"])
    if not att["enabled"]:
        return np.broadcast_to(w0, tau.shape + w0.shape).copy()
    if att["model"] != "constant_q_amplitude":
        raise ValueError(f"Unknown attenuation model: {att['model']!r}")
    return attenuate_wavelet(w0, dt, tau, att["q"], normalize_method=att.get("normalize"))


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _check_dt(dt: float) -> None:
    if not dt > 0:
        raise ValueError(f"dt must be positive, got {dt}")


def _check_np(freqs: np.ndarray, tau: np.ndarray, q: np.ndarray) -> None:
    if np.any(freqs < 0):
        raise ValueError("frequencies must be non-negative")
    if np.any(~np.isfinite(tau)) or np.any(tau < 0):
        raise ValueError("tau must be finite and non-negative")
    if np.any(np.isnan(q)) or np.any(q <= 0):
        raise ValueError("Q must be positive (inf allowed)")


def _check_torch(freqs: torch.Tensor, tau: torch.Tensor, q: torch.Tensor) -> None:
    if bool((freqs < 0).any()):
        raise ValueError("frequencies must be non-negative")
    if bool((~torch.isfinite(tau)).any()) or bool((tau < 0).any()):
        raise ValueError("tau must be finite and non-negative")
    if bool(torch.isnan(q).any()) or bool((q <= 0).any()):
        raise ValueError("Q must be positive (inf allowed)")
