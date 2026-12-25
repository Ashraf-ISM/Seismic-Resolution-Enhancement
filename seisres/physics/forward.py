"""Differentiable non-stationary convolution: reflectivity -> synthetic seismic.

Model
-----
The time axis is covered by ``N`` overlapping windows on a global grid
defined on *absolute* sample index ``t`` (0 = first sample of the full
record):

* window length ``W = window_len`` samples, hop ``h = W (1 - overlap)``;
* window ``k`` spans ``[k h, k h + W)`` and has centre ``c_k = k h + (W - 1) / 2``;
* each window has a stationary wavelet ``w_k`` (``wavelets[k]``), typically
  ``W(f, tau = c_k dt)`` from :mod:`seisres.physics.attenuation`.

Blending tapers ``g_k(t)`` form a partition of unity (``sum_k g_k(t) = 1`` for
every ``t``). They are Hann bumps ``phi_k(t) = cos^2(pi (t - c_k) / W)`` for
``|t - c_k| < W / 2`` (0 elsewhere), normalized by ``sum_j phi_j(t)``. The
first window is extended flat (``phi_0 = 1``) for ``t <= c_0`` and the last
for ``t >= c_{N-1}``. At 50 % overlap the Hann bumps already sum to 1, so the
normalization has no effect. ``overlap`` must lie in ``(0, 1)``; at 0 the bumps
leave gaps where the sum is zero.

Two blending modes (``blend``), both linear in ``r`` and in the wavelets:

``"input"`` — **CANONICAL** (reflector-time weighting; Margrave's non-stationary convolution)
    ``d = sum_k w_k * (g_k . r)``. A reflector at time ``tau`` emits the
    effective wavelet ``sum_k g_k(tau) w_k``. This discretizes the forward model
    ``d(t, x) = int w(t - tau; tau) r(tau, x) dtau``, in which the wavelet is
    tied to the reflector (input) time ``tau``. It is the default and the
    primary physical formulation.
``"output"`` — **ABLATION / SENSITIVITY ONLY** (output-time weighting; non-stationary combination)
    ``d = sum_k g_k . (w_k * r)``. The wavelet is tied to the output time
    ``t``. This is not the primary physical formulation and is kept only to
    measure sensitivity to the discretization. In the Phase 3 validation it
    did not converge to the exact model as windows shrank
    (docs/validation/phase3_forward_operator.md).

Time convention and absolute time
---------------------------------
All window positions are on **absolute two-way time (TWT)** from the trace
origin: for a record or patch starting at absolute sample ``t0``,

    ``absolute_time = t0 + local_sample_time``  (samples; seconds = samples * dt).

The tapers ``g_k`` are evaluated at absolute time, and wavelet ``k`` must be
the source wavelet attenuated to ``tau_k = c_k dt`` (TWT, s; no factor of 2;
see :mod:`seisres.physics.attenuation`). :func:`forward_setup_from_config`
builds exactly this, so a reflector receives the same wavelet whichever patch
it falls in.

Modelling assumption: spatially shared wavelets
-----------------------------------------------
``wavelets`` has shape ``(N_windows, L)``. Q and the wavelet evolve with
time, but are **shared spatially** across all traces of the processed
section and across the batch. Spatially varying or per-trace Q is not
modelled.

Convolution convention
----------------------
A wavelet of length ``L`` has its time zero at index ``c = L // 2`` (same
convention as :mod:`seisres.physics.wavelets`):

    ``(w * x)[t] = sum_m w[m] x[t - m + c]``,  ``t = 0..T-1``  ("same" length).

Boundaries: ``r`` is taken as **zero outside the record**. A reflector near
an edge contributes a truncated wavelet, and nothing wraps around.

Tensor dimensions
-----------------
====================  ===================  =====================================
name                  shape                meaning
====================  ===================  =====================================
``r``                 ``(B, 1, T, X)``     reflectivity (batch, channel, time, trace)
``wavelets``          ``(N, L)``           one wavelet per global window
``t0``                int or ``(B,)``      absolute start sample of each item
tapers ``G``          ``(B, N, T)``        ``g_k(t0_b + t)``
internal              ``(B*X, N, T)``      traces as conv1d batch, windows as groups
output ``d``          ``(B, 1, T, X)``     synthetic seismic
====================  ===================  =====================================

``N`` must cover the absolute range ``[0, max(t0) + T)``, i.e.
``N >= n_windows(max(t0) + T, W, overlap)``. Extra windows beyond the record
are allowed; they are the global grid of a longer record.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F

from seisres.physics.attenuation import q_wavelets_from_config

Blend = Literal["input", "output"]

# ---------------------------------------------------------------------------
# Window grid
# ---------------------------------------------------------------------------


def hop_length(window_len: int, overlap: float) -> float:
    """Hop between window starts, ``window_len * (1 - overlap)`` samples."""
    _check_grid(window_len, overlap)
    return window_len * (1.0 - overlap)


def n_windows(n_t: int, window_len: int, overlap: float) -> int:
    """Number of grid windows needed to cover absolute samples ``[0, n_t)``."""
    if n_t < 1:
        raise ValueError(f"n_t must be >= 1, got {n_t}")
    hop = hop_length(window_len, overlap)
    if n_t <= window_len:
        return 1
    return int(math.ceil((n_t - window_len) / hop - 1e-9)) + 1


def window_centres(n_win: int, window_len: int, overlap: float) -> np.ndarray:
    """Centres ``c_k = k h + (W - 1) / 2`` (absolute samples, float) of the first ``n_win`` windows."""
    hop = hop_length(window_len, overlap)
    return np.arange(n_win) * hop + (window_len - 1) / 2.0


def taper_weights(
    t: torch.Tensor, n_win: int, window_len: int, overlap: float
) -> torch.Tensor:
    """Partition-of-unity blending weights ``g_k(t)``.

    Args:
        t: absolute sample times, shape ``(..., T)`` (float tensor).
        n_win: number of windows ``N``.
        window_len, overlap: grid definition.

    Returns:
        Tensor ``(..., N, T)`` with ``g >= 0`` and ``g.sum(-2) == 1``.
    """
    if n_win == 1:
        return torch.ones(t.shape[:-1] + (1, t.shape[-1]), dtype=t.dtype, device=t.device)
    c = torch.as_tensor(window_centres(n_win, window_len, overlap), dtype=t.dtype, device=t.device)
    tt = t.unsqueeze(-2)                                       # (..., 1, T)
    x = (tt - c[:, None]) / window_len                          # (..., N, T)
    phi = torch.where(x.abs() < 0.5, torch.cos(math.pi * x) ** 2, torch.zeros_like(x))
    first = torch.where(tt[..., 0, :] <= c[0], torch.ones_like(phi[..., 0, :]), phi[..., 0, :])
    last = torch.where(tt[..., 0, :] >= c[-1], torch.ones_like(phi[..., -1, :]), phi[..., -1, :])
    phi = torch.cat([first.unsqueeze(-2), phi[..., 1:-1, :], last.unsqueeze(-2)], dim=-2)
    return phi / phi.sum(dim=-2, keepdim=True)


# ---------------------------------------------------------------------------
# Operator (PyTorch)
# ---------------------------------------------------------------------------


def nonstationary_convolve(
    r: torch.Tensor,
    wavelets: torch.Tensor,
    window_len: int,
    overlap: float,
    *,
    t0: int | torch.Tensor = 0,
    blend: Blend = "input",
) -> torch.Tensor:
    """Non-stationary convolution of reflectivity with windowed wavelets.

    Differentiable w.r.t. ``r`` and ``wavelets`` (no detached tensors in the
    graph; the tapers are constants). Runs on the device of ``r``.

    Args:
        r: reflectivity ``(B, 1, T, X)``.
        wavelets: ``(N, L)``, wavelet ``k`` belongs to global window ``k``.
            ``N = 1`` gives stationary convolution. Cast to ``r``'s dtype/device.
        window_len: window length ``W`` in samples.
        overlap: fractional overlap in ``(0, 1)`` (ignored if ``N = 1``).
        t0: absolute start sample of the record/patch; int, or ``(B,)`` tensor
            for patches from different depths in one batch. Local sample ``t``
            is at absolute TWT sample ``t0 + t``.
        blend: ``"input"`` (canonical, reflector-time) or ``"output"``
            (ablation/sensitivity only, output-time); see module notes.

    Returns:
        Synthetic seismic ``(B, 1, T, X)``.
    """
    if r.dim() != 4 or r.shape[1] != 1:
        raise ValueError(f"r must have shape (B, 1, T, X), got {tuple(r.shape)}")
    if wavelets.dim() != 2:
        raise ValueError(f"wavelets must have shape (N, L), got {tuple(wavelets.shape)}")
    if blend not in ("input", "output"):
        raise ValueError(f"blend must be 'input' or 'output', got {blend!r}")
    B, _, T, X = r.shape
    N, L = wavelets.shape
    w = wavelets.to(dtype=r.dtype, device=r.device)

    t0_t = torch.as_tensor(t0, device=r.device).reshape(-1)
    if t0_t.numel() not in (1, B):
        raise ValueError(f"t0 must be a scalar or have shape (B,), got {tuple(t0_t.shape)}")
    if bool((t0_t < 0).any()):
        raise ValueError("t0 must be non-negative")
    if N > 1:
        need = n_windows(int(t0_t.max()) + T, window_len, overlap)
        if N < need:
            raise ValueError(
                f"{N} wavelets do not cover absolute samples [0, {int(t0_t.max()) + T}); "
                f"need {need} windows for window_len={window_len}, overlap={overlap}"
            )

    # (B, 1, T, X) -> (B*X, 1, T): every trace is an independent 1-D signal
    x = r[:, 0].permute(0, 2, 1).reshape(B * X, 1, T)

    # Flipped kernels, one per window, applied as a grouped conv1d.
    # Padding (L-1-c, c) makes output index t align with wavelet centre c = L // 2.
    c = L // 2
    kernel = torch.flip(w, dims=[-1]).unsqueeze(1)           # (N, 1, L)
    pad = (L - 1 - c, c)

    if N == 1:
        d = F.conv1d(F.pad(x, pad), kernel)                   # (B*X, 1, T)
    else:
        t_abs = t0_t.to(r.dtype).reshape(-1, 1) + torch.arange(T, dtype=r.dtype, device=r.device)
        G = taper_weights(t_abs, N, window_len, overlap)      # (B or 1, N, T)
        G = G.expand(B, N, T).unsqueeze(1).expand(B, X, N, T).reshape(B * X, N, T)
        if blend == "input":
            xk = x * G                                        # (B*X, N, T): g_k . r
            d = F.conv1d(F.pad(xk, pad), kernel, groups=N)    # (B*X, N, T): w_k * (g_k . r)
            d = d.sum(dim=1, keepdim=True)
        else:
            xk = x.expand(B * X, N, T)
            d = F.conv1d(F.pad(xk, pad), kernel, groups=N)    # (B*X, N, T): w_k * r
            d = (G * d).sum(dim=1, keepdim=True)

    return d.reshape(B, X, T).permute(0, 2, 1).unsqueeze(1)   # (B, 1, T, X)


# ---------------------------------------------------------------------------
# Independent NumPy reference
# ---------------------------------------------------------------------------


def _taper_reference(t: float, n_win: int, window_len: int, overlap: float) -> np.ndarray:
    """Scalar re-implementation of the taper definition (independent of :func:`taper_weights`)."""
    if n_win == 1:
        return np.ones(1)
    hop = window_len * (1.0 - overlap)
    phi = np.zeros(n_win)
    for k in range(n_win):
        ck = k * hop + (window_len - 1) / 2.0
        u = (t - ck) / window_len
        if abs(u) < 0.5:
            phi[k] = math.cos(math.pi * u) ** 2
        if (k == 0 and t <= ck) or (k == n_win - 1 and t >= ck):
            phi[k] = 1.0
    return phi / phi.sum()


def operator_matrix_reference(
    n_t: int,
    wavelets: np.ndarray,
    window_len: int,
    overlap: float,
    t0: int = 0,
    blend: Blend = "input",
) -> np.ndarray:
    """Explicit ``(T, T)`` matrix ``A`` with ``d = A r`` for one trace (NumPy, loops).

    ``"input"``: column ``s`` is the effective wavelet ``sum_k g_k(t0+s) w_k``
    centred at row ``s``. ``"output"``: row ``t`` applies the effective wavelet
    ``sum_k g_k(t0+t) w_k``. Rows/columns outside ``[0, T)`` are dropped (zero
    reflectivity outside the record).
    """
    wavelets = np.atleast_2d(np.asarray(wavelets, dtype=np.float64))
    n_win, L = wavelets.shape
    c = L // 2
    A = np.zeros((n_t, n_t))
    for s in range(n_t):        # reflector (column)
        for t in range(n_t):    # output sample (row)
            m = t - s + c       # wavelet sample index
            if not 0 <= m < L:
                continue
            tau = s if blend == "input" else t
            g = _taper_reference(float(t0 + tau), n_win, window_len, overlap)
            A[t, s] = float(g @ wavelets[:, m])
    return A


def nonstationary_convolve_reference(
    r: np.ndarray,
    wavelets: np.ndarray,
    window_len: int,
    overlap: float,
    t0: int | np.ndarray = 0,
    blend: Blend = "input",
) -> np.ndarray:
    """NumPy reference for :func:`nonstationary_convolve` (``r``: ``(B, 1, T, X)``)."""
    r = np.asarray(r, dtype=np.float64)
    B, _, T, X = r.shape
    t0s = np.broadcast_to(np.asarray(t0), (B,))
    out = np.zeros_like(r)
    for b in range(B):
        A = operator_matrix_reference(T, wavelets, window_len, overlap, int(t0s[b]), blend)
        out[b, 0] = A @ r[b, 0]
    return out


# ---------------------------------------------------------------------------
# Config interface
# ---------------------------------------------------------------------------


def forward_setup_from_config(cfg: Mapping[str, Any], n_t: int) -> dict[str, Any]:
    """Window grid and Q wavelets for a record of ``n_t`` absolute samples.

    Wavelet ``k`` is the source wavelet attenuated to the window centre's
    absolute two-way time ``tau_k = c_k dt`` (s, from the trace origin; via
    :func:`q_wavelets_from_config`). Patches of this record must be convolved
    with their absolute start sample ``t0``.

    Returns:
        dict with ``wavelets`` (``(N, L)`` NumPy, shared by all traces),
        ``window_len`` (samples), ``overlap``, ``blend``, ``centres_s``
        (window centre TWT, s) and ``dt``.
    """
    dt_ms = cfg["data"]["dt_ms"]
    phys = cfg["physics"]
    window_len = int(round(phys["window_ms"] / dt_ms))
    overlap = phys["overlap"]
    if phys.get("taper", "hann") != "hann":
        raise ValueError(f"Only the 'hann' taper is implemented, got {phys['taper']!r}")
    n_win = n_windows(n_t, window_len, overlap)
    centres_s = window_centres(n_win, window_len, overlap) * dt_ms / 1000.0
    return {
        "wavelets": q_wavelets_from_config(cfg, centres_s),
        "window_len": window_len,
        "overlap": overlap,
        "blend": phys.get("blend", "input"),
        "centres_s": centres_s,
        "dt": dt_ms / 1000.0,
    }


def _check_grid(window_len: int, overlap: float) -> None:
    if int(window_len) != window_len or window_len < 1:
        raise ValueError(f"window_len must be a positive integer number of samples, got {window_len}")
    if not 0.0 < overlap < 1.0:
        raise ValueError(f"overlap must lie in (0, 1) for Hann blending, got {overlap}")
