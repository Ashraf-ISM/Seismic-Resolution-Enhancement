"""Tests for seisres.physics.attenuation (Phase 2)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from seisres.physics.attenuation import (
    attenuate_wavelet,
    attenuate_wavelet_torch,
    attenuation_filter,
    attenuation_filter_torch,
    q_wavelets_from_config,
    tau_from_time,
)
from seisres.physics.wavelets import (
    amplitude_spectrum,
    dominant_frequency,
    phase_rotate,
    ricker,
    time_axis,
)
from seisres.utils.config import ConfigError, load_config

DT = 0.002
F64 = torch.float64
FP = 30.0


@pytest.fixture
def w0() -> np.ndarray:
    return ricker(FP, DT, 0.402)  # odd length (201), long enough for deep tau


def _energy(w: np.ndarray) -> np.ndarray:
    return np.sum(w**2, axis=-1)


def _reference_attenuated_ricker(fp: float, t: np.ndarray, tau: float, q: float) -> np.ndarray:
    """Independent reference: numerical inverse cosine transform of the analytic
    Ricker spectrum times exp(-pi f tau / Q). No FFTs involved."""
    f = np.linspace(0.0, 0.5 / DT, 50_001)
    spec = (2 / math.sqrt(math.pi)) * f**2 / fp**3 * np.exp(-((f / fp) ** 2))
    integrand = spec * np.exp(-np.pi * f * tau / q) * np.cos(2 * np.pi * f * t[:, None])
    return 2.0 * np.trapezoid(integrand, f, axis=1)


# ---------------------------------------------------------------------------
# Filter itself
# ---------------------------------------------------------------------------


def test_filter_values_and_shape() -> None:
    f = np.array([0.0, 10.0, 50.0])
    a = attenuation_filter(f, np.array([0.0, 1.0]), 100.0)
    assert a.shape == (2, 3)
    np.testing.assert_allclose(a[0], 1.0)
    np.testing.assert_allclose(a[1], np.exp(-np.pi * f / 100.0), rtol=1e-15)
    assert np.all((a >= 0) & (a <= 1))


def test_filter_numerically_stable_for_extreme_attenuation() -> None:
    f = np.linspace(0, 250, 11)
    a = attenuation_filter(f, 10.0, 1.0)  # exponent down to ~ -7850
    assert np.all(np.isfinite(a)) and a[0] == 1.0 and a[-1] == 0.0
    a32 = attenuation_filter_torch(torch.linspace(0, 250, 11), 10.0, 1.0)
    assert torch.isfinite(a32).all()


@pytest.mark.parametrize("bad", [dict(tau=-0.1, q=100.0), dict(tau=0.5, q=0.0), dict(tau=0.5, q=-50.0),
                                 dict(tau=0.5, q=float("nan")), dict(tau=float("inf"), q=100.0)])
def test_invalid_tau_q_rejected(w0: np.ndarray, bad: dict) -> None:
    with pytest.raises(ValueError):
        attenuate_wavelet(w0, DT, bad["tau"], bad["q"])
    with pytest.raises(ValueError):
        attenuate_wavelet_torch(torch.from_numpy(w0), DT, bad["tau"], bad["q"])


# ---------------------------------------------------------------------------
# 1. Attenuation increases with time
# ---------------------------------------------------------------------------


def test_attenuation_increases_with_time(w0: np.ndarray) -> None:
    taus = np.array([0.0, 0.25, 0.5, 1.0, 1.5])
    w = attenuate_wavelet(w0, DT, taus, 100.0)
    c = w.shape[-1] // 2
    assert np.all(np.diff(w[:, c]) < 0)           # peak amplitude decreases
    assert np.all(np.diff(_energy(w)) < 0)        # energy decreases
    fc = dominant_frequency(w, DT, "centroid")
    assert np.all(np.diff(fc) < 0)                # spectrum shifts to lower frequency


# ---------------------------------------------------------------------------
# 2. Higher frequencies attenuate more strongly
# ---------------------------------------------------------------------------


def test_higher_frequencies_attenuate_more(w0: np.ndarray) -> None:
    tau, q = 0.8, 80.0
    freqs, a0 = amplitude_spectrum(w0, DT)
    _, a1 = amplitude_spectrum(attenuate_wavelet(w0, DT, tau, q), DT)
    band = (freqs > 5) & (freqs < 90)
    ratio = a1[band] / a0[band]
    assert np.all(np.diff(ratio) < 0)
    # Where W0 is significant, the spectral ratio follows the model
    # ln(A1/A0) = -pi f tau / Q. (Cropping the broadened wavelet back to n
    # samples perturbs the ratio where W0 is weak; see the next test.)
    strong = a0 >= 0.1 * a0.max()
    np.testing.assert_allclose(a1[strong] / a0[strong], np.exp(-np.pi * freqs[strong] * tau / q), rtol=5e-4)


def test_truncation_error_decreases_with_wavelet_length() -> None:
    """The attenuated wavelet is broader than W0; cropping to n samples is the
    only approximation, and its spectral effect shrinks as n grows."""
    tau, q = 0.8, 80.0
    errs = []
    for length in (0.202, 0.402, 0.802):
        w0 = ricker(FP, DT, length)
        freqs, a0 = amplitude_spectrum(w0, DT)
        _, a1 = amplitude_spectrum(attenuate_wavelet(w0, DT, tau, q), DT)
        b = a0 >= 0.01 * a0.max()
        errs.append(np.max(np.abs(a1[b] / a0[b] / np.exp(-np.pi * freqs[b] * tau / q) - 1)))
    assert errs[0] > errs[1] > errs[2]


def test_spectral_ratio_slope_recovers_q(w0: np.ndarray) -> None:
    """The classical spectral-ratio method recovers the Q used to attenuate."""
    tau, q = 0.6, 75.0
    freqs, a0 = amplitude_spectrum(w0, DT)
    _, a1 = amplitude_spectrum(attenuate_wavelet(w0, DT, tau, q), DT)
    band = (freqs > 10) & (freqs < 70)
    slope = np.polyfit(freqs[band], np.log(a1[band] / a0[band]), 1)[0]
    assert -np.pi * tau / slope == pytest.approx(q, rel=1e-3)


# ---------------------------------------------------------------------------
# 3. Larger Q produces weaker attenuation; 4. Q -> inf is identity
# ---------------------------------------------------------------------------


def test_larger_q_weaker_attenuation(w0: np.ndarray) -> None:
    qs = np.array([20.0, 50.0, 100.0, 200.0, 1000.0])
    w = attenuate_wavelet(w0, DT, 1.0, qs)
    assert w.shape == (5, len(w0))
    assert np.all(np.diff(_energy(w)) > 0)
    assert np.all(np.diff(dominant_frequency(w, DT, "centroid")) > 0)


@pytest.mark.parametrize("q", [1e12, float("inf")])
def test_very_large_q_is_no_attenuation(w0: np.ndarray, q: float) -> None:
    np.testing.assert_allclose(attenuate_wavelet(w0, DT, 2.0, q), w0, atol=1e-10)
    out_t = attenuate_wavelet_torch(torch.from_numpy(w0), DT, 2.0, q)
    np.testing.assert_allclose(out_t.numpy(), w0, atol=1e-10)


def test_tau_zero_is_identity(w0: np.ndarray) -> None:
    np.testing.assert_allclose(attenuate_wavelet(w0, DT, 0.0, 30.0), w0, atol=1e-14)


def test_attenuation_depends_only_on_tau_over_q(w0: np.ndarray) -> None:
    np.testing.assert_allclose(
        attenuate_wavelet(w0, DT, 0.5, 50.0), attenuate_wavelet(w0, DT, 1.0, 100.0), atol=1e-14
    )


# ---------------------------------------------------------------------------
# 6. CPU numerical correctness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tau, q", [(0.5, 100.0), (1.0, 50.0), (2.0, 30.0)])
def test_matches_independent_analytic_reference(w0: np.ndarray, tau: float, q: float) -> None:
    ref = _reference_attenuated_ricker(FP, time_axis(len(w0), DT), tau, q)
    np.testing.assert_allclose(attenuate_wavelet(w0, DT, tau, q), ref, atol=1e-7)


@pytest.mark.parametrize("length", [0.402, 0.4])
def test_zero_phase_preserved_and_centred(length: float) -> None:
    w0 = ricker(FP, DT, length)
    w = attenuate_wavelet(w0, DT, 1.0, 50.0)
    n, c = len(w), len(w) // 2
    assert w.shape == w0.shape and np.argmax(w) == c
    k = np.arange(1, n - c)
    np.testing.assert_allclose(w[c + k], w[c - k], atol=1e-12 if n % 2 else 2e-4)


def test_normalize_option(w0: np.ndarray) -> None:
    w = attenuate_wavelet(w0, DT, [0.5, 1.5], 50.0, normalize_method="peak")
    np.testing.assert_allclose(np.max(np.abs(w), axis=-1), 1.0)
    w = attenuate_wavelet(w0, DT, [0.5, 1.5], 50.0, normalize_method="energy")
    np.testing.assert_allclose(_energy(w), 1.0)


def test_phase_model_hook(w0: np.ndarray) -> None:
    zero = attenuate_wavelet(w0, DT, 1.0, 50.0, phase_model=lambda f, tau, q: np.zeros_like(f))
    np.testing.assert_allclose(zero, attenuate_wavelet(w0, DT, 1.0, 50.0), atol=1e-14)

    # A constant +30 deg phase on f > 0 must agree with Phase 1's phase rotation
    # (differences only at the DC/Nyquist bins, where Ricker energy is ~0).
    def const_phase(f, tau, q):
        return np.where(f > 0, np.deg2rad(30.0), 0.0) * np.ones_like(tau)

    rotated = attenuate_wavelet(w0, DT, 1.0, 50.0, phase_model=const_phase)
    expected = phase_rotate(attenuate_wavelet(w0, DT, 1.0, 50.0), 30.0)
    np.testing.assert_allclose(rotated, expected, atol=1e-4)


# ---------------------------------------------------------------------------
# Broadcasting / batching / dimension preservation
# ---------------------------------------------------------------------------


def test_broadcasting_shapes(w0: np.ndarray) -> None:
    n = len(w0)
    assert attenuate_wavelet(w0, DT, 0.5, 100.0).shape == (n,)
    assert attenuate_wavelet(w0, DT, [0.2, 0.5, 1.0], 100.0).shape == (3, n)
    assert attenuate_wavelet(w0, DT, [0.2, 0.5, 1.0], [80.0, 100.0, 120.0]).shape == (3, n)

    batch = np.stack([w0, ricker(40.0, DT, 0.402)])[:, None, :]       # (B=2, 1, n)
    out = attenuate_wavelet(batch, DT, np.array([0.2, 0.5, 1.0]), np.array([[50.0], [150.0]]))
    assert out.shape == (2, 3, n)
    np.testing.assert_allclose(out[1, 2], attenuate_wavelet(batch[1, 0], DT, 1.0, 150.0), atol=1e-14)


def test_per_window_q_matches_individual_calls(w0: np.ndarray) -> None:
    taus, qs = np.array([0.3, 0.9]), np.array([60.0, 140.0])
    out = attenuate_wavelet(w0, DT, taus, qs)
    for i in range(2):
        np.testing.assert_allclose(out[i], attenuate_wavelet(w0, DT, taus[i], qs[i]), atol=1e-14)


# ---------------------------------------------------------------------------
# PyTorch: agreement and 5. gradients
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("length", [0.402, 0.4])
def test_torch_matches_numpy(length: float) -> None:
    w0 = ricker(FP, DT, length)
    taus, qs = np.array([0.0, 0.4, 1.2]), np.array([100.0, 60.0, 30.0])
    out_np = attenuate_wavelet(w0, DT, taus, qs)
    out_t = attenuate_wavelet_torch(torch.from_numpy(w0), DT, torch.from_numpy(taus), torch.from_numpy(qs))
    np.testing.assert_allclose(out_t.numpy(), out_np, atol=1e-13)
    out_32 = attenuate_wavelet_torch(torch.from_numpy(w0).float(), DT, torch.from_numpy(taus).float(), 100.0)
    np.testing.assert_allclose(out_32.numpy(), attenuate_wavelet(w0, DT, taus, 100.0), atol=1e-6)


def test_torch_float32_extreme_attenuation_is_finite() -> None:
    w = attenuate_wavelet_torch(torch.from_numpy(ricker(FP, DT, 0.2)).float(), DT, 5.0, 2.0)
    assert torch.isfinite(w).all()


def test_gradcheck_wrt_wavelet_tau_q() -> None:
    w0 = torch.from_numpy(ricker(FP, DT, 0.06)).requires_grad_(True)
    tau = torch.tensor([0.3, 0.8], dtype=F64, requires_grad=True)
    q = torch.tensor([60.0, 120.0], dtype=F64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda w, t, qq: attenuate_wavelet_torch(w, DT, t, qq, pad_factor=2), (w0, tau, q)
    )


def test_gradient_signs_physically_meaningful() -> None:
    """Energy increases with Q and decreases with tau."""
    w0 = torch.from_numpy(ricker(FP, DT, 0.402))
    q = torch.tensor(80.0, dtype=F64, requires_grad=True)
    tau = torch.tensor(0.7, dtype=F64, requires_grad=True)
    energy = (attenuate_wavelet_torch(w0, DT, tau, q) ** 2).sum()
    energy.backward()
    assert float(q.grad) > 0 and float(tau.grad) < 0


def test_q_can_be_learned_by_gradient_descent() -> None:
    """Fit log Q to an attenuated target: gradients flow through the full operator."""
    w0 = torch.from_numpy(ricker(FP, DT, 0.402))
    target = attenuate_wavelet_torch(w0, DT, 1.0, 70.0)
    log_q = torch.tensor(math.log(150.0), dtype=F64, requires_grad=True)
    opt = torch.optim.Adam([log_q], lr=0.05)
    for _ in range(300):
        opt.zero_grad()
        loss = ((attenuate_wavelet_torch(w0, DT, 1.0, torch.exp(log_q)) - target) ** 2).sum()
        loss.backward()
        opt.step()
    assert float(torch.exp(log_q.detach())) == pytest.approx(70.0, rel=1e-3)


def test_torch_phase_model_hook_matches_numpy(w0: np.ndarray) -> None:
    def phase_np(f, tau, q):
        return 0.1 * np.sin(np.pi * f / f[-1]) * tau / q * 50

    def phase_t(f, tau, q):
        return 0.1 * torch.sin(math.pi * f / f[-1]) * tau / q * 50

    out_np = attenuate_wavelet(w0, DT, [0.5, 1.0], 80.0, phase_model=phase_np)
    out_t = attenuate_wavelet_torch(torch.from_numpy(w0), DT, torch.tensor([0.5, 1.0], dtype=F64), 80.0,
                                    phase_model=phase_t)
    np.testing.assert_allclose(out_t.numpy(), out_np, atol=1e-13)


@pytest.mark.gpu
def test_cpu_gpu_consistency() -> None:
    w0 = torch.from_numpy(ricker(FP, DT, 0.402)).float()
    cpu = attenuate_wavelet_torch(w0, DT, torch.tensor([0.3, 1.0]), 60.0)
    gpu = attenuate_wavelet_torch(w0.cuda(), DT, torch.tensor([0.3, 1.0], device="cuda"), 60.0)
    np.testing.assert_allclose(gpu.cpu().numpy(), cpu.numpy(), atol=1e-5)


# ---------------------------------------------------------------------------
# Config interface
# ---------------------------------------------------------------------------


def test_q_wavelets_from_config(config_dir: Path) -> None:
    cfg = load_config(config_dir / "base.yaml")
    times = [0.1, 0.5, 1.0]
    w = q_wavelets_from_config(cfg, times)
    n = round(cfg["wavelet"]["length_ms"] / cfg["data"]["dt_ms"])
    assert w.shape == (3, n)
    assert np.all(np.diff(_energy(w)) < 0)

    off = load_config(config_dir / "base.yaml", overrides=["physics.attenuation.enabled=false"])
    w_off = q_wavelets_from_config(off, times)
    np.testing.assert_allclose(w_off, np.broadcast_to(w_off[0], w_off.shape))


def test_unimplemented_tau_convention_rejected(config_dir: Path) -> None:
    """tau = two-way time is the fixed project convention; anything else is
    rejected both at config load and (defence in depth) by the attenuation code."""
    with pytest.raises(ConfigError, match="two-way time"):
        load_config(config_dir / "base.yaml", overrides=["physics.attenuation.tau_convention=owt"])
    cfg = load_config(config_dir / "base.yaml", overrides=["physics.attenuation.tau_convention=owt"],
                      validate=False)
    with pytest.raises(ValueError, match="not implemented"):
        q_wavelets_from_config(cfg, [0.5])
    with pytest.raises(ValueError):
        tau_from_time([-0.1], "twt")
