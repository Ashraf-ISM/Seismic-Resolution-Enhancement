"""Tests for seisres.physics.wavelets (Phase 1)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from seisres.physics.wavelets import (
    amplitude_spectrum,
    amplitude_spectrum_torch,
    dominant_frequency,
    dominant_frequency_torch,
    n_samples,
    normalize,
    normalize_torch,
    nyquist,
    ormsby,
    ormsby_torch,
    phase_rotate,
    phase_rotate_torch,
    ricker,
    ricker_torch,
    time_axis,
)

DT = 0.002


def _is_symmetric_about_centre(w: np.ndarray, atol: float = 0.0) -> bool:
    """Symmetry about index n // 2 over the samples that have mirror partners."""
    n, c = len(w), len(w) // 2
    k = np.arange(1, n - c)
    return np.allclose(w[c + k], w[c - k], rtol=0, atol=atol)


def _is_antisymmetric_about_centre(w: np.ndarray, atol: float) -> bool:
    n, c = len(w), len(w) // 2
    k = np.arange(1, n - c)
    return np.allclose(w[c + k], -w[c - k], rtol=0, atol=atol) and abs(w[c]) <= atol


# ---------------------------------------------------------------------------
# Sampling / time axis / even-odd handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n, first, last", [(5, -2, 2), (4, -2, 1), (1, 0, 0), (100, -50, 49), (101, -50, 50)])
def test_time_axis_centring(n: int, first: int, last: int) -> None:
    t = time_axis(n, DT)
    assert len(t) == n
    assert t[n // 2] == 0.0
    assert t[0] == pytest.approx(first * DT) and t[-1] == pytest.approx(last * DT)


def test_n_samples_rounding_and_warning() -> None:
    assert n_samples(0.2, 0.002) == 100
    assert n_samples(0.202, 0.002) == 101
    with pytest.warns(UserWarning, match="not a multiple"):
        assert n_samples(0.201, 0.002) == 100  # 100.5 rounds to even
    with pytest.raises(ValueError):
        n_samples(0.0005, 0.002)
    with pytest.raises(ValueError):
        n_samples(0.2, 0.0)


def test_dt_is_respected() -> None:
    """Same physical wavelet at two sample intervals: values agree at common times."""
    w2 = ricker(30.0, 0.002, 0.202)
    w1 = ricker(30.0, 0.001, 0.201)  # 201 samples: centre lands on a common grid point
    np.testing.assert_allclose(w1[::2], w2, atol=1e-14)
    assert nyquist(0.004) == 125.0


# ---------------------------------------------------------------------------
# 1. Ricker symmetry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("length", [0.202, 0.2])  # odd (101) and even (100) samples
def test_ricker_symmetry_and_peak(length: float) -> None:
    w = ricker(25.0, DT, length)
    c = len(w) // 2
    assert w[c] == 1.0 and np.argmax(w) == c
    assert _is_symmetric_about_centre(w)  # exact (atol=0)


def test_ricker_odd_length_fully_symmetric() -> None:
    w = ricker(25.0, DT, 0.202)
    np.testing.assert_array_equal(w, w[::-1])


def test_ricker_analytic_values() -> None:
    f, t0 = 30.0, 0.01  # sample 5 after centre at dt=2 ms
    w = ricker(f, DT, 0.202)
    a = (math.pi * f * t0) ** 2
    assert w[50 + 5] == pytest.approx((1 - 2 * a) * math.exp(-a), rel=1e-12)
    # zero crossings at t = +-1 / (sqrt(2) pi f)
    tz = 1.0 / (math.sqrt(2) * math.pi * f)
    t = time_axis(len(w), DT)
    sign_change = np.where(np.diff(np.sign(w[50:])) != 0)[0][0]
    assert t[50 + sign_change] <= tz <= t[50 + sign_change + 1]


# ---------------------------------------------------------------------------
# 2. Ricker dominant frequency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("f", [15.0, 25.0, 30.0, 45.0, 60.0])
def test_ricker_peak_frequency(f: float) -> None:
    w = ricker(f, DT, 0.4)
    assert dominant_frequency(w, DT, "peak") == pytest.approx(f, rel=1e-4)


@pytest.mark.parametrize("f", [20.0, 30.0, 50.0])
def test_ricker_centroid_frequency(f: float) -> None:
    w = ricker(f, DT, 0.4)
    assert dominant_frequency(w, DT, "centroid") == pytest.approx(2 * f / math.sqrt(math.pi), rel=1e-6)


def test_ricker_spectrum_matches_analytic_shape() -> None:
    fp = 30.0
    freqs, amp = amplitude_spectrum(ricker(fp, DT, 0.4), DT)
    analytic = (2 / math.sqrt(math.pi)) * freqs**2 / fp**3 * np.exp(-((freqs / fp) ** 2))
    np.testing.assert_allclose(amp, analytic, atol=1e-6 * analytic.max())


def test_ricker_invalid_frequency() -> None:
    with pytest.raises(ValueError):
        ricker(0.0, DT, 0.2)
    with pytest.raises(ValueError):
        ricker(250.0, DT, 0.2)  # Nyquist at 2 ms
    with pytest.warns(UserWarning, match="aliased"):
        ricker(100.0, DT, 0.2)


# ---------------------------------------------------------------------------
# 3. Ormsby frequency-band behaviour
# ---------------------------------------------------------------------------


def test_ormsby_matches_inverse_fourier_of_trapezoid() -> None:
    """Closed form == numerical inverse cosine transform of the trapezoid."""
    f1, f2, f3, f4 = 5.0, 10.0, 40.0, 50.0
    w = ormsby(f1, f2, f3, f4, DT, 0.302)
    t = time_axis(len(w), DT)
    f = np.linspace(0.0, f4, 20_001)  # corners fall exactly on grid nodes
    trap = np.interp(f, [f1, f2, f3, f4], [0.0, 1.0, 1.0, 0.0], left=0.0, right=0.0)
    ref = 2.0 * np.trapezoid(trap[None, :] * np.cos(2 * np.pi * f[None, :] * t[:, None]), f, axis=1)
    ref /= ref[len(w) // 2]
    np.testing.assert_allclose(w, ref, atol=1e-6)


@pytest.mark.parametrize("length", [0.302, 0.3])
def test_ormsby_symmetry_and_peak(length: float) -> None:
    w = ormsby(5.0, 10.0, 60.0, 80.0, DT, length)
    c = len(w) // 2
    assert w[c] == pytest.approx(1.0, abs=1e-14)
    assert np.max(np.abs(w)) == pytest.approx(1.0, abs=1e-14)
    assert _is_symmetric_about_centre(w, atol=1e-15)


def test_ormsby_band_behaviour() -> None:
    f1, f2, f3, f4 = 5.0, 10.0, 40.0, 50.0
    dt = 0.001
    freqs, amp = amplitude_spectrum(ormsby(f1, f2, f3, f4, dt, 2.0), dt)
    passband = (freqs >= f2 + 2) & (freqs <= f3 - 2)
    a = amp / amp[passband].mean()
    assert np.all(np.abs(a[passband] - 1.0) < 0.01)              # flat passband
    assert np.interp(0.5 * (f1 + f2), freqs, a) == pytest.approx(0.5, abs=0.01)  # mid low ramp
    assert np.interp(0.5 * (f3 + f4), freqs, a) == pytest.approx(0.5, abs=0.01)  # mid high ramp
    assert a[freqs > f4 + 10].max() < 0.01                        # stopband above
    assert a[freqs < f1 - 2].max() < 0.01                         # stopband below


def test_ormsby_wider_band_is_shorter() -> None:
    """Wider bandwidth -> narrower central lobe (resolution sanity check)."""
    def main_lobe_width(w: np.ndarray) -> int:
        c = len(w) // 2
        return int(np.argmax(w[c:] < 0))

    narrow = ormsby(5.0, 10.0, 30.0, 40.0, DT, 0.302)
    broad = ormsby(5.0, 10.0, 80.0, 100.0, DT, 0.302)
    assert main_lobe_width(broad) < main_lobe_width(narrow)


@pytest.mark.parametrize("corners", [(10, 5, 40, 50), (5, 10, 50, 40), (5, 5, 40, 50), (5, 10, 40, 300)])
def test_ormsby_invalid_corners(corners: tuple) -> None:
    with pytest.raises(ValueError):
        ormsby(*map(float, corners), DT, 0.2)


def test_ormsby_triangle_allowed() -> None:
    w = ormsby(5.0, 30.0, 30.0, 60.0, DT, 0.2)  # f2 == f3
    assert np.isfinite(w).all()


# ---------------------------------------------------------------------------
# 4. Phase rotation
# ---------------------------------------------------------------------------


def _gaussian_envelope(sigma: float, dt: float, length: float) -> tuple[np.ndarray, np.ndarray]:
    t = time_axis(n_samples(length, dt), dt)
    return t, np.exp(-((t / sigma) ** 2))


@pytest.mark.parametrize("phase", [30.0, 90.0, -90.0, 135.0])
def test_phase_rotation_convention_on_narrowband_signal(phase: float) -> None:
    """For a narrowband Gabor pulse g(t) cos(2 pi f0 t), rotation by phi gives
    g(t) cos(2 pi f0 t + phi) (Bedrosian; negligible spectral overlap here).
    This pins the sign convention: +90 deg maps cos -> -sin."""
    f0, dt = 60.0, 0.001
    t, g = _gaussian_envelope(0.05, dt, 0.6)
    w = g * np.cos(2 * np.pi * f0 * t)
    expected = g * np.cos(2 * np.pi * f0 * t + np.deg2rad(phase))
    np.testing.assert_allclose(phase_rotate(w, phase), expected, atol=1e-8)


@pytest.mark.parametrize("length", [0.202, 0.2])
def test_phase_rotation_identities(length: float) -> None:
    w = ricker(30.0, DT, length)
    np.testing.assert_allclose(phase_rotate(w, 0.0), w, atol=1e-14)
    np.testing.assert_allclose(phase_rotate(w, 360.0), w, atol=1e-13)
    np.testing.assert_allclose(phase_rotate(w, 180.0), -w, atol=1e-14)
    np.testing.assert_allclose(phase_rotate(w, -180.0), -w, atol=1e-14)


def test_phase_rotation_90_gives_antisymmetric_wavelet() -> None:
    w90 = phase_rotate(ricker(30.0, DT, 0.202), 90.0)
    assert _is_antisymmetric_about_centre(w90, atol=1e-12)


def test_phase_rotation_composition_and_inverse() -> None:
    w = ricker(30.0, DT, 0.4)
    np.testing.assert_allclose(phase_rotate(phase_rotate(w, 40.0), 50.0), phase_rotate(w, 90.0), atol=1e-3)
    np.testing.assert_allclose(phase_rotate(phase_rotate(w, 90.0), -90.0), w, atol=1e-3)


def test_phase_rotation_preserves_amplitude_spectrum() -> None:
    w = ricker(30.0, DT, 0.4)
    _, a0 = amplitude_spectrum(w, DT)
    for phase in (45.0, 90.0, 150.0):
        _, a1 = amplitude_spectrum(phase_rotate(w, phase), DT)
        assert np.max(np.abs(a1 - a0)) < 3e-3 * a0.max()


def test_phase_rotation_batched() -> None:
    w = np.stack([ricker(30.0, DT, 0.2), ricker(40.0, DT, 0.2)])
    phases = np.array([45.0, -60.0])
    out = phase_rotate(w, phases)
    for i in range(2):
        np.testing.assert_allclose(out[i], phase_rotate(w[i], phases[i]), atol=1e-14)


# ---------------------------------------------------------------------------
# 5. Normalization
# ---------------------------------------------------------------------------


def test_normalize_peak_and_energy() -> None:
    w = 3.7 * ricker(30.0, DT, 0.2)
    p = normalize(w, "peak")
    assert np.max(np.abs(p)) == pytest.approx(1.0)
    e = normalize(w, "energy")
    assert np.sum(e**2) == pytest.approx(1.0)
    np.testing.assert_allclose(normalize(e, "peak"), p, atol=1e-14)  # same shape


def test_normalize_peak_preserves_polarity() -> None:
    w = -2.0 * ricker(30.0, DT, 0.2)
    p = normalize(w, "peak")
    assert p[len(p) // 2] == pytest.approx(-1.0)


def test_normalize_batched_and_errors() -> None:
    w = np.stack([ricker(20.0, DT, 0.2), 5.0 * ricker(40.0, DT, 0.2)])
    np.testing.assert_allclose(np.max(np.abs(normalize(w)), axis=-1), [1.0, 1.0])
    with pytest.raises(ValueError, match="all-zero"):
        normalize(np.zeros(10))
    with pytest.raises(ValueError, match="Unknown"):
        normalize(w, "l1")  # type: ignore[arg-type]


def test_amplitude_spectrum_db() -> None:
    freqs, a_db = amplitude_spectrum(ricker(30.0, DT, 0.2), DT, db=True)
    assert a_db.max() == pytest.approx(0.0)
    assert freqs[-1] == pytest.approx(nyquist(DT))


# ---------------------------------------------------------------------------
# 6. NumPy / PyTorch agreement and differentiability
# ---------------------------------------------------------------------------

F64 = torch.float64


@pytest.mark.parametrize("length", [0.202, 0.2])
def test_torch_ricker_ormsby_agree(length: float) -> None:
    np.testing.assert_allclose(ricker_torch(30.0, DT, length, dtype=F64).numpy(), ricker(30.0, DT, length), atol=1e-12)
    np.testing.assert_allclose(
        ormsby_torch(5.0, 10.0, 60.0, 80.0, DT, length, dtype=F64).numpy(),
        ormsby(5.0, 10.0, 60.0, 80.0, DT, length),
        atol=1e-12,
    )


def test_torch_float32_agreement() -> None:
    np.testing.assert_allclose(ricker_torch(30.0, DT, 0.2).numpy(), ricker(30.0, DT, 0.2), atol=1e-6)
    np.testing.assert_allclose(
        ormsby_torch(5.0, 10.0, 60.0, 80.0, DT, 0.2).numpy(), ormsby(5.0, 10.0, 60.0, 80.0, DT, 0.2), atol=1e-5
    )


def test_torch_ricker_batched_frequency() -> None:
    w = ricker_torch(torch.tensor([20.0, 40.0], dtype=F64), DT, 0.2, dtype=F64)
    assert w.shape == (2, 100)
    np.testing.assert_allclose(w[1].numpy(), ricker(40.0, DT, 0.2), atol=1e-12)


@pytest.mark.parametrize("length", [0.202, 0.2])
@pytest.mark.parametrize("phase", [0.0, 37.0, 90.0, -120.0])
def test_torch_phase_rotation_agrees(length: float, phase: float) -> None:
    w = ricker(30.0, DT, length)
    out = phase_rotate_torch(torch.from_numpy(w), phase).numpy()
    np.testing.assert_allclose(out, phase_rotate(w, phase), atol=1e-12)


def test_torch_normalize_spectrum_frequency_agree() -> None:
    w = 2.5 * phase_rotate(ricker(35.0, DT, 0.3), 30.0)
    wt = torch.from_numpy(w)
    for m in ("peak", "energy"):
        np.testing.assert_allclose(normalize_torch(wt, m).numpy(), normalize(w, m), atol=1e-14)
    f_np, a_np = amplitude_spectrum(w, DT)
    f_t, a_t = amplitude_spectrum_torch(wt, DT)
    np.testing.assert_allclose(f_t.numpy(), f_np, atol=1e-12)
    np.testing.assert_allclose(a_t.numpy(), a_np, atol=1e-12)
    for m in ("peak", "centroid"):
        assert float(dominant_frequency_torch(wt, DT, m)) == pytest.approx(dominant_frequency(w, DT, m), rel=1e-10)


def test_torch_gradients() -> None:
    f = torch.tensor(30.0, dtype=F64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: ricker_torch(x, DT, 0.1, dtype=F64), (f,))

    corners = [torch.tensor(v, dtype=F64, requires_grad=True) for v in (5.0, 10.0, 40.0, 50.0)]
    assert torch.autograd.gradcheck(
        lambda a, b, c, d: ormsby_torch(a, b, c, d, DT, 0.1, dtype=F64), tuple(corners)
    )

    w = torch.from_numpy(ricker(30.0, DT, 0.05)).requires_grad_(True)
    phase = torch.tensor(30.0, dtype=F64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, p: phase_rotate_torch(a, p, pad_factor=2), (w, phase))

    assert torch.autograd.gradcheck(lambda a: normalize_torch(a, "energy"), (w,))
    assert torch.autograd.gradcheck(lambda a: dominant_frequency_torch(a, DT, "centroid", nfft=256), (w,))


def test_torch_centroid_gradient_wrt_frequency_is_positive() -> None:
    """d(centroid)/d(f_p) = 2/sqrt(pi) for a Ricker; useful for learnable wavelets."""
    f = torch.tensor(30.0, dtype=F64, requires_grad=True)
    fc = dominant_frequency_torch(ricker_torch(f, DT, 0.4, dtype=F64), DT, "centroid")
    fc.backward()
    assert float(f.grad) == pytest.approx(2 / math.sqrt(math.pi), rel=5e-3)


@pytest.mark.gpu
def test_cpu_gpu_consistency() -> None:
    w_cpu = phase_rotate_torch(ricker_torch(30.0, DT, 0.2), 45.0)
    w_gpu = phase_rotate_torch(ricker_torch(30.0, DT, 0.2, device="cuda"), 45.0)
    np.testing.assert_allclose(w_gpu.cpu().numpy(), w_cpu.numpy(), atol=1e-5)
