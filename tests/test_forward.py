"""Tests for seisres.physics.forward (Phase 3): the differentiable forward operator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.signal import convolve as scipy_convolve

from seisres.physics.attenuation import attenuate_wavelet, attenuate_wavelet_torch
from seisres.physics.forward import (
    forward_setup_from_config,
    n_windows,
    nonstationary_convolve,
    nonstationary_convolve_reference,
    operator_matrix_reference,
    taper_weights,
    window_centres,
)
from seisres.physics.wavelets import ricker
from seisres.utils.config import load_config

F64 = torch.float64
DT = 0.002
BLENDS = ("input", "output")


def _conv(r: np.ndarray, w: np.ndarray, W: int = 20, ov: float = 0.5, **kw) -> np.ndarray:
    """Run the torch operator on NumPy inputs in float64."""
    return nonstationary_convolve(torch.from_numpy(r), torch.from_numpy(w), W, ov, **kw).numpy()


def _trace(r1d: np.ndarray) -> np.ndarray:
    return r1d.reshape(1, 1, -1, 1)


def _same_conv_reference(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """'same' convolution with wavelet centre at L // 2, via scipy full convolution."""
    c = len(w) // 2
    return scipy_convolve(x, w, mode="full")[c : c + len(x)]


# ---------------------------------------------------------------------------
# Window grid and tapers (5. overlap blending)
# ---------------------------------------------------------------------------


def test_window_grid() -> None:
    assert n_windows(512, 100, 0.5) == 10   # starts 0, 50, ..., 450 -> last ends at 550 >= 512
    assert n_windows(100, 100, 0.5) == 1
    assert n_windows(101, 100, 0.5) == 2
    np.testing.assert_allclose(window_centres(3, 100, 0.5), [49.5, 99.5, 149.5])
    for bad in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError):
            n_windows(512, 100, bad)


@pytest.mark.parametrize("overlap", [0.1, 0.25, 0.5, 0.6, 0.75, 0.9])
@pytest.mark.parametrize("W", [20, 21, 100])
def test_tapers_partition_of_unity(overlap: float, W: int) -> None:
    T = 600
    N = n_windows(T, W, overlap)
    g = taper_weights(torch.arange(T, dtype=F64), N, W, overlap)
    assert g.shape == (N, T)
    assert bool((g >= 0).all())
    torch.testing.assert_close(g.sum(0), torch.ones(T, dtype=F64), rtol=0, atol=1e-14)


def test_tapers_50pct_are_exact_hann_without_normalization() -> None:
    W, T = 40, 400
    N = n_windows(T, W, 0.5)
    g = taper_weights(torch.arange(T, dtype=F64), N, W, 0.5).numpy()
    c = window_centres(N, W, 0.5)
    k = 3
    t = np.arange(T)
    u = (t - c[k]) / W
    hann = np.where(np.abs(u) < 0.5, np.cos(np.pi * u) ** 2, 0.0)
    np.testing.assert_allclose(g[k], hann, atol=1e-15)
    # Each weight is 1 at its own centre when the centre is on a sample (odd W)
    gW = taper_weights(torch.arange(T, dtype=F64), n_windows(T, 41, 0.5), 41, 0.5).numpy()
    c41 = window_centres(gW.shape[0], 41, 0.5)
    for k in range(1, gW.shape[0] - 1):
        if float(c41[k]).is_integer():
            assert gW[k, int(c41[k])] == pytest.approx(1.0)


def test_tapers_flat_at_ends_and_smooth() -> None:
    W, ov, T = 50, 0.5, 300
    N = n_windows(T, W, ov)
    g = taper_weights(torch.arange(T, dtype=F64), N, W, ov).numpy()
    c = window_centres(N, W, ov)
    assert np.all(g[0, : int(c[0]) + 1] == 1.0)
    assert np.all(g[-1, int(np.ceil(c[-1])) :] == 1.0)
    # Smooth blending: no weight jumps by more than ~pi/W per sample
    assert np.max(np.abs(np.diff(g, axis=1))) < np.pi / W + 1e-12


def test_tapers_depend_on_absolute_time() -> None:
    W, ov, N = 30, 0.5, 12
    full = taper_weights(torch.arange(300, dtype=F64), N, W, ov)
    patch = taper_weights(torch.arange(77, 77 + 64, dtype=F64), N, W, ov)
    torch.testing.assert_close(patch, full[:, 77 : 77 + 64])


# ---------------------------------------------------------------------------
# 1. Impulse response
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("L", [41, 40])
def test_impulse_response_stationary(L: int) -> None:
    w = ricker(30.0, DT, L * DT)
    T, s = 200, 90
    r = np.zeros(T)
    r[s] = 1.0
    d = _conv(_trace(r), w[None, :])[0, 0, :, 0]
    expected = np.zeros(T)
    expected[s - L // 2 : s - L // 2 + L] = w
    np.testing.assert_allclose(d, expected, atol=1e-15)
    assert np.argmax(d) == s  # zero-phase wavelet peaks at the reflector


@pytest.mark.parametrize("blend", BLENDS)
def test_impulse_at_window_centre_returns_that_window_wavelet(blend: str) -> None:
    """At 50 % overlap with odd W, g_k = 1 exactly at c_k: the impulse response
    is exactly w_k (for 'input'); for 'output' the response is exact at t = c_k."""
    W, ov, T = 41, 0.5, 300
    N = n_windows(T, W, ov)
    rng = np.random.default_rng(1)
    w = rng.standard_normal((N, 15))
    c = window_centres(N, W, ov)
    k = next(i for i in range(1, N - 1) if float(c[i]).is_integer())
    s = int(c[k])
    r = np.zeros(T)
    r[s] = 1.0
    d = _conv(_trace(r), w, W, ov, blend=blend)[0, 0, :, 0]
    if blend == "input":
        np.testing.assert_allclose(d[s - 7 : s + 8], w[k], atol=1e-14)
    else:
        assert d[s] == pytest.approx(w[k, 7], abs=1e-14)


def test_impulse_between_windows_is_blend() -> None:
    """'input' mode: the response to a reflector at s is sum_k g_k(s) w_k."""
    W, ov, T = 40, 0.5, 300
    N = n_windows(T, W, ov)
    rng = np.random.default_rng(2)
    w = rng.standard_normal((N, 11))
    s = 123
    r = np.zeros(T)
    r[s] = 1.0
    g = taper_weights(torch.arange(T, dtype=F64), N, W, ov).numpy()[:, s]
    assert np.count_nonzero(g > 1e-12) == 2
    d = _conv(_trace(r), w, W, ov)[0, 0, :, 0]
    np.testing.assert_allclose(d[s - 5 : s + 6], g @ w, atol=1e-14)


# ---------------------------------------------------------------------------
# 2. Stationary convolution against scipy/NumPy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("L", [1, 2, 25, 24, 101])
def test_stationary_matches_scipy(L: int) -> None:
    rng = np.random.default_rng(L)
    r = rng.standard_normal((2, 1, 150, 4))
    w = rng.standard_normal(L)
    d = _conv(r, w[None, :])
    for b in range(2):
        for x in range(4):
            np.testing.assert_allclose(d[b, 0, :, x], _same_conv_reference(r[b, 0, :, x], w), atol=1e-12)
            np.testing.assert_allclose(d[b, 0, :, x], np.convolve(r[b, 0, :, x], w)[L // 2 : L // 2 + 150],
                                       atol=1e-12)


@pytest.mark.parametrize("blend", BLENDS)
@pytest.mark.parametrize("overlap", [0.3, 0.5, 0.8])
def test_identical_window_wavelets_reduce_to_stationary(blend: str, overlap: float) -> None:
    rng = np.random.default_rng(3)
    T, W = 256, 50
    N = n_windows(T, W, overlap)
    w = rng.standard_normal(31)
    r = rng.standard_normal((1, 1, T, 3))
    d_ns = _conv(r, np.tile(w, (N, 1)), W, overlap, blend=blend)
    d_st = _conv(r, w[None, :], W, overlap)
    np.testing.assert_allclose(d_ns, d_st, atol=1e-12)


def test_wavelet_longer_than_trace() -> None:
    rng = np.random.default_rng(4)
    r = rng.standard_normal((1, 1, 20, 2))
    w = rng.standard_normal(51)
    d = _conv(r, w[None, :])
    np.testing.assert_allclose(d[0, 0, :, 1], _same_conv_reference(r[0, 0, :, 1], w), atol=1e-12)


# ---------------------------------------------------------------------------
# 3. Non-stationary synthetic example
# ---------------------------------------------------------------------------


def test_nonstationary_q_example_shallow_vs_deep() -> None:
    """Two identical reflectors, shallow and deep, under Q = 50: the deep
    response is weaker and lower-frequency, and each one matches the
    attenuated wavelet at its own window centre."""
    W, ov, T, q = 51, 0.5, 600, 50.0
    N = n_windows(T, W, ov)
    c = window_centres(N, W, ov)
    w0 = ricker(30.0, DT, 0.202)
    wq = attenuate_wavelet(w0, DT, c * DT, q)
    # With odd W and 50 % overlap only even-k centres fall exactly on a sample
    on_sample = [k for k in range(1, N - 1) if float(c[k]).is_integer()]
    k1, k2 = on_sample[0], on_sample[-1]
    s1, s2 = int(c[k1]), int(c[k2])
    r = np.zeros(T)
    r[[s1, s2]] = 1.0
    d = _conv(_trace(r), wq, W, ov)[0, 0, :, 0]
    h = len(w0) // 2
    np.testing.assert_allclose(d[s1 - h : s1 + h + 1], wq[k1], atol=1e-12)
    np.testing.assert_allclose(d[s2 - h : s2 + h + 1], wq[k2], atol=1e-12)
    assert d[s2] < d[s1]

    def centroid(x: np.ndarray) -> float:
        a = np.abs(np.fft.rfft(x, 4096))
        f = np.fft.rfftfreq(4096, DT)
        return float(np.sum(f * a) / np.sum(a))

    assert centroid(d[s2 - h : s2 + h + 1]) < centroid(d[s1 - h : s1 + h + 1])


def test_window_approximation_converges_to_exact_per_reflector_attenuation() -> None:
    """Exact non-stationary model: every reflector gets W(f, tau = s dt). The
    windowed operator approximates it; the error must shrink as windows shrink."""
    T, q = 400, 40.0
    w0 = ricker(30.0, DT, 0.202)
    rng = np.random.default_rng(5)
    r = rng.standard_normal(T) * (rng.random(T) < 0.1)
    exact_w = attenuate_wavelet(w0, DT, np.arange(T) * DT, q)          # (T, L)
    h = len(w0) // 2
    exact = np.zeros(T + 2 * h)
    for s in np.flatnonzero(r):
        exact[s : s + 2 * h + 1] += r[s] * exact_w[s]
    exact = exact[h : h + T]

    errs = []
    for W in (200, 100, 50, 20):
        N = n_windows(T, W, 0.5)
        wq = attenuate_wavelet(w0, DT, window_centres(N, W, 0.5) * DT, q)
        d = _conv(_trace(r), wq, W, 0.5)[0, 0, :, 0]
        errs.append(np.linalg.norm(d - exact) / np.linalg.norm(exact))
    assert all(a > b for a, b in zip(errs, errs[1:])), errs
    assert errs[-1] < 0.01


# ---------------------------------------------------------------------------
# 4. Boundary handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("blend", BLENDS)
@pytest.mark.parametrize("L", [21, 20])
def test_edges_truncate_and_do_not_wrap(blend: str, L: int) -> None:
    rng = np.random.default_rng(6)
    W, ov, T = 30, 0.5, 120
    N = n_windows(T, W, ov)
    w = rng.standard_normal((N, L))
    c = L // 2
    # Reflector at the first sample: only the causal part w[c:] is recorded
    r = np.zeros(T)
    r[0] = 1.0
    d = _conv(_trace(r), w, W, ov, blend=blend)[0, 0, :, 0]
    if blend == "input":
        np.testing.assert_allclose(d[: L - c], w[0, c:], atol=1e-14)  # g_0 = 1 at t = 0
    assert np.all(d[L - c :] == 0.0)                                    # nothing wraps to the end
    # Reflector at the last sample
    r = np.zeros(T)
    r[-1] = 1.0
    d = _conv(_trace(r), w, W, ov, blend=blend)[0, 0, :, 0]
    if blend == "input":
        np.testing.assert_allclose(d[T - 1 - c :], w[-1, : c + 1], atol=1e-14)
    assert np.all(d[: T - 1 - c] == 0.0)


def test_output_shape_dtype_device_preserved() -> None:
    r = torch.randn(3, 1, 128, 17)
    w = torch.randn(n_windows(128, 50, 0.5), 33, dtype=F64)  # cast to r's dtype
    d = nonstationary_convolve(r, w, 50, 0.5)
    assert d.shape == r.shape and d.dtype == r.dtype and d.device == r.device


def test_input_validation() -> None:
    r = torch.randn(1, 1, 100, 2)
    with pytest.raises(ValueError, match="do not cover"):
        nonstationary_convolve(r, torch.randn(2, 11), 20, 0.5)
    with pytest.raises(ValueError, match="do not cover"):
        nonstationary_convolve(r, torch.randn(n_windows(100, 20, 0.5), 11), 20, 0.5, t0=50)
    with pytest.raises(ValueError, match=r"\(B, 1, T, X\)"):
        nonstationary_convolve(torch.randn(1, 100, 2), torch.randn(1, 11), 20, 0.5)
    with pytest.raises(ValueError, match=r"\(N, L\)"):
        nonstationary_convolve(r, torch.randn(11), 20, 0.5)
    with pytest.raises(ValueError, match="blend"):
        nonstationary_convolve(r, torch.randn(9, 11), 20, 0.5, blend="mix")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="overlap"):
        nonstationary_convolve(r, torch.randn(9, 11), 20, 0.0)


def test_patch_with_t0_matches_full_section_interior() -> None:
    """A patch convolved with its absolute offset t0 equals the full-section
    result away from the patch edges (where the patch lacks outside reflectors)."""
    rng = np.random.default_rng(7)
    T, W, ov, L = 300, 40, 0.5, 21
    N = n_windows(T, W, ov)
    w = rng.standard_normal((N, L))
    r = rng.standard_normal((1, 1, T, 2))
    full = _conv(r, w, W, ov)
    starts = np.array([37, 150])
    patches = np.concatenate([r[:, :, s : s + 128] for s in starts])
    d = _conv(patches, w, W, ov, t0=torch.from_numpy(starts))
    h = L // 2
    for i, s in enumerate(starts):
        np.testing.assert_allclose(d[i, 0, h:-h], full[0, 0, s + h : s + 128 - h], atol=1e-12)
    # Without t0 the patch would use the wrong (shallow) wavelets
    d_wrong = _conv(patches[1:], w, W, ov)
    assert not np.allclose(d_wrong[0, 0, h:-h], full[0, 0, 150 + h : 150 + 128 - h])


# ---------------------------------------------------------------------------
# 6. Gradient propagation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("blend", BLENDS)
def test_gradcheck_r_and_wavelets(blend: str) -> None:
    T, W, ov = 24, 10, 0.5
    N = n_windows(T + 5, W, ov)
    r = torch.randn(2, 1, T, 2, dtype=F64, requires_grad=True)
    w = torch.randn(N, 7, dtype=F64, requires_grad=True)
    t0 = torch.tensor([0, 5])
    assert torch.autograd.gradcheck(
        lambda a, b: nonstationary_convolve(a, b, W, ov, t0=t0, blend=blend), (r, w)
    )


@pytest.mark.parametrize("blend", BLENDS)
def test_vjp_equals_reference_adjoint(blend: str) -> None:
    """The gradient w.r.t. r is A^T v, with A the explicit reference matrix."""
    rng = np.random.default_rng(8)
    T, W, ov = 64, 16, 0.5
    w = rng.standard_normal((n_windows(T, W, ov), 9))
    r = torch.from_numpy(rng.standard_normal((1, 1, T, 1))).requires_grad_(True)
    v = rng.standard_normal(T)
    d = nonstationary_convolve(r, torch.from_numpy(w), W, ov, blend=blend)
    d.backward(torch.from_numpy(v).reshape(1, 1, T, 1))
    A = operator_matrix_reference(T, w, W, ov, blend=blend)
    np.testing.assert_allclose(r.grad.numpy().ravel(), A.T @ v, atol=1e-12)


def test_gradient_flows_to_q_through_wavelets() -> None:
    T, W, ov = 256, 50, 0.5
    N = n_windows(T, W, ov)
    q = torch.tensor(80.0, dtype=F64, requires_grad=True)
    tau = torch.from_numpy(window_centres(N, W, ov) * DT)
    w0 = torch.from_numpy(ricker(30.0, DT, 0.1))
    wavelets = attenuate_wavelet_torch(w0, DT, tau, q)               # (N, L), in graph
    r = torch.zeros(1, 1, T, 1, dtype=F64)
    r[0, 0, 200, 0] = 1.0
    nonstationary_convolve(r, wavelets, W, ov).pow(2).sum().backward()
    assert q.grad is not None and float(q.grad) > 0  # more Q -> more energy


def test_no_grad_leak_through_tapers() -> None:
    """Gradients exist only for inputs that require them (tapers are constants)."""
    r = torch.randn(1, 1, 64, 2, requires_grad=True)
    w = torch.randn(n_windows(64, 16, 0.5), 9)
    nonstationary_convolve(r, w, 16, 0.5).sum().backward()
    assert r.grad is not None and w.grad is None


# ---------------------------------------------------------------------------
# 7. Random comparison with NumPy reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("blend", BLENDS)
@pytest.mark.parametrize("L", [31, 30, 5])
@pytest.mark.parametrize("overlap", [0.25, 0.5, 0.75])
def test_random_vs_reference_float64(blend: str, L: int, overlap: float) -> None:
    rng = np.random.default_rng(hash((blend, L, overlap)) % 2**32)
    T, W = 90, 24
    t0 = np.array([0, 17, 40])
    w = rng.standard_normal((n_windows(int(t0.max()) + T, W, overlap), L))
    r = rng.standard_normal((3, 1, T, 4))
    d = _conv(r, w, W, overlap, t0=torch.from_numpy(t0), blend=blend)
    ref = nonstationary_convolve_reference(r, w, W, overlap, t0, blend)
    np.testing.assert_allclose(d, ref, atol=1e-12)


@pytest.mark.parametrize("blend", BLENDS)
def test_random_vs_reference_float32(blend: str) -> None:
    rng = np.random.default_rng(9)
    T, W, ov = 128, 50, 0.5
    w = ricker(30.0, DT, 0.1)
    wq = attenuate_wavelet(w, DT, window_centres(n_windows(T, W, ov), W, ov) * DT, 60.0)
    r = rng.standard_normal((2, 1, T, 8)) * 0.1
    d32 = nonstationary_convolve(torch.from_numpy(r).float(), torch.from_numpy(wq).float(), W, ov, blend=blend)
    ref = nonstationary_convolve_reference(r, wq, W, ov, blend=blend)
    np.testing.assert_allclose(d32.numpy(), ref, atol=1e-5)


def test_linearity() -> None:
    rng = np.random.default_rng(10)
    T, W, ov = 100, 30, 0.5
    w = rng.standard_normal((n_windows(T, W, ov), 15))
    r1, r2 = rng.standard_normal((2, 1, 1, T, 3))
    np.testing.assert_allclose(_conv(2 * r1 - 3 * r2, w, W, ov),
                               2 * _conv(r1, w, W, ov) - 3 * _conv(r2, w, W, ov), atol=1e-12)


# ---------------------------------------------------------------------------
# Config interface and GPU
# ---------------------------------------------------------------------------


def test_forward_setup_from_config(config_dir: Path) -> None:
    cfg = load_config(config_dir / "base.yaml")
    setup = forward_setup_from_config(cfg, 512)
    assert setup["window_len"] == 20 and setup["overlap"] == 0.5 and setup["blend"] == "input"
    assert setup["wavelets"].shape == (n_windows(512, 20, 0.5), 100)  # 40 ms windows; 200 ms wavelets
    peaks = setup["wavelets"].max(axis=1)
    assert np.all(np.diff(peaks) < 0)  # deeper windows are more attenuated
    r = torch.zeros(1, 1, 512, 1)
    d = nonstationary_convolve(r, torch.from_numpy(setup["wavelets"]), setup["window_len"], setup["overlap"])
    assert d.shape == r.shape


@pytest.mark.gpu
@pytest.mark.parametrize("blend", BLENDS)
def test_cpu_gpu_consistency(blend: str) -> None:
    T, W, ov = 256, 50, 0.5
    r = torch.randn(2, 1, T, 16)
    w = torch.randn(n_windows(T, W, ov), 41)
    cpu = nonstationary_convolve(r, w, W, ov, blend=blend)
    gpu = nonstationary_convolve(r.cuda(), w.cuda(), W, ov, blend=blend)
    torch.testing.assert_close(gpu.cpu(), cpu, atol=1e-5, rtol=1e-5)
