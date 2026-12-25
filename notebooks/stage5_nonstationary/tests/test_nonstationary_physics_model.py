"""Unit Tests & Numerical Validation Suite for Stage 3 Non-Stationary Physics-Guided Model.

Run via:
  MPLCONFIGDIR=/tmp/mpl .venv/bin/pytest -v notebooks/stage5_nonstationary/tests/test_nonstationary_physics_model.py
or standalone:
  MPLCONFIGDIR=/tmp/mpl .venv/bin/python notebooks/stage5_nonstationary/tests/test_nonstationary_physics_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parents[3]
for p in (
    ROOT,
    ROOT / "notebooks/stage5/scripts",
    ROOT / "notebooks/stage5/corrected_validation/scripts",
    ROOT / "notebooks/stage5_nonstationary/scripts",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from physics_guided_model import forward_convolve_np
from physics_guided_model_v2 import run_physics_guided_scenario_v2
from wavelet_scenarios import build_target_broadband_wavelet, load_all_scenarios, scale_passband_unity
from seisres.welltie import wavelet as wt_wav
from nonstationary_physics_model import (
    build_dense_nonstationary_matrix,
    build_e4_onesided_wavelet_table,
    build_stationary_wavelet_table,
    estimate_effective_q,
    kolsky_futterman_transfer,
    nonstationary_convolve_np,
    nonstationary_convolve_torch,
    run_nonstationary_physics_guided,
    smooth_onset_gate,
    verify_protected_files_sha256,
)


def _bandpass(x: np.ndarray, f_lo: float, f_hi: float, fs: float = 500.0) -> np.ndarray:
    b, a = butter(4, [f_lo / (fs / 2.0), f_hi / (fs / 2.0)], btype="band")
    return filtfilt(b, a, x.astype(np.float64), axis=0)


def test_01_dense_matrix_parity() -> None:
    """Non-stationary PyTorch/NumPy unfold convolution matches exact dense G @ R to < 1e-5."""
    rng = np.random.default_rng(101)
    nt, nx, L = 140, 12, 31
    R = rng.normal(0.0, 1.0, size=(nt, nx)).astype(np.float32)
    W_t = np.stack([wt_wav.ricker(45.0 - 20.0 * (i / nt), dt_ms=2.0, length=L) for i in range(nt)], axis=0)
    G = build_dense_nonstationary_matrix(W_t)
    S_dense = (G @ R).astype(np.float32)
    S_fast = nonstationary_convolve_np(R, W_t)
    err = float(np.max(np.abs(S_dense - S_fast)))
    assert err < 1e-5, f"Dense parity error too large: {err}"


def test_02_torch_autograd_gradcheck() -> None:
    """Verify exact analytical gradient of nonstationary_convolve_torch via finite differences."""
    torch.manual_seed(7)
    nt, nx, L = 32, 3, 9
    R = torch.randn((nx, 1, nt), dtype=torch.float64, requires_grad=True)
    W_t = torch.randn((nt, L), dtype=torch.float64)
    ok = torch.autograd.gradcheck(lambda r: nonstationary_convolve_torch(r, W_t), (R,), eps=1e-6, atol=1e-5)
    assert ok, "PyTorch autograd gradcheck failed for nonstationary_convolve_torch"


def test_03_exact_stationary_parity_with_stage5_v2() -> None:
    """When W_t is constant (E0), Stage 3 solver matches production Stage 5 v2 solver to < 1e-4."""
    cfg5 = yaml.safe_load((ROOT / "notebooks/stage5/config/stage5_config.yaml").read_text())
    solver_cfg = cfg5["physics_guided_solver"]
    scenarios = {sc.scenario_id: sc for sc in load_all_scenarios(ROOT)}
    w_s1 = scenarios["S1"].w_op_passband
    w_tgt, _ = build_target_broadband_wavelet()

    rng = np.random.default_rng(55)
    nt, nx = 256, 16
    S_obs = rng.normal(0.0, 1.0, size=(nt, nx)).astype(np.float32)
    R_prior = rng.normal(0.0, 0.5, size=(nt, nx)).astype(np.float32)

    out_v2 = run_physics_guided_scenario_v2(
        S_obs, R_prior, alpha_4c=1.0, w_op_passband=w_s1, polarity_sign=-1,
        w_target_pos=w_tgt, solver_cfg=solver_cfg, boundary_mode="full_reg_tapered_edge_tvt",
        lam_tvt=0.25, seed=42,
    )
    W_e0, _ = build_stationary_wavelet_table(w_s1, nt=nt, support_ms=120.0)
    out_ns = run_nonstationary_physics_guided(
        S_obs, R_prior, alpha_4c=1.0, W_t=W_e0, polarity_sign=-1,
        w_target_pos=w_tgt, solver_cfg=solver_cfg, lam_tvt=0.25, seed=42,
    )
    err_r = float(np.max(np.abs(out_v2["R_est"] - out_ns["R_est"])))
    err_s = float(np.max(np.abs(out_v2["S_rec"] - out_ns["S_rec"])))
    assert err_r < 1e-4, f"Stationary R_est parity mismatch vs Stage 5 v2: {err_r}"
    assert err_s < 1e-4, f"Stationary S_rec parity mismatch vs Stage 5 v2: {err_s}"


def test_04_onesided_exact_shallow_identity_and_smooth_ramp() -> None:
    """E4-OneSided is bit-for-bit identical to w_base for t <= 900 ms and C1-smooth across 900-1100 ms."""
    t2 = np.arange(923, dtype=np.float64) * 2.0
    g = smooth_onset_gate(t2, t_onset_ms=1000.0, ramp_halfwidth_ms=100.0)
    assert np.all(g[t2 <= 900.0] == 0.0)
    assert np.all(g[t2 >= 1100.0] == 1.0)
    assert np.max(np.abs(np.diff(g))) < 0.02

    scenarios = {sc.scenario_id: sc for sc in load_all_scenarios(ROOT)}
    w_s1 = scenarios["S1"].w_op_passband
    S_362 = np.load(ROOT / "notebooks/stage5/corrected_validation/outputs/baseline/il362_original_seismic_2ms_unclipped_norm.npy")
    W_e4, meta = build_e4_onesided_wavelet_table(S_362, t2, w_s1, one_sided=True, t_onset_ms=1000.0, ramp_halfwidth_ms=100.0)
    W_e0, _ = build_stationary_wavelet_table(w_s1, nt=len(t2))

    m_shallow = t2 <= 900.0
    shallow_err = float(np.max(np.abs(W_e4[m_shallow] - W_e0[m_shallow])))
    assert shallow_err == 0.0, f"Shallow zone not bit-for-bit stationary: {shallow_err}"
    # Smooth vertical derivative across entire interior (no step discontinuity at onset!)
    dw_max = float(np.max(np.abs(np.diff(W_e4, axis=0)))) / (float(np.max(np.abs(W_e4))) + 1e-30)
    assert dw_max < 0.02, f"Discontinuity detected in W_t: max step={dw_max}"
    assert meta["Q_used"] != "inf" and 50.0 <= float(meta["Q_used"]) <= 120.0
    assert meta["centroids_hz_by_twt"]["1500ms"] < meta["centroids_hz_by_twt"]["900ms"] - 8.0


def test_05_kolsky_futterman_causality_and_dispersion_sign() -> None:
    """Verify Kolsky-Futterman exponential decay and causal dispersion sign."""
    f = np.array([0.0, 15.0, 40.0, 75.0])
    H = kolsky_futterman_transfer(f, dt_prop_s=0.5, Q=60.0, f_ref_hz=40.0, include_dispersion=True)
    assert abs(H[0] - 1.0) < 1e-12
    assert np.abs(H[3]) < np.abs(H[2]) < np.abs(H[1]) < 1.0
    assert np.angle(H[1]) < 0.0
    assert abs(np.angle(H[2])) < 1e-12
    assert np.angle(H[3]) > 0.0


def test_06_noise_floor_aware_q_estimator() -> None:
    """Verify Q estimator returns inf on stationary/noise data and accurate finite Q on attenuated data."""
    rng = np.random.default_rng(99)
    t2 = np.arange(720, dtype=np.float64) * 2.0
    w = scale_passband_unity(wt_wav.ricker(42.0, dt_ms=2.0, length=61), dt_ms=2.0)

    # 1. Pure colored noise -> Q = inf
    n_col = _bandpass(rng.normal(0.0, 1.0, size=(720, 64)), 10.0, 90.0)
    q_noise = estimate_effective_q(n_col, t2, (250.0, 600.0), (900.0, 1280.0))
    assert not np.isfinite(q_noise["Q_eff"]), f"Pure noise should give Q=inf, got {q_noise}"

    # 2. Stationary synthetic -> Q = inf
    R = rng.normal(0.0, 1.0, size=(720, 64)).astype(np.float32)
    S_stat = forward_convolve_np(R, w)
    q_stat = estimate_effective_q(S_stat, t2, (250.0, 600.0), (900.0, 1280.0))
    assert not np.isfinite(q_stat["Q_eff"]), f"Stationary synthetic should give Q=inf, got {q_stat}"

    # 3. Constant-Q = 70 synthetic -> recovers Q in [50, 95]
    W_q70 = np.zeros((720, 61), dtype=np.float64)
    nfft = 1024
    pad = np.roll(np.pad(w, (0, nfft - 61)), -30)
    f_arr = np.fft.rfftfreq(nfft, d=0.002)
    Wf = np.fft.rfft(pad)
    for i, tk in enumerate(t2):
        H = kolsky_futterman_transfer(f_arr, max(0.0, (tk - 100.0) / 1000.0), Q=70.0, include_dispersion=True)
        wf = np.fft.fftshift(np.fft.irfft(Wf * H, n=nfft))
        W_q70[i] = wf[512 - 30 : 512 + 31]
    S_q70 = nonstationary_convolve_np(R, W_q70)
    q_rec = estimate_effective_q(S_q70, t2, (250.0, 600.0), (900.0, 1280.0))
    assert 50.0 <= q_rec["Q_eff"] <= 95.0, f"Expected Q near 70, got {q_rec}"


def test_07_gain_balanced_l2_energy_conservation() -> None:
    """When gain_balanced=True, every depth wavelet conserves base L2 energy exactly."""
    t2 = np.arange(923, dtype=np.float64) * 2.0
    scenarios = {sc.scenario_id: sc for sc in load_all_scenarios(ROOT)}
    w_s2 = scenarios["S2"].w_op_passband
    S_362 = np.load(ROOT / "notebooks/stage5/corrected_validation/outputs/baseline/il362_original_seismic_2ms_unclipped_norm.npy")[:, :64]
    W_e4, _ = build_e4_onesided_wavelet_table(S_362, t2, w_s2, one_sided=True, gain_balanced=True)
    norms = np.linalg.norm(W_e4, axis=1)
    assert float(np.max(np.abs(norms - norms[0]))) < 1e-10, "Gain-balanced L2 energy not conserved"


def test_08_boundary_artifact_control_and_pure_noise_suppression() -> None:
    """Verify boundary RMS stays controlled and deep 60-100 Hz pure-noise gain < 1.0x."""
    cfg5 = yaml.safe_load((ROOT / "notebooks/stage5/config/stage5_config.yaml").read_text())
    solver_cfg = cfg5["physics_guided_solver"]
    scenarios = {sc.scenario_id: sc for sc in load_all_scenarios(ROOT)}
    w_s1 = scenarios["S1"].w_op_passband
    w_tgt, _ = build_target_broadband_wavelet()
    t2 = np.arange(923, dtype=np.float64) * 2.0

    S_362 = np.load(ROOT / "notebooks/stage5/corrected_validation/outputs/baseline/il362_original_seismic_2ms_unclipped_norm.npy")[:, :64]
    W_e4, _ = build_e4_onesided_wavelet_table(S_362, t2, w_s1, one_sided=True, gain_balanced=True)

    rng = np.random.default_rng(42)
    n_col = _bandpass(rng.normal(0.0, 1.0, size=(923, 32)), 10.0, 90.0)
    n_col = (n_col / (np.sqrt(np.mean(n_col**2)) + 1e-30)).astype(np.float32)
    R_zero_prior = np.zeros_like(n_col)
    out = run_nonstationary_physics_guided(
        n_col, R_zero_prior, alpha_4c=1.0, W_t=W_e4, polarity_sign=-1,
        w_target_pos=w_tgt, solver_cfg=solver_cfg, lam_tvt=0.25, seed=42,
    )
    m_dp = (t2 >= 1300.0) & (t2 <= 1640.0)
    in_hf = float(np.sqrt(np.mean(_bandpass(n_col[m_dp], 60.0, 100.0) ** 2)))
    out_hf = float(np.sqrt(np.mean(_bandpass(out["S_enh"][m_dp], 60.0, 100.0) ** 2)))
    assert out_hf / in_hf < 1.0, f"Deep HF noise amplified: {out_hf / in_hf:.3f}x"
    # Boundary RMS (top/bottom 30 samples) must stay below interior RMS * 1.15
    int_rms = float(np.sqrt(np.mean(out["R_est"][100:-100] ** 2)))
    top_rms = float(np.sqrt(np.mean(out["R_est"][:30] ** 2)))
    bot_rms = float(np.sqrt(np.mean(out["R_est"][-30:] ** 2)))
    assert top_rms <= 1.15 * int_rms and bot_rms <= 1.15 * int_rms, f"Boundary blow-up: top={top_rms}, bot={bot_rms}, int={int_rms}"


def test_09_deterministic_reproducibility() -> None:
    """Two runs with the same seed produce bit-for-bit identical reflectivity and reconstructions."""
    cfg5 = yaml.safe_load((ROOT / "notebooks/stage5/config/stage5_config.yaml").read_text())
    solver_cfg = cfg5["physics_guided_solver"]
    scenarios = {sc.scenario_id: sc for sc in load_all_scenarios(ROOT)}
    w_s1 = scenarios["S1"].w_op_passband
    w_tgt, _ = build_target_broadband_wavelet()
    rng = np.random.default_rng(12)
    S_obs = rng.normal(0.0, 1.0, size=(200, 8)).astype(np.float32)
    R_p = rng.normal(0.0, 0.3, size=(200, 8)).astype(np.float32)
    W_e0, _ = build_stationary_wavelet_table(w_s1, nt=200)
    o1 = run_nonstationary_physics_guided(S_obs, R_p, 1.0, W_e0, -1, w_tgt, solver_cfg, seed=42)
    o2 = run_nonstationary_physics_guided(S_obs, R_p, 1.0, W_e0, -1, w_tgt, solver_cfg, seed=42)
    assert float(np.max(np.abs(o1["R_est"] - o2["R_est"]))) == 0.0
    assert float(np.max(np.abs(o1["S_rec"] - o2["S_rec"]))) == 0.0


def test_10_protected_files_sha256_integrity() -> None:
    """All 20 protected project files remain bit-for-bit untouched."""
    manifest = ROOT / "notebooks/stage6_synthetic_validation/manifests/protected_files_sha256_before.json"
    ok, total = verify_protected_files_sha256(manifest, ROOT)
    assert ok == total, f"Protected SHA-256 mismatch: {ok}/{total}"


if __name__ == "__main__":
    tests = [
        test_01_dense_matrix_parity,
        test_02_torch_autograd_gradcheck,
        test_03_exact_stationary_parity_with_stage5_v2,
        test_04_onesided_exact_shallow_identity_and_smooth_ramp,
        test_05_kolsky_futterman_causality_and_dispersion_sign,
        test_06_noise_floor_aware_q_estimator,
        test_07_gain_balanced_l2_energy_conservation,
        test_08_boundary_artifact_control_and_pure_noise_suppression,
        test_09_deterministic_reproducibility,
        test_10_protected_files_sha256_integrity,
    ]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} STAGE 3 UNIT & NUMERICAL VALIDATION TESTS PASSED.")
