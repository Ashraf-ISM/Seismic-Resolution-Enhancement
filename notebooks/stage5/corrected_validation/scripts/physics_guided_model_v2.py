"""Stage 5 Corrected (v2): Mathematically Consistent Boundary Regularization,
Configurable Amplitude Clipping (hard / none / C1 linear-core soft clip),
and Uncertainty-Aware Dual-Output Retention (S_enh, R_est, R_uncertainty, R_mask).

IMPORTANT:
  - Preserves ``notebooks/stage5/scripts/physics_guided_model.py`` completely untouched.
  - Preserves ``notebooks/outputs/stage4c/unet_4c_best.pt`` read-only (SHA-256 locked).
  - Preserves all existing Stage 5 outputs and previous validation results untouched.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import segyio
import torch
import torch.nn.functional as F
from scipy.ndimage import uniform_filter
from scipy.signal import resample_poly

STAGE5_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(STAGE5_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STAGE5_SCRIPTS))

from physics_guided_model import (
    UNetSmall,
    forward_convolve_np,
    load_4c_checkpoint,
    sha256_file,
    tiled_inference_4c,
)


# =============================================================================
# TASK 2: Configurable Amplitude Clipping & Invertibility (hard / none / soft)
# =============================================================================
def apply_amplitude_clip(
    x: np.ndarray,
    mode: str = "no_clip",
    hard_limit: float = 5.0,
    soft_linear_thresh: float = 4.5,
    soft_asymptote: float = 8.0,
) -> np.ndarray:
    """Apply amplitude conditioning to RMS-normalized seismic ``x = S / rms_scale``.

    Modes:
      - ``hard_clip_5``: Legacy Stage 5 ``np.clip(x, -5.0, +5.0)`` (irreversible above 5.0).
      - ``no_clip``: Exact identity ``x`` (100% linear & exactly invertible everywhere).
      - ``soft_clip``: C1-smooth linear-core / tanh-shoulder map:
          exact identity for ``|x| <= soft_linear_thresh`` (>99.7% of F3 samples),
          smoothly approaching ``+/- soft_asymptote`` for extreme tails, strictly monotonic
          and analytically invertible via ``invert_amplitude_clip``.
    """
    arr = np.asarray(x, dtype=np.float64)
    if mode == "hard_clip_5":
        return np.clip(arr, -hard_limit, hard_limit).astype(np.float32)
    if mode == "no_clip":
        return arr.astype(np.float32)
    if mode == "soft_clip":
        c0 = float(soft_linear_thresh)
        cmax = float(soft_asymptote)
        assert cmax > c0 > 0.0, "Require soft_asymptote > soft_linear_thresh > 0"
        span = cmax - c0
        ax = np.abs(arr)
        out = np.where(
            ax <= c0,
            arr,
            np.sign(arr) * (c0 + span * np.tanh((ax - c0) / span)),
        )
        return out.astype(np.float32)
    raise ValueError(f"Unknown clipping mode: {mode!r}")


def invert_amplitude_clip(
    y: np.ndarray,
    mode: str = "no_clip",
    hard_limit: float = 5.0,
    soft_linear_thresh: float = 4.5,
    soft_asymptote: float = 8.0,
) -> np.ndarray:
    """Invert ``apply_amplitude_clip`` where mathematically defined."""
    arr = np.asarray(y, dtype=np.float64)
    if mode in ("no_clip", "hard_clip_5"):
        return arr
    if mode == "soft_clip":
        c0 = float(soft_linear_thresh)
        cmax = float(soft_asymptote)
        span = cmax - c0
        ay = np.abs(arr)
        # Guard strictly inside (-1, 1) for numerical safety in arctanh
        u = np.clip((ay - c0) / span, 0.0, 1.0 - 1e-7)
        out = np.where(
            ay <= c0,
            arr,
            np.sign(arr) * (c0 + span * np.arctanh(u)),
        )
        return out
    raise ValueError(f"Unknown clipping mode: {mode!r}")


def load_f3_inline_v2(
    segy_path: Path,
    inline_num: int,
    clip_mode: str = "no_clip",
    hard_limit: float = 5.0,
    soft_linear_thresh: float = 4.5,
    soft_asymptote: float = 8.0,
    il362_npz_path: Path | None = None,
) -> dict:
    """Load complete F3 inline at native 4 ms, upsample to 2 ms (padtype='line'),
    and normalize by ONE global inline RMS scale with configurable clipping mode.
    """
    if inline_num == 362 and il362_npz_path is not None and il362_npz_path.exists():
        z = np.load(il362_npz_path)
        s4 = z["seismic_4ms_raw"].astype(np.float64)
        s2 = z["seismic_2ms_raw"].astype(np.float64)
        t4 = z["times_4ms_ms"].astype(np.float64)
        t2 = z["times_2ms_ms"].astype(np.float64)
        xl = z["crosslines"].astype(np.int64)
        valid_tr = z["valid_trace_mask"].astype(bool)
    else:
        with segyio.open(str(segy_path), "r", ignore_geometry=True) as f:
            il_hdr = f.attributes(segyio.TraceField.INLINE_3D)[:]
            xl_hdr = f.attributes(segyio.TraceField.CROSSLINE_3D)[:]
            t4 = np.asarray(f.samples, dtype=np.float64)
            dt4 = float(segyio.tools.dt(f) / 1000.0)
            assert abs(dt4 - 4.0) < 1e-6, f"Unexpected dt={dt4}"
            idx = np.where(il_hdr == inline_num)[0]
            assert len(idx) > 0, f"Inline {inline_num} not found"
            order = np.argsort(xl_hdr[idx])
            idx = idx[order]
            xl = xl_hdr[idx].astype(np.int64)
            assert np.all(np.diff(xl) == 1), f"Inline {inline_num} has crossline gaps"
            s4 = np.stack([np.asarray(f.trace[int(i)], dtype=np.float64) for i in idx], axis=1)
        valid_tr = np.all(np.isfinite(s4), axis=0) & (np.std(s4, axis=0) > 0)
        nt2 = 2 * len(t4) - 1
        s2 = resample_poly(s4, up=2, down=1, axis=0, padtype="line")[:nt2]
        t2 = t4[0] + np.arange(nt2, dtype=np.float64) * 2.0

    assert np.allclose(t2[::2], t4)
    rms_scale = float(np.sqrt(np.mean(s2[:, valid_tr] ** 2)))
    s_unclipped = (s2 / rms_scale).astype(np.float32)
    s_norm = apply_amplitude_clip(
        s_unclipped,
        mode=clip_mode,
        hard_limit=hard_limit,
        soft_linear_thresh=soft_linear_thresh,
        soft_asymptote=soft_asymptote,
    )
    return {
        "inline": int(inline_num),
        "times_4ms_ms": t4,
        "times_2ms_ms": t2,
        "crosslines": xl,
        "valid_trace_mask": valid_tr,
        "seismic_4ms_raw": s4.astype(np.float32),
        "seismic_2ms_raw": s2.astype(np.float32),
        "rms_scale": rms_scale,
        "clip_mode": clip_mode,
        "seismic_2ms_unclipped_norm": s_unclipped,
        "seismic_2ms_norm": s_norm,
        "frac_gt_5": float(np.mean(np.abs(s_unclipped) > 5.0)),
        "max_abs_unclipped": float(np.max(np.abs(s_unclipped))),
        "max_abs_conditioned": float(np.max(np.abs(s_norm))),
    }


def compute_baseline_4c_v2(
    model: UNetSmall,
    S_obs: np.ndarray,
    w_target_pos: np.ndarray,
    w_stat_pos_op: np.ndarray,
    inf_cfg: dict,
    interior_slice: slice = slice(100, 820),
    unet_input_override: np.ndarray | None = None,
) -> dict:
    """Compute frozen Stage 4C baseline on ``S_obs`` (or optional ``unet_input_override``)."""
    t0 = time.time()
    x_in = S_obs if unet_input_override is None else unet_input_override
    R_pos, wmap = tiled_inference_4c(
        model,
        x_in,
        patch_size=int(inf_cfg["patch_size"]),
        stride=int(inf_cfg["stride"]),
        hann_floor=float(inf_cfg["hann_floor"]),
        batch_size=int(inf_cfg["batch_size"]),
    )
    R_neg, _ = tiled_inference_4c(
        model,
        -x_in,
        patch_size=int(inf_cfg["patch_size"]),
        stride=int(inf_cfg["stride"]),
        hann_floor=float(inf_cfg["hann_floor"]),
        batch_size=int(inf_cfg["batch_size"]),
    )
    antisym_corr = float(np.corrcoef(R_neg[interior_slice].ravel(), (-R_pos[interior_slice]).ravel())[0, 1])

    S_4c_unscaled = forward_convolve_np(R_pos, w_target_pos)
    alpha_4c = float(
        np.sqrt(np.mean(S_obs[interior_slice] ** 2))
        / (np.sqrt(np.mean(S_4c_unscaled[interior_slice] ** 2)) + 1e-12)
    )
    R_4c_scaled = (R_pos * alpha_4c).astype(np.float32)
    S_enh_4c = (S_4c_unscaled * alpha_4c).astype(np.float32)
    S_enh_4c_aligned = forward_convolve_np(R_neg * alpha_4c, -w_target_pos)
    S_rec_4c = forward_convolve_np(R_4c_scaled, w_stat_pos_op)

    return {
        "R_pos_raw": R_pos,
        "R_neg_raw": R_neg,
        "R_4c_scaled": R_4c_scaled,
        "R_4c_aligned_scaled": (R_neg * alpha_4c).astype(np.float32),
        "alpha_4c": alpha_4c,
        "S_enh": S_enh_4c,
        "S_enh_aligned": S_enh_4c_aligned,
        "S_rec": S_rec_4c,
        "S_diff": (S_enh_4c - S_obs).astype(np.float32),
        "weight_map": wmap,
        "antisymmetry_corr": antisym_corr,
        "elapsed_s": round(time.time() - t0, 2),
    }


# =============================================================================
# TASK 1: Mathematically Consistent Boundary Regularization Solver (v2)
# =============================================================================
def _build_boundary_weights(nt: int, c: int, ramp: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Construct smooth C1 cosine weights for data consistency & edge temporal TV.

    - ``w_data(t)``: 0.0 on the truncated convolution collar [0, c) and [nt-c, nt),
      smoothly ramping 0 -> 1 over [c, c+ramp) and 1 -> 0 over [nt-c-ramp, nt-c),
      and 1.0 across the interior. Prevents both zero-padding truncation artifacts
      AND a step discontinuity in the data gradient at t = c.
    - ``w_edge_tvt(t)`` (length nt-1): 1.0 inside the unforced boundary collar
      [0, c) and [nt-c, nt-1), smoothly tapering to 0.0 over [c, c+ramp) so that
      temporal TV suppresses boundary oscillations/step artifacts WITHOUT smearing
      interior thin-bed spikes!
    """
    t = np.arange(nt, dtype=np.float64)
    w_data = np.ones(nt, dtype=np.float64)
    w_data[:c] = 0.0
    w_data[nt - c :] = 0.0
    r_eff = min(ramp, max(1, (nt - 2 * c) // 4))
    if r_eff > 0:
        u = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, r_eff + 2)[1:-1])
        w_data[c : c + r_eff] = u
        w_data[nt - c - r_eff : nt - c] = u[::-1]

    # Edge temporal TV weight defined on adjacent pairs (t, t+1), length nt-1
    w_mid = 0.5 * (w_data[:-1] + w_data[1:])
    w_edge_tvt = 1.0 - w_mid  # 1 inside collar, smooth taper -> 0 inside interior
    return w_data.astype(np.float32), w_edge_tvt.astype(np.float32)


def run_physics_guided_scenario_v2(
    S_obs: np.ndarray,
    R_prior_raw: np.ndarray,
    alpha_4c: float,
    w_op_passband: np.ndarray,
    polarity_sign: int,
    w_target_pos: np.ndarray,
    solver_cfg: dict,
    boundary_mode: str = "full_reg_tapered_edge_tvt",
    lam_tvt: float = 0.25,
    data_ramp: int = 16,
    seed: int = 42,
) -> dict:
    """Corrected Stage 5 physics-guided variational solver with mathematically consistent
    full-domain boundary regularization.

    Supported ``boundary_mode`` values (for Task 1 ablation):
      - ``legacy_v1_sliced``: Reproduces original bug (all terms sliced to ``[c : nt-c]``).
      - ``full_reg_no_tvt``: Full-domain prior, sparsity & lateral TV + smooth tapered ``l_data``; no temporal TV.
      - ``full_reg_tapered_edge_tvt`` (RECOMMENDED): Full-domain prior, sparsity & lateral TV +
        smooth tapered ``l_data`` + smooth boundary-localized temporal TV (suppresses collar
        discontinuities/ringing with zero interior thin-bed smearing).
      - ``full_reg_global_tvt``: Full-domain prior, sparsity, lateral TV + global uniform temporal TV
        (tested in ablation to measure whether global temporal TV degrades thin-bed resolution).
    """
    torch.manual_seed(seed)
    t0 = time.time()

    nt, nx = S_obs.shape
    c = len(w_op_passband) // 2
    k_flip = torch.from_numpy(w_op_passband[::-1].copy().astype(np.float32)).view(1, 1, -1)

    S_t = torch.from_numpy(S_obs.T.copy().astype(np.float32)).unsqueeze(1)  # (nx, 1, nt)
    Rp_t = torch.from_numpy((R_prior_raw * alpha_4c).T.copy().astype(np.float32)).unsqueeze(1)
    R = Rp_t.clone().detach().requires_grad_(True)

    lr = float(solver_cfg["lr"])
    n_iters = int(solver_cfg["n_iters"])
    lam_data = float(solver_cfg["lam_data"])
    lam_prior = float(solver_cfg["lam_prior"])
    lam_sparse = float(solver_cfg["lam_sparse"])
    sigma_s = float(solver_cfg["sigma_s"])
    lam_tvx = float(solver_cfg["lam_tvx"])
    eps_tv = float(solver_cfg["eps_tv"])

    w_data_np, w_edge_tvt_np = _build_boundary_weights(nt, c, ramp=data_ramp)
    w_data_t = torch.from_numpy(w_data_np).view(1, 1, nt)
    w_data_sum = float(w_data_np.sum()) + 1e-12
    w_edge_tvt_t = torch.from_numpy(w_edge_tvt_np).view(1, 1, nt - 1)
    w_edge_tvt_sum = float(w_edge_tvt_np.sum()) + 1e-12
    sl = slice(c, nt - c)

    opt = torch.optim.Adam([R], lr=lr)
    history = []
    max_grad_norm = 0.0

    for it in range(1, n_iters + 1):
        opt.zero_grad(set_to_none=True)
        S_rec_t = F.conv1d(R, k_flip, padding=c)

        if boundary_mode == "legacy_v1_sliced":
            l_data = torch.mean((S_rec_t[..., sl] - S_t[..., sl]) ** 2)
            l_prior = torch.mean((R[..., sl] - Rp_t[..., sl]) ** 2)
            l_sparse = torch.mean((sigma_s**2) * torch.log1p((R[..., sl] / sigma_s) ** 2))
            diff_x = R[1:, :, sl] - R[:-1, :, sl]
            l_tvx = torch.mean(torch.sqrt(diff_x**2 + eps_tv))
            l_tvt = torch.tensor(0.0)
        else:
            # Smoothly tapered data fidelity strictly inside valid convolution support.
            # CRITICAL: Divide ALL terms by the exact same denominator (nx * nt) so the
            # per-sample Euler-Lagrange ratio (lam_data : lam_prior : lam_sparse : lam_tvx : lam_tvt)
            # is 100% TRACE-LENGTH INVARIANT across nt=256 synthetics and nt=923 F3 sections!
            l_data = torch.sum(w_data_t * (S_rec_t - S_t) ** 2) / (nx * nt)
            # FULL-DOMAIN prior, sparsity, and lateral TV (eliminates unregularized 60 ms boundary collar!)
            l_prior = torch.mean((R - Rp_t) ** 2)
            l_sparse = torch.mean((sigma_s**2) * torch.log1p((R / sigma_s) ** 2))
            diff_x = R[1:, :, :] - R[:-1, :, :]
            l_tvx = torch.mean(torch.sqrt(diff_x**2 + eps_tv))

            diff_t = R[:, :, 1:] - R[:, :, :-1]
            if boundary_mode == "full_reg_no_tvt":
                l_tvt = torch.tensor(0.0)
            elif boundary_mode == "full_reg_tapered_edge_tvt":
                # Smoothly weighted temporal TV active across the boundary collar, decaying cleanly to 0 in interior
                l_tvt = torch.sum(w_edge_tvt_t * torch.sqrt(diff_t**2 + eps_tv)) / (nx * nt)
            elif boundary_mode == "full_reg_global_tvt":
                l_tvt = torch.mean(torch.sqrt(diff_t**2 + eps_tv))
            else:
                raise ValueError(f"Unknown boundary_mode: {boundary_mode!r}")

        loss = lam_data * l_data + lam_prior * l_prior + lam_sparse * l_sparse + lam_tvx * l_tvx + (
            (lam_tvt * l_tvt) if boundary_mode in ("full_reg_tapered_edge_tvt", "full_reg_global_tvt") else 0.0
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at iter {it} ({boundary_mode})")
        loss.backward()
        gn = float(torch.linalg.norm(R.grad).item())
        max_grad_norm = max(max_grad_norm, gn)
        opt.step()

        if it == 1 or it % 10 == 0 or it == n_iters:
            history.append(
                {
                    "iter": it,
                    "total": float(loss.item()),
                    "data": float(l_data.item()),
                    "prior": float(l_prior.item()),
                    "sparse": float(l_sparse.item()),
                    "tvx": float(l_tvx.item()),
                    "tvt": float(l_tvt.item()),
                    "grad_norm": round(gn, 5),
                }
            )

    R_est = R.detach()[:, 0, :].T.numpy().astype(np.float32)
    with torch.no_grad():
        s_rec_chk = F.conv1d(R.detach()[:5], k_flip, padding=c)[:, 0, :].T.numpy()
    S_rec = forward_convolve_np(R_est, w_op_passband)
    conv_parity_err = float(np.max(np.abs(s_rec_chk - S_rec[:, :5])))
    assert conv_parity_err < 1e-3, f"PyTorch vs SciPy conv mismatch: {conv_parity_err}"

    S_enh_display = forward_convolve_np(R_est, polarity_sign * w_target_pos)
    S_enh_geological = forward_convolve_np(R_est, w_target_pos)

    return {
        "R_est": R_est,
        "S_rec": S_rec,
        "S_enh": S_enh_display,
        "S_enh_geological": S_enh_geological,
        "S_diff": (S_enh_display - S_obs).astype(np.float32),
        "S_res_rec": (S_obs - S_rec).astype(np.float32),
        "conv_parity_err": conv_parity_err,
        "max_grad_norm": round(max_grad_norm, 5),
        "boundary_mode": boundary_mode,
        "lam_tvt": lam_tvt,
        "loss_history": history,
        "elapsed_s": round(time.time() - t0, 2),
    }


# =============================================================================
# TASK 3: Uncertainty Quantification & Confidence-Based Interpretation Mask
# =============================================================================
def compute_reflectivity_uncertainty_and_mask(
    R_est: np.ndarray,
    S_obs: np.ndarray,
    S_rec: np.ndarray,
    rev_R_ensemble: dict[str, np.ndarray],
    times_2ms: np.ndarray,
    t_valid_min_ms: float = 200.0,
    t_valid_max_ms: float = 1640.0,
    snr_threshold: float = 1.5,
    min_sign_agreement: float = 5.0 / 6.0,
    max_local_nrmse: float = 0.70,
    win_t: int = 15,
    win_x: int = 5,
) -> dict:
    """Compute physically grounded pixel-wise reflectivity uncertainty and interpretation mask.

    Components:
      1. ``sigma_wavelet``: Cross-scenario standard deviation of ``R_est`` across all 6 reversed-polarity
         wavelet scenarios (S1, S2, S3_m30, S3_p30, S4_m30, S4_p30) — captures wavelet phase & spectrum
         epistemic uncertainty.
      2. ``sigma_residual``: Local rolling RMS (30 ms x 5 traces) of forward residual ``S_obs - S_rec`` —
         captures local data-misfit / noise / non-stationary wavelet uncertainty.
      3. ``R_uncertainty`` = ``sqrt(sigma_wavelet^2 + sigma_residual^2)``.
      4. ``R_confidence`` in [0, 1]: Smooth composite combining local signal-to-uncertainty ratio,
         cross-scenario sign agreement, and local forward-fit quality.
      5. ``R_mask`` (bool): High-confidence interpretation mask requiring:
           - valid time interior [t_valid_min_ms, t_valid_max_ms],
           - ``|R_est| / (R_uncertainty + eps) >= snr_threshold``,
           - sign agreement with >= 5/6 reversed wavelet scenarios,
           - local forward NRMSE <= ``max_local_nrmse``.
    """
    stack = np.stack([rev_R_ensemble[k].astype(np.float64) for k in sorted(rev_R_ensemble)], axis=0)
    sigma_wav = np.std(stack, axis=0)

    res = (S_obs.astype(np.float64) - S_rec.astype(np.float64))
    sigma_res = np.sqrt(np.maximum(uniform_filter(res**2, size=(win_t, win_x), mode="nearest"), 0.0))
    obs_loc_rms = np.sqrt(np.maximum(uniform_filter(S_obs.astype(np.float64) ** 2, size=(win_t, win_x), mode="nearest"), 1e-8))
    local_nrmse = sigma_res / (obs_loc_rms + 1e-6)

    R_unc = np.sqrt(sigma_wav**2 + sigma_res**2)
    abs_R = np.abs(R_est.astype(np.float64))
    snr_ratio = abs_R / (R_unc + 1e-6)

    # Cross-scenario sign agreement fraction (fraction of reversed ensemble sharing sign of R_est)
    sign_ref = np.sign(R_est.astype(np.float64))
    sign_agree = np.mean(np.sign(stack) == sign_ref[None, :, :], axis=0)

    valid_t = ((times_2ms >= t_valid_min_ms) & (times_2ms <= t_valid_max_ms))[:, None]

    # Smooth confidence score in [0, 1]
    c_snr = snr_ratio / (snr_ratio + snr_threshold)
    c_fit = np.clip(1.0 - local_nrmse, 0.0, 1.0)
    R_conf = np.where(valid_t, c_snr * sign_agree * (0.5 + 0.5 * c_fit), 0.0)

    R_mask = (
        valid_t
        & (snr_ratio >= snr_threshold)
        & (sign_agree >= min_sign_agreement - 1e-9)
        & (local_nrmse <= max_local_nrmse)
    )

    mt = (times_2ms >= t_valid_min_ms) & (times_2ms <= t_valid_max_ms)
    summary = {
        "valid_time_window_ms": [float(t_valid_min_ms), float(t_valid_max_ms)],
        "snr_threshold": float(snr_threshold),
        "min_sign_agreement": round(float(min_sign_agreement), 4),
        "max_local_nrmse": float(max_local_nrmse),
        "mean_sigma_wavelet_interior": round(float(np.mean(sigma_wav[mt])), 4),
        "mean_sigma_residual_interior": round(float(np.mean(sigma_res[mt])), 4),
        "mean_R_uncertainty_interior": round(float(np.mean(R_unc[mt])), 4),
        "median_snr_ratio_interior": round(float(np.median(snr_ratio[mt])), 4),
        "frac_interior_high_confidence_mask": round(float(np.mean(R_mask[mt])), 4),
        "frac_strong_reflectors_in_mask": round(
            float(np.mean(R_mask[mt][abs_R[mt] > np.percentile(abs_R[mt], 85)])), 4
        ),
        "mean_confidence_in_mask": round(float(np.mean(R_conf[R_mask])), 4) if R_mask.any() else 0.0,
        "mean_confidence_outside_mask": round(float(np.mean(R_conf[mt][~R_mask[mt]])), 4),
    }
    return {
        "R_uncertainty": R_unc.astype(np.float32),
        "sigma_wavelet": sigma_wav.astype(np.float32),
        "sigma_residual": sigma_res.astype(np.float32),
        "R_confidence": R_conf.astype(np.float32),
        "R_mask": R_mask.astype(bool),
        "sign_agreement": sign_agree.astype(np.float32),
        "summary": summary,
    }
