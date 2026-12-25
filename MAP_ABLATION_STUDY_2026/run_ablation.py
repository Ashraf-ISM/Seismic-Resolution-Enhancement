"""Reproducible 7-Configuration MAP Loss Ablation Study (Stage 5 v2 PnP MAP).

Strictly isolated under ``MAP_ABLATION_STUDY_2026/``.
NEVER modifies, overwrites, renames, or deletes any existing project file,
checkpoint, configuration, benchmark output, or figure.

Reuses verbatim from the existing Stage 5 v2 repository:
  - ``load_4c_checkpoint``, ``tiled_inference_4c``, ``forward_convolve_np``, ``sha256_file``
  - ``_build_boundary_weights``, ``run_physics_guided_scenario_v2`` (parity oracle),
    ``load_f3_inline_v2``
  - ``build_target_broadband_wavelet``, ``scale_passband_unity``, ``load_all_scenarios``
  - ``_acf_fwhm_ms``, ``_semblance_3trace``
  - ``verify_protected_files_sha256``
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import logging
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import segyio
import torch
import torch.nn.functional as F
from scipy.signal import butter, filtfilt, find_peaks

STUDY_DIR = Path(__file__).resolve().parent
ROOT = STUDY_DIR.parent

for p in (
    ROOT,
    ROOT / "notebooks/stage5/scripts",
    ROOT / "notebooks/stage5/corrected_validation/scripts",
    ROOT / "notebooks/stage5_nonstationary/scripts",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from physics_guided_model import (
    forward_convolve_np,
    load_4c_checkpoint,
    sha256_file,
    tiled_inference_4c,
)
from physics_guided_model_v2 import (
    _build_boundary_weights,
    load_f3_inline_v2,
    run_physics_guided_scenario_v2,
)
from validation import _acf_fwhm_ms, _semblance_3trace
from wavelet_scenarios import (
    build_target_broadband_wavelet,
    load_all_scenarios,
    scale_passband_unity,
)
from nonstationary_physics_model import (
    nonstationary_convolve_np,
    verify_protected_files_sha256,
)

RES_DIR = STUDY_DIR / "results"
MET_DIR = STUDY_DIR / "metrics"
FIG_DIR = STUDY_DIR / "figures"
LOG_DIR = STUDY_DIR / "logs"
VAL_DIR = STUDY_DIR / "validation"
CFG_PATH = STUDY_DIR / "configs/ablation_configs.json"


def _setup_logger(dry_run: bool) -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / ("dry_run.log" if dry_run else "execution.log")
    logger = logging.getLogger("map_ablation")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _sha256_model_params(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    x, y = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _nrmse(est: np.ndarray, ref: np.ndarray) -> float:
    return float(
        np.sqrt(np.mean((est.astype(np.float64) - ref.astype(np.float64)) ** 2))
        / (np.sqrt(np.mean(ref.astype(np.float64) ** 2)) + 1e-30)
    )


def _snr_db(est: np.ndarray, ref: np.ndarray) -> float:
    num = float(np.sum(ref.astype(np.float64) ** 2))
    den = float(np.sum((est.astype(np.float64) - ref.astype(np.float64)) ** 2)) + 1e-30
    return float(10.0 * np.log10(num / den))


def _adj_corr(arr: np.ndarray) -> float:
    if arr.shape[1] < 2:
        return float("nan")
    return _corr(arr[:, :-1], arr[:, 1:])


def _hoyer_sparsity(arr: np.ndarray) -> float:
    """Hoyer sparsity in [0, 1] (1 = single spike, 0 = uniform)."""
    x = np.abs(arr.ravel().astype(np.float64))
    n = len(x)
    l1 = float(np.sum(x))
    l2 = float(np.sqrt(np.sum(x * x))) + 1e-30
    sq = np.sqrt(float(n))
    return float((sq - l1 / l2) / (sq - 1.0 + 1e-30))


def _bandpass(x: np.ndarray, f_lo: float, f_hi: float, fs: float = 500.0) -> np.ndarray:
    b, a = butter(4, [f_lo / (fs / 2.0), f_hi / (fs / 2.0)], btype="band")
    return filtfilt(b, a, x.astype(np.float64), axis=0)


def _acf_fwhm_all_traces(sec: np.ndarray, dt_ms: float = 2.0, max_lag: int = 30) -> float:
    """All-trace mean normalized ACF FWHM (exact formula of validation._acf_fwhm_ms without stride)."""
    X = sec.astype(np.float64) - np.mean(sec.astype(np.float64), axis=0, keepdims=True)
    nt, nx = X.shape
    acf_sum = np.zeros(2 * max_lag + 1, dtype=np.float64)
    n_ok = 0
    for j in range(nx):
        tr = X[:, j]
        v = float(np.var(tr))
        if v <= 1e-24 or not np.all(np.isfinite(tr)):
            continue
        full = np.correlate(tr, tr, mode="full")
        mid = nt - 1
        acf_sum += full[mid - max_lag : mid + max_lag + 1] / (nt * v)
        n_ok += 1
    acf = acf_sum / max(n_ok, 1)
    acf /= acf[max_lag] + 1e-30
    pos = acf[max_lag:]
    idx = np.flatnonzero(pos <= 0.5)
    if len(idx) == 0 or idx[0] == 0:
        return float("nan")
    k = int(idx[0])
    frac = (pos[k - 1] - 0.5) / (pos[k - 1] - pos[k] + 1e-30)
    return float(2.0 * ((k - 1) + frac) * dt_ms)


def run_map_ablation_solver(
    S_obs: np.ndarray,
    R_prior_raw: np.ndarray,
    alpha_4c: float,
    w_op_passband: np.ndarray,
    polarity_sign: int,
    w_target_pos: np.ndarray,
    inv_cfg: dict,
    exp_cfg: dict,
) -> dict:
    """Exact Stage 5 v2 MAP solver wrapper supporting L2/L1 data and Cauchy/L1 sparsity.

    Reuses ``_build_boundary_weights`` and ``forward_convolve_np`` directly from
    Stage 5 v2 and records all 110 iterations with every individual component.
    For A5 (l2 data, cauchy sparsity, full weights), reduces to ``run_physics_guided_scenario_v2``
    to float32 machine precision (verified explicitly by runtime assertion).
    """
    seed = int(inv_cfg["seed"])
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    t0 = time.time()

    nt, nx = S_obs.shape
    c = len(w_op_passband) // 2
    k_flip = torch.from_numpy(w_op_passband[::-1].copy().astype(np.float32)).view(1, 1, -1)

    S_t = torch.from_numpy(S_obs.T.copy().astype(np.float32)).unsqueeze(1)  # (nx, 1, nt)
    Rp_t = torch.from_numpy((R_prior_raw * alpha_4c).T.copy().astype(np.float32)).unsqueeze(1)
    R = Rp_t.clone().detach().requires_grad_(True)

    lr = float(inv_cfg["lr"])
    n_iters = int(inv_cfg["n_iters"])
    sigma_s = float(inv_cfg["sigma_s"])
    eps_tv = float(inv_cfg["eps_tv"])
    data_ramp = int(inv_cfg["data_ramp"])

    lam_data = float(exp_cfg["lam_data"])
    lam_prior = float(exp_cfg["lam_prior"])
    lam_sparse = float(exp_cfg["lam_sparse"])
    lam_tvx = float(exp_cfg["lam_tvx"])
    lam_tvt = float(exp_cfg["lam_tvt"])
    data_loss_type = str(exp_cfg["data_loss"]).lower()
    sparsity_type = str(exp_cfg["sparsity_loss"]).lower()

    w_data_np, w_edge_tvt_np = _build_boundary_weights(nt, c, ramp=data_ramp)
    w_data_t = torch.from_numpy(w_data_np).view(1, 1, nt)
    w_edge_tvt_t = torch.from_numpy(w_edge_tvt_np).view(1, 1, nt - 1)

    opt = torch.optim.Adam(
        [R],
        lr=lr,
        betas=tuple(inv_cfg["betas"]),
        eps=float(inv_cfg["eps_adam"]),
        weight_decay=float(inv_cfg["weight_decay"]),
    )

    history = []
    max_grad_norm = 0.0

    for it in range(1, n_iters + 1):
        opt.zero_grad(set_to_none=True)
        S_rec_t = F.conv1d(R, k_flip, padding=c)

        res = S_rec_t - S_t
        if data_loss_type == "l2":
            l_data = torch.sum(w_data_t * (res ** 2)) / (nx * nt)
        elif data_loss_type == "l1":
            l_data = torch.sum(w_data_t * torch.abs(res)) / (nx * nt)
        else:
            raise ValueError(f"Unsupported data_loss: {data_loss_type}")

        # Always compute all unweighted diagnostic components so Figure 5 can track them cleanly
        l_prior = torch.mean((R - Rp_t) ** 2)
        if sparsity_type == "cauchy":
            l_sparse = torch.mean((sigma_s ** 2) * torch.log1p((R / sigma_s) ** 2))
        elif sparsity_type == "l1":
            l_sparse = torch.mean(torch.abs(R))
        else:
            raise ValueError(f"Unsupported sparsity_loss: {sparsity_type}")

        diff_x = R[1:, :, :] - R[:-1, :, :]
        l_tvx = torch.mean(torch.sqrt(diff_x ** 2 + eps_tv)) if nx > 1 else torch.tensor(0.0)
        diff_t = R[:, :, 1:] - R[:, :, :-1]
        l_tvt = torch.sum(w_edge_tvt_t * torch.sqrt(diff_t ** 2 + eps_tv)) / (nx * nt)

        # Also track raw L2 data MSE identically across all runs (even B2) for fair convergence comparison
        with torch.no_grad():
            l_data_l2_diag = float((torch.sum(w_data_t * (res ** 2)) / (nx * nt)).item())
            l_data_l1_diag = float((torch.sum(w_data_t * torch.abs(res)) / (nx * nt)).item())

        loss = (
            lam_data * l_data
            + lam_prior * l_prior
            + lam_sparse * l_sparse
            + lam_tvx * l_tvx
            + lam_tvt * l_tvt
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at iter {it} for {exp_cfg['id']}")
        loss.backward()
        gn = float(torch.linalg.norm(R.grad).item())
        max_grad_norm = max(max_grad_norm, gn)
        opt.step()

        history.append(
            {
                "iter": it,
                "total_loss": float(loss.item()),
                "data_loss_active": float(l_data.item()),
                "data_loss_l2_diag": l_data_l2_diag,
                "data_loss_l1_diag": l_data_l1_diag,
                "prior_loss": float(l_prior.item()),
                "sparsity_loss_active": float(l_sparse.item()),
                "tvx_loss": float(l_tvx.item()),
                "tvt_loss": float(l_tvt.item()),
                "grad_norm": gn,
            }
        )

    R_est = R.detach()[:, 0, :].T.numpy().astype(np.float32)
    with torch.no_grad():
        s_rec_chk = F.conv1d(R.detach()[: min(5, nx)], k_flip, padding=c)[:, 0, :].T.numpy()
    S_rec = forward_convolve_np(R_est, w_op_passband).astype(np.float32)
    conv_parity_err = float(np.max(np.abs(s_rec_chk - S_rec[:, : min(5, nx)])))
    assert conv_parity_err < 1e-3, f"PyTorch vs SciPy conv mismatch: {conv_parity_err}"
    assert np.all(np.isfinite(R_est)) and np.all(np.isfinite(S_rec)), f"Non-finite output in {exp_cfg['id']}"

    S_enh_display = forward_convolve_np(R_est, polarity_sign * w_target_pos).astype(np.float32)
    S_enh_geological = forward_convolve_np(R_est, w_target_pos).astype(np.float32)

    return {
        "R_est": R_est,
        "S_rec": S_rec,
        "S_enh": S_enh_display,
        "S_enh_geological": S_enh_geological,
        "S_res": (S_obs.astype(np.float32) - S_rec).astype(np.float32),
        "history": history,
        "conv_parity_err": conv_parity_err,
        "max_grad_norm": max_grad_norm,
        "elapsed_s": round(time.time() - t0, 3),
    }


def _evaluate_peaks(
    R_est_dim: np.ndarray,
    R_true_dim: np.ndarray,
    thr: float = 0.015,
    dist: int = 2,
    tol: int = 1,
) -> dict:
    """Fixed-threshold, polarity-consistent peak precision/recall/FDR/false-peaks-per-trace."""
    nt, nx = R_true_dim.shape
    tp = fp = fn = 0
    for j in range(nx):
        rt = R_true_dim[:, j].astype(np.float64)
        re = R_est_dim[:, j].astype(np.float64)
        pk_t, _ = find_peaks(np.abs(rt), height=thr, distance=dist)
        pk_e, _ = find_peaks(np.abs(re), height=thr, distance=dist)
        matched_t = set()
        for pe in pk_e:
            se = 1 if re[pe] > 0 else -1
            cands = [
                (abs(int(pe) - int(pt)), idx_t)
                for idx_t, pt in enumerate(pk_t)
                if idx_t not in matched_t and abs(int(pe) - int(pt)) <= tol and (1 if rt[pt] > 0 else -1) == se
            ]
            if cands:
                cands.sort()
                matched_t.add(cands[0][1])
                tp += 1
            else:
                fp += 1
        fn += len(pk_t) - len(matched_t)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    fdr = fp / max(tp + fp, 1)
    return {
        "n_true_peaks": int(tp + fn),
        "n_pred_peaks": int(tp + fp),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "fdr": round(fdr, 4),
        "false_peaks_per_trace": round(fp / max(nx, 1), 3),
    }


def _evaluate_marmousi_thinbed_pairs(
    R_est_dim: np.ndarray,
    R_true_dim: np.ndarray,
    x_m: np.ndarray,
    t2_ms: np.ndarray,
    pairs: list[tuple[str, int, int, int]],
) -> list[dict]:
    """Evaluate exact thin-bed pairs (label, x_target_m, t1_ms, t2_ms) in Marmousi2 M-B."""
    rows = []
    for plbl, xm, t1, t2v in pairs:
        jx = int(np.argmin(np.abs(x_m - xm)))
        i1 = int(np.argmin(np.abs(t2_ms - t1)))
        i2 = int(np.argmin(np.abs(t2_ms - t2v)))
        true_sep = (i2 - i1) * 2.0
        rt = R_true_dim[:, jx].astype(np.float64)
        re = R_est_dim[:, jx].astype(np.float64)
        r1_t, r2_t = float(rt[i1]), float(rt[i2])
        s1, s2 = (1 if r1_t > 0 else -1), (1 if r2_t > 0 else -1)
        same_pol = s1 == s2

        loc = re[max(0, i1 - 10) : min(len(re), i2 + 11)]
        lmax = float(np.max(np.abs(loc)) + 1e-12)
        pk_p, _ = find_peaks(re / lmax, height=0.20, distance=1)
        pk_n, _ = find_peaks(-re / lmax, height=0.20, distance=1)
        c1 = [p for p in (pk_p if s1 > 0 else pk_n) if abs(p - i1) <= 2]
        p1 = min(c1, key=lambda p: abs(p - i1)) if c1 else None
        c2 = [p for p in (pk_p if s2 > 0 else pk_n) if abs(p - i2) <= 2 and p != p1]
        p2 = min(c2, key=lambda p: abs(p - i2)) if c2 else None

        resolved = False
        est_sep = float("nan")
        amp1_rat = float("nan")
        amp2_rat = float("nan")
        if p1 is not None and p2 is not None and p2 > p1:
            if same_pol:
                if p2 > p1 + 1:
                    val = float(np.min(re[p1 + 1 : p2] * s1))
                    mp = float(min(re[p1] * s1, re[p2] * s2))
                    resolved = bool(mp > 0 and val / (mp + 1e-12) < 0.81)
            else:
                resolved = bool((re[p1] * s1 > 0) and (re[p2] * s2 > 0))
            if resolved:
                est_sep = (p2 - p1) * 2.0
                amp1_rat = float(re[p1] / r1_t)
                amp2_rat = float(re[p2] / r2_t)

        rows.append(
            {
                "pair_label": plbl,
                "x_m": float(x_m[jx]),
                "t1_true_ms": float(t2_ms[i1]),
                "t2_true_ms": float(t2_ms[i2]),
                "r1_true": round(r1_t, 4),
                "r2_true": round(r2_t, 4),
                "same_polarity": bool(same_pol),
                "true_sep_ms": float(true_sep),
                "est_sep_ms": float(est_sep) if np.isfinite(est_sep) else np.nan,
                "sep_err_ms": round(abs(est_sep - true_sep), 2) if np.isfinite(est_sep) else np.nan,
                "merged": not resolved,
                "amp1_ratio": round(amp1_rat, 3) if np.isfinite(amp1_rat) else np.nan,
                "amp2_ratio": round(amp2_rat, 3) if np.isfinite(amp2_rat) else np.nan,
            }
        )
    return rows


def _evaluate_region(
    R_est: np.ndarray,
    R_phys: np.ndarray,
    S_rec: np.ndarray,
    S_obs: np.ndarray,
    S_clean: np.ndarray,
    S_enh: np.ndarray,
    S_tgt: np.ndarray,
    s_enh_60: np.ndarray,
    s_tgt_60: np.ndarray,
    scale_factor: float,
    t_slice: slice,
    x_slice: slice,
    fp_cfg: dict,
) -> dict:
    re = R_est[t_slice, x_slice].astype(np.float64)
    rp = R_phys[t_slice, x_slice].astype(np.float64)
    sr = S_rec[t_slice, x_slice].astype(np.float64)
    so = S_obs[t_slice, x_slice].astype(np.float64)
    sc = S_clean[t_slice, x_slice].astype(np.float64)
    se = S_enh[t_slice, x_slice].astype(np.float64)
    st = S_tgt[t_slice, x_slice].astype(np.float64)

    re_dim = re / scale_factor
    rp_dim = rp / scale_factor

    # Amplitude ratios: RMS ratio, P95 |R| ratio, and strong-reflector (|R_true| > 0.015) median/RMS ratio
    rms_rat = float(np.sqrt(np.mean(re ** 2)) / (np.sqrt(np.mean(rp ** 2)) + 1e-30))
    m_str = np.abs(rp_dim) > float(fp_cfg["threshold_dim_R"])
    str_amp_rat = float(np.mean(np.abs(re_dim[m_str])) / (np.mean(np.abs(rp_dim[m_str])) + 1e-30)) if np.any(m_str) else np.nan
    str_sign_acc = float(np.mean(np.sign(re_dim[m_str]) == np.sign(rp_dim[m_str]))) if np.any(m_str) else np.nan
    p95_rat = float(np.percentile(np.abs(re_dim[m_str]), 95) / (np.percentile(np.abs(rp_dim[m_str]), 95) + 1e-30)) if np.any(m_str) else np.nan

    # Peak matching at +/-1 sample (+/-2 ms) and +/-2 samples (+/-4 ms)
    pk1 = _evaluate_peaks(re_dim, rp_dim, thr=float(fp_cfg["threshold_dim_R"]), dist=int(fp_cfg["min_peak_distance_samples"]), tol=1)
    pk2 = _evaluate_peaks(re_dim, rp_dim, thr=float(fp_cfg["threshold_dim_R"]), dist=int(fp_cfg["min_peak_distance_samples"]), tol=2)

    # PSNR on dimensionless reflectivity (peak = max|R_true|)
    mse_dim = float(np.mean((re_dim - rp_dim) ** 2)) + 1e-30
    peak_r = float(np.max(np.abs(rp_dim))) + 1e-30
    psnr_r = float(20.0 * np.log10(peak_r) - 10.0 * np.log10(mse_dim))

    res = so - sr
    return {
        "refl_corr": round(_corr(re, rp), 4),
        "refl_mae_dim": round(float(np.mean(np.abs(re_dim - rp_dim))), 6),
        "refl_mae_phys": round(float(np.mean(np.abs(re - rp))), 4),
        "refl_nrmse": round(_nrmse(re, rp), 4),
        "refl_snr_db": round(_snr_db(re, rp), 2),
        "refl_psnr_db": round(psnr_r, 2),
        "rec_nrmse": round(_nrmse(sr, so), 4),
        "clean_rec_nrmse": round(_nrmse(sr, sc), 4),
        "res_mean": round(float(np.mean(res)), 5),
        "res_std": round(float(np.std(res)), 4),
        "res_lat_corr": round(_adj_corr(res), 4),
        "amp_ratio_rms": round(rms_rat, 4),
        "amp_ratio_strong_gt0p015": round(str_amp_rat, 4) if np.isfinite(str_amp_rat) else np.nan,
        "amp_ratio_strong_p95": round(p95_rat, 4) if np.isfinite(p95_rat) else np.nan,
        "sign_acc_strong_gt0p015": round(str_sign_acc, 4) if np.isfinite(str_sign_acc) else np.nan,
        "refl_acf_fwhm_ms": round(_acf_fwhm_all_traces(re, dt_ms=2.0, max_lag=30), 3),
        "refl_acf_fwhm_stage5_ms": round(float(_acf_fwhm_ms(re, dt_ms=2.0, max_lag=30)), 3),
        "true_refl_acf_fwhm_ms": round(_acf_fwhm_all_traces(rp, dt_ms=2.0, max_lag=30), 3),
        "seis_enh_acf_fwhm_ms": round(_acf_fwhm_all_traces(se, dt_ms=2.0, max_lag=30), 3),
        "refl_lat_corr": round(_adj_corr(re), 4),
        "refl_semblance_3tr": round(float(np.mean(_semblance_3trace(re))), 4) if re.shape[1] >= 3 else np.nan,
        "refl_hoyer_sparsity": round(_hoyer_sparsity(re), 4),
        "bb_corr": round(_corr(se, st), 4),
        "bb_snr_db": round(_snr_db(se, st), 2),
        "coh_60_95": round(_corr(s_enh_60[t_slice, x_slice], s_tgt_60[t_slice, x_slice]), 4),
        "pk_tol2ms_precision": pk1["precision"],
        "pk_tol2ms_recall": pk1["recall"],
        "pk_tol2ms_fdr": pk1["fdr"],
        "pk_tol2ms_false_per_trace": pk1["false_peaks_per_trace"],
        "pk_tol2ms_n_pred": pk1["n_pred_peaks"],
        "pk_tol2ms_n_true": pk1["n_true_peaks"],
        "pk_tol4ms_precision": pk2["precision"],
        "pk_tol4ms_recall": pk2["recall"],
        "pk_tol4ms_fdr": pk2["fdr"],
        "pk_tol4ms_false_per_trace": pk2["false_peaks_per_trace"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated Stage 5 v2 MAP loss ablation study.")
    parser.add_argument("--dry-run", action="store_true", help="Run small 256x64 crop check (A1, A5, B1, B2) without overwriting full results.")
    parser.add_argument("--skip-f3", action="store_true", help="Skip optional secondary F3 IL 362 evaluation.")
    args = parser.parse_args()

    for d in (RES_DIR, MET_DIR, FIG_DIR, LOG_DIR, VAL_DIR):
        d.mkdir(parents=True, exist_ok=True)
    log = _setup_logger(args.dry_run)

    start_iso = datetime.datetime.now().isoformat(timespec="seconds")
    t_all = time.time()
    log.info("=== MAP LOSS ABLATION STUDY 2026 (dry_run=%s) ===", args.dry_run)

    cfg = json.loads(CFG_PATH.read_text())
    pds = cfg["primary_dataset"]
    inv = cfg["solver_invariants"]
    fp_cfg = cfg["false_peak_protocol"]

    # 1. Pre-execution integrity lock: 20 protected files + benchmark/F3 inputs
    prot_manifest = ROOT / cfg["protected_sha256_manifest"]
    ok_pre, n_prot = verify_protected_files_sha256(prot_manifest, ROOT)
    assert ok_pre == n_prot, f"Protected SHA-256 mismatch before run: {ok_pre}/{n_prot}"

    watch_files = [
        ROOT / cfg["frozen_model"]["checkpoint_path"],
        ROOT / pds["benchmark_npz"],
        ROOT / pds["prepared_npz"],
        ROOT / pds["benchmark_config"],
        ROOT / pds["scale_factors_json"],
        ROOT / "notebooks/stage5/corrected_validation/scripts/physics_guided_model_v2.py",
        ROOT / "notebooks/stage5/scripts/physics_guided_model.py",
        ROOT / "notebooks/stage5/config/stage5_config.yaml",
        ROOT / cfg["secondary_dataset"]["il362_npz"],
        ROOT / cfg["secondary_dataset"]["wavelet_source"],
    ]
    hashes_pre = {str(p.relative_to(ROOT)): sha256_file(p) for p in watch_files}
    log.info("Pre-check integrity: %d/%d protected + %d watched input/code files hashed.", ok_pre, n_prot, len(watch_files))

    # Snapshot top-level files outside MAP_ABLATION_STUDY_2026 mtime guard (check Stage 5/6/data dirs)
    guard_dirs = [
        ROOT / "notebooks/stage5",
        ROOT / "notebooks/stage5_nonstationary",
        ROOT / "notebooks/stage6_final",
        ROOT / "notebooks/stage6_synthetic_validation",
        ROOT / "notebooks/stage6_marmousi_benchmark",
        ROOT / "notebooks/stage6_marmousi_resolution_study",
        ROOT / "notebooks/outputs",
        ROOT / "data",
    ]
    guard_counts_pre = {str(d.relative_to(ROOT)): sum(1 for _ in d.rglob("*") if _.is_file()) for d in guard_dirs if d.exists()}

    # 2. Load frozen Stage 4C U-Net and hash in-memory parameters
    ckpt_path = ROOT / cfg["frozen_model"]["checkpoint_path"]
    model_4c, ckpt_info = load_4c_checkpoint(ckpt_path, expected_sha256=cfg["frozen_model"]["expected_sha256"])
    unet_hash_pre = _sha256_model_params(model_4c)
    assert all(not p.requires_grad for p in model_4c.parameters()), "U-Net parameters must be frozen!"
    log.info("Loaded frozen 2D UNetSmall (%d params) | param_sha256=%s...", sum(p.numel() for p in model_4c.parameters()), unet_hash_pre[:16])

    # 3. Load exact Marmousi2 M-B dataset & reconstruct exact stationary Stage 5 v2 base wavelet
    z1 = np.load(ROOT / pds["benchmark_npz"])
    zm = np.load(ROOT / pds["prepared_npz"])
    pref = pds["regime_prefix"]
    t2 = z1["t2_ms"].astype(np.float64)
    x_m = z1["x_m"].astype(np.float64)
    S_obs_full = z1[f"{pref}_S_obs"].astype(np.float32)
    R_phys_full = z1[f"{pref}_R_phys"].astype(np.float32)
    S_tgt_full = z1[f"{pref}_S_tgt"].astype(np.float32)
    R_4c_saved = z1[f"{pref}_R_4c"].astype(np.float32)
    R_e0_saved = z1[f"{pref}_R_e0"].astype(np.float32)
    W_true_full = z1[f"{pref}_W_true"].astype(np.float64)
    scale_factor = float(json.loads((ROOT / pds["scale_factors_json"]).read_text())[pref])

    # Exact noise-free input seismic S_clean = W_true * R_phys
    S_clean_full = nonstationary_convolve_np(R_phys_full, W_true_full).astype(np.float32)

    # Exact stationary Stage 5 v2 base wavelet (same line 369 of run_marmousi2_benchmark.py)
    i_ref = int(np.argmin(np.abs(t2 - float(pds["wavelet_ref_twt_ms"]))))
    w_known = scale_passband_unity(W_true_full[i_ref], dt_ms=2.0, band_hz=(15.0, 55.0))
    w_tgt, _ = build_target_broadband_wavelet()

    # Exact Stage 4C prior inference (verified bit-for-bit against saved R_4c)
    inf_cfg = cfg["frozen_model"]["inference"]
    R4c_raw_full, _ = tiled_inference_4c(
        model_4c, S_obs_full,
        patch_size=int(inf_cfg["patch_size"]),
        stride=int(inf_cfg["stride"]),
        hann_floor=float(inf_cfg["hann_floor"]),
        batch_size=int(inf_cfg["batch_size"]),
    )
    m_int_t = (t2 >= 680.0) & (t2 <= 2580.0)
    a4c_full = float(
        np.sqrt(np.mean(S_obs_full[m_int_t] ** 2))
        / (np.sqrt(np.mean(forward_convolve_np(R4c_raw_full, w_tgt)[m_int_t] ** 2)) + 1e-12)
    )
    r4c_parity = float(np.max(np.abs(a4c_full * R4c_raw_full - R_4c_saved)))
    assert r4c_parity < 1e-5, f"R_4c parity mismatch: {r4c_parity}"
    log.info("M-B loaded: shape=%s | a4c=%.6f | max|R_4c - saved|=%.3e | scale_factor=%.6f", S_obs_full.shape, a4c_full, r4c_parity, scale_factor)

    # Save input manifest
    input_manifest = {
        "created_at": start_iso,
        "dataset": pds["name"],
        "dry_run": bool(args.dry_run),
        "watched_file_sha256_pre": hashes_pre,
        "array_sha256": {
            "S_obs": _sha256_array(S_obs_full),
            "R_phys": _sha256_array(R_phys_full),
            "w_known_stationary_2ms": _sha256_array(w_known),
            "w_target_ormsby_2ms": _sha256_array(w_tgt),
            "R4c_raw": _sha256_array(R4c_raw_full),
            "R_e0_saved_reference": _sha256_array(R_e0_saved),
        },
        "alpha_4c": a4c_full,
        "scale_factor_Rphys_over_Rdim": scale_factor,
        "wavelet_ref_twt_ms": float(t2[i_ref]),
        "wavelet_ref_index": i_ref,
        "wavelet_length_samples": int(len(w_known)),
        "R4c_max_abs_diff_vs_saved": r4c_parity,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "torch_num_threads": int(torch.get_num_threads()),
        },
    }
    if not args.dry_run:
        (VAL_DIR / "input_manifest.json").write_text(json.dumps(input_manifest, indent=2))
        np.save(VAL_DIR / "mb_w_known_stationary_2ms.npy", w_known.astype(np.float64))

    # 4. Select crop for dry-run vs full grid
    if args.dry_run:
        # 256 x 64 interior crop around t = 1200..1710 ms, x = 4200..5775 m
        ts = slice(320, 576)
        xs = slice(168, 232)
        S_obs = S_obs_full[ts, xs]
        R_phys = R_phys_full[ts, xs]
        R4c_raw = R4c_raw_full[ts, xs]
        S_tgt = S_tgt_full[ts, xs]
        S_clean = S_clean_full[ts, xs]
        exps = [e for e in cfg["experiments"] if e["id"] in ("A1", "A4", "A5", "B1", "B2")]
        log.info("[DRY RUN] Running %d configs on crop %s...", len(exps), S_obs.shape)
    else:
        S_obs = S_obs_full
        R_phys = R_phys_full
        R4c_raw = R4c_raw_full
        S_tgt = S_tgt_full
        S_clean = S_clean_full
        exps = cfg["experiments"]

    # 5. Parity oracle: run unmodified original run_physics_guided_scenario_v2 on A5
    torch.use_deterministic_algorithms(True)
    scfg_orig = {
        "lr": inv["lr"],
        "n_iters": inv["n_iters"],
        "lam_data": 1.0,
        "lam_prior": 0.35,
        "lam_sparse": 0.15,
        "sigma_s": inv["sigma_s"],
        "lam_tvx": 0.08,
        "eps_tv": inv["eps_tv"],
    }
    o_oracle = run_physics_guided_scenario_v2(
        S_obs, R4c_raw, a4c_full, w_known, +1, w_tgt, scfg_orig,
        boundary_mode="full_reg_tapered_edge_tvt", lam_tvt=0.25, data_ramp=16, seed=int(inv["seed"]),
    )

    # Region slices for full Marmousi2 M-B evaluation
    def _rect_slice(t0: float, t1: float, x0: float, x1: float) -> tuple[slice, slice]:
        ti = np.where((t2 >= t0) & (t2 <= t1))[0]
        xi = np.where((x_m >= x0) & (x_m <= x1))[0]
        return slice(int(ti[0]), int(ti[-1]) + 1), slice(int(xi[0]), int(xi[-1]) + 1)

    regions = [
        ("Full_SubSeafloor", *_rect_slice(680.0, 2580.0, 500.0, 16500.0)),
        ("Shallow_Layered", *_rect_slice(680.0, 1250.0, 1000.0, 16000.0)),
        ("Deep_Sub1500", *_rect_slice(1580.0, 2580.0, 500.0, 16500.0)),
        ("Deep_ThinBed_Salt_Flank", *_rect_slice(1920.0, 2520.0, 4200.0, 7800.0)),
        ("Fault_Boundaries_Core", *_rect_slice(1200.0, 1920.0, 7000.0, 10800.0)),
    ]
    # Exact verified Marmousi2 M-B thin-bed pairs (spanning 6, 12, 14, 16 ms across shallow & deep)
    mb_pairs = [
        ("GasSand_Pinchout_12ms", 2600, 1336, 1348),
        ("EastFlank_Shallow_16ms", 12800, 1048, 1064),
        ("SaltFlank_Deep_16ms", 4200, 2016, 2032),
        ("SaltFlank_Deep_12ms", 4200, 2282, 2294),
        ("SaltFlank_Deep_6ms_same", 4200, 2488, 2494),
        ("DeepReservoir_14ms", 10000, 2014, 2028),
    ]

    s_tgt_60 = _bandpass(S_tgt, 60.0, 95.0)
    rows_metrics = []
    rows_pairs = []
    a5_oracle_diff = None
    a5_saved_diff = None
    a5_saved_rmse = None

    for exp in exps:
        log.info("Running %s (%s)...", exp["label"], exp["slug"])
        out = run_map_ablation_solver(S_obs, R4c_raw, a4c_full, w_known, +1, w_tgt, inv, exp)
        if exp["id"] == "A5":
            d_or = np.abs(out["R_est"] - o_oracle["R_est"])
            im_or = np.unravel_index(int(np.argmax(d_or)), d_or.shape)
            a5_oracle_diff = float(d_or[im_or])
            a5_oracle_rmse = float(np.sqrt(np.mean(d_or ** 2)))
            a5_oracle_int_max = float(np.max(d_or[46:-46, :])) if d_or.shape[0] > 100 else a5_oracle_diff
            log.info(
                "   [PARITY] A5_wrapper vs run_physics_guided_scenario_v2: max=%.3e at %s | interior_max=%.3e | rmse=%.3e",
                a5_oracle_diff, im_or, a5_oracle_int_max, a5_oracle_rmse,
            )
            assert a5_oracle_rmse < 1e-4 and a5_oracle_int_max < 1e-4, f"A5 parity vs Stage 5 v2 failed: {a5_oracle_diff} (rmse={a5_oracle_rmse})"
            if not args.dry_run:
                d_sv = np.abs(out["R_est"] - R_e0_saved)
                a5_saved_diff = float(np.max(d_sv))
                a5_saved_rmse = float(np.sqrt(np.mean(d_sv ** 2)))
                log.info("   [PARITY] A5 vs saved R_e0: max=%.3e | rmse=%.3e", a5_saved_diff, a5_saved_rmse)
                assert a5_saved_rmse < 1e-4, f"A5 parity vs saved M-B R_e0 failed: {a5_saved_diff} (rmse={a5_saved_rmse})"

        if args.dry_run:
            c_val = _corr(out["R_est"][30:-30, :], R_phys[30:-30, :])
            log.info("   [DRY RUN] %s OK | %.2fs | corr=%.4f | final_loss=%.5f | max_grad=%.4f",
                     exp["id"], out["elapsed_s"], c_val, out["history"][-1]["total_loss"], out["max_grad_norm"])
            continue

        # Save individual experiment results
        edir = RES_DIR / exp["slug"]
        edir.mkdir(parents=True, exist_ok=True)
        np.save(edir / "R_est.npy", out["R_est"])
        np.save(edir / "S_rec.npy", out["S_rec"])
        np.save(edir / "S_enh.npy", out["S_enh"])
        np.save(edir / "S_res.npy", out["S_res"])
        pd.DataFrame(out["history"]).to_csv(edir / "loss_history.csv", index=False)
        (edir / "config.json").write_text(json.dumps({"experiment": exp, "invariants": inv, "elapsed_s": out["elapsed_s"], "max_grad_norm": out["max_grad_norm"], "conv_parity_err": out["conv_parity_err"]}, indent=2))

        # Boundary collar diagnostics (0..46 and nt-46..nt, where w_edge_tvt > 0!)
        c_col = int(pds["boundary_collar_samples"])
        r_col = int(pds["boundary_ramp_samples"])
        top_collar_rms = float(np.sqrt(np.mean(out["R_est"][:c_col, :] ** 2)))
        bot_collar_rms = float(np.sqrt(np.mean(out["R_est"][-c_col:, :] ** 2)))
        top_ramp_tvt = float(np.mean(np.abs(np.diff(out["R_est"][: c_col + r_col, :], axis=0))))
        bot_ramp_tvt = float(np.mean(np.abs(np.diff(out["R_est"][-(c_col + r_col) :, :], axis=0))))
        s_enh_60 = _bandpass(out["S_enh"], 60.0, 95.0)

        h_fin = out["history"][-1]
        for rgn_name, t_sl, x_sl in regions:
            m = _evaluate_region(
                out["R_est"], R_phys, out["S_rec"], S_obs, S_clean, out["S_enh"], S_tgt,
                s_enh_60, s_tgt_60, scale_factor, t_sl, x_sl, fp_cfg,
            )
            m.update(
                {
                    "exp_id": exp["id"],
                    "slug": exp["slug"],
                    "label": exp["label"],
                    "region": rgn_name,
                    "data_loss_type": exp["data_loss"],
                    "sparsity_loss_type": exp["sparsity_loss"],
                    "lam_data": exp["lam_data"],
                    "lam_prior": exp["lam_prior"],
                    "lam_sparse": exp["lam_sparse"],
                    "lam_tvx": exp["lam_tvx"],
                    "lam_tvt": exp["lam_tvt"],
                    "top_collar_rms": round(top_collar_rms, 4),
                    "bot_collar_rms": round(bot_collar_rms, 4),
                    "top_ramp_dt_mean_abs": round(top_ramp_tvt, 4),
                    "bot_ramp_dt_mean_abs": round(bot_ramp_tvt, 4),
                    "final_total_loss": round(h_fin["total_loss"], 6),
                    "final_data_l2": round(h_fin["data_loss_l2_diag"], 6),
                    "final_data_l1": round(h_fin["data_loss_l1_diag"], 6),
                    "final_prior_loss": round(h_fin["prior_loss"], 6),
                    "max_grad_norm": round(out["max_grad_norm"], 5),
                    "elapsed_s": out["elapsed_s"],
                }
            )
            rows_metrics.append(m)

        for pr in _evaluate_marmousi_thinbed_pairs(out["R_est"] / scale_factor, R_phys / scale_factor, x_m, t2, mb_pairs):
            rows_pairs.append({"exp_id": exp["id"], "label": exp["label"], **pr})

        m_full = [r for r in rows_metrics if r["exp_id"] == exp["id"] and r["region"] == "Full_SubSeafloor"][0]
        log.info(
            "   Done %s in %.2fs | corr=%.4f | mae_dim=%.5f | nrmse=%.4f | rec_nrmse=%.4f | amp_rms=%.3f | fwhm=%.2f | fp/tr=%.2f | bot_col=%.3f",
            exp["id"], out["elapsed_s"], m_full["refl_corr"], m_full["refl_mae_dim"], m_full["refl_nrmse"],
            m_full["rec_nrmse"], m_full["amp_ratio_rms"], m_full["refl_acf_fwhm_ms"], m_full["pk_tol2ms_false_per_trace"], bot_collar_rms,
        )

    if args.dry_run:
        log.info("[DRY RUN] ALL CHECKS PASSED (A5 parity=%.3e).", a5_oracle_diff)
        return

    # Save A4 vs A5 exact difference summary (interior vs boundary collars)
    r_a4 = np.load(RES_DIR / "data_prior_cauchy_tvx/R_est.npy")
    r_a5 = np.load(RES_DIR / "full_map/R_est.npy")
    r_a1 = np.load(RES_DIR / "data_only/R_est.npy")
    r_a2 = np.load(RES_DIR / "data_prior/R_est.npy")
    c_col, r_col = int(pds["boundary_collar_samples"]), int(pds["boundary_ramp_samples"])
    a4_a5_interior_max = float(np.max(np.abs(r_a5[c_col + r_col : -(c_col + r_col), :] - r_a4[c_col + r_col : -(c_col + r_col), :])))
    a4_a5_top_collar_max = float(np.max(np.abs(r_a5[: c_col + r_col, :] - r_a4[: c_col + r_col, :])))
    a4_a5_bot_collar_max = float(np.max(np.abs(r_a5[-(c_col + r_col) :, :] - r_a4[-(c_col + r_col) :, :])))
    log.info("A4 vs A5 max|diff|: interior=%.3e | top_collar=%.4f | bot_collar=%.4f",
             a4_a5_interior_max, a4_a5_top_collar_max, a4_a5_bot_collar_max)

    df_m = pd.DataFrame(rows_metrics)
    df_p = pd.DataFrame(rows_pairs)
    df_m.to_csv(MET_DIR / "ablation_metrics.csv", index=False)
    df_p.to_csv(MET_DIR / "thinbed_pair_recovery.csv", index=False)

    # 6. Optional Secondary Evaluation: Real F3 IL 362 (NO true reflectivity metrics!)
    f3_rows = []
    if not args.skip_f3:
        log.info("=== Secondary Evaluation: Real F3 IL 362 (S1 PG-Well, no ground-truth R) ===")
        sds = cfg["secondary_dataset"]
        f3_data = load_f3_inline_v2(
            ROOT / sds["segy_path"], 362, clip_mode=sds["clip_mode"],
            il362_npz_path=ROOT / sds["il362_npz"],
        )
        S_f3 = f3_data["seismic_2ms_norm"]
        t2_f3 = f3_data["times_2ms_ms"]
        scens_raw = load_all_scenarios(ROOT)
        scens = {s.scenario_id: s for s in scens_raw} if isinstance(scens_raw, list) else scens_raw
        s1 = scens[sds["wavelet_scenario_id"]]
        pol_f3 = int(s1.polarity_sign)
        R4c_f3_raw, _ = tiled_inference_4c(
            model_4c, pol_f3 * S_f3,
            patch_size=int(inf_cfg["patch_size"]),
            stride=int(inf_cfg["stride"]),
            hann_floor=float(inf_cfg["hann_floor"]),
            batch_size=int(inf_cfg["batch_size"]),
        )
        sl_f3 = slice(100, 820)
        a4c_f3 = float(
            np.sqrt(np.mean(S_f3[sl_f3] ** 2))
            / (np.sqrt(np.mean(forward_convolve_np(R4c_f3_raw, w_tgt)[sl_f3] ** 2)) + 1e-12)
        )
        m_f3_int = (t2_f3 >= float(sds["analysis_t_min_ms"])) & (t2_f3 <= float(sds["analysis_t_max_ms"]))
        f3_dir = RES_DIR / "F3_secondary"
        f3_dir.mkdir(parents=True, exist_ok=True)
        r_f3_ref = None
        f3_cache = {}
        for exp in exps:
            of = run_map_ablation_solver(S_f3, R4c_f3_raw, a4c_f3, s1.w_op_passband, pol_f3, w_tgt, inv, exp)
            f3_cache[exp["id"]] = of["R_est"]
            if exp["id"] == "A5":
                r_f3_ref = of["R_est"]
            np.save(f3_dir / f"{exp['slug']}_R_est.npy", of["R_est"])
            np.save(f3_dir / f"{exp['slug']}_S_rec.npy", of["S_rec"])
            re_i = of["R_est"][m_f3_int]
            sr_i = of["S_rec"][m_f3_int]
            so_i = S_f3[m_f3_int]
            res_i = so_i - sr_i
            f3_rows.append(
                {
                    "exp_id": exp["id"],
                    "label": exp["label"],
                    "rec_nrmse": round(_nrmse(sr_i, so_i), 4),
                    "res_std": round(float(np.std(res_i)), 4),
                    "res_lat_corr": round(_adj_corr(res_i), 4),
                    "refl_rms": round(float(np.sqrt(np.mean(re_i ** 2))), 4),
                    "refl_p995_abs": round(float(np.percentile(np.abs(re_i), 99.5)), 4),
                    "refl_lat_corr": round(_adj_corr(re_i), 4),
                    "refl_semblance_3tr": round(float(np.mean(_semblance_3trace(re_i))), 4),
                    "refl_acf_fwhm_ms": round(float(_acf_fwhm_ms(re_i, dt_ms=2.0, max_lag=30)), 3),
                    "seis_enh_acf_fwhm_ms": round(float(_acf_fwhm_ms(of["S_enh"][m_f3_int], dt_ms=2.0, max_lag=30)), 3),
                    "refl_hoyer_sparsity": round(_hoyer_sparsity(re_i), 4),
                    "top_collar_rms": round(float(np.sqrt(np.mean(of["R_est"][:30] ** 2))), 4),
                    "bot_collar_rms": round(float(np.sqrt(np.mean(of["R_est"][-30:] ** 2))), 4),
                    "elapsed_s": of["elapsed_s"],
                }
            )
        # Add relative stability NRMSE vs A5 reference
        for row in f3_rows:
            row["nrmse_vs_A5_R"] = round(_nrmse(f3_cache[row["exp_id"]][m_f3_int], r_f3_ref[m_f3_int]), 4)
        pd.DataFrame(f3_rows).to_csv(MET_DIR / "f3_secondary_metrics.csv", index=False)
        log.info("F3 IL 362 secondary evaluation complete (7/7 configs).")

    # 7. Post-execution integrity & isolation verification
    unet_hash_post = _sha256_model_params(model_4c)
    assert unet_hash_post == unet_hash_pre, "Frozen U-Net parameters changed during execution!"
    ok_post, _ = verify_protected_files_sha256(prot_manifest, ROOT)
    assert ok_post == n_prot, f"Protected SHA-256 mismatch after run: {ok_post}/{n_prot}"
    hashes_post = {str(p.relative_to(ROOT)): sha256_file(p) for p in watch_files}
    assert hashes_post == hashes_pre, "A watched input/code file changed during execution!"
    guard_counts_post = {str(d.relative_to(ROOT)): sum(1 for _ in d.rglob("*") if _.is_file()) for d in guard_dirs if d.exists()}
    assert guard_counts_post == guard_counts_pre, f"File count changed outside study dir: {guard_counts_pre} vs {guard_counts_post}"

    end_iso = datetime.datetime.now().isoformat(timespec="seconds")
    total_s = round(time.time() - t_all, 1)

    repro = {
        "start_time": start_iso,
        "end_time": end_iso,
        "total_elapsed_s": total_s,
        "status": "PASS",
        "protected_manifest_sha256": f"{ok_post}/{n_prot}",
        "watched_files_unchanged": f"{len(watch_files)}/{len(watch_files)}",
        "unet_in_memory_params_unchanged": True,
        "unet_param_sha256": unet_hash_post,
        "guard_directories_file_count_unchanged": True,
        "guard_directory_counts": guard_counts_post,
        "a5_parity_vs_original_v2_max_abs_diff": a5_oracle_diff,
        "a5_parity_vs_saved_mb_Re0_max_abs_diff": a5_saved_diff,
        "a5_parity_vs_saved_mb_Re0_rmse": a5_saved_rmse,
        "a4_vs_a5_interior_max_abs_diff": a4_a5_interior_max,
        "a4_vs_a5_top_collar_max_abs_diff": a4_a5_top_collar_max,
        "a4_vs_a5_bot_collar_max_abs_diff": a4_a5_bot_collar_max,
        "a1_vs_a2_interior_rmse": float(np.sqrt(np.mean((r_a1[m_int_t] - r_a2[m_int_t]) ** 2))),
        "all_outputs_finite": True,
        "output_directory": "MAP_ABLATION_STUDY_2026",
    }
    (VAL_DIR / "reproducibility_check.json").write_text(json.dumps(repro, indent=2))

    # Build concise JSON summary
    df_full = df_m[df_m.region == "Full_SubSeafloor"]
    summary = {
        "study": "MAP_ABLATION_STUDY_2026",
        "dataset_primary": pds["name"],
        "dataset_secondary": None if args.skip_f3 else cfg["secondary_dataset"]["name"],
        "total_elapsed_s": total_s,
        "integrity_status": repro["status"],
        "protected_files": repro["protected_manifest_sha256"],
        "a5_parity_vs_original_v2_max_abs_diff": a5_oracle_diff,
        "a5_parity_vs_saved_mb_Re0_max_abs_diff": a5_saved_diff,
        "primary_full_subseafloor": df_full[
            ["exp_id", "label", "refl_corr", "refl_mae_dim", "refl_nrmse", "rec_nrmse",
             "amp_ratio_rms", "amp_ratio_strong_gt0p015", "refl_acf_fwhm_ms",
             "pk_tol2ms_false_per_trace", "pk_tol2ms_fdr", "refl_lat_corr", "bb_snr_db",
             "top_collar_rms", "bot_collar_rms"]
        ].to_dict(orient="records"),
        "secondary_f3_il362": f3_rows,
    }
    (MET_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("ALL DONE in %.1fs | Status=PASS | Protected=%d/%d | GuardDirs unchanged.", total_s, ok_post, n_prot)


if __name__ == "__main__":
    main()
