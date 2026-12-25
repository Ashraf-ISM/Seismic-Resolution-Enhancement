"""Isolated Controlled Sparsity & Prior-Sparsity Recalibration Study (E4-OneSided Non-Stationary).

Strictly isolated under ``notebooks/audit/sparsity_recalibration/``.
NEVER modifies production scripts, checkpoints, SEG-Y data, or Stage 4-6 outputs.
Preserves the locked Stage 3 E4-OneSided non-stationary wavelet framework throughout
and verifies 20/20 protected SHA-256 checksums + bit-level baseline parity.

Run:
    MPLCONFIGDIR=/tmp/mpl .venv/bin/python notebooks/audit/sparsity_recalibration/run_sparsity_experiments.py
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.signal import butter, filtfilt, find_peaks

STUDY_DIR = Path(__file__).resolve().parent
ROOT = STUDY_DIR.parents[2]
CFG_DIR = STUDY_DIR / "configs"
TAB_DIR = STUDY_DIR / "tables"
FIG_DIR = STUDY_DIR / "figures"
VAL_DIR = STUDY_DIR / "validation"
for _d in (CFG_DIR, TAB_DIR, FIG_DIR, VAL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

for _p in (
    ROOT,
    ROOT / "notebooks/stage5/scripts",
    ROOT / "notebooks/stage5/corrected_validation/scripts",
    ROOT / "notebooks/stage5_nonstationary/scripts",
    ROOT / "MAP_ABLATION_STUDY_2026",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from nonstationary_physics_model import (  # noqa: E402
    build_e4_onesided_wavelet_table,
    nonstationary_convolve_np,
    nonstationary_convolve_torch,
    verify_protected_files_sha256,
)
from physics_guided_model import (  # noqa: E402
    forward_convolve_np,
    load_4c_checkpoint,
    tiled_inference_4c,
)
from physics_guided_model_v2 import _build_boundary_weights  # noqa: E402
from wavelet_scenarios import (  # noqa: E402
    build_target_broadband_wavelet,
    load_all_scenarios,
    load_lowo_2ms_wavelets,
)


# =============================================================================
# 1. Locked 11-Configuration Grid (Preserving E4-OneSided Non-Stationary Model)
# =============================================================================
EXPERIMENTS = [
    {"id": "C0_BASE", "group": "Baseline", "label": "Baseline Cauchy (0.15*s^2, lp=0.35)", "penalty": "cauchy_scaled", "lam_prior": 0.35, "lam_sparse": 0.15},
    {"id": "C1_CAUCHY_3X", "group": "Scaled_Cauchy", "label": "Scaled Cauchy 3x (0.45*s^2, lp=0.35)", "penalty": "cauchy_scaled", "lam_prior": 0.35, "lam_sparse": 0.45},
    {"id": "M1_MOD_LO", "group": "Mod_Cauchy", "label": "Mod-Cauchy Low (0.05, lp=0.35)", "penalty": "cauchy_unscaled", "lam_prior": 0.35, "lam_sparse": 0.05},
    {"id": "M2_MOD_MID", "group": "Mod_Cauchy", "label": "Mod-Cauchy Mid (0.15, lp=0.35)", "penalty": "cauchy_unscaled", "lam_prior": 0.35, "lam_sparse": 0.15},
    {"id": "M3_MOD_HI", "group": "Mod_Cauchy", "label": "Mod-Cauchy High (0.30, lp=0.35)", "penalty": "cauchy_unscaled", "lam_prior": 0.35, "lam_sparse": 0.30},
    {"id": "L1_LO", "group": "L1", "label": "L1 Low (0.08, lp=0.35)", "penalty": "l1", "lam_prior": 0.35, "lam_sparse": 0.08},
    {"id": "L2_MID", "group": "L1", "label": "L1 Mid (0.15, lp=0.35)", "penalty": "l1", "lam_prior": 0.35, "lam_sparse": 0.15},
    {"id": "L3_HI", "group": "L1", "label": "L1 High (0.30, lp=0.35)", "penalty": "l1", "lam_prior": 0.35, "lam_sparse": 0.30},
    {"id": "P1_MOD_LP20", "group": "Prior_Tradeoff", "label": "Mod-Cauchy (0.10) + lp=0.20", "penalty": "cauchy_unscaled", "lam_prior": 0.20, "lam_sparse": 0.10},
    {"id": "P2_L1_LP20", "group": "Prior_Tradeoff", "label": "L1 (0.15) + lp=0.20", "penalty": "l1", "lam_prior": 0.20, "lam_sparse": 0.15},
    {"id": "P3_MOD_LP10", "group": "Prior_Stress", "label": "Mod-Cauchy (0.15) + lp=0.10", "penalty": "cauchy_unscaled", "lam_prior": 0.10, "lam_sparse": 0.15},
]

SOLVER_INVARIANTS = {
    "seed": 42,
    "optimizer": "Adam",
    "lr": 0.04,
    "n_iters": 110,
    "lam_data": 1.0,
    "sigma_s": 0.35,
    "lam_tvx": 0.08,
    "lam_tvt": 0.25,
    "eps_tv": 1.0e-4,
    "data_ramp": 16,
    "boundary_mode": "full_reg_tapered_edge_tvt",
    "clip_mode": "no_clip",
}


# =============================================================================
# 2. Generalized Non-Stationary MAP Solver (Bit-Exact to Stage 3 for C0_BASE)
# =============================================================================
def run_nonstationary_sparsity_solver(
    S_obs: np.ndarray,
    R_prior_scaled: np.ndarray,
    W_t: np.ndarray,
    polarity_sign: int,
    w_target_pos: np.ndarray,
    exp_cfg: dict,
    inv_cfg: dict = SOLVER_INVARIANTS,
    measure_grad_shares: bool = False,
) -> dict:
    """Exact Stage 3 E4-OneSided non-stationary MAP solver with selectable sparsity penalty."""
    seed = int(inv_cfg["seed"])
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    t0 = time.time()

    nt, nx = S_obs.shape
    L = W_t.shape[1]
    c = L // 2

    W_tt = torch.from_numpy(np.asarray(W_t, dtype=np.float32).copy())
    S_t = torch.from_numpy(np.asarray(S_obs, dtype=np.float32).T.copy()).unsqueeze(1)
    Rp_t = torch.from_numpy(np.asarray(R_prior_scaled, dtype=np.float32).T.copy()).unsqueeze(1)
    R = Rp_t.clone().detach().requires_grad_(True)

    lr = float(inv_cfg["lr"])
    n_iters = int(inv_cfg["n_iters"])
    lam_data = float(inv_cfg["lam_data"])
    lam_prior = float(exp_cfg["lam_prior"])
    lam_sparse = float(exp_cfg["lam_sparse"])
    sigma_s = float(inv_cfg["sigma_s"])
    lam_tvx = float(inv_cfg["lam_tvx"])
    lam_tvt = float(inv_cfg["lam_tvt"])
    eps_tv = float(inv_cfg["eps_tv"])
    data_ramp = int(inv_cfg["data_ramp"])
    pen = str(exp_cfg["penalty"])

    w_data_np, w_edge_tvt_np = _build_boundary_weights(nt, c, ramp=data_ramp)
    w_data_t = torch.from_numpy(w_data_np).view(1, 1, nt)
    w_edge_tvt_t = torch.from_numpy(w_edge_tvt_np).view(1, 1, nt - 1)

    opt = torch.optim.Adam([R], lr=lr)

    def _compute_terms(R_in: torch.Tensor):
        S_rec_t = nonstationary_convolve_torch(R_in, W_tt)
        l_data = torch.sum(w_data_t * (S_rec_t - S_t) ** 2) / (nx * nt)
        l_prior = torch.mean((R_in - Rp_t) ** 2)
        if pen == "cauchy_scaled":
            l_sparse = torch.mean((sigma_s**2) * torch.log1p((R_in / sigma_s) ** 2))
        elif pen == "cauchy_unscaled":
            l_sparse = torch.mean(torch.log1p((R_in / sigma_s) ** 2))
        elif pen == "l1":
            l_sparse = torch.mean(torch.abs(R_in))
        else:
            raise ValueError(f"Unknown penalty: {pen}")
        diff_x = R_in[1:, :, :] - R_in[:-1, :, :]
        l_tvx = torch.mean(torch.sqrt(diff_x**2 + eps_tv)) if nx > 1 else torch.tensor(0.0)
        diff_t = R_in[:, :, 1:] - R_in[:, :, :-1]
        l_tvt = torch.sum(w_edge_tvt_t * torch.sqrt(diff_t**2 + eps_tv)) / (nx * nt)
        return l_data, l_prior, l_sparse, l_tvx, l_tvt

    for _ in range(n_iters):
        opt.zero_grad(set_to_none=True)
        l_data, l_prior, l_sparse, l_tvx, l_tvt = _compute_terms(R)
        loss = (
            lam_data * l_data
            + lam_prior * l_prior
            + lam_sparse * l_sparse
            + lam_tvx * l_tvx
            + lam_tvt * l_tvt
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss in {exp_cfg['id']}")
        loss.backward()
        opt.step()

    grad_shares = {}
    if measure_grad_shares:
        R_eval = R.detach().clone().requires_grad_(True)
        ld, lp, ls, lx, lt = _compute_terms(R_eval)
        wterms = {
            "data": lam_data * ld,
            "prior": lam_prior * lp,
            "sparse": lam_sparse * ls,
            "tvx": lam_tvx * lx,
            "tvt": lam_tvt * lt,
        }
        gn = {k: float(torch.linalg.norm(torch.autograd.grad(v, R_eval, retain_graph=True)[0]).item()) for k, v in wterms.items()}
        tot = sum(gn.values()) + 1e-30
        grad_shares = {f"grad_share_{k}_pct": round(100.0 * gn[k] / tot, 2) for k in gn}

    R_est = R.detach()[:, 0, :].T.numpy().astype(np.float32)
    S_rec = nonstationary_convolve_np(R_est, W_t)
    S_enh_display = forward_convolve_np(R_est, polarity_sign * w_target_pos)
    S_enh_geological = forward_convolve_np(R_est, w_target_pos)

    return {
        "R_est": R_est,
        "S_rec": S_rec,
        "S_enh": S_enh_display,
        "S_enh_geological": S_enh_geological,
        "S_res": (S_obs.astype(np.float32) - S_rec).astype(np.float32),
        "grad_shares": grad_shares,
        "elapsed_s": round(time.time() - t0, 2),
    }


# =============================================================================
# 3. Metric Helpers (Strictly Separating Reflectivity vs Seismic Domains)
# =============================================================================
def _corr(a: np.ndarray, b: np.ndarray) -> float:
    x, y = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 4:
        return float("nan")
    x, y = x[m], y[m]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _nrmse(est: np.ndarray, ref: np.ndarray) -> float:
    e, r = np.asarray(est, dtype=np.float64).ravel(), np.asarray(ref, dtype=np.float64).ravel()
    return float(np.sqrt(np.mean((e - r) ** 2)) / (np.sqrt(np.mean(r**2)) + 1e-30))


def _snr_db(est: np.ndarray, ref: np.ndarray) -> float:
    e, r = np.asarray(est, dtype=np.float64).ravel(), np.asarray(ref, dtype=np.float64).ravel()
    return float(10.0 * np.log10((np.sum(r**2) + 1e-30) / (np.sum((e - r) ** 2) + 1e-30)))


def _hoyer(x: np.ndarray) -> float:
    a = np.abs(np.asarray(x, dtype=np.float64).ravel())
    l2 = float(np.linalg.norm(a)) + 1e-30
    sq = np.sqrt(float(len(a)))
    return float((sq - float(np.sum(a)) / l2) / (sq - 1.0 + 1e-30))


def _gini(x: np.ndarray) -> float:
    a = np.sort(np.abs(np.asarray(x, dtype=np.float64).ravel()))
    s = float(np.sum(a))
    n = len(a)
    if n == 0 or s <= 1e-30:
        return 0.0
    k = np.arange(1, n + 1, dtype=np.float64)
    return float(1.0 - 2.0 * np.sum((a / s) * ((n - k + 0.5) / n)))


def _acf_fwhm_ms(mat: np.ndarray, dt_ms: float = 2.0) -> float:
    x = np.asarray(mat, dtype=np.float64)
    x = x - np.mean(x, axis=0, keepdims=True)
    nt = x.shape[0]
    n2 = 1 << int(np.ceil(np.log2(max(64, 2 * nt))))
    acf = np.mean(np.fft.irfft(np.abs(np.fft.rfft(x, n=n2, axis=0)) ** 2, n=n2, axis=0), axis=1)
    if acf[0] <= 1e-15:
        return float("nan")
    acf = acf[: min(50, nt)] / acf[0]
    below = np.where(acf <= 0.5)[0]
    if len(below) == 0 or below[0] == 0:
        return float("nan")
    k = int(below[0])
    frac = (0.5 - acf[k - 1]) / (acf[k] - acf[k - 1] - 1e-15)
    return float(2.0 * (k - 1 + frac) * dt_ms)


def _semblance_3tr(mat: np.ndarray) -> float:
    x = np.asarray(mat, dtype=np.float64)
    s = (x[:, :-2] + x[:, 1:-1] + x[:, 2:]) ** 2
    e = 3.0 * (x[:, :-2] ** 2 + x[:, 1:-1] ** 2 + x[:, 2:] ** 2)
    return float(np.sum(s) / (np.sum(e) + 1e-30))


def _bandpass(x: np.ndarray, lo: float, hi: float, fs: float = 500.0) -> np.ndarray:
    b, a = butter(4, [lo / (fs / 2.0), hi / (fs / 2.0)], btype="band")
    return filtfilt(b, a, np.asarray(x, dtype=np.float64), axis=0)


def _spec_summary(mat: np.ndarray, dt_ms: float = 2.0) -> tuple[float, float, float]:
    """Return (f_centroid_hz, bw_6db_hz, pct_pwr_gt_125hz)."""
    x = np.asarray(mat, dtype=np.float64)
    x = x - np.mean(x, axis=0, keepdims=True)
    win = np.hanning(x.shape[0])[:, None]
    nfft = 1024
    X = np.fft.rfft(x * win, n=nfft, axis=0)
    f = np.fft.rfftfreq(nfft, d=dt_ms / 1000.0)
    amp = np.mean(np.abs(X), axis=1)
    pwr = np.mean(np.abs(X) ** 2, axis=1)
    ms = (f >= 5.0) & (f <= 125.0)
    fc = float(np.sum(f[ms] * amp[ms]) / (np.sum(amp[ms]) + 1e-30))
    m6 = ms & (amp >= 0.5 * np.max(amp[ms]))
    bw = float(f[m6][-1] - f[m6][0]) if np.any(m6) else 0.0
    snyq = 100.0 * float(np.sum(pwr[f >= 125.0]) / (np.sum(pwr) + 1e-30))
    return round(fc, 2), round(bw, 2), round(snyq, 3)


def _evaluate_peaks(re_dim: np.ndarray, rp_dim: np.ndarray, thr: float = 0.015, dist: int = 2, tol: int = 1) -> dict:
    nt, nx = rp_dim.shape
    tp = fp = fn = 0
    for j in range(nx):
        rt, re = rp_dim[:, j], re_dim[:, j]
        pk_t, _ = find_peaks(np.abs(rt), height=thr, distance=dist)
        pk_e, _ = find_peaks(np.abs(re), height=thr, distance=dist)
        matched = set()
        for pe in pk_e:
            se = 1 if re[pe] > 0 else -1
            cands = [
                (abs(int(pe) - int(pt)), idx_t)
                for idx_t, pt in enumerate(pk_t)
                if idx_t not in matched and abs(int(pe) - int(pt)) <= tol and (1 if rt[pt] > 0 else -1) == se
            ]
            if cands:
                cands.sort()
                matched.add(cands[0][1])
                tp += 1
            else:
                fp += 1
        fn += len(pk_t) - len(matched)
    return {
        "pk_precision": round(tp / max(tp + fp, 1), 4),
        "pk_recall": round(tp / max(tp + fn, 1), 4),
        "pk_fdr": round(fp / max(tp + fp, 1), 4),
        "false_peaks_per_trace": round(fp / max(nx, 1), 3),
    }


def _evaluate_thinbed_pairs(re_dim: np.ndarray, rp_dim: np.ndarray, x_m: np.ndarray, t2_ms: np.ndarray) -> int:
    pairs = [
        ("GasSand_12ms", 2600, 1336, 1348),
        ("EastFlank_16ms", 12800, 1048, 1064),
        ("SaltFlank_16ms", 4200, 2016, 2032),
        ("SaltFlank_12ms", 4200, 2282, 2294),
        ("SaltFlank_6ms", 4200, 2488, 2494),
        ("DeepRes_14ms", 10000, 2014, 2028),
    ]
    n_res = 0
    for _, xm, t1, t2v in pairs:
        jx = int(np.argmin(np.abs(x_m - xm)))
        i1 = int(np.argmin(np.abs(t2_ms - t1)))
        i2 = int(np.argmin(np.abs(t2_ms - t2v)))
        rt, re = rp_dim[:, jx], re_dim[:, jx]
        s1, s2 = (1 if rt[i1] > 0 else -1), (1 if rt[i2] > 0 else -1)
        loc = re[max(0, i1 - 10) : min(len(re), i2 + 11)]
        lmax = float(np.max(np.abs(loc)) + 1e-12)
        pk_p, _ = find_peaks(re / lmax, height=0.20, distance=1)
        pk_n, _ = find_peaks(-re / lmax, height=0.20, distance=1)
        c1 = [p for p in (pk_p if s1 > 0 else pk_n) if abs(p - i1) <= 2]
        p1 = min(c1, key=lambda p: abs(p - i1)) if c1 else None
        c2 = [p for p in (pk_p if s2 > 0 else pk_n) if abs(p - i2) <= 2 and p != p1]
        p2 = min(c2, key=lambda p: abs(p - i2)) if c2 else None
        if p1 is not None and p2 is not None and p2 > p1:
            if s1 == s2:
                if p2 > p1 + 1:
                    val = float(np.min(re[p1 + 1 : p2] * s1))
                    mp = float(min(re[p1] * s1, re[p2] * s2))
                    if mp > 0 and val / (mp + 1e-12) < 0.81:
                        n_res += 1
            elif (re[p1] * s1 > 0) and (re[p2] * s2 > 0):
                n_res += 1
    return n_res


def _freq_band_errors(so: np.ndarray, sr: np.ndarray) -> list[dict]:
    bands = [(0.0, 12.0), (12.0, 35.0), (35.0, 60.0), (60.0, 85.0), (85.0, 125.0)]
    win = np.hanning(so.shape[0])[:, None]
    nfft = 1024
    f = np.fft.rfftfreq(nfft, d=0.002)
    Fo = np.fft.rfft(so.astype(np.float64) * win, n=nfft, axis=0)
    Fr = np.fft.rfft(sr.astype(np.float64) * win, n=nfft, axis=0)
    out = []
    for lo, hi in bands:
        mb = (f >= lo) & (f < hi)
        eo = float(np.sum(np.abs(Fo[mb]) ** 2)) + 1e-30
        er = float(np.sum(np.abs(Fo[mb] - Fr[mb]) ** 2))
        coh = float(np.abs(np.sum(Fo[mb] * np.conj(Fr[mb]))) / (np.sqrt(eo * float(np.sum(np.abs(Fr[mb]) ** 2))) + 1e-30))
        out.append({"band_hz": f"{int(lo)}-{int(hi)} Hz", "band_nrmse": round(float(np.sqrt(er / eo)), 4), "band_coh": round(coh, 4)})
    return out


# =============================================================================
# 4. Main Execution Pipeline
# =============================================================================
def main() -> None:
    t_all = time.time()
    print("=== CONTROLLED SPARSITY & PRIOR-SPARSITY RECALIBRATION STUDY (E4-ONESIDED) ===")

    # 0. Pre-run SHA-256 protection lock
    prot_manifest = ROOT / "notebooks/stage6_synthetic_validation/manifests/protected_files_sha256_before.json"
    ok_pre, n_prot = verify_protected_files_sha256(prot_manifest, ROOT)
    assert ok_pre == n_prot, f"Protected SHA-256 mismatch before run: {ok_pre}/{n_prot}"
    print(f"[0] Protected SHA-256 pre-check: {ok_pre}/{n_prot} intact")

    (CFG_DIR / "experiment_grid.json").write_text(
        json.dumps({"invariants": SOLVER_INVARIANTS, "experiments": EXPERIMENTS}, indent=2)
    )

    # Load frozen 4C U-Net & target broadband wavelet
    cfg5 = yaml.safe_load((ROOT / "notebooks/stage5/config/stage5_config.yaml").read_text())
    model_4c, _ = load_4c_checkpoint(
        ROOT / cfg5["paths"]["checkpoint_4c"],
        expected_sha256=cfg5["paths"]["checkpoint_4c_expected_sha256"],
    )
    w_target_pos, _ = build_target_broadband_wavelet()
    w_tgt_4ms = w_target_pos[::2]
    lowo_wavs = load_lowo_2ms_wavelets(ROOT)

    # =========================================================================
    # PILLAR 1: MARMOUSI2 GROUND TRUTH (MB Piecewise Q=70, Blind E4-OneSided W_e4_1s)
    # =========================================================================
    print("[1/4] Loading Marmousi2 M-B Piecewise Q=70 (blind E4-OneSided W_e4_1s)...")
    z_m1 = np.load(ROOT / "notebooks/stage6_marmousi_benchmark/outputs/marmousi2_track_m1_primary_12db.npz")
    sf_map = json.loads((ROOT / "notebooks/stage6_marmousi_resolution_study/outputs/scale_factors.json").read_text())
    pref = "MB_Piecewise_Q70_GainBal"
    m_scale = float(sf_map[pref])
    t2_m = z_m1["t2_ms"].astype(np.float64)
    x_m = z_m1["x_m"].astype(np.float64)
    S_obs_m = z_m1[f"{pref}_S_obs"].astype(np.float32)
    S_tgt_m = z_m1[f"{pref}_S_tgt"].astype(np.float32)
    R_phys_m = z_m1[f"{pref}_R_phys"].astype(np.float32)
    R_4c_m = z_m1[f"{pref}_R_4c"].astype(np.float32)
    W_e4_m = z_m1[f"{pref}_W_e4_1s"].astype(np.float64)
    W_true_m = z_m1[f"{pref}_W_true"].astype(np.float64)
    R_e4_m_saved = z_m1[f"{pref}_R_e4_1s"].astype(np.float32)
    S_clean_m = nonstationary_convolve_np(R_phys_m, W_true_m).astype(np.float32)
    S_tgt_m_60 = _bandpass(S_tgt_m, 60.0, 95.0)

    def _mslice(t0, t1, x0, x1):
        it = np.where((t2_m >= t0) & (t2_m <= t1))[0]
        ix = np.where((x_m >= x0) & (x_m <= x1))[0]
        return slice(int(it[0]), int(it[-1]) + 1), slice(int(ix[0]), int(ix[-1]) + 1)

    m_regions = [
        ("Full_Subseafloor", *_mslice(680.0, 2580.0, 500.0, 16500.0)),
        ("Shallow_Stationary", *_mslice(680.0, 1250.0, 1000.0, 16000.0)),
        ("Deep_Q_Attenuated", *_mslice(1580.0, 2580.0, 500.0, 16500.0)),
    ]

    rows_m_refl = []
    rows_m_seis = []
    m_saved_crops = {}
    m_zoom_sl = _mslice(1920.0, 2520.0, 4200.0, 7800.0)
    mb_parity_max = None

    for exp in EXPERIMENTS:
        out = run_nonstationary_sparsity_solver(
            S_obs_m, R_4c_m, W_e4_m, polarity_sign=+1, w_target_pos=w_target_pos, exp_cfg=exp
        )
        if exp["id"] == "C0_BASE":
            mb_parity_max = float(np.max(np.abs(out["R_est"] - R_e4_m_saved)))
            print(f"    [PARITY] Marmousi2 C0_BASE vs saved R_e4_1s: max_abs_diff = {mb_parity_max:.3e}")
            assert mb_parity_max < 1e-4, f"Marmousi2 E4-1S parity failed: {mb_parity_max}"

        re_full_dim = out["R_est"].astype(np.float64) / m_scale
        rp_full_dim = R_phys_m.astype(np.float64) / m_scale
        n_pairs_res = _evaluate_thinbed_pairs(re_full_dim, rp_full_dim, x_m, t2_m)
        s_enh_60 = _bandpass(out["S_enh"], 60.0, 95.0)

        if exp["id"] in ("C0_BASE", "L2_MID", "M1_MOD_LO", "M2_MOD_MID", "M3_MOD_HI", "P1_MOD_LP20", "P2_L1_LP20", "P3_MOD_LP10"):
            m_saved_crops[exp["id"]] = re_full_dim[m_zoom_sl].astype(np.float32)

        for rname, ts, xs in m_regions:
            re = out["R_est"][ts, xs].astype(np.float64)
            rp = R_phys_m[ts, xs].astype(np.float64)
            re_d = re / m_scale
            rp_d = rp / m_scale
            sr = out["S_rec"][ts, xs].astype(np.float64)
            so = S_obs_m[ts, xs].astype(np.float64)
            sc = S_clean_m[ts, xs].astype(np.float64)
            se = out["S_enh"][ts, xs].astype(np.float64)
            st = S_tgt_m[ts, xs].astype(np.float64)

            # Safeguard masks: Strong (>=0.015), Weak-but-genuine (0.005..0.015), Quiet (<0.002)
            m_str = np.abs(rp_d) >= 0.015
            m_wk = (np.abs(rp_d) >= 0.005) & (np.abs(rp_d) < 0.015)
            m_qt = np.abs(rp_d) < 0.002

            pk = _evaluate_peaks(re_d, rp_d, thr=0.015, dist=2, tol=1)
            str_amp_rat = float(np.mean(np.abs(re_d[m_str])) / (np.mean(np.abs(rp_d[m_str])) + 1e-30))
            str_sign = float(np.mean(np.sign(re_d[m_str]) == np.sign(rp_d[m_str])))
            wk_corr = _corr(re_d[m_wk], rp_d[m_wk])
            wk_amp_rat = float(np.mean(np.abs(re_d[m_wk])) / (np.mean(np.abs(rp_d[m_wk])) + 1e-30))
            wk_sign = float(np.mean(np.sign(re_d[m_wk]) == np.sign(rp_d[m_wk])))
            # Weak-reflector erasure: % of genuine weak reflectors shrunk < 25% of true |R| OR wrong sign
            wk_erased_pct = 100.0 * float(np.mean((np.abs(re_d[m_wk]) < 0.25 * np.abs(rp_d[m_wk])) | (np.sign(re_d[m_wk]) != np.sign(rp_d[m_wk]))))
            # Artificial isolated spikes in quiet zones (|R_true|<0.002 but |R_est|>=0.015)
            qt_spike_pct = 100.0 * float(np.mean(np.abs(re_d[m_qt]) >= 0.015))
            qt_rms = float(np.sqrt(np.mean(re_d[m_qt] ** 2)))

            rows_m_refl.append(
                {
                    "exp_id": exp["id"],
                    "group": exp["group"],
                    "penalty": exp["penalty"],
                    "lam_prior": exp["lam_prior"],
                    "lam_sparse": exp["lam_sparse"],
                    "region": rname,
                    "refl_corr": round(_corr(re, rp), 4),
                    "refl_mae_dim": round(float(np.mean(np.abs(re_d - rp_d))), 6),
                    "refl_nrmse": round(_nrmse(re, rp), 4),
                    "refl_snr_db": round(_snr_db(re, rp), 2),
                    "refl_hoyer": round(_hoyer(re), 4),
                    "refl_gini": round(_gini(re), 4),
                    "refl_acf_fwhm_ms": round(_acf_fwhm_ms(re), 3),
                    "refl_lat_corr": round(_corr(re[:, :-1], re[:, 1:]), 4),
                    "refl_semblance_3tr": round(_semblance_3tr(re), 4),
                    "str_amp_ratio": round(str_amp_rat, 4),
                    "str_sign_acc": round(str_sign, 4),
                    "wk_corr": round(wk_corr, 4),
                    "wk_amp_retention": round(wk_amp_rat, 4),
                    "wk_sign_acc": round(wk_sign, 4),
                    "wk_erased_pct": round(wk_erased_pct, 2),
                    "quiet_spike_pct": round(qt_spike_pct, 3),
                    "quiet_rms_dim": round(qt_rms, 5),
                    **pk,
                    "thinbed_pairs_resolved_of_6": n_pairs_res if rname == "Full_Subseafloor" else np.nan,
                }
            )
            res = so - sr
            rows_m_seis.append(
                {
                    "exp_id": exp["id"],
                    "region": rname,
                    "bb_corr": round(_corr(se, st), 4),
                    "bb_snr_db": round(_snr_db(se, st), 2),
                    "coh_60_95": round(_corr(s_enh_60[ts, xs], S_tgt_m_60[ts, xs]), 4),
                    "seis_enh_acf_fwhm_ms": round(_acf_fwhm_ms(se), 3),
                    "rec_nrmse_vs_obs": round(_nrmse(sr, so), 4),
                    "rec_nrmse_vs_clean": round(_nrmse(sr, sc), 4),
                    "res_lat_corr": round(_corr(res[:, :-1], res[:, 1:]), 4),
                }
            )
        r_fs = [r for r in rows_m_refl if r["exp_id"] == exp["id"] and r["region"] == "Full_Subseafloor"][0]
        print(
            f"    {exp['id']:13s} | corr={r_fs['refl_corr']:.4f} | MAE={r_fs['refl_mae_dim']:.6f} | "
            f"FP/tr={r_fs['false_peaks_per_trace']:4.2f} | wk_erase={r_fs['wk_erased_pct']:5.1f}% | "
            f"str_amp={r_fs['str_amp_ratio']:.3f} | pairs={n_pairs_res}/6 ({out['elapsed_s']:.1f}s)"
        )

    df_m_refl = pd.DataFrame(rows_m_refl)
    df_m_seis = pd.DataFrame(rows_m_seis)
    df_m_refl.to_csv(TAB_DIR / "table1_marmousi2_reflectivity_and_safeguards.csv", index=False)
    df_m_seis.to_csv(TAB_DIR / "table2_marmousi2_seismic_and_reconstruction.csv", index=False)

    # =========================================================================
    # PILLAR 2 & 3: F3 4-WELL BLIND LOWO + F02-1 DIRECT WELL REFLECTIVITY (E4-1S)
    # =========================================================================
    print("[2/4] Running F3 4-well blind LOWO validation (E4-OneSided, TDR-A & TDR-B)...")
    v2_base = ROOT / "notebooks/stage5/corrected_validation/outputs/baseline"
    axes_f3 = np.load(v2_base / "il362_axes_v2.npz")
    t2_f3 = axes_f3["times_2ms_ms"].astype(np.float64)
    xl_f3 = axes_f3["crosslines"].astype(np.int64)
    alpha_4c_f3 = float(axes_f3["alpha_4c"])
    nt_f3 = len(t2_f3)

    tr_dir = ROOT / "notebooks/stage6_final/outputs/transects_survey_wide"
    syn_dir = ROOT / "notebooks/audit/wavelet_calibration/synthetics"
    wells_meta = [("F02-1", 362, 336), ("F03-2", 722, 848), ("F03-4", 442, 1007), ("F06-1", 244, 387)]

    # Precompute 4-well corridors, frozen 4C priors, and blind LOWO E4-OneSided wavelet tables ONCE
    well_prep = {}
    for well, il_num, xl_well in wells_meta:
        z_tr = np.load(tr_dir / f"il{il_num}_v2_3d_transect.npz")
        xl_pres = z_tr["xl_present"].astype(np.int64)
        orig_full = z_tr["Orig"].astype(np.float32)
        j_well = int(np.argmin(np.abs(xl_pres - xl_well)))
        j0 = max(0, min(j_well - 64, orig_full.shape[1] - 128))
        j1 = j0 + 128
        j_loc = j_well - j0
        S_cor = orig_full[:, j0:j1]
        R4c_neg, _ = tiled_inference_4c(model_4c, -S_cor, patch_size=128, stride=64, hann_floor=0.05, batch_size=16)
        W_e4_lowo, _ = build_e4_onesided_wavelet_table(
            orig_full, t2_f3, lowo_wavs[well], one_sided=True, include_dispersion=True, gain_balanced=True
        )
        wtag = well.replace("-", "_")
        tdrs = {}
        for tdr in ("opendtect_wlt", "checkshot_sonic_drift"):
            zw = np.load(syn_dir / f"{wtag}_synthetics_{tdr}.npz")
            tw4 = zw["times_ms"].astype(np.float64)
            r_raw = zw["reflectivity_zero_filled"].astype(np.float64)
            r_bl = np.convolve(r_raw, w_tgt_4ms * 2.0, mode="same")
            syn_bb = np.convolve(r_raw, w_tgt_4ms, mode="same")
            tdrs[tdr] = (tw4, r_raw, r_bl, syn_bb, zw["valid_mask"].astype(bool))
        well_prep[well] = (S_cor, (R4c_neg * alpha_4c_f3).astype(np.float32), W_e4_lowo, j_loc, tdrs)

    rows_well = []
    f021_traces = {}
    for exp in EXPERIMENTS:
        for well, _, _ in wells_meta:
            S_cor, Rp_cor, W_lowo, j_loc, tdrs = well_prep[well]
            out_w = run_nonstationary_sparsity_solver(
                S_cor, Rp_cor, W_lowo, polarity_sign=-1, w_target_pos=w_target_pos, exp_cfg=exp
            )
            r_tr4 = out_w["R_est"][::2, j_loc].astype(np.float64)
            s_geo4 = out_w["S_enh_geological"][::2, j_loc].astype(np.float64)
            if well == "F02-1":
                f021_traces[exp["id"]] = r_tr4.copy()
            for tdr, (tw4, r_raw, r_bl, syn_bb, vm) in tdrs.items():
                mw_f = vm & (tw4 >= 600.0) & (tw4 <= 1300.0)
                mw_u = vm & (tw4 >= 600.0) & (tw4 <= 1000.0)
                mw_d = vm & (tw4 >= 1000.0) & (tw4 <= 1500.0)
                rows_well.append(
                    {
                        "exp_id": exp["id"],
                        "well": well,
                        "tdr": "TDR-B" if tdr == "opendtect_wlt" else "TDR-A",
                        "r_corr_raw_full": round(_corr(r_tr4[mw_f], r_raw[mw_f]), 4),
                        "r_corr_bl_full": round(_corr(r_tr4[mw_f], r_bl[mw_f]), 4),
                        "r_corr_bl_upper": round(_corr(r_tr4[mw_u], r_bl[mw_u]), 4) if mw_u.sum() >= 15 else np.nan,
                        "r_corr_bl_deep": round(_corr(r_tr4[mw_d], r_bl[mw_d]), 4) if mw_d.sum() >= 15 else np.nan,
                        "senh_corr_bb_full": round(_corr(s_geo4[mw_f], syn_bb[mw_f]), 4),
                        "senh_corr_bb_upper": round(_corr(s_geo4[mw_u], syn_bb[mw_u]), 4) if mw_u.sum() >= 15 else np.nan,
                        "senh_corr_bb_deep": round(_corr(s_geo4[mw_d], syn_bb[mw_d]), 4) if mw_d.sum() >= 15 else np.nan,
                    }
                )

    df_well = pd.DataFrame(rows_well)
    df_well.to_csv(TAB_DIR / "table3_f3_fourwell_blind_lowo.csv", index=False)

    # =========================================================================
    # PILLAR 4: PURE-NOISE FALSIFICATION UNDER E4-ONESIDED (Colored & White)
    # =========================================================================
    print("[3/4] Running pure-noise falsification (F3-colored & white 8-105 Hz under E4-OneSided)...")
    S_obs_362 = np.load(v2_base / "il362_original_seismic_2ms_unclipped_norm.npy").astype(np.float32)
    R_prior_362 = np.load(v2_base / "il362_baseline_4c_aligned_R_est.npy").astype(np.float32)
    W_t_362 = np.load(ROOT / "notebooks/stage5_nonstationary/outputs/wavelets/il362_S1_W_t_e4_onesided.npy").astype(np.float64)
    z_hq_saved = np.load(ROOT / "notebooks/stage5_nonstationary/outputs/il362/il362_S1_e4_onesided_outputs.npz")

    rng_n = np.random.default_rng(12345)
    # 1) White band-limited 8-105 Hz noise (unit RMS), 923 x 128
    n_white = _bandpass(rng_n.standard_normal((nt_f3, 128)), 8.0, 105.0, fs=500.0)
    n_white = (n_white / (np.sqrt(np.mean(n_white[100:820] ** 2)) + 1e-30)).astype(np.float32)
    # 2) F3-spectrally-colored random-phase noise (exact IL 362 amplitude spectrum, random phase!)
    F_f3 = np.fft.rfft(S_obs_362[:, :128].astype(np.float64), axis=0)
    rand_ph = np.exp(1j * rng_n.uniform(0.0, 2.0 * np.pi, size=F_f3.shape))
    n_col = np.fft.irfft(np.abs(F_f3) * rand_ph, n=nt_f3, axis=0)
    n_col = (n_col / (np.sqrt(np.mean(n_col[100:820] ** 2)) + 1e-30)).astype(np.float32)

    noise_preps = {}
    for nname, n_arr in [("F3_Colored_Noise", n_col), ("Bandlimited_White_Noise", n_white)]:
        r4_n, _ = tiled_inference_4c(model_4c, -n_arr, patch_size=128, stride=64, hann_floor=0.05, batch_size=16)
        noise_preps[nname] = (n_arr, (r4_n * alpha_4c_f3).astype(np.float32))

    m_f3_int = (t2_f3 >= 200.0) & (t2_f3 <= 1640.0)
    m_f3_sh = (t2_f3 >= 200.0) & (t2_f3 <= 600.0)
    m_f3_dp = (t2_f3 >= 1300.0) & (t2_f3 <= 1640.0)

    rows_noise = []
    for exp in EXPERIMENTS:
        for nname, (n_arr, rp_n) in noise_preps.items():
            out_n = run_nonstationary_sparsity_solver(
                n_arr, rp_n, W_t_362, polarity_sign=-1, w_target_pos=w_target_pos, exp_cfg=exp
            )
            rn = out_n["R_est"]
            sn = out_n["S_enh"]
            rows_noise.append(
                {
                    "exp_id": exp["id"],
                    "noise_type": nname,
                    "R_rms_full": round(float(np.sqrt(np.mean(rn[m_f3_int] ** 2))), 4),
                    "R_rms_shallow": round(float(np.sqrt(np.mean(rn[m_f3_sh] ** 2))), 4),
                    "R_rms_deep": round(float(np.sqrt(np.mean(rn[m_f3_dp] ** 2))), 4),
                    "R_deep_to_shallow_ratio": round(
                        float(np.sqrt(np.mean(rn[m_f3_dp] ** 2)) / (np.sqrt(np.mean(rn[m_f3_sh] ** 2)) + 1e-12)), 3
                    ),
                    "R_p995_abs": round(float(np.percentile(np.abs(rn[m_f3_int]), 99.5)), 4),
                    "R_max_abs": round(float(np.max(np.abs(rn[m_f3_int]))), 4),
                    "R_spikes_gt1p5_per_tr": round(float(np.sum(np.abs(rn[m_f3_int]) > 1.5)) / rn.shape[1], 3),
                    "R_hoyer": round(_hoyer(rn[m_f3_int]), 4),
                    "Senh_rms_full": round(float(np.sqrt(np.mean(sn[m_f3_int] ** 2))), 4),
                    "Senh_rms_deep": round(float(np.sqrt(np.mean(sn[m_f3_dp] ** 2))), 4),
                }
            )
    df_noise = pd.DataFrame(rows_noise)
    df_noise.to_csv(TAB_DIR / "table6_noise_only_falsification.csv", index=False)

    # =========================================================================
    # PILLAR 5: FULL F3 IL 362 (923 x 951, E4-OneSided) DEPTH-STRATIFIED & FREQ ERROR
    # =========================================================================
    print("[4/4] Running full F3 IL 362 (923 x 951, E4-OneSided) across all 11 configs...")
    f3_zones = [
        ("Full_200_1640", m_f3_int),
        ("Shallow_200_600", m_f3_sh),
        ("UpperMid_600_1000", (t2_f3 >= 600.0) & (t2_f3 <= 1000.0)),
        ("LowerMid_1000_1300", (t2_f3 >= 1000.0) & (t2_f3 <= 1300.0)),
        ("Deep_1300_1640", m_f3_dp),
    ]
    rows_f3 = []
    rows_f3_fb = []
    f3_clino_crops = {}
    f3_ct = (t2_f3 >= 700.0) & (t2_f3 <= 1250.0)
    f3_cx = (xl_f3 >= 310) & (xl_f3 <= 560)
    f3_parity_max = None

    for exp in EXPERIMENTS:
        out_f3 = run_nonstationary_sparsity_solver(
            S_obs_362, R_prior_362, W_t_362, polarity_sign=-1, w_target_pos=w_target_pos,
            exp_cfg=exp, measure_grad_shares=True,
        )
        if exp["id"] == "C0_BASE":
            f3_parity_max = float(np.max(np.abs(out_f3["R_est"] - z_hq_saved["R_est"])))
            print(f"    [PARITY] F3 IL 362 C0_BASE vs saved Stage 3 R_est: max_abs_diff = {f3_parity_max:.3e}")
            assert f3_parity_max < 1e-4, f"F3 IL 362 E4-1S parity failed: {f3_parity_max}"

        if exp["id"] in ("C0_BASE", "L2_MID", "M1_MOD_LO", "M2_MOD_MID", "M3_MOD_HI", "P1_MOD_LP20", "P2_L1_LP20", "P3_MOD_LP10"):
            f3_clino_crops[exp["id"]] = out_f3["R_est"][np.ix_(f3_ct, f3_cx)].copy()

        for zname, mz in f3_zones:
            re = out_f3["R_est"][mz]
            se = out_f3["S_enh"][mz]
            sr = out_f3["S_rec"][mz]
            so = S_obs_362[mz]
            res = so - sr
            fc_r, bw_r, snyq_r = _spec_summary(re)
            fc_s, bw_s, snyq_s = _spec_summary(se)
            rows_f3.append(
                {
                    "exp_id": exp["id"],
                    "zone": zname,
                    "R_rms": round(float(np.sqrt(np.mean(re**2))), 4),
                    "R_hoyer": round(_hoyer(re), 4),
                    "R_gini": round(_gini(re), 4),
                    "R_acf_fwhm_ms": round(_acf_fwhm_ms(re), 3),
                    "R_f_cent_hz": fc_r,
                    "R_bw_6db_hz": bw_r,
                    "R_super_nyq_pct": snyq_r,
                    "R_lat_corr": round(_corr(re[:, :-1], re[:, 1:]), 4),
                    "R_semblance_3tr": round(_semblance_3tr(re), 4),
                    "rec_corr": round(_corr(sr, so), 4),
                    "rec_nrmse": round(_nrmse(sr, so), 4),
                    "res_lat_corr": round(_corr(res[:, :-1], res[:, 1:]), 4),
                    "Senh_rms": round(float(np.sqrt(np.mean(se**2))), 4),
                    "Senh_f_cent_hz": fc_s,
                    "Senh_acf_fwhm_ms": round(_acf_fwhm_ms(se), 3),
                    "Senh_lat_corr": round(_corr(se[:, :-1], se[:, 1:]), 4),
                    **(out_f3["grad_shares"] if zname == "Full_200_1640" else {}),
                }
            )
            if zname in ("Full_200_1640", "Deep_1300_1640"):
                for fb in _freq_band_errors(so, sr):
                    rows_f3_fb.append({"exp_id": exp["id"], "zone": zname, **fb})

        r_full = [r for r in rows_f3 if r["exp_id"] == exp["id"] and r["zone"] == "Full_200_1640"][0]
        print(
            f"    {exp['id']:13s} | F3 rec_nrmse={r_full['rec_nrmse']:.4f} | Hoyer={r_full['R_hoyer']:.4f} | "
            f"FWHM={r_full['R_acf_fwhm_ms']:.2f}ms | sparse_grad={r_full['grad_share_sparse_pct']:4.1f}% ({out_f3['elapsed_s']:.1f}s)"
        )

    df_f3 = pd.DataFrame(rows_f3)
    df_f3_fb = pd.DataFrame(rows_f3_fb)
    df_f3.to_csv(TAB_DIR / "table4_f3_il362_depth_stratified.csv", index=False)
    df_f3_fb.to_csv(TAB_DIR / "table5_f3_il362_freq_band_recon_error.csv", index=False)

    # =========================================================================
    # PHASE 5: BUILD UNIFIED MASTER DECISION SCORECARD
    # =========================================================================
    master_rows = []
    base_m = df_m_refl[(df_m_refl["exp_id"] == "C0_BASE") & (df_m_refl["region"] == "Full_Subseafloor")].iloc[0]
    base_n = df_noise[(df_noise["exp_id"] == "C0_BASE") & (df_noise["noise_type"] == "F3_Colored_Noise")].iloc[0]
    base_f3 = df_f3[(df_f3["exp_id"] == "C0_BASE") & (df_f3["zone"] == "Full_200_1640")].iloc[0]
    base_w_tdrb_r = float(df_well[(df_well["exp_id"] == "C0_BASE") & (df_well["tdr"] == "TDR-B")]["r_corr_bl_full"].mean())
    base_w_tdrb_s = float(df_well[(df_well["exp_id"] == "C0_BASE") & (df_well["tdr"] == "TDR-B")]["senh_corr_bb_full"].mean())

    for exp in EXPERIMENTS:
        eid = exp["id"]
        mr = df_m_refl[(df_m_refl["exp_id"] == eid) & (df_m_refl["region"] == "Full_Subseafloor")].iloc[0]
        mr_dp = df_m_refl[(df_m_refl["exp_id"] == eid) & (df_m_refl["region"] == "Deep_Q_Attenuated")].iloc[0]
        ms = df_m_seis[(df_m_seis["exp_id"] == eid) & (df_m_seis["region"] == "Full_Subseafloor")].iloc[0]
        f3r = df_f3[(df_f3["exp_id"] == eid) & (df_f3["zone"] == "Full_200_1640")].iloc[0]
        f3d = df_f3[(df_f3["exp_id"] == eid) & (df_f3["zone"] == "Deep_1300_1640")].iloc[0]
        nf = df_noise[(df_noise["exp_id"] == eid) & (df_noise["noise_type"] == "F3_Colored_Noise")].iloc[0]
        w_a = df_well[(df_well["exp_id"] == eid) & (df_well["tdr"] == "TDR-A")]
        w_b = df_well[(df_well["exp_id"] == eid) & (df_well["tdr"] == "TDR-B")]
        f021_b = w_b[w_b["well"] == "F02-1"].iloc[0]

        mean_4w_r_bl_b = float(w_b["r_corr_bl_full"].mean())
        mean_4w_s_bb_b = float(w_b["senh_corr_bb_full"].mean())
        mean_4w_r_bl_a = float(w_a["r_corr_bl_full"].mean())

        # Objective Phase 3 & 5 Safeguard Gates
        g_marm = (mr["refl_corr"] >= base_m["refl_corr"]) and (mr["false_peaks_per_trace"] <= base_m["false_peaks_per_trace"] + 0.05)
        g_weak = (mr["wk_erased_pct"] <= base_m["wk_erased_pct"] + 5.0) and (mr["wk_amp_retention"] >= 0.45)
        g_noise = (nf["R_rms_full"] <= base_n["R_rms_full"] + 0.02) and (nf["R_spikes_gt1p5_per_tr"] <= base_n["R_spikes_gt1p5_per_tr"] + 0.5)
        g_well = (mean_4w_r_bl_b >= base_w_tdrb_r - 0.005) and (mean_4w_s_bb_b >= base_w_tdrb_s - 0.005)
        g_recon = (f3r["rec_nrmse"] <= base_f3["rec_nrmse"] + 0.035)
        gates_passed = int(g_marm) + int(g_weak) + int(g_noise) + int(g_well) + int(g_recon)

        master_rows.append(
            {
                "exp_id": eid,
                "penalty": exp["penalty"],
                "lam_prior": exp["lam_prior"],
                "lam_sparse": exp["lam_sparse"],
                # Marmousi2 Reflectivity & Safeguards
                "M_refl_corr": mr["refl_corr"],
                "M_deep_refl_corr": mr_dp["refl_corr"],
                "M_refl_mae_dim": mr["refl_mae_dim"],
                "M_refl_fwhm_ms": mr["refl_acf_fwhm_ms"],
                "M_str_amp_rat": mr["str_amp_ratio"],
                "M_wk_amp_ret": mr["wk_amp_retention"],
                "M_wk_erased_pct": mr["wk_erased_pct"],
                "M_FP_per_tr": mr["false_peaks_per_trace"],
                "M_quiet_spike_pct": mr["quiet_spike_pct"],
                "M_pairs_of_6": int(mr["thinbed_pairs_resolved_of_6"]),
                "M_bb_snr_db": ms["bb_snr_db"],
                # F3 Wells (Blind LOWO E4-1S)
                "F021_r_raw": f021_b["r_corr_raw_full"],
                "F021_r_bl": f021_b["r_corr_bl_full"],
                "F3_4W_TDRB_R_bl": round(mean_4w_r_bl_b, 4),
                "F3_4W_TDRA_R_bl": round(mean_4w_r_bl_a, 4),
                "F3_4W_TDRB_Senh": round(mean_4w_s_bb_b, 4),
                # F3 IL 362 Reconstruction, Sparsity, Continuity, Resolution
                "F3_rec_nrmse": f3r["rec_nrmse"],
                "F3_deep_rec_nrmse": f3d["rec_nrmse"],
                "F3_R_hoyer": f3r["R_hoyer"],
                "F3_R_fwhm_ms": f3r["R_acf_fwhm_ms"],
                "F3_R_lat_corr": f3r["R_lat_corr"],
                "F3_sparse_grad_pct": f3r["grad_share_sparse_pct"],
                # Pure Noise Falsification
                "Noise_R_rms": nf["R_rms_full"],
                "Noise_R_deep_rms": nf["R_rms_deep"],
                "Noise_spikes_gt1p5": nf["R_spikes_gt1p5_per_tr"],
                # Gates
                "gates_passed_of_5": gates_passed,
                "gate_flags": f"M:{int(g_marm)} Wk:{int(g_weak)} N:{int(g_noise)} Wl:{int(g_well)} Rc:{int(g_recon)}",
            }
        )
    df_master = pd.DataFrame(master_rows)
    df_master.to_csv(TAB_DIR / "table7_master_decision_scorecard.csv", index=False)

    # =========================================================================
    # GENERATE 5 PUBLICATION-QUALITY DIAGNOSTIC FIGURES
    # =========================================================================
    print("[5] Rendering 5 publication-quality figures...")
    col_map = {
        "Baseline": "#0f172a",
        "Scaled_Cauchy": "#64748b",
        "Mod_Cauchy": "#dc2626",
        "L1": "#1d4ed8",
        "Prior_Tradeoff": "#059669",
        "Prior_Stress": "#d97706",
    }
    grp_lookup = {e["id"]: e["group"] for e in EXPERIMENTS}

    # --- FIG 1: Marmousi2 Pareto & Weak-Reflector / False-Peak Safeguards ---
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=200)
    fig.patch.set_facecolor("white")

    # (A) Marmousi2 refl_corr vs Hoyer sparsity (clean non-overlapping offsets)
    off_a = {
        "C0_BASE": (6, 2), "C1_CAUCHY_3X": (6, -9), "M1_MOD_LO": (-58, 3),
        "M2_MOD_MID": (6, -8), "M3_MOD_HI": (-66, -3), "L1_LO": (6, -4),
        "L2_MID": (6, 4), "L3_HI": (6, -5), "P1_MOD_LP20": (-72, 4),
        "P2_L1_LP20": (6, 3), "P3_MOD_LP10": (-72, -10),
    }
    for _, row in df_master.iterrows():
        c = col_map[grp_lookup[row["exp_id"]]]
        mk = "*" if row["exp_id"] == "C0_BASE" else "o"
        sz = 180 if row["exp_id"] == "C0_BASE" else 75
        axes[0, 0].scatter(row["F3_R_hoyer"], row["M_refl_corr"], color=c, marker=mk, s=sz, zorder=4)
        axes[0, 0].annotate(row["exp_id"], (row["F3_R_hoyer"], row["M_refl_corr"]), xytext=off_a.get(row["exp_id"], (5, 4)), textcoords="offset points", fontsize=7.4)
    axes[0, 0].set_title("A. Marmousi2 Ground-Truth Refl. Correlation vs F3 Sparsity", fontsize=10.5, fontweight="bold")
    axes[0, 0].set_xlabel("F3 IL 362 Reflectivity Hoyer Sparsity")
    axes[0, 0].set_ylabel("Marmousi2 Subseafloor Reflectivity Corr")
    axes[0, 0].grid(True, alpha=0.25)

    # (B) Weak-reflector erasure vs Strong-reflector amplitude ratio
    off_b = {
        "C0_BASE": (-5, 7), "C1_CAUCHY_3X": (6, 5), "M1_MOD_LO": (-56, 6),
        "M2_MOD_MID": (6, 4), "M3_MOD_HI": (-66, 6), "L1_LO": (6, -3),
        "L2_MID": (6, -5), "L3_HI": (6, -3), "P1_MOD_LP20": (6, 4),
        "P2_L1_LP20": (6, -11), "P3_MOD_LP10": (-74, -4),
    }
    for _, row in df_master.iterrows():
        c = col_map[grp_lookup[row["exp_id"]]]
        mk = "*" if row["exp_id"] == "C0_BASE" else "o"
        sz = 180 if row["exp_id"] == "C0_BASE" else 75
        axes[0, 1].scatter(row["M_wk_erased_pct"], row["M_str_amp_rat"], color=c, marker=mk, s=sz, zorder=4)
        axes[0, 1].annotate(row["exp_id"], (row["M_wk_erased_pct"], row["M_str_amp_rat"]), xytext=off_b.get(row["exp_id"], (5, 4)), textcoords="offset points", fontsize=7.4)
    axes[0, 1].axvline(base_m["wk_erased_pct"] + 5.0, color="#dc2626", ls="--", lw=1.1, label="Safeguard limit (+5% erasure)")
    axes[0, 1].set_title("B. Safeguard: Strong Amplitude Recovery vs Weak-Reflector Erasure", fontsize=10.5, fontweight="bold")
    axes[0, 1].set_xlabel("Weak True Reflectors Erased / Sign-Flipped (%) [lower = better]")
    axes[0, 1].set_ylabel("Strong Reflector Amplitude Ratio [closer to 1 = better]")
    axes[0, 1].grid(True, alpha=0.25)
    axes[0, 1].legend(fontsize=8.0, loc="upper left")

    # (C) False peaks per trace & Quiet-bed artificial spikes
    xp = np.arange(len(df_master))
    axes[1, 0].bar(xp - 0.18, df_master["M_FP_per_tr"], width=0.36, color=[col_map[grp_lookup[i]] for i in df_master["exp_id"]], label="False Peaks / Trace (|R|>=0.015)")
    ax_r = axes[1, 0].twinx()
    ax_r.plot(xp, df_master["M_quiet_spike_pct"], color="#111111", marker="s", lw=1.4, ms=4.5, label="Quiet-Bed Spike %")
    axes[1, 0].axhline(base_m["false_peaks_per_trace"], color="#0f172a", ls=":", lw=1.0)
    axes[1, 0].set_xticks(xp)
    axes[1, 0].set_xticklabels(df_master["exp_id"], rotation=32, ha="right", fontsize=8.0)
    axes[1, 0].set_ylabel("False Peaks per Trace (±2 ms tol)")
    ax_r.set_ylabel("Quiet-Bed Artificial Spikes (%)", color="#111111")
    axes[1, 0].set_title("C. False Reflector Generation & Quiet-Bed Spikes (Marmousi2)", fontsize=10.5, fontweight="bold")
    axes[1, 0].grid(True, axis="y", alpha=0.25)

    # (D) Marmousi2 Deep Q=70 Reflectivity Corr & Broadband Seismic SNR
    axes[1, 1].bar(xp - 0.18, df_master["M_deep_refl_corr"], width=0.36, color="#1d4ed8", label="Deep Q=70 Refl. Corr (left)")
    ax_r2 = axes[1, 1].twinx()
    ax_r2.plot(xp, df_master["M_bb_snr_db"], color="#dc2626", marker="D", lw=1.5, ms=4.8, label="Enhanced Seismic BB SNR dB (right)")
    axes[1, 1].set_xticks(xp)
    axes[1, 1].set_xticklabels(df_master["exp_id"], rotation=32, ha="right", fontsize=8.0)
    axes[1, 1].set_ylabel("Deep Q=70 Reflectivity Corr", color="#1d4ed8")
    ax_r2.set_ylabel("Enhanced Seismic BB SNR (dB)", color="#dc2626")
    axes[1, 1].set_title("D. Deep Attenuated Reflectivity vs Enhanced Seismic SNR (Separated)", fontsize=10.5, fontweight="bold")
    axes[1, 1].grid(True, axis="y", alpha=0.25)

    fig.suptitle("Figure 1: Marmousi2 Ground-Truth Trade-Offs & Weak-Reflector / False-Peak Safeguards (E4-OneSided)", fontsize=12.2, fontweight="bold", y=0.99)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_marmousi2_tradeoff_and_safeguards.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- FIG 2: Visual Comparison on Marmousi2 Deep Salt-Flank Thin Beds ---
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0), dpi=200)
    fig.patch.set_facecolor("white")
    ext_mz = [x_m[m_zoom_sl[1]][0] / 1000.0, x_m[m_zoom_sl[1]][-1] / 1000.0, t2_m[m_zoom_sl[0]][-1], t2_m[m_zoom_sl[0]][0]]
    vis_panels = [
        ("Ground Truth R_true (dim.)", (R_phys_m / m_scale)[m_zoom_sl]),
        ("C0_BASE (Current E4-1S Baseline)", m_saved_crops["C0_BASE"]),
        ("L2_MID (L1=0.15, lp=0.35)", m_saved_crops["L2_MID"]),
        ("M1_MOD_LO (Mod-Cauchy=0.05, lp=0.35)", m_saved_crops["M1_MOD_LO"]),
        ("M3_MOD_HI (Mod-Cauchy=0.30, Stress)", m_saved_crops["M3_MOD_HI"]),
        ("P3_MOD_LP10 (Mod-Cauchy=0.15, lp=0.10)", m_saved_crops["P3_MOD_LP10"]),
    ]
    for idx_p, (ttl, arr_p) in enumerate(vis_panels):
        ax = axes[idx_p // 3, idx_p % 3]
        im_m = ax.imshow(arr_p, cmap="RdBu_r", vmin=-0.06, vmax=0.06, aspect="auto", extent=ext_mz)
        ax.set_title(ttl, fontsize=10.0, fontweight="bold")
        ax.set_xlabel("Distance (km)")
        ax.set_ylabel("TWT (ms)")
    fig.suptitle("Figure 2: Marmousi2 Deep Q-Attenuated Salt-Flank Thin Beds (1920-2520 ms) — Reflectivity Comparison", fontsize=12.0, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.05, right=0.915, top=0.91, bottom=0.07, wspace=0.20, hspace=0.30)
    cax2 = fig.add_axes([0.93, 0.14, 0.014, 0.72])
    fig.colorbar(im_m, cax=cax2, label="Dimensionless Reflectivity R")
    fig.savefig(FIG_DIR / "fig2_marmousi2_visual_zoom_comparison.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- FIG 3: Real F3 Four-Well Blind LOWO & Direct F02-1 Well-Log Validation ---
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0), dpi=200)
    fig.patch.set_facecolor("white")
    axes[0].bar(xp - 0.20, df_master["F3_4W_TDRB_R_bl"], width=0.38, color="#1d4ed8", label="R_est vs BL Well R (TDR-B)")
    axes[0].bar(xp + 0.20, df_master["F3_4W_TDRB_Senh"], width=0.38, color="#dc2626", label="S_enh vs BB Well Syn (TDR-B)")
    axes[0].axhline(base_w_tdrb_r, color="#1d4ed8", ls=":", lw=1.0)
    axes[0].axhline(base_w_tdrb_s, color="#dc2626", ls=":", lw=1.0)
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels(df_master["exp_id"], rotation=35, ha="right", fontsize=7.6)
    axes[0].set_ylim(0.25, 0.44)
    axes[0].set_title("A. F3 4-Well Blind LOWO Mean Corr (TDR-B)", fontsize=10.2, fontweight="bold")
    axes[0].set_ylabel("Mean Pearson Correlation")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend(fontsize=7.6, loc="lower right")

    axes[1].bar(xp - 0.20, df_master["F021_r_raw"], width=0.38, color="#059669", label="F02-1 Raw 4 ms Well R")
    axes[1].bar(xp + 0.20, df_master["F021_r_bl"], width=0.38, color="#0ea5e9", label="F02-1 12-78 Hz BL Well R")
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(df_master["exp_id"], rotation=35, ha="right", fontsize=7.6)
    axes[1].set_ylim(0.15, 0.44)
    axes[1].set_title("B. Direct F02-1 Well-Log Reflectivity Corr (Blind LOWO)", fontsize=10.2, fontweight="bold")
    axes[1].set_ylabel("Pearson Correlation at F02-1")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend(fontsize=7.6, loc="lower right")

    # Panel C: F02-1 Trace Overlay (700-1150 ms)
    tw4_f, r_raw_f, r_bl_f, _, _ = well_prep["F02-1"][4]["opendtect_wlt"]
    mw_p = (tw4_f >= 700.0) & (tw4_f <= 1150.0)
    _u = lambda v: v / (np.sqrt(np.mean(v**2)) + 1e-12)
    axes[2].plot(tw4_f[mw_p], _u(r_bl_f[mw_p]), color="#059669", lw=1.4, ls="--", label="F02-1 12-78 Hz Well R")
    axes[2].plot(tw4_f[mw_p], _u(f021_traces["C0_BASE"][mw_p]), color="#0f172a", lw=1.3, label="C0_BASE")
    axes[2].plot(tw4_f[mw_p], _u(f021_traces["L2_MID"][mw_p]), color="#1d4ed8", lw=1.2, label="L2_MID (L1=0.15)")
    axes[2].plot(tw4_f[mw_p], _u(f021_traces["M3_MOD_HI"][mw_p]), color="#dc2626", lw=1.0, alpha=0.85, label="M3_MOD_HI (Stress)")
    axes[2].set_title("C. F02-1 Well Trace Comparison (700-1150 ms)", fontsize=10.2, fontweight="bold")
    axes[2].set_xlabel("Two-Way Time (ms)")
    axes[2].set_ylabel("Unit-RMS Amplitude")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend(fontsize=7.5, loc="upper right")

    fig.suptitle("Figure 3: Real F3 Independent Four-Well Blind LOWO & F02-1 Direct Reflectivity Validation", fontsize=12.0, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_f3_wells_and_f021_validation.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- FIG 4: Pure-Noise Falsification & Frequency-Dependent Reconstruction Error ---
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.9), dpi=200)
    fig.patch.set_facecolor("white")

    nf_c = df_noise[df_noise["noise_type"] == "F3_Colored_Noise"].set_index("exp_id").loc[df_master["exp_id"]]
    axes[0].bar(xp - 0.18, nf_c["R_rms_shallow"], width=0.35, color="#3b82f6", label="Shallow (200-600 ms, Stat.)")
    axes[0].bar(xp + 0.18, nf_c["R_rms_deep"], width=0.35, color="#dc2626", label="Deep (1300-1640 ms, Q-comp)")
    axes[0].axhline(1.0, color="#111111", ls="--", lw=1.0, label="Input Noise RMS = 1.0")
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels(df_master["exp_id"], rotation=35, ha="right", fontsize=7.6)
    axes[0].set_title("A. Pure F3-Colored Noise: Output R_est RMS", fontsize=10.2, fontweight="bold")
    axes[0].set_ylabel("Output R_est RMS (lower = safer)")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend(fontsize=7.5, loc="upper left")

    axes[1].bar(xp, nf_c["R_spikes_gt1p5_per_tr"], color=[col_map[grp_lookup[i]] for i in df_master["exp_id"]])
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(df_master["exp_id"], rotation=35, ha="right", fontsize=7.6)
    axes[1].set_title("B. Pure-Noise Artificial Spikes (|R| > 1.5 per trace)", fontsize=10.2, fontweight="bold")
    axes[1].set_ylabel("Spikes > 1.5 RMS per Trace")
    axes[1].grid(True, axis="y", alpha=0.25)

    # Panel C: Frequency-dependent reconstruction NRMSE on IL 362 Full Interior for representative configs
    fb_bands = ["0-12 Hz", "12-35 Hz", "35-60 Hz", "60-85 Hz"]
    xf = np.arange(len(fb_bands))
    for eid, col, ls in [
        ("C0_BASE", "#0f172a", "-"),
        ("M1_MOD_LO", "#059669", "--"),
        ("L2_MID", "#1d4ed8", "-."),
        ("M3_MOD_HI", "#dc2626", ":"),
        ("P3_MOD_LP10", "#d97706", "-"),
    ]:
        sub_fb = df_f3_fb[(df_f3_fb["exp_id"] == eid) & (df_f3_fb["zone"] == "Full_200_1640")].set_index("band_hz").loc[fb_bands]
        axes[2].plot(xf, sub_fb["band_nrmse"].values, color=col, ls=ls, marker="o", lw=1.7, label=eid)
    axes[2].set_xticks(xf)
    axes[2].set_xticklabels(fb_bands, fontsize=8.5)
    axes[2].set_ylim(0.08, 0.56)
    axes[2].set_title("C. F3 IL 362 Frequency-Dependent Recon. NRMSE", fontsize=10.2, fontweight="bold")
    axes[2].set_ylabel("Band NRMSE (lower = closer fit)")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend(fontsize=7.8, loc="upper center")

    fig.suptitle("Figure 4: Pure-Noise Falsification & Frequency-Dependent Forward Reconstruction Audit (E4-OneSided)", fontsize=12.0, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_noise_falsification_and_recon_spectrum.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- FIG 5: Depth-Dependent Sparsity Behaviour & F3 Clinoform Visual Comparison ---
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2), dpi=200)
    fig.patch.set_facecolor("white")
    z_order = ["Shallow_200_600", "UpperMid_600_1000", "LowerMid_1000_1300", "Deep_1300_1640"]
    z_short = ["Shallow\n200-600", "Up-Mid\n600-1000", "Lo-Mid\n1000-1300", "Deep\n1300-1640"]
    xz = np.arange(4)

    for eid, col, mk in [
        ("C0_BASE", "#0f172a", "o"),
        ("M1_MOD_LO", "#059669", "^"),
        ("L2_MID", "#1d4ed8", "s"),
        ("M3_MOD_HI", "#dc2626", "D"),
        ("P2_L1_LP20", "#7c3aed", "v"),
        ("P3_MOD_LP10", "#d97706", "x"),
    ]:
        sub_z = df_f3[(df_f3["exp_id"] == eid) & (df_f3["zone"].isin(z_order))].set_index("zone").loc[z_order]
        axes[0, 0].plot(xz, sub_z["R_hoyer"].values, color=col, marker=mk, lw=1.6, label=eid)
        axes[0, 1].plot(xz, sub_z["R_acf_fwhm_ms"].values, color=col, marker=mk, lw=1.6, label=eid)
        axes[0, 2].plot(xz, sub_z["rec_nrmse"].values, color=col, marker=mk, lw=1.6, label=eid)

    for j_a, (ttl, ylbl) in enumerate(
        [
            ("A. Depth-Dependent Hoyer Sparsity (E4-1S)", "Hoyer Sparsity"),
            ("B. Depth-Dependent Reflectivity ACF FWHM", "ACF FWHM (ms, narrower=sharper)"),
            ("C. Depth-Dependent Forward Recon. NRMSE", "Reconstruction NRMSE"),
        ]
    ):
        axes[0, j_a].set_xticks(xz)
        axes[0, j_a].set_xticklabels(z_short, fontsize=8.2)
        axes[0, j_a].set_title(ttl, fontsize=10.0, fontweight="bold")
        axes[0, j_a].set_ylabel(ylbl)
        axes[0, j_a].grid(True, alpha=0.25)
        axes[0, j_a].legend(fontsize=7.2, loc="best")

    ext_fc = [xl_f3[f3_cx][0], xl_f3[f3_cx][-1], t2_f3[f3_ct][-1], t2_f3[f3_ct][0]]
    for j_p, (eid, ttl) in enumerate(
        [
            ("C0_BASE", "D. F3 Clinoform R_est: C0_BASE (Baseline)"),
            ("L2_MID", "E. F3 Clinoform R_est: L2_MID (L1=0.15, lp=0.35)"),
            ("M3_MOD_HI", "F. F3 Clinoform R_est: M3_MOD_HI (Mod-Cauchy=0.30)"),
        ]
    ):
        im_f = axes[1, j_p].imshow(f3_clino_crops[eid], cmap="RdBu_r", vmin=-2.6, vmax=2.6, aspect="auto", extent=ext_fc)
        axes[1, j_p].set_title(ttl, fontsize=9.8, fontweight="bold")
        axes[1, j_p].set_xlabel("Crossline")
        axes[1, j_p].set_ylabel("TWT (ms)")

    fig.suptitle("Figure 5: E4-OneSided Depth-Stratified Sparsity/Resolution Behaviour & F3 Clinoform Reflectivity", fontsize=12.0, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.05, right=0.915, top=0.91, bottom=0.07, wspace=0.22, hspace=0.32)
    cax5 = fig.add_axes([0.93, 0.08, 0.014, 0.36])
    fig.colorbar(im_f, cax=cax5, label="R_est (RMS units)")
    fig.savefig(FIG_DIR / "fig5_f3_il362_depth_behaviour_and_sections.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # =========================================================================
    # Post-Run Integrity Check & Manifest
    # =========================================================================
    ok_post, _ = verify_protected_files_sha256(prot_manifest, ROOT)
    assert ok_post == n_prot, f"Post-run SHA-256 mismatch: {ok_post}/{n_prot}"

    repro = {
        "study": "Controlled_Sparsity_and_Prior_Recalibration_E4_OneSided",
        "elapsed_s": round(time.time() - t_all, 1),
        "protected_sha256_pre": f"{ok_pre}/{n_prot}",
        "protected_sha256_post": f"{ok_post}/{n_prot}",
        "parity_C0_BASE_marmousi2_max_abs_diff": mb_parity_max,
        "parity_C0_BASE_f3_il362_max_abs_diff": f3_parity_max,
        "seed": SOLVER_INVARIANTS["seed"],
        "env": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
    }
    (VAL_DIR / "reproducibility_manifest.json").write_text(json.dumps(repro, indent=2))

    print("\n=== MASTER DECISION SCORECARD (TABLE 7) ===")
    cols_show = [
        "exp_id", "M_refl_corr", "M_deep_refl_corr", "M_refl_mae_dim", "M_str_amp_rat",
        "M_wk_amp_ret", "M_wk_erased_pct", "M_FP_per_tr", "F021_r_bl", "F3_4W_TDRB_R_bl",
        "F3_rec_nrmse", "F3_R_hoyer", "F3_R_fwhm_ms", "Noise_R_rms", "gates_passed_of_5",
    ]
    print(df_master[cols_show].to_string(index=False))
    print(f"\n[DONE] Protected SHA-256 post-check: {ok_post}/{n_prot} intact | Elapsed: {repro['elapsed_s']}s")


if __name__ == "__main__":
    main()
