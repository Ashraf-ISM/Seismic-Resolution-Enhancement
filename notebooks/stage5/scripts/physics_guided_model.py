"""Stage 5: Frozen Stage 4C U-Net loader, F3 inline preprocessing, and physics-guided reflectivity solver.

Clearly separates two distinct computational stages:
  1. Frozen pretrained Stage 4C inference (``unet_4c_best.pt``, 483,153 params, NEVER modified or retrained).
     Provides the structural reflectivity prior ``R_prior^(k) = f_{4C}(p_k * S_obs)`` using identical
     weights, normalization, tiling, and blending across all 7 scenarios.
  2. Scenario-specific physics-guided variational optimization of the reflectivity field ``R``:
       J_k(R) = lam_data   * ||W_k * R - S_obs||_2^2                 (1. Data consistency & 4. Forward model)
              + lam_prior  * ||R - alpha_4c * R_prior^(k)||_2^2      (Pretrained 4C structural/amplitude anchor)
              + lam_sparse * mean(sigma_s^2 * log(1 + (R/sigma_s)^2))(2. Cauchy sparsity; preserves large peaks)
              + lam_tvx    * mean(sqrt((d_x R)^2 + eps_tv))          (3 & 6. Anisotropic lateral TV continuity)
     followed by fixed, scenario-independent zero-phase broadband synthesis
     ``S_enh^(k) = (p_k * W_target) * R^(k)`` where ``W_target`` (Ormsby 6-12-78-96 Hz, strictly < 125 Hz
     original Nyquist) and ``W_k`` share identical unit passband gain over 15-55 Hz (5. Amplitude preservation,
     no per-scenario AGC).
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import segyio
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import fftconvolve, resample_poly


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# Exact Stage 4 / 4B / 4C UNetSmall architecture (483,153 parameters)
# =============================================================================
def _group_count(channels: int) -> int:
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(_group_count(out_ch), out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(_group_count(out_ch), out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetSmall(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1, base: int = 16):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base * 4, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)
        self.out = nn.Conv2d(base, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)


def load_4c_checkpoint(ckpt_path: Path, expected_sha256: str | None = None) -> tuple[UNetSmall, dict]:
    """Strictly load frozen Stage 4C checkpoint and return ``(model, inspection_report)``."""
    assert ckpt_path.exists(), f"Checkpoint not found: {ckpt_path}"
    sha = sha256_file(ckpt_path)
    if expected_sha256 is not None:
        assert sha == expected_sha256, f"Checkpoint SHA-256 mismatch: {sha} != {expected_sha256}"

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    in_ch = int(ck.get("input_channels", 1))
    out_ch = int(ck.get("output_channels", 1))
    base = int(ck.get("base_channels", 16))
    model = UNetSmall(in_channels=in_ch, out_channels=out_ch, base=base)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 483153, f"Expected 483,153 parameters, got {n_params}"

    # Verify forward shape on a dummy 128x128 patch
    with torch.no_grad():
        dummy = torch.zeros(1, in_ch, 128, 128, dtype=torch.float32)
        out_dummy = model(dummy)
        assert tuple(out_dummy.shape) == (1, out_ch, 128, 128)

    report = {
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha,
        "architecture": "UNetSmall",
        "input_channels": in_ch,
        "output_channels": out_ch,
        "base_channels": base,
        "n_parameters": int(n_params),
        "n_state_tensors": len(ck["model_state_dict"]),
        "epoch": int(ck.get("epoch", -1)),
        "selection": ck.get("selection", {}),
        "normalization": ck.get("normalization", {}),
        "training_config": ck.get("training_config", {}),
        "generator": ck.get("generator", {}),
        "weights_frozen": True,
        "polarity_trained_on": "normal (positive-peak zero/small-phase Ormsby wavelet in seismic_synth.py)",
    }
    return model, report


# =============================================================================
# F3 SEG-Y inline extraction & exact Stage 4C preprocessing
# =============================================================================
def load_f3_inline(
    segy_path: Path,
    inline_num: int,
    clip_norm: float = 5.0,
    il362_npz_path: Path | None = None,
) -> dict:
    """Extract a complete F3 inline at native 4 ms, upsample to 2 ms (padtype='line'),
    and normalize by ONE global inline RMS scale (exact Stage 4C rule, no per-patch/trace scaling).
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
            assert len(idx) > 0, f"Inline {inline_num} not found in SEG-Y"
            order = np.argsort(xl_hdr[idx])
            idx = idx[order]
            xl = xl_hdr[idx].astype(np.int64)
            assert np.all(np.diff(xl) == 1), f"Inline {inline_num} has crossline gaps!"
            s4 = np.stack([np.asarray(f.trace[int(i)], dtype=np.float64) for i in idx], axis=1)
        valid_tr = np.all(np.isfinite(s4), axis=0) & (np.std(s4, axis=0) > 0)
        # Polyphase band-limited upsampling 4 ms -> 2 ms, exact alignment with t4[0]=4.0 ms
        nt2 = 2 * len(t4) - 1
        s2 = resample_poly(s4, up=2, down=1, axis=0, padtype="line")[:nt2]
        t2 = t4[0] + np.arange(nt2, dtype=np.float64) * 2.0

    assert np.allclose(t2[::2], t4), "2 ms grid does not align exactly with native 4 ms samples!"
    rms_scale = float(np.sqrt(np.mean(s2[:, valid_tr] ** 2)))
    s_norm = np.clip(s2 / rms_scale, -clip_norm, clip_norm).astype(np.float32)

    return {
        "inline": int(inline_num),
        "times_4ms_ms": t4,
        "times_2ms_ms": t2,
        "crosslines": xl,
        "valid_trace_mask": valid_tr,
        "seismic_4ms_raw": s4.astype(np.float32),
        "seismic_2ms_raw": s2.astype(np.float32),
        "rms_scale": rms_scale,
        "clip_norm": float(clip_norm),
        "frac_clipped": float(np.mean(np.abs(s2 / rms_scale) > clip_norm)),
        "seismic_2ms_norm": s_norm,
    }


# =============================================================================
# Exact Stage 4C tiled inference (128x128, stride 64, Hann floor 0.05)
# =============================================================================
def _tile_origins(n: int, patch: int, stride: int) -> list[int]:
    o = list(range(0, n - patch + 1, stride))
    if not o or o[-1] != n - patch:
        o.append(n - patch)
    return o


@torch.no_grad()
def tiled_inference_4c(
    model: UNetSmall,
    sec_norm: np.ndarray,
    patch_size: int = 128,
    stride: int = 64,
    hann_floor: float = 0.05,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Run frozen 4C tiled inference with weighted Hann overlap blending."""
    model.eval()
    nt, nx = sec_norm.shape
    to = _tile_origins(nt, patch_size, stride)
    xo = _tile_origins(nx, patch_size, stride)
    coords = [(a, b) for a in to for b in xo]
    patches = np.stack([sec_norm[a : a + patch_size, b : b + patch_size] for a, b in coords]).astype(np.float32)

    preds = []
    for i in range(0, len(patches), batch_size):
        xb = torch.from_numpy(patches[i : i + batch_size, None])
        preds.append(model(xb)[:, 0].numpy())
    pr = np.concatenate(preds, axis=0)

    w1 = np.maximum(np.hanning(patch_size), hann_floor)
    w2d = np.outer(w1, w1)
    acc = np.zeros((nt, nx), dtype=np.float64)
    wsum = np.zeros((nt, nx), dtype=np.float64)
    for q, (a, b) in zip(pr, coords):
        acc[a : a + patch_size, b : b + patch_size] += q * w2d
        wsum[a : a + patch_size, b : b + patch_size] += w2d
    assert np.all(wsum > 0), "Zero-weight region detected in tiled blending!"
    return (acc / wsum).astype(np.float32), wsum.astype(np.float32)


# =============================================================================
# Baseline 4C & Stage 5 Physics-Guided Variational Solver
# =============================================================================
def forward_convolve_np(R: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact same-length vertical convolution along time (axis 0)."""
    return fftconvolve(np.asarray(R, dtype=np.float64), np.asarray(w, dtype=np.float64)[:, None], mode="same", axes=0).astype(np.float32)


def compute_baseline_4c(
    model: UNetSmall,
    S_obs: np.ndarray,
    w_target_pos: np.ndarray,
    w_stat_pos_op: np.ndarray,
    inf_cfg: dict,
    interior_slice: slice = slice(100, 820),
) -> dict:
    """Compute frozen Stage 4C baseline WITHOUT physics-guided optimization.

    Returns both raw reflectivity ``R_4c_raw`` (normal-polarity 4C units),
    fixed-scale ``alpha_4c``, baseline broadband seismic ``S_enh_baseline``,
    and forward reconstruction ``S_rec_baseline`` under the positive statistical wavelet.
    """
    t0 = time.time()
    R_pos, weight_map = tiled_inference_4c(
        model,
        S_obs,
        patch_size=int(inf_cfg["patch_size"]),
        stride=int(inf_cfg["stride"]),
        hann_floor=float(inf_cfg["hann_floor"]),
        batch_size=int(inf_cfg["batch_size"]),
    )
    R_neg, _ = tiled_inference_4c(
        model,
        -S_obs,
        patch_size=int(inf_cfg["patch_size"]),
        stride=int(inf_cfg["stride"]),
        hann_floor=float(inf_cfg["hann_floor"]),
        batch_size=int(inf_cfg["batch_size"]),
    )
    antisym_corr = float(np.corrcoef(R_neg.ravel(), (-R_pos).ravel())[0, 1])

    # Single fixed global calibration factor mapping 4C reflectivity units to passband-unity
    # seismic units (computed ONCE from Baseline 4C on interior samples; held IDENTICAL for all 7 scenarios!)
    S_4c_unscaled = forward_convolve_np(R_pos, w_target_pos)
    alpha_4c = float(
        np.sqrt(np.mean(S_obs[interior_slice] ** 2))
        / (np.sqrt(np.mean(S_4c_unscaled[interior_slice] ** 2)) + 1e-12)
    )
    R_4c_scaled = (R_pos * alpha_4c).astype(np.float32)
    S_enh_4c = (S_4c_unscaled * alpha_4c).astype(np.float32)
    S_rec_4c = forward_convolve_np(R_4c_scaled, w_stat_pos_op)

    return {
        "R_pos_raw": R_pos,
        "R_neg_raw": R_neg,
        "R_4c_scaled": R_4c_scaled,
        "alpha_4c": alpha_4c,
        "S_enh": S_enh_4c,
        "S_rec": S_rec_4c,
        "S_diff": (S_enh_4c - S_obs).astype(np.float32),
        "weight_map": weight_map,
        "antisymmetry_corr": antisym_corr,
        "elapsed_s": round(time.time() - t0, 2),
    }


def run_physics_guided_scenario(
    S_obs: np.ndarray,
    R_prior_raw: np.ndarray,
    alpha_4c: float,
    w_op_passband: np.ndarray,
    polarity_sign: int,
    w_target_pos: np.ndarray,
    solver_cfg: dict,
    seed: int = 42,
) -> dict:
    """Solve the physics-guided variational reflectivity objective for one wavelet scenario.

    Physical terms:
      - Data consistency:    ||W_op * R - S_obs||_2^2  (exact flipped F.conv1d matching fftconvolve)
      - Pretrained 4C prior: ||R - alpha_4c * R_prior||_2^2
      - Cauchy sparsity:     sigma_s^2 * log(1 + (R / sigma_s)^2)  (suppresses small noise/sidelobes, preserves major peaks)
      - Anisotropic lat TV:  sqrt((R[:, x+1] - R[:, x])^2 + eps_tv) (enforces lateral geological continuity without vertical smearing)

    Enhanced seismic is synthesized with the fixed zero-phase broadband target wavelet
    ``(polarity_sign * W_target) * R`` so all scenarios share an identical seismic display
    convention and passband amplitude scale (no per-scenario AGC).
    """
    torch.manual_seed(seed)
    t0 = time.time()

    c = len(w_op_passband) // 2
    # PyTorch F.conv1d performs cross-correlation -> MUST flip kernel for true convolution!
    k_flip = torch.from_numpy(w_op_passband[::-1].copy().astype(np.float32)).view(1, 1, -1)

    S_t = torch.from_numpy(S_obs.T.copy().astype(np.float32)).unsqueeze(1)              # (nx, 1, nt)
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

    opt = torch.optim.Adam([R], lr=lr)
    sl = slice(c, S_t.shape[-1] - c)

    history = []
    for it in range(1, n_iters + 1):
        opt.zero_grad(set_to_none=True)
        S_rec_t = F.conv1d(R, k_flip, padding=c)
        l_data = torch.mean((S_rec_t[..., sl] - S_t[..., sl]) ** 2)
        l_prior = torch.mean((R[..., sl] - Rp_t[..., sl]) ** 2)
        l_sparse = torch.mean((sigma_s**2) * torch.log1p((R[..., sl] / sigma_s) ** 2))
        diff_x = R[1:, :, sl] - R[:-1, :, sl]
        l_tvx = torch.mean(torch.sqrt(diff_x**2 + eps_tv))
        loss = lam_data * l_data + lam_prior * l_prior + lam_sparse * l_sparse + lam_tvx * l_tvx
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite physics-guided loss at iter {it}")
        loss.backward()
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
                }
            )

    R_est = R.detach()[:, 0, :].T.numpy().astype(np.float32)

    # Verify PyTorch conv parity against scipy fftconvolve on first 5 traces
    with torch.no_grad():
        s_rec_chk = F.conv1d(R.detach()[:5], k_flip, padding=c)[:, 0, :].T.numpy()
    S_rec = forward_convolve_np(R_est, w_op_passband)
    conv_parity_err = float(np.max(np.abs(s_rec_chk - S_rec[:, :5])))
    assert conv_parity_err < 1e-3, f"PyTorch vs SciPy convolution mismatch: {conv_parity_err}"

    # Synthesize enhanced broadband seismic in consistent F3 display convention (polarity_sign * W_target)
    # AND geological-sign broadband synthetic (+W_target * R_est, positive AI jump -> peak) for direct well comparison!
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
        "loss_history": history,
        "elapsed_s": round(time.time() - t0, 2),
    }
