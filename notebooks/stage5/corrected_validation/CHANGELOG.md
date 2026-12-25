# Implementation Change Log — Stage 5 (v1 → v2)

*Date: 2026-12-12 | Original Implementation (preserved unmodified): `notebooks/stage5/scripts/physics_guided_model.py` | Corrected Implementation: `notebooks/stage5/corrected_validation/scripts/physics_guided_model_v2.py`*

---

## Preservation Guarantee

No existing checkpoints, raw seismic files, Stage 5 v1 outputs, or previous validation files were modified. All 11 tracked protected assets (`unet_4c_best.pt`, `unet_4b_best_signed.pt`, `unet_synthetic_best.pt`, original `physics_guided_model.py`, Stage 5 v1 manifests/arrays, and previous validation manifests/reports) are SHA-256 locked before and after execution (`protected_files_sha256_before.json` → `corrected_validation_manifest.json`).

---

## Change 1 — Mathematically Consistent Boundary Regularization (Task 1)

### Root Cause in `physics_guided_model.py` (v1, lines 351–362)
```python
sl = slice(c, S_t.shape[-1] - c)   # c = 30 (60 ms)
l_data   = torch.mean((S_rec_t[..., sl] - S_t[..., sl]) ** 2)
l_prior  = torch.mean((R[..., sl] - Rp_t[..., sl]) ** 2)        # BUG: collar unregularized!
l_sparse = torch.mean((sigma_s**2) * torch.log1p((R[..., sl] / sigma_s) ** 2))  # BUG!
l_tvx    = torch.mean(torch.sqrt((R[1:, :, sl] - R[:-1, :, sl]) ** 2 + eps_tv)) # BUG!
```
- **Why `sl` existed:** `F.conv1d(R, k_flip, padding=c)` zero-pads `R` outside `[0, nt-1]`, so `S_rec_t` is convolution-truncated inside `[0, c)` and `[nt-c, nt)`.
- **Why it broke:** Because `S_rec_t[..., c]` reads `R[..., 0:2c+1]`, samples `R[:c]` and `R[-c:]` still received data-fidelity gradients from `l_data` while receiving **zero** regularization gradients from `l_prior`, `l_sparse`, or `l_tvx`, inflating top-60 ms `R_est` RMS to `1.864` (`6.66×` the 4C prior) and creating `4.86` RMS artificial edge ringing in F3's muted water column.

### Fix in `physics_guided_model_v2.py` (`_build_boundary_weights`, `run_physics_guided_scenario_v2`)
1. **Smooth C¹ cosine-tapered data weight `w_data(t)` with trace-length-invariant scaling (`1 / (nx * nt)`):** Zero inside the truncated convolution collars `[0, c)` and `[nt-c, nt)`, ramping smoothly `0 → 1` over `16` samples (`32 ms`) at `[c, c+16)` and `[nt-c-16, nt-c)`. Crucially, dividing **all** loss terms (`l_data`, `l_prior`, `l_sparse`, `l_tvx`, `l_tvt`) by the identical per-sample denominator `nx * nt` guarantees that the interior Euler–Lagrange ratio (`lam_data : lam_prior : lam_sparse : lam_tvx`) is **100% invariant to trace length** across short `nt = 256` synthetic/noise tests and full `nt = 923` F3 sections (preventing the `nt / w_data_sum = 1.42×` data-weight inflation that occurs if `l_data` is normalized by `w_data_sum`).
2. **Full-domain prior, Cauchy sparsity, and lateral TV (`0 .. nt-1`):** All three structural/sparsity priors now regularize every sample including both 60 ms boundary collars.
3. **Boundary-localized temporal TV (`full_reg_tapered_edge_tvt`, `lam_tvt = 0.25`):** Smooth weight `w_edge_tvt(t) = 1 - 0.5*(w_data[t] + w_data[t+1])` normalized by `nx * nt` applies gentle temporal smoothness strictly across the boundary collars and decays smoothly to `0.0` in the interior, eliminating edge step kinks and artificial edge reflectors with **zero interior thin-bed smearing** (unlike global temporal TV, which slightly blurs `12 ms` thin beds).

---

## Change 2 — Amplitude Clipping Remediation (Task 2)

### Root Cause in `physics_guided_model.py` (v1, line 181)
```python
s_norm = np.clip(s2 / rms_scale, -clip_norm, clip_norm).astype(np.float32)  # clip_norm = 5.0
```
- Hard-clipped `0.06%–0.33%` of F3 samples across the four well inlines (`max |S/RMS| = 9.46–10.51`), irreversibly flat-topping extreme bright spots and introducing `0.21–0.24` bright-spot NRMSE.

### Fix in `physics_guided_model_v2.py` (`apply_amplitude_clip`, `invert_amplitude_clip`, `load_f3_inline_v2`)
- Implemented three selectable amplitude conditioning modes: `hard_clip_5`, `no_clip`, and `soft_clip` (C¹ linear-core identity for `|x| <= 4.5` with analytically invertible `tanh` shoulder toward `±8.0`).
- **Selected `no_clip` for F3 Stage 5 v2** based on pooled 4-inline ablation: `0` NaN/Inf, identical optimization gradient norms (`0.0013–0.0015`), exact `0.0` inverse-normalization error, bright-spot amplitude ratio improved `0.858 → 0.994` (`S1`) / `0.831 → 0.971` (`S2`), and bright-spot NRMSE cut `39–60%`.

---

## Change 3 — Uncertainty-Aware Dual-Output Retention (Task 3)

### Addition in `physics_guided_model_v2.py` (`compute_reflectivity_uncertainty_and_mask`)
- Every IL 362 scenario now writes all four distinct physical products under `notebooks/stage5/corrected_validation/outputs/`:
  - `S_enh` (and `S_enh_geological`): band-limited enhanced seismic (`6–12–78–96 Hz`, final seismic resolution).
  - `R_est`: inverted broadband reflectivity (explicitly labelled NOT equivalent to final seismic resolution).
  - `R_uncertainty`: `sqrt(sigma_wavelet^2 + sigma_residual^2)` combining 6-scenario reversed-wavelet epistemic SD with local `30 ms × 5-trace` forward-residual RMS.
  - `R_mask` (boolean) & `R_confidence` (`[0, 1]`): high-confidence interpretation mask requiring interior time (`200–1640 ms`), `|R_est|/R_uncertainty >= 1.5`, `>= 5/6` wavelet sign agreement, and local forward `NRMSE <= 0.70`.
