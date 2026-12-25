# Stage 1 Technical Audit: Existing Wavelet Implementation and Stationarity Diagnosis (F3 North Sea Project)

**Project:** Self-Supervised Physics-Guided Seismic Resolution Enhancement  
**Audit Scope:** Strictly read-only inspection of the existing wavelet estimation, convolution, inversion, and validation implementation (`Stage 4E`, `Stage 5 v1/v2`, and `Stage 6`), accompanied by quantitative depth-stratified numerical and physical validation on real F3 seismic and well data.  
**Preservation Verification:** Zero production scripts, configurations, checkpoints, or validated outputs were modified. All **20/20 protected project files** remain SHA-256 verified byte-for-byte unmodified (`notebooks/audit/wavelet_stationarity/tables/stage1_audit_summary.json`).  
**Reproducible Audit Script & Outputs:** [run_stage1_stationarity_audit.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/wavelet_stationarity/run_stage1_stationarity_audit.py), tables in `notebooks/audit/wavelet_stationarity/tables/`, and 5 publication-quality 300-DPI diagnostic figures in `notebooks/audit/wavelet_stationarity/figures/`.

---

## Executive Summary and Stage 1 Verdict

1. **Implementation Reality (100% Globally Stationary):** Source-code inspection proves that the active Stage 5 v2 / Stage 6 physics-guided inversion applies **one single, globally fixed, time-invariant and space-invariant 1D wavelet kernel** (`L = 61` samples = `120 ms` at `Δt = 2 ms`, extracted once from the `600–1300 ms` window) identically at **every TWT sample**, **every crossline**, and **every inline** across the 3D F3 survey. Neither intrinsic attenuation ($Q$-absorption), depth-dependent bandwidth loss, nor lateral wavelet variation is modeled.
2. **Amplitude-Spectrum Non-Stationarity Is Strongly Evidenced Across F3:** Across all four survey-wide well inlines (`IL 244, 362, 442, 722`), the observed seismic spectral centroid remains roughly stable across `200–1000 ms` (`48.11 → 46.20 Hz`) but drops sharply below `~1050 ms` to **`40.19 Hz`** (`1000–1300 ms`) and **`32.48 Hz`** (`1300–1640 ms`)—a **`-15.63 Hz` (`-32.5%`) reduction**. On `IL 362`, `60–95 Hz` power collapses **`5×`** (`30.5%` at `925 ms` → `5.7%` at `1525 ms`). Crucially, well-log reflectivity in `F03-2` and `F03-4` stays strongly blue (`88–90 Hz`) in `1300–1600 ms`, ruling out reflectivity softening as the sole cause. Log-spectral-ratio fitting yields clean exponential high-frequency attenuation (**apparent $Q_{\text{eff}} \approx 70.4$ on `IL 362`, $R^2 = 0.902$; $Q_{\text{eff}} \approx 107.4$ across 4 inlines, $R^2 = 0.906$**). Strong lateral non-stationarity also appears on northern `IL 722` (`~10–14 Hz` lower centroid even at shallow/mid depths).
3. **Structured Coherent Signal Remains in Stationary Residuals—From Two Distinct Causes:**
   - **PG-Well (`S1`):** Leaves high, laterally coherent residuals across all depths (`res_lat_corr = 0.54–0.81`, NRMSE `0.354` Shallow, `0.295` Upper-Mid, `0.266` Deep) primarily because its global 4-well LSQ wavelet carries a deep **`~50 Hz` spectral notch** and steep `>65 Hz` roll-off that fails to match F3's coherent `50–80 Hz` energy in `200–1000 ms`.
   - **PG-Stat (`S2`):** Fits coherent shallow reflections almost completely (`res_lat_corr = 0.021` in `200–600 ms`, where elevated NRMSE `0.177` is incoherent random noise), achieves minimum NRMSE (`0.121–0.123`) inside its `600–1300 ms` extraction window, and then shows **rising coherent mismatch in the deep attenuated zone (`1300–1640 ms`)**: NRMSE climbs to `0.149` (peaking `0.158` at `1375 ms`), residual lateral coherence rises monotonically to **`0.524`** (`0.618` at `1600 ms`), and the residual spectral peak drops from **`77.2 Hz` → `6.8 Hz`**.
4. **Phase Non-Stationarity Is NOT Independently Identifiable From Seismic Alone:** Seismic-only kurtosis phase estimates show severe spatial variance (`±19°` to `±69°` block SD across depth). Residual Hilbert quadrature phase-mismatch stays near `0°` (`-1.7°` to `+0.8°`) for `S1/S2` because free reflectivity absorbs small phase errors. Depth-split well ties stay near `0°` (`-5°` and `-10°`) across `600–1300 ms` under OpendTect TDR, while apparent deep (`1300–1600 ms`) phase drift (`+75°`) is heavily confounded with **`8–12 ms` deep TDR timing error** (`F02-1` tie jumps `0.169 → 0.667` with a `-8 ms` pure time shift).
5. **Window-Length Warning (`200 ms` Is Under-Sampled for `124 ms` Wavelets):** Systematic testing across `100–700 ms` proves that a `200 ms` window is only `1.6×` the `124 ms` wavelet length, forcibly truncating ACF lags (`96 ms < 124 ms`), degrading Rayleigh resolution to `5.1 Hz`, and artificially broadening `-6 dB` bandwidth. The empirical bias–variance sweet spot for `124 ms` ACF extraction on F3 is **`300–450 ms`** (or `200–250 ms` *only* if paired with shorter wavelet support $L_w \le 80\,\text{ms}$ and strong vertical smoothness regularization).
6. **Stage 1 Recommendation:** **Proceed to Stage 2 research investigation** focusing on **smoothly time-varying / $Q$-regularized amplitude-spectrum wavelets (and causal minimum-phase/constant-$Q$ dispersion tests)**, while explicitly avoiding unconstrained free time-varying phase fitting from seismic alone.

---

## 1.1 Wavelet Estimation Audit

Direct inspection of all wavelet estimation, normalization, phase-rotation, and scenario-loading modules establishes the exact implementation of the existing workflow:

| # | Audit Question | Verified Implementation & Source-Code Evidence |
|---|---|---|
| **1** | **How `PG-Well` (`S1`) is estimated** | Regularized multi-well least-squares (Tikhonov) inversion in [synthetic_well_tie.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/wavelet_calibration/scripts/synthetic_well_tie.py#L166-L204) (`fit_joint_lsq`, `build_lsq_matrices`). Stacks Toeplitz reflectivity convolution rows $X_m$ (windowed-sinc resampled well reflectivity on native `4 ms` grid within checkshot bounds) and unit-RMS observed center traces $y_m$ across all 4 wells (`F02-1, F03-2, F03-4, F06-1`) over **`600–1300 ms`** using OpendTect `.wlt` TDR (`TDR-B`). Solves $(G + \text{reg})\,w = b$ with lag-weighted ridge ($\mu = 0.5$, quadratic edge taper $1 + 4(|k|/h)^2$) and second-difference smoothness ($\gamma = 0.5$, $D_2^T D_2 / 16$). Strictly out-of-well LOWO wavelets (`load_lowo_2ms_wavelets`) fit on 3 wells and test on the held-out 4th. |
| **2** | **How `PG-Stat` (`S2`) is estimated** | Blackman–Tukey autocorrelation-based zero-phase statistical wavelet in [statistical_wavelet.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/wavelet_calibration/scripts/statistical_wavelet.py#L46-L152) (`extract_acf_wavelet`). Extracts `4 × 11 × 11 = 484` traces centered on the 4 wells over **`600–1300 ms`** at `4 ms`, removes trace means, applies a Tukey taper ($\alpha = 0.2$), averages variance-normalized biased autocorrelations, multiplies by a Hann lag window (`max_lag = 41` = `164 ms`), computes $\sqrt{\max(\Re\{\text{rfft}(\text{ACF})\}, 0)}$ (`nfft = 512`), smooths the amplitude spectrum with a `6 Hz` Hanning kernel, performs zero-phase inverse FFT, truncates to `L = 31`, and applies a Tukey edge taper ($\alpha = 0.25$). |
| **3** | **Global vs. local estimation** | **Strictly global.** One single `PG-Well` wavelet and one single `PG-Stat` wavelet are extracted ONCE from the pooled `600–1300 ms` four-well subset and reused unchanged across all TWT samples (`4–1848 ms`), all crosslines (`XL 300–1250`), and all processed inlines (`IL 150–722`). |
| **4** | **Wavelet length and sampling interval** | Extracted at native **`Δt = 4.0 ms`** with **`L = 31` samples (`124 ms`, lags `-60` to `+60 ms`)**. Band-limited polyphase upsampled to **`Δt = 2.0 ms`** via [resample_wavelet_4ms_to_2ms](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/wavelet_calibration/scripts/statistical_wavelet.py#L155-L171) (`pad = L`, `resample_poly(..., up=2, down=1)`), yielding **`L = 61` samples (`120 ms` span, exact zero-lag center at index `30`)**. The synthesis target wavelet `W_target` is an analytical `61`-sample zero-phase Ormsby filter (`6–12–78–96 Hz`, `Δt = 2.0 ms`) in [wavelet_scenarios.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5/scripts/wavelet_scenarios.py#L51-L80). |
| **5** | **Wavelet normalization** | Dual-stage normalization in [wavelet_scenarios.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5/scripts/wavelet_scenarios.py#L38-L48) & [L186-L189](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5/scripts/wavelet_scenarios.py#L186-L189): (i) `w_peak_norm = w / max(|w|)` for reporting/display; (ii) `w_op_passband = scale_passband_unity(w_peak, dt_ms=2.0, band_hz=(15.0, 55.0))` divides the wavelet by its mean amplitude spectrum $|W(f)|$ over **`15–55 Hz`**. `W_target` uses the exact same `15–55 Hz` passband-unity scaling so `S_enh` and `S_obs` remain on one common physical amplitude scale without per-scenario AGC. |
| **6** | **Phase rotation implementation** | Exact constant-phase Hilbert rotation in [seisres/welltie/wavelet.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/seisres/welltie/wavelet.py#L20-L26) (`rotate(w, deg)`): pads `w` with `4*L` zeros on each side to eliminate circular wrap-around, computes analytic signal `hilbert(pad)`, and returns $\Re\{\text{an} \cdot e^{+i\phi}\}$ (`w cos φ − H[w] sin φ`), sliced back to length `L`. Applied in [wavelet_scenarios.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5/scripts/wavelet_scenarios.py#L153-L175) for `S3_m30/p30` and `S4_m30/p30` (`±30°`). |
| **7** | **Polarity correction handling** | Explicit programmatic anti-double-reversal guard in [wavelet_scenarios.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5/scripts/wavelet_scenarios.py#L117-L198): `well_lsq_joint_opendtect_wlt` already carries a negative central peak (`assert w_lsq_raw[30] < -0.9`), whereas `stat_pooled` is saved with a positive central peak (`assert w_stat_raw[30] > +0.9`) and negated (`-w_stat_raw`) for reversed scenarios (`S2, S4`) while left positive (`+w_stat_raw`) for the normal-polarity falsification control (`S5`). Every scenario asserts `w_peak[30] < -0.5` (reversed) or `> +0.5` (normal) and matches `phase_summary()["polarity_reversed"]`. For the frozen normal-polarity U-Net prior, the input is sign-aligned as `p_k * S_obs` (`-S_obs` for reversed scenarios, `+S_obs` for `S5`) in [physics_guided_model_v2.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5/corrected_validation/scripts/physics_guided_model_v2.py#L191-L198) & [process_3d_volume.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_final/scripts/process_3d_volume.py#L118-L137). |
| **8** | **Actual well information vs. statistical assumptions** | **`PG-Well` (`S1, S3`)** uses actual QC'd well logs (`RHOB, DT`, caliper QC on `F02-1` only) + OpendTect `.wlt` TDR (`600–1300 ms`), deconvolving blue reflectivity ($f_{\text{peak}} = 34.4\,\text{Hz}$, $f_{\text{cent}} = 38.1\,\text{Hz}$, $\phi_0 \approx 175^\circ$). **`PG-Stat` (`S2, S4, S5`)** is 100% blind to wells and relies strictly on white-reflectivity, zero-phase, high-SNR, and local-stationarity assumptions ($f_{\text{peak}} = 59.8\,\text{Hz}$, $f_{\text{cent}} = 44.6\,\text{Hz}$, $\phi_0 = 180^\circ/0^\circ$). |
| **9** | **Physical consistency with F3 seismic** | **Partially consistent inside `600–1300 ms`, physically mismatched outside it:** (a) F3 well reflectivity is strongly blue (centroid `65–90 Hz` across all 4 wells), which biases `PG-Stat` too high (`59.8 Hz` peak), yet `PG-Stat` matches shallow/mid seismic amplitude spectra closely (`rec_corr = 0.993` in `600–1300 ms`); (b) `PG-Well` achieves superior independent 4-well LOWO generalization (`r = +0.426`, 4/4 wells `p ≤ 0.021`), but its regularized LSQ amplitude spectrum exhibits a deep **`~50 Hz` notch (`|W| ≈ 0.18`)** and steep `>65 Hz` drop (Figure 2B), leaving strong coherent `50–80 Hz` seismic energy unmodeled in `200–1000 ms`; (c) **neither wavelet matches the attenuated `32.5 Hz` deep zone (`1300–1640 ms`)** or the lower-frequency northern inline `IL 722`. |

---

## 1.2 Stationarity Audit (Direct Source-Code Evidence)

Inspecting the actual forward-modeling and optimization code—rather than configuration descriptions—confirms unambiguously:

> **Exact Classification:** The current inversion assumes **ONE single globally stationary, time-invariant, space-invariant 1D wavelet per scenario for the entire seismic section AND across all 32 processed 3D inlines.**

### Source-Code Evidence
1. **Single Fixed 1D Convolution Kernel Inside Optimization** ([physics_guided_model_v2.py#L287-L316](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5/corrected_validation/scripts/physics_guided_model_v2.py#L287-L316)):
   ```python
   c = len(w_op_passband) // 2                                              # c = 30 (60 ms)
   k_flip = torch.from_numpy(w_op_passband[::-1].copy().astype(np.float32)).view(1, 1, -1)
   ...
   for it in range(1, n_iters + 1):
       opt.zero_grad(set_to_none=True)
       S_rec_t = F.conv1d(R, k_flip, padding=c)                             # Identical kernel for all (t, x)!
   ```
   - `R` has shape `(nx, 1, nt)` (`951 × 1 × 923` on `IL 362`).
   - `k_flip` has shape `(1, 1, 61)`—a **single 1D stationary kernel** broadcast identically across all `951` crosslines and shifted rigidly across all `923` time samples via shift-invariant `F.conv1d`.
   - `k_flip` has `requires_grad=False`: the wavelet is **never updated** during optimization.
2. **Stationary Post-Inversion Reconstruction and Target Synthesis** ([physics_guided_model_v2.py#L375-L380](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5/corrected_validation/scripts/physics_guided_model_v2.py#L375-L380) & [physics_guided_model.py#L245-L247](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5/scripts/physics_guided_model.py#L245-L247)):
   ```python
   S_rec = forward_convolve_np(R_est, w_op_passband)                        # fftconvolve(..., axes=0)
   S_enh_display = forward_convolve_np(R_est, polarity_sign * w_target_pos) # Fixed 6-12-78-96 Hz Ormsby
   ```
3. **Identical Global Wavelet Reused Across Every Inline in 3D Processing** ([process_3d_volume.py#L130-L137](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage6_final/scripts/process_3d_volume.py#L130-L137)):
   - Every inline in the 21-inline cube (`IL 352–372`) and all 12 survey-wide transects (`IL 150–722`) passes the exact same `sc_s1.w_op_passband` and `sc_s2.w_op_passband` objects loaded once at startup from `600–1300 ms`.
4. **Shift-Invariant Pretrained Neural Prior** ([physics_guided_model.py#L66-L90](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/stage5/scripts/physics_guided_model.py#L66-L90)):
   - `UNetSmall` operates on `128 × 128` tiled patches with standard translation-equivariant 2D convolutions and receives no TWT coordinate, depth index, or local wavelet conditioning.

### Five Specific Stationarity Checks
| Physical Assumption Checked | Current Implementation Status |
|---|---|
| Same wavelet applied at every TWT sample? | **YES** — identical 61-sample `k_flip` applied at every sample from `4 ms` to `1848 ms` (weighted to zero only inside the 60 ms top/bottom boundary collar via `w_data(t)`). |
| Wavelet phase constant with time? | **YES** — fixed phase across the entire trace; no dispersion or depth-dependent phase drift. |
| Dominant frequency changes with TWT considered? | **NO** — `W_k` amplitude spectrum is frozen to the `600–1300 ms` average. |
| Attenuation ($Q$) and frequency-dependent absorption modeled? | **NO** — zero anelastic absorption or inverse-$Q$ operator exists in `physics_guided_model_v2.py` or `stage5_config.yaml` / `stage6_config.yaml`. |
| Shallow-vs-deep wavelet variation ignored? | **YES** — shallow (`200–600 ms`), clinoform (`600–1300 ms`), and deep salt (`1300–1640 ms`) intervals are inverted with the identical operator. |

---

## 1.3 Numerical and Physical Validation

All diagnostics below were computed directly on the validated F3 Stage 5 v2 (`IL 362`, all 6 reversed scenarios), Stage 6 4-inline survey-wide transects (`IL 244, 362, 442, 722`), and 4-well calibrated synthetic datasets (`F02-1, F03-2, F03-4, F06-1`).

### 1.3.1 Observed vs. Reconstructed Seismic and Forward-Model Residual Structure

A critical test of wavelet mismatch is **residual lateral coherence**: pure random noise has adjacent-trace correlation $\approx 0$, whereas unmodeled wavelet/attenuation mismatch leaves **laterally continuous geological reflectors** inside the residual $S_{\text{res}} = S_{\text{obs}} - W_k * R_{\text{est}}$.

**Table 1 — Depth-Stratified Forward Reconstruction & Residual Diagnostics on F3 `IL 362`** (`table1_residuals_by_twt_il362.csv`):

| Scenario | TWT Zone | Local NRMSE (↓) | Recon $r$ (↑) | Obs. Lat. $r$ | **Residual Lat. $r$** | Residual 3-Tr Semb. | Obs. $f_{\text{cent}}$ (Hz) | **Res. $f_{\text{cent}}$ / $f_{\text{peak}}$ (Hz)** | Quad. $\hat{\delta\phi}_{\text{res}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **PG-Well (`S1`)** | Shallow (`200–600 ms`) | **0.3535** | 0.9367 | 0.7594 | **0.5384** | 0.6776 | 49.86 | `59.64 / 75.2` | $+0.07^\circ$ |
| **PG-Well (`S1`)** | Upper-Mid (`600–1000 ms`) | 0.2948 | 0.9568 | 0.9286 | **0.8119** | 0.8456 | 50.32 | `60.88 / 76.2` | $+0.02^\circ$ |
| **PG-Well (`S1`)** | Lower-Mid (`1000–1300 ms`) | 0.2593 | 0.9672 | 0.8839 | **0.7180** | 0.7618 | 44.28 | `52.42 / 48.8` | $-1.25^\circ$ |
| **PG-Well (`S1`)** | Deep (`1300–1640 ms`) | 0.2656 | 0.9644 | 0.8375 | **0.7010** | 0.7342 | 32.15 | `42.15 / 49.8` | $-1.31^\circ$ |
| **PG-Stat (`S2`)** | Shallow (`200–600 ms`) | 0.1773 | 0.9844 | 0.7594 | **0.0208** *(noise)* | 0.3541 | 49.86 | `55.40 / 77.2` | $+0.24^\circ$ |
| **PG-Stat (`S2`)** | Upper-Mid (`600–1000 ms`) | **0.1213** | 0.9926 | 0.9286 | 0.4584 | 0.6125 | 50.32 | `57.33 / 77.2` | $+0.44^\circ$ |
| **PG-Stat (`S2`)** | Lower-Mid (`1000–1300 ms`) | 0.1228 | 0.9928 | 0.8839 | 0.4732 | 0.6013 | 44.28 | `46.35 / 76.2` | $+0.27^\circ$ |
| **PG-Stat (`S2`)** | Deep (`1300–1640 ms`) | **0.1492** | 0.9889 | 0.8375 | **0.5237** | 0.6367 | 32.15 | **`38.66 / 6.8`** | $+0.17^\circ$ |
| **`S3_m30` / `S3_p30`** | Deep (`1300–1640 ms`) | `0.304 / 0.323` | `0.953 / 0.947` | 0.8375 | `0.768 / 0.742` | `0.793 / 0.755` | 32.15 | `34.3 / 42.9` | **`+7.21° / -10.37°`** |
| **`S4_m30` / `S4_p30`** | Deep (`1300–1640 ms`) | `0.220 / 0.219` | `0.976 / 0.976` | 0.8375 | `0.729 / 0.723` | `0.767 / 0.763` | 32.15 | `32.0 / 32.7` | **`+8.96° / -8.63°`** |

**Physical Interpretation of Table 1 & Figure 1:**
- **`PG-Well` (`S1`) exhibits a severe spectral-notch mismatch in shallow/mid zones:** Its NRMSE is worst in Shallow (`0.3535`) and Upper-Mid (`0.2948`), where residual lateral correlation reaches **`0.8119`** and residual energy peaks at **`49–76 Hz`**. Inspection of `W_S1` (Figure 2B) reveals why: the 4-well LSQ wavelet has a deep **`~50 Hz` spectral notch** (`|W| ≈ 0.18`) and strong attenuation above `65 Hz`, so it cannot represent F3's coherent `50–80 Hz` shallow/clinoform reflections—pushing structured geology into the residual!
- **`PG-Stat` (`S2`) exposes the classic depth non-stationarity signature:** In Shallow (`200–600 ms`), its residual is virtually pure incoherent noise (`res_lat_corr = 0.0208`, matching low local semblance SNR `1.9–6.8 dB`). Inside its `600–1300 ms` extraction window, NRMSE bottoms out at `0.1213`. Below `1300 ms`, however, **NRMSE rises (`0.121 → 0.149`, peaking `0.158` at `1375 ms`), coherent residual correlation climbs to `0.5237` (`0.618` at `1600 ms`), and the residual peak shifts sharply from `77.2 Hz` down to `6.8 Hz`**, showing that the fixed `60 Hz`-peaked statistical wavelet under-represents deep low-frequency salt-flank energy.

![Residual Structure and Depth NRMSE](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/wavelet_stationarity/figures/fig01_residual_structure_and_depth_nrmse.png)
*Figure 1 ([fig01_residual_structure_and_depth_nrmse.png](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/wavelet_stationarity/figures/fig01_residual_structure_and_depth_nrmse.png)): Observed vs. stationary reconstructed seismic, forward residuals (dashed lines mark the `600–1300 ms` wavelet calibration window), rolling NRMSE profile, and residual adjacent-trace lateral coherence proving substantial unmodeled coherent structure.*

---

### 1.3.2 Amplitude Spectrum Variation with TWT, Spatial Variation, and Apparent $Q$

**Table 2 — Survey-Wide Spectral & Residual Evolution Across All Four Well Inlines** (`table2_residuals_4inlines_by_twt.csv`):

| Inline (Well) | Shallow `200–600` $f_{\text{cent}}$ / `60–95` Share | Upper-Mid `600–1000` $f_{\text{cent}}$ / `60–95` Share | Lower-Mid `1000–1300` $f_{\text{cent}}$ / `60–95` Share | Deep `1300–1640` $f_{\text{cent}}$ / `60–95` Share | S2 NRMSE (Mid → Deep) | S2 Res. Lat. $r$ (Shal → Deep) |
|---|---:|---:|---:|---:|---:|---:|
| **`IL 244` (`F06-1`)** | `50.77 Hz` / `32.1%` | `50.46 Hz` / `29.6%` | `42.39 Hz` / `18.8%` | **`32.92 Hz` / `6.5%`** | `0.128 → 0.143` | `0.072 → 0.595` |
| **`IL 362` (`F02-1`)** | `49.86 Hz` / `29.6%` | `50.32 Hz` / `28.9%` | `44.28 Hz` / `20.5%` | **`32.15 Hz` / `6.3%`** | `0.121 → 0.149` | `0.019 → 0.524` |
| **`IL 442` (`F03-4`)** | `50.98 Hz` / `36.8%` | `47.63 Hz` / `28.2%` | `42.63 Hz` / `19.7%` | **`33.19 Hz` / `9.2%`** | `0.118 → 0.161` | `0.020 → 0.509` |
| **`IL 722` (`F03-2`*)** | **`40.83 Hz` / `15.6%`** | **`36.38 Hz` / `18.2%`** | **`31.44 Hz` / `12.2%`** | **`31.65 Hz` / `13.0%`** | `0.160 → 0.169` | `0.138 → 0.442` |
| **4-Inline Mean** | **`48.11 Hz`** | **`46.20 Hz`** | **`40.19 Hz`** | **`32.48 Hz` (`-15.6 Hz`)** | `0.132 → 0.156` | `0.062 → 0.518` |

**Key Spectral Non-Stationarity Findings (Figure 2 & Table 6):**
1. **Strong, Survey-Wide Vertical Spectral Decay Below `~1050 ms`:** Across all three central/southern inlines (`IL 244, 362, 442`), $f_{\text{cent}}$ drops by **`17.7–17.9 Hz`** from Shallow (`~50–51 Hz`) to Deep (`~32–33 Hz`), while `60–95 Hz` power collapses by **`4×–5×`** (`29–37%` → `6–9%`). On `IL 362`, the rolling centroid (`table3_spectral_evolution_by_twt.csv`) stays flat around `49–51 Hz` from `325 ms` to `1075 ms` and then drops monotonically to **`30.6 Hz` at `1525 ms`** (low-band `10–35 Hz` power rises from `14.5%` to `43.8%`).
2. **Well-Log Reflectivity Control Rules Out Pure Reflectivity Softening:** Checking actual well-log reflectivity spectra (`table6_well_depth_spectral_and_phase_audit.csv`) across depth shows that in `F03-2` and `F03-4`, earth reflectivity actually becomes **more blue** at `1300–1600 ms` (`F03-2`: `77.6 → 88.1 Hz`; `F03-4`: `86.0 → 90.2 Hz`), yet collocated seismic centroid still drops (`F03-4`: `57.3 → 33.6 Hz`). In `F02-1`, reflectivity softens mildly (`78.6 → 65.2 Hz`) while seismic plunges (`50.5 → 34.8 Hz`). Thus, while deep lithology (thick chalk/Zechstein evaporite transitions) contributes strong low-frequency reflections (`6–25 Hz`), **genuine propagation-related high-frequency attenuation is unmistakably active**.
3. **Apparent Log-Spectral-Ratio $Q_{\text{eff}}$ (`15–65 Hz`):** Between Upper-Mid (`800 ms`) and Deep (`1470 ms`, $\Delta t = 0.67\,\text{s}$), the log-amplitude ratio follows a clean linear negative slope: **`Q_eff ≈ 70.4` ($R^2 = 0.902$) on `IL 362`** and **`Q_eff ≈ 107.4` ($R^2 = 0.906$) averaged across all 4 inlines** (Shallow → Deep 4-IL: `Q_eff ≈ 172.1`, $R^2 = 0.725$, reflecting quasi-stationary shallow/mid propagation followed by accelerated attenuation beneath the clinoform base / gas-bearing sands).
4. **Lateral Non-Stationarity (`IL 722`):** Northern inline `IL 722` (`F03-2`) exhibits a `10–14 Hz` lower centroid even at `200–1000 ms` (`40.8 / 36.4 Hz` vs. `~50 Hz` on `IL 244/362/442`), causing `PG-Stat` NRMSE to stay elevated (`0.160–0.178`) throughout `IL 722`.

![Time-Frequency and Attenuation Audit](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/wavelet_stationarity/figures/fig02_time_frequency_and_attenuation_audit.png)
*Figure 2 ([fig02_time_frequency_and_attenuation_audit.png](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/wavelet_stationarity/figures/fig02_time_frequency_and_attenuation_audit.png)): (A) Row-normalized TWT–frequency spectrogram (`IL 362`) with `IL 362` and 4-inline mean centroid tracks. (B) Depth-zone amplitude spectra vs. stationary `PG-Well` (showing its deep `~50 Hz` notch) and `PG-Stat` wavelets. (C) Band energy transfer from `60–95 Hz` to `10–35 Hz` below `1050 ms`. (D) Log-spectral-ratio apparent $Q_{\text{eff}}$ fit.*

---

### 1.3.3 Phase Spectrum and Apparent Constant-Phase Variation with TWT

Three independent diagnostics test whether time-varying phase is reliably observable on F3 (Figure 3, Tables 1, 3, 6):

1. **Seismic-Only Kurtosis Phase vs. TWT (Figure 3A):** Across 10 contiguous crossline blocks on `IL 362`, the fourth-moment kurtosis phase estimate ($\pmod{180^\circ}$) exhibits **huge spatial uncertainty (`block_circ_sd = ±19° to ±69°`, resultant $R = 0.056\text{--}0.69$)** and jumps erratically across depth (`-60°` at `250 ms` → `+21°` at `475 ms` → `-68°` at `700 ms` → `-42°` at `1000 ms` → `-75°` at `1150 ms` → `+29°` at `1600 ms`). Only two narrow intervals (`850–1000 ms` and `1525–1600 ms`) achieve $R > 0.64$, where bright sparse reflectors (MFS4/salt carapace) temporarily boost kurtosis. **Conclusion:** Seismic-only local phase estimation is far too noisy to drive an unconstrained time-varying phase model.
2. **Residual Hilbert Quadrature Phase-Mismatch (Figure 3B):** Projecting observed seismic onto $(S_{\text{rec}}, -\mathcal{H}[S_{\text{rec}}])$ gives tiny residual phase mismatch for `S1` (`-1.69°` to `+0.80°`) and `S2` (`+0.09°` to `+0.46°`) across all TWT. Importantly, this does **not** prove phase is truly stationary—rather, because `R_est` is freely optimized at every pixel, moderate phase errors are absorbed into shifted/asymmetric reflectivity spikes. When a deliberate `±30°` error is imposed (`S3_±30`, `S4_±30`), unabsorbed quadrature leakage spikes to **`±6.5°`–`±10.4°`**, peaking in the Deep zone (`-10.37°` for `S3_p30`, `+8.96°` for `S4_m30`).
3. **Depth-Split Four-Well Phase & Lag Scans (Figure 3C & Table 6):**
   - Under `opendtect_wlt` TDR, **Upper-Mid (`600–950 ms`) and Lower-Mid (`950–1300 ms`) stay closely aligned with `PG-Well (0°)`** (4-well mean peaks at **`-5°`** and **`-10°`**, with `0 ms` optimal lag on `F02-1` Lower-Mid, `F03-2` Lower-Mid, `F03-4` both, and `F06-1` Upper-Mid).
   - In **Deep (`1300–1600 ms`)** (`F06-1` has 0 valid samples since its checkshot ends at `1221 ms`), zero-lag correlation collapses (`r = 0.169` at `F02-1`, `0.046` at `F03-2`, `-0.072` at `F03-4`), shifting the 3-well mean peak to `+75°`. However, testing pure time shifts at fixed `0°` phase reveals optimal lags of **`-8 ms` (`F02-1`: $r$ jumps `0.169 → 0.667`!)**, **`+12 ms` (`F03-2`: `0.046 → 0.212`)**, and **`-12 ms` (`F03-4`: `-0.072 → 0.156`)**. Because $\Delta\phi = 360^\circ f \Delta t$, an `8–12 ms` deep TDR drift at `35 Hz` produces `100°–150°` of spurious apparent phase rotation!

![Phase Variation Diagnostics](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/wavelet_stationarity/figures/fig03_phase_variation_with_twt.png)
*Figure 3 ([fig03_phase_variation_with_twt.png](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/wavelet_stationarity/figures/fig03_phase_variation_with_twt.png)): (A) Seismic-only kurtosis phase vs. TWT showing high spatial block variance. (B) Residual Hilbert quadrature phase-mismatch check. (C) Depth-split well-tie phase scan under OpendTect TDR (`Upper-Mid` and `Lower-Mid` cluster near `0°`; `Deep` shift is confounded by `8–12 ms` TDR lag error).*

---

### 1.3.4 Window-Length Suitability Study (`100–700 ms`): Why `200 ms` Should Not Be Assumed Blindly

Testing 8 window lengths (`100, 150, 200, 250, 300, 400, 500, 700 ms`) across Shallow (`450 ms`), Mid-Clinoform (`950 ms`), and Deep-Salt (`1420 ms`) centers on native `4 ms` `IL 362` traces (10 disjoint crossline blocks of 95 traces each) directly quantifies the bias–variance trade-off (`table4_window_length_tradeoff.csv`, Figure 4):

**Table 3 — Window-Length Trade-Off for Statistical Wavelet Extraction (`L_w = 124 ms` at `Δt = 4 ms`):**

| Window Length | $N$ (`4 ms`) | $T_{\text{win}} / L_w$ | Rayleigh $\Delta f$ | Max ACF Lag (`Truncated?`) | Mid `950 ms` Block SD / Drift | Deep `1420 ms` Block SD / Drift | Mid `-6 dB` BW | Engineering Diagnosis |
|---:|---:|---:|---:|---|---:|---:|---:|---|
| `100 ms` | 26 | `0.81×` | `10.0 Hz` | `48 ms` (**YES**) | `3.07 / 0.40 Hz` | `3.53 / 0.16 Hz` | `65.4 Hz` *(smeared)* | **Invalid** — shorter than wavelet |
| `150 ms` | 38 | `1.19×` | `6.8 Hz` | `72 ms` (**YES**) | `2.86 / 1.44 Hz` | `3.18 / 0.59 Hz` | `60.1 Hz` *(smeared)* | **Invalid** — severe ACF truncation |
| **`200 ms`** | **50** | **`1.58×`** | **`5.1 Hz`** | **`96 ms` (YES)** | **`2.66 / 2.96 Hz`** | **`3.10 / 2.31 Hz`** | **`58.1 Hz` *(biased)*** | **Under-sampled** for `124 ms` wavelet |
| `250 ms` | 62 | `1.97×` | `4.1 Hz` | `120 ms` (**YES**) | `2.75 / 3.45 Hz` | `3.15 / 4.90 Hz` | `53.7 Hz` | Borderline (slight lag truncation) |
| **`300 ms`** | **76** | **`2.42×`** | **`3.3 Hz`** | **`148 ms` (No)** | **`2.68 / 2.88 Hz`** | **`3.10 / 7.94 Hz`** | **`49.3 Hz`** | **Viable lower bound** for `124 ms` |
| **`400 ms`** | **100** | **`3.19×`** | **`2.5 Hz`** | **`164 ms` (No)** | **`2.55 / 1.54 Hz`** | **`2.56 / 9.83 Hz`** | **`47.4 Hz`** | **Optimal stability** (`1.4–2.6 Hz` SD) |
| `500 ms` | 126 | `4.03×` | `2.0 Hz` | `164 ms` (No) | `2.76 / 1.14 Hz` | `3.32 / 8.68 Hz` | `49.1 Hz` | Smooth, high drift across transitions |
| `700 ms` | 176 | `5.65×` | `1.4 Hz` | `164 ms` (No) | `2.45 / 4.37 Hz` | `3.58 / 7.44 Hz` | `52.7 Hz` | Over-averages shallow/mid/deep shifts |

**Key Diagnostic Insights (Figure 4):**
1. **Why `200 ms` fails as an independent local ACF window for `L_w = 124 ms`:** At `200 ms`, `T_win / L_w = 1.58`, so `max_lag` is clamped at `96 ms` (`< 124 ms`), truncating real wavelet side lobes (visible in Figure 4C at `±16–32 ms`), inflating spectral width (`58.1 Hz` vs. `47.4 Hz` at `400 ms`), and raising spatial centroid SD to `2.66–3.10 Hz`. Moreover, in the shallow interval (`200–450 ms`), local 3-trace semblance SNR falls to **`1.9–6.8 dB`** (Figure 4D), making short windows vulnerable to noise overfitting.
2. **Depth-dependent bias–variance trade-off:** Across the steep `1050–1550 ms` attenuation zone (centered at `1420 ms`), extending the window beyond `300–400 ms` causes internal half-window centroid drift to surge to **`7.9–9.8 Hz`** (Figure 4B)—meaning a `400 ms` box already spans substantial attenuation change!
3. **Practical Implication for Stage 2:** Either use **`300–400 ms` overlapping tapered windows** (`≥ 50%` overlap, `stride 100–150 ms`) with `L_w = 124 ms`, OR shorten wavelet support to `L_w = 60–80 ms` (capturing `>98%` of F3 wavelet energy) if testing `200–250 ms` local windows—and **prefer a smoothly regularized time-varying parameterization over independent box windows**.

![Window-Length Suitability Analysis](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/wavelet_stationarity/figures/fig04_window_length_suitability_analysis.png)
*Figure 4 ([fig04_window_length_suitability_analysis.png](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/wavelet_stationarity/figures/fig04_window_length_suitability_analysis.png)): (A) Spatial-block wavelet correlation vs. window length. (B) Bias–variance trade-off comparing spatial estimation SD against internal non-stationarity drift. (C) Extracted wavelet waveform sensitivity across `100–700 ms` windows. (D) Local semblance SNR vs. TWT.*

---

### 1.3.5 Wavelet Stability Across the 6 Existing Scenarios and Reflectivity Sensitivity by TWT

Evaluating all six reversed-polarity scenarios (`S1, S2, S3_m30, S3_p30, S4_m30, S4_p30`) on `IL 362` across depth (`table5_six_scenario_depth_sensitivity.csv`, Figure 5):

| TWT Zone | Mean 6-Scen `R_est` Corr | `S1 vs S2` Corr / NRMS Diff *(Spectral)* | `S3 −30 vs +30` NRMS Diff *(Phase)* | `S4 −30 vs +30` NRMS Diff *(Phase)* | Mean $\sigma_{\text{wav}}$ | Total $\sigma_R$ (`S1 / S2`) | `R_mask` Coverage (`S1 / S2`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shallow (`200–600 ms`) | 0.8537 | `0.9132` / **0.4168** | 0.6964 | 0.7134 | 0.2626 | `0.405 / 0.313` | `41.4% / 49.8%` |
| Upper-Mid (`600–1000 ms`) | 0.8586 | `0.9296` / 0.3785 | 0.7018 | 0.7328 | 0.2752 | `0.393 / 0.304` | `45.1% / 52.6%` |
| Lower-Mid (`1000–1300 ms`) | 0.8571 | `0.9414` / 0.3433 | **0.7241** | **0.7589** | **0.2897** | `0.400 / 0.322` | `46.3% / 54.2%` |
| Deep (`1300–1640 ms`) | 0.8832 | `0.9499` / 0.3181 | 0.6364 | 0.6897 | 0.2429 | `0.347 / 0.286` | `47.9% / 55.0%` |
| Full (`200–1640 ms`) | 0.8642 | `0.9343` / 0.3639 | 0.6876 | 0.7224 | 0.2670 | `0.386 / 0.306` | `45.0% / 52.7%` |

**Key Takeaway (Figure 5):**
1. **Reflectivity `R_est` is `1.7×–2.2×` more sensitive to `±30°` phase error (`NRMS = 0.64–0.76`) than to the `25 Hz` peak-frequency difference between `S1` and `S2` (`NRMS = 0.32–0.42`)** across every depth zone.
2. Spectral sensitivity `|R_S1 − R_S2|` is **highest in Shallow (`0.417`)** and **lowest in Deep (`0.318`)** precisely because Shallow seismic has abundant `50–80 Hz` energy where `W_S1`'s notch and `W_S2`'s broadband spectrum diverge sharply, whereas Deep seismic has lost most `>50 Hz` energy (so both `S1` and `S2` are over-predicting high frequencies there!).

![Six-Scenario Depth Sensitivity](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/wavelet_stationarity/figures/fig05_six_scenario_depth_sensitivity.png)
*Figure 5 ([fig05_six_scenario_depth_sensitivity.png](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/wavelet_stationarity/figures/fig05_six_scenario_depth_sensitivity.png)): (A) Depth-stratified reflectivity divergence showing phase uncertainty dominates spectral uncertainty by `~2×`. (B) Epistemic wavelet spread, total uncertainty, and forward NRMSE across TWT zones. (C) 6×6 pairwise `R_est` correlation matrix in the calibration window (`600–1300 ms`, upper triangle) vs. deep zone (`1300–1640 ms`, lower triangle).*

---

## 1.4 Limitations of the Current Implementation and Scientific Recommendations

### Documented Limitations of the Existing Stationary Implementation
1. **Unmodeled Vertical Attenuation Below `~1050 ms`:** A single `600–1300 ms` wavelet cannot simultaneously match shallow/mid broadband seismic (`48–51 Hz` centroid, `30–37%` `60–95 Hz` power) and deep salt-zone seismic (`32–33 Hz` centroid, `6–9%` `60–95 Hz` power), producing rising coherent low-frequency residuals in `PG-Stat` and matching the previously documented `F08` deep-$Q$ falsification failure (`1.47 dB` SNR).
2. **Global LSQ Spectral-Notch Artifact (`PG-Well`):** Fitting a single global LSQ wavelet across 4 wells with `10.8–36.5 ms` TDR uncertainty introduces a `~50 Hz` spectral notch that pushes coherent `50–80 Hz` shallow/clinoform reflections (`res_lat_corr = 0.81`) into the residual.
3. **Unmodeled Lateral Variation (`IL 722`):** Using one global wavelet across the entire 3D survey ignores the `10–14 Hz` lower spectral centroid in the northern sector (`IL 722`).
4. **Phase-Identifiability Bottleneck:** Seismic-only local phase is too noisy (`±19–69°` SD), while deep well-tie phase (`>1300 ms`) is confounded by `8–12 ms` TDR lag drift and missing deep checkshot coverage in `F06-1`.
5. **Fixed Stationary Synthesis Wavelet (`W_target`):** Even if reflectivity is inverted with a non-stationary wavelet, re-convolving deep attenuated zones with a fixed `6–12–78–96 Hz` Ormsby wavelet must be carefully audited to ensure high-frequency noise is not inflated where deep signal energy vanishes above `55–60 Hz`.

### Scientific Recommendations (Input to Stage 2 Investigation)
1. **Non-Stationary Amplitude-Spectrum Modeling Is Scientifically Justified for Stage 2:** The verified `-15.6 Hz` survey-wide centroid drop, `5×` loss of `60–95 Hz` energy, well-log reflectivity control (confirming blue reflectivity at depth), $Q_{\text{eff}} \approx 70\text{--}107$ ($R^2 \approx 0.90$), and coherent deep residuals provide clear empirical justification to investigate non-stationary wavelets in Stage 2.
2. **Constrain Phase Strictly—Do NOT Fit Unconstrained Local Phase From Seismic Alone:** Because seismic kurtosis phase has `±19–69°` variance and reflectivity is `2×` more sensitive to phase error than spectral error, Stage 2 should keep phase **physically constrained** (either fixed zero/calibrated phase, strongly regularized smooth phase, or causally linked to attenuation via constant-$Q$ Kolsky/Futterman dispersion) rather than freely estimating independent local phases per window.
3. **Avoid Hard Unregularized `200 ms` Boxes With `124 ms` Wavelets:** Stage 2 experimental designs (`E2`, `E3`, `E4`) should explicitly test overlapping **`300–400 ms` windows** (and compare shorter `60–80 ms` wavelet supports if testing `200 ms` windows), favoring **smoothly time-varying operators** over abrupt window transitions.
4. **Preserve Strict Independent Validation Against Overfitting:** Because adding time-varying wavelet degrees of freedom will *always* lower training/reconstruction residual by construction, Stage 2 must design strict anti-overfitting validation criteria (controlled non-stationary synthetic $Q$ ground truth, cross-inline/LOWO well-tie generalization, pure-noise falsification, and reflectivity stability checks).

---

**STAGE 1 COMPLETE — STOPPING HERE AS INSTRUCTED.**  
No production scripts, checkpoints, or configurations were modified. Please review these Stage 1 audit findings and confirm if you approve proceeding to **Stage 2 (`NON_STATIONARY_WAVELET_RESEARCH.md`)**.
