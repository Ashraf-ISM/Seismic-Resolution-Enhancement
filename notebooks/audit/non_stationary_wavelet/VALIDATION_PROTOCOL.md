# Stage 2 Anti-Overfitting Validation Protocol (10-Pillar Acceptance Framework)

**Project:** Self-Supervised Physics-Guided Seismic Resolution Enhancement — F3 North Sea Dataset  
**Core Scientific Principle:** *A reduction in forward reconstruction error (`S_obs - W * R`) alone is NEVER accepted as evidence of a superior physical model, because increasing wavelet degrees of freedom lowers training residual monotonically by construction.*

---

## 1. Ten Mandatory Anti-Overfitting Validation Pillars

Every candidate non-stationary model (**E1–E4**) must be evaluated identically against the frozen stationary baseline (**E0**) across all ten pillars below before any candidate can be recommended for Stage 3 implementation:

| Pillar | Validation Suite | What Overfitting / Failure Mode It Catches | Quantitative Metrics & Pass Criterion |
|---|---|---|---|
| **1** | **Controlled Stationary Synthetic Data (`Q = ∞`)** | Catches models that fabricate fake time-varying wavelets or degrade reflectivity when the true earth is stationary | Reflectivity $r$, SNR, and broadband SNR on `Q = ∞` must NOT degrade by more than `0.15 dB` or `0.005` in $r$ vs. `E0` |
| **2** | **Controlled Non-Stationary Constant-$Q$ Models (`Q = 40, 70, 100`)** | Tests genuine recovery under known physical attenuation (both causal Kolsky–Futterman dispersion ON and amplitude-only $Q$ OFF) | Must deliver statistically consistent deep-zone (`920–1320 ms`) reflectivity $r$ and broadband SNR gains over `E0`, and accurately track true wavelet $W_{\text{true}}(t)$ |
| **3** | **Known Reflectivity Ground Truth (`R_true` & `S_target`)** | Prevents evaluating only on band-limited seismic fit; separates true sparse reflectivity recovery from seismic-band illusion | Evaluated strictly separately in reflectivity domain (`vs R_true`) and broadband seismic domain (`vs S_target`) with zero fitted gain |
| **4** | **Independent Four-Well Validation (`F02-1, F03-2, F03-4, F06-1`)** | Tests whether non-stationary wavelets preserve or improve real geological alignment across all 4 F3 wells | Reported strictly under **both** OpendTect TDR (`TDR-B`) and Checkshot-Drift TDR (`TDR-A`); no degradation vs. `E0` |
| **5** | **Leave-One-Well-Out (LOWO) Testing** | Eliminates well-to-wavelet leakage so every test well is strictly unseen during base wavelet estimation | Uses strictly out-of-well 3-well LOWO base wavelets (`load_lowo_2ms_wavelets`) for all well-anchored candidates (`E0, E2, E3, E4`) |
| **6** | **Cross-Inline Generalization (`IL 362 → IL 244, 442, 722`)** | Catches inline-specific wavelet overfitting: wavelets estimated on `IL 362` must transfer cleanly to completely unseen inlines (and compare vs. local inline-adapted wavelets) | Deep NRMSE and deep coherent residual correlation on unseen `IL 244, 442, 722` must improve without raising shallow/mid error |
| **7** | **Pure-Noise Falsification (`100%` Colored Noise, `0%` Signal)** | Catches deep inverse-$Q$ "noise burst": non-stationary attenuation compensation often explodes high-frequency noise in deep windows | Deep `60–100 Hz` noise RMS gain MUST stay `< 1.0×` (net noise suppression, matching or approaching `E0`'s `0.73×`) and hallucinated peaks (`>1.5 RMS`) must remain bounded |
| **8** | **Reflectivity Stability** | Detects oscillatory, spiky, or laterally incoherent deep reflectivity caused by ill-conditioned deep wavelet inversion | Deep adjacent-trace reflectivity correlation `R_lat_corr_deep`, deep `R_rms`, and deep `60–100 Hz` enhanced seismic fraction must stay physically bounded (no deep noise striping) |
| **9** | **Forward Reconstruction Residual Structure** | Distinguishes genuine removal of coherent wavelet mismatch from mere fitting of random noise | Must reduce **laterally coherent** residual structure (`res_lat_corr_deep`) rather than fitting incoherent noise (`res_lat_corr ≈ 0`) |
| **10** | **Frequency-Dependent Signal-to-Noise Analysis** | Tests whether high-frequency recovery (`60–95 Hz`) reflects real geology vs. unverified high-frequency amplification | Evaluated via band-by-band (`10–35`, `35–60`, `60–95 Hz`) coherence against synthetic ground truth AND blind 4-well `LOWO` reflectivity |

---

## 2. Phase Identifiability and Timing-Uncertainty Separation Protocol (Task 5)

To guarantee that phase non-stationarity is never conflated with time--depth (TDR) errors or noise:
1. **Forbidden:** Free window-by-window phase estimation from seismic kurtosis or unconstrained complex wavelet optimization (disqualified by Stage 1's `±19°–69°` kurtosis variance).
2. **Permitted & Compared Directly:**
   - **Mode P0 (Fixed Calibrated Phase):** Preserves `PG-Well` or `PG-Stat` calibrated phase identically across all TWT.
   - **Mode P1 (Smoothly Bounded Phase):** Linear/smooth drift strictly bounded to $|\Delta\phi(t)| \le 15^\circ$ (sensitivity diagnostic).
   - **Mode P2 (Causal Kolsky–Futterman Dispersion):** Zero free phase parameters—phase shift $\Delta\phi_{\text{KF}}(t, f) = \frac{2f(t - t_{\text{ref}})}{Q_{\text{eff}}}\ln(f/f_{\text{ref}})$ is uniquely locked to $Q_{\text{eff}}$.
3. **Timing vs. Phase Separation:** Real-well validation is always reported under **fixed `0 ms` shift** across **both** OpendTect TDR and Checkshot-Drift TDR so that deep `8–12 ms` checkshot timing errors are never silently masked by phase rotations.

---

## 3. Explicit Stage 2 → Stage 3 Go / No-Go Decision Gate

A candidate model (`E1–E4`) is recommended for Stage 3 implementation **if and only if** it satisfies **ALL FIVE** acceptance gates:
1. **No Stationary Overfitting Gate:** On synthetic `Q = ∞`, full-section reflectivity SNR stays within `0.15 dB` of `E0` (no harm when earth is stationary).
2. **Verified Non-Stationary Ground-Truth Gain Gate:** On synthetic constant-$Q$ (`Q = 40, 70`), deep-zone reflectivity correlation and broadband SNR strictly outperform `E0`.
3. **Pure-Noise Stability Gate:** On pure colored noise, deep `60–100 Hz` gain stays `< 1.0×` (zero deep inverse-$Q$ noise explosion).
4. **Real F3 Blind Generalization Gate:** Preserves or improves blind 4-well LOWO broadband $r$ and `60–95 Hz` coherence (OpendTect TDR) while reducing coherent deep residual structure across unseen inlines (`IL 244, 442, 722`).
5. **Parsimony & Phase-Safety Gate:** Minimal effective degrees of freedom, smooth vertical wavelet evolution (zero window-edge jumps), and strictly bounded/causal phase.

If **no** candidate satisfies all five gates, we explicitly recommend **retaining the stationary `E0` baseline** rather than adopting a fragile non-stationary model.
