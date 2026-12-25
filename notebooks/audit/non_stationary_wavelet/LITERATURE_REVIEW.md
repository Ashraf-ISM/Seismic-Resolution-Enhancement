# Stage 2 Literature Review: Non-Stationary Seismic Wavelets, Constant-Q Attenuation, and Time-Varying Inversion

**Project:** Self-Supervised Physics-Guided Seismic Resolution Enhancement — F3 North Sea Dataset  
**Scope:** Critical review of established geophysical methods across all eight requested methodological pillars, explicitly distinguishing **published literature foundations** from **project-specific adaptations** for frozen-U-Net physics-guided reflectivity inversion.

---

## 1. Time-Varying Statistical Wavelet Estimation

### Established Literature
Classical stationary statistical wavelet extraction relies on the Wiener–Khinchin theorem under white-reflectivity and zero-phase assumptions (Robinson & Treitel, 1980; Walden & White, 1998; White & Simm, 2003). Extending this to non-stationary seismic data requires estimating local spectral or higher-order statistics over time:
- **Higher-Order Statistics & Kurtosis Maximization:** **van der Baan (2008)** (*Geophysics*, 73(2), V11–V18) introduced *Time-varying wavelet estimation and deconvolution by kurtosis maximization*, partitioning traces into overlapping time windows, estimating the local amplitude spectrum via smoothed windowed autocorrelation, and estimating local constant phase ($\pmod{180^\circ}$) by maximizing fourth-order sample kurtosis across candidate phase rotations. **van der Baan & Pham (2008)** extended this with ICA/cumulant phase estimators, noting that high estimation variance arises whenever windows are short or reflectivity is Gaussian-like rather than sparse/leptokurtic.
- **Blue-Reflectivity Bias Warning:** **Walden & White (1998)** (*IEEE TGRS*, 36(1), 287–297) proved that real sedimentary reflectivity is rarely white—clastic sequences exhibit *blue* spectra ($|R(f)| \propto f^\beta, \beta > 0$) due to cyclic thin layering, systematically biasing statistical wavelet peaks high. In our Stage 1 F3 audit, all four wells exhibited strongly blue reflectivity (centroids `65–90 Hz`), biasing `PG-Stat` to `59.8 Hz` vs. `PG-Well`'s `34.4 Hz`.

### Project-Specific Adaptation
Whereas van der Baan (2008) freely estimates local kurtosis phase in every window, our Stage 1 F3 audit demonstrated that seismic-only kurtosis phase exhibits **`±19°–69°` spatial block SD** across F3 TWT windows. Therefore, we **do NOT adopt unconstrained window-by-window kurtosis phase estimation**; instead, we anchor phase to calibrated well polarity/phase or causal $Q$-linked dispersion while using local statistics strictly for **relative amplitude-spectrum tracking**.

---

## 2. Sliding-Window Autocorrelation-Based Wavelet Extraction

### Established Literature
- **Blackman–Tukey / Windowed ACF Estimators:** Computing tapered autocorrelation functions (ACFs) inside sliding windows of length $T_{\text{win}}$ estimates local power spectral density via $\hat{P}(t, f) = \mathcal{F}\{w_{\text{lag}}(\tau)\,\hat{r}_{SS}(t, \tau)\}$ (Robinson & Treitel, 1980).
- **Fundamental Bias–Variance Trade-Off:** Window length $T_{\text{win}}$ is constrained from below by wavelet support $L_w$ and Rayleigh frequency resolution $\Delta f = 1 / T_{\text{win}}$ ($T_{\text{win}} \ge 2.5\text{--}3.0\,L_w$ is classically required to avoid lag truncation and side-lobe bias), and from above by the time scale over which attenuation varies significantly (Margrave et al., 2011).

### Project-Specific Adaptation
Our Stage 1 empirical sweep (`100–700 ms`) confirmed that a `200 ms` box window is only `1.58×` the `124 ms` F3 wavelet length (`max_lag` truncated to `96 ms`), artificially widening bandwidth (`58.1` vs. `47.4 Hz`). In Stage 2 (`E1`), we explicitly test **`200, 300, 400 ms` windows**, **`50%` vs. `75%` overlap**, and **shorter wavelet supports (`60, 80, 124 ms`)** with smooth crossfading.

---

## 3. Non-Stationary Convolution

### Established Literature
- **Margrave (1998)** (*Geophysics*, 63(1), 244–259, *"Theory of nonstationary linear filtering in the Fourier domain with application to time-variant filtering"*) formalized the general continuous and discrete linear non-stationary convolution operator:
  $$S(t) = \int_{-\infty}^{\infty} W(\tau, t - \tau)\, R(\tau)\, d\tau \qquad \text{(input-point / propagation-time form)}$$
  and its adjoint/dual output-point (recording-time) form $S(t) = \int W(t, t - \tau)\, R(\tau)\, d\tau$. In matrix notation, $\mathbf{s} = \mathbf{G}\,\mathbf{r}$ replaces Toeplitz stationary convolution with a banded non-Toeplitz matrix $\mathbf{G} \in \mathbb{R}^{N_t \times N_t}$ whose columns (or rows) contain the locally attenuated wavelets.
- **Margrave, Lamoureux, & Henley (2011)** (*Geophysics*, 76(3), W15–W30, *"Gabor deconvolution: Estimating reflectivity by nonstationary deconvolution of seismic data"*) operationalized non-stationary filtering via the Gabor (windowed Fourier) partition of unity, factoring the time-frequency spectrum into source signature, attenuation surface, and reflectivity.

### Project-Specific Adaptation
We implement exact differentiable banded non-stationary convolution in PyTorch via strided `F.pad` + `Tensor.unfold` (`nonstationary_convolve_torch`), matching dense matrix multiplication $\mathbf{G}\mathbf{r}$ to `< 1e-6` while running in milliseconds per trace and integrating seamlessly with PyTorch autograd and the frozen Stage 4C U-Net prior.

---

## 4. Constant-$Q$ Attenuation Modeling

### Established Literature
- **Kjartansson (1979)** (*Journal of Geophysical Research*, 84(B9), 4737–4748, *"Constant Q-wave propagation and attenuation"*) derived an exact, strictly linear, causal viscoelastic creep/wave propagation model in which quality factor $Q$ is frequency-independent across the entire seismic band, with amplitude decaying exponentially as $\exp(-\pi f \Delta t / Q)$.
- **Tonn (1991)** (*Geophysical Prospecting*, 39(1), 1–27, *"The determination of the seismic quality factor $Q$ from VSP data"*) benchmarked ten $Q$-estimation methods (spectral ratio, amplitude decay, rise time, wavelet modeling), demonstrating that log-spectral-ratio estimation is sensitive to interference, thin-bed tuning, and noise, and requires wide fitting bands and spatial averaging.
- **Stratigraphic vs. Intrinsic Attenuation Distinction — O'Doherty & Anstey (1971)** (*Geophysical Prospecting*, 19(3), 430–458, *"Reflections on amplitudes"*): Proved that thin cyclic layering causes cumulative transmission loss and peg-leg multiples that act as an apparent low-pass filter (*stratigraphic $Q_{\text{strat}}$*) indistinguishable from intrinsic anelastic absorption ($Q_{\text{intr}}$) in surface seismic amplitude spectra alone:
  $$\frac{1}{Q_{\text{eff}}} = \frac{1}{Q_{\text{intr}}} + \frac{1}{Q_{\text{strat}}}.$$

### Project-Specific Adaptation
Rather than claiming our F3 apparent $Q_{\text{eff}} \approx 70\text{--}107$ ($R^2 \approx 0.90$) represents pure intrinsic rock anelasticity, we treat $Q_{\text{eff}}$ explicitly as an **effective propagation attenuation parameter** combining intrinsic absorption, gas-cloud attenuation, and stratigraphic filtering (`E3`, `E4`), anchored to our calibrated base wavelet at $t_{\text{ref}} = 950\,\text{ms}$.

---

## 5. Kolsky–Futterman Causal Phase Dispersion

### Established Literature
- **Kolsky (1956)** (*Philosophical Magazine*, 1(8), 693–710, *"The propagation of stress pulses in viscoelastic solids"*) and **Futterman (1962)** (*Journal of Geophysical Research*, 67(13), 5279–5291, *"Dispersive body waves"*) proved via Kramers–Kronig causality relations that any linear causal attenuating medium **must** also exhibit frequency-dependent phase-velocity dispersion:
  $$\frac{c(f)}{c(f_{\text{ref}})} \approx 1 + \frac{1}{\pi Q} \ln\!\left(\frac{f}{f_{\text{ref}}}\right) \quad (Q \gg 1),$$
  causing high frequencies to travel slightly faster than low frequencies and producing a causal minimum-phase distortion $\Delta\phi_{\text{KF}}(f, \Delta t) = \frac{2 f \Delta t}{Q} \ln(f / f_{\text{ref}})$ (in the $e^{-i 2\pi f t}$ Fourier convention, where positive phase advances earlier arrivals).
- **Wang (2006)** (*Geophysics*, 71(3), V51–V60, *"Inverse Q-filter for seismic resolution enhancement"*) and **Wang (2008)** (*Seismic Inverse Q Filtering*, Blackwell) formalized stable frequency-domain wavefield continuation separating phase-only dispersion correction (unconditionally stable) from stabilized amplitude compensation (conditionally stable under noise).

### Project-Specific Adaptation
In Stage 2 (`E3` and `E4`), we explicitly implement **both** zero-phase/fixed-phase attenuation (`include_dispersion=False`) AND full Kolsky–Futterman causal dispersion (`include_dispersion=True`) to test experimentally whether causal phase dispersion helps or hurts on both synthetic constant-$Q$ ground truth and real F3 seismic (where processing history may already have applied partial phase correction).

---

## 6. $Q$-Compensated Seismic Inversion

### Established Literature
- **Zhang & Ulrych (2007)** (*Geophysics*, 72(6), R109–R114, *"Seismic absorption compensation: A least squares inverse scheme"*) reframed inverse-$Q$ filtering as a regularized least-squares inverse problem, eliminating the exponential high-frequency noise explosion ("noise burst") of direct inverse-$Q$ filters.
- **Chai, Wang, Yuan, Zhao, Sun, & Wei (2014)** (*Geophysics*, 79(3), V93–V105, *"Sparse reflectivity inversion for nonstationary seismic data"*) solved sparse $L_1$/IRLS reflectivity inversion directly with a non-stationary $Q$-attenuated dictionary matrix $\mathbf{G}$, demonstrating sharp thin-bed recovery at depth without amplifying deep noise.
- **Gholami (2015)** (*Journal of Applied Geophysics*, 117, 32–41, *"Semi-blind nonstationary deconvolution: Joint reflectivity and Q estimation"*) introduced alternating sparse reflectivity and $Q$ estimation with regularization to mitigate bilinear non-uniqueness between $R$ and $Q$.

### Project-Specific Adaptation (Novel Hybrid Mechanism)
Classical $Q$-compensated sparse inversion (Chai et al., 2014; Gholami, 2015) relies solely on generic $L_1$/TV sparsity priors, which our Stage 5/6 pure-noise falsification proved still amplifies noise (`1.18×`, `6.13` false peaks/trace) when unconstrained. Our proposed Stage 2 models (**E1–E4**) replace pure classical sparsity with **our frozen Stage 4C deep structural prior (`R_prior`)** plus Cauchy sparsity, lateral TV, and tapered boundary temporal TV—combining **non-stationary physics** with **deep geological noise stabilization**.

---

## 7. Smoothly Varying Wavelet Amplitude Spectra

### Established Literature
- **Gabor / Hyperbolic Time-Frequency Smoothing:** Margrave et al. (2011) apply hyperbolic smoothing along constant-$t\cdot f$ contours in the Gabor magnitude spectrum to separate smooth attenuation from rapidly oscillating reflectivity spectra.
- **Tikhonov-Regularized Time-Frequency Envelopes:** Penalizing first/second differences along time ($\lambda_t \|\nabla_t \log A\|_2^2$) and frequency ($\lambda_f \|\nabla_f \log A\|_2^2$) yields smooth, non-negative spectral surfaces without abrupt window-edge jumps.

### Project-Specific Adaptation
In **`E2`** and **`E4`**, we apply **separable 2D Tikhonov smoothing** to the **relative log-amplitude spectral ratio** $\Delta \log A(t, f) = \log A_{\text{loc}}(t, f) - \log A_{\text{loc}}(t_{\text{ref}}, f)$ anchored to the calibrated base wavelet $W_0(f)$ at $t_{\text{ref}} = 950\,\text{ms}$. Anchoring to $W_0$ at $t_{\text{ref}}$ preserves the well-calibrated `PG-Well` blue-reflectivity deconvolution at the clinoform calibration depth while smoothly adapting to vertical attenuation above and below.

---

## 8. Time-Frequency Domain Wavelet Estimation

### Established Literature
- **STFT / Gabor Transform (Margrave et al., 2011)** provides uniform time--frequency resolution governed by window width $T_{\text{win}}$ ($\Delta f \propto 1/T_{\text{win}}$).
- **S-Transform — Stockwell, Mansinha, & Lowe (1996)** (*IEEE Trans. Signal Processing*, 44(4), 998–1001, *"Localization of the complex spectrum: The S transform"*) scales Gaussian window width inversely with frequency ($\sigma(f) = 1/|f|$), giving sharper time localization at high frequencies and finer frequency resolution at low frequencies.
- **Continuous Wavelet Transform (CWT) / Empirical Mode Decomposition:** Useful for instantaneous frequency diagnostics, though spectral ratios for $Q$ estimation require careful normalization for window-width scaling.

### Project-Specific Adaptation
For F3 (`Δt = 4 ms` native, `10–80 Hz` useful band), overlapping Hann-windowed Welch / Gabor spectra (`300–400 ms` windows, `75%` overlap) provide stable, variance-reduced local power spectra with uniform frequency resolution (`2.5–3.3 Hz`) directly compatible with our `15–62 Hz` spectral-ratio $Q$ estimator and Tikhonov spectral smoothing.

---

## Summary: Established Methods vs. Proposed Stage 2 Modifications

| Component | Established Literature Basis | Proposed Stage 2 Project Modification |
|---|---|---|
| Non-stationary forward operator | Margrave (1998) banded matrix $\mathbf{G}\mathbf{r}$ | Exact differentiable PyTorch `unfold` convolution verified `< 1e-6` vs. dense $\mathbf{G}\mathbf{r}$ |
| Attenuation & dispersion physics | Kolsky (1956), Futterman (1962), Kjartansson (1979), Wang (2006) | Anchored at F3 calibration center $t_{\text{ref}} = 950\,\text{ms}$ with shallow reverse-$Q$ gain cap (`3–6 dB`) to prevent shallow noise blow-up |
| Reflectivity regularization | Chai et al. (2014) sparse $L_1$; Zhang & Ulrych (2007) | **Frozen Stage 4C U-Net structural prior (`R_prior`)** + Cauchy sparsity + lateral TV + tapered edge temporal TV (`lam_tvt = 0.25`, `no_clip`) |
| Non-parametric spectral residual | Margrave et al. (2011) Gabor smoothing | **Hybrid `E4`:** Constant-$Q$ physical prior + Tikhonov-shrunk residual $\delta \log A / (1 + \lambda_Q)$ so noisy zones shrink cleanly back to $Q$/stationary |
| Phase identifiability | van der Baan (2008) local kurtosis phase | **Explicitly rejects unconstrained per-window phase**; tests only (i) fixed calibrated phase, (ii) bounded smooth phase, and (iii) causal Kolsky–Futterman dispersion |
