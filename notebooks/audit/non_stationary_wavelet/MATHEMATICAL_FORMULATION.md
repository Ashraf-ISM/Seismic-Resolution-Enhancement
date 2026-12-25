# Stage 2 Mathematical Formulation: Candidate Non-Stationary Wavelet Models (E0–E4)

**Project:** Self-Supervised Physics-Guided Seismic Resolution Enhancement — F3 North Sea Dataset  
**Reference Prototype Implementation:** [nonstationary_models.py](file:///home/ashraf/Desktop/seismic_resolution_enhance/notebooks/audit/non_stationary_wavelet/scripts/nonstationary_models.py) (unit-tested to `9.54e-7` parity vs. exact dense matrix $\mathbf{G}\mathbf{r}$ and `5.36e-7` parity vs. stationary Stage 5 v2).

---

## 1. Unified Non-Stationary Forward Model and Shared MAP Reflectivity Objective

### Continuous and Discrete Non-Stationary Forward Operator
Generalizing the stationary convolutional model of Stage 5 v2, the non-stationary seismic forward operator maps 2D reflectivity $R(x, t)$ to observed seismic $S(x, t)$ through a time-varying wavelet kernel $W(x, t, \tau)$:
$$S(x, t) = \int_{-T_w/2}^{+T_w/2} W(x, t, \tau)\, R(x, t - \tau)\, d\tau + \epsilon(x, t).$$
On the discrete $2\,\text{ms}$ grid ($t \in \{0, \dots, N_t - 1\}$, $x \in \{0, \dots, N_x - 1\}$, odd wavelet support $L = 2c + 1$), the inline-level time-varying wavelet table $\mathbf{W} \in \mathbb{R}^{N_t \times L}$ defines the exact banded linear operator $\mathcal{G}_{\mathbf{W}}: \mathbb{R}^{N_t \times N_x} \to \mathbb{R}^{N_t \times N_x}$:
$$(\mathcal{G}_{\mathbf{W}} R)_{t,x} = \sum_{k = -c}^{c} W_{t,\, c + k}\, R_{t - k,\, x}, \qquad c = \frac{L - 1}{2},$$
with zero padding outside $[0, N_t - 1]$. Notice that when $W_{t, \cdot} \equiv w_0$ for all $t$, $\mathcal{G}_{\mathbf{W}}$ reduces **identically** to the validated Stage 5 v2 stationary convolution `F.conv1d(R, k_flip, padding=c)`.

### Shared Physics-Guided MAP Reflectivity Objective (Preserving Stage 5 v2)
To guarantee a **strictly fair comparison across E0–E4**, every model minimizes the exact same trace-length-invariant Stage 5 v2 reflectivity objective (`full_reg_tapered_edge_tvt`, `no_clip`, frozen Stage 4C prior $R_{\text{prior}} = \alpha_{4\text{C}} f_\theta(p_k S_{\text{obs}})$):
$$\mathcal{J}(R; \mathbf{W}) = \frac{\lambda_d}{N_x N_t} \sum_{x,t} w_{\text{data}}(t)\,\big((\mathcal{G}_{\mathbf{W}} R)_{t,x} - S_{\text{obs},t,x}\big)^2 + \frac{\lambda_p}{N_x N_t} \|R - R_{\text{prior}}\|_2^2 + \frac{\lambda_s}{N_x N_t} \sum_{x,t} \sigma_s^2 \ln\!\left(1 + \frac{R_{t,x}^2}{\sigma_s^2}\right) + \frac{\lambda_x}{N_x N_t}\|\nabla_x R\|_{1,\epsilon} + \frac{\lambda_t^{\text{edge}}}{N_x N_t}\|w_{\text{edge}}\nabla_t R\|_{1,\epsilon},$$
with fixed hyperparameters $\lambda_d = 1.0, \lambda_p = 0.35, \lambda_s = 0.15, \sigma_s = 0.35, \lambda_x = 0.08, \lambda_t^{\text{edge}} = 0.25, \epsilon = 10^{-4}$ (Adam, $\text{lr} = 0.04$, 110 iterations). Band-limited enhanced seismic remains strictly separated and Nyquist-bounded: $S_{\text{enh}} = (p_k W_{\text{target}}) * R_{\text{est}}$ (`Ormsby 6–12–78–96 Hz`, `0% > 125 Hz`).

### General Wavelet Regularization Framework
To prevent bilinear non-uniqueness ($W * R = (\alpha W) * (R/\alpha)$ and $W$ absorbing geological reflectivity), any non-stationary wavelet family is governed by smoothness, energy-anchoring, bandwidth, and phase constraints:
$$\mathcal{L}_{\text{wavelet}}(\mathbf{W}) = \lambda_t \|\nabla_t \mathbf{W}\|_2^2 + \lambda_x \|\nabla_x \mathbf{W}\|_2^2 + \lambda_f \|\nabla_f \log |W|\|_2^2 + \lambda_Q \|\log |W| - \log |W_Q|\|_2^2,$$
subject to:
1. **Amplitude & Gain-Recovery Anchor Constraint:** On true-amplitude un-gained seismic (`gain_balanced=False`), mean amplitude spectrum at reference depth $t_{\text{ref}} = 950\,\text{ms}$ is normalized to unity over `15–55 Hz` while physical $\exp(-\pi f \Delta t / Q)$ amplitude decay is preserved across TWT. On **gain-recovered post-stack migrated field seismic** such as F3—where measured trace RMS is flat across TWT (`0.89–1.06` across `200–1640 ms` on `IL 362`, and `0.84–1.15` across all 4 inlines) because spherical-divergence / AGC gain recovery has already equalized trace energy—we enforce **constant wavelet $L_2$ energy** ($\|W_t\|_2 = \|w_0\|_2$, `gain_balanced=True`) so the non-stationary operator models pure **spectral-shape attenuation and causal dispersion** without artificially starving deep amplitudes relative to the fixed-scale Stage 4C prior.
2. **Bandwidth & Nyquist Guard:** Non-stationary spectral updates restricted smoothly to $[6, 92]\,\text{Hz}$ (strictly below the `125 Hz` native Nyquist).
3. **Phase Identifiability Constraint (Task 5):** Unconstrained per-window free phase $\phi_m$ is forbidden; phase is restricted to: (a) fixed calibrated phase $\phi_0$, (b) globally bounded smooth drift $|\Delta\phi(t)| \le 15^\circ$, or (c) causal Kolsky–Futterman dispersion uniquely locked to $Q$.

---

## 2. Detailed Formulation of Candidate Models E1–E4 (Plus E0 Baseline)

### Baseline E0 — Stationary Wavelet (Validated Stage 5 v2 Reference)
- **Forward Operator:** $(\mathcal{G}_{\text{E0}} R)_{t,x} = (w_0 * R_{\cdot, x})_t$, with fixed $w_0 \in \mathbb{R}^{61}$ (`120 ms`).
- **Unknown Parameters:** `0` additional time-varying wavelet parameters (only $R \in \mathbb{R}^{N_t \times N_x}$).
- **Complexity:** $\mathcal{O}(N_x N_t L)$ per iteration ($\sim 0.8\,\text{s}$ per 128-trace corridor, $\sim 7.5\,\text{s}$ per 951-trace F3 inline on CPU).

---

### Model E1 — Overlapping Sliding-Window Statistical Wavelets
- **Forward Operator:** Partition TWT into $M$ overlapping windows $\{[t_m - T_{\text{win}}/2,\, t_m + T_{\text{win}}/2]\}_{m=1}^M$ with overlap $\eta \in \{50\%, 75\%\}$. Inside each window $m$, extract a Blackman–Tukey autocorrelation wavelet $w_m \in \mathbb{R}^{L}$ at native $4\,\text{ms}$ (upsampled to $2\,\text{ms}$, polarity-aligned by $p_k$, passband-unity scaled over `15–55 Hz`), and interpolate linearly between window centers $t_m$ to construct $W^{\text{E1}}_{t,\cdot} = \sum_m \psi_m(t)\, w_m$, where $\sum_m \psi_m(t) = 1$.
- **Unknown Parameters:** $M$ local amplitude spectra $\mathbf{a}_m \in \mathbb{R}_+^{N_f}$ (effective DOF $\approx M \cdot B_{\text{eff}} / \Delta f_{\text{smooth}} \approx 60\text{--}180$ per inline for $M = 6\text{--}18$ windows) plus $R$.
- **Optimization Objective:** Two-step decoupled estimation: (1) window-wise ACF spectral extraction $\hat{w}_m = \mathcal{F}^{-1}\{\mathcal{S}_{6\text{Hz}}(\sqrt{\hat{P}_m(f)})\}$; (2) solve $\min_R \mathcal{J}(R; \mathbf{W}^{\text{E1}})$.
- **Regularization:** Implicit only via ACF Hann lag window, `6 Hz` frequency Hanning smoother, window overlap crossfading, and Tukey wavelet taper ($\alpha = 0.25$). No explicit vertical $\lambda_t$ penalty or physical attenuation prior.
- **Physical Assumptions:** Locally white reflectivity inside every window $m$; zero-phase (or fixed global phase) in every window; sufficient window length ($T_{\text{win}} \ge 2.5 L_w$) and adequate local SNR.
- **Identifiability Limitations:**
  1. Inherits F3's **blue-reflectivity bias** in every window (cannot incorporate `PG-Well` spectral deconvolution without external anchoring).
  2. At `T_win = 200 ms` with `L_w = 124 ms`, ACF lags truncate (`96 < 124 ms`), biasing bandwidth high.
  3. **Passband re-normalization trap:** Re-normalizing every window to unit mean over `15–55 Hz` preserves *relative* high-vs-low spectral shape within `15–55 Hz`, but removes absolute attenuation decay if not referenced carefully; in low-SNR shallow zones (`200–400 ms`, `1.9–6.8 dB`), local ACF fits noise spectrum!
- **Computational Complexity:** Wavelet extraction: $\mathcal{O}(M N_x T_{\text{win}} \log T_{\text{win}})$ (`< 0.15 s`); MAP inversion: $\mathcal{O}(N_{\text{iter}} N_x N_t L)$ (~`1.3×` E0 via strided `unfold`).

---

### Model E2 — Smoothly Time-Varying Amplitude-Spectrum Wavelets
- **Forward Operator:** Anchored to calibrated base wavelet $W_0(f) = A_0(f) e^{i\phi_0(f)}$ at $t_{\text{ref}} = 950\,\text{ms}$, defines a smooth time-frequency wavelet spectrum:
  $$W^{\text{E2}}(t, f) = A_0(f)\,\exp\!\big(\Delta \ell(t, f)\big)\,\exp\!\big(i[\phi_0(f) + \Delta\phi(t)]\big),$$
  where $\Delta \ell(t, f)$ is the smoothed log-amplitude spectral drift relative to $t_{\text{ref}}$ and $\Delta\phi(t) \equiv 0$ (fixed calibrated phase) or smoothly bounded ($|\Delta\phi(t)| \le 15^\circ$).
- **Unknown Parameters:** Smooth log-amplitude residual field $\Delta \ell \in \mathbb{R}^{M \times N_f}$ constrained to $\Delta \ell(t_{\text{ref}}, \cdot) = 0$ and band-tapered to $[6, 92]\,\text{Hz}$ (effective DOF controlled continuously by $\lambda_t, \lambda_f$: drops to $\sim 15\text{--}30$ at $\lambda_t = 4, \lambda_f = 2$), plus $R$.
- **Optimization Objective:**
  1. Compute local Welch log-amplitude drifts $\Delta\ell_{\text{loc}}(t_m, f) = \log \hat{A}_m(f) - \log \hat{A}_{\text{ref}}(f)$.
  2. Solve the strictly convex separable 2D Tikhonov problem:
     $$\widehat{\Delta\ell} = \arg\min_{\Delta\ell} \; \|\Delta\ell - w_f \Delta\ell_{\text{loc}}\|_2^2 + \lambda_t \|\nabla_t \Delta\ell\|_2^2 + \lambda_f \|\nabla_f \Delta\ell\|_2^2.$$
  3. Reconstruct $W^{\text{E2}}_{t,\cdot}$ via inverse FFT + smooth interpolation and minimize $\mathcal{J}(R; \mathbf{W}^{\text{E2}})$.
- **Regularization:** Explicit vertical temporal smoothness ($\lambda_t \|\nabla_t \Delta\ell\|_2^2$), frequency smoothness ($\lambda_f \|\nabla_f \Delta\ell\|_2^2$), active-band taper $w_f \in [0, 1]$ (`0` above `92 Hz`), and hard log-drift clipping $[-2.2, +1.2]$.
- **Physical Assumptions:** Reflectivity color differences between depth $t$ and $t_{\text{ref}}$ are small compared to wavelet spectral evolution ($\log |R(t,f)/R(t_{\text{ref}},f)| \ll \log |W(t,f)/W(t_{\text{ref}},f)|$); constant or smoothly bounded phase.
- **Identifiability Limitations:** Cannot distinguish localized stratigraphic reflectivity color changes (e.g., thick low-frequency salt/chalk layers vs. thin clinoforms) from true wavelet attenuation without a physical $Q$ constraint; if $\lambda_t$ is too small, $\Delta\ell$ can absorb local geology.
- **Computational Complexity:** Tridiagonal Thomas solves in $\mathcal{O}(M N_f)$ (`< 0.05 s`); MAP inversion identical to E1 (~`1.3×` E0).

---

### Model E3 — Constant-$Q$ Attenuation and Physically Linked Kolsky–Futterman Phase Dispersion
- **Forward Operator:** Anchored strictly to calibrated base wavelet $W_0(f)$ at $t_{\text{ref}} = 950\,\text{ms}$ with reference frequency $f_{\text{ref}} = 40\,\text{Hz}$, propagates $W_0(f)$ forward ($t > t_{\text{ref}}$) and stabilized backward ($t < t_{\text{ref}}$, gain capped at $\le 6\,\text{dB}$) via the exact Kolsky (1956) / Futterman (1962) / Kjartansson (1979) viscoacoustic transfer function:
  $$H_Q(t, f) = \exp\!\left(-\frac{\pi f (t - t_{\text{ref}})}{Q_{\text{eff}}}\right)\,\exp\!\left(+i\,\frac{2 f (t - t_{\text{ref}})}{Q_{\text{eff}}}\,\ln\!\left(\frac{f}{f_{\text{ref}}}\right)\right),$$
  giving $W^{\text{E3}}(t, f) = W_0(f)\, H_Q(t, f)$ (with dispersion flag ON for causal Kolsky–Futterman or OFF for amplitude-only zero-phase $Q$).
- **Unknown Parameters:** **Only ONE scalar physical parameter** $Q_{\text{eff}} \in [25, 400] \cup \{\infty\}$ for the entire section (lowest possible overfitting risk!), plus $R$.
- **Optimization Objective:**
  1. Estimate $Q_{\text{eff}}$ via **noise-floor-aware amplitude-weighted log-spectral ratio** between upper-mid (`600–1000 ms`) and deep (`1250–1600 ms`) zones over `12–62 Hz`, dynamically retaining only frequencies where both windows exceed $3\times$ the high-frequency (`82–100 Hz`) noise floor and $8\%$ of their respective peak power, with noise-floor subtraction before taking the log ratio (Tonn, 1991). Automatically fall back to $Q_{\text{eff}} = \infty$ (bit-for-bit exact `E0`!) if spectral slope is non-negative or linear fit $R^2 < 0.30$.
  2. Minimize $\mathcal{J}(R; \mathbf{W}^{\text{E3}}(Q_{\text{eff}}))$.
- **Regularization:** Ultra-strong parametric physical manifold ($1$ DOF), bounded $Q \in [25, 400]$, automatic fallback to stationary $Q = \infty$ when $R^2 < 0.25$, shallow reverse-$Q$ gain cap (`6 dB`), and low-band (`15–35 Hz`) amplitude anchoring.
- **Physical Assumptions:** Spatially and temporally uniform constant-$Q$ attenuation across the entire TWT interval; optionally causal minimum-phase Kolsky–Futterman velocity dispersion (assuming field processing did not already partially de-disperse the seismic).
- **Identifiability Limitations:**
  1. **Uniform-$Q$ rigidity:** Stage 1 proved F3 is nearly stationary across `200–1000 ms` (`48 → 46 Hz`) and then attenuates rapidly below `1050 ms` (`46 → 32.5 Hz`). A single uniform $Q$ extrapolated upward from `950 ms` to `200 ms` can **over-boost shallow high frequencies** (where F3 is not actually sharper than at `950 ms`!).
  2. **Processing-history dispersion ambiguity:** Real migrated post-stack F3 seismic may have undergone unknown zero-phasing or partial phase compensation during acquisition/processing, so forcing full theoretical Kolsky–Futterman phase dispersion may either improve or slightly degrade alignment depending on processing history (explicitly tested in Stage 2 benchmarks!).
- **Computational Complexity:** $Q$ fit + 75-knot FFT synthesis: `< 0.05 s`; MAP inversion: ~`1.3×` E0.

---

### Model E4 — Hybrid $Q$-Regularized Non-Stationary Wavelet Model (Proposed Synthesis)
- **Forward Operator:** Combines E3's physical constant-$Q$ structural prior $H_Q(t, f)$ (softly capped at `3 dB` shallow reverse-$Q$ gain) with a strongly shrunk, smoothly regularized non-parametric log-amplitude residual $\delta(t, f)$:
  $$W^{\text{E4}}(t, f) = W_0(f)\, H_Q(t, f)\, \exp\!\big(\delta(t, f)\big), \qquad \delta(t_{\text{ref}}, \cdot) = 0.$$
- **Unknown Parameters:** Global physical $Q_{\text{eff}}$ ($1$ DOF) + heavily regularized smooth spectral residual $\delta \in \mathbb{R}^{M \times N_f}$ (shrunk toward $0$ by $\lambda_Q = 1.5$ and smoothed by $\lambda_t = 4.0, \lambda_f = 3.0$, effective DOF $\sim 8\text{--}15$), plus $R$.
- **Optimization Objective:**
  1. Estimate $Q_{\text{eff}}$ (falling back to $\infty$ on stationary data) and compute $\Delta\ell_Q(t, f) = \log |H_Q(t, f)|$.
  2. Solve the strictly convex $Q$-anchored Tikhonov residual objective:
     $$\hat{\delta} = \arg\min_{\delta} \; \|\Delta\ell_Q + \delta - w_f \Delta\ell_{\text{obs}}\|_2^2 + \lambda_Q \|\delta\|_2^2 + \lambda_t \|\nabla_t \delta\|_2^2 + \lambda_f \|\nabla_f \delta\|_2^2.$$
  3. Synthesize $W^{\text{E4}}_{t,\cdot}$ (preserving calibrated phase $\phi_0$ or adding causal $Q$-linked dispersion $\angle H_Q$) and minimize $\mathcal{J}(R; \mathbf{W}^{\text{E4}})$.
- **Regularization:** Four-layer anti-overfitting protection: (i) physical $Q$ shrinkage ($\lambda_Q = 1.5 \Rightarrow$ raw residuals shrunk by $60\%$ toward constant-$Q$); (ii) vertical Tikhonov smoothness ($\lambda_t = 4.0$); (iii) spectral smoothness ($\lambda_f = 3.0$); (iv) active-band `[6, 90] Hz` mask & hard stability bounds $[-3.0, +0.8]$.
- **Physical Assumptions:** Dominant vertical spectral trend follows viscoacoustic/effective attenuation $Q_{\text{eff}}$, while smooth depth-varying deviations (such as F3's stationary shallow/mid section vs. accelerated deep attenuation below `1050 ms`, or inline-specific bandwidth shifts on `IL 722`) are captured smoothly by $\delta(t, f)$ without freeing local phase.
- **Identifiability Limitations:** Requires selecting $(\lambda_Q, \lambda_t, \lambda_f)$ conservatively on controlled synthetic stationary + non-stationary benchmarks so $\delta$ does not overfit thin-bed reflectivity variations; still inherits any deep TDR/phase uncertainty of base wavelet $W_0$ unless combined with well calibration.
- **Computational Complexity:** `< 0.08 s` wavelet build + ~`1.3×` E0 MAP inversion (`~1.0 s` per 128-trace corridor, `~9.5 s` per full 951-trace inline on CPU).

---

## 3. Comparative Summary Table of Candidate Models

| Model | Forward Operator | Wavelet DOF | Phase Handling | Handles Piecewise / Non-Uniform $Q$? | Anti-Overfit Protection on Stationary Data | CPU Overhead vs. E0 |
|---|---|---:|---|---|---|---|
| **E0** | Stationary $w_0 * R$ | `0` | Fixed calibrated | No | Exact baseline | `1.0×` |
| **E1** | Sliding-window ACF crossfade | `~60–180` | Fixed zero-phase | Yes (noisy in shallow) | **Weak** (fits local noise/color) | `~1.3×` |
| **E2** | Smooth $\Delta\log A(t,f)$ anchored to $W_0$ | `~15–30` | Fixed or bounded smooth | Yes | Moderate (depends on $\lambda_t$) | `~1.3×` |
| **E3** | Parametric Constant-$Q$ (+ optional KF) | **`1` ($Q_{\text{eff}}$)** | Fixed or causal KF | No (uniform $Q$ can over-boost shallow) | **Very Strong** (auto $Q=\infty$ fallback) | `~1.3×` |
| **E4** | Constant-$Q$ Prior + Regularized $\delta(t,f)$ | **`~8–15`** | Fixed or causal KF | **Yes** (flat shallow + deep decay) | **Strong** ($\lambda_Q$ shrinkage + $Q=\infty$ fallback) | `~1.3×` |
