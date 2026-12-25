# Methodology: the forward problem

This document defines the forward model the network is constrained by, what
data consistency can and cannot guarantee, and the open scientific decisions
that must be resolved before the corresponding module is implemented.
Items marked **[DECISION]** are not yet settled; the code must not silently
pick one.

---

## 1. Convolutional model 

For one trace, post-stack seismic is modelled as

$$
d(t) = \int W(t - \tau;\ \tau)\, r(\tau)\, d\tau + n(t)
$$

where

| symbol | meaning |
|---|---|
| `d(t)` | observed post-stack seismic (two-way time `t`) |
| `r(τ)` | normal-incidence reflectivity at reflector time `τ` |
| `W(·; τ)` | wavelet *as it arrives from a reflector at time τ* (non-stationary) |
| `n(t)` | noise (initially additive, i.i.d. Gaussian in the synthetic generator) |

For a 2D section `d(t, x)` the model is applied trace by trace. Lateral
coupling enters only through regularization, not through the forward operator.

Reflectivity from impedance `AI = Vp · ρ`:

$$
r_i = \frac{AI_{i+1} - AI_i}{AI_{i+1} + AI_i}
$$

## 2. Q-dependent wavelet (amplitude-only constant-Q)

The initial attenuation model is

$$
W(f, \tau) = W_0(f)\, \exp\!\left(-\frac{\pi f \tau}{Q}\right)
$$

with `W0(f)` the source/reference wavelet spectrum and `Q` an effective
(path-averaged) quality factor.

* **Units and τ convention (DECIDED).** `f` is in Hz, `τ` in seconds and `Q`
  is dimensionless. `τ` is the **two-way time (TWT)** of the reflector, measured
  from the seismic trace origin (absolute sample 0). The reflection path goes
  down and up, so the total attenuating travel time *is* the TWT. **No factor of
  2 is applied**, and `Q` is an effective, path-averaged quality factor. The
  setting `physics.attenuation.tau_convention: twt` is the only accepted value;
  config validation and `attenuation.py` both reject anything else.
* **Phase.** The amplitude-only term leaves the wavelet phase unchanged
  (zero-phase `W0` stays zero-phase at all depths). Real constant-Q
  attenuation is causal and has velocity dispersion (Kjartansson, Futterman),
  which produces a progressive phase rotation with depth. That is deliberately
  **not** modelled first. `attenuation.py` will expose a separate phase term
  that defaults to zero, so dispersion can be added later without changing
  call sites.
* **Numerical stability.** The exponent is always ≤ 0 for `f, τ, Q > 0`, so
  forward attenuation cannot overflow. (Inverse-Q *baselines* use
  `exp(+πfτ/Q)` and need a gain limit. That is a baseline concern, not part
  of the forward operator.)

## 3. Discrete non-stationary operator

The time axis is covered by `K` overlapping windows (length `window_ms`,
fractional overlap `overlap`). Each window `k` has a centre time `τ_k` and a
stationary wavelet `w_k = W(·, τ_k)`. Smooth taper functions `g_k(t)` with
`Σ_k g_k(t) = 1` for every `t` (partition of unity) blend adjacent windows.

**Blending formulation (DECIDED).** "Smoothly blend overlapping windows" has
two inequivalent discretizations:

1. **Reflector-time (input) weighting — CANONICAL**: `d = Σ_k w_k * (g_k · r)`.
   Each reflector is convolved with the wavelet for *its own* time τ. This
   discretizes the forward model
   `d(t, x) = ∫ w(t − τ; τ) r(τ, x) dτ`,
   in which the wavelet is tied to the reflector (input) time τ. This is
   Margrave's *non-stationary convolution*. It is `physics.blend: input`,
   the default and primary physical formulation.
2. **Output-time weighting — ABLATION / SENSITIVITY ONLY**:
   `d = Σ_k g_k · (w_k * r)`. Each output sample mixes wavelets according to
   *output* time (a *non-stationary combination*). It is kept implemented
   (`physics.blend: output`) only to measure sensitivity to the
   discretization. It is not the physical model.

Both reduce to ordinary convolution when all `w_k` are equal, and both are
linear and differentiable.

**Phase 3 validation (empirical).** The windowed operator was compared with the
*exact* per-reflector model, in which each reflector at sample `s` is
convolved with `W(f, τ = s·dt)`. Relative L2 error on one sparse random trace
(512 samples at 2 ms, 30 Hz Ricker, 50 % overlap):

| window | Q = 100 input / output | Q = 50 input / output |
|---|---|---|
| 400 ms | 9.3e-2 / 9.3e-2 | 2.1e-1 / 2.1e-1 |
| 200 ms | 3.9e-2 / 3.9e-2 | 9.2e-2 / 9.3e-2 |
| 100 ms | 1.1e-2 / 1.3e-2 | 2.7e-2 / 3.0e-2 |
| 40 ms | **1.7e-3** / 8.1e-3 | **3.6e-3** / 1.6e-2 |

Input blending converges to the exact model as the windows shrink. Output
blending levels off.

**Window length (DECIDED).** The default is `physics.window_ms: 40`, chosen
from this validation: about 0.2–0.4 % operator error at 40 ms versus about
4–9 % at 200 ms. These numbers are **empirical results for this wavelet, these
Q values and this reflectivity**, not universal constants. The error grows
with stronger attenuation (lower Q) and with wavelet bandwidth. The window
stays configurable, and 40, 60, 80, 100 and 200 ms are scheduled as an
ablation together with both blend modes
(`configs/ablations/forward_operator.yaml`). Full record:
`docs/validation/phase3_forward_operator.md`.

Further operator details:

* With periodic Hann tapers, 50 % overlap gives an exact partition of unity.
  For other overlaps the tapers are normalised by `Σ_k g_k`.
* The first and last windows are extended flat to the trace ends so that
  `Σ g_k = 1` holds at the boundaries.
* Convolution output is "same"-length (centred wavelet). Samples near the
  trace ends see a truncated wavelet. The behaviour is defined as zero-padding
  of `r` outside the trace and is tested explicitly.

## 4. Patches and absolute time

Training uses 128 × 128 patches (256 ms at 2 ms), while the Q-dependent
wavelet is a function of **absolute** two-way time. Therefore:

* every patch must carry its absolute start time `t0`;
* the forward operator for a patch must use wavelets evaluated at absolute
  times `t0 + local time`, not patch-relative times;
* the normalized-TWT input channel must be normalized over a fixed, dataset-
  wide time range, not per patch. Otherwise the channel carries no depth
  information.

The window grid is defined globally on absolute TWT, so a reflector gets the
same wavelet whichever patch it falls in. The forward operator implements
this with its `t0` argument (one value per batch item):

    absolute_time = t0 + local_sample_time   (samples; seconds = samples · dt)

Window `k` is centred at absolute sample `c_k`, and its wavelet is
`W(f, τ_k = c_k · dt)` (TWT). With `window_ms = 40` at 2 ms (20-sample windows,
10-sample hop), a 512-sample record has 51 windows, and a 256 ms patch spans
about 13 of them.

**Modelling assumption: spatially shared wavelets.** The operator takes
`wavelets: (N_windows, L)`. Q and the wavelet evolve with time, but are
**shared spatially** across all traces of the processed section and across
the batch. Spatially varying or per-trace Q is not modelled. This must be
stated as an assumption in any field result, and revisited if lateral Q
variation is suspected (for example, gas clouds or shallow channels).

## 5. Scale and polarity

* **Scale ambiguity.** `W * r` is unchanged under `W → aW, r → r/a`. Data
  consistency alone does not fix the absolute reflectivity scale. After RMS
  normalization of `d`, the wavelet gain must be estimated (well tie) or
  carried as an explicit scalar, and the choice must be documented per
  dataset. Synthetic supervision and the well loss fix the scale; Stage B on
  its own does not.
* **[DECISION] Polarity.** The sign convention linking a positive `r` to a
  peak or trough must be fixed per dataset from the well tie
  (`field.polarity` in the dataset config). It currently defaults to
  `unknown`, and field training must refuse to run while it is unknown.

## 6. What data consistency does not guarantee (null space)

Let `R(f)` be the reflectivity spectrum. In the stationary, noise-free case
`D(f) = W(f) R(f)`. Wherever `|W(f)|` is small compared with the noise level,
`R(f)` is **not constrained** by `d`. Any `r̂` whose difference from the truth
lies in that band reproduces the data equally well:

$$
\|d - W * \hat r\| \approx \|d - W * r\| \quad\text{if}\quad W(f)\,(\hat R(f) - R(f)) \approx 0 .
$$

Q attenuation makes this worse with depth: the supported band shrinks as `τ`
increases.

Whatever content `r̂` has in the unsupported band therefore comes from
**priors**: sparsity, synthetic pretraining, structural regularization, or
well constraints. Low data residual is necessary but **not sufficient** for
correct high-frequency recovery. Every claim of recovered high-frequency
content must be backed by one of:

1. synthetic truth, with band-wise spectral error (`evaluation/hallucination.py`);
2. wedge minimum resolvable thickness (`evaluation/wedge.py`);
3. blind-well agreement, using wells and nearby traces fully excluded from
   training (`evaluation/blind_well.py`).

A practical definition of the **supported band** at time `τ` is the set of
frequencies where `|W(f, τ)| · E|R(f)| > σ_n(f)`. It is estimated from the
wavelet, the Q model and the noise level, and is reported alongside every
spectral comparison.

## 7. Enhanced seismic

```
enhanced = w_target * r̂
```

`w_target` (for example a 60 Hz Ricker or a 5–10–80–100 Hz Ormsby) is a
*display* choice. Its bandwidth says nothing about which frequencies in `r̂`
are supported. Results distinguish:

* **broadband representation**: the spectrum of `enhanced`, which is bounded
  by `w_target`;
* **reliably recovered information**: the bands where §6 evidence shows
  agreement with the truth or with blind wells.

## 8. Well-derived reflectivity

LAS (`DT`, `RHOB`) → `Vp = 1/DT` (with explicit unit conversion) → `AI` →
time–depth conversion (checkshots where available, otherwise integrated sonic,
flagged) → reflectivity at the seismic `dt`.

* **[DECISION] Order of resampling.** Computing `r` at log sampling and then
  decimating to 2 ms aliases thin-bed reflectivity. Two options: (a) block or
  average the impedance to the seismic sampling in time, then difference, or
  (b) compute `r` at fine sampling and anti-alias filter before decimating.
  The two give different "true" well reflectivity and directly affect
  blind-well metrics. Proposed: (a) for the main results, with (b) reported as
  a sensitivity check.
* Units are never assumed. Missing or ambiguous unit mnemonics produce a
  warning, and processing then requires an explicit `wells.units.*` setting.

## 9. Noise model and data loss

The synthetic generator uses additive Gaussian noise, while `L_data` is an L1
norm (a Laplacian likelihood, which is more robust to outliers in field data).
The mismatch is intentional but should be recorded in results. An L2 data
loss can be included as an ablation.
