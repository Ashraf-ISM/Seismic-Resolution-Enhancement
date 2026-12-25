# Phase 3 validation: differentiable non-stationary forward operator

**Status: ACCEPTED** (2026-10-08)
**Module:** `seisres/physics/forward.py` — `nonstationary_convolve(r, wavelets, window_len, overlap, *, t0, blend)`
**Tests:** `tests/test_forward.py` (with `test_wavelets.py` and `test_attenuation.py`)
**Environment:** Python 3.11.16, PyTorch 2.14.1+cpu, CPU only (no CUDA device)

## 1. Test outcome

| Run | Result |
|---|---|
| Phase 3 validation run (accepted) | **241 passed, 4 skipped** |
| After the decision and documentation changes in this report | 250 passed, 4 skipped (adds ablation-config and convention-validation tests) |

The 4 skipped tests are GPU (CPU/GPU consistency) tests, skipped because
CUDA is unavailable on the development machine. **CPU/GPU consistency is
therefore not yet verified**, and these tests must be run on the training GPU
before Phase 9.

## 2. What was validated

| Area | Check | Result |
|---|---|---|
| Numerical agreement | Operator vs. independent NumPy reference (explicit operator matrix built with loops), 18 random configurations (blend × wavelet length odd/even/short × overlap 0.25/0.5/0.75, mixed `t0`) | max abs. error ≤ 1e-12 (float64); ≤ 1e-5 (float32) |
| Stationary case | vs. `scipy.signal.convolve` and `np.convolve` (L = 1, 2, 24, 25, 101; wavelet longer than trace); identical window wavelets reduce exactly to stationary convolution | ≤ 1e-12 |
| Gradient validation | `torch.autograd.gradcheck` w.r.t. reflectivity and wavelets (both blends); gradient w.r.t. `r` equals the reference adjoint `Aᵀv`; gradient reaches Q through `attenuate_wavelet_torch`; tapers are constants, so no gradient leaks through them | passed; ≤ 1e-12 |
| Impulse response | Reflector at a window centre returns exactly that window's wavelet; between centres it returns `Σ_k g_k(s) w_k`; a zero-phase wavelet peaks at the reflector | ≤ 1e-14 |
| Overlap blending | Tapers sum to 1 for 6 overlaps × 3 window lengths, are non-negative and flat beyond the outermost centres; 50 % overlap gives exact Hann bumps; step per sample < π/W | ≤ 1e-14 |
| Boundary validation | `r` = 0 outside the record: edge reflectors give truncated wavelets; no wrap-around (output exactly 0 away from the edge reflector) | exact |
| `t0` validation | Tapers depend on absolute time; a patch convolved with its `t0` equals the full-section result away from the patch edges; the same patch without `t0` does not | ≤ 1e-12 |
| Non-stationary example | Shallow and deep reflectors under Q = 50 return their own attenuated wavelets; the deep response is weaker and has a lower centroid frequency | ≤ 1e-12 |
| Input validation | Wrong shapes, insufficient window coverage (including with `t0`), unknown blend, overlap 0 → `ValueError` | passed |

## 3. Window-length error study

The windowed operator was compared with the **exact** per-reflector Q model
(each reflector at sample `s` convolved with `W(f, τ = s·dt)`). Relative L2
error, one sparse random trace, 512 samples at 2 ms, 30 Hz Ricker, 50 % overlap:

| window | Q = 100 input | Q = 100 output | Q = 50 input | Q = 50 output |
|---|---|---|---|---|
| 400 ms | 9.3e-2 | 9.3e-2 | 2.1e-1 | 2.1e-1 |
| 200 ms | 3.9e-2 | 3.9e-2 | 9.2e-2 | 9.3e-2 |
| 100 ms | 1.1e-2 | 1.3e-2 | 2.7e-2 | 3.0e-2 |
| 40 ms | **1.7e-3** | 8.1e-3 | **3.6e-3** | 1.6e-2 |

On the dipping-layer demo section (Q = 100, trace 64,
`scripts/run_forward_demo.py`) the error was 1.07e-2 at 200 ms and 1.64e-3 at
40 ms.

These are **empirical results for this wavelet, these Q values and this
reflectivity, not physical constants.** The error grows with stronger
attenuation and broader wavelet bandwidth. A regression test asserts that the
error decreases monotonically as the window shrinks and is < 1 % at 40 ms
(Q = 40).

## 4. Decisions recorded

1. **Canonical blending: `blend="input"`.** The wavelet is tied to the
   reflector (input) time τ, discretizing
   `d(t, x) = ∫ w(t − τ; τ) r(τ, x) dτ`. `blend="output"` stays implemented
   but is classified as an **ablation / sensitivity formulation only**. It
   did not converge to the exact model as the windows shrank.
2. **Default window: `physics.window_ms: 40`** (from §3: about 0.2–0.4 % at
   40 ms vs. about 4–9 % at 200 ms). The window stays configurable. The
   ablation grid of 40, 60, 80, 100 and 200 ms × input/output is defined in
   `configs/ablations/forward_operator.yaml` and has not been run yet.
3. **Q time convention: τ = two-way time (TWT) from the trace origin.**
   `W(f, τ) = W0(f) exp(−π f τ / Q)` with `f` in Hz, `τ` in s and `Q`
   dimensionless. No factor of 2. Enforced by config validation
   (`tau_convention` must be `twt`) and by `attenuation.py`.
4. **Absolute time:** `absolute_time = t0 + local_sample_time`. Window tapers
   and wavelet assignment (`τ_k = c_k·dt`) use absolute TWT.
5. **Spatially shared wavelets (modelling assumption):** `wavelets:
   (N_windows, L)`. Q and the wavelet vary with time but are shared across
   all traces in the section and batch. Per-trace Q is not modelled.

## 5. Known limitations / follow-ups

* CPU/GPU consistency is untested (no CUDA available); run `pytest -m gpu` on
  the training machine.
* The source wavelet length (`wavelet.length_ms: 200`) gives an even sample
  count (100). This is handled correctly (centre at `L // 2`), but a zero-phase
  wavelet is then not exactly symmetric. 202 ms (101 samples) is still
  recommended.
* Cost: at 40 ms there are 51 windows per 512-sample record. The operator
  computes all windows for every patch, which is memory-heavy but fine for
  128 × 128 patches. If needed later, it can be restricted to the windows that
  overlap each patch.
* Amplitude-only Q (no dispersion); Q is constant over time within a run.

## 6. Artefacts

* `outputs/figures/phase3_forward.png`: canonical settings (40 ms, input, Q = 100)
* `outputs/figures/phase3_forward_window200ms.png`: 200 ms, for comparison
