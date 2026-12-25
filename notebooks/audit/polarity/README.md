# Wavelet phase / polarity — what can and cannot be established (2026-12-12)

Script: `wavelet_phase_from_seismic.py` (outputs: `phase_estimates_f3.csv`, `phase_validation_synthetic.csv`, `phase_summary.json`, `phase_estimation_summary.png`).

## Inputs checked
- LAS for F03-2, F03-4, F06-1 contain only RHOB, DT, GR, AI, PHIE — **no caliper**, so washout QC (which changed the F02-1 result) cannot be done for them. F02-1 caliper QC exists in the audited well-tie notebook only.
- **Seabed polarity is not available**: the F3 SEG-Y is zero above ~52 ms (top mute at/just above the water bottom), so the water-bottom reflection (a known large +ΔAI) cannot be read.
- Well-tie gate (docs/well_tie): NOT CALIBRATED for all 4 wells; polarity "reversed" only at F02-1 (r00 = −0.31, p = 0.037); other wells r00 = −0.06, 0.005, 0.05.

## Seismic-only phase estimate (kurtosis maximisation, Levy & Oldenburg 1987)
- Validated on synthetics: phase error 0.2–1.4° (sparse/heavy-tailed reflectivity), and **fails for Gaussian reflectivity (error 14–22°, SD 45–48°)** as expected (negative control).
- On F3 (4 well inlines × 3 time windows): kurtosis varies only 0.02–0.42 across rotations (excess kurtosis ≈ 0.6–1.9) and 100-trace-block SDs are 30–65° → **phase is only weakly identifiable**. Pooled window estimate +48° (Rayleigh p = 0.066, windows overlap so not independent); block-median pooled +23°. Treat as "0° to +50° plausible, 0° not excluded", mod 180°.
- Kurtosis is invariant to a sign flip → **polarity is not identifiable this way**.

## Conclusion for Stage 5
No calibrated wavelet and no established polarity exist. Do not choose one silently. Stage 5 must run as an explicit scenario set (data-consistency loss with wavelet W): polarity {+, −} × phase {0°, +45°}, with the statistical wavelet's amplitude spectrum, and report all scenarios; select/trust none without independent evidence. Missing inputs that would resolve it: calipers for F03-2/F03-4/F06-1, F03-4 datum clarification, preserved water-bottom (unmuted shallow data), or full-waveform checkshot/VSP.
