# Experiment plan

Every experiment runs from a YAML config. It writes its resolved config,
metadata (time, git commit, seed, dataset, stage, loss weights, wavelet, Q),
metrics and figures to `outputs/<experiment_name>/`. Per-well results are
always reported together with the mean and standard deviation.

Success criterion: a sharper section that does worse at blind wells is a
**failure**. High-frequency content that the truth or blind-well evidence
does not support is classified as **hallucination**.

## Methods compared

| ID | Method |
|---|---|
| A | Original seismic |
| B | Spectral whitening |
| C | Sparse-spike deconvolution (L1 / FISTA) |
| D | Inverse-Q filtering |
| E | Supervised U-Net (Stage A only) |
| F | Proposed physics-guided model (Stage A → B → C) |

## Core experiments

| # | Experiment | Data | Primary metrics |
|---|---|---|---|
| E1 | Forward-operator verification | analytic | agreement with NumPy reference (~1e-5), gradients |
| E2 | Synthetic reconstruction | synthetic | PSNR, SSIM, reflectivity correlation, RMSE |
| E3 | Wedge resolution | synthetic wedge | minimum resolvable thickness per method |
| E4 | High-frequency hallucination | band-limited synthetic | band-wise spectral error (observed / partially unsupported / unsupported) |
| E5 | Field adaptation | F3, then Volve | data residual, dominant frequency, −10 dB bandwidth, lateral coherence |
| E6 | Blind-well validation (leave-k-out) | F3, then Volve | correlation, RMSE, MAE, lag, amplitude correlation, dominant frequency |
| E7 | Uncertainty calibration | synthetic and blind wells | predicted σ vs. actual error |

## Ablations

| # | Ablation | Question |
|---|---|---|
| A1 | Structural regularization: TV vs. edge-aware TV | Does lateral TV damage faults and reflector terminations? |
| A2 | Stationary vs. Q-dependent wavelet in forward model | Does modelling Q improve deep blind-well agreement? |
| A3 | With / without physics loss in Stage A | Value of data consistency during pretraining |
| A4 | Synthetic mix fraction in Stage B | Drift vs. adaptation |
| A5 | With / without well loss (Stage C) | Contribution of sparse well constraints at *blind* wells |
| A6 | Target wavelet choice | Confirms that the display bandwidth does not change the recovered information |
| A7 | Sensitivity to Q mis-specification | Robustness when assumed Q ≠ true Q |
| A8 | L1 vs. L2 data loss | Effect of the noise-model assumption |
| A9 | Forward-operator window length: 40 / 60 / 80 / 100 / 200 ms | Sensitivity of training and blind-well results to operator discretization error (Phase 3: 0.2–0.4 % at 40 ms vs. 4–9 % at 200 ms against the exact Q model) |
| A10 | Blend: `input` (canonical) vs. `output` (sensitivity only) | Does the discretization formulation change results? |

A9 and A10 are defined together as one grid in
`configs/ablations/forward_operator.yaml` (10 runs, canonical = 40 ms /
input). Expand it with `seisres.utils.ablation.expand_ablation`. **Not yet run.**

## Leakage rules for blind wells

For each blind well, the following are excluded from all training and from all
parameter estimation: its logs and reflectivity, any wavelet or Q derived from
it, seismic traces within `blind_well.exclusion_buffer_traces`, and any
normalization statistic computed using it. The split is saved to
`blind_well.split_file` and copied into the run directory.

## Run log

| Date | Experiment | Config | Commit | Result / notes |
|---|---|---|---|---|
| | | | | |
