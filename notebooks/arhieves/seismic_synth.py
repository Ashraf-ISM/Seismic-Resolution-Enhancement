"""seismic_synth.py -- Stage 1 v3: paper-inspired synthetic data for seismic resolution enhancement.

Workflow (adapted from Vizeu et al., 2022, The Leading Edge 41(6)):
  RGT framework -> geostatistical impedance (normal-score SGS stand-in) -> deform impedance to RGT
  -> structural deformations (applied to IMPEDANCE) -> reflectivity -> random wavelets (freq-domain)
  -> convolution -> structured noise -> paired low-/high-bandwidth examples.
"""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.signal import fftconvolve, butter, sosfiltfilt

DEFAULT_CFG = dict(
    # ---- grid -------------------------------------------------------------------------
    dt_ms=2.0, n_t=512, n_x=256, patch=128,
    half_len=40,                 # wavelet = 2*half_len+1 samples; ALSO the reflectivity margin of a patch
    frame_pad=96,                # extra rows above/below the framework so deformations never run off it
    # ---- RGT framework (paper step 1; conformity styles of Fig. 3) ----------------------
    thickness_range=(30., 140.),     # mean layer thickness (samples)
    thickness_lat_amp=(0.1, 0.6),    # lateral thickness variation (log-amplitude) -> pinch-outs
    thickness_lat_sigma=(20., 80.),  # lateral correlation length of thickness variation (traces)
    layer_stretch=(0.6, 1.5),        # RGT units per sample per layer (stretching / squeezing)
    style_probs=(0.4, 0.3, 0.3),     # proportional, toplap, baselap
    # ---- impedance by geostatistics (paper step 2) --------------------------------------
    coarse_az=(6., 25.), fine_az=(1.2, 4.),            # vertical ranges (samples)
    coarse_ax=(60., 400.), fine_ax_ratio=(0.2, 0.6),   # lateral ranges (traces)
    coarse_weight=(0.4, 0.8),
    variogram_kinds=("gaussian", "exponential", "matern"),
    trend=(0.0, 0.2),                                  # compaction-like log-impedance trend
    log_span=(0.15, 0.45), log_spread=(0.01, 0.04),    # synthetic "well-log" histogram
    # ---- structural deformations (paper step 4) ----------------------------------------
    dip_range=(-0.25, 0.25),         # samples / trace  (rotation)
    stretch_range=(-0.12, 0.12),     # vertical stretch / squeeze
    fold_amp=(0., 10.), fold_wavelength=(60., 250.), fold_depth_gain=(-0.7, 0.7),
    p_fault=0.2, n_faults=(1, 3), fault_throw=(3., 18.), fault_slope=(0.2, 1.0), fault_len=(120., 400.),
    # ---- wavelets (paper step 7: random frequency content, decay, phase) -----------------
    f_low_cut=(3., 8.), f_low_ramp=(4., 10.),
    in_f3=(20., 36.), in_f_roll=(18., 32.),          # INPUT: flat top ends at f3, rolls off to zero at f4
    decay_power=(1.0, 3.0),
    target_f3_ratio=(1.5, 2.2), tg_f_roll=(30., 55.),  # TARGET: f3 scaled up -> broader high end
    p_phase=0.5, phase_deg=20.0,                     # input phase rotation (target is zero phase)
    ripple=0.15,
    # ---- Q attenuation (V3): applied to the INPUT only; the target stays full-band / Q-compensated ----
    p_q=0.7, q_range=(30., 200.),    # probability of attenuation, log-uniform Q
    gate_len=64,                      # samples between time gates of the non-stationary operator
    # ---- noise (paper step 9, made less trivial) ---------------------------------------
    snr_range_db=(2., 20.),
    noise_kinds=("white", "coloured", "mixed"), noise_probs=(0.25, 0.40, 0.35),
    noise_white_cutoff=(90., 125.), noise_lateral_sigma=(0.5, 3.0),
    noise_depth_gain=1.0, noise_trace_var=0.25,
    # ---- patches ------------------------------------------------------------------------
    min_patch_energy=0.25,       # reject patches whose clean-input RMS < 25 % of the section RMS
)


def make_cfg(**overrides):
    cfg = dict(DEFAULT_CFG)
    for k, v in overrides.items():
        if k not in cfg:
            raise KeyError(f"unknown config key: {k}")
        cfg[k] = v
    return cfg


# OUT-OF-DISTRIBUTION configuration: lower-resolution inputs, harder noise, larger phase errors,
# different variogram family and wider impedance contrast. Use ONLY for testing generalisation.
OOD_OVERRIDES = dict(
    in_f3=(14., 20.), in_f_roll=(14., 22.), snr_range_db=(0., 10.), p_phase=1.0, phase_deg=45.0,
    variogram_kinds=("exponential",), log_span=(0.4, 0.6), p_fault=0.4, fold_amp=(8., 20.),
    p_q=1.0, q_range=(15., 60.),
)


def scaled_cfg(cfg, c):
    """Curriculum (paper: 'training starts with simple models, complexity added over time').
    c=0 : flat, laterally uniform-thickness layers, no folds/faults/Q, zero phase, white noise, best SNR
    c=1 : full configuration. Every structural, wavelet and noise control scales with c."""
    c = float(np.clip(c, 0.0, 1.0))
    e = dict(cfg)
    sc = lambda r: (r[0] * c, r[1] * c)
    e["dip_range"] = sc(cfg["dip_range"])
    e["stretch_range"] = sc(cfg["stretch_range"])
    e["fold_amp"] = sc(cfg["fold_amp"])
    e["thickness_lat_amp"] = sc(cfg["thickness_lat_amp"])
    e["p_fault"] = cfg["p_fault"] * c
    e["p_phase"] = cfg["p_phase"] * c
    e["phase_deg"] = cfg["phase_deg"] * c
    e["p_q"] = cfg["p_q"] * c
    pn = np.asarray(cfg["noise_probs"], float)
    pn = pn / pn.sum()
    e["noise_probs"] = (1.0 - (pn[1] + pn[2]) * c, pn[1] * c, pn[2] * c)
    hi = cfg["snr_range_db"][1]
    e["snr_range_db"] = (hi - (hi - cfg["snr_range_db"][0]) * c, hi)
    return e


def complexity_schedule(step, ramp_steps, start=0.0, end=1.0):
    """Linear curriculum ramp; call synth.set_complexity(complexity_schedule(step, ...)) in the training loop."""
    return float(start + (end - start) * min(max(step / max(ramp_steps, 1), 0.0), 1.0))


def smooth_noise(rng, n, sigma):
    g = gaussian_filter1d(rng.normal(size=n), sigma, mode="reflect")
    g = g - g.mean()
    return g / (g.std() + 1e-12)


def reflectivity_from_impedance(impedance, axis=0):
    """Normal-incidence reflection coefficient; first sample along `axis` is 0."""
    imp = np.asarray(impedance, dtype=np.float64)
    if not np.all(np.isfinite(imp)) or np.any(imp <= 0):
        raise ValueError("impedance must be finite and positive")
    imp = np.moveaxis(imp, axis, 0)
    r = np.zeros_like(imp)
    r[1:] = (imp[1:] - imp[:-1]) / (imp[1:] + imp[:-1])
    return np.moveaxis(r, 0, axis)


def convolve_section(refl, wavelet):
    """Centred, same-length convolution along time (axis 0) of a (time, trace) section."""
    r = np.asarray(refl, dtype=np.float64)
    w = np.asarray(wavelet, dtype=np.float64)
    full = fftconvolve(r, w[:, None], mode="full", axes=0)
    s = (len(w) - 1) // 2
    return full[s:s + r.shape[0]]
