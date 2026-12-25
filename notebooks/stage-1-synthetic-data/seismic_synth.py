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


# =====================================================================================
# 1. RGT framework with per-layer conformity styles (paper: "Relative geologic time", Fig. 3)
# =====================================================================================
def build_rgt_framework(rng, cfg, nz, nx):
    """Pre-deformation RGT field s0(z, x). Layers have laterally varying thickness (pinch-outs possible);
    inside each layer the RGT follows one of three conformity styles:
      0 proportional : s interpolates linearly between layer top and base
      1 toplap       : reflectors parallel to the BASE, truncated against the top
      2 baselap      : reflectors parallel to the TOP, truncated against the base
    Layer boundaries are built from cumulative positive thicknesses, so they never cross."""
    lo, hi = cfg["thickness_range"]
    bases, total = [], 0.0
    while total < nz + 20:
        b = rng.uniform(lo, hi)
        bases.append(b)
        total += b
    K = len(bases)
    thick = np.empty((K, nx))
    for k, b in enumerate(bases):
        a = rng.uniform(*cfg["thickness_lat_amp"])
        sg = rng.uniform(*cfg["thickness_lat_sigma"])
        thick[k] = np.maximum(b * np.exp(a * smooth_noise(rng, nx, sg)), 2.0)
    Z = np.vstack([np.zeros(nx), np.cumsum(thick, axis=0)])
    Z[-1] = np.maximum(Z[-1], nz + 1.0)

    stretch = rng.uniform(*cfg["layer_stretch"], K)
    srange = thick.mean(axis=1) * stretch
    s_top = np.r_[0.0, np.cumsum(srange)[:-1]]
    styles = rng.choice(3, K, p=np.asarray(cfg["style_probs"]) / np.sum(cfg["style_probs"]))

    z = np.arange(nz, dtype=float)[:, None]
    s0 = np.zeros((nz, nx))
    for k in range(K):
        zt, zb = Z[k][None, :], Z[k + 1][None, :]
        m = (z >= zt) & (z < zb)
        if not m.any():
            continue
        H = zb - zt
        Href = H.max()
        if styles[k] == 0:
            u = (z - zt) / H
        elif styles[k] == 1:
            u = 1.0 - (zb - z) / Href
        else:
            u = (z - zt) / Href
        s0 = np.where(m, s_top[k] + np.clip(u, 0.0, 1.0) * srange[k], s0)
    info = dict(n_layers=int(K), n_proportional=int((styles == 0).sum()),
                n_toplap=int((styles == 1).sum()), n_baselap=int((styles == 2).sum()))
    return s0, float(s_top[-1] + srange[-1]), info


# =====================================================================================
# 2. Geostatistical impedance (stand-in for SGS of well logs, paper step 2)
#    = Gaussian random field with chosen variogram-like spectrum + NORMAL-SCORE BACK-TRANSFORM
#      to the histogram of a well log (this is exactly what SGS does for the marginal).
# =====================================================================================
def gaussian_field(rng, shape, a_z, a_x, kind):
    nz, nx = shape
    pz = int(min(3 * a_z, 80)) + 4
    px = int(min(2 * a_x, 300)) + 4
    Nz, Nx = nz + pz, nx + px
    F = np.fft.rfft2(rng.normal(size=(Nz, Nx)))
    kz = 2 * np.pi * np.fft.fftfreq(Nz)[:, None]
    kx = 2 * np.pi * np.fft.rfftfreq(Nx)[None, :]
    q = (a_z * kz) ** 2 + (a_x * kx) ** 2
    if kind == "gaussian":
        amp = np.exp(-q / 8.0)
    elif kind == "exponential":
        amp = (1.0 + q) ** (-0.75)
    else:  # "matern"-like, smoother than exponential
        amp = (1.0 + q) ** (-1.25)
    g = np.fft.irfft2(F * amp, s=(Nz, Nx))[:nz, :nx]
    return (g - g.mean()) / (g.std() + 1e-12)


def make_log_distribution(rng, cfg, well_logs=None):
    """Sorted log-impedance values that define the marginal histogram.
    If real well logs (impedance, already in TWT at the model sample interval) are supplied they are used,
    with a random affine perturbation of contrast (paper: 'randomly perturbing ... measured input logs')."""
    if well_logs:
        v = np.log(np.asarray(well_logs[int(rng.integers(len(well_logs)))], dtype=float))
        v = v[np.isfinite(v)]
        med = np.median(v)
        return np.sort(med + rng.uniform(0.7, 1.3) * (v - med))
    n_fac = int(rng.integers(2, 5))
    c0 = np.log(7000.0) + rng.uniform(-0.2, 0.2)
    span = rng.uniform(*cfg["log_span"])
    centers = np.sort(c0 + span * (rng.uniform(size=n_fac) - 0.5))
    spreads = rng.uniform(*cfg["log_spread"], n_fac)
    weights = rng.dirichlet(np.ones(n_fac) * 2.0)
    comp = rng.choice(n_fac, 4000, p=weights)
    return np.sort(centers[comp] + spreads[comp] * rng.normal(size=4000))


def simulate_depositional_impedance(rng, cfg, ns, nx, well_logs=None):
    """Log-impedance in DEPOSITIONAL (RGT) space, shape (ns, nx); one row = one RGT unit."""
    az_c, ax_c = rng.uniform(*cfg["coarse_az"]), rng.uniform(*cfg["coarse_ax"])
    az_f = rng.uniform(*cfg["fine_az"])
    ax_f = ax_c * rng.uniform(*cfg["fine_ax_ratio"])
    kc, kf = str(rng.choice(cfg["variogram_kinds"])), str(rng.choice(cfg["variogram_kinds"]))
    w = rng.uniform(*cfg["coarse_weight"])
    g = (np.sqrt(w) * gaussian_field(rng, (ns, nx), az_c, ax_c, kc)
         + np.sqrt(1 - w) * gaussian_field(rng, (ns, nx), az_f, ax_f, kf))
    vals = make_log_distribution(rng, cfg, well_logs)
    ranks = np.argsort(np.argsort(g.ravel()))
    u = (ranks + 0.5) / g.size
    probs = (np.arange(vals.size) + 0.5) / vals.size
    logai = np.interp(u, probs, vals).reshape(g.shape)
    trend = rng.uniform(*cfg["trend"])
    logai = logai + trend * (np.arange(ns)[:, None] / ns)
    info = dict(az_coarse=float(az_c), ax_coarse=float(ax_c), az_fine=float(az_f), ax_fine=float(ax_f),
                vario_coarse=kc, vario_fine=kf, coarse_weight=float(w), trend=float(trend),
                log_ai_std=float(vals.std()))
    return logai, info


# =====================================================================================
# 3. Structural deformations (paper step 4) -- always applied to the IMPEDANCE (route 1 of Fig. 8)
#    D(t,x) is a vertical displacement; output(t,x) = field(t - D(t,x), x)
# =====================================================================================
def make_deformation(rng, cfg, n_t, nx, pad, complexity=1.0):
    t = np.arange(n_t, dtype=float)[:, None]
    x = np.arange(nx, dtype=float)[None, :]
    dip = rng.uniform(*cfg["dip_range"])
    stretch = rng.uniform(*cfg["stretch_range"])
    D = dip * (x - nx / 2.0) + stretch * (t - n_t / 2.0)

    fold_amp = rng.uniform(*cfg["fold_amp"]) * complexity
    gain = rng.uniform(*cfg["fold_depth_gain"])
    if fold_amp > 0:
        wl = rng.uniform(*cfg["fold_wavelength"])
        g = smooth_noise(rng, nx, wl / 6.0)[None, :]
        D = D + fold_amp * g * (1.0 + gain * 2.0 * (t / n_t - 0.5))   # fold amplitude varies with depth

    n_f = 0
    if rng.random() < cfg["p_fault"] * complexity:
        n_f = int(rng.integers(cfg["n_faults"][0], cfg["n_faults"][1] + 1))
        for _ in range(n_f):
            L = rng.uniform(*cfg["fault_len"])
            ta = rng.uniform(0.0, max(n_t - 0.6 * L, 1.0))
            u = (t - ta) / L
            bump = np.where((u > 0) & (u < 1), np.sin(np.pi * np.clip(u, 0, 1)) ** 0.7, 0.0)  # throw dies at the tips
            T0 = rng.uniform(*cfg["fault_throw"]) * rng.choice([-1.0, 1.0])
            slope = rng.uniform(*cfg["fault_slope"]) * rng.choice([-1.0, 1.0])
            x0 = rng.uniform(30.0, nx - 30.0)
            xf = x0 + slope * (t - ta)                      # dipping fault plane (traces)
            D = D + T0 * bump * (x >= xf)
    D = np.clip(D, -(pad - 2), pad - 2)
    info = dict(dip=float(dip), stretch=float(stretch), fold_amp=float(fold_amp), fold_depth_gain=float(gain),
                n_faults=n_f)
    return D, info


def apply_deformation(field, D, pad, order=1):
    n_t, nx = D.shape
    rows = np.arange(n_t)[:, None] + pad - D
    cols = np.broadcast_to(np.arange(nx)[None, :], (n_t, nx))
    return map_coordinates(field, [rows, cols], order=order, mode="nearest")


# =====================================================================================
# 4. Wavelets built in the frequency domain (paper step 7: bandwidth, decay, phase)
# =====================================================================================
def _amp_spectrum(dt, f1, f2, f3, f4, decay_p, ripple=0.0, rng=None, n_fft=2048):
    f = np.fft.rfftfreq(n_fft, dt)
    up = np.clip((f - f1) / (f2 - f1), 0, 1)
    up = 0.5 - 0.5 * np.cos(np.pi * up)
    dn = np.clip((f - f3) / (f4 - f3), 0, 1)
    dn = np.cos(0.5 * np.pi * dn) ** decay_p
    A = up * dn
    if ripple > 0 and rng is not None:
        rp = gaussian_filter1d(rng.normal(size=f.size), max(4, f.size // 60))
        A = A * np.exp(ripple * rp / (rp.std() + 1e-12))
    return A


def spectrum_to_wavelet(A, phase_deg, half_len, n_fft=2048):
    """Amplitude spectrum -> constant-phase-rotated, truncated (2*half_len+1), tapered wavelet (NOT normalised)."""
    S = A * np.exp(1j * np.deg2rad(phase_deg))
    w = np.fft.fftshift(np.fft.irfft(S, n_fft))
    c = n_fft // 2
    w = w[c - half_len:c + half_len + 1].copy()
    tn = max(8, half_len // 4)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(tn) / tn)
    win = np.ones(w.size)
    win[:tn] = ramp
    win[-tn:] = ramp[::-1]
    return w * win


def make_wavelet(dt, f1, f2, f3, f4, decay_p, phase_deg, half_len, ripple=0.0, rng=None, n_fft=2048,
                 return_spectrum=False):
    """Unit-peak wavelet. The *truncated* wavelet is the one used in the forward model."""
    A = _amp_spectrum(dt, f1, f2, f3, f4, decay_p, ripple, rng, n_fft)
    w = spectrum_to_wavelet(A, phase_deg, half_len, n_fft)
    w = w / np.max(np.abs(w))
    return (w, A) if return_spectrum else w


def wavelet_stats(w, dt):
    A = np.abs(np.fft.rfft(w, 4096))
    f = np.fft.rfftfreq(4096, dt)
    A = A / A.max()
    return dict(f_peak=float(f[np.argmax(A)]), f_centroid=float((f * A).sum() / A.sum()),
                f_hi10=float(f[np.where(A >= 0.1)[0].max()]))


def draw_wavelet_pair(rng, cfg, dt):
    f1 = rng.uniform(*cfg["f_low_cut"])
    f2 = f1 + rng.uniform(*cfg["f_low_ramp"])
    f3 = rng.uniform(*cfg["in_f3"])
    f4 = f3 + rng.uniform(*cfg["in_f_roll"])
    p = rng.uniform(*cfg["decay_power"])
    phase = rng.uniform(-cfg["phase_deg"], cfg["phase_deg"]) if rng.random() < cfg["p_phase"] else 0.0
    ripple = rng.uniform(0.0, cfg["ripple"])
    w_in, A_in = make_wavelet(dt, f1, f2, f3, f4, p, phase, cfg["half_len"], ripple, rng, return_spectrum=True)
    t3 = f3 * rng.uniform(*cfg["target_f3_ratio"])
    t4 = t3 + rng.uniform(*cfg["tg_f_roll"])
    w_tg = make_wavelet(dt, f1, f2, t3, t4, rng.uniform(1.0, 2.0), 0.0, cfg["half_len"])
    si, st = wavelet_stats(w_in, dt), wavelet_stats(w_tg, dt)
    info = dict(f1=float(f1), f2=float(f2), f3_in=float(f3), f4_in=float(f4), f3_tg=float(t3), f4_tg=float(t4),
                decay_p=float(p), phase_deg=float(phase), ripple=float(ripple),
                f_peak_in=si["f_peak"], f_peak_tg=st["f_peak"], f_hi10_in=si["f_hi10"], f_hi10_tg=st["f_hi10"],
                f_cent_in=si["f_centroid"], f_cent_tg=st["f_centroid"])
    return w_in, w_tg, A_in, info


# =====================================================================================
# 4b. Q attenuation as a gated (non-stationary) convolution operator  (V3)
#     d(t) = sum_g conv( r * m_g , w_g ),  m_g = triangular partition of unity over ABSOLUTE time,
#     w_g = input wavelet whose spectrum is multiplied by exp(-pi f tau_g / Q), tau_g = two-way time of gate g.
#     Amplitude-only attenuation (no dispersion). Q=inf -> the ordinary stationary convolution.
# =====================================================================================
def n_gates_for(n_t, gate_len):
    return int(np.ceil((n_t - 1) / gate_len)) + 1


def q_gate_wavelets(A_in, phase_deg, dt, Q, n_gates, gate_len, half_len, n_fft=2048):
    f = np.fft.rfftfreq(n_fft, dt)
    norm = np.max(np.abs(spectrum_to_wavelet(A_in, phase_deg, half_len, n_fft)))   # same norm as w_in
    out = []
    for g in range(n_gates):
        tau = g * gate_len * dt
        att = np.exp(-np.pi * f * tau / Q) if (Q is not None and np.isfinite(Q)) else 1.0
        out.append(spectrum_to_wavelet(A_in * att, phase_deg, half_len, n_fft) / norm)
    return np.stack(out)


def apply_q_operator(refl, w_gates, t_start, gate_len, mode="same"):
    """refl: (T, X) reflectivity whose first row has ABSOLUTE time index t_start.
    mode 'same'  -> output has T rows (use with the full section, t_start=0)
    mode 'valid' -> output has T-2h rows (use with a padded patch: rows t_start+h ... t_start+T-1-h)."""
    r = np.asarray(refl, dtype=np.float64)
    T = r.shape[0]
    h = (w_gates.shape[1] - 1) // 2
    tau = t_start + np.arange(T)
    out = None
    for g in range(w_gates.shape[0]):
        m = np.clip(1.0 - np.abs(tau - g * gate_len) / gate_len, 0.0, None)[:, None]
        if m.max() == 0:
            continue
        full = fftconvolve(r * m, w_gates[g].astype(np.float64)[:, None], mode="full", axes=0)
        part = full[h:h + T] if mode == "same" else full[2 * h:T]
        out = part if out is None else out + part
    return out


# =====================================================================================
# 5. Noise (paper: plain random noise is weak -> band-limited, signal-coloured, non-stationary noise)
# =====================================================================================
def make_noise(rng, shape, kind, w_in, cfg, dt):
    n_t, n_x = shape
    white = rng.normal(size=shape)

    def _white():
        fc = rng.uniform(*cfg["noise_white_cutoff"])
        sos = butter(4, fc, btype="low", fs=1.0 / dt, output="sos")
        return sosfiltfilt(sos, white, axis=0)

    def _coloured():
        n = fftconvolve(rng.normal(size=shape), w_in[:, None], mode="same", axes=0)
        return gaussian_filter1d(n, rng.uniform(*cfg["noise_lateral_sigma"]), axis=1)

    if kind == "white":
        n = _white()
    elif kind == "coloured":
        n = _coloured()
    else:
        a, b = _white(), _coloured()
        n = a / a.std() * 0.5 + b / b.std() * 0.5
    c = rng.uniform(-cfg["noise_depth_gain"], cfg["noise_depth_gain"])
    env = np.exp(c * (np.arange(n_t) / n_t - 0.5))[:, None]
    tr = np.clip(1.0 + cfg["noise_trace_var"] * smooth_noise(rng, n_x, 3.0)[None, :], 0.3, None)
    return n * env * tr


def scale_noise_to_snr(clean, noise, snr_db):
    return noise * np.sqrt(np.mean(clean ** 2) / (10.0 ** (snr_db / 10.0) * np.mean(noise ** 2)))


def measured_snr_db(clean, noise):
    return 10.0 * np.log10(np.mean(np.asarray(clean, float) ** 2) / np.mean(np.asarray(noise, float) ** 2))


# =====================================================================================
# 6. Section synthesiser, patch sampler, on-the-fly batches, fixed-split export
# =====================================================================================
class SeismicSynthesizer:
    """complexity in [0,1] (see scaled_cfg) scales ALL structural, wavelet, Q and noise controls
    (paper: training starts with simple models and complexity is added over time).
    Change it during training with set_complexity()."""

    def __init__(self, cfg=None, well_logs=None, complexity=1.0):
        self.cfg = make_cfg() if cfg is None else dict(cfg)
        self.well_logs = well_logs
        self.complexity = float(complexity)
        self.dt = self.cfg["dt_ms"] * 1e-3
        self.h = self.cfg["half_len"]
        self.P = self.cfg["patch"]

    def set_complexity(self, c):
        self.complexity = float(np.clip(c, 0.0, 1.0))

    # ------------------------------------------------------------------ one section
    def section(self, seed):
        cfg = scaled_cfg(self.cfg, self.complexity)
        ss = np.random.SeedSequence(int(seed)).spawn(4)
        g_rng, d_rng, w_rng, n_rng = [np.random.default_rng(s) for s in ss]
        n_t, n_x, pad = cfg["n_t"], cfg["n_x"], cfg["frame_pad"]
        nz = n_t + 2 * pad

        s0, s_total, finfo = build_rgt_framework(g_rng, cfg, nz, n_x)
        ns = int(np.ceil(s_total)) + 4
        logai_dep, iinfo = simulate_depositional_impedance(g_rng, cfg, ns, n_x, self.well_logs)
        cols = np.broadcast_to(np.arange(n_x)[None, :], (nz, n_x))
        logai0 = map_coordinates(logai_dep, [s0, cols], order=1, mode="nearest")   # deform impedance to RGT

        D, dinfo = make_deformation(d_rng, cfg, n_t, n_x, pad, 1.0)
        logai = apply_deformation(logai0, D, pad, order=1)
        rgt = apply_deformation(s0, D, pad, order=0)
        rgt = (rgt - rgt.min()) / (rgt.max() - rgt.min() + 1e-12)                  # RGT normalisation

        impedance = np.exp(logai)
        refl = reflectivity_from_impedance(impedance, axis=0)

        w_in, w_tg, A_in, winfo = draw_wavelet_pair(w_rng, cfg, self.dt)
        G = cfg["gate_len"]
        n_g = n_gates_for(n_t, G)
        q_on = bool(w_rng.random() < cfg["p_q"])
        Q = float(np.exp(w_rng.uniform(np.log(cfg["q_range"][0]), np.log(cfg["q_range"][1])))) if q_on else np.inf
        w_gates = q_gate_wavelets(A_in, winfo["phase_deg"], self.dt, Q, n_g, G, self.h)
        d_in = apply_q_operator(refl, w_gates, 0, G, "same")        # attenuated, low-bandwidth input
        d_tg = convolve_section(refl, w_tg)                          # full-band, Q-compensated target
        winfo["f_cent_in_bottom"] = wavelet_stats(w_gates[-1], self.dt)["f_centroid"]

        kind = str(n_rng.choice(cfg["noise_kinds"], p=np.asarray(cfg["noise_probs"]) / np.sum(cfg["noise_probs"])))
        snr = float(n_rng.uniform(*cfg["snr_range_db"]))
        noise = scale_noise_to_snr(d_in, make_noise(n_rng, d_in.shape, kind, w_in, cfg, self.dt), snr)
        d_noisy = d_in + noise
        scale = float(np.sqrt(np.mean(d_noisy ** 2)))     # from the NOISY input only (available on field data)

        f32 = lambda a: np.asarray(a, dtype=np.float32)
        arrays = dict(reflectivity=f32(refl), input_clean=f32(d_in), input_noisy=f32(d_noisy),
                      target_high_clean=f32(d_tg), rgt=f32(rgt), impedance=f32(impedance),
                      w_in=f32(w_in), w_tg=f32(w_tg), w_gates=f32(w_gates))
        params = dict(seed=int(seed), complexity=self.complexity, noise_kind=kind, snr_db=snr, scale=scale,
                      q_on=q_on, Q=(Q if q_on else 0.0), gate_len=int(G),
                      refl_rms=float(refl.std()), refl_max=float(np.abs(refl).max()),
                      **finfo, **iinfo, **dinfo, **winfo)
        return arrays, params

    # ------------------------------------------------------------------ patches
    def patches(self, arrays, params, rng, n):
        """Random PxP patches. Everything is divided by params['scale'].
        reflectivity_padded carries `half_len` extra time samples on both sides, so that
        apply_q_operator(reflectivity_padded, w_gates, t_start, gate_len, 'valid') reproduces input_clean EXACTLY,
        and valid-convolving with w_tg reproduces target_high_clean (see tests in notebook)."""
        P, M = self.P, self.h
        n_t, n_x = arrays["input_noisy"].shape
        sc = params["scale"]
        ref_rms = float(np.sqrt(np.mean(arrays["input_clean"] ** 2)))
        # keys = ["input_noisy", "input_clean", "target_high_clean"]
        # out = {k: [] for k in keys + ["reflectivity_padded"]}
        keys = [
             "input_noisy",
             "input_clean",
             "target_high_clean"
         ]
         
        out = {
            k: [] for k in keys + [
                "reflectivity_padded",
                "input_noisy_padded"
            ]
        }
        t0s, x0s = [], []
        tries = 0
        while len(t0s) < n and tries < 50 * n:
            tries += 1
            t0 = int(rng.integers(M, n_t - P - M + 1))
            x0 = int(rng.integers(0, n_x - P + 1))
            ic = arrays["input_clean"][t0:t0 + P, x0:x0 + P]
            if np.sqrt(np.mean(ic ** 2)) < self.cfg["min_patch_energy"] * ref_rms:
                continue
            # for k in keys:
            #     out[k].append(arrays[k][t0:t0 + P, x0:x0 + P] / sc)
            # out["reflectivity_padded"].append(arrays["reflectivity"][t0 - M:t0 + P + M, x0:x0 + P] / sc)
            # Standard 128 x 128 patches
            for k in keys:
                out[k].append(
                    arrays[k][t0:t0 + P, x0:x0 + P] / sc
                )
            
            # Reflectivity with temporal margins
            out["reflectivity_padded"].append(
                arrays["reflectivity"][
                    t0 - M:t0 + P + M,
                    x0:x0 + P
                ] / sc
            )
            
            # Noisy seismic with matching temporal margins
            out["input_noisy_padded"].append(
                arrays["input_noisy"][
                    t0 - M:t0 + P + M,
                    x0:x0 + P
                ] / sc
            )


            t0s.append(t0)
            x0s.append(x0)
        m = len(t0s)
        res = {k: np.stack(v).astype(np.float32) for k, v in out.items()} if m else {}
        if m:
            res.update(w_in=np.tile(arrays["w_in"], (m, 1)), w_tg=np.tile(arrays["w_tg"], (m, 1)),
                       w_gates=np.tile(arrays["w_gates"], (m, 1, 1)), t_start=np.array(t0s) - M,
                       t0=np.array(t0s), x0=np.array(x0s), seed=np.full(m, params["seed"]),
                       scale=np.full(m, sc, np.float32), snr_db=np.full(m, params["snr_db"], np.float32))
        return res

    # ------------------------------------------------------------------ on-the-fly training stream
    def iter_batches(self, batch_size, seed_start, patches_per_section=8):
        """Infinite generator of training batches; every section is new (no data stored on disk)."""
        seed, buf = int(seed_start), []
        while True:
            while sum(len(b["seed"]) for b in buf) < batch_size:
                arrays, params = self.section(seed)
                rng = np.random.default_rng(seed + 10_000_000)
                b = self.patches(arrays, params, rng, patches_per_section)
                if b:
                    buf.append(b)
                seed += 1
            cat = {k: np.concatenate([b[k] for b in buf]) for k in buf[0]}
            yield {k: v[:batch_size] for k, v in cat.items()}
            rest = {k: v[batch_size:] for k, v in cat.items()}
            buf = [rest] if len(rest["seed"]) else []


def export_split(synth, name, seeds, out_dir, patches_per_section=6, save_sections_n=10):
    """Deterministic, reproducible split saved to disk (use for val / test / OOD-test)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    secs, plist, prow = {}, [], []
    for i, sd in enumerate(seeds):
        arrays, params = synth.section(sd)
        prow.append(params)
        if i < save_sections_n:
            for k, v in arrays.items():
                secs.setdefault(k, []).append(v)
        plist.append(synth.patches(arrays, params, np.random.default_rng(int(sd) + 10_000_000), patches_per_section))
    pt = {k: np.concatenate([p[k] for p in plist if p]) for k in plist[0]}
    np.savez(out_dir / f"{name}_patches.npz", **pt)
    if secs:
        np.savez(out_dir / f"{name}_sections.npz", **{k: np.stack(v) for k, v in secs.items()})
    with open(out_dir / f"{name}_params.json", "w") as f:
        json.dump(prow, f, indent=1)
    return pt, prow


# =====================================================================================
# 7. Evaluation helpers for Stage 2/3 (resolution gain must be shown on KNOWN reflectivity)
#    arrays are (N, time, trace) unless stated otherwise
# =====================================================================================
from scipy.signal import find_peaks
from scipy.stats import skew


def trace_correlation(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    num = (a * b).sum(axis=1)
    den = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1)) + 1e-12
    return float(np.mean(num / den))


def amplitude_ratio(pred, target):
    """Least-squares amplitude gain of pred relative to target (1 = faithful amplitude)."""
    return float((pred * target).sum() / ((target ** 2).sum() + 1e-12))


def residual_snr_db(pred, target):
    return float(10 * np.log10((target ** 2).sum() / (((pred - target) ** 2).sum() + 1e-12)))


def spectral_hi10(x, dt):
    """Highest frequency (Hz) where the mean amplitude spectrum is >= 10 % of its maximum."""
    A = np.abs(np.fft.rfft(x, axis=1)).mean(axis=(0, 2))
    f = np.fft.rfftfreq(x.shape[1], dt)
    A = gaussian_filter1d(A / A.max(), 1.0)
    return float(f[np.where(A >= 0.1)[0].max()])


def lateral_continuity(x):
    """Mean correlation between neighbouring traces (reflector continuity)."""
    a, b = x[:, :, :-1], x[:, :, 1:]
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return float(np.mean((a * b).sum(axis=1) / (np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1)) + 1e-12)))


def false_reflector_rate(pred, target, tol=2, thr_pred=0.20, thr_tgt=0.05, max_traces=300, seed=0):
    """Fraction of predicted events (peaks > thr_pred*max) with NO target event (> thr_tgt*max) within +-tol samples.
    Missed-event rate is returned too. Both are computed on randomly chosen traces."""
    rng = np.random.default_rng(seed)
    N, T, X = pred.shape
    idx = [(int(rng.integers(N)), int(rng.integers(X))) for _ in range(max_traces)]
    fp = tp = miss = tot_t = 0
    for n, x in idx:
        p, t = pred[n, :, x], target[n, :, x]
        pp, _ = find_peaks(np.abs(p), height=thr_pred * np.abs(p).max())
        tt, _ = find_peaks(np.abs(t), height=thr_tgt * np.abs(t).max())
        for k in pp:
            if tt.size and np.min(np.abs(tt - k)) <= tol:
                tp += 1
            else:
                fp += 1
        strong_t, _ = find_peaks(np.abs(t),height=thr_tgt * np.abs(t).max())
        for k in strong_t:
            tot_t += 1
            if not (pp.size and np.min(np.abs(pp - k)) <= tol):
                miss += 1
    return dict(false_rate=fp / max(fp + tp, 1), missed_rate=miss / max(tot_t, 1))


def _doublet_resolved(x, gap):
    amp = np.abs(x).max()
    pk, _ = find_peaks(x, height=0.5 * amp)
    tr, _ = find_peaks(-x, height=0.5 * amp)
    if len(pk) != 1 or len(tr) != 1:
        return False
    return abs(abs(int(pk[0]) - int(tr[0])) - gap) <= max(1.0, 0.3 * gap)


def thin_bed_resolution(predict_fn, w_in, w_tg, gaps=range(2, 31), n_t=128, n_x=128, scale=1.0):
    """Opposite-polarity doublets (thin beds) with known thickness. Returns the smallest gap (samples) that is
    resolved in the input, in the target and in the model output. predict_fn: (1,T,X) -> (1,T,X) (normalised units)."""
    res = {"input": None, "target": None, "pred": None}
    for g in gaps:
        r = np.zeros((n_t, n_x))
        r[n_t // 2, :] = 1.0
        r[n_t // 2 + g, :] = -1.0
        d_in = convolve_section(r, w_in) / scale
        d_tg = convolve_section(r, w_tg) / scale
        d_pr = predict_fn(d_in[None].astype(np.float32))[0]
        for k, d in (("input", d_in), ("target", d_tg), ("pred", d_pr)):
            if res[k] is None and _doublet_resolved(d[:, n_x // 2], g):
                res[k] = g
    return res


def spectral_shaping_baseline(x, w_in, w_tg, eps=1e-2):
    """Classical ORACLE baseline (knows both wavelets): frequency-domain Wiener-style shaping filter
    H = W_tg * conj(W_in) / (|W_in|^2 + eps*max|W_in|^2), applied along time. x: (N,T,X) or (T,X)."""
    T = x.shape[-2] if x.ndim == 2 else x.shape[1]
    Wi, Wt = np.fft.rfft(w_in, T), np.fft.rfft(w_tg, T)
    H = Wt * np.conj(Wi) / (np.abs(Wi) ** 2 + eps * np.abs(Wi).max() ** 2)
    ph = np.exp(-1j * 2 * np.pi * np.fft.rfftfreq(T) * ((len(w_in) - 1) // 2 - (len(w_tg) - 1) // 2))
    ax = -2 if x.ndim >= 2 else 0
    Hs = (H * ph).reshape([-1, 1])
    X = np.fft.rfft(x, axis=ax)
    return np.fft.irfft(X * (Hs if x.ndim == 2 else Hs[None]), T, axis=ax)


def evaluate_predictions(pred, target, dt, input_noisy=None):
    """Standard metric bundle; pred/target (N,T,X) in the same normalised units."""
    out = dict(trace_corr=trace_correlation(pred, target), amp_ratio=amplitude_ratio(pred, target),
               residual_snr_db=residual_snr_db(pred, target), hi10_hz=spectral_hi10(pred, dt),
               continuity=lateral_continuity(pred))
    out.update(false_reflector_rate(pred, target))
    if input_noisy is not None:
        out["hi10_input_hz"] = spectral_hi10(input_noisy, dt)
    out["hi10_target_hz"] = spectral_hi10(target, dt)
    return out


# =====================================================================================
# 8. Geological-statistics check (P0: compare synthetic impedance with real logs before freezing the data)
# =====================================================================================
def _acf_lag(x, axis, thr=1 / np.e):
    x = x - x.mean(axis=axis, keepdims=True)
    n = x.shape[axis]
    F = np.fft.rfft(x, 2 * n, axis=axis)
    acf = np.fft.irfft(F * np.conj(F), axis=axis)
    acf = np.take(acf, np.arange(n), axis=axis)
    acf = acf / (np.take(acf, [0], axis=axis) + 1e-12)
    m = acf.mean(axis=1 - axis if acf.ndim == 2 else None)
    below = np.where(m < thr)[0]
    return int(below[0]) if below.size else n


def impedance_statistics(impedance):
    """impedance (T,X) or 1D log. Returns marginal and spatial statistics of log-impedance."""
    L = np.log(np.asarray(impedance, float))
    out = dict(mean=float(L.mean()), std=float(L.std()), skew=float(skew(L.ravel())))
    if L.ndim == 2:
        out["vert_decorr_samples"] = _acf_lag(L, 0)
        out["lat_decorr_traces"] = _acf_lag(L, 1)
        r = reflectivity_from_impedance(np.exp(L), axis=0)
    else:
        out["vert_decorr_samples"] = _acf_lag(L[:, None], 0)
        r = reflectivity_from_impedance(np.exp(L), axis=0)
    r = r[1:]
    out["refl_rms"] = float(r.std())
    out["refl_kurtosis"] = float(((r - r.mean()) ** 4).mean() / (r.var() ** 2 + 1e-18))
    return out
