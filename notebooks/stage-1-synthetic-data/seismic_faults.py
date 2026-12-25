"""seismic_faults.py -- Stage 1 v4: faults, damage zones, sub-seismic fault populations and fracture corridors.

Adds to seismic_synth.py (v3):
  * physically-parameterised fault system (displacement-length scaling, tip profiles, drag, listric/planar,
    synthetic/antithetic/reverse), applied to the IMPEDANCE through a displacement field (so input and target stay consistent)
  * power-law (Bonnet-type) population of small sub-seismic faults, clustered around large faults
  * fault damage zones (amplitude dimming + incoherent texture) and fracture corridors whose effect on impedance follows
    the linear-slip (Schoenberg) effective-medium model for vertically travelling P-waves
  * ground-truth labels: fault_label, fault_sub, fault_throw, fault_prox, frac_intensity
  * fault-aware evaluation metrics
"""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

import seismic_synth as ss

# =====================================================================================================
# Configuration
# =====================================================================================================
FAULT_CFG = dict(
    # ---- geometry <-> physical units (needed to turn dip angles and D-L scaling into samples/traces) ----
    dx_m=12.5, vp_ref=3000.0,                 # trace spacing (m); reference interval velocity (m/s) -> dz = dt*vp/2
    # ---- seismic-scale ("major") faults --------------------------------------------------------------
    p_faults=0.75, n_major=(1, 4), min_sep=18.0,
    fault_len=(120., 420.),                   # vertical extent (samples)
    dip_family=(50., 70.), dip_sigma=5.0,     # family mean dip (deg from horizontal) and scatter
    p_antithetic=0.35, p_listric=0.35, listric_kappa=(0.5, 2.0), p_reverse=0.12,
    # displacement-length scaling Dmax = gamma * L^n   (Kim & Sanderson 2005; Lathrop et al. 2022: n~1, gamma 1e-3..1e-1)
    gamma=(0.015, 0.10), gamma_n=1.0, gamma_scatter=0.30,
    tip_p=(0.5, 1.0), asym=(0.3, 0.7),        # tip profile (1-(1-v)^2)^p (p=.5 elliptical); position of max throw along the fault
    drag_frac=(0.0, 0.5), drag_width=(2.0, 10.0),   # share of the offset taken up by continuous drag; drag width (traces)
    decay_ratio=(0.15, 0.6),                  # lateral decay length of displacement = ratio * fault length (m) / dx
    # ---- fault damage zone ----------------------------------------------------------------------------
    dz_width_per_throw=(0.3, 0.8), dz_width_min=1.5, dz_width_max=14.0,
    dz_dim=(0.2, 0.7), dz_noise=(0.01, 0.04),
    # ---- sub-seismic fault population (DFN): n(l) ~ l^-a (Bonnet et al. 2001: a ~ 1.3-3.5 in 2-D) -------
    n_sub=(0, 60), sub_len=(12., 150.), sub_exp=(1.6, 3.0), p_cluster=0.5, p_antithetic_sub=0.4, sub_dip_sigma=10.0,
    # ---- labels ------------------------------------------------------------------------------------------
    label_throw_min=2.0,                      # samples: local throw >= this -> "seismically visible" fault label
    prox_sigma=2.5,                           # traces: width of the soft proximity map
    # ---- fracture corridors + effective medium (linear slip) -----------------------------------------
    p_frac=0.7, n_sets=(1, 2), frac_dip=(30., 85.),   # dip of the fracture planes from horizontal (deg)
    n_corr=(2, 10), corr_len=(80., 400.), corr_width=(1.5, 6.0), corr_amp=(0.4, 1.0), frac_bg=(0.0, 0.25),
    zeta_n=(0.05, 0.30), zeta_t_ratio=(0.3, 1.0),     # dimensionless normal compliance (M0*Z_N) at intensity 1; Z_T/Z_N
    conf_q0=(0.2, 0.6),                       # mechanical confinement: fractures live in the stiffer (high-AI) beds
    frac_texture=(0.01, 0.025),               # sub-wavelength incoherent texture amplitude (log-impedance)
    fault_frac_gain=1.0,                      # fracture intensity inside fault damage zones (scales the damage weight)
)


def make_cfg4(**overrides):
    """v3 config + fault/fracture config. The v3 single-step fault is disabled (p_fault=0)."""
    cfg = ss.make_cfg()
    cfg["p_fault"] = 0.0
    cfg.update(FAULT_CFG)
    for k, v in overrides.items():
        if k not in cfg:
            raise KeyError(f"unknown config key: {k}")
        cfg[k] = v
    return cfg


OOD_OVERRIDES4 = dict(ss.OOD_OVERRIDES, p_faults=0.95, n_major=(2, 5), p_listric=0.6, p_reverse=0.3, n_sub=(30, 90),
                      dip_family=(35., 80.), gamma=(0.02, 0.09), frac_dip=(20., 88.), zeta_n=(0.2, 0.5),
                      frac_texture=(0.02, 0.04), p_frac=1.0)
OOD_OVERRIDES4.pop("p_fault", None)


def scaled_fault_cfg(cfg, c):
    """Curriculum for faults and fractures (c=0: none, c=1: full). Complexity of the fault *style* increases first
    (single planar normal fault), then listric/antithetic/reverse, then the sub-seismic population and fractures."""
    c = float(np.clip(c, 0.0, 1.0))
    e = dict(cfg)
    e["p_faults"] = cfg["p_faults"] * c
    e["n_major"] = (1, max(1, int(round(1 + (cfg["n_major"][1] - 1) * c))))
    for k in ("p_listric", "p_antithetic", "p_reverse"):
        e[k] = cfg[k] * c
    e["n_sub"] = (0, int(round(cfg["n_sub"][1] * c * c)))
    e["p_frac"] = cfg["p_frac"] * c
    e["zeta_n"] = (cfg["zeta_n"][0] * c, cfg["zeta_n"][1] * c)
    e["frac_texture"] = (cfg["frac_texture"][0] * c, cfg["frac_texture"][1] * c)
    e["drag_frac"] = (cfg["drag_frac"][0] * c, cfg["drag_frac"][1] * c)
    return e


def dz_metres(cfg):
    return cfg["dt_ms"] * 1e-3 * cfg["vp_ref"] / 2.0


# =====================================================================================================
# Statistics helpers
# =====================================================================================================
def sample_power_law(rng, n, lmin, lmax, a):
    """Truncated power law  p(l) ~ l^-a  on [lmin, lmax]  by inverse-CDF sampling (a != 1)."""
    e = 1.0 - a
    return (lmin ** e + rng.random(n) * (lmax ** e - lmin ** e)) ** (1.0 / e)


def powerlaw_mle(lengths, lmin, lmax, iters=60):
    """Maximum-likelihood exponent of a truncated power law (bisection on the score equation)."""
    l = np.asarray(lengths, float)
    ml = np.log(l).mean()

    def score(a):
        e = 1.0 - a
        mean_log = (lmax ** e * np.log(lmax) - lmin ** e * np.log(lmin)) / (lmax ** e - lmin ** e) - 1.0 / e
        return -ml + mean_log  # derivative of the negative log-likelihood wrt a (up to sign)

    lo, hi = 1.05, 6.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if score(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# =====================================================================================================
# Fault geometry and kinematics
# =====================================================================================================
def _new_fault(rng, cfg, *, kind, direction, dip_deg, L, t_top, x_mid, sgn, gamma, kappa):
    """One fault, as a plain dict of floats.  Trace (traces vs time sample):
         x_f(t) = x_top + dir * s0 * (tau + kappa * tau^2 / (2 L)),  tau = t - t_top   (kappa>0 -> listric, flattening with depth)
       Throw (vertical offset, samples) follows Dmax = gamma * L_dip^n, tip profile (1-(1-v)^2)^p.
       Vertical displacement field  D = sgn * d(t) * [ (1-f)(H(y)-1/2) + f/2 tanh(y/w) ] * exp(-|y|/Lambda)   (y>0: hanging wall)"""
    dz, dx = dz_metres(cfg), cfg["dx_m"]
    dip = np.deg2rad(dip_deg)
    s0 = dz / (np.tan(dip) * dx)                                  # traces per sample at the fault top
    kappa = float(min(kappa, max(1.0 / s0 - 1.0, 0.0)))           # keep |dx/dt| <= 1 so the raster trace is gap-free
    L_dip_m = L * dz / np.sin(dip)
    Dmax_m = gamma * L_dip_m ** cfg["gamma_n"]
    throw = Dmax_m * np.sin(dip) / dz                             # vertical throw in samples
    throw = float(min(throw, 0.6 * (cfg["frame_pad"] - 2)))       # stay inside the deformation frame
    x_top = x_mid - direction * s0 * L * (0.5 + 0.125 * kappa)
    lam = max(rng.uniform(*cfg["decay_ratio"]) * L_dip_m / dx, 3.0)
    w_dz = float(np.clip(rng.uniform(*cfg["dz_width_per_throw"]) * throw, cfg["dz_width_min"], cfg["dz_width_max"]))
    return dict(kind=kind, dir=int(direction), dip_deg=float(dip_deg), L=float(L), t_top=float(t_top), x_top=float(x_top),
                x_mid=float(x_mid), s0=float(s0), kappa=kappa, sgn=float(sgn), gamma=float(gamma), L_dip_m=float(L_dip_m),
                Dmax_m=float(Dmax_m), throw=throw, tip_p=float(rng.uniform(*cfg["tip_p"])),
                asym=float(rng.uniform(*cfg["asym"])), drag_frac=float(rng.uniform(*cfg["drag_frac"])),
                drag_w=float(rng.uniform(*cfg["drag_width"])), lam=float(lam), dz_w=w_dz,
                dz_amp=float(np.clip(throw / 6.0, 0.05, 1.0)))


def fault_rows(f, n_t):
    t0 = int(np.ceil(max(f["t_top"], 0.0)))
    t1 = int(np.floor(min(f["t_top"] + f["L"], n_t - 1.0)))
    return t0, t1


def fault_x(f, t):
    tau = np.asarray(t, float) - f["t_top"]
    return f["x_top"] + f["dir"] * f["s0"] * (tau + f["kappa"] * tau ** 2 / (2.0 * f["L"]))


def tip_profile(f, t):
    """Normalised throw along the fault: 0 at both tips, 1 at the position of maximum throw."""
    u = np.clip((np.asarray(t, float) - f["t_top"]) / f["L"], 0.0, 1.0)
    c = f["asym"]
    v = np.where(u < c, u / c, (1.0 - u) / (1.0 - c))
    return (1.0 - (1.0 - v) ** 2) ** f["tip_p"]


def _window(f, n_t, n_x, reach):
    t0, t1 = fault_rows(f, n_t)
    if t1 < t0:
        return None
    t = np.arange(t0, t1 + 1, dtype=float)
    xf = fault_x(f, t)
    xmin, xmax = max(int(np.floor(xf.min() - reach)), 0), min(int(np.ceil(xf.max() + reach)) + 1, n_x)
    if xmax <= xmin:
        return None
    return t0, t1, xmin, xmax, t, xf[:, None], np.arange(xmin, xmax, dtype=float)[None, :]


def add_fault_displacement(D, f):
    """Accumulate the vertical displacement field (samples; + = towards larger time) of one fault into D (in place)."""
    w = _window(f, D.shape[0], D.shape[1], 6.0 * f["lam"])
    if w is None:
        return
    t0, t1, xmin, xmax, t, xf, x = w
    y = f["dir"] * (x - xf)                                       # > 0 : hanging wall
    d = (f["throw"] * tip_profile(f, t))[:, None]
    fr, wd = f["drag_frac"], f["drag_w"]
    prof = (1.0 - fr) * ((y >= 0.0) - 0.5) + fr * 0.5 * np.tanh(y / wd)
    D[t0:t1 + 1, xmin:xmax] += f["sgn"] * d * prof * np.exp(-np.abs(y) / f["lam"])


def sample_fault_system(rng, fc, n_t, n_x):
    """Major faults (family of synthetic + antithetic faults) + power-law population of small faults."""
    faults, dz = [], dz_metres(fc)
    n_major = int(rng.integers(fc["n_major"][0], fc["n_major"][1] + 1)) if rng.random() < fc["p_faults"] else 0
    fam_dir = int(rng.choice([-1, 1]))
    fam_dip = float(rng.uniform(*fc["dip_family"]))
    gamma_s = float(np.exp(rng.uniform(np.log(fc["gamma"][0]), np.log(fc["gamma"][1]))))   # section-level 'rock' constant
    placed = []
    for _ in range(n_major):
        for _try in range(12):
            L = rng.uniform(*fc["fault_len"])
            t_top = rng.uniform(-0.25 * L, max(n_t - 0.6 * L, 1.0))
            x_mid = rng.uniform(15.0, n_x - 15.0)
            if all(abs(x_mid - p) > fc["min_sep"] for p in placed):
                break
        placed.append(x_mid)
        direction = -fam_dir if rng.random() < fc["p_antithetic"] else fam_dir
        dip = float(np.clip(fam_dip + rng.normal(0.0, fc["dip_sigma"]), 35.0, 85.0))
        sgn = -1.0 if rng.random() < fc["p_reverse"] else 1.0
        kappa = rng.uniform(*fc["listric_kappa"]) if rng.random() < fc["p_listric"] else 0.0
        gamma = gamma_s * np.exp(fc["gamma_scatter"] * rng.normal())
        faults.append(_new_fault(rng, fc, kind="major", direction=direction, dip_deg=dip, L=L, t_top=t_top, x_mid=x_mid,
                                 sgn=sgn, gamma=gamma, kappa=kappa))
    n_sub = int(rng.integers(fc["n_sub"][0], fc["n_sub"][1] + 1))
    a_exp = float(rng.uniform(*fc["sub_exp"]))
    lens = sample_power_law(rng, n_sub, fc["sub_len"][0], fc["sub_len"][1], a_exp) if n_sub else np.zeros(0)
    majors = list(faults)
    for L in lens:
        if majors and rng.random() < fc["p_cluster"]:                  # damage-zone fractures cluster around big faults
            f0 = majors[int(rng.integers(len(majors)))]
            t0, t1 = fault_rows(f0, n_t)
            tm = rng.uniform(t0, max(t1, t0 + 1))
            x_mid = float(fault_x(f0, tm)) + rng.normal(0.0, 2.5 * f0["dz_w"] + 3.0)
            t_top = tm - 0.5 * L + rng.normal(0.0, 0.2 * L)
        else:
            x_mid = rng.uniform(0.0, n_x)
            t_top = rng.uniform(-0.25 * L, n_t - 0.5 * L)
        direction = -fam_dir if rng.random() < fc["p_antithetic_sub"] else fam_dir
        dip = float(np.clip(fam_dip + rng.normal(0.0, fc["sub_dip_sigma"]), 35.0, 85.0))
        gamma = gamma_s * np.exp(fc["gamma_scatter"] * rng.normal())
        faults.append(_new_fault(rng, fc, kind="sub", direction=direction, dip_deg=dip, L=float(L), t_top=t_top,
                                 x_mid=x_mid, sgn=1.0 if rng.random() > 0.05 else -1.0, gamma=gamma, kappa=0.0))
    info = dict(n_major=n_major, n_sub=int(n_sub), sub_exponent=a_exp, fam_dir=fam_dir, fam_dip=fam_dip, gamma_section=gamma_s)
    return faults, info


# =====================================================================================================
# Labels, damage zone
# =====================================================================================================
def rasterize_faults(faults, n_t, n_x, fc):
    """fault_label (visible: local throw >= label_throw_min), fault_sub (smaller), fault_throw (samples), fault_prox (soft)."""
    thr, sig = fc["label_throw_min"], fc["prox_sigma"]
    lab = np.zeros((n_t, n_x), np.uint8)
    sub = np.zeros((n_t, n_x), np.uint8)
    tmap = np.zeros((n_t, n_x), np.float32)
    prox = np.zeros((n_t, n_x), np.float32)
    for f in faults:
        w = _window(f, n_t, n_x, 4.0 * sig + 2.0)
        if w is None:
            continue
        t0, t1, xmin, xmax, t, xf, x = w
        thr_t = f["throw"] * tip_profile(f, t)
        xi = np.rint(xf[:, 0]).astype(int)
        ok = (xi >= 0) & (xi < n_x) & (thr_t > 0.05)
        rows = t0 + np.nonzero(ok)[0]
        vis = thr_t[ok] >= thr
        lab[rows[vis], xi[ok][vis]] = 1
        sub[rows[~vis], xi[ok][~vis]] = 1
        tmap[rows, xi[ok]] = np.maximum(tmap[rows, xi[ok]], thr_t[ok].astype(np.float32))
        pw = np.exp(-0.5 * ((x - xf) / sig) ** 2) * (thr_t >= thr)[:, None]
        prox[t0:t1 + 1, xmin:xmax] = np.maximum(prox[t0:t1 + 1, xmin:xmax], pw.astype(np.float32))
    sub &= (1 - lab).astype(np.uint8)
    return lab, sub, tmap, prox


def damage_weight(faults, n_t, n_x):
    """Damage-zone weight in [0,1]: Gaussian in lateral distance (width dz_w), largest where the throw is largest."""
    W = np.zeros((n_t, n_x), np.float32)
    for f in faults:
        w = _window(f, n_t, n_x, 4.0 * f["dz_w"] + 2.0)
        if w is None:
            continue
        t0, t1, xmin, xmax, t, xf, x = w
        wt = f["dz_amp"] * tip_profile(f, t)[:, None] * np.exp(-0.5 * ((x - xf) / f["dz_w"]) ** 2)
        W[t0:t1 + 1, xmin:xmax] = np.maximum(W[t0:t1 + 1, xmin:xmax], wt.astype(np.float32))
    return W


def _norm_field(rng, shape, sig_t, sig_x):
    g = gaussian_filter(rng.normal(size=shape), (sig_t, sig_x))
    return (g - g.mean()) / (g.std() + 1e-12)


def apply_damage(logai, W, rng, fc):
    """Fault damage zone: reflectivity dimming (blend toward a vertically smoothed log-impedance) + incoherent perturbation."""
    dim = rng.uniform(*fc["dz_dim"])
    amp = rng.uniform(*fc["dz_noise"])
    m = np.clip(dim * W, 0.0, 0.9)
    smooth = gaussian_filter1d(logai, 6.0, axis=0, mode="nearest")
    out = (1.0 - m) * logai + m * smooth
    out = out + amp * W * _norm_field(rng, logai.shape, 1.5, 1.0)
    return out, dict(dz_dim=float(dim), dz_noise=float(amp), dz_area=float((W > 0.2).mean()))


# =====================================================================================================
# Fracture corridors + linear-slip effective medium
# =====================================================================================================
def linear_slip_compliance(dip_deg, zeta_n, zeta_t):
    """Excess vertical compliance (x M0, dimensionless) of ONE rotationally-invariant fracture set at unit intensity.
    Schoenberg & Sayers (1995):  dS_3333 = Z_N n3^4 + Z_T n3^2 (1-n3^2),  n3 = cos(dip) = vertical component of the plane normal.
    A vertical set (dip 90 deg) has n3 = 0 and does not change the VERTICAL P-wave modulus."""
    c2 = np.cos(np.deg2rad(dip_deg)) ** 2
    return zeta_n * c2 * c2 + zeta_t * c2 * (1.0 - c2)


def dlogz_from_compliance(S):
    """First-order effective-medium change of log P-impedance for vertical propagation, density unchanged:
       M_eff = M0 / (1 + S)   ->   dlogZ = -1/2 log(1 + S)"""
    return -0.5 * np.log1p(S)


def sample_fracture_system(rng, fc, n_t, n_x):
    sets = []
    if rng.random() >= fc["p_frac"]:
        return sets
    dz, dx = dz_metres(fc), fc["dx_m"]
    for _ in range(int(rng.integers(fc["n_sets"][0], fc["n_sets"][1] + 1))):
        dip = float(rng.uniform(*fc["frac_dip"]))
        s0 = dz / (np.tan(np.deg2rad(dip)) * dx)
        corr = []
        for _ in range(int(rng.integers(fc["n_corr"][0], fc["n_corr"][1] + 1))):
            L = float(rng.uniform(*fc["corr_len"]))
            corr.append(dict(dir=int(rng.choice([-1, 1])), s0=float(s0), L=L, t_top=float(rng.uniform(-0.2 * L, n_t - 0.8 * L)),
                             x_mid=float(rng.uniform(0, n_x)), width=float(rng.uniform(*fc["corr_width"])),
                             amp=float(rng.uniform(*fc["corr_amp"]))))
        sets.append(dict(dip_deg=dip, corridors=corr, bg=float(rng.uniform(*fc["frac_bg"])), q0=float(rng.uniform(*fc["conf_q0"]))))
    return sets


def _corridor_intensity(rho, cr, n_t, n_x):
    t0, t1 = int(np.ceil(max(cr["t_top"], 0.0))), int(np.floor(min(cr["t_top"] + cr["L"], n_t - 1.0)))
    if t1 < t0:
        return
    t = np.arange(t0, t1 + 1, dtype=float)
    tau = t - cr["t_top"]
    xc = cr["x_mid"] + cr["dir"] * cr["s0"] * (tau - 0.5 * cr["L"])
    xmin, xmax = max(int(np.floor(xc.min() - 4 * cr["width"])), 0), min(int(np.ceil(xc.max() + 4 * cr["width"])) + 1, n_x)
    if xmax <= xmin:
        return
    x = np.arange(xmin, xmax, dtype=float)[None, :]
    taper = np.sin(np.pi * np.clip(tau / cr["L"], 0, 1)) ** 0.5
    rho[t0:t1 + 1, xmin:xmax] += cr["amp"] * taper[:, None] * np.exp(-0.5 * ((x - xc[:, None]) / cr["width"]) ** 2)


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def apply_fractures(logai, sets, W_fault, fault_dip, rng, fc):
    """Effective-medium impedance change + incoherent texture. Returns (logai, intensity in [0,1], info).
    Compliances of different fracture sets ADD (linear-slip theory)."""
    n_t, n_x = logai.shape
    zeta_n = rng.uniform(*fc["zeta_n"]) if fc["zeta_n"][1] > 0 else 0.0
    zeta_t = zeta_n * rng.uniform(*fc["zeta_t_ratio"])
    S = np.zeros((n_t, n_x))
    rho_tot = np.zeros((n_t, n_x))
    rank = None
    for st in sets:
        if rank is None:
            sm = gaussian_filter1d(logai, 2.0, axis=0, mode="nearest").ravel()
            rank = ((np.argsort(np.argsort(sm)) + 0.5) / sm.size).reshape(n_t, n_x)      # brittle = stiff = high AI
        rho = np.zeros((n_t, n_x))
        for cr in st["corridors"]:
            _corridor_intensity(rho, cr, n_t, n_x)
        lat = ss.smooth_noise(rng, n_x, 30.0)
        rho += st["bg"] * np.clip(1.0 + 0.6 * lat, 0.0, None)[None, :]
        rho = np.clip(rho, 0.0, 1.0) * _smoothstep((rank - st["q0"]) / 0.25)             # bed-confined fractures
        S += rho * linear_slip_compliance(st["dip_deg"], zeta_n, zeta_t)
        rho_tot += rho
    if fault_dip is not None and fc["fault_frac_gain"] > 0 and W_fault.max() > 0:           # fracture swarms in fault damage zones
        rho_f = np.clip(fc["fault_frac_gain"] * W_fault, 0.0, 1.0)
        S += rho_f * linear_slip_compliance(fault_dip, zeta_n, zeta_t)
        rho_tot += rho_f
    rho_tot = np.clip(rho_tot, 0.0, 1.0)
    d = dlogz_from_compliance(S)
    tex = rng.uniform(*fc["frac_texture"]) if fc["frac_texture"][1] > 0 else 0.0
    out = logai + d
    if tex > 0 and rho_tot.max() > 0:
        out = out + tex * rho_tot * _norm_field(rng, logai.shape, 1.0, 1.0)
    info = dict(n_frac_sets=len(sets), frac_zeta_n=float(zeta_n), frac_texture=float(tex), frac_mean=float(rho_tot.mean()),
                frac_area=float((rho_tot > 0.2).mean()), frac_max_dlogz=float(np.abs(d).max()),
                frac_dips=[float(s["dip_deg"]) for s in sets])
    return out, rho_tot.astype(np.float32), info


# =====================================================================================================
# V4 synthesizer
# =====================================================================================================
EXTRA_KEYS = ("fault_label", "fault_sub", "fault_throw", "fault_prox", "frac_intensity")


class SeismicSynthesizerV4(ss.SeismicSynthesizer):
    """v3 pipeline + fault system, damage zones, sub-seismic DFN and fracture corridors.
    With p_faults=0, n_sub=(0,0), p_frac=0 (or complexity=0) the output equals the v3 synthesizer with p_fault=0 (tested)."""

    def __init__(self, cfg=None, well_logs=None, complexity=1.0):
        super().__init__(make_cfg4() if cfg is None else dict(cfg), well_logs, complexity)

    def section(self, seed):
        c = self.complexity
        cfg = ss.scaled_cfg(self.cfg, c)
        cfg["p_fault"] = 0.0                                   # legacy single-step faults replaced by the fault system
        fc = scaled_fault_cfg(self.cfg, c)
        sq = np.random.SeedSequence(int(seed)).spawn(6)        # first 4 streams identical to v3
        g_rng, d_rng, w_rng, n_rng, f_rng, r_rng = [np.random.default_rng(s) for s in sq]
        n_t, n_x, pad = cfg["n_t"], cfg["n_x"], cfg["frame_pad"]
        nz = n_t + 2 * pad

        # ---- stratigraphy (v3) ------------------------------------------------------------------------
        s0, s_total, finfo = ss.build_rgt_framework(g_rng, cfg, nz, n_x)
        ns = int(np.ceil(s_total)) + 4
        logai_dep, iinfo = ss.simulate_depositional_impedance(g_rng, cfg, ns, n_x, self.well_logs)
        cols = np.broadcast_to(np.arange(n_x)[None, :], (nz, n_x))
        logai0 = ss.map_coordinates(logai_dep, [s0, cols], order=1, mode="nearest")

        # ---- structure: folds/dip/stretch (v3) + fault system (v4) -------------------------------------
        D_fold, dinfo = ss.make_deformation(d_rng, cfg, n_t, n_x, pad, 1.0)
        faults, sinfo = sample_fault_system(f_rng, fc, n_t, n_x)
        D_fault = np.zeros((n_t, n_x))
        for f in faults:
            add_fault_displacement(D_fault, f)
        D = np.clip(D_fold + D_fault, -(pad - 2), pad - 2)
        logai = ss.apply_deformation(logai0, D, pad, order=1)
        rgt = ss.apply_deformation(s0, D, pad, order=0)
        rgt = (rgt - rgt.min()) / (rgt.max() - rgt.min() + 1e-12)

        # ---- labels, damage zones, fractures (all on impedance) -----------------------------------------
        lab, sub, tmap, prox = rasterize_faults(faults, n_t, n_x, fc)
        W = damage_weight(faults, n_t, n_x)
        majors = [f for f in faults if f["kind"] == "major"]
        fault_dip = float(np.mean([f["dip_deg"] for f in majors])) if majors else None
        dmg = dict(dz_dim=0.0, dz_noise=0.0, dz_area=0.0)
        if W.max() > 0:
            logai, dmg = apply_damage(logai, W, f_rng, fc)
        sets = sample_fracture_system(r_rng, fc, n_t, n_x)
        logai, frac, finfo2 = apply_fractures(logai, sets, W, fault_dip, r_rng, fc)

        impedance = np.exp(logai)
        refl = ss.reflectivity_from_impedance(impedance, axis=0)

        # ---- wavelets, Q, noise (v3, unchanged) --------------------------------------------------------
        w_in, w_tg, A_in, winfo = ss.draw_wavelet_pair(w_rng, cfg, self.dt)
        G = cfg["gate_len"]
        n_g = ss.n_gates_for(n_t, G)
        q_on = bool(w_rng.random() < cfg["p_q"])
        Q = float(np.exp(w_rng.uniform(np.log(cfg["q_range"][0]), np.log(cfg["q_range"][1])))) if q_on else np.inf
        w_gates = ss.q_gate_wavelets(A_in, winfo["phase_deg"], self.dt, Q, n_g, G, self.h)
        d_in = ss.apply_q_operator(refl, w_gates, 0, G, "same")
        d_tg = ss.convolve_section(refl, w_tg)
        winfo["f_cent_in_bottom"] = ss.wavelet_stats(w_gates[-1], self.dt)["f_centroid"]

        kind = str(n_rng.choice(cfg["noise_kinds"], p=np.asarray(cfg["noise_probs"]) / np.sum(cfg["noise_probs"])))
        snr = float(n_rng.uniform(*cfg["snr_range_db"]))
        noise = ss.scale_noise_to_snr(d_in, ss.make_noise(n_rng, d_in.shape, kind, w_in, cfg, self.dt), snr)
        d_noisy = d_in + noise
        scale = float(np.sqrt(np.mean(d_noisy ** 2)))

        f32 = lambda a: np.asarray(a, dtype=np.float32)
        arrays = dict(reflectivity=f32(refl), input_clean=f32(d_in), input_noisy=f32(d_noisy), target_high_clean=f32(d_tg),
                      rgt=f32(rgt), impedance=f32(impedance), w_in=f32(w_in), w_tg=f32(w_tg), w_gates=f32(w_gates),
                      fault_label=lab, fault_sub=sub, fault_throw=tmap, fault_prox=prox, frac_intensity=frac)
        n_vis = int(lab.sum())
        vis_throws = tmap[lab > 0]
        fparams = dict(n_faults=len(faults), **sinfo, **dmg, **finfo2, fault_px=n_vis, fault_sub_px=int(sub.sum()),
                       max_throw=float(tmap.max()), median_vis_throw=float(np.median(vis_throws)) if n_vis else 0.0,
                       fault_zone_frac=float((prox > 0.2).mean()), fault_table=faults)
        params = dict(seed=int(seed), complexity=self.complexity, noise_kind=kind, snr_db=snr, scale=scale, q_on=q_on,
                      Q=(Q if q_on else 0.0), gate_len=int(G), refl_rms=float(refl.std()), refl_max=float(np.abs(refl).max()),
                      **finfo, **iinfo, **dinfo, **winfo)
        params.update(fparams)
        return arrays, params

    def patches(self, arrays, params, rng, n):
        res = super().patches(arrays, params, rng, n)
        if not res:
            return res
        P = self.P
        for k in EXTRA_KEYS:
            res[k] = np.stack([arrays[k][t:t + P, x:x + P] for t, x in zip(res["t0"], res["x0"])])
        return res


# =====================================================================================================
# Fault-aware evaluation
# =====================================================================================================
def fault_zone_metrics(pred, target, prox, thr=0.2):
    """How well does a prediction preserve the target INSIDE fault zones, compared with the background?
    pred/target/prox: (N,T,X).  lat_grad_ratio ~ 1 means fault offsets / lateral detail are as sharp as in the target."""
    m = prox > thr
    out = {}
    for name, mask in (("zone", m), ("background", ~m)):
        if mask.sum() < 50:
            out[f"corr_{name}"] = float("nan")
            out[f"amp_{name}"] = float("nan")
            continue
        p, t = pred[mask].astype(np.float64), target[mask].astype(np.float64)
        out[f"corr_{name}"] = float(np.corrcoef(p, t)[0, 1])
        out[f"amp_{name}"] = float((p * t).sum() / ((t ** 2).sum() + 1e-12))
    gp, gt = np.abs(np.diff(pred, axis=-1)), np.abs(np.diff(target, axis=-1))
    mz = m[..., 1:] & m[..., :-1]
    out["lat_grad_ratio_zone"] = float(gp[mz].mean() / (gt[mz].mean() + 1e-12)) if mz.sum() > 50 else float("nan")
    out["zone_pixel_frac"] = float(m.mean())
    return out
