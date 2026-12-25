"""Configuration and the per-well well-tie analysis (no plotting)."""

from __future__ import annotations

import copy
import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from seisres.welltie import io, logqc, reflectivity, tie, timedepth, wavelet
from seisres.welltie.gate import decision_gate


# --------------------------------------------------------------------------- configuration
@dataclass
class _LogQC:
    fill_min_len_m: float = 3.0
    linear_tol_us_m: float = 0.05
    rhob_range: tuple = (1600.0, 3000.0)
    vp_range: tuple = (1400.0, 7000.0)
    bit_size_in: float = 12.25
    max_washout_in: float = 2.0
    caliper_peg_in: float = 16.0
    exclude_caliper_missing: bool = False
    sonic_valid_top_m: float | None = None


@dataclass
class WellTieConfig:
    root: Path
    raw: dict
    log_qc: _LogQC = field(default_factory=_LogQC)
    qc_policy: str = "strict"            # strict (QC-good samples only) | legacy (any finite RHOB & DT)

    def __getattr__(self, item):           # flat access to YAML sections, e.g. cfg.gate, cfg.scan
        raw = self.__dict__.get("raw", {})
        if item in raw:
            return raw[item]
        raise AttributeError(item)

    @property
    def min_scoreable_lsq(self) -> int:
        return int(self.raw["lsq"]["min_scoreable"])

    def path(self, key: str) -> Path:
        return self.root / self.raw["paths"][key]

    def with_overrides(self, **kw) -> "WellTieConfig":
        """Return a copy; keys like 'tdr.method' or 'log_qc.max_washout_in' or 'qc_policy'."""
        new = copy.deepcopy(self)
        for k, v in kw.items():
            k = k.replace("__", ".")
            if k == "qc_policy":
                new.qc_policy = v
            elif k.startswith("log_qc."):
                setattr(new.log_qc, k.split(".", 1)[1], v)
            else:
                sec, key = k.split(".", 1)
                new.raw[sec][key] = v
        return new


def find_project_root(start: Path | None = None) -> Path:
    if os.environ.get("SEISRES_ROOT"):
        return Path(os.environ["SEISRES_ROOT"]).resolve()
    p = (start or Path.cwd()).resolve()
    for q in [p, *p.parents]:
        if (q / "pyproject.toml").exists() and (q / "seisres").is_dir():
            return q
    raise FileNotFoundError("Project root not found (set SEISRES_ROOT).")


def load_config(path: str | Path | None = None, root: Path | None = None) -> WellTieConfig:
    root = root or find_project_root()
    path = Path(path) if path else root / "configs/well_tie_f3.yaml"
    raw = yaml.safe_load(Path(path).read_text())
    lq = _LogQC(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in raw.get("log_qc", {}).items()})
    return WellTieConfig(root=root, raw=raw, log_qc=lq)


# --------------------------------------------------------------------------- inputs
def well_sources(cfg: WellTieConfig, well: str) -> dict:
    W = cfg.path("raw_wells_dir")
    od = cfg.path("opendtect_dir")
    tag = well.replace("-", "_")
    aux = cfg.raw.get("aux_las", {}).get(well)
    src = {
        "las": W / "Lasfiles" / f"{well}_logs.las",
        "aux_las": (W / aux) if aux else None,
        "checkshot": W / "Checkshot" / f"{well}_TD.txt",
        "track": W / "Track" / f"{well}.track",
        "markers": W / "Tops" / f"{well}_markers.txt",
        "dt_model_tvdss": W / "DT_model" / f"{well}_TD.txt",
        "opendtect_wlt": od / "WellInfo" / f"{well}.wlt",
        "opendtect_wlm": od / "WellInfo" / f"{well}.wlm",
        "seismic": cfg.path("seismic_dir") / f"{tag}_seismic_neighbourhood.npz",
        "horizons": cfg.path("horizons_csv"),
    }
    return src


def availability(cfg: WellTieConfig, wells=None) -> pd.DataFrame:
    rows = []
    for w in wells or cfg.raw["wells"]:
        s = well_sources(cfg, w)
        row = {"well": w}
        for k, p in s.items():
            row[k] = bool(p is not None and Path(p).exists())
        if row["las"]:
            d, _ = io.read_las(s["las"], {"rhob": "RHOB", "dt": "DT", "cali": "CALI"})
            row["las_has_caliper"] = "cali" in d and bool(np.isfinite(d.cali).any())
        rows.append(row)
    return pd.DataFrame(rows)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- analysis
def _logs(cfg, src):
    d, meta = io.read_las(src["las"], {"rhob": "RHOB", "dt": "DT", "gr": "GR", "ai": "AI", "cali": "CALI"})
    aux_rep = None
    if src["aux_las"] is not None and Path(src["aux_las"]).exists():
        a, ameta = io.read_las(src["aux_las"], {"cali": "CALI", "rhob": "RHOB", "dt": "DT:1", "dt_corr": "DT:2"})
        z = d.depth_m.to_numpy()
        tol = 0.6 * float(np.median(np.diff(z)))
        if "cali" in a:
            d["cali"] = logqc.map_aux_curve(z, a.depth_m.to_numpy(), a.cali.to_numpy(), tol)
        aux_rep = {"path": str(src["aux_las"]), "units": ameta["units"]}
        for c in ("rhob", "dt"):
            v = logqc.map_aux_curve(z, a.depth_m.to_numpy(), a[c].to_numpy(), tol)
            m = np.isfinite(v) & np.isfinite(d[c])
            aux_rep[f"{c}_median_abs_diff_vs_primary"] = float(np.median(np.abs(v[m] - d[c][m]))) if m.any() else None
            aux_rep[f"{c}_corr_vs_primary"] = float(np.corrcoef(v[m], d[c][m])[0, 1]) if m.sum() > 10 else None
        d.attrs["aux"] = a
    return d, meta, aux_rep


def _external_tdrs(src, ekb):
    out = {}
    if Path(src["opendtect_wlt"]).exists():
        a = io.read_opendtect_d2t(src["opendtect_wlt"])
        out["opendtect_wlt (sonic-integrated, MD)"] = (a[:, 0], a[:, 1])
    if Path(src["dt_model_tvdss"]).exists() and ekb is not None:
        a = io.read_two_column(src["dt_model_tvdss"])
        a = a[a[:, 0] > 0]
        out["DT_model (TVDSS+EKB -> MD)"] = (a[:, 0] + ekb, a[:, 1] / 1000.0)
    return out


def analyze_well(well: str, cfg: WellTieConfig, rng: np.random.Generator | None = None,
                 lateral: bool = True, verbose: bool = False) -> dict:
    rng = rng or np.random.default_rng(cfg.raw["seed"])
    src = well_sources(cfg, well)
    missing = [k for k in ("las", "checkshot", "seismic") if not Path(src[k]).exists()]
    if missing:
        raise FileNotFoundError(f"{well}: missing required inputs {missing}")
    R: dict = {"well": well, "sources": {k: (str(v) if v else None) for k, v in src.items()},
               "config": {"qc_policy": cfg.qc_policy, "tdr_method": cfg.tdr["method"],
                          "coverage_min": cfg.reflectivity["coverage_min"], "log_qc": vars(cfg.log_qc)}}
    R["input_sha256"] = {k: sha256(Path(v)) for k, v in src.items() if v and Path(v).is_file()}

    # ---- logs and QC
    d, meta, aux_rep = _logs(cfg, src)
    ekb = meta["ekb_m"]
    d, qrep = logqc.log_qc(d, cfg.log_qc)
    if cfg.qc_policy == "legacy":
        d["good"] = np.isfinite(d.rhob) & np.isfinite(d.dt) & (d.rhob > 0) & (d.dt > 0)
    qrep["policy"] = cfg.qc_policy
    R["logs"], R["las_meta"], R["aux_las"], R["logqc"] = d, meta, aux_rep, qrep
    R["flag_intervals"] = logqc.flag_intervals(d)

    # ---- time-depth
    cs = io.read_two_column(src["checkshot"])
    kz, kt, krep = timedepth.clean_knots(cs[:, 0], cs[:, 1])
    z, dt_log = d.depth_m.to_numpy(), d.dt.to_numpy()
    tdrs = {"checkshot_linear": timedepth.checkshot_linear(kz, kt),
            "sonic_drift": timedepth.sonic_drift(z, dt_log, kz, kt)}
    td = tdrs[cfg.tdr["method"]]
    markers = io.read_markers(src["markers"]) if Path(src["markers"]).exists() else pd.DataFrame(columns=["md_m", "name"])
    hz = pd.read_csv(src["horizons"]) if Path(src["horizons"]).exists() else pd.DataFrame()
    hz = hz[hz.well == well] if len(hz) else hz
    mis = {k: timedepth.marker_horizon_misfit(markers, hz, t, cfg.raw["horizon_marker_aliases"]) if len(hz) else pd.DataFrame()
           for k, t in tdrs.items()}
    drift = timedepth.drift_table(z, dt_log, kz, kt)
    ext = _external_tdrs(src, ekb)
    comp = pd.DataFrame({"md_m": kz, "checkshot_ms": kt * 1e3})
    for name, t in tdrs.items():
        comp[name + "_ms"] = t(kz) * 1e3
    for name, (ez, et) in ext.items():
        comp[name + "_ms"] = np.where((kz >= ez.min()) & (kz <= ez.max()), np.interp(kz, ez, et) * 1e3, np.nan)
    zi_all = 0.5 * (z[1:] + z[:-1])
    dd = (tdrs["sonic_drift"](zi_all) - tdrs["checkshot_linear"](zi_all)) * 1e3
    m_primary = mis[cfg.tdr["method"]]
    R["tdr"] = dict(knots=pd.DataFrame({"md_m": kz, "twt_s": kt}), knots_report=krep,
                    datum=timedepth.datum_check(ekb, kz, kt, cfg.raw.get("srd_m", 0.0)),
                    drift=drift, compare_at_knots=comp, marker_misfit=mis, tdrs=tdrs, external=ext,
                    sonic_minus_linear_ms=dict(p50=float(np.nanpercentile(np.abs(dd), 50)),
                                               p95=float(np.nanpercentile(np.abs(dd), 95)),
                                               max=float(np.nanmax(np.abs(dd)))),
                    max_abs_marker_misfit_ms=float(np.abs(m_primary.misfit_ms).max()) if len(m_primary) else None,
                    max_abs_d_drift_ms=float(np.nanmax(np.abs(drift.d_drift_ms))) if len(drift) > 1 else None,
                    sonic_drift_info=tdrs["sonic_drift"].info)

    # ---- reflectivity in time
    zi, rc, ok = logqc.reflectivity_depth(d)
    t_if = td(zi) * 1e3
    seis = io.read_seismic_neighbourhood(src["seismic"])
    st, dts = seis["times_ms"], seis["dt_ms"]
    r, valid, rinfo = reflectivity.to_seismic_grid(t_if, rc, ok, st, cfg.reflectivity["coverage_min"],
                                                   method=cfg.reflectivity.get("method", "sinc"))
    # tie window = interval where the log provides impedance at all (finite RHOB and DT), whatever its QC
    ai = d.ai_calc.to_numpy()
    has_log = np.isfinite(t_if) & np.isfinite(ai[1:]) & np.isfinite(ai[:-1])
    t_lo, t_hi = np.nanmin(t_if[has_log]), np.nanmax(t_if[has_log])
    win = (st >= t_lo) & (st <= t_hi)
    vi = np.flatnonzero(valid)
    rinfo.update(window_ms=[float(t_lo), float(t_hi)], n_window=int(win.sum()),
                 frac_window_valid=float(valid[win].mean()) if win.any() else 0.0,
                 valid_range_ms=[float(st[vi[0]]), float(st[vi[-1]])] if len(vi) else None)
    r0 = np.where(valid, r, 0.0)
    obs = np.full(len(st), np.nan)
    obs[win] = seis["center"][win] - np.mean(seis["center"][win])
    R["seismic"] = dict(times_ms=st, dt_ms=dts, inline=seis["inline"], crossline=seis["crossline"],
                        distance_m=seis["distance_m"], center=seis["center"], obs=obs, window=win,
                        n_neighbour_traces=len(seis["traces"]), sections={k: seis[k] for k in seis if "section" in k})
    R["reflectivity"] = dict(t_if_ms=t_if, rc=rc, ok=ok, zi=zi, r=r, r0=r0, valid=valid, **rinfo)

    # ---- statistical wavelet (window-limited) and aliasing check
    Ls = int(cfg.wavelet["stat_length"])
    loc = [tr[win] for tr in seis["traces"].values()] or [seis["center"][win]]
    w_stat = wavelet.stat_wavelet(loc, dts, Ls, nperseg=int(cfg.wavelet["stat_nperseg"]))
    R["w_stat"] = w_stat
    R["aliasing"] = reflectivity.aliasing_check(t_if, rc, ok, st, r, valid, w_stat, dts)
    fS, WS = wavelet.spectrum(w_stat, dts)
    R["w_stat_band"] = wavelet.band_metrics(fS, np.abs(WS), 6.0)

    # ---- low-dimensional tie: phase x shift scan with family-wise null
    scfg = cfg.scan
    phases = np.arange(-180, 180, int(scfg["phase_step_deg"]))
    shifts = np.arange(-int(scfg["max_shift_samples"]), int(scfg["max_shift_samples"]) + 1)
    M_scan = tie.energy_support(valid, w_stat, float(scfg.get("support_eps", 0.05)))
    sc = tie.phase_shift_scan(w_stat, r0, M_scan, obs, phases, shifts, int(scfg["n_perm"]), int(scfg["n_boot"]),
                              block=Ls, min_shift=Ls, rng=rng)
    if not sc.get("insufficient"):
        sc["best_shift_ms"] = sc["best_shift_samples"] * dts
        sc["boot_phase_ci90"] = _circ_ci(sc["boot_phase"])
    R["scan"] = sc
    R["polarity"] = tie.polarity_verdict(sc, cfg.gate["max_p"])

    # ---- data-driven LS wavelet with nested CV (only when there is enough data)
    lcfg = cfg.lsq
    grid = [(L, a, b) for L in lcfg["wavelet_lengths"] for a in lcfg["ridge_values"] for b in lcfg["smooth_values"]]
    Lmax = max(lcfg["wavelet_lengths"])
    n_score = int((tie.support(valid, Lmax) & np.isfinite(obs)).sum())
    ls = {"n_scoreable": n_score}
    if n_score < cfg.min_scoreable_lsq:
        ls.update(run=False, reason=f"NOT RUN: {n_score} scoreable samples < {cfg.min_scoreable_lsq}")
    else:
        ls.update(_run_lsq(r0, valid, obs, grid, lcfg, rng, dts))
    R["lsq"] = ls

    # ---- coherence (OOF if available, else best-scan synthetic)
    pred = ls["oof_series"] if ls.get("run") else _scan_synthetic(R)
    R["coherence"] = tie.coherence_summary(obs, pred, dts) if pred is not None else None

    # ---- lateral neighbourhood
    R["lateral"] = _lateral(R, cfg, phases, shifts) if lateral else {"centre_percentile": np.nan}

    # ---- velocity for resolution numbers (median interval velocity of the sonic in the valid window)
    vp = d.vp.to_numpy()[d.good.to_numpy(bool)]
    R["v_median_good_m_s"] = float(np.nanmedian(vp)) if vp.size else np.nan

    # ---- summary and gate
    R["summary"] = _summary(R, cfg)
    R["gate"], R["verdict"] = decision_gate(R["summary"], cfg)
    return R


def _circ_ci(deg: np.ndarray, q=(5, 95)) -> list[float]:
    """Percentile interval of angles after centring on their circular mean."""
    a = np.deg2rad(deg)
    mu = np.angle(np.mean(np.exp(1j * a)))
    rel = np.rad2deg(np.angle(np.exp(1j * (a - mu))))
    lo, hi = np.percentile(rel, q)
    m = np.rad2deg(mu)
    return [float(m + lo), float(m), float(m + hi)]


def _scan_synthetic(R):
    sc = R["scan"]
    if sc.get("insufficient"):
        return None
    s = tie.synth(R["reflectivity"]["r0"], wavelet.rotate(R["w_stat"], sc["best_phase_deg"]))
    idx = np.flatnonzero(sc["mask"])
    out = np.full(len(s), np.nan)
    out[idx + sc["best_shift_samples"]] = s[idx]       # synthetic moved to later time by the best shift
    return out


def _run_lsq(r0, valid, obs, grid, lcfg, rng, dts) -> dict:
    nc = tie.nested_cv(r0, valid, obs, grid, int(lcfg["n_outer"]), int(lcfg["n_inner"]), float(lcfg["purge_factor"]))
    if nc is None:
        return dict(run=False, reason="NOT RUN: nested CV could not fit all folds")
    oof = nc["oof"]
    m = np.isfinite(oof)
    st = tie.residual_stats(obs, oof, m)
    Lsel = int(np.median(nc["folds"].length))
    ci, boot = tie.block_bootstrap_corr(obs, oof, m, Lsel, int(lcfg["n_boot"]), rng)
    p, nulls, _ = tie.circular_null(obs, oof, m, int(lcfg["n_perm"]), Lsel, rng)
    st.update(ci95=list(ci), p_circular=p, n_eff=tie.effective_n(obs[m], oof[m]), bootstrap_block=Lsel)
    Lc = min(L for L, _ in nc["wavelets"])
    W = np.array([w[len(w) // 2 - Lc // 2: len(w) // 2 + Lc // 2 + 1] for _, w in nc["wavelets"]])
    C = np.corrcoef(W)
    iu = np.triu_indices(len(W), 1)
    # final in-sample wavelet: one-SE selection on a single-level CV over all rows (labelled in-sample)
    common = tie.support(valid, max(g[0] for g in grid)) & np.isfinite(obs)
    gflat = tie.grid_search(r0, valid, obs, grid, common, tie.contiguous_blocks(common, int(lcfg["n_outer"])),
                            float(lcfg["purge_factor"]))
    sel, best = tie.select_one_se(gflat)
    L, a, b = int(sel.length), float(sel.ridge), float(sel.smooth)
    X = tie.design(r0, L // 2)
    sup = tie.support(valid, L) & np.isfinite(obs)
    w_final = tie.fit_wavelet(X, obs, sup, a, b)
    insample = tie.ncorr(obs, X @ w_final, sup)
    return dict(run=True, nested=nc, oof=st, oof_series=oof, fold_wavelet_corr=float(np.mean(C[iu])),
                grid_flat=gflat, selected=dict(length=L, ridge=a, smooth=b),
                flat_best=dict(length=int(best.length), ridge=float(best.ridge), smooth=float(best.smooth),
                               mean_fold_corr=float(best.mean_fold_corr)),
                flat_selected_mean_fold_corr=float(sel.mean_fold_corr),
                w_final=w_final, insample_corr=insample, phase=wavelet.phase_summary(w_final, dts))


def _lateral(R, cfg, phases, shifts) -> dict:
    """Per-trace best |r| of the same fixed-wavelet scan (no null; diagnostic only)."""
    src = io.read_seismic_neighbourhood(R["sources"]["seismic"])
    win, r0 = R["seismic"]["window"], R["reflectivity"]["r0"]
    sc = R["scan"]
    if sc.get("insufficient"):
        return {"df": pd.DataFrame(), "centre_percentile": np.nan}
    jc = int(np.flatnonzero(np.asarray(shifts) == sc["best_shift_samples"])[0])
    ic = int(np.flatnonzero(np.asarray(phases) == ((sc["best_phase_deg"] + 180) % 360 - 180))[0]) \
        if ((sc["best_phase_deg"] + 180) % 360 - 180) in phases else None
    rows = []
    for key, tr in src["traces"].items():
        il, xl = io.parse_trace_key(key)
        if abs(il - src["inline"]) > 2 or abs(xl - src["crossline"]) > 2:
            continue
        o = np.full(len(tr), np.nan)
        o[win] = tr[win] - tr[win].mean()
        g = tie.phase_shift_scan(R["w_stat"], r0, sc["mask"], o, phases, shifts, 0, 0, 2, 2, np.random.default_rng(0))
        if g.get("insufficient"):
            continue
        rows.append(dict(inline=il, crossline=xl, best_abs_corr=g["best_abs_corr"], best_phase_deg=g["best_phase_deg"],
                         best_shift_ms=g["best_shift_samples"] * R["seismic"]["dt_ms"],
                         corr_at_centre_params=float(g["grid"][ic, jc]) if ic is not None else np.nan))
    df = pd.DataFrame(rows)
    if df.empty:
        return {"df": df, "centre_percentile": np.nan}
    is_c = (df.inline == src["inline"]) & (df.crossline == src["crossline"])
    oth = df[~is_c]
    c = float(df[is_c].best_abs_corr.iloc[0]) if is_c.any() else np.nan
    return {"df": df, "centre_best_abs_corr": c, "median_other": float(oth.best_abs_corr.median()),
            "centre_percentile": float(np.mean(oth.best_abs_corr <= c)) if len(oth) else np.nan}


def _summary(R, cfg) -> dict:
    sc = R["scan"]
    ls = R["lsq"]
    w_for_res = ls["phase"]["f_peak_hz"] if ls.get("run") else R["w_stat_band"]["f_peak_hz"]
    return dict(
        well=R["well"], seismic=dict(inline=R["seismic"]["inline"], crossline=R["seismic"]["crossline"],
                                     distance_m=R["seismic"]["distance_m"], dt_ms=R["seismic"]["dt_ms"]),
        logqc=R["logqc"], tdr=dict(method=cfg.tdr["method"], datum=R["tdr"]["datum"], knots=R["tdr"]["knots_report"],
                                   max_abs_marker_misfit_ms=R["tdr"]["max_abs_marker_misfit_ms"],
                                   max_abs_d_drift_ms=R["tdr"]["max_abs_d_drift_ms"],
                                   sonic_minus_linear_ms=R["tdr"]["sonic_minus_linear_ms"]),
        reflectivity={k: R["reflectivity"][k] for k in ("method", "coverage_min", "n_grid", "n_valid", "window_ms", "n_window",
                                                        "frac_window_valid", "valid_range_ms", "median_interfaces_per_bin")},
        aliasing=R["aliasing"], w_stat_band=R["w_stat_band"],
        scan={k: sc.get(k) for k in ("n", "best_phase_deg", "best_shift_samples", "best_shift_ms", "best_abs_corr",
                                     "p_familywise", "corr_zero_phase_zero_shift", "p_zero_phase_zero_shift",
                                     "ci90_corr_zero_phase_zero_shift", "p_min_attainable", "n_null_shifts",
                                     "frac_boot_reversed", "boot_phase_ci90", "insufficient")},
        polarity=R["polarity"],
        lsq={k: v for k, v in ls.items() if k in ("run", "reason", "n_scoreable", "oof", "fold_wavelet_corr", "selected",
                                                   "flat_best", "flat_selected_mean_fold_corr", "insample_corr", "phase")},
        coherence_band_hz=None if R["coherence"] is None else R["coherence"]["band"],
        lateral={k: v for k, v in R["lateral"].items() if k != "df"},
        resolution=wavelet.resolution_summary(R["v_median_good_m_s"], w_for_res))


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, pd.DataFrame):
        return to_jsonable(o.to_dict(orient="records"))
    if isinstance(o, Path):
        return str(o)
    return o
