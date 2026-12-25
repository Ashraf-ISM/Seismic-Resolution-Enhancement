"""Tasks 3 & 4: Well-log QC, reflectivity & synthetic seismograms, and regularized LSQ well-based wavelet estimation.

Key design choices (scientific integrity)
-----------------------------------------
1. No silent extrapolation: reflectivity is computed ONLY between adjacent QC-good log samples
   within the checkshot depth bounds ``[kz_min, kz_max]``.
2. Transparent dual-TDR reporting:
     - TDR-A (``checkshot_sonic_drift``): checkshot-calibrated sonic from ``Checkshot/*_TD.txt``.
     - TDR-B (``opendtect_wlt``): OpendTect stored ``Integrated Depth/Time Model`` (verified pure
       sonic integration over 600-1300 m with std 0.00-2.75 ms; top anchor provenance noted).
   Both are preserved and evaluated side by side — neither is silently substituted for the other.
3. Independent-well validation:
     - Single-well regularized LSQ wavelets (reported as in-sample + within-well purged blocked CV).
     - Leave-One-Well-Out (LOWO) joint LSQ wavelets: trained on 3 wells, tested strictly out-of-well
       on the 4th well with FIXED 0 ms shift (both fixed pre-specified regularization and nested
       3-well inner LOWO selection to prevent hyperparameter leakage).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

from seisres.welltie import io as wt_io
from seisres.welltie import logqc, pipeline, reflectivity, tie, timedepth
from seisres.welltie import wavelet as wt_wavelet

try:
    from scripts.statistical_wavelet import resample_wavelet_4ms_to_2ms
except ImportError:
    from statistical_wavelet import resample_wavelet_4ms_to_2ms

WELLS = ["F02-1", "F03-2", "F03-4", "F06-1"]
PRIMARY_WIN = (600.0, 1300.0)
TDR_MODES = ["checkshot_sonic_drift", "opendtect_wlt"]


def build_tdr(well: str, cfg: pipeline.WellTieConfig, d: pd.DataFrame, ekb: float, tdr_mode: str):
    """Build TimeDepth object and return (td, kz, kt, provenance_note)."""
    src = pipeline.well_sources(cfg, well)
    cs = wt_io.read_two_column(src["checkshot"])
    kz, kt, _ = timedepth.clean_knots(cs[:, 0], cs[:, 1])
    z = d.depth_m.to_numpy()
    dt_log = d.dt.to_numpy()

    if tdr_mode == "checkshot_sonic_drift":
        td = timedepth.sonic_drift(z, dt_log, kz, kt)
        note = "Sonic-integrated TWT linearly drift-corrected to Checkshot/*_TD.txt knots; clipped to [kz_min, kz_max]."
    elif tdr_mode == "checkshot_linear":
        td = timedepth.checkshot_linear(kz, kt)
        note = "Piecewise-linear interpolation between Checkshot/*_TD.txt knots."
    elif tdr_mode == "opendtect_wlt":
        wlt = wt_io.read_opendtect_d2t(src["opendtect_wlt"])
        o = np.argsort(wlt[:, 0])
        wlt = wlt[o]
        _, ui = np.unique(wlt[:, 0], return_index=True)
        wlt = wlt[ui]
        td = timedepth.TimeDepth("opendtect_wlt", wlt[:, 0], wlt[:, 1], float(wlt[0, 0]), float(wlt[-1, 0]), {})
        note = "OpendTect Integrated Depth/Time Model (.wlt); pure sonic integration over 600-1300 m, top anchor from OpendTect."
    elif tdr_mode == "DT_model":
        dtm = wt_io.read_two_column(src["dt_model_tvdss"])
        dtm = dtm[dtm[:, 0] > 0]
        td = timedepth.TimeDepth(
            "DT_model",
            dtm[:, 0] + ekb,
            dtm[:, 1] / 1000.0,
            float(dtm[0, 0] + ekb),
            float(dtm[-1, 0] + ekb),
            {},
        )
        note = "DT_model/*_TD.txt (TVDSS + LAS EKB)."
    else:
        raise ValueError(f"Unknown tdr_mode: {tdr_mode!r}")
    return td, kz, kt, note


def prepare_well_data(
    well: str,
    cfg: pipeline.WellTieConfig,
    tdr_mode: str = "checkshot_sonic_drift",
    clip_to_checkshot: bool = True,
    w_stat_ref: np.ndarray | None = None,
) -> dict:
    """Task 3: QC logs, build TDR without silent extrapolation, compute sinc-resampled reflectivity."""
    src = pipeline.well_sources(cfg, well)
    d, meta, aux = pipeline._logs(cfg, src)
    ekb = float(meta["ekb_m"])
    d, qrep = logqc.log_qc(d, cfg.log_qc)

    td, kz, kt, tdr_note = build_tdr(well, cfg, d, ekb, tdr_mode)
    zi, rc, ok_log = logqc.reflectivity_depth(d)

    # Enforce strict checkshot depth bounds (no extrapolation past deepest checkshot knot)
    in_cs_bounds = (zi >= kz[0]) & (zi <= kz[-1])
    ok = ok_log & in_cs_bounds if clip_to_checkshot else ok_log.copy()
    n_excluded_extrap = int((ok_log & ~in_cs_bounds).sum())

    t_if_ms = td(zi) * 1e3
    seis = wt_io.read_seismic_neighbourhood(src["seismic"])
    st, dts = seis["times_ms"], seis["dt_ms"]

    r, valid, rinfo = reflectivity.to_seismic_grid(
        t_if_ms, rc, ok, st, coverage_min=float(cfg.reflectivity["coverage_min"]), method="sinc"
    )
    r0 = np.where(valid, r, 0.0)

    # Observed center trace demeaned over the common seismic body (400-1600 ms)
    body_mask = (st >= 400.0) & (st <= 1600.0) & np.isfinite(seis["center"])
    obs = seis["center"] - float(np.mean(seis["center"][body_mask]))

    # Aliasing verification against exact continuous-time synthetic
    alias = None
    if w_stat_ref is not None:
        alias = reflectivity.aliasing_check(t_if_ms, rc, ok, st, r, valid, w_stat_ref, dts)

    # Reflectivity spectrum vs seismic spectrum (demonstrating blue reflectivity effect)
    sel_r = valid & (st >= PRIMARY_WIN[0]) & (st <= PRIMARY_WIN[1])
    # Longest contiguous valid segment or zero-filled inside 600-1300 ms
    m_win = (st >= PRIMARY_WIN[0]) & (st <= PRIMARY_WIN[1])
    fs = 1000.0 / dts
    f_r, p_r = welch(r0[m_win], fs=fs, window="hann", nperseg=min(64, int(m_win.sum())), noverlap=32)
    f_s, p_s = welch(obs[m_win], fs=fs, window="hann", nperseg=min(64, int(m_win.sum())), noverlap=32)
    bm_r = wt_wavelet.band_metrics(f_r, np.sqrt(np.maximum(p_r, 0.0)), drop_db=6.0)

    vi = np.flatnonzero(valid)
    return {
        "well": well,
        "tdr_mode": tdr_mode,
        "tdr_note": tdr_note,
        "clip_to_checkshot": clip_to_checkshot,
        "n_interfaces_excluded_extrap": n_excluded_extrap,
        "ekb_m": ekb,
        "logs_df": d,
        "qrep": qrep,
        "kz": kz,
        "kt": kt,
        "zi": zi,
        "rc_depth": rc,
        "ok_depth": ok,
        "t_if_ms": t_if_ms,
        "times_ms": st,
        "dt_ms": dts,
        "r": r,
        "r0": r0,
        "valid": valid,
        "rinfo": rinfo,
        "valid_time_range_ms": [float(st[vi[0]]), float(st[vi[-1]])] if len(vi) else [np.nan, np.nan],
        "n_valid_total": int(valid.sum()),
        "n_valid_600_1300": int(sel_r.sum()),
        "obs": obs,
        "obs_raw": seis["center"],
        "inline": int(seis["inline"]),
        "crossline": int(seis["crossline"]),
        "aliasing": alias,
        "spec_f_hz": f_r,
        "spec_r_amp": np.sqrt(np.maximum(p_r, 0.0)),
        "spec_s_amp": np.sqrt(np.maximum(p_s, 0.0)),
        "r_band_metrics": bm_r,
    }


def fit_joint_lsq(
    X_list: list[np.ndarray],
    y_list: list[np.ndarray],
    L: int,
    ridge: float,
    smooth: float,
) -> np.ndarray:
    """Regularized least-squares wavelet on stacked multi-well design rows."""
    Xt = np.vstack(X_list)
    yt = np.concatenate(y_list)
    h = L // 2
    G = Xt.T @ Xt
    b = Xt.T @ yt
    sc = float(np.trace(G) / L)
    lags = np.arange(L) - h
    edge = 1.0 + 4.0 * (np.abs(lags) / max(h, 1)) ** 2
    D2 = np.diff(np.eye(L), n=2, axis=0)
    reg = sc * (ridge * np.diag(edge) + smooth * (D2.T @ D2) / 16.0)
    return np.linalg.solve(G + reg, b)


def build_lsq_matrices(
    wdata: dict[str, dict],
    L: int,
    t_window: tuple[float, float] | None = PRIMARY_WIN,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """Build per-well (X, y_unit_rms, support_mask, y_std) so each well has comparable scale."""
    h = L // 2
    out = {}
    for w, wd in wdata.items():
        X = tie.design(wd["r0"], h)
        sup = tie.support(wd["valid"], L) & np.isfinite(wd["obs"])
        if t_window is not None:
            sup = sup & (wd["times_ms"] >= t_window[0]) & (wd["times_ms"] <= t_window[1])
        std_y = float(np.std(wd["obs"][sup])) if sup.sum() >= 5 else float(np.nanstd(wd["obs"]))
        y_norm = wd["obs"] / (std_y + 1e-30)
        out[w] = (X, y_norm, sup, std_y)
    return out


def run_lsq_suite(
    wdata: dict[str, dict],
    L: int = 31,
    ridge: float = 0.5,
    smooth: float = 0.5,
    t_window: tuple[float, float] | None = PRIMARY_WIN,
    seed: int = 42,
) -> dict:
    """Run single-well, within-well purged blocked CV, joint 4-well, fixed-reg LOWO, and nested LOWO."""
    mats = build_lsq_matrices(wdata, L, t_window=t_window)
    dts = 4.0
    rng = np.random.default_rng(seed)

    # 1. Single-well LSQ + within-well purged blocked CV
    single_wavs = {}
    single_rows = []
    for w in WELLS:
        X, yn, sup, std_y = mats[w]
        n_sup = int(sup.sum())
        if n_sup < max(30, 2 * L):
            single_rows.append(dict(well=w, n_sup=n_sup, status="INSUFFICIENT_SAMPLES"))
            continue
        ww = fit_joint_lsq([X[sup]], [yn[sup]], L, ridge, smooth)
        ww_norm = ww / (np.max(np.abs(ww)) + 1e-30)
        single_wavs[w] = ww_norm
        syn_in = X @ ww
        r_in = tie.ncorr(yn, syn_in, sup)
        ph = wt_wavelet.phase_summary(ww_norm, dts)

        # Within-well purged blocked CV (5 blocks) if enough samples
        oof_r = np.nan
        fold_w_corr = np.nan
        if n_sup >= 100:
            blocks = tie.contiguous_blocks(sup, 5)
            cv = tie.cv_run(
                wdata[w]["r0"],
                wdata[w]["valid"]
                & (
                    (wdata[w]["times_ms"] >= t_window[0]) & (wdata[w]["times_ms"] <= t_window[1])
                    if t_window is not None
                    else True
                ),
                yn,
                L,
                ridge,
                smooth,
                sup,
                blocks,
                purge_factor=1.0,
            )
            if cv is not None:
                oof_r = tie.ncorr(yn, cv["oof"])
                Cw = np.corrcoef(cv["wavelets"])
                iu = np.triu_indices(len(Cw), 1)
                fold_w_corr = float(np.mean(Cw[iu]))

        single_rows.append(
            dict(
                well=w,
                n_sup=n_sup,
                status="OK",
                r_insample=r_in,
                r_within_well_oof=oof_r,
                within_well_fold_wav_corr=fold_w_corr,
                f_peak_hz=ph["f_peak_hz"],
                f_centroid_hz=ph["f_centroid_hz"],
                phi0_deg=ph["phi0_deg"],
                phi0_effective_deg=ph["phi0_effective_deg"],
                tau_ms=ph["tau_ms"],
                peak_lag_ms=ph["peak_lag_ms"],
                polarity_reversed=ph["polarity_reversed"],
            )
        )

    # Pairwise correlation among single-well LSQ wavelets
    wkeys = [w for w in WELLS if w in single_wavs]
    pair_df = pd.DataFrame(
        np.corrcoef([single_wavs[w] for w in wkeys]), index=wkeys, columns=wkeys
    ) if len(wkeys) >= 2 else pd.DataFrame()

    # 2. Pooled 4-well joint LSQ wavelet (all 4 wells combined; in-sample diagnostic)
    Xt_all = [mats[w][0][mats[w][2]] for w in WELLS if mats[w][2].sum() > 0]
    yt_all = [mats[w][1][mats[w][2]] for w in WELLS if mats[w][2].sum() > 0]
    w_joint_raw = fit_joint_lsq(Xt_all, yt_all, L, ridge, smooth)
    w_joint_norm = w_joint_raw / (np.max(np.abs(w_joint_raw)) + 1e-30)
    joint_phase = wt_wavelet.phase_summary(w_joint_norm, dts)

    # 3. Leave-One-Well-Out (LOWO) fixed regularization (zero leakage across wells!)
    lowo_wavs = {}
    lowo_rows = []
    lowo_synthetics = {}
    for te in WELLS:
        Xtr = [mats[tr][0][mats[tr][2]] for tr in WELLS if tr != te and mats[tr][2].sum() > 0]
        ytr = [mats[tr][1][mats[tr][2]] for tr in WELLS if tr != te and mats[tr][2].sum() > 0]
        w_lo = fit_joint_lsq(Xtr, ytr, L, ridge, smooth)
        w_lo_norm = w_lo / (np.max(np.abs(w_lo)) + 1e-30)
        lowo_wavs[te] = w_lo_norm

        wd = wdata[te]
        X_te, y_te, _, std_y = mats[te]
        M_ev = tie.energy_support(wd["valid"], w_lo_norm, 0.05) & np.isfinite(wd["obs"])
        if t_window is not None:
            M_ev = M_ev & (wd["times_ms"] >= t_window[0]) & (wd["times_ms"] <= t_window[1])
        s_raw = tie.synth(wd["r0"], w_lo_norm)
        # Single positive scalar amplitude fit on M_ev (preserves sign/polarity!)
        o_m, s_m = wd["obs"][M_ev], s_raw[M_ev]
        scale_signed = float((o_m @ s_m) / (s_m @ s_m + 1e-30))
        scale_pos = max(scale_signed, 0.0)
        # For NRMSE without flipping sign, use positive scale = std(o)/std(s)
        scale_std = float(np.std(o_m) / (np.std(s_m) + 1e-30))
        s_scaled = s_raw * scale_std
        res_st = tie.residual_stats(wd["obs"], s_scaled, M_ev)
        p_circ, _, c0 = tie.circular_null(wd["obs"], s_raw, M_ev, 2000, L, np.random.default_rng(seed))
        ci95, _ = tie.block_bootstrap_corr(wd["obs"], s_raw, M_ev, L, 1000, np.random.default_rng(seed))
        ph_lo = wt_wavelet.phase_summary(w_lo_norm, dts)
        lowo_synthetics[te] = s_raw
        lowo_rows.append(
            dict(
                held_out_well=te,
                n_eval=int(M_ev.sum()),
                r_lowo=c0,
                p_circular=p_circ,
                ci95_lo=float(ci95[0]),
                ci95_hi=float(ci95[1]),
                nrms_std_scaled=res_st["nrms"],
                amp_ratio_ls=scale_signed,
                f_peak_hz=ph_lo["f_peak_hz"],
                f_centroid_hz=ph_lo["f_centroid_hz"],
                phi0_deg=ph_lo["phi0_deg"],
                phi0_effective_deg=ph_lo["phi0_effective_deg"],
                tau_ms=ph_lo["tau_ms"],
                polarity_reversed=ph_lo["polarity_reversed"],
            )
        )

    # 4. Nested LOWO regularization selection (proves no hyperparameter leakage)
    reg_grid = [(r_v, s_v) for r_v in (0.1, 0.5, 1.0, 2.0) for s_v in (0.1, 0.5, 1.0, 2.0)]
    nested_rows = []
    for te in WELLS:
        tr_wells = [w for w in WELLS if w != te]
        best_score = -np.inf
        best_pair = (ridge, smooth)
        for rv, sv in reg_grid:
            inner_rs = []
            for val_w in tr_wells:
                in_tr = [w for w in tr_wells if w != val_w]
                w_in = fit_joint_lsq(
                    [mats[w][0][mats[w][2]] for w in in_tr],
                    [mats[w][1][mats[w][2]] for w in in_tr],
                    L,
                    rv,
                    sv,
                )
                wd_v = wdata[val_w]
                Mv = tie.energy_support(wd_v["valid"], w_in, 0.05) & np.isfinite(wd_v["obs"])
                if t_window is not None:
                    Mv &= (wd_v["times_ms"] >= t_window[0]) & (wd_v["times_ms"] <= t_window[1])
                inner_rs.append(tie.ncorr(wd_v["obs"], tie.synth(wd_v["r0"], w_in), Mv))
            sc_mean = float(np.nanmean(inner_rs))
            if sc_mean > best_score:
                best_score = sc_mean
                best_pair = (rv, sv)
        w_n = fit_joint_lsq(
            [mats[w][0][mats[w][2]] for w in tr_wells],
            [mats[w][1][mats[w][2]] for w in tr_wells],
            L,
            best_pair[0],
            best_pair[1],
        )
        w_n /= np.max(np.abs(w_n)) + 1e-30
        wd = wdata[te]
        M_ev = tie.energy_support(wd["valid"], w_n, 0.05) & np.isfinite(wd["obs"])
        if t_window is not None:
            M_ev &= (wd["times_ms"] >= t_window[0]) & (wd["times_ms"] <= t_window[1])
        p_n, _, r_n = tie.circular_null(wd["obs"], tie.synth(wd["r0"], w_n), M_ev, 2000, L, np.random.default_rng(seed))
        nested_rows.append(
            dict(
                held_out_well=te,
                selected_ridge=best_pair[0],
                selected_smooth=best_pair[1],
                inner_mean_r=best_score,
                outer_r_lowo=r_n,
                outer_p_circular=p_n,
            )
        )

    # 5. Regularization & length sensitivity grid (LOWO mean r)
    sens_rows = []
    for L_test in (21, 31, 41):
        mats_L = build_lsq_matrices(wdata, L_test, t_window=t_window)
        for rv, sv in [(0.1, 0.1), (0.5, 0.5), (1.0, 1.0), (2.0, 2.0)]:
            rs_te = []
            for te in WELLS:
                w_lo = fit_joint_lsq(
                    [mats_L[tr][0][mats_L[tr][2]] for tr in WELLS if tr != te],
                    [mats_L[tr][1][mats_L[tr][2]] for tr in WELLS if tr != te],
                    L_test,
                    rv,
                    sv,
                )
                wd = wdata[te]
                M_ev = tie.energy_support(wd["valid"], w_lo, 0.05) & np.isfinite(wd["obs"])
                if t_window is not None:
                    M_ev &= (wd["times_ms"] >= t_window[0]) & (wd["times_ms"] <= t_window[1])
                rs_te.append(tie.ncorr(wd["obs"], tie.synth(wd["r0"], w_lo), M_ev))
            sens_rows.append(
                dict(
                    length=L_test,
                    length_ms=L_test * 4.0,
                    ridge=rv,
                    smooth=sv,
                    r_F02_1=rs_te[0],
                    r_F03_2=rs_te[1],
                    r_F03_4=rs_te[2],
                    r_F06_1=rs_te[3],
                    mean_lowo_r=float(np.nanmean(rs_te)),
                )
            )

    return {
        "single_wavs": single_wavs,
        "single_df": pd.DataFrame(single_rows),
        "pairwise_df": pair_df,
        "w_joint_norm": w_joint_norm,
        "joint_phase": joint_phase,
        "lowo_wavs": lowo_wavs,
        "lowo_df": pd.DataFrame(lowo_rows),
        "lowo_synthetics": lowo_synthetics,
        "nested_lowo_df": pd.DataFrame(nested_rows),
        "reg_sensitivity_df": pd.DataFrame(sens_rows),
    }


def run_tasks3_and_4(root: Path, out_dir: Path, seed: int = 42) -> dict:
    cfg = pipeline.load_config(root=root)
    wav_dir = out_dir / "wavelets"
    syn_dir = out_dir / "synthetics"
    tab_dir = out_dir / "tables"
    for p in (wav_dir, syn_dir, tab_dir):
        p.mkdir(parents=True, exist_ok=True)

    # Load Task 2 statistical wavelet + OpendTect stat_120 + Ricker references
    w_stat_pos = np.load(wav_dir / "stat_pooled_600_1300ms_4ms.npy")
    w_od_raw = np.array(
        [
            float(x)
            for x in (root / "data/f3/raw/opendtect/Seismics/stat_120.wvlt")
            .read_text()
            .split("!")[-2]
            .splitlines()
            if x.strip()
        ]
    )
    w_od_neg = w_od_raw / np.max(np.abs(w_od_raw))
    w_ricker30 = wt_wavelet.ricker(30.0, 4.0, 31)
    w_ricker35 = wt_wavelet.ricker(35.0, 4.0, 31)
    w_ricker40 = wt_wavelet.ricker(40.0, 4.0, 31)

    all_wdata: dict[str, dict[str, dict]] = {}
    all_lsq: dict[str, dict] = {}
    t3_rows = []
    t4_single_frames = []
    t4_lowo_frames = []
    t4_nested_frames = []
    t4_sens_frames = []
    t4_wavelet_comp_rows = []

    t_ms_31 = (np.arange(31) - 15) * 4.0

    for tdr_mode in TDR_MODES:
        wdata = {
            w: prepare_well_data(w, cfg, tdr_mode=tdr_mode, clip_to_checkshot=True, w_stat_ref=w_stat_pos)
            for w in WELLS
        }
        all_wdata[tdr_mode] = wdata

        # Task 3 summary rows
        for w in WELLS:
            wd = wdata[w]
            t3_rows.append(
                dict(
                    tdr_mode=tdr_mode,
                    well=w,
                    frac_log_good=round(wd["qrep"]["frac_good"], 4),
                    caliper_qc=bool(wd["qrep"]["caliper_available"]),
                    n_interfaces_excluded_extrap=wd["n_interfaces_excluded_extrap"],
                    n_grid_valid_total=wd["n_valid_total"],
                    n_grid_valid_600_1300=wd["n_valid_600_1300"],
                    valid_t_min_ms=wd["valid_time_range_ms"][0],
                    valid_t_max_ms=wd["valid_time_range_ms"][1],
                    aliasing_rel_l2=wd["aliasing"]["rel_l2_error"] if wd["aliasing"] else np.nan,
                    aliasing_corr=wd["aliasing"]["corr"] if wd["aliasing"] else np.nan,
                    refl_f_peak_hz=wd["r_band_metrics"]["f_peak_hz"],
                    refl_f_centroid_hz=wd["r_band_metrics"]["f_centroid_hz"],
                )
            )

        # Task 4 LSQ suite on common target window 600-1300 ms
        lsq = run_lsq_suite(wdata, L=31, ridge=0.5, smooth=0.5, t_window=PRIMARY_WIN, seed=seed)
        all_lsq[tdr_mode] = lsq

        for df_key, bucket in [
            ("single_df", t4_single_frames),
            ("lowo_df", t4_lowo_frames),
            ("nested_lowo_df", t4_nested_frames),
            ("reg_sensitivity_df", t4_sens_frames),
        ]:
            df_tmp = lsq[df_key].copy()
            df_tmp.insert(0, "tdr_mode", tdr_mode)
            bucket.append(df_tmp)

        lsq["pairwise_df"].to_csv(tab_dir / f"task4_lsq_pairwise_corr_{tdr_mode}.csv")

        # Save joint & LOWO wavelets (4 ms and 2 ms)
        wj = lsq["w_joint_norm"]
        wj_2ms, t2 = resample_wavelet_4ms_to_2ms(wj)
        np.save(wav_dir / f"well_lsq_joint_{tdr_mode}_600_1300ms_4ms.npy", wj)
        np.save(wav_dir / f"well_lsq_joint_{tdr_mode}_600_1300ms_2ms.npy", wj_2ms)
        pd.DataFrame({"lag_ms": t_ms_31, "amplitude": wj}).to_csv(
            wav_dir / f"well_lsq_joint_{tdr_mode}_600_1300ms_4ms.csv", index=False
        )
        np.savez_compressed(
            wav_dir / f"well_lsq_bundle_{tdr_mode}.npz",
            t_ms=t_ms_31,
            t_2ms=t2,
            w_joint=wj,
            w_joint_2ms=wj_2ms,
            **{f"w_single_{w}": lsq["single_wavs"][w] for w in lsq["single_wavs"]},
            **{f"w_lowo_holdout_{w}": lsq["lowo_wavs"][w] for w in lsq["lowo_wavs"]},
        )

        # Wavelet comparison table (waveform correlation & spectral stats)
        cand_wavs = [
            ("stat_pooled_pos", w_stat_pos),
            ("stat_pooled_neg", -w_stat_pos),
            ("opendtect_stat120_neg", w_od_neg),
            ("ricker_30Hz_neg", -w_ricker30),
            ("ricker_35Hz_neg", -w_ricker35),
            ("ricker_40Hz_neg", -w_ricker40),
            (f"lsq_joint_{tdr_mode}", wj),
        ]
        for wname, ww in cand_wavs:
            ph = wt_wavelet.phase_summary(ww, 4.0)
            f_w, W_f = wt_wavelet.spectrum(ww, 4.0)
            bm6 = wt_wavelet.band_metrics(f_w, np.abs(W_f), drop_db=6.0)
            t4_wavelet_comp_rows.append(
                dict(
                    tdr_mode=tdr_mode,
                    wavelet=wname,
                    f_peak_hz=bm6["f_peak_hz"],
                    f_lo_6db_hz=bm6["f_lo_hz"],
                    f_hi_6db_hz=bm6["f_hi_hz"],
                    f_centroid_hz=bm6["f_centroid_hz"],
                    phi0_deg=ph["phi0_deg"],
                    phi0_effective_deg=ph["phi0_effective_deg"],
                    tau_ms=ph["tau_ms"],
                    polarity_reversed=ph["polarity_reversed"],
                    corr_vs_neg_stat=float(np.corrcoef(ww, -w_stat_pos)[0, 1]),
                    corr_vs_stat120=float(np.corrcoef(ww, w_od_neg)[0, 1]),
                    corr_vs_neg_ricker35=float(np.corrcoef(ww, -w_ricker35)[0, 1]),
                    corr_vs_lsq_joint=float(np.corrcoef(ww, wj)[0, 1]),
                )
            )

        # Save per-well synthetics (NPZ + CSV)
        for w in WELLS:
            wd = wdata[w]
            syn_stat_pos = tie.synth(wd["r0"], w_stat_pos)
            syn_stat_neg = tie.synth(wd["r0"], -w_stat_pos)
            syn_od120 = tie.synth(wd["r0"], w_od_neg)
            syn_rick35_neg = tie.synth(wd["r0"], -w_ricker35)
            syn_lowo = lsq["lowo_synthetics"][w]
            syn_joint = tie.synth(wd["r0"], wj)
            tag = w.replace("-", "_")
            np.savez_compressed(
                syn_dir / f"{tag}_synthetics_{tdr_mode}.npz",
                times_ms=wd["times_ms"],
                obs_demeaned=wd["obs"],
                obs_raw=wd["obs_raw"],
                reflectivity_4ms=wd["r"],
                reflectivity_zero_filled=wd["r0"],
                valid_mask=wd["valid"],
                syn_stat_pos=syn_stat_pos,
                syn_stat_neg=syn_stat_neg,
                syn_opendtect_stat120=syn_od120,
                syn_ricker35_neg=syn_rick35_neg,
                syn_lsq_lowo_outofwell=syn_lowo,
                syn_lsq_joint_insample=syn_joint,
                spec_f_hz=wd["spec_f_hz"],
                spec_r_amp=wd["spec_r_amp"],
                spec_s_amp=wd["spec_s_amp"],
            )
            pd.DataFrame(
                {
                    "times_ms": wd["times_ms"],
                    "obs_demeaned": wd["obs"],
                    "reflectivity_4ms": wd["r"],
                    "valid_mask": wd["valid"].astype(int),
                    "syn_stat_neg": syn_stat_neg,
                    "syn_opendtect_stat120": syn_od120,
                    "syn_ricker35_neg": syn_rick35_neg,
                    "syn_lsq_lowo_outofwell": syn_lowo,
                }
            ).to_csv(syn_dir / f"{tag}_synthetics_{tdr_mode}.csv", index=False)

    # Save Ricker reference wavelets too
    for f0, wr in [(30, w_ricker30), (35, w_ricker35), (40, w_ricker40)]:
        np.save(wav_dir / f"ricker_{f0}Hz_pos_4ms.npy", wr)
        wr2, _ = resample_wavelet_4ms_to_2ms(wr)
        np.save(wav_dir / f"ricker_{f0}Hz_pos_2ms.npy", wr2)

    pd.DataFrame(t3_rows).to_csv(tab_dir / "task3_reflectivity_and_aliasing_summary.csv", index=False)
    pd.concat(t4_single_frames, ignore_index=True).to_csv(tab_dir / "task4_lsq_single_well.csv", index=False)
    pd.concat(t4_lowo_frames, ignore_index=True).to_csv(tab_dir / "task4_lsq_lowo_fixed_reg.csv", index=False)
    pd.concat(t4_nested_frames, ignore_index=True).to_csv(tab_dir / "task4_lsq_lowo_nested_reg.csv", index=False)
    pd.concat(t4_sens_frames, ignore_index=True).to_csv(tab_dir / "task4_lsq_regularization_sensitivity.csv", index=False)
    pd.DataFrame(t4_wavelet_comp_rows).to_csv(tab_dir / "task4_wavelet_family_comparison.csv", index=False)

    return {"wdata": all_wdata, "lsq": all_lsq}


if __name__ == "__main__":
    ROOT = pipeline.find_project_root()
    OUT = ROOT / "notebooks/audit/wavelet_calibration"
    res = run_tasks3_and_4(ROOT, OUT)
    print("Tasks 3 & 4 complete.\n")
    print("Task 3 reflectivity & aliasing:")
    print(pd.read_csv(OUT / "tables/task3_reflectivity_and_aliasing_summary.csv").round(4).to_string(index=False))
    print("\nTask 4 LOWO fixed reg (600-1300 ms):")
    print(pd.read_csv(OUT / "tables/task4_lsq_lowo_fixed_reg.csv").round(3).to_string(index=False))
    print("\nTask 4 LOWO nested reg (zero hyperparameter leakage):")
    print(pd.read_csv(OUT / "tables/task4_lsq_lowo_nested_reg.csv").round(3).to_string(index=False))
