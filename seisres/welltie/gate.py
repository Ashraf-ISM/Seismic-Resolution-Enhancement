"""Calibration decision gate.

Every check has a rule, a rationale and a status: PASS, FAIL, UNKNOWN (input or test not available),
or INFO (reported for interpretation, not pass/fail). Thresholds come from the configuration and are
never relaxed to obtain a PASS. "ALL PASS" means *candidate* calibration; it never replaces the
manual checks listed in ``MANUAL_CHECKS``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MANUAL_CHECKS = [
    "Checkshot provenance: the F3 'checkshot' knots coincide exactly with the formation-marker depths; confirm "
    "whether they are measured checkshots/VSP or a marker-to-horizon time-depth table before treating them as "
    "independent calibration.",
    "Seismic polarity/phase convention from the processing report (not in the SEG-Y headers).",
    "Marker-to-horizon equivalence (names alone are used to pair well markers with interpreted horizons).",
    "Bit size used for the washout rule (12.25 in assumed for F02-1 from the caliper baseline).",
]


def _status(ok):
    if ok is None:
        return "UNKNOWN"
    return "PASS" if bool(ok) else "FAIL"


def decision_gate(S: dict, cfg) -> tuple[pd.DataFrame, str]:
    g = cfg.gate
    rows = []

    def add(group, check, value, ok, rule, why, info=False):
        rows.append(dict(group=group, check=check, value=value, rule=rule,
                         status="INFO" if info else _status(ok), rationale=why))

    # ---- inputs and geometry
    add("inputs", "Well-to-trace distance (m)", S["seismic"]["distance_m"],
        S["seismic"]["distance_m"] <= g["max_well_trace_distance_m"], f"<= {g['max_well_trace_distance_m']}",
        "The extracted trace must be the bin containing the well (distance <= half the bin diagonal).")
    add("inputs", "Datum consistency (TWT=0 knot at MD=EKB, SRD=MSL)", S["tdr"]["datum"]["status"],
        None if S["tdr"]["datum"]["status"] == "UNKNOWN" else S["tdr"]["datum"]["status"] == "CONSISTENT",
        "CONSISTENT", "Well and seismic times must share a datum.")
    add("inputs", "Borehole (caliper) QC available", S["logqc"]["caliper_available"],
        True if S["logqc"]["caliper_available"] else None, "caliper present",
        "Without a caliper, washout-corrupted density cannot be detected; the result stays provisional.")
    fg = S["reflectivity"]["frac_window_valid"]
    add("inputs", "Fraction of tie window with QC-good reflectivity", fg, fg >= g["min_frac_window_valid"],
        f">= {g['min_frac_window_valid']}", "Most of the tie window must be explained by measured, in-gauge logs.")
    # ---- time-depth
    mm = S["tdr"].get("max_abs_marker_misfit_ms")
    add("time-depth", "Max |marker - horizon| misfit (ms)", mm,
        None if mm is None or not np.isfinite(mm) else mm <= g["max_marker_misfit_ms"],
        f"<= {g['max_marker_misfit_ms']}", "Independent interpretation check of the time-depth relation (2 samples).")
    add("time-depth", "Max |differential drift| between adjacent knots (ms)", S["tdr"]["max_abs_d_drift_ms"], None,
        "reported", "Large, sign-changing drift suggests sonic or checkshot problems.", info=True)
    # ---- tie (low-dimensional, fixed wavelet)
    sc = S["scan"]
    if sc.get("insufficient"):
        add("tie", "Phase-shift scan", "insufficient samples", None, f"n >= 30", "Too few valid samples.")
    else:
        r00 = abs(sc["corr_zero_phase_zero_shift"])
        add("tie", "Pre-specified tie |r| (zero phase, zero shift)", r00, r00 >= g["min_corr"], f">= {g['min_corr']}",
            "A calibrated tie should explain a substantial part of the trace without tuning.")
        add("tie", "Pre-specified tie circular-shift p", sc["p_zero_phase_zero_shift"],
            sc["p_zero_phase_zero_shift"] <= g["max_p"], f"<= {g['max_p']}",
            "Alignment of well and seismic must matter (exact circular-shift test).")
        add("tie", "Scan best |r| (selected over phase x shift)", sc["best_abs_corr"], sc["best_abs_corr"] >= g["min_corr"],
            f">= {g['min_corr']}", "Even the best of the scanned settings must explain a substantial part of the trace.")
        add("tie", "Scan family-wise p (max over scan)", sc["p_familywise"], sc["p_familywise"] <= g["max_p"],
            f"<= {g['max_p']}", "The best of many trials must beat the best of chance alignments.")
        add("tie", "Scan bulk shift (ms)", sc["best_shift_ms"], abs(sc["best_shift_ms"]) <= g["max_abs_shift_ms"],
            f"|shift| <= {g['max_abs_shift_ms']}", "After checkshot calibration, residual bulk shift should be within 2 samples.")
        add("tie", "Polarity determinable", S["polarity"], not S["polarity"].startswith("INCONCLUSIVE"),
            "significant zero-phase tie, 90 % CI excludes 0", "Normal vs reversed polarity must be distinguishable.")
    # ---- data-driven wavelet
    ls = S["lsq"]
    if not ls.get("run"):
        add("wavelet", "Data-driven (LS) wavelet", ls.get("reason"), None, f"scoreable >= {cfg.min_scoreable_lsq}",
            "Nested CV of a multi-coefficient wavelet needs enough independent samples.")
    else:
        o = ls["oof"]
        add("wavelet", "Nested OOF pooled correlation", o["corr"], o["corr"] >= g["min_corr"], f">= {g['min_corr']}",
            "Out-of-fold skill with hyper-parameters selected inside each training set.")
        add("wavelet", "OOF bootstrap 95 % CI lower bound", o["ci95"][0], o["ci95"][0] >= g["min_ci_low"],
            f">= {g['min_ci_low']}", "Skill must be clearly above zero given autocorrelation.")
        add("wavelet", "OOF circular-shift p", o["p_circular"], o["p_circular"] <= g["max_p"], f"<= {g['max_p']}",
            "Alignment must matter.")
        add("wavelet", "OOF R^2", o["r2"], o["r2"] > 0, "> 0", "Prediction must beat predicting zero.")
        add("wavelet", "OOF amplitude ratio", o["amp_ratio_ls"], g["amp_ratio"][0] <= o["amp_ratio_ls"] <= g["amp_ratio"][1],
            f"{g['amp_ratio'][0]}-{g['amp_ratio'][1]}", "Scale of the OOF synthetic must match the data.")
        add("wavelet", "Fold-wavelet similarity", ls["fold_wavelet_corr"], ls["fold_wavelet_corr"] >= g["min_fold_wavelet_corr"],
            f">= {g['min_fold_wavelet_corr']}", "Wavelet should not depend on which blocks were used.")
    lat = S["lateral"]
    cp = lat.get("centre_percentile", np.nan)
    add("lateral", "Centre trace >= median of 5x5 neighbours", cp, None if not np.isfinite(cp) else cp >= 0.5,
        ">= 0.5", "If a neighbour ties clearly better, suspect position / time-depth issues.")
    df = pd.DataFrame(rows)
    nf, nu = int((df.status == "FAIL").sum()), int((df.status == "UNKNOWN").sum())
    if nf == 0 and nu == 0:
        verdict = "CANDIDATE CALIBRATION - all automated checks passed; manual checks still required"
    elif nf == 0:
        verdict = f"PROVISIONAL - no automated failure but {nu} check(s) could not be evaluated"
    else:
        verdict = f"NOT CALIBRATED - {nf} check(s) failed, {nu} unknown"
    return df, verdict
