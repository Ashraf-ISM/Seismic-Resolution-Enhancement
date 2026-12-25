"""Wavelet scenario definitions and verification for Stage 5.

Defines all 7 experimental configurations (S1, S2, S3_-30, S3_+30, S4_-30, S4_+30, S5)
plus the fixed zero-phase broadband target wavelet and the strictly out-of-well LOWO
sensitivity wavelets. Explicitly checks polarity signs and phase conventions to prevent
double polarity reversal or double phase rotation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from seisres.welltie import wavelet as wt_wav


@dataclass(frozen=True)
class WaveletScenario:
    scenario_id: str          # e.g. "S1", "S2", "S3_m30", "S3_p30", "S4_m30", "S4_p30", "S5"
    group_dir: str            # output folder under outputs/
    short_label: str          # compact plot label
    description: str
    source_file: str
    polarity_name: str        # "reversed" | "normal"
    polarity_sign: int        # -1 for reversed (AI jump -> trough), +1 for normal (AI jump -> peak)
    phase_rot_deg: float      # rotation applied to base scenario wavelet (-30, 0, +30)
    well_calibration_leakage: str  # explicit leakage disclosure for well validation
    w_peak_norm: np.ndarray   # max|w| = 1.0 (for display/reporting)
    w_op_passband: np.ndarray # scaled so mean |W(f)| over [15, 55] Hz = 1.0 (for forward operator)
    t_ms: np.ndarray
    dt_ms: float
    spectral_summary: dict


def scale_passband_unity(w: np.ndarray, dt_ms: float = 2.0, band_hz: tuple[float, float] = (15.0, 55.0)) -> np.ndarray:
    """Scale wavelet so its mean amplitude spectrum across ``band_hz`` equals 1.0.

    This puts all scenario forward operators and the target broadband wavelet on the exact
    same physical passband amplitude scale (no per-scenario AGC or fitted display gain).
    """
    fw, Wf = wt_wav.spectrum(w, dt_ms, nfft=2048)
    pb = (fw >= band_hz[0]) & (fw <= band_hz[1])
    gain = float(np.mean(np.abs(Wf[pb])))
    assert gain > 1e-12, "Zero amplitude in passband"
    return (np.asarray(w, dtype=np.float64) / gain).astype(np.float64)


def build_target_broadband_wavelet(
    dt_ms: float = 2.0,
    length: int = 61,
    f1: float = 6.0,
    f2: float = 12.0,
    f3: float = 78.0,
    f4: float = 96.0,
    passband_norm_hz: tuple[float, float] = (15.0, 55.0),
    nfft: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-phase Ormsby broadband target wavelet strictly below original 125 Hz Nyquist.

    Returns ``(w_target_pos, t_ms)`` where ``w_target_pos`` has positive central peak and
    unit mean amplitude spectrum over ``passband_norm_hz``.
    """
    assert length % 2 == 1
    assert f4 < 125.0, "Target high-cut must stay strictly below original 4 ms Nyquist (125 Hz)"
    f = np.fft.rfftfreq(nfft, d=dt_ms / 1000.0)
    up = np.clip((f - f1) / (f2 - f1), 0.0, 1.0)
    up = 0.5 - 0.5 * np.cos(np.pi * up)
    dn = np.clip((f4 - f) / (f4 - f3), 0.0, 1.0)
    dn = 0.5 - 0.5 * np.cos(np.pi * dn)
    A = up * dn
    w = np.fft.fftshift(np.fft.irfft(A, n=nfft))
    c, h = nfft // 2, length // 2
    w = w[c - h : c + h + 1] * (np.hanning(length + 2)[1:-1] ** 0.25)
    w = scale_passband_unity(w, dt_ms=dt_ms, band_hz=passband_norm_hz)
    assert w[h] > 0, "Target zero-phase wavelet must have positive central peak"
    t_ms = (np.arange(length) - h) * dt_ms
    return w, t_ms


def _summarize_wavelet(w_peak: np.ndarray, w_op: np.ndarray, dt_ms: float) -> dict:
    fw, Wf = wt_wav.spectrum(w_peak, dt_ms, nfft=2048)
    bm = wt_wav.band_metrics(fw, np.abs(Wf), drop_db=6.0)
    ph = wt_wav.phase_summary(w_peak, dt_ms, drop_db=6.0)
    c = len(w_peak) // 2
    return {
        "length_samples": int(len(w_peak)),
        "length_ms": float(len(w_peak) * dt_ms),
        "center_val_peak_norm": float(w_peak[c]),
        "l2_norm_peak": float(np.linalg.norm(w_peak)),
        "l2_norm_passband_op": float(np.linalg.norm(w_op)),
        "f_peak_hz": round(float(bm["f_peak_hz"]), 2),
        "f_lo_6db_hz": round(float(bm["f_lo_hz"]), 2),
        "f_hi_6db_hz": round(float(bm["f_hi_hz"]), 2),
        "bandwidth_6db_hz": round(float(bm["bandwidth_hz"]), 2),
        "f_centroid_hz": round(float(bm["f_centroid_hz"]), 2),
        "phi0_deg": round(float(ph["phi0_deg"]), 2),
        "phi0_effective_deg": round(float(ph["phi0_effective_deg"]), 2),
        "polarity_reversed_detected": bool(ph["polarity_reversed"]),
    }


def load_all_scenarios(
    root: Path,
    passband_norm_hz: tuple[float, float] = (15.0, 55.0),
) -> list[WaveletScenario]:
    """Load and verify all 7 Stage 5 wavelet scenarios without double-reversing or double-rotating."""
    wav_dir = root / "notebooks/audit/wavelet_calibration/wavelets"
    p_lsq = wav_dir / "well_lsq_joint_opendtect_wlt_600_1300ms_2ms.npy"
    p_stat = wav_dir / "stat_pooled_600_1300ms_2ms.npy"

    w_lsq_raw = np.load(p_lsq).astype(np.float64)
    w_stat_raw = np.load(p_stat).astype(np.float64)

    # CRITICAL GUARD AGAINST DOUBLE POLARITY REVERSAL:
    # well_lsq_joint_opendtect_wlt was extracted directly from F3 well ties and ALREADY has
    # a negative central peak (reversed polarity). stat_pooled was saved with a positive
    # central peak (mathematical zero-phase convention) and must be negated for reversed scenarios.
    c_lsq = len(w_lsq_raw) // 2
    c_stat = len(w_stat_raw) // 2
    assert len(w_lsq_raw) == 61 and len(w_stat_raw) == 61, "Expected 61-sample 2 ms wavelets"
    assert w_lsq_raw[c_lsq] < -0.9, f"Expected w_lsq already reversed (w[c]<0), got {w_lsq_raw[c_lsq]}"
    assert w_stat_raw[c_stat] > +0.9, f"Expected w_stat positive peak (w[c]>0), got {w_stat_raw[c_stat]}"

    w_s1_base = w_lsq_raw / np.max(np.abs(w_lsq_raw))       # already reversed!
    w_s2_base = -w_stat_raw / np.max(np.abs(w_stat_raw))    # negated -> reversed!
    w_s5_base = +w_stat_raw / np.max(np.abs(w_stat_raw))    # positive -> normal control!

    t_ms = (np.arange(61) - 30) * 2.0

    specs = [
        (
            "S1", "S1_well_lsq", "S1: Well-LSQ (rev, 0°)",
            "Primary well-based joint LSQ wavelet (already reversed polarity, 0° relative rotation)",
            str(p_lsq.relative_to(root)), "reversed", -1, 0.0,
            "Wavelet fitted on 4 wells (evaluated with LOWO sensitivity check); 4C model & F3 inversion blind to wells",
            w_s1_base,
        ),
        (
            "S2", "S2_statistical", "S2: Stat (rev, 0°)",
            "Pooled statistical broadband wavelet negated to reversed polarity, 0° phase",
            str(p_stat.relative_to(root)), "reversed", -1, 0.0,
            "100% blind to all wells (seismic-only wavelet, 4C model, and F3 inversion)",
            w_s2_base,
        ),
        (
            "S3_m30", "S3_well_phase", "S3a: Well-LSQ (rev, −30°)",
            "Well-based LSQ wavelet (S1) rotated by -30° (reversed polarity)",
            str(p_lsq.relative_to(root)), "reversed", -1, -30.0,
            "Base wavelet fitted on 4 wells; phase perturbed -30°",
            wt_wav.rotate(w_s1_base, -30.0),
        ),
        (
            "S3_p30", "S3_well_phase", "S3b: Well-LSQ (rev, +30°)",
            "Well-based LSQ wavelet (S1) rotated by +30° (reversed polarity)",
            str(p_lsq.relative_to(root)), "reversed", -1, +30.0,
            "Base wavelet fitted on 4 wells; phase perturbed +30°",
            wt_wav.rotate(w_s1_base, +30.0),
        ),
        (
            "S4_m30", "S4_statistical_phase", "S4a: Stat (rev, −30°)",
            "Statistical reversed wavelet (S2) rotated by -30°",
            str(p_stat.relative_to(root)), "reversed", -1, -30.0,
            "100% blind to all wells",
            wt_wav.rotate(w_s2_base, -30.0),
        ),
        (
            "S4_p30", "S4_statistical_phase", "S4b: Stat (rev, +30°)",
            "Statistical reversed wavelet (S2) rotated by +30°",
            str(p_stat.relative_to(root)), "reversed", -1, +30.0,
            "100% blind to all wells",
            wt_wav.rotate(w_s2_base, +30.0),
        ),
        (
            "S5", "S5_normal_polarity", "S5: Stat (norm, 0° CTRL)",
            "Normal-polarity control: statistical wavelet (+peak), 0° phase",
            str(p_stat.relative_to(root)), "normal", +1, 0.0,
            "100% blind to all wells (polarity falsification control)",
            w_s5_base,
        ),
    ]

    scenarios: list[WaveletScenario] = []
    for sid, gdir, lbl, desc, src, pname, psign, prot, leak, w_raw in specs:
        w_peak = w_raw / (np.max(np.abs(w_raw)) + 1e-30)
        w_op = scale_passband_unity(w_peak, dt_ms=2.0, band_hz=passband_norm_hz)
        summ = _summarize_wavelet(w_peak, w_op, dt_ms=2.0)

        # Verify polarity sign matches specification!
        if psign < 0:
            assert w_peak[30] < -0.5, f"{sid}: expected negative center peak for reversed polarity, got {w_peak[30]}"
            assert summ["polarity_reversed_detected"], f"{sid}: phase summary did not confirm reversed polarity"
        else:
            assert w_peak[30] > +0.5, f"{sid}: expected positive center peak for normal polarity, got {w_peak[30]}"
            assert not summ["polarity_reversed_detected"], f"{sid}: normal control unexpectedly reversed"

        scenarios.append(
            WaveletScenario(
                scenario_id=sid,
                group_dir=gdir,
                short_label=lbl,
                description=desc,
                source_file=src,
                polarity_name=pname,
                polarity_sign=psign,
                phase_rot_deg=prot,
                well_calibration_leakage=leak,
                w_peak_norm=w_peak,
                w_op_passband=w_op,
                t_ms=t_ms,
                dt_ms=2.0,
                spectral_summary=summ,
            )
        )
    return scenarios


def load_lowo_2ms_wavelets(
    root: Path,
    passband_norm_hz: tuple[float, float] = (15.0, 55.0),
) -> dict[str, np.ndarray]:
    """Load strictly out-of-well LOWO wavelets (held-out well -> 2 ms passband-scaled wavelet)
    for zero-leakage sensitivity verification of S1 on each well.
    """
    from scipy.signal import resample_poly

    bundle = np.load(root / "notebooks/audit/wavelet_calibration/wavelets/well_lsq_bundle_opendtect_wlt.npz")
    out = {}
    for well in ["F02-1", "F03-2", "F03-4", "F06-1"]:
        w4 = bundle[f"w_lowo_holdout_{well}"].astype(np.float64)
        L = len(w4)
        pad = L
        up = resample_poly(np.pad(w4, (pad, pad)), up=2, down=1)
        c2 = 2 * (pad + L // 2)
        h2 = L - 1
        w2 = up[c2 - h2 : c2 + h2 + 1]
        w2 = w2 / (np.max(np.abs(w2)) + 1e-30)
        assert w2[len(w2) // 2] < -0.5, f"LOWO wavelet for {well} should be reversed"
        out[well] = scale_passband_unity(w2, dt_ms=2.0, band_hz=passband_norm_hz)
    return out


def save_scenarios_summary(scenarios: list[WaveletScenario], w_target: np.ndarray, out_path: Path) -> None:
    rows = []
    for sc in scenarios:
        rows.append(
            {
                "scenario_id": sc.scenario_id,
                "group_dir": sc.group_dir,
                "polarity": sc.polarity_name,
                "polarity_sign": sc.polarity_sign,
                "phase_rot_deg": sc.phase_rot_deg,
                "source_file": sc.source_file,
                "well_calibration_leakage": sc.well_calibration_leakage,
                **sc.spectral_summary,
            }
        )
    w_tgt_pk = w_target / np.max(np.abs(w_target))
    rows.append(
        {
            "scenario_id": "TARGET_BROADBAND",
            "group_dir": "shared",
            "polarity": "zero_phase_unit_base",
            "polarity_sign": +1,
            "phase_rot_deg": 0.0,
            "source_file": "Ormsby(6-12-78-96 Hz, 2 ms)",
            "well_calibration_leakage": "None (analytical zero-phase filter < 125 Hz Nyquist)",
            **_summarize_wavelet(w_tgt_pk, w_target, dt_ms=2.0),
        }
    )
    out_path.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    from seisres.welltie import pipeline

    ROOT = pipeline.find_project_root()
    scens = load_all_scenarios(ROOT)
    wtgt, _ = build_target_broadband_wavelet()
    for sc in scens:
        s = sc.spectral_summary
        print(
            f"{sc.scenario_id:8s} | pol={sc.polarity_name:8s} ({sc.polarity_sign:+d}) | rot={sc.phase_rot_deg:+5.1f}° | "
            f"w[c]={s['center_val_peak_norm']:+.3f} | phi0={s['phi0_deg']:+6.1f}° | "
            f"f_pk={s['f_peak_hz']:4.1f}Hz | fc={s['f_centroid_hz']:4.1f}Hz"
        )
    lowo = load_lowo_2ms_wavelets(ROOT)
    print("LOWO 2 ms wavelets verified for:", list(lowo.keys()))
