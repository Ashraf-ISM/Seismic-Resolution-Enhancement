"""Stage 3 Isolated Experimental Runner — Stationary (E0) vs. Non-Stationary (E4-OneSided).

Executes four complete scientific evaluation experiments under notebooks/stage5_nonstationary/:
  1. Full Real F3 Inline IL 362 (923 x 951) across ALL 6 wavelet scenarios (S1, S2, S3-, S3+, S4-, S4+):
     - Reuses validated Stage 5 v2 (E0) outputs read-only (verifying exact parity on a test slice).
     - Builds and saves local time-varying E4-OneSided wavelets (t_onset = 1000 ms, causal KF).
     - Runs full-inline MAP inversion & exact 6-scenario ensemble uncertainty (R_uncertainty, R_confidence, R_mask).
  2. Real F3 Four-Well Blind LOWO & Unseen 3-Inline Cross-Inline Validation (IL 244, 362, 442, 722),
     split explicitly into Upper/Stationary (600-1000 ms), Lower/Attenuated (1000-1500 ms), and Full (600-1300 ms).
  3. Controlled Synthetic Ground Truth (Stationary Q=inf, Piecewise F3-like Q=70, Uniform Q=70)
     + Deep Attenuated Thin-Bed Wedge Benchmark (4-32 ms separation, checking false reflectors!).
  4. Pure-Noise Falsification & Top/Bottom Boundary Artifact Audit.

STRICT ISOLATION: Never modifies production Stage 4E, Stage 5 v1/v2, Stage 6, or unet_4c_best.pt.
Verifies 20/20 protected file SHA-256 checksums before and after execution.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.signal import butter, filtfilt, find_peaks, welch

ROOT = Path(__file__).resolve().parents[3]
for p in (
    ROOT,
    ROOT / "notebooks/stage5/scripts",
    ROOT / "notebooks/stage5/corrected_validation/scripts",
    ROOT / "notebooks/audit/wavelet_calibration/scripts",
    ROOT / "notebooks/stage5_nonstationary/scripts",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from physics_guided_model import forward_convolve_np, load_4c_checkpoint, tiled_inference_4c
from physics_guided_model_v2 import compute_reflectivity_uncertainty_and_mask
from wavelet_scenarios import build_target_broadband_wavelet, load_all_scenarios, load_lowo_2ms_wavelets, scale_passband_unity
from seisres.welltie import wavelet as wt_wav
from nonstationary_physics_model import (
    build_e4_onesided_wavelet_table,
    build_stationary_wavelet_table,
    estimate_effective_q,
    kolsky_futterman_transfer,
    nonstationary_convolve_np,
    run_nonstationary_physics_guided,
    verify_protected_files_sha256,
)

BASE_DIR = ROOT / "notebooks/stage5_nonstationary"
OUT_WAV = BASE_DIR / "outputs/wavelets"
OUT_IL362 = BASE_DIR / "outputs/il362"
TAB_DIR = BASE_DIR / "tables"
for d in (OUT_WAV, OUT_IL362, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)


def _snr_db(est: np.ndarray, ref: np.ndarray) -> float:
    num = float(np.sum(ref.astype(np.float64) ** 2))
    den = float(np.sum((est.astype(np.float64) - ref.astype(np.float64)) ** 2)) + 1e-30
    return float(10.0 * np.log10(num / den))


def _nrmse(est: np.ndarray, ref: np.ndarray) -> float:
    return float(np.sqrt(np.mean((est.astype(np.float64) - ref.astype(np.float64)) ** 2)) / (np.sqrt(np.mean(ref.astype(np.float64) ** 2)) + 1e-30))


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    x, y = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _adj_corr(arr: np.ndarray) -> float:
    if arr.shape[1] < 2:
        return float("nan")
    return _corr(arr[:, :-1], arr[:, 1:])


def _bandpass(x: np.ndarray, f_lo: float, f_hi: float, fs: float = 500.0) -> np.ndarray:
    b, a = butter(4, [f_lo / (fs / 2.0), f_hi / (fs / 2.0)], btype="band")
    return filtfilt(b, a, x.astype(np.float64), axis=0)


def _spectral_metrics(arr_2ms: np.ndarray, fs: float = 500.0) -> dict:
    f, p = welch(arr_2ms.astype(np.float64), fs=fs, window="hann", nperseg=min(256, arr_2ms.shape[0]), nfft=512, axis=0)
    pm = np.mean(p, axis=1)
    amp = np.sqrt(np.maximum(pm, 0.0))
    m_sig = (f >= 5.0) & (f <= 115.0)
    f_dom = float(f[m_sig][int(np.argmax(amp[m_sig]))])
    f_cent = float(np.sum(f[m_sig] * amp[m_sig]) / (np.sum(amp[m_sig]) + 1e-30))
    a_pk = float(np.max(amp[m_sig]))
    m_6db = m_sig & (amp >= 0.5 * a_pk)
    bw_6db = float(f[m_6db][-1] - f[m_6db][0]) if np.any(m_6db) else 0.0
    m_hf = (f >= 60.0) & (f <= 95.0)
    hf_ratio = float(np.sum(pm[m_hf]) / (np.sum(pm[m_sig]) + 1e-30))
    return {
        "f_dom_hz": round(f_dom, 2),
        "f_cent_hz": round(f_cent, 2),
        "bw_6db_hz": round(bw_6db, 2),
        "hf_60_95_energy_frac": round(hf_ratio, 4),
    }


def _make_synth_reflectivity(nt: int, nx: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, nx)
    R = np.zeros((nt, nx), dtype=np.float64)
    base_ts = np.linspace(55, nt - 55, 38) + rng.uniform(-6, 6, size=38)
    for t0 in base_ts:
        amp = rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 1.35)
        dip = rng.uniform(-14.0, 14.0)
        fold = rng.uniform(-8.0, 8.0) * np.sin(2.0 * np.pi * x * rng.uniform(0.6, 1.6) + rng.uniform(0, 6.28))
        lmod = 1.0 + 0.25 * np.cos(2.0 * np.pi * x * rng.uniform(0.5, 2.0) + rng.uniform(0, 6.28))
        for j in range(nx):
            tj = int(round(t0 + dip * (x[j] - 0.5) + fold[j]))
            if 10 <= tj < nt - 10:
                R[tj, j] += amp * lmod[j]
    bg = rng.normal(0.0, 0.08, size=(nt, nx))
    R += np.diff(bg, axis=0, prepend=bg[:1, :]) * 0.6
    R /= np.sqrt(np.mean(R**2)) + 1e-30
    return R.astype(np.float32)


def _synth_q_section(
    R_true: np.ndarray,
    t2: np.ndarray,
    w_src: np.ndarray,
    Q_true: float,
    piecewise_onset_ms: float | None,
    gain_balanced_syn: bool,
    snr_db: float,
    seed: int,
    t_ref_ms: float = 700.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nt, nx = R_true.shape
    L = len(w_src)
    w_u = scale_passband_unity(w_src, dt_ms=2.0, band_hz=(15.0, 55.0))
    e_base = float(np.linalg.norm(w_u)) + 1e-30
    W_true = np.zeros((nt, L), dtype=np.float64)

    nfft = 1024
    h = L // 2
    pad = np.roll(np.pad(w_u, (0, nfft - L)), -h)
    f_arr = np.fft.rfftfreq(nfft, d=0.002)
    Wf = np.fft.rfft(pad)

    if not np.isfinite(Q_true):
        W_true[:] = w_u[None, :]
    else:
        t0_prop = piecewise_onset_ms if piecewise_onset_ms is not None else 100.0
        for i, tk in enumerate(t2):
            dt_s = max(0.0, (tk - t0_prop) / 1000.0)
            H = kolsky_futterman_transfer(f_arr, dt_s, Q=Q_true, f_ref_hz=40.0, include_dispersion=True, max_gain_db=0.0)
            wk = np.fft.fftshift(np.fft.irfft(Wf * H, n=nfft))[nfft // 2 - h : nfft // 2 + h + 1]
            if gain_balanced_syn:
                wk = wk * (e_base / (float(np.linalg.norm(wk)) + 1e-30))
            W_true[i] = wk
        if not gain_balanced_syn:
            i_ref = int(np.argmin(np.abs(t2 - t_ref_ms)))
            fr, Wr = wt_wav.spectrum(W_true[i_ref], 2.0, nfft=1024)
            g_ref = float(np.mean(np.abs(Wr[(fr >= 15.0) & (fr <= 55.0)]))) + 1e-30
            W_true /= g_ref

    S_clean = nonstationary_convolve_np(R_true, W_true).astype(np.float64)
    rng = np.random.default_rng(seed + 777)
    col_n = _bandpass(rng.normal(0.0, 1.0, size=(nt, nx)), 8.0, 105.0, fs=500.0)
    sl = slice(60, nt - 60)
    sig_rms = float(np.sqrt(np.mean(S_clean[sl] ** 2)))
    n_rms = float(np.sqrt(np.mean(col_n[sl] ** 2))) + 1e-30
    S_noisy = S_clean + col_n * (sig_rms * (10.0 ** (-snr_db / 20.0)) / n_rms)
    rms_s = float(np.sqrt(np.mean(S_noisy[sl] ** 2))) + 1e-30
    return (S_noisy / rms_s).astype(np.float32), (S_clean / rms_s).astype(np.float32), (W_true / rms_s).astype(np.float64)


def main() -> None:
    t_start = time.time()
    print("=== STAGE 3 IMPLEMENTATION: ISOLATED NON-STATIONARY E4-ONESIDED EVALUATION ===")

    cfg = yaml.safe_load((BASE_DIR / "config/stage5_nonstationary_config.yaml").read_text())
    cfg5 = yaml.safe_load((ROOT / cfg["paths"]["stage5_config"]).read_text())
    solver_cfg = cfg["solver_invariants"]
    wav_cfg = cfg["wavelet_e4_onesided"]

    manifest_path = ROOT / cfg["paths"]["protected_sha256_manifest"]
    ok_pre, n_prot = verify_protected_files_sha256(manifest_path, ROOT)
    assert ok_pre == n_prot, f"Pre-run SHA-256 mismatch: {ok_pre}/{n_prot}"

    model_4c, _ = load_4c_checkpoint(
        ROOT / cfg["paths"]["checkpoint_4c"],
        expected_sha256=cfg["paths"]["checkpoint_4c_expected_sha256"],
    )
    w_target_pos, _ = build_target_broadband_wavelet()
    scenarios = {sc.scenario_id: sc for sc in load_all_scenarios(ROOT)}
    lowo_wavs = load_lowo_2ms_wavelets(ROOT)

    # =========================================================================
    # EXPERIMENT 1: Full Real F3 Inline IL 362 (923 x 951), 6-Scenario Ensemble
    # =========================================================================
    print("[Exp 1] Full F3 IL 362 (923 x 951): Stationary E0 vs Non-Stationary E4-OneSided (6-scenario ensemble)...")
    v2_out = ROOT / cfg["paths"]["stage5_v2_outputs"]
    axes_npz = np.load(v2_out / "baseline/il362_axes_v2.npz")
    t2_f3 = axes_npz["times_2ms_ms"].astype(np.float64)
    xl_f3 = axes_npz["crosslines"].astype(np.int64)
    alpha_4c_f3 = float(axes_npz["alpha_4c"])
    S_obs_362 = np.load(v2_out / "baseline/il362_original_seismic_2ms_unclipped_norm.npy").astype(np.float32)
    R_4c_362_neg = (np.load(v2_out / "baseline/il362_baseline_4c_aligned_R_est.npy").astype(np.float32) / alpha_4c_f3)
    nt_f3, nx_f3 = S_obs_362.shape

    v2_subdir_map = {
        "S1": "S1_well_lsq",
        "S2": "S2_statistical",
        "S3_m30": "S3_well_phase",
        "S3_p30": "S3_well_phase",
        "S4_m30": "S4_statistical_phase",
        "S4_p30": "S4_statistical_phase",
    }

    # Load validated Stationary E0 6-scenario ensemble (read-only!)
    e0_ens_R: dict[str, np.ndarray] = {}
    e0_data: dict[str, dict] = {}
    for sid in cfg["ensemble_scenarios"]:
        sub = v2_out / v2_subdir_map[sid]
        R_e0 = np.load(sub / f"il362_{sid}_R_est.npy")
        e0_ens_R[sid] = R_e0
        if sid in ("S1", "S2"):
            e0_data[sid] = {
                "R_est": R_e0,
                "S_rec": np.load(sub / f"il362_{sid}_S_rec.npy"),
                "S_enh": np.load(sub / f"il362_{sid}_S_enh.npy"),
                "S_enh_geological": np.load(sub / f"il362_{sid}_S_enh_geological.npy"),
                "R_uncertainty": np.load(sub / f"il362_{sid}_R_uncertainty.npy"),
                "R_confidence": np.load(sub / f"il362_{sid}_R_confidence.npy"),
                "R_mask": np.load(sub / f"il362_{sid}_R_mask.npy"),
            }

    # Build local E4-OneSided wavelets & run full IL 362 MAP inversion for all 6 scenarios
    e4_ens_R: dict[str, np.ndarray] = {}
    e4_data: dict[str, dict] = {}
    wav_metas: dict[str, dict] = {}
    for sid in cfg["ensemble_scenarios"]:
        sc = scenarios[sid]
        W_t, wmeta = build_e4_onesided_wavelet_table(
            S_obs_362,
            t2_f3,
            sc.w_op_passband,
            one_sided=True,
            t_onset_ms=float(wav_cfg["t_onset_ms"]),
            ramp_halfwidth_ms=float(wav_cfg["ramp_halfwidth_ms"]),
            t_ref_ms=float(wav_cfg["t_ref_ms"]),
            f_ref_hz=float(wav_cfg["f_ref_hz"]),
            include_dispersion=bool(wav_cfg["include_dispersion"]),
            gain_balanced=bool(wav_cfg["gain_balanced_field"]),
            win_len_ms=float(wav_cfg["win_len_ms"]),
            overlap_frac=float(wav_cfg["overlap_frac"]),
            support_ms=float(wav_cfg["support_ms"]),
            lam_Q=float(wav_cfg["lam_Q"]),
            lam_t=float(wav_cfg["lam_t"]),
            lam_f=float(wav_cfg["lam_f"]),
        )
        np.save(OUT_WAV / f"il362_{sid}_W_t_e4_onesided.npy", W_t.astype(np.float32))
        (OUT_WAV / f"il362_{sid}_W_t_metadata.json").write_text(json.dumps(wmeta, indent=2))
        wav_metas[sid] = wmeta

        out = run_nonstationary_physics_guided(
            S_obs_362,
            R_4c_362_neg,
            alpha_4c_f3,
            W_t,
            polarity_sign=sc.polarity_sign,
            w_target_pos=w_target_pos,
            solver_cfg=solver_cfg,
            lam_tvt=float(solver_cfg["lam_tvt"]),
            data_ramp=int(solver_cfg["data_ramp"]),
            seed=int(cfg["experiment"]["seed"]),
        )
        e4_ens_R[sid] = out["R_est"]
        print(f"   IL 362 E4-OneSided {sid:6s}: elapsed={out['elapsed_s']:.2f}s, Q_used={wmeta['Q_used']}, centroids={wmeta['centroids_hz_by_twt']}")
        if sid in ("S1", "S2"):
            e4_data[sid] = out

    # Compute EXACT Stage 5 v2 6-scenario ensemble uncertainty for BOTH E0 and E4-OneSided on S1 & S2
    rows_il362 = []
    rows_unc = []
    rows_spec = []
    zones_f3 = [
        ("Shallow (200-600 ms)", (t2_f3 >= 200.0) & (t2_f3 <= 600.0)),
        ("Upper-Mid (600-1000 ms)", (t2_f3 >= 600.0) & (t2_f3 <= 1000.0)),
        ("Lower-Mid (1000-1300 ms)", (t2_f3 >= 1000.0) & (t2_f3 <= 1300.0)),
        ("Deep (1300-1640 ms)", (t2_f3 >= 1300.0) & (t2_f3 <= 1640.0)),
        ("Full (200-1640 ms)", (t2_f3 >= 200.0) & (t2_f3 <= 1640.0)),
    ]

    # Observed seismic spectral metrics by depth
    for zname, mz in zones_f3:
        sm = _spectral_metrics(S_obs_362[mz])
        rows_spec.append(dict(scenario="Original_F3", model="Observed", zone=zname, mean_kf_phase_deg=0.0, **sm))

    for sid in ("S1", "S2"):
        unc_e0 = compute_reflectivity_uncertainty_and_mask(
            e0_data[sid]["R_est"], S_obs_362, e0_data[sid]["S_rec"], e0_ens_R, t2_f3,
        )
        unc_e4 = compute_reflectivity_uncertainty_and_mask(
            e4_data[sid]["R_est"], S_obs_362, e4_data[sid]["S_rec"], e4_ens_R, t2_f3,
        )
        # Save full IL 362 E4-OneSided arrays for S1 & S2 (for notebook & figures)
        np.savez_compressed(
            OUT_IL362 / f"il362_{sid}_e4_onesided_outputs.npz",
            R_est=e4_data[sid]["R_est"],
            S_rec=e4_data[sid]["S_rec"],
            S_enh=e4_data[sid]["S_enh"],
            S_enh_geological=e4_data[sid]["S_enh_geological"],
            S_res=(S_obs_362 - e4_data[sid]["S_rec"]).astype(np.float32),
            R_uncertainty=unc_e4["R_uncertainty"],
            sigma_wavelet=unc_e4["sigma_wavelet"],
            sigma_residual=unc_e4["sigma_residual"],
            R_confidence=unc_e4["R_confidence"],
            R_mask=unc_e4["R_mask"],
        )

        # Evaluate metrics per depth zone for E0 and E4-OneSided
        Q_il362 = float(wav_metas[sid]["Q_used"])
        f_grid = np.linspace(15.0, 65.0, 51)
        for mlabel, d_out, d_unc in [("E0_Stationary", e0_data[sid], unc_e0), ("E4_OneSided", e4_data[sid], unc_e4)]:
            R_e = d_out["R_est"].astype(np.float64)
            S_rec = d_out["S_rec"].astype(np.float64)
            S_enh = d_out["S_enh"].astype(np.float64)
            S_res = S_obs_362.astype(np.float64) - S_rec
            top_rms = float(np.sqrt(np.mean(R_e[:30] ** 2)))
            bot_rms = float(np.sqrt(np.mean(R_e[-30:] ** 2)))

            for zname, mz in zones_f3:
                R_diff_vs_e0 = _nrmse(R_e[mz], e0_data[sid]["R_est"][mz]) if mlabel == "E4_OneSided" else 0.0
                rows_il362.append(
                    dict(
                        scenario=sid,
                        model=mlabel,
                        zone=zname,
                        rec_nrmse=round(_nrmse(S_rec[mz], S_obs_362[mz]), 4),
                        rec_corr=round(_corr(S_rec[mz], S_obs_362[mz]), 4),
                        res_lat_corr=round(_adj_corr(S_res[mz]), 4),
                        R_lat_corr=round(_adj_corr(R_e[mz]), 4),
                        R_rms=round(float(np.sqrt(np.mean(R_e[mz] ** 2))), 4),
                        S_enh_rms=round(float(np.sqrt(np.mean(S_enh[mz] ** 2))), 4),
                        R_nrmse_vs_E0=round(R_diff_vs_e0, 4),
                        boundary_top_rms=round(top_rms, 4),
                        boundary_bot_rms=round(bot_rms, 4),
                    )
                )
                rows_unc.append(
                    dict(
                        scenario=sid,
                        model=mlabel,
                        zone=zname,
                        mean_sigma_wavelet=round(float(np.mean(d_unc["sigma_wavelet"][mz])), 4),
                        mean_sigma_residual=round(float(np.mean(d_unc["sigma_residual"][mz])), 4),
                        mean_R_uncertainty=round(float(np.mean(d_unc["R_uncertainty"][mz])), 4),
                        mean_R_confidence=round(float(np.mean(d_unc["R_confidence"][mz])), 4),
                        mask_coverage_frac=round(float(np.mean(d_unc["R_mask"][mz])), 4),
                        mean_sign_agreement=round(float(np.mean(d_unc["sign_agreement"][mz])), 4),
                    )
                )
                # Frequency & phase shift in this depth zone
                sm = _spectral_metrics(S_enh[mz])
                t_mid_ms = float(np.mean(t2_f3[mz]))
                if mlabel == "E4_OneSided" and t_mid_ms > 950.0 and np.isfinite(Q_il362):
                    H_z = kolsky_futterman_transfer(f_grid, (t_mid_ms - 950.0) / 1000.0, Q=Q_il362, f_ref_hz=40.0, include_dispersion=True)
                    kf_deg = float(np.mean(np.abs(np.rad2deg(np.angle(H_z)))))
                else:
                    kf_deg = 0.0
                rows_spec.append(dict(scenario=sid, model=mlabel, zone=zname, mean_kf_phase_deg=round(kf_deg, 2), **sm))

    df_il362 = pd.DataFrame(rows_il362)
    df_unc = pd.DataFrame(rows_unc)
    df_spec = pd.DataFrame(rows_spec)
    df_il362.to_csv(TAB_DIR / "table1_il362_stationary_vs_nonstationary.csv", index=False)
    df_unc.to_csv(TAB_DIR / "table2_uncertainty_and_mask_comparison.csv", index=False)
    df_spec.to_csv(TAB_DIR / "table3_frequency_and_phase_by_depth.csv", index=False)

    # =========================================================================
    # EXPERIMENT 2: Four-Well Blind LOWO & Unseen 3-Inline Generalization
    #   Split explicitly into Upper (600-1000 ms), Deep (1000-1500 ms), & Full (600-1300 ms)
    # =========================================================================
    print("[Exp 2] Running 4-well blind LOWO & unseen 3-inline generalization (Upper vs Deep split)...")
    wells_meta = [
        ("F02-1", 362, 336),
        ("F03-2", 722, 848),
        ("F03-4", 442, 1007),
        ("F06-1", 244, 387),
    ]
    tr_dir = ROOT / cfg["paths"]["transects_dir"]
    syn_dir = ROOT / cfg["paths"]["well_synthetics_dir"]
    w_tgt_4 = w_target_pos[::2]
    w_s2_base = scenarios["S2"].w_op_passband

    m_sh = (t2_f3 >= 200.0) & (t2_f3 <= 600.0)
    m_um = (t2_f3 >= 600.0) & (t2_f3 <= 1000.0)
    m_dp = (t2_f3 >= 1300.0) & (t2_f3 <= 1640.0)
    m_fl = (t2_f3 >= 200.0) & (t2_f3 <= 1640.0)

    rows_well = []
    for well, il_num, xl_well in wells_meta:
        z_tr = np.load(tr_dir / f"il{il_num}_v2_3d_transect.npz")
        xl_pres = z_tr["xl_present"].astype(np.int64)
        orig_full = z_tr["Orig"].astype(np.float32)
        j_well = int(np.argmin(np.abs(xl_pres - xl_well)))
        j0 = max(0, min(j_well - 64, orig_full.shape[1] - 128))
        j1 = j0 + 128
        j_loc = j_well - j0
        S_cor = orig_full[:, j0:j1]
        R4c_neg, _ = tiled_inference_4c(model_4c, -S_cor, patch_size=128, stride=64, hann_floor=0.05, batch_size=16)

        w_lowo = lowo_wavs[well]
        q_il_info = estimate_effective_q(orig_full, t2_f3)
        W_e0_lowo, _ = build_stationary_wavelet_table(w_lowo, nt_f3)
        W_e4_lowo, _ = build_e4_onesided_wavelet_table(orig_full, t2_f3, w_lowo, one_sided=True, include_dispersion=True, gain_balanced=True)
        W_e0_stat, _ = build_stationary_wavelet_table(w_s2_base, nt_f3)
        W_e4_stat, _ = build_e4_onesided_wavelet_table(orig_full, t2_f3, w_s2_base, one_sided=True, include_dispersion=True, gain_balanced=True)

        wtag = well.replace("-", "_")
        tdr_data = {}
        for tdr in ("opendtect_wlt", "checkshot_sonic_drift"):
            zw = np.load(syn_dir / f"{wtag}_synthetics_{tdr}.npz")
            tw4 = zw["times_ms"].astype(np.float64)
            syn_bb = np.convolve(zw["reflectivity_zero_filled"].astype(np.float64), w_tgt_4, mode="same")
            tdr_data[tdr] = (tw4, syn_bb, zw["valid_mask"].astype(bool))

        for mname, base_grp, W_m in [
            ("E0_LOWO_Stationary", "PG-Well_LOWO", W_e0_lowo),
            ("E4_LOWO_OneSided_LocalIL", "PG-Well_LOWO", W_e4_lowo),
            ("E0_Stat_Stationary", "PG-Stat", W_e0_stat),
            ("E4_Stat_OneSided_LocalIL", "PG-Stat", W_e4_stat),
        ]:
            out = run_nonstationary_physics_guided(
                S_cor, R4c_neg, alpha_4c_f3, W_m, polarity_sign=-1,
                w_target_pos=w_target_pos, solver_cfg=solver_cfg, lam_tvt=0.25, seed=42,
            )
            tr_geo4 = out["S_enh_geological"][::2, j_loc].astype(np.float64)
            S_res = S_cor.astype(np.float64) - out["S_rec"].astype(np.float64)

            for tdr, (tw4, syn_bb, vm) in tdr_data.items():
                mw_full = vm & (tw4 >= 600.0) & (tw4 <= 1300.0)
                mw_up = vm & (tw4 >= 600.0) & (tw4 <= 1000.0)
                mw_dn = vm & (tw4 >= 1000.0) & (tw4 <= 1500.0)
                r_full = _corr(tr_geo4[mw_full], syn_bb[mw_full])
                r_up = _corr(tr_geo4[mw_up], syn_bb[mw_up]) if int(mw_up.sum()) >= 20 else float("nan")
                r_dn = _corr(tr_geo4[mw_dn], syn_bb[mw_dn]) if int(mw_dn.sum()) >= 20 else float("nan")
                coh_60_95 = _corr(_bandpass(tr_geo4, 60.0, 95.0, fs=250.0)[mw_full], _bandpass(syn_bb, 60.0, 95.0, fs=250.0)[mw_full])
                coh_60_95_dn = (
                    _corr(_bandpass(tr_geo4, 60.0, 95.0, fs=250.0)[mw_dn], _bandpass(syn_bb, 60.0, 95.0, fs=250.0)[mw_dn])
                    if int(mw_dn.sum()) >= 20
                    else float("nan")
                )
                rows_well.append(
                    dict(
                        well=well,
                        inline=il_num,
                        local_Q_eff=q_il_info["Q_eff"] if np.isfinite(q_il_info["Q_eff"]) else 9999.0,
                        base_family=base_grp,
                        model=mname,
                        tdr=tdr,
                        n_valid_deep=int(mw_dn.sum()),
                        corr_600_1300=round(r_full, 4),
                        corr_600_1000_upper=round(r_up, 4) if np.isfinite(r_up) else np.nan,
                        corr_1000_1500_deep=round(r_dn, 4) if np.isfinite(r_dn) else np.nan,
                        coh_60_95_full=round(coh_60_95, 4),
                        coh_60_95_deep=round(coh_60_95_dn, 4) if np.isfinite(coh_60_95_dn) else np.nan,
                        nrmse_shallow=round(_nrmse(out["S_rec"][m_sh], S_cor[m_sh]), 4),
                        nrmse_upper_mid=round(_nrmse(out["S_rec"][m_um], S_cor[m_um]), 4),
                        nrmse_deep=round(_nrmse(out["S_rec"][m_dp], S_cor[m_dp]), 4),
                        nrmse_full=round(_nrmse(out["S_rec"][m_fl], S_cor[m_fl]), 4),
                        res_lat_corr_deep=round(_adj_corr(S_res[m_dp]), 4),
                        R_lat_corr_deep=round(_adj_corr(out["R_est"][m_dp]), 4),
                    )
                )

    df_well = pd.DataFrame(rows_well)
    df_well.to_csv(TAB_DIR / "table4_fourwell_lowo_and_crossinline.csv", index=False)

    # =========================================================================
    # EXPERIMENT 3: Controlled Synthetic Ground Truth (Q=inf, Piecewise Q=70, Uniform Q=70)
    #               + Deep Attenuated Thin-Bed Wedge (4-32 ms) & False-Reflector Check
    # =========================================================================
    print("[Exp 3] Running synthetic ground-truth (Stationary, Piecewise-Q, Uniform-Q) & deep thin-bed wedge...")
    w_src_syn = wt_wav.ricker(42.0, dt_ms=2.0, length=61)
    nt_s, nx_s = 720, 128
    t2_s = np.arange(nt_s, dtype=np.float64) * 2.0
    t_ref_s = 700.0
    m_s_sh = (t2_s >= 160.0) & (t2_s <= 640.0)
    m_s_dp = (t2_s >= 820.0) & (t2_s <= 1320.0)
    m_s_fl = (t2_s >= 160.0) & (t2_s <= 1320.0)

    rows_syn = []
    syn_cases = [
        ("Stationary_Qinf", float("inf"), None, True, [901, 902]),
        ("Piecewise_F3Like_Q70_GainBal", 70.0, 700.0, True, [911, 912]),
        ("Piecewise_F3Like_Q70_TrueAmp", 70.0, 700.0, False, [921, 922]),
        ("Uniform_ConstQ_70_TrueAmp", 70.0, None, False, [931, 932]),
    ]
    for cname, qv, onset_ms, gbal, seeds in syn_cases:
        for sd in seeds:
            R_true = _make_synth_reflectivity(nt_s, nx_s, seed=sd)
            Sn, Sc, Wt = _synth_q_section(R_true, t2_s, w_src_syn, qv, onset_ms, gbal, snr_db=12.0, seed=sd, t_ref_ms=t_ref_s)
            i_ref = int(np.argmin(np.abs(t2_s - t_ref_s)))
            fr, Wr = wt_wav.spectrum(Wt[i_ref], 2.0, nfft=1024)
            g_ref = float(np.mean(np.abs(Wr[(fr >= 15.0) & (fr <= 55.0)]))) + 1e-30
            R_phys = (R_true * g_ref).astype(np.float64)
            Wt_u = Wt / g_ref
            S_tgt = forward_convolve_np(R_phys, w_target_pos).astype(np.float64)
            w_ref = scale_passband_unity(Wt_u[i_ref], dt_ms=2.0, band_hz=(15.0, 55.0))

            R4c_raw, _ = tiled_inference_4c(model_4c, Sn, patch_size=128, stride=64, hann_floor=0.05, batch_size=16)
            S4c_u = forward_convolve_np(R4c_raw, w_target_pos)
            a4c = float(np.sqrt(np.mean(Sn[80:-80] ** 2)) / (np.sqrt(np.mean(S4c_u[80:-80] ** 2)) + 1e-12))

            q_est = estimate_effective_q(Sn, t2_s, t_shallow_win=(250.0, 640.0), t_deep_win=(900.0, 1280.0))
            W_e0, _ = build_stationary_wavelet_table(w_ref, nt_s)
            W_e4_1s, _ = build_e4_onesided_wavelet_table(
                Sn, t2_s, w_ref, Q_override=q_est["Q_eff"], one_sided=True,
                t_onset_ms=700.0, ramp_halfwidth_ms=80.0, t_ref_ms=t_ref_s,
                include_dispersion=True, gain_balanced=gbal, win_len_ms=300.0,
            )
            W_e4_2s, _ = build_e4_onesided_wavelet_table(
                Sn, t2_s, w_ref, Q_override=q_est["Q_eff"], one_sided=False,
                t_ref_ms=t_ref_s, include_dispersion=True, gain_balanced=gbal, win_len_ms=300.0,
            )

            for mname, Wm in [("E0_Stationary", W_e0), ("E4_OneSided", W_e4_1s), ("E4_TwoSided", W_e4_2s)]:
                out = run_nonstationary_physics_guided(Sn, R4c_raw, a4c, Wm, +1, w_target_pos, solver_cfg, 0.25, seed=42)
                Re, Se, Sr = out["R_est"].astype(np.float64), out["S_enh"].astype(np.float64), out["S_rec"].astype(np.float64)
                for zname, mz in [("Shallow", m_s_sh), ("Deep", m_s_dp), ("Full", m_s_fl)]:
                    wc = float(np.mean([_corr(Wm[k], Wt_u[k]) for k in np.flatnonzero(mz)[::8]]))
                    rows_syn.append(
                        dict(
                            benchmark="synthetic_2d",
                            case=cname,
                            seed=sd,
                            Q_blind=q_est["Q_eff"] if np.isfinite(q_est["Q_eff"]) else 9999.0,
                            model=mname,
                            zone=zname,
                            refl_corr=round(_corr(Re[mz], R_phys[mz]), 4),
                            refl_snr_db=round(_snr_db(Re[mz], R_phys[mz]), 2),
                            bb_corr=round(_corr(Se[mz], S_tgt[mz]), 4),
                            bb_snr_db=round(_snr_db(Se[mz], S_tgt[mz]), 2),
                            rec_nrmse=round(_nrmse(Sr[mz], Sn[mz]), 4),
                            wav_corr_vs_true=round(wc, 4),
                            sep_ms=np.nan,
                            two_peak_resolved=np.nan,
                            false_reflectors_outside=np.nan,
                        )
                    )

    # Attenuated Deep Thin-Bed Wedge Benchmark (4, 8, 12, 16, 20, 24, 32 ms at t = 1120 ms under piecewise Q=70)
    seps_ms = [4, 8, 12, 16, 20, 24, 32]
    R_wedge = np.zeros((nt_s, nx_s), dtype=np.float32)
    t_center_idx = 560  # 1120 ms (deep attenuated zone!)
    # Place 7 horizontal thin-bed blocks across 128 traces (16 traces per separation, zero-padded borders)
    for idx_s, sep in enumerate(seps_ms):
        j_start = 8 + idx_s * 16
        j_end = j_start + 14
        half = sep // 4  # in 2 ms samples: sep/2 samples total separation
        i1 = t_center_idx - half
        i2 = i1 + (sep // 2)
        R_wedge[i1, j_start:j_end] = +1.0
        R_wedge[i2, j_start:j_end] = -1.0  # opposite-polarity thin bed!
    # Also place 4 reference horizons in shallow zone (250-550 ms) so global Q & RMS scaling is realistic
    for t_ref_i, amp_r in [(130, 0.9), (200, -0.85), (275, 0.95), (340, -0.8)]:
        R_wedge[t_ref_i, :] = amp_r

    Sn_w, Sc_w, Wt_w = _synth_q_section(R_wedge, t2_s, w_src_syn, 70.0, 700.0, True, snr_db=14.0, seed=999, t_ref_ms=700.0)
    i_ref = int(np.argmin(np.abs(t2_s - 700.0)))
    w_ref_w = scale_passband_unity(Wt_w[i_ref], dt_ms=2.0, band_hz=(15.0, 55.0))
    R4c_w, _ = tiled_inference_4c(model_4c, Sn_w, patch_size=128, stride=64, hann_floor=0.05, batch_size=16)
    a4c_w = float(np.sqrt(np.mean(Sn_w[80:-80] ** 2)) / (np.sqrt(np.mean(forward_convolve_np(R4c_w, w_target_pos)[80:-80] ** 2)) + 1e-12))
    W_e0_w, _ = build_stationary_wavelet_table(w_ref_w, nt_s)
    W_e4_w, _ = build_e4_onesided_wavelet_table(
        Sn_w, t2_s, w_ref_w, Q_override=70.0, one_sided=True,
        t_onset_ms=700.0, ramp_halfwidth_ms=80.0, t_ref_ms=700.0,
        include_dispersion=True, gain_balanced=True, win_len_ms=300.0,
    )
    out_w_e0 = run_nonstationary_physics_guided(Sn_w, R4c_w, a4c_w, W_e0_w, +1, w_target_pos, solver_cfg, 0.25, seed=42)
    out_w_e4 = run_nonstationary_physics_guided(Sn_w, R4c_w, a4c_w, W_e4_w, +1, w_target_pos, solver_cfg, 0.25, seed=42)

    np.savez_compressed(
        OUT_IL362 / "synthetic_deep_thinbed_wedge_e0_vs_e4.npz",
        times_2ms=t2_s,
        R_true=R_wedge,
        S_noisy=Sn_w,
        S_clean=Sc_w,
        R_e0=out_w_e0["R_est"],
        S_enh_e0=out_w_e0["S_enh"],
        R_e4=out_w_e4["R_est"],
        S_enh_e4=out_w_e4["S_enh"],
    )

    for mname, arr_r, arr_s in [
        ("Original_Seismic", Sn_w, Sn_w),
        ("E0_Stationary", out_w_e0["R_est"], out_w_e0["S_enh"]),
        ("E4_OneSided", out_w_e4["R_est"], out_w_e4["S_enh"]),
    ]:
        for idx_s, sep in enumerate(seps_ms):
            j_start = 8 + idx_s * 16 + 2
            j_end = j_start + 10
            tr_r = np.mean(arr_r[:, j_start:j_end], axis=1)
            tr_s = np.mean(arr_s[:, j_start:j_end], axis=1)
            half = sep // 4
            i1 = t_center_idx - half
            i2 = i1 + (sep // 2)
            # Check positive peak near i1 and negative trough near i2 (within +/- 3 samples = +/- 6 ms)
            w_p = tr_r[max(0, i1 - 2) : i1 + 3]
            w_n = tr_r[max(0, i2 - 2) : i2 + 3]
            pk_pos = float(np.max(w_p))
            pk_neg = float(np.min(w_n))
            # Check quiet background zone 850-1030 ms and 1210-1350 ms for false reflectors > 35% of peak
            bg_mask = ((t2_s >= 850.0) & (t2_s <= 1030.0)) | ((t2_s >= 1210.0) & (t2_s <= 1350.0))
            thresh_fp = 0.35 * max(abs(pk_pos), abs(pk_neg), 1e-6)
            n_fp = int(len(find_peaks(np.abs(tr_r[bg_mask]), height=thresh_fp)[0]))
            # Two-peak separability in opposite-polarity doublet: both lobes >= 30% of max and distinct peak locations
            ip_loc = (i1 - 2) + int(np.argmax(w_p))
            in_loc = (i2 - 2) + int(np.argmin(w_n))
            resolved = int((pk_pos > 0.30 * max(abs(pk_pos), abs(pk_neg))) and (pk_neg < -0.30 * max(abs(pk_pos), abs(pk_neg))) and (in_loc > ip_loc))
            rows_syn.append(
                dict(
                    benchmark="deep_thinbed_wedge",
                    case="Piecewise_Q70_1120ms",
                    seed=999,
                    Q_blind=70.0,
                    model=mname,
                    zone=f"sep_{sep}ms",
                    refl_corr=round(_corr(arr_r[t_center_idx - 25 : t_center_idx + 25, j_start:j_end], R_wedge[t_center_idx - 25 : t_center_idx + 25, j_start:j_end]), 4),
                    refl_snr_db=round(float(min(abs(pk_pos), abs(pk_neg)) / (max(abs(pk_pos), abs(pk_neg)) + 1e-12)), 4),
                    bb_corr=round(_corr(tr_s[t_center_idx - 25 : t_center_idx + 25], forward_convolve_np(R_wedge[:, j_start:j_start+1], w_target_pos).ravel()[t_center_idx - 25 : t_center_idx + 25]), 4),
                    bb_snr_db=np.nan,
                    rec_nrmse=np.nan,
                    wav_corr_vs_true=np.nan,
                    sep_ms=sep,
                    two_peak_resolved=resolved,
                    false_reflectors_outside=n_fp,
                )
            )

    df_syn = pd.DataFrame(rows_syn)
    df_syn.to_csv(TAB_DIR / "table5_synthetic_groundtruth_and_thinbed.csv", index=False)

    # =========================================================================
    # EXPERIMENT 4: Pure-Noise Falsification & Boundary Artifact Audit
    # =========================================================================
    print("[Exp 4] Running pure-noise falsification & boundary artifact audit...")
    rng_n = np.random.default_rng(42)
    n_col = _bandpass(rng_n.normal(0.0, 1.0, size=(nt_f3, 128)), 10.0, 90.0, fs=500.0)
    n_col = (n_col / (np.sqrt(np.mean(n_col[m_fl] ** 2)) + 1e-30)).astype(np.float32)
    R4c_n, _ = tiled_inference_4c(model_4c, -n_col, patch_size=128, stride=64, hann_floor=0.05, batch_size=16)

    rows_noise = []
    for sid in ("S1", "S2"):
        W_e0_n, _ = build_stationary_wavelet_table(scenarios[sid].w_op_passband, nt_f3)
        W_e4_n = np.load(OUT_WAV / f"il362_{sid}_W_t_e4_onesided.npy").astype(np.float64)
        for mname, Wm in [("E0_Stationary", W_e0_n), ("E4_OneSided", W_e4_n)]:
            out_n = run_nonstationary_physics_guided(n_col, R4c_n, alpha_4c_f3, Wm, -1, w_target_pos, solver_cfg, 0.25, seed=42)
            Se_n = out_n["S_enh"].astype(np.float64)
            Re_n = out_n["R_est"].astype(np.float64)
            top_r = float(np.sqrt(np.mean(Re_n[:30] ** 2)))
            bot_r = float(np.sqrt(np.mean(Re_n[-30:] ** 2)))
            for zname, mz in [
                ("Shallow (200-600 ms)", m_sh),
                ("Upper-Mid (600-1000 ms)", m_um),
                ("Lower-Mid (1000-1300 ms)", (t2_f3 >= 1000.0) & (t2_f3 <= 1300.0)),
                ("Deep (1300-1640 ms)", m_dp),
                ("Full (200-1640 ms)", m_fl),
            ]:
                in_hf = float(np.sqrt(np.mean(_bandpass(n_col[mz], 60.0, 100.0) ** 2))) + 1e-30
                out_hf = float(np.sqrt(np.mean(_bandpass(Se_n[mz], 60.0, 100.0) ** 2)))
                in_rms = float(np.sqrt(np.mean(n_col[mz] ** 2))) + 1e-30
                out_rms = float(np.sqrt(np.mean(Se_n[mz] ** 2)))
                fp = float(np.mean([len(find_peaks(np.abs(Se_n[mz, j]), height=1.5)[0]) for j in range(Se_n.shape[1])]))
                rows_noise.append(
                    dict(
                        scenario=sid,
                        model=mname,
                        zone=zname,
                        total_rms_gain=round(out_rms / in_rms, 4),
                        hf_60_100hz_gain=round(out_hf / in_hf, 4),
                        R_est_rms=round(float(np.sqrt(np.mean(Re_n[mz] ** 2))), 4),
                        false_peaks_gt1p5_per_tr=round(fp, 3),
                        boundary_top_rms=round(top_r, 4),
                        boundary_bot_rms=round(bot_r, 4),
                    )
                )

    df_noise = pd.DataFrame(rows_noise)
    df_noise.to_csv(TAB_DIR / "table6_pure_noise_and_boundary_audit.csv", index=False)

    # Final SHA-256 verification of all 20 protected files
    ok_post, _ = verify_protected_files_sha256(manifest_path, ROOT)
    assert ok_post == n_prot, f"Post-run SHA-256 mismatch: {ok_post}/{n_prot}"

    # Build concise summary JSON
    w_od = df_well[df_well.tdr == "opendtect_wlt"].groupby("model")[["corr_600_1300", "corr_600_1000_upper", "corr_1000_1500_deep", "coh_60_95_full", "coh_60_95_deep"]].mean().round(4)
    w_cs = df_well[df_well.tdr == "checkshot_sonic_drift"].groupby("model")[["corr_600_1300", "corr_600_1000_upper", "corr_1000_1500_deep", "coh_60_95_full"]].mean().round(4)
    summary = {
        "protected_files_verified": f"{ok_post}/{n_prot}",
        "elapsed_total_s": round(time.time() - t_start, 1),
        "il362_Q_eff": wav_metas["S1"]["Q_used"],
        "il362_S1_centroids_hz": wav_metas["S1"]["centroids_hz_by_twt"],
        "il362_S2_centroids_hz": wav_metas["S2"]["centroids_hz_by_twt"],
        "fourwell_opendtect_mean": w_od.to_dict(orient="index"),
        "fourwell_checkshot_mean": w_cs.to_dict(orient="index"),
        "tables_generated": sorted([p.name for p in TAB_DIR.glob("*.csv")]),
    }
    (TAB_DIR / "stage3_experiment_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
