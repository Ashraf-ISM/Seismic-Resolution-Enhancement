"""Core F3 Seismic Resolution Enhancement & Slicing Engine.

Supports BOTH Stationary Stage 5 v2 AND Upgraded Non-Stationary Hybrid-Q
(Stage 3 E4-OneSided & E4-TwoSided with Causal Kolsky-Futterman Dispersion):
  - S1       : Stationary PG-Well (Stage 5 v2, 4-Well LSQ Wavelet)
  - S2       : Stationary PG-Stat (Stage 5 v2, Blind Statistical Wavelet)
  - S1_HQ    : Non-Stationary Hybrid-Q PG-Well (E4-OneSided, upgraded model)
  - S2_HQ    : Non-Stationary Hybrid-Q PG-Stat (E4-OneSided, well-blind upgraded)
  - S1_HQ_2S : Non-Stationary Hybrid-Q PG-Well (E4-TwoSided, full-depth Q)

Preserves all existing project files, checkpoints, and raw SEG-Y data read-only.
"""

from __future__ import annotations

import io
import sys
import threading
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import segyio
import yaml
from scipy.ndimage import uniform_filter
from scipy.signal import butter, resample_poly, sosfiltfilt

VIEWER_DIR = Path(__file__).resolve().parent
REPO_ROOT = VIEWER_DIR.parent
CACHE_DIR = VIEWER_DIR / "cache"
EXPORT_DIR = VIEWER_DIR / "exports"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

# Import exact locked Stage 5 v2 & Stage 3 Non-Stationary modules read-only
for _p in (
    REPO_ROOT / "notebooks/stage5_nonstationary/scripts",
    REPO_ROOT / "notebooks/stage5/corrected_validation/scripts",
    REPO_ROOT / "notebooks/stage5/scripts",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from nonstationary_physics_model import (  # noqa: E402
    build_e4_onesided_wavelet_table,
    run_nonstationary_physics_guided,
)
from physics_guided_model import (  # noqa: E402
    forward_convolve_np,
    load_4c_checkpoint,
    tiled_inference_4c,
)
from physics_guided_model_v2 import run_physics_guided_scenario_v2  # noqa: E402
from wavelet_scenarios import build_target_broadband_wavelet, load_all_scenarios  # noqa: E402

# Verified locked constants from Stage 6 / Stage 5 v2 / Stage 3 Hybrid-Q
GLOBAL_SURVEY_RMS = 2482.72
ALPHA_4C_GLOBAL = 4.492018222808838
EXPECTED_4C_SHA256 = "a69f2d108ffb29bbc84386dc386bdec283451370e9f820f2528e5bc382bae70a"
IL_MIN, IL_MAX = 100, 750
XL_MIN, XL_MAX = 300, 1250
DISPLAY_T_MIN, DISPLAY_T_MAX = 200.0, 1640.0

WELLS = [
    {"name": "F02-1", "inline": 362, "crossline": 336, "note": "Clinoform tie well"},
    {"name": "F03-2", "inline": 722, "crossline": 848, "note": "Northern incomplete IL"},
    {"name": "F03-4", "inline": 442, "crossline": 1007, "note": "Eastern faulted zone"},
    {"name": "F06-1", "inline": 244, "crossline": 387, "note": "Southern tie well"},
]

MODEL_SPECS = {
    "S1_HQ": {
        "label": "Hybrid-Q PG-Well (Non-Stationary E4-1S, Upgraded)",
        "short": "Hybrid-Q PG-Well",
        "base_scenario": "S1",
        "nonstationary": True,
        "one_sided": True,
    },
    "S2_HQ": {
        "label": "Hybrid-Q PG-Stat (Non-Stationary E4-1S, Blind)",
        "short": "Hybrid-Q PG-Stat",
        "base_scenario": "S2",
        "nonstationary": True,
        "one_sided": True,
    },
    "S1_HQ_2S": {
        "label": "Hybrid-Q PG-Well (Non-Stationary E4-2S, Full-Depth)",
        "short": "Hybrid-Q 2-Sided",
        "base_scenario": "S1",
        "nonstationary": True,
        "one_sided": False,
    },
    "S1": {
        "label": "Stationary PG-Well (4-Well LSQ)",
        "short": "Stationary PG-Well",
        "base_scenario": "S1",
        "nonstationary": False,
        "one_sided": True,
    },
    "S2": {
        "label": "Stationary PG-Stat (Blind Statistical)",
        "short": "Stationary PG-Stat",
        "base_scenario": "S2",
        "nonstationary": False,
        "one_sided": True,
    },
}

SCENARIO_LABELS = {k: v["label"] for k, v in MODEL_SPECS.items()}
VALID_MODELS = tuple(MODEL_SPECS.keys())

REFL_VIEW_SPECS = {
    "sparse_peaks": {
        "label": "Sparse Peak-Picked Reflectivity (Impulses)",
        "short": "Sparse Reflectivity Peaks",
    },
    "conf_masked": {
        "label": "Confidence-Masked Reflectivity (R_mask)",
        "short": "Confidence-Masked R_est",
    },
    "rel_ai": {
        "label": "Relative Acoustic Impedance (rAI)",
        "short": "Relative Acoustic Impedance",
    },
    "raw_refl": {
        "label": "Raw Band-Limited Reflectivity (R_est)",
        "short": "Raw Reflectivity R_est",
    },
}
VALID_REFL_VIEWS = tuple(REFL_VIEW_SPECS.keys())


class F3EnhancementEngine:
    """Thread-safe engine for interactive F3 inline/crossline browsing and enhancement."""

    def __init__(self, repo_root: Path = REPO_ROOT, verify_sha256: bool = True):
        self.repo_root = Path(repo_root)
        self.segy_path = self.repo_root / "data/f3/raw/Seismic_data.sgy"
        self.ckpt_path = self.repo_root / "notebooks/outputs/stage4c/unet_4c_best.pt"
        self.cfg5_path = self.repo_root / "notebooks/stage5/config/stage5_config.yaml"
        self.cfg_ns_path = (
            self.repo_root / "notebooks/stage5_nonstationary/config/stage5_nonstationary_config.yaml"
        )
        self.cube_path = (
            self.repo_root
            / "notebooks/stage6_final/outputs/cube_3d_il352_372/f3_3d_subvolume_il352_372_float16.npz"
        )
        self.transects_dir = (
            self.repo_root / "notebooks/stage6_final/outputs/transects_survey_wide"
        )
        self.nonstat_il362_dir = (
            self.repo_root / "notebooks/stage5_nonstationary/outputs/il362"
        )
        self.stage5_v2_dir = (
            self.repo_root / "notebooks/stage5/corrected_validation/outputs"
        )

        self._lock = threading.RLock()
        self._model = None
        self._scenarios = None
        self._w_target_pos = None
        self._cfg5 = None
        self._cfg_ns = None
        self._verify_sha256 = verify_sha256

        # In-memory caches
        self._orig_cache: dict[tuple[str, int], dict] = {}
        self._enh_cache: dict[tuple[str, int, str], dict] = {}
        self._wt_cache: dict[tuple[str, int, str], tuple[np.ndarray, dict]] = {}
        self._cube_data = None

        self._index_segy()
        self._load_precomputed_cube_meta()

    def _index_segy(self):
        if not self.segy_path.exists():
            raise FileNotFoundError(f"F3 SEG-Y file not found: {self.segy_path}")
        with segyio.open(str(self.segy_path), "r", ignore_geometry=True) as f:
            self.t4_ms = np.asarray(f.samples, dtype=np.float64)
            self.dt4_ms = float(segyio.tools.dt(f) / 1000.0)
            self.il_hdr = np.asarray(
                f.attributes(segyio.TraceField.INLINE_3D)[:], dtype=np.int64
            )
            self.xl_hdr = np.asarray(
                f.attributes(segyio.TraceField.CROSSLINE_3D)[:], dtype=np.int64
            )

        self.nt2 = 2 * len(self.t4_ms) - 1
        self.t2_ms = self.t4_ms[0] + np.arange(self.nt2, dtype=np.float64) * 2.0
        self.il_full = np.arange(int(self.il_hdr.min()), int(self.il_hdr.max()) + 1, dtype=np.int64)
        self.xl_full = np.arange(int(self.xl_hdr.min()), int(self.xl_hdr.max()) + 1, dtype=np.int64)

        self._il_to_traces: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        order_il = np.lexsort((self.xl_hdr, self.il_hdr))
        il_sorted = self.il_hdr[order_il]
        xl_sorted = self.xl_hdr[order_il]
        uniq_il, starts_il, counts_il = np.unique(
            il_sorted, return_index=True, return_counts=True
        )
        for il_v, st, cnt in zip(uniq_il, starts_il, counts_il):
            self._il_to_traces[int(il_v)] = (
                order_il[st : st + cnt],
                xl_sorted[st : st + cnt],
            )

        self._xl_to_traces: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        order_xl = np.lexsort((self.il_hdr, self.xl_hdr))
        xl_s2 = self.xl_hdr[order_xl]
        il_s2 = self.il_hdr[order_xl]
        uniq_xl, starts_xl, counts_xl = np.unique(
            xl_s2, return_index=True, return_counts=True
        )
        for xl_v, st, cnt in zip(uniq_xl, starts_xl, counts_xl):
            self._xl_to_traces[int(xl_v)] = (
                order_xl[st : st + cnt],
                il_s2[st : st + cnt],
            )

    def _load_precomputed_cube_meta(self):
        self.precomputed_inlines = set()
        if self.cube_path.exists():
            with np.load(self.cube_path) as z:
                self.cube_inlines = z["inlines"].astype(np.int64)
                self.precomputed_inlines.update(int(x) for x in self.cube_inlines)
        else:
            self.cube_inlines = np.array([], dtype=np.int64)
        for il_num in (244, 362, 442, 722):
            if (self.transects_dir / f"il{il_num:03d}_v2_3d_transect.npz").exists():
                self.precomputed_inlines.add(il_num)

    def _ensure_model_loaded(self):
        with self._lock:
            if self._model is not None:
                return
            self._cfg5 = yaml.safe_load(self.cfg5_path.read_text(encoding="utf-8"))
            self._cfg_ns = yaml.safe_load(self.cfg_ns_path.read_text(encoding="utf-8"))
            exp_sha = EXPECTED_4C_SHA256 if self._verify_sha256 else None
            self._model, _ = load_4c_checkpoint(self.ckpt_path, expected_sha256=exp_sha)
            self._scenarios = {s.scenario_id: s for s in load_all_scenarios(self.repo_root)}
            self._w_target_pos, _ = build_target_broadband_wavelet()

    def get_metadata(self) -> dict:
        cached_disk = [p.stem for p in sorted(CACHE_DIR.glob("*.npz"))]
        return {
            "il_min": int(self.il_full[0]),
            "il_max": int(self.il_full[-1]),
            "xl_min": int(self.xl_full[0]),
            "xl_max": int(self.xl_full[-1]),
            "t_min_ms": float(self.t2_ms[0]),
            "t_max_ms": float(self.t2_ms[-1]),
            "display_t_min_ms": DISPLAY_T_MIN,
            "display_t_max_ms": DISPLAY_T_MAX,
            "dt_ms": 2.0,
            "global_rms": GLOBAL_SURVEY_RMS,
            "alpha_4c": ALPHA_4C_GLOBAL,
            "wells": WELLS,
            "precomputed_inlines": sorted(self.precomputed_inlines),
            "cached_disk_keys": cached_disk,
            "scenarios": [
                {"id": k, "label": v["label"], "nonstationary": v["nonstationary"]}
                for k, v in MODEL_SPECS.items()
            ],
            "refl_views": [
                {"id": k, "label": v["label"], "short": v["short"]}
                for k, v in REFL_VIEW_SPECS.items()
            ],
        }

    def get_original_section(self, mode: str, line_num: int) -> dict:
        """Read and resample one full inline or crossline (~40 ms on disk)."""
        mode = mode.lower().strip()
        line_num = int(line_num)
        key = (mode, line_num)
        if key in self._orig_cache:
            return self._orig_cache[key]

        if mode == "inline":
            if line_num not in self._il_to_traces:
                raise ValueError(f"Inline {line_num} not in F3 survey ({self.il_full[0]}..{self.il_full[-1]})")
            trace_idx, coords_present = self._il_to_traces[line_num]
            full_axis = self.xl_full
            axis_label = "Crossline"
        elif mode == "crossline":
            if line_num not in self._xl_to_traces:
                raise ValueError(f"Crossline {line_num} not in F3 survey ({self.xl_full[0]}..{self.xl_full[-1]})")
            trace_idx, coords_present = self._xl_to_traces[line_num]
            full_axis = self.il_full
            axis_label = "Inline"
        else:
            raise ValueError(f"Unsupported mode: {mode!r} (expected 'inline' or 'crossline')")

        with self._lock:
            with segyio.open(str(self.segy_path), "r", ignore_geometry=True) as f:
                s4 = np.stack(
                    [np.asarray(f.trace[int(k)], dtype=np.float64) for k in trace_idx],
                    axis=1,
                )

        live_present = np.all(np.isfinite(s4), axis=0) & (np.std(s4, axis=0) > 0)
        s2_present = resample_poly(s4, up=2, down=1, axis=0, padtype="line")[: self.nt2]
        s2_norm_present = (s2_present / GLOBAL_SURVEY_RMS).astype(np.float32)

        pos = np.searchsorted(full_axis, coords_present)
        s2_grid = np.full((self.nt2, len(full_axis)), np.nan, dtype=np.float32)
        valid_grid = np.zeros(len(full_axis), dtype=bool)
        s2_grid[:, pos] = s2_norm_present
        valid_grid[pos] = live_present

        out = {
            "mode": mode,
            "line_num": line_num,
            "t2_ms": self.t2_ms,
            "axis": full_axis,
            "axis_label": axis_label,
            "coords_present": coords_present,
            "pos_in_full": pos,
            "s2_norm_present": s2_norm_present,
            "Orig": s2_grid,
            "valid_grid": valid_grid,
            "n_present": int(len(coords_present)),
            "n_missing": int(len(full_axis) - len(coords_present)),
        }
        if len(self._orig_cache) >= 24:
            self._orig_cache.pop(next(iter(self._orig_cache)))
        self._orig_cache[key] = out
        return out

    def _get_nonstationary_wavelet_table(
        self, mode: str, line_num: int, model_id: str, d_orig: dict
    ) -> tuple[np.ndarray, dict]:
        """Build (and cache) the full-depth E4 Hybrid-Q wavelet table W_t (nt2, 61)
        estimated from the complete live line so Q_eff uses true shallow-vs-deep windows."""
        key = (mode, line_num, model_id)
        if key in self._wt_cache:
            return self._wt_cache[key]

        self._ensure_model_loaded()
        spec = MODEL_SPECS[model_id]
        base_sc = self._scenarios[spec["base_scenario"]]
        wc = self._cfg_ns["wavelet_e4_onesided"]
        qc = wc["q_estimation"]

        W_t, w_meta = build_e4_onesided_wavelet_table(
            S_obs_2ms=d_orig["s2_norm_present"],
            times_2ms=d_orig["t2_ms"],
            w_base_2ms=base_sc.w_op_passband,
            one_sided=bool(spec["one_sided"]),
            t_onset_ms=float(wc["t_onset_ms"]),
            ramp_halfwidth_ms=float(wc["ramp_halfwidth_ms"]),
            t_ref_ms=float(wc["t_ref_ms"]),
            f_ref_hz=float(wc["f_ref_hz"]),
            include_dispersion=bool(wc["include_dispersion"]),
            gain_balanced=bool(wc["gain_balanced_field"]),
            win_len_ms=float(wc["win_len_ms"]),
            overlap_frac=float(wc["overlap_frac"]),
            support_ms=float(wc["support_ms"]),
            lam_Q=float(wc["lam_Q"]),
            lam_t=float(wc["lam_t"]),
            lam_f=float(wc["lam_f"]),
            q_shallow_win=tuple(float(v) for v in qc["t_shallow_win_ms"]),
            q_deep_win=tuple(float(v) for v in qc["t_deep_win_ms"]),
        )
        if len(self._wt_cache) >= 24:
            self._wt_cache.pop(next(iter(self._wt_cache)))
        self._wt_cache[key] = (W_t, w_meta)
        return W_t, w_meta

    def _disk_cache_path(self, mode: str, line_num: int, scenario_id: str) -> Path:
        return CACHE_DIR / f"f3_{mode}_{line_num:04d}_{scenario_id}_v2.npz"

    def has_cached_enhancement(self, mode: str, line_num: int, scenario_id: str = "S1_HQ") -> bool:
        mode = mode.lower().strip()
        line_num = int(line_num)
        if (mode, line_num, scenario_id) in self._enh_cache:
            return True
        if self._disk_cache_path(mode, line_num, scenario_id).exists():
            return True
        if mode == "inline" and scenario_id in ("S1", "S2") and line_num in self.precomputed_inlines:
            return True
        if mode == "inline" and line_num == 362 and scenario_id in ("S1_HQ", "S2_HQ"):
            base_id = MODEL_SPECS[scenario_id]["base_scenario"]
            if (self.nonstat_il362_dir / f"il362_{base_id}_e4_onesided_outputs.npz").exists():
                return True
        return False

    def _try_load_il362_stationary_mask(
        self, line_num: int, scenario_id: str
    ) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
        """Load exact saved Stage 5 v2 6-scenario R_mask and S_rec on IL 362 if present."""
        if line_num != 362 or scenario_id not in ("S1", "S2"):
            return None, None, None
        sub = "S1_well_lsq" if scenario_id == "S1" else "S2_statistical"
        p_mask = self.stage5_v2_dir / sub / f"il362_{scenario_id}_R_mask.npy"
        p_srec = self.stage5_v2_dir / sub / f"il362_{scenario_id}_S_rec.npy"
        r_mask = np.load(p_mask).astype(bool) if p_mask.exists() else None
        s_rec = np.load(p_srec).astype(np.float32) if p_srec.exists() else None
        src = "6-scenario R_mask" if r_mask is not None else None
        return r_mask, s_rec, src

    def _try_load_precomputed_or_disk(self, mode: str, line_num: int, scenario_id: str) -> dict | None:
        key = (mode, line_num, scenario_id)
        if key in self._enh_cache:
            return self._enh_cache[key]

        # 1. Viewer disk cache
        cp = self._disk_cache_path(mode, line_num, scenario_id)
        if cp.exists():
            with np.load(cp) as z:
                q_val = str(z["q_eff"]) if "q_eff" in z.files else "stationary"
                s_rec = z["S_rec"].astype(np.float32) if "S_rec" in z.files else None
                res = {
                    "mode": mode,
                    "line_num": line_num,
                    "scenario_id": scenario_id,
                    "source": "viewer_cache",
                    "q_eff": q_val,
                    "t2_ms": z["t2_ms"].astype(np.float64),
                    "axis": z["axis"].astype(np.int64),
                    "axis_label": "Crossline" if mode == "inline" else "Inline",
                    "Orig": z["Orig"].astype(np.float32),
                    "U_Net": z["U_Net"].astype(np.float32),
                    "S_enh": z["S_enh"].astype(np.float32),
                    "S_rec": s_rec,
                    "R_est": z["R_est"].astype(np.float32),
                    "R_mask": None,
                    "R_mask_source": None,
                    "S_diff": (z["S_enh"] - z["Orig"]).astype(np.float32),
                    "elapsed_s": 0.0,
                }
            self._store_enh_mem(key, res)
            return res

        # 2. Precomputed Stage 3 Non-Stationary Hybrid-Q IL 362
        if mode == "inline" and line_num == 362 and scenario_id in ("S1_HQ", "S2_HQ"):
            base_id = MODEL_SPECS[scenario_id]["base_scenario"]
            p_ns = self.nonstat_il362_dir / f"il362_{base_id}_e4_onesided_outputs.npz"
            if p_ns.exists():
                d_orig = self.get_original_section("inline", 362)
                with np.load(p_ns) as z:
                    s_enh = z["S_enh"].astype(np.float32)
                    s_rec = z["S_rec"].astype(np.float32) if "S_rec" in z.files else None
                    r_est = z["R_est"].astype(np.float32)
                    r_mask = z["R_mask"].astype(bool) if "R_mask" in z.files else None
                # Also grab Frozen 4C from Stage 6 cube if available
                unet_arr = d_orig["Orig"].copy()
                if self.cube_path.exists():
                    with np.load(self.cube_path) as zc:
                        i362 = int(np.where(zc["inlines"] == 362)[0][0])
                        unet_arr = zc["Frozen_4C_aligned"][i362].astype(np.float32)
                res = {
                    "mode": mode,
                    "line_num": 362,
                    "scenario_id": scenario_id,
                    "source": "stage3_hybridQ_precomputed",
                    "q_eff": "85.2",
                    "t2_ms": d_orig["t2_ms"],
                    "axis": d_orig["axis"],
                    "axis_label": "Crossline",
                    "Orig": d_orig["Orig"],
                    "U_Net": unet_arr,
                    "S_enh": s_enh,
                    "S_rec": s_rec,
                    "R_est": r_est,
                    "R_mask": r_mask,
                    "R_mask_source": "6-scenario R_mask" if r_mask is not None else None,
                    "S_diff": (s_enh - d_orig["Orig"]).astype(np.float32),
                    "elapsed_s": 0.0,
                }
                self._store_enh_mem(key, res)
                return res

        # 3. Stage 6 precomputed 3D subvolume (IL 352-372, Stationary S1/S2)
        if mode == "inline" and scenario_id in ("S1", "S2") and self.cube_path.exists():
            idx_matches = np.where(self.cube_inlines == line_num)[0]
            if len(idx_matches) == 1:
                i = int(idx_matches[0])
                with self._lock:
                    if self._cube_data is None:
                        z = np.load(self.cube_path)
                        self._cube_data = {k: z[k] for k in z.files}
                cd = self._cube_data
                orig = cd["Orig"][i].astype(np.float32)
                unet = cd["Frozen_4C_aligned"][i].astype(np.float32)
                s_enh = cd[f"Stage5_v2_{scenario_id}"][i].astype(np.float32)
                r_est = cd[f"Stage5_v2_{scenario_id}_R"][i].astype(np.float32)
                r_mask, s_rec, r_mask_src = self._try_load_il362_stationary_mask(line_num, scenario_id)
                res = {
                    "mode": mode,
                    "line_num": line_num,
                    "scenario_id": scenario_id,
                    "source": "stage6_3d_cube",
                    "q_eff": "stationary",
                    "t2_ms": cd["times_2ms_ms"].astype(np.float64),
                    "axis": cd["crosslines"].astype(np.int64),
                    "axis_label": "Crossline",
                    "Orig": orig,
                    "U_Net": unet,
                    "S_enh": s_enh,
                    "S_rec": s_rec,
                    "R_est": r_est,
                    "R_mask": r_mask,
                    "R_mask_source": r_mask_src,
                    "S_diff": (s_enh - orig).astype(np.float32),
                    "elapsed_s": 0.0,
                }
                self._store_enh_mem(key, res)
                return res

        # 4. Stage 6 precomputed transects (IL 244, 362, 442, 722, Stationary S1/S2)
        if mode == "inline" and scenario_id in ("S1", "S2"):
            tp = self.transects_dir / f"il{line_num:03d}_v2_3d_transect.npz"
            if tp.exists():
                with np.load(tp) as z:
                    orig = z["Orig"].astype(np.float32)
                    unet = z["Frozen_4C_aligned"].astype(np.float32)
                    s_enh = z[f"{scenario_id}_v2_enh"].astype(np.float32)
                    r_est = z[f"{scenario_id}_v2_R"].astype(np.float32)
                    t2 = z["times_2ms_ms"].astype(np.float64)
                r_mask, s_rec, r_mask_src = self._try_load_il362_stationary_mask(line_num, scenario_id)
                res = {
                    "mode": mode,
                    "line_num": line_num,
                    "scenario_id": scenario_id,
                    "source": "stage6_transect",
                    "q_eff": "stationary",
                    "t2_ms": t2,
                    "axis": self.xl_full,
                    "axis_label": "Crossline",
                    "Orig": orig,
                    "U_Net": unet,
                    "S_enh": s_enh,
                    "S_rec": s_rec,
                    "R_est": r_est,
                    "R_mask": r_mask,
                    "R_mask_source": r_mask_src,
                    "S_diff": (s_enh - orig).astype(np.float32),
                    "elapsed_s": 0.0,
                }
                self._store_enh_mem(key, res)
                return res

        return None

    def _store_enh_mem(self, key, res):
        if len(self._enh_cache) >= 12:
            self._enh_cache.pop(next(iter(self._enh_cache)))
        self._enh_cache[key] = res

    def get_enhanced_section(
        self,
        mode: str,
        line_num: int,
        scenario_id: str = "S1_HQ",
        save_to_cache: bool = True,
    ) -> dict:
        """Return full-line Stationary v2 or Non-Stationary Hybrid-Q enhancement."""
        mode = mode.lower().strip()
        line_num = int(line_num)
        if scenario_id not in MODEL_SPECS:
            raise ValueError(f"Unsupported scenario_id: {scenario_id!r} (valid: {VALID_MODELS})")

        cached = self._try_load_precomputed_or_disk(mode, line_num, scenario_id)
        if cached is not None:
            return cached

        t0 = time.time()
        self._ensure_model_loaded()
        spec = MODEL_SPECS[scenario_id]
        d_orig = self.get_original_section(mode, line_num)
        S_in = d_orig["s2_norm_present"]

        inf = self._cfg5["inference_4c"]
        with self._lock:
            R_neg, _ = tiled_inference_4c(
                self._model,
                -S_in,
                patch_size=int(inf["patch_size"]),
                stride=int(inf["stride"]),
                hann_floor=float(inf["hann_floor"]),
                batch_size=int(inf["batch_size"]),
            )
            R_4c = (R_neg * ALPHA_4C_GLOBAL).astype(np.float32)
            S_4c = forward_convolve_np(R_4c, -self._w_target_pos).astype(np.float32)

            if spec["nonstationary"]:
                W_t, w_meta = self._get_nonstationary_wavelet_table(mode, line_num, scenario_id, d_orig)
                q_str = str(w_meta.get("Q_used", "inf"))
                res_v2 = run_nonstationary_physics_guided(
                    S_in,
                    R_neg,
                    ALPHA_4C_GLOBAL,
                    W_t,
                    -1,
                    self._w_target_pos,
                    self._cfg5["physics_guided_solver"],
                    lam_tvt=0.25,
                    seed=42,
                )
            else:
                q_str = "stationary"
                sc = self._scenarios[spec["base_scenario"]]
                res_v2 = run_physics_guided_scenario_v2(
                    S_in,
                    R_neg,
                    ALPHA_4C_GLOBAL,
                    sc.w_op_passband,
                    -1,
                    self._w_target_pos,
                    self._cfg5["physics_guided_solver"],
                    boundary_mode="full_reg_tapered_edge_tvt",
                    lam_tvt=0.25,
                    seed=42,
                )

        pos = d_orig["pos_in_full"]
        nx_full = len(d_orig["axis"])

        def _to_grid(arr: np.ndarray) -> np.ndarray:
            g = np.full((self.nt2, nx_full), np.nan, dtype=np.float32)
            g[:, pos] = arr
            return g

        orig_g = d_orig["Orig"]
        unet_g = _to_grid(S_4c)
        senh_g = _to_grid(res_v2["S_enh"])
        srec_g = _to_grid(res_v2["S_rec"])
        rest_g = _to_grid(res_v2["R_est"])
        elapsed = time.time() - t0

        out = {
            "mode": mode,
            "line_num": line_num,
            "scenario_id": scenario_id,
            "source": "computed_live_hybridQ" if spec["nonstationary"] else "computed_live_stationary",
            "q_eff": q_str,
            "t2_ms": self.t2_ms,
            "axis": d_orig["axis"],
            "axis_label": d_orig["axis_label"],
            "Orig": orig_g,
            "U_Net": unet_g,
            "S_enh": senh_g,
            "S_rec": srec_g,
            "R_est": rest_g,
            "R_mask": None,
            "R_mask_source": None,
            "S_diff": (senh_g - orig_g).astype(np.float32),
            "elapsed_s": round(elapsed, 2),
        }

        if save_to_cache:
            cp = self._disk_cache_path(mode, line_num, scenario_id)
            np.savez_compressed(
                cp,
                t2_ms=self.t2_ms,
                axis=d_orig["axis"],
                q_eff=np.array(q_str),
                Orig=orig_g.astype(np.float16),
                U_Net=unet_g.astype(np.float16),
                S_enh=senh_g.astype(np.float16),
                S_rec=srec_g.astype(np.float16),
                R_est=rest_g.astype(np.float16),
            )
        self._store_enh_mem((mode, line_num, scenario_id), out)
        return out

    def enhance_zoom_region(
        self,
        mode: str,
        line_num: int,
        t_min_ms: float,
        t_max_ms: float,
        x_min: float,
        x_max: float,
        scenario_id: str = "S1_HQ",
        pad_ms: float = 140.0,
        pad_traces: int = 64,
    ) -> dict:
        """Enhance ONLY a user-selected zoomed rectangle quickly (~2-3 s),
        or slice instantly (<20 ms) if the full line is already cached/precomputed.

        For Non-Stationary Hybrid-Q models, the time-varying wavelet table W_t is
        ALWAYS estimated on the full live line (true shallow-vs-deep Q_eff) and
        sliced cleanly to the physics-padded zoom window.
        """
        mode = mode.lower().strip()
        line_num = int(line_num)
        if scenario_id not in MODEL_SPECS:
            raise ValueError(f"Unsupported scenario_id: {scenario_id!r} (valid: {VALID_MODELS})")

        t0_req, t1_req = sorted([float(t_min_ms), float(t_max_ms)])
        x0_req, x1_req = sorted([float(x_min), float(x_max)])

        t0_req = max(float(self.t2_ms[0]), t0_req)
        t1_req = min(float(self.t2_ms[-1]), t1_req)
        if t1_req - t0_req < 20.0:
            mid = 0.5 * (t0_req + t1_req)
            t0_req, t1_req = max(float(self.t2_ms[0]), mid - 20.0), min(float(self.t2_ms[-1]), mid + 20.0)

        # Fast path: slice directly from cached/precomputed full section
        cached_full = self._try_load_precomputed_or_disk(mode, line_num, scenario_id)
        if cached_full is not None:
            t2 = cached_full["t2_ms"]
            ax = cached_full["axis"]
            it = np.where((t2 >= t0_req) & (t2 <= t1_req))[0]
            ix = np.where((ax >= x0_req) & (ax <= x1_req))[0]
            if len(it) < 4 or len(ix) < 4:
                raise ValueError("Selected zoom box is too small or outside valid coordinates.")
            orig_z = cached_full["Orig"][np.ix_(it, ix)]
            unet_z = cached_full["U_Net"][np.ix_(it, ix)]
            senh_z = cached_full["S_enh"][np.ix_(it, ix)]
            rest_z = cached_full["R_est"][np.ix_(it, ix)]
            srec_z = (
                cached_full["S_rec"][np.ix_(it, ix)]
                if cached_full.get("S_rec") is not None
                else None
            )
            rmask_z = (
                cached_full["R_mask"][np.ix_(it, ix)]
                if cached_full.get("R_mask") is not None
                else None
            )
            return self._pack_zoom_result(
                mode, line_num, scenario_id, cached_full["source"] + "_crop",
                cached_full.get("q_eff", "stationary"),
                t2[it], ax[ix], cached_full["axis_label"],
                orig_z, unet_z, senh_z, rest_z, elapsed_s=0.0,
                srec_z=srec_z, rmask_z=rmask_z,
                rmask_source=cached_full.get("R_mask_source"),
            )

        # Live physics-padded zoom enhancement (~2-3 s on CPU)
        t_start = time.time()
        self._ensure_model_loaded()
        spec = MODEL_SPECS[scenario_id]
        d_orig = self.get_original_section(mode, line_num)
        t2 = d_orig["t2_ms"]
        ax = d_orig["axis"]
        coords_present = d_orig["coords_present"]

        it_req = np.where((t2 >= t0_req) & (t2 <= t1_req))[0]
        ix_req = np.where((ax >= x0_req) & (ax <= x1_req))[0]
        if len(it_req) < 4 or len(ix_req) < 4:
            raise ValueError("Selected zoom box is too small or outside valid coordinates.")

        pad_samp = int(round(pad_ms / 2.0))
        it0 = max(0, int(it_req[0]) - pad_samp)
        it1 = min(self.nt2, int(it_req[-1]) + 1 + pad_samp)
        if it1 - it0 < 128:
            need = 128 - (it1 - it0)
            it0 = max(0, it0 - need // 2)
            it1 = min(self.nt2, it0 + 128)
            it0 = max(0, it1 - 128)

        p_in_box = np.where(
            (coords_present >= ax[ix_req[0]]) & (coords_present <= ax[ix_req[-1]])
        )[0]
        if len(p_in_box) < 2:
            raise ValueError("Selected zoom region contains only missing traces (northern survey gap).")

        nx_pres = len(coords_present)
        ip0 = max(0, int(p_in_box[0]) - pad_traces)
        ip1 = min(nx_pres, int(p_in_box[-1]) + 1 + pad_traces)
        if ip1 - ip0 < 128 and nx_pres >= 128:
            need = 128 - (ip1 - ip0)
            ip0 = max(0, ip0 - need // 2)
            ip1 = min(nx_pres, ip0 + 128)
            ip0 = max(0, ip1 - 128)

        S_sub = d_orig["s2_norm_present"][it0:it1, ip0:ip1]
        inf = self._cfg5["inference_4c"]
        with self._lock:
            R_neg, _ = tiled_inference_4c(
                self._model,
                -S_sub,
                patch_size=int(inf["patch_size"]),
                stride=int(inf["stride"]),
                hann_floor=float(inf["hann_floor"]),
                batch_size=int(inf["batch_size"]),
            )
            R_4c = (R_neg * ALPHA_4C_GLOBAL).astype(np.float32)
            S_4c = forward_convolve_np(R_4c, -self._w_target_pos).astype(np.float32)

            if spec["nonstationary"]:
                W_t_full, w_meta = self._get_nonstationary_wavelet_table(mode, line_num, scenario_id, d_orig)
                q_str = str(w_meta.get("Q_used", "inf"))
                W_sub = W_t_full[it0:it1, :]
                res_v2 = run_nonstationary_physics_guided(
                    S_sub,
                    R_neg,
                    ALPHA_4C_GLOBAL,
                    W_sub,
                    -1,
                    self._w_target_pos,
                    self._cfg5["physics_guided_solver"],
                    lam_tvt=0.25,
                    seed=42,
                )
            else:
                q_str = "stationary"
                sc = self._scenarios[spec["base_scenario"]]
                res_v2 = run_physics_guided_scenario_v2(
                    S_sub,
                    R_neg,
                    ALPHA_4C_GLOBAL,
                    sc.w_op_passband,
                    -1,
                    self._w_target_pos,
                    self._cfg5["physics_guided_solver"],
                    boundary_mode="full_reg_tapered_edge_tvt",
                    lam_tvt=0.25,
                    seed=42,
                )

        rel_t = it_req - it0
        sub_coords = coords_present[ip0:ip1]
        req_axis = ax[ix_req]
        common_mask = np.isin(sub_coords, req_axis)
        sub_keep_idx = np.where(common_mask)[0]
        target_pos = np.searchsorted(req_axis, sub_coords[sub_keep_idx])

        def _crop_to_req(arr_sub: np.ndarray) -> np.ndarray:
            g = np.full((len(it_req), len(req_axis)), np.nan, dtype=np.float32)
            g[:, target_pos] = arr_sub[np.ix_(rel_t, sub_keep_idx)]
            return g

        orig_z = d_orig["Orig"][np.ix_(it_req, ix_req)]
        unet_z = _crop_to_req(S_4c)
        senh_z = _crop_to_req(res_v2["S_enh"])
        srec_z = _crop_to_req(res_v2["S_rec"])
        rest_z = _crop_to_req(res_v2["R_est"])
        elapsed = time.time() - t_start

        src_tag = "padded_zoom_hybridQ" if spec["nonstationary"] else "padded_zoom_stationary"
        return self._pack_zoom_result(
            mode, line_num, scenario_id, src_tag, q_str,
            t2[it_req], req_axis, d_orig["axis_label"],
            orig_z, unet_z, senh_z, rest_z, elapsed_s=round(elapsed, 2),
            srec_z=srec_z, rmask_z=None, rmask_source=None,
        )

    def _pack_zoom_result(
        self, mode, line_num, scenario_id, source, q_eff, t_sub, ax_sub, axis_label,
        orig_z, unet_z, senh_z, rest_z, elapsed_s,
        srec_z=None, rmask_z=None, rmask_source=None,
    ) -> dict:
        metrics = compute_quick_metrics(orig_z, senh_z, rest_z, dt_ms=2.0)
        metrics["q_eff"] = q_eff
        return {
            "mode": mode,
            "line_num": line_num,
            "scenario_id": scenario_id,
            "source": source,
            "q_eff": q_eff,
            "t2_ms": t_sub,
            "axis": ax_sub,
            "axis_label": axis_label,
            "Orig": orig_z,
            "U_Net": unet_z,
            "S_enh": senh_z,
            "S_rec": srec_z,
            "R_est": rest_z,
            "R_mask": rmask_z,
            "R_mask_source": rmask_source,
            "S_diff": (senh_z - orig_z).astype(np.float32),
            "elapsed_s": elapsed_s,
            "metrics": metrics,
        }


def compute_sparse_peak_reflectivity(R: np.ndarray, thresh: float = 0.40) -> np.ndarray:
    """Extract signed vertical local extrema impulses above `thresh` on a pure-zero background.

    Turns continuous band-limited reflectivity R_est into a classic sparse seismic
    spike/impulse series (positive peaks and negative troughs only). Preserves NaN gaps.
    """
    R_arr = np.asarray(R, dtype=np.float32)
    valid = np.isfinite(R_arr)
    out = np.where(valid, np.float32(0.0), np.float32(np.nan))
    if R_arr.shape[0] < 3:
        return out

    r_clean = np.where(valid, R_arr, 0.0)
    thr = max(0.05, float(thresh))
    mid = r_clean[1:-1]
    prev = r_clean[:-2]
    nxt = r_clean[2:]
    v_mid = valid[1:-1] & valid[:-2] & valid[2:]

    pos_pk = v_mid & (mid >= prev) & (mid > nxt) & (mid >= thr)
    neg_pk = v_mid & (mid <= prev) & (mid < nxt) & (mid <= -thr)
    keep = pos_pk | neg_pk
    out[1:-1] = np.where(valid[1:-1], np.where(keep, mid, 0.0), np.nan)
    return out.astype(np.float32)


def compute_local_confidence_mask(
    R: np.ndarray,
    S_obs: np.ndarray,
    S_rec: np.ndarray | None = None,
    snr_threshold: float = 1.5,
    max_local_nrmse: float = 0.70,
    win_t: int = 15,
    win_x: int = 5,
) -> tuple[np.ndarray, str]:
    """Fast single-scenario confidence mask for live lines without a 6-scenario ensemble.

    Uses exact Stage 5 v2 rolling residual-RMS window (30 ms x 5 traces) combined with
    empirical F3 IL 362 median cross-scenario uncertainty floor (0.21) when S_rec is
    present, or local reflectivity amplitude-SNR gating when S_rec is absent.
    Operates strictly on live columns so northern survey NaN gaps never bleed laterally.
    """
    R_arr = np.asarray(R, dtype=np.float64)
    S_arr = np.asarray(S_obs, dtype=np.float64)
    valid = np.isfinite(R_arr) & np.isfinite(S_arr)
    mask_full = np.zeros(R_arr.shape, dtype=bool)
    live_cols = np.any(valid, axis=0)
    if not np.any(live_cols):
        return mask_full, "local residual-SNR mask"

    r_live = np.where(valid[:, live_cols], R_arr[:, live_cols], 0.0)
    s_live = np.where(valid[:, live_cols], S_arr[:, live_cols], 0.0)

    has_srec = S_rec is not None and np.any(np.isfinite(S_rec[:, live_cols]))
    if has_srec:
        srec_arr = np.asarray(S_rec[:, live_cols], dtype=np.float64)
        srec_live = np.where(np.isfinite(srec_arr), srec_arr, 0.0)
        res = s_live - srec_live
        sigma_res = np.sqrt(np.maximum(uniform_filter(res**2, size=(win_t, win_x), mode="nearest"), 0.0))
        obs_rms = np.sqrt(np.maximum(uniform_filter(s_live**2, size=(win_t, win_x), mode="nearest"), 1e-8))
        local_nrmse = sigma_res / (obs_rms + 1e-6)
        r_unc = np.hypot(sigma_res, 0.21)
        m_live = (np.abs(r_live) / (r_unc + 1e-6) >= snr_threshold) & (local_nrmse <= max_local_nrmse)
        src = "local residual-SNR mask"
    else:
        loc_rms_r = np.sqrt(np.maximum(uniform_filter(r_live**2, size=(win_t, win_x), mode="nearest"), 1e-8))
        m_live = np.abs(r_live) >= np.maximum(0.32, 0.85 * loc_rms_r)
        src = "local amplitude-SNR mask"

    mask_full[:, live_cols] = m_live & valid[:, live_cols]
    return mask_full, src


def compute_relative_acoustic_impedance(
    R: np.ndarray, dt_ms: float = 2.0, hp_hz: float = 6.0
) -> np.ndarray:
    """Band-limited vertical integration of R_est into Relative Acoustic Impedance (rAI).

    Integrates R_est along two-way time (cumsum), applies a zero-phase 4th-order
    Butterworth high-pass filter at 6 Hz to remove low-frequency drift, and scales
    to unit RMS. Positive R_est (impedance increase downward) steps up to higher
    (red) relative impedance layers; NaN survey gaps are preserved cleanly.
    """
    R_arr = np.asarray(R, dtype=np.float64)
    valid = np.isfinite(R_arr)
    out = np.full(R_arr.shape, np.nan, dtype=np.float32)
    live_cols = np.any(valid, axis=0)
    if not np.any(live_cols) or R_arr.shape[0] < 4:
        return out

    r_live = np.where(valid[:, live_cols], R_arr[:, live_cols], 0.0)
    z = np.cumsum(r_live, axis=0) * (dt_ms / 1000.0)
    nt = z.shape[0]

    if nt >= 32:
        sos = butter(4, hp_hz, btype="highpass", fs=1000.0 / dt_ms, output="sos")
        z_hp = sosfiltfilt(sos, z, axis=0)
    else:
        # Short zoom fallback: per-trace linear detrend
        t_idx = np.arange(nt, dtype=np.float64)
        t_c = t_idx - np.mean(t_idx)
        slope = np.sum(t_c[:, None] * (z - np.mean(z, axis=0, keepdims=True)), axis=0) / (
            np.sum(t_c**2) + 1e-12
        )
        z_hp = z - (np.mean(z, axis=0, keepdims=True) + t_c[:, None] * slope[None, :])

    rms = float(np.sqrt(np.mean(z_hp**2))) + 1e-12
    z_norm = (z_hp / rms).astype(np.float32)
    # Restore any individual NaNs inside live columns
    z_norm = np.where(valid[:, live_cols], z_norm, np.nan).astype(np.float32)
    out[:, live_cols] = z_norm
    return out


def build_refl_view(
    res: dict, refl_view: str = "sparse_peaks", peak_thresh: float = 0.40
) -> dict:
    """Transform R_est from a section/zoom result dict into one of 4 display modes."""
    rv = refl_view if refl_view in REFL_VIEW_SPECS else "sparse_peaks"
    R = res["R_est"]
    valid = np.isfinite(R)
    n_valid = max(1, int(np.sum(valid)))

    if rv == "sparse_peaks":
        thr = max(0.05, float(peak_thresh))
        arr = compute_sparse_peak_reflectivity(R, thresh=thr)
        kept = 100.0 * float(np.sum(valid & (np.abs(arr) > 0))) / n_valid
        return {
            "view_id": rv,
            "data": arr,
            "title": f"Sparse Reflectivity Peaks (|R|>={thr:.2f}, {kept:.1f}%)",
            "short_label": f"Reflectivity Peaks (|R|>={thr:.2f})",
            "cmap_override": None,
            "clip_scale": 0.72,
            "sharp_peaks": True,
            "mask_source": None,
            "kept_pct": round(kept, 1),
        }

    if rv == "conf_masked":
        if res.get("R_mask") is not None:
            mask = np.asarray(res["R_mask"], dtype=bool)
            msrc = res.get("R_mask_source") or "6-scenario R_mask"
        else:
            mask, msrc = compute_local_confidence_mask(
                R, res["Orig"], res.get("S_rec")
            )
        arr = np.where(valid, np.where(mask, R, 0.0), np.nan).astype(np.float32)
        kept = 100.0 * float(np.sum(valid & mask)) / n_valid
        short_src = "6-scen. R_mask" if "6-scenario" in msrc else msrc
        return {
            "view_id": rv,
            "data": arr,
            "title": f"Masked R_est ({short_src}, {kept:.0f}%)",
            "short_label": f"Masked R_est ({short_src})",
            "cmap_override": None,
            "clip_scale": 0.85,
            "sharp_peaks": False,
            "mask_source": msrc,
            "kept_pct": round(kept, 1),
        }

    if rv == "rel_ai":
        arr = compute_relative_acoustic_impedance(R, dt_ms=2.0, hp_hz=6.0)
        return {
            "view_id": rv,
            "data": arr,
            "title": "Relative Acoustic Impedance (rAI, >6 Hz)",
            "short_label": "Relative Acoustic Impedance (rAI)",
            "cmap_override": "RdYlBu_r",
            "clip_scale": 0.82,
            "sharp_peaks": False,
            "mask_source": None,
            "kept_pct": 100.0,
        }

    # raw_refl
    return {
        "view_id": "raw_refl",
        "data": np.asarray(R, dtype=np.float32),
        "title": "Raw Reflectivity (R_est)",
        "short_label": "Raw Reflectivity R_est",
        "cmap_override": None,
        "clip_scale": 0.85,
        "sharp_peaks": False,
        "mask_source": None,
        "kept_pct": 100.0,
    }


def compute_quick_metrics(orig: np.ndarray, enh: np.ndarray, refl: np.ndarray, dt_ms: float = 2.0) -> dict:
    """Compute lightweight live QC metrics (RMS ratio, centroid Hz, ACF FWHM, lat corr)."""
    valid = np.isfinite(orig) & np.isfinite(enh)
    if valid.sum() < 16:
        return {}
    o = np.where(valid, orig, 0.0).astype(np.float64)
    e = np.where(valid, enh, 0.0).astype(np.float64)
    r = np.where(np.isfinite(refl), refl, 0.0).astype(np.float64)

    live_cols = np.all(valid, axis=0)
    if live_cols.sum() < 2:
        live_cols = np.any(valid, axis=0)
    o_c, e_c, r_c = o[:, live_cols], e[:, live_cols], r[:, live_cols]

    rms_o = float(np.sqrt(np.mean(o_c**2))) + 1e-12
    rms_e = float(np.sqrt(np.mean(e_c**2)))
    corr_oe = float(np.corrcoef(o_c.ravel(), e_c.ravel())[0, 1]) if o_c.size > 4 else float("nan")

    nfft = max(512, 1 << int(np.ceil(np.log2(max(64, o_c.shape[0] * 2)))))
    freqs = np.fft.rfftfreq(nfft, d=dt_ms / 1000.0)
    win = np.hanning(o_c.shape[0])[:, None]
    po = np.mean(np.abs(np.fft.rfft(o_c * win, n=nfft, axis=0)) ** 2, axis=1)
    pe = np.mean(np.abs(np.fft.rfft(e_c * win, n=nfft, axis=0)) ** 2, axis=1)
    mask_nyq = (freqs >= 5.0) & (freqs <= 125.0)
    fc_o = float(np.sum(freqs[mask_nyq] * po[mask_nyq]) / (np.sum(po[mask_nyq]) + 1e-12))
    fc_e = float(np.sum(freqs[mask_nyq] * pe[mask_nyq]) / (np.sum(pe[mask_nyq]) + 1e-12))
    super_nyq_e = float(100.0 * np.sum(pe[freqs > 125.0]) / (np.sum(pe) + 1e-12))

    def _fwhm_ms(mat):
        nt = mat.shape[0]
        n2 = 1 << int(np.ceil(np.log2(2 * nt)))
        acf = np.mean(np.fft.irfft(np.abs(np.fft.rfft(mat, n=n2, axis=0)) ** 2, n=n2, axis=0), axis=1)
        if acf[0] <= 1e-12:
            return float("nan")
        acf = acf[: min(40, nt)] / acf[0]
        below = np.where(acf <= 0.5)[0]
        if len(below) == 0:
            return float("nan")
        k = int(below[0])
        if k == 0:
            return 0.0
        frac = (0.5 - acf[k - 1]) / (acf[k] - acf[k - 1] - 1e-12)
        return float(2.0 * (k - 1 + frac) * dt_ms)

    lat_o = float(np.corrcoef(o_c[:, :-1].ravel(), o_c[:, 1:].ravel())[0, 1]) if o_c.shape[1] > 2 else float("nan")
    lat_e = float(np.corrcoef(e_c[:, :-1].ravel(), e_c[:, 1:].ravel())[0, 1]) if e_c.shape[1] > 2 else float("nan")

    return {
        "rms_orig": round(rms_o, 3),
        "rms_enh": round(rms_e, 3),
        "rms_ratio": round(rms_e / rms_o, 3),
        "corr_orig_enh": round(corr_oe, 3),
        "f_cent_orig_hz": round(fc_o, 2),
        "f_cent_enh_hz": round(fc_e, 2),
        "fwhm_orig_ms": round(_fwhm_ms(o_c), 2),
        "fwhm_enh_ms": round(_fwhm_ms(e_c), 2),
        "lat_corr_orig": round(lat_o, 3),
        "lat_corr_enh": round(lat_e, 3),
        "super_nyq_pct": round(super_nyq_e, 4),
        "r_max_abs": round(float(np.max(np.abs(r_c))), 3),
    }


def _signed_maxabs_pool_vertical(data: np.ndarray, target_h: int) -> np.ndarray:
    """Downsample vertically while preserving every 1-sample reflector spike and its sign."""
    nr, nc = data.shape
    out = np.full((target_h, nc), np.nan, dtype=np.float32)
    edges = np.linspace(0, nr, target_h + 1, dtype=int)
    cols = np.arange(nc)
    for i in range(target_h):
        r0 = int(edges[i])
        r1 = max(r0 + 1, int(edges[i + 1]))
        blk = data[r0:r1]
        fin = np.isfinite(blk)
        all_nan = ~np.any(fin, axis=0)
        abs_b = np.where(fin, np.abs(blk), -1.0)
        idx = np.argmax(abs_b, axis=0)
        vals = blk[idx, cols]
        vals[all_nan] = np.nan
        out[i] = vals
    return out


def render_section_png_bytes(
    arr: np.ndarray,
    t_ms: np.ndarray,
    axis: np.ndarray,
    clip: float = 3.0,
    cmap: str = "RdBu_r",
    t_range: tuple[float, float] | None = None,
    width_px: int = 860,
    height_px: int = 440,
    sharp_peaks: bool = False,
) -> bytes:
    """Fast borderless colormap PNG for HTML5 interactive canvas."""
    if t_range is not None:
        m = (t_ms >= t_range[0]) & (t_ms <= t_range[1])
        data = arr[m]
    else:
        data = arr

    if sharp_peaks and data.shape[0] > height_px:
        data = _signed_maxabs_pool_vertical(data, height_px)

    cm = plt.get_cmap(cmap).copy()
    cm.set_bad(color="#e5e7eb")
    normed = np.clip((data + clip) / (2.0 * clip), 0.0, 1.0)
    rgba = (cm(np.ma.masked_invalid(normed)) * 255).astype(np.uint8)

    from PIL import Image

    im = Image.fromarray(rgba, mode="RGBA")
    if im.size != (width_px, height_px):
        resamp = Image.Resampling.NEAREST if sharp_peaks else Image.Resampling.BILINEAR
        im = im.resize((width_px, height_px), resamp)
    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def render_zoom_diagnostics_png_bytes(
    zoom_res: dict,
    clip: float = 3.0,
    cmap: str = "RdBu_r",
    refl_view: str = "sparse_peaks",
    peak_thresh: float = 0.40,
) -> bytes:
    """Render center-trace wiggle comparison and local amplitude spectrum for the zoomed box."""
    orig = zoom_res["Orig"]
    enh = zoom_res["S_enh"]
    rv = build_refl_view(zoom_res, refl_view=refl_view, peak_thresh=peak_thresh)
    refl_disp = rv["data"]
    t_ms = zoom_res["t2_ms"]
    ax_coords = zoom_res["axis"]
    sc_short = MODEL_SPECS.get(zoom_res["scenario_id"], {}).get("short", zoom_res["scenario_id"])
    q_tag = f" (Q_eff={zoom_res['q_eff']})" if zoom_res.get("q_eff") not in (None, "stationary") else ""

    live_cols = np.where(np.all(np.isfinite(orig) & np.isfinite(enh), axis=0))[0]
    mid_c = int(live_cols[len(live_cols) // 2]) if len(live_cols) > 0 else orig.shape[1] // 2
    coord_val = int(ax_coords[mid_c])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.6), dpi=130)
    fig.patch.set_facecolor("white")

    o_tr = orig[:, mid_c]
    e_tr = enh[:, mid_c]
    r_tr = refl_disp[:, mid_c]
    ax1.plot(t_ms, o_tr, color="#475569", lw=1.1, label="Original Seismic")
    ax1.plot(t_ms, e_tr, color="#b91c1c", lw=1.25, label=f"Enhanced: {sc_short}{q_tag}")

    if rv["view_id"] == "sparse_peaks":
        nz = np.isfinite(r_tr) & (np.abs(r_tr) > 0)
        if np.any(nz):
            ax1.vlines(
                t_ms[nz], 0.0, r_tr[nz] * 0.85,
                color="#1d4ed8", lw=1.35, alpha=0.92,
                label=f"{rv['short_label']} (x0.85)",
            )
            ax1.scatter(t_ms[nz], r_tr[nz] * 0.85, color="#1d4ed8", s=11, zorder=4)
        else:
            ax1.plot([], [], color="#1d4ed8", lw=1.35, label=f"{rv['short_label']} (none > thresh)")
    elif rv["view_id"] == "rel_ai":
        ax1.fill_between(
            t_ms, 0.0, np.nan_to_num(r_tr) * 0.70,
            color="#0f766e", alpha=0.18,
        )
        ax1.plot(t_ms, r_tr * 0.70, color="#0f766e", lw=1.1, label="Relative Impedance rAI (x0.70)")
    elif rv["view_id"] == "conf_masked":
        ax1.plot(t_ms, r_tr * 0.65, color="#1d4ed8", lw=1.0, alpha=0.85, label=f"{rv['short_label']} (x0.65)")
    else:
        ax1.plot(t_ms, r_tr * 0.65, color="#1d4ed8", lw=0.9, alpha=0.75, label="Raw Reflectivity R_est (x0.65)")

    ax1.axhline(0, color="#94a3b8", lw=0.6)
    ax1.set_title(f"Center Trace Overlay ({zoom_res['axis_label']} {coord_val})", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Two-Way Time (ms)", fontsize=9)
    ax1.set_ylabel("Amplitude (global RMS units)", fontsize=9)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.6, loc="upper right", frameon=True)

    o_v = orig[:, live_cols] if len(live_cols) > 0 else np.nan_to_num(orig)
    e_v = enh[:, live_cols] if len(live_cols) > 0 else np.nan_to_num(enh)
    nfft = max(512, 1 << int(np.ceil(np.log2(max(64, o_v.shape[0] * 2)))))
    freqs = np.fft.rfftfreq(nfft, d=0.002)
    win = np.hanning(o_v.shape[0])[:, None]
    ao = np.mean(np.abs(np.fft.rfft(o_v * win, n=nfft, axis=0)), axis=1)
    ae = np.mean(np.abs(np.fft.rfft(e_v * win, n=nfft, axis=0)), axis=1)
    ao /= np.max(ao) + 1e-12
    ae /= np.max(ae) + 1e-12

    ax2.plot(freqs, ao, color="#475569", lw=1.4, label="Original Seismic")
    ax2.plot(freqs, ae, color="#b91c1c", lw=1.5, label=f"Enhanced: {sc_short}{q_tag}")
    ax2.axvline(125.0, color="#0f172a", ls="--", lw=1.0, label="4 ms Nyquist (125 Hz)")
    ax2.axvspan(60.0, 95.0, color="#dbeafe", alpha=0.45, label="Resolution gain band (60-95 Hz)")
    ax2.set_xlim(0, 150)
    ax2.set_ylim(0, 1.08)
    ax2.set_title("Normalized Amplitude Spectrum (Zoomed Box)", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Frequency (Hz)", fontsize=9)
    ax2.set_ylabel("Normalized Amplitude", fontsize=9)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=7.8, loc="upper right", frameon=True)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", dpi=130)
    plt.close(fig)
    return buf.getvalue()


def export_comparison_figure(
    full_res: dict | None,
    orig_full: dict,
    zoom_res: dict | None,
    out_path: Path,
    clip: float = 3.0,
    cmap: str = "RdBu_r",
    t_range: tuple[float, float] = (DISPLAY_T_MIN, DISPLAY_T_MAX),
    refl_view: str = "sparse_peaks",
    peak_thresh: float = 0.40,
) -> Path:
    """Save a publication-quality PNG with full section (original + enhanced) and zoomed panels."""
    t2 = orig_full["t2_ms"]
    ax_full = orig_full["axis"]
    tm = (t2 >= t_range[0]) & (t2 <= t_range[1])
    ext_full = [ax_full[0], ax_full[-1], t2[tm][-1], t2[tm][0]]
    line_tag = f"{'IL' if orig_full['mode'] == 'inline' else 'XL'} {orig_full['line_num']}"

    active_res = full_res or zoom_res
    sc_id = active_res["scenario_id"] if active_res else "S1_HQ"
    sc_short = MODEL_SPECS.get(sc_id, {}).get("short", sc_id)
    q_eff = active_res.get("q_eff", "stationary") if active_res else "stationary"
    q_note = f" | Q_eff={q_eff}" if q_eff not in (None, "stationary") else " | Stationary"

    cm = plt.get_cmap(cmap).copy()
    cm.set_bad(color="#e5e7eb")

    has_zoom = zoom_res is not None
    nrows = 2 if has_zoom else 1
    ncols = 3 if has_zoom else 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 5.4 * nrows), dpi=200)
    if nrows == 1:
        axes = np.array([axes])
    fig.patch.set_facecolor("white")

    im0 = axes[0, 0].imshow(
        orig_full["Orig"][tm], cmap=cm, vmin=-clip, vmax=clip, aspect="auto", extent=ext_full
    )
    axes[0, 0].set_title(f"A. Original F3 Seismic ({line_tag})", fontsize=11, fontweight="bold")
    axes[0, 0].set_xlabel(orig_full["axis_label"])
    axes[0, 0].set_ylabel("TWT (ms)")

    if full_res is not None:
        axes[0, 1].imshow(
            full_res["S_enh"][tm], cmap=cm, vmin=-clip, vmax=clip, aspect="auto", extent=ext_full
        )
        axes[0, 1].set_title(f"B. Enhanced Seismic ({sc_short})", fontsize=11, fontweight="bold")
        axes[0, 1].set_xlabel(orig_full["axis_label"])
        axes[0, 1].set_ylabel("TWT (ms)")
        if ncols == 3:
            rv_full = build_refl_view(full_res, refl_view=refl_view, peak_thresh=peak_thresh)
            cm_r = plt.get_cmap(rv_full["cmap_override"] or cmap).copy()
            cm_r.set_bad(color="#e5e7eb")
            r_clip = clip * rv_full["clip_scale"]
            interp_r = "nearest" if rv_full["sharp_peaks"] else "bilinear"
            axes[0, 2].imshow(
                rv_full["data"][tm], cmap=cm_r, vmin=-r_clip, vmax=r_clip,
                aspect="auto", extent=ext_full, interpolation=interp_r,
            )
            axes[0, 2].set_title(f"C. {rv_full['title']}", fontsize=10.3, fontweight="bold")
            axes[0, 2].set_xlabel(orig_full["axis_label"])
            axes[0, 2].set_ylabel("TWT (ms)")
    else:
        axes[0, 1].text(
            0.5, 0.5, "Full-line enhancement not run yet\n(zoom-only region enhanced below)",
            ha="center", va="center", fontsize=11, color="#475569", transform=axes[0, 1].transAxes,
        )
        axes[0, 1].set_axis_off()
        if ncols == 3:
            axes[0, 2].set_axis_off()

    if has_zoom:
        zt0, zt1 = float(zoom_res["t2_ms"][0]), float(zoom_res["t2_ms"][-1])
        zx0, zx1 = float(zoom_res["axis"][0]), float(zoom_res["axis"][-1])
        for c_i in (0, 1):
            if full_res is None and c_i == 1:
                continue
            rect = plt.Rectangle(
                (zx0, zt0), zx1 - zx0, zt1 - zt0,
                fill=False, edgecolor="#111111", lw=1.8, ls="--",
            )
            axes[0, c_i].add_patch(rect)

        ext_z = [zx0, zx1, zt1, zt0]
        axes[1, 0].imshow(zoom_res["Orig"], cmap=cm, vmin=-clip, vmax=clip, aspect="auto", extent=ext_z)
        axes[1, 0].set_title(
            f"D. Zoomed Original ({int(zt0)}-{int(zt1)} ms, {orig_full['axis_label']} {int(zx0)}-{int(zx1)})",
            fontsize=10.5, fontweight="bold",
        )
        axes[1, 0].set_xlabel(orig_full["axis_label"])
        axes[1, 0].set_ylabel("TWT (ms)")

        axes[1, 1].imshow(zoom_res["S_enh"], cmap=cm, vmin=-clip, vmax=clip, aspect="auto", extent=ext_z)
        axes[1, 1].set_title(f"E. Zoomed Enhanced Seismic ({sc_short})", fontsize=10.5, fontweight="bold")
        axes[1, 1].set_xlabel(orig_full["axis_label"])
        axes[1, 1].set_ylabel("TWT (ms)")

        rv_z = build_refl_view(zoom_res, refl_view=refl_view, peak_thresh=peak_thresh)
        cm_rz = plt.get_cmap(rv_z["cmap_override"] or cmap).copy()
        cm_rz.set_bad(color="#e5e7eb")
        rz_clip = clip * rv_z["clip_scale"]
        interp_rz = "nearest" if rv_z["sharp_peaks"] else "bilinear"
        axes[1, 2].imshow(
            rv_z["data"], cmap=cm_rz, vmin=-rz_clip, vmax=rz_clip,
            aspect="auto", extent=ext_z, interpolation=interp_rz,
        )
        axes[1, 2].set_title(f"F. Zoomed {rv_z['title']}", fontsize=9.6, fontweight="bold")
        axes[1, 2].set_xlabel(orig_full["axis_label"])
        axes[1, 2].set_ylabel("TWT (ms)")

    fig.suptitle(
        f"F3 Seismic Resolution Enhancement — {line_tag} | {sc_short}{q_note} (Clip +/-{clip:.1f} RMS)",
        fontsize=13, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(left=0.055, right=0.892, top=0.92, bottom=0.06, wspace=0.22, hspace=0.28)
    cbar_ax = fig.add_axes([0.922, 0.14, 0.014, 0.72])
    fig.colorbar(im0, cax=cbar_ax, label="Normalized Amplitude (Global F3 RMS)")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path
