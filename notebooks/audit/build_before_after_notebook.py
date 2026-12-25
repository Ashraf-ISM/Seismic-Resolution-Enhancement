"""Builds (and optionally executes) notebooks/unet-on-f3/F3_Before_After_Seismic_Reconstruction_and_Validation.ipynb.

Usage:  python notebooks/audit/build_before_after_notebook.py [--execute]
The builder only assembles cells; every number in the notebook is computed when the notebook runs.
"""
import sys
from pathlib import Path
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell as md, new_code_cell as code

HERE = Path(__file__).resolve().parent
OUT_NB = HERE.parent / "unet-on-f3" / "F3_Before_After_Seismic_Reconstruction_and_Validation.ipynb"
C = []

# =====================================================================================================
# SECTION 1
# =====================================================================================================
C.append(md(r"""# F3 before / after seismic reconstruction and validation

**Project:** Self-Supervised Seismic Resolution Enhancement Using Deep Learning-Based Reflectivity Estimation
**Inline:** F3 IL 362 (through well F02-1 at XL 336). **Baseline model:** `notebooks/outputs/stage4/unet_synthetic_best.pt` (Stage 4, zero-shot, no fine-tuning).
**Source of truth for architecture / preprocessing / tiling:** `notebooks/unet-on-f3/F3_Pretrained_UNet_Field_Inference_and_Baseline_QC.ipynb` (left unchanged; its functions are re-used verbatim below).

## Section 1 - Scientific background

**Convolutional model.** A post-stack seismic trace is modelled as

$$S(t) = R(t) * W(t) \;(+\,\text{noise}),$$

with $S$ the seismic amplitude, $R$ the normal-incidence reflectivity $R_i=(AI_{i+1}-AI_i)/(AI_{i+1}+AI_i)$ and $W$ the seismic wavelet. $S$ is band-limited (here roughly 7-80 Hz for F3, Nyquist 125 Hz at 4 ms), $R$ is a broadband, sparse-looking series of interface contrasts. They are **different physical quantities with different units**: $S$ carries arbitrary processing gain, $R$ is dimensionless.

**What the U-Net does.** The network $f_\theta$ was trained on *synthetic* pairs and maps seismic patches to reflectivity patches, $\hat R=f_\theta(S)$. Its output is a **reflectivity estimate**, not a sharper seismic section.

**Forward modelling.** To compare the estimate with the data we must go back to the seismic domain: $\hat S = \hat R * W$. This needs a wavelet. The seismic data contain no information about frequencies the wavelet does not pass, so $\hat S$ is band-limited **by construction**; it can match the data only inside the wavelet band and cannot show more resolution than $W$ allows.

**Why a reconstruction is not an enhanced seismic result.**
* A good match $\hat S\approx S$ is a *necessary* data-consistency condition, not proof that $\hat R$ is right: many different reflectivities (the wavelet's null space) give the same band-limited seismic.
* Spiky $\hat R$ is broadband; energy it carries outside the data band (and above the original 125 Hz Nyquist) is *model prior*, not measurement.
* Higher resolution can only be claimed with quantitative evidence on known ground truth (synthetic wedges, calibrated wells), which Section 15-16 attempt and report honestly.

**Status of the wavelet (central caveat).** No well in this project yields a calibrated wavelet (audited gate: NOT CALIBRATED for all four wells; see `docs/well_tie/validation_report.md`). The wavelet used below is a **provisional statistical zero-phase wavelet** and F3 polarity is only provisionally "reversed" at one well. Everything derived from it is exploratory.

### Pre-declared decision rule for the final conclusion (Section 18)
Written before running, applied automatically:
1. *Exploratory reconstruction only* - default.
2. *Physically consistent reconstruction with pending independent resolution validation* - requires (a) both reflectivity polarities present in the prediction (min(frac_pos, frac_neg)/max >= 0.5) and (b) in-sample reconstruction correlation >= 0.5 with a fitted global gain.
3. *Validated resolution enhancement* - requires (a)+(b) **and** a calibrated wavelet **and** independent well validation (sign agreement >= 0.7 and hit rate >= 0.5 at wells with a passing tie gate) **and** wedge-test evidence that predicted reflectivity separates thinner beds than the data. Cannot be reached while no well passes the calibration gate."""))

# =====================================================================================================
# SECTION 2
# =====================================================================================================
C.append(md(r"""## Section 2 - Environment and project configuration

Project root detection, configuration object and paths follow the baseline notebook. All outputs go to `notebooks/outputs/f3_reconstruction/` (new directory); an assertion guards against writing into any existing Stage 3/4/5/field-inference output folder. The SEG-Y file is taken from `data/f3/raw/Seismic_data.sgy` (override with `F3_SEGY_PATH`)."""))
C.append(code(r'''
import os, sys, json, time, hashlib, platform, warnings, datetime as dt
from pathlib import Path
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import scipy
from scipy.signal import resample_poly, welch, fftconvolve, find_peaks
from scipy.linalg import solve_toeplitz
import matplotlib
import matplotlib.pyplot as plt
import segyio
import torch
import torch.nn as nn
from IPython.display import display

plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.25, "image.interpolation": "nearest", "font.size": 10})
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 80)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)

ENV_INFO = {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__,
            "pandas": pd.__version__, "matplotlib": matplotlib.__version__, "segyio": getattr(segyio, "__version__", "unknown"),
            "pytorch": torch.__version__, "cuda_available": bool(torch.cuda.is_available()), "device": str(DEVICE)}
for k, v in ENV_INFO.items(): print(f"{k:15s}: {v}")

def find_project_root(start=None):
    if os.environ.get("SEISRES_ROOT"):
        p = Path(os.environ["SEISRES_ROOT"]).resolve()
        if (p / "pyproject.toml").exists(): return p
    cur = (start or Path.cwd()).resolve()
    for q in [cur, *cur.parents]:
        if (q / "pyproject.toml").exists() and (q / "seisres").is_dir(): return q
    raise FileNotFoundError("Could not locate project root containing pyproject.toml and seisres/.")
ROOT = find_project_root()
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
os.environ.setdefault("SEISRES_ROOT", str(ROOT))

@dataclass(frozen=True)
class RecConfig:                       # inference parameters identical to the baseline notebook's InferenceConfig
    target_inline: int = 362
    patch_size: int = 128
    stride: int = 64
    blend_mode: str = "hann_tapered"
    taper_floor: float = 0.05
    model_dt_s: float = 0.002
    f3_expected_dt_s: float = 0.004
    resample_padtype: str = "line"
    survey_scale_trace_stride: int = 100
    clip_lo: float = -3.0
    clip_hi: float = 3.0
    batch_size: int = 16
    zoom_time_ms: tuple = (700.0, 1300.0)
    zoom_xl: tuple = (310, 560)
    f02_1_xl: int = 336
CFG = RecConfig()

def resolve_segy():
    cands = [Path(os.environ["F3_SEGY_PATH"])] if os.environ.get("F3_SEGY_PATH") else []
    cands += [ROOT / "data/f3/raw/Seismic_data.sgy", Path("/media/ashraf/𝓐𝓢𝓗𝓡𝓐𝓕1/Seismic-data/F3_Demo_2023/Rawdata/Seismic_data.sgy")]
    for c in cands:
        if c.exists(): return c
    raise FileNotFoundError("F3 SEG-Y not found: " + ", ".join(map(str, cands)))
SEGY_PATH = resolve_segy()

OUT = ROOT / "notebooks/outputs/f3_reconstruction"; FIG = OUT / "figures"
PROTECTED = [ROOT / "notebooks/outputs" / d for d in ("stage1", "stage2", "stage3", "stage4", "stage4_upgraded", "stage4b", "stage5", "field_inference")] + [ROOT / "notebooks/unet-on-f3/field_inference"]
assert OUT.resolve() not in [p.resolve() for p in PROTECTED], "output directory collides with an existing results folder"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

N3 = ROOT / "notebooks/outputs"
PATHS = dict(
    stage4_ckpt=N3 / "stage4/unet_synthetic_best.pt", stage3_norm=N3 / "stage3/normalization.json", stage3_meta=N3 / "stage3/metadata.json",
    stage4_test_pred=N3 / "stage4/test_predictions.npz",
    alt_ckpt=N3 / "stage4_upgraded/unet_stage6_4_1_best.pt", alt_norm=N3 / "stage6_4_1/corrected_dataset/normalization.json",
    alt_test_pred=N3 / "stage4_upgraded/ordinary_test_predictions.npz",
    baseline_npz=ROOT / "notebooks/unet-on-f3/field_inference/f3_il362_seismic.npz",
    baseline_pred=ROOT / "notebooks/unet-on-f3/field_inference/f3_il362_predicted_reflectivity_norm.npy",
    wavelet_stat=ROOT / "wavelets/wavelet_statistical_F3.npz", wavelet_stat_meta=ROOT / "wavelets/wavelet_statistical_F3_metadata.json",
    wavelet_welltied=ROOT / "wavelets/wavelet_welltied_F021.npz",
    wavelet_f021_prov=ROOT / "outputs/well_tie/F02-1/F02_1_wavelet_provisional.csv",
    odt_wavelet=ROOT / "data/f3/raw/opendtect/Seismics/stat_120.wvlt",
    multiwell=ROOT / "outputs/well_tie/multi_well/multi_well_comparison.csv",
    well_report=ROOT / "data/f3/processed/well_seismic/segy_and_well_location_report.json", well_cfg=ROOT / "configs/well_tie_f3.yaml",
    segy=SEGY_PATH)
REQUIRED = ["stage4_ckpt", "stage3_norm", "stage3_meta", "stage4_test_pred", "segy", "wavelet_stat"]
MISSING = {k: str(p) for k, p in PATHS.items() if not Path(p).exists()}
for k, p in PATHS.items(): print(("OK      " if k not in MISSING else "MISSING ") + f"{k:18s} {p}")
assert not [k for k in REQUIRED if k in MISSING], f"required inputs missing: {[k for k in REQUIRED if k in MISSING]}"
OPTIONAL_MISSING = {k: v for k, v in MISSING.items() if k not in REQUIRED}
print("\nOptional inputs missing (their sections degrade gracefully):", list(OPTIONAL_MISSING) or "none")

FIG_LOG = []
def save_fig(fig, name, dpi=150):
    p = FIG / name; fig.savefig(p, dpi=dpi, bbox_inches="tight"); FIG_LOG.append(name); print("saved", p.relative_to(ROOT)); return p
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""): h.update(b)
    return h.hexdigest()
def to_py(o):
    if isinstance(o, dict): return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [to_py(v) for v in o]
    if isinstance(o, (float, np.floating)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, Path): return str(o)
    return o
print("\nOutput directory:", OUT)
'''))

# =====================================================================================================
# SECTION 3
# =====================================================================================================
C.append(md(r"""## Section 3 - Load the existing F3 seismic (IL 362)

Same method as the baseline notebook: `segyio` with `ignore_geometry=True`, explicit (inline, crossline) lookup, no assumption of a regular grid. The extraction function additionally keeps an explicit **valid-trace mask**, so any inline with missing traces would be zero-filled *and flagged* (never interpolated)."""))
C.append(code(r'''
with segyio.open(str(SEGY_PATH), "r", ignore_geometry=True) as f:
    n_traces = int(f.tracecount)
    times_4ms = np.asarray(f.samples, dtype=np.float64); n_samples_4ms = len(times_4ms)
    dt_bin_ms = f.bin[segyio.BinField.Interval] / 1000.0
    fmt_code = int(f.bin[segyio.BinField.Format])
    inlines = f.attributes(segyio.TraceField.INLINE_3D)[:].astype(int)
    crosslines = f.attributes(segyio.TraceField.CROSSLINE_3D)[:].astype(int)
    delay_ms = np.unique(f.attributes(segyio.TraceField.DelayRecordingTime)[:])
    stride_idx = np.arange(0, n_traces, CFG.survey_scale_trace_stride, dtype=int)         # deterministic 1 % trace sample
    stride_traces = np.stack([np.asarray(f.trace[int(i)], dtype=np.float32) for i in stride_idx], axis=0)

uil, il_counts = np.unique(inlines, return_counts=True); uxl = np.unique(crosslines)
segy_info = dict(path=str(SEGY_PATH), size_mb=round(SEGY_PATH.stat().st_size / 1024 / 1024, 2), trace_count=n_traces, samples_per_trace=n_samples_4ms,
                 dt_ms_binary=float(dt_bin_ms), dt_ms_samples=float(times_4ms[1] - times_4ms[0]), time_start_ms=float(times_4ms[0]), time_end_ms=float(times_4ms[-1]),
                 delay_ms_unique=[int(x) for x in delay_ms], format_code=fmt_code, inline_range=[int(uil.min()), int(uil.max())], crossline_range=[int(uxl.min()), int(uxl.max())],
                 unique_inlines=int(len(uil)), unique_crosslines=int(len(uxl)), expected_rectangular_traces=int(len(uil) * len(uxl)),
                 missing_traces=int(len(uil) * len(uxl) - n_traces), is_regular_grid=bool(len(uil) * len(uxl) == n_traces))
print(json.dumps(segy_info, indent=1))
assert (n_traces, n_samples_4ms, segy_info["dt_ms_samples"]) == (600515, 462, 4.0), "SEG-Y does not match the documented F3 file"
assert not segy_info["is_regular_grid"], "grid unexpectedly regular - revisit the missing-trace handling"

def extract_inline(il):
    """Return (section[ns, nx] float32, crossline axis, valid-trace mask). Missing traces: zeros + valid=False (never interpolated)."""
    pos = np.flatnonzero(inlines == il)
    if len(pos) == 0: raise ValueError(f"inline {il} not in file")
    xl = crosslines[pos]; o = np.argsort(xl); pos, xl = pos[o], xl[o]
    assert len(np.unique(xl)) == len(xl), "duplicate crosslines on inline"
    xl_axis = np.arange(xl.min(), xl.max() + 1)
    sec = np.zeros((n_samples_4ms, len(xl_axis)), np.float32); valid = np.zeros(len(xl_axis), bool)
    with segyio.open(str(SEGY_PATH), "r", ignore_geometry=True) as f:
        for p, c in zip(pos, xl - xl.min()):
            sec[:, c] = f.trace[int(p)]; valid[c] = True
    return sec, xl_axis, valid

sec_4ms, xl_axis, valid_trace_mask = extract_inline(CFG.target_inline)
print(f"\nIL {CFG.target_inline}: shape={sec_4ms.shape}, valid traces={valid_trace_mask.sum()}/{len(xl_axis)}, XL {xl_axis[0]}..{xl_axis[-1]}")
assert sec_4ms.shape == (462, 951) and valid_trace_mask.all(), "IL 362 should be complete (462 x 951)"
print("all-zero (muted) sample rows at top:", int(np.all(sec_4ms == 0, axis=1)[:50].sum()), "| raw stats:",
      {k: round(float(v), 2) for k, v in dict(min=sec_4ms.min(), max=sec_4ms.max(), std=sec_4ms.std(), abs_p99_5=np.percentile(np.abs(sec_4ms), 99.5)).items()})

rep = json.load(open(PATHS["well_report"])) if "well_report" not in MISSING else {"wells": {}}
WELL_LOC = {w: (int(v["nearest_inline"]), int(v["nearest_crossline"])) for w, v in rep["wells"].items()}
print("well (inline, crossline) from the staged SEG-Y/well location report:", WELL_LOC)

CLIP_RAW = float(np.percentile(np.abs(sec_4ms), 99.5))
fig, ax = plt.subplots(figsize=(14, 6.2))
im = ax.imshow(sec_4ms, aspect="auto", cmap="seismic", vmin=-CLIP_RAW, vmax=CLIP_RAW, extent=[xl_axis[0], xl_axis[-1], times_4ms[-1], times_4ms[0]])
for w, (wil, wxl) in WELL_LOC.items():
    if wil == CFG.target_inline: ax.axvline(wxl, color="k", ls="--", lw=1.2, label=f"well {w} (XL {wxl})")
ax.legend(loc="lower right"); ax.set(xlabel="Crossline", ylabel="Two-way time (ms)")
ax.set_title(f"Original F3 seismic, inline {CFG.target_inline} (4 ms, SEG-Y integer amplitude units, symmetric clip +/-P99.5 = {CLIP_RAW:.0f})\nred = positive amplitude, blue = negative; F3 polarity is only provisionally 'reversed' (impedance increase -> trough) at F02-1")
fig.colorbar(im, ax=ax, label="Seismic amplitude (SEG-Y units)"); fig.tight_layout()
save_fig(fig, "01_original_f3_seismic.png", 200); plt.show()
'''))

# =====================================================================================================
# SECTION 4
# =====================================================================================================
C.append(md(r"""## Section 4 - Sampling compatibility and preprocessing

Re-used unchanged from the baseline notebook: polyphase 4 ms -> 2 ms (`resample_poly(up=2, down=1, padtype="line")`, 923 samples spanning 4-1848 ms, no half-sample shift) and **one global survey constant** `x_norm = clip(S / P99.5(|S|), -3, 3)` with the P99.5 taken from the 1 % strided trace sample. This is the Stage 3 rule (`P99.5(|x_norm|)=1`, clip +/-3) with the survey gain in place of the synthetic gain. **Not used:** per-trace or per-patch normalization, histogram matching, any extra gain.

> **Resampling does not create bandwidth.** The F3 data are band-limited by the 4 ms sampling: Nyquist = **125 Hz**. Placing the data on a 2 ms grid only matches the model's sample spacing; no frequency above 125 Hz is added."""))
C.append(code(r'''
model_dt_s = float(json.load(open(PATHS["stage3_meta"]))["sample_interval_seconds"]); f3_dt_s = segy_info["dt_ms_samples"] / 1000.0
assert np.isclose(model_dt_s, CFG.model_dt_s) and np.isclose(f3_dt_s, CFG.f3_expected_dt_s)
upsample_factor = int(round(f3_dt_s / model_dt_s)); assert np.isclose(f3_dt_s / model_dt_s, upsample_factor)

def to_model_grid(sec4):
    """4 ms -> 2 ms polyphase resampling exactly as in the baseline notebook."""
    full = resample_poly(sec4.astype(np.float64), up=upsample_factor, down=1, axis=0, padtype=CFG.resample_padtype)
    s2 = full[:2 * sec4.shape[0] - 1].astype(np.float32)
    t2 = times_4ms[0] + np.arange(s2.shape[0], dtype=np.float64) * (model_dt_s * 1000.0)
    return s2, t2

sec_2ms, times_2ms = to_model_grid(sec_4ms)
assert np.allclose(times_2ms[0::2], times_4ms, atol=1e-9), "2 ms even samples do not coincide with the 4 ms axis"
rel_even_l2 = float(np.linalg.norm(sec_2ms[0::2] - sec_4ms) / np.linalg.norm(sec_4ms))
mid = len(xl_axis) // 2; lags = np.arange(-10, 11)
xc = [np.corrcoef(np.roll(sec_2ms[0::2][20:, mid], lg)[10:-10], sec_4ms[20:, mid][10:-10])[0, 1] for lg in lags]
best_lag = int(lags[int(np.argmax(xc))]); assert best_lag == 0, f"unintended lag {best_lag}"
print(f"4 ms {sec_4ms.shape} [{times_4ms[0]:.0f}..{times_4ms[-1]:.0f} ms]  ->  2 ms {sec_2ms.shape} [{times_2ms[0]:.0f}..{times_2ms[-1]:.0f} ms]")
print(f"even-sample relative L2 difference = {rel_even_l2:.3e} | cross-correlation lag = {best_lag} samples")

# global survey-level scale (identical rule to the baseline notebook)
survey_stats = {f"abs_p{p}".replace(".", "_"): float(np.percentile(np.abs(stride_traces), p)) for p in (50, 95, 99, 99.5, 99.9)}
SURVEY_SCALE = survey_stats["abs_p99_5"]
f3_norm = np.clip(sec_2ms / SURVEY_SCALE, CFG.clip_lo, CFG.clip_hi).astype(np.float32)
print(f"survey scale P99.5(|S|) = {SURVEY_SCALE:.1f} (from {len(stride_idx)} strided traces) | clipped fraction = {(np.abs(f3_norm) >= CFG.clip_hi - 1e-6).mean():.4%}")
print(f"normalized IL362: std = {f3_norm.std():.4f} (baseline notebook table: 0.2577), min {f3_norm.min():.3f}, max {f3_norm.max():.3f}")

# reproduce the baseline notebook's stored arrays exactly
if "baseline_npz" not in MISSING:
    with np.load(PATHS["baseline_npz"]) as z:
        d_raw2 = float(np.abs(z["seismic_2ms_raw"] - sec_2ms).max()); d_norm = float(np.abs(z["seismic_2ms_norm"] - f3_norm).max())
    print(f"vs stored baseline arrays: max|raw2ms diff| = {d_raw2:.3e}, max|normalized diff| = {d_norm:.3e}")
    assert d_norm < 1e-4, "normalized input differs from the baseline notebook's stored input"

# amplitude histograms before / after normalization
fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
a = sec_2ms[:, valid_trace_mask].ravel()[::7]
ax[0].hist(a, bins=200, color="C0", alpha=.8); ax[0].axvline(SURVEY_SCALE, color="r", ls="--", label=f"+/-P99.5 = {SURVEY_SCALE:.0f}"); ax[0].axvline(-SURVEY_SCALE, color="r", ls="--")
ax[0].set(title="Before: 2 ms resampled amplitude (SEG-Y units)", xlabel="amplitude", ylabel="count"); ax[0].legend()
ax[1].hist(f3_norm.ravel()[::7], bins=200, color="C1", alpha=.8); ax[1].set(title="After: x / P99.5, clip +/-3 (one global constant)", xlabel="normalized amplitude")
ax[2].hist(f3_norm.ravel()[::7], bins=200, color="C1", alpha=.8, log=True); ax[2].set(title="After (log count)", xlabel="normalized amplitude")
fig.tight_layout(); save_fig(fig, "01b_amplitude_histograms.png"); plt.show()

# spectral confirmation that resampling added nothing above 125 Hz
def mean_welch_psd(arr, dt_s, nperseg):
    fq, p = welch(arr, fs=1.0 / dt_s, window="hann", nperseg=nperseg, noverlap=nperseg // 2, axis=0, detrend="constant"); return fq, p.mean(axis=1)
f4, p4 = mean_welch_psd(sec_4ms, f3_dt_s, 128); f2, p2 = mean_welch_psd(sec_2ms, model_dt_s, 256)
frac_power_above_125 = float(p2[f2 > 125].sum() / p2.sum())
print(f"power fraction above 125 Hz after resampling to 2 ms: {frac_power_above_125:.2e}  (4 ms Nyquist = 125 Hz)")
'''))

# =====================================================================================================
# SECTION 5
# =====================================================================================================
C.append(md(r"""## Section 5 - Pretrained U-Net loading

`UNetSmall` is copied verbatim from `Stage_4_Train_UNet_Reflectivity_Prediction.ipynb` (as in the baseline notebook). The **baseline checkpoint** is `unet_synthetic_best.pt` (Stage 4, trained on the Stage 3 dataset, 5 epochs).

An **alternative checkpoint** (`unet_stage6_4_1_best.pt`, trained on the 6.4.1 corrected dataset) is verified the same way and run in parallel *only as a comparison*. Its provenance was audited earlier (`notebooks/audit/Provenance_Audit.md`: same architecture, own normalization stored in the checkpoint and equal to its dataset's `normalization.json`, no F3 data in training). The Unified-experiment checkpoints are **not** used: they store no normalization or training configuration.

For each checkpoint the notebook checks: strict state-dict loading, parameter count (483,153), checkpoint metadata, normalization keys (both spellings are accepted), agreement of the checkpoint's normalization with the `normalization.json` of its own training dataset, SHA-256, and reproduction of the saved synthetic test predictions."""))
C.append(code(r'''
def group_count(channels):
    for g in [8, 4, 2, 1]:
        if channels % g == 0: return g
    return 1
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1), nn.GroupNorm(group_count(out_ch), out_ch), nn.ReLU(inplace=True),
                                   nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1), nn.GroupNorm(group_count(out_ch), out_ch), nn.ReLU(inplace=True))
    def forward(self, x): return self.block(x)
class UNetSmall(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base=16):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base); self.enc2 = ConvBlock(base, base * 2); self.enc3 = ConvBlock(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2); self.bottleneck = ConvBlock(base * 4, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2); self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2); self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2); self.dec1 = ConvBlock(base * 2, base)
        self.out = nn.Conv2d(base, out_channels, kernel_size=1)
    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1)); e3 = self.enc3(self.pool(e2)); b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1)); d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1)); d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)

def get_scales(norm):
    def pick(prefix):
        for k in (f"{prefix}_scale_train_abs_p99_5", f"{prefix}_scale_train_abs_percentile_99_5"):
            if k in norm: return float(norm[k])
        raise KeyError(f"no '{prefix}' scale key in {list(norm)}")
    return pick("input"), pick("target")

CKPTS = {
    "stage4": dict(label="Stage 4 baseline", path=PATHS["stage4_ckpt"], norm_json=PATHS["stage3_norm"], test_pred=PATHS["stage4_test_pred"], slug="stage4",
                   role="BASELINE (known negative-reflector suppression)", dataset="Stage 3 (outputs/stage3)"),
    "s641": dict(label="6.4.1 (40 ep) comparison", path=PATHS["alt_ckpt"], norm_json=PATHS["alt_norm"], test_pred=PATHS["alt_test_pred"], slug="s641",
                 role="ALTERNATIVE for comparison only (provenance audited; not validated on F3)", dataset="Stage 6.4.1 corrected dataset"),
}
MODELS, INFO = {}, {}
for key, c in CKPTS.items():
    if not Path(c["path"]).exists() or not Path(c["norm_json"]).exists():
        print(f"[skip] {key}: checkpoint or its normalization.json missing"); continue
    ck = torch.load(c["path"], map_location="cpu", weights_only=False)
    m = UNetSmall(1, 1, base=int(ck["base_channels"])); m.load_state_dict(ck["model_state_dict"], strict=True); m.to(DEVICE).eval()
    n_par = sum(p.numel() for p in m.parameters()); assert n_par == 483153, n_par
    in_s, tg_s = get_scales(ck["normalization"]); dj_in, dj_tg = get_scales(json.load(open(c["norm_json"])))
    assert np.isclose(in_s, dj_in) and np.isclose(tg_s, dj_tg), f"{key}: checkpoint normalization != its dataset normalization.json"
    # reproduce the saved synthetic test predictions
    with np.load(c["test_pred"]) as z:
        tx = z["seismic"][:8].astype(np.float32); tp = z["predicted_reflectivity"][:8]
    with torch.no_grad(): rp = m(torch.from_numpy(tx[:, None]).to(DEVICE)).cpu().numpy()[:, 0]
    dif = float(np.abs(rp - tp).max()); assert dif < 1e-4, f"{key}: does not reproduce saved synthetic predictions ({dif})"
    MODELS[key] = m
    INFO[key] = dict(label=c["label"], role=c["role"], checkpoint=str(Path(c["path"]).relative_to(ROOT)), sha256=sha256_file(c["path"]), params=n_par, base_channels=int(ck["base_channels"]),
                     input_scale=in_s, target_scale=tg_s, clip=[CFG.clip_lo, CFG.clip_hi], dataset=c["dataset"], dataset_norm_json=str(Path(c["norm_json"]).relative_to(ROOT)),
                     best_val_l1=float(ck.get("best_validation_l1", np.nan)), training_config=ck.get("training_config"), ckpt_keys=[k for k in ck if k != "model_state_dict"],
                     max_diff_vs_saved_synthetic_predictions=dif, output_activation=None)
    print(f"\n[{key}] {c['label']} - {c['role']}\n   file {INFO[key]['checkpoint']}\n   sha256 {INFO[key]['sha256']}\n   strict load OK, {n_par:,} params, base={INFO[key]['base_channels']}, "
          f"input_scale={in_s:.6f}, target_scale={tg_s:.6f}\n   training_config={INFO[key]['training_config']}\n   reproduces saved synthetic test predictions to {dif:.2e}")
assert "stage4" in MODELS, "baseline checkpoint could not be loaded"
HAVE_ALT = "s641" in MODELS
'''))

# =====================================================================================================
# SECTION 6
# =====================================================================================================
C.append(md(r"""## Section 6 - Tiled inference (baseline implementation, unchanged)

The functions below are copied from the baseline notebook: 128 x 128 patches, stride 64 (50 % overlap), a boundary-aligned final tile so every sample is covered, separable Hann taper with floor 0.05, weight-map validation. Outputs keep the baseline variable names (`pred_norm`, `pred_flip`, `weight_map`, `pred_stage3_scale`, ...). The baseline prediction is then compared with the array saved by the baseline notebook."""))
C.append(code(r'''
def compute_tile_origins(length, patch_size, stride):
    if length < patch_size: raise ValueError(f"Dimension {length} < patch_size {patch_size}.")
    origins = list(range(0, length - patch_size + 1, stride))
    if origins[-1] != length - patch_size: origins.append(length - patch_size)
    return origins
def make_2d_taper(patch_size, mode, floor=0.05):
    if mode == "uniform": return np.ones((patch_size, patch_size), dtype=np.float64)
    if mode == "hann_tapered":
        w1 = np.maximum(np.hanning(patch_size), floor).astype(np.float64); return np.outer(w1, w1)
    raise ValueError(f"Unknown blend_mode: {mode!r}")
@torch.no_grad()
def run_tiled_inference(section_norm, model, patch_size, stride, batch_size, blend_mode, taper_floor, device):
    nt, nx = section_norm.shape
    t_origins = compute_tile_origins(nt, patch_size, stride); x_origins = compute_tile_origins(nx, patch_size, stride)
    coords = [(t0, x0) for t0 in t_origins for x0 in x_origins]
    patches = np.stack([section_norm[t0:t0 + patch_size, x0:x0 + patch_size] for t0, x0 in coords], axis=0)
    model.eval(); preds = []
    for start in range(0, len(patches), batch_size):
        xb = torch.from_numpy(patches[start:start + batch_size, None].astype(np.float32)).to(device)
        preds.append(model(xb)[:, 0].cpu().numpy().astype(np.float64))
    preds = np.concatenate(preds, axis=0)
    def stitch(mode):
        win = make_2d_taper(patch_size, mode, floor=taper_floor); accum = np.zeros((nt, nx)); weights = np.zeros((nt, nx))
        for p_arr, (t0, x0) in zip(preds, coords):
            accum[t0:t0 + patch_size, x0:x0 + patch_size] += p_arr * win; weights[t0:t0 + patch_size, x0:x0 + patch_size] += win
        if np.any(weights <= 0): raise RuntimeError(f"Zero-weight region detected ({int((weights <= 0).sum())} pixels)!")
        return (accum / weights).astype(np.float32), weights.astype(np.float32)
    stitched, weight_map = stitch(blend_mode)
    alt_mode = "uniform" if blend_mode == "hann_tapered" else "hann_tapered"
    stitched_alt, _ = stitch(alt_mode)
    return stitched, weight_map, stitched_alt, t_origins, x_origins, len(coords)

def infer(key, section_norm):
    return run_tiled_inference(section_norm, MODELS[key], CFG.patch_size, CFG.stride, CFG.batch_size, CFG.blend_mode, CFG.taper_floor, DEVICE)

RUN = {}
for key in MODELS:
    t0_inf = time.time()
    p, wmap, p_alt, t_or, x_or, n_tiles = infer(key, f3_norm); p_flip = infer(key, -f3_norm)[0]
    assert p.shape == f3_norm.shape == sec_2ms.shape and np.isfinite(p).all() and np.all(wmap > 0)
    RUN[key] = dict(pred=p, pred_flip=p_flip, weight_map=wmap, seam_diff=p - p_alt, t_origins=t_or, x_origins=x_or, n_tiles=n_tiles, seconds=time.time() - t0_inf)

pred_norm = RUN["stage4"]["pred"]; pred_flip = RUN["stage4"]["pred_flip"]; weight_map = RUN["stage4"]["weight_map"]; seam_diff = RUN["stage4"]["seam_diff"]
s3_input_scale, s3_target_scale = INFO["stage4"]["input_scale"], INFO["stage4"]["target_scale"]
pred_stage3_scale = (pred_norm * s3_target_scale).astype(np.float32)        # Stage-3 *nominal synthetic* scale, NOT calibrated F3 reflectivity
n_tiles = RUN["stage4"]["n_tiles"]

rows = []
for key, r in RUN.items():
    for tag, arr in (("input +S", r["pred"]), ("input -S (flip)", r["pred_flip"])):
        rows.append(dict(checkpoint=key, run=tag, frac_pos_gt_0p01=float((arr > .01).mean()), frac_neg_lt_m0p01=float((arr < -.01).mean()), min=float(arr.min()), max=float(arr.max()),
                         std=float(arr.std()), n_nan=int(np.isnan(arr).sum()), n_inf=int(np.isinf(arr).sum())))
T6 = pd.DataFrame(rows); display(T6.round(5))
print(f"\nbaseline: output {pred_norm.shape} == input {f3_norm.shape}; {n_tiles} tiles; weight map min/max = {weight_map.min():.4f}/{weight_map.max():.4f}; "
      f"zero-weight pixels = {int((weight_map <= 0).sum())}")
print(f"tile-seam consistency (Hann minus uniform): max|diff| = {np.abs(seam_diff).max():.5f}, RMSE = {np.sqrt(np.mean(seam_diff ** 2)):.6f} (prediction std = {pred_norm.std():.4f})")

if "baseline_pred" not in MISSING:
    stored = np.load(PATHS["baseline_pred"]); d = float(np.abs(stored - pred_norm).max())
    print(f"max|this notebook - stored baseline prediction| = {d:.3e}  (this kernel: python {platform.python_version()}, torch {torch.__version__}; baseline notebook ran python 3.10.12, torch 2.14.0+cpu)")
    assert d < 1e-3, "baseline prediction is NOT reproduced"
    BASELINE_REPRO_MAXDIFF = d
'''))

# =====================================================================================================
# SECTION 7
# =====================================================================================================
C.append(md(r"""## Section 7 - Predicted reflectivity

**This is the network's reflectivity estimate in normalized units (divided by the checkpoint's training target scale). It is not enhanced seismic, and it is not calibrated F3 reflectivity.** The sign convention is the model's training convention: positive = impedance increase, assuming the input has *normal* polarity. If F3 is reversed (provisionally the case at F02-1), the geological sign is the opposite for the same input (equivalently, feed $-S$; see Section 9)."""))
C.append(code(r'''
EXT = [xl_axis[0], xl_axis[-1], times_2ms[-1], times_2ms[0]]
def lim_sym(a, q=99.5): return max(float(np.percentile(np.abs(a), q)), 1e-6)
R_LIM = lim_sym(pred_norm)
fig, ax = plt.subplots(figsize=(14, 6.2))
im = ax.imshow(pred_norm, aspect="auto", cmap="seismic", vmin=-R_LIM, vmax=R_LIM, extent=EXT)
ax.axvline(CFG.f02_1_xl, color="k", ls="--", lw=1.0, label="well F02-1 (XL 336)"); ax.legend(loc="lower right")
ax.set(xlabel="Crossline", ylabel="Two-way time (ms)")
ax.set_title(f"Predicted REFLECTIVITY (Stage 4 U-Net, zero-shot) - not enhanced seismic - IL {CFG.target_inline}\n"
             f"normalized reflectivity units (R / {s3_target_scale:.4f}), symmetric clip +/-{R_LIM:.2f}; "
             f"frac > +0.01: {(pred_norm > .01).mean():.2%}, frac < -0.01: {(pred_norm < -.01).mean():.2%} (negative reflectors suppressed)")
fig.colorbar(im, ax=ax, label="Predicted reflectivity (normalized units)"); fig.tight_layout()
save_fig(fig, "02_predicted_reflectivity.png", 200); plt.show()
'''))

# =====================================================================================================
# SECTION 8
# =====================================================================================================
C.append(md(r"""## Section 8 - F3 wavelet: what exists, what is usable

The project was searched for existing wavelet products before anything is estimated. The candidates are inspected and classified:

| Candidate | Source | Status |
|---|---|---|
| **A. well-tied (least squares)** | `wavelets/wavelet_welltied_F021.npz` (archived `F3_Wavelet_Extraction_Statistical_and_Well_Tied.ipynb`) | exists, **unusable**: cross-validated correlation 0.03 ("POOR"), tie window contains washed-out density; the audited `seisres.welltie` run did **not** estimate an LS wavelet (62 scoreable samples < 150) |
| **B1. statistical zero-phase, survey-wide** | `wavelets/wavelet_statistical_F3.npz` (1200 traces, 4 boxes, 600-1400 ms) | **selected as the provisional wavelet** |
| B2. statistical zero-phase at F02-1 | `outputs/well_tie/F02-1/F02_1_wavelet_provisional.csv` (audited pipeline, 25 neighbouring traces) | cross-check; its *sign* comes from the pre-specified tie test |
| C. OpenDTect `stat_120.wvlt` | `data/f3/raw/opendtect/Seismics/` | shown for comparison only |

**No calibrated well-tied wavelet exists.** The selected wavelet is therefore class **B - provisional statistical zero-phase**: phase is *assumed* zero, its spectrum is biased toward high frequencies by the blue reflectivity spectrum, and its polarity is not established. Polarity evidence is taken from the audited multi-well table and kept separate from the wavelet shape."""))
C.append(code(r'''
def load_npz_wavelet(p):
    z = np.load(p); return np.asarray(z["time_ms"], float), np.asarray(z["wavelet_norm"], float), float(z["dt_ms"])
t_b1, w_b1, dt_b1 = load_npz_wavelet(PATHS["wavelet_stat"]); assert dt_b1 == 4.0 and len(w_b1) == 31 and np.argmax(np.abs(w_b1)) == 15 and np.isclose(w_b1[15], 1.0)
assert np.allclose(w_b1, w_b1[::-1], atol=1e-8), "statistical wavelet is not symmetric (zero-phase)"
CAND = {"B1 statistical, survey-wide (SELECTED, provisional)": (t_b1, w_b1)}
if "wavelet_f021_prov" not in MISSING:
    df = pd.read_csv(PATHS["wavelet_f021_prov"]); CAND["B2 statistical at F02-1 (audited tie window)"] = (df["lag_ms"].to_numpy(float), df["statistical_zero_phase"].to_numpy(float))
if "wavelet_welltied" not in MISSING:
    tt, ww, _ = load_npz_wavelet(PATHS["wavelet_welltied"]); CAND["A well-tied LS, F02-1 (cv r=0.03, UNUSABLE)"] = (tt, ww)
if "odt_wavelet" not in MISSING:
    lines = Path(PATHS["odt_wavelet"]).read_text().splitlines(); bang = [i for i, s in enumerate(lines) if s.strip() == "!"]
    vals = np.array([float(s) for s in lines[bang[1] + 1: bang[2]] if s.strip()]); n = len(vals)
    CAND["C OpenDTect stat_120 (comparison only)"] = ((np.arange(n) - n // 2) * 4.0, vals / np.abs(vals).max())

def spectrum_centered(w, dt_ms, nfft=4096):
    h = len(w) // 2; ww = np.zeros(nfft); ww[:h + 1] = w[h:]; ww[nfft - h:] = w[:h]
    return np.fft.rfftfreq(nfft, dt_ms / 1000.0), np.fft.rfft(ww)
def wavelet_metrics(w, dt_ms):
    f, Wf = spectrum_centered(w, dt_ms); A = np.abs(Wf); P = A ** 2
    out = dict(peak_freq_hz=float(f[np.argmax(A)]), centroid_freq_hz=float((f * P).sum() / P.sum()),
               rms_bandwidth_hz=float(np.sqrt((((f - (f * P).sum() / P.sum()) ** 2) * P).sum() / P.sum())))
    for drop in (6, 10):
        keep = A >= A.max() * 10 ** (-drop / 20); out[f"band_lo_m{drop}dB"] = float(f[keep].min()); out[f"band_hi_m{drop}dB"] = float(f[keep].max())
        out[f"bandwidth_m{drop}dB"] = out[f"band_hi_m{drop}dB"] - out[f"band_lo_m{drop}dB"]
    band = (A >= A.max() * 10 ** (-10 / 20)); ph = np.unwrap(np.angle(Wf))
    out["mean_phase_in_m10dB_band_deg"] = float(np.degrees(np.mean(np.angle(Wf[band] * np.sign(w[len(w) // 2] if w[len(w) // 2] != 0 else 1)))))
    out["centre_sample_sign"] = float(np.sign(w[len(w) // 2]))
    return out
WM = pd.DataFrame({k: wavelet_metrics(w, float(np.median(np.diff(t)))) for k, (t, w) in CAND.items()}).T; display(WM.round(2))

# ---- polarity evidence from the audited multi-well tie (kept separate from the wavelet shape)
if "multiwell" not in MISSING:
    mw = pd.read_csv(PATHS["multiwell"])[["well", "r00", "p00", "best_abs_r", "polarity", "caliper", "verdict"]]; display(mw)
    POLARITY_EVIDENCE = mw.set_index("well").to_dict("index")
else:
    POLARITY_EVIDENCE = {}; print("multi-well polarity table not found -> polarity treated as UNKNOWN")
rev = [w for w, v in POLARITY_EVIDENCE.items() if str(v["polarity"]).startswith("REVERSED")]
print("\nwells with a significant pre-specified zero-phase tie indicating REVERSED polarity:", rev, "| all others INCONCLUSIVE =>  polarity is NOT established field-wide.")

# ---- primary wavelet on the 2 ms model grid: band-limited (sinc) interpolation of the 31 four-ms samples, 61 samples = +/-60 ms
def sinc_interp_wavelet(w_src, dt_src_ms, t_query_ms):
    n = len(w_src); t_src = (np.arange(n) - n // 2) * dt_src_ms; tq = np.asarray(t_query_ms, float)
    out = (w_src[None, :] * np.sinc((tq[:, None] - t_src[None, :]) / dt_src_ms)).sum(axis=1)
    return np.where(np.abs(tq) <= (n // 2) * dt_src_ms, out, 0.0)
T_W2 = np.arange(-60.0, 60.0 + 1e-9, 2.0); W2 = sinc_interp_wavelet(w_b1, 4.0, T_W2); HALF = len(W2) // 2
assert len(W2) == 61 and np.allclose(W2[::2], w_b1, atol=1e-12) and np.isclose(W2[HALF], 1.0), "2 ms interpolation does not reproduce the 4 ms samples"
W_SOURCE = "wavelets/wavelet_statistical_F3.npz (survey-wide statistical zero-phase), band-limited interpolation 4 ms -> 2 ms"
W_STATUS = "B - PROVISIONAL statistical zero-phase wavelet; NOT calibrated; phase assumed; polarity not established"
WM2 = wavelet_metrics(W2, 2.0); print("\nselected wavelet on the 2 ms grid:", {k: round(v, 2) for k, v in WM2.items()})

# ---- figure 03
fig, ax = plt.subplots(2, 2, figsize=(15, 9.5)); cols = ["C3", "C0", "C2", "C7"]
for (name, (t, w)), c in zip(CAND.items(), cols):
    sel = name.startswith("B1"); ax[0, 0].plot(t, w / np.abs(w).max(), "o-", ms=3, lw=2.2 if sel else 1.0, color=c, label=name)
ax[0, 0].plot(T_W2, W2, "-", color="k", lw=0.8, alpha=.7, label="selected, 2 ms band-limited interpolation"); ax[0, 0].axhline(0, color="k", lw=.5)
ax[0, 0].set(title="Wavelet amplitude vs time (each normalized to |max| = 1, sign as stored)", xlabel="time (ms)", ylabel="amplitude"); ax[0, 0].legend(fontsize=7)
for (name, (t, w)), c in zip(CAND.items(), cols):
    f_, Wf = spectrum_centered(w, float(np.median(np.diff(t)))); A = np.abs(Wf) / np.abs(Wf).max()
    ax[0, 1].plot(f_, 20 * np.log10(A + 1e-6), color=c, lw=2.0 if name.startswith("B1") else 1.0, label=name.split(" (")[0])
    ph = np.degrees(np.angle(Wf * np.sign(w[len(w) // 2]))); ph = np.where(A > 0.05, ph, np.nan); ax[1, 0].plot(f_, ph, color=c, lw=1.2, label=name.split(" (")[0])
ax[0, 1].axvline(125, color="k", ls=":"); ax[0, 1].set(title="Amplitude spectrum (dB)", xlabel="Hz", xlim=(0, 250), ylim=(-50, 3)); ax[0, 1].legend(fontsize=7)
ax[1, 0].set(title="Phase spectrum (deg, relative to centre sample, shown where |W| > 5 % of max)\nB1/B2/C are zero-phase by construction; only A carries estimated phase", xlabel="Hz", xlim=(0, 125), ylim=(-200, 200)); ax[1, 0].legend(fontsize=7)
ax[1, 1].axis("off")
txt = "Selected: B1 statistical zero-phase, survey-wide\n\n" + "\n".join(f"{k:26s} {v:8.1f}" for k, v in WM2.items() if k not in ("centre_sample_sign",)) + \
      "\n\nStatus: B - PROVISIONAL statistical zero-phase;\n  NOT calibrated; phase assumed; polarity not established" + f"\n\nPolarity evidence (audited pre-specified tie):\n" + "\n".join(f"  {w}: {str(v['polarity'])[:40]} (r00={v['r00']:+.2f}, p={v['p00']:.3f})" for w, v in POLARITY_EVIDENCE.items())
ax[1, 1].text(0.0, 1.0, txt, va="top", family="monospace", fontsize=8.2)
fig.suptitle("F3 wavelet analysis - PROVISIONAL statistical wavelet (no calibrated well-tied wavelet exists)", fontsize=12); fig.tight_layout()
save_fig(fig, "03_f3_wavelet_analysis.png", 170); plt.show()
'''))

# =====================================================================================================
# SECTION 9
# =====================================================================================================
C.append(md(r"""## Section 9 - Forward modelling

$$\hat S(t)=\hat R(t) * W(t)$$

trace by trace along time with the selected 2 ms wavelet (61 samples, centre sample = zero lag, `scipy.signal.fftconvolve(..., mode="same")`, so the output keeps the input dimensions and there is no time shift; a unit-impulse test below checks this). The zero-padded boundary leaves a half-wavelength (60 ms) edge zone at top and bottom; **all metrics exclude it**.

**Gain.** The synthetic training convention is $S_{norm}=\dfrac{\text{target scale}}{\text{input scale}}\,(R_{norm}*W_{peak=1})$, so there is an *independent* amplitude factor $G_{train}=$ target/input scale (0.65 for Stage 4) that uses no F3 information. Two reconstructions are reported:
* `reconstructed_seismic_fixedgain` = $G_{train}\,(\hat R*W)$ - no fitting;
* `reconstructed_seismic` = $g\,(\hat R*W)$ with **one global least-squares scalar** $g$ per section (not per trace) - a *fit/display gain*, not a validated physical calibration.

**Polarity.** The network assumes normal polarity (positive reflectivity -> peak). With input $s_{in}S$ ($s_{in}=\pm1$) the model-consistent reconstruction is $s_{in}\,(\hat R_{s_{in}}*W)$. Under the (provisional) reversed-polarity hypothesis the *geological* reflectivity corresponds to $s_{in}=-1$. Both are evaluated; none is declared the truth."""))
C.append(code(r'''
def forward_model(R, w):
    """S_hat = R * w trace-wise along time (axis 0); w odd length, centre = zero lag; output has the shape of R."""
    assert len(w) % 2 == 1 and R.ndim == 2
    return fftconvolve(np.nan_to_num(R), w[:, None], mode="same", axes=0)
# alignment test: a unit impulse must reproduce the wavelet with its centre at the impulse position
imp = np.zeros((300, 1)); imp[150, 0] = 1.0; y = forward_model(imp, W2)[:, 0]
assert np.argmax(np.abs(y)) == 150 and np.allclose(y[150 - HALF:150 + HALF + 1], W2, atol=1e-10), "forward model shifts or distorts the wavelet"
print("impulse test passed: zero lag at the centre sample, shape preserved")

NT, NX = f3_norm.shape; ROWS = np.arange(NT); INTERIOR = (ROWS >= HALF) & (ROWS < NT - HALF)
print(f"interior rows used in all metrics: {INTERIOR.sum()} of {NT} ({times_2ms[INTERIOR][0]:.0f}-{times_2ms[INTERIOR][-1]:.0f} ms)")
G_TRAIN = {k: INFO[k]["target_scale"] / INFO[k]["input_scale"] for k in INFO}
def fit_gain(S, S0, mask=INTERIOR):
    a, b = S[mask].astype(np.float64), S0[mask].astype(np.float64); return float((a * b).sum() / (b * b).sum())

S0_base = forward_model(pred_norm, W2)                                    # unit-gain (R * W), Stage 4, input +S
g_fit = fit_gain(f3_norm, S0_base)
reconstructed_seismic_fixedgain = (G_TRAIN["stage4"] * S0_base).astype(np.float32)
reconstructed_seismic = (g_fit * S0_base).astype(np.float32)
residual_seismic = (f3_norm - reconstructed_seismic).astype(np.float32)
print(f"G_train (target/input scale, Stage 4) = {G_TRAIN['stage4']:.4f}; fitted global gain g = {g_fit:.4f} (ratio g/G_train = {g_fit / G_TRAIN['stage4']:.2f})")
print("Residual = original (normalized) - reconstructed (fitted global gain). A small residual is necessary for data consistency, NOT evidence that R_pred is correct.")

# polarity matrix (signed, model-consistent): corr( s_in * S , R_{s_in} * W )
def pol_row(key, s_in):
    R = RUN[key]["pred"] if s_in == 1 else RUN[key]["pred_flip"]; S0 = forward_model(R, W2)
    a = (s_in * f3_norm)[INTERIOR]; b = S0[INTERIOR]
    return dict(checkpoint=key, s_in=s_in, model_consistent_corr=float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), fitted_gain_signed=float((a * b).sum() / (b * b).sum()),
                frac_pos=float((R > .01).mean()), frac_neg=float((R < -.01).mean()))
POL = pd.DataFrame([pol_row(k, s) for k in MODELS for s in (1, -1)]); display(POL.round(4))
print("model_consistent_corr = corr(s_in*S, R_s_in * W). Positive for a model whose output reproduces the data under its own (normal-polarity) convention.")
'''))

# =====================================================================================================
# SECTION 10
# =====================================================================================================
C.append(md(r"""## Section 10 - Main before / after figure

| Panel | Quantity | Units |
|---|---|---|
| A | original F3 seismic (2 ms resampled, normalized) | normalized seismic amplitude |
| B | **predicted reflectivity** | normalized reflectivity |
| C | wavelet-convolved reconstructed seismic $\hat R*W$ (global fitted gain) | normalized seismic amplitude |
| D | residual = A - C | normalized seismic amplitude |

Panels A, C, D share one symmetric colour range (same physical quantity, directly comparable); panel B has its own range and colour bar. Same inline, time range, crossline range and coordinate axes in all panels; no interpolation or smoothing is applied."""))
C.append(code(r'''
S_LIM = lim_sym(f3_norm)
def four_panel(S, R, Srec, res, title, fname, t_lim=None, xl_lim=None, dpi=300, s_lim=None, r_lim=None, suptitle_extra=""):
    ti = np.ones(len(times_2ms), bool) if t_lim is None else (times_2ms >= t_lim[0]) & (times_2ms <= t_lim[1])
    xi = np.ones(len(xl_axis), bool) if xl_lim is None else (xl_axis >= xl_lim[0]) & (xl_axis <= xl_lim[1])
    ext = [xl_axis[xi][0], xl_axis[xi][-1], times_2ms[ti][-1], times_2ms[ti][0]]
    sl = s_lim or S_LIM; rl = r_lim or lim_sym(R)
    fig, axes = plt.subplots(2, 2, figsize=(19, 12), sharex=True, sharey=True, constrained_layout=True)
    spec = [(S, "A. Original F3 seismic", sl, "Normalized seismic amplitude"), (R, "B. Predicted REFLECTIVITY (U-Net output, not seismic)", rl, "Normalized reflectivity"),
            (Srec, "C. Reconstructed seismic  R_pred * W  (provisional wavelet, global fitted gain)", sl, "Normalized seismic amplitude"), (res, "D. Residual  A - C", sl, "Normalized seismic amplitude")]
    for a, (arr, ttl, lim, lab) in zip(axes.ravel(), spec):
        im = a.imshow(arr[np.ix_(ti, xi)], aspect="auto", cmap="seismic", vmin=-lim, vmax=lim, extent=ext)
        a.set_title(f"{ttl}\nclip +/-{lim:.2f}", fontsize=10.5); fig.colorbar(im, ax=a, shrink=0.86, pad=0.01, label=lab)
        if ext[0] <= CFG.f02_1_xl <= ext[1]: a.axvline(CFG.f02_1_xl, color="k", ls="--", lw=0.9)
    for a in axes[1]: a.set_xlabel("Crossline")
    for a in axes[:, 0]: a.set_ylabel("Two-way time (ms)")
    fig.suptitle(title + suptitle_extra, fontsize=12.5); save_fig(fig, fname, dpi); plt.show(); return fig
_ = four_panel(f3_norm, pred_norm, reconstructed_seismic, residual_seismic,
               f"F3 IL {CFG.target_inline} - Stage 4 baseline: seismic -> predicted reflectivity -> reconstructed seismic.  Wavelet: PROVISIONAL statistical zero-phase (uncalibrated).\n"
               "Stage 4 suppresses negative reflectors (output almost entirely positive), so the reconstruction cannot reproduce the trough half of the data.",
               "04_f3_before_after_four_panel.png", dpi=300)
'''))

# =====================================================================================================
# SECTION 11
# =====================================================================================================
C.append(md(r"""## Section 11 - Zoomed comparison (700-1300 ms, XL 310-560)

The same interval as the baseline notebook's Figure 4, same four quantities, identical colour ranges to the full-section figure so the visual impression is not changed by re-scaling. No interpolation or image filtering (nearest-neighbour display)."""))
C.append(code(r'''
_ = four_panel(f3_norm, pred_norm, reconstructed_seismic, residual_seismic,
               f"Zoom: IL {CFG.target_inline}, {CFG.zoom_time_ms[0]:.0f}-{CFG.zoom_time_ms[1]:.0f} ms, XL {CFG.zoom_xl[0]}-{CFG.zoom_xl[1]} - Stage 4 baseline (provisional wavelet)",
               "05_f3_zoomed_comparison.png", t_lim=CFG.zoom_time_ms, xl_lim=CFG.zoom_xl, dpi=200, s_lim=S_LIM, r_lim=R_LIM)
'''))

# =====================================================================================================
# SECTION 12
# =====================================================================================================
C.append(md(r"""## Section 12 - Single trace near F02-1 (XL 336)

Original seismic, reconstructed seismic and residual share the seismic axis; predicted reflectivity has its own axis (different physical quantity). The cross-correlation lag between original and reconstruction (+/-20 ms) is *reported only*; no shift is applied."""))
C.append(code(r'''
j336 = int(np.flatnonzero(xl_axis == CFG.f02_1_xl)[0])
s_tr = f3_norm[:, j336]; r_tr = reconstructed_seismic[:, j336]; res_tr = residual_seismic[:, j336]; R_tr = pred_norm[:, j336]
a_, b_ = s_tr[INTERIOR], r_tr[INTERIOR]
corr_tr = float(np.corrcoef(a_, b_)[0, 1]); amp_ratio_tr = float(np.sqrt((b_ ** 2).mean() / (a_ ** 2).mean()))
lag_axis = np.arange(-10, 11); xc = [np.corrcoef(np.roll(b_, k), a_)[0, 1] for k in lag_axis]; best_lag_ms = float(lag_axis[int(np.argmax(xc))] * 2.0)
print(f"XL {CFG.f02_1_xl}: corr(original, reconstructed) = {corr_tr:.3f}; amplitude RMS ratio = {amp_ratio_tr:.2f}; best cross-correlation lag = {best_lag_ms:+.0f} ms (not applied); R_pred: "
      f"{(R_tr > .05).sum()} samples > +0.05, {(R_tr < -.05).sum()} samples < -0.05")
fig, ax = plt.subplots(1, 5, figsize=(17, 11), gridspec_kw=dict(width_ratios=[1.3, 1.3, 1.0, 1.0, 0.8]))
for a_ in ax[1:4]: a_.sharey(ax[0])                      # time axis shared by the four trace panels; the wavelet panel has its own (lag) axis
for a, (x, ttl, c) in zip(ax[:3], [(s_tr, "Original seismic", "k"), (r_tr, "Reconstructed seismic (fitted global gain)", "C3"), (res_tr, "Residual (original - reconstructed)", "C2")]):
    a.plot(x, times_2ms, color=c, lw=0.9); a.axvline(0, color="grey", lw=.5); a.set_title(ttl, fontsize=9); a.set_xlabel("normalized seismic amplitude")
ax[0].plot(r_tr, times_2ms, color="C3", lw=0.7, alpha=.6, label="reconstructed"); ax[0].legend(fontsize=7, loc="lower right")
ax[3].vlines(0, times_2ms[0], times_2ms[-1], color="grey", lw=.4); ax[3].plot(R_tr, times_2ms, color="C0", lw=0.9)
ax[3].set_title("Predicted reflectivity (Stage 4)\n(own axis)", fontsize=9); ax[3].set_xlabel("normalized reflectivity")
ax[4].plot(W2, T_W2, color="C1"); ax[4].axvline(0, color="grey", lw=.5); ax[4].set_title("wavelet used\n(provisional; own lag axis)", fontsize=9); ax[4].set_xlabel("amplitude"); ax[4].set_ylabel("lag (ms)"); ax[4].invert_yaxis()
ax[0].set_ylabel("Two-way time (ms)"); ax[0].set_ylim(1500, 200)
fig.suptitle(f"Single trace IL {CFG.target_inline} / XL {CFG.f02_1_xl} (F02-1): corr(original, reconstructed) = {corr_tr:.2f}, RMS ratio = {amp_ratio_tr:.2f}, best lag = {best_lag_ms:+.0f} ms (reported, not applied)", fontsize=11)
fig.tight_layout(); save_fig(fig, "06_single_trace_comparison.png", 170); plt.show()
'''))

# =====================================================================================================
# SECTION 13
# =====================================================================================================
C.append(md(r"""## Section 13 - Frequency spectra

Welch power spectral density (Hann, 256-sample segments = 512 ms at 2 ms, 50 % overlap, averaged over all traces; rows from 120 ms to 1800 ms). Energy shares are **power shares** (mean $|FFT|^2$). The baseline notebook's "48.9 %" was a share of the mean FFT *magnitude* and is reported here separately under the name **amplitude-spectrum share**; magnitude shares weight weak high-frequency content much more heavily than power shares do.

> Energy above 125 Hz (the original F3 Nyquist) in any *model-generated* series is **not** measured geological information. A sparse spike series is broadband by itself, so a broad predicted-reflectivity spectrum is not evidence of resolution."""))
C.append(code(r'''
ROW_SP = (times_2ms >= 120) & (times_2ms <= 1800); FS = 1.0 / model_dt_s
def psd(arr2d, nperseg=256):
    fq, p = welch(np.nan_to_num(arr2d[ROW_SP]), fs=FS, window="hann", nperseg=nperseg, noverlap=nperseg // 2, axis=0, detrend="constant"); return fq, p.mean(axis=1)
def amp_spec(arr2d):
    x = np.nan_to_num(arr2d[ROW_SP]); x = (x - x.mean(0)) * np.hanning(x.shape[0])[:, None]; return np.fft.rfftfreq(x.shape[0], model_dt_s), np.abs(np.fft.rfft(x, axis=0)).mean(1)
def spec_summary(fq, p, fa=None, a=None):
    pk = float(fq[np.argmax(p)]); cen = float((fq * p).sum() / p.sum()); out = dict(peak_freq_hz=pk, centroid_freq_hz=cen, rms_bandwidth_hz=float(np.sqrt((((fq - cen) ** 2) * p).sum() / p.sum())))
    for drop in (6, 10):
        k = p >= p.max() * 10 ** (-drop / 10); out[f"band_lo_m{drop}dB_hz"] = float(fq[k].min()); out[f"band_hi_m{drop}dB_hz"] = float(fq[k].max())
    out.update(power_share_le_80=float(p[fq <= 80].sum() / p.sum()), power_share_80_125=float(p[(fq > 80) & (fq <= 125)].sum() / p.sum()), power_share_gt_125=float(p[fq > 125].sum() / p.sum()))
    if a is not None: out.update(amp_spectrum_share_le_80=float(a[fa <= 80].sum() / a.sum()), amp_spectrum_share_80_125=float(a[(fa > 80) & (fa <= 125)].sum() / a.sum()), amp_spectrum_share_gt_125=float(a[fa > 125].sum() / a.sum()))
    return out
SPEC = {"Original F3 (2 ms resampled, normalized)": f3_norm, "Reconstructed seismic (R_pred * W, Stage 4)": reconstructed_seismic, "Predicted reflectivity (Stage 4)": pred_norm}
PSD, SPEC_ROWS = {}, {}
for name, arr in SPEC.items():
    fq, p = psd(arr); fa, a = amp_spec(arr); PSD[name] = (fq, p); SPEC_ROWS[name] = spec_summary(fq, p, fa, a)
fw = np.fft.rfftfreq(256, model_dt_s); Wp = np.abs(np.fft.rfft(W2, n=256)) ** 2; PSD["Wavelet W (provisional)"] = (fw, Wp); SPEC_ROWS["Wavelet W (provisional)"] = spec_summary(fw, Wp)
T13 = pd.DataFrame(SPEC_ROWS).T; display(T13.round(4)); 
fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
for name, (fq, p) in PSD.items():
    ax[0].semilogy(fq, p / p.max(), label=name); ax[1].plot(fq, p / p.max(), label=name); ax[2].plot(fq, np.cumsum(p) / p.sum(), label=name)
for a_ in ax: a_.axvline(125, color="k", ls=":", lw=1); a_.axvline(80, color="grey", ls=":", lw=1)
ax[0].set(title="Welch PSD, normalized to own max (log)", xlabel="Hz", ylim=(1e-8, 2)); ax[1].set(title="Welch PSD (linear)", xlabel="Hz", xlim=(0, 250)); ax[2].set(title="Cumulative power share", xlabel="Hz", ylim=(0, 1.02))
ax[0].legend(fontsize=7); fig.suptitle("Spectra: dotted lines at 80 Hz and at the original F3 Nyquist (125 Hz). Power above 125 Hz in R_pred is not measured information.", fontsize=11)
fig.tight_layout(); save_fig(fig, "07_frequency_spectrum_comparison.png", 170); plt.show()
print("a spectrally WHITE series sampled at 2 ms has 50 % of its power above 125 Hz (Nyquist 250 Hz): R_pred is close to white, i.e. spike-like; its >125 Hz content carries no measured information.")
print("baseline notebook (amplitude-spectrum share of R_pred > 125 Hz): 48.9 %  |  this notebook, same quantity:",
      f"{SPEC_ROWS['Predicted reflectivity (Stage 4)']['amp_spectrum_share_gt_125']:.1%}  |  POWER share > 125 Hz: {SPEC_ROWS['Predicted reflectivity (Stage 4)']['power_share_gt_125']:.1%}")
'''))

# =====================================================================================================
# SECTION 14
# =====================================================================================================
C.append(md(r"""## Section 14 - Quantitative QC

Every metric is tagged with its **validation level**:
* *in-sample reconstruction* - the network saw $S$ as input and $\hat S=\hat R*W$ is compared with the same $S$ (global fitted gain only). Necessary, not sufficient;
* *wavelet-consistency (held-out traces)* - a least-squares wavelet is estimated from $(\hat R,S)$ on the left 70 % of crosslines and tested on the right 30 %: does a *single stationary wavelet* explain the data from $\hat R$?
* *independent validation* - only Sections 15-16 (wedge ground truth, wells) can provide this; none of it is calibration-grade.

No correlation between $S$ and $\hat R$ is computed (different physical quantities)."""))
C.append(code(r'''
def recon_metrics(S, Srec):
    a = S[INTERIOR].astype(np.float64); b = Srec[INTERIOR].astype(np.float64); r = a - b
    ac = a - a.mean(0); bc = b - b.mean(0); tc = (ac * bc).sum(0) / (np.linalg.norm(ac, axis=0) * np.linalg.norm(bc, axis=0) + 1e-12)
    return dict(corr_global=float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), corr_trace_median=float(np.median(tc)), corr_trace_p10=float(np.percentile(tc, 10)),
                rmse=float(np.sqrt((r ** 2).mean())), nrmse_over_std=float(np.sqrt((r ** 2).mean()) / a.std()), amp_ratio_rms=float(np.sqrt((b ** 2).mean() / (a ** 2).mean())),
                residual_energy_fraction=float((r ** 2).sum() / (a ** 2).sum()), explained_variance=float(1 - r.var() / a.var()))
def sparsity_stats(R):
    r = R[INTERIOR]; a = np.abs(r).ravel()
    return dict(frac_pos=float((r > .01).mean()), frac_neg=float((r < -.01).mean()), frac_abs_gt_0p05=float((a > .05).mean()), frac_abs_lt_0p01=float((a < .01).mean()),
                l1_over_l2=float(a.sum() / (np.sqrt((a ** 2).sum()) * np.sqrt(a.size))), mean=float(r.mean()), std=float(r.std()))
def estimate_ls_wavelet(R, S, cols, L=HALF, ridge=1e-3):
    nt = R.shape[0]; M = int(2 ** np.ceil(np.log2(2 * nt + 2 * L)))
    Rf = np.fft.rfft(np.nan_to_num(R[:, cols]), n=M, axis=0); Sf = np.fft.rfft(S[:, cols], n=M, axis=0)
    acf = np.fft.irfft((np.abs(Rf) ** 2).sum(1), n=M); ccf = np.fft.irfft((np.conj(Rf) * Sf).sum(1), n=M)      # ccf[k] = sum R[t] S[t+k]
    col = acf[:2 * L + 1].copy(); col[0] *= (1 + ridge); return solve_toeplitz(col, ccf[np.arange(-L, L + 1) % M])
split_x = int(0.7 * NX); TRAIN_COLS = np.arange(NX) < split_x; TEST_COLS = ~TRAIN_COLS
def consistency(R, s_in=1):
    S = s_in * f3_norm; w_ls = estimate_ls_wavelet(R, S, TRAIN_COLS)
    ev = lambda w, cols: float(np.corrcoef(S[INTERIOR][:, cols].ravel(), forward_model(R, w)[INTERIOR][:, cols].ravel())[0, 1])
    return dict(ls_wavelet=w_ls, corr_train_cols_ls=ev(w_ls, TRAIN_COLS), corr_heldout_cols_ls=ev(w_ls, TEST_COLS), corr_heldout_cols_provisional_W=ev(W2, TEST_COLS),
                ls_wavelet_centre_sign=float(np.sign(w_ls[HALF])), ls_vs_provisional_shape_corr=float(np.corrcoef(w_ls / np.abs(w_ls).max(), W2)[0, 1]),
                ls_peak_freq_hz=wavelet_metrics(w_ls / np.abs(w_ls).max(), 2.0)["peak_freq_hz"])

QC_ROWS, LS_WAVELETS, QC_BY_KEY = [], {}, {}
for key in MODELS:
    R = RUN[key]["pred"]; S0 = forward_model(R, W2); g = fit_gain(f3_norm, S0)
    fixed = (G_TRAIN[key] * S0).astype(np.float32); fitted = (g * S0).astype(np.float32)
    m_fit = recon_metrics(f3_norm, fitted); m_fix = recon_metrics(f3_norm, fixed); sp = sparsity_stats(R); cs = consistency(R, 1); LS_WAVELETS[key] = cs.pop("ls_wavelet")
    QC_BY_KEY[key] = dict(fit=m_fit, fixed=m_fix, sparsity=sp, consistency=cs, g=g, G_train=G_TRAIN[key])
    for k, v in m_fit.items(): QC_ROWS.append(dict(checkpoint=key, metric=f"{k} (fitted global gain)", value=v, level="in-sample reconstruction"))
    for k in ("rmse", "nrmse_over_std", "amp_ratio_rms", "residual_energy_fraction", "corr_global"): QC_ROWS.append(dict(checkpoint=key, metric=f"{k} (fixed training gain, no fitting)", value=m_fix[k], level="in-sample reconstruction"))
    for k, v in sp.items(): QC_ROWS.append(dict(checkpoint=key, metric=f"reflectivity {k}", value=v, level="prediction statistics"))
    for k, v in cs.items(): QC_ROWS.append(dict(checkpoint=key, metric=f"wavelet consistency: {k}", value=v, level="wavelet consistency (held-out traces)"))
    QC_ROWS += [dict(checkpoint=key, metric="fitted_global_gain", value=g, level="gain"), dict(checkpoint=key, metric="G_train=target_scale/input_scale", value=G_TRAIN[key], level="gain")]
QCT = pd.DataFrame(QC_ROWS); display(QCT.pivot_table(index=["level", "metric"], columns="checkpoint", values="value", sort=False).round(4))
# bandwidth comparison
bw = pd.DataFrame({k: {"peak_Hz": v["peak_freq_hz"], "centroid_Hz": v["centroid_freq_hz"], "-10dB band": f"{v['band_lo_m10dB_hz']:.0f}-{v['band_hi_m10dB_hz']:.0f} Hz", "power >125 Hz": v["power_share_gt_125"]} for k, v in SPEC_ROWS.items()}).T
print("\nFrequency bandwidth comparison:"); display(bw)

# wavelet-sensitivity (does the conclusion depend on the wavelet choice?)
def ricker(f0, n=61, dt=0.002): t = (np.arange(n) - n // 2) * dt; a = (np.pi * f0 * t) ** 2; return (1 - 2 * a) * np.exp(-a)
SENS = {"B1 statistical (selected)": W2, "Ricker 20 Hz": ricker(20), "Ricker 30 Hz": ricker(30), "Ricker 40 Hz": ricker(40)}
srows = []
for key in MODELS:
    for wn, w in SENS.items():
        S0 = forward_model(RUN[key]["pred"], w); g_s = fit_gain(f3_norm, S0); m = recon_metrics(f3_norm, g_s * S0)
        srows.append(dict(checkpoint=key, wavelet=wn, corr_global=m["corr_global"], corr_trace_median=m["corr_trace_median"], nrmse_over_std=m["nrmse_over_std"], fitted_gain=g_s))
WSENS = pd.DataFrame(srows); display(WSENS.round(4))
print("\nIN-SAMPLE metrics above are reconstruction/consistency checks, NOT independent validation.")
'''))

# =====================================================================================================
# SECTION 15
# =====================================================================================================
C.append(md(r"""## Section 15 - Thin-bed resolution analysis

**What can and cannot be tested.** F3 has no thin-bed ground truth, and a reconstruction $\hat R*W$ is limited by the wavelet band exactly like the data. So the question that can be answered quantitatively is whether the **predicted reflectivity** separates closely spaced interfaces that the **seismic** (and the reconstruction) cannot. Two complementary tests:

**(a) Synthetic wedge (controlled ground truth, *not* F3 data).** Two interfaces of equal amplitude separated by $T$ = 2-40 ms (continuous wedge across 256 traces) are modelled with (i) the provisional F3 wavelet and (ii) a 30 Hz Ricker (in-distribution control), in the model's training convention ($S=G_{train}\,R*W$ plus white noise, SNR 15 dB relative to the event-zone RMS). The trained network is run on the noisy section. For each trace and each representation (noisy seismic, predicted $\hat R$, reconstruction $\hat R*W$) a pair counts as **resolved** if two distinct extrema above 30 % of the maximum (absolute 0.3 for $\hat R$) have the **correct sign order** and a separation within $\max(25\,\%\,T,\;2\text{ ms})$ of the true $T$. $T_{res80}$ = smallest thickness above which the success rate stays $\ge$ 80 % (16 bins). Also reported: wavelet-limited tuning thickness (noise-free opposite-sign pair, thickness of maximum amplitude) and the full width at half maximum (FWHM) of an isolated event in each representation.

**(b) F3, exploratory** (Section 16): closely spaced reflector pairs in QC-good **well** reflectivity compared against what the seismic, predicted $\hat R$ and the reconstruction show at the well trace, plus lateral continuity (adjacent-trace correlation) in the zoom window. Time-depth uncertainty is +/-2 samples or worse, so (b) is exploratory only."""))
C.append(code(r'''
WT_NT, WT_NX, K1 = 256, 256, 128                         # wedge section: 256 samples x 256 traces, first interface at sample 128 (256 ms)
T_MS = np.linspace(2.0, 40.0, WT_NX)                     # thickness per trace (ms)
def stat_wavelet_fn(t_ms): return sinc_interp_wavelet(w_b1, 4.0, np.asarray(t_ms, float))
def ricker_fn(f0): return lambda t_ms: (lambda a: (1 - 2 * a) * np.exp(-a))((np.pi * f0 * np.asarray(t_ms, float) / 1000.0) ** 2)
WAVELETS_TEST = {"F3 provisional statistical": (stat_wavelet_fn, W2), "Ricker 30 Hz (control)": (ricker_fn(30), ricker(30))}
def make_wedge(wfun, signs, G, snr_db, seed):
    t = np.arange(WT_NT) * 2.0; t1 = K1 * 2.0; clean = np.zeros((WT_NT, WT_NX))
    for j, T in enumerate(T_MS): clean[:, j] = G * (signs[0] * wfun(t - t1) + signs[1] * wfun(t - (t1 + T)))
    zone = clean[K1 - 30:K1 + 45]; sigma = np.sqrt((zone ** 2).mean()) / 10 ** (snr_db / 20)
    return clean, clean + np.random.default_rng(seed).normal(0, sigma, clean.shape).astype(np.float64)
def extrema_pair(x, thr, lo, hi):
    a = np.abs(x[lo:hi]); pk, _ = find_peaks(a, height=thr)
    if len(pk) < 2: return None
    top = np.sort(pk[np.argsort(a[pk])[-2:]]) + lo; return top
def resolved(x, T, signs, rel=None, absthr=None, lo=K1 - 25, hi=K1 + 25 + 20):
    seg = x[lo:hi]; thr = absthr if absthr is not None else rel * np.abs(seg).max()
    p = extrema_pair(x, thr, lo, hi)
    if p is None: return False, np.nan
    sep = (p[1] - p[0]) * 2.0; ok = (np.sign(x[p[0]]), np.sign(x[p[1]])) == tuple(signs) and abs(sep - T) <= max(0.25 * T, 2.0); return bool(ok), sep
def t_res80(rate, Tc, thr=0.8):
    ok = rate >= thr; idx = [i for i in range(len(rate)) if ok[i:].all()]; return float(Tc[idx[0]]) if idx else np.nan
def fwhm_ms(x, k):
    a = np.abs(x); pk = k + int(np.argmax(a[k - 6:k + 7])) - 6; h = a[pk] / 2; l = pk
    while l > 0 and a[l - 1] >= h: l -= 1
    r = pk
    while r < len(a) - 1 and a[r + 1] >= h: r += 1
    xl_ = l - (a[l] - h) / (a[l] - a[l - 1] + 1e-12) if l > 0 and a[l - 1] < h else l; xr_ = r + (a[r] - h) / (a[r] - a[r + 1] + 1e-12) if r < len(a) - 1 and a[r + 1] < h else r
    return float((xr_ - xl_) * 2.0)
PAIRS = {"(+,-) high-impedance bed": (1, -1), "(-,+) low-impedance bed": (-1, 1), "(+,+) same sign": (1, 1), "(-,-) same sign": (-1, -1)}
NB = 16; bins = np.array_split(np.arange(WT_NX), NB); Tc = np.array([T_MS[b].mean() for b in bins])
WEDGE_ROWS, WEDGE_CURVES, WEDGE_EX = [], {}, {}
for key in MODELS:
    for wn, (wfun, wgrid) in WAVELETS_TEST.items():
        for pn, signs in PAIRS.items():
            clean, noisy = make_wedge(wfun, signs, G_TRAIN[key], 15.0, SEED)
            Rhat = run_tiled_inference(noisy.astype(np.float32), MODELS[key], CFG.patch_size, CFG.stride, CFG.batch_size, CFG.blend_mode, CFG.taper_floor, DEVICE)[0].astype(np.float64)
            Srec = G_TRAIN[key] * fftconvolve(Rhat, wgrid[:, None], mode="same", axes=0)
            reps = {"seismic (noisy input)": (noisy, dict(rel=0.3)), "predicted R": (Rhat, dict(absthr=0.3)), "reconstruction R*W": (Srec, dict(rel=0.3))}
            for rn, (arr, kw) in reps.items():
                res = np.array([resolved(arr[:, j], T_MS[j], signs, **kw)[0] for j in range(WT_NX)]); rate = np.array([res[b].mean() for b in bins])
                fe = np.nan
                if rn == "predicted R":                                     # false reflectors: predicted |R| peaks > 0.3 farther than 2 samples from either true interface
                    fe = float(np.mean([sum(np.abs(np.array([K1, K1 + T_MS[j] / 2.0]) - pk_).min() > 2.0 for pk_ in find_peaks(np.abs(arr[:, j]), height=0.3)[0]) for j in range(WT_NX)]))
                WEDGE_CURVES[(key, wn, pn, rn)] = rate
                WEDGE_ROWS.append(dict(checkpoint=key, wavelet=wn, pair=pn, representation=rn, T_res80_ms=t_res80(rate, Tc), success_T_le_8ms=float(res[T_MS <= 8].mean()), success_T_8_20ms=float(res[(T_MS > 8) & (T_MS <= 20)].mean()),
                                       success_T_gt_20ms=float(res[T_MS > 20].mean()), success_all=float(res.mean()), false_events_per_trace=fe))
            if pn.startswith("(+,-)"): WEDGE_EX[(key, wn)] = (noisy, Rhat, Srec, clean)
WEDGE = pd.DataFrame(WEDGE_ROWS)
print("T_res80_ms = smallest thickness above which the pair stays resolved in >= 80 % of traces (NaN = never sustained within 2-40 ms)")
display(WEDGE.pivot_table(index=["checkpoint", "wavelet", "pair"], columns="representation", values="T_res80_ms", sort=False).round(1))
display(WEDGE.pivot_table(index=["checkpoint", "wavelet", "pair"], columns="representation", values="success_all", sort=False).round(2))

print("\nfalse reflectors in predicted R (peaks > 0.3 farther than 2 samples from a true interface), mean per trace in the wedge section (noise + sidelobes):")
display(WEDGE[WEDGE.representation == "predicted R"].pivot_table(index=["checkpoint", "wavelet"], columns="pair", values="false_events_per_trace", sort=False).round(3))
# tuning thickness and isolated-event widths (noise-free, model-independent for the seismic)
TUNE, FW = [], []
for wn, (wfun, wgrid) in WAVELETS_TEST.items():
    clean, _ = make_wedge(wfun, (1, -1), 1.0, 99.0, SEED); amp = np.abs(clean[K1 - 25:K1 + 45]).max(0); TUNE.append(dict(wavelet=wn, tuning_thickness_ms=float(T_MS[int(np.argmax(amp))]), amp_tuning_over_isolated=float(amp.max() / amp[-1])))
    for key in MODELS:
        noisy, Rhat, Srec, _ = WEDGE_EX[(key, wn)]; ws = lambda x: float(np.mean([fwhm_ms(x[:, j], K1) for j in range(WT_NX - 20, WT_NX)]))
        FW.append(dict(checkpoint=key, wavelet=wn, fwhm_seismic_ms=ws(noisy), fwhm_predicted_R_ms=ws(Rhat), fwhm_reconstruction_ms=ws(Srec)))
print("\nwavelet-limited tuning thickness (noise-free opposite-sign pair):"); display(pd.DataFrame(TUNE).round(2))
print("FWHM of the first (isolated) event at T ~ 38-40 ms (largest thickness):"); display(pd.DataFrame(FW).round(2))

# figure 08
fig, ax = plt.subplots(2, 3, figsize=(18, 9)); k0 = "stage4"; k1 = "s641" if HAVE_ALT else "stage4"; wn0 = "F3 provisional statistical"
for a, (key, ttl) in zip(ax[0], [(k0, "Stage 4 baseline"), (k1, "6.4.1 comparison")]):
    noisy, Rhat, Srec, clean = WEDGE_EX[(key, wn0)]
    lim = np.abs(noisy).max(); a.imshow(noisy[90:190], aspect="auto", cmap="seismic", vmin=-lim, vmax=lim, extent=[T_MS[0], T_MS[-1], 190 * 2, 90 * 2]); a.set_title(f"{ttl}: noisy wedge seismic (+,-) pair, provisional wavelet", fontsize=9); a.set_xlabel("thickness T (ms)"); a.set_ylabel("time (ms)")
    ax[1, 0 if key == k0 else 1].imshow(Rhat[90:190], aspect="auto", cmap="seismic", vmin=-1.2, vmax=1.2, extent=[T_MS[0], T_MS[-1], 190 * 2, 90 * 2]); ax[1, 0 if key == k0 else 1].set_title(f"{ttl}: predicted reflectivity (truth: +1 at 256 ms, -1 at 256+T)", fontsize=9); ax[1, 0 if key == k0 else 1].set_xlabel("thickness T (ms)")
for (key, ls) in [(k0, "-"), (k1, "--")]:
    for rn, c in zip(["seismic (noisy input)", "predicted R", "reconstruction R*W"], ["k", "C0", "C3"]):
        if (key, wn0, "(+,-) high-impedance bed", rn) in WEDGE_CURVES: ax[0, 2].plot(Tc, WEDGE_CURVES[(key, wn0, "(+,-) high-impedance bed", rn)], ls, color=c, label=f"{key}: {rn}")
        if (key, wn0, "(-,+) low-impedance bed", rn) in WEDGE_CURVES: ax[1, 2].plot(Tc, WEDGE_CURVES[(key, wn0, "(-,+) low-impedance bed", rn)], ls, color=c, label=f"{key}: {rn}")
ax[0, 2].set(title="Resolved fraction vs thickness, (+,-) pair", xlabel="T (ms)", ylim=(-.02, 1.02)); ax[1, 2].set(title="Resolved fraction vs thickness, (-,+) pair", xlabel="T (ms)", ylim=(-.02, 1.02)); ax[0, 2].legend(fontsize=6); ax[1, 2].axhline(.8, color="grey", ls=":"); ax[0, 2].axhline(.8, color="grey", ls=":")
fig.suptitle("Synthetic wedge test with the provisional F3 wavelet (ground truth known; SYNTHETIC data, exploratory transfer test)", fontsize=11); fig.tight_layout(); save_fig(fig, "08_thin_bed_wedge_test.png", 150); plt.show()
'''))

# =====================================================================================================
# SECTION 16
# =====================================================================================================
C.append(md(r"""## Section 16 - Well validation

The well processing is **not re-implemented**: the audited `seisres.welltie.analyze_well` pipeline (log QC incl. washout/gap-fill flags, sonic-integrated time-depth relation drift-corrected to the checkshot knots, impedance and interface reflectivity $R_i=(AI_{i+1}-AI_i)/(AI_{i+1}+AI_i)$ only between QC-good samples, never across gaps) supplies QC-good well reflectivity at the wells' nearest traces. Here that reflectivity is placed on the 2 ms model grid with the same band-limited (windowed-sinc) resampling and compared with:

* the F3 trace (the well synthetic $R_{well}*W$ vs observed, signed);
* the U-Net prediction on the well's own inline (Stage 4 baseline, and the 6.4.1 comparison): in the seismic band as $\hat R*W$ vs $R_{well}*W$, and at the event level (significant spikes matched within +/-8 ms: hit rate and sign agreement, both signs reported because polarity is unresolved).

**Limits (all printed in the table):** only F02-1 has caliper QC; the other three wells have unknown borehole quality, the `F03-4` datum is inconsistent, and the marker-to-horizon misfit of the time-depth relation is 9-54 ms - far larger than the matching tolerance for some wells. None of the four wells passes the calibration gate, so *this section cannot upgrade the wavelet to calibrated*. Missing inputs are reported, never invented."""))
C.append(code(r'''
from seisres.welltie import load_config as wt_load_config, analyze_well
from seisres.welltie import reflectivity as wrefl
WT_CFG = wt_load_config(PATHS["well_cfg"], root=ROOT) if "well_cfg" not in MISSING else None
INL_CACHE = {CFG.target_inline: dict(sec_4ms=sec_4ms, sec_2ms=sec_2ms, norm=f3_norm, xl_axis=xl_axis, valid=valid_trace_mask)}
PRED_INL = {(k, CFG.target_inline): RUN[k]["pred"] for k in MODELS}
def prepare_inline(il):
    if il not in INL_CACHE:
        s4, xl, v = extract_inline(il); s2, _ = to_model_grid(s4)
        assert v.all(), f"inline {il} has missing traces inside its crossline range; handle explicitly before running"
        INL_CACHE[il] = dict(sec_4ms=s4, sec_2ms=s2, norm=np.clip(s2 / SURVEY_SCALE, CFG.clip_lo, CFG.clip_hi).astype(np.float32), xl_axis=xl, valid=v)
    return INL_CACHE[il]
def pred_for_inline(key, il):
    if (key, il) not in PRED_INL: PRED_INL[(key, il)] = infer(key, prepare_inline(il)["norm"])[0]
    return PRED_INL[(key, il)]
def scoreable(valid, w, eps=0.05):                      # sample is scoreable if <= 5 % of the wavelet energy falls on log gaps
    return fftconvolve((~valid).astype(float), (w ** 2)[::-1], mode="same") / (w ** 2).sum() <= eps
def match_events(r_ref, r_pred, valid, thr_ref, thr_pred, tol_samples=4):
    pr = find_peaks(np.abs(np.nan_to_num(r_ref)) * valid, height=thr_ref)[0]; pp = find_peaks(np.abs(r_pred), height=thr_pred)[0]
    hit = [(i, pp[np.argmin(np.abs(pp - i))]) for i in pr if len(pp) and np.abs(pp - i).min() <= tol_samples]
    sign_same = float(np.mean([np.sign(r_ref[i]) == np.sign(r_pred[j]) for i, j in hit])) if hit else np.nan
    far = [j for j in pp if valid[max(0, j - tol_samples):j + tol_samples + 1].all() and (len(pr) == 0 or np.abs(pr - j).min() > tol_samples)]
    return dict(n_well_events=int(len(pr)), n_pred_events_in_valid=int(sum(valid[j] for j in pp)), hit_rate=float(len(hit) / max(len(pr), 1)), sign_agreement_matched=sign_same, n_pred_events_without_well_event=int(len(far)))

WELL_RESULTS, WELL_STATUS, WELL_TRACES = {}, [], {}
if WT_CFG is None: print("well_tie_f3.yaml missing -> Section 16 skipped")
else:
    for well in WT_CFG.raw["wells"]:
        try: Rw = analyze_well(well, WT_CFG, np.random.default_rng(WT_CFG.raw["seed"]), lateral=False)
        except FileNotFoundError as e: WELL_STATUS.append(dict(well=well, status=f"NOT RUN: {e}")); print("missing inputs:", e); continue
        il, xl = int(Rw["seismic"]["inline"]), int(Rw["seismic"]["crossline"]); I = prepare_inline(il); col = int(np.flatnonzero(I["xl_axis"] == xl)[0])
        geom_diff = float(np.abs(np.asarray(Rw["seismic"]["center"], float) - I["sec_4ms"][:, col]).max())     # raw centre trace of the audited pipeline vs this notebook's extraction
        assert geom_diff < 1e-6, f"{well}: trace extracted here differs from the audited pipeline's well trace (max diff {geom_diff})"
        rr = Rw["reflectivity"]; r2, v2, _ = wrefl.to_seismic_grid(rr["t_if_ms"], rr["rc"], rr["ok"], times_2ms, WT_CFG.reflectivity["coverage_min"], method="sinc")
        r2n = np.nan_to_num(r2) / s3_target_scale                       # well RC in the same normalized units as the Stage-4 baseline output
        S_obs = I["norm"][:, col]; scr = scoreable(v2, W2) & INTERIOR & (np.abs(S_obs) > 0)
        S_well0 = forward_model(r2n[:, None], W2)[:, 0]
        row = dict(well=well, inline=il, crossline=xl, trace_vs_audited_pipeline_max_abs_diff=geom_diff, caliper_qc=bool(Rw["summary"]["logqc"]["caliper_available"]), frac_logs_good=float(Rw["summary"]["logqc"]["frac_good"]),
                   datum=Rw["summary"]["tdr"]["datum"]["status"], max_marker_misfit_ms=Rw["summary"]["tdr"]["max_abs_marker_misfit_ms"], n_valid_2ms=int(v2.sum()), n_scoreable=int(scr.sum()),
                   audited_polarity=str(Rw["polarity"]), audited_gate=Rw["verdict"], corr_well_synth_vs_observed=float(np.corrcoef(S_well0[scr], S_obs[scr])[0, 1]) if scr.sum() > 20 else np.nan)
        for key in MODELS:
            Rp = pred_for_inline(key, il)[:, col]; Spred0 = forward_model(Rp[:, None], W2)[:, 0]; tag = key
            row[f"{tag}: corr(R_pred*W, observed)"] = float(np.corrcoef(Spred0[scr], S_obs[scr])[0, 1]) if scr.sum() > 20 else np.nan
            row[f"{tag}: corr(R_pred*W, R_well*W) [seismic band, signed]"] = float(np.corrcoef(Spred0[scr], S_well0[scr])[0, 1]) if scr.sum() > 20 else np.nan
            r2k = np.nan_to_num(r2) / INFO[key]["target_scale"]            # well RC in THIS checkpoint's normalized reflectivity units
            thr_ref = float(np.percentile(np.abs(r2k[v2]), 90)) if v2.any() else 0.0
            me = match_events(r2k, Rp, v2, thr_ref, 0.25)
            me_neg = match_events(-r2k, Rp, v2, thr_ref, 0.25)
            rng_null = np.random.default_rng(SEED); null_hit, null_sign = [], []
            for sh in rng_null.integers(60, len(Rp) - 60, size=200):          # chance level: same predicted events, circularly displaced by >= 120 ms
                mn = match_events(r2k, np.roll(Rp, int(sh)), v2, thr_ref, 0.25); null_hit.append(mn["hit_rate"]); null_sign.append(mn["sign_agreement_matched"])
            null_hit = np.array(null_hit); p_hit = float((1 + (null_hit >= me["hit_rate"]).sum()) / (1 + len(null_hit)))
            row.update({f"{tag}: hit rate chance mean": float(null_hit.mean()), f"{tag}: hit rate chance p95": float(np.percentile(null_hit, 95)), f"{tag}: hit rate p-value vs chance": p_hit,
                        f"{tag}: sign agreement chance mean": float(np.nanmean(null_sign))})
            row.update({f"{tag}: event hit rate (+/-8 ms)": me["hit_rate"], f"{tag}: sign agreement as-is": me["sign_agreement_matched"], f"{tag}: sign agreement if polarity reversed": me_neg["sign_agreement_matched"],
                        f"{tag}: n well events": me["n_well_events"], f"{tag}: predicted events w/o well event": me["n_pred_events_without_well_event"]})
            WELL_TRACES[(well, key)] = dict(R_pred=Rp, S_pred0=Spred0)
        WELL_TRACES[(well, "well")] = dict(r2n=r2n, valid=v2, S_well0=S_well0, S_obs=S_obs, scr=scr, il=il, xl=xl)
        WELL_RESULTS[well] = row; WELL_STATUS.append(dict(well=well, status="analysed"))
    WT = pd.DataFrame(WELL_RESULTS).T; pd.set_option("display.max_columns", 60); display(WT.T)
    WT.to_csv(OUT / "well_validation_summary.csv"); display(pd.DataFrame(WELL_STATUS))
'''))
C.append(code(r'''
# ---- well figure and exploratory thin-bed pairs at the wells (Section 15b) ----
PAIR_ROWS = []
def n_extrema(x, lo, hi, rel=0.3):
    seg = np.abs(x[lo:hi]); return int(len(find_peaks(seg, height=rel * seg.max())[0])) if seg.size > 3 and seg.max() > 0 else 0
if WELL_RESULTS:
    nW = len(WELL_RESULTS); fig, axes = plt.subplots(nW, 1, figsize=(17, 3.4 * nW), sharex=True); axes = np.atleast_1d(axes)
    for a, (well, row) in zip(axes, WELL_RESULTS.items()):
        wd = WELL_TRACES[(well, "well")]; sc = max(np.abs(wd["S_obs"][wd["scr"]]).max(), 1e-9) if wd["scr"].any() else 1.0
        a.fill_between(times_2ms, -3, 3, where=wd["valid"], color="g", alpha=.08, label="QC-good well reflectivity")
        a.plot(times_2ms, wd["S_obs"], "k", lw=.9, label="observed F3 trace"); a.plot(times_2ms, wd["S_well0"] / np.abs(wd["S_well0"]).max() * np.abs(wd["S_obs"]).max(), "C2", lw=.8, label="well synthetic R_well*W (scaled for display only)")
        a.plot(times_2ms, WELL_TRACES[(well, "stage4")]["S_pred0"] * g_fit, "C3", lw=.8, label="Stage 4 R_pred*W (global gain)")
        if "s641" in MODELS: a.plot(times_2ms, WELL_TRACES[(well, "s641")]["S_pred0"] * QC_BY_KEY["s641"]["g"], "C1", lw=.8, alpha=.8, label="6.4.1 R_pred*W (global gain)")
        a.set(xlim=(200, 1500), ylim=(-1.6, 1.6), ylabel="norm. amplitude"); a.set_title(f"{well}  (IL {row['inline']}, XL {row['crossline']})  caliper QC: {row['caliper_qc']}, marker misfit {row['max_marker_misfit_ms']:.1f} ms, gate: {row['audited_gate'][:28]}", fontsize=9)
        if well == list(WELL_RESULTS)[0]: a.legend(fontsize=7, ncol=4, loc="upper right")
    axes[-1].set_xlabel("Two-way time (ms)"); fig.suptitle("Well comparison (display gains are NOT calibrated amplitudes; none of the four wells passes the calibration gate)", fontsize=11); fig.tight_layout()
    save_fig(fig, "09_well_validation.png", 150); plt.show()

    # exploratory thin-bed pairs: closely spaced significant well events (6-24 ms) inside QC-good windows
    for well in WELL_RESULTS:
        wd = WELL_TRACES[(well, "well")]
        if not wd["valid"].any(): continue
        r = wd["r2n"] * wd["valid"]; thr = float(np.percentile(np.abs(r[wd["valid"]]), 90)); pk = find_peaks(np.abs(r), height=thr)[0]
        for i, j in zip(pk[:-1], pk[1:]):
            if 3 <= j - i <= 12 and wd["valid"][i:j + 1].all():
                lo, hi = max(i - 4, 0), j + 5
                for key in MODELS:
                    Rp = WELL_TRACES[(well, key)]["R_pred"]; Sp = WELL_TRACES[(well, key)]["S_pred0"]
                    near = lambda p: len(find_peaks(np.abs(Rp), height=0.25)[0][np.abs(find_peaks(np.abs(Rp), height=0.25)[0] - p) <= 3]) > 0
                    PAIR_ROWS.append(dict(well=well, key=key, t1_ms=times_2ms[i], spacing_ms=(j - i) * 2.0, seismic_two_extrema=n_extrema(wd["S_obs"], lo, hi) >= 2, reconstruction_two_extrema=n_extrema(Sp, lo, hi) >= 2,
                                          predicted_R_two_extrema=n_extrema(Rp, lo, hi) >= 2, predicted_R_two_correctly_placed=bool(near(i) and near(j))))
PAIRS_DF = pd.DataFrame(PAIR_ROWS)
if len(PAIRS_DF):
    summ = PAIRS_DF.groupby("key").agg(n_pairs=("well", "size"), seismic_two_extrema=("seismic_two_extrema", "mean"), reconstruction_two_extrema=("reconstruction_two_extrema", "mean"),
                                       predicted_R_two_extrema=("predicted_R_two_extrema", "mean"), predicted_R_two_correctly_placed=("predicted_R_two_correctly_placed", "mean")); display(summ.round(3))
    print("EXPLORATORY: well events are timed with a time-depth relation uncertain by +/-2 samples or more; 'two extrema' does not mean two correct reflectors.")
else: print("no closely spaced well-event pairs found in QC-good intervals")

# ---- lateral continuity in the zoom window: mean adjacent-trace correlation in 40-sample (80 ms) blocks
zt = (times_2ms >= CFG.zoom_time_ms[0]) & (times_2ms <= CFG.zoom_time_ms[1]); zx = (xl_axis >= CFG.zoom_xl[0]) & (xl_axis <= CFG.zoom_xl[1])
def lateral_coherence(arr, blk=40):
    z = arr[np.ix_(zt, zx)]; out = []
    for s in range(0, z.shape[0] - blk + 1, blk):
        b = z[s:s + blk]; a1, a2 = b[:, :-1], b[:, 1:]; a1 = a1 - a1.mean(0); a2 = a2 - a2.mean(0)
        c = (a1 * a2).sum(0) / (np.linalg.norm(a1, axis=0) * np.linalg.norm(a2, axis=0) + 1e-12); out.append(c)
    return float(np.mean(out))
LAT = {"original seismic": lateral_coherence(f3_norm), "reconstruction (Stage 4)": lateral_coherence(reconstructed_seismic), "predicted R (Stage 4)": lateral_coherence(pred_norm)}
if HAVE_ALT: LAT.update({"reconstruction (6.4.1)": lateral_coherence(forward_model(RUN["s641"]["pred"], W2)), "predicted R (6.4.1)": lateral_coherence(RUN["s641"]["pred"])})
print("\nlateral continuity (mean adjacent-trace correlation, zoom window):", {k: round(v, 3) for k, v in LAT.items()})
'''))

# =====================================================================================================
# alternative checkpoint figure (comparison)
# =====================================================================================================
C.append(md(r"""### Comparison checkpoint (6.4.1) - same four-panel layout

Shown because the baseline's negative-reflector suppression makes its reconstruction uninformative by construction. The 6.4.1 checkpoint produces both signs; its output is **not validated** on F3 either (same provisional wavelet, same polarity ambiguity)."""))
C.append(code(r'''
if HAVE_ALT:
    R_alt = RUN["s641"]["pred"]; S0_alt = forward_model(R_alt, W2); g_alt = fit_gain(f3_norm, S0_alt)
    rec_alt = (g_alt * S0_alt).astype(np.float32); res_alt = (f3_norm - rec_alt).astype(np.float32)
    print(f"6.4.1: fitted global gain {g_alt:.4f} (G_train {G_TRAIN['s641']:.4f}); metrics: {({k: round(v, 3) for k, v in recon_metrics(f3_norm, rec_alt).items()})}")
    _ = four_panel(f3_norm, R_alt, rec_alt, res_alt, f"F3 IL {CFG.target_inline} - COMPARISON checkpoint 6.4.1 (both polarities; provisional wavelet; not validated)", "04b_f3_before_after_four_panel_s641.png", dpi=200)
else:
    print("6.4.1 checkpoint not available -> comparison figure skipped")
'''))

# =====================================================================================================
# SECTION 17
# =====================================================================================================
C.append(md(r"""## Section 17 - Save outputs

New directory `notebooks/outputs/f3_reconstruction/`; no Stage 3/4/5 or baseline field-inference file is touched (asserted in Section 2). Arrays are float32 `.npy` in normalized units; the metadata JSON records checkpoint SHA-256 values, inline, sampling, normalization, wavelet source and **calibration status**, model and inference configuration, and the processing timestamp."""))
C.append(code(r'''
il_tag = f"il{CFG.target_inline}"
saved = {}
def save_npy(name, arr): np.save(OUT / name, np.asarray(arr, dtype=np.float32)); saved[name] = list(np.asarray(arr).shape)
save_npy(f"{il_tag}_stage4_predicted_reflectivity_norm.npy", pred_norm)
save_npy(f"{il_tag}_stage4_reconstructed_seismic_fitted_gain.npy", reconstructed_seismic)
save_npy(f"{il_tag}_stage4_reconstructed_seismic_fixed_training_gain.npy", reconstructed_seismic_fixedgain)
save_npy(f"{il_tag}_stage4_residual_seismic.npy", residual_seismic)
save_npy(f"{il_tag}_selected_wavelet_2ms.npy", W2); save_npy(f"{il_tag}_selected_wavelet_4ms_source.npy", w_b1)
if HAVE_ALT:
    save_npy(f"{il_tag}_s641_predicted_reflectivity_norm.npy", R_alt); save_npy(f"{il_tag}_s641_reconstructed_seismic_fitted_gain.npy", rec_alt); save_npy(f"{il_tag}_s641_residual_seismic.npy", res_alt)
np.savez_compressed(OUT / f"{il_tag}_original_seismic.npz", seismic_4ms_raw=sec_4ms, times_4ms_ms=times_4ms, seismic_2ms_raw=sec_2ms, seismic_2ms_norm=f3_norm, times_2ms_ms=times_2ms,
                    crosslines=xl_axis, valid_trace_mask=valid_trace_mask, inline=CFG.target_inline, survey_scale=SURVEY_SCALE)
cmp_arrays = dict(original_norm=f3_norm, predicted_reflectivity_norm=pred_norm, reconstructed_seismic=reconstructed_seismic, residual=residual_seismic, wavelet_2ms=W2, wavelet_lags_ms=T_W2,
                  times_2ms_ms=times_2ms, crosslines=xl_axis, fitted_gain=g_fit, g_train=G_TRAIN["stage4"], pred_flip_norm=pred_flip)
np.savez_compressed(OUT / f"{il_tag}_comparison_stage4.npz", **cmp_arrays)
QCT.to_csv(OUT / "qc_metrics.csv", index=False); WEDGE.to_csv(OUT / "thin_bed_wedge_results.csv", index=False); T13.to_csv(OUT / "spectral_summary.csv"); WSENS.to_csv(OUT / "wavelet_sensitivity.csv", index=False)
if len(PAIRS_DF): PAIRS_DF.to_csv(OUT / "well_thin_bed_pairs_exploratory.csv", index=False)
print({k: v for k, v in saved.items()})
'''))

# =====================================================================================================
# SECTION 18
# =====================================================================================================
C.append(md(r"""## Section 18 - Final scientific interpretation (automatic)

The conclusion category is computed from the pre-declared rule in Section 1. The text below reports what was processed and what is *not* established."""))
C.append(code(r'''
def classify(key):
    sp = QC_BY_KEY[key]["sparsity"]; ratio = min(sp["frac_pos"], sp["frac_neg"]) / max(sp["frac_pos"], sp["frac_neg"], 1e-12)
    corr = QC_BY_KEY[key]["fit"]["corr_global"]; a_ok = ratio >= 0.5; b_ok = corr >= 0.5
    calibrated = False                                                      # no wavelet passes the audited calibration gate (Section 8)
    gate_pass_wells = [w for w, r in WELL_RESULTS.items() if str(r["audited_gate"]).startswith("CALIBRATED") or str(r["audited_gate"]).startswith("CANDIDATE")]
    if a_ok and b_ok and calibrated and gate_pass_wells: cat = "Validated resolution enhancement (would still need wedge evidence)"
    elif a_ok and b_ok: cat = "Physically consistent reconstruction with pending independent resolution validation"
    else: cat = "Exploratory reconstruction only"
    return cat, dict(both_polarities_ratio=ratio, polarity_ok=a_ok, recon_corr=corr, corr_ok=b_ok, calibrated_wavelet=calibrated, wells_passing_gate=gate_pass_wells)
CONCL = {k: classify(k) for k in MODELS}
def wedge_line(key):
    d = WEDGE[(WEDGE.checkpoint == key) & (WEDGE.wavelet == "F3 provisional statistical") & (WEDGE.pair.str.startswith("(+,-)"))].set_index("representation")["T_res80_ms"]
    d2 = WEDGE[(WEDGE.checkpoint == key) & (WEDGE.wavelet == "F3 provisional statistical") & (WEDGE.pair.str.startswith("(-,+)"))].set_index("representation")["T_res80_ms"]
    return f"T_res80 (ms) seismic/R_pred/recon  (+,-): {d.get('seismic (noisy input)'):.0f}/{d.get('predicted R'):.0f}/{d.get('reconstruction R*W'):.0f}   (-,+): {d2.get('seismic (noisy input)'):.0f}/{d2.get('predicted R'):.0f}/{d2.get('reconstruction R*W'):.0f}  (nan = never sustained)"
L = ["=" * 100, "FINAL INTERPRETATION - F3 BEFORE/AFTER RECONSTRUCTION (all numbers computed in this run)", "=" * 100,
     f"1. Processed: F3 IL {CFG.target_inline} ({sec_4ms.shape[0]}x{sec_4ms.shape[1]} at 4 ms -> {NT}x{NX} at 2 ms), one global survey scale {SURVEY_SCALE:.0f}; Stage 4 zero-shot, 128x128 tiles, stride 64, Hann taper.",
     f"2. Checkpoint (baseline): {INFO['stage4']['checkpoint']}  sha256 {INFO['stage4']['sha256'][:16]}...; comparison: " + (f"{INFO['s641']['checkpoint']} sha256 {INFO['s641']['sha256'][:16]}..." if HAVE_ALT else "none"),
     f"3. Wavelet: {W_SOURCE}.", f"   Status: {W_STATUS}.",
     f"4. Reconstruction = R_pred * W (+ global fitted gain): it is a band-limited forward model of the prediction, NOT an enhanced seismic section.",
     f"5. Match with the data (in-sample, fitted global gain): Stage 4 corr = {QC_BY_KEY['stage4']['fit']['corr_global']:.3f}, trace-median corr = {QC_BY_KEY['stage4']['fit']['corr_trace_median']:.3f}, "
     f"residual energy = {QC_BY_KEY['stage4']['fit']['residual_energy_fraction']:.1%}" + (f"; 6.4.1 corr = {QC_BY_KEY['s641']['fit']['corr_global']:.3f}, residual energy = {QC_BY_KEY['s641']['fit']['residual_energy_fraction']:.1%}" if HAVE_ALT else "") + ".",
     f"6. Polarity: Stage 4 predicts {QC_BY_KEY['stage4']['sparsity']['frac_pos']:.1%} positive vs {QC_BY_KEY['stage4']['sparsity']['frac_neg']:.1%} negative samples (>|0.01|): negative reflectors are suppressed. F3 polarity is only provisionally reversed at F02-1 "
     f"(r00 = {POLARITY_EVIDENCE.get('F02-1', {}).get('r00', float('nan')):+.2f}, p = {POLARITY_EVIDENCE.get('F02-1', {}).get('p00', float('nan')):.3f}); the other three wells are inconclusive. => polarity issues REMAIN.",
     f"7. Thin beds (synthetic wedge, provisional wavelet): Stage 4: {wedge_line('stage4')}" + (f"\n                                  6.4.1:   {wedge_line('s641')}" if HAVE_ALT else "") +
     "\n   F3 itself has no thin-bed ground truth; the well-pair analysis is exploratory. NO improvement in thin-bed resolution on F3 is demonstrated.",
     "7b. Independent well check (F02-1 has caliper QC; others unknown), predicted-reflectivity event hit rate (+/-8 ms) vs chance p95 [p-value]:\n" +
     "\n".join(f"      {k}: " + ", ".join(f"{w} {r[f'{k}: event hit rate (+/-8 ms)']:.2f} vs {r[f'{k}: hit rate chance p95']:.2f} [p={r[f'{k}: hit rate p-value vs chance']:.2f}]" for w, r in WELL_RESULTS.items()) for k in MODELS) +
     "\n      corr(R_pred*W, R_well*W) in the seismic band (signed): " + "; ".join(f"{k}: " + ", ".join(f"{w} {r[f'{k}: corr(R_pred*W, R_well*W) [seismic band, signed]']:+.2f}" for w, r in WELL_RESULTS.items()) for k in MODELS) +
     "\n      (the high corr(R_pred*W, observed) at the wells is in-sample data consistency, not validation)",
     "8. Still missing: a calibrated (well-tied) wavelet and polarity; wells passing the calibration gate (checkshot provenance, calipers at F03-2/F03-4/F06-1, F03-4 datum); independent blind-well validation of reflectivity;",
     "   F3-like synthetic training data (bandwidth, noise, attenuation); validation of any high-frequency content (> 80 Hz, > 125 Hz) against wells.",
     "9. Publication readiness: NOT ready. Evidence supports a technical baseline and a data-consistency diagnostic only.", "-" * 100]
for k, (cat, d) in CONCL.items(): L.append(f"CONCLUSION [{INFO[k]['label']}]: {cat}   {({a: (round(b, 3) if isinstance(b, float) else b) for a, b in d.items()})}")
L.append("=" * 100); REPORT_TEXT = "\n".join(L); print(REPORT_TEXT)
(OUT / "final_interpretation.txt").write_text(REPORT_TEXT, encoding="utf-8")

metadata = dict(
    created=dt.datetime.now().isoformat(timespec="seconds"), notebook="notebooks/unet-on-f3/F3_Before_After_Seismic_Reconstruction_and_Validation.ipynb", environment=ENV_INFO, seed=SEED,
    inline=CFG.target_inline, crossline_range=[int(xl_axis[0]), int(xl_axis[-1])], segy=segy_info, sampling=dict(original_dt_ms=4.0, model_dt_ms=2.0, method=f"scipy.signal.resample_poly(up=2, down=1, padtype={CFG.resample_padtype!r})",
                                                                   rel_even_l2_diff=rel_even_l2, power_fraction_above_125hz=frac_power_above_125, nyquist_original_hz=125.0),
    normalization=dict(rule="x_norm = clip(S_2ms / survey_scale, -3, 3); one global constant; no per-trace/per-patch normalization", survey_scale=SURVEY_SCALE, stage3_input_scale=s3_input_scale, stage3_target_scale=s3_target_scale),
    checkpoints=INFO, inference=dict(asdict(CFG), n_tiles=n_tiles, weight_map_min=float(weight_map.min()), weight_map_max=float(weight_map.max()), seam_rmse=float(np.sqrt(np.mean(seam_diff ** 2))),
                                     baseline_reproduction_max_abs_diff=globals().get("BASELINE_REPRO_MAXDIFF")),
    wavelet=dict(source=W_SOURCE, calibration_status=W_STATUS, calibrated=False, metrics_2ms=WM2, candidates_found=list(CAND), polarity_evidence=POLARITY_EVIDENCE,
                 note="no calibrated well-tied wavelet exists; phase assumed zero; sign not established"),
    gains=dict(stage4_fitted_global=g_fit, stage4_G_train=G_TRAIN["stage4"], note="fitted gain is a display/fit gain, not a validated physical calibration"),
    qc_by_checkpoint={k: dict(fit=v["fit"], fixed=v["fixed"], sparsity=v["sparsity"], consistency=v["consistency"]) for k, v in QC_BY_KEY.items()},
    conclusions={k: dict(category=c, criteria=d) for k, (c, d) in CONCL.items()}, files=dict(arrays=saved, figures=FIG_LOG), optional_inputs_missing=OPTIONAL_MISSING,
    wells_status=WELL_STATUS, lateral_continuity=LAT)
(OUT / "reconstruction_metadata.json").write_text(json.dumps(to_py(metadata), indent=2), encoding="utf-8")
print("\nSaved under", OUT)
for p in sorted(OUT.rglob("*")):
    if p.is_file(): print(f"  {str(p.relative_to(OUT)):62s} {p.stat().st_size / 1024:9.1f} KB")
'''))

nb = new_notebook(cells=C)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, OUT_NB); print("written", OUT_NB)
if "--execute" in sys.argv:
    from nbclient import NotebookClient
    client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(OUT_NB.parent)}})
    client.execute(); nbf.write(nb, OUT_NB); print("executed ->", OUT_NB)
