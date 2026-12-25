"""Builds (and optionally executes) notebooks/unet-on-f3/F3_Field_Inference_Baseline_QC_v2.ipynb (Phase 3)."""
import sys
from pathlib import Path
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell as md, new_code_cell as code

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "unet-on-f3" / "F3_Field_Inference_Baseline_QC_v2.ipynb"
cells = []

cells.append(md("""# F3 field inference - baseline QC v2 (configurable checkpoints)

Derived from `F3_Pretrained_UNet_Field_Inference_and_Baseline_QC.ipynb` (kept unchanged). Reuses its verified steps (SEG-Y geometry check, 4 ms -> 2 ms `resample_poly`, single global survey amplitude scale, 128x128 tiling with Hann taper) and implements the Phase 3 requirements.

**What this notebook is:** a zero-shot application of synthetic-trained U-Nets to F3 post-stack inlines, with QC. **What it is not:** calibrated reflectivity, resolution enhancement, or geological validation. No well tie is calibrated (see `docs/well_tie/validation_report.md`); F3 polarity at F02-1 is only provisionally "reversed".

**Units.** Predictions are in *normalized reflectivity units* (reflectivity / the checkpoint's own training target scale). Multiplying by that scale (0.0521 for the 6.4.1 dataset, 0.0605 for the old Stage 3 dataset) gives a *checkpoint-specific synthetic scale*, not an F3 physical reflectivity.

**Corrections to the original notebook's markdown.** (i) The normalized F3 inline std is **0.258** (table value), not 0.264. (ii) Outputs of the original go to `notebooks/unet-on-f3/field_inference/`, not `notebooks/outputs/field_inference/`; this notebook writes to `notebooks/unet-on-f3/field_inference_v2/` and overwrites nothing.

**Fixed rules.** One global survey constant for F3 (no per-patch/per-trace normalization); no F3 data used for training or tuning; blending default unchanged (stride 64, Hann floor 0.05) until the tile-boundary comparison is reviewed; architecture unchanged."""))

cells.append(code('''
import os, json, hashlib, platform, time
from pathlib import Path
import numpy as np, pandas as pd, scipy, torch, torch.nn as nn, segyio
from scipy.signal import resample_poly, fftconvolve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display

def find_root(p=Path.cwd().resolve()):
    for q in [p, *p.parents]:
        if (q / "pyproject.toml").exists() and (q / "seisres").is_dir(): return q
    raise FileNotFoundError("project root not found")
ROOT = find_root(); SEED = 42; torch.manual_seed(SEED); np.random.seed(SEED); torch.use_deterministic_algorithms(True, warn_only=True)
OUTD = ROOT / "notebooks/unet-on-f3/field_inference_v2"; (OUTD / "figures").mkdir(parents=True, exist_ok=True)
def resolve_segy():
    cands = [Path(os.environ["F3_SEGY_PATH"])] if os.environ.get("F3_SEGY_PATH") else []
    cands += [Path("/media/ashraf/𝓐𝓢𝓗𝓡𝓐𝓕1/Seismic-data/F3_Demo_2023/Rawdata/Seismic_data.sgy"), ROOT / "data/f3/raw/Seismic_data.sgy"]
    for c in cands:
        if c.exists() and c.suffix == ".sgy": return c
    raise FileNotFoundError(cands)
SEGY = resolve_segy(); print("SEG-Y:", SEGY, "| size bytes", SEGY.stat().st_size)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

# ---- checkpoint registry (configurable) --------------------------------------------------
S3 = ROOT / "notebooks/outputs/stage3"; S641 = ROOT / "notebooks/outputs/stage6_4_1/corrected_dataset"
REGISTRY = {
 "old Stage 4 (reference, collapsed)": dict(path=ROOT / "notebooks/outputs/stage4/unet_synthetic_best.pt", norm_json=S3 / "normalization.json",
        train_npz=S3 / "patches/train_patches.npz", test_pred=ROOT / "notebooks/outputs/stage4/test_predictions.npz", slug="old_stage4", unit="stage3scale", f3_exposure="none found (trained on Stage 3 synthetics; no SEG-Y use in training notebook)"),
 "6.4.1 (40 ep)": dict(path=ROOT / "notebooks/outputs/stage4_upgraded/unet_stage6_4_1_best.pt", norm_json=S641 / "normalization.json",
        train_npz=S641 / "train_patches.npz", test_pred=ROOT / "notebooks/outputs/stage4_upgraded/ordinary_test_predictions.npz", slug="s641_40ep", unit="s641scale", f3_exposure="none found (6.4.1 synthetics only)"),
 "4B best_signed": dict(path=ROOT / "notebooks/outputs/stage4b/unet_4b_best_signed.pt", norm_json=S641 / "normalization.json",
        train_npz=S641 / "train_patches.npz", test_pred=None, slug="s4b_best_signed", unit="s641scale", f3_exposure="none found (6.4.1 synthetics only; resumed from the 40-epoch checkpoint)"),
}
PRIMARY = [k for k in ("6.4.1 (40 ep)", "4B best_signed") if REGISTRY[k]["path"].exists()]
REGISTRY = {k: v for k, v in REGISTRY.items() if v["path"].exists()}
def get_scales(n):   # robust to both key spellings
    def pick(prefix):
        for k in (f"{prefix}_scale_train_abs_p99_5", f"{prefix}_scale_train_abs_percentile_99_5"):
            if k in n: return float(n[k])
        raise KeyError(f"no {prefix} scale key in {list(n)}")
    return pick("input"), pick("target")
'''))

cells.append(code('''
def group_count(c):
    for g in [8, 4, 2, 1]:
        if c % g == 0: return g
    return 1
class ConvBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(group_count(o), o), nn.ReLU(inplace=True), nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(group_count(o), o), nn.ReLU(inplace=True))
    def forward(self, x): return self.block(x)
class UNetSmall(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base=16):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base); self.enc2 = ConvBlock(base, base * 2); self.enc3 = ConvBlock(base * 2, base * 4); self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base * 4, base * 8); self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2); self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2); self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2); self.dec1 = ConvBlock(base * 2, base); self.out = nn.Conv2d(base, out_channels, 1)
    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1)); e3 = self.enc3(self.pool(e2)); b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], 1)); d2 = self.dec2(torch.cat([self.up2(d3), e2], 1)); d1 = self.dec1(torch.cat([self.up1(d2), e1], 1)); return self.out(d1)
MODELS, INFO = {}, {}
for name, r in REGISTRY.items():
    c = torch.load(r["path"], map_location="cpu", weights_only=False); m = UNetSmall(base=int(c["base_channels"])); m.load_state_dict(c["model_state_dict"], strict=True); MODELS[name] = m.eval()
    ck_in, ck_tg = get_scales(c["normalization"]); dj = json.load(open(r["norm_json"])); ds_in, ds_tg = get_scales(dj)
    INFO[name] = dict(ckpt_sha256=sha(r["path"]), ckpt_input_scale=ck_in, ckpt_target_scale=ck_tg, dataset_norm_json=str(r["norm_json"].relative_to(ROOT)), dataset_input_scale=ds_in, dataset_target_scale=ds_tg,
                      scales_match_checkpoint_vs_dataset_json=bool(np.isclose(ck_in, ds_in) and np.isclose(ck_tg, ds_tg)), f3_exposure=r["f3_exposure"], unit_name=r["unit"], clip=[-3.0, 3.0])
display(pd.DataFrame(INFO).T[["ckpt_input_scale", "ckpt_target_scale", "dataset_input_scale", "dataset_target_scale", "scales_match_checkpoint_vs_dataset_json", "unit_name", "f3_exposure"]])
assert all(v["scales_match_checkpoint_vs_dataset_json"] for v in INFO.values()), "checkpoint normalization differs from the normalization.json of its own dataset"
@torch.no_grad()
def predict(model, x, bs=16):
    return np.concatenate([model(torch.from_numpy(x[i:i + bs, None].astype(np.float32)))[:, 0].numpy() for i in range(0, len(x), bs)])
'''))

cells.append(md("## SEG-Y geometry, survey-level amplitude scale and inline completeness (3.6 first step)"))
cells.append(code('''
f = segyio.open(str(SEGY), "r", ignore_geometry=True)
n_traces, ns = f.tracecount, len(f.samples); dt_ms_hdr = f.bin[segyio.BinField.Interval] / 1000.0; times4 = np.asarray(f.samples, dtype=float)
IL = f.attributes(segyio.TraceField.INLINE_3D)[:].astype(int); XL = f.attributes(segyio.TraceField.CROSSLINE_3D)[:].astype(int)
GEOM = dict(traces=int(n_traces), samples=int(ns), dt_ms=float(dt_ms_hdr), t0_ms=float(times4[0]), t_end_ms=float(times4[-1]), format=int(f.bin[segyio.BinField.Format]),
            inline_range=[int(IL.min()), int(IL.max())], xl_range=[int(XL.min()), int(XL.max())], unique_inlines=int(len(np.unique(IL))), unique_xl=int(len(np.unique(XL))))
print(GEOM); assert (n_traces, ns, dt_ms_hdr) == (600515, 462, 4.0), "header does not match the documented F3 file"
lut = {(int(i), int(x)): t for t, (i, x) in enumerate(zip(IL, XL))}; assert len(lut) == n_traces
CAND = [244, 362, 442]; comp = []
for il in CAND:
    xs = np.sort(XL[IL == il]); comp.append(dict(inline=il, n_traces=len(xs), xl_min=int(xs.min()), xl_max=int(xs.max()), complete_300_1250=bool(len(xs) == 951 and xs.min() == 300 and xs.max() == 1250 and (np.diff(xs) == 1).all())))
COMP = pd.DataFrame(comp); display(COMP)
# global survey scale: deterministic 1% strided sample, P99.5 of |amplitude| (identical rule to the original notebook)
idx = np.arange(0, n_traces, 100); samp = np.stack([np.asarray(f.trace[int(i)], dtype=np.float32) for i in idx])
SURVEY_SCALE = float(np.percentile(np.abs(samp), 99.5)); print("survey P99.5(|S|) = %.3f from %d traces" % (SURVEY_SCALE, len(idx)))
'''))

cells.append(code('''
INL = {}
def load_inline(il):
    xs = np.sort(XL[IL == il]); xl_axis = np.arange(xs.min(), xs.max() + 1); sec = np.zeros((ns, len(xl_axis)), np.float32); valid = np.zeros(len(xl_axis), bool)
    for j, x in enumerate(xl_axis):
        t = lut.get((il, int(x)))
        if t is not None: sec[:, j] = np.asarray(f.trace[t], dtype=np.float32); valid[j] = True
    s2 = resample_poly(sec.astype(np.float64), 2, 1, axis=0, padtype="line")[:2 * ns - 1].astype(np.float32)   # 923 samples, 4.0..1848 ms
    s2[:, ~valid] = 0.0                                            # missing traces: explicit zeros + mask, never interpolated
    norm = np.clip(s2 / SURVEY_SCALE, -3, 3).astype(np.float32)
    return dict(xl=xl_axis, valid=valid, raw4=sec, raw2=s2, norm=norm, t2=times4[0] + np.arange(s2.shape[0]) * 2.0)
for il in [r.inline for r in COMP.itertuples() if r.complete_300_1250]: INL[il] = load_inline(il)
USE_INLINES = sorted(INL); print("complete inlines processed:", USE_INLINES, "| missing traces per inline:", {il: int((~INL[il]["valid"]).sum()) for il in USE_INLINES})
stored = np.load(ROOT / "notebooks/unet-on-f3/field_inference/f3_il362_seismic.npz")
print("IL362 vs original notebook's stored array: max|raw2 diff| = %.3e, max|norm diff| = %.3e (file used here: %s)" % (np.abs(INL[362]["raw2"] - stored["seismic_2ms_raw"]).max(), np.abs(INL[362]["norm"] - stored["seismic_2ms_norm"]).max(), SEGY.name))
n362 = INL[362]["norm"][:, INL[362]["valid"]]; print("IL362 normalized std = %.4f" % n362.std())
'''))

cells.append(md("## 3.1 Input distribution: F3 (single global scale) vs the training input of each checkpoint's own dataset"))
cells.append(code('''
def stats(a): a = np.asarray(a, np.float64).ravel(); return dict(std=a.std(), p1=np.percentile(a, 1), p99=np.percentile(a, 99), abs_p99_5=np.percentile(np.abs(a), 99.5), frac_clipped=float((np.abs(a) >= 3 - 1e-6).mean()))
rows = []; DSET = {}
for name, r in REGISTRY.items():
    z = np.load(r["train_npz"]); key = "seismic"; tr = z[key]; DSET[name] = tr
    rows.append(dict(checkpoint=name, dataset=str(r["train_npz"].relative_to(ROOT)), **{"train_" + k: v for k, v in stats(tr).items()}, **{"f3il362_" + k: v for k, v in stats(n362).items()}))
T31 = pd.DataFrame(rows).set_index("checkpoint"); display(T31.round(4)); T31.to_csv(OUTD / "input_distribution_vs_train.csv")
fig, ax = plt.subplots(1, len(DSET), figsize=(6 * len(DSET), 4)); ax = np.atleast_1d(ax); bins = np.linspace(-2.5, 2.5, 100)
for a, (name, tr) in zip(ax, DSET.items()):
    a.hist(tr.ravel()[::17], bins=bins, density=True, log=True, alpha=.5, label="train input of this checkpoint's dataset"); a.hist(n362.ravel()[::5], bins=bins, density=True, log=True, alpha=.5, label="F3 IL362 (global scale)")
    a.set(title=name, xlabel="normalized amplitude"); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUTD / "figures/v2_input_distribution.png", dpi=120); plt.close(fig)
'''))

cells.append(md("## Tiled inference engine and blending variants"))
cells.append(code('''
P_, FLOOR = 128, 0.05
def origins(n, s, p=P_):
    o = list(range(0, n - p + 1, s)); 
    if o[-1] != n - p: o.append(n - p)
    return o
@torch.no_grad()
def tile_preds(model, sec, stride):
    to, xo = origins(sec.shape[0], stride), origins(sec.shape[1], stride); co = [(a, b) for a in to for b in xo]
    return predict(model, np.stack([sec[a:a + P_, b:b + P_] for a, b in co])), co
def blend(preds, co, shape, mode):
    if mode == "uniform": w = np.ones((P_, P_))
    elif mode == "hann": w1 = np.maximum(np.hanning(P_), FLOOR); w = np.outer(w1, w1)
    elif mode == "central":                                          # keep central 64x64; border samples fall back to the nearest tile via a tiny weight
        w = np.full((P_, P_), 1e-6); w[32:96, 32:96] = 1.0
    acc = np.zeros(shape); ws = np.zeros(shape)
    for p, (a, b) in zip(preds, co): acc[a:a + P_, b:b + P_] += p * w; ws[a:a + P_, b:b + P_] += w
    assert (ws > 0).all(); return (acc / ws).astype(np.float32)
def infer(name, il, sign=1, stride=64, mode="hann"):
    sec = sign * INL[il]["norm"]; p, co = tile_preds(MODELS[name], sec, stride); out = blend(p, co, sec.shape, mode); out[:, ~INL[il]["valid"]] = np.nan; return out
t0 = time.time(); PRED = {}
for name in MODELS:
    for il in (USE_INLINES if name in PRIMARY else [362]):
        for sign in (1, -1): PRED[(name, il, sign)] = infer(name, il, sign)
print("default-blend predictions computed in %.0f s" % (time.time() - t0))
'''))

cells.append(md("## 3.2 Checkpoint comparison on F3 IL362 with x and -x\n`antisymmetry_corr` = corr(pred(-x), -pred(x)). It measures sign-consistency of the network, **not** F3 polarity."))
cells.append(code('''
def summ(p, q):
    v = ~np.isnan(p); a, b = p[v], q[v]
    return dict(frac_pos=float((a > .01).mean()), frac_neg=float((a < -.01).mean()), min=float(a.min()), max=float(a.max()), std=float(a.std()),
                frac_pos_negx=float((b > .01).mean()), frac_neg_negx=float((b < -.01).mean()), antisymmetry_corr=float(np.corrcoef(b, -a)[0, 1]))
rows = []
for name in MODELS:
    d = summ(PRED[(name, 362, 1)], PRED[(name, 362, -1)]); rows.append(dict(checkpoint=name, unit="normalized reflectivity", f3_exposure=INFO[name]["f3_exposure"], **d))
T32 = pd.DataFrame(rows).set_index("checkpoint"); display(T32.round(4)); T32.to_csv(OUTD / "checkpoint_comparison_il362.csv")
'''))

cells.append(md("## 3.3 Spectral QC: true power spectra vs amplitude-spectrum shares, against the synthetic truth (tests H4)\nBands at 2 ms sampling (Nyquist 250 Hz): <= 80, 80-125, > 125 Hz. Segments are 128-sample Hann windows (50 % overlap along time for F3; 128-sample patch columns for synthetics), so all spectra are computed identically. **Energy above 125 Hz is not recovered resolution**: the F3 input has none above its 4 ms Nyquist (125 Hz) by construction, and a sparse spike series is broadband by itself."))
cells.append(code('''
FS = 500.0; FR = np.fft.rfftfreq(128, 1 / FS); BANDS = {"le_80": FR <= 80, "80_125": (FR > 80) & (FR <= 125), "gt_125": FR > 125}
def spec_from_frames(fr):                         # fr: (nframes, 128)
    fr = fr - fr.mean(1, keepdims=True); F = np.fft.rfft(fr * np.hanning(128), axis=1); pw = (np.abs(F) ** 2).mean(0); am = np.abs(F).mean(0)
    return pw, am
def frames_from_section(sec, t0=60, t1=900):      # sec: (time, traces), NaN traces dropped
    s = sec[t0:t1][:, ~np.isnan(sec[0])]; w = np.lib.stride_tricks.sliding_window_view(s, 128, axis=0)[::64]; return w.transpose(0, 1, 2).reshape(-1, 128)
def frames_from_patches(p): return p.transpose(0, 2, 1).reshape(-1, 128)
def shares(pw, am):
    return {**{f"power_share_{k}": float(pw[m].sum() / pw.sum()) for k, m in BANDS.items()}, **{f"amplitude_spectrum_share_{k}": float(am[m].sum() / am.sum()) for k, m in BANDS.items()}}
SPEC = {}; rows = []
f3in = INL[362]["norm"].copy(); f3in[:, ~INL[362]["valid"]] = np.nan; SPEC["F3 input (normalized, 2 ms resampled)"] = spec_from_frames(frames_from_section(f3in))
for name in MODELS:
    r = REGISTRY[name]
    if r["test_pred"] is not None:
        z = np.load(r["test_pred"]); true = z["true_reflectivity"]; prd = z["predicted_reflectivity"]
    else:
        sp = ROOT / "notebooks/outputs/stage4_upgraded/ordinary_test_predictions.npz"; z = np.load(sp); true = z["true_reflectivity"]; prd = predict(MODELS[name], z["seismic"])
    SPEC[f"synthetic TRUE reflectivity [{name} dataset]"] = spec_from_frames(frames_from_patches(true)); SPEC[f"synthetic PREDICTED [{name}]"] = spec_from_frames(frames_from_patches(prd))
    SPEC[f"F3 IL362 PREDICTED [{name}]"] = spec_from_frames(frames_from_section(PRED[(name, 362, 1)]))
for k, (pw, am) in SPEC.items(): rows.append(dict(spectrum=k, **shares(pw, am)))
T33 = pd.DataFrame(rows).set_index("spectrum"); pd.set_option("display.width", 250); display(T33.round(4)); T33.to_csv(OUTD / "spectral_shares.csv")
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
for k, (pw, am) in SPEC.items():
    ax[0].semilogy(FR, pw / pw.sum(), label=k, lw=1); ax[1].semilogy(FR, am / am.sum(), label=k, lw=1)
for a, t in zip(ax, ["Power spectrum (mean |FFT|^2), normalized to unit sum", "Amplitude spectrum (mean |FFT|), normalized to unit sum"]): a.axvline(125, color="k", ls=":"); a.set(title=t, xlabel="Hz")
ax[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(OUTD / "figures/v2_spectral_qc.png", dpi=120); plt.close(fig)
'''))

cells.append(md("## 3.4 Tile-boundary QC (IL362)\nVariants: stride 64 / 32 x {Hann (floor 0.05), uniform, central 64x64 crop}. Reference = stride-32 central-crop. **The default (stride 64, Hann) is not changed here.**"))
cells.append(code('''
TB, MAPS = [], {}
for name in PRIMARY:
    sec = INL[362]["norm"]; tp = {s: tile_preds(MODELS[name], sec, s) for s in (64, 32)}
    var = {(s, m): blend(tp[s][0], tp[s][1], sec.shape, m) for s in (64, 32) for m in ("hann", "uniform", "central")}
    ref = var[(32, "central")]; vm = INL[362]["valid"]
    for (s, m), v in var.items():
        d = (v - ref)[:, vm]; TB.append(dict(checkpoint=name, stride=s, blend=m, rmse_vs_ref=float(np.sqrt((d ** 2).mean())), max_abs_diff=float(np.abs(d).max()), pred_std=float(v[:, vm].std())))
    MAPS[name] = (var[(64, "hann")] - ref, ref)
T34 = pd.DataFrame(TB); display(T34.round(5)); T34.to_csv(OUTD / "tile_boundary_variants_il362.csv", index=False)
fig, ax = plt.subplots(len(MAPS), 2, figsize=(15, 4.2 * len(MAPS)), squeeze=False)
for r_, (name, (dm, ref)) in enumerate(MAPS.items()):
    lim = np.percentile(np.abs(ref[:, INL[362]["valid"]]), 99.5); l2 = max(np.percentile(np.abs(dm), 99.5), 1e-4)
    ax[r_, 0].imshow(ref, aspect="auto", cmap="seismic", vmin=-lim, vmax=lim); ax[r_, 0].set_title(f"{name}: stride-32 central-crop reference")
    im = ax[r_, 1].imshow(dm, aspect="auto", cmap="RdBu_r", vmin=-l2, vmax=l2); ax[r_, 1].set_title("default (stride 64, Hann) minus reference (clip = p99.5)"); fig.colorbar(im, ax=ax[r_, 1])
fig.tight_layout(); fig.savefig(OUTD / "figures/v2_tile_boundary_difference_il362.png", dpi=110); plt.close(fig)
'''))

cells.append(md("## 3.5 Positive / negative reflectivity maps (IL362, default blend) and ordinary figures"))
cells.append(code('''
fig, ax = plt.subplots(len(MODELS), 3, figsize=(20, 4.3 * len(MODELS)), squeeze=False); ext = [300, 1250, INL[362]["t2"][-1], INL[362]["t2"][0]]
for r_, name in enumerate(MODELS):
    R = np.nan_to_num(PRED[(name, 362, 1)]); lim = max(np.percentile(np.abs(R), 99.5), 1e-3)
    ax[r_, 0].imshow(R, aspect="auto", cmap="seismic", vmin=-lim, vmax=lim, extent=ext); ax[r_, 0].set_title(f"{name}\\nR (norm. units)")
    ax[r_, 1].imshow(np.maximum(R, 0), aspect="auto", cmap="Reds", vmin=0, vmax=lim, extent=ext); ax[r_, 1].set_title("max(R, 0)")
    ax[r_, 2].imshow(np.maximum(-R, 0), aspect="auto", cmap="Blues", vmin=0, vmax=lim, extent=ext); ax[r_, 2].set_title("max(-R, 0)")
    for a in ax[r_]: a.axvline(336, color="k", ls="--", lw=.6); a.set_xlabel("crossline")
    ax[r_, 0].set_ylabel("TWT (ms)")
fig.tight_layout(); fig.savefig(OUTD / "figures/v2_pos_neg_maps_il362.png", dpi=90); plt.close(fig)
'''))

cells.append(md("## 3.6 Multi-inline validation (only inlines with complete crossline coverage; missing traces would be masked, never interpolated)"))
cells.append(code('''
WELLS = {(362, 336): "F02-1", (244, 387): "F06-1 (nearest trace)", (442, 1007): "F03-4 (nearest trace)"}
rows, sts = [], []
for name in PRIMARY:
    for il in USE_INLINES:
        p, q = PRED[(name, il, 1)], PRED[(name, il, -1)]; d = summ(p, q); rows.append(dict(checkpoint=name, inline=il, n_valid_traces=int(INL[il]["valid"].sum()), **d))
        v = INL[il]["valid"]; tr = pd.DataFrame(dict(inline=il, crossline=INL[il]["xl"], valid=v, frac_pos=(p > .01).mean(0), frac_neg=(p < -.01).mean(0), rms=np.sqrt(np.nanmean(p ** 2, 0)),
              abs_max=np.nanmax(np.abs(np.nan_to_num(p)), 0), input_rms=np.sqrt((INL[il]["norm"] ** 2).mean(0))))
        tr["well_trace"] = [WELLS.get((il, int(x)), "") for x in tr.crossline]; tr.to_csv(OUTD / f"f3_il{il}_{REGISTRY[name]['slug']}_per_trace_qc.csv", index=False)
        sts.append(dict(checkpoint=name, inline=il, frac_pos_p5=float(tr.frac_pos.quantile(.05)), frac_pos_p95=float(tr.frac_pos.quantile(.95)), frac_neg_p5=float(tr.frac_neg.quantile(.05)), frac_neg_p95=float(tr.frac_neg.quantile(.95))))
        lim = max(np.nanpercentile(np.abs(p), 99.5), 1e-3); fig, ax = plt.subplots(1, 2, figsize=(15, 4.4)); e = [INL[il]["xl"][0], INL[il]["xl"][-1], INL[il]["t2"][-1], INL[il]["t2"][0]]
        s = INL[il]["norm"]; ax[0].imshow(s, aspect="auto", cmap="gray", vmin=-1, vmax=1, extent=e); ax[0].set_title(f"IL{il} F3 input (global scale)"); ax[1].imshow(np.nan_to_num(p), aspect="auto", cmap="seismic", vmin=-lim, vmax=lim, extent=e); ax[1].set_title(f"{name} prediction (norm. units)")
        fig.tight_layout(); fig.savefig(OUTD / f"figures/v2_il{il}_{REGISTRY[name]['slug']}.png", dpi=90); plt.close(fig)
T36 = pd.DataFrame(rows).merge(pd.DataFrame(sts), on=["checkpoint", "inline"]); display(T36.round(4)); T36.to_csv(OUTD / "cross_inline_comparison.csv", index=False)
'''))

cells.append(md("## 3.7 Forward-model sensitivity experiment - *sensitivity, not validation*\n`S_rec = s * (W * R_pred)` with zero-phase Ricker wavelets (20/30/40 Hz at 2 ms, 81 samples), `s = +1 / -1` (polarity), amplitude fitted by **one non-negative least-squares scalar per section** (`a = max(0, <S_rec,S>/<S_rec,S_rec>)`; a signed scalar would make the polarities equivalent). Reported: relative residual L2 / L1 (`1.0` means no explanation), global and trace-wise (median) Pearson correlation, evaluated on valid traces and the non-muted time window. The wavelet is **not** calibrated from wells; a *laterally rolled prediction* (shift by 317 traces) is the control. No claim about geological accuracy follows."))
cells.append(code('''
def ricker(f0, dt=0.002, n=81):
    t = (np.arange(n) - n // 2) * dt; a = (np.pi * f0 * t) ** 2; return (1 - 2 * a) * np.exp(-a)
S = INL[362]["norm"]; vm = INL[362]["valid"]; rows_act = np.flatnonzero(np.abs(S[:, vm]).sum(1) > 0); Sa = S[rows_act][:, vm]
def fwd(R, f0): return fftconvolve(np.nan_to_num(R), ricker(f0)[:, None], mode="same", axes=0)
def evaluate(R, f0, sgn):
    Sr = sgn * fwd(R, f0)[rows_act][:, vm]; a = max(0.0, float((Sr * Sa).sum() / (Sr * Sr).sum())); res = Sa - a * Sr
    ca = Sa - Sa.mean(0); cb = Sr - Sr.mean(0); tc = (ca * cb).sum(0) / (np.linalg.norm(ca, axis=0) * np.linalg.norm(cb, axis=0) + 1e-12)
    return dict(amp_scalar=a, rel_resid_L2=float(np.linalg.norm(res) / np.linalg.norm(Sa)), rel_resid_L1=float(np.abs(res).mean() / np.abs(Sa).mean()),
                global_corr=float(np.corrcoef(Sa.ravel(), Sr.ravel())[0, 1]), tracewise_corr_median=float(np.median(tc)), tracewise_corr_p10=float(np.percentile(tc, 10)))
rows = []
for name in MODELS:
    R = PRED[(name, 362, 1)]; Rc = np.roll(R, 317, axis=1)
    for f0 in (20, 30, 40):
        for sgn, sl in ((1, "+W"), (-1, "-W")):
            rows.append(dict(checkpoint=name, wavelet_hz=f0, polarity=sl, prediction="actual", **evaluate(R, f0, sgn)))
            rows.append(dict(checkpoint=name, wavelet_hz=f0, polarity=sl, prediction="control: rolled 317 traces", **evaluate(Rc, f0, sgn)))
T37 = pd.DataFrame(rows); display(T37.round(4)); T37.to_csv(OUTD / "forward_sensitivity_il362.csv", index=False)
print("best tracewise corr (actual) per checkpoint:"); print(T37[T37.prediction == "actual"].groupby("checkpoint").apply(lambda d: d.loc[d.tracewise_corr_median.abs().idxmax(), ["wavelet_hz", "polarity", "tracewise_corr_median", "rel_resid_L2"]], include_groups=False).round(4))
'''))

cells.append(md("## 3.8 Saving predictions and provenance"))
cells.append(code('''
saved = []
for (name, il, sign), p in PRED.items():
    if sign != 1: continue
    sl = REGISTRY[name]["slug"]; tg = INFO[name]["ckpt_target_scale"]
    fn1 = OUTD / f"f3_il{il}_{sl}_pred_unit-normalized.npy"; fn2 = OUTD / f"f3_il{il}_{sl}_pred_unit-{REGISTRY[name]['unit']}.npy"
    np.save(fn1, p.astype(np.float32)); np.save(fn2, (p * tg).astype(np.float32)); saved += [fn1.name, fn2.name]
PROVJ = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), seed=SEED, env=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__, torch=torch.__version__, segyio=getattr(segyio, "__version__", "unknown")),
    segy=dict(path=str(SEGY), size_bytes=SEGY.stat().st_size, header_check=GEOM, note="header matches the documented F3 file; the file under data/f3/raw was used because the external drive is not mounted"),
    survey_scale_p99_5_abs=SURVEY_SCALE, normalization="x_norm = clip(S_2ms / survey_scale, -3, 3); one global constant; no per-patch/per-trace normalization",
    resampling="scipy.signal.resample_poly(up=2, down=1, padtype=line), first 923 samples (4..1848 ms)", blending_default=dict(stride=64, window="hann", floor=FLOOR), inlines_processed=USE_INLINES,
    inline_completeness=COMP.to_dict("records"), checkpoints={k: {kk: (vv if not isinstance(vv, Path) else str(vv)) for kk, vv in v.items()} for k, v in INFO.items()}, primary_checkpoints=PRIMARY,
    units="normalized reflectivity (divided by the checkpoint's training target scale); *_unit-<dataset>scale files are multiplied back by that scale and are NOT physical F3 reflectivity", files=saved)
json.dump(PROVJ, open(OUTD / "provenance_v2.json", "w"), indent=1, default=str); print("saved", len(saved), "prediction files; provenance_v2.json written to", OUTD)
'''))

nb = new_notebook(cells=cells); nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, OUT); print("written", OUT)
if "--execute" in sys.argv:
    from nbclient import NotebookClient
    c = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(OUT.parent)}}); c.execute(); nbf.write(nb, OUT); print("executed")
