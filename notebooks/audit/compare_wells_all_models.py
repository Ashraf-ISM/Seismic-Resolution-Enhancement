"""Independent well comparison for ALL checkpoints with identical, chance-corrected metrics.
 - well reflectivity: audited seisres.welltie pipeline (QC-good intervals only), placed on the 2 ms grid with band-limited resampling
 - comparison in the seismic band: corr( R_pred * W , R_well * W ) on scoreable samples, with a circular-shift null (>= 120 ms displacement)
 - event level (top-10 % events of each series, +/-8 ms): hit rate and sign agreement with the same null
 Wavelet W = provisional statistical zero-phase wavelet (NOT calibrated). Polarity unresolved -> signed correlations reported as they are.
Outputs: notebooks/outputs/f3_reconstruction/well_comparison_all_models/ (csv, json, png)."""
import os, sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, segyio
from scipy.signal import resample_poly, fftconvolve, find_peaks
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

def find_root(p=Path.cwd().resolve()):
    for q in [p, *p.parents]:
        if (q / "pyproject.toml").exists() and (q / "seisres").is_dir(): return q
ROOT = find_root(); sys.path.insert(0, str(ROOT)); N = ROOT / "notebooks/outputs"; OUT = N / "f3_reconstruction/well_comparison_all_models"; OUT.mkdir(parents=True, exist_ok=True)
SEGY = ROOT / "data/f3/raw/Seismic_data.sgy"; SEED = 42
from seisres.welltie import load_config, analyze_well, reflectivity as wrefl

def gc(c):
    for g in [8, 4, 2, 1]:
        if c % g == 0: return g
    return 1
class CB(nn.Module):
    def __init__(s, i, o):
        super().__init__(); s.block = nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(gc(o), o), nn.ReLU(True), nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(gc(o), o), nn.ReLU(True))
    def forward(s, x): return s.block(x)
class UNetSmall(nn.Module):
    def __init__(s, base=16):
        super().__init__(); s.enc1 = CB(1, base); s.enc2 = CB(base, base * 2); s.enc3 = CB(base * 2, base * 4); s.pool = nn.MaxPool2d(2); s.bottleneck = CB(base * 4, base * 8)
        s.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2); s.dec3 = CB(base * 8, base * 4); s.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2); s.dec2 = CB(base * 4, base * 2)
        s.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2); s.dec1 = CB(base * 2, base); s.out = nn.Conv2d(base, 1, 1)
    def forward(s, x):
        e1 = s.enc1(x); e2 = s.enc2(s.pool(e1)); e3 = s.enc3(s.pool(e2)); b = s.bottleneck(s.pool(e3))
        d3 = s.dec3(torch.cat([s.up3(b), e3], 1)); d2 = s.dec2(torch.cat([s.up2(d3), e2], 1)); d1 = s.dec1(torch.cat([s.up1(d2), e1], 1)); return s.out(d1)
def load(p):
    c = torch.load(p, map_location="cpu", weights_only=False); m = UNetSmall(int(c["base_channels"])); m.load_state_dict(c["model_state_dict"], strict=True); return m.eval()
def origins(n, p=128, s=64):
    o = list(range(0, n - p + 1, s)); o += [n - p] if o[-1] != n - p else []; return o
@torch.no_grad()
def tiled(m, sec, p=128, s=64, floor=0.05):
    to, xo = origins(sec.shape[0], p, s), origins(sec.shape[1], p, s); co = [(a, b) for a in to for b in xo]
    pr = np.concatenate([m(torch.from_numpy(np.stack([sec[a:a + p, b:b + p] for a, b in co[i:i + 16]])[:, None].astype(np.float32)))[:, 0].numpy() for i in range(0, len(co), 16)])
    w1 = np.maximum(np.hanning(p), floor); w = np.outer(w1, w1); acc = np.zeros(sec.shape); ws = np.zeros(sec.shape)
    for q, (a, b) in zip(pr, co): acc[a:a + p, b:b + p] += q * w; ws[a:a + p, b:b + p] += w
    return (acc / ws).astype(np.float32)

MODELS = {"Stage 4 (collapsed)": dict(p=N / "stage4/unet_synthetic_best.pt", norm="p995"), "6.4.1 (40 ep)": dict(p=N / "stage4_upgraded/unet_stage6_4_1_best.pt", norm="p995"),
          "4B best_signed": dict(p=N / "stage4b/unet_4b_best_signed.pt", norm="p995"), "4C (F3-like synthetic)": dict(p=N / "stage4c/unet_4c_best.pt", norm="rms")}
MODELS = {k: dict(v, m=load(v["p"])) for k, v in MODELS.items() if v["p"].exists()}; print("models:", list(MODELS))
W2 = np.load(N / "f3_reconstruction/il362_selected_wavelet_2ms.npy"); HALF = len(W2) // 2; SURVEY_SCALE = float(np.load(N / "f3_reconstruction/il362_original_seismic.npz")["survey_scale"])

with segyio.open(str(SEGY), "r", ignore_geometry=True) as f:
    ns = len(f.samples); times4 = np.asarray(f.samples, float); IL = f.attributes(segyio.TraceField.INLINE_3D)[:].astype(int); XL = f.attributes(segyio.TraceField.CROSSLINE_3D)[:].astype(int)
def inline(il):
    pos = np.flatnonzero(IL == il); xl = XL[pos]; o = np.argsort(xl); pos, xl = pos[o], xl[o]; axis = np.arange(xl.min(), xl.max() + 1); assert len(axis) == len(xl), f"inline {il} has gaps"
    sec = np.zeros((ns, len(axis)), np.float32)
    with segyio.open(str(SEGY), "r", ignore_geometry=True) as f:
        for p, c in zip(pos, xl - xl.min()): sec[:, c] = f.trace[int(p)]
    s2 = resample_poly(sec.astype(np.float64), 2, 1, axis=0, padtype="line")[:2 * ns - 1].astype(np.float32); return sec, s2, axis
times2 = times4[0] + np.arange(2 * ns - 1) * 2.0; NT = len(times2); INT = (np.arange(NT) >= HALF) & (np.arange(NT) < NT - HALF)
def model_input(kind, s2): return np.clip(s2 / SURVEY_SCALE, -3, 3).astype(np.float32) if kind == "p995" else np.clip(s2 / np.sqrt(np.mean(s2.astype(np.float64) ** 2)), -5, 5).astype(np.float32)
fwd = lambda r: fftconvolve(np.nan_to_num(r), W2, mode="same")
def corr(a, b): return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan
def events(x, valid, pct=90):
    a = np.abs(np.nan_to_num(x)) * valid; thr = np.percentile(a[valid], pct); return find_peaks(a, height=thr)[0]
def hit_stats(r_ref, r_pred, valid, tol=4):
    pr, pp = events(r_ref, valid), events(r_pred, valid)
    hits = [(i, pp[np.argmin(np.abs(pp - i))]) for i in pr if len(pp) and np.abs(pp - i).min() <= tol]
    return len(hits) / max(len(pr), 1), (float(np.mean([np.sign(r_ref[i]) == np.sign(r_pred[j]) for i, j in hits])) if hits else np.nan)

CFG = load_config(ROOT / "configs/well_tie_f3.yaml", root=ROOT); rng = np.random.default_rng(SEED); cache = {}; rows = []
for well in CFG.raw["wells"]:
    Rw = analyze_well(well, CFG, np.random.default_rng(SEED), lateral=False); il, xlw = int(Rw["seismic"]["inline"]), int(Rw["seismic"]["crossline"])
    if il not in cache: cache[il] = inline(il)
    sec4, s2, axis = cache[il]; col = int(np.flatnonzero(axis == xlw)[0]); assert np.abs(np.asarray(Rw["seismic"]["center"], float) - sec4[:, col]).max() < 1e-6
    rr = Rw["reflectivity"]; r2, v2, _ = wrefl.to_seismic_grid(rr["t_if_ms"], rr["rc"], rr["ok"], times2, CFG.reflectivity["coverage_min"], method="sinc"); r2 = np.nan_to_num(r2)
    Sw = fwd(r2); S_obs = s2[:, col] / SURVEY_SCALE
    scr = (fftconvolve((~v2).astype(float), (W2 ** 2)[::-1], mode="same") / (W2 ** 2).sum() <= 0.05) & INT & (np.abs(S_obs) > 0)
    for mname, md in MODELS.items():
        key = (il, md["norm"]); 
        if (mname, il) not in cache: cache[(mname, il)] = tiled(md["m"], model_input(md["norm"], s2))
        Rp = cache[(mname, il)][:, col]; Sp = fwd(Rp); c0 = corr(Sp[scr], Sw[scr]); nulls, hnull, snull = [], [], []
        h0, s0 = hit_stats(r2, Rp, v2)
        for sh in rng.integers(60, NT - 60, size=300):
            Rs = np.roll(Rp, int(sh)); nulls.append(corr(fwd(Rs)[scr], Sw[scr])); hh, ss_ = hit_stats(r2, Rs, v2); hnull.append(hh); snull.append(ss_)
        nulls, hnull = np.array(nulls), np.array(hnull)
        rows.append(dict(well=well, inline=il, model=mname, n_scoreable=int(scr.sum()), caliper_qc=bool(Rw["summary"]["logqc"]["caliper_available"]), corr_band=c0, corr_band_null_mean=float(np.nanmean(nulls)), corr_band_null_sd=float(np.nanstd(nulls)),
                         corr_band_p_two_sided=float((1 + (np.abs(nulls) >= abs(c0)).sum()) / (1 + len(nulls))), corr_in_sample_vs_observed=corr(Sp[scr], S_obs[scr]), hit_rate=h0, hit_rate_null_mean=float(hnull.mean()), hit_rate_null_p95=float(np.percentile(hnull, 95)),
                         hit_rate_p=float((1 + (hnull >= h0).sum()) / (1 + len(hnull))), sign_agreement_hits=s0, sign_agreement_null_mean=float(np.nanmean(snull)), audited_gate=str(Rw["verdict"])[:30], audited_polarity=str(Rw["polarity"])[:30]))
        print(f"{well:6s} {mname:24s} corr_band {c0:+.3f} (null {np.nanmean(nulls):+.3f} +/- {np.nanstd(nulls):.3f}, p={rows[-1]['corr_band_p_two_sided']:.3f}) | hit {h0:.2f} vs null p95 {rows[-1]['hit_rate_null_p95']:.2f} (p={rows[-1]['hit_rate_p']:.2f}) | in-sample {rows[-1]['corr_in_sample_vs_observed']:+.3f}", flush=True)
D = pd.DataFrame(rows); D.to_csv(OUT / "well_comparison_all_models.csv", index=False)
pool = D.groupby("model").agg(mean_corr_band=("corr_band", "mean"), min_corr_band=("corr_band", "min"), max_corr_band=("corr_band", "max"), n_wells_p_lt_0p05=("corr_band_p_two_sided", lambda s: int((s < .05).sum())), mean_hit_rate=("hit_rate", "mean"), mean_hit_null=("hit_rate_null_mean", "mean"), mean_in_sample_corr=("corr_in_sample_vs_observed", "mean"))
print("\nPOOLED over the 4 wells (all uncalibrated; only F02-1 has caliper QC):"); print(pool.round(3).to_string()); pool.to_csv(OUT / "pooled_by_model.csv")
fig, ax = plt.subplots(1, 2, figsize=(15, 4.5)); wells = list(D.well.unique()); wd = 0.8 / max(len(MODELS), 1)
for i, mname in enumerate(MODELS):
    d = D[D.model == mname].set_index("well").loc[wells]; x = np.arange(len(wells)) + i * wd
    ax[0].bar(x, d.corr_band, wd, label=mname, yerr=1.96 * d.corr_band_null_sd, capsize=2); ax[1].bar(x, d.hit_rate - d.hit_rate_null_mean, wd, label=mname)
for a, t in zip(ax, ["signed corr( R_pred*W , R_well*W ) per well; whiskers = 95 % range of the chance level", "event hit rate minus chance level"]): a.set_xticks(np.arange(len(wells)) + wd * (len(MODELS) - 1) / 2); a.set_xticklabels(wells); a.axhline(0, color="k", lw=.6); a.set_title(t, fontsize=9)
ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT / "well_comparison_all_models.png", dpi=130); json.dump(dict(pooled=pool.round(4).to_dict("index"), note="provisional wavelet, polarity unresolved, no well passes the calibration gate"), open(OUT / "summary.json", "w"), indent=1)
print("saved", OUT)
