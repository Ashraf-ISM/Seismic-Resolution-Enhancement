"""Diagnosis of the incomplete / odd-looking reconstructed section (Stage 4 baseline, F3 IL362).
Writes figures + CSV/JSON to notebooks/outputs/f3_reconstruction/diagnosis/ and prints a compact report."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.signal import fftconvolve, find_peaks
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

def find_root(p=Path.cwd().resolve()):
    for q in [p, *p.parents]:
        if (q / "pyproject.toml").exists() and (q / "seisres").is_dir(): return q
ROOT = find_root(); N = ROOT / "notebooks/outputs"; OUT = N / "f3_reconstruction/diagnosis"; OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(42)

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
def tiled(m, sec, p=128, s=64, floor=0.05, mode="hann"):
    to, xo = origins(sec.shape[0], p, s), origins(sec.shape[1], p, s); co = [(a, b) for a in to for b in xo]
    pr = np.concatenate([m(torch.from_numpy(np.stack([sec[a:a + p, b:b + p] for a, b in co[i:i + 16]])[:, None].astype(np.float32)))[:, 0].numpy() for i in range(0, len(co), 16)])
    w = np.outer(np.maximum(np.hanning(p), floor), np.maximum(np.hanning(p), floor)) if mode == "hann" else np.ones((p, p))
    acc = np.zeros(sec.shape); ws = np.zeros(sec.shape)
    for q, (a, b) in zip(pr, co): acc[a:a + p, b:b + p] += q * w; ws[a:a + p, b:b + p] += w
    return (acc / ws).astype(np.float32)

z = np.load(N / "f3_reconstruction/il362_original_seismic.npz"); S = z["seismic_2ms_norm"].astype(np.float32); t2 = z["times_2ms_ms"]; xl = z["crosslines"]
W2 = np.load(N / "f3_reconstruction/il362_selected_wavelet_2ms.npy"); HALF = len(W2) // 2; NT, NX = S.shape
INT = (np.arange(NT) >= HALF) & (np.arange(NT) < NT - HALF)
CK = {"Stage 4 (baseline)": N / "stage4/unet_synthetic_best.pt", "6.4.1 (40 ep)": N / "stage4_upgraded/unet_stage6_4_1_best.pt"}
if (N / "stage4b/unet_4b_best_signed.pt").exists(): CK["4B best_signed"] = N / "stage4b/unet_4b_best_signed.pt"
M = {k: load(p) for k, p in CK.items()}
R = {k: tiled(m, S) for k, m in M.items()}; Rm = {k: tiled(m, -S) for k, m in M.items()}
fwd = lambda r, w=W2: fftconvolve(np.nan_to_num(r), w[:, None], mode="same", axes=0)
def fit(Sr): a, b = S[INT].astype(float), Sr[INT].astype(float); return float((a * b).sum() / (b * b).sum())
def metrics(Sr):
    g = fit(Sr); r = g * Sr; a, b = S[INT].astype(float), r[INT].astype(float); res = a - b
    return dict(gain=g, corr=float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), residual_energy=float((res ** 2).sum() / (a ** 2).sum()))
rep = {}

# ---------------- 1. which seismic events does each model "see"? (peaks vs troughs) ----------------
THR, TOL = 0.25, 3
def detection(Rp):
    out = {"peak": [0, 0, 0], "trough": [0, 0, 0]}          # [n events, detected (|R|>0.2 within +/-3 samples), detected with the sign a normal-polarity wavelet implies]
    cols = np.arange(0, NX, 3)
    for j in cols:
        s = S[:, j]
        for kind, sig in (("peak", 1), ("trough", -1)):
            pk = find_peaks(sig * s, height=THR, prominence=0.15)[0]; pk = pk[(pk > HALF) & (pk < NT - HALF)]
            for p in pk:
                seg = Rp[p - TOL:p + TOL + 1, j]; k = int(np.argmax(np.abs(seg))); out[kind][0] += 1
                if abs(seg[k]) > 0.2: out[kind][1] += 1; out[kind][2] += int(np.sign(seg[k]) == sig)
    return out
rows = []
for k in CK:
    d = detection(R[k])
    for kind in ("peak", "trough"): rows.append(dict(model=k, seismic_event=kind, n=d[kind][0], detected=d[kind][1] / d[kind][0], detected_with_implied_sign=d[kind][2] / d[kind][0]))
DET = pd.DataFrame(rows); print("\n1. EVENT DETECTION: strong seismic extrema (|S|>0.25) vs predicted reflectivity (|R|>0.2 within +/-6 ms)"); print(DET.round(3).to_string(index=False)); DET.to_csv(OUT / "event_detection_peaks_vs_troughs.csv", index=False)

# ---------------- 2. test-time antisymmetrisation: what the model sees in -S ----------------
rows = []
for k in CK:
    S0 = fwd(R[k]); Ssym = fwd(0.5 * (R[k] - Rm[k]))
    rows.append(dict(model=k, recon="R(+S) only", **metrics(S0))); rows.append(dict(model=k, recon="0.5*(R(+S) - R(-S))  [diagnostic only]", **metrics(Ssym)))
SYM = pd.DataFrame(rows); print("\n2. RECONSTRUCTION COMPLETENESS (whole inline, fitted global gain, provisional wavelet)"); print(SYM.round(3).to_string(index=False)); SYM.to_csv(OUT / "reconstruction_metrics_models.csv", index=False)

# ---------------- 3. do the gaps follow the tile grid? ----------------
def edge_hist(Rp):
    Mk = np.abs(Rp) > 0.2; ex = (Mk[:, 1:] != Mk[:, :-1]); et = (Mk[1:, :] != Mk[:-1, :])
    hx = np.bincount((np.nonzero(ex)[1] + 1) % 64, minlength=64).astype(float); ht = np.bincount((np.nonzero(et)[0] + 1) % 64, minlength=64).astype(float)
    return hx / hx.mean(), ht / ht.mean()
GRID = {}
for k in CK:
    hx, ht = edge_hist(R[k]); GRID[k] = (hx, ht)
    print(f"3. tile-grid test [{k}]: event on/off edges within 2 samples of a 64-sample tile boundary are {np.mean(np.r_[hx[:3], hx[-2:]]):.2f}x (crossline) and {np.mean(np.r_[ht[:3], ht[-2:]]):.2f}x (time) the average rate (1.0 = no relation to the tiling)")
# ---------------- 3b. blending variants: does stride/blending change the dropouts? ----------------
for k in ("Stage 4 (baseline)",):
    rs32 = tiled(M[k], S, s=32); rU = tiled(M[k], S, mode="uniform")
    for nm, r_ in (("stride 32 Hann", rs32), ("stride 64 uniform", rU)): print(f"3b. [{k}] {nm}: recon corr {metrics(fwd(r_))['corr']:.3f} vs default {metrics(fwd(R[k]))['corr']:.3f}; frac |R|>0.2: {np.mean(np.abs(r_) > .2):.4f} vs {np.mean(np.abs(R[k]) > .2):.4f}")

# ---------------- 4. amplitude dependence of detection (are weak events dropped?) ----------------
def det_vs_amp(Rp, kind, sig):
    bins = [0.25, 0.4, 0.6, 0.8, 5.0]; res = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        n = d = 0
        for j in range(0, NX, 3):
            pk = find_peaks(sig * S[:, j], height=lo)[0]; pk = pk[(pk > HALF) & (pk < NT - HALF) & (sig * S[pk, j] < hi)] if len(pk) else pk
            for p in pk: n += 1; d += int(np.abs(Rp[p - TOL:p + TOL + 1, j]).max() > 0.2)
        res.append(d / max(n, 1))
    return res
print("\n4. detection rate vs |S| amplitude bin [0.25-0.4, 0.4-0.6, 0.6-0.8, >0.8]:")
for k in CK:
    for kind, sig in (("peaks", 1), ("troughs", -1)): print(f"   {k:20s} {kind:8s}", np.round(det_vs_amp(R[k], kind, sig), 2))

# ---------------- 5. figures ----------------
ti = (t2 >= 700) & (t2 <= 1300); xi = (xl >= 310) & (xl <= 560); ext = [xl[xi][0], xl[xi][-1], t2[ti][-1], t2[ti][0]]
names = list(CK); nr = len(names) + 1
fig, ax = plt.subplots(nr, 3, figsize=(20, 4.6 * nr), sharex=True, sharey=True, constrained_layout=True)
ax[0, 0].imshow(S[np.ix_(ti, xi)], aspect="auto", cmap="seismic", vmin=-1, vmax=1, extent=ext); ax[0, 0].set_title("A. Original F3 seismic (normalized)")
ax[0, 1].axis("off"); ax[0, 2].axis("off")
ax[0, 1].text(0, .5, "Diagnosis figure.\nRows: one checkpoint each.\nCol 1: predicted reflectivity.\nCol 2: reconstruction R*W (provisional wavelet, global fitted gain).\nCol 3: residual (original - reconstruction).", fontsize=11, va="center")
for i, k in enumerate(names, 1):
    S0 = fwd(R[k]); g = fit(S0); rec = g * S0; lim = 0.7
    ax[i, 0].imshow(R[k][np.ix_(ti, xi)], aspect="auto", cmap="seismic", vmin=-lim, vmax=lim, extent=ext); ax[i, 0].set_title(f"{k}: predicted reflectivity (frac>+0.01 {np.mean(R[k] > .01):.1%}, frac<-0.01 {np.mean(R[k] < -.01):.1%})")
    ax[i, 1].imshow(rec[np.ix_(ti, xi)], aspect="auto", cmap="seismic", vmin=-1, vmax=1, extent=ext); ax[i, 1].set_title(f"{k}: reconstruction (corr {metrics(S0)['corr']:.2f})")
    ax[i, 2].imshow((S - rec)[np.ix_(ti, xi)], aspect="auto", cmap="seismic", vmin=-1, vmax=1, extent=ext); ax[i, 2].set_title(f"{k}: residual (energy {metrics(S0)['residual_energy']:.0%} of data)")
for a in ax[-1]: a.set_xlabel("Crossline")
for a in ax[:, 0]: a.set_ylabel("TWT (ms)")
fig.savefig(OUT / "diag_01_zoom_models.png", dpi=110); plt.close(fig)
fig, ax = plt.subplots(1, 3, figsize=(17, 4.2)); x0 = 336 - 300
for k in names: ax[0].plot(GRID[k][0], label=k); ax[1].plot(GRID[k][1], label=k)
for a, t in zip(ax[:2], ["on/off edges of predicted events vs crossline position mod 64", "... vs time sample mod 64"]): a.axhline(1, color="k", lw=.6); a.set(title=t, xlabel="position inside tile (samples)", ylabel="edge rate / mean"); a.legend(fontsize=8)
w = DET.pivot(index="model", columns="seismic_event", values="detected").loc[names]; w.plot.bar(ax=ax[2]); ax[2].set(title="fraction of strong seismic peaks / troughs that have a predicted reflector (+/-6 ms)", ylim=(0, 1)); ax[2].tick_params(axis="x", rotation=15)
fig.tight_layout(); fig.savefig(OUT / "diag_02_tiles_and_detection.png", dpi=120); plt.close(fig)
print("\nsaved figures to", OUT)
json.dump(dict(detection=DET.to_dict("records"), reconstruction=SYM.to_dict("records")), open(OUT / "diagnosis_summary.json", "w"), indent=1, default=float)
