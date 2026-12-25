"""Builds and executes notebooks/audit/Dataset_and_Prediction_Diagnostics.ipynb (Phase 1, no training)."""
import os, sys
from pathlib import Path
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell as md, new_code_cell as code

HERE = Path(__file__).resolve().parent
OUT = HERE / "Dataset_and_Prediction_Diagnostics.ipynb"
cells = []

cells.append(md("""# Phase 1 - Dataset and prediction diagnostics (no training)

Project: *Self-Supervised Physics-Guided Seismic Resolution Enhancement*.
Dataset: `notebooks/outputs/stage6_4_1/corrected_dataset` (sections 0-71 train, 72-89 val, 90-95 ordinary test, 96-119 thin-bed test; see `Provenance_Audit.md`).
Model: `UNetSmall` (base 16) - the 40-epoch 6.4.1 checkpoint; the old Stage 4 checkpoint is used only as a reference on F3.

**Nothing here trains or tunes anything.** Test sets are used only for diagnostics.

## Pre-declared decision rule for H1 (written before looking at results)
H1 = "training data has many single-signed patches, so the model can learn one sign per patch".
H1 is called **supported** only if BOTH hold:
1. >= 25 % of signal-bearing *training* patches (any |r| > 0.05) are single-signed (all positive or all negative), and
2. in *mixed-sign* ordinary-test patches, recall of the minority sign is < 0.7 x recall of the majority sign (threshold |r| > 0.5, prediction beyond 0.25).
Only (1) -> "data condition present, model effect not shown" (partly supported). Neither -> rejected.
Units everywhere: normalized reflectivity (reflectivity / train p99.5 target scale = 0.0521 for 6.4.1)."""))

cells.append(code('''
import os, json, hashlib, platform
from pathlib import Path
import numpy as np, pandas as pd, scipy, torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display

def find_root(p=Path.cwd().resolve()):
    for q in [p, *p.parents]:
        if (q / "pyproject.toml").exists() and (q / "seisres").is_dir():
            return q
    raise FileNotFoundError("project root not found")
ROOT = find_root()
DATA = ROOT / "notebooks/outputs/stage6_4_1/corrected_dataset"
CKPT = ROOT / "notebooks/outputs/stage4_upgraded/unet_stage6_4_1_best.pt"
CKPT_OLD = ROOT / "notebooks/outputs/stage4/unet_synthetic_best.pt"
PRED = ROOT / "notebooks/outputs/stage4_upgraded/ordinary_test_predictions.npz"
F3NPZ = ROOT / "notebooks/unet-on-f3/field_inference/f3_il362_seismic.npz"
AUD = ROOT / "notebooks/audit"; FIG = AUD / "figures"; FIG.mkdir(parents=True, exist_ok=True)
SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True, warn_only=True)
RESULTS = {"seed": SEED, "env": dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
           pandas=pd.__version__, torch=torch.__version__)}
print(RESULTS["env"]); print("ROOT", ROOT)

norm = json.load(open(DATA / "normalization.json"))
IN_SCALE, TG_SCALE = norm["input_scale_train_abs_p99_5"], norm["target_scale_train_abs_p99_5"]
SPLITS = {"train": "train_patches", "validation": "validation_patches",
          "ordinary_test": "ordinary_test_patches", "thin_bed_test": "thin_bed_test_patches"}
D = {k: {a: np.load(DATA / f"{f}.npz")[a] for a in ("seismic", "reflectivity", "coords")} for k, f in SPLITS.items()}
for k, v in D.items(): print(k, v["seismic"].shape)
THR_SIG = 0.05   # pixel counted as a reflector for the sign statistics (normalized units)
'''))

cells.append(md("## 1.1 Sign structure of the dataset (tests the data condition of H1)\nThreshold |r| > 0.05 (normalized). A patch is *positive-only* / *negative-only* / *mixed* / *empty*."))
cells.append(code('''
def sign_stats(r, thr=THR_SIG):
    pos = (r > thr); neg = (r < -thr)
    hp = pos.any((1, 2)); hn = neg.any((1, 2))
    cat = np.where(hp & hn, "mixed", np.where(hp, "positive-only", np.where(hn, "negative-only", "empty")))
    return pos, neg, cat
rows = []; CATS = {}
for k, v in D.items():
    r = v["reflectivity"]; pos, neg, cat = sign_stats(r); CATS[k] = cat
    n = len(r); bearing = (cat != "empty").sum()
    rows.append(dict(split=k, patches=n,
        frac_positive_only=(cat == "positive-only").mean(), frac_negative_only=(cat == "negative-only").mean(),
        frac_mixed=(cat == "mixed").mean(), frac_empty=(cat == "empty").mean(),
        single_signed_share_of_signal_patches=((cat == "positive-only") | (cat == "negative-only")).sum() / max(bearing, 1),
        pixel_frac_pos=pos.mean(), pixel_frac_neg=neg.mean(), pixel_frac_quiet=1 - pos.mean() - neg.mean(),
        pos_share_of_significant=pos.sum() / max(pos.sum() + neg.sum(), 1)))
T11 = pd.DataFrame(rows).set_index("split"); display(T11.round(4))
T11.to_csv(AUD / "phase1_sign_structure_by_split.csv")
RESULTS["sign_structure"] = T11.round(5).to_dict("index")
'''))
cells.append(code('''
# patch-level detail: minority-sign pixel share inside mixed patches, and #sign changes along time (central trace)
r = D["train"]["reflectivity"]; pos, neg, cat = sign_stats(r)
mix = cat == "mixed"
minority = np.minimum(pos.sum((1, 2)), neg.sum((1, 2))) / np.maximum(pos.sum((1, 2)) + neg.sum((1, 2)), 1)
print("train mixed patches:", mix.sum(), "| median minority-sign share in mixed patches: %.3f" % np.median(minority[mix]))
print("train patches by category:", pd.Series(cat).value_counts().to_dict())
# sign sequence of events along time on the central trace of each patch
def n_sign_changes(trace):
    s = np.sign(trace[np.abs(trace) > THR_SIG]); return int((s[1:] != s[:-1]).sum()) if len(s) > 1 else 0
chg = np.array([n_sign_changes(p[:, 64]) for p in r])
print("sign changes along central trace (train): mean %.2f, share of signal patches with >=1 change %.3f" %
      (chg[cat != "empty"].mean(), (chg[cat != "empty"] >= 1).mean()))
# per-section sign balance from the full sections (no patch double counting)
Rfull = np.load(DATA / "reflectivity.npy", mmap_mode="r"); meta = pd.read_csv(DATA / "section_metadata.csv")
sb = []
for sid in range(Rfull.shape[0]):
    x = np.asarray(Rfull[sid]) / TG_SCALE
    p, n_ = (x > THR_SIG).sum(), (x < -THR_SIG).sum()
    sb.append(dict(section_id=sid, split=meta.loc[meta.section_id == sid, "split"].iloc[0], n_pos=int(p), n_neg=int(n_),
                   pos_share=p / max(p + n_, 1), n_bg_interfaces=int(meta.loc[meta.section_id == sid, "n_background_interfaces"].iloc[0])))
SB = pd.DataFrame(sb); SB.to_csv(AUD / "phase1_per_section_sign_balance.csv", index=False)
print(SB.groupby("split").pos_share.describe().round(3))
print("sections whose significant pixels are >=90%% one sign: %d of %d" % (((SB.pos_share >= .9) | (SB.pos_share <= .1)).sum(), len(SB)))
'''))
cells.append(code('''
fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
bins = np.linspace(-3.2, 3.2, 129)
for k, v in D.items():
    ax[0].hist(v["reflectivity"].ravel(), bins=bins, histtype="step", density=True, log=True, label=k)
ax[0].set(title="Reflectivity amplitude histogram (normalized, log y)", xlabel="r / target_scale"); ax[0].legend(fontsize=8)
for k, v in D.items():
    a = v["reflectivity"].ravel(); a = a[np.abs(a) > THR_SIG]
    ax[1].hist(a, bins=bins, histtype="step", density=True, label=k)
ax[1].set(title="Significant samples only (|r|>0.05)", xlabel="r / target_scale"); ax[1].legend(fontsize=8)
c = sorted(CATS["train"].tolist(), key=str); 
split_names = list(D); cat_names = ["positive-only", "negative-only", "mixed", "empty"]
bottom = np.zeros(len(split_names))
for cn in cat_names:
    vals = np.array([(CATS[s] == cn).mean() for s in split_names]); ax[2].bar(split_names, vals, bottom=bottom, label=cn); bottom += vals
ax[2].set(title="Patch sign category by split", ylabel="fraction of patches"); ax[2].legend(fontsize=8); ax[2].tick_params(axis="x", rotation=15)
fig.tight_layout(); fig.savefig(FIG / "p1_1_sign_structure.png", dpi=130); plt.close(fig)
fig, ax = plt.subplots(figsize=(13, 3.6))
colors = {"train": "C0", "validation": "C1", "ordinary_test": "C2", "thin_bed_test": "C3"}
ax.bar(SB.section_id, SB.pos_share - 0.5, color=[colors[s] for s in SB.split]); ax.axhline(0, color="k", lw=.6)
ax.set(title="Per-section sign balance: positive share of significant samples minus 0.5", xlabel="section id", ylabel="pos share - 0.5")
fig.tight_layout(); fig.savefig(FIG / "p1_1_per_section_sign_balance.png", dpi=130); plt.close(fig)
print("saved figures")
'''))

cells.append(md("## Model definition (copied verbatim from Stage 4) and checkpoint loading"))
cells.append(code('''
def group_count(channels):
    for g in [8, 4, 2, 1]:
        if channels % g == 0: return g
    return 1
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.GroupNorm(group_count(out_ch), out_ch), nn.ReLU(inplace=True),
                                   nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.GroupNorm(group_count(out_ch), out_ch), nn.ReLU(inplace=True))
    def forward(self, x): return self.block(x)
class UNetSmall(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base=16):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base); self.enc2 = ConvBlock(base, base * 2); self.enc3 = ConvBlock(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2); self.bottleneck = ConvBlock(base * 4, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2); self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2); self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2); self.dec1 = ConvBlock(base * 2, base)
        self.out = nn.Conv2d(base, out_channels, 1)
    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1)); e3 = self.enc3(self.pool(e2)); b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], 1)); d2 = self.dec2(torch.cat([self.up2(d3), e2], 1)); d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.out(d1)
def load_model(path):
    c = torch.load(path, map_location="cpu", weights_only=False)
    m = UNetSmall(base=int(c["base_channels"])); m.load_state_dict(c["model_state_dict"], strict=True); return m.eval()
@torch.no_grad()
def predict_patches(model, x, bs=32):
    return np.concatenate([model(torch.from_numpy(x[i:i + bs, None].astype(np.float32)))[:, 0].numpy() for i in range(0, len(x), bs)])
model = load_model(CKPT); model_old = load_model(CKPT_OLD)
RESULTS["checkpoint_sha256"] = {p.name: hashlib.sha256(open(p, "rb").read()).hexdigest() for p in (CKPT, CKPT_OLD)}
print(RESULTS["checkpoint_sha256"])
'''))

cells.append(md("## 1.2 Polarity report on the saved ordinary-test predictions\nDefinitions (normalized units, thr = 0.5): `pos_recall` = share of true pixels with r > thr that have prediction > thr/2; `neg_recall` analogous with r < -thr and prediction < -thr/2; `precision_*` = share of predicted pixels beyond thr/2 that have a true pixel of the same sign beyond thr. Sparse spikes are position-sensitive, so each is reported strictly (tol 0) and with a +/-1 sample tolerance in time. `sign_agreement` = share of significant true pixels (|r| > thr) whose prediction has the same sign (no magnitude requirement)."))
cells.append(code('''
P = np.load(PRED); S_, T_, Y_ = P["seismic"], P["true_reflectivity"], P["predicted_reflectivity"]
# reproducibility: does the checkpoint reproduce the saved predictions?
re = predict_patches(model, S_); print("max |re-run - saved| =", float(np.abs(re - Y_).max()))
assert np.allclose(S_, D["ordinary_test"]["seismic"]) and np.allclose(T_, D["ordinary_test"]["reflectivity"])
def dil(m, t):
    if t == 0: return m
    o = m.copy()
    for s in range(1, t + 1): o[:, s:] |= m[:, :-s]; o[:, :-s] |= m[:, s:]
    return o
def polarity_report(true, pred, thr=0.5, tol=0):
    tp, tn = true > thr, true < -thr; pp, pn = pred > thr / 2, pred < -thr / 2
    sig = tp | tn
    return dict(n_true_pos=int(tp.sum()), n_true_neg=int(tn.sum()),
        mean_pred_at_pos=float(pred[tp].mean()), mean_pred_at_neg=float(pred[tn].mean()),
        pos_recall=float((tp & dil(pp, tol)).sum() / max(tp.sum(), 1)), neg_recall=float((tn & dil(pn, tol)).sum() / max(tn.sum(), 1)),
        precision_pos=float((pp & dil(tp, tol)).sum() / max(pp.sum(), 1)), precision_neg=float((pn & dil(tn, tol)).sum() / max(pn.sum(), 1)),
        sign_agreement=float((np.sign(pred[sig]) == np.sign(true[sig])).mean()),
        frac_pred_below_m0p01=float((pred < -0.01).mean()), frac_pred_above_p0p01=float((pred > 0.01).mean()))
def glob_metrics(true, pred):
    e = pred - true
    return dict(corr=float(np.corrcoef(true.ravel(), pred.ravel())[0, 1]), MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())),
                R2=float(1 - (e ** 2).sum() / ((true - true.mean()) ** 2).sum()))
rep = {"tol0": polarity_report(T_, Y_, 0.5, 0), "tol1": polarity_report(T_, Y_, 0.5, 1), "overall": glob_metrics(T_, Y_)}
display(pd.DataFrame(rep).T.T if False else pd.DataFrame({k: pd.Series(v) for k, v in rep.items()}))
RESULTS["polarity_report_ordinary_test"] = rep
def patch_corr(a, b):
    a = a.reshape(len(a), -1); b = b.reshape(len(b), -1); a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    d = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1); return np.where(d > 0, (a * b).sum(1) / np.where(d > 0, d, 1), np.nan)
pc = patch_corr(T_, Y_)
PT = pd.DataFrame(dict(patch=np.arange(len(T_)), section=D["ordinary_test"]["coords"][:, 0], t0=D["ordinary_test"]["coords"][:, 1], x0=D["ordinary_test"]["coords"][:, 2],
     corr=pc, MAE=np.abs(Y_ - T_).mean((1, 2)), RMSE=np.sqrt(((Y_ - T_) ** 2).mean((1, 2))), true_std=T_.std((1, 2)), pred_std=Y_.std((1, 2)),
     category=CATS["ordinary_test"]))
PT.to_csv(AUD / "phase1_ordinary_test_per_patch.csv", index=False)
print("per-patch corr: median %.3f, 10th pct %.3f, min %.3f, NaN (constant) %d" % (np.nanmedian(pc), np.nanpercentile(pc, 10), np.nanmin(pc), np.isnan(pc).sum()))
print(PT.groupby("category").agg(n=("corr", "size"), corr_median=("corr", "median"), corr_mean=("corr", "mean")).round(3))
'''))
cells.append(code('''
# H1 model-level test: minority-sign recall inside MIXED ordinary-test patches
cat_t = CATS["ordinary_test"]; out = {}
for name, sel in [("mixed", cat_t == "mixed"), ("single-signed", (cat_t == "positive-only") | (cat_t == "negative-only"))]:
    out[name] = {k: v for k, v in polarity_report(T_[sel], Y_[sel], 0.5, 1).items() if k in ("n_true_pos", "n_true_neg", "pos_recall", "neg_recall", "precision_pos", "precision_neg", "sign_agreement")}
    out[name]["n_patches"] = int(sel.sum())
display(pd.DataFrame(out))
m = out["mixed"]; maj, mino = (("pos_recall", "neg_recall") if m["n_true_pos"] >= m["n_true_neg"] else ("neg_recall", "pos_recall"))
ratio = m[mino] / max(m[maj], 1e-9)
tr = T11.loc["train"]; cond1 = tr.single_signed_share_of_signal_patches >= 0.25; cond2 = ratio < 0.7
H1 = dict(single_signed_share_train=float(tr.single_signed_share_of_signal_patches), cond1_ge_25pct=bool(cond1),
          minority_over_majority_recall_mixed_test=float(ratio), cond2_lt_0p7=bool(cond2), majority_sign=maj, minority_sign=mino,
          verdict="SUPPORTED" if (cond1 and cond2) else ("PARTLY (data condition only)" if cond1 else "REJECTED"))
print(json.dumps(H1, indent=1)); RESULTS["H1"] = H1; RESULTS["H1_mixed_vs_single"] = out
'''))

cells.append(md("## 1.3 Ten worst ordinary-test patches by correlation"))
cells.append(code('''
def classify(i):
    t, p, s = T_[i], Y_[i], S_[i]; causes = []
    sig = np.abs(t) > 0.5
    if sig.sum() < 20 or t.std() < 0.03: causes.append("weak/near-empty target (correlation unstable)")
    if sig.sum() >= 20 and (np.sign(p[sig]) != np.sign(t[sig])).mean() > 0.4: causes.append("sign error")
    if sig.sum() >= 20 and np.abs(p).max() < 0.5 * np.abs(t).max(): causes.append("low predicted amplitude")
    # events close in time: min spacing between consecutive significant samples (>0.5) per trace
    sp = []
    for j in range(t.shape[1]):
        idx = np.flatnonzero(sig[:, j]); idx = idx[np.r_[True, np.diff(idx) > 1]] if len(idx) else idx
        if len(idx) > 1: sp.append(np.diff(idx).min())
    if sp and np.median(sp) < 12: causes.append("closely spaced events (median min spacing %d samples)" % np.median(sp))
    edge = np.zeros_like(sig); edge[:8] = edge[-8:] = True; edge[:, :8] = edge[:, -8:] = True
    if sig.sum() >= 20 and (np.abs(t) * edge).sum() / (np.abs(t)).sum() > 0.5: causes.append("energy at patch edge")
    best = max(range(-4, 5), key=lambda k: np.nan_to_num(np.corrcoef(np.roll(p, k, 0).ravel(), t.ravel())[0, 1]))
    c0 = np.corrcoef(p.ravel(), t.ravel())[0, 1]; c1 = np.corrcoef(np.roll(p, best, 0).ravel(), t.ravel())[0, 1]
    if best != 0 and c1 - c0 > 0.2: causes.append("time shift of %d samples (corr %.2f -> %.2f)" % (best, c0, c1))
    return "; ".join(causes) if causes else "unclassified (amplitude/shape mismatch)"
order = np.argsort(np.where(np.isnan(pc), 9, pc))[:10]
W = PT.loc[order, ["patch", "section", "t0", "x0", "corr", "MAE", "true_std", "pred_std", "category"]].copy(); W["failure_cause"] = [classify(i) for i in order]
pd.set_option("display.max_colwidth", 120); display(W.round(3)); W.to_csv(AUD / "phase1_worst10_patches.csv", index=False)
RESULTS["worst10"] = W.round(4).to_dict("records")
fig, axes = plt.subplots(10, 3, figsize=(13, 38))
for r_, i in enumerate(order):
    for c_, (a, ttl) in enumerate([(S_[i], "seismic (norm)"), (T_[i], "true reflectivity"), (Y_[i], "prediction")]):
        lim = max(np.percentile(np.abs(a), 99.5), 1e-3) if c_ != 1 else max(np.abs(T_[i]).max(), 1e-3)
        if c_ == 2: lim = max(lim, 1e-3)
        axes[r_, c_].imshow(a, aspect="auto", cmap="seismic", vmin=-lim, vmax=lim, interpolation="nearest")
        axes[r_, c_].set_title(f"patch {i} (sec {PT.section[i]}, t0={PT.t0[i]}, x0={PT.x0[i]}) {ttl}" if c_ == 0 else ttl, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "p1_3_worst10_patches.png", dpi=70); plt.close(fig); print("saved")
'''))

cells.append(md("## 1.4 Sign-sensitivity (antisymmetry) test\nIf the model respected polarity symmetry, `pred(-x) = -pred(x)`. The generator draws interface signs symmetrically, so `-x` is itself a valid synthetic input (`w * (-r)`); a good synthetic model should therefore be antisymmetric. **On F3 this does not establish polarity**: it only measures whether the network treats the two signs consistently."))
cells.append(code('''
def antisym(model, x):
    p = predict_patches(model, x); q = predict_patches(model, -x)
    return p, q, dict(corr_pred_negx_vs_minus_predx=float(np.corrcoef(q.ravel(), (-p).ravel())[0, 1]),
        corr_pred_x_vs_pred_negx=float(np.corrcoef(p.ravel(), q.ravel())[0, 1]),
        frac_pos_x=float((p > .01).mean()), frac_neg_x=float((p < -.01).mean()), frac_pos_negx=float((q > .01).mean()), frac_neg_negx=float((q < -.01).mean()))
AS = {}
for split in ("ordinary_test", "thin_bed_test"):
    x, y = D[split]["seismic"], D[split]["reflectivity"]; p, q, d = antisym(model, x)
    d["corr_pred_x_vs_true"] = float(np.corrcoef(p.ravel(), y.ravel())[0, 1]); d["corr_pred_negx_vs_minus_true"] = float(np.corrcoef(q.ravel(), (-y).ravel())[0, 1])
    AS[f"6.4.1 on {split}"] = d
# F3 inline 362: same tiling as the baseline notebook (128x128, stride 64, Hann floor 0.05)
Z = np.load(F3NPZ); f3 = Z["seismic_2ms_norm"].astype(np.float32); print("F3 IL362 normalized input", f3.shape, "std %.4f" % f3.std())
ref = np.clip(Z["seismic_2ms_raw"] / 9717.0, -3, 3); print("max|stored norm - clip(raw/9717)| = %.2e" % np.abs(ref - f3).max())
def origins(n, p=128, s=64):
    o = list(range(0, n - p + 1, s)); o += [n - p] if o[-1] != n - p else []; return o
def tiled(model, sec, p=128, s=64, floor=0.05):
    to, xo = origins(sec.shape[0], p, s), origins(sec.shape[1], p, s); co = [(a, b) for a in to for b in xo]
    pr = predict_patches(model, np.stack([sec[a:a + p, b:b + p] for a, b in co]), 16)
    w1 = np.maximum(np.hanning(p), floor); w = np.outer(w1, w1); acc = np.zeros(sec.shape); ws = np.zeros(sec.shape)
    for q_, (a, b) in zip(pr, co): acc[a:a + p, b:b + p] += q_ * w; ws[a:a + p, b:b + p] += w
    return (acc / ws).astype(np.float32)
for nm, mdl in [("6.4.1", model), ("old Stage 4", model_old)]:
    p = tiled(mdl, f3); q = tiled(mdl, -f3)
    AS[f"{nm} on F3 IL362"] = dict(corr_pred_negx_vs_minus_predx=float(np.corrcoef(q.ravel(), (-p).ravel())[0, 1]),
        corr_pred_x_vs_pred_negx=float(np.corrcoef(p.ravel(), q.ravel())[0, 1]), frac_pos_x=float((p > .01).mean()), frac_neg_x=float((p < -.01).mean()),
        frac_pos_negx=float((q > .01).mean()), frac_neg_negx=float((q < -.01).mean()), min_x=float(p.min()), max_x=float(p.max()), std_x=float(p.std()))
AST = pd.DataFrame(AS).T; display(AST.round(4)); AST.to_csv(AUD / "phase1_antisymmetry.csv"); RESULTS["antisymmetry"] = AST.round(5).to_dict("index")
'''))
cells.append(code('''
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2)); sel = slice(0, 3)
pp_, qq_, _ = antisym(model, D["ordinary_test"]["seismic"])
ax[0].scatter((-pp_).ravel()[::97], qq_.ravel()[::97], s=2, alpha=.3); ax[0].plot([-1.5, 1.5], [-1.5, 1.5], "r--", lw=.8)
ax[0].set(title="6.4.1, ordinary test: pred(-x) vs -pred(x) (every 97th pixel)", xlabel="-pred(x)", ylabel="pred(-x)")
pF = tiled(model, f3); qF = tiled(model, -f3)
ax[1].scatter((-pF).ravel()[::997], qF.ravel()[::997], s=2, alpha=.3); ax[1].plot([-1.5, 1.5], [-1.5, 1.5], "r--", lw=.8)
ax[1].set(title="6.4.1, F3 IL362: pred(-x) vs -pred(x) (every 997th pixel)", xlabel="-pred(x)", ylabel="pred(-x)")
fig.tight_layout(); fig.savefig(FIG / "p1_4_antisymmetry.png", dpi=120); plt.close(fig)
json.dump(RESULTS, open(AUD / "phase1_results.json", "w"), indent=2, default=float); print("saved results json")
'''))

cells.append(md("## Extra check: spacing between neighbouring events (train/val/ordinary sections 0-95)\nThe worst-patch figure shows failures at closely spaced, same-sign event pairs. How common are such pairs in the data?"))
cells.append(code("""
Rf = np.load(DATA / "reflectivity.npy", mmap_mode="r"); sp = []; ne = []
for sid in range(96):
    for ix in (32, 128, 224):
        idx = np.flatnonzero(np.abs(np.asarray(Rf[sid])[:, ix]) > 0.01)      # raw-scale 0.01 ~ 0.19 normalized
        ev = idx[np.r_[True, np.diff(idx) > 1]] if len(idx) else idx          # merge adjacent (fractional-position) samples
        ne.append(len(ev)); sp += list(np.diff(ev))
sp = np.array(sp); print("events per trace: mean %.1f; spacings counted: %d; median %d samples; min %d" % (np.mean(ne), len(sp), np.median(sp), sp.min()))
SPC = {f"<= {k} samples ({2*k} ms)": float((sp <= k).mean()) for k in (5, 6, 8, 12, 20)}; print(SPC); RESULTS["event_spacing_fraction"] = SPC
"""))
cells.append(md("""## Phase 1 conclusions (numbers from the cells above)

**H1 (single-signed patches -> one sign per patch): REJECTED under the pre-declared rule.**
* Data: only 23.1 % of signal-bearing training patches are single-signed (13.0 % positive-only, 9.8 % negative-only, 75.9 % mixed, 1.3 % empty); val 16.5 %, thin-bed test 20.0 %, ordinary test 39.8 % (only 6 sections, 126 patches). Pixel signs are balanced (pos share of significant samples 0.51 train, 0.47 ordinary test); no section is >= 90 % one sign. Condition 1 (>= 25 %) is NOT met (close to the line, but mixed patches dominate: 76 %).
* Model: in mixed ordinary-test patches pos_recall 0.923 vs neg_recall 0.949 (minority/majority = 0.97, rule threshold 0.7); sign agreement on significant reflectors 0.953 (mixed) / 0.983 (single-signed). The model has not learned a one-sign-per-patch shortcut.

**Polarity report (ordinary test, thr 0.5):** mean pred at true positives +0.56, at true negatives -0.62; pos_recall/neg_recall 0.78/0.83 strict and 0.92/0.94 with +/-1 sample tolerance; precision 0.51/0.56 strict, 0.79/0.83 tolerant; sign agreement 0.961; overall corr 0.813, MAE 0.0156, RMSE 0.0797, R2 0.658. Per-patch corr: median 0.883, 10th percentile 0.553, min 0.126. Saved predictions are exactly reproduced by the checkpoint (max diff 0.0). The strict-vs-tolerant gap shows that most "misses" are 1-sample (2 ms) position offsets, not sign errors.

**Worst 10 patches (figure `p1_3_worst10_patches.png`):** signs and overall geometry are right in all ten; the failures are closely spaced event pairs (the automatic label "median min spacing 5 samples" is the generator's enforced minimum spacing, so it fires everywhere and is not discriminative by itself). Visual inspection: in the positive-only/negative-only patches (110, 107, 109, 106, 125, 124) a close same-sign doublet is predicted as one dominant event or shifted by one sample (correlation recovers 0.13 -> 0.51, 0.37 -> 0.71, 0.38 -> 0.67, 0.35 -> 0.60 after a 1-sample shift); in the multi-layer patches (99, 100, 101, 102) weak intermediate events are blurred. These are tuning-limited cases (event spacing 5-10 samples = 10-20 ms versus Ricker periods of 25-67 ms for 15-40 Hz).
Spacing statistics (cell above): 18.8 % of neighbouring events in train/val/ordinary sections are <= 5 samples apart and 27.7 % <= 8 samples, i.e. the "ordinary" data already contain many near-tuned doublets (the generator enforces only a 5-sample minimum separation). This is a property of the data, not a model bug.

**Antisymmetry test (not a polarity test):** 6.4.1 gives corr(pred(-x), -pred(x)) = 0.908 (ordinary test), 0.844 (thin-bed test), 0.748 (F3 IL362). The old Stage 4 gives 0.027 on F3 (positive-only output, frac_neg 0.0000 for both x and -x). So the 6.4.1 model treats both signs consistently on synthetics and mostly on F3; the F3 drop (0.75) reflects domain shift, and the result says nothing about F3 polarity. Prediction on -x also tracks -truth (corr 0.822 vs 0.813 for x), confirming symmetric behaviour on synthetics.

**Side findings**
* Thin-bed test correlation is only 0.608 versus 0.813 on ordinary test, as expected for blind 2-16 sample beds.
* H2 (L1 is a poor selection metric) and H3 (under-training) are not decided here; they are tested in Phase 2.
* Execution environment of this notebook: Python 3.11.16, torch 2.14.1+cpu (the earlier notebooks ran on Python 3.10 / torch 2.14.0+cpu); seed 42, deterministic algorithms requested.

**Recommendation:** H1 is rejected, so proceed to Phase 2 (resume training from `unet_stage6_4_1_last.pt`, select by a signed metric, run the loss ablation only if neg_recall stays clearly below pos_recall). The current neg/pos recalls are balanced, so by your rule the ablation (2.4) will probably be skipped unless the resumed run breaks that balance."""))

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, OUT)
if "--execute" in sys.argv:
    from nbclient import NotebookClient
    c = NotebookClient(nb, timeout=3000, kernel_name="python3", resources={"metadata": {"path": str(HERE)}})
    c.execute(); nbf.write(nb, OUT); print("executed ->", OUT)
