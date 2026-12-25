"""Builds (and optionally executes) notebooks/Stage_4C_F3like_Synthetic_Training.ipynb.
Env vars for a smoke test: STAGE4C_NTRAIN (sections), STAGE4C_EPOCHS, STAGE4C_OUT."""
import sys
from pathlib import Path
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell as md, new_code_cell as code

HERE = Path(__file__).resolve().parent
OUT_NB = Path("/tmp/smoke_stage4c.ipynb") if "--smoke" in sys.argv else HERE.parent / "Stage_4C_F3like_Synthetic_Training.ipynb"
C = []

C.append(md(r"""# Stage 4C - supervised U-Net on F3-like synthetic data (dense reflectivity, Q attenuation, coloured noise)

**Why.** The diagnosis of the reconstruction (`notebooks/audit/Final_Report.md`, `outputs/f3_reconstruction/diagnosis/`) showed that the 6.4.1 / 4B models, trained on 10-19 isolated sharp interfaces per section with white noise, return sparse, patchy reflectivity on F3. This notebook trains the **same `UNetSmall`** (483,153 parameters, no architectural change) on data from the project's RGT + Q generator (`notebooks/stage-1-synthetic-data/seismic_synth.py`): dense geostatistical impedance, structural deformation, depth-dependent Q attenuation applied to the input, white/coloured/mixed noise, 2-20 dB SNR.

**Task:** seismic patch (input, noisy, Q-attenuated, band-limited) -> reflectivity patch. Synthetic *supervised* training (not self-supervised). Reflectivity patch = central 128 rows of `reflectivity_padded` (alignment verified with the generator's own exact forward operator).

**Units / normalization (training = inference rule).** Input and target are both divided by the **section RMS of the noisy input** (the generator's `scale`), which is computable on field data. For F3 the inline-level RMS of the 2 ms resampled section is used (one constant per inline, no per-patch or per-trace scaling). Inputs are clipped to +/-5. Predictions are in units of "reflectivity / input RMS", not calibrated reflectivity.

**F3 disclosure.** The generator's wavelet bandwidth was set by comparing the *spectrum summary* of F3 IL 362 (50 % of power below 49 Hz, 95 % below 72 Hz) with the synthetic input spectra (result 42 / 71 Hz). That is a use of F3 *information to configure the generator*, not of F3 data for training, validation or checkpoint selection. F3 is read only in the final evaluation section.

## Protocol (fixed before running)
* Seeds: train 2,000,000+ (N sections, 6 patches each), validation 500,000-500,099, test 700,000-700,199 (all different from the pre-existing `stage-1-synthetic-data/data` exports, which use another configuration).
* Adam lr 5e-4, weight decay 1e-5, batch 8, L1 loss, grad-clip 1.0, ReduceLROnPlateau(0.5, 3) on validation L1, seed 42; early stopping (patience 5) and checkpoint selection on **validation Pearson correlation** (Phase 2 showed that L1 and signed metrics select the same epoch for this model family).
* The test set is evaluated once, after training. No ablation or tuning on the test set or on F3."""))

C.append(code(r'''
import os, sys, json, time, hashlib, platform, random
from pathlib import Path
import numpy as np, pandas as pd, scipy, torch, torch.nn as nn
from scipy.signal import fftconvolve
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display
from torch.utils.data import TensorDataset, DataLoader

def find_root(p=Path.cwd().resolve()):
    for q in [p, *p.parents]:
        if (q / "pyproject.toml").exists() and (q / "seisres").is_dir(): return q
    raise FileNotFoundError("project root not found")
ROOT = find_root(); SYN_DIR = ROOT / "notebooks/stage-1-synthetic-data"; sys.path.insert(0, str(SYN_DIR))
import seismic_synth as ss
OUT = Path(os.environ.get("STAGE4C_OUT", ROOT / "notebooks/outputs/stage4c")); OUT.mkdir(parents=True, exist_ok=True)
SEED = 42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.use_deterministic_algorithms(True, warn_only=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

F3L = dict(in_f3=(58., 72.), in_f_roll=(6., 12.), p_q=0.3, decay_power=(0.0, 0.8), f_low_cut=(4., 10.))
CFG = ss.make_cfg(**F3L); M, P, G = CFG["half_len"], CFG["patch"], CFG["gate_len"]
N_TRAIN = int(os.environ.get("STAGE4C_NTRAIN", 400)); PPS = 6; EPOCHS = int(os.environ.get("STAGE4C_EPOCHS", 25)); CLIP = 5.0
SEEDS = dict(train=range(2_000_000, 2_000_000 + N_TRAIN), val=range(500_000, 500_100), test=range(700_000, 700_200))
PROV = dict(seed=SEED, generator_file="notebooks/stage-1-synthetic-data/seismic_synth.py", generator_sha256=sha(SYN_DIR / "seismic_synth.py"), generator_cfg_overrides={k: list(v) if isinstance(v, tuple) else v for k, v in F3L.items()},
            seeds={k: [r.start, r.stop] for k, r in SEEDS.items()}, patches_per_section=PPS, complexity=1.0, clip=CLIP,
            env=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, torch=torch.__version__, threads=torch.get_num_threads()))
print(json.dumps(PROV, indent=1)); print("output dir:", OUT)
'''))

C.append(md("## 1. Generate the synthetic banks (deterministic from seeds; nothing stored on disk)\nEvery patch comes from `SeismicSynthesizer.section(seed)` + `patches(...)`. The target is `reflectivity_padded[:, 40:168]`; for the first sections the exact Q-gated forward operator applied to the padded reflectivity must reproduce `input_clean` (assertion)."))
C.append(code(r'''
def gen_bank(seeds, pps=PPS, check_first=2):
    syn = ss.SeismicSynthesizer(CFG, complexity=1.0); X, Y, meta = [], [], {k: [] for k in ("seed", "scale", "snr_db", "t0", "x0")}
    for n, sd in enumerate(seeds):
        arrays, params = syn.section(int(sd)); pa = syn.patches(arrays, params, np.random.default_rng(int(sd) + 10_000_000), pps)
        if not pa: continue
        if n < check_first:
            for i in range(2):
                y = ss.apply_q_operator(pa["reflectivity_padded"][i], pa["w_gates"][i], int(pa["t_start"][i]), G, "valid")
                assert np.abs(y - pa["input_clean"][i]).max() < 1e-4, "reflectivity patch is not aligned with the input patch"
        X.append(pa["input_noisy"]); Y.append(pa["reflectivity_padded"][:, M:M + P, :])
        for k in meta: meta[k].append(pa[k])
    return np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32), {k: np.concatenate(v) for k, v in meta.items()}
t0_ = time.time(); Xtr, Ytr, Mtr = gen_bank(SEEDS["train"]); print(f"train {Xtr.shape} in {time.time() - t0_:.0f} s")
Xva, Yva, Mva = gen_bank(SEEDS["val"]); Xte, Yte, Mte = gen_bank(SEEDS["test"]); print("val", Xva.shape, "test", Xte.shape, f"| total {time.time() - t0_:.0f} s")
assert not (set(Mtr["seed"]) & set(Mva["seed"])) and not (set(Mtr["seed"]) & set(Mte["seed"])) and not (set(Mva["seed"]) & set(Mte["seed"])), "section seeds overlap between splits"
P995_IN = float(np.percentile(np.abs(Xtr), 99.5))
def dstat(n, x, y): return dict(split=n, in_std=float(x.std()), in_abs_p99_5=float(np.percentile(np.abs(x), 99.5)), in_clipped=float((np.abs(x) > CLIP).mean()), refl_std=float(y.std()), refl_abs_p99_5=float(np.percentile(np.abs(y), 99.5)),
                                  frac_refl_pos_gt_0p5=float((y > .5).mean()), frac_refl_neg_lt_m0p5=float((y < -.5).mean()), snr_db_mean=0.0)
display(pd.DataFrame([dstat("train", Xtr, Ytr), dstat("val", Xva, Yva), dstat("test", Xte, Yte)]).drop(columns="snr_db_mean").round(4))
Xtr, Xva, Xte = [np.clip(a, -CLIP, CLIP) for a in (Xtr, Xva, Xte)]
'''))

C.append(code(r'''
def group_count(c):
    for g in [8, 4, 2, 1]:
        if c % g == 0: return g
    return 1
class ConvBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__(); self.block = nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(group_count(o), o), nn.ReLU(inplace=True), nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(group_count(o), o), nn.ReLU(inplace=True))
    def forward(self, x): return self.block(x)
class UNetSmall(nn.Module):      # identical to Stage 4 / 4B
    def __init__(self, in_channels=1, out_channels=1, base=16):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base); self.enc2 = ConvBlock(base, base * 2); self.enc3 = ConvBlock(base * 2, base * 4); self.pool = nn.MaxPool2d(2); self.bottleneck = ConvBlock(base * 4, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2); self.dec3 = ConvBlock(base * 8, base * 4); self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2); self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2); self.dec1 = ConvBlock(base * 2, base); self.out = nn.Conv2d(base, out_channels, 1)
    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1)); e3 = self.enc3(self.pool(e2)); b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], 1)); d2 = self.dec2(torch.cat([self.up2(d3), e2], 1)); d1 = self.dec1(torch.cat([self.up1(d2), e1], 1)); return self.out(d1)
@torch.no_grad()
def predict(model, x, bs=32):
    model.eval(); return np.concatenate([model(torch.from_numpy(x[i:i + bs, None].astype(np.float32)))[:, 0].numpy() for i in range(0, len(x), bs)])
def dil(m, t):
    if t == 0: return m
    o = m.copy()
    for s in range(1, t + 1): o[:, s:] |= m[:, :-s]; o[:, :-s] |= m[:, s:]
    return o
def metrics(true, pred, thr=0.5):
    e = pred - true; tp, tn = true > thr, true < -thr; pp, pn = pred > thr / 2, pred < -thr / 2; sig = tp | tn
    r = dict(L1=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())), corr=float(np.corrcoef(true.ravel(), pred.ravel())[0, 1]), R2=float(1 - (e ** 2).sum() / ((true - true.mean()) ** 2).sum()))
    r.update(pos_recall_tol1=float((tp & dil(pp, 1)).sum() / max(tp.sum(), 1)), neg_recall_tol1=float((tn & dil(pn, 1)).sum() / max(tn.sum(), 1)), sign_agreement=float((np.sign(pred[sig]) == np.sign(true[sig])).mean()),
             mean_pred_at_pos=float(pred[tp].mean()), mean_pred_at_neg=float(pred[tn].mean()), frac_pred_neg=float((pred < -0.05).mean()), frac_pred_pos=float((pred > 0.05).mean()))
    return r
model = UNetSmall(); assert sum(p.numel() for p in model.parameters()) == 483153
print("UNetSmall parameters:", sum(p.numel() for p in model.parameters()))
'''))

C.append(md("## 2. Training (validation only for selection; resumable - re-running this cell continues from the last finished epoch)"))
C.append(code(r'''
LR, WD, BATCH, ES_PAT, SCHED_PAT = 5e-4, 1e-5, 8, 5, 3
gen = torch.Generator().manual_seed(SEED)
loader = DataLoader(TensorDataset(torch.from_numpy(Xtr[:, None]), torch.from_numpy(Ytr[:, None])), batch_size=BATCH, shuffle=True, generator=gen, num_workers=0)
opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD); sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=SCHED_PAT, min_lr=1e-6); crit = nn.L1Loss()
NORM_DESC = dict(rule="input and target divided by the section RMS of the noisy input (generator 'scale'); inputs clipped to +/-5; F3: one RMS constant per inline", clip=CLIP, input_p99_5_train=P995_IN)
TCFG = dict(epochs_max=EPOCHS, lr=LR, weight_decay=WD, batch_size=BATCH, loss="L1", grad_clip=1.0, scheduler=f"ReduceLROnPlateau(0.5,{SCHED_PAT}) on val L1", early_stopping_patience_on_val_corr=ES_PAT, seed=SEED, n_train_sections=N_TRAIN, patches=int(len(Xtr)))
def save_ckpt(path, epoch, row, kind):
    torch.save(dict(model_state_dict=model.state_dict(), base_channels=16, input_channels=1, output_channels=1, normalization=NORM_DESC, training_config=TCFG, generator=PROV, epoch=epoch, selection=dict(kind=kind, val_corr=row["corr"], val_L1=row["L1"])), path)
RESUME = OUT / "resume_state.pt"; history = []; best_corr = -1.0; bad = 0; start = 1
if RESUME.exists():
    st = torch.load(RESUME, map_location="cpu", weights_only=False); model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); gen.set_state(st["gen"])
    history, best_corr, bad, start = st["history"], st["best_corr"], st["bad"], st["epoch"] + 1; print(f"RESUMED after epoch {st['epoch']} (best val corr {best_corr:.4f})")
else:
    row0 = metrics(Yva, predict(model, Xva)); print("untrained model, val corr %.4f" % row0["corr"])
epoch, t_start = start - 1, time.time()
for epoch in range(start, EPOCHS + 1):
    t0 = time.time(); model.train(); tl = n = 0
    for x, y in loader:
        opt.zero_grad(set_to_none=True); loss = crit(model(x), y)
        if not torch.isfinite(loss): raise RuntimeError("non-finite loss")
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tl += loss.item() * len(x); n += len(x)
    row = metrics(Yva, predict(model, Xva)); row.update(epoch=epoch, train_L1=tl / n, lr=opt.param_groups[0]["lr"], seconds=time.time() - t0); sched.step(row["L1"]); history.append(row); flag = ""
    if row["corr"] > best_corr + 1e-5: best_corr = row["corr"]; bad = 0; save_ckpt(OUT / "unet_4c_best.pt", epoch, row, "best_val_corr"); flag = " [best]"
    else: bad += 1
    json.dump(dict(training_config=TCFG, provenance=PROV, history=history), open(OUT / "training_history.json", "w"), indent=1)
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), gen=gen.get_state(), history=history, best_corr=best_corr, bad=bad, epoch=epoch), RESUME)
    print(f"ep {epoch:02d} trainL1 {row['train_L1']:.4f} valL1 {row['L1']:.4f} corr {row['corr']:.4f} R2 {row['R2']:.4f} pos/neg recall {row['pos_recall_tol1']:.3f}/{row['neg_recall_tol1']:.3f} lr {row['lr']:.1e} {row['seconds']:.0f}s{flag}", flush=True)
    if bad >= ES_PAT: print(f"early stop (no val-corr improvement for {ES_PAT} epochs)"); break
save_ckpt(OUT / "unet_4c_last.pt", epoch, history[-1], "last"); print("training finished: %d epochs, %.1f min in this session" % (len(history), (time.time() - t_start) / 60))
H = pd.DataFrame(history).set_index("epoch"); H.to_csv(OUT / "training_history.csv"); display(H.round(4).tail(8))
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8)); ax[0].plot(H.train_L1, label="train L1"); ax[0].plot(H.L1, label="val L1"); ax[0].legend(); ax[1].plot(H["corr"], label="val corr"); ax[1].plot(H["R2"], label="val R2"); ax[1].legend(); ax[2].plot(H.pos_recall_tol1, label="pos recall"); ax[2].plot(H.neg_recall_tol1, label="neg recall"); ax[2].legend()
for a in ax: a.set_xlabel("epoch"); a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "training_curves.png", dpi=120); plt.close(fig)
'''))

C.append(md("## 3. Final synthetic test (evaluated once) and a cross-domain reference\nThe 4B checkpoint (trained on the sparse 6.4.1 data, input normalized by the survey P99.5 rule) is run on the *same* test inputs after converting the input scale (`x / P99.5_train`), only to show how far the old training domain is from this one. Its outputs are in other units, so only scale-free metrics (correlation, sign agreement) are meaningful."))
C.append(code(r'''
ck = torch.load(OUT / "unet_4c_best.pt", map_location="cpu", weights_only=False); best = UNetSmall(); best.load_state_dict(ck["model_state_dict"], strict=True); best.eval()
print("selected checkpoint: epoch", ck["epoch"], "val corr %.4f" % ck["selection"]["val_corr"])
Pte = predict(best, Xte); TEST = metrics(Yte, Pte); Pte_flip = predict(best, -Xte)
TEST["antisymmetry_corr(pred(-x), -pred(x))"] = float(np.corrcoef(Pte_flip.ravel(), (-Pte).ravel())[0, 1])
pc = [np.corrcoef(a.ravel(), b.ravel())[0, 1] for a, b in zip(Yte, Pte)]; TEST.update(patch_corr_median=float(np.median(pc)), patch_corr_p10=float(np.percentile(pc, 10)))
print(json.dumps({k: round(v, 4) for k, v in TEST.items()}, indent=1))
CROSS = {}
p4b = ROOT / "notebooks/outputs/stage4b/unet_4b_best_signed.pt"
if p4b.exists():
    c4 = torch.load(p4b, map_location="cpu", weights_only=False); m4 = UNetSmall(); m4.load_state_dict(c4["model_state_dict"], strict=True); m4.eval()
    P4 = predict(m4, np.clip(Xte / P995_IN, -3, 3)); sig = np.abs(Yte) > 0.5
    CROSS["4B best_signed on the F3-like test set"] = dict(corr=float(np.corrcoef(P4.ravel(), Yte.ravel())[0, 1]), sign_agreement=float((np.sign(P4[sig]) == np.sign(Yte[sig])).mean()), frac_pred_nonzero_gt_0p05=float((np.abs(P4) > .05).mean()))
    CROSS["4C on the F3-like test set"] = dict(corr=TEST["corr"], sign_agreement=TEST["sign_agreement"], frac_pred_nonzero_gt_0p05=float((np.abs(Pte) > .05).mean()))
    display(pd.DataFrame(CROSS).T.round(4))
json.dump(dict(test=TEST, cross_domain=CROSS, selected_epoch=ck["epoch"]), open(OUT / "synthetic_test_metrics.json", "w"), indent=1)
'''))

C.append(md(r"""## 4. F3 IL 362 (read-only evaluation, no F3 data used in training or selection)
Same preprocessing rule as in training: 2 ms resampled section divided by its RMS, clip +/-5; tiled inference 128 x 128, stride 64, Hann taper (floor 0.05) as in the baseline notebook. The reconstruction uses the provisional statistical wavelet from `f3_reconstruction/` with one global fitted gain. **This wavelet is not calibrated; the metrics are in-sample consistency, not validation.** Reference: 4B best_signed with the baseline convention (P99.5 survey normalization)."""))
C.append(code(r'''
def origins(n, p=128, s=64):
    o = list(range(0, n - p + 1, s)); o += [n - p] if o[-1] != n - p else []; return o
@torch.no_grad()
def tiled(m, sec, p=128, s=64, floor=0.05):
    to, xo = origins(sec.shape[0], p, s), origins(sec.shape[1], p, s); co = [(a, b) for a in to for b in xo]
    pr = predict(m, np.stack([sec[a:a + p, b:b + p] for a, b in co]), 16); w1 = np.maximum(np.hanning(p), floor); w = np.outer(w1, w1); acc = np.zeros(sec.shape); ws = np.zeros(sec.shape)
    for q, (a, b) in zip(pr, co): acc[a:a + p, b:b + p] += q * w; ws[a:a + p, b:b + p] += w
    assert (ws > 0).all(); return (acc / ws).astype(np.float32)
f3dir = ROOT / "notebooks/outputs/f3_reconstruction"; z = np.load(f3dir / "il362_original_seismic.npz"); S_raw = z["seismic_2ms_raw"].astype(np.float64); valid = z["valid_trace_mask"]; t2 = z["times_2ms_ms"]; xl = z["crosslines"]
f3_norm_p995 = z["seismic_2ms_norm"].astype(np.float32); W2 = np.load(f3dir / "il362_selected_wavelet_2ms.npy"); HALF = len(W2) // 2; NT, NX = S_raw.shape
F3_SCALE = float(np.sqrt(np.mean(S_raw[:, valid] ** 2))); XF = np.clip(S_raw / F3_SCALE, -CLIP, CLIP).astype(np.float32)
print(f"F3 IL362 section RMS scale = {F3_SCALE:.1f}; normalized input: std {XF.std():.3f}, p99.5 {np.percentile(np.abs(XF), 99.5):.3f} (training inputs: std {Xtr.std():.3f}, p99.5 {P995_IN:.3f}); clipped {np.mean(np.abs(S_raw / F3_SCALE) > CLIP):.2e}")
R4C = tiled(best, XF); R4C_flip = tiled(best, -XF)
R4B = tiled(m4, f3_norm_p995) if p4b.exists() else None
INT = (np.arange(NT) >= HALF) & (np.arange(NT) < NT - HALF)
def fwd(R, w=W2): return fftconvolve(np.nan_to_num(R), w[:, None], mode="same", axes=0)
def fit_gain(S, S0): a, b = S[INT].astype(float), S0[INT].astype(float); return float((a * b).sum() / (b * b).sum())
def recon(S, R):
    S0 = fwd(R); g = fit_gain(S, S0); a, b = S[INT].astype(float), (g * S0)[INT].astype(float); res = a - b; ac, bc = a - a.mean(0), b - b.mean(0)
    tc = (ac * bc).sum(0) / (np.linalg.norm(ac, axis=0) * np.linalg.norm(bc, axis=0) + 1e-12)
    return dict(gain=g, corr_global=float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), corr_trace_median=float(np.median(tc)), residual_energy=float((res ** 2).sum() / (a ** 2).sum())), (g * S0).astype(np.float32)
def spec_share(R):
    x = np.nan_to_num(R[60:880]); fq = np.fft.rfftfreq(x.shape[0], 0.002); p = (np.abs(np.fft.rfft((x - x.mean(0)) * np.hanning(x.shape[0])[:, None], axis=0)) ** 2).mean(1)
    return dict(power_gt_80=float(p[fq > 80].sum() / p.sum()), power_gt_125=float(p[fq > 125].sum() / p.sum()))
def rstats(R):
    p995 = np.percentile(np.abs(R), 99.5); return dict(frac_pos_gt_5pct_of_p99_5=float((R > .05 * p995).mean()), frac_neg_gt_5pct_of_p99_5=float((R < -.05 * p995).mean()), std=float(R.std()), p99_5_abs=float(p995))
rows, RECON = [], {}
for name, R, S in [("4C (F3-like synthetic)", R4C, XF), ("4B best_signed (sparse 6.4.1 data)", R4B, f3_norm_p995)]:
    if R is None: continue
    m, rec = recon(S, R); RECON[name] = (R, rec, S); rows.append(dict(model=name, **m, **rstats(R), **spec_share(R)))
anti = float(np.corrcoef(R4C_flip.ravel(), (-R4C).ravel())[0, 1]); rows[0]["antisymmetry_corr"] = anti
F3T = pd.DataFrame(rows).set_index("model"); display(F3T.round(4).T); F3T.to_csv(OUT / "f3_il362_comparison.csv")
'''))
C.append(code(r'''
ti = (t2 >= 700) & (t2 <= 1300); xi = (xl >= 310) & (xl <= 560); ext = [xl[xi][0], xl[xi][-1], t2[ti][-1], t2[ti][0]]
names = list(RECON); fig, ax = plt.subplots(len(names), 4, figsize=(24, 4.6 * len(names)), sharex=True, sharey=True, constrained_layout=True); ax = np.atleast_2d(ax)
for r_, nm in enumerate(names):
    R, rec, S = RECON[nm]; lim = np.percentile(np.abs(R), 99.5); sl = np.percentile(np.abs(S), 99.5)
    for c_, (arr, ttl, l) in enumerate([(S, "original (normalized)", sl), (R, "predicted reflectivity", lim), (rec, "reconstruction R*W (provisional wavelet, fitted gain)", sl), (S - rec, "residual", sl)]):
        ax[r_, c_].imshow(arr[np.ix_(ti, xi)], aspect="auto", cmap="seismic", vmin=-l, vmax=l, extent=ext); ax[r_, c_].set_title(f"{nm}: {ttl}", fontsize=9)
for a in ax[-1]: a.set_xlabel("Crossline")
for a in ax[:, 0]: a.set_ylabel("TWT (ms)")
fig.savefig(OUT / "f3_il362_zoom_4c_vs_4b.png", dpi=110); plt.close(fig)
np.save(OUT / "il362_4c_predicted_reflectivity_unit-inputRMS.npy", R4C.astype(np.float32)); np.save(OUT / "il362_4c_reconstruction_fitted_gain.npy", RECON["4C (F3-like synthetic)"][1])
json.dump(dict(provenance=PROV, training=TCFG, normalization=NORM_DESC, f3_scale=F3_SCALE, checkpoint_sha256=sha(OUT / "unet_4c_best.pt"), selected_epoch=ck["epoch"], synthetic_test=TEST, f3_il362=F3T.round(5).to_dict("index"),
               note="F3 used only for read-only evaluation; wavelet provisional; metrics are in-sample consistency, not validation; 4C is NOT validated against wells (see compare_wells_all_models)"), open(OUT / "stage4c_summary.json", "w"), indent=1, default=float)
print("saved to", OUT)
'''))

nb = new_notebook(cells=C); nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, OUT_NB); print("written", OUT_NB)
if "--execute" in sys.argv:
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(HERE.parent)}}).execute(); nbf.write(nb, OUT_NB); print("executed")
