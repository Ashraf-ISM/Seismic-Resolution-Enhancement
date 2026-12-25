"""Builds (and optionally executes) notebooks/Stage_4B_Resume_and_Audit_Training_6_4_1.ipynb."""
import sys
from pathlib import Path
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell as md, new_code_cell as code

HERE = Path(__file__).resolve().parent
OUT = Path("/tmp/smoke_stage4b.ipynb") if "--smoke" in sys.argv else HERE.parent / "Stage_4B_Resume_and_Audit_Training_6_4_1.ipynb"
cells = []

cells.append(md("""# Stage 4B - Resume and audit training on the corrected 6.4.1 dataset

Continues `outputs/stage4_upgraded/unet_stage6_4_1_last.pt` (40 epochs, not converged: best epoch = last epoch, val L1 still falling).
This notebook does **not** modify Stage 4 or any existing checkpoint; everything is written to `notebooks/outputs/stage4b/`.

## Protocol (fixed before running)
* Data: `notebooks/outputs/stage6_4_1/corrected_dataset`, same `normalization.json`. Training and validation arrays only are loaded until training has finished; `ordinary_test` and `thin_bed_test` are loaded for the first time in the *final evaluation* section, evaluated once.
* Optimisation: up to 40 more epochs, Adam lr 2.5e-4, weight decay 1e-5, L1 loss, batch 8, grad-clip 1.0, `ReduceLROnPlateau(factor 0.5, patience 3)` stepped on val L1 (same as the original run), seed 42, deterministic algorithms requested.
* "patience 10" is interpreted as **early-stopping patience on the selection metric** (10 epochs without improvement).
* Per-epoch validation metrics: L1, RMSE, Pearson, R2, pos_recall, neg_recall (thr 0.5, prediction beyond 0.25; strict and +/-1 sample time tolerance), mean_pred_at_pos/neg, fraction of predictions below -0.01.
* **Selection metric (documented composite)** `S = val_Pearson + min(pos_recall_tol1, neg_recall_tol1)` (both in [0,1], equal weight). Three checkpoints are saved: best-by-S (`best_signed`), best-by-L1 (`best_l1`) and `last`. Best-by-Pearson-only epoch is also recorded for reference.
* Ablation 2.4 is run **only if** (a) H1 is supported (it was rejected in Phase 1) or (b) after training the validation `neg_recall_tol1 < 0.9 * pos_recall_tol1`. This is evaluated automatically below.
* Reflectivity units everywhere: normalized (divided by the train p99.5 target scale 0.0521)."""))

cells.append(code('''
import os, json, time, hashlib, platform, random, subprocess
from pathlib import Path
import numpy as np, pandas as pd, scipy, torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display

def find_root(p=Path.cwd().resolve()):
    for q in [p, *p.parents]:
        if (q / "pyproject.toml").exists() and (q / "seisres").is_dir(): return q
    raise FileNotFoundError("project root not found")
ROOT = find_root()
DATA = ROOT / "notebooks/outputs/stage6_4_1/corrected_dataset"
SRC_LAST = ROOT / "notebooks/outputs/stage4_upgraded/unet_stage6_4_1_last.pt"
SRC_BEST = ROOT / "notebooks/outputs/stage4_upgraded/unet_stage6_4_1_best.pt"
OLD_CKPT = ROOT / "notebooks/outputs/stage4/unet_synthetic_best.pt"
OUT = Path(os.environ.get("STAGE4B_OUT", ROOT / "notebooks/outputs/stage4b")); OUT.mkdir(parents=True, exist_ok=True)
NB_PATH = ROOT / "notebooks/Stage_4B_Resume_and_Audit_Training_6_4_1.ipynb"
SEED = 42
def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
seed_all(SEED); torch.use_deterministic_algorithms(True, warn_only=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
try: GIT = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
except Exception: GIT = "not a git repository (file hashes recorded instead)"
FILES = {n: sha(DATA / n) for n in ("train_patches.npz", "validation_patches.npz", "ordinary_test_patches.npz", "thin_bed_test_patches.npz", "normalization.json", "splits.json")}
PROV = dict(git_commit=GIT, dataset_sha256=FILES, source_checkpoint_sha256=dict(last=sha(SRC_LAST), best=sha(SRC_BEST)),
            notebook_sha256_at_start=sha(NB_PATH) if NB_PATH.exists() else None,
            env=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__, torch=torch.__version__,
                     threads=torch.get_num_threads()), seed=SEED)
print(json.dumps(PROV, indent=1))
'''))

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
class UNetSmall(nn.Module):   # identical to Stage 4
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
def load_ckpt(path):
    c = torch.load(path, map_location="cpu", weights_only=False)
    m = UNetSmall(base=int(c["base_channels"])); m.load_state_dict(c["model_state_dict"], strict=True); return m, c
@torch.no_grad()
def predict(model, x, bs=32):
    model.eval(); return np.concatenate([model(torch.from_numpy(x[i:i + bs, None].astype(np.float32)))[:, 0].numpy() for i in range(0, len(x), bs)])

norm = json.load(open(DATA / "normalization.json"))
IN_SCALE, TG_SCALE = norm["input_scale_train_abs_p99_5"], norm["target_scale_train_abs_p99_5"]
model, ck_last = load_ckpt(SRC_LAST)
assert ck_last["normalization"]["input_scale_train_abs_p99_5"] == IN_SCALE and ck_last["normalization"]["target_scale_train_abs_p99_5"] == TG_SCALE
splits = json.load(open(DATA / "splits.json"))
def load_split(name):
    z = np.load(DATA / f"{name}_patches.npz"); return z["seismic"].astype(np.float32), z["reflectivity"].astype(np.float32), z["coords"]
trX, trY, trC = load_split("train"); vaX, vaY, vaC = load_split("validation")
assert set(np.unique(trC[:, 0])) == set(splits["train_section_ids"]) and set(np.unique(vaC[:, 0])) == set(splits["validation_section_ids"])
assert not set(np.unique(trC[:, 0])) & set(np.unique(vaC[:, 0]))
print("train", trX.shape, "val", vaX.shape, "| test sets not loaded yet")
'''))

cells.append(code('''
def dil(m, t):
    if t == 0: return m
    o = m.copy()
    for s in range(1, t + 1): o[:, s:] |= m[:, :-s]; o[:, :-s] |= m[:, s:]
    return o
def polarity_report(true, pred, thr=0.5, tol=0):
    tp, tn = true > thr, true < -thr; pp, pn = pred > thr / 2, pred < -thr / 2; sig = tp | tn
    return dict(mean_pred_at_pos=float(pred[tp].mean()), mean_pred_at_neg=float(pred[tn].mean()),
        pos_recall=float((tp & dil(pp, tol)).sum() / max(tp.sum(), 1)), neg_recall=float((tn & dil(pn, tol)).sum() / max(tn.sum(), 1)),
        precision_pos=float((pp & dil(tp, tol)).sum() / max(pp.sum(), 1)), precision_neg=float((pn & dil(tn, tol)).sum() / max(pn.sum(), 1)),
        sign_agreement=float((np.sign(pred[sig]) == np.sign(true[sig])).mean()), frac_pred_below_m0p01=float((pred < -0.01).mean()))
def glob_metrics(true, pred):
    e = pred - true
    return dict(L1=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())), corr=float(np.corrcoef(true.ravel(), pred.ravel())[0, 1]),
                R2=float(1 - (e ** 2).sum() / ((true - true.mean()) ** 2).sum()))
def val_row(true, pred):
    g = glob_metrics(true, pred); s0 = polarity_report(true, pred, 0.5, 0); s1 = polarity_report(true, pred, 0.5, 1)
    row = dict(val_L1=g["L1"], val_RMSE=g["RMSE"], val_corr=g["corr"], val_R2=g["R2"],
               pos_recall=s0["pos_recall"], neg_recall=s0["neg_recall"], pos_recall_tol1=s1["pos_recall"], neg_recall_tol1=s1["neg_recall"],
               mean_pred_at_pos=s0["mean_pred_at_pos"], mean_pred_at_neg=s0["mean_pred_at_neg"], frac_pred_below_m0p01=s0["frac_pred_below_m0p01"])
    row["S"] = row["val_corr"] + min(row["pos_recall_tol1"], row["neg_recall_tol1"]); return row
base_row = val_row(vaY, predict(model, vaX)); base_row["epoch"] = 0
print("epoch 0 = unet_stage6_4_1_last.pt on validation:"); print(pd.Series(base_row).round(4).to_string())
'''))

cells.append(md("## Training (validation only is used for selection)"))
cells.append(code('''
from torch.utils.data import TensorDataset, DataLoader
EPOCHS, LR, WD, BATCH, ES_PATIENCE, SCHED_PATIENCE = int(os.environ.get("STAGE4B_EPOCHS", 40)), 2.5e-4, 1e-5, 8, 10, 3
gen = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(TensorDataset(torch.from_numpy(trX[:, None]), torch.from_numpy(trY[:, None])), batch_size=BATCH, shuffle=True, generator=gen, num_workers=0)
opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=SCHED_PATIENCE, min_lr=1e-6)
crit = nn.L1Loss()
TCFG = dict(epochs_max=EPOCHS, lr=LR, weight_decay=WD, batch_size=BATCH, loss="L1", grad_clip=1.0, scheduler=f"ReduceLROnPlateau(0.5,{SCHED_PATIENCE}) on val L1",
            early_stopping_patience_on_S=ES_PATIENCE, seed=SEED, resumed_from="unet_stage6_4_1_last.pt (40 epochs)", selection_metric="S = val_corr + min(pos_recall_tol1, neg_recall_tol1)")
def save_ckpt(path, epoch, row, kind):
    torch.save(dict(model_state_dict=model.state_dict(), base_channels=16, input_channels=1, output_channels=1, normalization=norm, training_config=TCFG,
                    epoch=epoch, global_epoch_including_first_40=40 + epoch, selection_metric=dict(name="S", value=row["S"], kind=kind, val_corr=row["val_corr"], val_L1=row["val_L1"]),
                    provenance=PROV), path)
history = [base_row]; best_S = base_row["S"]; best_L1 = base_row["val_L1"]; bad = 0; t_start = time.time(); start_epoch = 1
RESUME = OUT / "resume_state.pt"       # written after every epoch; re-running this cell after an interruption continues from the last finished epoch
if RESUME.exists():
    st = torch.load(RESUME, map_location="cpu", weights_only=False)
    model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); gen.set_state(st["gen"])
    history, best_S, best_L1, bad, start_epoch = st["history"], st["best_S"], st["best_L1"], st["bad"], st["epoch"] + 1
    print(f"RESUMED from the state saved after epoch {st['epoch']} (best S {best_S:.4f}, best val L1 {best_L1:.5f})")
else:
    save_ckpt(OUT / "unet_4b_best_signed.pt", 0, base_row, "best_signed (epoch 0 = resumed weights)"); save_ckpt(OUT / "unet_4b_best_l1.pt", 0, base_row, "best_l1 (epoch 0 = resumed weights)")
epoch, row = start_epoch - 1, history[-1]
for epoch in range(start_epoch, EPOCHS + 1):
    t0 = time.time(); model.train(); tl = 0.0; n = 0
    for x, y in train_loader:
        opt.zero_grad(set_to_none=True); loss = crit(model(x), y)
        if not torch.isfinite(loss): raise RuntimeError("non-finite loss")
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tl += loss.item() * len(x); n += len(x)
    row = val_row(vaY, predict(model, vaX)); row.update(epoch=epoch, train_L1=tl / n, lr=opt.param_groups[0]["lr"], seconds=time.time() - t0)
    sched.step(row["val_L1"]); history.append(row)
    flag = ""
    if row["S"] > best_S + 1e-6: best_S = row["S"]; bad = 0; save_ckpt(OUT / "unet_4b_best_signed.pt", epoch, row, "best_signed"); flag += " [best S]"
    else: bad += 1
    if row["val_L1"] < best_L1 - 1e-9: best_L1 = row["val_L1"]; save_ckpt(OUT / "unet_4b_best_l1.pt", epoch, row, "best_l1"); flag += " [best L1]"
    json.dump(dict(training_config=TCFG, provenance=PROV, history=history), open(OUT / "training_history.json", "w"), indent=1)
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), gen=gen.get_state(), history=history, best_S=best_S, best_L1=best_L1, bad=bad, epoch=epoch), RESUME)
    print(f"ep {epoch:02d} trainL1 {row['train_L1']:.5f} valL1 {row['val_L1']:.5f} corr {row['val_corr']:.4f} R2 {row['val_R2']:.4f} "
          f"pos/neg rec(tol1) {row['pos_recall_tol1']:.3f}/{row['neg_recall_tol1']:.3f} S {row['S']:.4f} lr {row['lr']:.2e} {row['seconds']:.0f}s{flag}", flush=True)
    if bad >= ES_PATIENCE: print(f"early stop: no S improvement for {ES_PATIENCE} epochs"); break
save_ckpt(OUT / "unet_4b_last.pt", epoch, row, "last")
print("done in %.1f min, epochs run: %d" % ((time.time() - t_start) / 60, epoch))
'''))

cells.append(code('''
H = pd.DataFrame(history).set_index("epoch"); H.to_csv(OUT / "training_history.csv"); display(H.round(4).tail(12))
tr_ = H.iloc[1:]
sp = lambda a, b: float(pd.Series(a).corr(pd.Series(b), method="spearman"))
SEL = dict(best_epoch_S=int(H.S.idxmax()), best_epoch_L1=int(H.val_L1.idxmin()), best_epoch_corr=int(H.val_corr.idxmax()),
           S_start=float(H.S.iloc[0]), S_best=float(H.S.max()), corr_start=float(H.val_corr.iloc[0]), corr_best=float(H.val_corr.max()),
           L1_start=float(H.val_L1.iloc[0]), L1_best=float(H.val_L1.min()), spearman_valL1_vs_S=sp(tr_.val_L1, tr_.S), spearman_valL1_vs_corr=sp(tr_.val_L1, tr_.val_corr),
           epochs_run=int(H.index.max()), S_improved_in_last_5_epochs=bool(H.S.iloc[-5:].max() > H.S.iloc[:-5].max() + 1e-6))
print(json.dumps(SEL, indent=1)); json.dump(SEL, open(OUT / "selection_analysis.json", "w"), indent=1)
fig, ax = plt.subplots(1, 3, figsize=(17, 4))
ax[0].plot(H.index, H.val_L1, label="val L1"); ax[0].plot(H.index[1:], H.train_L1.iloc[1:], label="train L1"); ax[0].set(title="L1", xlabel="epoch (after resume)"); ax[0].legend()
ax[1].plot(H.index, H.val_corr, label="val Pearson"); ax[1].plot(H.index, H.val_R2, label="val R2"); ax[1].set(title="correlation / R2", xlabel="epoch"); ax[1].legend()
ax[2].plot(H.index, H.pos_recall_tol1, label="pos_recall tol1"); ax[2].plot(H.index, H.neg_recall_tol1, label="neg_recall tol1"); ax[2].plot(H.index, H.S / 2, label="S/2"); ax[2].set(title="recalls", xlabel="epoch"); ax[2].legend()
for a in ax: a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "training_curves.png", dpi=120); plt.close(fig)
best, ckb = load_ckpt(OUT / "unet_4b_best_signed.pt"); pv = predict(best, vaX); vb = val_row(vaY, pv)
ratio = vb["neg_recall_tol1"] / max(vb["pos_recall_tol1"], 1e-9)
ABL = dict(h1_supported=False, val_neg_over_pos_recall_tol1=float(ratio), neg_clearly_worse=bool(ratio < 0.9)); ABL["run_ablation_2_4"] = ABL["neg_clearly_worse"] or ABL["h1_supported"]
print("best_signed checkpoint epoch", ckb["epoch"], "| validation:", {k: round(v, 4) for k, v in vb.items()}); print("Ablation condition:", ABL)
json.dump(dict(best_signed_val=vb, ablation_condition=ABL), open(OUT / "best_signed_validation_and_ablation_condition.json", "w"), indent=1)
'''))

cells.append(md("## FINAL evaluation - ordinary_test and thin_bed_test, evaluated once (no selection or tuning from here on)\nThe old Stage 4 checkpoint is evaluated on the same data by re-scaling its input/output (input x * 0.08647/0.09300, clip +/-3; output * 0.06051/0.05210) - a cross-dataset diagnostic only. The 6.4.1 reference is `unet_stage6_4_1_last.pt` (= best, identical weights)."))
cells.append(code('''
oX, oY, oC = load_split("ordinary_test"); tX, tY, tC = load_split("thin_bed_test")
assert set(np.unique(oC[:, 0])) == set(splits["ordinary_test_section_ids"]) and set(np.unique(tC[:, 0])) == set(splits["thin_bed_test_section_ids"])
old, ck_old = load_ckpt(OLD_CKPT); OS, OT = ck_old["normalization"]["input_scale_train_abs_percentile_99_5"], ck_old["normalization"]["target_scale_train_abs_percentile_99_5"]
def pred_old(x): return predict(old, np.clip(x * IN_SCALE / OS, -3, 3)) * (OT / TG_SCALE)
MODELS = {"old Stage 4 (cross-dataset, rescaled)": lambda x: pred_old(x), "6.4.1 (40 ep)": lambda x: predict(load_ckpt(SRC_LAST)[0], x),
          "4B best_signed": lambda x: predict(load_ckpt(OUT / "unet_4b_best_signed.pt")[0], x), "4B best_l1": lambda x: predict(load_ckpt(OUT / "unet_4b_best_l1.pt")[0], x),
          "4B last": lambda x: predict(load_ckpt(OUT / "unet_4b_last.pt")[0], x)}
PRED = {}; rows = []
for mname, fn in MODELS.items():
    for sname, (X, Y) in {"ordinary_test": (oX, oY), "thin_bed_test": (tX, tY)}.items():
        P = fn(X); PRED[(mname, sname)] = P; g = glob_metrics(Y, P); s0 = polarity_report(Y, P, 0.5, 0); s1 = polarity_report(Y, P, 0.5, 1)
        pcs = []
        for a, b in zip(Y, P):
            pcs.append(np.corrcoef(a.ravel(), b.ravel())[0, 1] if a.std() > 0 and b.std() > 0 else np.nan)
        rows.append(dict(model=mname, set=sname, **g, patch_corr_median=float(np.nanmedian(pcs)), patch_corr_p10=float(np.nanpercentile(pcs, 10)),
                         pos_recall=s0["pos_recall"], neg_recall=s0["neg_recall"], pos_recall_tol1=s1["pos_recall"], neg_recall_tol1=s1["neg_recall"],
                         precision_pos_tol1=s1["precision_pos"], precision_neg_tol1=s1["precision_neg"], mean_pred_at_pos=s0["mean_pred_at_pos"],
                         mean_pred_at_neg=s0["mean_pred_at_neg"], sign_agreement=s0["sign_agreement"], frac_pred_below_m0p01=s0["frac_pred_below_m0p01"]))
FINAL = pd.DataFrame(rows); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); display(FINAL.round(4))
FINAL.to_csv(OUT / "final_test_metrics.csv", index=False); json.dump(rows, open(OUT / "final_test_metrics.json", "w"), indent=1)
'''))

cells.append(code('''
# thin-bed event metrics on stitched full sections (same disjoint-window protocol as Corrected_Final_Thin_Bed_Evaluation)
Rfull = np.load(DATA / "reflectivity.npy", mmap_mode="r"); TOP = np.load(DATA / "thin_bed_top_samples.npy"); BOT = np.load(DATA / "thin_bed_bottom_samples.npy")
meta = pd.read_csv(DATA / "section_metadata.csv"); thin_meta = meta[meta.is_thin_bed_test.astype(bool)]
def stitch(preds, coords, nt=512, nx=256, p=128, floor=0.05):
    w1 = np.maximum(np.hanning(p), floor); w = np.outer(w1, w1); out = {}
    for s in sorted(set(coords[:, 0].tolist())):
        acc = np.zeros((nt, nx)); ws = np.zeros((nt, nx))
        for i in np.flatnonzero(coords[:, 0] == s):
            _, t0, x0 = coords[i]; acc[t0:t0 + p, x0:x0 + p] += preds[i] * w; ws[t0:t0 + p, x0:x0 + p] += w
        out[int(s)] = acc / ws
    return out
def windows(top, base, n, r=2.0):
    mid = 0.5 * (top + base); tl = max(0, int(np.ceil(top - r))); th = min(n - 1, int(np.floor(mid))); bl = max(0, int(np.floor(mid)) + 1); bh = min(n - 1, int(np.floor(base + r)))
    return np.arange(tl, th + 1), np.arange(bl, bh + 1)
def pick(tr, idx): j = int(np.argmax(np.abs(tr[idx]))); return idx[j], tr[idx][j]
AMP_RESOLVED = 0.25; TOL = 1.0; trows = []
for mname in MODELS:
    st = stitch(PRED[(mname, "thin_bed_test")], tC)
    for sid in thin_meta.section_id.astype(int):
        spacing = int(thin_meta.loc[thin_meta.section_id == sid, "thin_bed_spacing_requested_samples"].iloc[0]); truth = np.asarray(Rfull[sid]) / TG_SCALE; pr = st[sid]
        for ix in range(256):
            tw, bw = windows(float(TOP[sid, ix]), float(BOT[sid, ix]), 512); res = {}
            for nm, w in (("top", tw), ("base", bw)):
                gi, ga = pick(truth[:, ix], w); pi, pa = pick(pr[:, ix], w)
                res[nm] = (abs(pi - gi), np.sign(pa) == np.sign(ga), abs(pa), abs(pi - TOP[sid, ix] if nm == "top" else pi - BOT[sid, ix]))
            ok = lambda r_: r_[0] <= TOL and r_[1]
            trows.append(dict(model=mname, section=sid, spacing=spacing, top_err=res["top"][0], base_err=res["base"][0], top_pol=res["top"][1], base_pol=res["base"][1],
                              pair_success=ok(res["top"]) and ok(res["base"]), resolved=(res["top"][2] > AMP_RESOLVED and res["base"][2] > AMP_RESOLVED and res["top"][1] and res["base"][1]),
                              merged_or_missing=not (res["top"][2] > AMP_RESOLVED and res["base"][2] > AMP_RESOLVED)))
TB = pd.DataFrame(trows); sec = TB.groupby(["model", "spacing", "section"]).agg(pair_success=("pair_success", "mean"), resolved=("resolved", "mean"), merged_or_missing=("merged_or_missing", "mean"),
      top_err=("top_err", "mean"), base_err=("base_err", "mean"), top_pol=("top_pol", "mean"), base_pol=("base_pol", "mean")).reset_index()
THIN = sec.groupby(["model", "spacing"]).agg(pair_success_mean=("pair_success", "mean"), pair_success_sd=("pair_success", "std"), resolved_mean=("resolved", "mean"),
      merged_or_missing_mean=("merged_or_missing", "mean"), top_pick_err_mean=("top_err", "mean"), base_pick_err_mean=("base_err", "mean"),
      top_polarity=("top_pol", "mean"), base_polarity=("base_pol", "mean"), n_sections=("section", "nunique")).reset_index()
THIN.to_csv(OUT / "thin_bed_event_metrics.csv", index=False); display(THIN.round(3))
print(THIN.pivot(index="spacing", columns="model", values="pair_success_mean").round(3)); print(THIN.pivot(index="spacing", columns="model", values="resolved_mean").round(3))
'''))

cells.append(code('''
SUM = FINAL[FINAL.set == "ordinary_test"].set_index("model")[["corr", "L1", "RMSE", "R2", "pos_recall_tol1", "neg_recall_tol1", "sign_agreement", "frac_pred_below_m0p01"]].round(4)
SUMT = FINAL[FINAL.set == "thin_bed_test"].set_index("model")[["corr", "L1", "RMSE", "R2", "pos_recall_tol1", "neg_recall_tol1", "sign_agreement"]].round(4)
print("ORDINARY TEST"); print(SUM.to_string()); print("THIN-BED TEST (patches)"); print(SUMT.to_string())
SUM.to_csv(OUT / "summary_table_ordinary_test.csv"); SUMT.to_csv(OUT / "summary_table_thin_bed_test.csv")
json.dump(dict(provenance=PROV, selection=SEL, ablation_condition=ABL), open(OUT / "run_provenance.json", "w"), indent=1, default=str); print("saved to", OUT)
'''))

nb = new_notebook(cells=cells); nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, OUT); print("written", OUT)
if "--execute" in sys.argv:
    from nbclient import NotebookClient
    c = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(HERE.parent)}}); c.execute(); nbf.write(nb, OUT); print("executed")
