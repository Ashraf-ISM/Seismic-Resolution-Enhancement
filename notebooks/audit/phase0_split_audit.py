import numpy as np, json, hashlib
from pathlib import Path
D = Path("notebooks/outputs/stage6_4_1/corrected_dataset")
names = {"train":"train_patches","validation":"validation_patches","ordinary_test":"ordinary_test_patches","thin_bed_test":"thin_bed_test_patches"}
sec = {}
for k,f in names.items():
    c = np.load(D/f"{f}.npz")["coords"]
    sec[k] = set(np.unique(c[:,0]).tolist())
    print(f"{k:14s} n_patches={len(c)} sections min/max={c[:,0].min()}/{c[:,0].max()} n_unique={len(sec[k])} "
          f"col1 vals={np.unique(c[:,1]).tolist()} col2 vals={np.unique(c[:,2]).tolist()}")
    ppS = len(c)/len(sec[k]); print("   patches per section:", ppS)
ks = list(sec)
for i in range(len(ks)):
    for j in range(i+1,len(ks)):
        inter = sec[ks[i]] & sec[ks[j]]
        print(f"intersect {ks[i]}∩{ks[j]}: {sorted(inter)}"); assert not inter
sp = json.load(open(D/"splits.json"))
for a,b in [("train","train_section_ids"),("validation","validation_section_ids"),("ordinary_test","ordinary_test_section_ids"),("thin_bed_test","thin_bed_test_section_ids")]:
    assert sec[a]==set(sp[b]), a
print("coords sections match splits.json: OK")
# verify coords[:,1:] meaning: patch = reflectivity[sid, t0:t0+128, x0:x0+128]/target_scale
R = np.load(D/"reflectivity.npy", mmap_mode="r"); S=np.load(D/"seismic_noisy.npy", mmap_mode="r")
norm=json.load(open(D/"normalization.json")); 
for k,f in names.items():
    z=np.load(D/f"{f}.npz"); c=z["coords"]; md=ms=0
    for i in range(0,len(c),max(1,len(c)//40)):
        sid,t0,x0=c[i]
        r=np.asarray(R[sid,t0:t0+128,x0:x0+128])/norm["target_scale_train_abs_p99_5"]
        s=np.clip(np.asarray(S[sid,t0:t0+128,x0:x0+128])/norm["input_scale_train_abs_p99_5"],-3,3)
        md=max(md,np.abs(r-z["reflectivity"][i]).max()); ms=max(ms,np.abs(s-z["seismic"][i]).max())
    print(f"{k}: max|refl diff|={md:.2e} max|seis diff|={ms:.2e}  (axis0=time t0, axis1=trace x0)")
