# F3 North Sea Multi-Well Wavelet Extraction & Calibration Audit

Reproducible multi-well wavelet extraction, synthetic seismogram generation, phase/polarity evaluation, and uncertainty analysis across all four F3 North Sea wells (`F02-1`, `F03-2`, `F03-4`, `F06-1`) prior to Stage 5 physics-guided resolution enhancement.

**No existing project data, notebooks, or trained checkpoints (including Stage 4C) were modified.**

---

## 1. Directory Structure

```text
notebooks/audit/wavelet_calibration/
├── F3_Multiwell_Wavelet_Extraction_and_Calibration.ipynb   # Executed end-to-end authoritative notebook
├── README.md                                               # This document
├── run_manifest.json                                       # Seed, versions, SHA-256 hashes of all wavelets
├── scripts/
│   ├── data_audit.py                  # Task 1: SEG-Y, LAS curves, checkshots, OpendTect .wlt, wavelets
│   ├── statistical_wavelet.py         # Task 2: Autocorrelation-based zero-phase statistical wavelets
│   ├── synthetic_well_tie.py          # Tasks 3 & 4: Log QC, synthetics, single/joint/LOWO/nested LSQ wavelets
│   ├── evaluation_and_uncertainty.py  # Tasks 5 & 6: Phase x polarity grid, nulls, bootstrap, sensitivities
│   ├── plotting.py                    # 7 publication-quality figures (300 DPI)
│   ├── run_wavelet_calibration.py     # Deterministic end-to-end CLI runner (seed=42)
│   └── build_calibration_notebook.py  # Builds & executes the Jupyter notebook via nbclient
├── wavelets/                          # Extracted wavelets (.npy, .csv, .npz) at 4 ms and 2 ms + metadata JSON
├── synthetics/                        # Per-well QC'd reflectivity & synthetic seismograms (.npz, .csv)
├── tables/                            # 22 quantitative audit, evaluation, and uncertainty CSV/JSON tables
└── figures/                           # 7 publication-quality diagnostic figures (300 DPI PNG)
```

---

## 2. How to Reproduce

Run the full deterministic pipeline (≈ 15–20 s on CPU, `seed = 42`):

```bash
cd /home/ashraf/Desktop/seismic_resolution_enhance
MPLCONFIGDIR=/tmp/mpl .venv/bin/python notebooks/audit/wavelet_calibration/scripts/run_wavelet_calibration.py
```

Rebuild and execute the Jupyter notebook cleanly from top to bottom:

```bash
cd /home/ashraf/Desktop/seismic_resolution_enhance
mkdir -p /tmp/jup/{data,rt,cfg,ipy} /tmp/mpl
JUPYTER_DATA_DIR=/tmp/jup/data JUPYTER_RUNTIME_DIR=/tmp/jup/rt \
JUPYTER_CONFIG_DIR=/tmp/jup/cfg IPYTHONDIR=/tmp/jup/ipy MPLCONFIGDIR=/tmp/mpl \
.venv/bin/python notebooks/audit/wavelet_calibration/scripts/build_calibration_notebook.py --execute
```

---

## 3. Summary of Key Findings

### Task 1 — Data & Curve Inventory
- **SEG-Y (`data/f3/raw/Seismic_data.sgy`):** 600,515 traces, 462 samples, $\Delta t = 4\,\text{ms}$ ($4$–$1848\,\text{ms}$, Nyquist $125\,\text{Hz}$), int16. Polarity headers (`ImpulseSignalPolarity`, `VibratoryPolarity`) are `0` (undocumented). Traces are muted above $\sim 52\,\text{ms}$, preventing direct seabed polarity reading.
- **Physical LAS curves:** All four primary 2015 LAS files contain `RHOB` (kg/m³), `DT` (µs/m), `GR` (API), `PHIE`, `AI`, and `AI_REL`. Explicit `Vp`, `Vp_BLI`, `Vs_BLI`, `Density_BLI`, and `Litholog` curves are **absent** from all physical LAS files in the repository ($V_p = 10^6/\text{DT}$ is computed directly from sonic). `CALI` (caliper) and `DT:1`/`DT:2` exist **only** in `legacy_2006/F02-01_logs.las` (SHA-256 identical to the user-uploaded `F02-01_logs.las`). No raw VSP waveform file is present.
- **Critical Time–Depth findings:**
  - `F06-1` logs extend to $1700\,\text{m}$ while `Checkshot/F06-1_TD.txt` ends at **$1261.34\,\text{m}$** ($1221\,\text{ms}$). Enforcing checkshot depth bounds removes 2,924 extrapolated interfaces in `F06-1` (and 1,384 in `F03-2` below $1932\,\text{m}$) that previously introduced $8$–$12\,\text{ms}$ deep timing errors.
  - `F03-4` has a **$4.1\,\text{m}$ KB datum conflict**: `30.0 m` in LAS/`.track` vs `34.1 m` in `Checkshot/F03-4_TD.txt`, `.well`, and `.wlt` ($\approx 4\,\text{ms} \approx 65$–$84^\circ$ apparent phase rotation at $45$–$58\,\text{Hz}$).
  - `Checkshot/*_TD.txt` knots match formation marker depths and show non-physical velocity zigzags (`max |d_drift|` = $18.1\,\text{ms}$ in `F02-1`, $25.2\,\text{ms}$ in `F06-1`). By contrast, OpendTect's stored `WellInfo/*.wlt` matches pure integrated sonic over $600$–$1300\,\text{m}$ with $\sigma = 0.003$–$0.313\,\text{ms}$ (`F02-1`/`F03-2`/`F03-4`) and a smooth $6.5\,\text{ms}$ drift in `F06-1` (no stretch-and-squeeze), though its top anchor originates from OpendTect.
  - Both **TDR-A (`checkshot_sonic_drift`, checkshot-bounded)** and **TDR-B (`opendtect_wlt`)** are therefore reported side by side throughout.
- **Existing OpendTect wavelet:** `data/f3/raw/opendtect/Seismics/stat_120.wvlt` ($L=31, 4\,\text{ms}$) has a **negative central peak** (`-170389`), consistent with reversed polarity.

### Task 2 — Autocorrelation Statistical Wavelets
- Primary pooled extraction (`600–1300 ms`, 484 traces across 4 × 11×11 well neighborhoods, $L = 31 = 124\,\text{ms}$): peak $59.8\,\text{Hz}$, $-6\,\text{dB}$ band $8.8$–$72.8\,\text{Hz}$, centroid $44.6\,\text{Hz}$.
- Method cross-checks: ACF vs Welch PSD $r = 0.9952$; $5\times 5$ vs $11\times 11$ aperture $r = 0.9998$; vs OpendTect `-stat_120.wvlt` $r = 0.9774$; vs previous survey-wide `wavelet_statistical_F3.npy` $r = 0.9947$.
- Lateral similarity across the four wells in `600–1300 ms` is high ($r = 0.918$–$0.987$ pairwise; $0.961$–$0.991$ vs pooled). Deeper windows (`1000–1700 ms`) show attenuation (centroid drops from $47.9\,\text{Hz}$ in `400–1200 ms` to $34.9\,\text{Hz}$ in `1000–1700 ms`).

### Tasks 3 & 4 — Blue Reflectivity & Independent-Well (LOWO) LSQ Wavelets
- Windowed-sinc resampling achieves `aliasing_rel_l2` $= 0.0011$–$0.0018$ (`corr = 1.0000`).
- Well reflectivity spectra are strongly **blue** across all four wells (centroid $67.2$–$88.0\,\text{Hz}$ vs $62.5\,\text{Hz}$ white), explaining why the statistical wavelet peaks near $60\,\text{Hz}$ whereas the well-based multi-well LSQ wavelet (which deconvolves reflectivity) peaks at **$35.2\,\text{Hz}$** (centroid $38.1\,\text{Hz}$, correlating $r = 0.873$ with `-stat_pooled`, $0.859$ with `-Ricker 35 Hz`, and $0.828$ with `stat_120.wvlt`).

| Metric (`600–1300 ms`, fixed $0\,\text{ms}$ shift) | TDR-A (`checkshot_sonic_drift`) | TDR-B (`opendtect_wlt`) |
|---|---:|---:|
| `-Stat pooled (0°)` mean $r$ across 4 wells | `+0.155` (F02-1 `+0.270*`, F06-1 `+0.422*`) | **`+0.405`** (4/4 wells `p <= 0.035`) |
| `-Stat pooled (0°)` Fisher combined two-sided $p$ | `0.0254` (2/4 wells $p<0.05$) | **`7.02e-5`** (4/4 wells $p<0.05$) |
| Cross-well best phase circular mean / resultant $R$ / Rayleigh $p$ | `+172.5°` / `R = 0.430` / `p = 0.504` | **`+175.8°`** / **`R = 0.943`** / **`p = 0.017`** |
| Single-well LSQ pairwise wavelet correlation (mean [min, max]) | `+0.073` [`-0.37`, `+0.49`] | **`+0.561`** [`+0.31`, `+0.85`] |
| **LOWO LSQ** (fixed reg, strictly out-of-well) mean $r$ | `-0.026` (fails cross-well transfer) | **`+0.426`** (`+0.418, +0.243, +0.543, +0.503`; 4/4 $p \le 0.021$) |
| **Nested LOWO LSQ** (zero hyperparam leakage) mean $r$ | `-0.051` | **`+0.427`** (`+0.418, +0.280, +0.513, +0.497`; 4/4 $p \le 0.021$) |
| LOWO wavelet pairwise stability (mean [min, max]) | `0.677` [`0.40`, `0.94`] | **`0.940`** [`0.89`, `0.96`] |

### Tasks 5 & 6 — Uncertainty Highlights
- **TDR uncertainty dominates phase identifiability:** At $40$–$58\,\text{Hz}$, just $\pm 2$–$4\,\text{ms}$ of TDR error equals $\pm 29$–$84^\circ$ of apparent constant-phase rotation ($\Delta\phi = 360^\circ f \Delta t$).
- **Time-window dependence is strong:** Ties are consistent and significant in the clinoform target (`600–1300 ms`), but break down or shift by $8$–$20\,\text{ms}$ in the deep interval (`1300–1800 ms`).
- **Seismic-only kurtosis phase audit (`notebooks/audit/polarity/`):** Previously found weak phase identifiability ($+23^\circ$ to $+48^\circ \pmod{180^\circ}$, Rayleigh $p = 0.066$, block SD $30$–$65^\circ$) and zero polarity identifiability.

---

## 4. Recommendations (A, B, C, D)

### A. Can a common survey-wide wavelet be established?
**Conditionally / provisionally only — NOT fully calibrated.** The amplitude spectrum is laterally consistent across the four wells in `600–1300 ms`, and under the unstretched sonic TDR (`opendtect_wlt`) a common well-based LSQ wavelet (~$35\,\text{Hz}$ peak, reversed polarity) generalizes significantly to all four independent held-out wells (`mean LOWO r = +0.426`, 4/4 wells $p \le 0.021$). However, cross-well transfer fails under the raw `Checkshot/*_TD.txt` TDR (`mean LOWO r = -0.026`), deep intervals (`>1300 ms`) attenuate and shift, and 3/4 wells lack calipers.

### B. Can phase and polarity be resolved?
- **Polarity:** **Strongly favours REVERSED polarity** (positive AI jump $\to$ trough) across three independent lines of evidence (`checkshot_sonic_drift` F02-1 & F06-1, `opendtect_wlt` 4/4 wells + 4/4 LOWO wavelets, and OpendTect `stat_120.wvlt`), but remains **provisional** because SEG-Y headers are unset, seabed is muted, and 3/4 wells lack calipers.
- **Phase:** **Only bounded, not tightly identifiable.** Under `opendtect_wlt` (`600–1300 ms`), phase clusters near $180^\circ \pm 30^\circ$ (circular mean $+175.8^\circ$, SD $19.5^\circ$, LOWO $\phi_0 \in [+164^\circ, +173^\circ]$ and $-149^\circ$); under `checkshot_sonic_drift`, phase is unidentifiable ($R = 0.43, p = 0.50$).

### C. Scenarios retained for Stage 5 physics-guided adaptation
Retain a **compact, explicit scenario set** (both $4\,\text{ms}$ and polyphase-upsampled $2\,\text{ms}$ wavelets are exported in `wavelets/`):
1. **Scenario 1 (Primary reversed, $0^\circ$, well-based LSQ spectrum):** `well_lsq_joint_opendtect_wlt_600_1300ms_2ms.npy` (~$35\,\text{Hz}$ peak, reversed polarity near zero phase — highest independent LOWO generalization).
2. **Scenario 2 (Primary reversed, $0^\circ$, statistical broadband spectrum):** `-stat_pooled_600_1300ms_2ms.npy` (~$60\,\text{Hz}$ peak — tests sensitivity to blue-reflectivity spectral bias).
3. **Scenario 3 (Phase-uncertainty bracket, reversed $\pm 30^\circ$):** Scenario 1/2 rotated by $-30^\circ$ and $+30^\circ$ (brackets residual TDR/phase uncertainty and seismic kurtosis range).
4. **Scenario 4 (Polarity-flip falsification control, normal $+0^\circ$):** `+stat_pooled_600_1300ms_2ms.npy` (positive peak) — kept explicitly so Stage 5 tests whether physics-guided adaptation distinguishes polarity.

### D. Additional data required to reduce uncertainty
1. Caliper logs (`CALI`, bit size, `DRHO`) for `F03-2`, `F03-4`, and `F06-1`.
2. Original raw checkshot / VSP surveys (and full-waveform VSP if available) plus provenance of `Checkshot/*_TD.txt` vs `WellInfo/*.wlt`.
3. Resolution of the `F03-4` KB/datum discrepancy ($34.1\,\text{m}$ vs $30.0\,\text{m}$).
4. Seismic processing report documenting SEG-Y polarity and phase convention.
5. Unmuted shallow seismic traces retaining the seabed (water-bottom) reflection.
6. Audited, consistent marker-to-horizon tables (resolving `FS7` and `MFS4` discrepancies between `Tops` and OpendTect `.wlm`).
