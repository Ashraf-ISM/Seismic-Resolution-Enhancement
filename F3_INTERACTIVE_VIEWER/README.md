# F3 Interactive Seismic Resolution Viewer

Isolated, read-only interactive tool for browsing **any inline (`IL 100–750`)** or **any crossline (`XL 300–1250`)** of the F3 North Sea 3D survey, running either the **upgraded Non-Stationary Hybrid-Q (`E4-OneSided` / `E4-TwoSided`)** model OR the **Stationary Stage 5 v2** model (both on frozen Stage 4C `UNetSmall`), and **drag-zooming** any portion of the original seismic section to view its matching enhanced seismic, estimated reflectivity (`R_est`), center-trace wiggle overlay, and local amplitude spectrum.

## Available Models / Wavelet Scenarios

- **`S1_HQ` (default):** Upgraded **Non-Stationary Hybrid-Q PG-Well (`E4-OneSided`)** — causal Kolsky–Futterman dispersion + Tikhonov-smoothed Welch spectral residual, smooth one-sided onset (`900–1100 ms`), automatic per-line `Q_eff` estimation.
- **`S2_HQ`:** Well-blind **Non-Stationary Hybrid-Q PG-Stat (`E4-OneSided`)**.
- **`S1_HQ_2S`:** Full-depth **Non-Stationary Hybrid-Q (`E4-TwoSided`, PG-Well)**.
- **`S1`:** **Stationary PG-Well (Stage 5 v2, 4-Well LSQ)** — F3 default baseline (`IL 352–372, 244, 442, 722` precomputed).
- **`S2`:** **Stationary PG-Stat (Stage 5 v2, Blind Statistical)**.

## Reflectivity Panel Display Modes (`3rd Panel Display`)

Because raw MAP reflectivity (`R_est`) is band-limited (`12–78 Hz`) and closely resembles polarity-flipped seismic, the viewer provides **4 selectable display modes** for the reflectivity panel (also available in the top Right Panel dropdown and CLI `--refl-view`):

1. **`sparse_peaks` (Default):** **Sparse Peak-Picked Reflectivity (Impulses)** — shows only signed vertical local extrema above an adjustable threshold (`|R| >= 0.40` default) on a pure white background, plus impulse stems on the center-trace overlay.
2. **`conf_masked`:** **Confidence-Masked Reflectivity (`R_mask`)** — uses the exact saved 6-scenario `R_mask` on `IL 362` (or fast local residual-SNR gating on any other live inline/crossline), blanking low-confidence oscillations to white.
3. **`rel_ai`:** **Relative Acoustic Impedance (`rAI`)** — vertical trace integration (`cumsum`) of `R_est` with a zero-phase `6 Hz` Butterworth high-pass filter, rendered in `RdYlBu_r` so rock layers appear as colored blocks (blue = low AI, red = high AI).
4. **`raw_refl`:** **Raw Band-Limited Reflectivity (`R_est`)** — unfiltered continuous reflectivity estimate.

> **Repository Safety:** All scripts, cached `.npz` files, and exported PNGs live strictly inside `F3_INTERACTIVE_VIEWER/`. Raw SEG-Y data, `unet_4c_best.pt`, and all Stage 4–6 outputs remain untouched (read-only).

---

## Quick Start

### 1. Interactive Web Studio (Recommended — Works in Any Browser)

```bash
cd /home/ashraf/Desktop/seismic_resolution_enhance
.venv/bin/python F3_INTERACTIVE_VIEWER/app_web.py --port 8765
```

Open `http://127.0.0.1:8765` in Chrome or Firefox:
- Switch between **Inline (`100–750`)** and **Crossline (`300–1250`)** and drag the slider (or click quick well jump buttons `F02-1`, `F03-2`, `F03-4`, `F06-1`).
- **Original Seismic** updates live (~40 ms per line). Already-precomputed inlines (`IL 352–372`, `IL 244`, `IL 442`, `IL 722`) and any previously cached lines load their **Enhanced Seismic** immediately.
- **Zoom & Enhance Selection:** Click and drag a rectangle directly on the **Original Seismic** panel.
  - If the full section is already cached, the zoomed Original, Enhanced Seismic, Reflectivity `R_est`, trace overlay, and spectrum appear instantaneously.
  - If the line is not cached yet, the engine automatically runs **physics-padded Stage 5 v2 enhancement** (`±140 ms` vertical collar + `±64 traces` lateral padding) on your selected zoom box in **~2 seconds**, or click **Enhance Full Section (~10 s)** to enhance and cache the whole line permanently in `cache/`.
- Click **Save High-Res PNG** anytime to export a 200-DPI side-by-side figure into `exports/`.

---

### 2. Native Linux Desktop Window (Matplotlib TkAgg GUI)

```bash
cd /home/ashraf/Desktop/seismic_resolution_enhance
.venv/bin/python F3_INTERACTIVE_VIEWER/app_desktop.py
```

Uses native Matplotlib `Slider`, `RadioButtons`, and `RectangleSelector` drag-zoom directly on the Original Seismic panel.

---

### 3. Command-Line High-Res Exporter (No GUI Needed)

```bash
# Full Inline 500 + zoomed region (Hybrid-Q default + sparse peak reflectivity)
.venv/bin/python F3_INTERACTIVE_VIEWER/cli_export.py \
  --mode inline --line 500 --scenario S1_HQ --refl-view sparse_peaks --peak-thresh 0.40 \
  --zoom-t 700 1250 --zoom-x 350 650

# Full Crossline 848 (passes well F03-2) + Relative Acoustic Impedance 3rd panel
.venv/bin/python F3_INTERACTIVE_VIEWER/cli_export.py \
  --mode crossline --line 848 --scenario S1_HQ --refl-view rel_ai \
  --zoom-t 600 1300 --zoom-x 250 650

# Fast (~2.5s) zoom-only enhancement on any uncached line with confidence mask
.venv/bin/python F3_INTERACTIVE_VIEWER/cli_export.py \
  --mode inline --line 480 --scenario S1_HQ --refl-view conf_masked \
  --zoom-t 700 1200 --zoom-x 400 700 --zoom-only
```

---

## Locked Scientific Settings Used

- **Model:** Frozen Stage 4C `UNetSmall` (`483,153` params, SHA-256 verified read-only).
- **Normalization:** Global F3 survey RMS `2482.72`, `no_clip`, fixed global prior scale `alpha_4c = 4.492018`.
- **Solver:** Stage 5 v2 `full_reg_tapered_edge_tvt` (`lam_tvt = 0.25`, `110` Adam iterations, `lr = 0.04`, `seed = 42`), zero energy above native `125 Hz` Nyquist via Ormsby `6–12–78–96 Hz` target wavelet.
- **Missing-trace handling:** Incomplete northern inlines (`IL 701–750`) and their intersecting crosslines (`18,586` missing grid nodes) are solved strictly over live contiguous traces and placed back on the regular coordinate grid with `NaN` masking (gray in plots, zero coordinate shift).
