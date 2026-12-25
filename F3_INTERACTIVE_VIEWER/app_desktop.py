"""Native Desktop Matplotlib (TkAgg) Interactive Viewer for F3 Seismic Enhancement.

Launch directly on your Linux desktop:
    .venv/bin/python F3_INTERACTIVE_VIEWER/app_desktop.py

Features:
  - Toggle Inline (100-750) or Crossline (300-1250)
  - Drag Line Slider to browse F3 sections live
  - Choose Scenario: PG-Well (S1) or PG-Stat (S2)
  - Click & drag a rectangle on Original Seismic to zoom and show the matching
    Zoomed Original, Zoomed Enhanced Seismic, and Zoomed Reflectivity (R_est)
  - Enhance Full Line (~8-10 s, cached to disk) or Save High-Res PNG
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, RadioButtons, RectangleSelector, Slider
import numpy as np

VIEWER_DIR = Path(__file__).resolve().parent
if str(VIEWER_DIR) not in sys.path:
    sys.path.insert(0, str(VIEWER_DIR))

from f3_enhancement_engine import (  # noqa: E402
    DISPLAY_T_MAX,
    DISPLAY_T_MIN,
    EXPORT_DIR,
    F3EnhancementEngine,
    IL_MAX,
    IL_MIN,
    SCENARIO_LABELS,
    XL_MAX,
    XL_MIN,
    build_refl_view,
    export_comparison_figure,
)


class F3DesktopViewer:
    def __init__(self, engine: F3EnhancementEngine):
        self.engine = engine
        self.mode = "inline"
        self.line = 362
        self.scenario = "S1_HQ"
        self.refl_view = "sparse_peaks"
        self.peak_thresh = 0.40
        self.clip = 3.0
        self.cmap = "RdBu_r"
        self.zoom_box = None  # (x0, x1, t0, t1)
        self.orig_data = None
        self.full_res = None
        self.zoom_res = None
        self._zoom_rect_patches = []

        self._build_ui()
        self._update_full_view(reset_zoom=True)

    def _build_ui(self):
        self.fig = plt.figure(figsize=(16.5, 9.6))
        self.fig.patch.set_facecolor("#f8fafc")
        self.fig.canvas.manager.set_window_title("F3 Interactive Seismic Resolution Viewer")

        # Main seismic axes (top row: full original & full enhanced; bottom row: zoom orig, enh, refl)
        self.ax_orig = self.fig.add_axes([0.16, 0.56, 0.39, 0.36])
        self.ax_enh = self.fig.add_axes([0.59, 0.56, 0.39, 0.36])
        self.ax_zo = self.fig.add_axes([0.16, 0.14, 0.25, 0.33])
        self.ax_ze = self.fig.add_axes([0.445, 0.14, 0.25, 0.33])
        self.ax_zr = self.fig.add_axes([0.73, 0.14, 0.25, 0.33])

        # Left control column
        ax_mode = self.fig.add_axes([0.012, 0.85, 0.122, 0.085], facecolor="#ffffff")
        ax_mode.set_title("Slice Mode", fontsize=8.8, fontweight="bold")
        self.rad_mode = RadioButtons(ax_mode, ("Inline", "Crossline"), active=0)
        self.rad_mode.on_clicked(self._on_mode_change)

        ax_sc = self.fig.add_axes([0.012, 0.645, 0.122, 0.175], facecolor="#ffffff")
        ax_sc.set_title("Model / Wavelet", fontsize=8.8, fontweight="bold")
        self._desktop_model_map = {
            "HQ PG-Well (1S)": "S1_HQ",
            "HQ PG-Stat (1S)": "S2_HQ",
            "HQ PG-Well (2S)": "S1_HQ_2S",
            "Stat PG-Well": "S1",
            "Stat PG-Stat": "S2",
        }
        self.rad_sc = RadioButtons(ax_sc, tuple(self._desktop_model_map.keys()), active=0)
        self.rad_sc.on_clicked(self._on_scenario_change)

        ax_rv = self.fig.add_axes([0.012, 0.47, 0.122, 0.145], facecolor="#ffffff")
        ax_rv.set_title("3rd Panel View", fontsize=8.8, fontweight="bold")
        self._desktop_rv_map = {
            "Sparse Peaks": "sparse_peaks",
            "Conf. Mask": "conf_masked",
            "Rel. AI (rAI)": "rel_ai",
            "Raw R_est": "raw_refl",
        }
        self.rad_rv = RadioButtons(ax_rv, tuple(self._desktop_rv_map.keys()), active=0)
        self.rad_rv.on_clicked(self._on_refl_view_change)

        ax_btn_full = self.fig.add_axes([0.012, 0.405, 0.122, 0.048])
        self.btn_full = Button(ax_btn_full, "Enhance Full (~12s)", color="#dbeafe", hovercolor="#bfdbfe")
        self.btn_full.on_clicked(self._on_enhance_full)

        ax_btn_reset = self.fig.add_axes([0.012, 0.348, 0.059, 0.042])
        self.btn_reset = Button(ax_btn_reset, "Reset", color="#ffffff", hovercolor="#e2e8f0")
        self.btn_reset.on_clicked(self._on_reset_zoom)

        ax_btn_save = self.fig.add_axes([0.075, 0.348, 0.059, 0.042])
        self.btn_save = Button(ax_btn_save, "Save PNG", color="#dcfce7", hovercolor="#bbf7d0")
        self.btn_save.on_clicked(self._on_save_png)

        # Quick well jump buttons
        ax_w1 = self.fig.add_axes([0.012, 0.285, 0.122, 0.038])
        self.btn_w1 = Button(ax_w1, "F02-1 (362/336)", color="#f1f5f9")
        self.btn_w1.on_clicked(lambda _e: self._jump_well(362, 336))

        ax_w2 = self.fig.add_axes([0.012, 0.235, 0.122, 0.038])
        self.btn_w2 = Button(ax_w2, "F03-2 (722/848)", color="#f1f5f9")
        self.btn_w2.on_clicked(lambda _e: self._jump_well(722, 848))

        ax_w3 = self.fig.add_axes([0.012, 0.185, 0.122, 0.038])
        self.btn_w3 = Button(ax_w3, "F03-4 (442/1007)", color="#f1f5f9")
        self.btn_w3.on_clicked(lambda _e: self._jump_well(442, 1007))

        ax_w4 = self.fig.add_axes([0.012, 0.135, 0.122, 0.038])
        self.btn_w4 = Button(ax_w4, "F06-1 (244/387)", color="#f1f5f9")
        self.btn_w4.on_clicked(lambda _e: self._jump_well(244, 387))

        # Bottom sliders
        ax_sl_line = self.fig.add_axes([0.18, 0.055, 0.52, 0.028], facecolor="#e2e8f0")
        self.sl_line = Slider(ax_sl_line, "Inline", IL_MIN, IL_MAX, valinit=362, valstep=1)
        self.sl_line.on_changed(self._on_slider_line)

        ax_sl_clip = self.fig.add_axes([0.78, 0.055, 0.18, 0.028], facecolor="#e2e8f0")
        self.sl_clip = Slider(ax_sl_clip, "Clip", 1.0, 5.0, valinit=3.0, valstep=0.2)
        self.sl_clip.on_changed(self._on_slider_clip)

        # Status text at very top
        self.status_txt = self.fig.text(
            0.16, 0.955,
            "Drag slider to change line. Click & drag a box on Original Seismic to zoom & enhance that region.",
            fontsize=10, fontweight="bold", color="#1e3a8a",
        )

        # Interactive zoom box selector on Original seismic panel
        self.selector = RectangleSelector(
            self.ax_orig,
            self._on_zoom_select,
            useblit=True,
            button=[1],
            minspanx=10,
            minspany=24,
            spancoords="data",
            interactive=True,
            props=dict(facecolor="#3b82f6", edgecolor="#1e3a8a", alpha=0.18, lw=1.8),
        )

    def _set_status(self, msg: str):
        self.status_txt.set_text(msg)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def _get_cmap(self):
        cm = plt.get_cmap(self.cmap).copy()
        cm.set_bad(color="#e5e7eb")
        return cm

    def _update_full_view(self, reset_zoom: bool = False):
        if reset_zoom:
            self.zoom_box = None
            self.zoom_res = None

        tag = f"{'IL' if self.mode == 'inline' else 'XL'} {self.line}"
        self._set_status(f"Loading {tag}...")
        self.orig_data = self.engine.get_original_section(self.mode, self.line)
        t2 = self.orig_data["t2_ms"]
        ax = self.orig_data["axis"]
        tm = (t2 >= DISPLAY_T_MIN) & (t2 <= DISPLAY_T_MAX)
        ext = [ax[0], ax[-1], t2[tm][-1], t2[tm][0]]
        cm = self._get_cmap()

        self.ax_orig.clear()
        self.ax_orig.imshow(self.orig_data["Orig"][tm], cmap=cm, vmin=-self.clip, vmax=self.clip, aspect="auto", extent=ext)
        self.ax_orig.set_title(f"Original F3 Seismic — {tag} (drag box to zoom)", fontsize=10.5, fontweight="bold")
        self.ax_orig.set_xlabel(self.orig_data["axis_label"], fontsize=9)
        self.ax_orig.set_ylabel("TWT (ms)", fontsize=9)

        self.ax_enh.clear()
        if self.engine.has_cached_enhancement(self.mode, self.line, self.scenario):
            self.full_res = self.engine.get_enhanced_section(self.mode, self.line, self.scenario)
            self.ax_enh.imshow(self.full_res["S_enh"][tm], cmap=cm, vmin=-self.clip, vmax=self.clip, aspect="auto", extent=ext)
            self.ax_enh.set_title(
                f"Enhanced Seismic — {tag} ({SCENARIO_LABELS[self.scenario]})",
                fontsize=10.5, fontweight="bold",
            )
            self.ax_enh.set_xlabel(self.orig_data["axis_label"], fontsize=9)
            self.ax_enh.set_ylabel("TWT (ms)", fontsize=9)
            self._set_status(f"Loaded {tag} (Original + Cached {self.scenario}). Drag box on left to zoom.")
        else:
            self.full_res = None
            self.ax_enh.text(
                0.5, 0.5,
                f"{tag} full enhancement not cached yet.\n\n"
                "Drag a zoom box on Original Seismic (left)\n"
                "to enhance that selection in ~2 seconds,\n"
                "or click 'Enhance Full (~10s)'.",
                ha="center", va="center", fontsize=10, color="#475569",
                transform=self.ax_enh.transAxes,
            )
            self.ax_enh.set_title(f"Enhanced Seismic — {tag} (not cached)", fontsize=10.5)
            self.ax_enh.set_xticks([])
            self.ax_enh.set_yticks([])
            self._set_status(f"Loaded Original {tag}. Drag box to enhance zoomed area (~2s) or click Enhance Full.")

        if self.zoom_box is None:
            self._clear_zoom_axes()
        else:
            self._render_zoom_panels()
        self.fig.canvas.draw_idle()

    def _clear_zoom_axes(self):
        for ax, ttl in [
            (self.ax_zo, "Zoomed Original"),
            (self.ax_ze, "Zoomed Enhanced Seismic"),
            (self.ax_zr, "Zoomed Reflectivity (R_est)"),
        ]:
            ax.clear()
            ax.text(
                0.5, 0.5, "Drag a rectangle on\nOriginal Seismic above",
                ha="center", va="center", fontsize=9.5, color="#64748b", transform=ax.transAxes,
            )
            ax.set_title(ttl, fontsize=9.5)
            ax.set_xticks([])
            ax.set_yticks([])

    def _draw_zoom_box_outline(self):
        for p in self._zoom_rect_patches:
            try:
                p.remove()
            except Exception:
                pass
        self._zoom_rect_patches = []
        if self.zoom_box is None:
            return
        x0, x1, t0, t1 = self.zoom_box
        for ax in (self.ax_orig, self.ax_enh):
            if ax is self.ax_enh and self.full_res is None:
                continue
            r = Rectangle((x0, t0), x1 - x0, t1 - t0, fill=False, edgecolor="#111111", lw=1.6, ls="--")
            ax.add_patch(r)
            self._zoom_rect_patches.append(r)

    def _render_zoom_panels(self):
        if self.zoom_box is None:
            return
        x0, x1, t0, t1 = self.zoom_box
        tag = f"{'IL' if self.mode == 'inline' else 'XL'} {self.line}"
        self._set_status(f"Enhancing zoomed region on {tag} ({int(t0)}-{int(t1)} ms, {int(x0)}-{int(x1)})...")
        try:
            self.zoom_res = self.engine.enhance_zoom_region(
                self.mode, self.line, t0, t1, x0, x1, scenario_id=self.scenario
            )
        except Exception as exc:
            self._set_status(f"Zoom error: {exc}")
            return

        cm = self._get_cmap()
        zt0, zt1 = float(self.zoom_res["t2_ms"][0]), float(self.zoom_res["t2_ms"][-1])
        zx0, zx1 = float(self.zoom_res["axis"][0]), float(self.zoom_res["axis"][-1])
        ext_z = [zx0, zx1, zt1, zt0]

        for ax, key, title, cscale in [
            (self.ax_zo, "Orig", f"Zoom Original ({int(zt0)}-{int(zt1)} ms)", 1.0),
            (self.ax_ze, "S_enh", f"Zoom Enhanced ({self.scenario})", 1.0),
        ]:
            ax.clear()
            ax.imshow(
                self.zoom_res[key], cmap=cm,
                vmin=-self.clip * cscale, vmax=self.clip * cscale,
                aspect="auto", extent=ext_z,
            )
            ax.set_title(title, fontsize=9.8, fontweight="bold")
            ax.set_xlabel(self.orig_data["axis_label"], fontsize=8.5)
            ax.set_ylabel("TWT (ms)", fontsize=8.5)

        rv = build_refl_view(self.zoom_res, refl_view=self.refl_view, peak_thresh=self.peak_thresh)
        cm_r = plt.get_cmap(rv["cmap_override"] or self.cmap).copy()
        cm_r.set_bad(color="#e5e7eb")
        r_clip = self.clip * rv["clip_scale"]
        interp_r = "nearest" if rv["sharp_peaks"] else "bilinear"
        self.ax_zr.clear()
        self.ax_zr.imshow(
            rv["data"], cmap=cm_r, vmin=-r_clip, vmax=r_clip,
            aspect="auto", extent=ext_z, interpolation=interp_r,
        )
        self.ax_zr.set_title(rv["title"], fontsize=9.2, fontweight="bold")
        self.ax_zr.set_xlabel(self.orig_data["axis_label"], fontsize=8.5)
        self.ax_zr.set_ylabel("TWT (ms)", fontsize=8.5)

        self._draw_zoom_box_outline()
        m = self.zoom_res.get("metrics", {})
        q_info = f"Q_eff={self.zoom_res.get('q_eff')}" if self.zoom_res.get("q_eff") not in (None, "stationary") else "Stationary"
        self._set_status(
            f"Zoom ready ({self.zoom_res['source']}, {q_info}, {self.zoom_res['elapsed_s']}s) | "
            f"Centroid: {m.get('f_cent_orig_hz','-')} -> {m.get('f_cent_enh_hz','-')} Hz | "
            f"FWHM: {m.get('fwhm_orig_ms','-')} -> {m.get('fwhm_enh_ms','-')} ms | "
            f"RMS ratio: {m.get('rms_ratio','-')}"
        )
        self.fig.canvas.draw_idle()

    def _on_zoom_select(self, eclick, erelease):
        if eclick.xdata is None or erelease.xdata is None:
            return
        x0, x1 = sorted([eclick.xdata, erelease.xdata])
        t0, t1 = sorted([eclick.ydata, erelease.ydata])
        self.zoom_box = (x0, x1, t0, t1)
        self._render_zoom_panels()

    def _on_mode_change(self, label: str):
        self.mode = "inline" if label == "Inline" else "crossline"
        lo, hi = (IL_MIN, IL_MAX) if self.mode == "inline" else (XL_MIN, XL_MAX)
        default_val = 362 if self.mode == "inline" else 336
        self.line = default_val
        self.sl_line.label.set_text(label)
        self.sl_line.valmin, self.sl_line.valmax = lo, hi
        self.sl_line.ax.set_xlim(lo, hi)
        self.sl_line.set_val(default_val)

    def _on_scenario_change(self, label: str):
        self.scenario = self._desktop_model_map[label]
        self._update_full_view(reset_zoom=False)

    def _on_refl_view_change(self, label: str):
        self.refl_view = self._desktop_rv_map[label]
        if self.zoom_box is not None:
            self._render_zoom_panels()

    def _on_slider_line(self, val):
        self.line = int(round(val))
        self._update_full_view(reset_zoom=True)

    def _on_slider_clip(self, val):
        self.clip = float(val)
        self._update_full_view(reset_zoom=False)

    def _on_enhance_full(self, _event):
        tag = f"{'IL' if self.mode == 'inline' else 'XL'} {self.line}"
        self._set_status(f"Running {self.scenario} on full {tag}... (~10-14s)")
        self.full_res = self.engine.get_enhanced_section(self.mode, self.line, self.scenario, save_to_cache=True)
        self._update_full_view(reset_zoom=False)

    def _on_reset_zoom(self, _event):
        self.zoom_box = None
        self.zoom_res = None
        self._draw_zoom_box_outline()
        self._clear_zoom_axes()
        self._set_status("Zoom cleared.")
        self.fig.canvas.draw_idle()

    def _on_save_png(self, _event):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = EXPORT_DIR / f"f3_{self.mode}_{self.line}_{self.scenario}_{self.refl_view}_{ts}.png"
        export_comparison_figure(
            self.full_res, self.orig_data, self.zoom_res, out_path,
            clip=self.clip, cmap=self.cmap,
            refl_view=self.refl_view, peak_thresh=self.peak_thresh,
        )
        self._set_status(f"Saved high-res PNG: {out_path.name}")

    def _jump_well(self, il: int, xl: int):
        target = il if self.mode == "inline" else xl
        self.sl_line.set_val(target)


def main():
    print("Starting F3 Desktop Interactive Viewer...")
    engine = F3EnhancementEngine()
    viewer = F3DesktopViewer(engine)
    plt.show()


if __name__ == "__main__":
    main()
