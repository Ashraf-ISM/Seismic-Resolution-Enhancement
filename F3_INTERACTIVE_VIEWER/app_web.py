"""Interactive Browser Viewer for F3 Seismic Resolution Enhancement.

Zero extra web-framework dependencies (uses Python stdlib http.server).
Launch with:
    .venv/bin/python F3_INTERACTIVE_VIEWER/app_web.py --port 8765
Then open http://127.0.0.1:8765 in any browser.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import traceback
import urllib.parse
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

VIEWER_DIR = Path(__file__).resolve().parent
if str(VIEWER_DIR) not in sys.path:
    sys.path.insert(0, str(VIEWER_DIR))

from f3_enhancement_engine import (  # noqa: E402
    DISPLAY_T_MAX,
    DISPLAY_T_MIN,
    EXPORT_DIR,
    F3EnhancementEngine,
    SCENARIO_LABELS,
    build_refl_view,
    compute_quick_metrics,
    export_comparison_figure,
    render_section_png_bytes,
    render_zoom_diagnostics_png_bytes,
)

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>F3 Interactive Seismic Resolution Viewer</title>
<style>
  :root {
    --bg: #f4f6f9;
    --card: #ffffff;
    --border: #d5dce6;
    --ink: #162130;
    --muted: #526277;
    --accent: #1d4ed8;
    --accent-dark: #1e3a8a;
    --ok: #047857;
    --warn: #b45309;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--ink);
    font-size: 13.5px;
  }
  header {
    background: #132238;
    color: #fff;
    padding: 12px 20px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
  }
  header h1 { margin: 0; font-size: 16.5px; font-weight: 600; letter-spacing: 0.2px; }
  header .sub { font-size: 12px; color: #b6c6db; }
  .badge {
    background: #1e3a5f;
    border: 1px solid #355a8a;
    color: #dbeafe;
    padding: 4px 10px;
    border-radius: 14px;
    font-size: 11.5px;
  }
  .wrap { max-width: 1580px; margin: 0 auto; padding: 14px 18px 34px; }
  .controls {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    margin-bottom: 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
  }
  .grp {
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .grp label { font-weight: 600; color: var(--muted); font-size: 12px; white-space: nowrap; }
  select, input[type="number"] {
    padding: 5px 8px;
    border: 1px solid var(--border);
    border-radius: 5px;
    background: #fff;
    color: var(--ink);
    font-size: 13px;
  }
  input[type="range"] { cursor: pointer; accent-color: var(--accent); }
  #lineSlider { width: 320px; }
  #clipSlider { width: 110px; }
  button {
    padding: 6px 12px;
    border: 1px solid var(--border);
    border-radius: 5px;
    background: #fff;
    color: var(--ink);
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.12s, border-color 0.12s;
  }
  button:hover { background: #eef3fa; border-color: #9cb2cf; }
  button.primary {
    background: var(--accent);
    color: #fff;
    border-color: var(--accent);
  }
  button.primary:hover { background: var(--accent-dark); }
  button.step { padding: 4px 8px; font-size: 12px; }
  button.well {
    padding: 4px 9px;
    font-size: 11.5px;
    background: #f1f5f9;
    border-color: #cbd5e1;
  }
  button:disabled { opacity: 0.55; cursor: wait; }
  .status-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 12.5px;
    color: var(--muted);
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 7px 12px;
  }
  .status-pill { font-weight: 600; color: var(--ink); }
  .status-pill.ok { color: var(--ok); }
  .status-pill.busy { color: var(--warn); }

  .grid-2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-bottom: 14px;
  }
  .grid-3 {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 12px;
    margin-bottom: 12px;
  }
  @media (max-width: 1050px) {
    .grid-2, .grid-3 { grid-template-columns: 1fr; }
  }
  .panel {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px 12px;
  }
  .panel-hdr {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
    gap: 8px;
  }
  .panel-title { font-weight: 700; font-size: 13.5px; color: var(--ink); }
  .panel-hint { font-size: 11.5px; color: var(--muted); }
  .canvas-box {
    position: relative;
    width: 100%;
    background: #eef2f6;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    overflow: hidden;
    user-select: none;
  }
  .canvas-box canvas {
    display: block;
    width: 100%;
    height: auto;
    cursor: crosshair;
  }
  .placeholder {
    min-height: 290px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
    padding: 24px;
    color: var(--muted);
    background: #f8fafc;
    border: 1px dashed #cbd5e1;
    border-radius: 4px;
    gap: 10px;
  }
  .zoom-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    margin-top: 8px;
  }
  .metrics-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 8px 0 12px;
  }
  .metric-box {
    background: #f8fafc;
    border: 1px solid #dbe3ee;
    border-radius: 6px;
    padding: 6px 10px;
    min-width: 138px;
  }
  .metric-box .k { font-size: 11px; color: var(--muted); }
  .metric-box .v { font-size: 13.5px; font-weight: 700; color: var(--ink); margin-top: 2px; }
  .diag-img {
    width: 100%;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    display: block;
  }
  .coord-readout {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    color: #1e3a8a;
  }
</style>
</head>
<body>
<header>
  <div class="header-left">
    <h1>F3 Interactive Seismic Resolution Viewer</h1>
    <div class="sub">Self-Supervised Physics-Guided MAP Inversion (Frozen Stage 4C UNetSmall + Stage 5 v2 &amp; Hybrid-Q)</div>
  </div>
  <div class="badge">Drag slider to browse &bull; Drag box on Original section to zoom &amp; enhance</div>
</header>

<div class="wrap">
  <div class="controls">
    <div class="row">
      <div class="grp">
        <label>Slice Type</label>
        <select id="modeSelect">
          <option value="inline">Inline (100 - 750)</option>
          <option value="crossline">Crossline (300 - 1250)</option>
        </select>
      </div>

      <div class="grp">
        <label id="lineLabel">Inline</label>
        <button class="step" onclick="stepLine(-10)">-10</button>
        <button class="step" onclick="stepLine(-1)">-1</button>
        <input id="lineSlider" type="range" min="100" max="750" value="362" />
        <input id="lineInput" type="number" min="100" max="750" value="362" style="width:74px" />
        <button class="step" onclick="stepLine(1)">+1</button>
        <button class="step" onclick="stepLine(10)">+10</button>
      </div>

      <div class="grp">
        <label>Model / Wavelet</label>
        <select id="scenarioSelect">
          <option value="S1_HQ" selected>Hybrid-Q PG-Well (Non-Stat E4-1S, Upgraded)</option>
          <option value="S2_HQ">Hybrid-Q PG-Stat (Non-Stat E4-1S, Blind)</option>
          <option value="S1_HQ_2S">Hybrid-Q PG-Well (Non-Stat E4-2S, Full-Depth)</option>
          <option value="S1">Stationary PG-Well (Stage 5 v2)</option>
          <option value="S2">Stationary PG-Stat (Stage 5 v2)</option>
        </select>
      </div>

      <div class="grp">
        <label>Right Panel</label>
        <select id="layerSelect">
          <option value="S_enh">Enhanced Seismic (S_enh)</option>
          <option value="R_sparse">Sparse Reflectivity Peaks</option>
          <option value="R_masked">Confidence-Masked (R_mask)</option>
          <option value="R_ai">Relative Acoustic Impedance (rAI)</option>
          <option value="R_est">Raw Reflectivity (R_est)</option>
          <option value="U_Net">Frozen U-Net Prior</option>
          <option value="S_diff">Difference (S_enh - Orig)</option>
        </select>
      </div>
    </div>

    <div class="row">
      <div class="grp">
        <label>Quick Well Jump:</label>
        <button class="well" onclick="jumpWell(362, 336)">F02-1 (IL 362 / XL 336)</button>
        <button class="well" onclick="jumpWell(722, 848)">F03-2 (IL 722 / XL 848)</button>
        <button class="well" onclick="jumpWell(442, 1007)">F03-4 (IL 442 / XL 1007)</button>
        <button class="well" onclick="jumpWell(244, 387)">F06-1 (IL 244 / XL 387)</button>
      </div>

      <div class="grp">
        <label>Clip (&plusmn;RMS)</label>
        <input id="clipSlider" type="range" min="1.0" max="5.0" step="0.2" value="3.0" />
        <span id="clipVal" style="font-weight:600;width:30px">3.0</span>
      </div>

      <div class="grp">
        <label>Colormap</label>
        <select id="cmapSelect">
          <option value="RdBu_r">RdBu_r (Red-Blue)</option>
          <option value="seismic">Seismic</option>
          <option value="gray">Grayscale</option>
          <option value="bwr">BWR</option>
        </select>
      </div>

      <div class="grp" style="margin-left:auto">
        <button id="btnEnhanceFull" class="primary" onclick="runFullEnhancement()">Enhance Full Section (~10s)</button>
        <button onclick="resetZoom()">Reset Zoom</button>
        <button id="btnSavePng" onclick="saveExportPng()">Save High-Res PNG</button>
      </div>
    </div>

    <div class="status-bar">
      <div>Status: <span id="statusText" class="status-pill">Loading F3 survey...</span></div>
      <div id="hoverCoord" class="coord-readout">Hover or drag a box on Original Seismic to zoom</div>
    </div>
  </div>

  <!-- Row 1: Full Section Side-by-Side -->
  <div class="grid-2">
    <div class="panel">
      <div class="panel-hdr">
        <span class="panel-title" id="origTitle">Original F3 Seismic</span>
        <span class="panel-hint">Click &amp; drag a rectangle to select zoom region</span>
      </div>
      <div class="canvas-box">
        <canvas id="origCanvas" width="900" height="460"></canvas>
      </div>
    </div>

    <div class="panel">
      <div class="panel-hdr">
        <span class="panel-title" id="enhTitle">Enhanced F3 Seismic</span>
        <span class="panel-hint" id="enhSourceTag">--</span>
      </div>
      <div id="enhCanvasWrap" class="canvas-box" style="display:none">
        <canvas id="enhCanvas" width="900" height="460"></canvas>
      </div>
      <div id="enhPlaceholder" class="placeholder">
        <div style="font-size:14px;font-weight:600;color:#334155">Full section not cached yet for this line</div>
        <div>You can <b>drag a zoom box on the Original Seismic (left)</b> to enhance just that zoomed portion in ~2 seconds, or click below to enhance and cache the entire section (~8-10 s).</div>
        <button class="primary" onclick="runFullEnhancement()">Enhance Full Section Now</button>
      </div>
    </div>
  </div>

  <!-- Row 2: Selected Zoomed Portion (Original + Enhanced + Reflectivity + Diagnostics) -->
  <div class="zoom-card" id="zoomSection" style="display:none">
    <div class="panel-hdr" style="margin-bottom:8px">
      <div>
        <span class="panel-title" id="zoomHeader">Selected Zoom Region Comparison</span>
        <span class="panel-hint" id="zoomSourceInfo" style="margin-left:10px"></span>
      </div>
      <div class="grp">
        <label>TWT (ms):</label>
        <input id="zt0" type="number" style="width:68px" /> -
        <input id="zt1" type="number" style="width:68px" />
        <label id="zxLbl">XL:</label>
        <input id="zx0" type="number" style="width:68px" /> -
        <input id="zx1" type="number" style="width:68px" />
        <button class="primary" onclick="applyManualZoom()">Apply Zoom</button>
      </div>
    </div>

    <div class="row" style="margin-bottom:8px; justify-content:space-between; background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; padding:6px 10px;">
      <div class="grp">
        <label>3rd Panel Display</label>
        <select id="reflViewSelect">
          <option value="sparse_peaks" selected>Sparse Peak-Picked Reflectivity (Impulses)</option>
          <option value="conf_masked">Confidence-Masked Reflectivity (R_mask)</option>
          <option value="rel_ai">Relative Acoustic Impedance (rAI, layer blocks)</option>
          <option value="raw_refl">Raw Band-Limited Reflectivity (R_est)</option>
        </select>
      </div>
      <div class="grp" id="peakThreshWrap">
        <label>Peak Threshold |R| &ge;</label>
        <input id="peakThreshSlider" type="range" min="0.15" max="1.20" step="0.05" value="0.40" style="width:120px" />
        <span id="peakThreshVal" style="font-weight:700;width:34px">0.40</span>
      </div>
      <div class="panel-hint" id="reflViewHint">Shows crisp interface impulses on white background (instead of raw band-limited waveform).</div>
    </div>

    <div class="metrics-strip" id="zoomMetrics"></div>

    <div class="grid-3">
      <div class="panel" style="padding:8px">
        <div class="panel-hdr"><span class="panel-title">Zoomed Original Seismic</span></div>
        <div class="canvas-box"><canvas id="zoomOrigCanvas" width="640" height="380"></canvas></div>
      </div>
      <div class="panel" style="padding:8px">
        <div class="panel-hdr"><span class="panel-title" id="zoomEnhTitle">Zoomed Enhanced Seismic</span></div>
        <div class="canvas-box"><canvas id="zoomEnhCanvas" width="640" height="380"></canvas></div>
      </div>
      <div class="panel" style="padding:8px">
        <div class="panel-hdr"><span class="panel-title" id="zoomReflTitle">Sparse Reflectivity Peaks</span></div>
        <div class="canvas-box"><canvas id="zoomReflCanvas" width="640" height="380"></canvas></div>
      </div>
    </div>

    <img id="diagImg" class="diag-img" alt="Zoom trace and spectrum diagnostics" />
  </div>
</div>

<script>
const PAD = { left: 56, right: 14, top: 14, bottom: 38 };
const state = {
  meta: null,
  mode: "inline",
  line: 362,
  scenario: "S1_HQ",
  layer: "S_enh",
  reflView: "sparse_peaks",
  peakThresh: 0.40,
  clip: 3.0,
  cmap: "RdBu_r",
  tMin: 200,
  tMax: 1640,
  xMin: 300,
  xMax: 1250,
  axisLabel: "Crossline",
  origImg: null,
  enhImg: null,
  hasFullEnh: false,
  zoomBox: null, // {x0, x1, t0, t1}
  dragging: false,
  dragStart: null,
  dragCurr: null,
  debounceTimer: null,
  reqSeq: 0,
};

const REFL_HINTS = {
  sparse_peaks: "Crisp vertical interface impulses (peaks/troughs) on white background; zero background lobes.",
  conf_masked: "Shows only high-confidence reflectors (6-scenario R_mask on IL 362; local residual-SNR mask elsewhere).",
  rel_ai: "Vertical integration of R_est (>6 Hz high-pass): displays rock layers as colored blocks (Blue=Low AI, Red=High AI).",
  raw_refl: "Unfiltered band-limited R_est (12-78 Hz): looks like polarity-flipped seismic because S_enh = R_est * (-W_target).",
};

function updateReflControlsUI() {
  const showThr = state.reflView === "sparse_peaks";
  document.getElementById("peakThreshWrap").style.display = showThr ? "flex" : "none";
  document.getElementById("reflViewHint").textContent = REFL_HINTS[state.reflView] || "";
}

function setStatus(msg, cls="") {
  const el = document.getElementById("statusText");
  el.textContent = msg;
  el.className = "status-pill " + cls;
}

async function apiGet(path) {
  const r = await fetch(path);
  const j = await r.json();
  if (!r.ok || j.error) throw new Error(j.error || ("HTTP " + r.status));
  return j;
}

function loadImageB64(b64) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = reject;
    im.src = "data:image/png;base64," + b64;
  });
}

function drawSeismicCanvas(canvas, img, xMin, xMax, tMin, tMax, axisLabel, box=null, dragRect=null) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const pw = W - PAD.left - PAD.right;
  const ph = H - PAD.top - PAD.bottom;

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);
  if (img) ctx.drawImage(img, PAD.left, PAD.top, pw, ph);

  // Border
  ctx.strokeStyle = "#334155";
  ctx.lineWidth = 1;
  ctx.strokeRect(PAD.left, PAD.top, pw, ph);

  // Ticks
  ctx.fillStyle = "#1e293b";
  ctx.font = "11px sans-serif";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const nYTicks = 6;
  for (let i = 0; i <= nYTicks; i++) {
    const frac = i / nYTicks;
    const y = PAD.top + frac * ph;
    const tv = Math.round(tMin + frac * (tMax - tMin));
    ctx.beginPath();
    ctx.moveTo(PAD.left - 4, y);
    ctx.lineTo(PAD.left, y);
    ctx.stroke();
    ctx.fillText(tv + "", PAD.left - 7, y);
  }

  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const nXTicks = 6;
  for (let i = 0; i <= nXTicks; i++) {
    const frac = i / nXTicks;
    const x = PAD.left + frac * pw;
    const xv = Math.round(xMin + frac * (xMax - xMin));
    ctx.beginPath();
    ctx.moveTo(x, PAD.top + ph);
    ctx.lineTo(x, PAD.top + ph + 4);
    ctx.stroke();
    ctx.fillText(xv + "", x, PAD.top + ph + 6);
  }

  // Axis titles
  ctx.font = "bold 11.5px sans-serif";
  ctx.fillText(axisLabel, PAD.left + pw / 2, H - 15);
  ctx.save();
  ctx.translate(14, PAD.top + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("TWT (ms)", 0, 0);
  ctx.restore();

  // Persistent zoom box
  const drawDataRect = (b, stroke, fill, dashed) => {
    const rx0 = PAD.left + ((b.x0 - xMin) / (xMax - xMin)) * pw;
    const rx1 = PAD.left + ((b.x1 - xMin) / (xMax - xMin)) * pw;
    const ry0 = PAD.top + ((b.t0 - tMin) / (tMax - tMin)) * ph;
    const ry1 = PAD.top + ((b.t1 - tMin) / (tMax - tMin)) * ph;
    ctx.save();
    ctx.fillStyle = fill;
    ctx.fillRect(Math.min(rx0, rx1), Math.min(ry0, ry1), Math.abs(rx1 - rx0), Math.abs(ry1 - ry0));
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 2;
    if (dashed) ctx.setLineDash([6, 4]);
    ctx.strokeRect(Math.min(rx0, rx1), Math.min(ry0, ry1), Math.abs(rx1 - rx0), Math.abs(ry1 - ry0));
    ctx.restore();
  };
  if (box) drawDataRect(box, "#0f172a", "rgba(29, 78, 216, 0.10)", true);
  if (dragRect) drawDataRect(dragRect, "#dc2626", "rgba(220, 38, 38, 0.14)", false);
}

function canvasPixelToData(canvas, clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  const cx = (clientX - rect.left) * (canvas.width / rect.width);
  const cy = (clientY - rect.top) * (canvas.height / rect.height);
  const pw = canvas.width - PAD.left - PAD.right;
  const ph = canvas.height - PAD.top - PAD.bottom;
  const fx = Math.max(0, Math.min(1, (cx - PAD.left) / pw));
  const fy = Math.max(0, Math.min(1, (cy - PAD.top) / ph));
  return {
    x: state.xMin + fx * (state.xMax - state.xMin),
    t: state.tMin + fy * (state.tMax - state.tMin),
  };
}

function redrawFullCanvases() {
  const dragBox = (state.dragging && state.dragStart && state.dragCurr)
    ? {
        x0: Math.min(state.dragStart.x, state.dragCurr.x),
        x1: Math.max(state.dragStart.x, state.dragCurr.x),
        t0: Math.min(state.dragStart.t, state.dragCurr.t),
        t1: Math.max(state.dragStart.t, state.dragCurr.t),
      }
    : null;
  drawSeismicCanvas(
    document.getElementById("origCanvas"), state.origImg,
    state.xMin, state.xMax, state.tMin, state.tMax, state.axisLabel,
    state.zoomBox, dragBox
  );
  if (state.hasFullEnh && state.enhImg) {
    drawSeismicCanvas(
      document.getElementById("enhCanvas"), state.enhImg,
      state.xMin, state.xMax, state.tMin, state.tMax, state.axisLabel,
      state.zoomBox, dragBox
    );
  }
}

async function loadLinePreview(preserveZoom=false) {
  const mySeq = ++state.reqSeq;
  if (!preserveZoom) {
    state.zoomBox = null;
    document.getElementById("zoomSection").style.display = "none";
  }
  const tag = (state.mode === "inline" ? "IL " : "XL ") + state.line;
  setStatus(`Reading ${tag} from F3 SEG-Y...`, "busy");
  try {
    const q = new URLSearchParams({
      mode: state.mode,
      line: state.line,
      scenario: state.scenario,
      layer: state.layer,
      peak_thresh: state.peakThresh.toFixed(2),
      clip: state.clip,
      cmap: state.cmap,
      t_min: state.tMin,
      t_max: state.tMax,
    });
    const d = await apiGet("/api/section?" + q.toString());
    if (mySeq !== state.reqSeq) return;

    state.xMin = d.x_min;
    state.xMax = d.x_max;
    state.axisLabel = d.axis_label;
    state.origImg = await loadImageB64(d.orig_png_b64);
    state.hasFullEnh = d.has_full_enh;
    document.getElementById("origTitle").textContent =
      `Original F3 Seismic — ${tag} (${d.n_present} live traces${d.n_missing ? ", " + d.n_missing + " northern gap" : ""})`;
    document.getElementById("enhTitle").textContent =
      `${d.layer_label} — ${tag} (${state.scenario})`;
    document.getElementById("zxLbl").textContent = state.axisLabel + ":";

    if (d.has_full_enh && d.enh_png_b64) {
      state.enhImg = await loadImageB64(d.enh_png_b64);
      document.getElementById("enhCanvasWrap").style.display = "block";
      document.getElementById("enhPlaceholder").style.display = "none";
      const qBadge = d.q_eff && d.q_eff !== "stationary" ? ` | Q_eff=${d.q_eff}` : " | Stationary";
      document.getElementById("enhSourceTag").textContent = `Cached (${d.enh_source}${qBadge})`;
      setStatus(`Loaded ${tag} (Original + Cached ${state.scenario}${qBadge})`, "ok");
    } else {
      state.enhImg = null;
      document.getElementById("enhCanvasWrap").style.display = "none";
      document.getElementById("enhPlaceholder").style.display = "flex";
      document.getElementById("enhSourceTag").textContent = "Not cached yet";
      setStatus(`Loaded Original ${tag}. Drag a zoom box (~2.5s) or click Enhance Full Section (~10-14s).`, "ok");
    }
    redrawFullCanvases();
    if (preserveZoom && state.zoomBox) {
      await fetchZoomEnhancement(state.zoomBox);
    }
  } catch (err) {
    setStatus("Error: " + err.message, "busy");
  }
}

async function runFullEnhancement() {
  const btn = document.getElementById("btnEnhanceFull");
  btn.disabled = true;
  const tag = (state.mode === "inline" ? "IL " : "XL ") + state.line;
  setStatus(`Running Stage 5 v2 (${state.scenario}) on full ${tag}... (~8-10s on CPU)`, "busy");
  try {
    const q = new URLSearchParams({
      mode: state.mode,
      line: state.line,
      scenario: state.scenario,
      layer: state.layer,
      peak_thresh: state.peakThresh.toFixed(2),
      clip: state.clip,
      cmap: state.cmap,
      t_min: state.tMin,
      t_max: state.tMax,
    });
    const d = await apiGet("/api/enhance_full?" + q.toString());
    state.hasFullEnh = true;
    state.enhImg = await loadImageB64(d.enh_png_b64);
    if (d.layer_label) {
      document.getElementById("enhTitle").textContent = `${d.layer_label} — ${tag} (${state.scenario})`;
    }
    document.getElementById("enhCanvasWrap").style.display = "block";
    document.getElementById("enhPlaceholder").style.display = "none";
    const qBadge = d.q_eff && d.q_eff !== "stationary" ? ` | Q_eff=${d.q_eff}` : " | Stationary";
    document.getElementById("enhSourceTag").textContent = `${d.source}${qBadge} (${d.elapsed_s}s)`;
    redrawFullCanvases();
    setStatus(`Enhanced full ${tag} (${state.scenario}${qBadge}) in ${d.elapsed_s}s — cached for instant zooming!`, "ok");
    if (state.zoomBox) {
      await fetchZoomEnhancement(state.zoomBox);
    }
  } catch (err) {
    setStatus("Full enhancement failed: " + err.message, "busy");
  } finally {
    btn.disabled = false;
  }
}

async function fetchZoomEnhancement(box) {
  state.zoomBox = box;
  redrawFullCanvases();
  document.getElementById("zt0").value = Math.round(box.t0);
  document.getElementById("zt1").value = Math.round(box.t1);
  document.getElementById("zx0").value = Math.round(box.x0);
  document.getElementById("zx1").value = Math.round(box.x1);

  const tag = (state.mode === "inline" ? "IL " : "XL ") + state.line;
  setStatus(
    state.hasFullEnh
      ? `Slicing zoomed region on cached ${tag}...`
      : `Enhancing selected zoom region on ${tag} with physics padding (~2s)...`,
    "busy"
  );
  try {
    const q = new URLSearchParams({
      mode: state.mode,
      line: state.line,
      scenario: state.scenario,
      refl_view: state.reflView,
      peak_thresh: state.peakThresh.toFixed(2),
      t0: box.t0.toFixed(1),
      t1: box.t1.toFixed(1),
      x0: box.x0.toFixed(1),
      x1: box.x1.toFixed(1),
      clip: state.clip,
      cmap: state.cmap,
    });
    const d = await apiGet("/api/enhance_zoom?" + q.toString());
    document.getElementById("zoomSection").style.display = "block";
    document.getElementById("zoomHeader").textContent =
      `Zoomed Comparison — ${tag} | TWT ${Math.round(d.t0)}-${Math.round(d.t1)} ms, ${state.axisLabel} ${Math.round(d.x0)}-${Math.round(d.x1)}`;
    document.getElementById("zoomSourceInfo").textContent =
      `Source: ${d.source} (${d.elapsed_s}s)`;
    document.getElementById("zoomEnhTitle").textContent =
      `Zoomed Enhanced Seismic (${state.scenario})`;
    document.getElementById("zoomReflTitle").textContent =
      d.refl_title || "Zoomed Reflectivity";

    const [imO, imE, imR] = await Promise.all([
      loadImageB64(d.orig_png_b64),
      loadImageB64(d.enh_png_b64),
      loadImageB64(d.refl_png_b64),
    ]);
    drawSeismicCanvas(document.getElementById("zoomOrigCanvas"), imO, d.x0, d.x1, d.t0, d.t1, state.axisLabel);
    drawSeismicCanvas(document.getElementById("zoomEnhCanvas"), imE, d.x0, d.x1, d.t0, d.t1, state.axisLabel);
    drawSeismicCanvas(document.getElementById("zoomReflCanvas"), imR, d.x0, d.x1, d.t0, d.t1, state.axisLabel);
    document.getElementById("diagImg").src = "data:image/png;base64," + d.diag_png_b64;

    const m = d.metrics || {};
    const qVal = d.q_eff && d.q_eff !== "stationary" ? `Q_eff = ${d.q_eff}` : "Stationary";
    const mHtml = [
      ["Wavelet Mode", qVal],
      ["Centroid Freq", `${m.f_cent_orig_hz ?? "-"} -> ${m.f_cent_enh_hz ?? "-"} Hz`],
      ["ACF FWHM (narrower=sharper)", `${m.fwhm_orig_ms ?? "-"} -> ${m.fwhm_enh_ms ?? "-"} ms`],
      ["RMS Ratio (Enh/Orig)", `${m.rms_ratio ?? "-"}`],
      ["Corr (Orig vs Enh)", `${m.corr_orig_enh ?? "-"}`],
      ["Lateral Trace Corr", `${m.lat_corr_orig ?? "-"} -> ${m.lat_corr_enh ?? "-"}`],
      ["Energy > 125 Hz", `${m.super_nyq_pct ?? 0}%`],
    ].map(([k, v]) => `<div class="metric-box"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");
    document.getElementById("zoomMetrics").innerHTML = mHtml;

    setStatus(`Zoomed region ready (${d.source}, ${d.elapsed_s}s).`, "ok");
  } catch (err) {
    setStatus("Zoom error: " + err.message, "busy");
  }
}

function applyManualZoom() {
  const t0 = parseFloat(document.getElementById("zt0").value);
  const t1 = parseFloat(document.getElementById("zt1").value);
  const x0 = parseFloat(document.getElementById("zx0").value);
  const x1 = parseFloat(document.getElementById("zx1").value);
  if (isFinite(t0) && isFinite(t1) && isFinite(x0) && isFinite(x1)) {
    fetchZoomEnhancement({
      t0: Math.min(t0, t1), t1: Math.max(t0, t1),
      x0: Math.min(x0, x1), x1: Math.max(x0, x1),
    });
  }
}

function resetZoom() {
  state.zoomBox = null;
  document.getElementById("zoomSection").style.display = "none";
  redrawFullCanvases();
  setStatus("Zoom cleared.", "ok");
}

async function saveExportPng() {
  const btn = document.getElementById("btnSavePng");
  btn.disabled = true;
  setStatus("Saving high-resolution PNG to F3_INTERACTIVE_VIEWER/exports/...", "busy");
  try {
    const q = new URLSearchParams({
      mode: state.mode,
      line: state.line,
      scenario: state.scenario,
      refl_view: state.reflView,
      peak_thresh: state.peakThresh.toFixed(2),
      clip: state.clip,
      cmap: state.cmap,
    });
    if (state.zoomBox) {
      q.set("t0", state.zoomBox.t0.toFixed(1));
      q.set("t1", state.zoomBox.t1.toFixed(1));
      q.set("x0", state.zoomBox.x0.toFixed(1));
      q.set("x1", state.zoomBox.x1.toFixed(1));
    }
    const d = await apiGet("/api/export?" + q.toString());
    setStatus(`Saved PNG: ${d.saved_path}`, "ok");
  } catch (err) {
    setStatus("Export failed: " + err.message, "busy");
  } finally {
    btn.disabled = false;
  }
}

function syncModeBounds() {
  const slider = document.getElementById("lineSlider");
  const inp = document.getElementById("lineInput");
  const lbl = document.getElementById("lineLabel");
  if (state.mode === "inline") {
    slider.min = state.meta.il_min; slider.max = state.meta.il_max;
    inp.min = state.meta.il_min; inp.max = state.meta.il_max;
    lbl.textContent = "Inline";
    state.line = Math.max(state.meta.il_min, Math.min(state.meta.il_max, state.line));
  } else {
    slider.min = state.meta.xl_min; slider.max = state.meta.xl_max;
    inp.min = state.meta.xl_min; inp.max = state.meta.xl_max;
    lbl.textContent = "Crossline";
    state.line = Math.max(state.meta.xl_min, Math.min(state.meta.xl_max, state.line));
  }
  slider.value = state.line;
  inp.value = state.line;
}

function stepLine(delta) {
  const slider = document.getElementById("lineSlider");
  const next = Math.max(parseInt(slider.min), Math.min(parseInt(slider.max), state.line + delta));
  state.line = next;
  slider.value = next;
  document.getElementById("lineInput").value = next;
  loadLinePreview(false);
}

function jumpWell(il, xl) {
  state.line = (state.mode === "inline") ? il : xl;
  document.getElementById("lineSlider").value = state.line;
  document.getElementById("lineInput").value = state.line;
  loadLinePreview(false);
}

function wireCanvasEvents() {
  const canvas = document.getElementById("origCanvas");
  canvas.addEventListener("mousedown", (e) => {
    if (!state.origImg) return;
    state.dragging = true;
    state.dragStart = canvasPixelToData(canvas, e.clientX, e.clientY);
    state.dragCurr = state.dragStart;
  });
  window.addEventListener("mousemove", (e) => {
    if (!state.origImg) return;
    const pt = canvasPixelToData(canvas, e.clientX, e.clientY);
    if (e.target === canvas || state.dragging) {
      document.getElementById("hoverCoord").textContent =
        `${state.axisLabel}: ${Math.round(pt.x)}  |  TWT: ${Math.round(pt.t)} ms`;
    }
    if (state.dragging) {
      state.dragCurr = pt;
      redrawFullCanvases();
    }
  });
  window.addEventListener("mouseup", () => {
    if (!state.dragging) return;
    state.dragging = false;
    const x0 = Math.min(state.dragStart.x, state.dragCurr.x);
    const x1 = Math.max(state.dragStart.x, state.dragCurr.x);
    const t0 = Math.min(state.dragStart.t, state.dragCurr.t);
    const t1 = Math.max(state.dragStart.t, state.dragCurr.t);
    state.dragStart = null;
    state.dragCurr = null;
    if ((x1 - x0) >= 8 && (t1 - t0) >= 24) {
      fetchZoomEnhancement({ x0, x1, t0, t1 });
    } else {
      redrawFullCanvases();
    }
  });
}

async function init() {
  state.meta = await apiGet("/api/meta");
  syncModeBounds();
  wireCanvasEvents();

  document.getElementById("modeSelect").addEventListener("change", (e) => {
    state.mode = e.target.value;
    state.line = (state.mode === "inline") ? 362 : 336;
    syncModeBounds();
    loadLinePreview(false);
  });
  document.getElementById("lineSlider").addEventListener("input", (e) => {
    state.line = parseInt(e.target.value);
    document.getElementById("lineInput").value = state.line;
    clearTimeout(state.debounceTimer);
    state.debounceTimer = setTimeout(() => loadLinePreview(false), 60);
  });
  document.getElementById("lineInput").addEventListener("change", (e) => {
    const v = parseInt(e.target.value);
    if (isFinite(v)) {
      state.line = v;
      syncModeBounds();
      loadLinePreview(false);
    }
  });
  document.getElementById("scenarioSelect").addEventListener("change", (e) => {
    state.scenario = e.target.value;
    loadLinePreview(true);
  });
  document.getElementById("layerSelect").addEventListener("change", (e) => {
    state.layer = e.target.value;
    loadLinePreview(true);
  });
  document.getElementById("clipSlider").addEventListener("input", (e) => {
    state.clip = parseFloat(e.target.value);
    document.getElementById("clipVal").textContent = state.clip.toFixed(1);
    clearTimeout(state.debounceTimer);
    state.debounceTimer = setTimeout(() => loadLinePreview(true), 80);
  });
  document.getElementById("cmapSelect").addEventListener("change", (e) => {
    state.cmap = e.target.value;
    loadLinePreview(true);
  });
  document.getElementById("reflViewSelect").addEventListener("change", (e) => {
    state.reflView = e.target.value;
    updateReflControlsUI();
    if (state.zoomBox) fetchZoomEnhancement(state.zoomBox);
  });
  document.getElementById("peakThreshSlider").addEventListener("input", (e) => {
    state.peakThresh = parseFloat(e.target.value);
    document.getElementById("peakThreshVal").textContent = state.peakThresh.toFixed(2);
    clearTimeout(state.debounceTimer);
    state.debounceTimer = setTimeout(() => {
      if (state.layer === "R_sparse") {
        loadLinePreview(true);
      } else if (state.zoomBox) {
        fetchZoomEnhancement(state.zoomBox);
      }
    }, 80);
  });

  updateReflControlsUI();
  await loadLinePreview(false);
}

init();
</script>
</body>
</html>
"""

LAYER_LABELS = {
    "S_enh": "Enhanced Seismic (S_enh)",
    "R_sparse": "Sparse Reflectivity Peaks",
    "R_masked": "Confidence-Masked Reflectivity (R_mask)",
    "R_ai": "Relative Acoustic Impedance (rAI)",
    "R_est": "Raw Reflectivity (R_est)",
    "U_Net": "Frozen Stage 4C U-Net Baseline",
    "S_diff": "Difference (S_enh - Original)",
}

_LAYER_TO_REFL_VIEW = {
    "R_sparse": "sparse_peaks",
    "R_masked": "conf_masked",
    "R_ai": "rel_ai",
    "R_est": "raw_refl",
}


def _render_full_layer_png(
    enh: dict, layer: str, clip: float, cmap: str, t_range: tuple[float, float], peak_thresh: float
) -> tuple[bytes, str]:
    if layer in _LAYER_TO_REFL_VIEW:
        rv = build_refl_view(enh, refl_view=_LAYER_TO_REFL_VIEW[layer], peak_thresh=peak_thresh)
        png = render_section_png_bytes(
            rv["data"],
            enh["t2_ms"],
            enh["axis"],
            clip=clip * rv["clip_scale"],
            cmap=rv["cmap_override"] or cmap,
            t_range=t_range,
            sharp_peaks=rv["sharp_peaks"],
        )
        return png, rv["title"]
    arr = enh.get(layer, enh["S_enh"])
    use_clip = clip * 0.6 if layer == "S_diff" else clip
    png = render_section_png_bytes(
        arr, enh["t2_ms"], enh["axis"],
        clip=use_clip, cmap=cmap, t_range=t_range,
    )
    return png, LAYER_LABELS.get(layer, layer)


def make_handler(engine: F3EnhancementEngine):
    class ViewerHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # Keep terminal tidy
            pass

        def _send_json(self, obj: dict, status: int = 200):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html: str):
            body = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)

            def qstr(k, default=""):
                return qs.get(k, [default])[0]

            def qint(k, default=0):
                return int(float(qstr(k, str(default))))

            def qfloat(k, default=0.0):
                return float(qstr(k, str(default)))

            try:
                if parsed.path in ("/", "/index.html"):
                    self._send_html(HTML_PAGE)
                    return

                if parsed.path == "/api/meta":
                    self._send_json(engine.get_metadata())
                    return

                if parsed.path == "/api/section":
                    mode = qstr("mode", "inline")
                    line = qint("line", 362)
                    scenario = qstr("scenario", "S1_HQ")
                    layer = qstr("layer", "S_enh")
                    peak_thresh = qfloat("peak_thresh", 0.40)
                    clip = qfloat("clip", 3.0)
                    cmap = qstr("cmap", "RdBu_r")
                    t_min = qfloat("t_min", DISPLAY_T_MIN)
                    t_max = qfloat("t_max", DISPLAY_T_MAX)

                    orig = engine.get_original_section(mode, line)
                    orig_png = render_section_png_bytes(
                        orig["Orig"], orig["t2_ms"], orig["axis"],
                        clip=clip, cmap=cmap, t_range=(t_min, t_max),
                    )
                    resp = {
                        "mode": mode,
                        "line": line,
                        "x_min": int(orig["axis"][0]),
                        "x_max": int(orig["axis"][-1]),
                        "axis_label": orig["axis_label"],
                        "n_present": orig["n_present"],
                        "n_missing": orig["n_missing"],
                        "layer_label": LAYER_LABELS.get(layer, layer),
                        "orig_png_b64": base64.b64encode(orig_png).decode("ascii"),
                        "has_full_enh": False,
                        "enh_png_b64": None,
                        "enh_source": None,
                    }
                    if engine.has_cached_enhancement(mode, line, scenario):
                        enh = engine.get_enhanced_section(mode, line, scenario)
                        enh_png, lbl = _render_full_layer_png(
                            enh, layer, clip, cmap, (t_min, t_max), peak_thresh
                        )
                        resp["layer_label"] = lbl
                        resp["has_full_enh"] = True
                        resp["enh_png_b64"] = base64.b64encode(enh_png).decode("ascii")
                        resp["enh_source"] = enh["source"]
                        resp["q_eff"] = enh.get("q_eff", "stationary")
                    self._send_json(resp)
                    return

                if parsed.path == "/api/enhance_full":
                    mode = qstr("mode", "inline")
                    line = qint("line", 362)
                    scenario = qstr("scenario", "S1_HQ")
                    layer = qstr("layer", "S_enh")
                    peak_thresh = qfloat("peak_thresh", 0.40)
                    clip = qfloat("clip", 3.0)
                    cmap = qstr("cmap", "RdBu_r")
                    t_min = qfloat("t_min", DISPLAY_T_MIN)
                    t_max = qfloat("t_max", DISPLAY_T_MAX)

                    enh = engine.get_enhanced_section(mode, line, scenario, save_to_cache=True)
                    enh_png, lbl = _render_full_layer_png(
                        enh, layer, clip, cmap, (t_min, t_max), peak_thresh
                    )
                    self._send_json({
                        "mode": mode,
                        "line": line,
                        "scenario": scenario,
                        "source": enh["source"],
                        "q_eff": enh.get("q_eff", "stationary"),
                        "layer_label": lbl,
                        "elapsed_s": enh["elapsed_s"],
                        "enh_png_b64": base64.b64encode(enh_png).decode("ascii"),
                    })
                    return

                if parsed.path == "/api/enhance_zoom":
                    mode = qstr("mode", "inline")
                    line = qint("line", 362)
                    scenario = qstr("scenario", "S1_HQ")
                    refl_view = qstr("refl_view", "sparse_peaks")
                    peak_thresh = qfloat("peak_thresh", 0.40)
                    t0 = qfloat("t0", 700.0)
                    t1 = qfloat("t1", 1250.0)
                    x0 = qfloat("x0", 310.0)
                    x1 = qfloat("x1", 560.0)
                    clip = qfloat("clip", 3.0)
                    cmap = qstr("cmap", "RdBu_r")

                    zres = engine.enhance_zoom_region(
                        mode, line, t0, t1, x0, x1, scenario_id=scenario
                    )
                    orig_png = render_section_png_bytes(
                        zres["Orig"], zres["t2_ms"], zres["axis"],
                        clip=clip, cmap=cmap, width_px=640, height_px=380,
                    )
                    enh_png = render_section_png_bytes(
                        zres["S_enh"], zres["t2_ms"], zres["axis"],
                        clip=clip, cmap=cmap, width_px=640, height_px=380,
                    )
                    rv = build_refl_view(zres, refl_view=refl_view, peak_thresh=peak_thresh)
                    refl_png = render_section_png_bytes(
                        rv["data"], zres["t2_ms"], zres["axis"],
                        clip=clip * rv["clip_scale"],
                        cmap=rv["cmap_override"] or cmap,
                        width_px=640, height_px=380,
                        sharp_peaks=rv["sharp_peaks"],
                    )
                    diag_png = render_zoom_diagnostics_png_bytes(
                        zres, clip=clip, cmap=cmap,
                        refl_view=refl_view, peak_thresh=peak_thresh,
                    )
                    self._send_json({
                        "mode": mode,
                        "line": line,
                        "scenario": scenario,
                        "refl_view": rv["view_id"],
                        "refl_title": rv["title"],
                        "source": zres["source"],
                        "q_eff": zres.get("q_eff", "stationary"),
                        "elapsed_s": zres["elapsed_s"],
                        "t0": float(zres["t2_ms"][0]),
                        "t1": float(zres["t2_ms"][-1]),
                        "x0": float(zres["axis"][0]),
                        "x1": float(zres["axis"][-1]),
                        "metrics": zres["metrics"],
                        "orig_png_b64": base64.b64encode(orig_png).decode("ascii"),
                        "enh_png_b64": base64.b64encode(enh_png).decode("ascii"),
                        "refl_png_b64": base64.b64encode(refl_png).decode("ascii"),
                        "diag_png_b64": base64.b64encode(diag_png).decode("ascii"),
                    })
                    return

                if parsed.path == "/api/export":
                    mode = qstr("mode", "inline")
                    line = qint("line", 362)
                    scenario = qstr("scenario", "S1_HQ")
                    refl_view = qstr("refl_view", "sparse_peaks")
                    peak_thresh = qfloat("peak_thresh", 0.40)
                    clip = qfloat("clip", 3.0)
                    cmap = qstr("cmap", "RdBu_r")

                    orig = engine.get_original_section(mode, line)
                    full_res = (
                        engine.get_enhanced_section(mode, line, scenario)
                        if engine.has_cached_enhancement(mode, line, scenario)
                        else None
                    )
                    zoom_res = None
                    if "t0" in qs and "t1" in qs and "x0" in qs and "x1" in qs:
                        zoom_res = engine.enhance_zoom_region(
                            mode, line, qfloat("t0"), qfloat("t1"), qfloat("x0"), qfloat("x1"),
                            scenario_id=scenario,
                        )
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    out_file = EXPORT_DIR / f"f3_{mode}_{line}_{scenario}_{refl_view}_{ts}.png"
                    export_comparison_figure(
                        full_res, orig, zoom_res, out_file,
                        clip=clip, cmap=cmap,
                        refl_view=refl_view, peak_thresh=peak_thresh,
                    )
                    self._send_json({"saved_path": str(out_file)})
                    return

                self._send_json({"error": f"Unknown endpoint: {parsed.path}"}, status=404)
            except Exception as exc:
                traceback.print_exc()
                self._send_json({"error": str(exc)}, status=500)

    return ViewerHandler


def main():
    parser = argparse.ArgumentParser(description="F3 Interactive Web Seismic Resolution Viewer")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open web browser")
    args = parser.parse_args()

    print("Indexing F3 SEG-Y headers and precomputed outputs...")
    engine = F3EnhancementEngine()
    print(f"Ready! Precomputed instant inlines: {len(engine.precomputed_inlines)} (incl. IL 352-372, 244, 442, 722).")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    url = f"http://{args.host}:{args.port}"
    print(f"Interactive F3 Viewer running at: {url}")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down viewer.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
