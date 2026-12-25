"""Command-line exporter for any F3 inline or crossline + optional zoomed region.

Examples:
    # Full Inline 500 + zoom on clinoforms (700-1250 ms, XL 350-650)
    .venv/bin/python F3_INTERACTIVE_VIEWER/cli_export.py --mode inline --line 500 --scenario S1 --zoom-t 700 1250 --zoom-x 350 650

    # Fast zoom-only enhancement on Crossline 848 (passes well F03-2)
    .venv/bin/python F3_INTERACTIVE_VIEWER/cli_export.py --mode crossline --line 848 --scenario S1 --zoom-t 600 1300 --zoom-x 300 650 --zoom-only
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

VIEWER_DIR = Path(__file__).resolve().parent
if str(VIEWER_DIR) not in sys.path:
    sys.path.insert(0, str(VIEWER_DIR))

from f3_enhancement_engine import (  # noqa: E402
    EXPORT_DIR,
    F3EnhancementEngine,
    VALID_MODELS,
    VALID_REFL_VIEWS,
    export_comparison_figure,
)


def main():
    ap = argparse.ArgumentParser(description="Enhance and export any F3 inline or crossline (+ optional zoom).")
    ap.add_argument("--mode", choices=["inline", "crossline"], default="inline")
    ap.add_argument("--line", type=int, required=True, help="Inline (100-750) or Crossline (300-1250)")
    ap.add_argument(
        "--scenario",
        choices=list(VALID_MODELS),
        default="S1_HQ",
        help="S1_HQ (Hybrid-Q PG-Well, upgraded default), S2_HQ, S1_HQ_2S, S1 (Stationary PG-Well), S2",
    )
    ap.add_argument(
        "--refl-view",
        choices=list(VALID_REFL_VIEWS),
        default="sparse_peaks",
        help="3rd panel display: sparse_peaks (default), conf_masked, rel_ai, raw_refl",
    )
    ap.add_argument(
        "--peak-thresh",
        type=float,
        default=0.40,
        help="Amplitude threshold |R| for sparse_peaks display (default: 0.40)",
    )
    ap.add_argument("--zoom-t", type=float, nargs=2, metavar=("T_MIN", "T_MAX"), default=None)
    ap.add_argument("--zoom-x", type=float, nargs=2, metavar=("X_MIN", "X_MAX"), default=None)
    ap.add_argument("--zoom-only", action="store_true", help="Skip full-line enhancement; enhance only the zoomed box (~2s)")
    ap.add_argument("--clip", type=float, default=3.0, help="Symmetric amplitude clip in global RMS units")
    ap.add_argument("--cmap", default="RdBu_r", help="Matplotlib colormap")
    ap.add_argument("--out", type=Path, default=None, help="Output PNG path (defaults to exports/)")
    args = ap.parse_args()

    engine = F3EnhancementEngine()
    orig = engine.get_original_section(args.mode, args.line)

    full_res = None
    if not args.zoom_only:
        print(f"Enhancing full {args.mode} {args.line} ({args.scenario})...")
        full_res = engine.get_enhanced_section(args.mode, args.line, args.scenario, save_to_cache=True)
        print(f"  Done ({full_res['source']}, {full_res['elapsed_s']}s)")

    zoom_res = None
    if args.zoom_t is not None and args.zoom_x is not None:
        print(
            f"Extracting/enhancing zoom TWT={args.zoom_t[0]:.0f}-{args.zoom_t[1]:.0f} ms, "
            f"{orig['axis_label']}={args.zoom_x[0]:.0f}-{args.zoom_x[1]:.0f}..."
        )
        zoom_res = engine.enhance_zoom_region(
            args.mode, args.line,
            args.zoom_t[0], args.zoom_t[1],
            args.zoom_x[0], args.zoom_x[1],
            scenario_id=args.scenario,
        )
        print(f"  Zoom ready ({zoom_res['source']}, {zoom_res['elapsed_s']}s) | Metrics: {zoom_res['metrics']}")
    elif args.zoom_only:
        raise SystemExit("--zoom-only requires both --zoom-t T_MIN T_MAX and --zoom-x X_MIN X_MAX")

    out_path = args.out or (EXPORT_DIR / f"f3_{args.mode}_{args.line}_{args.scenario}_{args.refl_view}.png")
    saved = export_comparison_figure(
        full_res, orig, zoom_res, out_path,
        clip=args.clip, cmap=args.cmap,
        refl_view=args.refl_view, peak_thresh=args.peak_thresh,
    )
    print(f"Saved figure: {saved}")


if __name__ == "__main__":
    main()
