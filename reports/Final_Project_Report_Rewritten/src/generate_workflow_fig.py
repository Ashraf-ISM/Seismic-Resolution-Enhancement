"""Generate clean monochrome academic workflow diagram and resized report images."""

import os
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_LOCAL = Path(__file__).resolve().parents[1] / "figures_local"
TMP_IMGS = Path("/tmp/report_imgs")

OUT_LOCAL.mkdir(parents=True, exist_ok=True)
TMP_IMGS.mkdir(parents=True, exist_ok=True)

# 23 figures referenced by the rewritten report (relative to REPO_ROOT)
REPORT_FIGURES = {
    "fig_wavelet_comp": "PRESENTATION/04_wavelet_comparison_stat_lsq_ricker.png",
    "fig_nonstat_op": "notebooks/stage5_nonstationary/figures/fig01_local_wavelets_and_time_varying_operator.png",
    "fig_syn_01": "notebooks/stage6_synthetic_validation/conference_figures/fig01_synthetic_complete_comparison.png",
    "fig_syn_02": "notebooks/stage6_synthetic_validation/conference_figures/fig02_synthetic_single_trace_comparison.png",
    "fig_syn_03": "notebooks/stage6_synthetic_validation/conference_figures/fig03_synthetic_frequency_and_coherence.png",
    "fig_syn_04": "notebooks/stage6_synthetic_validation/conference_figures/fig04_synthetic_amplitude_audit.png",
    "fig_syn_05": "notebooks/stage6_synthetic_validation/conference_figures/fig05_synthetic_uncertainty_vs_error.png",
    "fig_syn_06": "notebooks/stage6_synthetic_validation/conference_figures/fig06_synthetic_thinbed_and_regimes.png",
    "fig_f3_01": "notebooks/stage6_final/conference_figures/fig01_f3_inline362_seismic_comparison.png",
    "fig_f3_02": "notebooks/stage6_final/conference_figures/fig02_full_inline_and_survey_stability.png",
    "fig_f3_03": "notebooks/stage6_final/conference_figures/fig03_3d_crossline_and_timeslices.png",
    "fig_f3_04": "notebooks/stage6_final/conference_figures/fig04_clinoform_thinbed_zoom.png",
    "fig_f3_05": "notebooks/stage6_final/conference_figures/fig05_frequency_and_well_coherence.png",
    "fig_f3_06": "notebooks/stage6_final/conference_figures/fig06_amplitude_and_brightspot_fidelity.png",
    "fig_f3_07": "notebooks/stage6_final/conference_figures/fig07_reflectivity_vs_enhanced_seismic.png",
    "fig_f3_08": "notebooks/stage6_final/conference_figures/fig08_reflectivity_uncertainty_map.png",
    "fig_f3_09": "notebooks/stage6_final/conference_figures/fig09_confidence_and_uncertainty_mask.png",
    "fig_f3_10": "notebooks/stage6_final/conference_figures/fig10_four_well_validation.png",
    "fig_f3_11": "notebooks/stage6_final/conference_figures/fig11_structural_and_fault_preservation.png",
    "fig_f3_12": "notebooks/stage6_final/conference_figures/fig12_scorecard_and_falsification.png",
    "fig_marm_q70": "notebooks/stage6_marmousi_resolution_study/figures/comparisons/fig04_full_comparison_piecewise_Q70.png",
    "fig_ablation": "MAP_ABLATION_STUDY_2026/figures/metric_comparison.png",
}


def draw_box(ax, x, y, w, h, title, body, fc="#ffffff", ec="#222222", lw=1.1, ls="-"):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.002,rounding_size=0.014",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=3,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    ax.text(
        cx,
        y + h * 0.72,
        title,
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#111111",
        family="serif",
        zorder=4,
    )
    ax.text(
        cx,
        y + h * 0.34,
        body,
        ha="center",
        va="center",
        fontsize=6.9,
        color="#2a2a2a",
        family="serif",
        linespacing=1.32,
        zorder=4,
    )


def draw_arrow(ax, x0, y0, x1, y1, label="", lx=None, ly=None, ls="-", color="#222222"):
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=5,head_width=2.8",
        linewidth=1.0,
        linestyle=ls,
        color=color,
        zorder=2,
        mutation_scale=1.0,
    )
    ax.add_patch(arr)
    if label:
        tx = (x0 + x1) / 2.0 if lx is None else lx
        ty = (y0 + y1) / 2.0 if ly is None else ly
        ax.text(
            tx,
            ty,
            label,
            ha="center",
            va="center",
            fontsize=6.5,
            color="#333333",
            family="serif",
            bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"),
            zorder=5,
        )


def make_workflow_diagram(out_path: Path):
    fig, ax = plt.subplots(figsize=(10.2, 5.1), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Subtle section group frames
    offline_frame = FancyBboxPatch(
        (0.02, 0.675), 0.625, 0.275,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#f7f7f7", edgecolor="#aaaaaa", linewidth=0.8, linestyle="--", zorder=1
    )
    ax.add_patch(offline_frame)
    ax.text(0.032, 0.928, "Stage A: Offline Synthetic Pretraining (no field data used)",
            fontsize=7.3, fontweight="bold", color="#333333", family="serif", va="center")

    field_frame = FancyBboxPatch(
        (0.02, 0.055), 0.96, 0.560,
        boxstyle="round,pad=0.005,rounding_size=0.014",
        facecolor="#fafafa", edgecolor="#aaaaaa", linewidth=0.8, linestyle="--", zorder=1
    )
    ax.add_patch(field_frame)
    ax.text(0.032, 0.594, "Stage B: Field Inference & MAP Solver",
            fontsize=7.3, fontweight="bold", color="#333333", family="serif", va="center")

    # Top row (Offline Pretraining)
    draw_box(
        ax, 0.04, 0.715, 0.25, 0.175,
        "Synthetic RGT + Q Data",
        "400 train / 100 val sections\n2 ms patches (128 x 128)\nFolds, faults, Q, colored noise",
        fc="#ffffff", ec="#222222"
    )
    draw_box(
        ax, 0.355, 0.715, 0.27, 0.175,
        "UNetSmall Pretraining",
        "483,153 parameters, L1 loss\nBest val epoch 22 (r = 0.669)\nWeights frozen (read-only)",
        fc="#efefef", ec="#111111", lw=1.25
    )
    # Right side top box: validation note
    draw_box(
        ax, 0.70, 0.715, 0.26, 0.175,
        "Independent Validation",
        "90 synthetic models + 1,120 thin beds\nExternal Marmousi2 (Q=inf, Q=70)\nF3 4-well LOWO & 32-inline cube",
        fc="#ffffff", ec="#555555", ls="-"
    )

    # Middle row (Field input -> prior -> MAP solver -> dual outputs)
    draw_box(
        ax, 0.038, 0.355, 0.190, 0.190,
        "Field Seismic (S_obs)",
        "F3 3D SEG-Y (4 ms, int16)\nResampled 4 -> 2 ms\nGlobal RMS (2482.72)\nUnclipped (no_clip)",
        fc="#ffffff", ec="#222222"
    )
    draw_box(
        ax, 0.268, 0.355, 0.195, 0.190,
        "Frozen Neural Prior",
        "R_prior = alpha * f(p_k * S_obs)\n128 x 128 tiled inference\n50% overlap, Hann taper\nPolarity aligned to scenario",
        fc="#efefef", ec="#222222"
    )
    draw_box(
        ax, 0.518, 0.330, 0.220, 0.225,
        "Physics-Guided MAP Solver",
        "Adam, 110 iters, lr = 0.04\nW_k * R approx S_obs (L2)\n+ 0.35 ||R - R_prior||^2\n+ 0.15 Cauchy(R)\n+ 0.08 TV_x + 0.25 edge TV_t",
        fc="#ffffff", ec="#111111", lw=1.4
    )
    draw_box(
        ax, 0.785, 0.420, 0.176, 0.135,
        "Reflectivity (R_est)",
        "Signed sparse spikes\nUncertainty (sigma_R)\nConfidence mask (C)",
        fc="#ffffff", ec="#222222"
    )
    draw_box(
        ax, 0.785, 0.210, 0.176, 0.145,
        "Enhanced Seismic (S_enh)",
        "Ormsby 6-12-78-96 Hz\nconvolved with R_est\n(0% energy > 125 Hz)",
        fc="#ffffff", ec="#222222"
    )

    # Bottom row: Wavelet scenarios
    draw_box(
        ax, 0.268, 0.088, 0.195, 0.175,
        "Wavelet Scenarios (W_k)",
        "PG-Well (4-well LSQ, 35.2 Hz)\nPG-Stat (ACF blind, 59.8 Hz)\nPhase +/-30 deg + polarity ctrl",
        fc="#f5f5f5", ec="#444444"
    )
    draw_box(
        ax, 0.518, 0.088, 0.220, 0.155,
        "Optional Non-Stationary Branch",
        "Hybrid-Q (Kolsky-Futterman)\nTapered onset 900-1100 ms\nIsolated research module",
        fc="#f5f5f5", ec="#666666", ls="--"
    )

    # Arrows (all arrowheads cleanly outside box boundaries)
    draw_arrow(ax, 0.292, 0.802, 0.353, 0.802)
    # Frozen weights down to Neural Prior (passes cleanly right of Stage B title text)
    ax.plot([0.49, 0.49], [0.713, 0.652], color="#222222", lw=1.0, zorder=2)
    ax.plot([0.49, 0.366], [0.652, 0.652], color="#222222", lw=1.0, zorder=2)
    draw_arrow(ax, 0.366, 0.652, 0.366, 0.548, label="frozen weights", lx=0.435, ly=0.652)

    # Field data to neural prior
    draw_arrow(ax, 0.230, 0.450, 0.266, 0.450)
    # Neural prior to MAP solver
    draw_arrow(ax, 0.465, 0.450, 0.516, 0.450, label="init &\nprior", lx=0.491, ly=0.492)
    # Field data routed around bottom to MAP solver
    ax.plot([0.133, 0.133, 0.605], [0.353, 0.292, 0.292], color="#222222", lw=0.95, zorder=2)
    draw_arrow(ax, 0.605, 0.292, 0.605, 0.328)
    ax.text(0.145, 0.307, "observed seismic consistency", fontsize=6.4, color="#333333",
            family="serif", ha="left", va="center",
            bbox=dict(boxstyle="square,pad=0.10", facecolor="#fafafa", edgecolor="none"), zorder=5)

    # Wavelet scenarios to Neural prior (polarity) and MAP solver
    draw_arrow(ax, 0.366, 0.265, 0.366, 0.353, label="p_k", lx=0.344, ly=0.312, ls="--")
    ax.plot([0.465, 0.490, 0.490], [0.175, 0.175, 0.390], color="#444444", lw=0.95, ls="--", zorder=2)
    draw_arrow(ax, 0.490, 0.390, 0.516, 0.390, ls="--", color="#444444")

    # Hybrid-Q dashed link to MAP solver
    draw_arrow(ax, 0.665, 0.245, 0.665, 0.328, ls="--", color="#666666", label="optional W(t)", lx=0.718, ly=0.285)

    # MAP solver to dual outputs
    ax.plot([0.740, 0.763, 0.763], [0.440, 0.440, 0.488], color="#222222", lw=1.0, zorder=2)
    draw_arrow(ax, 0.763, 0.488, 0.783, 0.488)
    ax.plot([0.763, 0.763], [0.440, 0.282], color="#222222", lw=1.0, zorder=2)
    draw_arrow(ax, 0.763, 0.282, 0.783, 0.282)

    # Outputs up to independent validation
    draw_arrow(ax, 0.873, 0.557, 0.873, 0.713, ls=":", color="#555555", label="evaluation", lx=0.916, ly=0.648)

    plt.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def prepare_resized_images():
    # Logo trimmed cleanly
    logo_src = REPO_ROOT / "logo-ism.png"
    logo_dst = TMP_IMGS / "logo_ism.png"
    with Image.open(logo_src) as im:
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        bg.save(logo_dst, "PNG", optimize=True)

    # Workflow diagram copy
    wf_src = OUT_LOCAL / "workflow_diagram.png"
    with Image.open(wf_src) as im:
        im.convert("RGB").save(TMP_IMGS / "fig_workflow.png", "PNG", optimize=True)

    # Resize all external figures (max_width=2000 px, LANCZOS)
    manifest = []
    for key, rel in REPORT_FIGURES.items():
        src = REPO_ROOT / rel
        if not src.exists():
            raise FileNotFoundError(f"Missing figure: {src}")
        dst = TMP_IMGS / f"{key}.jpg"
        with Image.open(src) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            max_w = 2000
            if w > max_w:
                new_h = int(round(h * (max_w / w)))
                rgb = rgb.resize((max_w, new_h), Image.Resampling.LANCZOS)
            # Save crisp high-quality JPEG (q=88) to keep PDF and DOCX fast and compact (~10-14 MB)
            rgb.save(dst, "JPEG", quality=88, optimize=True)
            manifest.append((key, rel, rgb.size, dst.stat().st_size // 1024))
    for key, rel, sz, kb in manifest:
        print(f"  {key:18s} {sz[0]:4d}x{sz[1]:4d}  {kb:5d} KB  <- {rel}")


if __name__ == "__main__":
    wf_path = OUT_LOCAL / "workflow_diagram.png"
    make_workflow_diagram(wf_path)
    print(f"Saved workflow diagram: {wf_path} ({wf_path.stat().st_size // 1024} KB)")
    prepare_resized_images()
