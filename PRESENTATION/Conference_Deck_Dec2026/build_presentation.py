"""Build the 23-slide light-theme conference PowerPoint deck for Md Ashraf (IIT ISM Dhanbad).

Run with:
    /tmp/pptx_env/bin/python PRESENTATION/Conference_Deck_Dec2026/build_presentation.py
"""
from __future__ import annotations

from pathlib import Path
from PIL import Image

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path("/home/ashraf/Desktop/seismic_resolution_enhance")
ASSETS = Path("/tmp/pptx_assets")
OUT_DIR = ROOT / "PRESENTATION" / "Conference_Deck_Dec2026"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PPTX = OUT_DIR / "Seismic_Resolution_Enhancement_MdAshraf_IITISM.pptx"

SLIDE_W = 13.333
SLIDE_H = 7.500
TOTAL_SLIDES = 23
FONT = "Lato"

# Light-theme academic geophysics palette
def rgb(h: str) -> RGBColor:
    h = h.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

C_BG       = "#F8FAFC"
C_WHITE    = "#FFFFFF"
C_NAVY     = "#0B2545"
C_BLUE     = "#1E3A8A"
C_TEAL     = "#0E7490"
C_TEAL_LT  = "#ECFEFF"
C_BLUE_LT  = "#EFF6FF"
C_SLATE_LT = "#F1F5F9"
C_AMBER    = "#B45309"
C_AMBER_LT = "#FEF3C7"
C_GREEN    = "#047857"
C_GREEN_LT = "#ECFDF5"
C_RED      = "#B91C1C"
C_RED_LT   = "#FEF2F2"
C_TEXT     = "#1E293B"
C_MUTED    = "#475569"
C_FOOT     = "#64748B"
C_BORDER   = "#CBD5E1"
C_LINE     = "#E2E8F0"


# ---------------------------------------------------------------------------
# Low-level XML & Layout Helpers
# ---------------------------------------------------------------------------
def set_slide_bg(slide, hex_color: str) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = rgb(hex_color)


def _set_cell_border(cell, top=None, bottom=None, left=None, right=None) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for tag, spec in (("lnT", top), ("lnB", bottom), ("lnL", left), ("lnR", right)):
        existing = tcPr.find(qn(f"a:{tag}"))
        if existing is not None:
            tcPr.remove(existing)
        ln = OxmlElement(f"a:{tag}")
        if spec is None:
            ln.set("w", "0")
            nf = OxmlElement("a:noFill")
            ln.append(nf)
        else:
            color_hex, width_pt = spec
            ln.set("w", str(int(width_pt * 12700)))
            ln.set("cap", "flat")
            ln.set("cmpd", "sng")
            sf = OxmlElement("a:solidFill")
            sc = OxmlElement("a:srgbClr")
            sc.set("val", color_hex.lstrip("#"))
            sf.append(sc)
            ln.append(sf)
        tcPr.append(ln)


def _clear_shadow(shp) -> None:
    shp.shadow.inherit = False
    spPr = shp._element.spPr
    eff = spPr.find(qn("a:effectLst"))
    if eff is not None:
        spPr.remove(eff)
    spPr.append(OxmlElement("a:effectLst"))


def add_rect(slide, x, y, w, h, fill=None, border=None, border_pt=0.75, rounded=False, radius=0.05, shadow=False):
    stype = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(stype, Inches(x), Inches(y), Inches(w), Inches(h))
    if not shadow:
        _clear_shadow(shp)
    else:
        shp.shadow.inherit = False
    if rounded:
        shp.adjustments[0] = radius
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    if border is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = rgb(border)
        shp.line.width = Pt(border_pt)
    return shp


def add_card(slide, x, y, w, h, fill=C_WHITE, border=C_BORDER, border_pt=0.8,
             radius=0.04, accent_top=None, accent_left=None, accent_th=0.055):
    card = add_rect(slide, x, y, w, h, fill=fill, border=border, border_pt=border_pt, rounded=True, radius=radius, shadow=False)
    if accent_top:
        add_rect(slide, x + 0.04, y, w - 0.08, accent_th, fill=accent_top, border=None, rounded=False, shadow=False)
    if accent_left:
        add_rect(slide, x, y + 0.04, accent_th, h - 0.08, fill=accent_left, border=None, rounded=False, shadow=False)
    return card


def add_textbox(slide, x, y, w, h, text="", size=12, color=C_TEXT, bold=False, italic=False,
                align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.18,
                margin_lr=0.02, margin_tb=0.01):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin_lr)
    tf.margin_right = Inches(margin_lr)
    tf.margin_top = Inches(margin_tb)
    tf.margin_bottom = Inches(margin_tb)
    if text:
        for i, line in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            p.line_spacing = line_spacing
            p.space_after = Pt(0)
            p.space_before = Pt(0)
            r = p.add_run()
            r.text = line if line != "" else " "
            r.font.name = FONT
            r.font.size = Pt(size if line != "" else max(4, size * 0.45))
            r.font.bold = bold
            r.font.italic = italic
            r.font.color.rgb = rgb(color)
    return tb


def add_rich_line(p, parts, size=11.5, default_color=C_TEXT):
    """parts: list of (text, bold, italic, color_or_None)"""
    for item in parts:
        if isinstance(item, str):
            txt, b, it, col = item, False, False, default_color
        else:
            txt = item[0]
            b = item[1] if len(item) > 1 else False
            it = item[2] if len(item) > 2 else False
            col = item[3] if len(item) > 3 and item[3] else default_color
        r = p.add_run()
        r.text = txt
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = b
        r.font.italic = it
        r.font.color.rgb = rgb(col)


def add_bullets(slide, x, y, w, h, items, size=11.2, space_after=5.5, line_spacing=1.16,
                bullet="▪  ", bullet_color=C_TEAL, text_color=C_TEXT, lead_color=C_NAVY):
    """items: list of str OR (bold_lead, body_text) OR (bold_lead, body_text, custom_bullet_color)"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        # Hanging indent via XML
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Pt(13))))
        pPr.set("indent", str(int(Pt(-11))))
        if isinstance(item, tuple):
            lead = item[0]
            body = item[1]
            bc = item[2] if len(item) > 2 else bullet_color
            add_rich_line(p, [(bullet, True, False, bc), (lead + " ", True, False, lead_color), (body, False, False, text_color)], size=size)
        else:
            add_rich_line(p, [(bullet, True, False, bullet_color), (item, False, False, text_color)], size=size)
    return tb


def add_pill(slide, x, y, w, h, text, bg=C_TEAL_LT, fg=C_TEAL, border=None, size=8.6, bold=True):
    shp = add_rect(slide, x, y, w, h, fill=bg, border=border, border_pt=0.7, rounded=True, radius=0.45)
    tf = shp.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.0)
    tf.margin_bottom = Inches(0.0)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = rgb(fg)
    return shp


def add_kpi(slide, x, y, w, h, value, label, sub=None, accent=C_TEAL, bg=C_WHITE, val_size=21):
    add_card(slide, x, y, w, h, fill=bg, border=C_BORDER, accent_top=accent, accent_th=0.055, radius=0.07)
    add_textbox(slide, x + 0.10, y + 0.12, w - 0.20, 0.44, value,
                size=val_size, color=accent, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_textbox(slide, x + 0.08, y + 0.56, w - 0.16, 0.28, label,
                size=9.5, color=C_NAVY, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.TOP)
    if sub:
        add_textbox(slide, x + 0.08, y + 0.80, w - 0.16, max(0.24, h - 0.86), sub,
                    size=8.1, color=C_MUTED, italic=False, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.TOP, line_spacing=1.12)


def add_img_fit(slide, fname: str | Path, x, y, max_w, max_h, align="center", valign="center",
                frame_border=None, frame_pad=0.04, frame_fill=C_WHITE):
    p = ASSETS / fname if not isinstance(fname, Path) else fname
    with Image.open(p) as im:
        iw, ih = im.size
    ar = iw / ih
    if max_w / max_h > ar:
        fh = max_h
        fw = fh * ar
    else:
        fw = max_w
        fh = fw / ar
    if align == "center":
        fx = x + (max_w - fw) / 2
    elif align == "right":
        fx = x + (max_w - fw)
    else:
        fx = x
    if valign == "center":
        fy = y + (max_h - fh) / 2
    elif valign == "bottom":
        fy = y + (max_h - fh)
    else:
        fy = y
    if frame_border:
        add_rect(slide, fx - frame_pad, fy - frame_pad, fw + 2 * frame_pad, fh + 2 * frame_pad,
                 fill=frame_fill, border=frame_border, border_pt=0.75, rounded=False)
    pic = slide.shapes.add_picture(str(p), Inches(fx), Inches(fy), width=Inches(fw), height=Inches(fh))
    return pic, (fx, fy, fw, fh)


def add_eq(slide, name: str, x, y, max_w, max_h, align="center", valign="center"):
    return add_img_fit(slide, f"{name}.png", x, y, max_w, max_h, align=align, valign=valign)


def add_styled_table(slide, x, y, w, h, headers, rows, col_widths, font_size=9.2, header_size=9.3,
                     aligns=None, highlight_rows=None, bold_cells=None, header_fill=C_NAVY,
                     stripe=C_SLATE_LT, pad_lr=0.06, pad_tb=0.025):
    nrows = len(rows) + 1
    ncols = len(headers)
    tshape = slide.shapes.add_table(nrows, ncols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tshape.table
    # Disable default PowerPoint banded styling
    tblPr = tbl._tbl.tblPr
    for attr in ("bandRow", "firstRow", "bandCol", "firstCol", "lastRow", "lastCol"):
        tblPr.set(attr, "0")
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Inches(cw)
    if aligns is None:
        aligns = [PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT] * (ncols - 1)
    highlight_rows = highlight_rows or {}
    bold_cells = bold_cells or set()

    # Header
    for j, htxt in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(header_fill)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(pad_lr)
        cell.margin_right = Inches(pad_lr)
        cell.margin_top = Inches(pad_tb + 0.01)
        cell.margin_bottom = Inches(pad_tb + 0.01)
        _set_cell_border(cell, top=(header_fill, 0.8), bottom=(C_NAVY, 1.2))
        p = cell.text_frame.paragraphs[0]
        p.alignment = aligns[j]
        p.line_spacing = 1.05
        r = p.add_run()
        r.text = htxt
        r.font.name = FONT
        r.font.size = Pt(header_size)
        r.font.bold = True
        r.font.color.rgb = rgb(C_WHITE)

    # Body
    for i, row in enumerate(rows):
        row_bg = highlight_rows.get(i, C_WHITE if i % 2 == 0 else stripe)
        is_last = i == len(rows) - 1
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(row_bg)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(pad_lr)
            cell.margin_right = Inches(pad_lr)
            cell.margin_top = Inches(pad_tb)
            cell.margin_bottom = Inches(pad_tb)
            _set_cell_border(
                cell,
                bottom=(C_NAVY, 1.0) if is_last else (C_BORDER, 0.5),
            )
            p = cell.text_frame.paragraphs[0]
            p.alignment = aligns[j]
            p.line_spacing = 1.06
            txt = str(val)
            is_bold = (i, j) in bold_cells or (j == 0 and i in highlight_rows)
            col = C_NAVY if is_bold else C_TEXT
            if isinstance(val, tuple):
                txt, is_bold, col = val
            r = p.add_run()
            r.text = txt
            r.font.name = FONT
            r.font.size = Pt(font_size)
            r.font.bold = is_bold
            r.font.color.rgb = rgb(col)
    return tshape


def new_slide(prs: Presentation, num: int, kicker: str, title: str, subtitle: str | None = None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    set_slide_bg(slide, C_BG)
    # Subtle top accent ribbon
    add_rect(slide, 0, 0, SLIDE_W, 0.065, fill=C_NAVY)
    add_rect(slide, 0, 0, 2.85, 0.065, fill=C_TEAL)

    # Kicker + Title
    add_textbox(slide, 0.48, 0.16, 8.5, 0.22, kicker.upper(),
                size=8.6, color=C_TEAL, bold=True)
    add_textbox(slide, 0.48, 0.35, 11.9, 0.42, title,
                size=22.5, color=C_NAVY, bold=True)
    if subtitle:
        add_textbox(slide, 0.48, 0.77, 12.2, 0.26, subtitle,
                    size=11.0, color=C_MUTED, italic=False)
        line_y = 1.06
    else:
        line_y = 0.84
    add_rect(slide, 0.48, line_y, SLIDE_W - 0.96, 0.016, fill=C_BORDER)

    # Mini subtle crest mark at top right (very clean)
    add_img_fit(slide, "logo_ism_clean.png", SLIDE_W - 0.90, 0.16, 0.42, 0.48, align="right", valign="top")

    # Footer
    add_rect(slide, 0.48, 7.11, SLIDE_W - 0.96, 0.012, fill=C_BORDER)
    add_textbox(slide, 0.48, 7.16, 9.6, 0.24,
                "Self-Supervised Physics-Guided Seismic Resolution Enhancement   |   Md Ashraf  ·  IIT ISM Dhanbad",
                size=8.2, color=C_FOOT)
    add_textbox(slide, SLIDE_W - 1.55, 7.16, 1.07, 0.24,
                f"{num} / {TOTAL_SLIDES}", size=8.5, color=C_NAVY, bold=True, align=PP_ALIGN.RIGHT)
    return slide, line_y + 0.14


# ---------------------------------------------------------------------------
# Slide Builders (1..23)
# ---------------------------------------------------------------------------
def build() -> None:
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)

    # =========================================================================
    # SLIDE 1 — PROFESSIONAL LIGHT-THEME FRONT PAGE
    # =========================================================================
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(s1, C_WHITE)

    # Architectural left light-navy/teal vertical accent band
    add_rect(s1, 0, 0, 0.28, SLIDE_H, fill=C_NAVY)
    add_rect(s1, 0.28, 0, 0.075, SLIDE_H, fill=C_TEAL)
    # Soft geometric tinted corner panel (top right)
    add_rect(s1, 9.65, 0, SLIDE_W - 9.65, 4.95, fill=C_BG)
    add_rect(s1, 9.65, 0, 0.018, 4.95, fill=C_LINE)

    # Subtle seismic wavelet banner across bottom
    add_img_fit(s1, "title_wavelet_motif.png", 0.355, 6.08, SLIDE_W - 0.355, 1.38, align="left", valign="bottom")

    # Top tag & institution header
    add_pill(s1, 0.85, 0.72, 3.65, 0.34, "COMPUTATIONAL GEOPHYSICS  ·  RESEARCH PRESENTATION",
             bg=C_TEAL_LT, fg=C_TEAL, border=C_TEAL, size=8.2, bold=True)

    # Main Title
    add_textbox(s1, 0.85, 1.42, 8.35, 1.95,
                "Self-Supervised Physics-Guided\nSeismic Resolution Enhancement",
                size=36.5, color=C_NAVY, bold=True, line_spacing=1.10)

    # Accent short rule
    add_rect(s1, 0.85, 3.42, 1.85, 0.065, fill=C_TEAL)

    # Subtitle
    add_textbox(s1, 0.85, 3.65, 8.25, 0.90,
                "Plug-and-Play Reflectivity Inversion, Non-Stationary Hybrid-Q Wavelet\nAdaptation & Uncertainty-Aware Validation on F3 and Marmousi2",
                size=16.0, color=C_MUTED, line_spacing=1.28)

    # 4 scope pills
    pills = [
        ("F3 North Sea 3D", C_BLUE_LT, C_BLUE),
        ("Marmousi2 Zero-Shot", C_TEAL_LT, C_TEAL),
        ("PnP-MAP + Hybrid-Q", C_SLATE_LT, C_NAVY),
        ("20/20 SHA-256 Reproducible", C_GREEN_LT, C_GREEN),
    ]
    px = 0.85
    for txt, pbg, pfg in pills:
        pw = 1.92 if "SHA" not in txt else 2.28
        add_pill(s1, px, 4.90, pw, 0.34, txt, bg=pbg, fg=pfg, border=C_BORDER, size=8.7, bold=True)
        px += pw + 0.14

    # Right column: Official IIT ISM Dhanbad crest + Presenter card
    add_img_fit(s1, "logo_ism_clean.png", 10.42, 0.72, 2.12, 2.42, align="center", valign="center")

    add_card(s1, 10.02, 3.40, 2.92, 1.32, fill=C_WHITE, border=C_BORDER, accent_top=C_BLUE, radius=0.06)
    add_textbox(s1, 10.14, 3.55, 2.68, 0.22, "PRESENTED BY",
                size=8.0, color=C_TEAL, bold=True, align=PP_ALIGN.CENTER)
    add_textbox(s1, 10.14, 3.79, 2.68, 0.36, "Md Ashraf",
                size=18.5, color=C_NAVY, bold=True, align=PP_ALIGN.CENTER)
    add_textbox(s1, 10.14, 4.18, 2.68, 0.28, "IIT ISM Dhanbad",
                size=12.5, color=C_BLUE, bold=True, align=PP_ALIGN.CENTER)
    add_textbox(s1, 10.14, 4.44, 2.68, 0.22, "December 2026",
                size=9.2, color=C_MUTED, align=PP_ALIGN.CENTER)

    # Bottom subtle note
    add_textbox(s1, 0.85, 5.56, 8.4, 0.32,
                "Indian Institute of Technology (Indian School of Mines), Dhanbad",
                size=10.5, color=C_FOOT, italic=True)

    # =========================================================================
    # SLIDE 2 — PRESENTATION OUTLINE
    # =========================================================================
    s2, y0 = new_slide(prs, 2, "Roadmap", "Presentation Outline",
                       "From forward-model physics and neural priors to field validation, zero-shot benchmarks, and ablation")
    modules = [
        ("01", "Motivation & End-to-End Pipeline", "Slides 3–5", C_NAVY,
         "Resolution limits, convolutional physics, 3-domain discipline, and F3 / Marmousi2 / synthetic datasets."),
        ("02", "Pretrained Prior & Wavelet Calibration", "Slides 6–7", C_BLUE,
         "2D UNetSmall reflectivity prior, polarity-collapse fix, and multi-well F3 wavelet scenario suite."),
        ("03", "PnP-MAP Theory, v2 Fixes & UQ", "Slides 8–10", C_TEAL,
         "5-term MAP objective, tapered-edge boundary regularization, no-clipping, and uncertainty-aware masking."),
        ("04", "Non-Stationary Hybrid-Q Extension", "Slide 11", C_GREEN,
         "One-sided Kolsky–Futterman dispersion, local Q estimation, and Tikhonov-regularized spectral adaptation."),
        ("05", "F3 Field, Synthetic & Marmousi2 Results", "Slides 12–18", C_AMBER,
         "IL 362, clinoforms, 3D consistency, 4-well ties, Track A–D synthetics, Marmousi2 Q=70, and thin beds."),
        ("06", "Ablation, Spectral Ceiling & Roadmap", "Slides 19–23", C_NAVY,
         "7-config MAP loss ablation, why r = 0.645 beats a 55 Hz oracle, honest limits, and future upgrades."),
    ]
    cw, ch = 5.95, 1.24
    for idx, (num_s, heading, srange, col, desc) in enumerate(modules):
        r, c = divmod(idx, 2)
        cx = 0.48 + c * (cw + 0.47)
        cy = y0 + 0.12 + r * (ch + 0.19)
        add_card(s2, cx, cy, cw, ch, fill=C_WHITE, border=C_BORDER, accent_left=col, radius=0.05)
        add_pill(s2, cx + 0.22, cy + 0.18, 0.56, 0.38, num_s, bg=col, fg=C_WHITE, size=12.5, bold=True)
        add_textbox(s2, cx + 0.92, cy + 0.16, 3.65, 0.32, heading, size=13.2, color=C_NAVY, bold=True)
        add_pill(s2, cx + 4.72, cy + 0.18, 1.02, 0.27, srange, bg=C_SLATE_LT, fg=C_MUTED, size=8.5, bold=True)
        add_textbox(s2, cx + 0.92, cy + 0.54, 4.78, 0.60, desc, size=10.5, color=C_MUTED, line_spacing=1.20)

    # Bottom 5 KPI strip
    kpis = [
        ("0", "Field Training Labels", "Fully self-supervised on F3", C_TEAL),
        ("483,153", "Frozen U-Net Params", "2D UNetSmall, base=16", C_NAVY),
        ("651 × 951", "F3 3D Grid (4 wells)", "600,515 live traces · 4 ms", C_BLUE),
        ("20 → 12 ms", "Min Thin-Bed (PG-Well)", "12 → 8 ms (PG-Stat)", C_GREEN),
        ("20 / 20", "SHA-256 Locked Assets", "Strict reproducibility audit", C_AMBER),
    ]
    kw = (SLIDE_W - 0.96 - 4 * 0.18) / 5
    for i, (val, lbl, sub, col) in enumerate(kpis):
        add_kpi(s2, 0.48 + i * (kw + 0.18), 5.80, kw, 1.12, val, lbl, sub, accent=col, val_size=18.5)

    # =========================================================================
    # SLIDE 3 — MOTIVATION & PROBLEM STATEMENT
    # =========================================================================
    s3, y0 = new_slide(prs, 3, "01 · Background", "Motivation & Problem Statement",
                       "Why band-limited seismic data hides thin reservoirs—and why pure deep learning alone falls short")

    # Left: 3 core challenges
    probs = [
        ("1. Band-Limited Physics & Tuning", C_NAVY, C_BLUE_LT, [
            ("Wavelet filtering:", "Earth absorbs high frequencies (anelastic Q), leaving ~15–60 Hz seismic."),
            ("Thin-bed interference:", "Beds thinner than λ/4 (Δt ≈ 1/(4f_d)) merge into a single composite wavelet."),
            ("Non-uniqueness:", "Classical deconvolution amplifies noise where |W(f)| ≈ 0."),
        ]),
        ("2. Pitfalls of Pure Supervised DL", C_RED, C_RED_LT, [
            ("No field ground truth:", "Real 3D volumes lack dense true reflectivity labels."),
            ("Domain shift & hallucinations:", "Synthetic-trained CNNs mis-scale amplitudes, blur faults, or ignore W(t)."),
            ("Polarity collapse risk:", "Naive L1 training on sparse spikes collapses to one sign (0% negative recall)."),
        ]),
        ("3. Wavelet & Phase Uncertainty", C_AMBER, C_AMBER_LT, [
            ("Unstable well ties:", "Time–depth drift, washouts, and datum conflicts leave phase uncertain."),
            ("Depth attenuation:", "A single stationary wavelet mismatches deeper, attenuated reflections."),
            ("No confidence map:", "Standard outputs hide which recovered reflectors are reliable."),
        ]),
    ]
    for i, (hd, col, bg, blts) in enumerate(probs):
        cy = y0 + 0.05 + i * 1.91
        add_card(s3, 0.48, cy, 6.10, 1.78, fill=C_WHITE, border=C_BORDER, accent_left=col, radius=0.04)
        add_pill(s3, 0.70, cy + 0.12, 3.35, 0.28, hd, bg=bg, fg=col, size=9.4, bold=True)
        add_bullets(s3, 0.70, cy + 0.47, 5.65, 1.24, blts, size=10.1, space_after=3.4, line_spacing=1.14, bullet_color=col)

    # Right: Forward model equations + Research Objectives
    add_card(s3, 6.92, y0 + 0.06, 5.93, 2.38, fill=C_WHITE, border=C_BORDER, accent_top=C_TEAL, radius=0.05)
    add_textbox(s3, 7.16, y0 + 0.20, 5.45, 0.28, "Governing Seismic Forward Model",
                size=12.5, color=C_NAVY, bold=True)
    add_rect(s3, 7.16, y0 + 0.56, 5.45, 0.68, fill=C_SLATE_LT, border=C_LINE, rounded=True, radius=0.10)
    add_eq(s3, "eq_conv", 7.30, y0 + 0.64, 5.17, 0.52)
    add_rect(s3, 7.16, y0 + 1.36, 5.45, 0.68, fill=C_SLATE_LT, border=C_LINE, rounded=True, radius=0.10)
    add_eq(s3, "eq_ai_refl", 7.26, y0 + 1.44, 5.25, 0.52)
    add_textbox(s3, 7.16, y0 + 2.10, 5.45, 0.26,
                "Goal: invert S(x, t) for sparse R(x, t) — then re-convolve with a clean broadband wavelet.",
                size=9.5, color=C_MUTED, italic=True)

    add_card(s3, 6.92, y0 + 2.68, 5.93, 3.00, fill=C_BLUE_LT, border=C_BLUE, border_pt=0.9, accent_top=C_BLUE, radius=0.05)
    add_textbox(s3, 7.16, y0 + 2.84, 5.45, 0.30, "Core Research Objectives",
                size=13.0, color=C_NAVY, bold=True)
    add_bullets(s3, 7.16, y0 + 3.22, 5.45, 2.35, [
        ("Physics-guided inversion:", "Combine a frozen synthetic 2D U-Net prior with wavelet-consistent MAP optimization (zero field labels)."),
        ("Nyquist-safe resolution:", "Improve thin-bed separability while keeping 0% hallucinated energy above 125 Hz."),
        ("Non-stationary extension:", "Model causal Kolsky–Futterman Q attenuation and dispersion without shallow drift."),
        ("Uncertainty & honesty:", "Quantify wavelet/residual uncertainty, test falsification controls, and validate zero-shot on Marmousi2."),
    ], size=11.0, space_after=7.0, bullet_color=C_BLUE)

    # =========================================================================
    # SLIDE 4 — END-TO-END RESEARCH WORKFLOW
    # =========================================================================
    s4, y0 = new_slide(prs, 4, "02 · Methodology", "End-to-End Research Workflow",
                       "Five decoupled, reproducible stages enforcing strict separation of seismic and reflectivity domains")

    stages = [
        ("STAGE 1", "Synthetic\nPretraining", C_NAVY,
         "400 RGT + Q models\n(2,400 patches, 128²)\n\nTrain 2D UNetSmall\n(483k params)\n\nSelect by val r = 0.669\nFreeze weights forever"),
        ("STAGE 2", "Conditioning &\nPolarity Check", C_BLUE,
         "4 ms → 2 ms polyphase\n(zero half-sample shift)\n\n1 global survey RMS\n(no per-inline striping)\n\nNo clipping (no_clip)\nAlign polarity (−S on F3)"),
        ("STAGE 3", "Multi-Well Wavelet\nCalibration", C_TEAL,
         "4 F3 wells (LAS + TDR)\nStatistical & joint LSQ\n\n7 uncertainty scenarios\n(S1, S2, ±30°, S5 ctrl)\n\nHybrid-Q E4-OneSided\nfor deep attenuation"),
        ("STAGE 4", "PnP-MAP\nInversion", C_GREEN,
         "Self-supervised on S_obs\n(zero field labels)\n\nWarm start: α_4C·R_raw\nAdam (lr=0.04, 110 iters)\n\nL_data + L_prior + Cauchy\n+ TV_x + tapered TV_t"),
        ("STAGE 5", "Dual Outputs &\nValidation", C_AMBER,
         "R_est (reflectivity)\nS_enh = W_Ormsby * R_est\n\nσ_tot = √(σ_wav² + σ_res²)\nConfidence mask R_mask\n\nF3 3D + 4 wells +\nMarmousi2 zero-shot"),
    ]
    sw = 2.22
    gap = (SLIDE_W - 0.96 - 5 * sw) / 4
    for i, (tag, stitle, col, body) in enumerate(stages):
        sx = 0.48 + i * (sw + gap)
        sy = y0 + 0.14
        sh = 3.65
        add_card(s4, sx, sy, sw, sh, fill=C_WHITE, border=col, border_pt=1.1, accent_top=col, accent_th=0.08, radius=0.05)
        add_pill(s4, sx + 0.50, sy + 0.22, 1.22, 0.27, tag, bg=col, fg=C_WHITE, size=8.4, bold=True)
        add_textbox(s4, sx + 0.10, sy + 0.58, sw - 0.20, 0.62, stitle,
                    size=12.8, color=C_NAVY, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.12)
        add_rect(s4, sx + 0.22, sy + 1.28, sw - 0.44, 0.015, fill=C_LINE)
        add_textbox(s4, sx + 0.14, sy + 1.40, sw - 0.28, 2.12, body,
                    size=9.9, color=C_TEXT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.TOP, line_spacing=1.24)
        if i < 4:
            arr = s4.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(sx + sw + 0.05), Inches(sy + 1.65),
                                      Inches(gap - 0.10), Inches(0.32))
            arr.fill.solid()
            arr.fill.fore_color.rgb = rgb(C_TEAL)
            arr.line.fill.background()
            _clear_shadow(arr)

    # Bottom: 3 Distinct Physical Quantities
    add_card(s4, 0.48, 5.10, SLIDE_W - 0.96, 1.82, fill=C_SLATE_LT, border=C_BORDER, radius=0.04)
    add_textbox(s4, 0.72, 5.22, 11.8, 0.28,
                "Critical Scientific Discipline — Three Strictly Distinct Physical Quantities (Never Conflated)",
                size=11.8, color=C_NAVY, bold=True)
    doms = [
        ("1. Observed Seismic  S_obs", "Band-limited (~15–60 Hz), noisy, embedded unknown/attenuated wavelet W(t). Evaluated via reconstruction NRMSE vs. S_rec = W * R_est.", C_NAVY, C_WHITE),
        ("2. Estimated Reflectivity  R_est", "Broadband, sparse, signed impedance-contrast spikes (NOT seismic). High-frequency content here is NOT automatically verified seismic resolution.", C_RED, C_RED_LT),
        ("3. Enhanced Seismic  S_enh", "Band-limited forward reconstruction S_enh = W_Ormsby * R_est (6–12–78–96 Hz, 0% > 125 Hz Nyquist). Safe to display alongside S_obs.", C_GREEN, C_GREEN_LT),
    ]
    dw = (SLIDE_W - 0.96 - 0.48 - 0.44) / 3
    for i, (dt, dd, dc, dbg) in enumerate(doms):
        dx = 0.72 + i * (dw + 0.22)
        add_card(s4, dx, 5.58, dw, 1.18, fill=dbg, border=dc, border_pt=0.9, radius=0.05)
        add_textbox(s4, dx + 0.14, 5.66, dw - 0.28, 0.28, dt, size=10.6, color=dc, bold=True)
        add_textbox(s4, dx + 0.14, 5.96, dw - 0.28, 0.72, dd, size=9.4, color=C_TEXT, line_spacing=1.18)

    # =========================================================================
    # SLIDE 5 — DATASETS & CONDITIONING PROTOCOL
    # =========================================================================
    s5, y0 = new_slide(prs, 5, "02 · Data", "Datasets & Conditioning Protocol",
                       "Three independent domains: synthetic training/validation, Dutch North Sea F3 3D, and external Marmousi2")

    # 3 dataset cards
    dsc = [
        ("Synthetic RGT + Q Suite", "TRAINING & CONTROLLED VALIDATION", C_BLUE, C_BLUE_LT, [
            ("Training (Stage 4C):", "400 synthetic sections (2,400 patches, 128×128), 2 ms, independent seeds."),
            ("Wavelets & Q:", "in_f3 ∈ [58, 72] Hz, p_Q = 0.30, varied dip/faults/noise."),
            ("Track A (In-domain):", "50 unseen geological models (paired model-level bootstrap)."),
            ("Track B (Cross-domain):", "30 independent corrected-dataset thin-bed sections."),
            ("Track C & D:", "1,120 controlled thin-bed tests (4–32 ms) + 10 OOD stress sections."),
        ]),
        ("F3 Netherlands Offshore 3D", "REAL FIELD VALIDATION (dGB / OPENDTECT)", C_TEAL, C_TEAL_LT, [
            ("SEG-Y volume:", "666.6 MB, int16, 651 IL (100–750) × 951 XL (300–1250), 462 samples."),
            ("Sampling & grid:", "4 ms (4–1848 ms, Nyquist 125 Hz); 600,515 live traces (18,586 missing in IL 701–750)."),
            ("Four wells:", "F02-1 (IL 362), F03-2 (IL 722), F03-4 (IL 442), F06-1 (IL 244)."),
            ("Polarity:", "Provisional reversed polarity (European/SEG-reverse: +ΔAI → trough)."),
            ("3D executed scope:", "32 unique inlines (4.92%, 100% of wells), incl. 21-IL contiguous cube (IL 352–372)."),
        ]),
        ("AGL Elastic Marmousi2", "ZERO-SHOT EXTERNAL BENCHMARK (CC BY 4.0)", C_NAVY, C_SLATE_LT, [
            ("Native elastic model:", "17 km wide × 3.5 km deep, 1.25 m grid (Vp, ρ; Martin et al., 2006)."),
            ("Depth → Time:", "Exact vertical TWT integration Δt = 2Δz / Vp → 2 ms, dx = 25 m (1061 × 681)."),
            ("Track M1 (3 regimes):", "M-A lossless (Q=∞), M-B piecewise Q=70 (>1500 ms, gain-bal), M-C uniform Q=65."),
            ("SNR sweep:", "6, 12 (primary), and 15 dB; zero-shot (never seen during training)."),
            ("Track M2 (Stress test):", "Official UH 2D elastic SYNTHETIC_time & Kirchhoff PreSTM (multiples + migration)."),
        ]),
    ]
    dcw = (SLIDE_W - 0.96 - 0.44) / 3
    for i, (t, sub, col, bg, blts) in enumerate(dsc):
        dx = 0.48 + i * (dcw + 0.22)
        add_card(s5, dx, y0 + 0.08, dcw, 4.18, fill=C_WHITE, border=C_BORDER, accent_top=col, accent_th=0.07, radius=0.04)
        add_pill(s5, dx + 0.18, y0 + 0.26, dcw - 0.36, 0.26, sub, bg=bg, fg=col, size=7.6, bold=True)
        add_textbox(s5, dx + 0.18, y0 + 0.60, dcw - 0.36, 0.36, t, size=14.0, color=C_NAVY, bold=True)
        add_rect(s5, dx + 0.18, y0 + 0.98, dcw - 0.36, 0.015, fill=C_LINE)
        add_bullets(s5, dx + 0.18, y0 + 1.12, dcw - 0.36, 3.00, blts, size=10.3, space_after=6.5, bullet_color=col)

    # Bottom conditioning bar
    add_card(s5, 0.48, 5.62, SLIDE_W - 0.96, 1.32, fill=C_WHITE, border=C_TEAL, border_pt=0.9, accent_left=C_TEAL, radius=0.04)
    add_textbox(s5, 0.72, 5.74, 11.8, 0.26, "3D-Consistent Field Conditioning & Normalization (Eliminates Inline Striping & Bright-Spot Distortion)",
                size=11.4, color=C_NAVY, bold=True)
    conds = [
        ("Band-limited resampling:", "4 ms → 2 ms via polyphase resample_poly (462 → 923 samples, zero phase/half-sample shift)."),
        ("Single global RMS (2482.72):", "Measured once across a 10% uniform sample of all 600,515 live F3 traces — keeps per-inline RMS CV at 0.69%–0.76%."),
        ("Missing-trace safety & no_clip:", "18,586 missing traces masked explicitly; unclipped amplitude (no_clip) preserves bright gas anomalies (>5 RMS)."),
    ]
    add_bullets(s5, 0.72, 6.06, 11.8, 0.80, conds, size=10.1, space_after=3.5, bullet_color=C_TEAL)

    # =========================================================================
    # SLIDE 6 — STAGE A: PRETRAINED 2D U-NET REFLECTIVITY PRIOR
    # =========================================================================
    s6, y0 = new_slide(prs, 6, "03 · Neural Prior", "Stage A: Pretrained 2D U-Net Reflectivity Prior",
                       "Compact, signed 2D UNetSmall trained purely on synthetic RGT + Q data and permanently frozen for field inversion")

    # Left: crisp architecture diagram
    add_img_fit(s6, "diag_unet_small.png", 0.48, y0 + 0.08, 7.62, 4.48, frame_border=C_BORDER, frame_pad=0.06)

    # Bottom-left equation box (alpha_4c scaling)
    add_card(s6, 0.48, y0 + 4.74, 7.62, 1.00, fill=C_SLATE_LT, border=C_BORDER, radius=0.05)
    add_textbox(s6, 0.66, y0 + 4.82, 7.26, 0.22, "Prior Amplitude Calibration (Single Fixed Global Gain — Zero Per-Trace Distortion)",
                size=9.3, color=C_TEAL, bold=True)
    add_eq(s6, "eq_alpha", 0.68, y0 + 5.06, 7.20, 0.56)

    # Right column: Training specs + Polarity collapse diagnostic
    add_card(s6, 8.38, y0 + 0.08, 4.47, 2.75, fill=C_WHITE, border=C_BORDER, accent_top=C_NAVY, radius=0.05)
    add_textbox(s6, 8.58, y0 + 0.22, 4.07, 0.28, "Training & Checkpoint Spec", size=12.2, color=C_NAVY, bold=True)
    add_bullets(s6, 8.58, y0 + 0.56, 4.07, 2.18, [
        ("Architecture:", "2D UNetSmall (1→16→32→64→128), 483,153 params, GroupNorm, ReLU."),
        ("Optimizer:", "Adam (lr = 5×10⁻⁴, wd = 10⁻⁵), batch 8, max 25 epochs, seed 42."),
        ("Loss & selection:", "L1 pixel loss; checkpoint picked by best val Pearson r = 0.6688 (epoch 22)."),
        ("Global scale α_4C:", "4.4920 on F3 3D · 3.9996 on Marmousi2 M-B."),
        ("Frozen status:", "All gradients locked (SHA-256 verified before & after every experiment)."),
    ], size=10.1, space_after=4.8, bullet_color=C_NAVY)

    add_card(s6, 8.38, y0 + 3.04, 4.47, 2.70, fill=C_AMBER_LT, border=C_AMBER, border_pt=0.9, accent_top=C_AMBER, radius=0.05)
    add_textbox(s6, 8.58, y0 + 3.18, 4.07, 0.28, "Key Audit Fix: Polarity Collapse", size=12.2, color=C_AMBER, bold=True)
    add_bullets(s6, 8.58, y0 + 3.52, 4.07, 2.10, [
        ("Early baseline bug:", "Selecting by val L1 alone yielded 0.0% negative recall (pred < −0.01 = 0% on F3) because sparse zeros dominate L1."),
        ("Fix (Stage 4C):", "Balanced signed RGT+Q synthetic dataset + linear 1×1 output + correlation-based model selection."),
        ("Verified output:", "Balanced positive & negative spikes; serves as structural prior — never final seismic alone."),
    ], size=10.1, space_after=5.5, bullet_color=C_AMBER)

    # =========================================================================
    # SLIDE 7 — STAGE B: MULTI-WELL WAVELET CALIBRATION (F3)
    # =========================================================================
    s7, y0 = new_slide(prs, 7, "04 · Wavelet Audit", "Stage B: Multi-Well Wavelet Calibration (F3)",
                       "Because no single F3 wavelet phase is uniquely identifiable, 7 explicit wavelet scenarios replace overconfident assumptions")

    # Left: wavelet comparison figure
    add_img_fit(s7, "fig_wavelets.png", 0.48, y0 + 0.06, 7.62, 4.42, frame_border=C_BORDER, frame_pad=0.06)

    # Bottom-left: LSQ equation + key insight
    add_card(s7, 0.48, y0 + 4.66, 7.62, 1.08, fill=C_BLUE_LT, border=C_BLUE, border_pt=0.8, radius=0.05)
    add_eq(s7, "eq_lsq_wav", 0.62, y0 + 4.76, 3.85, 0.62, align="left")
    add_textbox(s7, 4.58, y0 + 4.74, 3.38, 0.24, "Why PG-Well ≠ PG-Stat?",
                size=9.5, color=C_BLUE, bold=True)
    add_textbox(s7, 4.58, y0 + 4.98, 3.38, 0.68,
                "Well reflectivity is strongly blue (centroid 67.2–88.0 Hz vs. 62.5 Hz white). Deconvolving R shifts peak from 59.8 Hz (stat) → 35.2 Hz (joint LSQ, r = 0.873 vs. −stat).",
                size=8.9, color=C_TEXT, line_spacing=1.16)

    # Right: 7-scenario table + calibration takeaways
    add_textbox(s7, 8.36, y0 + 0.06, 4.50, 0.26, "Seven Evaluated Wavelet Scenarios", size=12.0, color=C_NAVY, bold=True)
    headers7 = ["ID", "Base Wavelet", "Pol.", "Phase", "Role"]
    rows7 = [
        ["S1", "Joint 4-well LSQ", "Rev (−)", "0°", "Primary (PG-Well)"],
        ["S2", "Pooled statistical", "Rev (−)", "0°", "Broadband (PG-Stat)"],
        ["S3−", "Joint LSQ (S1)", "Rev (−)", "−30°", "Phase uncertainty"],
        ["S3+", "Joint LSQ (S1)", "Rev (−)", "+30°", "Phase uncertainty"],
        ["S4−", "Statistical (S2)", "Rev (−)", "−30°", "Phase uncertainty"],
        ["S4+", "Statistical (S2)", "Rev (−)", "+30°", "Phase uncertainty"],
        ["S5", "Statistical (S2)", "Norm (+)", "0°", "Falsification ctrl"],
    ]
    add_styled_table(s7, 8.36, y0 + 0.36, 4.49, 2.55, headers7, rows7,
                     [0.48, 1.38, 0.68, 0.56, 1.39], font_size=8.7, header_size=8.8,
                     aligns=[PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.LEFT],
                     highlight_rows={0: C_TEAL_LT, 1: C_BLUE_LT, 6: C_RED_LT})

    add_card(s7, 8.36, y0 + 3.12, 4.49, 2.62, fill=C_WHITE, border=C_BORDER, accent_top=C_TEAL, radius=0.05)
    add_textbox(s7, 8.56, y0 + 3.26, 4.09, 0.26, "Key Calibration Findings (600–1300 ms)", size=11.4, color=C_NAVY, bold=True)
    add_bullets(s7, 8.56, y0 + 3.58, 4.09, 2.08, [
        ("Lateral stability:", "Statistical wavelets across 4 wells (484 traces) agree strongly (r = 0.918–0.987)."),
        ("Non-stationarity detected:", "Centroid drops 47.9 Hz (400–1200 ms) → 34.9 Hz (1000–1700 ms)."),
        ("Two TDRs audited:", "Checkshot sonic-drift (TDR-A) vs. OpendTect .wlt (TDR-B)."),
        ("Blind LOWO wavelets:", "Leave-one-well-out LSQ wavelets prevent test-well leakage."),
    ], size=9.8, space_after=4.8, bullet_color=C_TEAL)

    # =========================================================================
    # SLIDE 8 — STAGE C: PNP-MAP INVERSION FORMULATION (THEORY & FORMULAS)
    # =========================================================================
    s8, y0 = new_slide(prs, 8, "05 · Mathematical Theory", "Stage C: Plug-and-Play MAP Inversion Formulation",
                       "Non-convex variational objective solved per inline with zero field training labels (trace-length invariant)")

    # Hero objective card
    add_card(s8, 0.48, y0 + 0.04, SLIDE_W - 0.96, 0.92, fill=C_BLUE_LT, border=C_NAVY, border_pt=1.2, radius=0.06)
    add_eq(s8, "eq_map_full", 0.75, y0 + 0.16, SLIDE_W - 1.50, 0.68)

    # 5 term rows (sleek horizontal strips with exact rendered equations)
    terms = [
        ("1.00", C_NAVY, "Data Consistency", "L_data", "eq_t_data",
         "Forces W * R to match S_obs; C¹ cosine taper w_data=0 on 60 ms edges, ramps over 32 ms."),
        ("0.35", C_BLUE, "Learned U-Net Prior", "L_prior", "eq_t_prior",
         "Anchors inversion to frozen scaled prior R_p = α_4C·R_raw; suppresses null-space noise."),
        ("0.15", C_TEAL, "Cauchy Sparsity", "L_Cauchy", "eq_t_cauchy",
         "Shrinks small background speckles while protecting strong reflectors (σ_s = 0.35)."),
        ("0.08", C_GREEN, "Lateral TV", "L_TVx", "eq_t_tvx",
         "Charbonnier-smoothed horizontal TV (ε_tv = 10⁻⁴); boosts lateral continuity without vertical blur."),
        ("0.25", C_AMBER, "Edge Temporal TV", "L_TVt", "eq_t_tvt",
         "Weighted by w_edge = 1 − w_mid: suppresses 92 ms edge collars ONLY (0 in interior!)."),
    ]
    ry = y0 + 1.12
    rh = 0.68
    for wt, col, name, sym, eq_name, role in terms:
        add_card(s8, 0.48, ry, 8.75, rh, fill=C_WHITE, border=C_BORDER, accent_left=col, accent_th=0.06, radius=0.06)
        add_pill(s8, 0.66, ry + 0.17, 0.68, 0.34, f"λ = {wt}", bg=col, fg=C_WHITE, size=8.6, bold=True)
        add_textbox(s8, 1.42, ry + 0.10, 1.66, 0.48, f"{name}\n({sym})",
                    size=9.5, color=C_NAVY, bold=True, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.08)
        add_eq(s8, eq_name, 3.06, ry + 0.15, 2.74, 0.38, align="center", valign="center")
        add_textbox(s8, 5.88, ry + 0.08, 3.22, 0.52, role,
                    size=9.1, color=C_MUTED, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.14)
        ry += rh + 0.09

    # Right column: Solver settings card
    add_card(s8, 9.48, y0 + 1.12, 3.37, 3.76, fill=C_WHITE, border=C_BORDER, accent_top=C_TEAL, radius=0.05)
    add_textbox(s8, 9.68, y0 + 1.26, 2.97, 0.28, "Solver Configuration", size=12.0, color=C_NAVY, bold=True)
    add_bullets(s8, 9.68, y0 + 1.60, 2.97, 3.15, [
        ("Optimizer:", "Adam (lr = 0.04, β = (0.9, 0.999), ε = 10⁻⁸)."),
        ("Iterations:", "110 steps (~4.2 s/inline on CPU, 4 threads)."),
        ("Initialization:", "Warm start R₀ = R_p (not zeros)."),
        ("Convolution:", "F.conv1d (padding = c = 30), flipped kernel W[::-1]."),
        ("Length invariance:", "1/(n_x·n_t) scaling across n_t = 256 to 1061."),
        ("Determinism:", "Seed 42 + deterministic algorithms (0.0 parity)."),
    ], size=9.8, space_after=6.5, bullet_color=C_TEAL)

    # Bottom: Dual output S_enh formula bar
    add_card(s8, 0.48, y0 + 5.05, SLIDE_W - 0.96, 0.68, fill=C_TEAL_LT, border=C_TEAL, border_pt=0.9, radius=0.08)
    add_textbox(s8, 0.72, y0 + 5.20, 3.25, 0.36, "Final Broadband Seismic Output:",
                size=11.0, color=C_NAVY, bold=True, valign=MSO_ANCHOR.MIDDLE)
    add_eq(s8, "eq_senh", 3.85, y0 + 5.15, 8.70, 0.46, align="left")

    # =========================================================================
    # SLIDE 9 — BOUNDARY REGULARIZATION & AMPLITUDE FIDELITY (v1 -> v2)
    # =========================================================================
    s9, y0 = new_slide(prs, 9, "05 · Engineering Rectification", "Boundary Regularization & Amplitude Fidelity (v1 → v2)",
                       "Independent audit caught an unregularized 60 ms boundary collar and hard clipping — both eliminated without interior blur")

    add_img_fit(s9, "fig_boundary_fix.jpg", 0.48, y0 + 0.06, 7.65, 5.62, frame_border=C_BORDER, frame_pad=0.06)

    # Right: 2x2 KPI cards + concise summary
    add_kpi(s9, 8.40, y0 + 0.06, 2.12, 1.18, "8.0×", "Collar RMS Drop", "1.864 → 0.233 (PG-Well)\n7.2× on PG-Stat", accent=C_GREEN, val_size=22)
    add_kpi(s9, 10.72, y0 + 0.06, 2.12, 1.18, "12.3×", "Step Kink Drop", "At t = 64 ms edge\n2.154 → 0.175", accent=C_TEAL, val_size=22)
    add_kpi(s9, 8.40, y0 + 1.40, 2.12, 1.18, "34×", "Synthetic Edge Drop", "Zero-collar artifact\n0.167 → 0.0049", accent=C_BLUE, val_size=22)
    add_kpi(s9, 10.72, y0 + 1.40, 2.12, 1.18, "0.992", "Bright-Spot Ratio", "Up from 0.857 (no_clip)\n0.972 on PG-Stat", accent=C_AMBER, val_size=22)

    add_card(s9, 8.40, y0 + 2.78, 4.44, 2.94, fill=C_WHITE, border=C_BORDER, accent_top=C_NAVY, radius=0.05)
    add_textbox(s9, 8.60, y0 + 2.92, 4.04, 0.26, "What Was Fixed & Verified", size=11.8, color=C_NAVY, bold=True)
    add_bullets(s9, 8.60, y0 + 3.24, 4.04, 2.40, [
        ("v1 defect:", "Slicing all terms to [30 : nt−30] left 60 ms top/bottom collars completely unregularized."),
        ("v2 fix:", "Full-domain prior, Cauchy & TV_x + smooth C¹ cosine-tapered L_data + edge-only L_TVt (0 in interior)."),
        ("Muted-zone ringing:", "max |S_enh| drops 7.8× (4.862 → 0.623); RMS drops 14.7× (1.524 → 0.104)."),
        ("No hard clipping:", "Removing clip_norm = 5.0 cuts bright-spot (>5 RMS) NRMSE by 38.8%–59.0% with exact invertibility."),
        ("Zero interior blur:", "12 ms thin-bed valley/peak stays sharp (−0.164 vs. −0.157 for global TV_t)."),
    ], size=9.8, space_after=4.8, bullet_color=C_NAVY)

    # =========================================================================
    # SLIDE 10 — DUAL OUTPUTS & UNCERTAINTY-AWARE MASKING
    # =========================================================================
    s10, y0 = new_slide(prs, 10, "05 · Uncertainty Quantification", "Dual Outputs & Uncertainty-Aware Masking",
                        "Pixel-wise epistemic + residual uncertainty automatically rejects wrong-polarity models while keeping strong reflectors")

    # Left: Equations + summary stats
    add_card(s10, 0.48, y0 + 0.06, 4.55, 2.98, fill=C_WHITE, border=C_BORDER, accent_top=C_TEAL, radius=0.05)
    add_textbox(s10, 0.68, y0 + 0.18, 4.15, 0.26, "Uncertainty & Confidence Equations", size=11.6, color=C_NAVY, bold=True)

    add_rect(s10, 0.66, y0 + 0.50, 4.19, 0.66, fill=C_SLATE_LT, border=C_LINE, rounded=True, radius=0.10)
    add_eq(s10, "eq_uq_tot", 0.78, y0 + 0.56, 3.95, 0.54)
    add_textbox(s10, 0.68, y0 + 1.19, 4.15, 0.44,
                "σ_wav: std across 6 reversed wavelet scenarios (S1–S4±30°)\nσ_res: local 30 ms × 5-trace RMS of (S_obs − S_rec);  SNR = |R_est| / σ_tot",
                size=8.4, color=C_MUTED, line_spacing=1.18)

    add_rect(s10, 0.66, y0 + 1.68, 4.19, 0.52, fill=C_SLATE_LT, border=C_LINE, rounded=True, radius=0.10)
    add_eq(s10, "eq_uq_conf", 0.72, y0 + 1.74, 4.07, 0.40)

    add_rect(s10, 0.66, y0 + 2.30, 4.19, 0.52, fill=C_TEAL_LT, border=C_TEAL, border_pt=0.7, rounded=True, radius=0.10)
    add_eq(s10, "eq_uq_mask", 0.72, y0 + 2.36, 4.07, 0.40)

    # Compact UQ results table (F3 IL 362)
    h10 = ["Scenario", "Mean σ", "Mask %", "Strong %", "Conf in"]
    r10 = [
        ["PG-Well (S1)", "0.386", "45.0%", "98.4%", "0.545"],
        ["PG-Stat (S2)", "0.306", "52.7%", "98.9%", "0.614"],
        [("Wrong Pol (S5)", True, C_RED), "0.306", ("0.01%", True, C_RED), ("0.0%", True, C_RED), ("0.033*", True, C_RED)],
    ]
    add_styled_table(s10, 0.48, y0 + 3.22, 4.55, 1.48, h10, r10,
                     [1.30, 0.75, 0.80, 0.86, 0.84], font_size=8.9, header_size=8.8,
                     aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
                     highlight_rows={2: C_RED_LT})
    add_textbox(s10, 0.50, y0 + 4.72, 4.50, 0.20, "*Outside-mask mean confidence for S5 (0.01% passed mask).",
                size=7.8, color=C_MUTED, italic=True)

    add_card(s10, 0.48, y0 + 4.98, 4.55, 0.76, fill=C_GREEN_LT, border=C_GREEN, border_pt=0.85, radius=0.06)
    add_textbox(s10, 0.64, y0 + 5.06, 4.23, 0.60,
                "Built-In Safety Gate: Flipping polarity to normal (S5) yields r = −0.376 at wells and is automatically rejected (0.01% coverage). On Marmousi2 M-B, masked strong reflectors hit 99.8% sign accuracy (vs. 86.5% outside).",
                size=8.7, color=C_TEXT, line_spacing=1.18)

    # Right: fig09_confidence_and_uncertainty_mask
    add_img_fit(s10, "fig_f3_uq.jpg", 5.26, y0 + 0.06, 7.59, 5.62, frame_border=C_BORDER, frame_pad=0.06)

    # =========================================================================
    # SLIDE 11 — STAGE D: NON-STATIONARY HYBRID-Q WAVELET MODEL
    # =========================================================================
    s11, y0 = new_slide(prs, 11, "06 · Non-Stationary Physics", "Stage D: Non-Stationary Hybrid-Q Wavelet Model",
                        "E4-OneSided combines causal Kolsky–Futterman dispersion with Tikhonov-smoothed Welch residuals — zero shallow drift")

    # Left: Equations + design rules
    add_card(s11, 0.48, y0 + 0.06, 4.78, 2.95, fill=C_WHITE, border=C_BORDER, accent_top=C_BLUE, radius=0.05)
    add_textbox(s11, 0.66, y0 + 0.18, 4.42, 0.26, "Non-Stationary Operator & Hybrid-Q Equations", size=11.2, color=C_NAVY, bold=True)

    add_rect(s11, 0.64, y0 + 0.50, 4.46, 0.62, fill=C_SLATE_LT, border=C_LINE, rounded=True, radius=0.10)
    add_eq(s11, "eq_ns_conv", 0.72, y0 + 0.55, 4.30, 0.52)

    add_rect(s11, 0.64, y0 + 1.24, 4.46, 0.64, fill=C_BLUE_LT, border=C_BLUE, border_pt=0.6, rounded=True, radius=0.10)
    add_eq(s11, "eq_kf", 0.72, y0 + 1.29, 4.30, 0.54)

    add_rect(s11, 0.64, y0 + 2.00, 4.46, 0.64, fill=C_SLATE_LT, border=C_LINE, rounded=True, radius=0.10)
    add_eq(s11, "eq_e4_gate", 0.70, y0 + 2.05, 4.34, 0.54)

    add_textbox(s11, 0.66, y0 + 2.70, 4.42, 0.24,
                "f_ref = 40 Hz · Δt = max(0, t − t_ref) · λ_Q = 1.5, λ_t = 4.0, λ_f = 3.0",
                size=8.4, color=C_MUTED, italic=True)

    add_card(s11, 0.48, y0 + 3.18, 4.78, 2.54, fill=C_WHITE, border=C_BORDER, accent_top=C_GREEN, radius=0.05)
    add_textbox(s11, 0.66, y0 + 3.30, 4.42, 0.26, "Why E4-OneSided Beats Naive Sliding Windows", size=11.0, color=C_NAVY, bold=True)
    add_bullets(s11, 0.66, y0 + 3.60, 4.42, 2.04, [
        ("Stationary safeguard:", "Strictly identical to E0 for t ≤ 900 ms (0.0 drift); smoothly blends over 900–1100 ms."),
        ("Phase identifiability:", "Phase linked causally to Q_eff (not estimated freely per window!)."),
        ("Noise-aware Q estimate:", "Spectral-ratio fit yields Q_eff = 85.2 on F3 IL 362; falls back to Q = ∞ if flat."),
        ("Energy conservation:", "Exact ||W(t)||₂ = ||w_base||₂ per depth row for gain-balanced post-stack data."),
        ("Verified engine:", "10/10 unit tests PASS (gradcheck, dense parity < 10⁻⁵, 0.00 dB overfit at Q = ∞)."),
    ], size=9.4, space_after=4.2, bullet_color=C_GREEN)

    # Right: fig01_local_wavelets_and_time_varying_operator
    add_img_fit(s11, "fig_hybridq_op.png", 5.48, y0 + 0.06, 7.37, 5.62, frame_border=C_BORDER, frame_pad=0.06)

    # =========================================================================
    # SLIDE 12 — REAL F3: INLINE 362 FULL COMPARISON
    # =========================================================================
    s12, y0 = new_slide(prs, 12, "07 · Real F3 Field Results", "F3 North Sea Validation: Inline 362 Comparison",
                        "Fixed symmetric clip ±3.5, zero per-panel AGC, single global RMS normalization — passing through well F02-1 (XL 336)")

    add_img_fit(s12, "fig_f3_il362.jpg", 0.48, y0 + 0.06, 9.18, 5.60, align="left", valign="center", frame_border=C_BORDER, frame_pad=0.05)

    k12 = [
        ("0.957 / 0.990", "Forward Recon. r", "PG-Well / PG-Stat (vs. 0.825 U-Net)", C_NAVY),
        ("0.295 / 0.143", "Recon. NRMSE", "PG-Well / PG-Stat (vs. 0.609 U-Net)", C_BLUE),
        ("6.41 ms", "IL 362 ACF FWHM", "PG-Well (Orig 6.96 · U-Net 6.60 · S2 6.75)", C_TEAL),
        ("0.0%", "Energy > 125 Hz", "Strictly Nyquist-bounded (4 ms native)", C_GREEN),
        ("0.992 / 0.972", "Bright-Spot Ratio", "|S| > 5 RMS fidelity (vs. 1.167 U-Net)", C_AMBER),
    ]
    for i, (val, lbl, sub, col) in enumerate(k12):
        ky = y0 + 0.06 + i * 1.14
        add_card(s12, 9.88, ky, 2.97, 1.00, fill=C_WHITE, border=C_BORDER, accent_left=col, accent_th=0.065, radius=0.06)
        add_textbox(s12, 10.08, ky + 0.10, 2.64, 0.36, val, size=17.5, color=col, bold=True)
        add_textbox(s12, 10.08, ky + 0.47, 2.64, 0.22, lbl, size=9.8, color=C_NAVY, bold=True)
        add_textbox(s12, 10.08, ky + 0.69, 2.64, 0.24, sub, size=8.1, color=C_MUTED)

    # =========================================================================
    # SLIDE 13 — F3 THIN-BED CLINOFORMS & 3D CONSISTENCY
    # =========================================================================
    s13, y0 = new_slide(prs, 13, "07 · Real F3 Field Results", "F3 Clinoform Thin Beds & 3D Structural Consistency",
                        "Sharpens prograding clinoforms and preserves faults while scaling inline-by-inline to 3D with zero striping")

    # Left: Clinoform zoom
    add_img_fit(s13, "fig_f3_clinoform.jpg", 0.48, y0 + 0.04, 6.02, 3.85, frame_border=C_BORDER, frame_pad=0.05)
    add_card(s13, 0.48, 5.18, 6.02, 1.72, fill=C_WHITE, border=C_BORDER, accent_left=C_TEAL, radius=0.04)
    add_textbox(s13, 0.68, 5.28, 5.64, 0.25, "F02-1 Clinoforms & Fault Preservation (IL 362)", size=11.0, color=C_NAVY, bold=True)
    add_bullets(s13, 0.68, 5.56, 5.64, 1.24, [
        ("Clinoform sharpening:", "FS8, FS7, Truncation & MFS4 reflections gain crisp separation (Zone ACF FWHM 6.55 → 6.02 ms)."),
        ("Fault contrast:", "U-Net alone blurs faults (edge ratio 0.47); PG-MAP restores 0.66–0.72 (1.5×–2.3× stronger contrast in Zones 1–2)."),
        ("Discontinuity match:", "Correlation rises 0.635 (U-Net) → 0.774 (PG-Well) / 0.884 (PG-Stat)."),
    ], size=9.6, space_after=4.0, bullet_color=C_TEAL)

    # Right: 3D crossline & time slices
    add_img_fit(s13, "fig_f3_3d.jpg", 6.83, y0 + 0.04, 6.02, 3.85, frame_border=C_BORDER, frame_pad=0.05)
    add_card(s13, 6.83, 5.18, 6.02, 1.72, fill=C_WHITE, border=C_BORDER, accent_left=C_BLUE, radius=0.04)
    add_textbox(s13, 7.03, 5.28, 5.64, 0.25, "3D Subvolume Consistency (IL 352–372, 21 Inlines)", size=11.0, color=C_NAVY, bold=True)
    add_bullets(s13, 7.03, 5.56, 5.64, 1.24, [
        ("Zero inline striping:", "One global RMS + fixed α_4C yields per-inline RMS CV of 0.76% (PG-Well) / 0.69% (PG-Stat)."),
        ("Higher 3D coherence:", "Cross-inline adj. r rises 0.863 (Orig) → 0.894 (PG-Well) / 0.898 (PG-Stat); 3×3 semblance 0.818 → 0.853/0.858."),
        ("Honest CPU scope:", "32/651 unique inlines (4.92%) processed in 570.4 s (full 651 IL ≈ 3.7 h on CPU; 100% of 4 wells included)."),
    ], size=9.6, space_after=4.0, bullet_color=C_BLUE)

    # =========================================================================
    # SLIDE 14 — F3 FREQUENCY VALIDATION & NON-STATIONARY TRADE-OFF
    # =========================================================================
    s14, y0 = new_slide(prs, 14, "07 · Real F3 Field Results", "Frequency Validation & Non-Stationary F3 Trade-Off",
                        "Nyquist-bounded bandwidth extension is verified by independent wells and pure-noise falsification (no hallucination)")

    add_img_fit(s14, "fig_f3_spectra.png", 0.48, y0 + 0.06, SLIDE_W - 0.96, 3.85, frame_border=C_BORDER, frame_pad=0.06)

    c14 = [
        ("Nyquist-Safe Bandwidth Gain", C_GREEN, C_GREEN_LT, [
            ("60–95 Hz coherence:", "Rises 0.244 (Orig) → 0.305 (PG-Well); blind LOWO = 0.291 vs. 0.231 (U-Net)."),
            ("95–120 Hz band:", "Correctly stays near zero (−0.031) — pure noise floor, not boosted."),
            ("Centroid & -6 dB BW:", "47.3 → 50.9 Hz (PG-Well); BW 43.0 → 60.6 Hz (PG-Stat)."),
        ]),
        ("Pure-Noise Falsification: PASS", C_TEAL, C_TEAL_LT, [
            ("60–100 Hz noise gain:", "0.73× (PG-Well) and 0.69× (PG-Stat) — suppresses, never amplifies, pure noise."),
            ("Super-Nyquist (>125 Hz):", "Exactly 0.0% energy across all enhanced sections."),
            ("Key proof:", "High-frequency boost reflects real geology, not artificial sharpening."),
        ]),
        ("F3 Hybrid-Q: Honest Trade-Off", C_AMBER, C_AMBER_LT, [
            ("Deep 60–95 Hz gain:", "LOWO coherence improves 0.117 → 0.127 (PG-Well) and 0.088 → 0.103 (PG-Stat)."),
            ("Deep NRMSE trade-off:", "IL 362 deep NRMSE rises 0.266 → 0.308; 4-well broadband r is 0.371 vs. 0.376."),
            ("Decision:", "Keep Stationary PG-MAP as primary F3 engine; retain Hybrid-Q for high-Q-loss diagnostics."),
        ]),
    ]
    cw14 = (SLIDE_W - 0.96 - 0.40) / 3
    for i, (hd, col, bg, blts) in enumerate(c14):
        cx = 0.48 + i * (cw14 + 0.20)
        add_card(s14, cx, 5.24, cw14, 1.68, fill=C_WHITE, border=col, border_pt=0.9, accent_top=col, radius=0.04)
        add_textbox(s14, cx + 0.16, 5.34, cw14 - 0.32, 0.26, hd, size=10.8, color=col, bold=True)
        add_bullets(s14, cx + 0.16, 5.62, cw14 - 0.32, 1.22, blts, size=9.2, space_after=3.5, bullet_color=col)

    # =========================================================================
    # SLIDE 15 — FOUR-WELL INDEPENDENT VALIDATION
    # =========================================================================
    s15, y0 = new_slide(prs, 15, "07 · Real F3 Field Results", "Four-Well Independent Validation & TDR Sensitivity",
                        "Blind leave-one-well-out (LOWO) ties confirm zero test-well leakage while exposing time–depth sensitivity")

    add_img_fit(s15, "fig_f3_4well.png", 0.48, y0 + 0.06, 7.95, 5.56, frame_border=C_BORDER, frame_pad=0.06)

    # Right: Summary table + honest caveats
    add_textbox(s15, 8.66, y0 + 0.06, 4.19, 0.26, "4-Well Mean Metrics (600–1300 ms)", size=11.4, color=C_NAVY, bold=True)
    h15 = ["Method", "TDR-B r", "60–95 Hz", "TDR-A r", "Offset"]
    r15 = [
        ["Original", "0.376", "0.244", "0.149", "2.52 ms"],
        ["U-Net Baseline", "0.362", "0.231", "0.132", "2.71 ms"],
        ["PG-Well (S1)", ("0.395", True, C_GREEN), ("0.305", True, C_GREEN), "0.114", "3.28 ms"],
        ["PG-Well (LOWO)", ("0.391", True, C_TEAL), ("0.291", True, C_TEAL), "0.121*", "—"],
        ["PG-Stat (S2)", "0.376", "0.219", ("0.158", True, C_BLUE), ("2.44 ms", True, C_BLUE)],
        [("Wrong Pol (S5)", True, C_RED), ("−0.376", True, C_RED), ("−0.223", True, C_RED), ("−0.160", True, C_RED), "—"],
    ]
    add_styled_table(s15, 8.66, y0 + 0.36, 4.19, 2.38, h15, r15,
                     [1.30, 0.72, 0.76, 0.71, 0.70], font_size=8.6, header_size=8.6,
                     aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
                     highlight_rows={2: C_GREEN_LT, 3: C_TEAL_LT, 5: C_RED_LT})
    add_textbox(s15, 8.66, y0 + 2.76, 4.19, 0.18, "*TDR-A = checkshot-drift; TDR-B = OpendTect .wlt.",
                size=7.6, color=C_MUTED, italic=True)

    add_card(s15, 8.66, y0 + 3.04, 4.19, 2.66, fill=C_WHITE, border=C_BORDER, accent_top=C_AMBER, radius=0.05)
    add_textbox(s15, 8.86, y0 + 3.18, 3.79, 0.26, "Honest Field-Well QC Caveats", size=11.4, color=C_NAVY, bold=True)
    add_bullets(s15, 8.86, y0 + 3.50, 3.79, 2.10, [
        ("Statistical significance:", "4/4 wells are significantly positive (p < 0.05 vs. zero); 0/4 bootstrap Δr > 0 vs. Original."),
        ("TDR dominates:", "TDR-B (0.395) vs. TDR-A (0.114) shows time–depth uncertainty exceeds algorithm differences."),
        ("Missing metadata:", "Caliper (CALI) exists only on F02-1; F03-2 sits on incomplete IL 722 (587/951 XL)."),
        ("F03-4 datum conflict:", "Unresolved 4.1 m KB discrepancy (30.0 vs. 34.1 m); F06-1 checkshot ends at 1221 ms."),
    ], size=9.4, space_after=4.8, bullet_color=C_AMBER)

    # =========================================================================
    # SLIDE 16 — SYNTHETIC GROUND-TRUTH VALIDATION (TRACKS A–D)
    # =========================================================================
    s16, y0 = new_slide(prs, 16, "08 · Synthetic Ground-Truth", "Controlled Synthetic Validation (Tracks A–D)",
                        "Where exact R_true is known — paired bootstrap evaluated at the independent geological-model level")

    add_img_fit(s16, "fig_syn_comp.jpg", 0.48, y0 + 0.06, 7.20, 4.02, valign="top", frame_border=C_BORDER, frame_pad=0.05)

    # Bottom-left caption card
    add_card(s16, 0.48, y0 + 4.24, 7.20, 1.48, fill=C_BLUE_LT, border=C_BLUE, border_pt=0.8, radius=0.04)
    add_bullets(s16, 0.66, y0 + 4.38, 6.84, 1.24, [
        ("Oracle vs. Blind:", "PG-KnownW is an upper bound (known wavelet); PG-BlindStat uses blind statistical estimation."),
        ("Cross-domain payoff:", "On unseen Track B (N=30), PG-MAP improves 30/30 models (p = 0.000) — slashing NRMSE 1.537 → 0.841."),
        ("Controlled thin beds (Track C, N=1,120):", "Min separation improves 20 → 12 ms (S1) and 12 → 8 ms (S2); false peaks drop 0.87 → 0.51."),
    ], size=9.4, space_after=4.2, bullet_color=C_BLUE)

    # Right: Track A–D summary table
    add_textbox(s16, 7.94, y0 + 0.06, 4.91, 0.26, "Summary Across 4 Validation Tracks", size=11.8, color=C_NAVY, bold=True)
    h16 = ["Track / Metric", "U-Net", "PG-KnownW", "PG-BlindStat"]
    r16 = [
        [("Track A (In-domain, N=50)", True, C_NAVY), "", "", ""],
        ["  Refl. corr r (vs R_true)", "0.7116", ("0.7155", True, C_GREEN), "0.7046"],
        ["  Refl. NRMSE (↓)", "0.7024", ("0.6942", True, C_GREEN), "0.7200"],
        ["  Broadband corr (bb_corr)", "0.8801", ("0.8844", True, C_GREEN), "0.8732"],
        ["  Broadband SNR (dB, ↑)", "6.31", ("7.08", True, C_GREEN), "6.44"],
        ["  60–95 Hz coherence", "0.7044", ("0.7207", True, C_GREEN), "0.7079"],
        [("Track B (Cross-dom., N=30)", True, C_NAVY), "", "", ""],
        ["  Refl. corr r (30/30 ↑)", "0.4708", ("0.5376", True, C_GREEN), "0.5185"],
        ["  Refl. NRMSE (↓)", "1.5368", ("0.8414", True, C_GREEN), "0.9245"],
        ["  Broadband SNR (dB, ↑)", "3.79", ("5.82", True, C_GREEN), "5.23"],
        [("Track C (Thin-bed, N=1,120)*", True, C_NAVY), "", "", ""],
        ["  Min sep S1 / S2 (ms)", "20 / 12", ("12 / 8", True, C_GREEN), "—"],
        ["  SNR S1 / S2 (dB)", "1.68 / 3.05", ("7.61 / 10.48", True, C_GREEN), "—"],
        [("Track D (OOD stress, N=10)", True, C_NAVY), "", "", ""],
        ["  Refl. corr r (10/10 ↑)", "0.2259", ("0.2521", True, C_GREEN), "0.2205"],
    ]
    add_styled_table(s16, 7.94, y0 + 0.36, 4.91, 5.02, h16, r16,
                     [2.15, 0.86, 1.00, 0.90], font_size=8.6, header_size=8.8,
                     aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
                     highlight_rows={0: C_SLATE_LT, 6: C_SLATE_LT, 10: C_SLATE_LT, 13: C_SLATE_LT})
    add_textbox(s16, 7.94, y0 + 5.44, 4.91, 0.24, "*Track B PG-BlindStat improves 30/30 models (p = 0.000). Track C middle col = PG-Well (S1) / PG-Stat (S2).",
                size=7.4, color=C_MUTED, italic=True)

    # =========================================================================
    # SLIDE 17 — MARMOUSI2 ZERO-SHOT BENCHMARK (Q = 70)
    # =========================================================================
    s17, y0 = new_slide(prs, 17, "09 · External Benchmark", "Zero-Shot Marmousi2 Benchmark (Q = 70, 12 dB)",
                        "Independent AGL elastic model (17 km × 3.5 km, converted via exact Δt = 2Δz/Vp) — never seen during training")

    add_img_fit(s17, "fig_marm_q70.jpg", 0.48, y0 + 0.04, 7.45, 5.05, frame_border=C_BORDER, frame_pad=0.05)
    add_textbox(s17, 0.50, y0 + 5.18, 7.40, 0.48,
                "Dashed green line (1500 ms) marks the Q = ∞ → Q = 70 attenuation onset. Fixed clips (±0.06 dim. R; ±2.6 seismic), zero AGC.\nHybrid-Q restores deep attenuated horizons beneath 1500 ms while staying identical to Stationary PG in the lossless overburden.",
                size=8.4, color=C_MUTED, italic=True, line_spacing=1.18)

    # Right: Benchmark table + UH PreSTM
    add_textbox(s17, 8.16, y0 + 0.04, 4.69, 0.26, "Track M1 (12 dB, Full Sub-Seafloor)", size=11.4, color=C_NAVY, bold=True)
    h17 = ["Regime / Method", "Refl r", "bb_corr", "60–95 Hz"]
    r17 = [
        [("M-A: Lossless (Q = ∞)", True, C_NAVY), "", "", ""],
        ["  Classical (no prior)", "0.3498", "0.7688", "0.0627"],
        ["  Stationary PG-MAP", "0.7218", "0.9166", "0.8336"],
        ["  Hybrid-Q (E4-1S)", ("0.7220", True, C_GREEN), ("0.9167", True, C_GREEN), "0.8332"],
        [("M-B: Piecewise Q = 70", True, C_NAVY), "", "", ""],
        ["  Classical (no prior)", "0.3241", "0.6680", "−0.2353"],
        ["  Pretrained U-Net", "0.6146", "—", "—"],
        ["  Stationary PG-MAP", "0.6448", "0.8381", "0.7220"],
        ["  Hybrid-Q (E4-1S)", ("0.6648", True, C_GREEN), ("0.8673", True, C_GREEN), ("0.7333", True, C_GREEN)],
        [("M-C: Uniform Q = 65", True, C_NAVY), "", "", ""],
        ["  Stationary PG-MAP", "0.4523", "0.5954", "0.2342"],
        ["  Hybrid-Q (E4-1S)", ("0.4918", True, C_GREEN), ("0.6606", True, C_GREEN), ("0.2455", True, C_GREEN)],
    ]
    add_styled_table(s17, 8.16, y0 + 0.34, 4.69, 3.68, h17, r17,
                     [2.15, 0.82, 0.84, 0.88], font_size=8.5, header_size=8.6,
                     aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
                     highlight_rows={0: C_SLATE_LT, 4: C_SLATE_LT, 8: C_GREEN_LT, 9: C_SLATE_LT})
    add_textbox(s17, 8.16, y0 + 4.04, 4.69, 0.18, "Note: Two-sided Hybrid-Q (E4-2S) reaches r = 0.5074, bb_corr = 0.6846 on M-C.",
                size=7.4, color=C_MUTED, italic=True)

    add_card(s17, 8.16, y0 + 4.28, 4.69, 1.40, fill=C_TEAL_LT, border=C_TEAL, border_pt=0.85, radius=0.05)
    add_textbox(s17, 8.34, y0 + 4.38, 4.33, 0.24, "Track M2: Official UH Elastic Kirchhoff PreSTM", size=10.2, color=C_NAVY, bold=True)
    add_bullets(s17, 8.34, y0 + 4.64, 4.33, 0.96, [
        ("UH_SYNTHETIC_time:", "Single pseudo-well LSQ jumps zero-lag r from −0.512 → 0.890 (aligns 12 ms causal delay)."),
        ("UH_Kirchhoff_PreSTM:", "Quiet flank r reaches 0.724 (0.677 zero-lag); fault core stays 0.190 (migration + multiple limits)."),
    ], size=8.8, space_after=3.5, bullet_color=C_TEAL)

    # =========================================================================
    # SLIDE 18 — MARMOUSI2 GEOLOGICAL ZOOMS & THIN-BED RESOLUTION
    # =========================================================================
    s18, y0 = new_slide(prs, 18, "09 · External Benchmark", "Marmousi2 Geological Zooms & Thin-Bed Resolution",
                        "Standalone verification: ACF FWHM, controlled 4–20 ms doublet separation, and 4 structural zooms (Q = 70)")

    add_img_fit(s18, "fig_marm_zooms.jpg", 0.48, y0 + 0.04, 6.02, 4.35, frame_border=C_BORDER, frame_pad=0.05)
    add_img_fit(s18, "fig_marm_thinbed.png", 6.83, y0 + 0.04, 6.02, 4.35, frame_border=C_BORDER, frame_pad=0.05)

    k18 = [
        ("87.5%", "Deep 12 ms Same-Pol", "Hybrid-Q @ Q=70, 12 dB\n(Orig 0% · U-Net 12.5% · Stat 37.5%)", C_GREEN),
        ("9.91 ms", "Deep Q=70 ACF FWHM", "Hybrid-Q (vs. 11.38 Orig,\n10.81 Stat-PG, 6.68 Target)", C_TEAL),
        ("43.95 Hz", "Deep -6 dB Bandwidth", "Hybrid-Q (vs. 29.79 Orig,\n34.18 Stat-PG, 32.23 U-Net)", C_BLUE),
        ("4 ms", "Lossless Opp-Pol", "100% resolved @ Q=∞, 12 dB\n(100% polarity preserved)", C_NAVY),
        ("0.857", "Deep Q=70 bb_corr", "Hybrid-Q (vs. 0.734 Orig,\n0.792 U-Net, 0.816 Stat-PG)", C_AMBER),
    ]
    kw18 = (SLIDE_W - 0.96 - 4 * 0.16) / 5
    for i, (val, lbl, sub, col) in enumerate(k18):
        add_kpi(s18, 0.48 + i * (kw18 + 0.16), 5.76, kw18, 1.16, val, lbl, sub, accent=col, val_size=17.5)

    # =========================================================================
    # SLIDE 19 — MAP LOSS ABLATION: QUANTITATIVE RESULTS
    # =========================================================================
    s19, y0 = new_slide(prs, 19, "10 · Ablation Study", "MAP Loss Ablation Study: Quantitative Results",
                        "Isolated 7-configuration experiment on Marmousi2 M-B (12 dB, identical warm start, seed 42, bit-for-bit A5 parity)")

    # Top-left: larger crisp 6-panel metric bar chart (ar=1.926 -> 6.84 x 3.55 in)
    add_img_fit(s19, "fig_abl_metrics.png", 0.48, y0 + 0.04, 6.95, 3.45, align="left", valign="top", frame_border=C_BORDER, frame_pad=0.05)

    # Top-right: 2 KPI cards + Secondary F3 IL 362 Check card (fills horizontal balance!)
    add_kpi(s19, 7.66, y0 + 0.04, 2.48, 1.06, "+0.107 r", "Prior Jump (A1 → A2)", "False peaks −84.6% (16.98→2.61)", accent=C_BLUE, val_size=19)
    add_kpi(s19, 10.37, y0 + 0.04, 2.48, 1.06, "0.000", "A5 vs. Stage 5 v2", "Bit-for-bit parity (seed 42)", accent=C_GREEN, val_size=19)

    add_card(s19, 7.66, y0 + 1.26, 5.19, 2.23, fill=C_WHITE, border=C_BORDER, accent_top=C_NAVY, radius=0.05)
    add_textbox(s19, 7.86, y0 + 1.38, 4.79, 0.26, "Secondary Field-Data Check: Real F3 IL 362 (No True R)", size=10.6, color=C_NAVY, bold=True)
    add_bullets(s19, 7.86, y0 + 1.68, 4.79, 1.72, [
        ("Mirrors Marmousi2 M-B:", "NRMSE vs. A5: A1 = 0.755, A2 = 0.073, A3 = 0.062, A4 = 0.0002, B1 = 0.078."),
        ("A1 extreme overfitting:", "rec_nrmse drops to 0.0407; reflectivity RMS inflates +40.5%."),
        ("L_TVt boundary control:", "Reduces top/bottom collar RMS by −6.6% / −7.3% (no interior shift)."),
        ("B2 higher field sensitivity:", "Shifts 0.191 vs. A5 (vs. 0.111 on M-B) under coherent field residuals."),
        ("Strict discipline:", "No correlation/MAE against true R (unavailable on field seismic)."),
    ], size=8.9, space_after=3.2, bullet_color=C_NAVY)

    # Bottom: Full-width crisp 7-row ablation table
    h19 = ["Experiment", "Corr r (↑)", "MAE dim (↓)", "NRMSE (↓)", "Amp RMS", "FWHM (ms)", "FP/tr (↓)", "rec_nrmse", "clean_nrmse", "coh 60–95", "Pairs"]
    r19 = [
        ["A1 Data-only", "0.5337", "0.007112", "0.8772", "0.768*", "7.96*", ("16.98", True, C_RED), "0.1322*", "0.2155", "0.2768", "4/6"],
        ["A2 Data + Prior", "0.6404", "0.004351", "0.7693", "0.591", "10.15", "2.61", "0.2283", "0.2206", "0.6833", "5/6"],
        ["A3 + Cauchy", "0.6449", "0.004179", "0.7662", "0.587", "10.11", "2.58", "0.2315", "0.2185", "0.6996", "5/6"],
        ["A4 + TVx", "0.6448", "0.004064", "0.7669", "0.579", "10.30", "2.36", "0.2423", ("0.2123", True, C_GREEN), "0.7220", "5/6"],
        ["A5 Full MAP (ref)", "0.6448", "0.004064", "0.7669", "0.579", "10.30", "2.36", "0.2423", ("0.2123", True, C_GREEN), "0.7220", "5/6"],
        ["B1 L1 sparsity†", ("0.6535", True, C_GREEN), ("0.003725", True, C_GREEN), ("0.7619", True, C_GREEN), "0.564", "10.12", ("2.16", True, C_GREEN), "0.2551", "0.2149", ("0.7443", True, C_GREEN), "5/6"],
        ["B2 L1 data†", "0.6406", "0.004249", "0.7702", "0.578", "10.17", "2.23", "0.2442", "0.2379", "0.6932", "5/6"],
    ]
    add_styled_table(s19, 0.48, 4.86, SLIDE_W - 0.96, 1.92, h19, r19,
                     [1.75, 1.05, 1.15, 1.05, 1.00, 1.08, 0.98, 1.12, 1.22, 1.12, 0.853],
                     font_size=8.9, header_size=8.8, pad_tb=0.015,
                     aligns=[PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT] * 9 + [PP_ALIGN.CENTER],
                     highlight_rows={0: C_RED_LT, 4: C_TEAL_LT, 5: C_GREEN_LT})
    add_textbox(s19, 0.48, 6.84, SLIDE_W - 0.96, 0.22,
                "*A1 overfits 12 dB noise (rec_nrmse 0.132 ≪ Morozov noise floor 0.2418); FWHM & Amp RMS are noise-inflated.  †Fixed-weight comparison (not independently tuned).  Frozen 4C prior R_4c: r = 0.6146, FP/tr = 3.27.",
                size=7.9, color=C_MUTED, italic=True)

    # =========================================================================
    # SLIDE 20 — CONVERGENCE, BOUNDARY PROOF & B1/B2 SCALE ANALYSIS
    # =========================================================================
    s20, y0 = new_slide(prs, 20, "10 · Ablation Study", "Convergence, Boundary Isolation & Loss-Scale Analysis",
                        "Every regularized config converges smoothly in ~50–60 iterations; A1 drifts unboundedly away from the prior")

    add_img_fit(s20, "fig_abl_loss.png", 0.48, y0 + 0.06, 7.65, 4.35, frame_border=C_BORDER, frame_pad=0.05)

    add_card(s20, 0.48, y0 + 4.58, 7.65, 1.12, fill=C_AMBER_LT, border=C_AMBER, border_pt=0.85, radius=0.05)
    add_textbox(s20, 0.66, y0 + 4.66, 7.29, 0.24, "Why Fixed-Weight B1 (L1) Beats A5 (Cauchy) at Identical λ_s = 0.15:",
                size=9.8, color=C_AMBER, bold=True)
    add_eq(s20, "eq_cauchy_deriv", 0.68, y0 + 4.92, 4.10, 0.56, align="left")
    add_textbox(s20, 4.88, y0 + 4.92, 3.08, 0.68,
                "L1 slope is 2.86×–175× stronger at EVERY amplitude (4.53× larger loss at iter 110). It crushes 92% near-zero background (−14.2% bg MAE) while slightly trimming strong peaks (0.410 vs. 0.417) and recall (−253 peaks).",
                size=8.3, color=C_TEXT, line_spacing=1.16)

    # Right: 4 crisp takeaway cards
    cards20 = [
        ("1. L_prior Is Essential", C_BLUE,
         "A1 drifts from 0 → 0.751 in prior MSE and degrades frozen 4C (0.615 → 0.534). Adding L_prior lifts r by +0.107 and cuts false peaks −84.6%."),
        ("2. L_Cauchy + L_TVx Synergy", C_TEAL,
         "Cauchy preserves bright spikes (0.341 vs. 0.340) without shrinkage. TV_x boosts Fault_Core r (+0.009), 60–95 Hz coherence (+0.022), and snaps SaltFlank 12 ms exact."),
        ("3. L_TVt Is Strictly Edge-Only", C_GREEN,
         "Bottom-ramp |Δ_t R| drops −26.5% (M-B); max |A5 − A4| = 0.723 in collar, 0.024 right at ramp idx=46, 6.6×10⁻⁴ past [76:-76], 0.0 at trace zooms."),
        ("4. B2 (L1 Data) & Verdict", C_NAVY,
         "B2 is slightly weaker on Gaussian noise (r = 0.641) with 20× larger final ‖∇L‖₂, but best peak precision (0.833). Overall: A5 is justified; Cauchy λ_s=0.15 is conservative."),
    ]
    for i, (hd, col, txt) in enumerate(cards20):
        cy = y0 + 0.06 + i * 1.44
        add_card(s20, 8.38, cy, 4.47, 1.30, fill=C_WHITE, border=C_BORDER, accent_left=col, radius=0.05)
        add_textbox(s20, 8.58, cy + 0.14, 4.10, 0.26, hd, size=11.0, color=col, bold=True)
        add_textbox(s20, 8.58, cy + 0.42, 4.10, 0.78, txt, size=9.6, color=C_TEXT, line_spacing=1.20)

    # =========================================================================
    # SLIDE 21 — INTERPRETING CORRELATION: SPECTRAL CEILING & ERROR BUDGET
    # =========================================================================
    s21, y0 = new_slide(prs, 21, "11 · Deep Analysis", "Interpreting Correlation: Spectral Ceiling & Error Budget",
                        "Why raw 2 ms spike correlation r = 0.645 is physically strong — and where the remaining gap actually lives")

    add_img_fit(s21, "chart_spectral_ceiling.png", 0.48, y0 + 0.04, SLIDE_W - 0.96, 3.88, frame_border=C_BORDER, frame_pad=0.05)

    b21 = [
        ("Beats Noiseless 55 Hz Oracle", C_GREEN, C_GREEN_LT,
         "S_obs has 95.8% energy ≤ 55 Hz (noiseless ceiling = 0.618 vs. raw 250 Hz R_true). Zero-shot A5 hits 0.645 on Q=70 M-B and 0.722 on lossless M-A (matching the 80 Hz oracle!)."),
        ("High Band-Limited & Reflector r", C_TEAL, C_TEAL_LT,
         "Within seismic bands: 15–55 Hz = 0.935, 55–80 Hz = 0.754, 80–100 Hz = 0.681, 100–150 Hz = 0.576. On true reflectors (|R| > 0.015): r = 0.879. Broadband bb_corr = 0.838 (M-B) / 0.917 (M-A)."),
        ("Why It Isn't 0.90+ (Physics)", C_AMBER, C_AMBER_LT,
         "42.7% of raw R_true energy is in 100–250 Hz (125–250 Hz does not exist in 4 ms F3!). Also, shifting R_5 by just ±2 ms drops r from 0.645 → 0.52–0.55; 23% energy sits on ±2 ms spike shoulders."),
    ]
    bw21 = (SLIDE_W - 0.96 - 0.40) / 3
    for i, (hd, col, bg, txt) in enumerate(b21):
        bx = 0.48 + i * (bw21 + 0.20)
        add_card(s21, bx, 5.26, bw21, 1.66, fill=bg, border=col, border_pt=0.9, accent_top=col, radius=0.04)
        add_textbox(s21, bx + 0.16, 5.38, bw21 - 0.32, 0.26, hd, size=10.8, color=col, bold=True)
        add_textbox(s21, bx + 0.16, 5.68, bw21 - 0.32, 1.14, txt, size=9.4, color=C_TEXT, line_spacing=1.22)

    # =========================================================================
    # SLIDE 22 — LIMITATIONS, FALSIFICATION & FUTURE ROADMAP
    # =========================================================================
    s22, y0 = new_slide(prs, 22, "12 · Outlook", "Honest Limitations & Prioritized Future Roadmap",
                        "Explicitly documenting current physical ceilings and concrete steps to push raw correlation from 0.64 → 0.72–0.80+")

    # Left: Honest Limitations
    add_card(s22, 0.48, y0 + 0.08, 5.95, 5.60, fill=C_WHITE, border=C_BORDER, accent_top=C_RED, radius=0.022)
    add_textbox(s22, 0.72, y0 + 0.24, 5.47, 0.30, "Current Limitations & Verified Boundaries", size=13.0, color=C_RED, bold=True)
    add_bullets(s22, 0.72, y0 + 0.66, 5.47, 4.82, [
        ("Small frozen U-Net prior:", "Only 400 synthetic sections (2,400 patches), 483k params, pure L1 loss, p_Q = 0.30, in_f3 ∈ [58, 72] Hz — caps sharpness (FWHM 9.7 ms)."),
        ("Static prior anchor:", "‖R − R_4c‖² pulls peaks back toward soft 9.7 ms pulses, leaving strong-reflector peak amplitude ratio at ~0.42."),
        ("Sub-tuning Rayleigh limit:", "Same-polarity doublets < 8 ms merge in band-limited S_enh (physically unavoidable under Ormsby 6–12–78–96 Hz)."),
        ("F3 non-stationary trade-off:", "Hybrid-Q improves deep 60–95 Hz well coherence (+0.010/+0.015) but raises deep NRMSE (0.266 → 0.308) — Stationary stays default on F3."),
        ("Field well-tie uncertainty:", "F03-4 4.1 m KB conflict, CALI only on F02-1, TDR-A vs. TDR-B gap (0.114 vs. 0.395), no 3D horizon/fault grids."),
        ("Compute constraint (CPU):", "32/651 F3 inlines processed (4.92%; full cube ≈ 3.7 h, 17 GB float32). No impulsive-outlier test yet for B2."),
    ], size=10.6, space_after=8.5, bullet_color=C_RED)

    # Right: 4-step prioritized roadmap
    add_textbox(s22, 6.80, y0 + 0.08, 6.05, 0.28, "Prioritized Upgrade Roadmap", size=13.0, color=C_NAVY, bold=True)
    steps = [
        ("STEP 1 · NO RETRAINING (CPU)", "Cauchy (λ_s, σ_s) + IRL1 Pareto Sweep", C_TEAL,
         "Tune matched-strength Cauchy vs. L1 on synthetic val (never on test Marmousi2) and add 2–3 outer IRL1 steps to sharpen ±2 ms shoulders (+0.01 to +0.03 r)."),
        ("STEP 2 · STAGE 4D (GPU)", "Stronger Prior + Composite Physics Loss", C_BLUE,
         "Scale to 2,000–5,000 sections (p_Q = 0.7, in_f3 = 35–75 Hz, phase/polarity aug), base = 32/64 ResUNet, and L1 + (1 − r) + spectral + forward-consistency loss."),
        ("STEP 3 · STAGE 5B (GPU)", "Wavelet-Conditioned Self-Supervised Fine-Tuning", C_GREEN,
         "Replace static frozen anchor with deep-unrolled PnP (passing W directly) or Stage 5B adaptation minimizing ‖W(t)*f_θ(S) − S‖² + masked-trace consistency."),
        ("STEP 4 · PRODUCTION 3D", "Full-Volume 3D & Multi-Attribute Inversion", C_NAVY,
         "Process all 651 F3 inlines on GPU (<10 min), extend to true 3D CNN + lateral fault-preserving TV, and couple with AVO / acoustic impedance inversion."),
    ]
    for i, (tag, hd, col, body) in enumerate(steps):
        sy = y0 + 0.44 + i * 1.32
        add_card(s22, 6.80, sy, 6.05, 1.18, fill=C_WHITE, border=col, border_pt=0.9, accent_left=col, radius=0.05)
        add_pill(s22, 7.00, sy + 0.14, 2.55, 0.24, tag, bg=col, fg=C_WHITE, size=7.6, bold=True)
        add_textbox(s22, 7.00, sy + 0.40, 5.65, 0.26, hd, size=11.0, color=C_NAVY, bold=True)
        add_textbox(s22, 7.00, sy + 0.68, 5.65, 0.44, body, size=9.2, color=C_MUTED, line_spacing=1.16)

    # =========================================================================
    # SLIDE 23 — CONCLUSIONS & THANK YOU
    # =========================================================================
    s23, y0 = new_slide(prs, 23, "13 · Summary", "Conclusions & Acknowledgments")

    pillars = [
        ("1. Self-Supervised & Safe", C_NAVY,
         "Frozen 2D UNetSmall + PnP-MAP enhances real F3 seismic with zero field labels, 0% energy > 125 Hz, pure-noise gain 0.69×–0.73×, and 0.992 bright-spot fidelity."),
        ("2. Verified Resolution Gains", C_TEAL,
         "Thin-bed limit improves 20 → 12 ms (PG-Well) and 12 → 8 ms (PG-Stat). On F3, 60–95 Hz well coherence rises 0.244 → 0.305 (blind LOWO 0.291) with 0.69%–0.76% 3D RMS CV."),
        ("3. Non-Stationary & Marmousi2", C_GREEN,
         "Zero-shot Marmousi2: r = 0.722 (Q=∞), 0.645 → 0.665 (Hybrid-Q, Q=70). Deep 12 ms same-polarity doublet recovery jumps 0% (Orig) / 37.5% (Stat) → 87.5% (Hybrid-Q)."),
        ("4. Every Term Quantified", C_BLUE,
         "7-config ablation proves L_prior is essential (+0.107 r, −84.6% fp/tr), Cauchy protects spikes, TV_x improves faults (+0.009), TV_t guards edges (−26.5%), and UQ rejects wrong polarity (0.01%)."),
    ]
    pw23 = (SLIDE_W - 0.96 - 3 * 0.22) / 4
    for i, (hd, col, txt) in enumerate(pillars):
        px = 0.48 + i * (pw23 + 0.22)
        add_card(s23, px, y0 + 0.14, pw23, 2.38, fill=C_WHITE, border=C_BORDER, accent_top=col, accent_th=0.075, radius=0.05)
        add_textbox(s23, px + 0.18, y0 + 0.32, pw23 - 0.36, 0.34, hd, size=12.0, color=col, bold=True)
        add_rect(s23, px + 0.18, y0 + 0.70, pw23 - 0.36, 0.014, fill=C_LINE)
        add_textbox(s23, px + 0.18, y0 + 0.84, pw23 - 0.36, 1.56, txt, size=10.3, color=C_TEXT, line_spacing=1.24)

    # Central Thank You banner (clean light navy tint)
    add_card(s23, 0.48, 3.86, SLIDE_W - 0.96, 1.88, fill=C_NAVY, border=None, radius=0.04)
    add_rect(s23, 0.48, 3.86, 0.16, 1.88, fill=C_TEAL)
    # White circular/rounded badge for logo on navy banner
    add_card(s23, 1.05, 4.14, 1.26, 1.32, fill=C_WHITE, border=None, radius=0.14)
    add_img_fit(s23, "logo_ism_clean.png", 1.15, 4.22, 1.06, 1.16, align="center", valign="center")

    add_textbox(s23, 2.68, 4.16, 6.8, 0.62, "Thank You  —  Questions & Discussion",
                size=28.0, color=C_WHITE, bold=True)
    add_textbox(s23, 2.68, 4.86, 7.6, 0.56,
                "Md Ashraf   |   IIT ISM Dhanbad   |   December 2026\nIndian Institute of Technology (Indian School of Mines), Dhanbad",
                size=12.5, color="#CBD5E1", line_spacing=1.28)

    add_pill(s23, 10.22, 4.44, 2.25, 0.36, "20/20 SHA-256 VERIFIED", bg=C_TEAL, fg=C_WHITE, size=8.6, bold=True)
    add_pill(s23, 10.22, 4.92, 2.25, 0.36, "100% REPRODUCIBLE CODE", bg="#1E3A5F", fg="#E2E8F0", border=C_TEAL, size=8.3, bold=True)

    # Attribution & Key References footer card
    add_card(s23, 0.48, 5.96, SLIDE_W - 0.96, 0.98, fill=C_SLATE_LT, border=C_BORDER, radius=0.04)
    add_textbox(s23, 0.72, 6.06, SLIDE_W - 1.44, 0.22, "Dataset Attribution & Key References",
                size=9.4, color=C_NAVY, bold=True)
    add_textbox(s23, 0.72, 6.29, SLIDE_W - 1.44, 0.58,
                "• F3 Demo 2023: Dutch North Sea 3D seismic survey and well logs, dGB Earth Sciences / OpendTect.\n"
                "• AGL Elastic Marmousi2: © 2004 Allied Geophysical Laboratory, Univ. of Houston (CC BY 4.0: creativecommons.org/licenses/by/4.0). Martin, G. S., Wiley, R., & Marfurt, K. J. (2006), The Leading Edge, 25(2), 156–166.\n"
                "• Viscoacoustic Theory: Kolsky (1956), Phil. Mag. 1(8), 693–710; Futterman (1962), JGR 67(13), 5279–5291; Kjartansson (1979), JGR 84(B9), 4737–4748.",
                size=8.1, color=C_MUTED, line_spacing=1.22)

    prs.save(str(OUT_PPTX))
    print(f"SAVED: {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1e6:.2f} MB, {len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
