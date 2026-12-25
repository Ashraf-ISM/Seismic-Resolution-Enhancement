"""Build both LaTeX/PDF and editable DOCX from single-source report modules.

Edit the three metadata variables below to add your supervisor name, roll number,
or alternative name spelling before re-running this script:
    STUDENT_NAME = "Md Ashraf"
    ROLL_NUMBER = ""       # e.g. "23MC0049"
    GUIDE_NAME = ""        # e.g. "Prof. A. B. Surname, Dept. of Applied Geophysics"
"""

# --- Editable title-page metadata ---
STUDENT_NAME = "Md Ashraf"
ROLL_NUMBER = ""
GUIDE_NAME = ""
REPORT_DATE = "December 2026"
REPORT_TITLE = (
    "Self-Supervised Physics-Guided Seismic Resolution Enhancement "
    "with Wavelet Uncertainty Quantification"
)
REPORT_SUBTITLE = (
    "Evaluation on the Netherlands Offshore F3 Survey, "
    "Synthetic Ground-Truth Models, and the Elastic Marmousi2 Benchmark"
)
DEGREE_LINE = "M.Sc. (Tech.) Final Project Report"
DEPARTMENT = "Department of Applied Geophysics"
INSTITUTE = "Indian Institute of Technology (Indian School of Mines), Dhanbad"

import re
import sys
import subprocess
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = Path(__file__).resolve().parent
TMP_IMGS = Path("/tmp/report_imgs")

sys.path.insert(0, str(SRC_DIR))
from tables_and_figures import FIGURES, TABLES, REFERENCES
from chapters_1_to_5 import ABSTRACT_PARAGRAPHS, KEYWORDS, CHAPTERS_1_TO_5
from chapters_6_to_10 import CHAPTERS_6_TO_10, APPENDIX_A

ALL_CHAPTERS = CHAPTERS_1_TO_5 + CHAPTERS_6_TO_10

TEX_PATH = REPORT_DIR / "Seismic_Resolution_Enhancement_Report_IITISM.tex"
DOCX_PATH = REPORT_DIR / "Seismic_Resolution_Enhancement_Report_IITISM.docx"


def build_ref_maps():
    cite_num = {k: i + 1 for i, (k, _, _, _) in enumerate(REFERENCES)}
    fig_num = {k: v["num"] for k, v in FIGURES.items()}
    tab_num = {k: v["num"] for k, v in TABLES.items()}
    eq_num = {}
    for ch_idx, ch in enumerate(ALL_CHAPTERS, start=1):
        e = 0
        for sec in ch["sections"]:
            for blk in sec["blocks"]:
                if blk[0] == "eq":
                    e += 1
                    eq_num[blk[3]] = f"{ch_idx}.{e}"
    return cite_num, fig_num, tab_num, eq_num


# -------------------- LaTeX Helpers --------------------

def tex_escape_plain(s: str) -> str:
    """Escape plain ASCII text for pdflatex (no inline formatting tags)."""
    s = s.replace("\\", r"\textbackslash{}")
    for ch, rep in [
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
    ]:
        s = s.replace(ch, rep)
    # Safe mathematical ASCII shorthands in prose/tables
    s = s.replace("R^2", r"$R^2$")
    s = s.replace("sin^2", r"$\sin^2$")
    s = s.replace("R^(0)", r"$R^{(0)}$")
    s = s.replace("^", r"\textasciicircum{}")
    s = s.replace("<=", r"$\le$")
    s = s.replace(">=", r"$\ge$")
    s = s.replace("->", r"$\to$")
    s = s.replace("+/-", r"$\pm$")
    s = s.replace(" in ", " in ")
    s = s.replace("p_k in {-1, +1}", r"$p_k \in \{-1, +1\}$")
    s = s.replace("C in [0, 1]", r"$C \in [0, 1]$")
    s = s.replace("lambda_data", r"$\lambda_{\mathrm{data}}$")
    s = s.replace("lambda_prior", r"$\lambda_{\mathrm{prior}}$")
    s = s.replace("lambda_sparse", r"$\lambda_{\mathrm{sparse}}$")
    s = s.replace("lambda_TVx", r"$\lambda_{\mathrm{TV}_x}$")
    s = s.replace("lambda_TVt", r"$\lambda_{\mathrm{TV}_t}$")
    s = s.replace("lambda_Q", r"$\lambda_Q$")
    s = s.replace("lambda_t", r"$\lambda_t$")
    s = s.replace("lambda_f", r"$\lambda_f$")
    s = s.replace("lam_d", r"$\lambda_d$")
    s = s.replace("lam_p", r"$\lambda_p$")
    s = s.replace("lam_s", r"$\lambda_s$")
    s = s.replace("lam_x", r"$\lambda_x$")
    s = s.replace("lam_t", r"$\lambda_t$")
    s = s.replace("sigma_R", r"$\sigma_R$")
    s = s.replace("sigma_s", r"$\sigma_s$")
    s = s.replace("sigma_wavelet", r"$\sigma_{\mathrm{wavelet}}$")
    s = s.replace("sigma_residual", r"$\sigma_{\mathrm{residual}}$")
    s = s.replace("eps_tv", r"$\varepsilon_{\mathrm{tv}}$")
    return s


def tex_escape_prose(s: str) -> str:
    """Resolve [cite:...], [ref:...], [tref:...], [eref:...] while escaping text."""
    # Split on custom tokens
    pattern = re.compile(r"\[(cite|ref|tref|eref):([^\]]+)\]")
    out = []
    pos = 0
    for m in pattern.finditer(s):
        chunk = s[pos:m.start()]
        out.append(_tex_escape_chunk(chunk))
        kind, val = m.group(1), m.group(2).strip()
        if kind == "cite":
            out.append(r"\cite{" + val + "}")
        elif kind == "ref":
            out.append(r"\ref{fig:" + val + "}")
        elif kind == "tref":
            out.append(r"\ref{tab:" + val + "}")
        elif kind == "eref":
            out.append(r"\eqref{" + val + "}")
        pos = m.end()
    out.append(_tex_escape_chunk(s[pos:]))
    return "".join(out)


def _substitute_math_placeholders(s: str, prefix: str, is_cell: bool = False):
    """Replace exact mathematical expressions/identifiers with placeholders before escaping."""
    repl_tokens = {}
    idx = 0

    def stash(tex_val: str) -> str:
        nonlocal idx
        key = f"@@{prefix}{idx}@@"
        idx += 1
        repl_tokens[key] = tex_val
        return key

    # 1. Multi-token expressions (longest first)
    multi_exprs = [
        (r"\(W_k \* R\)_\{t,x\}", r"$(W_k * R)_{t,x}$"),
        (r"S_\{obs,t,x\}", r"$S_{\mathrm{obs},t,x}$"),
        (r"res_\{t,x\}", r"$r_{t,x}$"),
        (r"f_theta\(p_k \* S_obs\)", r"$f_\theta(p_k S_{\mathrm{obs}})$"),
        (r"w_data\(t\+1\)", r"$w_{\mathrm{data}}(t+1)$"),
        (r"w_data\(t\)", r"$w_{\mathrm{data}}(t)$"),
        (r"w_edge\(t\)", r"$w_{\mathrm{edge}}(t)$"),
        (r"p_k in \{-1, \+1\}", r"$p_k \in \{-1, +1\}$"),
        (r"C in \[0, 1\]", r"$C \in [0, 1]$"),
        (r"\|dt R\|", r"$|\Delta_t R|$"),
        (r"Q = inf", r"$Q = \infty$" if not is_cell else r"$Q=\infty$"),
        (r"max \|diff\|", r"$\max|\mathrm{diff}|$"),
        (r"\|S\|", r"$|S|$"),
        (r"R\^\(0\)", r"$R^{(0)}$"),
        (r"R\^2", r"$R^2$"),
        (r"sin\^2", r"$\sin^2$"),
        (r"C1-continuous", r"$C^1$-continuous"),
    ]
    for pat, tex in multi_exprs:
        s = re.sub(pat, lambda _m, _tex=tex: stash(_tex), s)

    # 2. Standalone math identifiers (boundary-safe so filenames/test IDs stay intact)
    ident_map = [
        ("sigma_wavelet", r"$\sigma_{\mathrm{wavelet}}$"),
        ("sigma_residual", r"$\sigma_{\mathrm{residual}}$"),
        ("sigma_R", r"$\sigma_R$"),
        ("sigma_s", r"$\sigma_s$"),
        ("lambda_sparse", r"$\lambda_{\mathrm{sparse}}$"),
        ("lambda_prior", r"$\lambda_{\mathrm{prior}}$"),
        ("lambda_data", r"$\lambda_{\mathrm{data}}$"),
        ("lambda_TVx", r"$\lambda_{\mathrm{TV}_x}$"),
        ("lambda_TVt", r"$\lambda_{\mathrm{TV}_t}$"),
        ("lambda_Q", r"$\lambda_Q$"),
        ("lambda_t", r"$\lambda_t$"),
        ("lambda_f", r"$\lambda_f$"),
        ("lam_d", r"$\lambda_d$"),
        ("lam_p", r"$\lambda_p$"),
        ("lam_s", r"$\lambda_s$"),
        ("lam_x", r"$\lambda_x$"),
        ("lam_t", r"$\lambda_t$"),
        ("alpha_4C", r"$\alpha_{4\mathrm{C}}$"),
        ("eps_tv", r"$\varepsilon_{\mathrm{tv}}$"),
        ("NRMSE_loc", r"$\mathrm{NRMSE}_{\mathrm{loc}}$"),
        ("A_sign", r"$A_{\mathrm{sign}}$"),
        ("dt_TDR", r"$\Delta t_{\mathrm{TDR}}$"),
        ("R_prior", r"$R_{\mathrm{prior}}$"),
        ("R_mask", r"$R_{\mathrm{mask}}$"),
        ("R_est", r"$R_{\mathrm{est}}$"),
        ("R_p", r"$R_p$"),
        ("R_i", r"$R_i$"),
        ("R_m", r"$\mathbf{R}_m$"),
        ("s_m", r"$s_m$"),
        ("D_2", r"$\mathbf{D}_2$"),
        ("S_enh", r"$S_{\mathrm{enh}}$"),
        ("S_obs", r"$S_{\mathrm{obs}}$"),
        ("Q_eff", r"$Q_{\mathrm{eff}}$"),
        ("f_peak", r"$f_{\mathrm{peak}}$"),
        ("f_cent", r"$f_{\mathrm{cent}}$"),
        ("f_dom", r"$f_{\mathrm{dom}}$"),
        ("f_ref", r"$f_{\mathrm{ref}}$"),
        ("TV_x", r"$\mathrm{TV}_x$"),
        ("TV_t", r"$\mathrm{TV}_t$"),
        ("W_k", r"$W_k$"),
        ("p_k", r"$p_k$"),
        ("N_x", r"$N_x$"),
        ("N_t", r"$N_t$"),
    ]
    for ident, tex in ident_map:
        pat = r"(?<![A-Za-z0-9_/.-])" + re.escape(ident) + r"(?![A-Za-z0-9_.-])"
        s = re.sub(pat, lambda _m, _tex=tex: stash(_tex), s)

    # 3. Operators
    for pat, tex in [
        (r"\+/-", r"$\pm$"),
        (r"<=", r"$\le$"),
        (r">=", r"$\ge$"),
        (r"->", r"$\to$"),
    ]:
        s = re.sub(pat, lambda _m, _tex=tex: stash(_tex), s)

    if is_cell:
        s = re.sub(r" x ", lambda _m: stash(r" $\times$ "), s)
        s = re.sub(r"([0-9])x ", lambda m: m.group(1) + stash(r"$\times$ "), s)
        s = re.sub(r"([0-9])x$", lambda m: m.group(1) + stash(r"$\times$"), s)

    return s, repl_tokens


def _escape_after_placeholders(s: str, allow_break_slash: bool = True) -> str:
    """Escape LaTeX specials in the safe order so inserted braces are never re-escaped."""
    s = s.replace("\\", r"\textbackslash{}")
    for ch, rep in [
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]:
        s = s.replace(ch, rep)
    # ONLY AFTER { and } are escaped: insert wrappable _ and /
    s = s.replace("_", r"\_\allowbreak{}")
    if allow_break_slash:
        s = s.replace("/", r"/\allowbreak{}")
    return s


def _tex_escape_chunk(s: str) -> str:
    """Escape plain prose and render inline math symbols cleanly."""
    s, repl_tokens = _substitute_math_placeholders(s, "TOK", is_cell=False)
    s = _escape_after_placeholders(s, allow_break_slash=True)
    for key, tex in repl_tokens.items():
        s = s.replace(key, tex)
    return s


def _tex_escape_cell(s: str) -> str:
    """Compact escaping for table cells and captions (clean wrapping for paths)."""
    s, repl_tokens = _substitute_math_placeholders(s, "CT", is_cell=True)
    s = _escape_after_placeholders(s, allow_break_slash=True)
    for key, tex in repl_tokens.items():
        s = s.replace(key, tex)
    return s


def render_latex():
    lines = []
    add = lines.append

    add(r"\documentclass[11pt,a4paper]{report}")
    add(r"\usepackage[utf8]{inputenc}")
    add(r"\usepackage[T1]{fontenc}")
    add(r"\usepackage{mathpazo}")
    add(r"\usepackage[a4paper,top=1.0in,bottom=1.0in,left=1.15in,right=1.0in]{geometry}")
    add(r"\usepackage{setspace}")
    add(r"\setstretch{1.20}")
    add(r"\setlength{\parskip}{6pt}")
    add(r"\setlength{\parindent}{0pt}")
    add(r"\usepackage{amsmath,amssymb}")
    add(r"\usepackage{graphicx}")
    add(r"\usepackage{booktabs}")
    add(r"\usepackage{array}")
    add(r"\usepackage{caption}")
    add(r"\captionsetup{font=small,labelfont=bf,skip=6pt,width=0.96\textwidth}")
    add(r"\usepackage{titlesec}")
    add(r"\usepackage{fancyhdr}")
    add(r"\usepackage{xcolor}")
    add(r"\definecolor{NavLink}{RGB}{15,35,75}")
    add(r"\usepackage[colorlinks=true,linkcolor=NavLink,citecolor=NavLink,urlcolor=NavLink]{hyperref}")
    add(r"\usepackage[nottoc]{tocbibind}")
    add(r"\graphicspath{{/tmp/report_imgs/}}")
    add(r"\numberwithin{equation}{chapter}")
    add(r"\raggedbottom")
    # Clean black university report headings
    add(r"\titleformat{\chapter}[display]{\normalfont\bfseries\color{black}}{\large\MakeUppercase{\chaptertitlename}\ \thechapter}{4pt}{\LARGE}[\vspace{4pt}\hrule height 0.8pt]")
    add(r"\titlespacing*{\chapter}{0pt}{-12pt}{18pt}")
    add(r"\titleformat{\section}{\normalfont\large\bfseries\color{black}}{\thesection}{0.8em}{}")
    add(r"\titlespacing*{\section}{0pt}{14pt}{5pt}")
    add(r"\titleformat{\subsection}{\normalfont\normalsize\bfseries\color{black}}{\thesubsection}{0.8em}{}")
    add(r"\titlespacing*{\subsection}{0pt}{10pt}{3pt}")
    add(r"\setlength{\tabcolsep}{4pt}")
    add(r"\renewcommand{\arraystretch}{1.18}")
    add(r"\renewcommand{\topfraction}{0.90}")
    add(r"\renewcommand{\bottomfraction}{0.85}")
    add(r"\renewcommand{\textfraction}{0.08}")
    add(r"\renewcommand{\floatpagefraction}{0.75}")
    add(r"\setcounter{topnumber}{3}")
    add(r"\setcounter{bottomnumber}{2}")
    add(r"\setcounter{totalnumber}{4}")

    add(r"\pagestyle{fancy}")
    add(r"\fancyhf{}")
    add(r"\fancyhead[L]{\small\nouppercase{\leftmark}}")
    add(r"\fancyhead[R]{\small IIT (ISM) Dhanbad}")
    add(r"\fancyfoot[C]{\small\thepage}")
    add(r"\renewcommand{\headrulewidth}{0.4pt}")
    add(r"\renewcommand{\footrulewidth}{0pt}")
    add(r"\fancypagestyle{plain}{\fancyhf{}\fancyfoot[C]{\small\thepage}\renewcommand{\headrulewidth}{0pt}}")

    add(r"\begin{document}")

    # Title page (no page number)
    add(r"\begin{titlepage}")
    add(r"\centering")
    add(r"\vspace*{0.8cm}")
    add(r"\includegraphics[width=2.9cm]{logo_ism.png}\\[0.65cm]")
    add(r"{\large\bfseries " + tex_escape_plain(INSTITUTE).upper() + r"}\\[0.25cm]")
    add(r"{\normalsize " + tex_escape_plain(DEPARTMENT) + r"}\\[1.2cm]")
    add(r"\rule{0.85\textwidth}{1.0pt}\\[0.65cm]")
    add(r"{\LARGE\bfseries " + tex_escape_plain(REPORT_TITLE) + r"}\\[0.45cm]")
    add(r"{\large " + tex_escape_plain(REPORT_SUBTITLE) + r"}\\[0.65cm]")
    add(r"\rule{0.85\textwidth}{1.0pt}\\[1.4cm]")
    add(r"{\large " + tex_escape_plain(DEGREE_LINE) + r"}\\[1.6cm]")
    add(r"{\normalsize Submitted by}\\[0.25cm]")
    add(r"{\Large\bfseries " + tex_escape_plain(STUDENT_NAME) + r"}")
    if ROLL_NUMBER:
        add(r"\\[0.15cm]{\normalsize Roll No.: " + tex_escape_plain(ROLL_NUMBER) + r"}")
    if GUIDE_NAME:
        add(r"\\[0.9cm]{\normalsize Under the supervision of}\\[0.2cm]{\large\bfseries " + tex_escape_plain(GUIDE_NAME) + r"}")
    add(r"\vfill")
    add(r"{\normalsize " + tex_escape_plain(DEPARTMENT) + r"}\\[0.15cm]")
    add(r"{\normalsize Dhanbad -- 826004, Jharkhand, India}\\[0.35cm]")
    add(r"{\normalsize\bfseries " + tex_escape_plain(REPORT_DATE) + r"}")
    add(r"\end{titlepage}")

    # Roman front matter
    add(r"\pagenumbering{roman}")
    add(r"\setcounter{page}{1}")

    add(r"\chapter*{Abstract}")
    add(r"\addcontentsline{toc}{chapter}{Abstract}")
    add(r"{\setstretch{1.12}")
    for p in ABSTRACT_PARAGRAPHS:
        add(tex_escape_prose(p) + "\n")
    add(r"\vspace{0.20cm}")
    add(r"\noindent\textbf{Keywords:} " + tex_escape_prose(KEYWORDS))
    add(r"}")

    add(r"\clearpage")
    add(r"\tableofcontents")
    add(r"\clearpage")
    add(r"\listoffigures")
    add(r"\clearpage")
    add(r"\listoftables")

    # Main matter
    add(r"\clearpage")
    add(r"\pagenumbering{arabic}")
    add(r"\setcounter{page}{1}")

    def emit_blocks(blocks):
        for blk in blocks:
            kind = blk[0]
            if kind == "p":
                add(tex_escape_prose(blk[1]) + "\n")
            elif kind == "eq":
                latex_eq, _uni, label = blk[1], blk[2], blk[3]
                add(r"\begin{equation}")
                add(r"\label{" + label + "}")
                add(latex_eq)
                add(r"\end{equation}")
            elif kind == "list":
                add(r"\begin{itemize}")
                for it in blk[1]:
                    add(r"\item " + tex_escape_prose(it))
                add(r"\end{itemize}")
            elif kind == "table":
                tkey = blk[1]
                t = TABLES[tkey]
                ncols = len(t["headers"])
                # Total content width budget accounting for 2*tabcolsep*(ncols)
                usable = 0.96
                col_specs = []
                for al, fr in zip(t["aligns"], t["col_fracs"]):
                    w = round(usable * fr, 3)
                    just = {"l": r"\raggedright", "r": r"\raggedleft", "c": r"\centering"}[al]
                    col_specs.append(f">{{{just}\\arraybackslash}}p{{{w}\\textwidth}}")
                spec_str = "".join(col_specs)
                add(r"\begin{table}[htbp]")
                add(r"\centering")
                add(r"\caption{" + _tex_escape_cell(t["caption"]) + r"}")
                add(r"\label{tab:" + tkey + r"}")
                add("\\" + t.get("size", "small"))
                add(r"\begin{tabular}{@{}" + spec_str + r"@{}}")
                add(r"\toprule")
                add(" & ".join(_tex_escape_cell(h) for h in t["headers"]) + r" \\")
                add(r"\midrule")
                for row in t["rows"]:
                    add(" & ".join(_tex_escape_cell(c) for c in row) + r" \\")
                add(r"\bottomrule")
                add(r"\end{tabular}")
                add(r"\end{table}")
            elif kind == "figure":
                fkey = blk[1]
                f = FIGURES[fkey]
                fname = f"{f['key']}.{f['ext']}"
                wf = f["width_frac"]
                add(r"\begin{figure}[htbp]")
                add(r"\centering")
                add(f"\\includegraphics[width={wf}\\textwidth,height=0.72\\textheight,keepaspectratio]{{{fname}}}")
                add(r"\caption{" + _tex_escape_cell(f["caption"]) + r"}")
                add(r"\label{fig:" + fkey + r"}")
                add(r"\end{figure}")

    for ch in ALL_CHAPTERS:
        add(r"\chapter{" + tex_escape_plain(ch["title"]) + r"}")
        for sec in ch["sections"]:
            add(r"\section{" + tex_escape_plain(sec["title"]) + r"}")
            emit_blocks(sec["blocks"])

    # Bibliography
    add(r"\clearpage")
    add(r"\begin{thebibliography}{99}")
    for key, authors, title, venue in REFERENCES:
        add(
            f"\\bibitem{{{key}}} "
            + tex_escape_plain(authors) + ", "
            + "``" + tex_escape_plain(title) + ",'' "
            + r"\textit{" + tex_escape_plain(venue.split(",")[0]) + "},"
            + tex_escape_plain(",".join(venue.split(",")[1:]))
            if "," in venue
            else f"\\bibitem{{{key}}} {tex_escape_plain(authors)}, ``{tex_escape_plain(title)},'' {tex_escape_plain(venue)}"
        )
    add(r"\end{thebibliography}")

    # Appendix A
    add(r"\appendix")
    add(r"\chapter{" + tex_escape_plain(APPENDIX_A["title"]) + r"}")
    for sec in APPENDIX_A["sections"]:
        add(r"\section{" + tex_escape_plain(sec["title"]) + r"}")
        emit_blocks(sec["blocks"])

    add(r"\end{document}")

    TEX_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote LaTeX source: {TEX_PATH} ({TEX_PATH.stat().st_size // 1024} KB)")


def compile_pdf():
    for pass_no in (1, 2, 3):
        cmd = [
            "pdflatex",
            "-interaction=nonstopmode",
            "-halt-on-error",
            TEX_PATH.name,
        ]
        res = subprocess.run(cmd, cwd=REPORT_DIR, capture_output=True, text=True)
        if res.returncode != 0:
            tail = "\n".join(res.stdout.splitlines()[-40:])
            raise RuntimeError(f"pdflatex pass {pass_no} failed:\n{tail}")
        print(f"  pdflatex pass {pass_no} OK")

    # Clean auxiliary LaTeX clutter after checking for undefined refs/cites
    log_path = REPORT_DIR / (TEX_PATH.stem + ".log")
    if log_path.exists():
        log_txt = log_path.read_text(encoding="utf-8", errors="ignore")
        undef_lines = [ln for ln in log_txt.splitlines() if "undefined" in ln.lower() and ("Reference" in ln or "Citation" in ln)]
        if undef_lines:
            print("  WARNING undefined refs/cites:", undef_lines[:5])
        else:
            print("  pdflatex log check: 0 undefined references/citations")
    for ext in (".aux", ".out", ".toc", ".lof", ".lot", ".log"):
        p = REPORT_DIR / (TEX_PATH.stem + ext)
        if p.exists():
            p.unlink()
    pdf_path = REPORT_DIR / (TEX_PATH.stem + ".pdf")
    print(f"Built PDF: {pdf_path} ({pdf_path.stat().st_size / (1024*1024):.2f} MB)")


# -------------------- DOCX Builder --------------------

def build_docx_file():
    """Run DOCX build inside /tmp/docx_env where python-docx is installed."""
    import docx
    from docx import Document
    from docx.shared import Inches, Mm, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
    from docx.enum.section import WD_SECTION_START
    from docx.oxml import OxmlElement, parse_xml
    from docx.oxml.ns import qn, nsdecls

    cite_num, fig_num, tab_num, eq_num = build_ref_maps()

    def resolve_prose(s: str) -> str:
        def repl(m):
            kind, val = m.group(1), m.group(2).strip()
            if kind == "cite":
                nums = [str(cite_num[k.strip()]) for k in val.split(",")]
                return "[" + ", ".join(nums) + "]"
            elif kind == "ref":
                return fig_num[val]
            elif kind == "tref":
                return tab_num[val]
            elif kind == "eref":
                return "(" + eq_num[val] + ")"
            return m.group(0)
        s = re.sub(r"\[(cite|ref|tref|eref):([^\]]+)\]", repl, s)
        s = s.replace("<=", "\u2264").replace(">=", "\u2265").replace("->", "\u2192").replace("+/-", "\u00b1")
        s = s.replace("Q = inf", "Q = \u221e")
        return s

    def set_run_font(run, size_pt=11, bold=False, italic=False, name="Palatino Linotype", color=(0, 0, 0)):
        run.font.name = name
        run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
        run.font.size = Pt(size_pt)
        run.bold = bold
        run.italic = italic
        run.font.color.rgb = RGBColor(*color)

    def add_field(paragraph, field_text, size_pt=9.5):
        run = paragraph.add_run()
        set_run_font(run, size_pt=size_pt, color=(60, 60, 60))
        fld_begin = OxmlElement("w:fldChar")
        fld_begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = f" {field_text} "
        fld_sep = OxmlElement("w:fldChar")
        fld_sep.set(qn("w:fldCharType"), "separate")
        fld_end = OxmlElement("w:fldChar")
        fld_end.set(qn("w:fldCharType"), "end")
        run._r.append(fld_begin)
        run._r.append(instr)
        run._r.append(fld_sep)
        run._r.append(fld_end)

    def set_table_booktabs(table):
        tblPr = table._tbl.tblPr
        borders = parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="single" w:sz="10" w:space="0" w:color="111111"/>'
            '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="111111"/>'
            '<w:left w:val="none"/>'
            '<w:right w:val="none"/>'
            '<w:insideH w:val="none"/>'
            '<w:insideV w:val="none"/>'
            '</w:tblBorders>'
        )
        old = tblPr.find(qn("w:tblBorders"))
        if old is not None:
            tblPr.remove(old)
        tblPr.append(borders)

    def set_cell_border_bottom(cell, sz="6", color="222222"):
        tcPr = cell._tc.get_or_add_tcPr()
        tcBorders = parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            '</w:tcBorders>'
        )
        tcPr.append(tcBorders)

    def set_borderless(table):
        tblPr = table._tbl.tblPr
        borders = parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:bottom w:val="none"/>'
            '<w:left w:val="none"/><w:right w:val="none"/>'
            '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
        )
        old = tblPr.find(qn("w:tblBorders"))
        if old is not None:
            tblPr.remove(old)
        tblPr.append(borders)

    def set_para_bottom_rule(paragraph, sz="8", color="111111"):
        pPr = paragraph._p.get_or_add_pPr()
        pBdr = parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'<w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color}"/>'
            '</w:pBdr>'
        )
        pPr.append(pBdr)

    def set_page_num_fmt(section, fmt="decimal", start=1):
        sectPr = section._sectPr
        old = sectPr.find(qn("w:pgNumType"))
        if old is not None:
            sectPr.remove(old)
        el = OxmlElement("w:pgNumType")
        el.set(qn("w:fmt"), fmt)
        el.set(qn("w:start"), str(start))
        sectPr.append(el)

    def set_margins(sec):
        sec.page_width = Mm(210)
        sec.page_height = Mm(297)
        sec.top_margin = Mm(25.4)
        sec.bottom_margin = Mm(25.4)
        sec.left_margin = Mm(29.2)
        sec.right_margin = Mm(25.4)
        sec.header_distance = Mm(12)
        sec.footer_distance = Mm(12)

    def add_chapter_heading(doc, label_text, title_text, page_break=True):
        if page_break:
            doc.add_page_break()
        if label_text:
            p_lbl = doc.add_paragraph()
            p_lbl.paragraph_format.space_before = Pt(4)
            p_lbl.paragraph_format.space_after = Pt(2)
            p_lbl.paragraph_format.keep_with_next = True
            r = p_lbl.add_run(label_text.upper())
            set_run_font(r, size_pt=10.5, bold=True, color=(40, 40, 40))
        p_t = doc.add_paragraph()
        p_t.paragraph_format.space_before = Pt(0)
        p_t.paragraph_format.space_after = Pt(12)
        p_t.paragraph_format.keep_with_next = True
        r2 = p_t.add_run(title_text)
        set_run_font(r2, size_pt=17, bold=True, color=(0, 0, 0))
        set_para_bottom_rule(p_t, sz="8", color="111111")

    def add_section_heading(doc, num_str, title_text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(f"{num_str}  {title_text}")
        set_run_font(r, size_pt=12.5, bold=True, color=(0, 0, 0))

    def add_body_p(doc, text, space_after=6, italic=False):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.20
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(space_after)
        r = p.add_run(resolve_prose(text))
        set_run_font(r, size_pt=10.5, italic=italic)
        return p

    doc = Document()
    # Normal style defaults
    normal = doc.styles["Normal"]
    normal.font.name = "Palatino Linotype"
    normal.font.size = Pt(10.5)

    # Section 1: Title page (no header/footer)
    sec1 = doc.sections[0]
    set_margins(sec1)
    sec1.different_first_page_header_footer = True

    p_logo = doc.add_paragraph()
    p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_logo.paragraph_format.space_before = Pt(28)
    p_logo.paragraph_format.space_after = Pt(14)
    p_logo.add_run().add_picture(str(TMP_IMGS / "logo_ism.png"), width=Inches(1.15))

    def center_line(txt, sz=11, bold=False, before=0, after=6, rule=False):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(before)
        p.paragraph_format.space_after = Pt(after)
        r = p.add_run(txt)
        set_run_font(r, size_pt=sz, bold=bold)
        if rule:
            set_para_bottom_rule(p, sz="10", color="111111")
        return p

    center_line(INSTITUTE.upper(), sz=12, bold=True, after=4)
    center_line(DEPARTMENT, sz=11, after=28, rule=True)
    center_line(REPORT_TITLE, sz=19, bold=True, before=22, after=12)
    center_line(REPORT_SUBTITLE, sz=12, after=28, rule=True)
    center_line(DEGREE_LINE, sz=12, before=30, after=36)
    center_line("Submitted by", sz=11, after=6)
    center_line(STUDENT_NAME, sz=14, bold=True, after=4)
    if ROLL_NUMBER:
        center_line(f"Roll No.: {ROLL_NUMBER}", sz=11, after=10)
    if GUIDE_NAME:
        center_line("Under the supervision of", sz=11, before=20, after=4)
        center_line(GUIDE_NAME, sz=12, bold=True, after=16)
    center_line(DEPARTMENT, sz=10.5, before=120, after=2)
    center_line("Dhanbad - 826004, Jharkhand, India", sz=10.5, after=6)
    center_line(REPORT_DATE, sz=11, bold=True, after=0)

    # Section 2: Front matter (Roman numerals)
    sec2 = doc.add_section(WD_SECTION_START.NEW_PAGE)
    set_margins(sec2)
    sec2.different_first_page_header_footer = False
    sec2.header.is_linked_to_previous = False
    sec2.footer.is_linked_to_previous = False
    set_page_num_fmt(sec2, fmt="lowerRoman", start=1)
    fp = sec2.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(fp, "PAGE", size_pt=9.5)

    add_chapter_heading(doc, "", "Abstract", page_break=False)
    for ap in ABSTRACT_PARAGRAPHS:
        add_body_p(doc, ap)
    pk = doc.add_paragraph()
    pk.paragraph_format.space_before = Pt(10)
    rk1 = pk.add_run("Keywords: ")
    set_run_font(rk1, size_pt=10.5, bold=True)
    rk2 = pk.add_run(KEYWORDS)
    set_run_font(rk2, size_pt=10.5)

    # Contents overview page (static, clean, editable)
    add_chapter_heading(doc, "", "Table of Contents", page_break=True)
    p_note = doc.add_paragraph()
    p_note.paragraph_format.space_after = Pt(6)
    rn = p_note.add_run("Abstract")
    set_run_font(rn, size_pt=10.5, bold=True)
    for ci, ch in enumerate(ALL_CHAPTERS, start=1):
        pc = doc.add_paragraph()
        pc.paragraph_format.space_before = Pt(4)
        pc.paragraph_format.space_after = Pt(1)
        rc = pc.add_run(f"Chapter {ci}   {ch['title']}")
        set_run_font(rc, size_pt=10.5, bold=True)
        for si, sec in enumerate(ch["sections"], start=1):
            ps = doc.add_paragraph()
            ps.paragraph_format.left_indent = Mm(8)
            ps.paragraph_format.space_before = Pt(0)
            ps.paragraph_format.space_after = Pt(1)
            rs = ps.add_run(f"{ci}.{si}  {sec['title']}")
            set_run_font(rs, size_pt=9.5, color=(40, 40, 40))
    for tail_lbl in ("References", f"Appendix A   {APPENDIX_A['title']}"):
        pt = doc.add_paragraph()
        pt.paragraph_format.space_before = Pt(4)
        pt.paragraph_format.space_after = Pt(1)
        rt = pt.add_run(tail_lbl)
        set_run_font(rt, size_pt=10.5, bold=True)

    # List of Figures
    add_chapter_heading(doc, "", "List of Figures", page_break=True)
    for fk, f in FIGURES.items():
        pf = doc.add_paragraph()
        pf.paragraph_format.space_before = Pt(1)
        pf.paragraph_format.space_after = Pt(3)
        rf1 = pf.add_run(f"Figure {f['num']}: ")
        set_run_font(rf1, size_pt=9.5, bold=True)
        rf2 = pf.add_run(f["caption"])
        set_run_font(rf2, size_pt=9.5, color=(35, 35, 35))

    # List of Tables
    add_chapter_heading(doc, "", "List of Tables", page_break=True)
    for tk, t in TABLES.items():
        pt = doc.add_paragraph()
        pt.paragraph_format.space_before = Pt(1)
        pt.paragraph_format.space_after = Pt(3)
        rt1 = pt.add_run(f"Table {t['num']}: ")
        set_run_font(rt1, size_pt=9.5, bold=True)
        rt2 = pt.add_run(t["caption"])
        set_run_font(rt2, size_pt=9.5, color=(35, 35, 35))

    # Section 3: Main matter (Arabic numerals starting at 1)
    sec3 = doc.add_section(WD_SECTION_START.NEW_PAGE)
    set_margins(sec3)
    sec3.different_first_page_header_footer = False
    sec3.header.is_linked_to_previous = False
    sec3.footer.is_linked_to_previous = False
    set_page_num_fmt(sec3, fmt="decimal", start=1)
    hp = sec3.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    rh = hp.add_run("Seismic Resolution Enhancement  |  IIT (ISM) Dhanbad")
    set_run_font(rh, size_pt=8.5, italic=True, color=(80, 80, 80))
    fp3 = sec3.footer.paragraphs[0]
    fp3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(fp3, "PAGE", size_pt=9.5)

    printable_w_in = 6.12  # A4 8.27 - 1.15 - 1.0

    def emit_docx_blocks(blocks, compact=False):
        for blk in blocks:
            kind = blk[0]
            if kind == "p":
                p = add_body_p(doc, blk[1], space_after=(4 if compact else 6))
                if compact:
                    p.paragraph_format.line_spacing = 1.12
            elif kind == "eq":
                _lat, uni_eq, label = blk[1], blk[2], blk[3]
                tbl = doc.add_table(rows=1, cols=2)
                tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                tbl.autofit = False
                set_borderless(tbl)
                c0, c1 = tbl.rows[0].cells
                c0.width = Inches(5.35)
                c1.width = Inches(0.75)
                c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                c1.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                p0 = c0.paragraphs[0]
                p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p0.paragraph_format.space_before = Pt(4)
                p0.paragraph_format.space_after = Pt(4)
                r0 = p0.add_run(uni_eq)
                set_run_font(r0, size_pt=9.5, italic=True)
                p1 = c1.paragraphs[0]
                p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                r1 = p1.add_run(f"({eq_num[label]})")
                set_run_font(r1, size_pt=9.5)
                sp = doc.add_paragraph()
                sp.paragraph_format.space_before = Pt(0)
                sp.paragraph_format.space_after = Pt(4)
            elif kind == "list":
                for it in blk[1]:
                    pl = doc.add_paragraph()
                    pl.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    pl.paragraph_format.left_indent = Mm(7)
                    pl.paragraph_format.first_line_indent = Mm(-4)
                    pl.paragraph_format.line_spacing = 1.18
                    pl.paragraph_format.space_after = Pt(3)
                    rb = pl.add_run("\u2022  ")
                    set_run_font(rb, size_pt=10)
                    rt = pl.add_run(resolve_prose(it))
                    set_run_font(rt, size_pt=10.2)
            elif kind == "table":
                t = TABLES[blk[1]]
                pc = doc.add_paragraph()
                pc.paragraph_format.space_before = Pt(8)
                pc.paragraph_format.space_after = Pt(3)
                pc.paragraph_format.keep_with_next = True
                rc1 = pc.add_run(f"Table {t['num']}: ")
                set_run_font(rc1, size_pt=9.2, bold=True)
                rc2 = pc.add_run(resolve_prose(t["caption"]))
                set_run_font(rc2, size_pt=9.2)

                ncols = len(t["headers"])
                tbl = doc.add_table(rows=1 + len(t["rows"]), cols=ncols)
                tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                tbl.autofit = False
                set_table_booktabs(tbl)
                fsize = {"small": 8.6, "footnotesize": 7.9, "scriptsize": 7.2}.get(t.get("size", "small"), 8.5)
                align_map = {"l": WD_ALIGN_PARAGRAPH.LEFT, "r": WD_ALIGN_PARAGRAPH.RIGHT, "c": WD_ALIGN_PARAGRAPH.CENTER}
                # Header row
                pad_v = Pt(0.8) if compact else Pt(2)
                pad_d = Pt(0.8) if compact else Pt(1.5)
                for j, h in enumerate(t["headers"]):
                    cell = tbl.rows[0].cells[j]
                    cell.width = Inches(printable_w_in * t["col_fracs"][j])
                    set_cell_border_bottom(cell, sz="6", color="222222")
                    p = cell.paragraphs[0]
                    p.alignment = align_map[t["aligns"][j]]
                    p.paragraph_format.space_before = pad_v
                    p.paragraph_format.space_after = pad_v
                    r = p.add_run(h)
                    set_run_font(r, size_pt=fsize, bold=True)
                # Data rows
                for i, row in enumerate(t["rows"]):
                    for j, val in enumerate(row):
                        cell = tbl.rows[i + 1].cells[j]
                        cell.width = Inches(printable_w_in * t["col_fracs"][j])
                        p = cell.paragraphs[0]
                        p.alignment = align_map[t["aligns"][j]]
                        p.paragraph_format.space_before = pad_d
                        p.paragraph_format.space_after = pad_d
                        r = p.add_run(val)
                        set_run_font(r, size_pt=fsize)
                # Explicit spacer
                sp = doc.add_paragraph()
                sp.paragraph_format.space_before = Pt(0)
                sp.paragraph_format.space_after = Pt(3 if compact else 6)
            elif kind == "figure":
                f = FIGURES[blk[1]]
                img_path = TMP_IMGS / f"{f['key']}.{f['ext']}"
                pi = doc.add_paragraph()
                pi.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pi.paragraph_format.space_before = Pt(8)
                pi.paragraph_format.space_after = Pt(3)
                pi.paragraph_format.keep_with_next = True
                pi.add_run().add_picture(str(img_path), width=Inches(printable_w_in * min(f["width_frac"], 0.98)))
                pc = doc.add_paragraph()
                pc.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                pc.paragraph_format.left_indent = Mm(4)
                pc.paragraph_format.right_indent = Mm(4)
                pc.paragraph_format.space_before = Pt(0)
                pc.paragraph_format.space_after = Pt(8)
                rc1 = pc.add_run(f"Figure {f['num']}: ")
                set_run_font(rc1, size_pt=9.0, bold=True)
                rc2 = pc.add_run(resolve_prose(f["caption"]))
                set_run_font(rc2, size_pt=9.0)

    for ci, ch in enumerate(ALL_CHAPTERS, start=1):
        add_chapter_heading(doc, f"Chapter {ci}", ch["title"], page_break=(ci > 1))
        for si, sec in enumerate(ch["sections"], start=1):
            add_section_heading(doc, f"{ci}.{si}", sec["title"])
            emit_docx_blocks(sec["blocks"])

    # References
    add_chapter_heading(doc, "", "References", page_break=True)
    for idx, (key, authors, title, venue) in enumerate(REFERENCES, start=1):
        pr = doc.add_paragraph()
        pr.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pr.paragraph_format.left_indent = Mm(8)
        pr.paragraph_format.first_line_indent = Mm(-8)
        pr.paragraph_format.space_after = Pt(4)
        pr.paragraph_format.line_spacing = 1.15
        r1 = pr.add_run(f"[{idx}]  {authors}, \"{title},\" ")
        set_run_font(r1, size_pt=9.8)
        r2 = pr.add_run(venue)
        set_run_font(r2, size_pt=9.8, italic=True)

    # Appendix A (compact spacing so A.3 stays neatly on one page)
    add_chapter_heading(doc, "Appendix A", APPENDIX_A["title"], page_break=True)
    for si, sec in enumerate(APPENDIX_A["sections"], start=1):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(7)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(f"A.{si}  {sec['title']}")
        set_run_font(r, size_pt=12.0, bold=True, color=(0, 0, 0))
        emit_docx_blocks(sec["blocks"], compact=True)

    doc.save(str(DOCX_PATH))
    print(f"Built DOCX: {DOCX_PATH} ({DOCX_PATH.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "pdf"):
        render_latex()
        compile_pdf()
    if mode in ("all", "docx"):
        build_docx_file()
