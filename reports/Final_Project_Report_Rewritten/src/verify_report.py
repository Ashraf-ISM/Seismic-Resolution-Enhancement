"""Automated quality, integrity, style, PDF, and DOCX verification script."""

import hashlib
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = Path(__file__).resolve().parent
PDF_PATH = REPORT_DIR / "Seismic_Resolution_Enhancement_Report_IITISM.pdf"
TEX_PATH = REPORT_DIR / "Seismic_Resolution_Enhancement_Report_IITISM.tex"
DOCX_PATH = REPORT_DIR / "Seismic_Resolution_Enhancement_Report_IITISM.docx"
MANIFEST = REPO_ROOT / "notebooks/stage6_synthetic_validation/manifests/protected_files_sha256_before.json"

sys.path.insert(0, str(SRC_DIR))
from chapters_1_to_5 import ABSTRACT_PARAGRAPHS, CHAPTERS_1_TO_5
from chapters_6_to_10 import CHAPTERS_6_TO_10, APPENDIX_A
from tables_and_figures import FIGURES, TABLES, REFERENCES

BANNED = [
    "forensic", "adversarial", "crucially", "importantly", "notably",
    "underscores", "delve", "tapestry", "paradigm", "synergy", "leveraging",
    "pivotal", "paramount", "testament", "holistic", "seamless", "meticulous",
    "indispensable", "surges", "slashes", "crushing", "hallmark", "cornerstone",
    "actionable blueprint", "next-generation", "state-of-the-art", "monograph",
    "it is worth noting", "it is important to highlight", "furthermore,",
    "moreover,", "additionally,", "this underscores", "the results clearly demonstrate",
    "a comprehensive investigation", "provides a robust solution",
    "it is evident from", "in conclusion, it can be stated",
]


def check_prose():
    prose_parts = list(ABSTRACT_PARAGRAPHS)
    list_parts = []
    for ch in CHAPTERS_1_TO_5 + CHAPTERS_6_TO_10 + [APPENDIX_A]:
        for sec in ch["sections"]:
            for blk in sec["blocks"]:
                if blk[0] == "p":
                    prose_parts.append(blk[1])
                elif blk[0] == "list":
                    list_parts.extend(blk[1])
    full = "\n".join(prose_parts + list_parts)
    low = full.lower()
    hits = [b for b in BANNED if b in low]
    pw = sum(len(x.split()) for x in prose_parts)
    lw = sum(len(x.split()) for x in list_parts)
    tw = pw + lw
    pct = 100.0 * pw / tw
    print(f"[STYLE] Body words: {tw} (prose {pw}, list {lw}, paragraph share {pct:.1f}%)")
    print(f"[STYLE] Banned AI phrases found: {hits}")
    assert not hits, f"Banned phrases found: {hits}"
    assert tw >= 8500, f"Too short: {tw}"
    assert pct >= 85.0, f"Paragraph share too low: {pct:.1f}%"

    # Check inline bold in body prose of .tex (exclude headings, captions, Keywords)
    tex = TEX_PATH.read_text(encoding="utf-8")
    body = tex.split(r"\pagenumbering{arabic}", 1)[1].split(r"\begin{thebibliography}", 1)[0]
    inline_bold = re.findall(r"\\textbf\{[^}]*\}", body)
    print(f"[TEX]   Inline \\textbf in Arabic body: {len(inline_bold)}")
    assert len(inline_bold) == 0, f"Inline bold found: {inline_bold[:5]}"


def check_pdf():
    assert PDF_PATH.exists(), "PDF missing"
    info = subprocess.run(["pdfinfo", str(PDF_PATH)], capture_output=True, text=True, check=True).stdout
    pages = re.search(r"Pages:\s+(\d+)", info).group(1)
    txt = subprocess.run(["pdftotext", str(PDF_PATH), "-"], capture_output=True, text=True, check=True).stdout
    qq = txt.count("??")
    empty_braces = txt.count("{}")
    undef = re.findall(r"\[cite:[^\]]*\]|\[ref:[^\]]*\]|\[tref:[^\]]*\]|\[eref:[^\]]*\]", txt)
    print(f"[PDF]   Pages={pages}, size={PDF_PATH.stat().st_size/(1024*1024):.2f} MB, '??'={qq}, '{{}}'={empty_braces}, unresolved_tags={len(undef)}")
    assert qq == 0, f"Found {qq} '??' in PDF text!"
    assert empty_braces == 0, f"Literal '{{}}' found {empty_braces} times in PDF text!"
    assert not undef, f"Unresolved tags in PDF: {undef}"
    # Verify key numeric corrections appear in PDF text
    for needle in ["format code 3", "0.6688", "0.6272", "35.2 Hz", "34.6 Hz", "85.2", "0.6648", "0.6448", "0.6535"]:
        assert needle in txt, f"Missing expected verified string in PDF: {needle}"
    print("[PDF]   All verified correction strings present in PDF.")


def check_docx():
    assert DOCX_PATH.exists(), "DOCX missing"
    with zipfile.ZipFile(DOCX_PATH, "r") as z:
        media = [n for n in z.namelist() if n.startswith("word/media/")]
        doc_xml = z.read("word/document.xml").decode("utf-8")
    # Count images (23 figures + 1 logo = 24)
    print(f"[DOCX]  Size={DOCX_PATH.stat().st_size/(1024*1024):.2f} MB, embedded media={len(media)}")
    assert len(media) == 24, f"Expected 24 embedded media (logo + 23 figs), got {len(media)}"
    for i in range(1, 11):
        assert f"CHAPTER {i}" in doc_xml, f"Missing CHAPTER {i} in DOCX"
    assert "APPENDIX A" in doc_xml, "Missing APPENDIX A in DOCX"
    for tk, t in TABLES.items():
        assert f"Table {t['num']}:" in doc_xml, f"Missing Table {t['num']}"
    for fk, f in FIGURES.items():
        assert f"Figure {f['num']}:" in doc_xml, f"Missing Figure {f['num']}"
    assert len(REFERENCES) == 20
    assert "[20]" in doc_xml, "Missing reference [20]"
    # Ensure no unresolved bracket tags leaked
    leak = re.findall(r"\[(?:cite|ref|tref|eref):[^\]]*\]", doc_xml)
    assert not leak, f"Unresolved tags in DOCX: {leak}"
    print(f"[DOCX]  Verified 10 chapters, Appendix A, {len(TABLES)} tables, {len(FIGURES)} figures, 20 refs.")


def check_protected_sha256():
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = data.get("files", data) if isinstance(data, dict) else data
    ok = 0
    bad = []
    for k, expected in entries.items():
        exp_hex = expected["sha256"] if isinstance(expected, dict) else expected
        p = Path(k) if Path(k).is_absolute() else (REPO_ROOT / k)
        if not p.exists():
            bad.append((k, "MISSING"))
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h == exp_hex:
            ok += 1
        else:
            bad.append((k, "MISMATCH"))
    print(f"[SHA]   Protected files verified: {ok}/{ok + len(bad)}")
    assert not bad, f"Protected file violations: {bad}"


if __name__ == "__main__":
    check_prose()
    check_pdf()
    check_docx()
    check_protected_sha256()
    print("ALL VERIFICATION CHECKS PASSED.")
