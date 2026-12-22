"""Build report/CSE480_M2_Report.pdf from report/report_m2.md.

Pipeline: a small Markdown subset -> HTML (this file) -> PDF with Microsoft Edge in headless mode
(Chromium print engine). No network, no extra packages. Usage, from the repository root:

    python report/build_report_m2.py            # writes report/CSE480_M2_Report.html and .pdf
    python report/build_report_m2.py --pages DIR  # also renders every page to PNG (needs PyMuPDF)

Supported Markdown: '#'-headings, paragraphs, '- ' lists, pipe tables, block images
'![caption](path){.class}', raw HTML lines starting with '<', and inline **bold**, *italic*, `code`.
"""
from __future__ import annotations

import argparse
import html
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "report_m2.md"
OUT_HTML = HERE / "CSE480_M2_Report.html"
OUT_PDF = HERE / "CSE480_M2_Report.pdf"
EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]

CSS = """
@page { size: A4; margin: 16mm 15mm 17mm 15mm;
        @bottom-center { content: "CSE480 Milestone 2 · page " counter(page) " of " counter(pages);
                         font: 8pt 'Segoe UI', Arial, sans-serif; color: #445467; } }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font: 9.6pt/1.42 'Segoe UI', Arial, sans-serif; color: #1B2430; margin: 0; }
.titleblock { border-bottom: 2px solid #005A64; padding-bottom: 6pt; margin-bottom: 8pt; }
.course { font-size: 9pt; font-weight: 600; color: #005A64; letter-spacing: .04em; text-transform: uppercase; }
h1.title { font-size: 19pt; margin: 3pt 0 4pt 0; color: #1B2430; }
.byline { font-size: 8.4pt; color: #445467; }
h2 { font-size: 13.5pt; color: #005A64; margin: 12pt 0 4pt 0; border-bottom: 1px solid #CBD5DD;
     padding-bottom: 2pt; break-after: avoid; }
h3 { font-size: 11pt; margin: 10pt 0 3pt 0; break-after: avoid; }
p { margin: 3pt 0 5pt 0; text-align: justify; }
ul { margin: 2pt 0 6pt 0; padding-left: 15pt; }
li { margin: 1.5pt 0; text-align: justify; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 88%; background: #EFF5F6;
       padding: 0 2px; border-radius: 2px; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 8pt 0; font-size: 7.8pt; line-height: 1.25;
        break-inside: auto; }
tr { break-inside: avoid; }
th { background: #005A64; color: #fff; font-weight: 600; text-align: left; padding: 3pt 3.5pt; vertical-align: bottom; }
td { border-bottom: 1px solid #CBD5DD; padding: 2.4pt 3.5pt; vertical-align: top; }
tr:nth-child(even) td { background: #F6F9FA; }
table.dense { font-size: 7.1pt; }
table.keep { break-inside: avoid; }
table.dense td, table.dense th { padding: 1.8pt 2.6pt; }
td code, th code { font-size: 92%; background: transparent; padding: 0; }
p.tcap { font-weight: 600; margin: 8pt 0 2pt 0; break-after: avoid; }
figure { margin: 7pt auto 9pt auto; text-align: center; break-inside: avoid; }
figure img { display: block; margin: 0 auto; max-width: 100%; height: auto; }
figcaption { font-size: 8.3pt; color: #445467; margin-top: 3pt; text-align: left; }
figcaption b { color: #1B2430; }
figure.arch img  { max-height: 112mm; }
figure.curve img { width: 100%; }
figure.cm img    { max-height: 112mm; }
figure.ex img    { width: 100%; }
figure.wide img  { width: 100%; }
figure.mid img   { max-width: 78%; }
figure.small img { max-width: 50%; }
figure.tall img  { max-height: 232mm; }
.pagebreak { break-after: page; }
"""


def inline(text: str) -> str:
    """Escape text and apply inline code, bold and italic (bold may contain code spans)."""
    codes: list[str] = []

    def stash(m):
        codes.append("<code>" + html.escape(m.group(1)) + "</code>")
        return f"\x00{len(codes) - 1}\x00"

    s = re.sub(r"`([^`]*)`", stash, text)
    s = html.escape(s, quote=False)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", s)
    return re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], s)


def split_row(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


IMG = re.compile(r"^!\[(?P<cap>.*)\]\((?P<src>[^)]+)\)(\{\.(?P<cls>[\w-]+)\})?\s*$")


def convert(md: str) -> str:
    lines = md.splitlines()
    body: list[str] = []
    para: list[str] = []
    i = 0

    def flush_para():
        if para:
            text = " ".join(para)
            cls = ' class="tcap"' if re.match(r"^\*\*Table 2\.\d", text) else ""
            body.append(f"<p{cls}>{inline(text)}</p>")
            para.clear()

    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if not s:
            flush_para(); i += 1; continue
        if s.startswith("<"):
            flush_para(); body.append(line); i += 1; continue
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            flush_para()
            n = len(m.group(1))
            body.append(f"<h{n}>{inline(m.group(2))}</h{n}>"); i += 1; continue
        m = IMG.match(s)
        if m:
            flush_para()
            cap = m.group("cap")
            cm = re.match(r"^(Figure \d+\.)\s*(.*)$", cap)
            cap_html = f"<b>{html.escape(cm.group(1))}</b> {inline(cm.group(2))}" if cm else inline(cap)
            cls = m.group("cls") or "wide"
            src = m.group("src")
            if not (HERE / src).resolve().is_file():
                raise FileNotFoundError(f"figure not found: {src}")
            body.append(f'<figure class="{cls}"><img src="{html.escape(src)}" alt=""><figcaption>{cap_html}</figcaption></figure>')
            i += 1; continue
        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\|?\s*:?-{3,}", lines[i + 1].strip()):
            flush_para()
            head = split_row(s)
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i])); i += 1
            for r in rows:
                if len(r) != len(head):
                    raise ValueError(f"table row has {len(r)} cells, header has {len(head)}: {r}")
            names = (["dense"] if len(head) >= 11 or len(rows) >= 15 else []) + (["keep"] if len(rows) <= 8 else [])
            cls = f' class="{" ".join(names)}"' if names else ""
            t = [f"<table{cls}><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead><tbody>"]
            for r in rows:
                t.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>")
            t.append("</tbody></table>")
            body.append("".join(t)); continue
        if s.startswith("- "):
            flush_para()
            items = []
            while i < len(lines) and lines[i].strip().startswith("- "):
                item = [lines[i].strip()[2:]]
                i += 1
                while i < len(lines) and lines[i].startswith("  ") and lines[i].strip() and not lines[i].strip().startswith("- "):
                    item.append(lines[i].strip()); i += 1
                items.append(" ".join(item))
            body.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ul>"); continue
        para.append(s); i += 1
    flush_para()
    return ("<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<title>CSE480 Machine Vision, Milestone 2 Report: Oxford-IIIT Pet</title>"
            f"<style>{CSS}</style></head><body>" + "\n".join(body) + "</body></html>")


def find_edge() -> Path:
    for p in EDGE_CANDIDATES:
        if p.is_file():
            return p
    sys.exit("Microsoft Edge not found; cannot print the PDF.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=Path, help="directory for PNG renders of every page (PyMuPDF)")
    args = ap.parse_args()

    md = SRC.read_text(encoding="utf-8")
    if "[[" in md:
        sys.exit("unresolved [[...]] marker in report_m2.md")
    OUT_HTML.write_text(convert(md), encoding="utf-8")
    import tempfile
    profile = Path(tempfile.mkdtemp(prefix="edge-print-"))  # throwaway profile; removed below
    cmd = [str(find_edge()), "--headless", "--disable-gpu", "--no-first-run", "--disable-extensions",
           f"--user-data-dir={profile}", "--no-pdf-header-footer", "--allow-file-access-from-files",
           f"--print-to-pdf={OUT_PDF}", OUT_HTML.as_uri()]
    subprocess.run(cmd, check=True, timeout=300, capture_output=True)
    import shutil
    shutil.rmtree(profile, ignore_errors=True)
    print("wrote", OUT_PDF, OUT_PDF.stat().st_size, "bytes")

    if args.pages:
        import pymupdf
        args.pages.mkdir(parents=True, exist_ok=True)
        doc = pymupdf.open(OUT_PDF)
        text = ""
        for page in doc:
            page.get_pixmap(dpi=80).save(args.pages / f"page-{page.number + 1:02d}.png")
            text += page.get_text()
        print("pages:", doc.page_count, "| '[[' found:", "[[" in text, "| 'TODO' found:", "TODO" in text)


if __name__ == "__main__":
    main()
