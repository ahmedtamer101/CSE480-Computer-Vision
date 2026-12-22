"""Build report/CSE480_M2_Report_v2.pdf (task-by-task layout) from report/report_m2_by_task.md.

Adapted from build_report_m2.py. Pipeline: a small Markdown subset -> HTML (this file) -> PDF with
Microsoft Edge in headless mode (Chromium print engine). No network. Needs PyMuPDF to read the page
numbers back from the PDF. Usage, from the repository root:

    python report/build_report_m2_by_task.py              # writes report/CSE480_M2_Report_v2.html and .pdf
    python report/build_report_m2_by_task.py --pages DIR  # also renders every page to PNG

Build in two passes: pass 1 prints the PDF with placeholder page numbers in the table of contents,
the page of every heading, table caption and figure caption is then read from the PDF text, and pass 2
prints the PDF again with those numbers. The final PDF is checked the same way (every listed page must
hold the listed heading or caption, and every clickable entry must jump to that page).

Supported Markdown: '#'-headings, paragraphs, '- ' lists, pipe tables, block images
'![caption](path){.class short="list-of-figures title"}', raw HTML lines starting with '<' (the line
'<!--TOC-->' is replaced by the table of contents), and inline **bold**, *italic*, `code`.
"""
from __future__ import annotations

import argparse
import base64
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "report_m2_by_task.md"
OUT_HTML = HERE / "CSE480_M2_Report_v2.html"
OUT_PDF = HERE / "CSE480_M2_Report_v2.pdf"
LOGO = "assets/asu_logo.png"
EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]

CSS = """
@page { size: A4; margin: 16mm 15mm 17mm 15mm;
        @bottom-center { content: "CSE480 Milestone 2 · page " counter(page) " of " counter(pages);
                         font: 8pt 'Segoe UI', Arial, sans-serif; color: #445467; } }
@page :first { @bottom-center { content: none; } }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font: 9.6pt/1.42 'Segoe UI', Arial, sans-serif; color: #1B2430; margin: 0; }
.cover { height: 258mm; display: flex; flex-direction: column; align-items: center; justify-content: center;
         text-align: center; }
.cover img.logo { width: 50mm; height: auto; margin-bottom: 10mm; }
.cv-univ { font-size: 13pt; font-weight: 600; color: #005A64; margin-bottom: 4mm; }
.cv-course { font-size: 12pt; font-weight: 600; letter-spacing: .04em; text-transform: uppercase; color: #445467;
             margin-bottom: 9mm; }
.cv-title { font-size: 19pt; font-weight: 700; line-height: 1.3; max-width: 150mm; margin-bottom: 7mm; }
.cv-term { font-size: 12pt; margin-bottom: 14mm; }
.cv-team { font-size: 11.5pt; line-height: 1.6; margin-bottom: 10mm; }
.cv-label { font-size: 9pt; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: #005A64;
            margin-bottom: 1.5mm; }
.cv-staff { font-size: 11pt; line-height: 1.7; }
.toc-title { font-size: 16pt; font-weight: 700; color: #005A64; border-bottom: 2px solid #005A64;
             padding-bottom: 3pt; margin: 0 0 6pt 0; }
.toc-sub { font-size: 11pt; font-weight: 700; color: #005A64; margin: 8pt 0 3pt 0;
           border-bottom: 1px solid #CBD5DD; padding-bottom: 1.5pt; }
.toc a { display: flex; align-items: baseline; color: inherit; text-decoration: none; }
.toc .dots { flex: 1; border-bottom: 1px dotted #8A99A8; margin: 0 4pt; transform: translateY(-2pt); min-width: 8pt; }
.toc .pg { min-width: 14pt; text-align: right; }
.toc-e { font-size: 9.2pt; line-height: 1.4; }
.toc-e.l2 { font-weight: 600; margin-top: 2pt; }
.toc-e.l3 { padding-left: 14pt; }
.toc-list { columns: 2; column-gap: 9mm; }
.toc-list .toc-e { font-size: 7.6pt; line-height: 1.38; break-inside: avoid; }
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
figure.tallish img { max-height: 150mm; }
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


def plain(text: str) -> str:
    """Markdown inline text as it reads in the PDF (no markup)."""
    return re.sub(r"[`*]", "", text)


def split_row(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


IMG = re.compile(r'^!\[(?P<cap>.*)\]\((?P<src>[^)]+)\)(\{\.(?P<cls>[\w-]+)(\s+short="(?P<short>[^"]*)")?\})?\s*$')
TCAP = re.compile(r"^\*\*(?P<label>Table 2\.\d(?: \([a-z]\))?)\.\s*(?P<title>.*?)\*\*$")


def slug(text: str) -> str:
    return "sec-" + re.sub(r"[^a-z0-9]+", "-", plain(text).lower()).strip("-")


def convert(md: str) -> tuple[str, list[dict]]:
    """Return the HTML body and the list of TOC entries in document order.

    Each entry: kind (h2, h3, table, figure), id, html (display text), search (text to find in the PDF)."""
    lines = md.splitlines()
    body: list[str] = []
    para: list[str] = []
    entries: list[dict] = []
    i = 0

    def flush_para():
        if para:
            text = " ".join(para)
            m = TCAP.match(text)
            if m:
                tid = "tab-" + re.sub(r"[^a-z0-9]+", "-", m.group("label").lower()).strip("-")
                entries.append(dict(kind="table", id=tid,
                                    html=f"{html.escape(m.group('label'))}. {inline(m.group('title').split(' (')[0].rstrip('.'))}",
                                    search=f"{m.group('label')}. {plain(m.group('title'))}"[:28]))
                body.append(f'<p class="tcap" id="{tid}">{inline(text)}</p>')
            else:
                body.append(f"<p>{inline(text)}</p>")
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
            text = m.group(2)
            hid = slug(text)
            if n in (2, 3):
                entries.append(dict(kind=f"h{n}", id=hid, html=inline(text), search=plain(text)))
            body.append(f'<h{n} id="{hid}">{inline(text)}</h{n}>'); i += 1; continue
        m = IMG.match(s)
        if m:
            flush_para()
            cap = m.group("cap")
            cm = re.match(r"^(Figure (\d+)\.)\s*(.*)$", cap)
            if not cm:
                raise ValueError(f"figure caption without 'Figure N.': {cap[:60]}")
            fid = f"fig-{cm.group(2)}"
            cap_html = f"<b>{html.escape(cm.group(1))}</b> {inline(cm.group(3))}"
            short = m.group("short") or plain(cm.group(3))
            entries.append(dict(kind="figure", id=fid, html=f"{html.escape(cm.group(1))} {inline(short)}",
                                search=(cm.group(1) + " " + plain(cm.group(3)))[:24]))
            cls = m.group("cls") or "wide"
            src = m.group("src")
            if not (HERE / src).resolve().is_file():
                raise FileNotFoundError(f"figure not found: {src}")
            body.append(f'<figure class="{cls}" id="{fid}"><img src="{html.escape(src)}" alt=""><figcaption>{cap_html}</figcaption></figure>')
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
    return "\n".join(body), entries


def toc_html(entries: list[dict], pages: dict[str, int] | None) -> str:
    def row(e, cls):
        pg = pages[e["id"]] if pages else 99  # placeholder of the same width in pass 1
        return (f'<div class="toc-e {cls}"><a href="#{e["id"]}"><span class="t">{e["html"]}</span>'
                f'<span class="dots"></span><span class="pg">{pg}</span></a></div>')

    out = ['<div class="toc">', '<div class="toc-title">Table of Contents</div>']
    out += [row(e, "l2" if e["kind"] == "h2" else "l3") for e in entries if e["kind"] in ("h2", "h3")]
    out.append('<div class="toc-sub">List of tables</div><div class="toc-list">')
    out += [row(e, "lt") for e in entries if e["kind"] == "table"]
    out.append('</div><div class="toc-sub">List of figures</div><div class="toc-list">')
    out += [row(e, "lf") for e in entries if e["kind"] == "figure"]
    out.append("</div></div>")
    return "\n".join(out)


def page_html(md: str, pages: dict[str, int] | None) -> tuple[str, list[dict]]:
    body, entries = convert(md)
    if "<!--TOC-->" not in body:
        sys.exit("no <!--TOC--> marker in the source")
    body = body.replace("<!--TOC-->", toc_html(entries, pages))
    logo = HERE / LOGO
    data = "data:image/png;base64," + base64.b64encode(logo.read_bytes()).decode("ascii")
    if f'src="{LOGO}"' not in body:
        sys.exit("logo <img> not found in the source")
    body = body.replace(f'src="{LOGO}"', f'src="{data}"')
    doc = ("<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
           "<title>CSE480 Machine Vision, Milestone 2 Report: Oxford-IIIT Pet</title>"
           f"<style>{CSS}</style></head><body>" + body + "</body></html>")
    return doc, entries


def find_edge() -> Path:
    for p in EDGE_CANDIDATES:
        if p.is_file():
            return p
    sys.exit("Microsoft Edge not found; cannot print the PDF.")


def print_pdf(doc: str) -> None:
    OUT_HTML.write_text(doc, encoding="utf-8")
    profile = Path(tempfile.mkdtemp(prefix="edge-print-"))  # throwaway profile; removed below
    cmd = [str(find_edge()), "--headless", "--disable-gpu", "--no-first-run", "--disable-extensions",
           f"--user-data-dir={profile}", "--no-pdf-header-footer", "--allow-file-access-from-files",
           f"--print-to-pdf={OUT_PDF}", OUT_HTML.as_uri()]
    subprocess.run(cmd, check=True, timeout=300, capture_output=True)
    shutil.rmtree(profile, ignore_errors=True)


def norm(s: str) -> str:
    s = s.replace("\ufb01", "fi").replace("\ufb02", "fl").replace("\u2011", "-").replace("\u00ad", "")
    return re.sub(r"\s+", " ", s).strip()


def locate(entries: list[dict], first_body_page: int = 2) -> dict[str, int]:
    """1-based page of every entry, searching the PDF text in document order (body starts at index 2)."""
    import pymupdf
    doc = pymupdf.open(OUT_PDF)
    texts = [norm(p.get_text()) for p in doc]
    pages, cur = {}, first_body_page
    for e in entries:
        target = norm(e["search"])
        for k in range(cur, len(texts)):
            if target in texts[k]:
                pages[e["id"]] = k + 1
                cur = k
                break
        else:
            sys.exit(f"could not find {target!r} in the PDF after page {cur + 1}")
    return pages


def verify(entries: list[dict], pages: dict[str, int]) -> list[str]:
    """Check the final PDF: listed page holds the entry, links jump there, cover has no page number."""
    import pymupdf
    doc = pymupdf.open(OUT_PDF)
    problems = []
    again = locate(entries)
    for e in entries:
        if again[e["id"]] != pages[e["id"]]:
            problems.append(f"{e['search']!r}: listed page {pages[e['id']]}, found on {again[e['id']]}")
    # every clickable TOC entry (on page 2) must jump to its listed page
    by_text = {}
    for e in entries:
        key = norm(re.sub(r"<[^>]+>", "", html.unescape(e["html"])))
        by_text[key] = pages[e["id"]]
    toc_page = doc[1]
    links = [l for l in toc_page.get_links() if l.get("kind") in (pymupdf.LINK_GOTO, pymupdf.LINK_NAMED)]
    matched, seen = 0, set()
    for l in links:
        txt = norm(toc_page.get_textbox(l["from"]))
        tgt = l.get("page", -1) + 1
        hits = [k for k in by_text if txt.startswith(k[:min(len(k), 18)])]
        if not hits:
            continue
        key = max(hits, key=len)
        matched += 1
        seen.add(key)
        if by_text[key] != tgt:
            problems.append(f"link {key!r} jumps to page {tgt}, listed {by_text[key]}")
    if matched != len(entries):
        problems.append(f"{matched} clickable TOC links matched, {len(entries)} entries listed; "
                        f"unmatched: {sorted(set(by_text) - seen)}")
    if "page 1 of" in doc[0].get_text():
        problems.append("cover page shows a page number")
    for k in range(1, doc.page_count):
        if f"page {k + 1} of {doc.page_count}" not in doc[k].get_text():
            problems.append(f"page {k + 1} has no page number")
    if pages[entries[0]["id"]] != 3:
        problems.append(f"Summary starts on page {pages[entries[0]['id']]}, not 3")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=Path, help="directory for PNG renders of every page")
    ap.add_argument("--dpi", type=int, default=80)
    args = ap.parse_args()

    md = SRC.read_text(encoding="utf-8")
    if "[[" in md:
        sys.exit("unresolved [[...]] marker in report_m2_by_task.md")
    doc, entries = page_html(md, None)
    print_pdf(doc)                                  # pass 1: placeholder page numbers
    pages = locate(entries)
    doc, _ = page_html(md, pages)
    print_pdf(doc)                                  # pass 2: real page numbers
    problems = verify(entries, pages)
    print("wrote", OUT_PDF, OUT_PDF.stat().st_size, "bytes")
    for e in entries:
        print(f"  p{pages[e['id']]:>3}  {e['kind']:<6} {e['search']}")
    print("TOC check:", "OK" if not problems else "PROBLEMS")
    for p in problems:
        print("  -", p)

    import pymupdf
    pdf = pymupdf.open(OUT_PDF)
    text = "".join(p.get_text() for p in pdf)
    print("pages:", pdf.page_count, "| '[[' found:", "[[" in text, "| 'TODO' found:", "TODO" in text,
          "| 'CONFIRM' found:", "CONFIRM" in text)
    if args.pages:
        args.pages.mkdir(parents=True, exist_ok=True)
        for page in pdf:
            page.get_pixmap(dpi=args.dpi).save(args.pages / f"page-{page.number + 1:02d}.png")
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
