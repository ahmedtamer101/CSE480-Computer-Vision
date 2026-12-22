"""Build report/CSE480_M2_Report_v2.docx (Word version of the task-by-task report) from report/report_m2_by_task.md.

Content comes only from report_m2_by_task.md, read with the same Markdown subset as build_report_m2_by_task.py.
The .docx is written directly as Office Open XML with the Python standard library (no extra packages). Then the
installed Microsoft Word is driven invisibly (PowerShell COM) to update the table-of-contents fields with Word's own
page numbers, save, and optionally export a PDF for checking. Word works on a copy in a temporary folder; only the
finished .docx is copied to the output path. Usage, from the repository root:

    python report/build_report_m2_docx.py                      # writes report/CSE480_M2_Report_v2.docx
    python report/build_report_m2_docx.py --pdf check.pdf      # also exports Word's PDF rendering
    python report/build_report_m2_docx.py --no-word            # skip Word (TOC then needs "Update field")

Layout: A4 portrait, 2.5 cm margins, Calibri 11 pt. Section 1 is the cover (no page number), section 2 the table of
contents and the lists of tables and figures, section 3 the report with "page N of M" in the footer from page 3.
"""
from __future__ import annotations

import argparse
import html
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "report_m2_by_task.md"
OUT = HERE / "CSE480_M2_Report_v2.docx"
LOGO = "assets/asu_logo.png"
WORD = Path(r"C:\Program Files\Microsoft Office\root\Office16\WINWORD.EXE")

EMU_PER_CM = 360000
TEXT_WIDTH_CM = 16.0          # A4 21 cm minus 2 x 2.5 cm
MAX_FIG_HEIGHT_CM = 21.5
# per-class caps, mirroring the classes of the PDF build: (max width cm, max height cm)
FIG_CLASS = {"arch": (16.0, 10.3), "curve": (16.0, 21.5), "cm": (16.0, 11.2), "ex": (16.0, 21.5),
             "wide": (16.0, 21.5), "mid": (12.5, 21.5), "small": (8.0, 21.5), "tall": (16.0, 21.5),
             "tallish": (16.0, 15.0)}
TEAL, GREY, BORDER = "005A64", "445467", "AAB7C2"

IMG = re.compile(r'^!\[(?P<cap>.*)\]\((?P<src>[^)]+)\)(\{\.(?P<cls>[\w-]+)(\s+short="(?P<short>[^"]*)")?\})?\s*$')
TCAP = re.compile(r"^\*\*(?P<label>Table 2\.\d(?: \([a-z]\))?)\.\s*(?P<title>.*?)\*\*$")
INLINE = re.compile(r"(`[^`]*`|\*\*.+?\*\*|(?<![\w*])\*(?!\s).+?(?<!\s)\*(?![\w*]))")


def esc(s: str) -> str:
    return html.escape(s, quote=True)


# ----------------------------------------------------------------------------------------------- runs
def runs(text: str, bold=False, italic=False, extra: str = "") -> str:
    """Markdown inline text -> w:r elements (code, bold, italic)."""
    out = []
    pos = 0
    for m in INLINE.finditer(text):
        if m.start() > pos:
            out.append(run(text[pos:m.start()], bold, italic, extra=extra))
        tok = m.group(0)
        if tok.startswith("`"):
            out.append(run(tok[1:-1], bold, italic, code=True, extra=extra))
        elif tok.startswith("**"):
            out.append(runs(tok[2:-2], True, italic, extra))
        else:
            out.append(runs(tok[1:-1], bold, True, extra))
        pos = m.end()
    if pos < len(text):
        out.append(run(text[pos:], bold, italic, extra=extra))
    return "".join(out)


def run(text: str, bold=False, italic=False, code=False, extra: str = "") -> str:
    if not text:
        return ""
    pr = ""
    if code:
        pr += '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/>'
    if bold:
        pr += "<w:b/>"
    if italic:
        pr += "<w:i/>"
    pr += extra
    if code:
        pr += '<w:shd w:val="clear" w:color="auto" w:fill="EFF5F6"/>'
    rpr = f"<w:rPr>{pr}</w:rPr>" if pr else ""
    return f'<w:r>{rpr}<w:t xml:space="preserve">{esc(text)}</w:t></w:r>'


def para(content: str, style: str | None = None, ppr_extra: str = "") -> str:
    ppr = (f'<w:pStyle w:val="{style}"/>' if style else "") + ppr_extra
    return f"<w:p>{f'<w:pPr>{ppr}</w:pPr>' if ppr else ''}{content}</w:p>"


def field(instr: str, result: str = "") -> str:
    """A complete complex field inside one paragraph."""
    return ('<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
            f'<w:r><w:instrText xml:space="preserve"> {esc(instr)} </w:instrText></w:r>'
            '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
            f"{result}"
            '<w:r><w:fldChar w:fldCharType="end"/></w:r>')


def tc_field(text: str, ident: str) -> str:
    """A TC entry (no visible result) collected by a TOC \\f field."""
    return ('<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
            f'<w:r><w:instrText xml:space="preserve"> TC "{esc(text)}" \\f {ident} \\l 4 </w:instrText></w:r>'
            '<w:r><w:fldChar w:fldCharType="end"/></w:r>')


def toc_block(instr: str, placeholder: str) -> str:
    """A TOC field spanning its own paragraphs; Word fills it on update."""
    return (f'<w:p><w:pPr><w:pStyle w:val="TOC1"/></w:pPr>'
            '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
            f'<w:r><w:instrText xml:space="preserve"> {instr} </w:instrText></w:r>'
            '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
            f'{run(placeholder, italic=True)}</w:p>'
            '<w:p><w:pPr><w:pStyle w:val="Tiny"/></w:pPr><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>')


# ----------------------------------------------------------------------------------------------- images
class Media:
    def __init__(self):
        self.files: list[tuple[str, Path]] = []   # (rId, path)
        self.n = 0

    def add(self, path: Path) -> tuple[str, int, int]:
        data = path.read_bytes()
        if data[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"not a PNG: {path}")
        w, h = struct.unpack(">II", data[16:24])
        self.n += 1
        rid = f"rIdImg{self.n}"
        self.files.append((rid, path))
        return rid, w, h


def drawing(rid: str, n: int, cx: int, cy: int) -> str:
    return (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{n}" name="Picture {n}"/>'
            '<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:pic><pic:nvPicPr><pic:cNvPr id="{n}" name="image{n}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
            '</a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')


def fit(w: int, h: int, max_w_cm: float, max_h_cm: float) -> tuple[int, int]:
    scale = min(max_w_cm / w, max_h_cm / h)
    return int(w * scale * EMU_PER_CM), int(h * scale * EMU_PER_CM)


# ----------------------------------------------------------------------------------------------- tables
def split_row(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


def table(head: list[str], rows: list[list[str]]) -> str:
    n = len(head)
    small = n >= 11 or len(rows) >= 15
    style = "TableTextSmall" if small else "TableText"
    b = f'w:val="single" w:sz="4" w:space="0" w:color="{BORDER}"'
    borders = "".join(f"<w:{s} {b}/>" for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
    grid = "".join(f'<w:gridCol w:w="{9072 // n}"/>' for _ in range(n))
    out = [f'<w:tbl><w:tblPr><w:tblW w:w="5000" w:type="pct"/><w:tblBorders>{borders}</w:tblBorders>'
           '<w:tblLayout w:type="autofit"/>'
           '<w:tblCellMar><w:left w:w="57" w:type="dxa"/><w:right w:w="57" w:type="dxa"/></w:tblCellMar>'
           f'<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="0" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/>'
           f"</w:tblPr><w:tblGrid>{grid}</w:tblGrid>"]
    white = '<w:color w:val="FFFFFF"/>'
    out.append('<w:tr><w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>' + "".join(
        f'<w:tc><w:tcPr><w:shd w:val="clear" w:color="auto" w:fill="{TEAL}"/><w:vAlign w:val="bottom"/></w:tcPr>'
        f'{para(runs(c, bold=True, extra=white), style)}</w:tc>' for c in head) + "</w:tr>")
    for k, r in enumerate(rows):
        fill = '<w:shd w:val="clear" w:color="auto" w:fill="F3F7F8"/>' if k % 2 else ""
        out.append('<w:tr><w:trPr><w:cantSplit/></w:trPr>' + "".join(
            f'<w:tc><w:tcPr>{fill}</w:tcPr>{para(runs(c), style)}</w:tc>' for c in r) + "</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)


# ----------------------------------------------------------------------------------------------- sections
def sect(kind: str, footer: bool = False, cols: int = 1, valign: str | None = None) -> str:
    f = '<w:footerReference w:type="default" r:id="rIdFooter1"/>' if footer else ""
    c = f'<w:cols w:num="{cols}" w:space="510"/>' if cols > 1 else '<w:cols w:space="708"/>'
    v = f'<w:vAlign w:val="{valign}"/>' if valign else ""
    return (f'<w:sectPr>{f}<w:type w:val="{kind}"/><w:pgSz w:w="11906" w:h="16838"/>'
            '<w:pgMar w:top="1417" w:right="1417" w:bottom="1417" w:left="1417" w:header="709" w:footer="567" w:gutter="0"/>'
            f"{c}{v}</w:sectPr>")


def sect_para(sectpr: str) -> str:
    return f'<w:p><w:pPr><w:pStyle w:val="Tiny"/>{sectpr}</w:pPr></w:p>'


# ----------------------------------------------------------------------------------------------- body
def build_body(md: str, media: Media) -> tuple[str, dict]:
    lines = md.splitlines()
    body: list[str] = []
    stats = {"h2": 0, "h3": 0, "tables": 0, "table_captions": [], "figures": []}
    para_buf: list[str] = []
    page_break_next = False
    i = 0

    def pb() -> str:
        nonlocal page_break_next
        if page_break_next:
            page_break_next = False
            return "<w:pageBreakBefore/>"
        return ""

    def flush():
        if para_buf:
            text = " ".join(para_buf)
            m = TCAP.match(text)
            if m:
                stats["table_captions"].append(m.group("label"))
                short = f"{m.group('label')}. {m.group('title').split(' (')[0].rstrip('.')}"
                body.append(para(tc_field(re.sub(r'[`*]', '', short), "t") + runs(text), "TableCaption", pb()))
            else:
                body.append(para(runs(text), None, pb()))
            para_buf.clear()

    # --- cover (raw HTML block) ---
    assert lines[0].startswith('<div class="cover">')
    cover = []
    while not lines[i].startswith('<div class="pagebreak">'):
        cover.append(lines[i]); i += 1
    for ln in cover:
        s = ln.strip()
        if s.startswith("<img"):
            rid, w, h = media.add(HERE / LOGO)
            cx, cy = fit(w, h, 5.0, 5.0)
            body.append(para(drawing(rid, media.n, cx, cy), "CoverLogo"))
            continue
        m = re.match(r'^<div class="(cv-[\w-]+)">(.*)</div>$', s)
        if m:
            cls, txt = m.group(1), html.unescape(m.group(2))
            style = {"cv-univ": "CoverUniv", "cv-course": "CoverCourse", "cv-title": "CoverTitle",
                     "cv-term": "CoverTerm", "cv-label": "CoverLabel", "cv-staff": "CoverStaff"}[cls]
            body.append(para(run(txt), style))
            continue
        m = re.match(r"^<div>(.*)</div>$", s)
        if m:
            body.append(para(run(html.unescape(m.group(1))), "CoverTeam"))
    body.append(sect_para(sect("nextPage", valign="center")))            # end of section 1 (cover)

    # --- table of contents ---
    while lines[i].strip() != "<!--TOC-->":
        i += 1
    i += 1
    body.append(para(run("Table of Contents"), "TOCHeading"))
    body.append(toc_block('TOC \\o "1-3" \\h \\z \\u', "Right-click here and choose Update Field."))
    body.append(sect_para(sect("nextPage")))                             # end of section 2a (TOC, one column)
    body.append(para(run("List of tables"), "TocSub"))
    body.append(toc_block("TOC \\f t \\h \\z", "Right-click here and choose Update Field."))
    body.append(para(run("List of figures"), "TocSub"))
    body.append(toc_block("TOC \\f f \\h \\z", "Right-click here and choose Update Field."))
    body.append(sect_para(sect("continuous", cols=2)))                   # end of section 2b (lists, two columns)
    while lines[i].strip() in ("", '<div class="pagebreak"></div>'):
        i += 1

    # --- report body ---
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if not s:
            flush(); i += 1; continue
        if s.startswith("<"):
            flush()
            if s == '<div class="pagebreak"></div>':
                # keep page breaks before top-level sections only; the others were tuned to the HTML layout
                j = i + 1
                while j < len(lines) and not lines[j].strip():
                    j += 1
                if j < len(lines) and lines[j].startswith("## "):
                    page_break_next = True
            else:
                raise ValueError(f"unexpected HTML line in body: {s[:60]}")
            i += 1; continue
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            flush()
            n = len(m.group(1))
            style = {2: "Heading1", 3: "Heading2", 4: "Heading3"}[n]
            stats[f"h{n}"] = stats.get(f"h{n}", 0) + 1
            body.append(para(runs(m.group(2)), style, pb())); i += 1; continue
        m = IMG.match(s)
        if m:
            flush()
            cap = m.group("cap")
            cm = re.match(r"^(Figure (\d+)\.)\s*(.*)$", cap)
            if not cm:
                raise ValueError(f"figure caption without 'Figure N.': {cap[:60]}")
            src = (HERE / m.group("src")).resolve()
            if not src.is_file():
                raise FileNotFoundError(f"figure not found: {m.group('src')}")
            stats["figures"].append(int(cm.group(2)))
            rid, w, h = media.add(src)
            mw, mh = FIG_CLASS.get(m.group("cls") or "wide", (16.0, MAX_FIG_HEIGHT_CM))
            cx, cy = fit(w, h, mw, mh)
            body.append(para(drawing(rid, media.n, cx, cy), "Figure", pb()))
            short = f"{cm.group(1)} {m.group('short') or re.sub(r'[`*]', '', cm.group(3))}"
            body.append(para(tc_field(short, "f") + run(cm.group(1), bold=True) + run(" ") + runs(cm.group(3)),
                             "Caption"))
            i += 1; continue
        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\|?\s*:?-{3,}", lines[i + 1].strip()):
            flush()
            head = split_row(s)
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i])); i += 1
            for r in rows:
                if len(r) != len(head):
                    raise ValueError(f"table row has {len(r)} cells, header has {len(head)}: {r}")
            if page_break_next:
                body.append(para("", None, pb()))
            body.append(table(head, rows))
            body.append(para("", "AfterTable"))
            stats["tables"] += 1
            continue
        if s.startswith("- "):
            flush()
            first = True
            while i < len(lines) and lines[i].strip().startswith("- "):
                item = [lines[i].strip()[2:]]
                i += 1
                while i < len(lines) and lines[i].startswith("  ") and lines[i].strip() and not lines[i].strip().startswith("- "):
                    item.append(lines[i].strip()); i += 1
                body.append(para(runs(" ".join(item)), "ListBullet",
                                 '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr>' + (pb() if first else "")))
                first = False
            continue
        para_buf.append(s); i += 1
    flush()
    body.append(sect("nextPage", footer=True))                          # section 3 (report body)
    return "".join(body), stats


# ----------------------------------------------------------------------------------------------- package parts
NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')
XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'


def pstyle(sid, name, rpr="", ppr="", based="Normal", nxt="Normal", extra=""):
    return (f'<w:style w:type="paragraph" w:styleId="{sid}"><w:name w:val="{name}"/>'
            f'<w:basedOn w:val="{based}"/><w:next w:val="{nxt}"/>{extra}<w:qFormat/>'
            f"<w:pPr>{ppr}</w:pPr><w:rPr>{rpr}</w:rPr></w:style>")


def styles_xml() -> str:
    font = '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="Calibri" w:cs="Calibri"/>'
    center = '<w:jc w:val="center"/>'
    sp = lambda b, a: f'<w:spacing w:before="{b}" w:after="{a}"/>'
    keep = "<w:keepNext/><w:keepLines/>"
    tab_right = '<w:tabs><w:tab w:val="right" w:leader="dot" w:pos="9062"/></w:tabs>'
    tab_right2 = '<w:tabs><w:tab w:val="right" w:leader="dot" w:pos="4280"/></w:tabs>'
    s = [f'<w:docDefaults><w:rPrDefault><w:rPr>{font}<w:sz w:val="22"/><w:szCs w:val="22"/>'
         '<w:lang w:val="en-GB"/></w:rPr></w:rPrDefault>'
         '<w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="264" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>',
         '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/>'
         '<w:pPr><w:jc w:val="both"/></w:pPr><w:rPr/></w:style>',
         pstyle("Heading1", "heading 1", f'<w:b/><w:color w:val="{TEAL}"/><w:sz w:val="32"/>',
                f'{keep}{sp(360, 120)}<w:pBdr><w:bottom w:val="single" w:sz="6" w:space="2" w:color="CBD5DD"/></w:pBdr>'
                '<w:jc w:val="left"/><w:outlineLvl w:val="0"/>'),
         pstyle("Heading2", "heading 2", f'<w:b/><w:color w:val="1B2430"/><w:sz w:val="26"/>',
                f'{keep}{sp(240, 80)}<w:jc w:val="left"/><w:outlineLvl w:val="1"/>'),
         pstyle("Heading3", "heading 3", '<w:b/><w:sz w:val="22"/>',
                f'{keep}{sp(200, 60)}<w:jc w:val="left"/><w:outlineLvl w:val="2"/>'),
         pstyle("TOCHeading", "TOC Heading", f'<w:b/><w:color w:val="{TEAL}"/><w:sz w:val="32"/>',
                f'{sp(0, 200)}<w:pBdr><w:bottom w:val="single" w:sz="12" w:space="2" w:color="{TEAL}"/></w:pBdr><w:jc w:val="left"/>'),
         pstyle("TocSub", "TOC Sub", f'<w:b/><w:color w:val="{TEAL}"/><w:sz w:val="22"/>',
                f'{sp(200, 80)}<w:jc w:val="left"/>'),
         pstyle("TOC1", "toc 1", '<w:b/><w:sz w:val="21"/>', f'{tab_right}{sp(40, 0)}<w:spacing w:line="250" w:lineRule="exact"/><w:jc w:val="left"/>', extra='<w:uiPriority w:val="39"/>'),
         pstyle("TOC2", "toc 2", '<w:sz w:val="20"/>', f'{tab_right}{sp(0, 0)}<w:spacing w:line="240" w:lineRule="exact"/><w:ind w:left="320"/><w:jc w:val="left"/>', extra='<w:uiPriority w:val="39"/>'),
         pstyle("TOC3", "toc 3", '<w:sz w:val="19"/>', f'{tab_right}{sp(0, 0)}<w:ind w:left="640"/><w:jc w:val="left"/>', extra='<w:uiPriority w:val="39"/>'),
         pstyle("TOC4", "toc 4", '<w:sz w:val="15"/>', f'{tab_right2}{sp(0, 0)}<w:spacing w:line="190" w:lineRule="exact"/><w:jc w:val="left"/>', extra='<w:uiPriority w:val="39"/>'),
         pstyle("Caption", "caption", f'<w:color w:val="{GREY}"/><w:sz w:val="18"/>', f'{sp(60, 240)}<w:jc w:val="left"/>'),
         pstyle("Figure", "Figure", "", f'{keep}{sp(120, 0)}{center}'),
         pstyle("TableCaption", "Table Caption", '<w:b/><w:sz w:val="20"/>', f'{keep}{sp(160, 60)}<w:jc w:val="left"/>'),
         pstyle("TableText", "Table Text", '<w:sz w:val="17"/>', f'{sp(20, 20)}<w:jc w:val="left"/><w:spacing w:line="240" w:lineRule="auto"/>'),
         pstyle("TableTextSmall", "Table Text Small", '<w:sz w:val="14"/>', f'{sp(10, 10)}<w:jc w:val="left"/><w:spacing w:line="240" w:lineRule="auto"/>'),
         pstyle("Tiny", "Tiny", '<w:sz w:val="2"/><w:szCs w:val="2"/>', '<w:spacing w:before="0" w:after="0" w:line="20" w:lineRule="exact"/>'),
         pstyle("AfterTable", "After Table", '<w:sz w:val="8"/>', sp(0, 60)),
         pstyle("ListBullet", "List Bullet", "", f'{sp(0, 60)}<w:ind w:left="360" w:hanging="270"/>'),
         pstyle("CoverLogo", "Cover Logo", "", f'{center}{sp(0, 480)}'),
         pstyle("CoverUniv", "Cover University", f'<w:b/><w:color w:val="{TEAL}"/><w:sz w:val="28"/>', f'{center}{sp(0, 160)}'),
         pstyle("CoverCourse", "Cover Course", f'<w:b/><w:caps/><w:color w:val="{GREY}"/><w:spacing w:val="10"/><w:sz w:val="26"/>', f'{center}{sp(0, 480)}'),
         pstyle("CoverTitle", "Cover Title", '<w:b/><w:sz w:val="40"/>', f'{center}{sp(0, 360)}<w:ind w:left="567" w:right="567"/>'),
         pstyle("CoverTerm", "Cover Term", '<w:sz w:val="26"/>', f'{center}{sp(0, 720)}'),
         pstyle("CoverLabel", "Cover Label", f'<w:b/><w:caps/><w:color w:val="{TEAL}"/><w:spacing w:val="12"/><w:sz w:val="19"/>', f'{center}{sp(0, 100)}'),
         pstyle("CoverTeam", "Cover Team", '<w:sz w:val="24"/>', f'{center}{sp(0, 60)}'),
         pstyle("CoverStaff", "Cover Staff", '<w:sz w:val="23"/>', f'{center}{sp(0, 60)}'),
         pstyle("Footer", "footer", f'<w:color w:val="{GREY}"/><w:sz w:val="16"/>', center),
         '<w:style w:type="character" w:styleId="Hyperlink"><w:name w:val="Hyperlink"/><w:uiPriority w:val="99"/>'
         '<w:rPr><w:color w:val="1B2430"/></w:rPr></w:style>']
    # the first cover heading paragraph after the logo gets extra top space through the cover section's vAlign
    return XML + f'<w:styles {NS}>' + "".join(s) + "</w:styles>"


def numbering_xml() -> str:
    return (XML + f'<w:numbering {NS}><w:abstractNum w:abstractNumId="0"><w:multiLevelType w:val="singleLevel"/>'
            '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="&#8226;"/>'
            '<w:lvlJc w:val="left"/><w:pPr><w:ind w:left="360" w:hanging="270"/></w:pPr>'
            '<w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/></w:rPr></w:lvl></w:abstractNum>'
            '<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num></w:numbering>')


def footer_xml() -> str:
    return (XML + f'<w:ftr {NS}><w:p><w:pPr><w:pStyle w:val="Footer"/></w:pPr>'
            + run("CSE480 Milestone 2 · page ") + field("PAGE", run("3")) + run(" of ")
            + field("NUMPAGES", run("1")) + "</w:p></w:ftr>")


def settings_xml() -> str:
    return (XML + f'<w:settings {NS}><w:zoom w:percent="100"/><w:defaultTabStop w:val="708"/>'
            '<w:characterSpacingControl w:val="doNotCompress"/>'
            '<w:compat><w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat>'
            "</w:settings>")


def content_types() -> str:
    return (XML + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
            '<Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>'
            '<Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>'
            '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
            '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
            "</Types>")


def write_docx(path: Path, body: str, media: Media) -> None:
    R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    rels = [f'<Relationship Id="rIdStyles" Type="{R}/styles" Target="styles.xml"/>',
            f'<Relationship Id="rIdSettings" Type="{R}/settings" Target="settings.xml"/>',
            f'<Relationship Id="rIdNumbering" Type="{R}/numbering" Target="numbering.xml"/>',
            f'<Relationship Id="rIdFooter1" Type="{R}/footer" Target="footer1.xml"/>']
    rels += [f'<Relationship Id="{rid}" Type="{R}/image" Target="media/image{k + 1}.png"/>'
             for k, (rid, _) in enumerate(media.files)]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types())
        z.writestr("_rels/.rels", XML + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   f'<Relationship Id="rId1" Type="{R}/officeDocument" Target="word/document.xml"/>'
                   '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
                   "</Relationships>")
        z.writestr("docProps/core.xml", XML + '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
                   'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>CSE480 Machine Vision, Milestone 2 Report: Oxford-IIIT Pet</dc:title>'
                   "</cp:coreProperties>")
        z.writestr("word/document.xml", XML + f"<w:document {NS}><w:body>{body}</w:body></w:document>")
        z.writestr("word/styles.xml", styles_xml())
        z.writestr("word/settings.xml", settings_xml())
        z.writestr("word/numbering.xml", numbering_xml())
        z.writestr("word/footer1.xml", footer_xml())
        z.writestr("word/_rels/document.xml.rels", XML + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   + "".join(rels) + "</Relationships>")
        for k, (_, p) in enumerate(media.files):
            z.write(p, f"word/media/image{k + 1}.png", compress_type=zipfile.ZIP_STORED)


# ----------------------------------------------------------------------------------------------- Word pass
PS = r"""
$ErrorActionPreference = 'Stop'
$w = New-Object -ComObject Word.Application
$w.Visible = $false
$w.DisplayAlerts = 0
try {
  $d = $w.Documents.Open('__DOCX__', $false, $false, $false)
  for ($k = 0; $k -lt 3; $k++) {
    foreach ($t in $d.TablesOfContents) { $t.Update() | Out-Null }
    $d.Repaginate()
  }
  $d.Save()
  if ('__PDF__' -ne '') { $d.ExportAsFixedFormat('__PDF__', 17) }
  $d.Close($false)
} finally { $w.Quit() }
"""


def word_pass(docx: Path, pdf: Path | None) -> None:
    if not WORD.is_file():
        sys.exit(f"Microsoft Word not found at {WORD}; rerun with --no-word")
    script = PS.replace("__DOCX__", str(docx)).replace("__PDF__", str(pdf) if pdf else "")
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
                   check=True, timeout=600)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--pdf", type=Path, help="also export Word's PDF rendering to this path")
    ap.add_argument("--no-word", action="store_true", help="do not run Word (TOC fields stay un-updated)")
    args = ap.parse_args()

    md = SRC.read_text(encoding="utf-8")
    if "[[" in md:
        sys.exit("unresolved [[...]] marker in report_m2_by_task.md")
    media = Media()
    body, stats = build_body(md, media)
    tmp = Path(tempfile.mkdtemp(prefix="docx-build-"))
    try:
        work = tmp / args.out.name
        write_docx(work, body, media)
        if not args.no_word:
            word_pass(work, args.pdf.resolve() if args.pdf else None)
        shutil.copyfile(work, args.out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("wrote", args.out, args.out.stat().st_size, "bytes")
    print(f"headings: {stats['h2']} level-1, {stats['h3']} level-2; tables: {stats['tables']}; "
          f"table captions: {stats['table_captions']}; figures: {len(stats['figures'])} "
          f"(consecutive: {stats['figures'] == list(range(1, len(stats['figures']) + 1))}); images incl. logo: {media.n}")


if __name__ == "__main__":
    main()
