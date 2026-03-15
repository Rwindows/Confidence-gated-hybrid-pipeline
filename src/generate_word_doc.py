"""
Generate formatted Word document from RESEARCH_PAPER_COMPLETE.md.
Output: data/Confidence-Gated Stress Detection.docx

Run:
    python src/generate_word_doc.py
"""

import re
import pathlib
from docx import Document
from docx.shared import Pt, RGBColor, Cm, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = pathlib.Path(__file__).parent.parent
MD_FILE = ROOT / "RESEARCH_PAPER_COMPLETE.md"
OUT_FILE = ROOT / "data" / "Confidence-Gated Stress Detection_Final.docx"


# ─────────────────────────────────────────────────────────────────────────────
# Document setup
# ─────────────────────────────────────────────────────────────────────────────

def setup_document():
    doc = Document()

    # Page margins
    for section in doc.sections:
        section.top_margin    = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin   = Cm(3.0)
        section.right_margin  = Cm(2.5)

    # Default body style
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    style.paragraph_format.space_after = Pt(6)

    return doc


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

HEADING_COLORS = {
    1: RGBColor(0x1A, 0x23, 0x7E),   # dark blue  — H1 title
    2: RGBColor(0x1A, 0x23, 0x7E),   # dark blue  — H2 section
    3: RGBColor(0x2E, 0x7D, 0x32),   # dark green — H3 subsection
    4: RGBColor(0x37, 0x47, 0x4F),   # dark slate — H4
}
HEADING_SIZES = {1: 18, 2: 14, 3: 12, 4: 11}


def add_heading(doc, text, level):
    h = doc.add_heading("", level=min(level, 4))
    h.clear()
    run = h.add_run(text)
    run.font.color.rgb = HEADING_COLORS.get(level, RGBColor(0, 0, 0))
    run.font.size = Pt(HEADING_SIZES.get(level, 11))
    run.font.bold = True
    run.font.name = "Calibri"
    h.paragraph_format.space_before = Pt(14 if level <= 2 else 8)
    h.paragraph_format.space_after  = Pt(4)
    return h


def cell_bg(cell, hex_color):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"),   "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"),  hex_color)
    tcPr.append(shd)


def add_inline_runs(para_obj, text):
    """Parse **bold**, *italic*, and plain text segments and add as runs."""
    # Pattern: **bold**, *italic*, or plain
    pattern = re.compile(r"\*\*(.+?)\*\*|\*(.+?)\*|(`[^`]+`)")
    pos = 0
    for m in pattern.finditer(text):
        # Plain text before match
        if m.start() > pos:
            para_obj.add_run(text[pos:m.start()])
        if m.group(1):   # **bold**
            r = para_obj.add_run(m.group(1))
            r.bold = True
        elif m.group(2): # *italic*
            r = para_obj.add_run(m.group(2))
            r.italic = True
        elif m.group(3): # `code`
            r = para_obj.add_run(m.group(3)[1:-1])
            r.font.name = "Courier New"
            r.font.size = Pt(10)
        pos = m.end()
    if pos < len(text):
        para_obj.add_run(text[pos:])


def add_paragraph(doc, text, bold=False, italic=False, size=11,
                  align=WD_ALIGN_PARAGRAPH.LEFT, style_name="Normal"):
    p = doc.add_paragraph(style=style_name)
    p.alignment = align
    if bold or italic:
        r = p.add_run(text)
        r.bold   = bold
        r.italic = italic
        r.font.size = Pt(size)
    else:
        add_inline_runs(p, text)
        for run in p.runs:
            run.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(4)
    return p


def add_table(doc, headers, rows):
    """Add a styled table with a dark header row."""
    col_count = len(headers)
    table = doc.add_table(rows=1 + len(rows), cols=col_count)
    table.style = "Table Grid"
    table.alignment = WD_ALIGN_PARAGRAPH.LEFT

    # Header row
    hdr_row = table.rows[0]
    for i, h in enumerate(headers):
        cell = hdr_row.cells[i]
        cell_bg(cell, "1A237E")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(h.strip())
        run.bold = True
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        run.font.size = Pt(10)
        run.font.name = "Calibri"

    # Data rows
    for r_idx, row_data in enumerate(rows):
        row_obj = table.rows[r_idx + 1]
        bg = "F5F5F5" if r_idx % 2 == 0 else "FFFFFF"
        for c_idx, cell_text in enumerate(row_data):
            cell = row_obj.cells[c_idx]
            cell_bg(cell, bg)
            p = cell.paragraphs[0]
            add_inline_runs(p, cell_text.strip())
            for run in p.runs:
                run.font.size = Pt(10)
                run.font.name = "Calibri"

    doc.add_paragraph()  # spacing after table
    return table


def add_code_block(doc, lines):
    """Add a monospace code/diagram block with light grey background."""
    for line in lines:
        p = doc.add_paragraph(style="Normal")
        p.paragraph_format.space_after  = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.left_indent  = Cm(0.5)
        r = p.add_run(line)
        r.font.name = "Courier New"
        r.font.size = Pt(9)
        # Light grey background via XML shading
        pPr = p._p.get_or_add_pPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"),   "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"),  "F3F3F3")
        pPr.append(shd)
    doc.add_paragraph()  # spacing after block


def add_bullet(doc, text, level=0):
    style = "List Bullet" if level == 0 else "List Bullet 2"
    try:
        p = doc.add_paragraph(style=style)
    except Exception:
        p = doc.add_paragraph(style="Normal")
        p.paragraph_format.left_indent = Cm(0.8 + level * 0.5)
    add_inline_runs(p, text)
    for run in p.runs:
        run.font.size = Pt(11)
    p.paragraph_format.space_after = Pt(2)
    return p


def add_numbered(doc, text, num):
    try:
        p = doc.add_paragraph(style="List Number")
    except Exception:
        p = doc.add_paragraph(style="Normal")
        p.paragraph_format.left_indent = Cm(0.8)
    add_inline_runs(p, text)
    for run in p.runs:
        run.font.size = Pt(11)
    p.paragraph_format.space_after = Pt(2)
    return p


def add_hr(doc):
    p = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr()
    pb = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"),   "single")
    bottom.set(qn("w:sz"),    "6")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "1A237E")
    pb.append(bottom)
    pPr.append(pb)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after  = Pt(6)


# ─────────────────────────────────────────────────────────────────────────────
# Markdown parser
# ─────────────────────────────────────────────────────────────────────────────

def parse_table_line(line):
    """Split a markdown table row into cells."""
    parts = [c.strip() for c in line.strip().strip("|").split("|")]
    return parts


def is_table_separator(line):
    """Check if a line is a markdown table separator like |---|---|"""
    stripped = line.strip().strip("|")
    return all(re.match(r"^:?-+:?$", c.strip()) for c in stripped.split("|") if c.strip())


def render_markdown(doc, md_text):
    lines = md_text.split("\n")
    i = 0
    in_code = False
    code_lines = []

    while i < len(lines):
        line = lines[i]

        # ── Code block toggle ──────────────────────────────────────────────
        if line.strip().startswith("```"):
            if not in_code:
                in_code = True
                code_lines = []
            else:
                in_code = False
                add_code_block(doc, code_lines)
                code_lines = []
            i += 1
            continue

        if in_code:
            code_lines.append(line)
            i += 1
            continue

        # ── Horizontal rule ───────────────────────────────────────────────
        if re.match(r"^---+$", line.strip()):
            add_hr(doc)
            i += 1
            continue

        # ── Headings ──────────────────────────────────────────────────────
        m = re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            level = len(m.group(1))
            text  = m.group(2).strip()
            # Remove trailing ** markers if any
            text = re.sub(r"\*+$", "", text).strip()
            add_heading(doc, text, level)
            i += 1
            continue

        # ── Tables ────────────────────────────────────────────────────────
        if "|" in line and line.strip().startswith("|"):
            # Collect all table lines
            table_lines = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            if len(table_lines) >= 2:
                headers = parse_table_line(table_lines[0])
                # Skip separator row
                data_start = 1
                if len(table_lines) > 1 and is_table_separator(table_lines[1]):
                    data_start = 2
                rows = [parse_table_line(r) for r in table_lines[data_start:]]
                # Pad rows to header length
                rows = [r + [""] * (len(headers) - len(r)) for r in rows]
                rows = [r[:len(headers)] for r in rows]
                add_table(doc, headers, rows)
            continue

        # ── Bold label paragraphs ─────────────────────────────────────────
        # e.g. **Keywords**: ...
        m = re.match(r"^\*\*(.+?)\*\*[:\s]+(.*)", line.strip())
        if m and len(line.strip()) < 300:
            p = doc.add_paragraph(style="Normal")
            r = p.add_run(m.group(1) + ": ")
            r.bold = True
            r.font.size = Pt(11)
            add_inline_runs(p, m.group(2))
            for run in p.runs[1:]:
                run.font.size = Pt(11)
            p.paragraph_format.space_after = Pt(4)
            i += 1
            continue

        # ── Numbered list ─────────────────────────────────────────────────
        m = re.match(r"^(\d+)\.\s+(.*)", line.strip())
        if m:
            add_numbered(doc, m.group(2), int(m.group(1)))
            i += 1
            continue

        # ── Bullet list ───────────────────────────────────────────────────
        m = re.match(r"^[-*]\s+(.*)", line.strip())
        if m:
            add_bullet(doc, m.group(1))
            i += 1
            continue

        # ── Blank line ────────────────────────────────────────────────────
        if not line.strip():
            i += 1
            continue

        # ── Regular paragraph ─────────────────────────────────────────────
        # Italic metadata line at bottom
        if line.strip().startswith("*") and line.strip().endswith("*"):
            p = doc.add_paragraph(style="Normal")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(line.strip().strip("*"))
            r.italic = True
            r.font.size = Pt(9)
            r.font.color.rgb = RGBColor(0x78, 0x78, 0x78)
        else:
            add_paragraph(doc, line.strip())

        i += 1


# ─────────────────────────────────────────────────────────────────────────────
# Title page
# ─────────────────────────────────────────────────────────────────────────────

def add_title_page(doc, title):
    doc.add_paragraph()
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(title)
    r.bold = True
    r.font.size = Pt(20)
    r.font.color.rgb = RGBColor(0x1A, 0x23, 0x7E)
    r.font.name = "Calibri"

    doc.add_paragraph()
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = p2.add_run("Bio_ClinicalBERT + GPT-4o-mini | Confidence-Gated Routing | PHQ-ADS Severity Spectrum")
    r2.font.size = Pt(12)
    r2.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    r2.font.name = "Calibri"

    doc.add_paragraph()
    p3 = doc.add_paragraph()
    p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r3 = p3.add_run("March 2026")
    r3.font.size = Pt(11)
    r3.font.color.rgb = RGBColor(0x77, 0x77, 0x77)
    r3.font.name = "Calibri"

    doc.add_page_break()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print(f"Reading: {MD_FILE}")
    md_text = MD_FILE.read_text(encoding="utf-8")

    # Extract title (first # line)
    title_match = re.search(r"^#\s+(.+)$", md_text, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else "Research Paper"

    # Remove the H1 title from body (we render it as title page)
    md_body = re.sub(r"^#\s+.+\n", "", md_text, count=1)

    doc = setup_document()
    add_title_page(doc, title)
    render_markdown(doc, md_body)

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_FILE)
    print(f"Saved:   {OUT_FILE}")


if __name__ == "__main__":
    main()
