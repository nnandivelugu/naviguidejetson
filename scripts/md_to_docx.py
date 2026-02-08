#!/usr/bin/env python3
"""Convert README-student.md to a formatted Word document."""

import re
from pathlib import Path

from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_MD = PROJECT_ROOT / "README-student.md"
OUTPUT_DOCX = PROJECT_ROOT / "NaviGuide-Student-Guide.docx"


def set_cell_shading(cell, color_hex):
    """Set background color on a table cell."""
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), color_hex)
    shading.set(qn("w:val"), "clear")
    cell._tc.get_or_add_tcPr().append(shading)


def style_document(doc):
    """Configure base document styles."""
    style = doc.styles["Normal"]
    font = style.font
    font.name = "Calibri"
    font.size = Pt(11)
    style.paragraph_format.space_after = Pt(6)

    for level in range(1, 4):
        heading_style = doc.styles[f"Heading {level}"]
        heading_style.font.color.rgb = RGBColor(0x1B, 0x5E, 0x20)  # dark green


def parse_table(lines, start_idx):
    """Parse a markdown table starting at start_idx. Returns (rows, end_idx)."""
    rows = []
    i = start_idx
    while i < len(lines) and "|" in lines[i]:
        cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
        # Skip separator rows (---|---)
        if not all(re.match(r"^[-:]+$", c) for c in cells):
            rows.append(cells)
        i += 1
    return rows, i


def add_table(doc, rows):
    """Add a formatted table to the document."""
    if not rows:
        return
    num_cols = len(rows[0])
    table = doc.add_table(rows=len(rows), cols=num_cols)
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for r_idx, row in enumerate(rows):
        for c_idx, cell_text in enumerate(row):
            if c_idx >= num_cols:
                break
            cell = table.rows[r_idx].cells[c_idx]
            cell.text = ""
            p = cell.paragraphs[0]
            # Bold for header row
            clean_text = re.sub(r"\*\*(.*?)\*\*", r"\1", cell_text)
            clean_text = re.sub(r"`(.*?)`", r"\1", clean_text)
            run = p.add_run(clean_text)
            run.font.size = Pt(9.5)
            if r_idx == 0:
                run.bold = True
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                set_cell_shading(cell, "1B5E20")
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.space_before = Pt(2)


def add_formatted_paragraph(doc, text, style=None):
    """Add a paragraph with bold/code/italic inline formatting."""
    p = doc.add_paragraph(style=style)
    # Split on bold (**text**), code (`text`), and italic (*text*)
    parts = re.split(r"(\*\*.*?\*\*|`.*?`|\*.*?\*)", text)
    for part in parts:
        if part.startswith("**") and part.endswith("**"):
            run = p.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = p.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(10)
            run.font.color.rgb = RGBColor(0xC6, 0x28, 0x28)
        elif part.startswith("*") and part.endswith("*") and not part.startswith("**"):
            run = p.add_run(part[1:-1])
            run.italic = True
        else:
            p.add_run(part)
    return p


def add_code_block(doc, code_text):
    """Add a formatted code block."""
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.3)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(code_text.rstrip())
    run.font.name = "Consolas"
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x21, 0x21, 0x21)


def convert_md_to_docx(md_path, docx_path):
    doc = Document()

    # Page margins
    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

    style_document(doc)

    lines = md_path.read_text().splitlines()
    i = 0
    in_code_block = False
    code_buffer = []

    while i < len(lines):
        line = lines[i]

        # Code block start/end
        if line.strip().startswith("```"):
            if in_code_block:
                add_code_block(doc, "\n".join(code_buffer))
                code_buffer = []
                in_code_block = False
            else:
                in_code_block = True
            i += 1
            continue

        if in_code_block:
            code_buffer.append(line)
            i += 1
            continue

        # Skip horizontal rules
        if line.strip() == "---":
            i += 1
            continue

        # Headings
        if line.startswith("# ") and not line.startswith("## "):
            # Title
            title = line[2:].strip()
            p = doc.add_heading(title, level=0)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            i += 1
            continue

        if line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=1)
            i += 1
            continue

        if line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=2)
            i += 1
            continue

        if line.startswith("#### "):
            doc.add_heading(line[5:].strip(), level=3)
            i += 1
            continue

        # Tables
        if "|" in line and i + 1 < len(lines) and "|" in lines[i + 1]:
            rows, end_idx = parse_table(lines, i)
            if rows:
                add_table(doc, rows)
                doc.add_paragraph()  # spacing
            i = end_idx
            continue

        # Bullet points
        if line.strip().startswith("- [") and "]" in line:
            # Checklist items
            text = re.sub(r"^-\s*\[.\]\s*", "", line.strip())
            add_formatted_paragraph(doc, text, style="List Bullet")
            i += 1
            continue

        if line.strip().startswith("- "):
            text = line.strip()[2:]
            add_formatted_paragraph(doc, text, style="List Bullet")
            i += 1
            continue

        # Numbered lists
        m = re.match(r"^\s*(\d+)\.\s+(.*)", line)
        if m:
            text = m.group(2)
            add_formatted_paragraph(doc, text, style="List Number")
            i += 1
            continue

        # Empty lines
        if line.strip() == "":
            i += 1
            continue

        # Regular paragraphs
        add_formatted_paragraph(doc, line.strip())
        i += 1

    doc.save(str(docx_path))
    print(f"Word document saved to: {docx_path}")
    print(f"Size: {docx_path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    convert_md_to_docx(INPUT_MD, OUTPUT_DOCX)
