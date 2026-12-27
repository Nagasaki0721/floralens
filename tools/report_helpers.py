"""Reusable python-docx helpers for the course project report."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

GREEN_DARK = RGBColor(0x27, 0x48, 0x33)
GREEN = RGBColor(0x3D, 0x6B, 0x4B)
GOLD = RGBColor(0xA5, 0x7A, 0x2E)
INK = RGBColor(0x22, 0x2F, 0x24)
MUTED = RGBColor(0x6E, 0x75, 0x69)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BODY_FONT_ZH = "宋体"
HEADING_FONT_ZH = "微软雅黑"
WESTERN_FONT = "Times New Roman"
CODE_FONT = "Consolas"


def set_run_font(run, name: str, size: float = 10.5, bold: bool = False, italic: bool = False, color=None):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:eastAsia"), name)
    r_fonts.set(qn("w:ascii"), name if name != BODY_FONT_ZH else WESTERN_FONT)
    r_fonts.set(qn("w:hAnsi"), name if name != BODY_FONT_ZH else WESTERN_FONT)


def set_style_font(style, name: str, size: float, bold: bool = False, color=None):
    style.font.name = name
    style.font.size = Pt(size)
    style.font.bold = bold
    if color is not None:
        style.font.color.rgb = color
    r_pr = style.element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:eastAsia"), name)
    r_fonts.set(qn("w:ascii"), name if name != BODY_FONT_ZH else WESTERN_FONT)
    r_fonts.set(qn("w:hAnsi"), name if name != BODY_FONT_ZH else WESTERN_FONT)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top: int = 60, start: int = 110, bottom: int = 60, end: int = 110) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("left", start), ("bottom", bottom), ("right", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_borders(table, color: str = "D9D2C1", size: str = "4") -> None:
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = borders.find(qn(f"w:{edge}"))
        if element is None:
            element = OxmlElement(f"w:{edge}")
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), size)
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def prevent_row_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    cant_split.set(qn("w:val"), "true")
    tr_pr.append(cant_split)


def add_paragraph_border(paragraph, position: str = "bottom", color: str = "D9D2C1", size: str = "6") -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = p_pr.find(qn("w:pBdr"))
    if p_bdr is None:
        p_bdr = OxmlElement("w:pBdr")
        p_pr.append(p_bdr)
    border = OxmlElement(f"w:{position}")
    border.set(qn("w:val"), "single")
    border.set(qn("w:sz"), size)
    border.set(qn("w:space"), "4")
    border.set(qn("w:color"), color)
    p_bdr.append(border)


def add_paragraph_shading(paragraph, fill: str = "F4F1E7") -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    p_pr.append(shd)


def add_page_number_field(paragraph) -> None:
    def field(instruction: str) -> None:
        run = paragraph.add_run()
        begin = OxmlElement("w:fldChar")
        begin.set(qn("w:fldCharType"), "begin")
        run._r.append(begin)
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = instruction
        run._r.append(instr)
        separate = OxmlElement("w:fldChar")
        separate.set(qn("w:fldCharType"), "separate")
        run._r.append(separate)
        text = OxmlElement("w:t")
        text.text = "1"
        run._r.append(text)
        end = OxmlElement("w:fldChar")
        end.set(qn("w:fldCharType"), "end")
        run._r.append(end)

    run = paragraph.add_run("第 ")
    set_run_font(run, BODY_FONT_ZH, 8.5, color=MUTED)
    field("PAGE")
    run = paragraph.add_run(" 页 / 共 ")
    set_run_font(run, BODY_FONT_ZH, 8.5, color=MUTED)
    field("NUMPAGES")
    run = paragraph.add_run(" 页")
    set_run_font(run, BODY_FONT_ZH, 8.5, color=MUTED)


class ReportBuilder:
    def __init__(self) -> None:
        self.document = Document()
        self.table_no = 0
        self.figure_no = 0
        self.code_no = 0
        self._configure_document()

    def _configure_document(self) -> None:
        section = self.document.sections[0]
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(1.8)
        section.left_margin = Cm(2.2)
        section.right_margin = Cm(2.2)
        section.header_distance = Cm(0.9)
        section.footer_distance = Cm(0.9)
        section.different_first_page_header_footer = True

        styles = self.document.styles
        normal = styles["Normal"]
        set_style_font(normal, BODY_FONT_ZH, 10.5, color=INK)
        normal.paragraph_format.line_spacing = 1.3
        normal.paragraph_format.space_after = Pt(3)
        normal.paragraph_format.first_line_indent = Pt(21)

        for name, size, color, before, after in (
            ("Heading 1", 16, GREEN_DARK, 14, 6),
            ("Heading 2", 12.5, GREEN, 9, 4),
            ("Heading 3", 11, INK, 6, 3),
        ):
            style = styles[name]
            set_style_font(style, HEADING_FONT_ZH, size, bold=True, color=color)
            style.paragraph_format.space_before = Pt(before)
            style.paragraph_format.space_after = Pt(after)
            style.paragraph_format.keep_with_next = True
            style.paragraph_format.line_spacing = 1.15

        styles["List Bullet"].font.size = Pt(10.5)
        list_bullet = styles["List Bullet"]
        set_style_font(list_bullet, BODY_FONT_ZH, 10.5, color=INK)

        self._configure_header_footer()

    def _configure_header_footer(self) -> None:
        section = self.document.sections[0]
        header = section.header
        paragraph = header.paragraphs[0]
        paragraph.paragraph_format.tab_stops.add_tab_stop(Cm(16.6), WD_TAB_ALIGNMENT.RIGHT)
        paragraph.paragraph_format.space_after = Pt(0)
        run = paragraph.add_run("FloraLens 智能花卉识别系统")
        set_run_font(run, BODY_FONT_ZH, 8.5, color=MUTED)
        run = paragraph.add_run("\t\t项目设计报告")
        set_run_font(run, BODY_FONT_ZH, 8.5, color=MUTED)
        add_paragraph_border(paragraph, "bottom", color="E1DACA", size="4")

        footer = section.footer
        footer_paragraph = footer.paragraphs[0]
        footer_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        footer_paragraph.paragraph_format.space_before = Pt(0)
        add_page_number_field(footer_paragraph)

    def add_cover(self, fields: Sequence[tuple[str, str]], project_name: str, subtitle: str, note: str) -> None:
        doc = self.document
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(42)
        p.paragraph_format.first_line_indent = Pt(0)
        run = p.add_run("DEEP LEARNING CASE PROJECT")
        set_run_font(run, "Georgia", 10, bold=True, color=GOLD)

        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(20)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.first_line_indent = Pt(0)
        run = p.add_run("深度学习案例项目设计报告")
        set_run_font(run, HEADING_FONT_ZH, 16, bold=False, color=GREEN)

        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(25)
        p.paragraph_format.space_after = Pt(10)
        p.paragraph_format.line_spacing = 1.05
        p.paragraph_format.first_line_indent = Pt(0)
        run = p.add_run(project_name)
        set_run_font(run, HEADING_FONT_ZH, 30, bold=True, color=GREEN_DARK)

        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(18)
        p.paragraph_format.first_line_indent = Pt(0)
        run = p.add_run(subtitle)
        set_run_font(run, HEADING_FONT_ZH, 13, color=GREEN)
        add_paragraph_border(p, "bottom", color="B9A77D", size="8")

        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(16)
        p.paragraph_format.space_after = Pt(10)
        p.paragraph_format.first_line_indent = Pt(0)
        run = p.add_run("课程作业 · 真实数据 · 真实训练 · 实时推理")
        set_run_font(run, "Microsoft YaHei", 10, color=MUTED)

        # Spacer and cover information table.
        for _ in range(3):
            doc.add_paragraph()

        table = doc.add_table(rows=len(fields), cols=2)
        table.alignment = WD_TABLE_ALIGNMENT.LEFT
        table.autofit = False
        table.columns[0].width = Cm(3.2)
        table.columns[1].width = Cm(11.8)
        for row, (label, value) in zip(table.rows, fields):
            row.cells[0].width = Cm(3.2)
            row.cells[1].width = Cm(11.8)
            row.cells[0].text = ""
            row.cells[1].text = ""
            p0 = row.cells[0].paragraphs[0]
            p1 = row.cells[1].paragraphs[0]
            for paragraph in (p0, p1):
                paragraph.paragraph_format.first_line_indent = Pt(0)
                paragraph.paragraph_format.space_after = Pt(7)
            run0 = p0.add_run(label)
            set_run_font(run0, BODY_FONT_ZH, 10.5, color=MUTED)
            run1 = p1.add_run(value if value else "________________________________")
            set_run_font(run1, BODY_FONT_ZH, 10.5, bold=label in {"项目名称", "代码链接"}, color=INK)
            set_cell_shading(row.cells[0], "F5F1E6")
            set_cell_margins(row.cells[0], top=70, bottom=70, start=110, end=90)
            set_cell_margins(row.cells[1], top=70, bottom=70, start=90, end=90)
            prevent_row_split(row)
        set_table_borders(table, color="E6DFCF", size="2")

        doc.add_paragraph()
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.space_before = Pt(12)
        run = p.add_run(note)
        set_run_font(run, BODY_FONT_ZH, 9, color=MUTED)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        doc.add_page_break()

    def add_title(self, text: str, level: int = 1) -> None:
        self.document.add_heading(text, level=level)

    def add_body(self, text: str, bold_prefix: str | None = None, indent: bool = True) -> None:
        paragraph = self.document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        paragraph.paragraph_format.first_line_indent = Pt(21 if indent else 0)
        if bold_prefix and text.startswith(bold_prefix):
            run = paragraph.add_run(bold_prefix)
            set_run_font(run, BODY_FONT_ZH, 10.5, bold=True, color=INK)
            run = paragraph.add_run(text[len(bold_prefix):])
            set_run_font(run, BODY_FONT_ZH, 10.5, color=INK)
        else:
            run = paragraph.add_run(text)
            set_run_font(run, BODY_FONT_ZH, 10.5, color=INK)

    def add_bullet(self, text: str) -> None:
        paragraph = self.document.add_paragraph(style="List Bullet")
        paragraph.paragraph_format.first_line_indent = Pt(0)
        paragraph.paragraph_format.space_after = Pt(2)
        run = paragraph.add_run(text)
        set_run_font(run, BODY_FONT_ZH, 10.5, color=INK)

    def add_table(
        self,
        headers: Sequence[str],
        rows: Sequence[Sequence[str]],
        caption: str,
        widths: Sequence[float] | None = None,
        font_size: float = 8.8,
        alignments: Sequence[str] | None = None,
    ) -> None:
        self.table_no += 1
        cap = self.document.add_paragraph()
        cap.paragraph_format.first_line_indent = Pt(0)
        cap.paragraph_format.space_before = Pt(5)
        cap.paragraph_format.space_after = Pt(3)
        cap.paragraph_format.keep_with_next = True
        run = cap.add_run(f"表 {self.table_no}  {caption}")
        set_run_font(run, BODY_FONT_ZH, 9, bold=True, color=GREEN_DARK)

        table = self.document.add_table(rows=1 + len(rows), cols=len(headers))
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = True
        if widths:
            for index, width in enumerate(widths):
                table.columns[index].width = Cm(width)

        for column, header in enumerate(headers):
            cell = table.rows[0].cells[column]
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.first_line_indent = Pt(0)
            paragraph.paragraph_format.space_after = Pt(0)
            run = paragraph.add_run(str(header))
            set_run_font(run, HEADING_FONT_ZH, font_size, bold=True, color=WHITE)
            set_cell_shading(cell, "345A40")
            set_cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_repeat_table_header(table.rows[0])
        prevent_row_split(table.rows[0])

        for row_index, row_values in enumerate(rows):
            cells = table.rows[row_index + 1].cells
            prevent_row_split(table.rows[row_index + 1])
            for column, value in enumerate(row_values):
                cell = cells[column]
                cell.text = ""
                paragraph = cell.paragraphs[0]
                paragraph.paragraph_format.first_line_indent = Pt(0)
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.paragraph_format.line_spacing = 1.0
                alignment = "left"
                if alignments and column < len(alignments):
                    alignment = alignments[column]
                paragraph.alignment = {
                    "left": WD_ALIGN_PARAGRAPH.LEFT,
                    "center": WD_ALIGN_PARAGRAPH.CENTER,
                    "right": WD_ALIGN_PARAGRAPH.RIGHT,
                }[alignment]
                run = paragraph.add_run(str(value))
                set_run_font(run, BODY_FONT_ZH, font_size, color=INK)
                set_cell_margins(cell, top=50, bottom=50)
                if row_index % 2 == 1:
                    set_cell_shading(cell, "F7F4EA")
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_table_borders(table)
        spacer = self.document.add_paragraph()
        spacer.paragraph_format.space_before = Pt(0)
        spacer.paragraph_format.space_after = Pt(0)
        spacer.paragraph_format.first_line_indent = Pt(0)
        spacer.paragraph_format.line_spacing = 0.6

    def add_figure(self, image_path: Path | str, caption: str, width_cm: float = 15.5) -> None:
        self.figure_no += 1
        paragraph = self.document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.first_line_indent = Pt(0)
        paragraph.paragraph_format.space_before = Pt(5)
        paragraph.paragraph_format.space_after = Pt(2)
        paragraph.paragraph_format.keep_with_next = True
        run = paragraph.add_run()
        run.add_picture(str(image_path), width=Cm(width_cm))

        cap = self.document.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.first_line_indent = Pt(0)
        cap.paragraph_format.space_after = Pt(7)
        run = cap.add_run(f"图 {self.figure_no}  {caption}")
        set_run_font(run, BODY_FONT_ZH, 9, color=MUTED)

    def add_code(self, code: str, caption: str | None = None, font_size: float = 8.2) -> None:
        if caption:
            self.code_no += 1
            cap = self.document.add_paragraph()
            cap.paragraph_format.first_line_indent = Pt(0)
            cap.paragraph_format.space_before = Pt(4)
            cap.paragraph_format.space_after = Pt(2)
            cap.paragraph_format.keep_with_next = True
            run = cap.add_run(f"代码 {self.code_no}  {caption}")
            set_run_font(run, BODY_FONT_ZH, 9, bold=True, color=GREEN_DARK)
        paragraph = self.document.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Pt(0)
        paragraph.paragraph_format.left_indent = Cm(0.25)
        paragraph.paragraph_format.right_indent = Cm(0.1)
        paragraph.paragraph_format.space_before = Pt(2)
        paragraph.paragraph_format.space_after = Pt(6)
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.paragraph_format.keep_together = True
        add_paragraph_shading(paragraph, "F6F2E8")
        add_paragraph_border(paragraph, "left", color="B9C7A8", size="12")
        lines = code.rstrip().splitlines()
        for index, line in enumerate(lines):
            run = paragraph.add_run(line)
            set_run_font(run, CODE_FONT, font_size, color=INK)
            if index != len(lines) - 1:
                run.add_break()
        spacer = self.document.add_paragraph()
        spacer.paragraph_format.space_before = Pt(0)
        spacer.paragraph_format.space_after = Pt(0)
        spacer.paragraph_format.first_line_indent = Pt(0)
        spacer.paragraph_format.line_spacing = 0.5

    def add_small_label(self, text: str) -> None:
        p = self.document.add_paragraph()
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(text)
        set_run_font(run, BODY_FONT_ZH, 9, color=MUTED, italic=True)

    def save(self, path: Path | str) -> None:
        self.document.save(str(path))
