from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt


@dataclass(frozen=True)
class DocxText:
    paragraphs: list[str]

    @property
    def text(self) -> str:
        return "\n".join(self.paragraphs)


def read_docx_text(path: str | Path) -> DocxText:
    doc = Document(str(path))
    paragraphs: list[str] = []
    for p in doc.paragraphs:
        t = (p.text or "").strip()
        if t:
            paragraphs.append(t)
    return DocxText(paragraphs=paragraphs)


def write_docx_paragraphs(
    path: str | Path,
    paragraphs: Iterable[str],
    font_name: str = "宋体",
    font_size_pt: int = 12,
) -> None:
    out = Document()

    normal = out.styles["Normal"]
    normal.font.name = font_name
    normal.font.size = Pt(font_size_pt)
    normal_rpr = normal._element.get_or_add_rPr()
    normal_rfonts = normal_rpr.get_or_add_rFonts()
    normal_rfonts.set(qn("w:ascii"), font_name)
    normal_rfonts.set(qn("w:hAnsi"), font_name)
    normal_rfonts.set(qn("w:eastAsia"), font_name)

    items = [str(p).strip() for p in paragraphs if p is not None and str(p).strip()]

    def _is_module_heading(text: str) -> bool:
        t = (text or "").strip()
        return "模块" in t and (t.startswith("【") or t.endswith("模块"))

    def _is_structural_heading(text: str) -> bool:
        t = (text or "").strip()
        if not t:
            return False
        if t in {"病例", "导入案例与思考", "知识拓展", "推荐阅读文献", "【推荐阅读文献】"}:
            return True
        if t.startswith("【"):
            return True
        if re.match(r"^[一二三四五六七八九十]+、", t):
            return True
        if re.match(r"^（[一二三四五六七八九十]+）", t):
            return True
        return False

    for idx, p in enumerate(items):
        if p is None:
            continue
        para = out.add_paragraph()
        para.style = normal
        para.paragraph_format.line_spacing = 1.35
        para.paragraph_format.space_after = Pt(6)

        run = para.add_run(p)
        run.font.name = font_name
        run.font.size = Pt(font_size_pt)
        rpr = run._element.get_or_add_rPr()
        rfonts = rpr.get_or_add_rFonts()
        rfonts.set(qn("w:ascii"), font_name)
        rfonts.set(qn("w:hAnsi"), font_name)
        rfonts.set(qn("w:eastAsia"), font_name)

        if idx == 0:
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            para.paragraph_format.space_after = Pt(12)
            run.font.size = Pt(font_size_pt + 4)
            run.bold = True
            continue

        if p == "病例":
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            para.paragraph_format.space_after = Pt(10)
            run.bold = True
            continue

        if _is_module_heading(p):
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            para.paragraph_format.space_before = Pt(14)
            para.paragraph_format.space_after = Pt(8)
            run.font.size = Pt(font_size_pt + 2)
            run.bold = True
            continue

        if _is_structural_heading(p):
            para.alignment = WD_ALIGN_PARAGRAPH.LEFT
            para.paragraph_format.first_line_indent = Pt(0)
            para.paragraph_format.space_before = Pt(10)
            para.paragraph_format.space_after = Pt(4)
            run.bold = True
            continue

        para.paragraph_format.first_line_indent = Pt(font_size_pt * 2)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.save(str(path))


SECTION_HEADINGS = [
    "现病史",
    "既往史",
    "个人史",
    "婚育史",
    "家族史",
    "体格检查",
    "辅助检查",
    "初步诊断",
    "诊疗过程",
    "健康宣教",
]


def normalize_case_paragraphs(paragraphs: list[str]) -> list[str]:
    title_like = paragraphs[0] if paragraphs else ""
    p = [x.strip() for x in paragraphs if x and x.strip()]
    if not p:
        return []

    if p and p[0] == title_like and len(p) >= 2 and p[1] in ("病例基础信息", "病例基本信息"):
        p = p[2:]
    elif p and p[0] in ("病例基础信息", "病例基本信息"):
        p = p[1:]

    merged: list[str] = []
    i = 0
    headings = set(SECTION_HEADINGS)
    while i < len(p):
        cur = p[i]
        nxt = p[i + 1] if i + 1 < len(p) else None
        if cur in headings and nxt and nxt not in headings and not nxt.startswith(("一、", "二、", "三、", "四、")):
            merged.append(f"{cur}：{nxt}")
            i += 2
            continue
        merged.append(cur)
        i += 1
    return merged


def split_by_section_marker(paragraphs: list[str], marker: str) -> tuple[list[str], list[str]]:
    for i, p in enumerate(paragraphs):
        if p.strip() == marker:
            return paragraphs[:i], paragraphs[i:]
    return paragraphs, []
