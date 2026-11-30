#!/usr/bin/env python3
"""Build SBi-FAGAT V2 Editorial Keynote Deck (10 Core + 4 Appendix) under ppt-pro rules.

- Editorial Ivory (#F4F0E8) + Deep Obsidian (#0F1110) + Vermilion (#B8292F)
- Zero AI-Slop (no rounded card grids, no pill badges, no boxed bullet frames, no default Office shadows)
- Verified Windows Vietnamese fonts: Cambria, Bahnschrift (KPI/ASCII only), Segoe UI, Consolas
- Real PowerPoint COM Morph (!!spine + Off-Canvas Ghosting) + SmoothEnd staggered animations
"""
from __future__ import annotations

import shutil
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

SLIDES_DIR = Path(__file__).resolve().parent
ASSETS = SLIDES_DIR / "assets"
PREVIEW_DIR = SLIDES_DIR / "preview_png"
OUT_PPTX = SLIDES_DIR / "SBi_FAGAT_ThuyetTrinh_10p.pptx"
OUT_PDF = SLIDES_DIR / "SBi_FAGAT_ThuyetTrinh_10p.pdf"

SLIDE_W = Inches(13.333333)
SLIDE_H = Inches(7.5)

# Verified Windows Vietnamese fonts
FONT_SERIF = "Cambria"        # 0 missing VN glyphs
FONT_KPI = "Bahnschrift"      # KPI numerals & uppercase ASCII tags only (lacks lowercase ỷ)
FONT_UI = "Segoe UI"          # 0 missing VN glyphs
FONT_MONO = "Consolas"        # 0 missing VN glyphs

# Editorial Keynote Palette
C_IVORY = RGBColor(0xF4, 0xF0, 0xE8)
C_OBSIDIAN = RGBColor(0x0F, 0x11, 0x10)
C_VERMILION = RGBColor(0xB8, 0x29, 0x2F)
C_CORAL = RGBColor(0xE0, 0x5A, 0x5F)
C_NAVY = RGBColor(0x1E, 0x34, 0x4B)
C_TEAL = RGBColor(0x1D, 0x63, 0x60)
C_TEAL_LT = RGBColor(0x49, 0xB6, 0xA8)
C_AMBER = RGBColor(0xB5, 0x65, 0x1D)
C_AMBER_LT = RGBColor(0xE3, 0x9B, 0x4D)
C_INK = RGBColor(0x18, 0x17, 0x15)
C_MUTED = RGBColor(0x58, 0x54, 0x4D)
C_HAIR_LT = RGBColor(0xD6, 0xCF, 0xC2)
C_HAIR_DK = RGBColor(0x2B, 0x30, 0x2F)
C_PAPER_TX = RGBColor(0xF4, 0xF0, 0xE8)
C_SLATE_DK = RGBColor(0xA4, 0xAE, 0xB8)
C_TINT_ALT = RGBColor(0xEC, 0xE6, 0xDA)
C_TINT_HDR = RGBColor(0xE3, 0xDC, 0xCE)
C_TINT_HI = RGBColor(0xF7, 0xE6, 0xE4)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def strip_shadow(shape) -> None:
    spPr = shape._element.spPr
    for child in list(spPr):
        if child.tag.endswith("effectLst") or child.tag.endswith("effectDag"):
            spPr.remove(child)
    etree.SubElement(spPr, qn("a:effectLst"))


def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x: float, y: float, w: float, h: float, fill: RGBColor,
             line_color: RGBColor | None = None, line_pt: float = 0.75, name: str | None = None):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        shp.name = name
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line_color is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    strip_shadow(shp)
    return shp


def add_rule(slide, x: float, y: float, w: float, h: float, color: RGBColor, name: str | None = None):
    return add_rect(slide, x, y, w, h, color, line_color=None, name=name)


def add_textbox(slide, x: float, y: float, w: float, h: float, text: str = "",
                font: str = FONT_UI, size: float = 12.0, color: RGBColor = C_INK,
                bold: bool = False, align: PP_ALIGN = PP_ALIGN.LEFT,
                line_spacing: float = 1.16, name: str | None = None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    if text:
        for i, line in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            p.line_spacing = line_spacing
            r = p.add_run()
            r.text = line
            r.font.name = font
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.color.rgb = color
    strip_shadow(tb)
    return tb


def add_runs(tf, runs: list[tuple[str, str, float, RGBColor, bool]],
             first_para: bool = False, space_after: float = 5.0,
             line_spacing: float = 1.16, align: PP_ALIGN = PP_ALIGN.LEFT) -> None:
    p = tf.paragraphs[0] if first_para else tf.add_paragraph()
    p.alignment = align
    p.space_after = Pt(space_after)
    p.line_spacing = line_spacing
    for txt, fnt, sz, col, bld in runs:
        r = p.add_run()
        r.text = txt
        r.font.name = fnt
        r.font.size = Pt(sz)
        r.font.color.rgb = col
        r.font.bold = bld


def add_picture_fit(slide, path: Path, x: float, y: float, max_w: float, max_h: float, name: str | None = None):
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    fw, fh = iw * scale, ih * scale
    px = x + (max_w - fw) / 2.0
    py = y + (max_h - fh) / 2.0
    pic = slide.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(fw), Inches(fh))
    if name:
        pic.name = name
    strip_shadow(pic)
    return pic


def set_cell_border(cell, edge: str, color_hex: str, pt: float = 0.75) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tag = f"a:ln{edge}"
    for old in tcPr.findall(qn(tag)):
        tcPr.remove(old)
    ln = etree.SubElement(tcPr, qn(tag), w=str(int(pt * 12700)), cap="flat", cmpd="sng", algn="ctr")
    sf = etree.SubElement(ln, qn("a:solidFill"))
    etree.SubElement(sf, qn("a:srgbClr"), val=color_hex)


def clear_cell_borders(cell) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for edge in ("L", "R", "T", "B"):
        for old in tcPr.findall(qn(f"a:ln{edge}")):
            tcPr.remove(old)
        ln = etree.SubElement(tcPr, qn(f"a:ln{edge}"), w="0")
        etree.SubElement(ln, qn("a:noFill"))


def style_booktabs_cell(cell, text: str, bg: RGBColor | None, fg: RGBColor,
                        font: str = FONT_UI, size: float = 10.5, bold: bool = False,
                        align: PP_ALIGN = PP_ALIGN.LEFT, is_header: bool = False, is_last: bool = False) -> None:
    clear_cell_borders(cell)
    if bg is None:
        cell.fill.background()
    else:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.08)
    cell.margin_right = Inches(0.08)
    cell.margin_top = Inches(0.03)
    cell.margin_bottom = Inches(0.03)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = font
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = fg
    if is_header:
        set_cell_border(cell, "T", "181715", 1.2)
        set_cell_border(cell, "B", "181715", 1.0)
    elif is_last:
        set_cell_border(cell, "B", "181715", 1.1)
    else:
        set_cell_border(cell, "B", "D6CFC2", 0.5)


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def add_chrome(slide, page_no: int, kicker: str, headline: str, dark: bool = False,
               spine_mode: str = "top", is_appendix: bool = False) -> None:
    """Editorial canvas chrome with shared !!spine Morph actor."""
    set_bg(slide, C_OBSIDIAN if dark else C_IVORY)
    c_kick = C_CORAL if dark else (C_AMBER if is_appendix else C_VERMILION)
    c_head = C_PAPER_TX if dark else C_INK
    c_hair = C_HAIR_DK if dark else C_HAIR_LT
    c_foot = C_SLATE_DK if dark else C_MUTED

    if spine_mode == "top":
        add_rule(slide, 0.70, 0.42, 0.46, 0.035, c_kick, name="!!spine")
    add_textbox(slide, 1.24 if spine_mode == "top" else 0.70, 0.34, 10.6, 0.24,
                kicker.upper(), font=FONT_MONO, size=9.2, color=c_kick, bold=True)
    add_textbox(slide, 0.70, 0.62, 11.93, 0.48, headline, font=FONT_SERIF, size=22.0,
                color=c_head, bold=True, name="anim_float_head")
    add_rule(slide, 0.70, 1.15, 11.93, 0.012, c_hair)

    # Editorial footer
    add_rule(slide, 0.70, 7.00, 11.93, 0.010, c_hair)
    left_f = "Nhóm 11 · SIC-AI-N05 · Phụ lục Phản biện (Dùng khi Hội đồng hỏi sâu)" if is_appendix else "Nhóm 11 · SIC-AI-N05 · SBi-FAGAT V2 & Mạng Xã hội Có dấu"
    right_f = f"PHỤ LỤC · {page_no:02d} / 14" if is_appendix else f"{page_no:02d} / 10"
    add_textbox(slide, 0.70, 7.06, 9.0, 0.26, left_f, font=FONT_UI, size=9.2, color=c_foot)
    add_textbox(slide, 10.4, 7.06, 2.23, 0.26, right_f, font=FONT_MONO, size=9.2,
                color=c_kick if is_appendix else c_foot, bold=is_appendix, align=PP_ALIGN.RIGHT)


def build_deck() -> Path:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1 (OBSIDIAN COVER): SBi-FAGAT V2 & 3 Big KPIs
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_OBSIDIAN)
    add_rule(s1, 0.68, 0.68, 0.06, 6.12, C_VERMILION, name="!!spine")
    add_textbox(s1, 1.04, 0.72, 11.5, 0.28,
                "SAMSUNG INNOVATION CAMPUS  ·  LỚP SIC-AI-N05  ·  ĐỒ ÁN CAPSTONE V2",
                font=FONT_MONO, size=10.0, color=C_CORAL, bold=True)
    add_rule(s1, 1.04, 1.08, 11.56, 0.012, C_HAIR_DK)

    add_textbox(s1, 1.04, 1.45, 11.5, 2.05,
                "Dự báo Chia rẽ Quan điểm &\nLan truyền Thông tin\ntrên Mạng Xã hội (V2)",
                font=FONT_SERIF, size=38.0, color=C_PAPER_TX, bold=True, line_spacing=1.14, name="anim_float_title")
    add_textbox(s1, 1.04, 3.68, 11.2, 0.68,
                "Đọc hiểu bình luận bằng Qwen2.5-3B + Mạng đồ thị 2 tầng · Đánh giá 1 bài viết 7 lớp · Quét siêu chuỗi 10,000 bình luận.",
                font=FONT_UI, size=14.0, color=C_SLATE_DK, line_spacing=1.22, name="anim_fade_sub")

    # Morph ghost anchor off-canvas for Slide 2 big number
    add_textbox(s1, -7.0, 1.48, 3.6, 1.1, "2.2%", font=FONT_KPI, size=58.0, color=C_VERMILION, bold=True, name="!!ghost_big_num")

    kpis_1 = [
        ("4,564", "Bài thảo luận thật (VN & Quốc tế)", 1.04),
        ("96.7%", "Hai người chấm khớp mức chia rẽ", 4.95),
        ("39.05 s", "Quét siêu chuỗi 10,000 bình luận", 8.86),
    ]
    for idx, (num, lbl, kx) in enumerate(kpis_1):
        if idx > 0:
            add_rule(s1, kx - 0.25, 4.78, 0.012, 1.15, C_HAIR_DK)
        nm_actor = "!!ghost_cover_kpi" if idx == 0 else f"anim_float_kpi{idx}"
        add_textbox(s1, kx, 4.75, 3.6, 0.72, num, font=FONT_KPI, size=38.0, color=C_PAPER_TX, bold=True, name=nm_actor)
        add_textbox(s1, kx, 5.48, 3.6, 0.48, lbl, font=FONT_UI, size=11.0, color=C_SLATE_DK)

    add_rule(s1, 1.04, 6.32, 11.56, 0.012, C_HAIR_DK)
    add_textbox(s1, 1.04, 6.46, 7.8, 0.32,
                "Nhóm 11: Vũ Hiếu Kiên (DTC245200244) · Vũ Ngọc Anh Thuyên (DTC245200428)",
                font=FONT_UI, size=11.5, color=C_PAPER_TX, bold=True)
    add_textbox(s1, 8.9, 6.46, 3.7, 0.32, "GVHD: TS. Trần Quang Quý  ·  01 / 10",
                font=FONT_UI, size=11.5, color=C_SLATE_DK, align=PP_ALIGN.RIGHT)
    set_notes(s1, "Slide 1: Mở đầu 35s. Nêu thẳng đề tài, 2 tầng kiến trúc V2, đánh giá 1 bài 7 lớp và quét 10,000 bình luận.")

    # =========================================================================
    # SLIDE 2 (IVORY SPLIT BIG-NUMBER): Problem, V2 Data, Neutral Bridge & IAA
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_chrome(s2, 2, "1 · Bài toán, Dữ liệu V2 & Kiểm toán 2 Người",
               "20 bình luận đầu chưa lộ kết cục; chia tập chặt & kiểm toán độc lập")

    # Ghost from Slide 1 exits downward cleanly
    add_textbox(s2, 1.04, 8.4, 3.6, 0.72, "4,564", font=FONT_KPI, size=38.0, color=C_PAPER_TX, bold=True, name="!!ghost_cover_kpi")

    # Left hero number
    add_textbox(s2, 0.70, 1.48, 4.4, 1.05, "2.2%", font=FONT_KPI, size=58.0, color=C_VERMILION, bold=True, name="!!ghost_big_num")
    add_textbox(s2, 0.70, 2.52, 4.4, 0.64,
                "Tương quan thô nếu chỉ sao chép 20 bình luận đầu để đoán cả bài trên Reddit VN (chép thô đoán lệch hoàn toàn).",
                font=FONT_UI, size=11.8, color=C_MUTED, line_spacing=1.22)
    add_rule(s2, 0.70, 3.30, 4.4, 0.012, C_HAIR_LT)

    tb_2l = add_textbox(s2, 0.70, 3.45, 4.45, 3.35, name="anim_fade_2l")
    tf_2l = tb_2l.text_frame
    pts_2 = [
        ("1 · Chỉ nhìn 20 câu đầu:", "Khóa cứng dữ liệu 20 bình luận đầu (VN) và chia theo chủ đề để không lộ kết quả tương lai.", C_NAVY),
        ("2 · Cầu nối bình luận đã xóa:", "Trên chuỗi tranh luận sâu, 99.8% đường tắt qua nút bị xóa dễ đảo phe — giữ làm cầu nối trung tính.", C_VERMILION),
        ("3 · Hai người chấm mù:", "30 bài VN đạt 96.7% khớp mức chia rẽ (chỉ số 0.728); 120 cặp đạt đồng thuận 0.462 (lập trường), 0.710 (công kích).", C_TEAL),
    ]
    for i, (h, b, col) in enumerate(pts_2):
        add_runs(tf_2l, [(h + "\n", FONT_UI, 11.8, col, True), (b, FONT_UI, 10.8, C_MUTED, False)],
                 first_para=(i == 0), space_after=8, line_spacing=1.18)

    # Right Booktabs Data Table (V1 + V2 extensions)
    add_textbox(s2, 5.45, 1.42, 7.18, 0.24, "QUY MÔ DỮ LIỆU CHÍNH THỨC & MỞ RỘNG V2", font=FONT_MONO, size=9.6, color=C_NAVY, bold=True)
    tbl_s2 = s2.shapes.add_table(7, 3, Inches(5.45), Inches(1.74), Inches(7.18), Inches(4.85)).table
    for ci, cw in enumerate([2.58, 2.25, 2.35]):
        tbl_s2.columns[ci].width = Inches(cw)
    rows_s2 = [
        ("Tiêu chí dữ liệu", "VN (Reddit + mở rộng)", "EN (PHEME + tranh luận sâu)"),
        ("Cửa sổ sớm / điều kiện lọc", "20 BL đầu / ≥ 25 BL", "10 BL đầu / ≥ 15 BL (PHEME)"),
        ("Số chuỗi đạt chuẩn", "1,500 + 200 (mới)", "2,664 + 200 (tranh luận sâu)"),
        ("Số bình luận / Cạnh (chính)", "87,820 / 86,320", "101,342 / 94,917"),
        ("Chia tập (Train/Val/Test)", "1,050 / 225 / 225", "1,786 / 544 / 334"),
        ("Thời gian sống & Độ sâu", "44 BL / 95.2 giờ", "20 BL / 5.1h (11.0 tầng)"),
        ("Chép thô & Kiểm toán 2 người", "r = 0.022 · Khớp 0.728", "r = 0.331 · RumourEval"),
    ]
    for ri, row in enumerate(rows_s2):
        is_hdr = ri == 0
        bg = C_TINT_HDR if is_hdr else (C_TINT_HI if ri == 6 else (C_TINT_ALT if ri % 2 == 1 else C_IVORY))
        for ci, val in enumerate(row):
            fg = C_VERMILION if (ri == 6 and ci == 1) else C_INK
            style_booktabs_cell(
                tbl_s2.cell(ri, ci), val, bg=bg, fg=fg,
                font=FONT_UI if (ci == 0 or is_hdr) else FONT_MONO,
                size=10.6 if ri > 0 else 11.0,
                bold=(is_hdr or ri == 6 and ci > 0),
                align=PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER,
                is_header=is_hdr, is_last=(ri == 6),
            )
    set_notes(s2, "Slide 2: Giải thích nhanh r=0.022 ở K=20, vì sao cần Neutral Bridge trên en_debate (99.8%) và kết quả 2 người chấm QWK 0.7283.")

    # =========================================================================
    # SLIDE 3 (IVORY FULL-WIDTH DIAGRAM): V2 4-Stage Pipeline & Dual-Channel
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_chrome(s3, 3, "2 · Kiến trúc Hai tầng & Tách câu chửi bậy",
               "Tách khâu đọc chữ, giữ 2 phe bằng van đổi dấu và phân định đóng góp")

    add_textbox(s3, -6.5, 1.48, 4.4, 1.05, "2.2%", font=FONT_KPI, size=58.0, color=C_VERMILION, bold=True, name="!!ghost_big_num")
    add_picture_fit(s3, ASSETS / "fig_s3_architecture_v2.png", 0.65, 1.24, 12.03, 4.55, name="!!ghost_arch_hero")

    add_rule(s3, 0.70, 5.88, 11.93, 0.012, C_HAIR_LT)
    add_rule(s3, 6.66, 5.98, 0.012, 0.90, C_HAIR_LT)
    add_textbox(s3, 0.70, 5.96, 5.75, 0.92,
                "PHẦN KẾ THỪA (CÔNG CỤ NỀN)\nCác bộ đọc ngôn ngữ mở (ViSoBERT, mDeBERTa, Qwen2.5), nguyên lý truyền tin 2 chiều trên đồ thị, lọc tần số, ước lượng tự tin & hiệu chỉnh mẫu.",
                font=FONT_UI, size=10.8, color=C_MUTED, line_spacing=1.18)
    add_textbox(s3, 6.86, 5.96, 5.77, 0.92,
                "PHẦN NHÓM 11 TỰ THIẾT KẾ\nNối ngữ cảnh bài gốc vào câu trả lời, tách đầu bắt chửi bậy không lây từ cha, hai van tách lập trường–sức nóng, cầu nối nút xóa & nối 2 tầng.",
                font=FONT_UI, size=10.8, color=C_INK, bold=False, line_spacing=1.18)
    set_notes(s3, "Slide 3: Nhấn 2 điểm chính: câu chửi ở bình luận cha không lây sang con, và SBi-FAGAT dùng 2 van tách biệt để không bị nhòe 2 phe.")

    # =========================================================================
    # SLIDE 4 (IVORY BENCHMARK TABLE 1): Bộ đọc lập trường V1 -> V2
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_chrome(s4, 4, "3 · Bảng Benchmark 1: Nâng cấp Bộ đọc Lập trường (V1 → V2)",
               "Vì sao bỏ bộ đọc cũ sang Qwen2.5-3B chấm 1 lượt [A,B,C]")

    # Ghost arch hero exits right smoothly
    add_picture_fit(s4, ASSETS / "fig_s3_architecture_v2.png", 14.5, 1.24, 12.03, 4.55, name="!!ghost_arch_hero")

    add_textbox(s4, 0.70, 1.26, 11.93, 0.24, "ĐỐI CHIẾU HIỆU NĂNG BỘ ĐỌC LẬP TRƯỜNG TRÊN TẬP KIỂM ĐỊNH ĐỘC LẬP", font=FONT_MONO, size=9.4, color=C_NAVY, bold=True)
    tbl_s4 = s4.shapes.add_table(6, 5, Inches(0.70), Inches(1.56), Inches(11.93), Inches(2.96)).table
    for ci, cw in enumerate([3.05, 2.20, 2.25, 2.38, 2.05]):
        tbl_s4.columns[ci].width = Inches(cw)
    rows_s4 = [
        ("Bộ đọc lập trường", "Khớp từng cặp câu", "Khớp cả bài (30 cây)", "Lỗi lật câu chửi bậy", "Kết luận kiểm định"),
        ("Bộ đọc cũ V1 (NLI)", "0.100 (120 cặp)", "0.028 (30 bài)", "57.1% (4/7 tập 140)", "Lỗi nặng"),
        ("mDeBERTa 6k (mô hình nhỏ)", "0.135 (120 cặp)", "−0.033 (30 bài)", "100% (6/6 Test120)", "Không đạt"),
        ("Qwen2.5-3B VN (V2)", "0.364 (120 cặp)", "0.350 (30 bài)", "16.7% (1/6 Test120)", "Vượt mốc bài · Dừng 0.40"),
        ("Qwen2.5-3B EN (V2)", "0.325 (1,675 cặp)", "Đúng 86.5%", "—", "ĐẠT CHUẨN EN"),
        ("2 Người chấm độc lập", "0.462 (120 cặp)", "0.765 (30 bài)", "—", "Chuẩn đối chiếu người"),
    ]
    for ri, row in enumerate(rows_s4):
        is_hdr = ri == 0
        is_hi = ri in (3, 4)
        bg = C_TINT_HDR if is_hdr else (C_TINT_HI if is_hi else (C_TINT_ALT if ri % 2 == 1 else C_IVORY))
        for ci, val in enumerate(row):
            fg = C_VERMILION if (ri == 2 and ci in (2, 3, 4)) else (C_TEAL if (is_hi and ci in (2, 3, 4)) else C_INK)
            style_booktabs_cell(
                tbl_s4.cell(ri, ci), val, bg=bg, fg=fg,
                font=FONT_UI if (ci in (0, 4) or is_hdr) else FONT_MONO,
                size=10.8 if ri > 0 else 11.2,
                bold=(is_hdr or is_hi and ci in (0, 2, 3, 4)),
                align=PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER,
                is_header=is_hdr, is_last=(ri == 5),
            )

    add_rule(s4, 0.70, 4.72, 11.93, 0.012, C_HAIR_LT)
    add_rule(s4, 6.66, 4.86, 0.014, 1.92, C_HAIR_LT)

    add_rule(s4, 0.70, 4.86, 5.75, 0.032, C_TEAL)
    tb_4m = add_textbox(s4, 0.70, 4.98, 5.75, 1.82, name="anim_float_4m")
    tf_4m = tb_4m.text_frame
    add_runs(tf_4m, [("[ĐÃ ĐO THẬT · VÌ SAO PHẢI ĐỔI SANG QWEN2.5-3B]", FONT_MONO, 9.4, C_TEAL, True)], first_para=True, space_after=6)
    add_runs(tf_4m, [("• Mô hình nhỏ hễ thấy chửi thề là đoán nhầm Phản đối (lật 6/6 câu Test120).", FONT_UI, 11.2, C_INK, False)], space_after=5)
    add_runs(tf_4m, [("• Qwen2.5-3B phân biệt rõ 'ai chửi ai': cứu 5/6 ca Test120, đạt chuẩn Quốc tế (86.5%) và vượt mốc bài VN (0.350 > 0.25).", FONT_UI, 11.2, C_MUTED, False)], space_after=0)

    add_rule(s4, 6.88, 4.86, 5.75, 0.032, C_AMBER)
    tb_4p = add_textbox(s4, 6.88, 4.98, 5.75, 1.82, name="anim_float_4p")
    tf_4p = tb_4p.text_frame
    add_runs(tf_4p, [("[BƯỚC TIẾP THEO · DỰ KIẾN V2]", FONT_MONO, 9.4, C_AMBER, True)], first_para=True, space_after=6)
    add_runs(tf_4p, [("1. Vượt nốt +0.036 ngưỡng cặp (dừng kỷ luật ở 0.364): ", FONT_UI, 11.0, C_INK, True), ("hòa giải ca người chấm lệch hoặc nâng bản 7B.", FONT_UI, 11.0, C_MUTED, False)], space_after=5)
    add_runs(tf_4p, [("2. Chấm toàn tập + hiệu chỉnh độc lập + huấn luyện lại: ", FONT_UI, 11.0, C_INK, True), ("giữ an toàn bộ chỉnh 1.91 GB chờ chạy bước cuối.", FONT_UI, 11.0, C_MUTED, False)], space_after=0)
    set_notes(s4, "Slide 4: Bảng Benchmark 1 so thẳng Bộ đọc cũ V1, mDeBERTa 6k (thất bại), Qwen2.5-3B và 2 người chấm thật.")

    # =========================================================================
    # SLIDE 5 (IVORY BENCHMARK TABLE 2): So sánh Mô hình Chính Tầng 1 & Tầng 2
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_chrome(s5, 5, "3 · Bảng Benchmark 2: So sánh Các Mô hình Chính",
               "SBi-FAGAT dẫn 3/3 cảnh báo sớm & tin đồn Quốc tế; xóa phản đối giảm 15.8%")

    add_textbox(s5, -7.0, 1.50, 3.8, 1.0, "−30.8%", font=FONT_KPI, size=56.0, color=C_TEAL_LT, bold=True, name="!!ghost_nll_kpi")
    add_textbox(s5, 0.70, 1.24, 11.93, 0.24, "ĐỐI CHUẨN MÔ HÌNH TRÊN CÙNG TẬP CHỐNG RÒ RỈ (TRUNG BÌNH 5 LẦN CHẠY)", font=FONT_MONO, size=9.4, color=C_NAVY, bold=True)
    tbl_s5 = s5.shapes.add_table(8, 6, Inches(0.70), Inches(1.52), Inches(11.93), Inches(3.66)).table
    for ci, cw in enumerate([2.85, 1.72, 1.72, 1.92, 1.72, 2.00]):
        tbl_s5.columns[ci].width = Inches(cw)
    rows_s5 = [
        ("Mô hình", "Đoán quy mô VN", "Đoán chia rẽ VN", "Cảnh báo sớm 20 câu", "Tin đồn Quốc tế", "Đoán đối đầu (Người mới)"),
        ("Chép 20 câu đầu", "−0.023", "−3.199", "0.244", "46.4%", "—"),
        ("Hồi quy Ridge", "0.312", "0.056", "0.361", "56.3%", "—"),
        ("Cây LightGBM", "0.298", "0.010", "—", "57.8%", "—"),
        ("CasFlow / SDGNN", "0.290", "0.050", "—", "55.9%", "0.576"),
        ("Friedkin–Johnsen", "0.300", "0.083", "—", "57.7%", "—"),
        ("SBi-FAGAT (Nhóm 11)", "0.309", "0.076", "0.393", "63.4%", "0.576"),
        ("CausalTGN (Tầng 2 V2)", "—", "—", "—", "—", "0.588"),
    ]
    for ri, row in enumerate(rows_s5):
        is_hdr = ri == 0
        is_our = ri >= 6
        bg = C_TINT_HDR if is_hdr else (C_TINT_HI if is_our else (C_TINT_ALT if ri % 2 == 1 else C_IVORY))
        for ci, val in enumerate(row):
            fg = C_VERMILION if (is_our and ci in (0, 3, 4, 5)) else C_INK
            style_booktabs_cell(
                tbl_s5.cell(ri, ci), val, bg=bg, fg=fg,
                font=FONT_UI if (ci == 0 or is_hdr) else FONT_MONO,
                size=10.8 if ri > 0 else 11.0,
                bold=(is_hdr or is_our or (ri == 2 and ci == 1) or (ri == 5 and ci == 2)),
                align=PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER,
                is_header=is_hdr, is_last=(ri == 7),
            )

    add_rule(s5, 0.70, 5.36, 11.93, 0.012, C_HAIR_LT)
    cols_5 = [
        ("1 · ĐIỂM MẠNH THẬT", "Dẫn 3/3 bài toán cảnh báo sớm (0.393 / 0.677 / 0.391), #1 tin đồn Quốc tế (63.4%), CausalTGN dẫn người dùng mới (0.588).", C_VERMILION, 0.70),
        ("2 · THỪA NHẬN THẲNG", "Trên bài quá ngắn ≤21 câu hay lệch thời gian, mô hình bảng Ridge vẫn rất mạnh (0.312). Bảng đầy đủ 17+11 mô hình ở Phụ lục B.", C_NAVY, 4.78),
        ("3 · CHỨNG MINH CƠ CHẾ", "Thử xóa dấu phản đối làm độ chia rẽ giảm 15.8% (van chạy đúng) — thay nhãn sạch V2 sẽ giải quyết điểm nghẽn cuối.", C_TEAL, 8.86),
    ]
    for i, (ct, cb, col, cx) in enumerate(cols_5):
        if i > 0:
            add_rule(s5, cx - 0.18, 5.48, 0.012, 1.32, C_HAIR_LT)
        add_textbox(s5, cx, 5.46, 3.72, 0.24, ct, font=FONT_MONO, size=9.4, color=col, bold=True)
        add_textbox(s5, cx, 5.74, 3.72, 1.12, cb, font=FONT_UI, size=10.8, color=C_MUTED, line_spacing=1.18)
    set_notes(s5, "Slide 5: Bảng Benchmark 2 rõ ràng đặt ngay trước mắt Hội đồng để đối chứng công bằng với Ridge, LightGBM, CasFlow, Friedkin-Johnsen.")

    # =========================================================================
    # SLIDE 6 (OBSIDIAN DARK SPOTLIGHT): β-NLL Selective Abstention
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_chrome(s6, 6, "3 · Tự nhận 'Ca khó' để Nhường Người duyệt [ĐÃ ĐO THẬT]",
               "Từ chối 30% ca mơ hồ nhất giảm 30.8% sai số quy mô & 13.5% sai số chia rẽ",
               dark=True, spine_mode="split")
    add_rule(s6, 4.82, 1.36, 0.032, 5.38, C_CORAL, name="!!spine")

    add_textbox(s6, 0.70, 1.48, 3.85, 0.95, "−30.8%", font=FONT_KPI, size=56.0, color=C_TEAL_LT, bold=True, name="!!ghost_nll_kpi")
    add_textbox(s6, 0.70, 2.40, 3.88, 0.78,
                "Giảm sai số dự báo quy mô VN khi chỉ giữ 70% ca tự tin (PHEME giảm −26.6%; khoảng tin cậy phủ chuẩn 89.3%–94.4%).",
                font=FONT_UI, size=11.0, color=C_SLATE_DK, line_spacing=1.18)

    add_rule(s6, 0.70, 3.30, 3.85, 0.012, C_HAIR_DK)
    add_textbox(s6, 0.70, 3.45, 3.85, 0.95, "−13.5%", font=FONT_KPI, size=56.0, color=C_CORAL, bold=True, name="anim_float_6b")
    add_textbox(s6, 0.70, 4.38, 3.88, 0.78,
                "Giảm sai số chia rẽ VN sau khi mở rộng biên độ tự tin khớp dữ liệu thật (chi tiết công thức ở Phụ lục A).",
                font=FONT_UI, size=11.0, color=C_SLATE_DK, line_spacing=1.18)

    add_rule(s6, 0.70, 5.28, 3.85, 0.012, C_HAIR_DK)
    add_textbox(s6, 0.70, 5.40, 3.92, 1.40,
                "Giới hạn trung thực trên tin nóng PHEME K=10: độ khớp xếp hạng tin nóng chỉ đạt 0.021 (dù sai số đuôi vẫn giảm −14.3%), và điểm phân cực giảm nhẹ (0.076 → 0.046) — lý do giữ con người duyệt các ca cờ khó.",
                font=FONT_UI, size=10.2, color=C_SLATE_DK, line_spacing=1.18)

    add_picture_fit(s6, ASSETS / "fig_s6_beta_nll_obsidian.png", 5.06, 1.32, 7.56, 5.42, name="anim_fade_6c")
    set_notes(s6, "Slide 6: Nhấn ý nghĩa triển khai thực tế: AI không đoán bừa mọi bài, mà biết tự nhận ca khó để chuyển người duyệt.")

    # =========================================================================
    # SLIDE 7 (IVORY SPLIT): Tier 2 Macro Signed Network & CausalTGN-Link
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_chrome(s7, 7, "4 · Tầng 2: Bản đồ Cộng đồng & Dự báo Đối đầu",
               "VN là diễn đàn đa phe mở (94.1% cân bằng yếu); CausalTGN dẫn người dùng mới")

    add_textbox(s7, -7.0, 1.48, 3.85, 0.95, "−30.8%", font=FONT_KPI, size=56.0, color=C_TEAL_LT, bold=True, name="!!ghost_nll_kpi")
    add_picture_fit(s7, ASSETS / "fig_s7_tier2_macro_v2.png", 0.68, 1.28, 11.97, 4.05, name="anim_fade_7")

    add_rule(s7, 0.70, 5.44, 11.93, 0.014, C_VERMILION)
    add_rule(s7, 6.66, 5.56, 0.012, 1.32, C_HAIR_LT)
    add_textbox(s7, 0.70, 5.54, 5.75, 0.24, "CẤU TRÚC CỘNG ĐỒNG & CẦU NỐI TẦNG 1 → TẦNG 2", font=FONT_MONO, size=9.2, color=C_NAVY, bold=True)
    add_textbox(s7, 0.70, 5.80, 5.75, 1.12,
                "• VN Reddit (13,718 người): Cân bằng yếu 94.05%, chỉ số chia 2 phe (0.199) ngang ngẫu nhiên → đa phe tranh luận chéo (+19.1%), đối lập PHEME 2 cực (+54.5%).\n"
                "• Cầu nối sống: Nhập tiền sử Tầng 2 tăng +29.6% chất lượng đoán chia rẽ PHEME; Web Demo chuyển thẳng người bình luận Tab 1 lên bản đồ Tab 2.",
                font=FONT_UI, size=10.2, color=C_MUTED, line_spacing=1.16)

    add_textbox(s7, 6.86, 5.54, 5.77, 0.24, "11 MÔ HÌNH TẦNG 2 & TẬP TRANH LUẬN SẠCH V2", font=FONT_MONO, size=9.2, color=C_VERMILION, bold=True)
    add_textbox(s7, 6.86, 5.80, 5.77, 1.12,
                "• CausalTGN dẫn đầu cả 3 chỉ số người dùng mới trên VN (0.588 / 0.833 / 0.547, ổn định cao) và dẫn đầu phân loại F1 PHEME (0.652).\n"
                "• Lưu ý minh bạch: Trên nhãn V1 cũ chưa vượt ngưỡng kiểm định thống kê chặt (chi tiết ở Phụ lục B); tập tranh luận sâu 8,153 người đã sẵn sàng cho V2.",
                font=FONT_UI, size=10.2, color=C_MUTED, line_spacing=1.16)
    set_notes(s7, "Slide 7: Nêu bật phát hiện xã hội học: VN không đóng kén như PHEME mà phân rã đa phe; CausalTGN-Link dẫn người dùng mới và nói thẳng 0/24 Holm-Bonferroni.")

    # =========================================================================
    # SLIDE 8 (IVORY DEDICATED STAGE): Single-Article 7-Layer Holistic Evaluation
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_chrome(s8, 8, "5 · Tính năng Đột phá 1: Đánh giá Hoàn hảo 1 Bài viết (7 Lớp)",
               "Từ 1 đường link báo sống, lật tẩy tranh luận so sánh & giải thích từng cạnh",
               spine_mode="left")
    add_rule(s8, 4.74, 1.34, 0.030, 5.42, C_VERMILION, name="!!spine")

    # Ghost for Slide 9 Mega-Thread 10k
    add_textbox(s8, 0.70, 8.4, 4.0, 0.9, "10,000 BL", font=FONT_KPI, size=48.0, color=C_CORAL, bold=True, name="!!ghost_10k_kpi")

    add_textbox(s8, 0.70, 1.32, 3.85, 0.24, "QUY TRÌNH 7 LỚP TRONG 1 LẦN PHÂN TÍCH", font=FONT_MONO, size=9.2, color=C_NAVY, bold=True)
    layers_7 = [
        ("01", "Dự báo quy mô sớm", "Chỉ nhìn 20 câu đầu, đoán mức độ bùng nổ."),
        ("02", "Tự nhận 'Ca khó'", "Báo cờ cảnh báo nếu gặp bài bất định cao."),
        ("03", "Phân loại 8 chủ đề", "Nhận diện chủ đề + ưu tiên chuyên mục báo."),
        ("04", "Tách 2 phe so sánh", "Lật tranh luận 'X vs Y' khi tiêu đề trung lập."),
        ("05", "Điểm nóng châm ngòi", "Chỉ ra đúng bình luận kích hoạt xung đột."),
        ("06", "Tóm tắt 2 luồng & K", "Tóm ý Phe tán thành / Phản đối + quỹ đạo."),
        ("07", "Nối người dùng Tầng 2", "Tra ngay lịch sử đối đầu tác giả trên bản đồ."),
    ]
    for li, (num, ltitle, ldesc) in enumerate(layers_7):
        ly = 1.62 + li * 0.74
        add_textbox(s8, 0.70, ly, 0.48, 0.42, num, font=FONT_KPI, size=18.0, color=C_VERMILION if li == 3 else C_TEAL, bold=True)
        add_textbox(s8, 1.22, ly - 0.01, 3.35, 0.26, ltitle, font=FONT_UI, size=11.0, color=C_INK, bold=True)
        add_textbox(s8, 1.22, ly + 0.25, 3.35, 0.28, ldesc, font=FONT_UI, size=9.6, color=C_MUTED)
        if li < 6:
            add_rule(s8, 0.70, ly + 0.62, 3.86, 0.008, C_HAIR_LT)

    add_picture_fit(s8, ASSETS / "fig_s8_article_7layers.png", 4.96, 1.34, 7.66, 4.45, name="anim_fade_8")
    add_textbox(s8, 4.98, 5.88, 7.62, 0.92,
                "• Điểm ăn tiền thực tế (VnExpress 143 bình luận): Khi tiêu đề hỏi 'chọn VinFast hay Dat Bike?', công cụ đo theo bài gốc chỉ thấy chia rẽ 0.090; bộ tách 2 phe đẩy rõ 46 vs 38 người (0.677) để lọc điểm nóng chính xác.\n"
                "• Báo sống hỗ trợ: VnExpress, Dân Trí, Tuổi Trẻ, VnExpress EN, The Guardian, Hacker News (tường đăng nhập tự mở khung dán tay).",
                font=FONT_UI, size=10.2, color=C_MUTED, line_spacing=1.18)
    set_notes(s8, "Slide 8: Sân khấu riêng cho tính năng đánh giá 1 bài viết 7 lớp — đặc biệt nhấn ví dụ tách 2 phe VinFast vs Dat Bike từ 0.090 lên 0.677.")

    # =========================================================================
    # SLIDE 9 (OBSIDIAN DEDICATED STAGE): Mega-Thread 10,000 Comments V1 -> V2
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_chrome(s9, 9, "5 · Tính năng Đột phá 2: Quét Siêu chuỗi 10,000 Bình luận (V1 → V2)",
               "Quét bài 10,000 bình luận trong 39.05 giây; V2 nâng sạch dấu & hiệu chỉnh",
               dark=True, spine_mode="top")

    # Ghost for Slide 10 Demo screenshot
    add_picture_fit(s9, ASSETS / "demo_live_preview.png", 0.68, 8.4, 7.65, 5.20, name="!!ghost_demo_frame")

    add_textbox(s9, 0.70, 1.38, 4.10, 0.85, "10,000 BL", font=FONT_KPI, size=50.0, color=C_CORAL, bold=True, name="!!ghost_10k_kpi")
    add_textbox(s9, 0.70, 2.24, 4.10, 0.44, "39.05 s · Gọn 810 MB VRAM", font=FONT_KPI, size=19.5, color=C_TEAL_LT, bold=True)
    add_textbox(s9, 0.70, 2.74, 3.92, 0.82,
                "Không nhét 10k bình luận vào một câu hỏi AI (tràn bộ nhớ); giữ dự báo sớm ở 20 câu đầu + lấy mẫu đều 10 lát cắt thời gian (600/9,656 cạnh) kèm khoảng tin cậy [0.135, 0.149].",
                font=FONT_UI, size=10.8, color=C_SLATE_DK, line_spacing=1.18)

    add_rule(s9, 0.70, 3.74, 3.85, 0.014, C_HAIR_DK)
    tb_9l = add_textbox(s9, 0.70, 3.88, 3.92, 2.95, name="anim_float_9l")
    tf_9l = tb_9l.text_frame
    add_runs(tf_9l, [("VÌ SAO V2 QUÉT 10K TỐT HƠN V1?", FONT_MONO, 9.6, C_AMBER_LT, True)], first_para=True, space_after=6)
    add_runs(tf_9l, [("1 · Chặn lật dấu hàng loạt: ", FONT_UI, 10.8, C_PAPER_TX, True), ("Khi quét 600 cạnh, bản cũ V1 làm lệch tâm phe ở câu ủng hộ có chửi bậy; Qwen2.5-3B cắt lỗi này từ 100% xuống 16.7% (Test120).", FONT_UI, 10.4, C_SLATE_DK, False)], space_after=6)
    add_runs(tf_9l, [("2 · Giữ mạch qua bình luận xóa: ", FONT_UI, 10.8, C_PAPER_TX, True), ("Cầu nối trung tính thay nối tắt mù nút [xóa], chặn 99.8% rủi ro đảo dấu trên chuỗi sâu.", FONT_UI, 10.4, C_SLATE_DK, False)], space_after=6)
    add_runs(tf_9l, [("3 · Hiệu chỉnh mẫu độc lập: ", FONT_UI, 10.8, C_PAPER_TX, True), ("Cân lại trung bình chia rẽ trên siêu chuỗi bằng tập người chấm riêng.", FONT_UI, 10.4, C_SLATE_DK, False)], space_after=0)

    add_picture_fit(s9, ASSETS / "fig_s9_megathread_10k_v1_v2.png", 4.82, 1.32, 7.82, 5.45, name="anim_fade_9r")
    set_notes(s9, "Slide 9: Nhấn khả năng quét tới 10,000 bình luận trong 39.05s là điểm ăn tiền thực tế của V1 và chỉ rõ 3 điểm cụ thể giúp V2 chính xác hơn trên siêu chuỗi.")

    # =========================================================================
    # SLIDE 10 (OBSIDIAN THEATER FINALE): Web Demo 3 Tab & Live Walkthrough
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_chrome(s10, 10, "5 · Giao diện Demo Web 3 Tab (Chạy Cục bộ & Báo sống)",
               "Tách bạch AI chạy thật (Tab 1–2) & Mô phỏng kiểm định V2 (Tab 3)",
               dark=True, spine_mode="bottom")
    add_textbox(s10, 0.70, 8.4, 4.10, 0.85, "10,000 BL", font=FONT_KPI, size=50.0, color=C_CORAL, bold=True, name="!!ghost_10k_kpi")

    # Hero Web Demo screenshot gliding up from Slide 9
    add_picture_fit(s10, ASSETS / "demo_live_preview.png", 0.68, 1.30, 7.62, 4.92, name="!!ghost_demo_frame")

    # Right 3-step live demo cue (no heavy boxes!)
    add_rule(s10, 8.48, 1.34, 0.012, 4.88, C_HAIR_DK)
    tb_10r = add_textbox(s10, 8.68, 1.34, 3.95, 4.88, name="anim_float_10r")
    tf_10r = tb_10r.text_frame
    demo_steps = [
        ("TAB 1 · PHÂN TÍCH BÀI VIẾT [AI CHẠY THẬT]",
         "Chạy mô hình thật trên 10 bài Test VN (đoán 37.8 vs 34 BL), bấm thử bài nhiều bình luận xem cờ 'Ca khó', dán link VnExpress VinFast vs Dat Bike và quét 10k.", C_TEAL_LT),
        ("TAB 2 · BẢN ĐỒ CỘNG ĐỒNG [DỮ LIỆU THẬT]",
         "Xem bản đồ 13,718 người dùng VN đa phe (94.05% cân bằng yếu), bảng 11 mô hình có CausalTGN & nối thẳng người bình luận từ Tab 1.", C_PAPER_TX),
        ("TAB 3 · CƠ CHẾ & MÔ PHỎNG V2",
         "So trực quan mạng thường bị nhòa (0.262) vs SBi-FAGAT giữ nguyên 2 phe (1.782), bảng đối chứng Qwen3B vs mDeBERTa 6k và thanh trượt hiệu chỉnh mẫu.", C_AMBER_LT),
        ("CHẾ ĐỘ PHÒNG THI MẤT WI-FI",
         "Chạy 100% trên máy ở 127.0.0.1:8765 bằng nút Mẫu 42 BL & 10 bài Test VN thật khi không có mạng.", C_CORAL),
    ]
    for i, (dh, db, dcol) in enumerate(demo_steps):
        add_runs(tf_10r, [(dh + "\n", FONT_MONO, 9.2, dcol, True), (db, FONT_UI, 10.3, C_SLATE_DK, False)],
                 first_para=(i == 0), space_after=8, line_spacing=1.16)

    # Bottom traveling Vermilion finale spine + clear closing line
    add_rule(s10, 0.70, 6.32, 11.93, 0.032, C_VERMILION, name="!!spine")
    add_textbox(s10, 0.70, 6.44, 11.93, 0.44,
                "Kính mời TS. Trần Quang Quý & Hội đồng xem Live Demo Web 3 Tab (127.0.0.1:8765) trong 2 phút và đặt câu hỏi phản biện.",
                font=FONT_SERIF, size=14.5, color=C_PAPER_TX, bold=True, align=PP_ALIGN.CENTER)
    set_notes(s10, "Slide 10: Mời Hội đồng chuyển sang Live Demo 2 phút trên localhost:8765. Phụ lục 11–14 dùng khi thầy hỏi sâu.")

    # =========================================================================
    # SLIDE 11 (APPENDIX A): 5 Core Mathematical Formulations & PPI++
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_chrome(s11, 11, "Phụ lục A · Hệ phương trình Toán học Chi tiết",
               "5 công thức lõi: Van có dấu, Dir-GNN, Mục tiêu y_polar, β-NLL & Ước lượng PPI++",
               is_appendix=True)

    add_picture_fit(s11, ASSETS / "fig_s11_math_equations.png", 0.68, 1.32, 6.85, 5.40, name="anim_fade_11l")
    add_rule(s11, 7.72, 1.34, 0.014, 5.42, C_HAIR_LT)

    add_textbox(s11, 7.94, 1.34, 4.68, 0.24, "CHI TIẾT TRIỂN KHAI & THAM SỐ", font=FONT_MONO, size=9.6, color=C_NAVY, bold=True)
    tb_11 = add_textbox(s11, 7.94, 1.66, 4.68, 5.08, name="anim_float_11r")
    tf_11 = tb_11.text_frame
    app_a = [
        ("• Đầu vào nút (778D → 64D):", "SpanPool 768D (chiếu 48D) + 10D tọa độ nhân quả (chiếu 16D); ghép thêm 8D thống kê nhịp cụm ở tầng readout (137,086 tham số)."),
        ("• Chuẩn hóa bất đối xứng:", "Đảo ngược hướng ở luồng Dưới-lên (BU) với cổng trộn chéo tanh(η_l) từng tầng và neo gốc ε = 0.5."),
        ("• Công thức y_polar (t > K):", "Kết hợp độ lệch chuẩn lập trường căn chỉnh (50%) và chỉ số cân bằng 2 cực 2√((n/(n−1))·m_+·m_−) (50%)."),
        ("• Giới hạn β-NLL (β = 0.5):", "logvar quy mô thuộc [−6, 3], logvar phân cực thuộc [−11, −2]; detach() vector đặc trưng & sai số phần dư."),
        ("• Bộ ước lượng PPI++:", "Ước lượng không thiên lệch kết hợp tập vàng và N = 11,974 cặp unlabeled độc lập; λ* → 0 khi Teacher yếu để khóa rò rỉ lệch."),
    ]
    for i, (ah, ab) in enumerate(app_a):
        add_runs(tf_11, [(ah + " ", FONT_UI, 11.2, C_INK, True), (ab, FONT_UI, 10.7, C_MUTED, False)],
                 first_para=(i == 0), space_after=9, line_spacing=1.18)
    set_notes(s11, "Phụ lục A bật khi thầy hỏi chính xác công thức van có dấu, Dir-GNN, mục tiêu y_polar, β-NLL hoặc PPI++.")

    # =========================================================================
    # SLIDE 12 (APPENDIX B): Full 17 Tier-1 + 11 Tier-2 V1 Benchmark Vault
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_chrome(s12, 12, "Phụ lục B · Bảng Đối chuẩn V1 Đầy đủ (5 Seeds) & Ablation",
               "Đối chiếu 17 mô hình Tầng 1, 11 mô hình Tầng 2 & 13 biến thể Ablation",
               is_appendix=True)

    tbl_s12 = s12.shapes.add_table(9, 7, Inches(0.70), Inches(1.30), Inches(11.93), Inches(3.84)).table
    for ci, cw in enumerate([2.55, 1.38, 1.48, 1.56, 1.48, 1.74, 1.74]):
        tbl_s12.columns[ci].width = Inches(cw)
    rows_s12 = [
        ("Mô hình (d = 64)", "VN Quy mô", "VN P.cực", "VN Cluster P.", "PH P.cực", "PH Tin đồn (Acc / F1)", "VN Link (Ovr / Uns)"),
        ("Early-K / PairPrior*", "−0.023", "−3.199", "—", "−0.302", "46.4% / 0.159*", "0.5907 / 0.5755*"),
        ("Ridge", "0.3115", "0.0560", "0.0675", "0.1570", "56.3% / 0.4148", "—"),
        ("LightGBM", "0.2981", "0.0095", "0.1086", "0.1599", "57.8% / 0.3912", "—"),
        ("CasFlow / SDGNN*", "0.2902", "0.0501", "0.0839", "0.1019", "55.9% / 0.3244", "0.5821 / 0.5762*"),
        ("FriedkinJohnsen", "0.3004", "0.0825", "0.0988", "0.0766", "57.7% / 0.3168", "—"),
        ("SBi-FAGAT (Đề xuất)", "0.3090", "0.0761", "0.1017", "0.0826", "63.4% / 0.3405", "0.5903 / 0.5758"),
        ("SBi-FAGAT + Tier2Prior", "0.2842", "0.0680", "0.0724", "0.1070", "62.7% / 0.3253", "—"),
        ("CausalTGN-Link (T2)", "—", "—", "—", "—", "—", "0.5884 / 0.5884"),
    ]
    for ri, row in enumerate(rows_s12):
        is_hdr = ri == 0
        is_our = ri >= 6
        bg = C_TINT_HDR if is_hdr else (C_TINT_HI if is_our else (C_TINT_ALT if ri % 2 == 1 else C_IVORY))
        for ci, val in enumerate(row):
            fg = C_VERMILION if (is_our and ci == 0) else C_INK
            style_booktabs_cell(
                tbl_s12.cell(ri, ci), val, bg=bg, fg=fg,
                font=FONT_UI if (ci == 0 or is_hdr) else FONT_MONO,
                size=10.6 if ri > 0 else 11.0,
                bold=(is_hdr or is_our),
                align=PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER,
                is_header=is_hdr, is_last=(ri == 8),
            )

    add_textbox(
        s12, 0.70, 5.28, 11.93, 1.56,
        "* Ghi chú minh bạch: (1) Hàng 1 cột 6 là Calibrated Early-K Persistence; cột 7 hàng 1 & 4 là PriorPairSignPersistence & SDGNN Proxy. "
        "(2) VN Temporal Holdout: Ridge dẫn đầu (0.3051 / 0.1112) vs SBi-FAGAT (0.2079 / 0.0595) do dịch chuyển từ vựng thời gian. "
        "(3) Ablation 13 biến thể VN: Bỏ Camp Dipole giảm R²_polar 0.0721→0.0643 (sụp PHEME R²_size 0.0613→−0.0060); Bỏ Directional Mixing giảm −0.0195; "
        "w/o Edge tăng +0.0042 vì lỗi NLI V1. (4) Tầng 2 (11 mô hình): CausalTGN-Link dẫn 3/3 Unseen VN nhưng 0/24 Holm–Bonf và stem dùng dropout 0.25 vs 0.10.",
        font=FONT_UI, size=10.5, color=C_MUTED, line_spacing=1.18
    )
    set_notes(s12, "Phụ lục B giữ trọn bảng số liệu V1 (17 + 11 mô hình + 13 ablation) để đối đáp mọi câu hỏi sâu mà không làm loãng 10 slide chính.")

    # =========================================================================
    # SLIDE 13 (APPENDIX C): Complete Audit Ledger (Dual-IAA, 6k Ctrl, Null, UPFD)
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    add_chrome(s13, 13, "Phụ lục C · Sổ Kiểm toán Toàn diện [ĐÃ ĐO THẬT]",
               "Dual-Human IAA, đối chứng mDeBERTa 6k FAIL, Router GPU, Gómez Null & UPFD",
               is_appendix=True)

    tbl_s13 = s13.shapes.add_table(8, 5, Inches(0.70), Inches(1.32), Inches(11.93), Inches(3.64)).table
    for ci, cw in enumerate([2.95, 1.15, 2.05, 2.25, 3.53]):
        tbl_s13.columns[ci].width = Inches(cw)
    rows_s13 = [
        ("Tập kiểm toán độc lập", "Số mẫu", "Dual-Human IAA", "Hiệu năng Máy", "Kết luận chẩn đoán"),
        ("VN Thử nghiệm (Pilot)", "20 cặp", "Stance κ 0.685 · Host 0.460", "V1 κ 0.542 · ρ 0.586", "Trần NLI V1 trên câu sạch ít tiếng lóng."),
        ("VN Test Lập trường (V1 vs Qwen3B)", "120 cặp", "κ 0.4621 (quad 0.5583)", "V1 0.100 → Qwen3B 0.364", "Qwen3B đạt 78.8% trần người; flip 1/6 (16.7%), All140 1/7."),
        ("VN Test Công kích (ViSoBERT)", "120 cặp", "κ 0.7103 (94.2% khớp)", "AUC 0.9841 · Prec 21.3%", "Recall 1.00 nhưng dư báo động dương tính (47/120)."),
        ("Chấm tay cấp cây VN (0–4)", "30 cây", "QWK 0.7283 · r 0.7645", "V1 0.028 → Qwen3B 0.350", "96.7% người lệch ≤ 1 bậc; Qwen3B vượt Frontier 0.335."),
        ("Đối chứng mDeBERTa-v3 6k (FP32)", "120 / 30", "Chuẩn Test VN", "κ 0.1354 · r −0.0325", "FAIL cứng; đảo dấu văng tục 6/6 Test120 & 6/7 All140."),
        ("RumourEval-2019 SDQC (V1 vs Qwen3B)", "1,675 cặp", "Gold SDQC", "V1 −0.015 → Qwen3B 0.325", "PASS cổng EN (Macro-F1 0.5313, Acc 86.45%)."),
        ("HostilityGatedTargetRouter", "53/140 cổng", "Audit hậu xử lý", "κ: 0.1000 → 0.0975", "Chỉ chuyển 1/53 ca & là dương tính giả (0/4 Sup+Unc)."),
    ]
    for ri, row in enumerate(rows_s13):
        is_hdr = ri == 0
        is_hi = ri in (2, 4, 5, 6)
        bg = C_TINT_HDR if is_hdr else (C_TINT_HI if is_hi else (C_TINT_ALT if ri % 2 == 1 else C_IVORY))
        for ci, val in enumerate(row):
            style_booktabs_cell(
                tbl_s13.cell(ri, ci), val, bg=bg, fg=C_INK,
                font=FONT_UI if (ci in (0, 4) or is_hdr) else FONT_MONO,
                size=10.4 if ri > 0 else 10.8,
                bold=(is_hdr or is_hi and ci == 0),
                align=PP_ALIGN.LEFT if ci in (0, 4) else PP_ALIGN.CENTER,
                is_header=is_hdr, is_last=(ri == 7),
            )

    add_textbox(
        s13, 0.70, 5.10, 11.93, 1.72,
        "Kiểm định Mạng Vĩ mô & Chuyển giao Phi văn bản (UPFD):\n"
        "• Kiểm định Null Gómez (20 hoán vị dấu): VN Q_signed = 0.1988 vs null 0.1977 (z = +0.28, p = 0.333); PHEME 0.4000 vs null 0.4716 (z = −39.72, khung cây quá thưa).\n"
        "• RWC Fallback (rwc_used_all_adj_fallback = true): Do |E+_WCC| < |V_WCC| (5,925 < 10,475 VN; 6,984 < 10,364 PHEME), bước đi ngẫu nhiên duyệt toàn đồ thị.\n"
        "• UPFD (bỏ văn bản reply, PyG BERT 768D): StandardGATv2 (0.968 GossipCop) & EdgeGATv2 (0.825 PolitiFact) vượt SBi-FAGAT ẩn (0.949 / 0.809).",
        font=FONT_UI, size=11.0, color=C_MUTED, line_spacing=1.20
    )
    set_notes(s13, "Phụ lục C: Có đầy đủ mẫu số 6/6 Test120 vs 6/7 All140 cho mDeBERTa 6k và 1/6 vs 1/7 cho Qwen3B.")

    # =========================================================================
    # SLIDE 14 (APPENDIX D): Topic Zero-Shot, 5 ADRs & GPU Inference Latency
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    add_chrome(s14, 14, "Phụ lục D · Chủ đề Zero-Shot, 5 ADRs & Độ trễ GPU Thật",
               "Phân loại chủ đề kiểu Yin, 5 quyết định kỹ thuật & hiệu năng CUDA trên 2 GPU",
               is_appendix=True, spine_mode="split")
    add_rule(s14, 7.66, 1.34, 0.025, 5.40, C_AMBER, name="!!spine")

    add_picture_fit(s14, ASSETS / "fig_s14_topic_trajectory.png", 0.68, 1.34, 6.80, 3.85, name="anim_fade_14l")
    add_textbox(
        s14, 0.70, 5.26, 6.76, 1.56,
        "• Sửa Prompt Collapse NLI: Đổi sang mẫu ngắn kiểu Yin nâng Accuracy 9 sự kiện PHEME từ 18.21% → 58.00% toàn tập (Test-334: 70.36%, Top-2: 79.64%), bỏ xa Cosine (36.9%) và N-gram (43.9%).\n"
        "• Chủ đề VN: Kinh tế & Tài chính có mức phân cực cao nhất (0.1034, tỷ lệ leo thang 18.4%); chuỗi lớn ≥100 BL tiếp tục tăng phân cực đến K=35.",
        font=FONT_UI, size=10.6, color=C_MUTED, line_spacing=1.18
    )

    add_textbox(s14, 7.90, 1.32, 4.72, 0.24, "5 QUYẾT ĐỊNH KỸ THUẬT CỐT LÕI (ADRs)", font=FONT_MONO, size=9.4, color=C_NAVY, bold=True)
    tb_14 = add_textbox(s14, 7.90, 1.60, 4.72, 2.75)
    tf_14 = tb_14.text_frame
    adrs = [
        ("ADR-01..03:", "Cắt cứng t ≤ K, SpanPool đóng băng, SHA-256 có muối, khóa live predictor khi thiếu checkpoint."),
        ("ADR-04..06:", "Tách 2 kênh γ/α + mở khóa polar_logvar ∈ [−11, −2] cho β-NLL (−30.8% MSLE)."),
        ("ADR-11:", "Bỏ chưng cất nhỏ/ViANLI → Single-Token [A,B,C] LoRA Qwen2.5-3B có cổng Go/No-Go."),
        ("ADR-12:", "Dual-Human IAA (QWK 0.728) + PPI++ trên tập độc lập 11,974 cặp (cấm dùng lại pilot)."),
        ("ADR-13:", "Mở rộng vn_v2 & en_debate với Neutral Bridge nút [deleted]; thêm CausalTGN-Link (11 mô hình)."),
    ]
    for i, (ah, ab) in enumerate(adrs):
        add_runs(tf_14, [(ah + " ", FONT_UI, 10.6, C_VERMILION, True), (ab, FONT_UI, 10.3, C_MUTED, False)],
                 first_para=(i == 0), space_after=4, line_spacing=1.14)

    add_textbox(s14, 7.90, 4.50, 4.72, 0.24, "ĐỘ TRỄ SUY LUẬN E2E (BẢNG 3.13 BÁO CÁO)", font=FONT_MONO, size=9.4, color=C_TEAL, bold=True)
    tbl_s14 = s14.shapes.add_table(4, 3, Inches(7.90), Inches(4.80), Inches(4.73), Inches(1.90)).table
    for ci, cw in enumerate([1.75, 1.49, 1.49]):
        tbl_s14.columns[ci].width = Inches(cw)
    rows_s14 = [
        ("Phần cứng (CUDA)", "E2E trực tiếp", "Pre-extract .pt"),
        ("Tesla T4 (FP16)", "146.04 ms / cây", "0.445 ms (328×)"),
        ("GTX 1660S (FP32)", "2,206.4 ms / cây", "1.121 ms (>1,900×)"),
        ("Đỉnh VRAM (T4/1660S)", "862 MB / 860 MB", "10k quét: 809.8 MB"),
    ]
    for ri, row in enumerate(rows_s14):
        is_hdr = ri == 0
        bg = C_TINT_HDR if is_hdr else (C_TINT_ALT if ri % 2 == 1 else C_IVORY)
        for ci, val in enumerate(row):
            style_booktabs_cell(
                tbl_s14.cell(ri, ci), val, bg=bg, fg=C_INK,
                font=FONT_UI if (ci == 0 or is_hdr) else FONT_MONO,
                size=9.6 if ri > 0 else 10.0, bold=is_hdr,
                align=PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER,
                is_header=is_hdr, is_last=(ri == 3),
            )
    set_notes(s14, "Phụ lục D trình bày Zero-shot Topic kiểu Yin, 5 ADRs và độ trễ CUDA T4 vs GTX 1660S khi tách .pt.")

    prs.save(str(OUT_PPTX))
    print(f"[PPTX BUILT] {OUT_PPTX} ({OUT_PPTX.stat().st_size/1024:.1f} KB)")
    return OUT_PPTX


def apply_com_morph_and_export(work_pptx: Path) -> None:
    import win32com.client  # type: ignore

    if PREVIEW_DIR.exists():
        shutil.rmtree(PREVIEW_DIR)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    ppt = win32com.client.DispatchEx("PowerPoint.Application")
    ppt.Visible = 1
    pres = None
    try:
        pres = ppt.Presentations.Open(str(work_pptx), WithWindow=False)
        for idx in range(2, pres.Slides.Count + 1):
            sld = pres.Slides(idx)
            tr = sld.SlideShowTransition
            tr.EntryEffect = 3954  # ppEffectMorphByObject
            tr.Duration = 1.15
            tr.AdvanceOnClick = True

            seq = sld.TimeLine.MainSequence
            delay = 0.0
            for shp in sld.Shapes:
                nm = str(shp.Name)
                if nm.startswith("anim_wipe_"):
                    eff = seq.AddEffect(shp, 22, 0, 2)
                    try:
                        eff.EffectParameters.Direction = 2
                    except Exception:
                        pass
                elif nm.startswith("anim_float_"):
                    eff = seq.AddEffect(shp, 30, 0, 2)
                elif nm.startswith("anim_fade_"):
                    eff = seq.AddEffect(shp, 10, 0, 2)
                else:
                    continue
                eff.Timing.TriggerType = 2
                eff.Timing.TriggerDelayTime = delay
                eff.Timing.Duration = 0.60
                try:
                    eff.Timing.SmoothEnd = True
                except Exception:
                    pass
                delay += 0.14

        pres.Save()
        pres.SaveAs(str(OUT_PDF), 32)  # ppSaveAsPDF = 32
        pres.Export(str(PREVIEW_DIR), "PNG", 1920, 1080)
    finally:
        if pres is not None:
            pres.Close()
        ppt.Quit()

    renamed = 0
    seen_paths: dict[Path, Path] = {}
    for pat in ("*.PNG", "*.png"):
        for p_item in PREVIEW_DIR.glob(pat):
            seen_paths[p_item.resolve()] = p_item
    for png in sorted(seen_paths.values()):
        digits = "".join(ch for ch in png.stem if ch.isdigit())
        if digits and png.exists():
            target = PREVIEW_DIR / f"Slide{int(digits)}.PNG"
            if png.name != target.name:
                if target.exists():
                    target.unlink()
                png.rename(target)
                renamed += 1
    total = len(list(PREVIEW_DIR.glob("Slide*.PNG")))
    print(f"[PPT-PRO MORPH & EXPORT OK] Slides={total} (normalized={renamed}) -> {PREVIEW_DIR} | PPTX+PDF synced")


if __name__ == "__main__":
    p = build_deck()
    apply_com_morph_and_export(p)
