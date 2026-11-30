"""Build 14-slide (10 Core + 4 Appendix Vault) SIC-AI-N05 V2 Keynote Defense Deck."""

from __future__ import annotations

import gc
import re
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

# Windows-guaranteed clean fonts (no AI fonts, 100% Vietnamese glyph coverage)
FONT_UI = "Segoe UI"
FONT_MONO = "Consolas"
FONT_MATH = "Cambria"

C_PAPER = RGBColor(250, 250, 247)       # #FAFAF7
C_DARK_BG = RGBColor(22, 32, 42)        # #16202A
C_TINT_HDR = RGBColor(239, 236, 230)    # #EFECE6
C_TINT_ALT = RGBColor(243, 241, 236)    # #F3F1EC
C_TINT_HI = RGBColor(251, 236, 235)     # #FBECEB
C_TINT_OK = RGBColor(232, 246, 244)     # #E8F6F4
C_WHITE = RGBColor(255, 255, 255)
C_INK = RGBColor(22, 32, 42)
C_DARK_INK = RGBColor(238, 241, 244)
C_MUTED = RGBColor(74, 85, 104)
C_DARK_MUTED = RGBColor(166, 178, 192)
C_CRIMSON = RGBColor(184, 41, 47)       # #B8292F
C_DARK_CRIMSON = RGBColor(226, 88, 94)  # #E2585E
C_BLUE = RGBColor(31, 78, 121)          # #1F4E79
C_TEAL = RGBColor(20, 116, 111)         # #14746F
C_DARK_TEAL = RGBColor(63, 185, 168)
C_AMBER = RGBColor(180, 83, 9)
C_DARK_AMBER = RGBColor(242, 177, 75)
C_HAIR = RGBColor(216, 211, 200)
C_DARK_HAIR = RGBColor(48, 62, 78)

A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
MATH_SPLIT_RE = re.compile(r"([βγαρκσμφητΔ∈→↔⇄≥≤≈−]+)")


def strip_shadow(shape) -> None:
    """Explicitly strip OOXML default shadows via empty <a:effectLst/>."""
    spPr = shape._element.spPr
    for child in list(spPr):
        if child.tag.endswith("effectLst") or child.tag.endswith("effectDag"):
            spPr.remove(child)
    spPr.append(etree.Element(f"{{{A_NS}}}effectLst"))


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: RGBColor | None = None,
    line: RGBColor | None = None,
    line_pt: float = 0.75,
    name: str | None = None,
):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        shp.name = name
    if fill is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    else:
        shp.fill.background()
    if line is not None:
        shp.line.color.rgb = line
        shp.line.width = Pt(line_pt)
    else:
        shp.line.fill.background()
    strip_shadow(shp)
    return shp


def add_rule(slide, x: float, y: float, w: float, h: float, color: RGBColor, name: str | None = None):
    return add_rect(slide, x, y, w, h, fill=color, line=None, name=name)


def _append_segmented_runs(p, text: str, font: str, size: float, color: RGBColor, bold: bool, italic: bool) -> None:
    """Split math/Greek/arrow symbols into Cambria for crisp glyph coverage."""
    for chunk in MATH_SPLIT_RE.split(text):
        if not chunk:
            continue
        r = p.add_run()
        r.text = chunk
        r.font.name = FONT_MATH if MATH_SPLIT_RE.fullmatch(chunk) else font
        r.font.size = Pt(size)
        r.font.color.rgb = color
        r.font.bold = bold
        r.font.italic = italic


def add_textbox(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str = "",
    *,
    font: str = FONT_UI,
    size: float = 13.5,
    color: RGBColor = C_INK,
    bold: bool = False,
    italic: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.18,
    name: str | None = None,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        p.line_spacing = line_spacing
        _append_segmented_runs(p, text, font, size, color, bold, italic)
    return tb


def add_runs(
    tf,
    segments: list[tuple[str, str, float, RGBColor, bool]],
    *,
    first_para: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    space_after: float = 5.0,
    line_spacing: float = 1.20,
):
    p = tf.paragraphs[0] if first_para else tf.add_paragraph()
    p.alignment = align
    p.space_after = Pt(space_after)
    p.line_spacing = line_spacing
    for txt, font, sz, col, bld in segments:
        _append_segmented_runs(p, txt, font, sz, col, bld, False)
    return p


def add_picture_fit(
    slide,
    img_path: Path,
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
    *,
    border: RGBColor | None = None,
    name: str | None = None,
):
    assert img_path.is_file(), f"Missing image asset: {img_path}"
    with Image.open(img_path) as im:
        iw, ih = im.size
    scale = min(box_w / iw, box_h / ih)
    draw_w = iw * scale
    draw_h = ih * scale
    px = box_x + (box_w - draw_w) / 2.0
    py = box_y + (box_h - draw_h) / 2.0
    pic = slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), width=Inches(draw_w), height=Inches(draw_h))
    if name:
        pic.name = name
    if border is not None:
        add_rect(slide, px, py, draw_w, draw_h, fill=None, line=border, line_pt=0.75)
    return pic


def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text.strip()


def _set_cell_borders(cell, top_hex: str | None = None, bottom_hex: str | None = None, top_w: int = 9525, bot_w: int = 9525) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        old = tcPr.find(qn(f"a:{edge}"))
        if old is not None:
            tcPr.remove(old)
    for edge in ("lnL", "lnR"):
        ln = etree.SubElement(tcPr, qn(f"a:{edge}"), w="0")
        etree.SubElement(ln, qn("a:noFill"))
    for edge, col_hex, w_emu in (("lnT", top_hex, top_w), ("lnB", bottom_hex, bot_w)):
        if col_hex:
            ln = etree.SubElement(tcPr, qn(f"a:{edge}"), w=str(w_emu))
            sf = etree.SubElement(ln, qn("a:solidFill"))
            etree.SubElement(sf, qn("a:srgbClr"), val=col_hex)
        else:
            ln = etree.SubElement(tcPr, qn(f"a:{edge}"), w="0")
            etree.SubElement(ln, qn("a:noFill"))


def style_booktabs_cell(
    cell,
    text: str,
    *,
    bg: RGBColor,
    fg: RGBColor = C_INK,
    font: str = FONT_UI,
    size: float = 12.2,
    bold: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    is_header: bool = False,
    is_last: bool = False,
) -> None:
    cell.fill.solid()
    cell.fill.fore_color.rgb = bg
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.08)
    cell.margin_right = Inches(0.08)
    cell.margin_top = Inches(0.04)
    cell.margin_bottom = Inches(0.04)

    top_hex = "16202A" if is_header else None
    bot_hex = "16202A" if (is_header or is_last) else "E2DDD4"
    top_w = 22225 if is_header else 0
    bot_w = 11430 if is_header else (22225 if is_last else 6350)
    _set_cell_borders(cell, top_hex=top_hex, bottom_hex=bot_hex, top_w=top_w, bot_w=bot_w)

    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    _append_segmented_runs(p, text, font, size, fg, bold, False)


def add_chrome(
    slide,
    slide_num: int,
    section_tag: str,
    assertion: str,
    *,
    dark: bool = False,
    place_top_spine: bool = True,
    is_appendix: bool = False,
) -> None:
    bg_col = C_DARK_BG if dark else C_PAPER
    ink_col = C_DARK_INK if dark else C_INK
    muted_col = C_DARK_MUTED if dark else C_MUTED
    hair_col = C_DARK_HAIR if dark else C_HAIR
    accent_col = C_DARK_CRIMSON if dark else (C_AMBER if is_appendix else C_CRIMSON)

    set_bg(slide, bg_col)
    if place_top_spine:
        add_rule(slide, 0.70, 0.36, 0.40, 0.045, accent_col, name="!!Spine")
        tag_x = 1.22
    else:
        tag_x = 0.70

    tag_clean = section_tag.replace("β", "__BETA__").upper().replace("__BETA__", "β")
    add_textbox(
        slide, tag_x, 0.25, 10.5, 0.25,
        tag_clean,
        font=FONT_MONO, size=10.0, color=accent_col, bold=True, name="!!SectionTag"
    )
    add_textbox(
        slide, 0.70, 0.52, 11.93, 0.54,
        assertion,
        font=FONT_UI, size=20.5, color=ink_col, bold=True, line_spacing=1.08, name="anim_float_title"
    )
    add_rule(slide, 0.70, 1.12, 11.93, 0.011, hair_col, name="!!HeaderRule")
    add_rule(slide, 0.70, 6.96, 11.93, 0.011, hair_col, name="!!FooterRule")
    footer_txt = (
        "Nhóm 11 · SIC-AI-N05 · Phụ lục Phản biện (Dùng khi Hội đồng hỏi sâu)"
        if is_appendix
        else "Nhóm 11 · SIC-AI-N05 · SBi-FAGAT Hai tầng & Bản đồ Mạng Có dấu"
    )
    add_textbox(slide, 0.70, 7.02, 9.8, 0.26, footer_txt, font=FONT_UI, size=10.0, color=muted_col)
    num_label = f"PHỤ LỤC · {slide_num:02d} / 14" if is_appendix else f"{slide_num:02d} / 10"
    add_textbox(
        slide, 11.15, 7.02, 1.48, 0.26,
        num_label,
        font=FONT_MONO, size=10.0, color=accent_col if is_appendix else muted_col, bold=True, align=PP_ALIGN.RIGHT
    )


def build_deck() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1 (CORE): DARK COVER
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_DARK_BG)
    add_rule(s1, 0.75, 0.78, 0.055, 5.92, C_DARK_CRIMSON, name="!!Spine")
    add_textbox(
        s1, 1.15, 0.78, 10.8, 0.28,
        "SAMSUNG INNOVATION CAMPUS · LỚP SIC-AI-N05 · ĐỒ ÁN CAPSTONE",
        font=FONT_MONO, size=10.5, color=C_DARK_CRIMSON, bold=True, name="!!SectionTag"
    )
    add_rule(s1, 1.15, 1.18, 11.35, 0.011, C_DARK_HAIR, name="!!HeaderRule")

    add_textbox(
        s1, 1.15, 1.50, 11.35, 2.25,
        "Mạng Nơ-ron Đồ thị & Xử lý Ngôn ngữ Tự nhiên\ntrong Mô hình hóa Phân cực Quan điểm\nvà Lan truyền Thông tin trên Mạng Xã hội",
        font=FONT_UI, size=32.0, color=C_DARK_INK, bold=True, line_spacing=1.18, name="anim_float_title"
    )
    add_textbox(
        s1, 1.15, 3.86, 11.2, 0.62,
        "Khung hai tầng SBi-FAGAT (dự báo sớm, đánh giá bài viết 7 lớp, quét 10k bình luận) & Mạng Xã hội Có dấu Vĩ mô CausalTGN-Link.",
        font=FONT_UI, size=14.8, color=C_DARK_MUTED, line_spacing=1.25, name="anim_fade_sub"
    )

    stats_s1 = [
        ("4,164 + 400", "Chuỗi VN & PHEME thật (chống rò rỉ)"),
        ("17 + 11", "Mô hình Tầng 1 & Tầng 2 (5 hạt giống)"),
        ("QWK 0.728", "Kiểm toán 2 người độc lập & Teacher V2"),
    ]
    for i, (num, desc) in enumerate(stats_s1):
        sx = 1.15 + i * 3.85
        if i > 0:
            add_rule(s1, sx - 0.25, 4.82, 0.011, 0.90, C_DARK_HAIR)
        add_textbox(s1, sx, 4.76, 3.45, 0.56, num, font=FONT_UI, size=29.0, color=C_DARK_INK, bold=True, name=f"anim_fade_k{i}")
        add_textbox(s1, sx, 5.38, 3.55, 0.45, desc, font=FONT_UI, size=12.8, color=C_DARK_MUTED)

    add_rule(s1, 1.15, 6.22, 11.35, 0.011, C_DARK_HAIR, name="!!FooterRule")
    add_textbox(
        s1, 1.15, 6.38, 7.6, 0.36,
        "Nhóm 11: Vũ Hiếu Kiên (DTC245200244) · Vũ Ngọc Anh Thuyên (DTC245200428)",
        font=FONT_UI, size=13.0, color=C_DARK_INK, bold=True
    )
    add_textbox(
        s1, 8.85, 6.38, 3.65, 0.36,
        "GVHD: TS. Trần Quang Quý  ·  01 / 10",
        font=FONT_UI, size=13.0, color=C_DARK_MUTED, align=PP_ALIGN.RIGHT
    )
    set_notes(
        s1,
        "Chào TS. Trần Quang Quý và Hội đồng. Nhóm 11 gồm 2 đồng tác giả (Vũ Hiếu Kiên & Vũ Ngọc Anh Thuyên) trình bày 10 slide chính (8 phút) + Demo Web trực tiếp (2 phút). Slides 11-14 là Phụ lục A-D sẵn sàng mở khi Thầy hỏi sâu."
    )

    # =========================================================================
    # SLIDE 2 (CORE): BÀI TOÁN, DỮ LIỆU, CHỐNG RÒ RỈ & DUAL-HUMAN IAA
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_chrome(s2, 2, "1 · Bài toán, Dữ liệu Song ngữ & Kiểm toán 2 Người", "20 bình luận đầu chưa lộ phân cực tương lai; chia tập chặt & kiểm toán độc lập")

    add_textbox(s2, 0.70, 1.40, 4.75, 0.88, "2.2%", font=FONT_UI, size=54.0, color=C_CRIMSON, bold=True, name="anim_fade_hero")
    add_textbox(
        s2, 0.70, 2.34, 4.75, 0.74,
        "Tương quan thô nếu chỉ sao chép 20 bình luận đầu để đoán cả bài trên Reddit VN (Early-K Persistence R² = −3.20).",
        font=FONT_UI, size=12.8, color=C_INK, line_spacing=1.22
    )
    add_rule(s2, 0.70, 3.16, 4.75, 0.011, C_HAIR)

    tb_s2 = add_textbox(s2, 0.70, 3.30, 4.75, 3.40, name="anim_fade_bullets")
    tf_s2 = tb_s2.text_frame
    add_runs(tf_s2, [("1. Cắt cứng t ≤ K:", FONT_UI, 13.0, C_BLUE, True)], first_para=True, space_after=2)
    add_runs(tf_s2, [("Chỉ nhìn bài gốc + 20 BL (VN) hoặc 10 BL (PHEME); nhãn y_polar tính hoàn toàn ở phần BL sau (t > K).", FONT_UI, 12.2, C_MUTED, False)], space_after=10)
    add_runs(tf_s2, [("2. Tách chủ đề & Neutral Bridge:", FONT_UI, 13.0, C_CRIMSON, True)], space_after=2)
    add_runs(tf_s2, [("Khóa 70/15/15 theo cụm chủ đề/sự kiện; giữ nút [deleted] làm cầu nối trung tính (tránh 99.8% rủi ro đảo dấu trên en_debate).", FONT_UI, 12.2, C_MUTED, False)], space_after=10)
    add_runs(tf_s2, [("3. Kiểm toán 2 người (Dual-Human IAA):", FONT_UI, 13.0, C_TEAL, True)], space_after=2)
    add_runs(tf_s2, [("30 cây Test: QWK = 0.7283, r = 0.7645 (96.7% lệch ≤ 1 bậc); 120 cặp Test: Stance κ = 0.4621, Công kích κ = 0.7103.", FONT_UI, 12.2, C_MUTED, False)], space_after=2)

    add_textbox(s2, 5.85, 1.38, 6.78, 0.28, "DỮ LIỆU CHÍNH THỨC (V1) & MỞ RỘNG TRANH LUẬN SÂU (V2)", font=FONT_MONO, size=10.2, color=C_BLUE, bold=True)
    tbl_s2 = s2.shapes.add_table(8, 3, Inches(5.85), Inches(1.74), Inches(6.78), Inches(4.86)).table
    for ci, cw in enumerate([2.58, 2.10, 2.10]):
        tbl_s2.columns[ci].width = Inches(cw)
    rows_s2 = [
        ("Tiêu chí dữ liệu", "VN (Reddit + vn_v2)", "EN (PHEME + en_debate)"),
        ("Cửa sổ sớm / điều kiện lọc", "K = 20 / ≥ 25 BL", "K = 10 / ≥ 15 BL (PHEME)"),
        ("Số chuỗi đạt chuẩn", "1,500 + 200 (vn_v2)", "2,664 + 200 (en_debate)"),
        ("Nút / Cạnh (tập chính V1)", "87,820 / 86,320", "101,342 / 94,917"),
        ("Phân hoạch (Train/Val/Test)", "1,050 / 225 / 225", "1,786 / 544 / 334"),
        ("Cô lập chống rò rỉ", "1,496 cụm 30 ngày", "9 sự kiện + 5-fold LOO"),
        ("Độ sâu / Thời gian sống TB", "44 BL / 95.2 giờ", "20 BL / 5.1h (en_deb 11.0 tầng)"),
        ("Chép thô (r / R²) & IAA cây", "0.022 / −3.20 · QWK 0.728", "0.331 / −0.30 · RumourEval"),
    ]
    for ri, row in enumerate(rows_s2):
        is_hdr = ri == 0
        is_last = ri == len(rows_s2) - 1
        bg = C_TINT_HDR if is_hdr else (C_TINT_HI if is_last else (C_TINT_ALT if ri % 2 == 1 else C_PAPER))
        for ci, val in enumerate(row):
            fg = C_CRIMSON if (is_last and ci == 1) else C_INK
            style_booktabs_cell(
                tbl_s2.cell(ri, ci), val, bg=bg, fg=fg,
                font=FONT_UI if (ci == 0 or is_hdr) else FONT_MONO,
                size=11.8 if not is_hdr else 12.2,
                bold=(is_hdr or is_last or ci == 0),
                align=PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER,
                is_header=is_hdr, is_last=is_last,
            )
    set_notes(
        s2,
        "Ghi chú: Toàn bộ định danh tác giả được băm SHA-256 kèm muối bí mật (SBIF_HASH_SALT) và che PII. Tập en_debate (200 chuỗi, 22,979 nút, độ sâu TB 11.02 tầng) cho thấy 99.82% cạnh nối tắt qua nút [deleted] mang rủi ro đảo dấu, dẫn tới giải pháp Neutral Bridge ở V2."
    )

    # =========================================================================
    # SLIDE 3 (CORE): PIPELINE 4 CHẶNG + MODEL THẦY V1->V2 + CÔ LẬP PHÂN ĐOẠN
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_chrome(s3, 3, "2 · Quy trình 4 Chặng, Cô lập Phân đoạn & Model Thầy", "Tách khâu đọc chữ, cô lập nhánh thù địch và nâng cấp Model Thầy Qwen2.5-3B LoRA")

    add_picture_fit(s3, ASSETS / "chart_s3_pipeline_v2.png", 0.70, 1.28, 11.93, 4.26, name="anim_fade_arch")
    add_rule(s3, 0.70, 5.66, 11.93, 0.011, C_HAIR)

    takeaways_s3 = [
        ("Cô lập phân đoạn 2D", C_BLUE, "Đầu lập trường đọc cặp [Cha → Con]; đầu thù địch chỉ đọc riêng Con — không lây chửi bậy từ bình luận cha."),
        ("Model Thầy V1 → V2", C_CRIMSON, "Thay NLI zero-shot (κ=0.10) bằng Qwen2.5-3B LoRA đơn token [A,B,C]: đọc logits 1 lượt, 0 lỗi định dạng."),
        ("Đầu ra liên kết Tầng 1–2 & 10k", C_TEAL, "Dự báo cây sớm K=20, đánh giá 7 lớp 1 bài viết, quét Mega-Thread 10,000 BL và nối bản đồ 13.7K users."),
    ]
    for i, (h, col, d) in enumerate(takeaways_s3):
        tx = 0.70 + i * 4.10
        if i > 0:
            add_rule(s3, tx - 0.16, 5.80, 0.011, 0.96, C_HAIR)
        add_textbox(s3, tx, 5.76, 3.74, 0.30, h, font=FONT_UI, size=13.5, color=col, bold=True)
        add_textbox(s3, tx, 6.10, 3.74, 0.72, d, font=FONT_UI, size=12.2, color=C_MUTED, line_spacing=1.20)

    set_notes(
        s3,
        "Điểm nhấn: Trả lời trực diện câu hỏi thầy Quý về đầu vào/ra: JSONL -> nodes/edges.parquet -> nlp_features.pt (768D SpanPool + 10D tọa độ nhân quả = 778D nút; 8D nhịp cụm; cạnh 2D [s_uv, h_uv]) -> SBi-FAGAT (64D, 137K tham số). V2 nâng cấp khâu gán nhãn cạnh s_uv bằng Single-Token [A, B, C] LoRA trên Qwen2.5-3B-Instruct."
    )

    # =========================================================================
    # SLIDE 4 (CORE): TRỰC GIÁC SBi-FAGAT & HÀM MẤT MÁT BẰNG LỜI
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_chrome(s4, 4, "2 · Cơ chế SBi-FAGAT & Trực giác Hàm Mất Mát", "Van có dấu tách hai phe thay vì trộn trung bình; giải thích học bằng lời")

    add_picture_fit(s4, ASSETS / "chart_s4_intuition.png", 0.70, 1.26, 11.93, 4.18, name="anim_fade_intuition")
    add_rule(s4, 0.70, 5.56, 11.93, 0.011, C_HAIR)

    add_textbox(s4, 0.70, 5.66, 8.20, 0.26, "PHÂN ĐỊNH RÕ PHẦN KẾ THỪA & PHẦN NHÓM 11 TỰ THIẾT KẾ", font=FONT_MONO, size=10.2, color=C_BLUE, bold=True)
    add_textbox(
        s4, 0.70, 5.94, 8.20, 0.85,
        "Kế thừa backbone ngôn ngữ (ViSoBERT, mDeBERTa, Qwen2.5) & nguyên lý truyền 2 chiều / van âm dương. Nhóm tự thiết kế: SpanPool gắn bài gốc, cô lập nhánh thù địch, van lập trường + van kích thích, Camp Dipole, nhánh β-NLL & Neutral Bridge.",
        font=FONT_UI, size=11.8, color=C_INK, line_spacing=1.20
    )
    add_rule(s4, 9.10, 5.66, 0.015, 1.05, C_HAIR)
    add_textbox(s4, 9.32, 5.66, 3.31, 0.26, "PHƯƠNG TRÌNH TOÁN CHI TIẾT", font=FONT_MONO, size=10.2, color=C_AMBER, bold=True)
    add_textbox(
        s4, 9.32, 5.94, 3.31, 0.75,
        "Toàn bộ 5 công thức lõi (γ_uv, α_exc, Dir-GNN, y_polar, β-NLL, PPI++) nằm ở Phụ lục A (Slide 11) khi Hội đồng hỏi sâu.",
        font=FONT_UI, size=11.8, color=C_MUTED, line_spacing=1.20
    )

    set_notes(
        s4,
        "Giải thích trực giác 2 kênh: Kênh 1 (van γ_uv ∈ (-1,1)) đảo dấu khi phản đối để 2 phe không bị GCN trộn thành cục xám; Kênh 2 (van α_exc ∈ (0,1)) cộng dồn độ nóng bất kể khen hay chê để đoán đúng quy mô bùng nổ. Khi cần công thức bật Slide 11."
    )

    # =========================================================================
    # SLIDE 5 (CORE): KẾT QUẢ V1 TRUNG THỰC & CẢNH BÁO SỚM K=20
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_chrome(s5, 5, "3 · Kết quả Thực nghiệm V1 (5 Seeds) [ĐÃ ĐO THẬT]", "SBi-FAGAT dẫn 3/3 cảnh báo sớm K=20 & tin đồn PHEME; thừa nhận chỗ thua Ridge")

    add_picture_fit(s5, ASSETS / "chart_s5_regimes.png", 0.70, 1.30, 11.93, 3.92, name="anim_fade_chart5")
    add_rule(s5, 0.70, 5.34, 11.93, 0.011, C_HAIR)

    regimes = [
        ("1 · Cảnh báo sớm K=20 (VN Test)", C_CRIMSON, "Dẫn 3/3 tác vụ về PR-AUC (0.393 / 0.677 / 0.391) & Val-F1; Ridge nhỉnh hơn ở ROC bài lớn/bùng nổ (0.808 / 0.902)."),
        ("2 · Tin đồn PHEME (Lệch lớp)", C_BLUE, "Đứng #1 Accuracy 63.4% (+17.0 pp trên lớp đa số), nhưng ở Macro-F1 (0.341) Ridge/LightGBM vẫn cao hơn (0.415 / 0.391)."),
        ("3 · Cây nông vs Cụm & Tầng 2", C_TEAL, "Trên cây ≤ 21 câu & Temporal Holdout, Ridge thắng điểm thô; trên 39-Cluster VN SBi-FAGAT đạt #1 r=0.3547; Tier2Prior tăng +29.6% R² PHEME."),
    ]
    for ri, (rh, rc, rd) in enumerate(regimes):
        rx = 0.70 + ri * 4.08
        if ri > 0:
            add_rule(s5, rx - 0.16, 5.48, 0.011, 1.32, C_HAIR)
        add_textbox(s5, rx, 5.44, 3.76, 0.30, rh, font=FONT_UI, size=13.2, color=rc, bold=True, name=f"anim_fade_r{ri}")
        add_textbox(s5, rx, 5.78, 3.76, 1.06, rd, font=FONT_UI, size=12.0, color=C_MUTED, line_spacing=1.20)

    set_notes(
        s5,
        "Điểm ăn tiền trước TS. Trần Quang Quý: không giấu bất kỳ số hòa/thua nào trên V1. Nhấn mạnh 3/3 cảnh báo sớm PR-AUC (quan trọng khi lớp Viral chỉ chiếm 8.44% tập Test) và #1 VN Cluster r=0.3547."
    )

    # =========================================================================
    # SLIDE 6 (CORE): ABLATION + COUNTERFACTUAL MECHANISM
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_chrome(s6, 6, "3 · Giải phẫu Cơ chế & Phản chứng [ĐÃ ĐO THẬT]", "Kiến trúc hoạt động đúng thiết kế; tắt cạnh V1 nhích +0.0042 vì nhiễu NLI", place_top_spine=False)
    add_rule(s6, 6.72, 1.32, 0.025, 4.10, C_CRIMSON, name="!!Spine")

    add_picture_fit(s6, ASSETS / "chart_s6_ablation.png", 0.70, 1.30, 5.84, 4.15, name="anim_fade_ablation")
    add_picture_fit(s6, ASSETS / "chart_s7_counterfactual.png", 6.94, 1.34, 5.69, 4.06, name="anim_fade_cf")

    add_rule(s6, 0.70, 5.56, 11.93, 0.011, C_HAIR)
    findings_s6 = [
        ("Cắt khối cấu trúc làm sụt điểm:", C_BLUE, "Bỏ nhịp bùng nổ giảm −0.0249, bỏ Dir-GNN giảm −0.0195 (R²_polar VN 0.0721 → 0.0526)."),
        ("Phản chứng giữ nguyên trọng số:", C_TEAL, "Cổng |γ| tập trung 1.72×–2.07× ở cạnh nóng; trung hòa cạnh phản đối kéo phân cực giảm −14.4% đến −15.8% SD."),
        ("Chỉ thẳng nút thắt ở nhãn V1:", C_CRIMSON, "Tắt cả 2 tín hiệu cạnh V1 làm điểm nhích +0.0042 vì 62.97% cạnh công kích bị NLI đẩy sai sang phản đối."),
    ]
    for fi, (fh, fc, fd) in enumerate(findings_s6):
        fx = 0.70 + fi * 4.08
        if fi > 0:
            add_rule(s6, fx - 0.16, 5.68, 0.011, 1.12, C_HAIR)
        add_textbox(s6, fx, 5.66, 3.76, 0.30, fh, font=FONT_UI, size=13.2, color=fc, bold=True)
        add_textbox(s6, fx, 5.98, 3.76, 0.84, fd, font=FONT_UI, size=12.0, color=C_MUTED, line_spacing=1.20)

    set_notes(
        s6,
        "Câu chuyện logic nối giữa Slide 6 -> Slide 9: Ablation thấy w/o Edge nhỉnh nhẹ +0.0042, nhưng phản chứng giữ nguyên trọng số chứng minh mạng CÓ dùng cạnh (-15.8% SD). Suy ra lỗi nằm ở đầu vào cạnh NLI V1 chứ không phải kiến trúc GNN."
    )

    # =========================================================================
    # SLIDE 7 (CORE · DARK BREAK): BETA-NLL UNCERTAINTY
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_chrome(s7, 7, "3 · Tự nhận 'Ca khó' β-NLL [ĐÃ ĐO THẬT]", "Từ chối 30% ca bất định nhất giảm 30.8% sai số quy mô và 13.5% sai số chia rẽ", dark=True, place_top_spine=False)
    add_rule(s7, 4.78, 1.36, 0.030, 5.28, C_DARK_CRIMSON, name="!!Spine")

    add_textbox(s7, 0.70, 1.40, 3.85, 0.72, "−30.8%", font=FONT_UI, size=48.0, color=C_DARK_TEAL, bold=True, name="anim_fade_u1")
    add_textbox(s7, 0.70, 2.18, 3.85, 0.66, "Giảm MSLE quy mô VN khi giữ 70% ca tự tin (PHEME giảm −26.6%; độ phủ tin cậy PICP@90% đạt 89.3%–94.4%).", font=FONT_UI, size=12.8, color=C_DARK_INK, line_spacing=1.22)

    add_rule(s7, 0.70, 2.96, 3.85, 0.011, C_DARK_HAIR)

    add_textbox(s7, 0.70, 3.08, 3.85, 0.72, "−13.5%", font=FONT_UI, size=48.0, color=C_DARK_CRIMSON, bold=True, name="anim_fade_u2")
    add_textbox(s7, 0.70, 3.86, 3.85, 0.66, "Giảm RMSE phân cực VN (ρ = 0.201) sau khi mở khóa cận dưới polar_logvar ∈ [−11, −2] khớp độ lệch chuẩn thật.", font=FONT_UI, size=12.8, color=C_DARK_INK, line_spacing=1.22)

    add_rule(s7, 0.70, 4.68, 3.85, 0.011, C_DARK_HAIR)

    add_textbox(
        s7, 0.70, 4.84, 3.85, 1.85,
        "Giới hạn trung thực trên tin nóng PHEME (K=10):\nSpearman ρ phân cực chỉ đạt 0.021 (dù RMSE đuôi giảm −14.3%), và R²_polar VN giảm từ 0.0761 xuống 0.0460 khi bật đầu bất định — cho thấy cần giữ người duyệt ở tin nóng.",
        font=FONT_UI, size=12.2, color=C_DARK_MUTED, line_spacing=1.22
    )

    add_picture_fit(s7, ASSETS / "chart_s8_uncertainty_dark.png", 4.98, 1.36, 7.68, 5.28, name="anim_fade_uchart")
    set_notes(
        s7,
        "Sàn cũ exp(-3) ~ 0.050 lớn hơn std thật của y_polar (~0.040) nên σ bão hòa. Mở khóa về [-11, -2] giúp VN phân biệt rõ ca dễ/khó (ρ = 0.201)."
    )

    # =========================================================================
    # SLIDE 8 (CORE): TIER 2 SOCIOLOGY + 11 MODELS CAUSALTGN-LINK
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_chrome(s8, 8, "3 · Tầng 2: Bản đồ Cộng đồng & 11 Mô hình Link [ĐÃ ĐO THẬT]", "VN đa phe mở (Davis 94.1%, RWC −0.09); CausalTGN-Link dẫn đầu Unseen VN", place_top_spine=False)

    add_picture_fit(s8, ASSETS / "chart_s8_macro_11models.png", 0.70, 1.30, 11.93, 3.55, name="anim_fade_mchart")
    add_rule(s8, 0.70, 4.94, 11.93, 0.025, C_CRIMSON, name="!!Spine")

    add_textbox(s8, 0.70, 5.06, 5.75, 0.26, "SO SÁNH HÌNH HỌC XÃ HỘI GIỮA HAI NỀN TẢNG", font=FONT_MONO, size=10.5, color=C_BLUE, bold=True)
    tb_l8 = add_textbox(s8, 0.70, 5.36, 5.75, 1.50, name="anim_fade_ml")
    tf_l8 = tb_l8.text_frame
    add_runs(tf_l8, [("• VN Reddit (13,718 người):", FONT_UI, 12.6, C_INK, True), (" Cân bằng yếu Davis 94.05% (p=0.0099), RWC = −0.0925, Q_signed = 0.1988 ngang null (p=0.333) → đa phe tranh luận chéo (+19.1 pp).", FONT_UI, 12.0, C_MUTED, False)], first_para=True, space_after=6)
    add_runs(tf_l8, [("• Twitter PHEME (36,606 hoạt động):", FONT_UI, 12.6, C_INK, True), (" Chia 2 phe theo sự kiện với RWC = +0.3181 và chênh lệch đối đầu liên phe +54.5 pp (60.6% vs 6.0%).", FONT_UI, 12.0, C_MUTED, False)], space_after=2)

    add_rule(s8, 6.66, 5.06, 0.011, 1.72, C_HAIR)
    add_textbox(s8, 6.88, 5.06, 5.75, 0.26, "11 MÔ HÌNH DỰ BÁO LIÊN KẾT CÓ DẤU (BỔ SUNG CAUSALTGN-LINK)", font=FONT_MONO, size=10.2, color=C_CRIMSON, bold=True)
    tb_r8 = add_textbox(s8, 6.88, 5.36, 5.75, 1.50, name="anim_fade_mr")
    tf_r8 = tb_r8.text_frame
    add_runs(tf_r8, [("• CausalTGN-Link dẫn 3/3 Unseen VN:", FONT_UI, 12.6, C_INK, True), (" ROC 0.5884 / PR 0.8333 / F1 0.5467 (std ±0.012 vs ±0.104), PR chung 0.8488, Macro-F1 PHEME 0.6520.", FONT_UI, 12.0, C_MUTED, False)], first_para=True, space_after=6)
    add_runs(tf_r8, [("• Lưu ý trung thực trên nhãn V1:", FONT_UI, 12.6, C_INK, True), (" 0/24 cặp chưa đạt Holm–Bonferroni (p_adj=1.00 VN; ≥0.437 PHEME) và CausalTGN stem dùng dropout 0.25 vs 0.10.", FONT_UI, 12.0, C_MUTED, False)], space_after=2)

    set_notes(
        s8,
        "Ghi chú: Tầng 2 chứng minh VN không phải 'phòng vang 2 cực' nhờ Null-Graph Gómez (Q=0.1988 vs null 0.1977) và fallback all_adj trong RWC (5,925 cạnh dương < 10,475 đỉnh WCC). Trên V1, CausalTGN-Link thắng ổn định Unseen-User nhưng chưa vượt Holm-Bonf vì ~80% cạnh VN V1 bị nhiễu âm."
    )

    # =========================================================================
    # SLIDE 9 (CORE): MODEL THẦY V2 (ĐÃ ĐO THẬT vs MỤC TIÊU DỰ KIẾN)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_chrome(s9, 9, "4 · Model Thầy V2: Đã đo thật vs Mục tiêu Dự kiến", "Qwen2.5-3B LoRA vượt Frontier trên 30 cây (r=0.350), đánh bại mDeBERTa 6k FAIL", place_top_spine=False)
    add_rule(s9, 7.62, 1.32, 0.025, 5.38, C_CRIMSON, name="!!Spine")

    add_picture_fit(s9, ASSETS / "chart_s9_v2_gate2_updated.png", 0.70, 1.34, 6.76, 3.85, name="anim_fade_gate2")
    add_rule(s9, 0.70, 5.28, 6.76, 0.011, C_HAIR)
    tb_l9 = add_textbox(s9, 0.70, 5.38, 6.76, 1.38, name="anim_fade_err")
    tf_l9 = tb_l9.text_frame
    add_runs(tf_l9, [("• Tại sao mô hình nhỏ thất bại:", FONT_UI, 12.4, C_CRIMSON, True), (" Chưng cất 1k–3k sụp trên Test (κ=0.10–0.17); ViANLI bị âm (κ=−0.036); train đủ 6,000 cặp sạch trên mDeBERTa-v3 279M vẫn FAIL (κ=0.1354, r=−0.0325, đảo cực tăng lên 85.7%).", FONT_UI, 11.8, C_MUTED, False)], first_para=True, space_after=6)
    add_runs(tf_l9, [("• Vì sao Qwen2.5-3B [A,B,C] giải được:", FONT_UI, 12.4, C_TEAL, True), (" LLM 3B phân giải được 'ai chửi ai', đọc logits 3 token [A,B,C] trong 1 lượt forward → cứu 6/7 ca chửi bên thứ 3 (đảo cực 57.1% → 14.3%).", FONT_UI, 11.8, C_MUTED, False)], space_after=2)

    # Right column split strictly into Measured V2 vs Projected V2
    add_rect(s9, 7.82, 1.34, 4.81, 2.74, fill=C_TINT_OK, line=C_TEAL, line_pt=1.2)
    add_textbox(s9, 7.98, 1.44, 4.50, 0.26, "[ĐÃ ĐO THẬT V2 — HELD-OUT TEST & KAGGLE]", font=FONT_MONO, size=9.8, color=C_TEAL, bold=True)
    tb_r9a = add_textbox(s9, 7.98, 1.76, 4.50, 2.24)
    tf_r9a = tb_r9a.text_frame
    add_runs(tf_r9a, [("• EN Qwen2.5-3B LoRA (PASS Gate):", FONT_UI, 12.0, C_INK, True), (" RumourEval Test 1,675 cặp đạt κ=0.3253, F1=0.5313, Acc=86.45% (vượt V1 −0.015).", FONT_UI, 11.5, C_MUTED, False)], first_para=True, space_after=6)
    add_runs(tf_r9a, [("• VN Qwen2.5-3B LoRA 6k (Cell 4):", FONT_UI, 12.0, C_INK, True), (" 30 cây Test đạt r=0.3500 (vượt ngưỡng ≥0.25 & Frontier 0.3348); Test120 κ=0.3640 (78.8% trần IAA người 0.462), F1=0.5691, flip 1/7.", FONT_UI, 11.5, C_MUTED, False)], space_after=6)
    add_runs(tf_r9a, [("• Lưu adapter an toàn:", FONT_UI, 12.0, C_INK, True), (" Dừng đúng cổng 0.40 vì thiếu 0.036, bảo toàn checkpoint 1.91 GB.", FONT_UI, 11.5, C_MUTED, False)], space_after=2)

    add_rect(s9, 7.82, 4.24, 4.81, 2.46, fill=C_TINT_HI, line=C_AMBER, line_pt=1.2)
    add_textbox(s9, 7.98, 4.34, 4.50, 0.26, "[MỤC TIÊU DỰ KIẾN V2 + CĂN CỨ]", font=FONT_MONO, size=9.8, color=C_AMBER, bold=True)
    tb_r9b = add_textbox(s9, 7.98, 4.66, 4.50, 1.96)
    tf_r9b = tb_r9b.text_frame
    add_runs(tf_r9b, [("1. Vượt nốt +0.036 cổng cặp:", FONT_UI, 12.0, C_INK, True), (" Hòa giải bất đồng 120 cặp vàng / scale 7B → kỳ vọng κ ≥ 0.55, r ≥ 0.45 (căn cứ Val κ=0.5440 & Frontier 0.5627).", FONT_UI, 11.4, C_MUTED, False)], first_para=True, space_after=6)
    add_runs(tf_r9b, [("2. Chấm lại & PPI++ độc lập:", FONT_UI, 12.0, C_INK, True), (" Chấm toàn tập kèm Neutral Bridge + hiệu chuẩn PPI++ trên 11,974 cặp chưa gán nhãn độc lập.", FONT_UI, 11.4, C_MUTED, False)], space_after=6)
    add_runs(tf_r9b, [("3. Tái chạy GNN Tầng 1–2:", FONT_UI, 12.0, C_INK, True), (" Kỳ vọng SBiFAGAT Full thắng w/o Edge và CausalTGN-Link vượt Holm–Bonf.", FONT_UI, 11.4, C_MUTED, False)], space_after=2)

    set_notes(
        s9,
        "Trình bày cực kỳ minh bạch trước TS. Trần Quang Quý: Test120 đạt 0.3640 so với trần đồng thuận 2 người thật là 0.4621 tức đã đạt ~78.8% giới hạn người, còn 30 cây (1,895 cạnh) đạt r=0.3500 vượt cả Frontier Pro Pilot (0.3348). Tuy nhiên nhóm vẫn tôn trọng cổng Go/No-Go tự đặt (0.40) nên chưa chạy PPI++/retrain vội."
    )

    # =========================================================================
    # SLIDE 10 (CORE · DARK FINALE): 7-LAYER ARTICLE AUDIT, 10K SCANNER & DEMO
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_chrome(s10, 10, "5 · Đánh giá 1 Bài viết 7 Lớp, Quét 10k (V1→V2) & Đóng góp", "Từ 1 bài báo VnExpress đến siêu chuỗi 10,000 bình luận: Demo 3 Tab minh bạch", dark=True, place_top_spine=False)

    # Left: Real 3-tab Demo screenshot
    add_picture_fit(s10, ASSETS / "demo_live_preview.png", 0.70, 1.32, 6.20, 3.85, border=C_DARK_HAIR, name="anim_fade_demo_live")
    add_textbox(
        s10, 0.70, 5.26, 6.20, 0.82,
        "Demo Web 3 Tab (127.0.0.1:8765): Tab 1 chạy checkpoint thật (mặc định vn_1mll5hs: dự báo 37.8 vs 34 BL, β-NLL tin cậy cao) + báo sống VnExpress / Dân Trí / Tuổi Trẻ; Tab 2 CausalTGN-Link; Tab 3 cơ chế & PPI++ mô phỏng tách biệt.",
        font=FONT_UI, size=11.4, color=C_DARK_MUTED, line_spacing=1.20
    )

    # Right top: 7-layer full article & Mega-Thread 10k V1 -> V2
    add_rule(s10, 7.10, 1.32, 0.025, 4.76, C_DARK_CRIMSON, name="!!Spine")
    add_textbox(s10, 7.32, 1.30, 5.30, 0.26, "ĐÁNH GIÁ 1 BÀI VIẾT 7 LỚP & QUÉT 10,000 BL (V1 → V2)", font=FONT_MONO, size=10.0, color=C_DARK_TEAL, bold=True)
    tb_10r = add_textbox(s10, 7.32, 1.60, 5.30, 2.38, name="anim_fade_k10")
    tf_10r = tb_10r.text_frame
    add_runs(tf_10r, [("• Đánh giá trọn vẹn 1 bài viết (7 lớp):", FONT_UI, 12.2, C_DARK_INK, True), (" Quy mô + Chia rẽ sớm + Tin đồn + Ca khó β-NLL + Chủ đề Yin + Tách tranh luận so sánh 'X vs Y' (0.090 → 0.677 trên VinFast vs Dat Bike) + Nhánh nóng Top-|γ| & cầu nối user Tầng 2.", FONT_UI, 11.4, C_DARK_MUTED, False)], first_para=True, space_after=6)
    add_runs(tf_10r, [("• Quét siêu chuỗi 10,000 bình luận (39.05s):", FONT_UI, 12.2, C_DARK_INK, True), (" V1 lấy mẫu phân tầng 10 phân vị (600/9,656 cạnh) + Bootstrap 95% CI [0.135, 0.149] + Path Contraction.", FONT_UI, 11.4, C_DARK_MUTED, False)], space_after=6)
    add_runs(tf_10r, [("• Nâng cấp Quét 10k ở V2 [MỤC TIÊU V2]:", FONT_UI, 12.2, C_DARK_AMBER, True), (" Gắn Qwen2.5-3B (giảm lật dấu 57%→14%), Neutral Bridge qua nút xóa sâu, và PPI++ bỏ lệch ước lượng trên 10k BL.", FONT_UI, 11.4, C_DARK_MUTED, False)], space_after=2)

    add_rule(s10, 7.32, 4.06, 5.30, 0.011, C_DARK_HAIR)
    add_textbox(s10, 7.32, 4.18, 5.30, 0.24, "4 ĐÓNG GÓP CHÍNH (KHÔNG PHÓNG ĐẠI SỐ LIỆU)", font=FONT_MONO, size=10.0, color=C_DARK_CRIMSON, bold=True)
    contribs_10 = [
        ("01", "Kiến trúc Hai tầng + Cầu nối T1→T2", "3/3 PR-AUC K=20; Acc PHEME 63.4%; CausalTGN-Link dẫn đầu Unseen VN."),
        ("02", "Kiểm soát Bất định β-NLL", "Giảm −30.8% MSLE VN & −13.5% RMSE chia rẽ; giữ người duyệt ở tin nóng."),
        ("03", "Đánh giá 1 Bài 7 Lớp & Quét 10k", "Chạy thực chiến báo VN, tách 2 phe so sánh, lấy mẫu phân tầng 10,000 BL."),
        ("04", "Chẩn đoán IAA & Model Thầy V2", "QWK 0.728; mDeBERTa 6k FAIL → Qwen3B đạt 30-cây r=0.350 & EN PASS 0.325."),
    ]
    for i, (num, h, d) in enumerate(contribs_10):
        cy = 4.46 + i * 0.41
        add_textbox(s10, 7.32, cy, 0.42, 0.28, num, font=FONT_MONO, size=11.0, color=C_DARK_TEAL, bold=True)
        add_textbox(s10, 7.72, cy, 4.90, 0.38, f"{h}: {d}", font=FONT_UI, size=10.6, color=C_DARK_INK, line_spacing=1.10)

    add_rule(s10, 0.70, 6.20, 11.93, 0.028, C_DARK_CRIMSON)
    add_textbox(
        s10, 0.70, 6.34, 11.93, 0.38,
        "Kính mời TS. Trần Quang Quý & Hội đồng xem Live Demo Web 3 Tab (127.0.0.1:8765) trong 2 phút và đặt câu hỏi phản biện.",
        font=FONT_UI, size=13.5, color=C_DARK_INK, bold=True, align=PP_ALIGN.CENTER
    )
    set_notes(
        s10,
        "Hết 8 phút slide — bấm Alt+Tab sang trình duyệt mở sẵn http://127.0.0.1:8765/ cho Live Demo 2 phút (Tab 1 vn_1mll5hs -> vn_1nkddei -> VnExpress -> Tab 2 CausalTGN-Link -> Tab 3 GCN vs SBi-FAGAT & PPI++)."
    )

    # =========================================================================
    # SLIDE 11 (APPENDIX A): EXACT MATHEMATICAL FORMULATION VAULT
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_chrome(s11, 11, "Phụ lục A · Hệ Phương trình Toán học Chi tiết", "5 công thức lõi: Van có dấu, Dir-GNN, Mục tiêu y_polar, β-NLL & Ước lượng PPI++", is_appendix=True, place_top_spine=False)
    add_rule(s11, 8.04, 1.36, 0.025, 5.30, C_AMBER, name="!!Spine")

    add_picture_fit(s11, ASSETS / "chart_s4_math_gates.png", 0.70, 1.36, 7.18, 5.30, name="anim_fade_math")

    add_textbox(s11, 8.26, 1.38, 4.37, 0.26, "CHI TIẾT TRIỂN KHAI & CÔNG THỨC V2", font=FONT_MONO, size=10.2, color=C_BLUE, bold=True)
    tb_a = add_textbox(s11, 8.26, 1.72, 4.37, 4.95)
    tf_a = tb_a.text_frame
    app_a = [
        ("• Đầu vào nút (778D -> 64D):", "SpanPool 768D (chiếu 48D) + 10D tọa độ nhân quả (chiếu 16D); thêm 8D thống kê nhịp cụm ở tầng readout."),
        ("• Chuẩn hóa bất đối xứng:", "Đảo ngược hướng ở luồng Dưới-lên (BU) với cổng trộn chéo tanh(η_l) từng tầng và neo gốc ε = 0.5."),
        ("• Công thức y_polar (t > K):", "0.5·min(1, √Var(s_aligned)) + 0.5·min(1, 2√((n/(n−1))·m_+·m_-)) ∈ [0, 1]."),
        ("• Giới hạn β-NLL (β = 0.5):", "logvar quy mô ∈ [-6, 3], logvar phân cực ∈ [-11, -2]; detach() vector & sai số."),
        ("• Bộ ước lượng PPI++:", "θ_PPI++(λ) = mean(Y_gold) + λ·(mean(f_unlabeled) − mean(f_gold)) trên N = 11,974 cặp độc lập."),
    ]
    for i, (ah, ab) in enumerate(app_a):
        add_runs(tf_a, [(ah + " ", FONT_UI, 12.0, C_INK, True), (ab, FONT_UI, 11.4, C_MUTED, False)], first_para=(i == 0), space_after=10, line_spacing=1.18)
    set_notes(s11, "Phụ lục A bật khi Hội đồng hỏi chính xác công thức toán, chiều vector 778D->64D, tham số β-NLL hoặc công thức PPI++.")

    # =========================================================================
    # SLIDE 12 (APPENDIX B): FULL 17 TIER-1 & 11 TIER-2 BENCHMARK VAULT
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_chrome(s12, 12, "Phụ lục B · Bảng Đối chuẩn Đại diện (5 Seeds)", "Đối chiếu trích từ 17 mô hình Tầng 1 & 11 mô hình Tầng 2 (gồm CausalTGN-Link)", is_appendix=True)

    tbl_s12b = s12.shapes.add_table(9, 7, Inches(0.70), Inches(1.30), Inches(11.93), Inches(3.84)).table
    for ci, cw in enumerate([2.55, 1.38, 1.48, 1.56, 1.48, 1.74, 1.74]):
        tbl_s12b.columns[ci].width = Inches(cw)
    rows_s12b = [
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
    for ri, row in enumerate(rows_s12b):
        is_hdr = ri == 0
        is_our = ri >= 6
        bg = C_TINT_HDR if is_hdr else (C_TINT_HI if is_our else (C_TINT_ALT if ri % 2 == 1 else C_PAPER))
        for ci, val in enumerate(row):
            fg = C_CRIMSON if (is_our and ci == 0) else C_INK
            style_booktabs_cell(
                tbl_s12b.cell(ri, ci), val, bg=bg, fg=fg,
                font=FONT_UI if (ci == 0 or is_hdr) else FONT_MONO,
                size=10.8 if ri > 0 else 11.2,
                bold=(is_hdr or is_our),
                align=PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER,
                is_header=is_hdr, is_last=(ri == 8),
            )

    add_textbox(
        s12, 0.70, 5.26, 11.93, 1.56,
        "* Ghi chú minh bạch: (1) Hàng 1 cột 6 là Calibrated Early-K Persistence; cột 7 hàng 1 & 4 là PriorPairSignPersistence (0.5907 / 0.5755) và SDGNN Proxy (0.5821 / 0.5762). "
        "(2) CasCN, CasFlow, SiGAT cài đặt dạng adapted proxies đồng dung lượng d=64. "
        "(3) Bảng Tầng 2 chuẩn 11 mô hình (*_tgn_v1.json): CausalTGN-Link dẫn #1 VN Unseen (0.5884 / PR 0.8333 / F1 0.5467), PR chung 0.8488, PHEME Macro-F1 0.6520 (0/24 Holm–Bonf trên V1; CausalTGN stem dùng dropout 0.25 vs 0.10).",
        font=FONT_UI, size=10.8, color=C_MUTED, line_spacing=1.18
    )
    set_notes(s12, "Phụ lục B tổng hợp trung thực các con số chính xác từ results/*.json và summary_signed_link_*_tgn_v1.md.")

    # =========================================================================
    # SLIDE 13 (APPENDIX C): COMPLETE AUDIT LEDGER (DUAL-HUMAN IAA, 6K CTRL, NULL, UPFD)
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    add_chrome(s13, 13, "Phụ lục C · Sổ Kiểm toán Toàn diện [ĐÃ ĐO THẬT]", "Dual-Human IAA, đối chứng mDeBERTa 6k FAIL, Router GPU, Gómez Null & UPFD", is_appendix=True)

    tbl_s13 = s13.shapes.add_table(8, 5, Inches(0.70), Inches(1.32), Inches(11.93), Inches(3.64)).table
    for ci, cw in enumerate([2.95, 1.15, 2.00, 2.15, 3.68]):
        tbl_s13.columns[ci].width = Inches(cw)
    rows_s13 = [
        ("Tập kiểm toán độc lập", "Số mẫu", "Dual-Human IAA", "Hiệu năng Máy", "Kết luận chẩn đoán"),
        ("VN Thử nghiệm (Pilot)", "20 cặp", "Stance κ 0.685 · Host 0.460", "V1 κ 0.542 · ρ 0.586", "Trần NLI V1 trên câu sạch ít tiếng lóng."),
        ("VN Test Lập trường (V1 vs Qwen3B)", "120 cặp", "κ 0.4621 (quad 0.5583)", "V1 0.100 → Qwen3B 0.364", "Qwen3B đạt 78.8% trần người; flip 57.1% → 14.3%."),
        ("VN Test Công kích (ViSoBERT)", "120 cặp", "κ 0.7103 (94.2% khớp)", "AUC 0.9841 · Prec 21.3%", "Recall 1.00 nhưng dư báo động dương tính (47/120)."),
        ("Chấm tay cấp cây VN (0–4)", "30 cây", "QWK 0.7283 · r 0.7645", "V1 0.028 → Qwen3B 0.350", "96.7% người lệch ≤ 1 bậc; Qwen3B vượt Frontier 0.335."),
        ("Đối chứng mDeBERTa-v3 6k (FP32)", "120 / 30", "Chuẩn Test VN", "κ 0.1354 · r −0.0325", "FAIL cứng Go/No-Go; đảo cực văng tục 6/7 = 85.7%."),
        ("RumourEval-2019 SDQC (V1 vs Qwen3B)", "1,675 cặp", "Gold SDQC", "V1 −0.015 → Qwen3B 0.325", "PASS cổng EN (Macro-F1 0.5313, Acc 86.45%)."),
        ("HostilityGatedTargetRouter", "53/140 cổng", "Audit hậu xử lý", "κ: 0.1000 → 0.0975", "Chỉ chuyển 1/53 ca & là dương tính giả (0/4 Sup+Unc)."),
    ]
    for ri, row in enumerate(rows_s13):
        is_hdr = ri == 0
        is_hi = ri in (2, 4, 5, 6)
        bg = C_TINT_HDR if is_hdr else (C_TINT_HI if is_hi else (C_TINT_ALT if ri % 2 == 1 else C_PAPER))
        for ci, val in enumerate(row):
            style_booktabs_cell(
                tbl_s13.cell(ri, ci), val, bg=bg, fg=C_INK,
                font=FONT_UI if (ci in (0, 4) or is_hdr) else FONT_MONO,
                size=10.6 if ri > 0 else 11.0,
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
        font=FONT_UI, size=11.4, color=C_MUTED, line_spacing=1.22
    )
    set_notes(s13, "Phụ lục C đầy đủ Dual-Human IAA, mDeBERTa 6k FAIL, EN Qwen3B PASS, VN Qwen3B 6k, Gómez Null và UPFD.")

    # =========================================================================
    # SLIDE 14 (APPENDIX D): ADRS, TOPIC ZERO-SHOT, TRAJECTORY & 10K SCANNER
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    add_chrome(s14, 14, "Phụ lục D · Quyết định Kỹ thuật (ADRs), Chủ đề & Quét 10k", "5 Quyết định Thiết kế, Phân loại Chủ đề kiểu Yin & Mở rộng Mega-Thread 10,000 BL", is_appendix=True, place_top_spine=False)
    add_rule(s14, 7.82, 1.36, 0.025, 5.30, C_AMBER, name="!!Spine")

    add_picture_fit(s14, ASSETS / "chart_s9_topic_large.png", 0.70, 1.34, 6.96, 4.30, name="anim_fade_tchart")
    add_textbox(
        s14, 0.70, 5.74, 6.96, 1.04,
        "• Chủ đề kiểu Yin (2019) + regex ranh giới từ đẩy Zero-Shot mDeBERTa từ 18.2% lên 58.0% toàn PHEME (Test-334: 70.4% Acc).\n"
        "• VN 8 chủ đề: Thời sự & Kinh tế phân cực cao nhất (~0.104); quỹ đạo chuỗi lớn (N=50 ≥100 BL toàn tập) tiếp tục leo thang đến K=35 (34% chuỗi).",
        font=FONT_UI, size=11.2, color=C_MUTED, line_spacing=1.20
    )

    add_textbox(s14, 8.04, 1.34, 4.59, 0.24, "5 QUYẾT ĐỊNH THIẾT KẾ CỐT LÕI (ADRs V1 → V2)", font=FONT_MONO, size=9.8, color=C_BLUE, bold=True)
    tb_14 = add_textbox(s14, 8.04, 1.64, 4.59, 3.30)
    tf_14 = tb_14.text_frame
    adrs = [
        ("ADR-01..03:", "Cắt cứng t ≤ K, SpanPool đóng băng, SHA-256 có muối, khóa live predictor khi thiếu checkpoint."),
        ("ADR-04..06:", "Tách 2 kênh γ/α + mở khóa polar_logvar ∈ [−11, −2] cho β-NLL (−30.8% MSLE)."),
        ("ADR-11:", "Bỏ chưng cất nhỏ/ViANLI → Single-Token [A,B,C] LoRA Qwen2.5-3B có cổng Go/No-Go."),
        ("ADR-12:", "Dual-Human IAA (QWK 0.728) + PPI++ trên tập độc lập 11,974 cặp (cấm dùng lại mẫu pilot)."),
        ("ADR-13:", "Mở rộng vn_v2 & en_debate với Neutral Bridge nút [deleted]; thêm CausalTGN-Link (11 mô hình)."),
    ]
    for i, (ah, ab) in enumerate(adrs):
        add_runs(tf_14, [(ah + " ", FONT_UI, 11.2, C_CRIMSON, True), (ab, FONT_UI, 10.9, C_MUTED, False)], first_para=(i == 0), space_after=5, line_spacing=1.16)

    add_rule(s14, 8.04, 5.02, 4.59, 0.011, C_HAIR)
    add_textbox(s14, 8.04, 5.12, 4.59, 1.62,
        "CHI TIẾT QUÉT MEGA-THREAD 10,000 BÌNH LUẬN:\n"
        "• V1 (Đã đo thật GTX 1660S): 39.05 s, lấy mẫu phân tầng 10 phân vị theo thời gian (600/9,656 cạnh), Bootstrap 95% CI [0.1349, 0.1493], giữ GNN K=20.\n"
        "• V2 (Mục tiêu nâng cấp): Đổi bộ chấm cạnh sang Qwen2.5-3B (đảo cực 57%→14%), giữ nút xóa bằng Neutral Bridge và hiệu chuẩn tỷ lệ bằng PPI++.",
        font=FONT_UI, size=10.6, color=C_MUTED, line_spacing=1.18
    )
    set_notes(s14, "Phụ lục D tóm tắt đủ 5 ADRs thiết kế (không dùng luận điểm VRAM) và chi tiết nâng cấp Mega-Thread 10k V1->V2.")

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
            tr.Duration = 0.85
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
                eff.Timing.TriggerDelayTime = round(delay, 2)
                eff.Timing.Duration = 0.50
                eff.Timing.SmoothEnd = True
                delay = min(delay + 0.09, 0.54)

        pres.Save()
        pres.SaveAs(str(OUT_PDF), 32)
        raw_export = PREVIEW_DIR / "_raw_export"
        raw_export.mkdir(parents=True, exist_ok=True)
        pres.Export(str(raw_export), "PNG", 1920, 1080)
    finally:
        if pres is not None:
            pres.Close()
        ppt.Quit()
        del pres
        del ppt
        gc.collect()

    def _slide_index(p: Path) -> int:
        m = re.search(r"(\d+)", p.stem)
        return int(m.group(1)) if m else 999

    raw_files = sorted(
        {p.resolve() for p in (PREVIEW_DIR / "_raw_export").iterdir() if p.is_file() and p.suffix.lower() == ".png"},
        key=_slide_index,
    )
    for p in raw_files:
        num = _slide_index(p)
        dst = PREVIEW_DIR / f"Slide{num}.PNG"
        shutil.move(str(p), str(dst))
    shutil.rmtree(PREVIEW_DIR / "_raw_export", ignore_errors=True)
    exported = sorted(PREVIEW_DIR.glob("Slide*.PNG"), key=_slide_index)
    print(f"[COM MORPH & EXPORT OK] Slides={len(exported)} -> {PREVIEW_DIR} | PPTX+PDF synced")


if __name__ == "__main__":
    w = build_deck()
    apply_com_morph_and_export(w)
