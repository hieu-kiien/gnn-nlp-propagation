"""
Build the 14-slide (10-minute) Editorial Keynote defense deck for Group 11 (SIC-AI-N05).
Follows ppt-pro Anti-AI-Slop & Morph (!!) standards with fontTools verification and PowerPoint COM export.
"""

from __future__ import annotations

import glob
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from fontTools.ttLib import TTFont
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

SLIDE_DIR = Path(r"d:\1. LapTrinh\4_AI\docs\defense_pack_v2\slides")
ASSETS_DIR = SLIDE_DIR / "assets"
PREVIEW_DIR = SLIDE_DIR / "preview_png"
OUTPUT_PPTX = SLIDE_DIR / "SBi_FAGAT_ThuyetTrinh_10p.pptx"

SLIDE_W = Inches(13.333333)
SLIDE_H = Inches(7.5)

# Color Palette
C_IVORY = RGBColor(0xF7, 0xF5, 0xF0)
C_OBSIDIAN = RGBColor(0x13, 0x18, 0x20)
C_INK = RGBColor(0x18, 0x20, 0x2C)
C_SLATE = RGBColor(0x52, 0x60, 0x72)
C_MUTED_LIGHT = RGBColor(0x9C, 0xA8, 0xB8)
C_HAIR_LIGHT = RGBColor(0xD6, 0xD0, 0xC4)
C_HAIR_DARK = RGBColor(0x2B, 0x35, 0x44)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_PAPER_SOFT = RGBColor(0xEF, 0xEC, 0xE4)

C_TEAL = RGBColor(0x0F, 0x76, 0x6E)
C_TEAL_BRIGHT = RGBColor(0x2D, 0xD4, 0xBF)
C_BRICK = RGBColor(0xB8, 0x29, 0x2F)
C_BRICK_BRIGHT = RGBColor(0xF8, 0x71, 0x71)
C_AMBER = RGBColor(0xB4, 0x53, 0x09)
C_AMBER_BRIGHT = RGBColor(0xF5, 0x9E, 0x0B)

FONT_SERIF = "Cambria"
FONT_SANS = "Segoe UI"
FONT_SANS_SEMI = "Segoe UI Semibold"
FONT_ARCH = "Bahnschrift"

VN_FULL_CHARS = (
    "ÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚÝàáâãèéêìíòóôõùúýĂăĐđĨĩŨũƠơƯư"
    "ẠạẢảẤấẦầẨẩẪẫẬậẮắẰằẲẳẴẵẶặẸẹẺẻẼẽẾếỀềỂểỄễỆệỈỉỊị"
    "ỌọỎỏỐốỒồỔổỖỗỘộỚớỜờỞởỠỡỢợỤụỦủỨứỪừỬửỮữỰựỲỳỴỵỶỷỸỹ"
)


def verify_vietnamese_fonts() -> None:
    """Verify via fontTools that selected fonts have full Vietnamese coverage (and never use Georgia)."""
    checks = [
        ("Cambria", r"C:\Windows\Fonts\cambria.ttc", True),
        ("Segoe UI", r"C:\Windows\Fonts\segoeui.ttf", True),
        ("Segoe UI Semibold", r"C:\Windows\Fonts\seguisb.ttf", True),
        ("Bahnschrift", r"C:\Windows\Fonts\bahnschrift.ttf", False),
    ]
    print("=== FontTools Vietnamese Glyph Audit ===")
    for name, path, strict_zero in checks:
        assert os.path.exists(path), f"Font missing: {path}"
        kwargs = {"fontNumber": 0} if path.endswith(".ttc") else {}
        tt = TTFont(path, **kwargs)
        cmap = tt.getBestCmap()
        missing = [ch for ch in VN_FULL_CHARS if ord(ch) not in cmap]
        print(f"  {name:20s}: missing={len(missing)} {missing if missing else '(100% OK)'}")
        if strict_zero:
            assert len(missing) == 0, f"{name} missing Vietnamese glyphs: {missing}"


def clear_shadow(shape) -> None:
    """Strip Office default shape shadow by setting empty <a:effectLst/>."""
    spPr = shape._element.spPr
    for child in list(spPr):
        if child.tag == qn("a:effectLst"):
            spPr.remove(child)
    spPr.append(etree.Element(qn("a:effectLst")))


def set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill: RGBColor | None = None,
    line_color: RGBColor | None = None,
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
    if line_color is not None:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    else:
        shp.line.fill.background()
    clear_shadow(shp)
    return shp


def add_hairline(slide, x: float, y: float, w: float, h: float, color: RGBColor, name: str | None = None):
    """Add ultra-clean 0.75pt editorial rule using a solid thin rectangle (cleaner than connector lines under Morph)."""
    return add_rect(slide, x, y, w, h, fill=color, line_color=None, name=name)


def add_text(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str = "",
    font_name: str = FONT_SANS,
    size: float = 13,
    color: RGBColor = C_INK,
    bold: bool = False,
    italic: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.18,
    letter_spacing: int | None = None,
    name: str | None = None,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    clear_shadow(tb)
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
        run = p.add_run()
        run.text = text
        run.font.name = font_name
        run.font.size = Pt(size)
        run.font.color.rgb = color
        run.font.bold = bold
        run.font.italic = italic
        if letter_spacing is not None:
            rPr = run._r.get_or_add_rPr()
            rPr.set("spc", str(letter_spacing))
    return tb


def add_rich_paragraphs(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    paragraphs: list[dict],
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    name: str | None = None,
):
    """
    paragraphs: list of {
      'runs': [(text, font, size, color, bold, italic), ...],
      'space_after': pt,
      'line_spacing': float,
      'align': PP_ALIGN
    }
    """
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    clear_shadow(tb)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)

    for idx, pspec in enumerate(paragraphs):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = pspec.get("align", PP_ALIGN.LEFT)
        p.line_spacing = pspec.get("line_spacing", 1.18)
        p.space_after = Pt(pspec.get("space_after", 4))
        for rspec in pspec["runs"]:
            txt, fnt, sz, col, bld, itl = rspec
            if fnt == FONT_ARCH and "ỷ" in txt.lower():
                fnt = FONT_SANS_SEMI
            r = p.add_run()
            r.text = txt
            r.font.name = fnt
            r.font.size = Pt(sz)
            r.font.color.rgb = col
            r.font.bold = bld
            r.font.italic = itl
    return tb


def add_header(
    slide,
    kicker: str,
    title: str,
    slide_num: int,
    dark: bool = False,
    kicker_color: RGBColor | None = None,
):
    fg = C_IVORY if dark else C_INK
    sub = C_MUTED_LIGHT if dark else C_SLATE
    hair = C_HAIR_DARK if dark else C_HAIR_LIGHT
    kcol = kicker_color or (C_TEAL_BRIGHT if dark else C_TEAL)

    # Hero tag Morph actor (always same name !!hero_tag)
    add_text(
        slide, 0.72, 0.42, 9.2, 0.28,
        text=kicker,
        font_name=FONT_SANS_SEMI, size=10.0, color=kcol, bold=True,
        letter_spacing=180, name="!!hero_tag",
    )
    # Slide index top right
    add_text(
        slide, 11.4, 0.40, 1.21, 0.28,
        text=f"{slide_num:02d} / 14",
        font_name=FONT_ARCH, size=10.5, color=sub, bold=False,
        align=PP_ALIGN.RIGHT,
    )
    # Main editorial headline
    add_text(
        slide, 0.72, 0.70, 11.88, 0.56,
        text=title,
        font_name=FONT_SERIF, size=27.0, color=fg, bold=True,
        line_spacing=1.08, name="anim_float_title",
    )
    # Subtle full-width rule below header
    add_hairline(slide, 0.72, 1.32, 11.89, 0.012, hair)


def add_footer(slide, note: str, dark: bool = False):
    sub = C_MUTED_LIGHT if dark else C_SLATE
    hair = C_HAIR_DARK if dark else C_HAIR_LIGHT
    add_hairline(slide, 0.72, 6.96, 11.89, 0.01, hair)
    add_text(
        slide, 0.72, 7.04, 8.8, 0.26,
        text=note,
        font_name=FONT_SANS, size=9.5, color=sub,
    )
    add_text(
        slide, 9.6, 7.04, 3.01, 0.26,
        text="Nhóm 11 · SIC-AI-N05 · SBi-FAGAT",
        font_name=FONT_SANS_SEMI, size=9.5, color=sub, align=PP_ALIGN.RIGHT,
    )


def add_ghost_flow_card(slide):
    """Keep !!flow_card off-canvas on slides where it is retired so Morph glides it out smoothly."""
    add_rect(slide, 14.6, 2.0, 2.2, 0.6, fill=C_TEAL, line_color=None, name="!!flow_card")


def embed_morph_xml_fallback(slide, duration_ms: int = 1150) -> None:
    """Attach XML <p159:morph option='byObject'/> fallback directly inside slide XML."""
    sld = slide._element
    mc_tag = "{http://schemas.openxmlformats.org/markup-compatibility/2006}AlternateContent"
    for tag in (mc_tag, qn("p:transition")):
        for el in sld.findall(tag):
            sld.remove(el)
    xml = f"""
    <mc:AlternateContent xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006">
      <mc:Choice xmlns:p159="http://schemas.microsoft.com/office/powerpoint/2015/09/main" Requires="p159">
        <p:transition xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
                      xmlns:p14="http://schemas.microsoft.com/office/powerpoint/2010/main"
                      spd="med" p14:dur="{duration_ms}">
          <p159:morph option="byObject"/>
        </p:transition>
      </mc:Choice>
      <mc:Fallback>
        <p:transition xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" spd="med">
          <p:fade/>
        </p:transition>
      </mc:Fallback>
    </mc:AlternateContent>
    """
    sld.append(etree.fromstring(xml))


def build_deck() -> None:
    verify_vietnamese_fonts()
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: OBSIDIAN COVER
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_OBSIDIAN)

    # Network visual right half
    s1.shapes.add_picture(str(ASSETS_DIR / "cover_network.png"), Inches(7.55), Inches(0.35), width=Inches(5.45))

    add_text(
        s1, 0.80, 0.72, 6.8, 0.30,
        text="BẢO VỆ ĐỀ TÀI NGHIÊN CỨU · LỚP SIC-AI-N05",
        font_name=FONT_SANS_SEMI, size=10.5, color=C_TEAL_BRIGHT, bold=True,
        letter_spacing=180, name="!!hero_tag",
    )
    add_text(
        s1, 0.80, 1.24, 6.65, 0.82,
        text="“Từ 20 bình luận đầu tiên, có đoán trước được bài viết sắp bùng nổ tranh cãi?”",
        font_name=FONT_SERIF, size=18.5, color=C_AMBER_BRIGHT, italic=True,
        line_spacing=1.22, name="anim_float_hook",
    )
    add_text(
        s1, 0.80, 2.20, 6.75, 2.45,
        text="Mạng Nơ-ron Đồ Thị & Xử Lý Ngôn Ngữ Tự Nhiên trong Mô Hình Hóa Phân Cực Quan Điểm và Lan Truyền Thông Tin",
        font_name=FONT_SERIF, size=31.0, color=C_IVORY, bold=True,
        line_spacing=1.14, name="anim_float_title",
    )
    add_text(
        s1, 0.80, 4.78, 6.65, 0.50,
        text="Kiến trúc 2 tầng SBi-FAGAT & Đồ thị Xã hội Có dấu Vĩ mô",
        font_name=FONT_SANS, size=14.5, color=C_MUTED_LIGHT,
        name="anim_fly_up_sub",
    )
    # Morph !!accent_spine horizontal baseline
    add_hairline(s1, 0.80, 5.45, 6.40, 0.035, C_TEAL_BRIGHT, name="!!accent_spine")
    add_ghost_flow_card(s1)

    add_rich_paragraphs(
        s1, 0.80, 5.68, 6.8, 1.25,
        [
            {"runs": [
                ("Nhóm 11: ", FONT_SANS_SEMI, 12.5, C_MUTED_LIGHT, True, False),
                ("Vũ Hiếu Kiên ", FONT_SANS_SEMI, 12.5, C_IVORY, True, False),
                ("(DTC245200244)  ·  ", FONT_SANS, 11.5, C_MUTED_LIGHT, False, False),
                ("Vũ Ngọc Anh Thuyên ", FONT_SANS_SEMI, 12.5, C_IVORY, True, False),
                ("(DTC245200428)", FONT_SANS, 11.5, C_MUTED_LIGHT, False, False),
            ], "space_after": 6},
            {"runs": [
                ("Giảng viên hướng dẫn: ", FONT_SANS, 12.0, C_MUTED_LIGHT, False, False),
                ("TS. Trần Quang Quý", FONT_SANS_SEMI, 12.5, C_IVORY, True, False),
            ], "space_after": 0},
        ],
        name="anim_fly_up_meta",
    )

    # =========================================================================
    # SLIDE 2: BÀI TOÁN THỰC TẾ & 3 RÀO CẢN
    # Layout: Left Big-Numeral Column (Zoom-to-Column) + 3 Open Hairline Rows Right
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    set_bg(s2, C_IVORY)
    add_header(s2, "CHƯƠNG I · BÀI TOÁN & ĐỘNG LỰC", "Bài toán dự đoán sớm & 3 rào cản cốt lõi", 2)

    # Left column anchor
    add_rect(s2, 0.72, 1.65, 3.85, 0.08, fill=C_TEAL, name="!!flow_card")
    add_text(
        s2, 0.72, 1.92, 3.85, 1.15,
        text="K ≤ 20",
        font_name=FONT_ARCH, size=64.0, color=C_INK, bold=True,
        name="anim_zoom_kpi",
    )
    add_text(
        s2, 0.72, 3.12, 3.85, 0.40,
        text="Cây sớm ≤ 21 nút — trước khi bùng nổ",
        font_name=FONT_SANS_SEMI, size=13.5, color=C_TEAL, bold=True,
    )
    add_text(
        s2, 0.72, 3.65, 3.75, 2.25,
        text="Chỉ đọc bài gốc và tối đa 20 bình luận đầu theo thời gian thực (K=10 với tin đồn Twitter), mô hình phải dự báo quy mô tương lai và mức độ chia rẽ hai phe của cả chuỗi thảo luận.",
        font_name=FONT_SANS, size=13.0, color=C_SLATE, line_spacing=1.35,
        name="anim_fly_up_desc",
    )

    # Vertical !!accent_spine dividing left column and right rows
    add_hairline(s2, 4.82, 1.65, 0.018, 4.90, C_TEAL, name="!!accent_spine")

    rows_s2 = [
        ("01", "Cây thảo luận cực thưa & không có chu trình",
         "Ở mốc 10–20 bình luận đầu, cây hầu như chưa có tương tác khép kín; các thước đo phân cực kinh điển (RWC, Q_signed) hoàn toàn bất lực.",
         C_INK),
        ("02", "Phản biện làm nhòe ranh giới hai phe",
         "Mạng GNN thông thường cộng trung bình các nút lân cận, vô tình trộn lẫn người ủng hộ và người phản đối thành một khối xám mờ.",
         C_TEAL),
        ("03", "Cạm bẫy “chửi bên thứ 3 để ủng hộ”",
         "Bình luận đồng tình với tác giả nhưng mắng một đối tượng khác khiến bộ đọc ngôn ngữ tự nhiên hiểu ngược thành phản đối.",
         C_BRICK),
    ]
    for idx, (num, rtitle, rdesc, rcol) in enumerate(rows_s2):
        y0 = 1.68 + idx * 1.70
        add_text(s2, 5.15, y0, 0.75, 0.65, text=num, font_name=FONT_ARCH, size=32.0, color=rcol, bold=True,
                 name=f"anim_fly_left_r{idx}")
        add_text(s2, 6.00, y0 + 0.04, 6.55, 0.36, text=rtitle, font_name=FONT_SERIF, size=17.0, color=C_INK, bold=True,
                 name=f"anim_fly_left_t{idx}")
        add_text(s2, 6.00, y0 + 0.44, 6.55, 0.92, text=rdesc, font_name=FONT_SANS, size=12.5, color=C_SLATE, line_spacing=1.28)
        if idx < 2:
            add_hairline(s2, 5.15, y0 + 1.48, 7.45, 0.012, C_HAIR_LIGHT)

    add_footer(s2, "Mốc quan sát sớm: K=20 (VN Reddit) · K=10 (PHEME Twitter) · Mục tiêu dự báo: Quy mô N & Độ chia rẽ")

    # =========================================================================
    # SLIDE 3: DỮ LIỆU LẤY Ở ĐÂU & CÓ GÌ ĐẶC BIỆT?
    # Layout: 3-Column Edge-to-Edge Editorial Strip + Bottom Dual-Human IAA Bar
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    set_bg(s3, C_IVORY)
    add_header(s3, "DỮ LIỆU THẬT & KIỂM ĐỊNH", "Dữ liệu lấy ở đâu & có gì đặc biệt?", 3)

    add_hairline(s3, 0.72, 1.54, 11.89, 0.024, C_INK, name="!!accent_spine")

    cols_s3 = [
        ("VN REDDIT (r/vozforums)", "1,500 chuỗi", "95.22 giờ",
         "87,820 nút thảo luận (K=20, ≥25 bình luận). Giàu tiếng lóng, châm biếm, tranh cãi kéo dài gần 4 ngày và phân rã nhiều phe.",
         C_TEAL),
        ("PHEME TWITTER (9 sự kiện)", "2,664 chuỗi", "5.09 giờ",
         "101,342 nút tin tức nóng (K=10, ≥15 bình luận). Bùng phát cực nhanh trong 5 giờ; kiểm chứng bài toán phân loại tin đồn thật/giả.",
         C_INK),
        ("MỞ RỘNG V2 & BÁO CHÍ SỐNG", "vn_v2 + en_debate", "8,153 users",
         "Mở rộng dữ liệu tranh luận Anh/Việt và kết nối trực tiếp báo chí sống (VnExpress, Dân Trí, Tuổi Trẻ, Guardian, Hacker News).",
         C_AMBER),
    ]
    for idx, (lbl, big1, big2, desc, col) in enumerate(cols_s3):
        x0 = 0.72 + idx * 4.05
        add_text(s3, x0, 1.72, 3.75, 0.28, text=lbl, font_name=FONT_SANS_SEMI, size=10.5, color=col, bold=True,
                 letter_spacing=120)
        add_text(s3, x0, 2.06, 3.75, 0.56, text=big1, font_name=FONT_ARCH, size=32.0, color=C_INK, bold=True,
                 name=f"anim_zoom_c{idx}")
        add_text(s3, x0, 2.66, 3.75, 0.36, text=f"Chu kỳ sống / Quy mô: {big2}", font_name=FONT_SANS_SEMI, size=12.5, color=col, bold=True)
        add_text(s3, x0, 3.12, 3.75, 1.65, text=desc, font_name=FONT_SANS, size=12.5, color=C_SLATE, line_spacing=1.32)
        if idx < 2:
            add_hairline(s3, x0 + 3.90, 1.72, 0.012, 3.05, C_HAIR_LIGHT)

    # Bottom Verified Dual-Human IAA Band (no rounded card — clean top/bottom hairline editorial band)
    add_rect(s3, 0.72, 5.02, 11.89, 1.56, fill=C_WHITE, line_color=C_TEAL, line_pt=1.0, name="!!flow_card")
    add_rect(s3, 0.72, 5.02, 0.10, 1.56, fill=C_TEAL, line_color=None)
    add_text(
        s3, 1.02, 5.14, 11.3, 0.30,
        text="KIỂM ĐỊNH ĐỘ TIN CẬY CON NGƯỜI — DUAL-HUMAN IAA (2 NGƯỜI CHẤM ĐỘC LẬP)",
        font_name=FONT_SANS_SEMI, size=10.5, color=C_TEAL, bold=True, letter_spacing=140,
    )
    iaa_items = [
        ("QWK = 0.7283", "Đồng thuận 30 cây thảo luận VN (r = 0.764)"),
        ("κ = 0.4621", "Đồng thuận lập trường 3 lớp (120 cặp vi_120)"),
        ("κ = 0.7103", "Đồng thuận thái độ thù địch (94.2% khớp)"),
    ]
    for idx, (val, cap) in enumerate(iaa_items):
        ix = 1.02 + idx * 3.88
        add_text(s3, ix, 5.50, 3.6, 0.48, text=val, font_name=FONT_ARCH, size=24.0, color=C_INK, bold=True,
                 name=f"anim_fly_up_iaa{idx}")
        add_text(s3, ix, 6.02, 3.6, 0.42, text=cap, font_name=FONT_SANS, size=11.5, color=C_SLATE)

    add_footer(s3, "Bảo mật danh tính: Băm SHA-256 tác giả kèm muối bí mật & che SĐT/CCCD trước khi huấn luyện")

    # =========================================================================
    # SLIDE 4: SƠ ĐỒ HOẠT ĐỘNG TỔNG THỂ (INPUT -> 4 TRẠM -> OUTPUT)
    # Layout: Full-Stage Bespoke 300-DPI Architecture Diagram
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    set_bg(s4, C_IVORY)
    add_header(s4, "KIẾN TRÚC TỔNG THỂ", "Sơ đồ hoạt động: Từ 20 bình luận đầu đến 5 đầu ra", 4)

    add_hairline(s4, 0.72, 1.50, 11.89, 0.024, C_TEAL, name="!!accent_spine")
    add_rect(s4, 0.72, 1.56, 2.4, 0.05, fill=C_TEAL, name="!!flow_card")

    s4.shapes.add_picture(str(ASSETS_DIR / "fig_slide4_pipeline.png"), Inches(0.55), Inches(1.68), width=Inches(12.22))

    add_footer(s4, "Hai tầng phối hợp: Tầng 1 đánh giá từng cây sớm (K=20) · Tầng 2 tổng hợp lịch sử người dùng xuyên chủ đề")

    # =========================================================================
    # SLIDE 5: TRẠM TIỀN XỬ LÝ & NLP
    # Layout: Split Curtain 50/50 with Center !!accent_spine + 2 Diagrams
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    set_bg(s5, C_IVORY)
    add_header(s5, "TRẠM 1 & 2 · TIỀN XỬ LÝ & NLP", "Nối mạch cây an toàn & Cô lập phân đoạn", 5)

    # Center vertical !!accent_spine
    add_hairline(s5, 6.66, 1.55, 0.018, 5.20, C_INK, name="!!accent_spine")
    add_rect(s5, 0.72, 1.56, 5.65, 0.06, fill=C_BRICK, name="!!flow_card")

    # Left: Path Contraction vs Neutral Bridge
    add_text(s5, 0.72, 1.72, 5.65, 0.36, text="1. Path Contraction vs Neutral Bridge",
             font_name=FONT_SERIF, size=18.0, color=C_INK, bold=True)
    s5.shapes.add_picture(str(ASSETS_DIR / "fig_slide5_contraction.png"), Inches(0.72), Inches(2.15), width=Inches(5.65))
    add_rich_paragraphs(
        s5, 0.72, 5.52, 5.65, 1.30,
        [
            {"runs": [
                ("• Cứu cấu trúc: ", FONT_SANS_SEMI, 12.0, C_TEAL, True, False),
                ("Path Contraction khôi phục ", FONT_SANS, 12.0, C_INK, False, False),
                ("6 cây / 160 nhánh mồ côi ", FONT_SANS_SEMI, 12.0, C_INK, True, False),
                ("trên en_debate khi nút giữa bị xóa.", FONT_SANS, 12.0, C_INK, False, False),
            ], "space_after": 5},
            {"runs": [
                ("• Cảnh báo 99.8%: ", FONT_SANS_SEMI, 12.0, C_BRICK, True, False),
                ("Nối thẳng dễ làm đảo dấu câu chửi nút xóa thành chửi bài gốc → dùng ", FONT_SANS, 12.0, C_INK, False, False),
                ("Neutral Bridge.", FONT_SANS_SEMI, 12.0, C_TEAL, True, False),
            ], "space_after": 0},
        ],
        name="anim_fly_up_s5l",
    )

    # Right: Segment Isolation
    add_text(s5, 6.96, 1.72, 5.65, 0.36, text="2. Cô lập phân đoạn chặn lây độc hại",
             font_name=FONT_SERIF, size=18.0, color=C_INK, bold=True)
    s5.shapes.add_picture(str(ASSETS_DIR / "fig_slide5_isolation.png"), Inches(6.96), Inches(2.15), width=Inches(5.65))
    add_rich_paragraphs(
        s5, 6.96, 5.52, 5.65, 1.30,
        [
            {"runs": [
                ("• Vấn đề lây nhiễm: ", FONT_SANS_SEMI, 12.0, C_BRICK, True, False),
                ("Khi bình luận cha chửi thề còn con lịch sự, gom chung chuỗi sẽ làm nhiễu đầu đọc thù địch.", FONT_SANS, 12.0, C_INK, False, False),
            ], "space_after": 5},
            {"runs": [
                ("• Giải pháp tách đầu: ", FONT_SANS_SEMI, 12.0, C_TEAL, True, False),
                ("Đầu lập trường đọc (Cha→Con), còn đầu thù địch chỉ đọc riêng văn bản Con.", FONT_SANS, 12.0, C_INK, False, False),
            ], "space_after": 0},
        ],
        name="anim_fly_up_s5r",
    )

    add_footer(s5, "Bảo toàn độ liên thông cây thảo luận & Ngăn chặn nhiễu chửi bậy lan từ cha sang con")

    # =========================================================================
    # SLIDE 6: TẦNG 1 SBi-FAGAT — TRỰC GIÁC KHÔNG TOÁN HỌC
    # Layout: Full-Width Visual Contrast Diagram + 3 Concise Takeaways Below
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    set_bg(s6, C_IVORY)
    add_header(s6, "TRẠM 3 · TẦNG 1 SBi-FAGAT", "Trực giác SBi-FAGAT: Tại sao giữ được ranh giới hai phe?", 6)

    add_hairline(s6, 0.72, 1.48, 11.89, 0.020, C_TEAL, name="!!accent_spine")
    add_rect(s6, 6.66, 1.54, 5.95, 0.05, fill=C_TEAL, name="!!flow_card")

    s6.shapes.add_picture(str(ASSETS_DIR / "fig_slide6_intuition.png"), Inches(0.68), Inches(1.62), width=Inches(11.96))

    # 3 clean takeaways below hairline
    add_hairline(s6, 0.72, 5.88, 11.89, 0.012, C_HAIR_LIGHT)
    takeaways_s6 = [
        ("Van đổi dấu thông minh", "Đồng tình kéo gần (+), phản đối đẩy xa (−) thay vì cộng gộp mù quáng.", C_TEAL),
        ("Truyền tin 2 chiều", "Trên-Xuống giữ lập trường gốc; Dưới-Lên gom phản ứng dây chuyền từ nhánh con.", C_INK),
        ("Đầu đọc Camp Dipole", "Đo khoảng cách phân tách giữa hai cực đối lập để dự đoán chia rẽ tương lai.", C_AMBER),
    ]
    for idx, (ht, bd, col) in enumerate(takeaways_s6):
        x0 = 0.72 + idx * 4.05
        add_text(s6, x0, 5.98, 3.80, 0.30, text=ht, font_name=FONT_SANS_SEMI, size=13.0, color=col, bold=True,
                 name=f"anim_fly_up_t6_{idx}")
        add_text(s6, x0, 6.28, 3.80, 0.60, text=bd, font_name=FONT_SANS, size=11.5, color=C_SLATE, line_spacing=1.22)

    add_footer(s6, "Mỗi bình luận mang đồng thời dấu hiệu lập trường & độ gay gắt để điều hướng luồng thông tin hai chiều")

    # =========================================================================
    # SLIDE 7: TẦNG 2 — BẢN ĐỒ CỘNG ĐỒNG VĨ MÔ (13,718 USERS VN)
    # Layout: Museum Spread — Real 300-DPI Figure Left + Sociological Discovery Right
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    set_bg(s7, C_IVORY)
    add_header(s7, "TRẠM 4 · TẦNG 2 ĐỒ THỊ XÃ HỘI VĨ MÔ", "Cộng đồng VN 13,718 users: Đa phe tranh cãi dây chuyền", 7)

    add_hairline(s7, 0.72, 1.48, 8.15, 0.024, C_INK, name="!!accent_spine")
    add_ghost_flow_card(s7)

    # Real figure frame
    add_rect(s7, 0.72, 1.66, 8.15, 4.92, fill=C_WHITE, line_color=C_HAIR_LIGHT, line_pt=0.75)
    s7.shapes.add_picture(str(ASSETS_DIR / "fig5_macro_signed_network.png"), Inches(0.82), Inches(2.40), width=Inches(7.95))
    add_text(
        s7, 0.86, 1.78, 7.8, 0.34,
        text="Hình thực nghiệm gốc (5,143 tam giác tương tác · 85,398 cạnh có dấu VN)",
        font_name=FONT_SANS_SEMI, size=11.5, color=C_SLATE, bold=True,
    )
    add_text(
        s7, 0.86, 5.95, 7.8, 0.50,
        text="Tỉ lệ phản đối chéo phe 57.0% vs nội phe 37.9% (+19.1 pp); tam giác 3 bên cùng đối đầu (-,-,-) chiếm tới 68.7%.",
        font_name=FONT_SANS, size=11.5, color=C_INK,
    )

    # Right discovery panel (open typography, no heavy box)
    add_text(s7, 9.18, 1.66, 3.45, 0.28, text="PHÁT HIỆN XÃ HỘI HỌC",
             font_name=FONT_SANS_SEMI, size=10.5, color=C_TEAL, bold=True, letter_spacing=140)
    add_text(s7, 9.18, 1.98, 3.45, 0.85, text="94.05%",
             font_name=FONT_ARCH, size=54.0, color=C_TEAL, bold=True, name="anim_zoom_davis")
    add_text(s7, 9.18, 2.86, 3.45, 0.36, text="Davis Weak Balance (p = 0.0099 vs null)",
             font_name=FONT_SANS_SEMI, size=12.5, color=C_INK, bold=True)

    add_hairline(s7, 9.18, 3.34, 3.42, 0.012, C_HAIR_LIGHT)
    add_rich_paragraphs(
        s7, 9.18, 3.48, 3.45, 1.85,
        [
            {"runs": [
                ("Không phải “phòng vang 2 phe”: ", FONT_SANS_SEMI, 12.5, C_BRICK, True, False),
                ("Tương tác chéo rất cao (RWC = -0.0925; Q_signed = 0.1988, p = 0.333).", FONT_SANS, 12.0, C_INK, False, False),
            ], "space_after": 8},
            {"runs": [
                ("Tranh cãi đa phe (k ≥ 3): ", FONT_SANS_SEMI, 12.5, C_TEAL, True, False),
                ("Cộng đồng phân rã thành nhiều nhóm nhỏ đối đầu dây chuyền.", FONT_SANS, 12.0, C_INK, False, False),
            ], "space_after": 0},
        ],
        name="anim_fly_left_s7",
    )

    add_hairline(s7, 9.18, 5.38, 3.42, 0.015, C_AMBER)
    add_text(s7, 9.18, 5.48, 3.45, 0.28, text="DỰ BÁO LIÊN KẾT: CausalTGN-Link",
             font_name=FONT_SANS_SEMI, size=12.0, color=C_AMBER, bold=True)
    add_text(s7, 9.18, 5.78, 3.45, 0.85,
             text="Học suy giảm theo thời gian + lịch sử cặp để dự đoán người mới (Unseen-User) sẽ đồng tình hay đối đầu.",
             font_name=FONT_SANS, size=11.5, color=C_SLATE, line_spacing=1.25)

    add_footer(s7, "Dữ liệu Tầng 2 VN: 13,718 người dùng · Thành phần liên thông lớn nhất WCC = 10,475 users (76.36%)")

    # =========================================================================
    # SLIDE 8: SƠ ĐỒ HUẤN LUYỆN, 5 LỚP CHỐNG RÒ RỈ & CÁCH CHỌN MÔ HÌNH
    # Layout: Top Horizontal Flow Diagram + Bottom 5-Row Selection Rationale Table
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    set_bg(s8, C_IVORY)
    add_header(s8, "QUY TRÌNH KHOA HỌC", "Huấn luyện 5 seeds, 5 lớp chống rò rỉ & Lý do chọn mô hình", 8)

    add_hairline(s8, 0.72, 1.48, 11.89, 0.020, C_INK, name="!!accent_spine")
    add_rect(s8, 0.72, 1.53, 3.0, 0.05, fill=C_AMBER, name="!!flow_card")

    s8.shapes.add_picture(str(ASSETS_DIR / "fig_slide8_training.png"), Inches(0.68), Inches(1.62), width=Inches(11.96))

    # Clean editorial 5-row rationale table (no boxes, thin rules)
    add_text(s8, 0.72, 4.10, 11.89, 0.28, text="CÁCH CHỌN TỪNG MÔ HÌNH TRONG HỆ THỐNG (KHÔNG CHỌN CẢM TÍNH)",
             font_name=FONT_SANS_SEMI, size=10.5, color=C_TEAL, bold=True, letter_spacing=130)
    add_hairline(s8, 0.72, 4.40, 11.89, 0.015, C_INK)

    models_s8 = [
        ("ViSoBERT", "Bộ mã hóa tiếng Việt MXH", "Nắm bắt tự nhiên tiếng lóng, viết tắt trên diễn đàn VN (Val F1 = 0.7297 trên UIT-ViHSD).", C_INK),
        ("SBi-FAGAT", "Tầng 1 GNN có dấu 2 chiều", "Tách 2 phe qua van đổi dấu & đọc Camp Dipole trên cây sớm cực thưa.", C_TEAL),
        ("Qwen2.5-3B LoRA", "Bộ đọc lập trường V2", "Hiểu ngữ dụng đối tượng (ai chửi ai) bằng 1 lượt suy luận đơn, sửa lỗi chửi bên thứ 3.", C_TEAL),
        ("CausalTGN-Link", "Tầng 2 Dự báo liên kết", "Kết hợp suy giảm thời gian & xác suất cặp Bayes giúp ổn định trên người dùng mới (Unseen).", C_AMBER),
        ("PPI++", "Hiệu chuẩn thống kê nhãn máy", "Sửa sai lệch từ nhãn AI bằng tập vàng con người chấm độc lập trên nhánh V2.", C_AMBER),
    ]
    for idx, (mname, role, reason, col) in enumerate(models_s8):
        y0 = 4.46 + idx * 0.48
        add_text(s8, 0.72, y0 + 0.05, 2.20, 0.34, text=mname, font_name=FONT_SANS_SEMI, size=12.5, color=col, bold=True)
        add_text(s8, 3.00, y0 + 0.05, 2.85, 0.34, text=role, font_name=FONT_SANS_SEMI, size=11.5, color=C_INK)
        add_text(s8, 5.95, y0 + 0.05, 6.65, 0.36, text=reason, font_name=FONT_SANS, size=11.5, color=C_SLATE)
        if idx < 4:
            add_hairline(s8, 0.72, y0 + 0.44, 11.89, 0.008, C_HAIR_LIGHT)

    add_footer(s8, "Mọi thí nghiệm chạy lặp 5 hạt giống [42, 100, 2024, 777, 999] · Early Stopping theo task_loss")

    # =========================================================================
    # SLIDE 9: 5 QUYẾT ĐỊNH KỸ THUẬT ĐẮT GIÁ (HÀNH TRÌNH V1 -> V2)
    # Layout: Left Big Numeral '05' Spine + Right 5 Compact Decision Rows
    # STRICTLY NO hardware/VRAM turning point!
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    set_bg(s9, C_IVORY)
    add_header(s9, "TƯ DUY KỸ THUẬT", "5 quyết định kỹ thuật đắt giá (Hành trình V1 → V2)", 9)

    # Left big anchor column
    add_text(s9, 0.72, 1.72, 2.9, 1.35, text="05", font_name=FONT_ARCH, size=88.0, color=C_TEAL, bold=True,
             name="anim_zoom_05")
    add_text(s9, 0.72, 3.12, 2.85, 0.65, text="Bước ngoặt thiết kế từ kiểm chứng thực nghiệm",
             font_name=FONT_SERIF, size=16.5, color=C_INK, bold=True, line_spacing=1.2)
    add_text(s9, 0.72, 3.92, 2.85, 1.85,
             text="Mỗi quyết định đều xuất phát từ bằng chứng thất bại hoặc giới hạn đo được trên dữ liệu thật — không tối ưu mù theo điểm số thô.",
             font_name=FONT_SANS, size=12.5, color=C_SLATE, line_spacing=1.32)

    add_hairline(s9, 3.82, 1.65, 0.018, 5.00, C_TEAL, name="!!accent_spine")
    add_rect(s9, 0.72, 1.65, 2.85, 0.06, fill=C_INK, name="!!flow_card")

    decisions_s9 = [
        ("1. Nâng kiến trúc 2 tầng", "Cây K=20 quá thưa nên ghép thêm mạng xã hội vĩ mô xuyên chủ đề.", C_INK),
        ("2. Cô lập phân đoạn + Neutral Bridge", "Chặn lây chửi bậy từ cha sang con & tránh đảo dấu qua nút bị xóa.", C_TEAL),
        ("3. Tự thêm 2 phép thử chống rò rỉ chặt", "Chủ động thêm 39-Cluster & Temporal Holdout ngoài Canonical dễ.", C_INK),
        ("4. Mở khóa β-NLL (polar_logvar -11..-2)", "Giải phóng độ nhạy để mô hình tự đánh giá được ca mơ hồ khó đoán.", C_AMBER),
        ("5. Tự kiểm toán lỗi “chửi bên thứ 3”", "Phát hiện NLI nhỏ bất lực → nâng cấp sang Single-Token LoRA ở V2.", C_BRICK),
    ]
    for idx, (dtitle, ddesc, dcol) in enumerate(decisions_s9):
        y0 = 1.65 + idx * 1.02
        add_text(s9, 4.12, y0 + 0.04, 8.48, 0.34, text=dtitle, font_name=FONT_SERIF, size=16.0, color=dcol, bold=True,
                 name=f"anim_fly_left_d{idx}")
        add_text(s9, 4.12, y0 + 0.40, 8.48, 0.48, text=ddesc, font_name=FONT_SANS, size=12.5, color=C_SLATE)
        if idx < 4:
            add_hairline(s9, 4.12, y0 + 0.92, 8.48, 0.010, C_HAIR_LIGHT)

    add_footer(s9, "Kỷ luật khoa học: Khi phép đo phát hiện lỗ hổng, sửa kiến trúc và nâng cấp chuẩn đo thay vì che giấu")

    # =========================================================================
    # SLIDE 10: KẾT QUẢ ĐÃ ĐO THẬT (V1 + ỨNG DỤNG)
    # Layout: Raw Data Spread — 3 Monumental KPIs Top + Honest Contrast Strip Bottom
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    set_bg(s10, C_IVORY)
    add_header(s10, "THỰC NGHIỆM V1 · ĐÃ ĐO ĐẠC THẬT", "3 điểm thắng mạnh & Thừa nhận giới hạn sòng phẳng", 10,
               kicker_color=C_TEAL)

    add_hairline(s10, 0.72, 1.48, 11.89, 0.024, C_TEAL, name="!!accent_spine")
    add_rect(s10, 0.72, 1.54, 11.89, 0.05, fill=C_TEAL, name="!!flow_card")

    kpis_s10 = [
        ("63.41%", "#1 PHEME Rumor Accuracy",
         "Vượt +17.0 pp trên majority (46.41%), thắng Ridge (56.29%) và LightGBM (57.78%) trên 9 sự kiện độc lập.", C_TEAL),
        ("3 / 3", "#1 PR-AUC Cảnh báo sớm K = 20",
         "Dẫn đầu đồng loạt 3 tác vụ: Chia rẽ cao (ROC-AUC 0.660), Bài lớn ≥50 (0.677) và Lan truyền ≥100 (0.391).", C_TEAL),
        ("-30.8%", "Tự lọc 30% ca khó (β-NLL)",
         "Từ chối 30% ca bất định nhất giúp giảm -30.8% sai số quy mô VN và -26.6% trên PHEME.", C_INK),
    ]
    for idx, (num, title, desc, col) in enumerate(kpis_s10):
        x0 = 0.72 + idx * 4.05
        add_text(s10, x0, 1.82, 3.80, 0.98, text=num, font_name=FONT_ARCH, size=48.0, color=col, bold=True,
                 name=f"anim_zoom_k{idx}")
        add_text(s10, x0, 2.86, 3.80, 0.36, text=title, font_name=FONT_SERIF, size=16.0, color=C_INK, bold=True)
        add_text(s10, x0, 3.28, 3.80, 1.35, text=desc, font_name=FONT_SANS, size=12.2, color=C_SLATE, line_spacing=1.30)
        if idx < 2:
            add_hairline(s10, x0 + 3.90, 1.85, 0.012, 2.65, C_HAIR_LIGHT)

    # Bottom Honest Disclosure Strip
    add_rect(s10, 0.72, 4.90, 11.89, 1.72, fill=C_PAPER_SOFT, line_color=C_AMBER, line_pt=1.0)
    add_rect(s10, 0.72, 4.90, 0.10, 1.72, fill=C_AMBER, line_color=None)
    add_text(
        s10, 1.02, 5.04, 11.3, 0.30,
        text="THỪA NHẬN SÒNG PHẲNG — CHỖ MÔ HÌNH CỔ ĐIỂN THẮNG & LỖI V1",
        font_name=FONT_SANS_SEMI, size=10.5, color=C_AMBER, bold=True, letter_spacing=130,
    )
    add_rich_paragraphs(
        s10, 1.02, 5.40, 11.3, 1.12,
        [
            {"runs": [
                ("• Cây rất nông & trôi thời gian (VN Temporal): ", FONT_SANS_SEMI, 12.2, C_INK, True, False),
                ("Ridge (R²_size 0.3051) và LightGBM (Cluster R²_polar 0.1086) vẫn vượt GNN.", FONT_SANS, 12.2, C_SLATE, False, False),
            ], "space_after": 6},
            {"runs": [
                ("• Ablation V1 bất thường: ", FONT_SANS_SEMI, 12.2, C_BRICK, True, False),
                ("Bỏ tín hiệu cạnh (w/o Edge) đạt 0.0763 nhỉnh hơn Full (0.0721) → bằng chứng trực tiếp cho thấy nhãn NLI V1 bị nhiễu.", FONT_SANS, 12.2, C_INK, False, False),
            ], "space_after": 0},
        ],
        name="anim_fly_up_honest",
    )

    add_footer(s10, "Toàn bộ số liệu tổng hợp trên 5 seeds chuẩn · Can thiệp phản chứng giảm đơn điệu -15.8% SD xác nhận cơ chế")

    # =========================================================================
    # SLIDE 11: OBSIDIAN DARK CLIMAX — NÚT THẮT V1 -> TẠI SAO BUỘC NÂNG CẤP V2?
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    set_bg(s11, C_OBSIDIAN)
    add_header(s11, "CHẨN ĐOÁN NGUYÊN NHÂN GỐC", "Nút thắt V1: Tại sao buộc phải nâng cấp sang V2?", 11,
               dark=True, kicker_color=C_BRICK_BRIGHT)

    add_hairline(s11, 0.72, 1.48, 11.89, 0.024, C_BRICK_BRIGHT, name="!!accent_spine")
    add_ghost_flow_card(s11)

    # Left: Diagnostic chart
    s11.shapes.add_picture(str(ASSETS_DIR / "fig_slide11_bottleneck.png"), Inches(0.68), Inches(1.68), width=Inches(6.90))

    # Right: 4 crisp bullet findings
    findings_s11 = [
        ("57.1% lỗi đảo cực (62.97% cạnh h ≥ 0.5)",
         "Câu ủng hộ bài gốc nhưng chửi bên thứ 3 bị bộ đọc V1 gán sai thành phản đối; 62.97% cạnh độc hại toàn tập bị đẩy nhầm.",
         C_BRICK_BRIGHT),
        ("Vá luật heuristic thất bại (1/53)",
         "HostilityRouter chỉ sửa được 1/53 ca và là dương tính giả, khiến κ tụt từ 0.1000 xuống 0.0975.",
         C_AMBER_BRIGHT),
        ("Huấn luyện lại NLI & encoder 279M thất bại",
         "ViANLI gây negative transfer (κ = -0.036); mDeBERTa-v3 train đủ 6,000 cặp sạch vẫn FAIL (κ = 0.1354, r = -0.0325, đảo cực 85.7%).",
         C_MUTED_LIGHT),
        ("Bằng chứng thực tế VnExpress",
         "Tranh luận đối đầu 2 xe điện rõ rệt (0.677), nhưng NLI V1 chỉ chấm ra mức chia rẽ 0.090.",
         C_TEAL_BRIGHT),
    ]
    for idx, (ft, fd, fcol) in enumerate(findings_s11):
        y0 = 1.72 + idx * 1.28
        add_text(s11, 7.86, y0, 4.75, 0.34, text=ft, font_name=FONT_SERIF, size=15.0, color=fcol, bold=True,
                 name=f"anim_fly_left_f{idx}")
        add_text(s11, 7.86, y0 + 0.34, 4.75, 0.78, text=fd, font_name=FONT_SANS, size=11.8, color=C_IVORY, line_spacing=1.24)
        if idx < 3:
            add_hairline(s11, 7.86, y0 + 1.18, 4.75, 0.008, C_HAIR_DARK)

    add_footer(s11, "Kết luận chẩn đoán: Vấn đề nằm ở năng lực hiểu đúng đối tượng (target-aware), không thể vá bằng mẹo", dark=True)

    # =========================================================================
    # SLIDE 12: NÂNG CẤP V2 & SỐ LIỆU DỰ KIẾN KÈM CĂN CỨ
    # Layout: Strict 2-Column Color Separation (Teal Verified vs Amber Projected)
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    set_bg(s12, C_IVORY)
    add_header(s12, "BƯỚC NHẢY V2 · TÁCH BẠCH THỰC TẾ & KỲ VỌNG", "Nâng cấp V2: Kết quả đã đạt vs Mục tiêu dự kiến", 12)

    # Center !!accent_spine
    add_hairline(s12, 6.86, 1.56, 0.020, 5.20, C_INK, name="!!accent_spine")
    add_rect(s12, 0.72, 1.56, 5.88, 0.08, fill=C_TEAL, name="!!flow_card")
    add_rect(s12, 7.12, 1.56, 5.49, 0.08, fill=C_AMBER)

    # Left Column: [ĐÃ ĐẠT THẬT V2]
    add_text(s12, 0.72, 1.72, 5.88, 0.34, text="[ĐÃ ĐẠT THẬT V2] — BẰNG CHỨNG ĐÃ KIỂM CHỨNG",
             font_name=FONT_SANS_SEMI, size=11.5, color=C_TEAL, bold=True, letter_spacing=110)

    real_v2 = [
        ("EN Qwen2.5-3B LoRA — PASS Gate 2",
         "κ = 0.3253 · Macro-F1 = 0.5313 · Acc = 86.45% (vượt ngưỡng cứng).", C_TEAL),
        ("VN Qwen2.5-3B LoRA (Epoch 2.0 · 337/337)",
         "val_κ = 0.5357 · val_F1 = 0.6895 (vs đối chứng mDeBERTa 6k FAIL κ = 0.1354, flip 85.7%).", C_TEAL),
        ("Pilot Frontier Target-Aware Teacher",
         "κ = 0.5627 · Lỗi đảo cực chửi bên thứ 3 giảm từ 57.1% về 0%.", C_INK),
        ("Dual-Human IAA (2 người chấm độc lập)",
         "30 cây VN: QWK = 0.7283 · vi_120: stance κ = 0.4621 / hostility κ = 0.7103.", C_INK),
        ("CausalTGN-Link Tầng 2 (VN Unseen-User)",
         "ROC-AUC = 0.5884 · PR-AUC = 0.8333 · Macro-F1 = 0.5467.", C_TEAL),
    ]
    for idx, (rt, rd, rcol) in enumerate(real_v2):
        y0 = 2.16 + idx * 0.92
        add_text(s12, 0.72, y0, 5.88, 0.30, text=rt, font_name=FONT_SANS_SEMI, size=13.0, color=rcol, bold=True,
                 name=f"anim_fly_up_v2r{idx}")
        add_text(s12, 0.72, y0 + 0.30, 5.88, 0.48, text=rd, font_name=FONT_SANS, size=11.8, color=C_SLATE)
        if idx < 4:
            add_hairline(s12, 0.72, y0 + 0.82, 5.88, 0.008, C_HAIR_LIGHT)

    # Right Column: [MỤC TIÊU DỰ KIẾN V2 + CĂN CỨ]
    add_text(s12, 7.12, 1.72, 5.49, 0.34, text="[MỤC TIÊU DỰ KIẾN V2 + CĂN CỨ]",
             font_name=FONT_SANS_SEMI, size=11.5, color=C_AMBER, bold=True, letter_spacing=110)

    proj_v2 = [
        ("VN Cloud Gate (đang chấm Test Cell 4/5)",
         "Ngưỡng cứng: κ ≥ 0.40, r ≥ 0.25.\nMục tiêu: κ ≥ 0.55, ρ ≥ 0.45 (căn cứ: ep2.0 đạt 0.5357 & Pilot đạt 0.5627)."),
        ("Tầng 1 SBi-FAGAT khi cạnh hết nhiễu",
         "Kỳ vọng phiên bản Full vượt qua biến thể w/o Edge khi loại bỏ hoàn toàn lỗi đảo cực trên cạnh s_uv."),
        ("Hiệu chuẩn PPI++ sau khi khóa nhãn",
         "Áp dụng thuật toán PPI++ trên tập unlabeled độc lập (11,974 cặp / 195 cây Test) để khử lệch nhãn máy — chưa chốt % giảm sai số cho tới khi chạy xong."),
    ]
    for idx, (pt, pd) in enumerate(proj_v2):
        y0 = 2.16 + idx * 1.48
        add_text(s12, 7.12, y0, 5.49, 0.32, text=pt, font_name=FONT_SERIF, size=15.0, color=C_AMBER, bold=True,
                 name=f"anim_fly_left_v2p{idx}")
        add_text(s12, 7.12, y0 + 0.34, 5.49, 1.00, text=pd, font_name=FONT_SANS, size=12.0, color=C_INK, line_spacing=1.28)
        if idx < 2:
            add_hairline(s12, 7.12, y0 + 1.36, 5.49, 0.008, C_HAIR_LIGHT)

    add_footer(s12, "Cam kết trung thực: Tách biệt tuyệt đối số đã đo trên máy (trái) và mục tiêu kỳ vọng có căn cứ (phải)")

    # =========================================================================
    # SLIDE 13: HỆ THỐNG DEMO TRỰC QUAN (RẠCH RÒI AI THẬT VS MÔ PHỎNG V2)
    # Layout: Left 3-Tab Editorial Breakdown + Right Clean Showcase Image (demo_placeholder.png)
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    set_bg(s13, C_IVORY)
    add_header(s13, "ỨNG DỤNG THỰC TẾ", "Hệ thống Demo Web: Rạch ròi AI Thật vs Mô phỏng V2", 13)

    add_hairline(s13, 0.72, 1.48, 11.89, 0.024, C_TEAL, name="!!accent_spine")
    add_rect(s13, 0.72, 1.54, 4.10, 0.05, fill=C_TEAL, name="!!flow_card")

    # Left panel: 3 tabs breakdown
    tabs_s13 = [
        ("TAB 1 · DỰ ĐOÁN SỚM & BÁO CHÍ SỐNG",
         "Chạy checkpoint SBi-FAGAT thật trên 10 mẫu Test VN hoặc kéo bình luận trực tiếp (VnExpress, Dân Trí, Tuổi Trẻ, Guardian, HN) + Mega-Thread 10k.",
         C_TEAL),
        ("TAB 2 · BẢN ĐỒ CỘNG ĐỒNG 2 PHE",
         "Hiển thị mạng xã hội người dùng Tầng 2 (13,718 users) và nối tác giả bài báo sống vào lịch sử tranh luận.",
         C_INK),
        ("TAB 3 · ĐỐI CHỨNG V1 VS MÔ PHỎNG V2",
         "Đánh dấu rạch ròi kết quả suy luận AI Thật (V1) tách biệt với vùng giả lập / chờ checkpoint V2 (không trộn nhãn).",
         C_AMBER),
    ]
    for idx, (tt, td, tcol) in enumerate(tabs_s13):
        y0 = 1.78 + idx * 1.66
        add_text(s13, 0.72, y0, 4.15, 0.30, text=tt, font_name=FONT_SANS_SEMI, size=11.5, color=tcol, bold=True,
                 name=f"anim_fly_right_tab{idx}")
        add_text(s13, 0.72, y0 + 0.32, 4.15, 1.15, text=td, font_name=FONT_SANS, size=12.0, color=C_SLATE, line_spacing=1.28)
        if idx < 2:
            add_hairline(s13, 0.72, y0 + 1.52, 4.15, 0.010, C_HAIR_LIGHT)

    # Right showcase image frame (live browser screenshot from redesigned 3-tab demo)
    add_rect(s13, 5.12, 1.66, 7.49, 5.14, fill=C_WHITE, line_color=C_HAIR_LIGHT, line_pt=1.0)
    s13.shapes.add_picture(str(ASSETS_DIR / "demo_live_preview.png"), Inches(5.20), Inches(1.94), width=Inches(7.33))

    add_footer(s13, "Chạy cục bộ hoàn toàn (http://127.0.0.1:8765/) · Bảo vệ chống SSRF/CSRF & cảnh báo ngoại suy OOD")

    # =========================================================================
    # SLIDE 14: OBSIDIAN FINALE — 4 ĐÓNG GÓP CỐT LÕI & MỜI TRẢI NGHIỆM DEMO
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    set_bg(s14, C_OBSIDIAN)
    add_header(s14, "TỔNG KẾT & TRÌNH DIỄN", "4 đóng góp cốt lõi & Mời Thầy trải nghiệm Demo", 14,
               dark=True, kicker_color=C_TEAL_BRIGHT)

    add_hairline(s14, 0.72, 1.48, 11.89, 0.024, C_TEAL_BRIGHT, name="!!accent_spine")
    add_ghost_flow_card(s14)

    contribs = [
        ("01", "Kiến trúc 2 tầng SBi-FAGAT & CausalTGN-Link",
         "Giải quyết đồng thời dự đoán sớm trên cây thưa K=20 và dự báo liên kết người dùng vĩ mô xuyên chủ đề."),
        ("02", "Kỷ luật chống rò rỉ 5 giao thức & β-NLL",
         "Đánh giá trung thực qua 5 seeds; tự từ chối ca mơ hồ giúp giảm -30.8% rủi ro sai số quy mô."),
        ("03", "Phát hiện xã hội học về diễn đàn VN",
         "Chứng minh cộng đồng tranh cãi đa phe dây chuyền (Davis 94.05%) chứ không đóng kén 2 cực (RWC -0.0925)."),
        ("04", "Chẩn đoán gốc & Bước nhảy V2 đã kiểm chứng",
         "Dual-Human IAA (QWK 0.7283), EN Gate 2 PASS (κ 0.3253), VN Qwen2.5-3B ep2.0 (val_κ 0.5357)."),
    ]
    for idx, (num, ctitle, cdesc) in enumerate(contribs):
        y0 = 1.76 + idx * 1.24
        add_text(s14, 0.72, y0, 0.68, 0.50, text=num, font_name=FONT_ARCH, size=24.0, color=C_TEAL_BRIGHT, bold=True,
                 name=f"anim_fly_right_c{idx}")
        add_text(s14, 1.48, y0, 6.10, 0.34, text=ctitle, font_name=FONT_SERIF, size=15.5, color=C_IVORY, bold=True)
        add_text(s14, 1.48, y0 + 0.36, 6.10, 0.72, text=cdesc, font_name=FONT_SANS, size=11.8, color=C_MUTED_LIGHT, line_spacing=1.24)
        if idx < 3:
            add_hairline(s14, 1.48, y0 + 1.12, 6.05, 0.008, C_HAIR_DARK)

    # Vertical hairline separating Demo invitation on right
    add_hairline(s14, 7.88, 1.76, 0.015, 4.90, C_HAIR_DARK)

    add_text(s14, 8.20, 1.92, 4.40, 0.30, text="TRÌNH DIỄN TRỰC TIẾP",
             font_name=FONT_SANS_SEMI, size=10.5, color=C_AMBER_BRIGHT, bold=True, letter_spacing=160)
    add_text(s14, 8.20, 2.34, 4.40, 1.65,
             text="Kính mời Quý Thầy Cô trải nghiệm hệ thống Demo Web trực tiếp & đặt câu hỏi phản biện.",
             font_name=FONT_SERIF, size=22.0, color=C_IVORY, bold=True, line_spacing=1.22,
             name="anim_float_invite")
    add_hairline(s14, 8.20, 4.25, 2.20, 0.025, C_TEAL_BRIGHT)
    add_rich_paragraphs(
        s14, 8.20, 4.50, 4.40, 2.05,
        [
            {"runs": [("Nhóm 11 · Lớp SIC-AI-N05", FONT_SANS_SEMI, 13.0, C_IVORY, True, False)], "space_after": 6},
            {"runs": [("• Vũ Hiếu Kiên (DTC245200244)", FONT_SANS, 12.0, C_MUTED_LIGHT, False, False)], "space_after": 4},
            {"runs": [("• Vũ Ngọc Anh Thuyên (DTC245200428)", FONT_SANS, 12.0, C_MUTED_LIGHT, False, False)], "space_after": 8},
            {"runs": [("GVHD: TS. Trần Quang Quý", FONT_SANS_SEMI, 12.0, C_TEAL_BRIGHT, True, False)], "space_after": 0},
        ],
        name="anim_fly_up_closing",
    )
    add_footer(s14, "Trân trọng cảm ơn Quý Thầy Cô đã lắng nghe!", dark=True)

    # Embed XML Morph fallback on slides 2..14
    for idx, sl in enumerate(prs.slides):
        if idx >= 1:
            embed_morph_xml_fallback(sl, duration_ms=1150)

    prs.save(str(OUTPUT_PPTX))
    print(f"Saved base PPTX: {OUTPUT_PPTX} ({len(prs.slides)} slides)")


def apply_com_morph_animation_and_export() -> None:
    """Open PPTX via Windows PowerPoint COM, attach Morph + staggered animations, save, and export 1920x1080 PNGs."""
    import win32com.client

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for old_png in PREVIEW_DIR.glob("*.png"):
        old_png.unlink()
    for old_png in PREVIEW_DIR.glob("*.PNG"):
        old_png.unlink()

    ppt = None
    pres = None
    try:
        ppt = win32com.client.Dispatch("PowerPoint.Application")
        ppt.Visible = 1
        pres = ppt.Presentations.Open(str(OUTPUT_PPTX), WithWindow=True)

        # Constants from ppt-pro/references/morph_and_motion_cookbook.md
        ppEffectFadeSmoothly = 3849
        ppEffectMorphByObject = 3954
        msoAnimTriggerWithPrevious = 2
        msoAnimEffectFly = 2
        msoAnimEffectFade = 10
        msoAnimEffectWipe = 22
        msoAnimEffectFloat = 30
        msoAnimEffectFadedZoom = 48
        msoAnimDirectionUp = 1
        msoAnimDirectionRight = 2
        msoAnimDirectionLeft = 4

        for s_idx in range(1, pres.Slides.Count + 1):
            sl = pres.Slides(s_idx)
            tr = sl.SlideShowTransition
            tr.AdvanceOnClick = True
            if s_idx == 1:
                tr.EntryEffect = ppEffectFadeSmoothly
                tr.Duration = 0.9
            else:
                tr.EntryEffect = ppEffectMorphByObject
                tr.Duration = 1.15

            # Clear any existing animations and add staggered kinetic effects
            seq = sl.TimeLine.MainSequence
            while seq.Count > 0:
                seq.Item(1).Delete()

            anim_shapes = [shp for shp in sl.Shapes if shp.Name.startswith("anim_")]
            for a_idx, shp in enumerate(anim_shapes):
                nm = shp.Name
                direction = None
                if nm.startswith("anim_float_"):
                    eff_id = msoAnimEffectFloat
                elif nm.startswith("anim_zoom_"):
                    eff_id = msoAnimEffectFadedZoom
                elif nm.startswith("anim_wipe_"):
                    eff_id = msoAnimEffectWipe
                    direction = msoAnimDirectionRight
                elif nm.startswith("anim_fly_up_"):
                    eff_id = msoAnimEffectFly
                    direction = msoAnimDirectionUp
                elif nm.startswith("anim_fly_left_"):
                    eff_id = msoAnimEffectFly
                    direction = msoAnimDirectionLeft
                elif nm.startswith("anim_fly_right_"):
                    eff_id = msoAnimEffectFly
                    direction = msoAnimDirectionRight
                else:
                    eff_id = msoAnimEffectFade

                eff = seq.AddEffect(Shape=shp, effectId=eff_id, trigger=msoAnimTriggerWithPrevious)
                if direction is not None:
                    try:
                        eff.EffectParameters.Direction = direction
                    except Exception:
                        pass
                eff.Timing.Duration = 0.65
                eff.Timing.TriggerDelayTime = min(0.60, a_idx * 0.12)
                eff.Timing.SmoothEnd = True
                eff.Timing.SmoothStart = False

        pres.Save()
        pres.Export(str(PREVIEW_DIR), "PNG", 1920, 1080)
        print("Exported 1920x1080 PNG slides via PowerPoint COM.")
    finally:
        if pres is not None:
            try:
                pres.Close()
            except Exception:
                pass
        if ppt is not None:
            try:
                ppt.Quit()
            except Exception:
                pass
        time.sleep(0.8)

    # Normalize Vietnamese/English Office export filenames to Slide1.PNG .. Slide14.PNG
    for fpath in list(PREVIEW_DIR.iterdir()):
        if fpath.is_file() and fpath.suffix.lower() == ".png":
            m = re.search(r"(\d+)$", fpath.stem)
            if m:
                num = int(m.group(1))
                target = PREVIEW_DIR / f"Slide{num}.PNG"
                if fpath.resolve() != target.resolve():
                    if target.exists():
                        target.unlink()
                    fpath.rename(target)

    exported = sorted(PREVIEW_DIR.glob("Slide*.PNG"), key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
    print(f"Normalized {len(exported)} preview PNGs in {PREVIEW_DIR}:")
    for p in exported:
        print(f"  - {p.name}")


if __name__ == "__main__":
    build_deck()
    apply_com_morph_animation_and_export()
