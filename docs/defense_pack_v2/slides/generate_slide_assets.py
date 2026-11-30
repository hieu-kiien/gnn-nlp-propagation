"""Generate crisp 300-DPI editorial diagrams for the 14-slide defense deck."""

import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ASSETS_DIR = r"d:\1. LapTrinh\4_AI\docs\defense_pack_v2\slides\assets"
os.makedirs(ASSETS_DIR, exist_ok=True)

IVORY = "#F7F5F0"
OBSIDIAN = "#131820"
INK = "#18202C"
SLATE = "#526072"
HAIRLINE = "#D6D0C4"
TEAL = "#0F766E"
TEAL_LIGHT = "#E6F3F1"
BRICK = "#B8292F"
BRICK_LIGHT = "#FBEAEA"
AMBER = "#B45309"
AMBER_LIGHT = "#FEF3C7"
CARD_BG = "#FFFFFF"

plt.rcParams["font.family"] = "Segoe UI"
plt.rcParams["axes.unicode_minus"] = False


def make_cover_network():
    fig, ax = plt.subplots(figsize=(5.6, 6.8), dpi=300)
    fig.patch.set_facecolor(OBSIDIAN)
    ax.set_facecolor(OBSIDIAN)
    rng = np.random.default_rng(42)

    # Create two camps + neutral bridge nodes in a clean editorial constellation
    camp_a = np.column_stack([rng.normal(0.32, 0.13, 14), rng.normal(0.66, 0.14, 14)])
    camp_b = np.column_stack([rng.normal(0.72, 0.13, 14), rng.normal(0.34, 0.14, 14)])
    bridge = np.array([[0.50, 0.52], [0.46, 0.44], [0.56, 0.58], [0.38, 0.40], [0.64, 0.62]])
    pts = np.vstack([camp_a, camp_b, bridge])

    # Within camp edges (Teal / positive)
    for i in range(14):
        for j in range(i + 1, 14):
            d = np.linalg.norm(camp_a[i] - camp_a[j])
            if d < 0.24:
                ax.plot([camp_a[i, 0], camp_a[j, 0]], [camp_a[i, 1], camp_a[j, 1]],
                        color="#14B8A6", alpha=0.28, lw=1.0, zorder=1)
    for i in range(14):
        for j in range(i + 1, 14):
            d = np.linalg.norm(camp_b[i] - camp_b[j])
            if d < 0.24:
                ax.plot([camp_b[i, 0], camp_b[j, 0]], [camp_b[i, 1], camp_b[j, 1]],
                        color="#94A3B8", alpha=0.22, lw=0.9, zorder=1)

    # Cross camp conflict edges (Brick / dashed)
    for i in range(0, 14, 2):
        for j in range(1, 14, 3):
            if np.linalg.norm(camp_a[i] - camp_b[j]) < 0.56:
                ax.plot([camp_a[i, 0], camp_b[j, 0]], [camp_a[i, 1], camp_b[j, 1]],
                        color="#EF4444", alpha=0.26, lw=0.85, ls=(0, (4, 3)), zorder=1)

    # Bridge connections
    for b in bridge:
        for idx in rng.choice(14, 3, replace=False):
            ax.plot([b[0], camp_a[idx, 0]], [b[1], camp_a[idx, 1]], color="#F59E0B", alpha=0.22, lw=0.8, zorder=1)
            ax.plot([b[0], camp_b[idx, 0]], [b[1], camp_b[idx, 1]], color="#F59E0B", alpha=0.22, lw=0.8, zorder=1)

    ax.scatter(camp_a[:, 0], camp_a[:, 1], s=rng.uniform(38, 120, 14), color="#14B8A6",
               edgecolors="#F7F5F0", linewidths=0.7, alpha=0.88, zorder=3)
    ax.scatter(camp_b[:, 0], camp_b[:, 1], s=rng.uniform(38, 120, 14), color="#EF4444",
               edgecolors="#F7F5F0", linewidths=0.7, alpha=0.85, zorder=3)
    ax.scatter(bridge[:, 0], bridge[:, 1], s=75, color="#F59E0B",
               edgecolors="#F7F5F0", linewidths=0.8, alpha=0.9, zorder=4)

    # Subtle labels
    ax.text(0.18, 0.89, "PHE ỦNG HỘ (+)", color="#2DD4BF", fontsize=9.5, fontweight="bold")
    ax.text(0.63, 0.11, "PHE PHẢN ĐỐI (-)", color="#F87171", fontsize=9.5, fontweight="bold")
    ax.text(0.42, 0.03, "Cấu trúc đối đầu có dấu · SBi-FAGAT", color="#64748B", fontsize=8.5, ha="center")

    ax.set_xlim(0.0, 1.03)
    ax.set_ylim(0.0, 0.96)
    ax.axis("off")
    plt.tight_layout(pad=0.1)
    fig.savefig(os.path.join(ASSETS_DIR, "cover_network.png"), dpi=300, facecolor=OBSIDIAN)
    plt.close(fig)


def _draw_box(ax, x, y, w, h, title, lines, border=INK, bg=CARD_BG, title_color=INK, lw=1.1, header_bar=None):
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.012",
                          facecolor=bg, edgecolor=border, linewidth=lw, zorder=2)
    ax.add_patch(rect)
    if header_bar:
        bar = FancyBboxPatch((x, y + h - 0.065), w, 0.065, boxstyle="round,pad=0.0,rounding_size=0.0",
                             facecolor=header_bar, edgecolor="none", zorder=3)
        ax.add_patch(bar)
        ax.text(x + w / 2, y + h - 0.033, title, color="white", fontsize=9.5,
                fontweight="bold", ha="center", va="center", zorder=4)
        body_y = y + h - 0.115
    else:
        ax.text(x + w / 2, y + h - 0.055, title, color=title_color, fontsize=10.0,
                fontweight="bold", ha="center", va="center", zorder=4)
        ax.plot([x + 0.015, x + w - 0.015], [y + h - 0.095, y + h - 0.095], color=HAIRLINE, lw=0.8, zorder=3)
        body_y = y + h - 0.135

    for idx, line in enumerate(lines):
        ax.text(x + w / 2, body_y - idx * 0.060, line, color=INK, fontsize=8.5,
                ha="center", va="top", zorder=4)


def _arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.4, style="-|>", ls="-"):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13,
                          color=color, linewidth=lw, linestyle=ls, zorder=3)
    ax.add_patch(arr)


def make_slide4_pipeline():
    fig, ax = plt.subplots(figsize=(12.2, 5.2), dpi=300)
    fig.patch.set_facecolor(IVORY)
    ax.set_facecolor(IVORY)

    # 6 stages horizontally across x=[0.01, 0.99]
    # Stage 0: Input
    _draw_box(ax, 0.01, 0.22, 0.145, 0.56, "ĐẦU VÀO SỚM",
              ["Bài đăng gốc", "+ 20 bình luận đầu", "(Cắt cứng t ≤ t_K)", "Cây thưa ≤ 21 nút", "Khởi tạo mù tương lai"],
              border=INK, bg="#FFFFFF", header_bar=INK)

    # Station 1: Preprocessing
    _draw_box(ax, 0.185, 0.22, 0.155, 0.56, "1. DỌN RÁC & NỐI MẠCH",
              ["Ẩn danh hóa SHA-256", "Che SĐT / CCCD / PII", "Path Contraction", "+ Neutral Bridge", "Cứu nhánh mồ côi"],
              border=SLATE, bg="#FFFFFF", header_bar=SLATE)

    # Station 2: Isolated NLP
    _draw_box(ax, 0.37, 0.22, 0.165, 0.56, "2. ĐỌC LẬP TRƯỜNG",
              ["SpanPool (768 chiều)", "Đọc riêng 2 đầu:", "• Lập trường (Cha→Con)", "• Thù địch (chỉ đọc Con)", "Chặn lây chửi bậy"],
              border=TEAL, bg="#FFFFFF", header_bar=TEAL)

    # Station 3: Tier 1 SBi-FAGAT
    _draw_box(ax, 0.565, 0.22, 0.175, 0.56, "3. TẦNG 1: SBi-FAGAT",
              ["Van đổi dấu 2 chiều", "Trên-Xuống & Dưới-Lên", "Tách phe Ủng hộ /", "Phản đối rõ nét", "Camp Dipole + β-NLL"],
              border=TEAL, bg=TEAL_LIGHT, header_bar=TEAL)

    # Station 4: Tier 2 Macro
    _draw_box(ax, 0.77, 0.54, 0.215, 0.34, "4. TẦNG 2: MẠNG VĨ MÔ",
              ["Chiếu user xuyên chủ đề", "Đo Davis Balance & RWC", "CausalTGN-Link dự báo"],
              border=AMBER, bg="#FFFFFF", header_bar=AMBER)

    # Output box
    _draw_box(ax, 0.77, 0.06, 0.215, 0.43, "ĐẦU RA (5 CHỈ SỐ)",
              ["1. Quy mô bùng nổ (N)", "2. Độ chia rẽ cộng đồng", "3. Phân loại tin đồn", "4. Độ tự tin AI (β-NLL)", "5. Bản đồ 2 phe người dùng"],
              border=BRICK, bg="#FFFFFF", header_bar=BRICK)

    _arrow(ax, 0.155, 0.50, 0.185, 0.50, color=INK)
    _arrow(ax, 0.340, 0.50, 0.370, 0.50, color=SLATE)
    _arrow(ax, 0.535, 0.50, 0.565, 0.50, color=TEAL)
    # Branch from Tier 1 to Tier 2 and Output
    _arrow(ax, 0.740, 0.58, 0.770, 0.70, color=AMBER)
    _arrow(ax, 0.740, 0.40, 0.770, 0.28, color=BRICK)
    _arrow(ax, 0.878, 0.54, 0.878, 0.49, color=AMBER)

    # Bottom track bar showing offline vs inference separation
    ax.plot([0.01, 0.74], [0.11, 0.11], color=HAIRLINE, lw=1.2)
    ax.text(0.375, 0.06, "Tách rời trích xuất đặc trưng NLP (.pt) → Huấn luyện GNN nhanh, không rò rỉ dữ liệu tương lai",
            color=SLATE, fontsize=9.2, fontweight="bold", ha="center")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.92)
    ax.axis("off")
    plt.tight_layout(pad=0.1)
    fig.savefig(os.path.join(ASSETS_DIR, "fig_slide4_pipeline.png"), dpi=300, facecolor=IVORY)
    plt.close(fig)


def make_slide5_diagrams():
    # Left diagram: Path Contraction vs Neutral Bridge
    fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=300)
    fig.patch.set_facecolor(IVORY)
    ax.set_facecolor(IVORY)

    # Left half: Direct contraction (risk)
    ax.text(0.24, 0.92, "Nối thẳng (Rủi ro 99.8%)", color=BRICK, fontsize=9.8, fontweight="bold", ha="center")
    nodes_l = [(0.24, 0.75, "Bài gốc", INK), (0.24, 0.50, "[Đã xóa]", "#94A3B8"), (0.24, 0.22, "Con: \"Chửi...\"", BRICK)]
    for x, y, lbl, c in nodes_l:
        ax.scatter([x], [y], s=420, color=c, zorder=4)
        ax.text(x + 0.055, y, lbl, color=INK, fontsize=8.5, va="center")
    ax.plot([0.24, 0.24], [0.75, 0.50], color="#CBD5E1", lw=1.5, ls="--", zorder=2)
    ax.plot([0.24, 0.24], [0.50, 0.22], color="#CBD5E1", lw=1.5, ls="--", zorder=2)
    arr = FancyArrowPatch((0.20, 0.24), (0.20, 0.73), connectionstyle="arc3,rad=-0.45",
                          arrowstyle="-|>", mutation_scale=12, color=BRICK, lw=1.8, zorder=3)
    ax.add_patch(arr)
    ax.text(0.05, 0.48, "Đảo dấu!\nÉp Con\nchửi Gốc", color=BRICK, fontsize=8.0, fontweight="bold", ha="center")

    # Divider
    ax.plot([0.50, 0.50], [0.08, 0.92], color=HAIRLINE, lw=0.9)

    # Right half: Neutral Bridge
    ax.text(0.75, 0.92, "Neutral Bridge (An toàn)", color=TEAL, fontsize=9.8, fontweight="bold", ha="center")
    nodes_r = [(0.74, 0.75, "Bài gốc", INK), (0.74, 0.50, "Cầu trung tính", TEAL), (0.74, 0.22, "Con giữ mạch", TEAL)]
    for x, y, lbl, c in nodes_r:
        ax.scatter([x], [y], s=420, color=c, zorder=4)
        ax.text(x + 0.055, y, lbl, color=INK, fontsize=8.5, va="center")
    _arrow(ax, 0.74, 0.54, 0.74, 0.70, color=TEAL, lw=1.8)
    _arrow(ax, 0.74, 0.26, 0.74, 0.45, color=TEAL, lw=1.8)
    ax.text(0.75, 0.06, "Cứu 6 cây / 160 nhánh mồ côi (en_debate)", color=TEAL, fontsize=8.5, fontweight="bold", ha="center")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    plt.tight_layout(pad=0.08)
    fig.savefig(os.path.join(ASSETS_DIR, "fig_slide5_contraction.png"), dpi=300, facecolor=IVORY)
    plt.close(fig)

    # Right diagram: Isolated NLP
    fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=300)
    fig.patch.set_facecolor(IVORY)
    ax.set_facecolor(IVORY)

    _draw_box(ax, 0.04, 0.62, 0.42, 0.28, "BÌNH LUẬN CHA (ĐỘC HẠI)",
              ["\"Nói toàn câu vô học...\""], border=BRICK, bg=BRICK_LIGHT, title_color=BRICK)
    _draw_box(ax, 0.54, 0.62, 0.42, 0.28, "BÌNH LUẬN CON (LỊCH SỰ)",
              ["\"Mình nghĩ góc nhìn này chưa đủ.\""], border=TEAL, bg=TEAL_LIGHT, title_color=TEAL)

    _draw_box(ax, 0.04, 0.08, 0.42, 0.34, "Đầu Lập Trường (Stance)",
              ["Đọc ngữ cảnh: [Cha] → [Con]", "Hiểu Con đang phản hồi ai"], border=INK, bg="#FFFFFF", title_color=INK)
    _draw_box(ax, 0.54, 0.08, 0.42, 0.34, "Đầu Thù Địch (Cô lập)",
              ["CHỈ đọc span [Con]", "Chặn 100% lây bẩn từ Cha"], border=TEAL, bg="#FFFFFF", title_color=TEAL)

    _arrow(ax, 0.25, 0.62, 0.25, 0.42, color=SLATE, lw=1.5)
    _arrow(ax, 0.68, 0.62, 0.35, 0.42, color=SLATE, lw=1.4, ls="--")
    _arrow(ax, 0.75, 0.62, 0.75, 0.42, color=TEAL, lw=2.0)
    # Cross out leakage from Cha to Hostility head
    ax.plot([0.36, 0.54], [0.62, 0.30], color=BRICK, lw=1.4, ls=":")
    ax.text(0.47, 0.47, "[X] CHẶN", color=BRICK, fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.15", fc=IVORY, ec="none"))

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.96)
    ax.axis("off")
    plt.tight_layout(pad=0.08)
    fig.savefig(os.path.join(ASSETS_DIR, "fig_slide5_isolation.png"), dpi=300, facecolor=IVORY)
    plt.close(fig)


def make_slide6_intuition():
    fig, ax = plt.subplots(figsize=(12.0, 4.4), dpi=300)
    fig.patch.set_facecolor(IVORY)
    ax.set_facecolor(IVORY)

    # Left panel: Standard GCN (over-smoothing / blurring)
    ax.text(0.24, 0.93, "GCN THÔNG THƯỜNG (Cộng trung bình không dấu)",
            color=BRICK, fontsize=11.0, fontweight="bold", ha="center")
    # Input nodes
    ax.scatter([0.105, 0.105], [0.68, 0.34], s=1850, color=[TEAL, BRICK], zorder=4)
    ax.text(0.105, 0.68, "Ủng hộ\n(+1)", color="white", fontsize=8.4, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(0.105, 0.34, "Phản đối\n(-1)", color="white", fontsize=8.4, fontweight="bold", ha="center", va="center", zorder=5)

    # Arrows into gray blob
    _arrow(ax, 0.15, 0.64, 0.315, 0.53, color=SLATE, lw=1.8)
    _arrow(ax, 0.15, 0.38, 0.315, 0.47, color=SLATE, lw=1.8)
    ax.text(0.225, 0.635, "+1 × w", color=SLATE, fontsize=8.8)
    ax.text(0.225, 0.365, "+1 × w", color=SLATE, fontsize=8.8)

    # Mixed gray circle
    ax.scatter([0.37], [0.50], s=3600, color="#64748B", edgecolors=INK, linewidths=1.2, zorder=4)
    ax.text(0.37, 0.50, "Chập thành\n1 cục xám\n(≈ 0)", color="white", fontsize=8.6, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(0.24, 0.11, "Mất tín hiệu đối đầu → Không đo được mức độ chia rẽ",
            color=BRICK, fontsize=9.2, fontweight="bold", ha="center")

    # Center hairline
    ax.plot([0.495, 0.495], [0.06, 0.94], color=HAIRLINE, lw=1.2)

    # Right panel: SBi-FAGAT
    ax.text(0.75, 0.93, "SBi-FAGAT (Van đổi dấu 2 chiều + Camp Dipole)",
            color=TEAL, fontsize=11.0, fontweight="bold", ha="center")

    # Input nodes
    ax.scatter([0.555, 0.555], [0.68, 0.34], s=1850, color=[TEAL, BRICK], zorder=4)
    ax.text(0.555, 0.68, "Ủng hộ\n(+1)", color="white", fontsize=8.4, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(0.555, 0.34, "Phản đối\n(-1)", color="white", fontsize=8.4, fontweight="bold", ha="center", va="center", zorder=5)

    # Valve boxes (taller so both lines sit comfortably inside)
    _draw_box(ax, 0.635, 0.56, 0.16, 0.24, "Van Đồng Tình", ["Kéo gần nhau", "(hệ số dương +)"],
              border=TEAL, bg=TEAL_LIGHT, title_color=TEAL)
    _draw_box(ax, 0.635, 0.22, 0.16, 0.24, "Van Phản Đối", ["Đổi dấu, đẩy xa", "(hệ số âm −)"],
              border=BRICK, bg=BRICK_LIGHT, title_color=BRICK)

    _arrow(ax, 0.595, 0.68, 0.635, 0.68, color=TEAL, lw=2.0)
    _arrow(ax, 0.595, 0.34, 0.635, 0.34, color=BRICK, lw=2.0)

    # Output two separate poles + Camp Dipole double arrow
    ax.scatter([0.885, 0.885], [0.68, 0.34], s=1750, color=[TEAL, BRICK], edgecolors=INK, linewidths=1.0, zorder=4)
    ax.text(0.885, 0.68, "Cực +", color="white", fontsize=9.5, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(0.885, 0.34, "Cực −", color="white", fontsize=9.5, fontweight="bold", ha="center", va="center", zorder=5)

    _arrow(ax, 0.795, 0.68, 0.845, 0.68, color=TEAL, lw=2.0)
    _arrow(ax, 0.795, 0.34, 0.845, 0.34, color=BRICK, lw=2.0)

    # Bidirectional TD/BU arrows note
    _arrow(ax, 0.885, 0.43, 0.885, 0.59, color=INK, lw=1.6, style="<|-|>")
    ax.text(0.955, 0.51, "Camp\nDipole\n(khoảng cách\n2 phe)", color=INK, fontsize=8.5, fontweight="bold", ha="center", va="center")

    ax.text(0.75, 0.11, "Truyền tin Trên-Xuống & Dưới-Lên giữ 2 phe tách bạch sắc nét",
            color=TEAL, fontsize=9.2, fontweight="bold", ha="center")

    ax.set_xlim(0.02, 1.01)
    ax.set_ylim(0.04, 0.98)
    ax.axis("off")
    plt.tight_layout(pad=0.08)
    fig.savefig(os.path.join(ASSETS_DIR, "fig_slide6_intuition.png"), dpi=300, facecolor=IVORY)
    plt.close(fig)


def make_slide8_training():
    fig, ax = plt.subplots(figsize=(12.0, 2.35), dpi=300)
    fig.patch.set_facecolor(IVORY)
    ax.set_facecolor(IVORY)

    _draw_box(ax, 0.01, 0.24, 0.21, 0.64, "1. KHÓA MÙ TƯƠNG LAI",
              ["Chỉ đọc t ≤ t_K (K=10/20)", "Nhãn y_polar tính trên t > t_K", "Cấm lọt biến tương lai vào X"],
              border=BRICK, bg="#FFFFFF", header_bar=BRICK)

    _draw_box(ax, 0.26, 0.24, 0.27, 0.64, "2. 5 GIAO THỨC SPLIT ĐỘC LẬP",
              ["• VN Canonical (70/15/15)", "• VN 39-Cluster (K-Means ViSoBERT)", "• VN Temporal Holdout (cắt thời gian)", "• PHEME Inductive & 5-Fold LOO"],
              border=INK, bg="#FFFFFF", header_bar=INK)

    _draw_box(ax, 0.57, 0.24, 0.20, 0.64, "3. CHẠY 5 SEEDS CHUẨN",
              ["[42, 100, 2024, 777, 999]", "Early Stopping theo task_loss", "Đối chứng công bằng 17 mô hình"],
              border=TEAL, bg="#FFFFFF", header_bar=TEAL)

    _draw_box(ax, 0.81, 0.24, 0.18, 0.64, "4. KIỂM ĐỊNH THỐNG KÊ",
              ["Holm-Bonferroni & Bootstrap", "Permutation Null (20 vòng)", "Dual-Human IAA (QWK 0.728)"],
              border=AMBER, bg="#FFFFFF", header_bar=AMBER)

    _arrow(ax, 0.22, 0.56, 0.26, 0.56, color=INK, lw=1.6)
    _arrow(ax, 0.53, 0.56, 0.57, 0.56, color=INK, lw=1.6)
    _arrow(ax, 0.77, 0.56, 0.81, 0.56, color=INK, lw=1.6)

    ax.set_xlim(0, 1)
    ax.set_ylim(0.18, 0.92)
    ax.axis("off")
    plt.tight_layout(pad=0.04)
    fig.savefig(os.path.join(ASSETS_DIR, "fig_slide8_training.png"), dpi=300, facecolor=IVORY)
    plt.close(fig)


def make_slide11_bottleneck():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.8, 5.2), dpi=300,
                                   gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0.42})
    fig.patch.set_facecolor(OBSIDIAN)
    for ax in (ax1, ax2):
        ax.set_facecolor(OBSIDIAN)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#334155")
        ax.spines["left"].set_color("#334155")
        ax.tick_params(colors="#CBD5E1", labelsize=8.5)

    # Top chart: V1 Stance Failure Metrics
    labels = ["Lỗi đảo cực khi chửi\nbên thứ 3 (4/7 ca)", "Cạnh độc hại (h≥0.5)\nbị đẩy sai cực", "Vá Heuristic Router\nchỉ đổi được (1/53 ca)"]
    vals = [57.1, 62.97, 1.89]
    colors = ["#EF4444", "#F87171", "#F59E0B"]
    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, vals, height=0.52, color=colors, edgecolor="none")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, color="#F7F5F0", fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 82)
    ax1.set_title("CHẨN ĐOÁN GỐC: VÌ SAO NHÃN CẠNH V1 BỊ HỎNG?", color="#F7F5F0",
                  fontsize=10.0, fontweight="bold", loc="left", pad=10)
    for b, v, note in zip(bars, vals, ["57.1%", "62.97%", "1.9% (1/53) — κ tụt 0.10→0.097"]):
        ax1.text(v + 1.5, b.get_y() + b.get_height() / 2, note, color="#F7F5F0",
                 fontsize=8.6, fontweight="bold", va="center")

    # Bottom chart: VnExpress Case Study & Teacher Collapse
    cats = ["NLI V1 (VnExpress)", "Thử ViANLI (κ)", "Chưng cất nhỏ (κ)", "Thực tế VnExpress\n(Đối đầu 2 xe điện)"]
    scores = [0.090, -0.036, 0.124, 0.677]
    cols2 = ["#EF4444", "#94A3B8", "#F59E0B", "#2DD4BF"]
    x_pos = np.arange(len(cats))
    b2 = ax2.bar(x_pos, scores, width=0.48, color=cols2)
    ax2.axhline(0, color="#475569", lw=0.9)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(cats, color="#F7F5F0", fontsize=8.2)
    ax2.set_ylim(-0.15, 0.85)
    ax2.set_title("BẰNG CHỨNG THẤT BẠI MÔ HÌNH NHỎ & VNEXPRESS CASE STUDY", color="#F7F5F0",
                  fontsize=9.8, fontweight="bold", loc="left", pad=8)
    for rect, v in zip(b2, scores):
        va = "bottom" if v >= 0 else "top"
        dy = 0.025 if v >= 0 else -0.025
        ax2.text(rect.get_x() + rect.get_width() / 2, v + dy, f"{v:.3f}",
                 color="#F7F5F0", fontsize=8.8, fontweight="bold", ha="center", va=va)

    fig.subplots_adjust(left=0.33, right=0.96, top=0.91, bottom=0.12, hspace=0.45)
    fig.savefig(os.path.join(ASSETS_DIR, "fig_slide11_bottleneck.png"), dpi=300, facecolor=OBSIDIAN)
    plt.close(fig)


def make_demo_placeholder():
    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # Browser bar
    ax.add_patch(FancyBboxPatch((0.02, 0.89), 0.96, 0.08, boxstyle="round,pad=0,rounding_size=0.01",
                                facecolor="#131820", edgecolor="none"))
    ax.text(0.05, 0.93, "http://127.0.0.1:8765/   ·   SBi-FAGAT Local Web Demo",
            color="#F7F5F0", fontsize=8.8, fontweight="bold", va="center")

    # 3 Tabs header
    tabs = [("Tab 1: Dự đoán Sớm & Báo Chí Sống", TEAL, "#E6F3F1"),
            ("Tab 2: Bản đồ Cộng đồng 2 Phe", INK, "#F1F5F9"),
            ("Tab 3: Đối chứng V1 vs Mô phỏng V2", AMBER, "#FEF3C7")]
    for i, (lbl, col, bg) in enumerate(tabs):
        x0 = 0.02 + i * 0.325
        ax.add_patch(FancyBboxPatch((x0, 0.78), 0.31, 0.08, boxstyle="round,pad=0,rounding_size=0.008",
                                    facecolor=bg, edgecolor=col, linewidth=1.0))
        ax.text(x0 + 0.155, 0.82, lbl, color=col, fontsize=7.6, fontweight="bold", ha="center", va="center")

    # Main content frame
    ax.add_patch(FancyBboxPatch((0.02, 0.04), 0.96, 0.70, boxstyle="round,pad=0,rounding_size=0.01",
                                facecolor="#F7F5F0", edgecolor="#D6D0C4", linewidth=1.0))
    ax.text(0.50, 0.50, "VÙNG CHỜ ẢNH CHỤP WEB DEMO THỰC TẾ\n(demo_placeholder.png)",
            color=INK, fontsize=13.5, fontweight="bold", ha="center", va="center")
    ax.text(0.50, 0.33, "Sẽ thay bằng ảnh chụp màn hình 3 Tab từ Web Demo mới ở Bước 3:\n"
                        "• Tab 1: Phân tích VnExpress / Dân Trí / Reddit (AI Thật V1)\n"
                        "• Tab 2: Đồ thị 2 phe Tầng 2 (13,718 users)\n"
                        "• Tab 3: Tách nhãn [AI Thật] vs [Mô phỏng V2]",
            color=SLATE, fontsize=9.2, ha="center", va="center", linespacing=1.5)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    plt.tight_layout(pad=0.05)
    fig.savefig(os.path.join(ASSETS_DIR, "demo_placeholder.png"), dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    make_cover_network()
    make_slide4_pipeline()
    make_slide5_diagrams()
    make_slide6_intuition()
    make_slide8_training()
    make_slide11_bottleneck()
    make_demo_placeholder()
    print("Generated all 8 custom diagrams in", ASSETS_DIR)
