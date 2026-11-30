"""Generate V2 crisp charts for the 10+4 SIC-AI-N05 defense deck (matches editorial palette)."""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

SLIDES_DIR = Path(__file__).resolve().parent
ASSETS = SLIDES_DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

OLD_ASSETS = Path(r"D:\1. LapTrinh\Group11_SIC_AI_N05_Submission\slide_assets_v2")

# Editorial palette matching build_vn_slides.py
PAPER = "#FAFAF7"
INK = "#16202A"
MUTED = "#4A5568"
BLUE = "#1F4E79"
CRIMSON = "#B8292F"
TEAL = "#14746F"
AMBER = "#B45309"
SLATE = "#64748B"
BORDER = "#CBD5E1"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Calibri", "DejaVu Sans"]


def copy_static_v1_charts() -> None:
    for fname in [
        "chart_s4_intuition.png",
        "chart_s4_math_gates.png",
        "chart_s5_regimes.png",
        "chart_s6_ablation.png",
        "chart_s7_counterfactual.png",
        "chart_s8_uncertainty_dark.png",
        "chart_s9_topic_large.png",
    ]:
        src = OLD_ASSETS / fname
        if src.is_file():
            shutil.copy2(src, ASSETS / fname)


def make_chart_s3_pipeline_v2() -> None:
    fig, ax = plt.subplots(figsize=(12.2, 4.35), dpi=240)
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    boxes = [
        (
            1.2, 4.0, 22.0, 32.5, BLUE, "#EEF4FB",
            "1 · DỮ LIỆU & CHỐNG RÒ RỈ",
            "Gom chuỗi & khóa chia tập",
            [
                "• VN: 1,500 + vn_v2 (200)",
                "• PHEME: 2,664 + en_debate (200)",
                "• Cắt cứng t ≤ K (K=20 / K=10)",
                "• Neutral Bridge nút [deleted]",
                "  (xử lý 99.8% rủi ro đảo dấu)",
                "• Giả danh SHA-256 có muối",
            ],
            "nodes / edges.parquet",
        ),
        (
            26.2, 4.0, 22.8, 32.5, TEAL, "#EDF7F6",
            "2 · MODEL THẦY & CÔ LẬP",
            "V1 NLI → V2 Qwen2.5-3B LoRA",
            [
                "• Nút: SpanPool 768D + 10D",
                "  (+ 8D nhịp bùng phát cây)",
                "• Cô lập: đầu thù địch chỉ đọc reply",
                "• V1: mDeBERTa (κ=0.10, lỗi 57%)",
                "• V2: Qwen3B [A,B,C] LoRA",
                "  (EN PASS 0.325; VN 30-tree r=0.350)",
            ],
            "778D Nút + 2D Cạnh (.pt)",
        ),
        (
            52.0, 4.0, 22.8, 32.5, CRIMSON, "#FDF0F0",
            "3 · ĐỒ THỊ HAI TẦNG",
            "SBi-FAGAT (64D) & Tầng 2",
            [
                "• Tầng 1 SBi-FAGAT (137K ts):",
                "  Van có dấu + Van kích thích",
                "  Truyền 2 chiều Xuôi–Ngược",
                "  Camp Dipole + Nhánh β-NLL",
                "• Tầng 2 (11 mô hình):",
                "  CausalTGN-Link + Davis / RWC",
            ],
            "Tầng 1 Cây Sớm + Tầng 2 Vĩ mô",
        ),
        (
            77.8, 4.0, 21.0, 32.5, AMBER, "#FEF6EC",
            "4 · ỨNG DỤNG & QUÉT 10K",
            "Web Demo 3 Tab (127.0.0.1)",
            [
                "• Phân tích 7 lớp 1 bài viết:",
                "  Quy mô, Chia rẽ, Tin đồn, Ca khó,",
                "  Chủ đề Yin, So sánh A vs B, Tóm tắt",
                "• Báo sống VnExpress/Dân Trí/Tuổi Trẻ",
                "• Quét Mega-Thread 10,000 BL (39s)",
                "• V2*: sạch nhãn Qwen3B + PPI++",
            ],
            "13.7K VN | 36.6K PHEME",
        ),
    ]

    for i, (x, y, w, h, col, bg, tag, sub, bullets, foot) in enumerate(boxes):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.0",
            facecolor=bg, edgecolor=col, linewidth=1.8
        )
        ax.add_patch(rect)
        ax.text(x + 1.0, y + h - 2.4, tag, fontsize=9.2, fontweight="bold", color=col, va="center")
        ax.text(x + 1.0, y + h - 5.2, sub, fontsize=10.5, fontweight="bold", color=INK, va="center")
        ax.plot([x + 0.9, x + w - 0.9], [y + h - 7.1, y + h - 7.1], color=col, alpha=0.35, lw=1.0)
        for bi, b in enumerate(bullets):
            ax.text(x + 1.0, y + h - 9.8 - bi * 3.1, b, fontsize=8.45, color=INK, va="center")
        ax.plot([x + 0.9, x + w - 0.9], [y + 4.3, y + 4.3], color=col, alpha=0.30, lw=0.9)
        ax.text(x + w / 2, y + 2.1, foot, fontsize=8.8, fontweight="bold", color=col, ha="center", va="center")

        if i < len(boxes) - 1:
            ax.annotate(
                "", xy=(x + w + 2.75, 20.2), xytext=(x + w + 0.25, 20.2),
                arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.55", lw=1.8, color=INK)
            )

    ax.text(
        50, 1.3,
        "Mũi tên cô lập: đọc chữ & chấm lập trường một lần ra .pt → Tầng 1 (1 bài) & Tầng 2 (13.7K người dùng) dùng chung chuẩn chống rò rỉ.",
        ha="center", va="center", fontsize=8.8, color=MUTED, style="italic"
    )
    plt.tight_layout(pad=0.35)
    fig.savefig(ASSETS / "chart_s3_pipeline_v2.png", dpi=240, facecolor=PAPER)
    plt.close(fig)


def make_chart_s8_macro_11models() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 3.65), dpi=240, gridspec_kw={"width_ratios": [1.0, 1.35]})
    fig.patch.set_facecolor(PAPER)
    for ax in (ax1, ax2):
        ax.set_facecolor(PAPER)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(BORDER)
        ax.spines["bottom"].set_color(BORDER)

    # Panel (a): Tier 2 Sociology VN vs PHEME
    cats = ["Đối đầu\nnội phe", "Đối đầu\nliên phe", "Cân bằng yếu\nDavis (p<0.01)"]
    vn_v = [37.9, 57.0, 94.1]
    ph_v = [6.0, 60.6, 87.7]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax1.bar(x - w / 2, vn_v, w, color=BLUE, label="VN Reddit (13,718 users)")
    b2 = ax1.bar(x + w / 2, ph_v, w, color=CRIMSON, label="PHEME EN (36,606 active)")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=INK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.8, color=INK)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Tỷ lệ (%)", fontsize=9.2, color=INK, fontweight="bold")
    ax1.set_title("(a) Hình học cộng đồng: VN đa phe mở vs PHEME 2 phe", fontsize=10.0, fontweight="bold", color=INK, pad=8)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", edgecolor=BORDER)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (b): 11-Model VN Signed Link Prediction (sorted by Unseen ROC-AUC, exact values from summary_signed_link_vn_tgn_v1.md)
    models = [
        "CausalTGN-Link (11)",
        "FAGCN",
        "UserTextMLP",
        "SDGNN (Proxy)",
        "SBiFAGAT-Link",
        "PriorPairSign",
        "SiGAT (Proxy)",
        "BiEdgeGATv2",
        "StandardGCN",
    ]
    unseen_auc = [0.5884, 0.5801, 0.5774, 0.5762, 0.5758, 0.5755, 0.5564, 0.5550, 0.5425]
    overall_auc = [0.5884, 0.5849, 0.5906, 0.5821, 0.5903, 0.5907, 0.5672, 0.5710, 0.5643]

    y = np.arange(len(models))[::-1]
    h_bar = 0.36
    colors_un = [CRIMSON if i == 0 else AMBER for i in range(len(models))]
    bars_ov = ax2.barh(y + h_bar / 2, overall_auc, h_bar, color=BLUE, alpha=0.82, label="Chung (Overall ROC-AUC)")
    bars_un = ax2.barh(y - h_bar / 2, unseen_auc, h_bar, color=colors_un, label="Người dùng mới (Unseen ROC-AUC)")
    for i, (ov, un, yi) in enumerate(zip(overall_auc, unseen_auc, y)):
        ax2.text(ov + 0.0018, yi + h_bar / 2, f"{ov:.4f}", va="center", ha="left", fontsize=7.6, color=INK, fontweight="bold" if i in (0, 4, 5) else "normal")
        ax2.text(un + 0.0018, yi - h_bar / 2, f"{un:.4f}", va="center", ha="left", fontsize=7.6, color=CRIMSON if i == 0 else MUTED, fontweight="bold" if i == 0 else "normal")

    ax2.set_yticks(y)
    ax2.set_yticklabels(models, fontsize=8.4, color=INK)
    ax2.set_xlim(0.50, 0.625)
    ax2.set_xlabel("ROC-AUC dự báo liên kết có dấu VN (5 seeds · 0/24 vượt Holm–Bonf trên V1)", fontsize=8.6, color=INK, fontweight="bold")
    ax2.set_title("(b) Bảng 11 mô hình VN Link (7,455 Test edges)", fontsize=10.0, fontweight="bold", color=INK, pad=8)
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor=BORDER)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout(pad=0.6)
    fig.savefig(ASSETS / "chart_s8_macro_11models.png", dpi=240, facecolor=PAPER)
    plt.close(fig)


def make_chart_s9_v2_gate2_updated() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.10), dpi=240, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor(PAPER)
    for ax in (ax1, ax2):
        ax.set_facecolor(PAPER)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(BORDER)
        ax.spines["bottom"].set_color(BORDER)

    # Panel A: Stance Cohen's kappa
    lbl_a = [
        "VN V1\nNLI", "VN\nViANLI", "VN mDeBERTa\n6k FAIL",
        "VN Qwen3B\n6k Test120", "VN Frontier\nPilot", "VN V2*\nMục tiêu",
        "EN V1\nNLI", "EN Qwen3B\nPASS"
    ]
    val_a = [0.100, -0.036, 0.135, 0.364, 0.563, 0.550, -0.015, 0.325]
    col_a = [SLATE, CRIMSON, CRIMSON, BLUE, TEAL, AMBER, SLATE, TEAL]
    ba = ax1.bar(np.arange(len(lbl_a)), val_a, color=col_a, width=0.60, edgecolor=INK, linewidth=0.5)
    ba[5].set_hatch("///")
    ax1.axhline(0.40, color=CRIMSON, linestyle="--", lw=1.1, label="Cổng VN (κ ≥ 0.40)")
    ax1.axhline(0.30, color=TEAL, linestyle=":", lw=1.2, label="Cổng EN (κ ≥ 0.30)")
    ax1.axhline(0.0, color=INK, lw=0.7)
    for i, v in enumerate(val_a):
        s = f"≥{v:.2f}*" if i == 5 else f"{v:.3f}"
        if i == 3:
            ax1.text(i, v - 0.035, s, ha="center", va="top", fontsize=8.3, fontweight="bold", color="white")
        elif v >= 0:
            ax1.text(i, v + 0.016, s, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=INK)
        else:
            ax1.text(i, v - 0.018, s, ha="center", va="top", fontsize=8.3, fontweight="bold", color=INK)
    ax1.set_xticks(np.arange(len(lbl_a)))
    ax1.set_xticklabels(lbl_a, fontsize=8.0, color=INK)
    ax1.set_ylim(-0.12, 0.67)
    ax1.set_ylabel("Độ đồng thuận Cohen's κ (3 lớp)", fontsize=9.0, fontweight="bold", color=INK)
    ax1.set_title("(a) Model Thầy: Đã đo thật vs Mục tiêu V2*", fontsize=10.0, fontweight="bold", color=INK, pad=8)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", edgecolor=BORDER)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: 30-tree Pearson r + inversion rate annotation
    lbl_b = ["V1 NLI\n(30 cây)", "mDeBERTa\n6k FAIL", "Frontier\nPilot", "VN Qwen3B\n6k Test", "V2*\nMục tiêu", "2 Người\n(IAA)"]
    val_b = [0.028, -0.033, 0.335, 0.350, 0.450, 0.764]
    col_b = [SLATE, CRIMSON, TEAL, BLUE, AMBER, INK]
    bb = ax2.bar(np.arange(len(lbl_b)), val_b, color=col_b, width=0.58, edgecolor=INK, linewidth=0.5)
    bb[4].set_hatch("///")
    ax2.axhline(0.25, color=CRIMSON, linestyle="--", lw=1.1, label="Cổng cây VN (r ≥ 0.25)")
    ax2.axhline(0.0, color=INK, lw=0.7)
    for i, v in enumerate(val_b):
        s = f"≥{v:.2f}*" if i == 4 else f"{v:.3f}"
        if v >= 0:
            ax2.text(i, v + 0.018, s, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=INK)
        else:
            ax2.text(i, v - 0.020, s, ha="center", va="top", fontsize=8.3, fontweight="bold", color=INK)
    ax2.set_xticks(np.arange(len(lbl_b)))
    ax2.set_xticklabels(lbl_b, fontsize=8.0, color=INK)
    ax2.set_ylim(-0.12, 0.87)
    ax2.set_ylabel("Tương quan Pearson r trên 30 cây VN", fontsize=9.0, fontweight="bold", color=INK)
    ax2.set_title("(b) Khớp cây Test (1,895 cạnh) & Cứu 6/7 ca chửi bậy", fontsize=10.0, fontweight="bold", color=INK, pad=8)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", edgecolor=BORDER)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.text(
        0.5, 0.012,
        "Cột trơn = [ĐÃ ĐO THẬT] (lỗi đảo cực: V1 57.1% | mDeBERTa 6k 85.7% FAIL | Qwen3B 6k 14.3% | Frontier 0%). Cột gạch (*) = [MỤC TIÊU V2].",
        ha="center", fontsize=8.1, color=MUTED, style="italic"
    )
    plt.tight_layout(rect=[0, 0.04, 1, 1], pad=0.5)
    fig.savefig(ASSETS / "chart_s9_v2_gate2_updated.png", dpi=240, facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    copy_static_v1_charts()
    make_chart_s3_pipeline_v2()
    make_chart_s8_macro_11models()
    make_chart_s9_v2_gate2_updated()
    print("[SLIDE ASSETS V2 OK] Generated in", ASSETS)
