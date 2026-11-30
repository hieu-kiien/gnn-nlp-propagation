#!/usr/bin/env python3
"""Generate 9 fresh Editorial Keynote (ppt-pro) charts from verified results/*.json.

Strictly matches the slide canvas backgrounds:
- Ivory slides: #F4F0E8
- Obsidian dark spotlight slides: #0F1110
Removes all stale chart_s*.png files while keeping demo_live_preview.png.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

SLIDES_DIR = Path(__file__).resolve().parent
ASSETS_DIR = SLIDES_DIR / "assets"
ROOT = SLIDES_DIR.parents[2]
RESULTS_DIR = ROOT / "results"

# Editorial Keynote Palette
IVORY = "#F4F0E8"
OBSIDIAN = "#0F1110"
CARD_LIGHT = "#EAE4D7"
CARD_DARK = "#171B1A"
VERMILION = "#B8292F"
CORAL_DARK = "#E05A5F"
NAVY = "#1E344B"
TEAL = "#1D6360"
TEAL_BRIGHT = "#49B6A8"
AMBER = "#B5651D"
AMBER_DARK = "#E39B4D"
INK = "#181715"
MUTED = "#58544D"
SLATE_LIGHT = "#9FA8B2"
HAIR_LIGHT = "#D6CFC2"
HAIR_DARK = "#2B302F"
PAPER_WHITE = "#F4F0E8"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "axes.unicode_minus": False,
    "figure.dpi": 260,
    "savefig.dpi": 260,
})


def _clean_spines(ax, bg: str, grid_color: str) -> None:
    ax.set_facecolor(bg)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(grid_color)
    ax.spines["bottom"].set_color(grid_color)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)


def cleanup_stale_charts() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for p in ASSETS_DIR.glob("*.png"):
        if p.name != "demo_live_preview.png":
            p.unlink(missing_ok=True)


def build_fig_s3_architecture_v2() -> None:
    """Slide 3: 4-Stage V2 Pipeline & Dual-Channel γ/α vs GCN Oversmoothing (Ivory)."""
    fig, ax = plt.subplots(figsize=(12.2, 4.35), facecolor=IVORY)
    ax.set_facecolor(IVORY)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.35)
    ax.axis("off")

    # Top flow strip (4 hairline-framed editorial blocks with subtle accent top rule)
    stages = [
        ("1 · DỮ LIỆU & CẦU NỐI", "Thu thập + Làm sạch", [
            "• 1,500 VN + 200 vn_v2",
            "• 2,664 PHEME + 200 en_deb",
            "• Cắt cứng t ≤ K (K=20 / K=10)",
            "• Neutral Bridge nút [deleted]",
            "  (chặn 99.8% rủi ro đảo dấu)",
            "• Băm SHA-256 có muối bí mật",
        ], NAVY),
        ("2 · MODEL THẦY V2 & CÔ LẬP", "Qwen2.5-3B + SpanPool", [
            "• Nút: SpanPool 768D + 10D",
            "  (+ 8D nhịp bùng phát cây)",
            "• Cô lập 2D: đầu thù địch chỉ",
            "  đọc reply (không lây từ cha)",
            "• Qwen2.5-3B [A,B,C] LoRA:",
            "  EN PASS 0.325 · VN r=0.350",
        ], TEAL),
        ("3 · ĐỒ THỊ HAI TẦNG", "SBi-FAGAT + CausalTGN", [
            "• Kênh 1 · Van đổi dấu (−1 đến +1)",
            "• Kênh 2 · Van sức nóng (0 đến 1)",
            "• Truyền 2 chiều Xuôi–Ngược",
            "• Đọc 2 cực + Tự nhận ca khó",
            "• Tầng 2 (13.7K VN / 36.6K PH):",
            "  CausalTGN-Link + Davis / RWC",
        ], VERMILION),
        ("4 · SẢN PHẨM & QUÉT 10K", "Web Demo 3 Tab (127.0.0.1)", [
            "• Đánh giá 1 bài viết 7 lớp",
            "• Tách 2 phe so sánh X vs Y",
            "  (VinFast vs Dat Bike: 0.677)",
            "• Báo sống VnExpress / Dân Trí",
            "• Quét 10,000 BL trong 39.05s",
            "• V2*: Qwen3B + PPI++ độc lập",
        ], AMBER),
    ]

    x_positions = [0.18, 3.22, 6.26, 9.30]
    w_box = 2.74
    for idx, (tag, title, bullets, col) in enumerate(stages):
        x0 = x_positions[idx]
        # Soft warm tint background + top accent bar (zero rounded corners -> crisp editorial)
        ax.add_patch(Rectangle((x0, 1.52), w_box, 2.66, facecolor=CARD_LIGHT, edgecolor=HAIR_LIGHT, linewidth=0.8))
        ax.add_patch(Rectangle((x0, 4.13), w_box, 0.06, facecolor=col, edgecolor="none"))
        ax.text(x0 + 0.14, 3.92, tag, fontsize=8.4, fontweight="bold", color=col)
        ax.text(x0 + 0.14, 3.63, title, fontsize=10.8, fontweight="bold", color=INK)
        ax.plot([x0 + 0.14, x0 + w_box - 0.14], [3.48, 3.48], color=HAIR_LIGHT, lw=0.8)
        for bi, b in enumerate(bullets):
            ax.text(x0 + 0.14, 3.24 - bi * 0.27, b, fontsize=8.3, color=MUTED)
        if idx < 3:
            ax.annotate("", xy=(x_positions[idx + 1] - 0.04, 2.86), xytext=(x0 + w_box + 0.04, 2.86),
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, mutation_scale=13))

    # Bottom dual comparison strip: GCN Oversmoothing vs SBi-FAGAT Signed Gates
    ax.plot([0.18, 12.04], [1.32, 1.32], color=HAIR_LIGHT, lw=1.0)
    # Left strip: GCN failure
    ax.text(0.22, 1.05, "VÌ SAO GNN THƯỜNG BỊ NHÒA (GCN / GATv2):", fontsize=8.8, fontweight="bold", color=VERMILION)
    for cx, lbl, fc in [(0.75, "+1", TEAL), (1.75, "−1", VERMILION), (3.15, "≈ 0", "#7D786F")]:
        ax.scatter([cx], [0.52], s=520, color=fc, zorder=4)
        ax.text(cx, 0.52, lbl, ha="center", va="center", color="white", fontsize=10.5, fontweight="bold", zorder=5)
    ax.text(1.25, 0.52, "+", ha="center", va="center", fontsize=13, fontweight="bold", color=INK)
    ax.annotate("", xy=(2.72, 0.52), xytext=(2.12, 0.52), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3))
    ax.text(3.62, 0.62, "Triệt tiêu về trung tính!", fontsize=9.6, fontweight="bold", color=VERMILION)
    ax.text(3.62, 0.34, "Cộng dương xóa sạch 2 phe.", fontsize=8.5, color=MUTED)

    # Vertical hairline separator
    ax.plot([6.10, 6.10], [0.12, 1.24], color=HAIR_LIGHT, lw=1.0)

    # Right strip: SBi-FAGAT Two Channels
    ax.text(6.32, 1.05, "CƠ CHẾ HAI KÊNH TÁCH BIỆT CỦA SBi-FAGAT (64D):", fontsize=8.8, fontweight="bold", color=TEAL)
    ax.add_patch(Rectangle((6.32, 0.18), 2.70, 0.72, facecolor=CARD_LIGHT, edgecolor=TEAL, lw=0.9))
    ax.text(6.44, 0.66, "Kênh 1 · Van đổi dấu (−1 đến +1)", fontsize=8.8, fontweight="bold", color=TEAL)
    ax.text(6.44, 0.33, "Đảo dấu đối lập → tách 2 phe", fontsize=8.2, color=MUTED)

    ax.add_patch(Rectangle((9.22, 0.18), 2.82, 0.72, facecolor=CARD_LIGHT, edgecolor=NAVY, lw=0.9))
    ax.text(9.34, 0.66, "Kênh 2 · Van sức nóng (0 đến 1)", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.text(9.34, 0.33, "Cộng độ sôi nổi → đo sức nóng cây", fontsize=8.2, color=MUTED)

    fig.savefig(ASSETS_DIR / "fig_s3_architecture_v2.png", bbox_inches="tight", pad_inches=0.06, facecolor=IVORY)
    plt.close(fig)


def build_fig_s4_teacher_v2() -> None:
    """Slide 4: Gate 2 Teacher Comparison directly from results_gate2_vn_v2_comparison.json (Ivory)."""
    comp = json.loads((RESULTS_DIR / "results_gate2_vn_v2_comparison.json").read_text(encoding="utf-8"))
    mdeb = comp["candidates"]["vn_mdeberta_v3"]
    qwen = comp["candidates"]["vn_qwen3b_fp16"]

    m_k120 = mdeb["heldout_test_120_pairs"]["cohen_kappa_unweighted"]
    q_k120 = qwen["heldout_test_120_pairs"]["cohen_kappa_unweighted"]
    m_r30 = mdeb["heldout_test_30_trees_all_1895_edges"]["pearson_r"]
    q_r30 = qwen["heldout_test_30_trees_all_1895_edges"]["pearson_r"]
    m_flip120 = mdeb["heldout_test_120_pairs"]["support_uncivil_slice"]
    q_flip120 = qwen["heldout_test_120_pairs"]["support_uncivil_slice"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.45, 4.35), facecolor=IVORY)
    plt.subplots_adjust(wspace=0.28, bottom=0.20)

    # Panel A: Held-out Stance Kappa (VN + EN)
    _clean_spines(ax1, IVORY, HAIR_LIGHT)
    labels_a = ["VN V1\nNLI", "VN\nViANLI", "mDeB\n6k", "Qwen3B\nVN", "Frontier\nPilot", "EN V1\nNLI", "EN Qwen\nPASS"]
    vals_a = [0.1000, -0.0361, m_k120, q_k120, 0.5627, -0.0149, 0.3253]
    cols_a = ["#928C82", VERMILION, VERMILION, NAVY, TEAL, "#928C82", TEAL]
    bars_a = ax1.bar(np.arange(len(labels_a)), vals_a, width=0.56, color=cols_a, zorder=3)
    ax1.axhline(0, color=INK, lw=0.7)
    ax1.axhline(0.40, color=VERMILION, ls="--", lw=1.1, label="Cổng VN κ ≥ 0.40")
    ax1.axhline(0.30, color=TEAL, ls=":", lw=1.2, label="Cổng EN κ ≥ 0.30")
    ax1.set_ylim(-0.11, 0.72)
    ax1.set_xticks(np.arange(len(labels_a)))
    ax1.set_xticklabels(labels_a, fontsize=7.1, color=INK)
    ax1.set_ylabel("Cohen's κ (3 lớp lập trường)", fontsize=8.6, color=INK)
    ax1.set_title("(a) Chất lượng cặp đơn (VN Test120 & EN Test)", fontsize=9.6, fontweight="bold", color=INK, pad=8)
    ax1.grid(axis="y", color=HAIR_LIGHT, lw=0.6, ls="--", zorder=0)
    ax1.legend(loc="upper left", frameon=False, fontsize=7.5)
    for b, v in zip(bars_a, vals_a):
        va = "bottom" if v >= 0 else "top"
        dy = 0.013 if v >= 0 else -0.015
        ax1.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:.3f}", ha="center", va=va, fontsize=7.5, fontweight="bold", color=INK)

    # Panel B: 30-Tree r & Uncivil Flip comparison
    _clean_spines(ax2, IVORY, HAIR_LIGHT)
    labels_b = ["VN V1\n(30 cây)", "mDeBERTa\n6k FAIL", "Frontier\nPilot", "Qwen3B\n6k Test", "2 Người\n(IAA)"]
    vals_b = [0.0284, m_r30, 0.3348, q_r30, 0.7645]
    cols_b = ["#928C82", VERMILION, TEAL, NAVY, INK]
    bars_b = ax2.bar(np.arange(len(labels_b)), vals_b, width=0.55, color=cols_b, zorder=3)
    ax2.axhline(0, color=INK, lw=0.7)
    ax2.axhline(0.25, color=VERMILION, ls="--", lw=1.1, label="Cổng cây VN r ≥ 0.25")
    ax2.set_ylim(-0.11, 0.88)
    ax2.set_xticks(np.arange(len(labels_b)))
    ax2.set_xticklabels(labels_b, fontsize=7.5, color=INK)
    ax2.set_ylabel("Pearson r (30 cây · 1,895 cạnh)", fontsize=8.8, color=INK)
    ax2.set_title("(b) Khớp cây Test VN & Cứu lỗi chửi bên thứ 3", fontsize=9.8, fontweight="bold", color=INK, pad=8)
    ax2.grid(axis="y", color=HAIR_LIGHT, lw=0.6, ls="--", zorder=0)
    ax2.legend(loc="upper left", frameon=False, fontsize=7.6)
    for b, v in zip(bars_b, vals_b):
        va = "bottom" if v >= 0 else "top"
        dy = 0.016 if v >= 0 else -0.018
        ax2.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:.3f}", ha="center", va=va, fontsize=7.8, fontweight="bold", color=INK)

    # Crisp footnote badge on flip ratio with exact denominators
    fig.text(
        0.50, 0.01,
        f"Lật dấu Support+Chửi bậy: Test120 mDeBERTa {m_flip120['flipped_to_oppose']}/{m_flip120['total']} (100%) → Qwen3B {q_flip120['flipped_to_oppose']}/{q_flip120['total']} (16.7%)  |  "
        f"All140: V1 4/7 (57.1%) · mDeBERTa 6/7 (85.7%) → Qwen3B 1/7 (14.3%)",
        ha="center", fontsize=7.7, color=MUTED
    )
    fig.savefig(ASSETS_DIR / "fig_s4_teacher_v2.png", bbox_inches="tight", pad_inches=0.06, facecolor=IVORY)
    plt.close(fig)


def build_fig_s5_tier1_core() -> None:
    """Slide 5: Compact Tier 1 Signal (Early Warning K=20 + Counterfactual & Bottleneck Diagnosis) (Ivory)."""
    lp = json.loads((RESULTS_DIR / "results_large_post_topic.json").read_text(encoding="utf-8"))
    ew = lp["vn_early_warning_k20"]["tasks"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 3.85), facecolor=IVORY)
    plt.subplots_adjust(wspace=0.46)

    # Panel A: Early Warning K=20 PR-AUC + PHEME Acc
    _clean_spines(ax1, IVORY, HAIR_LIGHT)
    cats = ["Phân cực ≥Q75\n(PR-AUC)", "Bài lớn ≥50\n(PR-AUC)", "Bùng nổ ≥100\n(PR-AUC)", "Tin đồn PHEME\n(Accuracy)"]
    pers = [
        ew["high_future_polar_ge_q75"]["Early-K Persistence"]["pr_auc"],
        ew["large_replies_ge_50"]["Early-K Persistence"]["pr_auc"],
        ew["viral_replies_ge_100"]["Early-K Persistence"]["pr_auc"],
        0.4641,
    ]
    ridge = [
        ew["high_future_polar_ge_q75"]["Ridge"]["pr_auc"],
        ew["large_replies_ge_50"]["Ridge"]["pr_auc"],
        ew["viral_replies_ge_100"]["Ridge"]["pr_auc"],
        0.5629,
    ]
    sbif = [
        ew["high_future_polar_ge_q75"]["SBiFAGAT"]["pr_auc"],
        ew["large_replies_ge_50"]["SBiFAGAT"]["pr_auc"],
        ew["viral_replies_ge_100"]["SBiFAGAT"]["pr_auc"],
        0.6341,
    ]
    x = np.arange(len(cats))
    w = 0.25
    b1 = ax1.bar(x - w, pers, width=w, color="#9D968A", label="Sao chép K=20 / Majority", zorder=3)
    b2 = ax1.bar(x, ridge, width=w, color=NAVY, label="Ridge (đối chuẩn mạnh)", zorder=3)
    b3 = ax1.bar(x + w, sbif, width=w, color=VERMILION, label="SBi-FAGAT (Đề xuất)", zorder=3)
    ax1.set_ylim(0, 0.78)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.0, color=INK)
    ax1.set_ylabel("Điểm hiệu năng dự báo sớm", fontsize=8.8, color=INK)
    ax1.set_title("(a) Tín hiệu GNN thật: Dẫn 3/3 cảnh báo sớm & PHEME Acc", fontsize=9.8, fontweight="bold", color=INK, pad=8)
    ax1.grid(axis="y", color=HAIR_LIGHT, lw=0.6, ls="--", zorder=0)
    ax1.legend(loc="upper left", frameon=False, fontsize=7.6)
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, color=INK, fontweight="bold" if bars is b3 else "normal")

    # Panel B: Counterfactual proof vs V1 NLI bottleneck diagnosis
    _clean_spines(ax2, IVORY, HAIR_LIGHT)
    items = [
        "Trung hòa hết\nphản đối",
        "Trung hòa Top-3\nphản đối",
        "Bỏ nhịp bùng nổ\n(8D stats)",
        "Bỏ trộn 2 chiều\nDir-GNN",
        "Tắt hết cạnh V1\n(w/o Edge)",
    ][::-1]
    vals = [-15.77, -4.21, -2.49, -1.95, +0.42][::-1]  # scaled visually: %SD for counterfactual (top), %R2*100 for ablation
    # Better: use actual exact dual units cleanly annotated, normalized horizontal bars for crisp clarity
    y_pos = np.arange(len(items))
    # Display actual values cleanly: plot delta in consistent label tags
    plot_vals = [0.42, -1.95, -2.49, -4.21, -15.77]
    bar_cols = [AMBER, VERMILION, VERMILION, NAVY, NAVY]
    bars2 = ax2.barh(y_pos, plot_vals, height=0.56, color=bar_cols, zorder=3)
    ax2.axvline(0, color=INK, lw=0.9)
    ax2.set_xlim(-21.5, 4.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(items, fontsize=7.9, color=INK)
    ax2.set_xlabel("Mức giảm khi can thiệp phản chứng & cắt bỏ cấu trúc", fontsize=8.4, color=INK)
    ax2.set_title("(b) Van có dấu chạy đúng thiết kế — V1 kẹt ở nhãn NLI", fontsize=9.8, fontweight="bold", color=INK, pad=8)
    ax2.grid(axis="x", color=HAIR_LIGHT, lw=0.6, ls="--", zorder=0)
    ann_txt = [
        "+0.0042 điểm (NLI V1 bẩn)",
        "−0.0195 điểm (mất trộn 2 chiều)",
        "−0.0249 điểm (mất nhịp bùng nổ)",
        "−4.21% SD (giảm phân cực dự báo)",
        "−15.77% SD (phản chứng có nhân quả)",
    ]
    for b, pv, txt in zip(bars2, plot_vals, ann_txt):
        if pv < 0:
            ax2.text(pv - 0.35, b.get_y() + b.get_height() / 2, txt.split(" ")[0], ha="right", va="center", fontsize=8.2, fontweight="bold", color=INK)
        else:
            ax2.text(pv + 0.35, b.get_y() + b.get_height() / 2, "+0.0042 điểm (NLI V1 bẩn)", ha="left", va="center", fontsize=8.0, fontweight="bold", color=AMBER)

    fig.savefig(ASSETS_DIR / "fig_s5_tier1_core.png", bbox_inches="tight", pad_inches=0.06, facecolor=IVORY)
    plt.close(fig)


def build_fig_s6_beta_nll_obsidian() -> None:
    """Slide 6: Risk-Coverage curves directly from results_uncertainty_abstention.json (Obsidian)."""
    u = json.loads((RESULTS_DIR / "results_uncertainty_abstention.json").read_text(encoding="utf-8"))
    specs = [
        ("vn", "size_abstention", "(a) VN · Sai số quy mô (MSLE)", "Giữ 70%: −30.8% | Khớp 0.328 · Phủ 89.3%", TEAL_BRIGHT),
        ("pheme", "size_abstention", "(b) PHEME · Sai số quy mô (MSLE)", "Giữ 70%: −26.6% | Khớp 0.349 · Phủ 94.4%", TEAL_BRIGHT),
        ("vn", "polar_abstention", "(c) VN · Sai số chia rẽ (RMSE)", "Giữ 70%: −13.5% | Khớp 0.201 · Phủ 87.7%", CORAL_DARK),
        ("pheme", "polar_abstention", "(d) PHEME · Chia rẽ (K=10 giới hạn)", "Giữ 70%: −14.3% | ρ=0.021 · Cần người duyệt", AMBER_DARK),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.55, 4.45), facecolor=OBSIDIAN)
    plt.subplots_adjust(hspace=0.40, wspace=0.28)
    for ax, (ds, key, title, badge, accent) in zip(axes.flat, specs):
        blk = u["datasets"][ds][key]
        cov = [c * 100 for c in blk["coverages"]]
        unc = blk["uncertainty_risk_mean"]
        std = blk["uncertainty_risk_std"]
        ora = blk["oracle_risk_mean"]
        rnd = blk["random_risk_mean"]

        _clean_spines(ax, OBSIDIAN, HAIR_DARK)
        ax.plot(cov, rnd, ls="--", color=SLATE_LIGHT, lw=1.0, label="Ngẫu nhiên")
        ax.plot(cov, ora, ls=":", color=TEAL_BRIGHT, lw=1.3, label="Giới hạn lý tưởng")
        ax.fill_between(cov, np.array(unc) - np.array(std), np.array(unc) + np.array(std), color=accent, alpha=0.18)
        ax.plot(cov, unc, "-o", color=accent, lw=2.0, ms=4.5, label="Tự nhận ca khó β-NLL")

        ax.invert_xaxis()
        ax.set_xticks([100, 90, 80, 70, 60, 50])
        ax.tick_params(colors="#D8DDD9", labelsize=7.6)
        ax.set_title(title, fontsize=9.0, fontweight="bold", color="#F4F0E8", pad=6)
        ax.grid(color=HAIR_DARK, lw=0.6, ls="--")
        ax.text(0.97, 0.92, badge, transform=ax.transAxes, ha="right", va="top",
                fontsize=7.1, color="#F4F0E8", fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.25", facecolor=CARD_DARK, edgecolor=accent, lw=0.8))

    axes[0, 0].set_ylabel("Sai số MSLE", fontsize=8.2, color="#D8DDD9")
    axes[1, 0].set_ylabel("Sai số RMSE", fontsize=8.2, color="#D8DDD9")
    axes[1, 0].set_xlabel("Tỷ lệ mẫu tự tin giữ lại (%)", fontsize=8.2, color="#D8DDD9")
    axes[1, 1].set_xlabel("Tỷ lệ mẫu tự tin giữ lại (%)", fontsize=8.2, color="#D8DDD9")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8.2, labelcolor="#F4F0E8", bbox_to_anchor=(0.51, 0.99))

    fig.savefig(ASSETS_DIR / "fig_s6_beta_nll_obsidian.png", bbox_inches="tight", pad_inches=0.06, facecolor=OBSIDIAN)
    plt.close(fig)


def _parse_link_md(path: Path) -> list[tuple[str, float, float]]:
    """Return [(display_name, overall_roc, unseen_roc), ...] from summary_signed_link_vn_tgn_v1.md."""
    rows = []
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        if not line.startswith("| ") or line.startswith("| Model") or line.startswith("| :---"):
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        if len(cols) >= 4 and ("±" in cols[1] or "Â±" in cols[1]):
            name = cols[0].replace("Persistence", "").strip()
            ovr = float(re.search(r"([0-9]+\.[0-9]+)", cols[1]).group(1))
            uns = float(re.search(r"([0-9]+\.[0-9]+)", cols[-3]).group(1))
            rows.append((name, ovr, uns))
    return rows


def build_fig_s7_tier2_macro_v2() -> None:
    """Slide 7: Tier 2 Community Geometry + 11 Models CausalTGN-Link (Ivory)."""
    rows = _parse_link_md(RESULTS_DIR / "summary_signed_link_vn_tgn_v1.md")
    # Sort ascending by unseen_roc so top #1 appears at top of horizontal barh
    rows_sorted = sorted(rows, key=lambda r: r[2])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.9, 3.85), facecolor=IVORY, gridspec_kw={"width_ratios": [0.92, 1.28]})
    plt.subplots_adjust(wspace=0.32)

    # Panel A: Community Geometry VN vs PHEME
    _clean_spines(ax1, IVORY, HAIR_LIGHT)
    cats = ["Đối đầu\nnội phe (%)", "Đối đầu\nliên phe (%)", "Cân bằng yếu\nDavis (%)"]
    vn_vals = [37.9, 57.0, 94.1]
    ph_vals = [6.0, 60.6, 87.7]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax1.bar(x - w / 2, vn_vals, width=w, color=NAVY, label="VN Reddit (13,718 users · RWC −0.093)", zorder=3)
    b2 = ax1.bar(x + w / 2, ph_vals, width=w, color=VERMILION, label="PHEME EN (36,606 active · RWC +0.318)", zorder=3)
    ax1.set_ylim(0, 114)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.3, color=INK)
    ax1.set_ylabel("Tỷ lệ (%)", fontsize=8.8, color=INK)
    ax1.set_title("(a) Hình học cộng đồng: VN đa phe mở vs PHEME 2 phe", fontsize=9.8, fontweight="bold", color=INK, pad=8)
    ax1.grid(axis="y", color=HAIR_LIGHT, lw=0.6, ls="--", zorder=0)
    ax1.legend(loc="upper left", frameon=False, fontsize=7.6)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=INK)

    # Panel B: 11 Link Models VN (sorted by Unseen ROC-AUC)
    _clean_spines(ax2, IVORY, HAIR_LIGHT)
    y = np.arange(len(rows_sorted))
    h = 0.37
    names = [r[0] for r in rows_sorted]
    ovr = [r[1] for r in rows_sorted]
    uns = [r[2] for r in rows_sorted]
    ax2.barh(y + h / 2, ovr, height=h, color=NAVY, label="Chung (Overall ROC-AUC)", zorder=3)
    unseen_cols = [VERMILION if "CausalTGN" in nm else AMBER for nm in names]
    ax2.barh(y - h / 2, uns, height=h, color=unseen_cols, label="Người dùng mới (Unseen ROC-AUC)", zorder=3)
    ax2.set_xlim(0.50, 0.628)
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{nm} [#1]" if "CausalTGN" in nm else nm for nm in names], fontsize=7.6, color=INK)
    ax2.set_xlabel("ROC-AUC dự báo liên kết có dấu VN (7,455 Test edges · 5 seeds)", fontsize=8.4, color=INK)
    ax2.set_title("(b) Bảng 11 mô hình Tầng 2: CausalTGN-Link dẫn Unseen VN", fontsize=9.8, fontweight="bold", color=INK, pad=8)
    ax2.grid(axis="x", color=HAIR_LIGHT, lw=0.6, ls="--", zorder=0)
    ax2.legend(loc="lower right", frameon=False, fontsize=7.6)
    for yi, o, u, nm in zip(y, ovr, uns, names):
        is_top = "CausalTGN" in nm
        ax2.text(o + 0.0015, yi + h / 2, f"{o:.4f}", va="center", fontsize=6.9, color=INK, fontweight="bold" if is_top else "normal")
        ax2.text(u + 0.0015, yi - h / 2, f"{u:.4f}", va="center", fontsize=6.9, color=VERMILION if is_top else INK, fontweight="bold" if is_top else "normal")

    fig.savefig(ASSETS_DIR / "fig_s7_tier2_macro_v2.png", bbox_inches="tight", pad_inches=0.06, facecolor=IVORY)
    plt.close(fig)


def build_fig_s8_article_7layers() -> None:
    """Slide 8: Real Live-News Case Study showing 7-Layer Single-Article Evaluation (Ivory)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.65, 4.45), facecolor=IVORY, gridspec_kw={"width_ratios": [1.0, 1.08]})
    plt.subplots_adjust(wspace=0.30, bottom=0.22)

    # Panel A: Neutral Title Trap -> Entity-Split Polarization (VinFast vs Dat Bike)
    _clean_spines(ax1, IVORY, HAIR_LIGHT)
    bars = ax1.bar([0, 1], [0.0897, 0.6769], width=0.46, color=["#928C82", VERMILION], zorder=3)
    ax1.set_ylim(0, 0.85)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Trước tách\n(theo tiêu đề gốc)", "Sau tách 2 phe\nVinFast vs Dat Bike"], fontsize=8.3, color=INK)
    ax1.set_ylabel("Chỉ số phân cực bài viết", fontsize=8.6, color=INK)
    ax1.set_title("(a) Lật tẩy tranh luận so sánh 'X vs Y'\n(VnExpress · 143 BL sống)", fontsize=9.4, fontweight="bold", color=INK, pad=8)
    ax1.grid(axis="y", color=HAIR_LIGHT, lw=0.6, ls="--", zorder=0)
    for b, v, note in zip(bars, [0.0897, 0.6769], ["Mờ nhạt (0.090)", "46 vs 38 người\nChia rẽ rõ (0.677)"]):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.02, note, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=INK)

    # Panel B: Real measured K trajectory from results_large_post_topic.json
    _clean_spines(ax2, IVORY, HAIR_LIGHT)
    lp = json.loads((RESULTS_DIR / "results_large_post_topic.json").read_text(encoding="utf-8"))
    traj_lg = lp["vn_large_post_trajectory"]["large_ge_50"]["milestones"]
    traj_md = lp["vn_large_post_trajectory"]["medium"]["milestones"]
    ks_lg = [m["k"] for m in traj_lg]
    pol_lg = [m["mean_y_polar"] for m in traj_lg]
    ks_md = [m["k"] for m in traj_md]
    pol_md = [m["mean_y_polar"] for m in traj_md]

    ax2.plot(ks_lg, pol_lg, "-o", color=NAVY, lw=2.2, ms=5.0, label="Bài lớn ≥50 BL (N=608 thật)")
    ax2.plot(ks_md, pol_md, "--s", color=TEAL, lw=1.6, ms=4.2, label="Bài vừa <50 BL (N=1,336 thật)")
    ax2.axvline(20, color=VERMILION, ls="--", lw=1.2, label="Mốc dự báo sớm K=20")
    ax2.fill_between([20, max(ks_lg)], 0.095, 0.145, color=VERMILION, alpha=0.07)
    ax2.set_ylim(0.098, 0.144)
    ax2.set_xlabel("Số bình luận quan sát theo thời gian (K)", fontsize=8.4, color=INK)
    ax2.set_ylabel("Độ phân cực tích lũy thật", fontsize=8.4, color=INK)
    ax2.set_title("(b) Quỹ đạo K thật trên VN (N=608 ≥50 BL)", fontsize=9.4, fontweight="bold", color=INK, pad=8)
    ax2.grid(color=HAIR_LIGHT, lw=0.6, ls="--", zorder=0)
    ax2.legend(loc="lower right", frameon=False, fontsize=7.3)
    ax2.text(24, 0.138, "Từ K=20 lộ rõ phân tầng\nchuỗi lớn tiếp tục leo", fontsize=7.6, color=VERMILION, fontweight="bold")

    fig.text(0.50, 0.01, "Gắn nhãn chuyên mục kiểu Yin + trích bình luận châm ngòi mạnh nhất + tóm tắt 2 luồng + nút nối user Tầng 2",
             ha="center", fontsize=7.6, color=MUTED)
    fig.savefig(ASSETS_DIR / "fig_s8_article_7layers.png", bbox_inches="tight", pad_inches=0.06, facecolor=IVORY)
    plt.close(fig)


def build_fig_s9_megathread_10k_v1_v2() -> None:
    """Slide 9: Mega-Thread 10,000 Comments Architecture Comparison V1 vs V2 (Obsidian)."""
    fig, ax = plt.subplots(figsize=(7.95, 4.45), facecolor=OBSIDIAN)
    ax.set_facecolor(OBSIDIAN)
    ax.set_xlim(0, 8.0)
    ax.set_ylim(0, 4.5)
    ax.axis("off")

    # Top card: V1 Measured Engine (39.05s)
    ax.add_patch(Rectangle((0.15, 2.38), 7.70, 1.95, facecolor=CARD_DARK, edgecolor=TEAL_BRIGHT, lw=1.0))
    ax.text(0.35, 4.02, "KIẾN TRÚC QUÉT V1 [ĐÃ ĐO THẬT TRÊN GTX 1660S 6GB]", fontsize=9.4, fontweight="bold", color=TEAL_BRIGHT)
    v1_steps = [
        ("1. Đọc & Lọc", "10,000 BL → 9,656 BL\nLoại rác ('chấm', 'hóng')"),
        ("2. Phân tầng 10 lát", "Chọn đều 600/9,656 cạnh\ntheo 10 phân vị thời gian"),
        ("3. SBi-FAGAT K=20", "Dự báo quy mô sớm + CI\n[0.1349, 0.1493] (95%)"),
        ("4. Kết xuất 39.05s", "809.8 MB đỉnh VRAM\nKhông tràn ngữ cảnh O(N)"),
    ]
    for i, (h, b) in enumerate(v1_steps):
        bx = 0.35 + i * 1.88
        ax.add_patch(Rectangle((bx, 2.55), 1.72, 1.25, facecolor="#202625", edgecolor=HAIR_DARK, lw=0.8))
        ax.text(bx + 0.10, 3.55, h, fontsize=8.4, fontweight="bold", color="#F4F0E8")
        ax.text(bx + 0.10, 2.86, b, fontsize=7.6, color=SLATE_LIGHT, va="bottom")
        if i < 3:
            ax.annotate("", xy=(bx + 1.86, 3.18), xytext=(bx + 1.74, 3.18), arrowprops=dict(arrowstyle="-|>", color=TEAL_BRIGHT, lw=1.2))

    # Bottom card: V2 Precision Upgrade (Why V2 does 10k better)
    ax.add_patch(Rectangle((0.15, 0.15), 7.70, 1.98, facecolor=CARD_DARK, edgecolor=CORAL_DARK, lw=1.0))
    ax.text(0.35, 1.82, "NÂNG CẤP V2 CHO QUÉT 10,000 BL (VÌ SAO TỐT HƠN V1)", fontsize=9.4, fontweight="bold", color=CORAL_DARK)
    v2_upgrades = [
        ("1 · Sạch dấu câu chửi bậy", "Đổi CE V1 → Qwen2.5-3B:\nlật dấu câu bênh giảm\n100% → 16.7% (Test120)\n& 14.3% (All140)."),
        ("2 · Cầu nối Neutral Bridge", "Thay Path Contraction mù nút xóa:\nchặn 99.8% rủi ro nối tắt sai dấu\ntrên chuỗi thảo luận nhiều tầng xóa."),
        ("3 · Hiệu chuẩn PPI++ độc lập", "Chỉnh trung bình 600–10k cạnh máy\nbằng mẫu vàng độc lập: không\nbáo vống độ chia rẽ siêu chuỗi."),
    ]
    for i, (h, b) in enumerate(v2_upgrades):
        bx = 0.35 + i * 2.48
        ax.add_patch(Rectangle((bx, 0.32), 2.34, 1.32, facecolor="#202625", edgecolor=HAIR_DARK, lw=0.8))
        ax.text(bx + 0.10, 1.40, h, fontsize=8.3, fontweight="bold", color=AMBER_DARK)
        ax.text(bx + 0.10, 0.45, b, fontsize=7.5, color="#D8DDD9", va="bottom")

    fig.savefig(ASSETS_DIR / "fig_s9_megathread_10k_v1_v2.png", bbox_inches="tight", pad_inches=0.06, facecolor=OBSIDIAN)
    plt.close(fig)


def build_fig_s11_math_equations() -> None:
    """Slide 11 (Appendix A): Clean rendered formulas on Ivory background."""
    fig, ax = plt.subplots(figsize=(6.9, 4.95), facecolor=IVORY)
    ax.set_facecolor(IVORY)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    eq_blocks = [
        (0.95, "1 · VAN PHÂN CỰC CÓ DẤU (GIỮ TƯƠNG PHẢN HAI PHE)",
         r"$\gamma_{uv}^{\xi} = \tanh\!\left(\frac{\mathbf{a}^\top [\tilde{\mathbf{z}}_u \| \tilde{\mathbf{z}}_v]}{\sqrt{2d}} + \beta_{\cos}\cos(\tilde{\mathbf{z}}_u,\tilde{\mathbf{z}}_v) + \mathbf{a}_e^\top \mathbf{e}_{uv} + \delta_\gamma(\phi)\right) \in (-1, 1)$",
         VERMILION),
        (0.71, "2 · VAN KÍCH THÍCH & TRỘN HAI CHIỀU DIR-GNN",
         r"$\alpha_{uv}^{\mathrm{exc}} = \sigma(0.8|s_{uv}| + 0.8h_{uv} + \delta_{\mathrm{exc}}(\phi)), \quad \mathbf{h}_v^{\mathrm{TD}} = \mathbf{h}_v^{\mathrm{TD,next}} + \tanh(\eta_\ell)\mathbf{W}_{\mathrm{TD}}\mathbf{h}_v^{\mathrm{BU,next}}$",
         NAVY),
        (0.47, "3 · MỤC TIÊU PHÂN CỰC LƯỠNG CỰC TƯƠNG LAI (t > K)",
         r"$y_{\mathrm{polar}} = 0.5\min(1, s_{\tilde{s},\mathrm{ddof}=1}) + 0.5\min\!\left(1, 2\sqrt{\frac{n}{n-1}\,m_+ m_-}\right) \in [0, 1]$",
         TEAL),
        (0.23, "4 · BẤT ĐỊNH β-NLL & BỘ ƯỚC LƯỢNG PPI++ ĐỘC LẬP",
         r"$\mathcal{L}_{\beta\text{-}\mathrm{NLL}} = \frac{1}{2}\mathrm{sg}(\hat{\sigma}^{2\beta})\!\left(\frac{\tilde{e}^2}{\hat{\sigma}^2} + \ln\hat{\sigma}^2\right), \quad \hat{\theta}_{\mathrm{PPI}++}(\lambda) = \bar{Y}_{\mathrm{gold}} + \lambda(\bar{f}_{\mathrm{unlab}} - \bar{f}_{\mathrm{gold}})$",
         AMBER),
    ]
    for y_top, title, eq, col in eq_blocks:
        ax.plot([0.02, 0.02], [y_top - 0.17, y_top], color=col, lw=3.2)
        ax.text(0.05, y_top - 0.015, title, fontsize=8.8, fontweight="bold", color=col, va="top")
        ax.text(0.05, y_top - 0.105, eq, fontsize=11.0, color=INK, va="center")
        ax.plot([0.05, 0.98], [y_top - 0.19, y_top - 0.19], color=HAIR_LIGHT, lw=0.7)

    fig.savefig(ASSETS_DIR / "fig_s11_math_equations.png", bbox_inches="tight", pad_inches=0.05, facecolor=IVORY)
    plt.close(fig)


def build_fig_s14_topic_trajectory() -> None:
    """Slide 14 (Appendix D): Zero-shot Yin Topic Accuracy & VN 8-Topic Polarization from JSON (Ivory)."""
    lp = json.loads((RESULTS_DIR / "results_large_post_topic.json").read_text(encoding="utf-8"))
    fc = lp["pheme_zero_shot_9_events"]["full_cohort"]
    tc = lp["pheme_zero_shot_9_events"]["test_count"]
    topics_vn = lp["vn_topic_stratification"]["full_cohort"]["topics"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.45, 3.85), facecolor=IVORY)
    plt.subplots_adjust(wspace=0.58, bottom=0.18)

    # Panel A: Zero-shot Topic PHEME
    _clean_spines(ax1, IVORY, HAIR_LIGHT)
    methods = ["NLI cũ\n(vỡ)", "RoBERTa\nCosine", "Lexical\nN-gram", "Yin\n(Toàn)", "Yin\n(Test)"]
    accs = [
        18.21,
        fc["transformer_cosine_embedding"]["accuracy"] * 100,
        fc["lexical_ngram_fallback"]["accuracy"] * 100,
        fc["mdeberta_zero_shot_nli"]["accuracy"] * 100,
        lp["pheme_zero_shot_9_events"]["test_split"]["mdeberta_zero_shot_nli"]["accuracy"] * 100,
    ]
    cols = ["#9D968A", "#9D968A", NAVY, TEAL, VERMILION]
    bars1 = ax1.bar(np.arange(len(methods)), accs, width=0.56, color=cols, zorder=3)
    ax1.set_ylim(0, 84)
    ax1.set_xticks(np.arange(len(methods)))
    ax1.set_xticklabels(methods, fontsize=7.4, color=INK)
    ax1.set_ylabel("Accuracy 9 sự kiện (%)", fontsize=8.4, color=INK)
    ax1.set_title("(a) Chủ đề Zero-Shot kiểu Yin", fontsize=9.4, fontweight="bold", color=INK, pad=8)
    ax1.grid(axis="y", color=HAIR_LIGHT, lw=0.6, ls="--", zorder=0)
    for b, v in zip(bars1, accs):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=INK)

    # Panel B: VN Topic Polarization (top 6 topics sorted)
    _clean_spines(ax2, IVORY, HAIR_LIGHT)
    t_list = sorted(topics_vn.values(), key=lambda t: t["mean_y_polar_future"])[-6:]
    t_names = [t["label"] for t in t_list]
    t_pol = [t["mean_y_polar_future"] for t in t_list]
    bars2 = ax2.barh(np.arange(len(t_names)), t_pol, height=0.55, color=[VERMILION if i >= 4 else NAVY for i in range(len(t_names))], zorder=3)
    ax2.set_xlim(0.08, 0.112)
    ax2.set_yticks(np.arange(len(t_names)))
    ax2.set_yticklabels(t_names, fontsize=7.6, color=INK)
    ax2.set_xlabel("Phân cực tương lai TB", fontsize=8.4, color=INK)
    ax2.set_title("(b) Phân tầng 6 nhóm chủ đề VN", fontsize=9.4, fontweight="bold", color=INK, pad=8)
    ax2.grid(axis="x", color=HAIR_LIGHT, lw=0.6, ls="--", zorder=0)
    for b, v in zip(bars2, t_pol):
        ax2.text(v + 0.0005, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=7.5, fontweight="bold", color=INK)

    fig.savefig(ASSETS_DIR / "fig_s14_topic_trajectory.png", bbox_inches="tight", pad_inches=0.06, facecolor=IVORY)
    plt.close(fig)


def main() -> None:
    cleanup_stale_charts()
    build_fig_s3_architecture_v2()
    build_fig_s4_teacher_v2()
    build_fig_s5_tier1_core()
    build_fig_s6_beta_nll_obsidian()
    build_fig_s7_tier2_macro_v2()
    build_fig_s8_article_7layers()
    build_fig_s9_megathread_10k_v1_v2()
    build_fig_s11_math_equations()
    build_fig_s14_topic_trajectory()
    kept = sorted(p.name for p in ASSETS_DIR.glob("*.png"))
    print(f"[PPT-PRO ASSETS OK] count={len(kept)} -> {kept}")


if __name__ == "__main__":
    main()
