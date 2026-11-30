# Hướng dẫn Biên dịch Báo cáo Kỹ thuật LaTeX (Nhóm 11 — SIC-AI-N05)

Thư mục `docs/defense_pack_v2/latex/` chứa toàn bộ mã nguồn LaTeX, tài liệu tham khảo đã xác minh và hình vẽ vector PDF/PNG cho Báo cáo Kỹ thuật Đề tài:
> *Mạng nơ-ron đồ thị và xử lý ngôn ngữ tự nhiên trong mô hình hóa sự phân cực quan điểm và lan truyền thông tin trên mạng xã hội* (`SBi-FAGAT` & Mạng xã hội Có dấu Vĩ mô).

---

## 1. Cấu trúc Thư mục
```text
docs/defense_pack_v2/latex/
├── main.tex
├── references.bib
├── README_COMPILE.md
└── figures/
    ├── fig_pipeline_e2e.pdf (.png)
    ├── fig_training_selection.pdf (.png)
    ├── fig_v1_vs_v2_targets.pdf (.png)
    ├── fig5_macro_signed_network.pdf
    ├── fig6_large_post_topic_trajectory.pdf
    └── fig7_uncertainty_risk_coverage.pdf
```

---

## 2. Cách Biên dịch (Hỗ trợ Kép `XeLaTeX` & `pdfLaTeX`)

> **Bản PDF in ấn sẵn:** Nhóm đã biên dịch sạch bằng `XeLaTeX` + `BibTeX` (TinyTeX) thành 21 trang, không lỗi (`0 Overfull \hbox`) và lưu sẵn tại [`../BaoCao_SBiFAGAT_Nhom11_InAn.pdf`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/BaoCao_SBiFAGAT_Nhom11_InAn.pdf) (và `latex/main.pdf`).

### Cách 1: Trên Overleaf (Khuyên dùng khi chỉnh sửa trực tuyến)
1. Nén toàn bộ thư mục `latex/` thành tệp `.zip` (chứa `main.tex`, `references.bib`, và thư mục `figures/`).
2. Tải lên Overleaf (**New Project $\to$ Upload Project**).
3. Trong mục **Menu $\to$ Compiler**, chọn **`pdfLaTeX`** hoặc **`XeLaTeX`** (tệp `main.tex` tự động nhận diện qua `iftex`: dùng `[T5]{fontenc}` + `[vietnamese]{babel}` cho `pdfLaTeX`, hoặc `fontspec` `Cambria`/`Segoe UI`/`Consolas` cho `XeLaTeX`, kèm `\bibliographystyle{ieeetr}`).
4. Nhấn **Recompile** để xuất tệp `main.pdf`.

### Cách 2: Biên dịch cục bộ (`XeLaTeX` / `pdfLaTeX`)
Chạy chuỗi lệnh sau tại thư mục `docs/defense_pack_v2/latex/`:
```bash
xelatex -interaction=nonstopmode main.tex
bibtex main
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
```
*(Nếu dùng `pdflatex` đã cài đủ gói `vntex`, thay `xelatex` bằng `pdflatex` hoặc chạy `latexmk -pdf -interaction=nonstopmode main.tex`.)*

---

## 3. Lưu ý Kỹ thuật & Tính Nhất quán
- **Font PDF vector:** Cả 3 hình vẽ mới (`fig_pipeline_e2e.pdf`, `fig_training_selection.pdf`, `fig_v1_vs_v2_targets.pdf`) được xuất với `plt.rcParams["pdf.fonttype"] = 42` và `ps.fonttype = 42` (TrueType nhúng chuẩn xuất bản), không bị lỗi font hay vỡ chữ khi phóng to.
- **Tách bạch số liệu:** Toàn bộ số liệu trong `main.tex` tách bạch rõ hai nhãn `[ĐÃ ĐO ĐẠC THẬT]` (từ `results/*.json`, Dual-Human IAA, và thí điểm/kiểm định V2 đã hoàn tất) và `[MỤC TIÊU DỰ KIẾN V2 + CĂN CỨ]`.
- **Phụ lục A:** Chứa đúng 4 công thức toán học cốt lõi ($y_{\text{polar}}$, cổng hai kênh `StanceGuidedFAConv`, hàm mất mát $\beta$-NLL, và bộ ước lượng `PPI++`); thân báo cáo giải thích bằng trực giác, luồng *Input $\to$ Process $\to$ Output*, ví dụ bình luận thật và các quyết định kỹ thuật (ADRs).
