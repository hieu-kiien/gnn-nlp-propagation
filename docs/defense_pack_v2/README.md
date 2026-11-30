# Bộ Hồ sơ Bảo vệ V2 — Nhóm 11 (`SIC-AI-N05`, ICTU)

- **Đề tài:** *Mạng nơ-ron đồ thị và xử lý ngôn ngữ tự nhiên trong mô hình hóa sự phân cực quan điểm và lan truyền thông tin trên mạng xã hội* (`SBi-FAGAT` & Mạng Xã hội Có dấu Vĩ mô `CausalTGN-Link`)
- **Nhóm thực hiện (Đồng tác giả):** **Vũ Hiếu Kiên** (`DTC245200244`) & **Vũ Ngọc Anh Thuyên** (`DTC245200428`)
- **Giảng viên hướng dẫn / Hội đồng:** **TS. Trần Quang Quý**
- **Nhánh Git chuẩn:** `main` *(đã đồng bộ qua PR #12 từ `feat/v2-gate2-teacher-and-data`)*

> [!IMPORTANT]
> Toàn bộ tài liệu tách rạch ròi hai nhóm số liệu: **`[Đã đo thật]`** (thực nghiệm V1 5 seeds trong `results/*.json`, `Dual-Human IAA`, đối chứng `mDeBERTa-v3 6k FAIL`, `EN Qwen2.5-3B LoRA PASS`, `VN Qwen2.5-3B LoRA 6k` trên Kaggle Cell 4) và **`[Mục tiêu dự kiến V2 + căn cứ]`** (chấm lại toàn tập + `Neutral Bridge` + `PPI++` độc lập `11,974` cặp + tái huấn luyện GNN Tầng 1–2). Không đưa bài học giới hạn VRAM vào đóng góp chính, giữ ảnh nhóm trong Chương 5 báo cáo (không đưa lên Slide).

---

## 1. Danh mục Tệp Trong Bộ Hồ sơ

| Hạng mục | Tệp đích (nhấp để mở) | Mô tả ngắn |
| :--- | :--- | :--- |
| **Báo cáo PDF In ấn (Chuẩn SIC, 45 trang)** | [`Group11_SIC_AI_N05_Report_V2.pdf`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/Group11_SIC_AI_N05_Report_V2.pdf) · [`BaoCao_SBiFAGAT_Nhom11_InAn.pdf`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/BaoCao_SBiFAGAT_Nhom11_InAn.pdf) | Biên dịch sạch bằng `XeLaTeX + Biber` từ mẫu chính thức `sicaireport.cls` (bìa Samsung, ảnh nhóm Chương 5, bảng chấm điểm Chương 6, cập nhật Model Thầy V2, Đánh giá 7 lớp & Quét 10k). |
| **Mã nguồn Báo cáo LaTeX** | [`latex/main.tex`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/latex/main.tex) · [`latex/chapter03.tex`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/latex/chapter03.tex) · [`latex/references.bib`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/latex/references.bib) | Đủ `sicaireport.cls`, `chapter01..06.tex`, `appendices.tex` và toàn bộ hình vector `latex/figures/`. |
| **Slide Thuyết trình (`10 Core + 4 Phụ lục`)** | [`slides/SBi_FAGAT_ThuyetTrinh_10p.pptx`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/slides/SBi_FAGAT_ThuyetTrinh_10p.pptx) · [`SBi_FAGAT_ThuyetTrinh_10p.pdf`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/slides/SBi_FAGAT_ThuyetTrinh_10p.pdf) | Dựng mới hoàn toàn theo chuẩn biên tập `ppt-pro` (`Ivory #F4F0E8` + `Obsidian #0F1110`), trọng tâm V2 + 7 lớp + 10k, Morph `!!spine` + Off-Canvas Ghosting qua PowerPoint COM, font chuẩn Windows (`Cambria`, `Bahnschrift`, `Segoe UI`, `Consolas`), 14 ảnh xem trước tại [`slides/preview_png/`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/slides/preview_png/). |
| **Script dựng Slide & Biểu đồ** | [`slides/build_defense_deck_v2.py`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/slides/build_defense_deck_v2.py) · [`slides/generate_slide_assets.py`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/slides/generate_slide_assets.py) | Sinh lại toàn bộ biểu đồ V2 và xuất `.pptx` / `.pdf` / 14 PNG đồng bộ 100%. |
| **Sổ tay 5p, Kịch bản 10p & Demo 2p** | [`kich_ban_thuyet_trinh_10p.md`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/kich_ban_thuyet_trinh_10p.md) | Gộp sổ tay hiểu nhanh cho Anh Thuyên, kịch bản 8 phút (10 Slide chính + quy tắc bật Slide 11–14), và kịch bản Live Demo 2 phút (3 Tab mới + chế độ Offline). |
| **Phao 20–30s, Phản biện & Kiểm toán Chéo** | [`phan_bien_thay_giao_ai.md`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/phan_bien_thay_giao_ai.md) | Túi số liệu, 10 phao 20–30s, 24 câu phản biện sâu, bảng đối chiếu số liệu 100% và 3 vòng truy kích liên hoàn với TS. Trần Quang Quý. |
| **Hướng dẫn Cài đặt trên Máy Bạn** | [`HUONG_DAN_CHAY_MAY_BAN.md`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/HUONG_DAN_CHAY_MAY_BAN.md) | Cách clone nhánh `main`, chép `checkpoints/` + `data/processed/vn/`, và khởi động Web Demo 3 Tab + Slide. |

---

## 2. Trạng thái Đồng bộ & Lưu trữ Cũ

- Toàn bộ số liệu từ `results/*.json`, `results_human_audit_*_dual_iaa.json`, `summary_signed_link_*_tgn_v1.md` và log Kaggle VN/EN đã đồng bộ 100% qua lại giữa **Báo cáo PDF**, **Slide 10+4**, **Web Demo 3 Tab** (`scripts/demo_web_app.py`, `web_demo/app.js`), và **Kịch bản/Phản biện** (không còn chuỗi `IAA = --`, không còn số PPI pilot trùng mẫu `-13.4% / -16.3%`, không còn số V1 cũ `0.4280 / 0.8232`).
- Thư mục `archive/docs_v1/` và `D:\1. LapTrinh\Group11_SIC_AI_N05_Submission\` được giữ nguyên vẹn làm bản lưu lịch sử, không bị sửa đè.
