# Gói Hồ sơ Bảo vệ Chính thức V2 (`docs/defense_pack_v2/`)

**Đề tài:** *Mạng Nơ-ron Đồ thị và Xử lý Ngôn ngữ Tự nhiên trong Mô hình hóa Sự Phân cực Quan điểm và Lan truyền Thông tin trên Mạng Xã hội*  
**Kiến trúc:** Khung hai tầng `SBi-FAGAT` (Tầng 1 dự báo sớm) & Mạng Người dùng Có dấu Vĩ mô + `CausalTGN-Link` (Tầng 2)  
**Nhóm thực hiện:** **Nhóm 11** (`SIC-AI-N05`, Trường ĐH CNTT & Truyền thông — ICTU)  
**Đồng tác giả bình đẳng:** **Vũ Hiếu Kiên** (`DTC245200244`) & **Vũ Ngọc Anh Thuyên** (`DTC245200428`)  
**Giảng viên hướng dẫn / Phản biện:** **TS. Trần Quang Quý**  
**Nhánh Git chuẩn:** `feat/v2-gate2-teacher-and-data`

---

> [!CAUTION]
> **CẢNH BÁO PHÂN BIỆT PHIÊN BẢN TÀI LIỆU (TRÁNH MỞ NHẦM SỐ CŨ V1)**
> - **Thư mục này (`docs/defense_pack_v2/`) là GÓI HỒ SƠ BẢO VỆ CHÍNH THỨC DUY NHẤT** dùng cho buổi thuyết trình 10 phút, đã đồng bộ 100% với `results/*.json`, `Dual-Human IAA`, kết quả `CausalTGN-Link` 11 mô hình, và các kết quả kiểm định V2 mới nhất (`EN Qwen2.5-3B LoRA PASS`, `VN Qwen2.5-3B Epoch 2.0 Val`, `mDeBERTa-v3 6k FAIL`).
> - **TUYỆT ĐỐI KHÔNG** mở nhầm số liệu từ:
>   1. `archive/docs_v1/` (bản lưu trữ lịch sử trước chuẩn hóa R4 — chứa số cũ `Q_signed = 0.4280 / 0.8232`, `RWC = 0.0957 / 0.6218`, `IAA = --`).
>   2. `docs/DEFENSE_SLIDES_AND_QA_FINAL.md` (bộ outline V1 cũ hơn, chưa có mạch 14 slide Keynote mới, chưa tách bạch `[ĐÃ ĐO THẬT]` vs `[MỤC TIÊU DỰ KIẾN V2 + CĂN CỨ]`, và còn nhắc cụm `IAA = --` của bản V1 cũ).
>   3. Tuyệt đối không trích số PPI pilot trên 140 cặp trùng mẫu (`-13.4% / -16.3%`) làm kết quả chính thức V2.

---

## 1. Chỉ mục Toàn bộ Sản phẩm trong Gói Bảo vệ V2

| Hạng mục | Đường dẫn trực tiếp | Vai trò & Mục đích sử dụng |
| :--- | :--- | :--- |
| **Báo cáo PDF In ấn (21 trang)** | [`BaoCao_SBiFAGAT_Nhom11_InAn.pdf`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/BaoCao_SBiFAGAT_Nhom11_InAn.pdf) | Bản PDF hoàn chỉnh sẵn sàng mang đi in, biên dịch sạch từ `latex/main.tex` qua `XeLaTeX` + `BibTeX` (`0` lỗi, `0 Overfull \hbox`, đã kiểm tra trực quan từng trang). |
| **Báo cáo Kỹ thuật LaTeX** | [`latex/main.tex`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/latex/main.tex) | Mã nguồn LaTeX hỗ trợ kép `XeLaTeX`/`pdfLaTeX` (6 chương + Phụ lục A đúng 4 công thức toán học cốt lõi), tách bạch rõ nhãn `[ĐÃ ĐO ĐẠC THẬT]` và `[MỤC TIÊU DỰ KIẾN V2 + CĂN CỨ]`. |
| **Tài liệu Tham khảo (40 bài)** | [`latex/references.bib`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/latex/references.bib) | 40 trích dẫn khoa học đã xác minh DOI/arXiv (24 bài V1 + 16 bài bổ sung V2: PPI, PPI++, $\beta$-NLL, Qwen2.5, LoRA, TGN, Davis, Gómez...). |
| **Hướng dẫn Biên dịch LaTeX** | [`latex/README_COMPILE.md`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/latex/README_COMPILE.md) | Cách biên dịch `XeLaTeX`/`pdfLaTeX` cục bộ hoặc đẩy lên Overleaf, kèm danh mục 6 hình PDF vector trong [`latex/figures/`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/latex/figures/). |
| **Slide Thuyết trình 14 trang** | [`slides/SBi_FAGAT_ThuyetTrinh_10p.pptx`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/slides/SBi_FAGAT_ThuyetTrinh_10p.pptx) | Bộ slide 14 trang chuẩn Editorial Keynote, hiệu ứng `Morph` + phân tầng kinetic qua PowerPoint COM, font tiếng Việt đã kiểm chứng bằng `fontTools`. |
| **Mã nguồn dựng Slide & Hình** | [`slides/build_defense_deck_v2.py`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/slides/build_defense_deck_v2.py) | Script sinh `.pptx` & xuất 14 ảnh kiểm tra [`slides/preview_png/`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/slides/preview_png/); dùng đồ họa từ [`slides/generate_slide_assets.py`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/slides/generate_slide_assets.py). |
| **Kịch bản Thuyết trình 10 phút** | [`kich_ban_thuyet_trinh_10p.md`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/kich_ban_thuyet_trinh_10p.md) | Kịch bản từng slide (`Slide 1 → Slide 14`, chia mốc giây chuẩn `10:00`), phân vai 2 thành viên + ghi chú 1 người nói, kèm **Kịch bản Demo Trực tiếp 2 phút**. |
| **Bộ Phản biện Thầy Giáo AI** | [`phan_bien_thay_giao_ai.md`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/phan_bien_thay_giao_ai.md) | 28 câu hỏi phản biện gắt gao *"VÌ SAO?"* của **TS. Trần Quang Quý** theo 6 chuyên đề + đáp án chứng cứ + **Báo cáo Kiểm toán Chéo 100%** (LaTeX ↔ Slide ↔ Web Demo ↔ `results/`). |
| **Hướng dẫn Chạy Máy Bạn** | [`HUONG_DAN_CHAY_MAY_BAN.md`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/HUONG_DAN_CHAY_MAY_BAN.md) | Quy trình từng bước mang sang máy đi mượn/máy đồng đội: clone nhánh, danh sách tệp nặng ngoài Git cần chép USB/Drive, cài môi trường, fallback CPU/Offline, mở slide & Overleaf. |
| **Web Demo 3 Tab (Cục bộ)** | [`scripts/demo_web_app.py`](file:///d:/1. LapTrinh/4_AI/scripts/demo_web_app.py) | Backend `http://127.0.0.1:8765/` chạy checkpoint thật V1 + $\beta$-NLL (`best_sbifagat_vn.pt`, `best_sbifagat_vn_unc.pt`), kéo báo chí sống, quét Mega-Thread 10k, và mô phỏng V2 / PPI++ (`web_demo/index.html`, `web_demo/app.js`). |

---

## 2. Trạng thái Đồng bộ & Điểm Cần Lưu ý Trước Buổi Bảo vệ

1. **Tính nhất quán số liệu:** Báo cáo LaTeX, bộ 14 Slide và Web Demo đã được kiểm toán chéo với `results/*.json` (xem chi tiết bảng đối chiếu và các điểm lệch nhỏ đã phát hiện trong [`phan_bien_thay_giao_ai.md` — Chuyên đề 6](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/phan_bien_thay_giao_ai.md)).
2. **Trạng thái kiểm toán chéo (đã vá xong toàn bộ lỗi code/tài liệu):**
   - `web_demo/app.js:2659` (`IAA = --`), `scripts/demo_web_app.py:2863` (`p_adj` Tầng 2) và `latex/main.tex` (`N=50` chuỗi toàn tập VN, chia bảng 7, không lỗi tràn lề) **đều đã được sửa sạch** và kiểm chứng lại.
   - `results/V2_FINAL_SLIDE_NUMBERS.md` vẫn giữ bảng chờ `PENDING` cho phiên chạy Kaggle VN song song (`c20f421c`), trong khi `main.tex`, Slide 12 và `demo_web_app.py` đã cập nhật 3 kết quả đo thật mới (`EN Qwen2.5-3B LoRA PASS`, `VN Qwen2.5-3B ep2.0 val_κ = 0.5357`, `mDeBERTa-v3 6k FAIL`).
3. **Quy tắc trình bày trước Hội đồng:** Luôn nói rõ ranh giới giữa phần **đã đo đạc thực nghiệm 5 seeds trên V1 + kiểm định Dual-Human IAA + kết quả V2 đã chạy xong** với phần **mục tiêu dự kiến V2 sau khi hoàn tất chấm lại toàn tập và hiệu chuẩn `PPI++`**.
