# Hướng dẫn Chạy Dự án & Trình chiếu trên Máy Đồng đội / Máy Đi Mượn

Tài liệu này hướng dẫn từng bước để **Vũ Ngọc Anh Thuyên** (hoặc thành viên khác mang máy đi bảo vệ) cài đặt, chép các tệp nặng không có trên GitHub, chạy Web Demo (`http://127.0.0.1:8765/`), mở Slide `Morph` 14 trang và biên dịch báo cáo LaTeX.

---

## Bước 1: Clone / Pull đúng nhánh Git mới nhất

Mở **PowerShell** hoặc **Git Bash** tại ổ đĩa còn trống ít nhất **5 GB** (ví dụ `D:\`):

```powershell
git clone https://github.com/hieu-kiien/gnn-nlp-propagation.git 4_AI
cd 4_AI
git checkout main
git pull origin main
```
*(Ghi chú: Nhánh `main` đã đồng bộ đầy đủ với nhánh làm việc `feat/v2-gate2-teacher-and-data`.)*

> [!NOTE]
> Nhờ `git clone`, bạn **đã có sẵn** toàn bộ mã nguồn (`src/`, `scripts/`, `web_demo/`), toàn bộ bảng số liệu (`results/*.json`, `results/figures/`), và trọn bộ hồ sơ bảo vệ (`docs/defense_pack_v2/`). Bạn **KHÔNG** cần chép tay các thư mục đó.

---

## Bước 2: Tải Trọng Số Chạy AI & Dữ Liệu Huấn Luyện (1 Lệnh Tự Động từ GitHub Releases)

Do GitHub chặn đẩy trực tiếp tệp > 100 MB vào Git commit (`dual_head_weights.pt` nặng 376–479 MB, `nlp_features.pt` nặng 290 MB), **toàn bộ trọng số AI và dữ liệu đã được gắn lên GitHub Releases** tại repo này. Sau khi `git clone`, máy bạn **chỉ cần chạy đúng 1 lệnh** (không cần chép USB nếu có Internet):

```powershell
# Tải gói VN + báo sống + en_debate (~705 MB):
powershell -ExecutionPolicy Bypass -File scripts\download_demo_assets.ps1

# Hoặc tải ĐẦY ĐỦ cả EN (Guardian/HN/PHEME) + Bộ dữ liệu train V2 (~1.57 GB):
powershell -ExecutionPolicy Bypass -File scripts\download_demo_assets.ps1 -All
```

> Xem đầy đủ link tải thủ công và nguồn web công khai các bộ dữ liệu gốc (Arctic Shift Reddit, Figshare PHEME, HuggingFace UIT-ViHSD, Qwen/ViSoBERT) tại [`docs/DATA_AND_WEIGHTS.md`](file:///d:/1. LapTrinh/4_AI/docs/DATA_AND_WEIGHTS.md).

Nếu chép offline qua USB/Drive (khi phòng thi mất mạng), đặt đúng cấu trúc thư mục bên dưới trong `4_AI\`:

### 2.1. Thư mục `checkpoints\` (Tổng ~905 MB bắt buộc cho Demo VN + EN)

| Đường dẫn bên trong `4_AI\` | Dung lượng | Vai trò trong Demo | Bắt buộc? |
| :--- | :---: | :--- | :---: |
| `checkpoints\best_sbifagat_vn.pt` | ~581 KB | Trọng số GNN Tầng 1 VN chạy thật (Tab 1) | **Bắt buộc** |
| `checkpoints\best_sbifagat_vn_unc.pt` | ~599 KB | Trọng số $\beta$-NLL đo độ bất định/tự tin (Tab 1) | **Bắt buộc** |
| `checkpoints\dual_ce_vn\` *(cả thư mục, 7 tệp)* | ~395 MB | Chứa `dual_head_weights.pt` (394 MB), `dual_head_meta.json`, `config.json`, tokenizer — dùng để chấm bài dán tay / VnExpress / Dân Trí | **Bắt buộc** *(nếu thiếu, Sandbox tự lùi về Heuristic)* |
| `checkpoints\best_sbifagat_pheme.pt` | ~582 KB | Trọng số GNN Tầng 1 tiếng Anh (khi dán link Guardian / Hacker News / Reddit EN) | Nên có |
| `checkpoints\dual_ce_pheme\` *(cả thư mục, 9 tệp)* | ~508 MB | Chứa `dual_head_weights.pt` (503 MB) tiếng Anh PHEME | Nên có *(nếu thiếu sẽ cảnh báo fallback sang VN)* |

*(Ghi chú: Hai thư mục `checkpoints\visobert_vihsd\` ~393 MB và `checkpoints\en_stance_debagreement_rumoureval\` ~503 MB chỉ cần khi chạy script huấn luyện lại NLP, **không cần** cho Web Demo và Slide.)*

### 2.2. Thư mục `data\processed\vn\` (Tổng ~303.8 MB bắt buộc cho 10 bài Test VN thật & Cầu nối Tầng 2)

| Đường dẫn bên trong `4_AI\` | Dung lượng | Vai trò trong Demo |
| :--- | :---: | :--- |
| `data\processed\vn\nodes.parquet` | ~10.7 MB | Dữ liệu bình luận & tác giả băm SHA-256 tập VN |
| `data\processed\vn\edges.parquet` | ~2.3 MB | Cấu trúc cây trả lời thật tập VN |
| `data\processed\vn\nlp_features.pt` | ~290.8 MB | Nhúng `ViSoBERT SpanPool` 768D & cạnh 2D đã trích sẵn |
| `data\processed\vn\topic_splits.json` | ~43.5 KB | Phân hoạch Train/Val/Test chuẩn hóa (tránh rò rỉ) |

> **Tổng dung lượng chép qua USB/Drive:** Khoảng **1.21 GB** (nếu chỉ mang bản VN nhẹ nhất không cần PHEME EN: chỉ khoảng **700 MB**).

Kiểm tra nhanh trên PowerShell sau khi giải nén để chắc chắn đúng vị trí:
```powershell
Test-Path checkpoints\best_sbifagat_vn.pt, checkpoints\best_sbifagat_vn_unc.pt, checkpoints\dual_ce_vn\dual_head_weights.pt, data\processed\vn\nlp_features.pt
```
Nếu cả 4 dòng đều trả về `True` là đạt 100%!

---

## Bước 3: Cài Môi trường Python & Chạy Web Demo

### 3.1. Tạo môi trường ảo (khuyên dùng Python 3.10 – 3.12 trên Windows)
```powershell
cd D:\4_AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 3.2. Cài PyTorch & Thư viện dự án
- **Trường hợp A — Máy có GPU NVIDIA (CUDA 12.1 / 12.4):**
  ```powershell
  pip install torch --index-url https://download.pytorch.org/whl/cu121
  pip install torch-geometric
  pip install -r requirements.txt
  ```
- **Trường hợp B — Máy đi mượn KHÔNG có GPU NVIDIA (chỉ dùng CPU):**
  ```powershell
  pip install torch
  pip install torch-geometric
  pip install -r requirements.txt
  ```
  *(Lưu ý: Trên CPU, khi mở link VnExpress ~143 bình luận bằng `DualHeadCrossEncoder`, máy sẽ mất khoảng 5–15 giây để chấm; còn 10 bài Test VN thật, Tab 2, Tab 3 và Mega-Thread phân tầng chạy dưới 1 giây!)*

### 3.3. Khởi động Demo Web
- **Cách 1 (Script sẵn có của dự án):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\launch_demo_gpu.ps1
  ```
  *(Lưu ý: Script này tìm `D:\sbifagat_cuda_venv\Scripts\python.exe` trước, nếu không có sẽ tự động dùng `python` hiện tại trong `.venv` đang kích hoạt!)*
- **Cách 2 (Chạy lệnh trực tiếp):**
  ```powershell
  $env:PYTHONIOENCODING="utf-8"
  python -m scripts.demo_web_app --host 127.0.0.1 --port 8765
  ```
- Mở trình duyệt truy cập: **`http://127.0.0.1:8765/`**  
- Chờ khoảng 10–20 giây để server nạp xong cache 10 bài Test thật và `DualHeadCrossEncoder`, nhìn góc trên bên phải hiện chấm xanh **`AI chạy thật · Sẵn sàng`** là có thể trình diễn ngay.

### 3.4. Phương án Dự phòng (Fallback) nếu Máy không có Internet hoặc thiếu `dual_ce_vn`
1. **Nếu phòng bảo vệ mất Wi-Fi / Internet:**
   - Tab 1 (`10 bài kiểm chứng thật`), Tab 2 (`13,718 users`, `11 mô hình`), Tab 3 (`GCN vs SBi-FAGAT`, `PPI++`) đều chạy **100% Offline** không cần mạng.
   - Khi demo Sandbox, thay vì bấm nút VnExpress, bấm nút **`Mẫu 42 BL (AI)`** hoặc **`Mẫu 1: Camera AI`** — hệ thống vẫn chạy AI/cây thật hoàn toàn ngoại tuyến.
2. **Nếu máy quá yếu / chưa kịp chép `dual_ce_vn\`:**
   - Hệ thống vẫn khởi động bình thường, Tab 1 vẫn chạy **trọng số GNN thật** trên 10 bài Test VN (vì đã dùng `nlp_features.pt` trích sẵn), còn Sandbox tự chuyển sang chế độ *Heuristic cục bộ* kèm thanh cảnh báo minh bạch.

---

## Bước 4: Trình chiếu Slide PowerPoint (`Morph`) & Biên dịch LaTeX

### 4.1. Mở Slide Thuyết trình 14 trang
1. Mở trực tiếp tệp: [`docs\defense_pack_v2\slides\SBi_FAGAT_ThuyetTrinh_10p.pptx`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/slides/SBi_FAGAT_ThuyetTrinh_10p.pptx) bằng **Microsoft PowerPoint (Office 2019 / 365)**.
2. **Bấm `F5`** để trình chiếu toàn màn hình — không giảng ở chế độ Edit để các hiệu ứng **Morph** (`!!accent_spine`, `!!hero_tag`, `!!flow_card`) và **animation phân tầng** hoạt động mượt mà.
3. **Kiểm tra Font chữ trên máy lạ:** Bộ slide `ppt-pro` dùng bảng màu biên tập Ivory `#F4F0E8` + Obsidian `#0F1110` và 4 font chuẩn Windows (**`Cambria`**, **`Bahnschrift`**, **`Segoe UI`**, **`Consolas`**). Nếu mang sang macOS hoặc máy thiếu font khiến xô chữ, mở sẵn thư mục dự phòng **`docs\defense_pack_v2\slides\preview_png\`** (`Slide1.PNG` đến `Slide14.PNG` chuẩn Full HD 1920×1080).

### 4.2. Báo cáo Kỹ thuật PDF & Biên dịch LaTeX (Chuẩn SIC-AI-N05)
> **Bản PDF in ấn sẵn:** Nhóm đã biên dịch hoàn chỉnh thành [`Group11_SIC_AI_N05_Report_V2.pdf`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/Group11_SIC_AI_N05_Report_V2.pdf) (kèm bản dự phòng [`BaoCao_SBiFAGAT_Nhom11_InAn.pdf`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/BaoCao_SBiFAGAT_Nhom11_InAn.pdf)), giữ nguyên trang bìa Samsung Innovation Campus, ảnh nhóm ở Chương 5 và bảng chấm điểm CA ở Chương 6.

Nếu cần chỉnh sửa thêm bằng LaTeX trên Overleaf:
1. Nén toàn bộ thư mục **`docs\defense_pack_v2\latex\`** (gồm `sicaireport.cls`, `main.tex`, `chapter01..06.tex`, `appendices.tex`, `references.bib` và thư mục `figures\`) thành tệp `.zip`.
2. Truy cập [Overleaf](https://www.overleaf.com/) $\to$ **New Project $\to$ Upload Project** $\to$ tải tệp `.zip` lên.
3. Ở góc trái trên bấm **Menu $\to$ Compiler**, chọn **`XeLaTeX`** (bắt buộc vì mẫu `sicaireport.cls` dùng `fontspec` + `biber`).
4. Bấm **Recompile** để xuất tệp PDF báo cáo hoàn chỉnh.

---

## Checklist Nhanh 2 Phút Trước Giờ Bảo vệ
- [ ] Đã mở sẵn `http://127.0.0.1:8765/`, góc phải hiện **`AI chạy thật · Sẵn sàng`**, bài mặc định `vn_1mll5hs` hiển thị đúng `37,8 vs 34 BL`.
- [ ] Đã bấm thử 1 lần Tab 2 (`13.718 users`) và Tab 3 (`Mục 2: Trước → Sau GCN → Sau SBi-FAGAT` & `PPI++`) để cache sẵn dữ liệu trên trình duyệt.
- [ ] Đã mở sẵn `SBi_FAGAT_ThuyetTrinh_10p.pptx` ở Slide 1, kiểm tra `Alt+Tab` chuyển qua lại giữa PowerPoint và Trình duyệt mượt mà.
- [ ] Đã đọc qua [`kich_ban_thuyet_trinh_10p.md`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/kich_ban_thuyet_trinh_10p.md) và 10 câu hỏi trọng tâm trong [`phan_bien_thay_giao_ai.md`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/phan_bien_thay_giao_ai.md).
