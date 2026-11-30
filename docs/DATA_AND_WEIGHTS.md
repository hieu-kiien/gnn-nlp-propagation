# Nguồn Tải Trọng Số Mô Hình & Bộ Dữ Liệu Huấn Luyện (SBi-FAGAT)

## 1. Vì sao không đẩy trực tiếp tệp `.pt` và `.parquet` vào Git commit?
- GitHub chặn mọi tệp đơn lẻ vượt quá **100 MB** khi `git push` (trong dự án này, `dual_head_weights.pt` nặng `376–479 MB`, `nlp_features.pt` nặng `290–334 MB`).
- Đồng thời cổng CI (`.github/workflows/ci.yml`) khóa không cho đưa tệp nhị phân lớn/dữ liệu thô vào lịch sử Git để giữ repo nhẹ khi `git clone`.
- Thay vào đó, **toàn bộ trọng số chạy AI thật và dữ liệu đóng gói** được phát hành chính thức trên **GitHub Releases** của cùng repo này và tải về bằng **1 lệnh duy nhất**.

---

## 2. Lệnh Tải Tự Động Trọng Số & Dữ Liệu từ GitHub (Khuyên dùng)

Sau khi `git clone https://github.com/hieu-kiien/gnn-nlp-propagation.git 4_AI`:

```powershell
cd 4_AI
# Gói chuẩn chạy Demo Web VN + báo sống + en_debate (~705 MB):
powershell -ExecutionPolicy Bypass -File scripts\download_demo_assets.ps1

# Hoặc tải ĐẦY ĐỦ (VN + EN PHEME/Guardian/HN + Bộ train V2 6k/1.5k, ~1.57 GB):
powershell -ExecutionPolicy Bypass -File scripts\download_demo_assets.ps1 -All
```

### Danh mục gói lưu trữ trực tiếp trên GitHub Releases
| Gói trên GitHub Releases | Dung lượng | Nội dung bên trong | Liên kết tải trực tiếp |
| :--- | :---: | :--- | :--- |
| **`sbifagat_demo_vn.zip`** (`demo-v1-defense`) | `700.4 MB` | `best_sbifagat_vn.pt`, `best_sbifagat_vn_unc.pt`, `dual_ce_vn/` (`376 MB`), `data/processed/vn/` (`290 MB`) | [Tải `sbifagat_demo_vn.zip`](https://github.com/hieu-kiien/gnn-nlp-propagation/releases/download/demo-v1-defense/sbifagat_demo_vn.zip) |
| **`sbifagat_demo_en.zip`** (`demo-v1-defense`) | `859.2 MB` | `best_sbifagat_pheme.pt`, `best_sbifagat_pheme_loo.pt`, `dual_ce_pheme/` (`479 MB`), `data/processed/pheme/` (`334 MB`) | [Tải `sbifagat_demo_en.zip`](https://github.com/hieu-kiien/gnn-nlp-propagation/releases/download/demo-v1-defense/sbifagat_demo_en.zip) |
| **`en_debate_parquets.zip`** (`v2-train-datasets`) | `5.0 MB` | `data/processed/en_debate/` (`nodes.parquet`, `edges.parquet`, `topic_splits.json`) | [Tải `en_debate_parquets.zip`](https://github.com/hieu-kiien/gnn-nlp-propagation/releases/download/v2-train-datasets/en_debate_parquets.zip) |
| **`v2_train_datasets.zip`** (`v2-train-datasets`) | `2.3 MB` | `vn_v2_frontier_teacher_train_6k.json`, `pheme_v2_frontier_teacher_train_1500.json`, `human_audit_vi_120.csv`, `pilot_calibration_vi_20.csv`, `human_audit_vn_30_trees.csv` | [Tải `v2_train_datasets.zip`](https://github.com/hieu-kiien/gnn-nlp-propagation/releases/download/v2-train-datasets/v2_train_datasets.zip) |

---

## 3. Liên Kết Web Chính Thức Lấy Dữ Liệu Huấn Luyện & Mô Hình Gốc

| Thành phần | Nguồn công khai chính thức | Đường dẫn web |
| :--- | :--- | :--- |
| **Reddit VN (`r/vozforums` / `vn_v2`) & `en_debate`** | Arctic Shift (Reddit Archive & API) | [Trang tải Arctic Shift](https://arctic-shift.photon-reddit.com/download-tool) · [API Endpoint](https://arctic-shift.photon-reddit.com/api) |
| **PHEME Rumour & Veracity (9 sự kiện)** | Figshare Dataset `6392078` | [Trang bài viết Figshare](https://figshare.com/articles/dataset/PHEME_dataset_for_Rumour_Detection_and_Veracity_Classification/6392078) · [Tải trực tiếp ZIP](https://ndownloader.figshare.com/files/11767817) |
| **UIT-ViHSD (Kiểm định thù địch VN)** | Hugging Face Hub (`ura-hcmut`) | [ura-hcmut/UIT-ViHSD](https://huggingface.co/datasets/ura-hcmut/UIT-ViHSD) |
| **Tập chưng cất V2 (6k VN + 1.5k EN)** | GitHub Releases `v2-train-datasets` | [v2-train-datasets](https://github.com/hieu-kiien/gnn-nlp-propagation/releases/tag/v2-train-datasets) |
| **Backbone tiếng Việt (`ViSoBERT`)** | Hugging Face Hub (`uitnlp`) | [uitnlp/visobert](https://huggingface.co/uitnlp/visobert) |
| **Teacher V1 đa ngôn ngữ (`mDeBERTa-v3`)** | Hugging Face Hub (`MoritzLaurer`) | [MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) |
| **Model Thầy V2 (`Qwen2.5-3B-Instruct`)** | Hugging Face Hub (`Qwen`) | [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) |
| **Tiền huấn luyện EN (`Twitter-RoBERTa` & `Debagreement`)** | Hugging Face Hub | [cardiffnlp/twitter-roberta-base-offensive](https://huggingface.co/cardiffnlp/twitter-roberta-base-offensive) · [Jiyog/roberta-base-debagreement](https://huggingface.co/Jiyog/roberta-base-debagreement) |

---

## 4. Lưu Ý & Cảnh Báo Khi Test Link Báo Thật Trên Web Demo

1. **Link báo sống đã kiểm chứng hoạt động tốt:**
   - Nút mặc định **VnExpress *VinFast Kinet và Dat Bike Quantum S1*** (`https://vnexpress.net/vinfast-kinet-va-dat-bike-quantum-s1-cuoc-chien-xe-may-dien-50-trieu-dong-5149336.html`): kéo thật **164 bình luận** + tự nhận chuyên mục `xe, thị trường` (`0 ms`).
   - **VnExpress *Tôi không muốn chăm sóc chồng khi tuổi già*** (`https://vnexpress.net/toi-khong-muon-cham-soc-chong-khi-tuoi-gia-5149309.html`): kéo thật **50+ bình luận**.
2. **Các cảnh báo lỗi hợp lệ cần biết khi test link ngẫu nhiên:**
   - **Bài báo mới đăng có `0` bình luận** (hoặc báo tắt phần bình luận): API báo trả về `0` bình luận và Web Demo chặn có chủ đích bằng thông báo lỗi *"chưa có bình luận công khai nào"* — hãy chọn bài đang có từ **10–15 bình luận trở lên** (lý tưởng `>= 25` bình luận để đủ mốc `K=20`).
   - **Link ngoài danh sách báo hỗ trợ (Facebook / TikTok / Threads / YouTube / X / báo chặn tường đăng nhập):** Hệ thống không cào chui vượt tường đăng nhập mà trả về **`HTTP 422`** và mở ngay **khung dán tay bình luận** để test trực tiếp bằng văn bản sao chép.
   - **Link báo tiếng Anh (`The Guardian`, `Hacker News`, `VnExpress EN`):** Nhớ chạy script tải với cờ **`-IncludeEN`** (hoặc `-All`); nếu thiếu `dual_ce_pheme`, Demo sẽ tự cảnh báo fallback sang model tiếng Việt.
   - **Ngoài miền học (Out-of-Domain Notice):** Khi dán link báo chí chính thống, Tab 1 tự gắn huy hiệu **`Ngoài miền học (Báo chí VN)`** vì trọng số GNN hiện tại huấn luyện chủ yếu trên diễn đàn `r/vozforums`.
