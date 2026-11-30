# Sổ tay Hiểu nhanh Dự án (5 Phút), Kịch bản Thuyết trình 10 Phút & Demo 2 Phút

- **Nhóm 11 (`SIC-AI-N05`, ICTU):** **Vũ Hiếu Kiên** (`DTC245200244`) & **Vũ Ngọc Anh Thuyên** (`DTC245200428`) — đồng tác giả bình đẳng.
- **Giảng viên hướng dẫn / Hội đồng:** **TS. Trần Quang Quý**.
- **Cấu trúc thuyết trình chuẩn 10 phút:** **8 phút (10 Slide chính)** + **2 phút Live Demo (`http://127.0.0.1:8765/`)**. Slides **11–14 (Phụ lục A–D)** chỉ bật khi Hội đồng hỏi sâu công thức, bảng số liệu hoặc chi tiết kiểm toán.

> **Nguyên tắc nói trước Hội đồng:** Nói bằng ngôn ngữ kỹ thuật tự nhiên, câu ngắn, bám số thật; **tuyệt đối không đọc công thức toán** (dùng khái niệm: *"van đổi dấu"*, *"cô lập phân đoạn"*, *"cầu nối trung tính"*, *"tự nhận ca khó"*). Tách rõ hai nhóm: **`[Đã đo thật]`** vs **`[Mục tiêu V2 + căn cứ]`**.

---

## Phần 1 — Hiểu trọn Dự án trong 5 Phút (Ngôn ngữ Trực quan)

### 1.1. Dự án giải quyết bài toán gì?
Khi một bài viết gây tranh cãi mới đăng lên mạng xã hội hay báo điện tử, chỉ sau 1–2 giờ đầu với 10–20 bình luận, nếu đợi tới hơn 1,000 bình luận mới kiểm duyệt thì đã muộn. Ngược lại, nếu chỉ đếm tỷ lệ ủng hộ/phản đối trong 20 bình luận đầu tiên rồi suy thẳng ra kết cục (`Early-K Persistence`), kết quả trên dữ liệu diễn đàn Việt Nam sai nặng ($R^2 = -3.20$, tương quan $r = 0.022$).

Hệ thống hợp nhất **hai tầng** để xử lý trọn vẹn từ cấp từng bài viết đến cấp cộng đồng:
- **Tầng 1 (`SBi-FAGAT`):** Chỉ nhìn bài gốc + tối đa `K=20` bình luận đầu (VN) hoặc `K=10` (PHEME) để dự báo quy mô, độ chia rẽ tương lai, xác suất tin đồn và mức bất định; đồng thời thực hiện **đánh giá toàn bộ 1 bài viết theo 7 lớp** và **quét siêu chuỗi tới 10,000 bình luận** (`39.05` giây).
- **Tầng 2 (Mạng Người dùng Có dấu Vĩ mô & `CausalTGN-Link`):** Nối lịch sử trả lời giữa `13,718` người dùng VN (`36,606` người dùng hoạt động trên PHEME) xuyên nhiều chủ đề để kiểm tra xem cộng đồng có bị nhốt thành "2 phòng vang" hay tranh luận đa phe mở, và dự báo hai người chưa từng gặp có đối đầu nhau không.

### 1.2. Tại sao phải ghép NLP + GNN, và vì sao nâng cấp Model Thầy V1 → V2?
- **Chỉ dùng NLP:** Đọc từng câu rời không biết *kẻ thù của kẻ thù là bạn* trong cấu trúc cây trả lời.
- **Chỉ dùng GNN thường (`GCN`, `GATv2`):** Mặc định cộng trung bình với dấu dương nên trộn người khen (+1) và người chê (-1) thành số `0`, xóa ranh giới hai phe. **`SBi-FAGAT`** tách vector `64D` thành hai kênh: **van có dấu** $\gamma_{uv} \in (-1, 1)$ đảo dấu cạnh phản đối để giữ 2 phe tách biệt, và **van kích thích** $\alpha_{uv}^{\text{exc}} \in (0, 1)$ cộng dồn độ nóng tương tác.
- **Lý do nâng cấp Model Thầy V1 → V2:** Kiểm toán 2 người độc lập (`Dual-Human IAA`) chỉ ra bộ chấm lập trường zero-shot V1 (`mDeBERTa-v3-xnli`) đạt `κ = 0.1000` trên 120 cặp Test và lật **`4/7` (`57.1%`)** bình luận ủng hộ có văng tục bên thứ ba thành Phản đối. Vì chưng cất nhỏ (`1k–3k`, `κ=0.10–0.17`), `ViANLI` (`κ=-0.0361`) và ngay cả fine-tune `mDeBERTa-v3` trên đủ `6,000` cặp sạch vẫn **FAIL** (`κ=0.1354`, `r=-0.0325`, đảo cực `85.7%`), nhóm nâng cấp Model Thầy sang **`Qwen2.5-3B-Instruct` đơn token `[A, B, C]` LoRA** (chỉ đọc logits 3 token trong 1 lượt forward).

### 1.3. Hai vũ khí ứng dụng dễ ăn điểm: Đánh giá 1 Bài 7 Lớp & Quét 10,000 Bình luận (V1 → V2)
1. **Đánh giá 1 bài viết đầy đủ 7 lớp (`predict_live_thread.py` + `topic_post_analyzer.py`):** Một lần bấm trên Web Demo trả ra: (1) Dự báo quy mô sớm `K=20`; (2) Độ tự tin $\beta$-NLL (*tự nhận ca khó* để nhường người kiểm duyệt, giảm `-30.8%` sai số quy mô VN); (3) Chủ đề kiểu Yin + ưu tiên chuyên mục báo; (4) Tự tách 2 phe so sánh *"A vs B"* khi tiêu đề trung lập (*VinFast Kinet vs Dat Bike Quantum S1*: `0.090 → 0.677`); (5) Điểm nóng tranh cãi `Top-|γ|`; (6) Tóm tắt 2 luồng tiếng Việt + quỹ đạo `K=5..150`; (7) Nối tác giả sang bản đồ Tầng 2.
2. **Quét siêu chuỗi 10,000 bình luận (`Mega-Thread 10k`, `39.05s`):**
   - **V1 `[Đã đo thật]`:** Lấy mẫu phân tầng 10 phân vị theo thời gian (`600/9,656` cạnh) + khoảng tin cậy Bootstrap 95% (`[0.1349, 0.1493]`) + Two-Pass Path Contraction nối nhánh qua bình luận rác (*"chấm"*, *"hóng"*).
   - **V2 `[Mục tiêu dự kiến]`:** Dùng Model Thầy `Qwen2.5-3B` (cứu 6/7 ca chửi bậy bên thứ 3), thay nối tắt mù nút `[deleted]` bằng **Nút cầu nối trung tính (`Neutral Bridge`)** để tránh rủi ro `99.8%` đảo dấu nhánh sâu, và hiệu chuẩn tỷ lệ bằng `PPI++` trên tập độc lập.

### 1.4. 6 Con số Vàng & 4 Giới hạn phải nói thẳng
- **6 Con số Vàng (`[Đã đo thật]`):**
  1. **`4,164 + 400` chuỗi thật:** `1,500` VN (`99.96% r/vozforums`, `K=20`) + `2,664` PHEME (`K=10`) + `vn_v2` (`200`) + `en_debate` (`200`, sâu TB `11.02` tầng).
  2. **Kiểm toán 2 người (`Dual-Human IAA`):** `30` cây Test đạt `QWK = 0.7283, r = 0.7645` (`96.7%` lệch `<= 1` bậc); `120` cặp đạt Stance `κ = 0.4621`, Công kích `κ = 0.7103` (`94.2%`).
  3. **Cảnh báo sớm `K=20` & Tin đồn:** Dẫn `3/3` PR-AUC & Val-F1 trên VN (`0.393 / 0.677 / 0.391`); dẫn Accuracy tin đồn PHEME `63.41%`; từ chối `30%` ca bất định $\beta$-NLL giảm `-30.8%` MSLE VN.
  4. **Tầng 2 Cộng đồng:** VN `Davis 94.05%`, `RWC = -0.0925`, `Q_signed = 0.1988` ngang null (`p = 0.333`) $\to$ đa phe mở (`+19.1 pp`), đối lập PHEME (`RWC = +0.3181`, `+54.5 pp`). `CausalTGN-Link` dẫn `3/3` Unseen VN (`0.5884 / 0.8333 / 0.5467`).
  5. **Model Thầy V2 đã đo thật:** EN `Qwen2.5-3B` **PASS Gate** (`Test κ = 0.3253, F1 = 0.5313, Acc = 86.45%`); VN `Qwen2.5-3B 6k` đạt **30 cây `r = 0.3500`** (vượt cổng `0.25` & hơn Frontier `0.3348`), **`Test120 κ = 0.3640`** (`78.8%` trần IAA người `0.4621`), cứu `6/7` ca chửi bậy (`57.1% → 14.3%`).
  6. **Demo Web 3 Tab & Quét 10k:** Chạy cục bộ `127.0.0.1:8765`, quét `10,000` BL trong `39.05` giây.
- **4 Giới hạn nói thẳng:** (1) Cây cực nông `<=21` nút & Temporal Holdout: `Ridge` / `LightGBM` vẫn mạnh hơn (`R²_size 0.3051`); (2) Ablation V1 `w/o Edge` (`0.0763`) nhỉnh hơn `Full` (`0.0721`) do nhiễu NLI V1; (3) Tầng 2 có `0/24` cặp vượt Holm–Bonferroni trên nhãn V1 (`dropout=0.25` riêng ở `CausalTGN stem` cần chuẩn hóa lại); (4) `VN Qwen2.5-3B` đạt `30-tree r=0.3500` nhưng `Test120 κ=0.3640` dừng ngay trước cổng `0.40`, nên bước chấm lại toàn tập + `PPI++` là `[Mục tiêu dự kiến V2]`.

- **Hai chế độ nói:**
  - *Trước TS. Trần Quang Quý:* Bám sát phân tách `[Đã đo thật]` vs `[Mục tiêu V2]`, giải thích rõ kiến trúc 778D->64D, lý do `w/o Edge`, `Null-Graph`, `Dual-Human IAA` và kết quả đối chứng `mDeBERTa 6k FAIL`.
  - *Trước Hội đồng thi ứng dụng:* Nhấn mạnh **Đánh giá 1 bài báo 7 lớp** (dán link VnExpress/Dân Trí/Tuổi Trẻ, tách 2 phe xe điện `0.090 → 0.677`), **tự nhận ca khó $\beta$-NLL**, và **Quét Mega-Thread 10,000 bình luận**.

---

## Phần 2 — Kịch bản Thuyết trình 10 Slide Chính (`8:00`)

> **Phân vai:** **Thuyên** nói Slide `1, 2, 8, 9` · **Kiên** nói Slide `3, 4, 5, 6, 7, 10` (nếu **1 người nói**, đọc liền mạch bỏ thẻ đổi lượt).

| Giờ | Slide | Người nói | Lời thoại tự nhiên (nói đúng ý, không đọc thuộc lòng máy móc) |
| :--- | :---: | :---: | :--- |
| `0:00–0:35` | **Slide 1**<br>*Trang bìa* | **Thuyên** | *"Em chào Thầy Trần Quang Quý và Hội đồng. Nhóm 11 gồm em Vũ Ngọc Anh Thuyên và bạn Vũ Hiếu Kiên xin trình bày đề tài: **Mạng nơ-ron đồ thị và NLP trong mô hình hóa phân cực quan điểm và lan truyền thông tin**. Hệ thống gồm hai tầng: dự báo sớm ở cấp từng bài viết kèm đánh giá 7 lớp / quét 10,000 bình luận, và lập bản đồ cộng đồng vĩ mô `13,718` người dùng."* |
| `0:35–1:25` | **Slide 2**<br>*Bài toán & IAA* | **Thuyên** | *"Ở bài toán dự báo sớm `K=20` bình luận đầu trên Reddit VN (và `K=10` trên Twitter PHEME), nếu chỉ chép thô 20 bình luận đầu thì `R²` âm `-3.20`, gần như đoán sai hoàn toàn. Nhóm khóa cứng `t <= K`, chia tập theo `1,496` cụm chủ đề 30 ngày / `9` sự kiện tin tức, băm SHA-256 có muối, và kiểm toán mù 2 người (`Dual-Human IAA`): `30` cây đạt `QWK = 0.7283, r = 0.7645`, `120` cặp đạt `κ = 0.4621` lập trường và `κ = 0.7103` công kích. Với tập tranh luận sâu `en_debate` (trung bình 11 tầng), nhóm phát hiện `99.8%` cạnh nối tắt qua nút `[deleted]` gây rủi ro đảo dấu nên dùng **cầu nối trung tính** giữ mạch cây. Mời Kiên nói tiếp về đường ống và kiến trúc."* |
| `1:25–2:15` | **Slide 3**<br>*Pipeline & Thầy* | **Kiên** | *"Luồng xử lý đi qua 4 chặng tách bạch: dữ liệu thô qua khâu làm sạch thành `.parquet`, rồi bước NLP trích xuất một lần ra tệp `.pt` (`768D SpanPool` ghép bài gốc + `10D` cấu trúc + `8D` nhịp độ và cạnh 2 chiều `[lập trường, công kích]`). Điểm quan trọng là **cô lập phân đoạn**: đầu công kích chỉ đọc riêng văn bản câu trả lời để câu chửi của bình luận cha không lây sang con. Sang nhánh V2, nhóm nâng cấp Model Thầy chấm lập trường từ `mDeBERTa` zero-shot lên **`Qwen2.5-3B` LoRA đơn token `[A, B, C]`** chỉ đọc logits một lượt trước khi đưa vào lõi đồ thị hai tầng và Web Demo."* |
| `2:15–3:00` | **Slide 4**<br>*Trực giác SBi-FAGAT* | **Kiên** | *"Khác với `GCN` chỉ cộng trọng số dương làm hai phe `+1` và `-1` triệt tiêu thành cục xám, `SBi-FAGAT` đặt **hai van tách kênh**: kênh lập trường đảo dấu khi phản đối để giữ ranh giới hai phe, còn kênh kích thích cộng dồn độ nóng để đoán quy mô bùng nổ. Thông tin chạy hai chiều Xuôi–Ngược qua bộ đọc `Camp Dipole`. Nhóm tách rõ phần kế thừa (backbone `ViSoBERT`, `mDeBERTa`, `Qwen2.5`, nguyên lý hai chiều) và phần tự thiết kế (SpanPool gắn gốc, cô lập thù địch, 2 kênh tách biệt, bất định $\beta$-NLL, Neutral Bridge)."* |
| `3:00–3:50` | **Slide 5**<br>*Kết quả V1* | **Kiên** | *"Trên thực nghiệm 5 hạt giống V1 `[Đã đo thật]`: trong **cảnh báo sớm từ `K=20`** (`N=225`), `SBi-FAGAT` dẫn đầu `3/3` tác vụ về `PR-AUC` (`0.393 / 0.677 / 0.391`) và dẫn Accuracy tin đồn PHEME `63.4%` (`+17` điểm phần trăm trên lớp đa số). Đồng thời nhóm báo cáo thẳng những chỗ chưa thắng: trên cây rất nông `<=21` nút hoặc dịch chuyển thời gian, `Ridge` vẫn rất mạnh ở $R^2$ điểm (`0.3051`), và trên PHEME lệch lớp `Macro-F1` của `Ridge/LightGBM` (`0.415 / 0.391`) cao hơn (`0.341`). Khi loại rò rỉ ngữ nghĩa ở `VN 39-Cluster`, `SBi-FAGAT` vươn lên `#1` nhóm GNN và `#1` Pearson `r = 0.3547`."* |
| `3:50–4:35` | **Slide 6**<br>*Ablation & Phản chứng* | **Kiên** | *"Ở phép thử cắt bỏ, bỏ nhịp bùng nổ hay bỏ trộn 2 chiều đều làm điểm tụt rõ (`-0.0249` và `-0.0195`). Phép thử phản chứng giữ nguyên trọng số cho thấy trung hòa cạnh phản đối kéo dự báo giảm đơn điệu tới `-15.8% SD`, tức kiến trúc van có dấu hoạt động đúng thiết kế. Ngược lại, tắt sạch tín hiệu cạnh V1 (`w/o Edge`) làm điểm nhích nhẹ `+0.0042` — bằng chứng chỉ thẳng lỗi nằm ở nhãn NLI V1."* |
| `4:35–5:20` | **Slide 7**<br>*Bất định β-NLL* | **Kiên** | *"Sau khi mở khóa sàn phương sai phân cực về `[-11, -2]` khớp độ lệch chuẩn thật của dữ liệu, nếu cho hệ thống **từ chối `30%` ca mơ hồ nhất** cho người xem tay, sai số quy mô trên `70%` ca tự tin giảm `-30.8%` trên VN (`-26.6%` trên PHEME) và sai số chia rẽ VN giảm `-13.5%` với độ phủ `89–94%`. Còn trên tin nóng PHEME `K=10` (`ρ=0.021`), mô hình tự bộc lộ giới hạn vì bình luận sau đến quá bất ngờ. Mời Thuyên trình bày Tầng 2 và bước nhảy Model Thầy V2."* |
| `5:20–6:10` | **Slide 8**<br>*Tầng 2 & 11 mô hình* | **Thuyên** | *"Chiếu toàn bộ tương tác xuyên chủ đề lên mạng vĩ mô phơi bày khác biệt rõ rệt: Twitter PHEME (`36.6K` người hoạt động) chia 2 phe với `RWC = +0.3181` và đối đầu liên phe `+54.5 pp`; ngược lại Reddit VN (`13.7K` người) có `RWC = -0.0925` và `Q_signed = 0.1988` ngang đồ thị ngẫu nhiên (`p = 0.333`), nhưng **Cân bằng yếu Davis đạt `94.05%`** (`p = 0.0099`), chứng tỏ VN tranh luận **đa phe mở** chứ không đóng kén 2 phòng vang. Trên bảng 11 mô hình bổ sung `CausalTGN-Link`, mô hình này dẫn `3/3` chỉ số người dùng mới trên VN (`ROC/PR/F1 = 0.5884/0.8333/0.5467`), dù trên nhãn V1 còn `0/24` cặp vượt Holm–Bonferroni và stem dùng `dropout = 0.25`."* |
| `6:10–7:05` | **Slide 9**<br>*Model Thầy V2* | **Thuyên** | *"Để sửa lỗi gốc V1 nơi `57.1%` câu ủng hộ có chửi bên thứ ba bị NLI lật thành phản đối, nhóm thử chưng cất nhỏ (`1k–3k`, sụp `κ=0.10–0.17`), chuyển giao `ViANLI` (`κ=-0.036`), và ngay cả fine-tune toàn phần `mDeBERTa-v3 279M` trên đủ `6,000` cặp sạch vẫn **FAIL** (`κ=0.1354, r=-0.0325`, đảo cực tăng lên `85.7%`). Khi đổi sang **`Qwen2.5-3B` LoRA đơn token `[A, B, C]`**: trên EN RumourEval Test đã **PASS** cổng (`κ=0.3253, F1=0.5313, Acc=86.45%`); trên VN `6k`, tương quan 30 cây nhảy gấp 12 lần lên **`r=0.3500`** (vượt cổng `0.25` & hơn Frontier Pilot `0.3348`), đảo cực giảm từ `57.1%` xuống **`14.3%`** (`1/7`), và `Test120 κ=0.3640` đạt ~79% trần IAA người (`0.4621`). Nhóm giữ kỷ luật dừng đúng cổng `0.40`, lưu an toàn adapter `1.91 GB`; bước kế tiếp mới hòa giải nhãn để chấm lại toàn tập, chạy `PPI++` trên `11,974` cặp độc lập và tái huấn luyện GNN."* |
| `7:05–8:00` | **Slide 10**<br>*7 Lớp, 10k & Demo* | **Kiên** | *"Cuối cùng là hệ thống Demo Web 3 Tab minh bạch ở `127.0.0.1:8765`, nối trực tiếp **đánh giá 1 bài viết theo 7 lớp** (từ dự báo sớm `K=20`, tự nhận ca khó, chủ đề kiểu Yin, tách tranh luận so sánh *VinFast Kinet vs Dat Bike Quantum S1* từ `0.090` lên `0.677`, tới tóm tắt 2 phe và nối người dùng sang Tầng 2) và **quét siêu chuỗi tới 10,000 bình luận** trong `39.05` giây bằng lấy mẫu phân tầng 10 phân vị + Bootstrap CI ở V1 — sẵn sàng gắn trực tiếp Model Thầy `Qwen2.5-3B`, Neutral Bridge và hiệu chuẩn `PPI++` ở V2. Xin mời Thầy và Hội đồng xem Live Demo 2 phút."* |

*(Quy tắc bật Slide Phụ lục khi Hội đồng hỏi sâu: công thức/778D→64D/`PPI++` $\to$ **Slide 11**; toàn bảng 17+11 mô hình & Proxy $\to$ **Slide 12**; `Dual-Human IAA`/`mDeBERTa 6k FAIL`/`Gómez Null`/`RWC Fallback`/`UPFD` $\to$ **Slide 13**; 5 ADRs/Topic Yin/`K=5..150`/Mega-Thread 10k $\to$ **Slide 14**.)*

---

## Phần 3 — Kịch bản Live Demo 2 Phút (3 Tab Web Demo)

> **Trước giờ G:** Chạy `powershell -ExecutionPolicy Bypass -File scripts\launch_demo_gpu.ps1` (hoặc `python -m scripts.demo_web_app --port 8765`), mở sẵn `http://127.0.0.1:8765/`, xác nhận góc phải trên hiện chấm xanh **`AI chạy thật · Sẵn sàng`**.

1. **Tab 1 — `vn_1mll5hs` mặc định & ca khó `vn_1nkddei` (`0:00 – 0:30` · Kiên):**
   - Chỉ ngay huy hiệu xanh **`AI chạy thật V1 + β-NLL`** (`best_sbifagat_vn.pt` + `best_sbifagat_vn_unc.pt`), kết quả mặc định `vn_1mll5hs`: AI chỉ đọc `20` BL đầu dự báo **`37.8`** vs thực tế **`34`** BL, độ tự tin **`Tin cậy cao`**.
   - Đổi dropdown sang `vn_1nkddei` (`62.7` vs `307` BL): chỉ nhãn **`Ca khó — nên xem tay`** của $\beta$-NLL khi gặp đuôi viral cực lớn.
2. **Tab 1 — Dán link báo sống VnExpress & Quét 10k BL (`0:30 – 1:05` · Kiên):**
   - Chuyển **`Dán link / Văn bản`**, bấm thử nhanh bài so sánh **VnExpress *VinFast Kinet vs Dat Bike Quantum S1*** (hoặc dùng **`Mẫu 42 BL (AI)`** / **`Mẫu 1: Camera AI`** nếu phòng thi mất Wi-Fi).
   - Chỉ huy hiệu **`Ngoài miền học (Báo chí VN)`**, kết quả tách 2 phe thực thể (`46` vs `38`, phân cực `0.090 → 0.677`) và cây trả lời nối nhánh qua câu rác. Bấm nút quét phân tầng để giới thiệu luồng **Mega-Thread 10,000 bình luận**.
3. **Tab 2 — Bản đồ Cộng đồng & Cầu nối tác giả (`1:05 – 1:30` · Thuyên):**
   - Bấm **`2. Bản đồ Cộng đồng`**, chỉ `RWC = -0.0925` vs `Davis 94.05%` trên `13,718` users VN, đối chiếu PHEME (`+54.5 pp`), và lướt bảng **11 mô hình** có **`CausalTGN-Link`** kèm dòng chú thích `0/24` Holm–Bonferroni trên V1.
4. **Tab 3 — Cơ chế Van có dấu & Mô phỏng V2 (`1:30 – 2:00` · Thuyên):**
   - Chỉ huy hiệu tách bạch **`Trực quan cơ chế & Mô phỏng V2`**.
   - Bấm 3 nút Mục 2 (`Trước truyền tin 1.792` $\to$ `Sau GCN thường 0.262 (-85%)` $\to$ `Sau SBi-FAGAT 1.782 (99.4%)`).
   - Kéo bảng tổng kết có **`EN Qwen2.5-3B PASS` (`0.3253`)**, **`VN Qwen2.5-3B 6k` (`30-tree r=0.3500`, `Test120 κ=0.3640`)**, và dòng **`mDeBERTa 6k FAIL` (`0.1354`)**; kéo thử thanh trượt **`r` trong Phòng thí nghiệm `PPI++`** (gọi `ppi_mean_ci` trên 2 dòng RNG độc lập) từ `0.65` về `0.05` để thấy $\lambda^* \to 0$ tự động khóa lệch khi Teacher yếu.
