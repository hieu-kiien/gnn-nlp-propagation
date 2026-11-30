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

| Giờ | Slide | Người nói | Lời thoại tự nhiên (nói đúng ý, ít thuật ngữ, bám số thật) |
| :--- | :---: | :---: | :--- |
| `0:00–0:35` | **Slide 1**<br>*Bìa V2* | **Thuyên** | *"Em chào Thầy Trần Quang Quý và Hội đồng. Nhóm 11 gồm em Vũ Ngọc Anh Thuyên và bạn Vũ Hiếu Kiên xin trình bày đồ án **Mô hình hóa Phân cực Quan điểm & Lan truyền Thông tin (V2)**: gồm hệ thống dự báo sớm từ 20 bình luận đầu, đánh giá trọn vẹn 1 bài viết theo 7 lớp, quét siêu chuỗi tới `10,000` bình luận và bản đồ cộng đồng `13,718` người dùng."* |
| `0:35–1:25` | **Slide 2**<br>*Bài toán & Chấm tay* | **Thuyên** | *"Nếu chỉ chép thô 20 bình luận đầu trên Reddit VN để đoán kết cục cả bài, mức tương quan chỉ đạt `2.2%`, gần như đoán sai. Nhóm khóa cứng chỉ nhìn 20 câu đầu, gom `4,564` chuỗi thật (`1,500+200` VN và `2,664+200` tiếng Anh), giữ bình luận bị xóa làm cầu nối trung tính để chặn `99.8%` rủi ro nối tắt sai dấu, và kiểm tra bằng hai người chấm mù độc lập (`30` cây đạt độ khớp `0.728`, `96.7%` lệch tối đa 1 bậc). Mời Kiên nói về kiến trúc hệ thống."* |
| `1:25–2:15` | **Slide 3**<br>*Kiến trúc V2* | **Kiên** | *"Luồng xử lý V2 tách bạch 4 khâu: dữ liệu làm sạch kèm cầu nối nút xóa $\to$ bộ đọc chữ `Qwen2.5-3B` kết hợp **cô lập câu chửi bậy** (đầu bắt chửi bậy chỉ đọc riêng bình luận con, không lây từ bình luận cha) $\to$ lõi đồ thị `SBi-FAGAT`. Khác với mạng đồ thị thông thường cộng mọi trọng số dương làm phe `+1` và `-1` triệt tiêu về `0`, `SBi-FAGAT` tách hai kênh: một van đổi dấu để giữ nguyên ranh giới hai phe, một van sức nóng để đoán mức độ bùng nổ."* |
| `2:15–3:10` | **Slide 4**<br>*Benchmark 1* | **Kiên** | *"Đây là bảng Benchmark 1 so thẳng bộ đọc lập trường. Bộ đọc cũ và `mDeBERTa 6k` đều hỏng nặng khi gặp câu chửi thề (lật tới `6/6` câu Test120). Khi đổi sang `Qwen2.5-3B` chấm một lượt `[A,B,C]`, bản tiếng Anh đạt chuẩn (`86.5%`), bản tiếng Việt vượt mốc cả bài (`0.350 > 0.25`) và giảm lỗi đảo dấu còn `1/6`. Nhóm dừng đúng kỷ luật ở ngưỡng `0.40`; bước hòa giải để chấm toàn tập nằm ở cột Dự kiến V2."* |
| `3:10–3:50` | **Slide 5**<br>*Benchmark 2* | **Kiên** | *"Sang bảng Benchmark 2 so các mô hình chính: `SBi-FAGAT` dẫn đầu `3/3` cảnh báo sớm từ 20 câu đầu (`0.393`) và `#1` tin đồn Quốc tế (`63.4%`), còn `CausalTGN` dẫn đầu người dùng mới Tầng 2 (`0.588`). Nhóm cũng thừa nhận thẳng trên bài quá ngắn, `Ridge` vẫn dẫn quy mô (`0.312`). Thử nghiệm xóa phản đối kéo độ chia rẽ giảm `15.8%` đã chứng minh van đổi dấu hoạt động đúng."* |
| `3:50–4:30` | **Slide 6**<br>*Tự nhận Ca khó* | **Kiên** | *"Điểm thực dụng tiếp theo là cơ chế **tự nhận ca khó**. Sau khi mở rộng biên độ tự tin khớp biến động thật, nếu cho hệ thống từ chối `30%` ca mơ hồ nhất để chuyển người kiểm duyệt, sai số đoán quy mô VN giảm `30.8%` (`26.6%` trên tiếng Anh) và sai số chia rẽ VN giảm `13.5%` với độ phủ `89–94%`. Còn trên tin nóng tiếng Anh chỉ thấy 10 câu đầu, hệ thống tự bộc lộ giới hạn để luôn giữ con người duyệt. Mời Thuyên trình bày Tầng 2 và 2 tính năng ứng dụng."* |
| `4:30–5:20` | **Slide 7**<br>*Tầng 2 Cộng đồng* | **Thuyên** | *"Ở Tầng 2 trên `13,718` người dùng VN, mạng đạt `94.05%` cân bằng yếu nhưng chỉ số chia 2 phe (`0.199`) ngang ngẫu nhiên, chứng tỏ người dùng Việt tranh luận đa phe mở thay vì đóng kén 2 cực như Twitter (`+54.5%`). Khi dự báo hai người mới gặp có đối đầu không, mô hình `CausalTGN` dẫn cả 3 chỉ số người dùng mới trên VN (`0.588 / 0.833 / 0.547`), dù trên nhãn V1 chưa đạt ngưỡng thống kê chặt (`0/24`); tập tranh luận sâu `8,153` người cũng đã sẵn sàng cho V2."* |
| `5:20–6:15` | **Slide 8**<br>*Đánh giá 7 Lớp* | **Thuyên** | *"Ở ứng dụng thứ nhất, chỉ từ 1 đường link báo sống VnExpress hay Dân Trí, hệ thống xuất trọn vẹn **đánh giá 1 bài viết theo 7 lớp**: từ dự báo quy mô ở 20 câu đầu, cờ tự nhận ca khó, nhận diện 8 chủ đề, chỉ ra bình luận châm ngòi tới tra ngay lịch sử tác giả ở Tầng 2. Đặc biệt với bài báo tiêu đề trung lập so sánh *VinFast Kinet vs Dat Bike Quantum S1*, bộ tách 2 phe lật rõ mức chia rẽ từ `0.090` lên `0.677` (`46` vs `38` người)."* |
| `6:15–7:10` | **Slide 9**<br>*Quét 10,000 BL* | **Thuyên** | *"Ở ứng dụng thứ hai, thay vì nhét `10,000` bình luận vào một câu hỏi AI gây tràn bộ nhớ, hệ thống tách dự báo sớm ở `20` câu đầu kết hợp lấy mẫu đều theo `10` lát cắt thời gian (`600/9,656` cạnh) chỉ trong **`39.05` giây** (`810 MB` VRAM). Sang V2, bộ quét 10k tốt hơn ở 3 điểm rõ rệt: `Qwen2.5-3B` giảm lật dấu câu chửi thề còn `16.7%`, cầu nối nút xóa chặn `99.8%` rủi ro đảo dấu, và hiệu chỉnh mẫu độc lập giúp không báo vống độ chia rẽ."* |
| `7:10–8:00` | **Slide 10**<br>*Demo Web 3 Tab* | **Kiên** | *"Toàn bộ được đóng gói trong Web Demo 3 Tab chạy cục bộ tại `127.0.0.1:8765`, tách bạch **Tab 1–2 chạy mô hình và dữ liệu thật** với **Tab 3 mô phỏng cơ chế & kiểm định V2**, kèm chế độ chạy hoàn toàn không cần Wi-Fi. Kính mời Thầy và Hội đồng xem Live Demo 2 phút."* |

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
