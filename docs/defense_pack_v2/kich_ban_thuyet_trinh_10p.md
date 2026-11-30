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
| `0:00–0:35` | **Slide 1**<br>*Bìa V2* | **Thuyên** | *"Em chào Thầy Trần Quang Quý và Hội đồng. Nhóm 11 gồm em Vũ Ngọc Anh Thuyên và bạn Vũ Hiếu Kiên xin trình bày đồ án **SBi-FAGAT V2 & Mạng Xã hội Có dấu**: gồm hệ thống dự báo sớm `K=20`, đánh giá 1 bài viết theo 7 lớp, quét siêu chuỗi tới `10,000` bình luận và bản đồ cộng đồng `13,718` người dùng."* |
| `0:35–1:25` | **Slide 2**<br>*Bài toán & IAA* | **Thuyên** | *"Nếu chỉ chép thô 20 bình luận đầu trên Reddit VN để đoán kết cục cả bài, `R²` âm `-3.20`, tương quan chỉ `2.2%`. Nhóm khóa cứng `t <= K`, mở rộng dữ liệu lên `4,564` chuỗi thật (`VN 1,500+200`, `PHEME 2,664+200`), chuyển nối tắt `[deleted]` sang **Neutral Bridge** để chặn `99.8%` rủi ro đảo dấu trên `en_debate`, và chấm mù 2 người độc lập (`Dual-Human IAA`): `30` cây đạt `QWK = 0.7283, r = 0.7645`, `120` cặp đạt `κ = 0.4621` lập trường và `κ = 0.7103` công kích. Mời Kiên nói về kiến trúc V2."* |
| `1:25–2:15` | **Slide 3**<br>*Kiến trúc V2* | **Kiên** | *"Luồng xử lý V2 tách bạch 4 khâu: dữ liệu làm sạch kèm Neutral Bridge $\to$ Model Thầy `Qwen2.5-3B` và **cô lập phân đoạn** (đầu thù địch chỉ đọc riêng bình luận con, không lây chửi bậy từ cha) $\to$ lõi đồ thị `SBi-FAGAT 64D`. Khác với `GCN` cộng toàn dấu dương làm phe `+1` và `-1` triệt tiêu thành `0`, `SBi-FAGAT` tách hai kênh: van có dấu $\gamma_{uv}$ giữ tương phản hai phe, còn van kích thích $\alpha_{\text{exc}}$ gom sức nóng tương tác. Nhóm cũng tách rõ phần kế thừa và phần tự thiết kế."* |
| `2:15–3:10` | **Slide 4**<br>*Model Thầy V2* | **Kiên** | *"Điểm mấu chốt của V2 là nâng cấp Model Thầy. Kiểm toán chỉ ra NLI V1 (`κ=0.100`) và ngay cả fine-tune `mDeBERTa-v3 279M` trên đủ `6,000` cặp sạch vẫn **FAIL** (`κ=0.135, r=-0.033`, lật dấu `6/6` câu ủng hộ có chửi bậy trên Test120 và `6/7` trên All140). Khi chuyển sang **`Qwen2.5-3B` đơn token `[A, B, C]` LoRA**, trên EN RumourEval đã **PASS** (`κ=0.325, F1=0.531, Acc=86.5%`), còn trên VN `6k` tương quan `30` cây nhảy lên **`r=0.3500`** (vượt Frontier Pilot `0.335`), `Test120 κ=0.3640` đạt `78.8%` trần IAA người và lỗi lật dấu giảm còn `1/6` (`16.7%`). Nhóm dừng đúng kỷ luật cổng `0.40`, giữ an toàn adapter `1.91 GB`; việc hòa giải nhãn/chấm toàn tập kèm `PPI++` là bước tiếp theo (`PENDING`)."* |
| `3:10–3:50` | **Slide 5**<br>*Tín hiệu Tầng 1* | **Kiên** | *"Để kiểm chứng lõi GNN, trên bộ đo V1 5 hạt giống, `SBi-FAGAT` vẫn dẫn `3/3` PR-AUC cảnh báo sớm `K=20` (`0.393 / 0.677 / 0.391`) và dẫn Accuracy tin đồn PHEME `63.4%`. Phép thử phản chứng giữ nguyên trọng số làm phân cực giảm tới `-15.8% SD` chứng minh van có dấu hoạt động đúng, đồng thời phép tắt cạnh `w/o Edge (+0.0042)` chỉ thẳng nút thắt nằm ở nhãn NLI V1 — lý giải vì sao nâng cấp ở Slide 4 là quyết định."* |
| `3:50–4:30` | **Slide 6**<br>*Bất định β-NLL* | **Kiên** | *"Sau khi mở khóa sàn phương sai về `[-11, -2]` khớp độ lệch chuẩn thật, cho mô hình **tự từ chối `30%` ca mơ hồ nhất** giúp giảm `-30.8%` sai số quy mô VN (`-26.6%` PHEME) và `-13.5%` sai số chia rẽ VN với độ phủ `89–94%`. Còn ở tin nóng PHEME `K=10`, Spearman `ρ=0.021` bộc lộ rõ giới hạn để giữ người duyệt ca khó. Mời Thuyên trình bày Tầng 2 và 2 ứng dụng thực chiến."* |
| `4:30–5:20` | **Slide 7**<br>*Tầng 2 Macro* | **Thuyên** | *"Ở Tầng 2 trên `13,718` người dùng VN, mạng có `Q_signed=0.1988` ngang ngẫu nhiên (`p=0.333`) và `RWC=-0.0925`, nhưng **Cân bằng yếu Davis đạt `94.05%`**, cho thấy người dùng Việt tranh luận đa phe mở thay vì đóng kén 2 cực như PHEME (`+54.5 pp`). Trên bảng `11` mô hình, **`CausalTGN-Link`** dẫn `3/3` Unseen VN (`0.5884/0.8333/0.5467`), dù trên nhãn V1 còn `0/24` Holm–Bonferroni; tập `en_debate` (`8,153` users) đã sẵn sàng cho chạy lại Tầng 2 V2."* |
| `5:20–6:15` | **Slide 8**<br>*Đánh giá 7 Lớp* | **Thuyên** | *"Ở sản phẩm ứng dụng thứ nhất, từ một đường link báo sống VnExpress hay Dân Trí, hệ thống xuất trọn vẹn **đánh giá 1 bài viết theo 7 lớp**: từ dự báo `K=20`, cờ ca khó $\beta$-NLL, chủ đề kiểu Yin, điểm nóng `Top-|γ|` tới tra lịch sử tác giả Tầng 2. Đặc biệt ở các bài tiêu đề trung lập so sánh 2 sản phẩm như *VinFast Kinet vs Dat Bike Quantum S1*, bộ tách 2 phe lật rõ mức chia rẽ từ `0.090` lên `0.677` (`46` vs `38` người)."* |
| `6:15–7:10` | **Slide 9**<br>*Quét 10,000 BL* | **Thuyên** | *"Ở sản phẩm thứ hai, thay vì nhét `10,000` bình luận vào 1 prompt LLM gây tràn ngữ cảnh, hệ thống tách GNN sớm ở `K=20` kết hợp lấy mẫu phân tầng `10` phân vị (`600/9,656` cạnh) + Bootstrap 95% CI trong **`39.05` giây** (`809.8 MB` VRAM). Sang V2, bộ quét 10k tốt hơn hẳn ở 3 điểm: `Qwen2.5-3B` cắt lỗi lật dấu câu bênh còn `16.7%`, `Neutral Bridge` chặn `99.8%` rủi ro nối tắt sai dấu qua nút `[deleted]`, và `PPI++` hiệu chuẩn lại trung bình siêu chuỗi."* |
| `7:10–8:00` | **Slide 10**<br>*Demo Web 3 Tab* | **Kiên** | *"Toàn bộ được đóng gói trong Web Demo 3 Tab chạy cục bộ ở `127.0.0.1:8765`, tách minh bạch **Tab 1–2 chạy trọng số & dữ liệu thật** và **Tab 3 mô phỏng cơ chế + kiểm định Gate 2 / `PPI++`**, kèm chế độ Offline phòng khi mất Wi-Fi. Kính mời Thầy và Hội đồng xem Live Demo 2 phút."* |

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
