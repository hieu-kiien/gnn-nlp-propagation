# Hồ sơ Phản biện Chuyên sâu (TS. Trần Quang Quý), Phao 20–30s & Kiểm toán Chéo 100%

> **Nguyên tắc trả lời Hội đồng AI:** Trả lời trực tiếp bằng **trực giác cơ chế + 2–3 con số thật**, **không đọc công thức toán** trừ khi thầy yêu cầu bật Slide 11 (Phụ lục A), và **thừa nhận sòng phẳng các kết quả hòa/thua ở V1** — chính sự trung thực đó khóa chặt mọi câu hỏi xoáy về thổi phồng số liệu (*overclaiming*).

---

## Phần 1 — Túi Số liệu Bỏ túi & 10 Phao Đối đáp Nhanh (20–30 giây/câu)

| Nhóm | Con số chuẩn xác (`results/*.json`, Dual-IAA & Kaggle V2) |
| :--- | :--- |
| **Dữ liệu & Chống rò rỉ** | `1,500` VN (`r/vozforums`, `K=20`, `N≥25`, `87,820` nút) + `2,664/6,425` PHEME (`K=10`, `N≥15`) + mở rộng `vn_v2` (`200`) & `en_debate` (`200`, sâu TB `11.02` tầng, `99.82%` cạnh qua `[deleted]` được giải bằng *Neutral Bridge*). Chia `70/15/15` theo `1,496` cụm / `9` sự kiện + `SHA-256` có muối. |
| **Dual-Human IAA** | `pilot_20`: Stance `κ=0.6850`, Hostility `κ=0.4595`; `vi_120`: Stance `κ=0.4621` (quad `0.5583`), Hostility `κ=0.7103` (`94.2%`); `vn_30_trees`: `QWK=0.7283, r=0.7645, ρ=0.7534`, `96.7%` lệch `≤ 1` bậc. |
| **Tầng 1 V1 (5 seeds)** | VN `K=20` cảnh báo sớm dẫn `3/3` PR-AUC & Val-F1 (`0.3928 / 0.6769 / 0.3911`); `VN Cluster` dẫn `#1` GNN (`0.1017`) & `#1` Pearson `r=0.3547`; PHEME tin đồn dẫn `#1` Acc `63.41%` (`+17.0 pp`); $\beta$-NLL từ chối `30%` giảm `-30.8%` MSLE VN & `-13.5%` RMSE chia rẽ VN (`PICP@90% 87.7%–94.4%`). |
| **Tầng 2 (11 mô hình)** | VN (`13,718` users): `Davis 94.05%`, `RWC -0.0925`, `Q_signed 0.1988` vs null `0.1977` (`p=0.333`), đối đầu liên phe `57.0%` vs `37.9%`; PHEME (`36,606` active): `RWC +0.3181`, `+54.5 pp`. `CausalTGN-Link` dẫn `3/3` Unseen VN (`0.5884/0.8333/0.5467`), PR chung `0.8488`, PHEME Macro-F1 `0.6520` (`0/24` Holm–Bonf trên V1). |
| **Model Thầy V2 (Đo thật)** | `mDeBERTa-v3 6k` **FAIL** (`Test120 κ=0.1354, r=-0.0325, flip 6/7=85.7%`); `ViANLI` `κ=-0.0361`. `Qwen2.5-3B LoRA`: EN Test **PASS** (`κ=0.3253, F1=0.5313, Acc=86.45%`); VN 6k đạt **30 cây `r=0.3500`** (vượt cổng `0.25` & Frontier `0.3348`), **`Test120 κ=0.3640`** (`78.8%` trần người `0.4621`, `F1=0.5691`), đảo cực `57.1% → 14.3%` (`1/7`). |
| **7 Lớp & Quét 10k** | Phân tích 1 bài đủ 7 lớp; tách tranh luận so sánh *VinFast vs Dat Bike* `0.0897 → 0.6769`; Mega-Thread `10,000` BL quét `39.05 s` (`600/9,656` cạnh phân tầng 10 phân vị, CI `[0.1349, 0.1493]`). |

1. **"Vì sao SBi-FAGAT thua Ridge / LightGBM trên cây nông và VN Temporal?"** $\to$ Vì ở `K=10..20` cây mới có `11–21` nút, thống kê bảng chứa sẵn phần lớn tín hiệu tuyến tính nên `Ridge` phạt L2 chống *overfitting* tốt khi từ vựng trôi theo thời gian (`0.3051` vs `0.2079`). GNN tạo giá trị ở các tác vụ phi tuyến phụ thuộc cấu trúc: `3/3` PR-AUC cảnh báo sớm, `63.41%` tin đồn PHEME, `#1` Pearson `r=0.3547` khi khóa cụm ngữ nghĩa, và biên giải thích cạnh `Top-|γ|`.
2. **"Vì sao `w/o Edge Signals` lại nhỉnh hơn `Full` ở V1 (`0.0763` vs `0.0721`)?"** $\to$ Phép thử phản chứng giữ nguyên trọng số làm phân cực giảm đơn điệu `-15.8% SD` chứng minh van có dấu **có hoạt động**; `Full` thua nhẹ vì nhãn cạnh NLI V1 quá bẩn (`κ=0.10`, `62.97%` cạnh công kích bị lật dấu). Tắt đầu vào nhiễu giúp V1 tăng nhẹ — và là lý do trực tiếp chuyển sang `Qwen2.5-3B` LoRA ở V2.
3. **"Tầng 1 và Tầng 2 có nối thật với nhau không?"** $\to$ Có ở 2 mức: thực nghiệm V1 ghép `Tier2Prior` (chỉ lấy tương tác `t < t_post` tránh rò rỉ) giúp $R^2_{\text{polar}}$ PHEME tăng `+29.6%` (`0.0826 → 0.1070`); trên Demo Web, bấm 1 nút từ bài viết Tab 1 chuyển thẳng danh sách tác giả sang bản đồ Tầng 2.
4. **"Vì sao `Q_signed` VN (`0.1988`) ngang ngẫu nhiên và `RWC` lại âm (`-0.0925`)?"** $\to$ Vì cộng đồng `r/vozforums` giao thoa đa phe chứ không đóng kén 2 phòng vang: số cạnh dương nội WCC (`5,925`) nhỏ hơn số đỉnh (`10,475`), code bật cờ fallback duyệt toàn đồ thị (`rwc_used_all_adj_fallback = true`), và do `57.0%` tương tác là phản đối chéo phe nên bước đi ngẫu nhiên nhảy liên tục qua lại khiến `RWC` âm, đồng thời `Davis Weak Balance` đạt `94.05%` (`68.7%` tam giác `(-,-,-)`).
5. **"Nếu `ViSoBERT` bắt công kích đạt `AUC 0.9841`, sao lại tắt nhãn công kích thô trên Demo?"** $\to$ Vì `precision` thực tế trên 120 cặp là `21.3%` (`47/120` bị gắn cờ trong khi chỉ `10/120` thật sự thô tục) và `57.1%` câu ủng hộ có chửi bên thứ 3 bị NLI V1 đảo dấu, nên tắt mặc định để tránh gán oan.
6. **"Chiều tensor bên trong đi thế nào từ chữ ra GNN?"** $\to$ `JSONL → nodes/edges.parquet → nlp_features.pt` (`SpanPool 768D` + `10D` cấu trúc nút + `8D` nhịp bùng nổ cây + cạnh `2D [s_uv, h_uv]`) $\to$ `TwoStreamNodeStem` chiếu về `hidden_dim = 64` (`137,086` tham số).
7. **"Phân định phần kế thừa vs phần Nhóm 11 tự thiết kế?"** $\to$ Kế thừa backbone `ViSoBERT`, `Twitter-RoBERTa`, `mDeBERTa`, `Qwen2.5` + `LoRA` + nguyên lý truyền 2 chiều `Bi-GCN`/`Dir-GNN` + cổng tần số `FAGCN` + $\beta$-NLL + `PPI++`. Tự thiết kế: *Ancestor-Conditioned SpanPool*, cô lập phân đoạn thù địch 2D, kiến trúc hai kênh tách lập trường–kích thích `StanceGuidedFAConv`, *Camp Dipole + Persistence-Residual*, *Neutral Bridge* cho `[deleted]`, mở khóa `polar_logvar` xuống `-11.0`, bộ tách tranh luận so sánh 2 thực thể, và quy trình *Go/No-Go + PPI++* nối 2 tầng.
8. **"Quét 1 bài viết 10,000 bình luận hoạt động ra sao mà chỉ mất `39` giây?"** $\to$ Không nhét 10k bình luận vào một prompt LLM (`O(N)` tràn ngữ cảnh). GNN giữ dự báo sớm tại `K=20`, cây dùng *Path Contraction*, còn quét phân tầng chọn đều 10 phân vị thời gian (`600/9,656` cạnh) + Bootstrap 95% CI (`[0.1349, 0.1493]`). Ở V2, thay bộ chấm cạnh sang `Qwen2.5-3B` + `Neutral Bridge` + `PPI++` giúp kết quả quét 10k vừa nhanh vừa sạch dấu.
9. **"Tại sao bỏ `Path Contraction` thuần trên `[deleted]` sang `Neutral Bridge`?"** $\to$ Kiểm toán trên `en_debate` thấy `99.82%` (`555/556`) cạnh nối tắt đi qua nút `[deleted]` mất văn bản; nối thẳng cháu phản bác bố đã xóa lên ông nội (cùng phe với cháu) sẽ gây đảo dấu giả. Giữ `[deleted]` làm nút cầu nối trung tính bảo toàn mạch cây mà không bịa dấu.
10. **"Tại sao cấm dùng kết quả PPI pilot `-13.4% / -16.3%`?"** $\to$ Vì pilot dùng trùng `140 = 140` cặp cho cả tập vàng lẫn tập unlabeled, vi phạm giả định độc lập của định lý Angelopoulos (2023). Nhóm cấm tuyệt đối và chỉ áp dụng `PPI++` trên tập Test unlabeled độc lập (`11,974` cặp / `195` cây).

---

## Phần 2 — 24 Câu hỏi Phản biện Chuyên sâu (Chuyên đề 1–5)

### Chuyên đề 1: GNN & Kiến trúc (Câu 1–5)
- **Câu 1 (Hai kênh $\gamma_{uv}$ và $\alpha_{uv}^{\text{exc}}$ vs GAT/FAGCN):** `GAT` dùng `softmax ≥ 0` làm trơn đặc trưng 2 phe; `FAGCN` dùng 1 vô hướng có dấu nên cạnh chửi nhau làm triệt tiêu tín hiệu khuấy động tăng quy mô `y_size`. Tách `64D` thành 2 kênh độc lập giữ đúng vật lý 2 nhiệm vụ mà không tăng chiều ẩn (`w/o Burst Stats` giảm `VN R²_size 0.2849 → 0.2166`; `w/o Dir-GNN` giảm `R²_polar 0.0721 → 0.0526`).
- **Câu 2 (`Ridge`/`LightGBM`/`FriedkinJohnsen` thắng ở vài bảng):** Đúng thực tế cây nông `K=20` nhiều feature bảng + nhiễu nhãn V1. Nhưng GNN dẫn `3/3` cảnh báo sớm `PR-AUC`, `#1` tin đồn PHEME `63.41%`, `#1` Pearson `0.3547` trên `VN 39-Cluster`, cung cấp cạnh kích hoạt `Top-|γ|` và bất định $\beta$-NLL.
- **Câu 3 (`w/o Edge` thắng `Full` trên V1):** Phản chứng giữ nguyên trọng số giảm `-14.37%` đến `-15.77% SD` chứng minh cơ chế hoạt động; `w/o Edge` thắng do `62.97%` cạnh công kích V1 bị lật dấu.
- **Câu 4 (`CausalTGN-Link` `0/24` Holm–Bonferroni trên V1):** Do `~80%` cạnh VN V1 mang dấu âm gây phương sai seed lớn ở nhóm GNN; ưu thế thực của `CausalTGN-Link` nằm ở độ ổn định Unseen-User (`std ±0.0118` vs `±0.1037` của `SBiFAGAT-Link`) nhờ suy giảm thời gian $\exp(-\Delta t/\tau)$ + Bayesian Pair-Prior.
- **Câu 5 (`UserNodeStem dropout = 0.25` vs `0.10`):** Minh bạch trong báo cáo (`signed_gnns.py:972`): người dùng mới không có cạnh lịch sử nên `UserNodeStem` nhận toàn bộ vector văn bản `768D`, cần `dropout=0.25` chống học vẹt Train. Cần chạy đối chứng `0.25` đồng đều khi tái lập V2.

### Chuyên đề 2: NLP & Model Thầy V1 → V2 (Câu 6–10)
- **Câu 6 (`ViSoBERT` vs `PhoBERT`):** `PhoBERT` cần tách từ tiếng Việt chuẩn trên báo chí; `ViSoBERT` tiền huấn luyện trực tiếp trên mạng xã hội Việt bằng subword XLM-R nên chịu tốt teencode/từ lóng `r/vozforums` (`UIT-ViHSD Val F1 = 0.7297`).
- **Câu 7 (`mDeBERTa-v3 279M` train đủ `6,000` cặp sạch vẫn FAIL):** Encoder `279M` học *shortcut* thấy từ thô tục/phủ định là đoán Phản đối, không phân giải được đối tượng thứ ba trong câu mỉa mai $\to$ `Test120 κ=0.1354`, `30-tree r=-0.0325`, đảo cực tăng lên `6/7 = 85.7%`.
- **Câu 8 (`ViANLI + ViFactCheck` bị negative transfer `κ=-0.0361`):** NLI kiểm chứng tin tức đòi hỏi kéo theo logic sự kiện khách quan; bình luận diễn đàn đa phần cảm thán/bổ sung nên bị quy thành "mâu thuẫn" (`116/140` rơi vào *oppose*).
- **Câu 9 (Chưng cất nhỏ `1k–3k` sụp trên Test `κ=0.10–0.17`):** Dung lượng mạng `110M–279M` học thuộc từ khóa chủ đề Train trên `1k–3k` mẫu thay vì quy tắc tách đối tượng đích khi sang chủ đề Test mới.
- **Câu 10 (`Qwen2.5-3B` LoRA đơn token `[A, B, C]` + vì sao dừng ở `Test120 κ=0.3640`):** Đọc logits 3 token `[A, B, C]` trong 1 lượt forward vừa loại 100% lỗi JSON/text vừa cho điểm liên tục `s_uv ∈ [-1, 1]`. Trên EN RumourEval **PASS** (`κ=0.3253, F1=0.5313, Acc=86.45%`); trên VN `6k`, **30 cây đạt `r=0.3500`** (vượt cổng `0.25` & hơn Frontier `0.3348`), đảo cực giảm `57.1% → 14.3%`, còn `Test120 κ=0.3640` bằng **78.8%** trần đồng thuận giữa 2 người thật (`0.4621`). Nhóm giữ kỷ luật dừng đúng cổng `0.40`, bảo toàn `1.91 GB` adapter thay vì tự nới ngưỡng.

### Chuyên đề 3: Dữ liệu, Chống Rò rỉ & Kiểm định (Câu 11–16)
- **Câu 11 (`99.96% r/vozforums` thiên lệch miền):** Thừa nhận thẳng; tự gắn cảnh báo **`Ngoài miền học`** trên Demo Web khi dán báo chính thống, đồng thời thu thập `vn_v2` và đối chứng `PHEME`/`en_debate`.
- **Câu 12 (Ngưỡng `K=20, N≥25` VN vs `K=10, N≥15` PHEME):** Theo phân phối thật: VN có trung vị 44 BL (sống 95.22h) giữ 100% chuỗi; PHEME thô trung vị 11 BL (sống 2.53h), nếu ép `N≥25` sẽ mất gần 80% dữ liệu sự kiện.
- **Câu 13 (`Path Contraction` → `Neutral Bridge`):** Trên `en_debate`, `555/556` (`99.82%`) cạnh nối tắt đi qua nút `[deleted]`; nối cháu thẳng lên ông gây đảo dấu khi cháu phản đối bố đã xóa.
- **Câu 14 (`Dual-Human IAA κ=0.4621` trên 120 cặp):** Bình luận ngắn mơ hồ trên VOZ khiến chuẩn 3 lớp của 2 người ở mức Moderate (`0.4621` / quad `0.5583`), trong khi thù địch đạt `κ=0.7103` (`94.2%`) và cấp cây `30` chuỗi đạt `QWK=0.7283, r=0.7645`. Dù vậy khoảng cách tới máy V1 (`0.1000` / `0.0284`) vẫn rất lớn, và bất đồng cần hòa giải (`--strict-adjudication`).
- **Câu 15 (Căn cứ của `[MỤC TIÊU V2]`):** Neo vào `Val κ=0.5440`, `30-tree r=0.3500` của `Qwen3B 6k`, `Frontier Pilot κ=0.5627` (`0%` flip), và `EN Qwen3B PASS`.
- **Câu 16 (Cấm số pilot PPI `-13.4% / -16.3%`):** Mẫu trùng `140 = 140`; V2 chỉ dùng `11,974` cặp / `195` cây Test độc lập.

### Chuyên đề 4: Bất định $\beta$-NLL, Tầng 2 & Bài báo So sánh (Câu 17–20)
- **Câu 17 (Mở khóa `polar_logvar` xuống `-11.0` & `R²` toàn tập giảm nhẹ):** Std thật của `y_polar` là `~0.04` (`ln(0.04²) ≈ -6.4`), sàn cũ `-6.0` làm bão hòa $\hat{\sigma}$. Mở khóa giúp phát hiện 30% ca khó để giảm `-13.5%` RMSE chia rẽ VN (`PICP@90% 87.7%`) và `-30.8%` MSLE quy mô VN.
- **Câu 18 (`VN RWC = -0.0925` & `Q_signed = 0.1988`):** Bác bỏ định kiến "mạng nào cũng là phòng vang 2 cực": VOZ tranh luận chéo phe đa cực (`Davis 94.05%`, `68.7%` tam giác `(-,-,-)`).
- **Câu 19 (`PHEME Spearman ρ=0.021` nhưng RMSE giảm `-14.3%`):** 70% ca giữa trên `K=10` bị phẳng do tin nóng biến động sau `t=10`, còn top 30% ca bất định vẫn bắt trúng các ngoại lai sai số bình phương lớn (đuôi nặng).
- **Câu 20 (`Ridge` nhỉnh `ROC-AUC` ở `Large/Viral` nhưng `SBi-FAGAT` thắng `3/3 PR-AUC`):** Lớp Viral `≥100` chỉ chiếm `8.44%` (`19/225`), `PR-AUC` & `Val-F1` đo sát chất lượng cảnh báo dương tính thực tế hơn `ROC-AUC`.

### Chuyên đề 5: Hệ thống Demo Web 3 Tab, 7 Lớp Bài viết & Bảo mật (Câu 21–24)
- **Câu 21 (Tách `AI thật` vs `Mô phỏng V2`):** Tab 1 nạp checkpoint thật + 10 bài Test VN / báo sống; Tab 2 đọc JSON Tầng 2 thật + cầu nối tác giả; Tab 3 ghi rõ *Trực quan cơ chế & Mô phỏng V2* (so sánh GCN vs SBi-FAGAT trên cây 5 nút và `ppi_mean_ci` trên 2 dòng RNG độc lập).
- **Câu 22 (Case Study VnExpress *VinFast vs Dat Bike* `0.0897 → 0.6769`):** Không nằm trong 1,500 chuỗi benchmark; chỉ là bộ tách tranh luận so sánh ở lớp ứng dụng bài đơn.
- **Câu 23 (Offline-first khi mất Internet):** Toàn bộ 10 bài Test thật, preset `Mẫu 42 BL (AI)`, Tab 2 (`13.7K` users, 11 mô hình) và Tab 3 chạy 100% cục bộ không CDN.
- **Câu 24 (SSRF/CSRF & `predict_live_thread.py`):** Lắng nghe loopback, header `CSP`/`X-Frame-Options`, whitelist domain + chặn IP nội bộ, `HTTP 422` cho trang cần dán tay, khóa chạy live nếu thiếu checkpoint trừ khi truyền `--allow-untrained`.

---

## Phần 3 — Chuyên đề 6: Kiểm toán Chéo 100% (`KHỚP 100%`)

| Chỉ số / Hạng mục | `results/*.json` & Kaggle Logs | Báo cáo SIC V2 (`Report_V2.pdf`) | Slide `10+4` (`build_defense_deck_v2.py`) | Web Demo (`demo_web_app.py` / `app.js`) | Khớp |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **VN Reddit & `vn_v2`** | `1,500` (`87,820`), `200` (`11,522`) | `1,500`, `200` (`vn_v2`) | `1,500 + 200` | `13,718` users Tab 2 | **100%** |
| **PHEME & `en_debate`** | `2,664` (`101,342`), `200` (`22,979`) | `2,664`, `200` (`en_debate`, sâu `11.02`) | `2,664 + 200` (`11.0` tầng) | `36,606 / 50,062` users | **100%** |
| **Cảnh báo sớm `K=20` PR-AUC** | `0.3928 / 0.6769 / 0.3911` | `0.3928 / 0.6769 / 0.3911` | `0.393 / 0.677 / 0.391` | Chạy checkpoint thật | **100%** |
| **$\beta$-NLL giảm MSLE / RMSE** | `-30.84%` / `-13.5%` VN | `-30.8%` / `-13.5%` | `-30.8%` / `-13.5%` | Nạp `best_sbifagat_vn_unc.pt` | **100%** |
| **Tầng 2 11 mô hình (`CausalTGN-Link`)** | Unseen `0.5884/0.8333/0.5467` | Bảng 3.9 đủ 11 mô hình + caveat | Slide 8 + Phụ lục B | Đọc `_tgn_v1.json` đủ 11 | **100%** |
| **Dual-Human IAA** | `QWK 0.7283 (r=0.7645)`, `κ 0.4621` | Bảng 3.10 + Ch. 5 | Slide 2 + Phụ lục C | Tab 3 bảng tổng kết | **100%** |
| **EN & VN `Qwen2.5-3B` vs `mDeBERTa 6k`** | EN `0.3253 PASS`; VN `r=0.3500`, `κ=0.3640`; 6k `0.1354 FAIL` | Mục 3.3.7 + Bảng 3.12 + Hình 3.9 | Slide 9 + Phụ lục C | `demo_web_app.py` + `app.js` Tab 3 | **100%** |
| **5 Điều cấm** (`-13.4%/-16.3%`, `IAA = --`, `0.4280/0.8232`, VRAM headline, ảnh trên slide) | — | **0 vi phạm** *(ảnh nhóm chỉ ở Ch. 5)* | **0 vi phạm** *(0 ảnh trên slide)* | **0 vi phạm** | **SẠCH** |

---

## Phần 4 — Chuyên đề 7: Kịch bản Truy kích Liên hoàn 3 Vòng (*"Tại sao?"* bậc 2 & bậc 3)

### Vòng 1 — Truy kích tiến độ Model Thầy V2 & Cổng Go/No-Go
1. **Thầy hỏi:** *"VN `Qwen2.5-3B` đạt `Test120 κ = 0.3640` thấp hơn cổng `0.40` nên Kaggle dừng chưa chấm lại toàn tập. Vậy phần đóng góp V2 của các em có bị treo giữa chừng không?"*
   - **Đáp:** *"Thưa Thầy, nhóm đánh giá bằng hai tiêu chí rõ ràng: ở cấp độ từng câu đơn `120` cặp VOZ rất mơ hồ (2 người thật chấm mù chỉ đồng thuận `κ = 0.4621`), `Qwen3B` đã đạt **78.8%** trần con người (`0.3640`) và giảm lỗi đảo cực từ `57.1%` xuống `14.3%`; còn ở thước đo **cấp cây `30` chuỗi Test (`1,895` cạnh)** — đúng đầu vào quyết định nhãn $y_{\text{polar}}$ của Tầng 1 — mô hình đạt **`r = 0.3500`**, vượt cổng `0.25` và vượt cả Frontier Pro Pilot (`0.3348`). Nhóm vẫn giữ nguyên cổng tự đặt `0.40` để không nới luật giữa chừng, lưu an toàn adapter `1.91 GB`, và báo cáo tách bạch hai phần trước Hội đồng."*
2. **Thầy truy tiếp:** *"Val `κ = 0.5440` mà Test tụt xuống `0.3640`, có phải mô hình học vẹt tập Validation không?"*
   - **Đáp:** *"Dạ có khoảng cách miền giữa tập Val và tập Test `vi_120` chủ yếu do hai yếu tố: `Test120` là tập kiểm toán được lấy mẫu phân tầng ép độ khó cao (tỷ lệ câu công kích bên thứ ba và mỉa mai dày hơn phân phối tự nhiên), và thứ hai là `vi_120` vẫn còn các ca hai người chấm bất đồng cần hòa giải trước khi đo lại."*
3. **Thầy chốt:** *"Thế tại sao dùng `3B` mà không chạy luôn `7B` hoặc `14B`?"*
   - **Đáp:** *"Dạ vì kiểm định đối chứng trên EN RumourEval (`1,675` cặp), `Qwen2.5-3B` đã đủ vượt cổng `κ = 0.3253, F1 = 0.5313`, đồng thời trên VN `3B` đã giải quyết dứt điểm lỗi của encoder `279M` (`0.1354 → 0.3640`; 30 cây `-0.0325 → 0.3500`) trong thời gian huấn luyện hợp lý. Lên `7B` QLoRA là phương án bước 2 để nốt khoảng `+0.036` còn thiếu."*

### Vòng 2 — Truy kích Kiến trúc GNN vs `Ridge` & Ablation
1. **Thầy hỏi:** *"Nếu cây `K=20` nông đến mức `Ridge` thắng ở Temporal và `w/o Edge` thắng nhẹ ở V1, lý do gì Hội đồng phải chấm điểm cao cho `SBi-FAGAT`?"*
   - **Đáp:** *"Dạ vì `Ridge` chỉ thắng khi cây thưa và nhãn cạnh còn nhiễu ở bài toán hồi quy điểm; ở bài toán **ứng dụng thực tế mất cân bằng** như cảnh báo sớm bùng nổ (`8.44%` Viral) `SBi-FAGAT` dẫn `3/3 PR-AUC`, dẫn `#1` tin đồn `PHEME` (`63.41%`), dẫn `#1` `r=0.3547` khi khóa rò rỉ cụm, và cho phép **truy vết nút kích hoạt `Top-|γ|`** + **bất định $\beta$-NLL** mà hồi quy tuyến tính không làm được."*
2. **Thầy truy tiếp:** *"Làm sao chứng minh cổng van có dấu $\gamma_{uv}$ không chỉ là lớp Linear vô thưởng vô phạt?"*
   - **Đáp:** *"Bằng phép thử phản chứng giữ nguyên trọng số mô hình: chỉ đổi đầu vào $s_{uv} \to 0$ trên nhóm cạnh phản đối, điểm $\hat{y}_{\text{polar}}$ giảm đơn điệu `-3.79%` đến `-15.77% SD`, chứng tỏ mạng học đúng quan hệ nhân quả từ dấu lập trường của cạnh."*
3. **Thầy chốt:** *"Tại sao chỉ dùng 2 lớp GNN (`L=2`) mà không xếp 4–6 lớp?"*
   - **Đáp:** *"Vì ở `K=20` cây thảo luận Reddit VN có độ sâu trung bình chỉ 2–4 tầng; `L=2` xuôi–ngược kết hợp BFS `Camp Dipole` đã phủ trọn đường kính cây sớm mà không làm lặp thông tin hoặc quá khớp."*

### Vòng 3 — Truy kích Đánh giá 1 Bài 7 Lớp, Quét 10k & Tầng 2
1. **Thầy hỏi:** *"Tính năng quét `10,000` bình luận nói V2 sẽ làm tốt hơn V1 — cụ thể hơn ở chỗ nào chứ không chỉ là lời hứa?"*
   - **Đáp:** *"Ba điểm cụ thể đã có chứng cứ đo sẵn: (1) Ở V1, khi lấy mẫu phân tầng `600/9,656` cạnh, `57.1%` câu bênh có văng tục bị chấm nhầm thành phản đối làm lệch tâm phe; thay bằng `Qwen2.5-3B` cắt tỷ lệ này xuống `14.3%`. (2) Cây sâu 10k bình luận có nhiều nút `[deleted]`; *Neutral Bridge* chặn rủi ro `99.8%` nối tắt sai dấu. (3) `PPI++` hiệu chuẩn lại trung bình 10k cạnh máy bằng mẫu vàng độc lập."*
2. **Thầy truy tiếp:** *"Tầng 2 `CausalTGN-Link` có `0/24` vượt Holm–Bonferroni và dùng `dropout 0.25` riêng. Có nên rút lại khẳng định thắng ở Tầng 2 không?"*
   - **Đáp:** *"Dạ nhóm đã rút mọi khẳng định thắng tuyệt đối trong báo cáo và slide: ghi rõ `CausalTGN-Link` chỉ dẫn điểm thô và ổn định seed ở `Unseen-User` (`0.5884 / 0.8333 / 0.5467`), đồng thời ghi rõ chưa đạt ý nghĩa thống kê trên nhãn V1 (`p_adj=1.00`) và cần chuẩn hóa `dropout=0.25` đồng đều khi chạy lại trên nhãn sạch V2."*
3. **Thầy chốt:** *"Nếu mang hệ thống này quét bình luận Facebook hoặc TikTok thực tế ngoài phòng thí nghiệm, điểm gãy đầu tiên nằm ở đâu?"*
   - **Đáp:** *"Điểm gãy đầu tiên là thu thập cây trả lời nhiều cấp bị chặn tường đăng nhập (nên Web Demo chủ động trả `HTTP 422` mở khung dán tay thay vì cào chui) và sự dịch chuyển văn phong từ `r/vozforums` sang bình luận ngắn TikTok (`1–3` từ kèm sticker), đòi hỏi bổ sung mẫu huấn luyện ngoài VOZ."*

---

### 5 Nguyên tắc Vàng khi trả lời TS. Trần Quang Quý
1. **Mở đầu bằng đáp án trực tiếp trong 1 câu**, sau đó mới đưa 2 con số chứng minh.
2. **Chạm vào bất kỳ chỗ yếu nào thầy soi** (`w/o Edge`, `Ridge`, `dropout 0.25`, `Test120 κ=0.3640`, `0/24 Holm–Bonf`): **gật đầu xác nhận ngay + giải thích cơ chế + trỏ biện pháp kiểm soát V2**.
3. **Không bao giờ lộn ranh giới `[Đã đo thật]` sang `[Mục tiêu V2]`** khi bị hỏi dồn.
4. **Không đọc phương trình bằng miệng** nếu thầy chưa bật sang Slide 11 (Phụ lục A).
5. **Chủ động mời thầy bấm Demo Web** vào đúng chỗ minh chứng câu trả lời (vd: câu hỏi ca khó $\to$ mở `vn_1nkddei`; câu hỏi so sánh 2 thực thể $\to$ mở VnExpress *VinFast vs Dat Bike*; câu hỏi Tầng 2 $\to$ mở Tab 2).
