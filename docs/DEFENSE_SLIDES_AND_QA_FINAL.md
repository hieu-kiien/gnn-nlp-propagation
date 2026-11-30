# Bộ Slide Bảo Vệ & Hỏi-Đáp Hội Đồng Chuẩn Xác (SIC-AI-N05 — Nhóm 11)

> **Lưu ý R4 cực kỳ quan trọng:** Bộ tài liệu cũ tại `archive/docs_v1/reports/slide_outline_va_hoi_dap_bao_ve.md` là bản **trước chuẩn hóa** (còn nhiều số cũ mâu thuẫn với `Group11_SIC_AI_N05.pdf`, ví dụ `Q_signed = 0.8232`, `6` mô hình Tầng 2, thiếu $\beta$-NLL/Zero-Shot Topic/Router, và sai dấu tên thành viên). **Tuyệt đối chỉ sử dụng tài liệu này cho buổi bảo vệ**, mọi số liệu dưới đây được kiểm chứng khớp từng chữ số với `Group11_SIC_AI_N05.pdf` và `results/*.json`.
>
> Các ô **`[V2 UPDATE SLOT]`** là chỗ để bạn điền nhanh kết quả mới nhất sau khi chạy xong **Kaggle V2 + chấm IAA 2 người độc lập**.

---

## Thông tin Trang Bìa Chuẩn

- **Đề tài:** *Graph Neural Networks and Natural Language Processing for Modeling Opinion Polarization and Information Propagation on Social Media* (Mạng nơ-ron đồ thị và xử lý ngôn ngữ tự nhiên trong mô hình hóa sự phân cực quan điểm và lan truyền thông tin trên mạng xã hội)
- **Lớp:** `SIC-AI-N05` | **Giảng viên hướng dẫn:** `TS. Trần Quang Quý` | **Nhóm:** `Group 11`
- **Thành viên đồng nghiên cứu (Equal Co-Researchers):**
  - **Vũ Hiếu Kiên** (`DTC245200244`)
  - **Vũ Ngọc Anh Thuyên** (`DTC245200428`) *(lưu ý: `Anh`, không dấu sắc)*

---

## Phần I: Cấu Trúc 14 Slide Trình Bày (Thời lượng ~10–12 phút)

### Slide 1 — Trang Bìa & Tổng Quan Hai Tầng
- Tên đề tài, Nhóm 11 (`Vũ Hiếu Kiên` & `Vũ Ngọc Anh Thuyên`), `SIC-AI-N05`, `TS. Trần Quang Quý`.
- **1 câu chốt giá trị cốt lõi:** Hệ thống hợp nhất **2 tầng đồ thị có dấu + NLP tách rời ngoại tuyến** (`SBi-FAGAT`) dự đoán sớm quy mô & phân cực lan truyền tại $K=10\text{--}20$ bình luận đầu, kèm ước lượng bất định $\beta$-NLL, phân tích mạng người dùng vĩ mô xuyên chủ đề và Demo Web cục bộ chạy được trên GPU 6 GB.

### Slide 2 — Bài Toán, 3 Khoảng Trống Nghiên Cứu & 5 Luật Thép
- **3 khoảng trống thực tế:**
  1. Cây thảo luận sớm ($K=10\text{--}20$) rất thưa ($\le 21$ nút, 0 chu trình $\Rightarrow$ RWC/$Q_{\text{signed}}$ đơn lẻ vô hiệu) và mang tính **dị đồng** (*heterophily* — GNN thông thấp chuẩn làm nhòe ranh giới hai phe).
  2. Nhiễu nhãn bạc & lây nhiễm độc hại: Nối trực tiếp chuỗi `(root, parent, reply)` làm bình luận chửi bên thứ 3 hoặc parent độc hại làm méo nhãn reply lành tính.
  3. Thiếu đánh giá chống rò rỉ trên các mô hình nền bảng (`Ridge`, `LightGBM`), thiếu từ chối có kiểm soát (*selective abstention*).
- **5 Luật Thép dự án:** (1) Không dữ liệu giả trong báo cáo; (2) Zero Data Leakage (chia theo chủ đề/thời gian/LOO, cắt $t \le t_K$, $y_{\text{polar}}$ tính strictly `future_only` $t > t_K$); (3) 100% trích dẫn xác minh DOI/arXiv thật (`32` tài liệu); (4) Tối ưu GPU 16GB/6GB bằng tách `.pt` + FP16 + 5 seeds `[42, 100, 2024, 777, 999]`; (5) Test-gated delivery (`394–397` test ở bản nộp; hiện `377` test offline trên nhánh V2).

### Slide 3 — Kiến Trúc Tổng Thể SBi-FAGAT 2 Tầng *(Chèn Hình 2.1 từ PDF)*
- **Offline NLP Bank:** Dual-Teacher (`mDeBERTa-v3-xnli` NLI lập trường đối xứng + `ViSoBERT` fine-tuned `UIT-ViHSD` Val Macro-F1 `0.7297` / `twitter-roberta-base-offensive`) $\to$ chưng cất về `DualHeadCrossEncoder` cô lập phân đoạn (`h_reply` tách riêng cho đầu hostility) + *Ancestor-Conditioned SpanPool* (`768-D`) + `struct_x` (`10-D`) + `cascade_stats` (`8-D`).
- **Tầng 1 (`SBi-FAGAT`, `hidden_dim = 64`):** `TwoStreamNodeStem` (`48 + 16`) $\to$ `StanceGuidedFAConv` 2 kênh ($\gamma_{uv} \in (-1,1)$, $\alpha_{\text{exc}} \in (0,1)$) + truyền tin 2 chiều TD/BU (Dir-GNN) $\to$ Camp Dipole Readout + Persistence-Residual Anchor + $\beta$-NLL.
- **Tầng 2 (`G_macro`):** Đồ thị tương tác người dùng xuyên chủ đề $\to$ Phân hoạch phổ 2 phe, Gómez $Q_{\text{signed}}$ + null-graph 20 hoán vị, Heider/Davis Balance, RWC, và dự báo liên kết theo thời gian (`SBiFAGAT-Link` & `CausalTGN-Link`).

### Slide 4 — Dữ Liệu Thật Song Ngữ, Bảo Mật & Path Contraction
- **Bảng EDA chính xác (Bảng 3.1 PDF):**
  - **VN Reddit (Arctic Shift, `99.96%` `r/vozforums`):** `1,500` cây ($K=20, N_{\text{reply}} \ge 25$), `87,820` nút, `86,320` cạnh, chia `1,050 / 225 / 225` (`1,496` cụm 30-ngày TF-IDF), thời gian sống trung vị **`95.22 h`**, $y_{\text{polar}} = 0.0982 \pm 0.0396$, Early-K Persistence $r = 0.0217$.
  - **PHEME Tier 2A:** `6,425` thô $\to$ **`2,664`** cây đủ điều kiện ($K=10, N_{\text{reply}} \ge 15$, `9` sự kiện tin tức), `101,342` nút, `94,917` cạnh, chia **`1,786 / 544 / 334`**, trung vị **`5.09 h`** (thô `2.53 h`), $y_{\text{polar}} = 0.0719 \pm 0.0464$, Early-K Persistence $r = 0.3310$.
- **Bảo mật & Tiền xử lý:** Băm tác giả `SHA-256` kèm muối (`SBIF_HASH_SALT`), che PII (SĐT, tài khoản, CCCD), Two-Pass Path Contraction bảo toàn cây qua nút bị xóa (`0.9922` Jaccard trên tập sau crawl; cứu nhánh sâu trên live Reddit/báo chí).

### Slide 5 — Chống Rò Rỉ 5 Giao Thức Chia Tập & Giả Định Công Bằng
- **5 giao thức độc lập:** VN Canonical (`70/15/15`), VN Temporal Holdout, VN Embedding-Cluster (`K-Means k=39` trên vector ViSoBERT 768-D), PHEME Inductive (9 sự kiện tách biệt), PHEME 5-Fold Leave-One-Event-Out (`edge_source="teacher"`).
- **Công bằng tuyệt đối:** `Ridge` và `LightGBM` không dùng `tier2_user_prior`; `SBiFAGAT + Tier2Prior` tách riêng thành dòng riêng (và nêu rõ caveat lịch sử xuyên tập trước `t_root` trên Test).

### Slide 6 — Kết Quả Tầng 1: 17 Mô Hình × 5 Seeds & Phân Tích 4 Chế Độ *(Không Tô Hồng)*
- **VN Canonical (Bảng 3.2):** `SBiFAGAT` đạt `R2_size = 0.3090`, `R2_polar = 0.0761` (`r = 0.2924`) — vượt `Ridge` ở phân cực (`0.0560`, $p = 0.0017$, nhưng bootstrap $p_{\text{adj}} = 1.00$), sát `FriedkinJohnsen` (`0.0825`) và sát `Ridge` ở quy mô (`0.3115`).
- **VN Embedding-Cluster (Bảng 3.4):** `SBiFAGAT` dẫn đầu toàn bộ GNN ở phân cực (`R2_polar = 0.1017`), sau `LightGBM` (`0.1086`).
- **VN Temporal Holdout (Bảng 3.4):** `Ridge` dẫn đầu (`0.3051 / 0.1112`), GNN tụt (`SBiFAGAT 0.2079 / 0.0595`) do trôi từ vựng thời gian.
- **PHEME Inductive (Bảng 3.3):** **`SBiFAGAT` đứng #1 Rumor Accuracy (`0.6341 ± 0.0461`, `+17.0 pp` trên majority `0.4641`, thắng `Ridge 0.5629` & `LightGBM 0.5778`)** — dù `Ridge/LightGBM` giữ Macro-F1 (`0.4148 / 0.3912` vs `0.3405`) và $R^2_{\text{polar}}$ (`0.1599`) cao hơn.
- **Cầu nối Tầng 2 (`+Tier2Prior`):** Nâng $R^2_{\text{polar}}$ trên PHEME Inductive thêm **`+29.6%` tương đối** (`0.0826 → 0.1070`, RMSE `0.0465`) và dẫn đầu nhóm neural ở PHEME LOO Accuracy (`0.6090`).
- `[V2 UPDATE SLOT]`: *(Điền kết quả Tầng 1 trên `vn_v2` / `pheme_v2` sau khi có nhãn QLoRA / RoBERTa-large sạch + `SBiFAGAT (hidden_dim=64, att_init=0.2)` + symmetric Ridge tabular anchor.)*

### Slide 7 — Giải Thích Cơ Chế: UMAP, Trigger Heatmap & Đường Cong $K$ *(Chèn Hình 3.1, 3.2, 3.4)*
- UMAP cho thấy `SBi-FAGAT` tách hai phe ủng hộ / phản đối sắc nét hơn `StandardGCN` (vốn làm nhòe nút).
- Heatmap cổng cạnh $|\gamma_{uv}|$ đạt độ lớn gấp **`1.72×` (VN: `0.0871 vs 0.0507`)** và **`2.07×` (PHEME: `0.0592 vs 0.0286`)** ở các bình luận châm ngòi xung đột.

### Slide 8 — Ablation 13 Biến Thể & Can Thiệp Phản Chứng *(Trung Thực Tuyệt Đối)*
- **Đóng góp cấu trúc có ích:** Bỏ `Burst Stats` làm sập VN (`R2_size: 0.2849 → 0.2166`, `R2_polar: 0.0721 → 0.0472`); bỏ `Camp Dipole` làm sập quy mô PHEME (`R2_size: 0.0613 → -0.0060`) và giảm VN (`0.0721 → 0.0643`).
- **Phát hiện âm báo cáo thẳng (Bảng 3.5):** Trên V1, bỏ `Edge Signals (s=0, h=0)` tăng nhẹ điểm điểm số thô (`0.0763 vs 0.0721` VN; `0.0869 / 0.6461 vs 0.0811 / 0.6120` PHEME), và bỏ `Dir-GNN Mixing` tăng PHEME (`0.1106`). **Lý do:** nhiễu nhãn cạnh zero-shot NLI V1 ($\kappa=0.10$) làm méo các cổng cạnh; ngược lại, khi giữ trọng số cố định và can thiệp trung hòa lập trường phản đối, dự báo phân cực giảm đơn điệu **`-3.79% → -15.77%` SD** (Hình 3.5).

### Slide 9 — Đóng Góp Thực Tiễn 1: Ước Lượng Bất Định $\beta$-NLL & Selective Abstention *(Chèn Bảng 3.6, Hình 3.6)*
- Mở khóa cận dưới `polar_logvar ∈ [-11.0, -2.0]` (vì cận cũ `-6.0` tương ứng $\hat{\sigma}_{\min} \approx 0.050 > \text{Std}(y_{\text{polar}}) \approx 0.040$).
- **Kết quả 5 seeds (Bảng 3.6):**
  - **Quy mô (Size MSLE):** Xếp hạng sai số mạnh ($\rho = 0.328$ VN, $\rho = 0.349$ PHEME), giảm rủi ro **`-30.8%` (VN)** và **`-26.6%` (PHEME)** tại coverage `70%` (`-42.4%` / `-48.8%` tại `50%`), phủ khoảng tin cậy chuẩn xác (`PICP@90% = 0.893 / 0.944`).
  - **Phân cực (Polar RMSE):** VN đạt xếp hạng dương thực sự ($\rho = 0.201 \pm 0.050$, giảm `-13.5%` RMSE @70%, `PICP@90% = 0.877`), đánh đổi điểm $R^2_{\text{polar}}$ (`0.0761 → 0.0460`) do global grad-norm clipping; PHEME $K=10$ bộc lộ bất định ngẫu nhiên cao ($\rho = 0.021$).

### Slide 10 — Đóng Góp Thực Tiễn 2: Phân Loại Chủ Đề Zero-Shot & Cảnh Báo Sớm Bài Lớn ($K=20$) *(Bảng 3.7, Hình 3.7)*
- **Sửa lỗi Prompt Collapse NLI:** Đổi sang mẫu câu ngắn kiểu Yin (*"This text is about {label}."*) nâng Accuracy trên `N=2,664` PHEME (9 sự kiện thật) từ **`18.21%` (audit 100 bài) $\to$ `58.00%` Top-1 / `71.55%` Top-2** (**`70.36%` Top-1 / `79.64%` Top-2 trên Test-334**), bỏ xa Lexical N-gram (`43.88%`) và RoBERTa Cosine (`36.90%`).
- **Động lực bài lớn & Cảnh báo sớm $K=20$ (VN Test `N=225`, ngưỡng khóa cứng trên Val):** Chuỗi $\ge 50$ leo thang mạnh hơn (`37.96%` vs `20.00%` PHEME; `20.07%` vs `14.22%` VN). Từ `20` bình luận đầu, **`SBiFAGAT` dẫn đầu phát hiện High Future Polarization ($\ge Q_{75}^{\text{train}}$)** trên mọi thước đo (`ROC-AUC = 0.6600`, `PR-AUC = 0.3928`, `Val-F1 = 0.4074` vs `Ridge 0.6234 / 0.3607 / 0.4038`) và dẫn đầu `PR-AUC` / `Val-F1` cho `Large >= 50` (`0.6769 / 0.6477`) & `Viral >= 100` (`0.3911 / 0.4490`).

### Slide 11 — Tầng 2: Mạng Xã Hội Có Dấu Vĩ Mô & Dự Báo Liên Kết *(Bảng 3.8, 3.9, Hình 3.8)*
- **Cấu trúc Vĩ mô (Bảng 3.8):**
  - **VN (`13,718` users, `85,398` tương tác, WCC `10,475 = 76.36%`):** Chênh lệch đối đầu chéo phe vs nội phe **`56.97% vs 37.89%` (`+19.1 pp`)**, base-rate cạnh âm `80.4%`. **Davis Weak Balance = `94.05%`** so với null ngẫu nhiên **`91.97%`** ($+2.08\text{ pp}, z=+4.21, p=0.0099$, khẳng định cấu trúc đa phe $k \ge 3$), trong khi **Gómez $Q_{\text{signed}} = 0.1988$** không vượt null `0.1977` ($z=+0.28, p=0.333$), **RWC $= -0.0925$** (giao thoa xuyên phe cao trên diễn đàn `r/vozforums`, không bị đóng kén *echo chamber*).
  - **PHEME (`50,062` tổng / `36,606` active sau lọc `24,354` hàng vector 0):** Chênh lệch chéo phe vs nội phe **`+54.5 pp`** (`60.55% vs 6.02%`), **Davis = `87.74%`** so với null **`57.0%`** ($z=+9.70, p=0.0099$), **RWC $= +0.3181$**, Gómez $Q_{\text{signed}} = 0.4000$ (thấp hơn null `0.4716`, $z=-39.72$).
- **Dự báo Liên kết Có dấu theo Thời gian (5 seeds):**
  - Trong **bảng 10 mô hình (Group11.pdf, Bảng 3.9):** Trên VN (`7,455` cạnh Test, base-rate PR-AUC ngẫu nhiên `0.804`), **`SBiFAGAT-Link` đạt điểm thô cao nhất ở Global ROC-AUC (`0.5946`), PR-AUC (`0.8486`) và Cold-Start Unseen-User (`0.5884`)**, trong khi `PriorPairSignPersistence` dẫn đầu Transductive (`0.6296`) & Macro-F1 (`0.5534`). Trên PHEME, `BiEdgeGATv2-Link` dẫn Global/Unseen (`0.7332 / 0.7217`), `SiGAT` dẫn Transductive (`0.9178`), `SBiFAGAT-Link` đạt `0.7124 / 0.9106`.
  - **Mở rộng V2 (`11` mô hình, thêm `CausalTGN-Link` — *Recency-Decayed Causal Signed GNN with Bayesian Pair-Prior*, không phải TGN dùng bộ nhớ GRU gốc — `results_signed_link_*_tgn_v1.json`):** `CausalTGN-Link` đạt điểm thô cao nhất ở VN PR-AUC (`0.8488`), VN Unseen-User (`ROC-AUC 0.5884`, `PR-AUC 0.8333`, `Macro-F1 0.5467`), và PHEME Overall Macro-F1 (`0.6520`, giảm phương sai `±0.0051` vs `±0.0684`), nhưng lưu ý trung thực trên nhãn V1 nhiễu có **`0/24` chỉ số đạt ý nghĩa thống kê Holm-Bonferroni (`p_adj = 0.44–1.00`)** và `CausalTGN-Link` hiện dùng `dropout=0.25` (so với `0.10` ở 10 mô hình đối chứng, `signed_gnns.py:972`). Ngoài ra, tập `en_debate` được định vị là **benchmark tranh luận Tầng 2 (`8,153` users, `22,641` cạnh)** và chỉ là pilot bổ trợ ở Tầng 1 (`N_test = 30`).
- `[V2 UPDATE SLOT]`: *(Cập nhật thêm số liệu Tầng 2 sau khi chấm lại bằng nhãn V2 clean `--prefer-student`).*

### Slide 12 — Kiểm Định Con Người, Chẩn Đoán Lỗi Gốc & Đột Phá Gate 2 *(Bảng 3.10, 3.11)*
- **Kiểm định mù V1 (Bảng 3.10):** Hostility `ViSoBERT-ViHSD` tách tốt độ thô (`ROC-AUC = 0.9841` weighted / `0.8700` unweighted, Recall `1.00`, Precision `0.2128`), nhưng **3-class stance `mDeBERTa` V1 chỉ đạt $\kappa = 0.1000$** (120 cặp Test VN, `single_verified_gold`), **30-cây $r = 0.0284, \rho = 0.0018$**, và RumourEval EN đạt $\kappa = -0.0149$.
- **Phát hiện nguyên nhân gốc (*Target-Misattributed Profanity*):** `4/7` (**57.1%**) bình luận *ủng hộ bài gốc nhưng chửi bên thứ 3* bị NLI đảo thành phản đối.
- **Kiểm chứng âm trung thực `HostilityGatedTargetRouter` (Bảng 3.11):** Chỉ đổi hướng `1/53` ca (1 dương tính giả), làm giảm $\kappa$ (`0.1000 → 0.0975`) $\Rightarrow$ chứng minh heuristic regex + NLI zero-shot không tự sửa được.
- **Bằng chứng Gate 2 Pilot (Mục 4.2 PDF) & PPI:** Mô hình **Target-Aware Teacher** trên `140` cặp VN nâng $\kappa$: **`0.1629 → 0.5627`** (`72.14%` Acc, `0.6931` Macro-F1), xóa sạch lỗi đảo cực từ **`57.1% → 0.0%` (`0/7`)**, và nâng tương quan 30 cây (`348` replies đại diện) từ **`r = 0.0284 → 0.3348` ($\rho = 0.3124$)**!
- `[V2 UPDATE SLOT]`: *(Điền kết quả IAA 2 người chấm độc lập `κ_IAA` + `Qwen-LoRA` / `RoBERTa-large` Gate 2 + khoảng tin cậy PPI).*

### Slide 13 — Demo Web Offline-First, Báo Chí Sống & Hiệu Năng Thực Tế *(Hình 3.9, Bảng 3.12–3.13)*
- **Web Demo cục bộ (`http://127.0.0.1:8765/`, 0 CDN, bảo vệ CSRF & SSRF):**
  - Tab 1: `10` bài VN Test thật (mặc định `vn_1nkddei`: dự báo `N_pred ≈ 63 vs 307` thực tế, `ŷ_polar = 0.104`), kéo bình luận sống từ **VnExpress, Dân Trí, Tuổi Trẻ, VnExpress EN, The Guardian, Hacker News**, Path Contraction, Mega-Thread 10k Async Scanner (**`39.05 s`, `809.79 MB` đỉnh VRAM**, `9,656` bình luận sau lọc, `600` cạnh NLP).
  - Tab 2 & Cầu nối sống: Bản đồ 2 phe VN/PHEME + `/api/tier2/thread_bridge` nối tác giả thật vào WCC `13,718` người dùng.
- **Độ trễ E2E CUDA đầy đủ (`cross_encoder_loaded = true`, Bảng 3.13):**
  - **Kaggle Tesla T4 (FP16):** **`146.04 ms`/cây** (~`6.85` cây/giây; SpanPool `60.67 ms` + DualHeadCE `67.21 ms` + SBiFAGAT `15.01 ms`, `862 MB` VRAM). Khi pre-extract `.pt`: chỉ **`0.4449 ms`/cây** (**nhanh hơn `328×`**).
  - **GTX 1660 SUPER 6 GB (FP32):** **`2,206.36 ms`/cây** (`860 MB` VRAM; **`1.1208 ms`** khi pre-extract — **nhanh hơn `>1,900×`**).

### Slide 14 — Kết Luận & Lộ Trình V2
- Khẳng định 3 đóng góp chính: (1) Thiết kế 2 tầng + tách `.pt` chạy mượt trên phần cứng phổ thông; (2) Kiểm định chống rò rỉ nghiêm ngặt & khám phá 4 chế độ thực nghiệm trung thực + $\beta$-NLL + Davis Weak Balance + `CausalTGN-Link`; (3) Xác định đúng nút thắt NLI zero-shot và chứng minh hướng giải quyết qua Gate 2 Target-Aware + PPI + mở rộng `vn_v2`/`en_debate`.

---

## Phần II: 18 Câu Hỏi Xoáy Của Hội Đồng & Cách Trả Lời Chuẩn Mực (Không Nói Hớ)

### Nhóm A: Câu hỏi xoáy vào các kết quả yếu / âm (Chắc chắn bị hỏi!)

**Câu 1: *Tại sao `w/o Edge Signals (s=0, h=0)` trong Bảng 3.5 lại thắng `SBiFAGAT (Full)` trên cả 5/5 chỉ số? Vậy cơ chế "Stance-Guided" có tác dụng gì không?***
- **Trả lời chuẩn:** Đây là phát hiện trung thực quan trọng nhất trong kiểm định V1 của nhóm. Nguyên nhân không phải cơ chế cổng có dấu vô nghĩa, mà do **bộ chấm cạnh V1 (`mDeBERTa` zero-shot) có $\kappa = 0.10$ trên tiếng Việt và $-0.015$ trên RumourEval**. Khi nhãn cạnh đầu vào phần lớn là nhiễu (thậm chí đảo ngược cực `57.1%` khi chửi bên thứ 3), cổng khởi tạo `1.0` của `SBiFAGAT` truyền trực tiếp nhiễu này vào biểu diễn nút. Khi giữ trọng số cố định và can thiệp phản chứng trung hòa lập trường, dự báo phân cực giảm đơn điệu `-3.79% → -15.77% SD` — chứng minh mạng *có* học đúng hàm nhạy theo lập trường nếu đầu vào sạch. Vì vậy nhóm đã mở nhánh V2 thay bằng Target-Aware Teacher (`κ: 0.16 → 0.56`). `[Nếu có số V2 thắng `w/o Edge`, chốt ngay tại đây]`.

**Câu 2: *Tại sao `y_polar` V1 chỉ tương quan $r = 0.0284$ ($\rho = 0.0018$) với 30 cây người chấm? Vậy toàn bộ bảng Tầng 1 có đang học nhiễu không?***
- **Trả lời chuẩn:** Nhóm không giấu điều này và ghi rõ ngay trong báo cáo (Mục 3.3.6, Bảng 3.10): trong V1, $y_{\text{polar}}$ là nhãn bạc trích từ `mDeBERTa` zero-shot + nhân dấu BFS nhiều bước, nên các mô hình Tầng 1 thực chất đang học phân bố độ phân tán dự báo của NLI trên chuỗi tương lai (và đó là lý do chúng tôi kiểm chứng thêm bằng tác vụ có nhãn vàng tuyệt đối như **PHEME Rumor Veracity — nơi `SBiFAGAT` đứng #1 Accuracy `0.6341`** — và **cảnh báo sớm chuỗi lớn**). Ở pilot chẩn đoán 30 cây của V2 Gate 2 (Mục 4.2 PDF), việc đổi sang Target-Aware Teacher và bỏ chuỗi nhân dấu sâu trên các mẫu đối chứng đã nâng tương quan trên 30 cây gấp **~12 lần (`r = 0.0284 → 0.3348`, $\rho = 0.3124$)** *(lưu ý: trên toàn tập `vn_v2` khi ghép shard ở `merge_scored_shards`, nhãn tổng hợp vẫn gọi `_compute_bfs_root_stance` từ cạnh sạch của Teacher V2)*, đồng thời áp dụng PPI (`src/training/ppi_calibration.py`) để hiệu chuẩn độ lệch nhãn máy.

**Câu 3: *Tại sao `Ridge` và `LightGBM` thắng `SBiFAGAT` trên VN Temporal Holdout (`0.3051` vs `0.2079`) và PHEME Polarization (`0.1599` vs `0.0826`)?***
- **Trả lời chuẩn:** Có 3 lý do kỹ thuật rõ ràng: (1) Ở $K=10\text{--}20$ bình luận đầu, cây rất nông ($\sim 50\%$ là cấu trúc hình sao cấp 1), thiếu chu trình tô-pô để GNN nhiều tầng phát huy ưu thế; (2) `Ridge`/`LightGBM` dùng `TruncatedSVD(32)` không giám sát + chính quy hóa L2 mạnh ($\alpha$ tới 500) và tách riêng từng đầu ra, còn `SBiFAGAT` V1 học tổng cộng **`137,086` tham số** (`137,088` khi bật `use_tabular_anchor`) trên chỉ `1,050` cây Train nên dễ quá khớp khi phân bố từ vựng dịch chuyển theo thời gian; (3) trong `SBiFAGAT` V1 `polar_head` chưa nhận trực tiếp `cascade_stats` như `Ridge`. Chính phép đối chứng công bằng này giúp nhóm vạch ra **4 chế độ chuyển pha**: bảng mạnh ở cây rất nông/trôi thời gian, còn GNN mạnh ở phân loại tin đồn rời rạc, cảnh báo sớm $K=20$ (`AUC 0.660`), cầu nối lịch sử (`+29.6%` PHEME), và đồ thị người dùng vĩ mô.

**Câu 4: *Tại sao trên VN Canonical, `FriedkinJohnsen` (`0.0825`) nhỉnh hơn `SBiFAGAT` (`0.0761`)?***
- **Trả lời chuẩn:** `FriedkinJohnsen` có thiên kiến quy nạp **co tụ** (*contractive* — có tham số độ bướng $\lambda$ giữ trạng thái gốc và chuẩn hóa $L_1$ mẫu số $+1$), nên khi tín hiệu cạnh còn nhiễu ở V1 ($\kappa=0.10$), nó ít bị khuếch đại nhiễu hơn cổng `tanh` không co tụ của `SBiFAGAT`. Đó cũng là gợi ý trực tiếp để tích hợp neo bảng / cơ chế co tụ vào lộ trình V2.

**Câu 5: *Tại sao ở PHEME (Bảng 3.3), `SBiFAGAT` đứng #1 Accuracy (`0.6341`) nhưng Macro-F1 (`0.3405`) lại thua `Ridge` (`0.4148`) và `LightGBM` (`0.3912`)?***
- **Trả lời chuẩn:** Tập Test PHEME bị lệch lớp tự nhiên (`46.4%` là `non-rumor`, còn `false` và `unverified` ít hơn). `SBiFAGAT` phân loại chính xác đa số tin đồn phổ biến nên Accuracy vượt `+17.0 pp` so với majority (`0.4641`), còn `Ridge`/`LightGBM` giữ cân bằng tốt hơn ở lớp thiểu số nên Macro-F1 cao hơn. Nhóm công bố cả hai chỉ số cạnh nhau để tránh đánh lừa người đọc chỉ bằng Accuracy.

**Câu 6: *Tại sao `HostilityGatedTargetRouter` trong Bảng 3.11 lại làm giảm $\kappa$ (`0.1000 → 0.0975`)?***
- **Trả lời chuẩn:** Nhóm đưa thí nghiệm này vào để kiểm chứng giả thuyết phản biện: liệu có thể dùng luật regex + NLI zero-shot để tự sửa lỗi "chửi bên thứ 3" mà không cần LLM hay không? Kết quả thực nghiệm trả lời là **KHÔNG**: trong 53 cặp qua cổng thù địch, bộ định tuyến chỉ kích hoạt đúng 1 lần và đó là ca dương tính giả, chứng minh vấn đề nằm ở năng lực hiểu đối tượng ngữ dụng (*target-aware pragmatics*) của NLI nhỏ chứ không thể vá bằng heuristic bề mặt.

### Nhóm B: Câu hỏi về Tầng 2, Dữ liệu & Thống kê

**Câu 7: *Trên VN Tầng 2 (Bảng 3.8), Gómez $Q_{\text{signed}} = 0.1988$ có $p = 0.333$ (không có ý nghĩa) và `RWC = -0.0925` âm — vậy mạng VN có phân cực thật không?***
- **Trả lời chuẩn:** Hai chỉ số này bổ sung một góc nhìn xã hội học rất thú vị cho `r/vozforums`: người dùng ở đây **không đóng kén thành hai "echo chamber" cô lập** (RWC âm `-0.0925`, và tỉ lệ phản đối xuyên phe là `56.97%` so với nội phe `37.89%`, nhưng mọi người tương tác chéo rất nhiều nên $Q_{\text{signed}}$ không vượt null 2 phe). Ngược lại, **Davis Weak Balance đạt `94.05%` ($z=+4.21, p=0.0099$)** và có `3,535/5,143` tam giác toàn âm `(---)` — chứng tỏ cộng đồng VN phân rã thành **nhiều phe nhỏ tranh cãi dây chuyền ($k \ge 3$)** chứ không phải lưỡng cực 2 đảng như Twitter chính trị Mỹ.

**Câu 8: *Tại sao `SBiFAGAT-Link` không thắng tuyệt đối trên Tầng 2 (VN thua `PriorPairSignPersistence` ở Transductive `0.5954 vs 0.6296`; PHEME thua `BiEdgeGATv2-Link`)?***
- **Trả lời chuẩn:** Khi một cặp người dùng đã từng cãi nhau nhiều lần trong tập Train, thống kê lịch sử cặp (`PriorPairSignPersistence`) vốn là đường cơ sở cực mạnh cho nhóm Transductive. Giá trị của GNN thể hiện ở nhóm **Unseen-User (người dùng mới chưa có lịch sử cặp)**: `SBiFAGAT-Link` dẫn đầu về điểm thô ở Unseen VN (`0.5884`). Trong nhánh V2 mở rộng 11 mô hình (`CausalTGN-Link` — *Recency-Decayed Causal Signed GNN with Bayesian Pair-Prior*, `results_signed_link_*_tgn_v1.json`), việc kết hợp suy giảm theo thời gian + neo Bayes + mất mát cân bằng cấu trúc giúp cải thiện độ ổn định và điểm thô trên Unseen-User VN (`ROC-AUC 0.5884 / PR-AUC 0.8333 / Macro-F1 0.5467`, base-rate PR-AUC `0.804`) và PHEME Overall Macro-F1 (`0.6520 ± 0.0051` vs `±0.0684`), nhưng nhóm báo cáo thẳng là trên nhãn V1 nhiễu chưa có chỉ số nào vượt ngưỡng ý nghĩa Holm-Bonferroni (`0/24`, `p_adj = 0.44–1.00`), đồng thời ghi nhận bất đối xứng `dropout=0.25` (vs `0.10`) ở `signed_gnns.py:972` và dùng tập `en_debate` (`8,153` users, `22,641` cạnh) làm benchmark Tầng 2 sạch hơn (chỉ dùng làm pilot `N_test=30` ở Tầng 1).

**Câu 9: *Tại sao tập VN có `1,496` cụm chủ đề từ `1,500` bài viết? Vậy có phải gần như chia ngẫu nhiên không?***
- **Trả lời chuẩn:** Đúng là cách gom cụm TF-IDF cửa sổ 30 ngày ($\cos \ge 0.30$) trên bài diễn đàn đa dạng của `r/vozforums` tạo ra các cụm rất nhỏ (`1,496` cụm) nên tính tách chủ đề của phép chia Canonical VN chỉ ở mức heuristic. Chính vì nhận ra rủi ro này, nhóm đã **bắt buộc bổ sung 2 phép thử chịu tải chống rò rỉ chặt hơn nhiều** ở Bảng 3.4: **Embedding-Cluster** (gom cưỡng bức toàn tập thành đúng `39` cụm ngữ nghĩa K-Means trên vector ViSoBERT) và **Temporal Holdout** (cắt cứng theo mốc thời gian tuyệt đối).

**Câu 10: *Tại sao phần kiểm định con người VN (`120` cặp, `30` cây) chỉ có 1 người chấm (`IAA = --`)?***
- **Trả lời chuẩn:** Do ràng buộc nhân lực khi khóa bản nộp V1, nhóm dùng quy trình tiền chú thích và 1 tác giả rà soát mù độc lập (`single_verified_gold`, công bố minh bạch `IAA = --` thay vì giấu). Theo đúng ADR-12 của dự án, nhóm đã tích hợp sẵn phòng chấm mù khóa vai trò `--lock-role annotator_1 / annotator_2` trong `human_audit_ui.py` và `--strict-adjudication` trong `compute_kappa.py` để hoàn tất chấm 2 người độc lập + hòa giải cho bản công bố chính thức. `[Điền số IAA thật nếu đã chấm xong]`.

**Câu 11: *Tại sao tách VN và PHEME theo `K=20, N>=25` vs `K=10, N>=15`? Có phải chọn ngưỡng để làm đẹp số không?***
- **Trả lời chuẩn:** Không — hoàn toàn do quy luật thời gian sống khác nhau của hai nền tảng (Bảng 3.1): thảo luận diễn đàn VN kéo dài trung vị **`95.22 giờ`** với **`44`** bình luận trung vị, nên chọn $K=20, N \ge 25$ để còn ít nhất 5 bình luận tương lai. Ngược lại, tin đồn phá vỡ trên Twitter PHEME bùng nổ và tắt trong trung vị **`2.53 giờ`** (toàn tập) / **`5.09 giờ`** (đủ điều kiện, trung vị chỉ `20` phản hồi) — nếu giữ $K=20, N \ge 25$ thì phần lớn cây PHEME bị loại bỏ, nên Tier 2A buộc phải đặt $K=10, N \ge 15$ (`2,664 / 6,425` cây). Quan trọng hơn, đường cong $K \in \{10, 20, 30, 50\}$ (Hình 3.4) vẫn được quét trên cùng tập cố định để kiểm chứng độ nhạy.

### Nhóm C: Câu hỏi về Hệ thống, Toán học, Code & Số liệu trong PDF

**Câu 12: *Giải thích vì sao $\beta$-NLL cần mở khóa `polar_logvar` xuống `-11.0`, và tại sao bật $\beta$-NLL lại làm tụt điểm $R^2_{\text{polar}}$ VN (`0.0761 → 0.0460`)?***
- **Trả lời chuẩn:** Trên VN, độ lệch chuẩn thực tế của $y_{\text{polar}}$ là `0.0396`, tức $\ln(\text{Std}^2) \approx -6.4$. Cận dưới cũ `-6.0` tương ứng $\hat{\sigma}_{\min} = e^{-3} \approx 0.0498 > \text{Std}$, khiến đầu dự báo phương sai bị bão hòa cứng thành hằng số! Mở xuống `-11.0` ($\hat{\sigma}_{\min} \approx 0.0041$) giải phóng khả năng phân biệt bất định (`ρ = 0.201`, giảm `-13.5%` RMSE @70%). Dù nhánh bất định đã `detach()` vector đặc trưng và phần dư, việc gộp chung `clip_grad_norm_(max_norm=5.0)` trên toàn bộ tham số làm biên độ gradient lớn của log-variance thu nhỏ bước cập nhật của các đầu hồi quy, gây đánh đổi nhẹ ở $R^2_{\text{polar}}$ (dễ khắc phục bằng tách `grad_norm` riêng hoặc huấn luyện 2 pha).

**Câu 13: *Tại sao `DualHeadCrossEncoder` lại "cô lập phân đoạn" đầu Hostility?***
- **Trả lời chuẩn:** Nếu đưa cả `[CLS] parent [SEP] reply [SEP]` vào một bộ phân loại thù địch chung, khi bình luận cha chửi thề còn bình luận con trả lời lịch sự, cơ chế self-attention khiến vector `[CLS]` bị nhiễm từ độc hại từ parent (*hostility spillover*). Trong kiến trúc của nhóm, đầu lập trường được đọc 5 khối tương tác `(h_CLS, h_ctx, h_reply, ...)` để hiểu ngữ cảnh phản hồi ai, còn **đầu hostility chỉ pool riêng trên span token của `reply` (`h_reply`)**, cắt đứt lây nhiễm từ parent.

**Câu 14: *Giải thích rõ sự khác biệt giữa kết quả Main (Bảng 3.2/3.3) và kết quả Full trong Ablation (Bảng 3.5) trên cùng 5 seeds (`0.3090` vs `0.2849` VN)?***
- **Trả lời chuẩn:** Nhóm kiểm tra tận gốc từng seed và xác nhận hai phiên chạy (`run_experiments.py` vs `run_ablation.py`) chỉ chênh lệch từ `1e-6` ở một số seed (do phép cộng nguyên tử `atomicAdd` phi tất định trên GPU khi gom cụm PyG `scatter` / `index_add_`, và một phiên tải thêm `tier2_user_prior` trong bộ nhớ), nhưng trên tập Validation nhỏ (`225` VN / `544` PHEME), nhiễu `1e-6` ở một epoch đủ làm lật điều kiện dừng sớm `EarlyStopping` / `EMA` ở đúng `seed=777` (VN) và `seed=42` (PHEME). Chúng tôi đã ghi nhận việc bật `torch.use_deterministic_algorithms(True)` để khóa chặt sai số này.

**Câu 15: *Số liệu `394-test` ở Mục 3.5 khác `397-test` ở Bảng 1.2 / Hình 5.2 / Phụ lục C trong PDF là sao?***
- **Trả lời chuẩn:** Đó là sai lệch biên tập nhỏ do bổ sung 3 unit test cuối tuần 10 giữa lúc viết Mục 3.5 (`394` test) và đóng gói Bảng 1.2/Phụ lục C (`397` test), hoàn toàn không ảnh hưởng bất kỳ bảng kết quả thực nghiệm nào (trên nhánh V2 hiện tại bộ kiểm thử offline đã xác minh là **`377` tests**).

**Câu 16: *Hệ thống Demo Web chạy trực tiếp trên báo VnExpress, Dân Trí, Tuổi Trẻ có nguy cơ bị tấn công SSRF hoặc bị out-of-distribution (OOD) không?***
- **Trả lời chuẩn:** Có bảo vệ đầy đủ hai lớp: (1) Mạng: chỉ cho phép các domain báo chí/Reddit được whitelist, kiểm tra IP tránh loopback/link-local/private network trên từng bước redirect để chống **SSRF**, và bảo vệ CSRF loopback cho local server `127.0.0.1:8765`; (2) Mô hình: gắn nhãn cảnh báo **Domain-Shift** vì checkpoint VN học trên `r/vozforums`, và bật cảnh báo ngoại suy **`ood_scale_warning`** khi chuỗi vượt quá `345` phản hồi (`TRAINING_MAX_REPLIES_REF`), kết hợp lấy mẫu phân tầng + Bootstrap CI 95% trên Mega-Thread 10k.

**Câu 17: *Nếu đưa vào thực tế kiểm duyệt nội dung, chi phí suy luận 2.2 giây trên GTX 1660S có quá chậm không?***
- **Trả lời chuẩn:** Trong **`2,206 ms` (`2.21 s`)** trên GTX 1660 SUPER FP32 (và chỉ **`146.04 ms`** trên Tesla T4 FP16), **98% thời gian nằm ở 2 encoder Transformer** (SpanPool + DualHeadCrossEncoder), còn bản thân `SBi-FAGAT` chỉ tốn **`15.01 ms` (T4) / `38.38 ms` (1660S)** và dưới `1.12 ms` trên tensor đã trích sẵn. Hơn nữa, Tầng 1 chỉ chạy **đúng 1 lần khi bài đăng đạt mốc $K=20$ bình luận đầu** (không phải trên từng bình luận lẻ), với đỉnh VRAM chỉ **`860 MB`**, nên hoàn toàn chạy thời gian thực ở quy mô kiểm duyệt.

**Câu 18: *Điểm mạnh nhất giúp dự án này khác biệt so với các nhóm làm NLP/Phân loại văn bản thông thường trong lớp là gì?***
- **Trả lời chuẩn:** Thay vì dừng ở một bộ phân loại văn bản đơn lẻ hoặc một wrapper LLM, nhóm xây dựng **một hệ thống nghiên cứu 2 tầng hoàn chỉnh có kiểm chứng đa chiều**: tự thiết kế lớp tích chập đồ thị có dấu `StanceGuidedFAConv`, tự định lượng độ bất định $\beta$-NLL có hiệu lực kiểm chứng (`-30.8%` rủi ro), kiểm chứng 5 giao thức chống rò rỉ kèm null-graph permutation & human audit, và dám báo cáo trung thực cả kết quả âm để tự chẩn đoán và khắc phục có bằng chứng ở Gate 2.
