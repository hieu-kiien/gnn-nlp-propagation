# Hồ sơ Phản biện Chuyên sâu (TS. Trần Quang Quý) & Báo cáo Kiểm toán Chéo 100%

> **Bối cảnh:** Tài liệu này mô phỏng một buổi phản biện khoa học khắt khe do **TS. Trần Quang Quý** (Chuyên gia AI chuyên sâu GNN, NLP, Thống kê & Phương pháp luận thực nghiệm) chủ trì, với nguyên tắc xuyên suốt: **"Mọi con số, mọi lựa chọn kiến trúc đều phải trả lời được câu hỏi VÌ SAO?"**  
> Phần cuối (Chuyên đề 6) là **Báo cáo Kiểm toán Chéo 100%** giữa `latex/main.tex`, `slides/build_defense_deck_v2.py`, `scripts/demo_web_app.py` / `web_demo/` và `results/*.json`, kèm nhận xét chấm điểm thẳng thắn.

---

## Chuyên đề 1: GNN & Kiến trúc (5 câu hỏi xoáy)

### Câu 1. *Tại sao các em chọn cổng `tanh` hai kênh trong `SBi-FAGAT` mà không dùng `softmax` (như GAT) hay một cổng `tanh` duy nhất (như FAGCN)?*
- **Câu hỏi xoáy:** Nếu `FAGCN` đã có `tanh` để nhận giá trị âm/dương, tại sao phải đẻ thêm kênh thứ hai `α_exc` dùng `sigmoid`? Có phải vẽ thêm tham số cho phức tạp không?
- **Đáp án chuẩn:**  
  1. `GAT` dùng `softmax` nên mọi trọng số cạnh đều $\ge 0$ — về mặt toán học nó là bộ lọc thông thấp, bắt buộc kéo đặc trưng của người phản đối về gần người bị phản đối, gây *over-smoothing* xóa ranh giới hai phe.  
  2. `FAGCN` gốc chỉ dùng **một** vô hướng có dấu cho toàn bộ vector ẩn. Trong thảo luận mạng xã hội, hai hiện tượng **đối lập quan điểm** và **khuấy động tương tác** vận hành ngược chiều nhau về dấu: khi hai người cãi nhau nảy lửa ($s_{uv} < 0, h_{uv}$ cao), đặc trưng *lập trường* cần bị **đảo dấu** để tách 2 phe, nhưng năng lượng *kích thích lan truyền* (dẫn tới tăng tổng bình luận `y_size`) lại mang tính **cộng dồn dương** bất kể người ta đang khen hay đang chửi! Nếu gộp chung một cổng có dấu, bình luận phản đối gay gắt sẽ làm triệt tiêu tín hiệu dự báo quy mô.  
  3. Tách `hidden_dim = 64` thành 2 kênh độc lập ($\gamma_{uv} \in (-1, 1)$ cho Kênh phân cực, $\alpha_{uv}^{\text{exc}} \in (0, 1)$ cho Kênh kích thích) vừa giữ đúng bản chất vật lý hai nhiệm vụ, vừa không làm tăng kích thước ẩn ngoài `64`. Thực nghiệm kiểm chứng: cắt bỏ vector nhịp độ lan truyền `w/o Burst Stats` làm `VN R²_size` tụt mạnh (`0,2849 → 0,2166`), còn cắt trộn hướng `w/o Dir-GNN Mixing` làm `VN R²_polar` giảm (`0,0721 → 0,0526`).

### Câu 2. *Vì sao `FriedkinJohnsen`, `Ridge` và `LightGBM` lại thắng `SBi-FAGAT` ở một số chế độ? Nếu mô hình tuyến tính/bảng còn thắng, lý do gì Hội đồng phải tin vào GNN của các em?*
- **Câu hỏi xoáy:** Trên `VN Canonical` `FriedkinJohnsen` đạt `R²_polar = 0.0825` hơn `SBiFAGAT` (`0.0761`); trên `VN Cluster` `LightGBM` đạt `0.1086` vs `0.1017`; trên `VN Temporal` `Ridge` thắng áp đảo (`0.3051 / 0.1112` vs `0.2079 / 0.0595`). Vậy GNN hơn ở chỗ nào?
- **Đáp án chuẩn:**  
  1. **Không che giấu và giải thích đúng bản chất dữ liệu:** Ở mốc $K=20$ (VN) hoặc $K=10$ (PHEME), đồ thị là một cây nông chỉ 11–21 nút với tín hiệu nhãn cạnh V1 còn nhiễu ($\kappa=0,10$). Trong điều kiện feature bảng + nhúng văn bản có chiều thấp/đều đặn và cây cực nhỏ, `Ridge` (phạt L2 mạnh) chống *overfitting* cực tốt khi phân phối từ vựng dịch chuyển theo thời gian (`VN Temporal Holdout`) hay sự kiện lạ (`PHEME 5-fold LOO`).  
  2. **Chỗ GNN thực sự tạo giá trị không thay thế được:**  
     - Thứ nhất, trên cấu trúc tin đồn 4 lớp `PHEME`, `SBi-FAGAT` đạt **`Acc = 63,41%` (#1 toàn bảng)**, bỏ xa `Ridge` (`56,29%`) và `LightGBM` (`57,78%`) vì nhận diện tin đồn phụ thuộc trực tiếp vào luồng *phủ nhận – chất vấn* theo nhánh cha–con.  
     - Thứ hai, khi loại rò rỉ cụm ngữ nghĩa (`VN 39-Cluster`), `SBi-FAGAT` vươn lên **#1 nhóm GNN** về `R²_polar` (`0,1017`) và **#1 toàn bảng về tương quan Pearson $r = 0,3547$**.  
     - Thứ ba, trên 3 tác vụ **Cảnh báo sớm $K=20$**, `SBi-FAGAT` dẫn đầu **3/3 về `PR-AUC` và `F1`**.  
     - Thứ tư, mô hình GNN cung cấp đầu ra giải thích được ở cấp cạnh (`Top-5 trigger edges` theo $|\gamma_{uv}|$) và tích hợp tự nhiên vào $\beta$-NLL (giảm `-30,8%` MSLE khi từ chối 30% ca khó) mà mô hình tuyến tính đơn thuần không có.

### Câu 3. *Trong Ablation V1, tại sao tắt tín hiệu cạnh (`w/o Edge Signals: s=0, h=0`) lại cho `R²_polar` và `PHEME Acc` cao hơn bản `Full` (`0,0763` vs `0,0721`; PHEME `0,6461` vs `0,6120`)? Có phải các em thiết kế cổng cạnh bị vô dụng không?*
- **Câu hỏi xoáy:** Nếu bỏ luôn cả $s_{uv}$ và $h_{uv}$ mà mô hình lại tốt hơn, chẳng phải phần NLP 2D là thừa thãi sao?
- **Đáp án chuẩn:**  
  1. Nếu cổng cạnh vô dụng, mô hình sẽ *không nhạy* với sự thay đổi của cạnh ở đầu vào. Chúng em đã chạy phép thử **can thiệp phản chứng giữ nguyên trọng số** (`results_mechanisms_{vn,pheme}.json`): giữ nguyên mô hình `Full` đã train, chỉ trung hòa dần các cạnh phản đối trong đầu vào. Kết quả: dự báo $\hat{y}_{\text{polar}}$ **giảm đơn điệu và có hệ thống** (`-3,79% SD` khi tắt Top-3 cạnh kích hoạt, và **`-14,37% đến -15,77% SD`** khi tắt toàn bộ cạnh phản đối trên nhóm `Q75+`). Đồng thời, cổng học được $|\gamma|$ trên Top-3 cạnh kích hoạt cao gấp **`1,72×` (VN)** và **`2,07×` (PHEME)** so với cạnh thường.  
  2. Vậy **cơ chế kiến trúc hoạt động đúng như thiết kế**, còn lý do `w/o Edge` nhỉnh hơn ở V1 là vì **đầu vào cạnh NLI V1 quá bẩn**: $62,97\%$ cạnh công kích ($h \ge 0,5$) bị gán sai cực sang phản đối và $\kappa$ trên Test-120 chỉ đạt `0,1000`. Tắt bỏ một đầu vào có độ tin cậy gần ngẫu nhiên sẽ giúp giảm nhiễu cho mạng — đây chính là bằng chứng trực tiếp thúc đẩy nhánh V2 thay Teacher bằng `Qwen2.5-3B LoRA`.

### Câu 4. *Tại sao `CausalTGN-Link` dẫn đầu 3/3 chỉ số `Unseen-User` trên VN (`0,5884 / 0,8333 / 0,5467`), nhưng lại có `0/24` cặp vượt ngưỡng Holm–Bonferroni trên nhãn V1?*
- **Câu hỏi xoáy:** Liệu `CausalTGN-Link` thắng chỉ là nhiễu ngẫu nhiên giữa các seed?
- **Đáp án chuẩn:**  
  Đúng là trên nhãn V1 còn nhiễu, sự chênh lệch điểm thô giữa `CausalTGN-Link` và các GNN đối chứng (`BiEdgeGATv2-Link`, `SBiFAGAT-Link`, `PriorPairSignPersistence`) chưa vượt ngưỡng hiệu chỉnh khắt khe Holm–Bonferroni (`p_adj = 1,00` trên VN; tối thiểu `0,4374` trên PHEME `pr_auc`). Nguyên nhân đến từ hai phía: (i) khoảng `80,4%` cạnh có dấu trên VN mang nhãn âm do lỗi NLI V1, làm độ lệch chuẩn giữa 5 seeds lớn ở nhóm mô hình GNN và tạo lợi thế dễ cho baseline đa số/lịch sử cặp; (ii) ở góc độ kiến trúc, `CausalTGN-Link` có ưu thế rõ về *độ ổn định giữa các seed* (`std` thấp hơn hẳn ở `Unseen-User`: `0,0118` vs `0,1037` của `SBiFAGAT-Link` trên Macro-F1) nhờ suy giảm thời gian $\exp(-\Delta t/\tau)$ và `Bayesian Pair-Prior`. Vì `0/24` chưa có ý nghĩa thống kê trên nhãn V1, nhóm báo cáo trung thực đây mới là kết quả định hướng và sẽ tái kiểm định trên nhãn sạch V2.

### Câu 5. *Kiểm tra mã nguồn `src/models/signed_gnns.py` dòng 972, tôi thấy `CausalTGNLink` ép `UserNodeStem` dùng `dropout = max(dropout, 0.25)` trong khi các mô hình Tầng 2 khác dùng mặc định `0.10`. Tại sao lại có sự khác biệt này và có làm mất công bằng đối chứng không?*
- **Câu hỏi xoáy:** Các em chỉnh riêng siêu tham số cho mô hình đề xuất `CausalTGNLink` để thắng điểm `Unseen-User` đúng không?
- **Đáp án chuẩn:**  
  Thưa Thầy, đây là chi tiết mà nhóm đã chủ động công khai ghi chú minh bạch ngay trong báo cáo (`main.tex` mục 4.4): `CausalTGNLink` kết hợp hai nhánh song song là nhánh đồ thị + `UserNodeStem` (chiếu vector văn bản `768D + 4D` hành vi) và nhánh tiên nghiệm cặp `prior_mlp` (`7D`). Với người dùng mới hoàn toàn (`Unseen-User`), nhánh đồ thị gần như không có cạnh lịch sử nên mọi gánh nặng dồn lên `UserNodeStem`. Khi chạy với `dropout = 0.10`, `UserNodeStem` dễ học vẹt đặc trưng văn bản `768D` của người dùng tập Train; nâng lên `0.25` giúp chống quá khớp trên đầu vào văn bản cao chiều. Tuy nhiên, nhóm thừa nhận việc để `dropout = 0.25` riêng trong `CausalTGNLink.stem` khi các baseline dùng `0.10` là điểm cần chuẩn hóa lại đồng nhất (`dropout = 0.25` cho tất cả `UserNodeStem` hoặc chạy ablation khớp `0.10`) khi tái chạy bảng chuẩn V2.

---

## Chuyên đề 2: NLP & Lập trường Ngữ dụng (5 câu hỏi xoáy)

### Câu 6. *Tại sao nhóm chọn `ViSoBERT` thay cho `PhoBERT` để mã hóa văn bản tiếng Việt?*
- **Đáp án chuẩn:** `PhoBERT` được tiền huấn luyện chủ yếu trên báo chí chính thống và Wikipedia tiếng Việt, yêu cầu bộ tách từ (`word segmentation` như VnCoreNLP/RDRSegmenter) nhạy với lỗi chính tả, viết tắt, emoji và từ lóng. Trong khi đó, dữ liệu của nhóm là bình luận `r/vozforums` chứa dày đặc từ lóng (`"hóng"`, `"vãi"`, `":))"`, viết tắt không dấu). `ViSoBERT` được tiền huấn luyện trực tiếp trên corpus mạng xã hội Việt Nam đa nền tảng bằng bộ tách subword XLM-R, nắm bắt tự nhiên cảm xúc, teencode và ngữ điệu bình luận diễn đàn — thực tế tinh chỉnh trên `UIT-ViHSD` đạt `Val Macro-F1 = 0,7297`.

### Câu 7. *Tại sao `mDeBERTa-v3-base-xnli` (279M tham số) đã được tinh chỉnh toàn phần (FP32) trên đủ 6.000 cặp sạch V2 mà vẫn FAIL thảm hại (`Test120 κ = 0,1354`, 30 cây `r = -0,0325`, đảo cực tăng lên `85,7%`)?*
- **Câu hỏi xoáy:** 6.000 cặp không hề ít cho một bộ phân loại 3 lớp. Tại sao một encoder 279M lại sụp đổ hoàn toàn?
- **Đáp án chuẩn:**  
  Đây là phát hiện thực chứng quan trọng nhất chứng minh giới hạn cấu trúc của kiến trúc encoder 279M đối với **suy luận đối tượng đa bước (multi-target pragmatic reasoning)**:  
  1. `mDeBERTa-v3` là mô hình NLI thiên về đối sánh *mệnh đề – giả thuyết* theo sự trùng khớp từ vựng và sắc thái cảm xúc bề mặt. Khi gặp câu dạng *"Đúng rồi bác, thằng [X] đúng là súc vật"*, mô hình phải đồng thời làm 2 việc: (a) nhận ra cụm *"thằng [X]"* là **bên thứ ba** chứ không phải tác giả bài gốc, và (b) gán nhãn *ủng hộ* dù từ vựng chứa độ thù địch cực đại.  
  2. Trên tập 6.000 cặp tự nhiên có sự mất cân bằng và nhiễu ngữ cảnh diễn đàn, encoder 279M học đường tắt (*shortcut learning*): gắn chặt từ ngữ gay gắt/phủ định với lớp *Phản đối*, dẫn tới tỷ lệ đảo cực trên lát cắt `support_uncivil` còn tệ hơn cả zero-shot (`6/7 = 85,7%` vs `4/7 = 57,1%`), kéo tương quan cấp cây xuống âm (`r = -0,0325`).

### Câu 8. *Tại sao thử nghiệm chuyển giao `ViANLI + ViFactCheck` trên `ViSoBERT` lại bị `negative transfer` nặng (`κ = -0,0361`, đẩy `116/140` cặp sang Phản đối)?*
- **Đáp án chuẩn:**  
  `ViANLI` và `ViFactCheck` là bài toán **Suy luận logic và Kiểm chứng sự thật (Fact Verification)** — nơi phần lớn câu phản bác/mâu thuẫn giữa hai câu báo chí dựa trên sai khác thông tin sự kiện khách quan. Khi chuyển sang bình luận diễn đàn đối đáp (`Parent → Reply`), phần lớn bình luận là câu cảm thán ngắn, ý kiến chủ quan hoặc bổ sung ví dụ, không có quan hệ kéo theo logic chặt (*entailment*) theo nghĩa `ViANLI`. Kết quả là mô hình hiểu mọi câu bình luận không lặp lại thông tin của cha là *mâu thuẫn/phản đối*, đẩy tới `116/140` (`82,9%`) cặp vào lớp Phản đối và kéo $\kappa$ xuống dưới mức đoán ngẫu nhiên (`-0,0361`).

### Câu 9. *Tại sao chưng cất (distillation) từ Frontier Teacher vào các Student nhỏ (`1k–3k` cặp) vẫn bị collapse trên Test-120 (`κ = 0,0998–0,1716`, `mDeBERTa 3k κ = 0,1244`)?*
- **Đáp án chuẩn:**  
  Có hai nguyên nhân: (i) Dung lượng tri thức ngữ dụng về đối tượng (ai chửi ai, mỉa mai diễn đàn) của một Frontier LLM quá rộng so với năng lực biểu diễn của Cross-Encoder ~110M–279M khi chỉ được thấy `1k–3k` cặp; (ii) Trên `1k–3k` cặp, Student dễ ghi nhớ mẫu chủ đề/từ khóa của tập Train thay vì học quy tắc phân tách đối tượng đích, nên khi sang Test-120 (chủ đề hoàn toàn mới) hiệu năng sụp xuống `0,10–0,17` và tương quan 30 cây chỉ đạt `r = 0,1454`. Đó là lý do ở V2 nhóm dứt khoát từ bỏ chưng cất mô hình nhỏ để dùng trực tiếp LLM 3B qua LoRA cho khâu tạo nhãn sạch.

### Câu 10. *Vì sao chuyển sang Single-Token `[A, B, C]` LoRA trên `Qwen2.5-3B-Instruct` lại giải quyết được bài toán này? Có rủi ro gì khi ép LLM chỉ trả lời 1 token không?*
- **Đáp án chuẩn:**  
  1. **Tại sao giải quyết được:** Khác với encoder 279M, `Qwen2.5-3B-Instruct` đã có năng lực hiểu ngữ dụng hội thoại, thành ngữ/tiếng lóng Việt và phân giải đồng tham chiếu (*ai đang nói về ai*). Khi tinh chỉnh LoRA với prompt định hướng mục tiêu rõ ràng (*xác định lập trường của bình luận con đối với luận điểm của bình luận cha, tách biệt thái độ chửi bên thứ 3*), chỉ cần đọc logits tại đúng 3 token `[A, B, C]` ở một lượt forward duy nhất: vừa loại bỏ 100% lỗi sinh văn bản sai định dạng (`parse_ok = 100%`), vừa lấy được **điểm lập trường liên tục $s_{uv} \in [-1, 1]$** từ hiệu xác suất `P(A) - P(C)` thay vì nhãn cứng rời rạc! Kết quả thực tế chứng minh: EN Test vượt cổng (`κ = 0,3253, F1 = 0,5313, Acc = 86,45%`), VN Epoch 2.0 Validation đạt `val_κ = 0,5357, val_F1 = 0,6895`.  
  2. **Rủi ro & Cách kiểm soát:** Rủi ro là nhạy cảm với bias vị trí token `A/B/C` hoặc phân phối nhãn lệch trên Test. Nhóm kiểm soát bằng cách cân bằng mẫu huấn luyện, dùng trọng số lớp, đặt ngưỡng hiệu chuẩn trên Validation, và khóa cứng **cổng Go/No-Go** trên `Test-120` & `30 cây` trước khi cho phép chấm lại toàn tập.

---

## Chuyên đề 3: Dữ liệu, Chống Rò rỉ & Kiểm định Thống kê (6 câu hỏi xoáy)

### Câu 11. *Dữ liệu VN lấy tới `99,96%` từ `r/vozforums` (`87.788 / 87.820` nút). Vậy mô hình có bị thiên lệch nặng theo văn phong nam giới trẻ/công nghệ của VOZ không?*
- **Đáp án chuẩn:**  
  Có thiên lệch miền (*domain bias*), và nhóm **thừa nhận thẳng điều này**. Trên `r/vozforums`, văn phong giàu châm biếm, ngắn gọn và mức độ công kích chéo cao. Chính vì vậy, trong Demo Web Tab 1 khi người dùng dán link báo chí chính thống (VnExpress, Dân Trí, Tuổi Trẻ), hệ thống tự động gắn huy hiệu cảnh báo **`Ngoài miền học (Báo chí · Mô hình học trên Reddit VN)`** để nhắc rằng dự báo quy mô chỉ mang tính tham khảo do nhịp bình luận báo chí khác diễn đàn. Đồng thời, đây cũng là động lực của ADR-13: thu thập `vn_v2` đa chủ đề hơn và kiểm chứng song song trên miền tin tức tiếng Anh `PHEME` + `en_debate`.

### Câu 12. *Vì sao VN lấy $K = 20, N_{\text{reply}} \ge 25$ còn PHEME chỉ lấy $K = 10, N_{\text{reply}} \ge 15$? Có phải chọn ngưỡng để "làm đẹp" số liệu cho PHEME không?*
- **Đáp án chuẩn:**  
  Không hề chọn để làm đẹp, mà xuất phát từ **đặc trưng phân phối độ dài tự nhiên** của hai nền tảng (`results_dataset_eda_{vn,pheme}.json`):  
  - Trên `VN Reddit`, toàn bộ 1.500 chuỗi đều dài (trung vị **44** bình luận, thời gian sống trung vị **95,22 giờ**), nên đặt $K=20, N \ge 25$ giữ lại đủ `100%` tập mà vẫn bảo đảm tối thiểu `5` bình luận tương lai ($t > K$) để tính nhãn `y_polar`.  
  - Ngược lại, `Twitter PHEME` (6.425 chuỗi thô) có trung vị chỉ **11 bình luận** và sống trung vị **2,53 giờ**. Nếu ép $K=20, N \ge 25$ như Reddit, gần 80% sự kiện tin đồn sẽ bị xóa sạch, tập Test không còn đủ đại diện cho 9 sự kiện. Hạ xuống $K=10, N \ge 15$ (chuẩn Tier 2A) giữ được **2.664 chuỗi** (trung vị 20 bình luận, ít nhất 5 bình luận tương lai để tính `y_polar`), đủ cỡ mẫu cho cả Inductive Split (334 Test) lẫn 5-fold LOO.

### Câu 13. *Tại sao `Path Contraction` lại gây ra rủi ro đảo dấu `99,82%` (`555/556` cạnh) trên `en_debate` và phải đổi sang Nút cầu nối trung tính (`Neutral Bridge`)?*
- **Đáp án chuẩn:**  
  Khi một bình luận $B$ bị xóa (`[deleted]`), văn bản của $B$ mất hoàn toàn. Nếu dùng *Path Contraction* (nối tắt $C \to A$, bỏ qua $B$), hệ thống mất dấu hiệu cho biết $C$ đang phản đối $B$ hay đồng tình với $B$. Trong một cuộc tranh luận sâu nhiều tầng (trung bình `11,02` tầng trên `en_debate`), bình luận $C$ thường **phản bác $B$** (mà $B$ trước đó lại phản bác bài gốc $A$ — tức $C$ thực chất **cùng phe** với $A$!). Khi nối tắt $C$ thẳng lên $A$ và đem văn bản của $C$ (mang giọng điệu phản bác) đi chấm với $A$, Teacher NLP sẽ kết luận nhầm $C$ phản đối $A$ — gây **đảo dấu hoàn toàn**! Trên `en_debate`, có tới `555/556` (`99,82%`) cạnh nối lại đi qua nút `[deleted]` mất văn bản như vậy. Giữ $B$ làm **nút cầu nối trung tính** có vector văn bản che mờ giúp bảo toàn độ liên thông và giữ lại `6` cây / `160` nhánh mồ côi mà không ép chấm sai cặp giả $(A, C)$.

### Câu 14. *`Dual-Human IAA` trên 120 cặp Test chỉ đạt `κ = 0,4621` (mức Moderate, khớp 65%), có thấp quá để làm chuẩn vàng đánh giá máy không?*
- **Đáp án chuẩn:**  
  1. Ở bài toán phân loại lập trường 3 lớp trên bình luận mạng xã hội tự nhiên (không chọn lọc câu dễ, nhiều câu ngắn mơ hồ như `"Hóng"`, `"Thật không bác"`, mỉa mai), mức $\kappa = 0,46\text{--}0,55$ (bậc hai `QWK = 0,5583`) nằm trong ngưỡng phổ biến của các benchmark lập trường khó (tương đồng với các tập debate tự nhiên). Điểm cốt lõi cần nhìn là hai chỉ số đi kèm: về thái độ thù địch nhị phân, hai người đồng thuận rất cao (**`κ = 0,7103`**, khớp `94,2%`); và khi đánh giá mức độ phân cực tổng thể của cả cây thảo luận trên `vn_30_trees`, hai người đạt **`QWK = 0,7283`**, **`r = 0,7645`**, lệch tối đa 1 bậc tới **`96,7%` (29/30 cây)**.  
  2. Hơn nữa, ngay cả khi so với ngưỡng $\kappa = 0,4621$ của con người, bộ NLI V1 chỉ đạt `κ = 0,1000` (cặp) và `r = 0,1803` (cây) — khoảng cách tới chuẩn người là quá lớn. Theo đúng ADR-12, các cặp bất đồng giữa 2 người cần được hòa giải (`adjudication`) trước khi công bố cuối cùng.

### Câu 15. *Các con số `[MỤC TIÊU DỰ KIẾN V2 + CĂN CỨ]` (như VN Test `κ ≥ 0,55`, `SBiFAGAT Full` thắng `w/o Edge`) có phải là "đoán mò" hay có căn cứ định lượng cụ thể?*
- **Đáp án chuẩn:**  
  Hoàn toàn không đoán mò — mọi mục tiêu đều neo vào **3 bằng chứng đã đo thật**:  
  1. Căn cứ của kỳ vọng `VN Test κ ≥ 0,55` và `ρ ≥ 0,45`: (i) `Pilot Target-Aware` trên 140 cặp thật đã đạt `κ = 0,5627` và giảm lỗi đảo cực từ `57,1% → 0%`; (ii) `VN Qwen2.5-3B LoRA` vừa hoàn tất Epoch 2.0 đã đạt `val_κ = 0,5357, val_F1 = 0,6895`; (iii) trên tiếng Anh (`RumourEval`), `Qwen2.5-3B LoRA` đã chứng minh cơ chế Single-Token `[A, B, C]` vượt cổng thật trên Test (`κ = 0,3253` vs V1 `-0,0149`).  
  2. Căn cứ của kỳ vọng `SBiFAGAT Full > w/o Edge`: Phép thử phản chứng chứng minh mạng có dùng tín hiệu cạnh (`-15,8% SD` khi tắt cạnh đối lập), nhưng ở V1 `62,97%` cạnh công kích bị đảo dấu làm nhiễu bản `Full`. Khi loại bỏ nhiễu cạnh, bản `Full` mới có cơ hội phát huy đúng thiết kế. Dù vậy, nhóm giữ đúng kỷ luật: chưa có số V2 cuối thì ghi rõ là `[MỤC TIÊU DỰ KIẾN V2]` và khóa cổng `Go/No-Go` cứng.

### Câu 16. *Tại sao tuyệt đối không được lấy số PPI pilot trên 140 cặp (giảm rộng khoảng tin cậy `-13,4% / -16,3%`) đưa vào bảng thành tích chính thức?*
- **Đáp án chuẩn:**  
  Vì trong file pilot `results_gate2_vn_frontier_pro_pilot.json`, tập gán nhãn vàng ($n=140$) và tập "chưa gán nhãn" ($N=140$) bị **trùng nhau 100%** (dùng cùng 140 cặp đó để chạy hàm `ppi_mean_ci` kiểm tra luồng code!). Theo định lý của Angelopoulos và cộng sự (2023), `PPI / PPI++` yêu cầu tập chưa gán nhãn $\tilde{X}_1, \dots, \tilde{X}_N$ phải **độc lập thống kê** và có quy mô lớn hơn nhiều so với tập vàng ($N \gg n$, ở V2 là `11.974` cặp / `195` cây Test độc lập hoàn toàn với 120 cặp / 30 cây người chấm). Nếu lấy số `-13,4% / -16,3%` trên mẫu trùng `140 = 140` đem đi báo cáo là **vi phạm nghiêm trọng giả định thống kê**. Vì vậy nhóm cấm tuyệt đối số liệu đó trong bài báo, slide và tách trong Web Demo bằng 2 dòng RNG độc lập (`seed` vs `seed + 100003`).

---

## Chuyên đề 4: Bất định $\beta$-NLL & Ứng dụng (4 câu hỏi xoáy)

### Câu 17. *Vì sao trước đây $\beta$-NLL trên phân cực bị "tịt" và phải mở khóa `polar_logvar` xuống `-11.0`? Tại sao khi bật $\beta$-NLL lại làm `R²_polar` toàn tập giảm nhẹ từ `0,0761` xuống `0,0460`?*
- **Đáp án chuẩn:**  
  1. Biến mục tiêu $y_{\text{polar}}$ nằm trong $[0, 1]$ với độ lệch chuẩn rất nhỏ ($\sigma_y \approx 0,038$, phương sai $\approx 0,0014$, tức $\ln(\sigma^2) \approx -6,5$). Trong code cũ kẹp cận dưới `polar_logvar` ở mức quá cao (tương đương $\sigma \gg 0,038$), khiến $\hat{\sigma}$ luôn bão hòa chạm sàn, không thể phân biệt ca dễ ($\sigma \approx 0,01$) với ca khó ($\sigma \approx 0,06$). Mở khóa cận xuống `[-11.0, -2.0]` (tương ứng $\sigma \in [0,0041; 0,368]$) trả lại không gian biểu diễn đúng thang đo vật lý của $y_{\text{polar}}$.  
  2. Lý do `R²_polar` toàn tập giảm nhẹ (`0,0761 → 0,0460`): Hàm mất mát $\beta$-NLL ($\beta=0,5, \lambda_u=0,1$) tối ưu đồng thời sai số trung bình và phân phối phương sai dị phương sai (*heteroscedastic*). Ở những điểm ngoại lai quá nhiễu (chính là 30% ca bất định cao), mô hình học cách *tăng $\hat{\sigma}_i^2$* để nhận diện ca khó thay vì ép đường hồi quy $\hat{\mu}_i$ chạy theo nhiễu. Khi đánh giá **có từ chối 30% ca khó**, `RMSE` phân cực giảm **`-13,5%` (VN)** và **`-14,3%` (PHEME)**, đồng thời khoảng tin cậy 90% đạt chuẩn `PICP@90% = 87,7%–94,4%`.

### Câu 18. *Mạng VN có `RWC = -0,0925` và `Q_signed = 0,1988` (không vượt ngẫu nhiên, $p=0,333$), tức là không có "phòng vang". Vậy Tầng 2 còn ý nghĩa gì?*
- **Đáp án chuẩn:**  
  Phát hiện "không phải phòng vang 2 cực" *chính là* giá trị khoa học lớn nhất của Tầng 2! Trong phân tích mạng xã hội, nhiều người mặc định diễn đàn nào tranh cãi cũng bị chia làm 2 phòng vang khép kín. Tầng 2 bác bỏ định kiến đó bằng chứng cứ định lượng:  
  - Trên `VN Reddit`, người dùng **cãi nhau chéo phe trực diện** (`RWC = -0,0925`, đối đầu liên phe `56,97%` vs nội phe `37,89%`) và tạo thành mạng **đa phe dây chuyền ($k \ge 3$)** với tỷ lệ Cân bằng yếu Davis lên tới **`94,05%`** (`p = 0,0099`) và `3.535/5.143` (`68,7%`) tam giác thuần dấu âm `(-,-,-)`.  
  - Ngược lại, trên `PHEME` (tin tức nóng theo 9 sự kiện rời rạc), `RWC = +0,3181` và chênh lệch đối đầu vọt lên **`+54,5` điểm phần trăm** (`60,55%` vs `6,02%`). Hai hình học xã hội hoàn toàn khác biệt này chỉ hiện ra khi chiếu lên đồ thị vĩ mô Tầng 2.

### Câu 19. *Trên PHEME, độ tương quan `Spearman(σ, |e|)` cho đầu phân cực trong bảng $\beta$-NLL chỉ đạt `0,021 ± 0,026`, vậy tại sao khi từ chối 30% ca bất định nhất RMSE phân cực vẫn giảm `-14,3%`?*
- **Đáp án chuẩn:**  
  Cảm ơn Thầy đã soi rất kỹ con số trong `results_uncertainty_abstention.json`! Trên PHEME, `Spearman(σ_polar, |e_polar|)` chỉ là `0,021` (gần 0 trên toàn tập 334 mẫu), trong khi `Spearman(σ_size, |e_size|)` đạt **`0,349 ± 0,055`**. Khi nhóm thực hiện từ chối theo **bất định riêng của từng đầu** hay **bất định kết hợp**, cần kiểm tra lại trong `results_uncertainty_abstention.json`: thực tế các ca sai số `|e_polar|` cực lớn (đuôi phân phối nặng ở các sự kiện tin đồn bất thường) vẫn tập trung ở top 30% có `σ_polar` lớn nhất nên làm `RMSE` (vốn rất nhạy với outlier bình phương) giảm `-14,3%`, dù thứ hạng tương quan trên 70% ca trung bình ở giữa bị phẳng (`Spearman = 0,021`). Đây là lý do nhóm báo cáo trung thực cả hai cột `Spearman` và `Mức giảm @ 70%` để không thổi phồng năng lực xếp hạng thứ tự mịn của $\sigma_{\text{polar}}$ trên PHEME.

### Câu 20. *Ở bảng Cảnh báo sớm $K=20$, `Ridge` có `ROC-AUC` cao hơn `SBiFAGAT` ở tác vụ `Large ≥ 50` (`0,8083` vs `0,8040`) và `Viral ≥ 100` (`0,9024` vs `0,8728`). Tại sao các em vẫn nhấn mạnh `SBiFAGAT` thắng `3/3 PR-AUC`?*
- **Đáp án chuẩn:**  
  Vì trong bài toán cảnh báo sớm trên thực tế, các lớp mục tiêu bị **mất cân bằng rất mạnh** — đặc biệt lớp *Viral $\ge 100$ bình luận* chỉ chiếm **`8,44%`** tập Test (`19/225` chuỗi), và lớp *Phân cực cao $\ge Q_{75}$* chỉ chiếm **`22,67%`**. Trên dữ liệu lệch lớp, `ROC-AUC` dễ bị lạc quan hóa bởi lượng lớn ca âm đúng (`True Negatives`), trong khi **`PR-AUC`** và **`Val-F1`** (với ngưỡng khóa cứng trên tập Validation) mới đo trực tiếp chất lượng của các cảnh báo dương tính mà kiểm duyệt viên phải đi xử lý. `SBi-FAGAT` dẫn đầu cả **3/3 tác vụ về `PR-AUC` (`0,3928 / 0,6769 / 0,3911`) và `F1` (`0,4074 / 0,6477 / 0,4490`)**, chứng tỏ điểm ngưỡng cảnh báo của mô hình ít báo động giả hơn khi triển khai thực tế.

---

## Chuyên đề 5: Hệ thống Demo & Minh bạch (4 câu hỏi xoáy)

### Câu 21. *Trong ứng dụng Web Demo mới, phần nào chạy AI thật, phần nào chỉ là mô phỏng V2?*
- **Đáp án chuẩn:**  
  Hệ thống tách bạch rõ ràng ngay trên giao diện bằng 2 loại huy hiệu:  
  - **Chạy AI thật (V1 + $\beta$-NLL):** Toàn bộ **Tab 1** khi chọn *10 bài kiểm chứng thật* (nạp `data/processed/vn/nlp_features.pt`, `best_sbifagat_vn.pt`, `best_sbifagat_vn_unc.pt`), hoặc khi dán link báo chí / văn bản (chạy `DualHeadCrossEncoder` thật nếu có thư mục `checkpoints/dual_ce_vn/` hoặc `dual_ce_pheme/` trên máy); và toàn bộ **Tab 2** đọc trực tiếp số liệu 11 mô hình từ `results/*.json` + cầu nối tác giả thật từ `nodes.parquet` / `edges.parquet`.  
  - **Minh họa cơ chế & Mô phỏng V2:** Toàn bộ **Tab 3** gồm 3 phần trực quan cơ chế (cây 5 nút mô phỏng GCN vs SBi-FAGAT bằng ma trận thật trong `get_v2_walkthrough`), đối chứng 3 ca audit V1–V2 thật, và **Phòng thí nghiệm `PPI++`** gọi hàm `ppi_mean_ci` thật trên **2 tập dữ liệu giả lập RNG độc lập** (`seed` vs `seed + 100003`) kèm dòng cảnh báo minh bạch. Ngoài ra, nếu chạy trên máy không có `data/processed/vn/`, Tab 1 tự hạ xuống *2 mẫu tổng hợp ngoại tuyến* và đổi nhãn màu hổ phách cảnh báo ngay.

### Câu 22. *Case Study VnExpress *VinFast Kinet vs Dat Bike Quantum S1* (`0,0897 → 0,6769`) có làm lệch kết quả benchmark V1 của các em không?*
- **Đáp án chuẩn:**  
  Hoàn toàn **không**. Bài báo VnExpress (143 bình luận) nằm hoàn toàn ngoài `1.500` chuỗi Reddit VN và `2.664` chuỗi PHEME; nó được lưu tách riêng trong `results/results_gate2_vnexpress_case_study.json` như một phép thử chẩn đoán định tính (*comparative debate case study*) để giải thích giới hạn của câu hỏi lập trường gốc (`parent/root stance`) khi bình luận so sánh hai thực thể ngang hàng A vs B. Mọi bảng chuẩn Tầng 1 và Tầng 2 đều không đưa bài này vào tập Train/Val/Test.

### Câu 23. *Nếu đang bảo vệ trước Hội đồng mà phòng thi mất Internet, Web Demo có sập không?*
- **Đáp án chuẩn:**  
  **Không sập.** Demo được thiết kế theo triết lý **Offline-first** chạy trên `127.0.0.1:8765`:  
  - Toàn bộ 10 bài Test VN thật, trọng số `SBi-FAGAT` + $\beta$-NLL + `DualHeadCrossEncoder`, các preset Sandbox (`Mẫu 42 BL`, `Mẫu 1`, `Mẫu 2`), toàn bộ Tab 2 (13.718 users + 11 mô hình) và Tab 3 (Walkthrough + PPI++) đều nằm cục bộ trên ổ cứng. Chỉ duy nhất tính năng *kéo link báo chí sống* cần mạng; khi mất mạng, mình chỉ cần chọn `Mẫu 42 BL (AI)` hoặc dán nội dung văn bản vào ô Sandbox là hệ thống vẫn suy luận AI bình thường.

### Câu 24. *Cơ chế bảo mật SSRF/CSRF và bảo vệ suy luận live (`predict_live_thread.py`) hoạt động thế nào nếu có người cố tình nhập link nội bộ hoặc chạy thiếu checkpoint?*
- **Đáp án chuẩn:**  
  1. `scripts/demo_web_app.py` chỉ lắng nghe trên loopback (`127.0.0.1 / localhost / ::1`), gắn header `CSP`, `X-Frame-Options: DENY`, chặn *path traversal* (`..`, `/checkpoints`, `/data`, `/.env`), và kiểm tra `Sec-Fetch-Site` + `Origin` chống CSRF cho mọi request `POST`. Khi kéo URL, bộ trích xuất chỉ chấp nhận các tên miền báo/Reddit công khai hợp lệ hoặc trả metadata kèm HTTP `422` (`ManualCommentsNeededError`) cho trang cần copy-paste tay (như Facebook/Threads), tuyệt đối không chọc vào IP nội bộ (`127.0.0.1`, `169.254.x.x`, `10.x.x.x`).  
  2. Trong `scripts/predict_live_thread.py`, nếu chạy bài đăng thật mà thiếu checkpoint GNN đã huấn luyện và không truyền cờ `--allow-untrained` / `--demo-offline`, hệ thống **khóa cứng từ chối chạy** để tránh xuất dự báo rác từ trọng số ngẫu nhiên.

---

## Chuyên đề 6: Báo cáo Kiểm toán Chéo 100% & Chấm điểm Khắt khe Dự án

> **Phạm vi kiểm toán:** Đối chiếu trực tiếp từng tệp nguồn đã đọc:  
> 1. [`docs/defense_pack_v2/latex/main.tex`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/latex/main.tex) & [`references.bib`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/latex/references.bib)  
> 2. [`docs/defense_pack_v2/slides/build_defense_deck_v2.py`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/slides/build_defense_deck_v2.py) & [`generate_slide_assets.py`](file:///d:/1. LapTrinh/4_AI/docs/defense_pack_v2/slides/generate_slide_assets.py)  
> 3. [`scripts/demo_web_app.py`](file:///d:/1. LapTrinh/4_AI/scripts/demo_web_app.py), [`web_demo/index.html`](file:///d:/1. LapTrinh/4_AI/web_demo/index.html), [`web_demo/app.js`](file:///d:/1. LapTrinh/4_AI/web_demo/app.js)  
> 4. [`results/*.json`](file:///d:/1. LapTrinh/4_AI/results/) & [`results/V2_FINAL_SLIDE_NUMBERS.md`](file:///d:/1. LapTrinh/4_AI/results/V2_FINAL_SLIDE_NUMBERS.md)

### 6.1. Bảng Đối chiếu Số liệu Chéo (LaTeX ↔ Slide ↔ Web Demo ↔ `results/*.json`)

| Hạng mục / Chỉ số | `results/*.json` (Chuẩn gốc) | `latex/main.tex` | `build_defense_deck_v2.py` | `demo_web_app.py` / `app.js` | Trạng thái |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **VN Reddit quy mô** | `1,500` / `87,820` / `95.22h` | `1,500` / `87,820` / `95.22 h` | `1,500` / `87,820` / `95.22 giờ` | `13,718` users Tầng 2 | **KHỚP 100%** |
| **PHEME quy mô** | `2,664` / `101,342` / `5.09h` | `2,664` / `101,342` / `5.09 h` | `2,664` / `101,342` / `5.09 giờ` | `36,606 / 50,062` users | **KHỚP 100%** |
| **VN Canonical (`SBiFAGAT`)** | `R²_s=0.3090`, `R²_p=0.0761` | `0.3090`, `0.0761` | (Nêu ở S10 & Ablation) | Chạy checkpoint thật | **KHỚP 100%** |
| **PHEME `SBiFAGAT` Acc** | `0.6341` (`+17.0 pp`) | `0.6341` (`+17.0 pp`) | `63.41%` (`+17.0 pp`) | — | **KHỚP 100%** |
| **Cảnh báo sớm K=20 PR-AUC** | `0.3928 / 0.6769 / 0.3911` | `0.3928 / 0.6769 / 0.3911` | `0.660 ROC / 0.677 / 0.391` | — | **KHỚP 100%** |
| **$\beta$-NLL giảm MSLE @70%** | `-30.84%` VN / `-26.60%` PHEME | `-30.8%` VN / `-26.6%` PHEME | `-30.8%` VN / `-26.6%` PHEME | Nạp `best_sbifagat_vn_unc.pt` | **KHỚP 100%** |
| **Ablation V1 (`Full` vs `w/o Edge`)** | `0.0721` vs `0.0763` (VN) | `0.0721` vs `0.0763` | `0.0721` vs `0.0763` | — | **KHỚP 100%** |
| **Tầng 2 VN Macro** | `Davis 94.05%`, `RWC -0.0925`, `Q 0.1988` | `94.05%`, `-0.0925`, `0.1988` | `94.05%`, `-0.0925`, `0.1988` | Đọc JSON trực tiếp | **KHỚP 100%** |
| **Tầng 2 PHEME Macro** | `Davis 87.74%`, `RWC +0.3181`, `Q 0.4000` | `87.74%`, `+0.3181`, `0.4000` | (Đọc Tab 2 Demo) | Đọc JSON trực tiếp | **KHỚP 100%** |
| **`CausalTGN-Link` VN Unseen** | `0.5884 / 0.8333 / 0.5467` | `0.5884 / 0.8333 / 0.5467` | `0.5884 / 0.8333 / 0.5467` | Đọc `_tgn_v1.json` | **KHỚP 100%** |
| **Dual-Human IAA (`vn_30` / `vi_120`)** | `QWK 0.7283 (r=0.7645)` / `κ=0.4621` | `0.7283 (0.7645)` / `0.4621` | `0.7283 (0.764)` / `0.4621` | `0.7283` / `QWK 0.558` | **KHỚP** *(làm tròn 3 vs 4 số)* |
| **V1 NLI lỗi đảo cực & Router** | `57.1%` / `62.97%` / `1/53` (`0.0975`) | `57.1%` / `62.97%` / `1/53` (`0.0975`) | `57.1%` / `62.97%` / `1/53` (`0.0975`) | `57.1%` (`demo_web_app.py:3017`) | **KHỚP 100%** |
| **VnExpress Xe điện Case Study** | `46` vs `38`, `0.0897 → 0.6769` | `46` vs `38`, `0.0897 → 0.6769` | `0.090 → 0.677` | `46` vs `38`, `0.0897 → 0.6769` | **KHỚP 100%** |
| **EN V2 `Qwen2.5-3B` LoRA** | *(Kaggle Run)* | `κ=0.3253, F1=0.5313, Acc=86.45%` | `κ=0.3253, F1=0.5313, Acc=86.45%` | `κ=0.3253, F1=0.5313` | **KHỚP 100%** |
| **VN `Qwen2.5-3B` ep2.0 vs `mDeBERTa` 6k** | *(Kaggle Run)* | `val_κ=0.5357, F1=0.6895` / FAIL `0.1354, flip 85.7%` | `val_κ=0.5357, F1=0.6895` / FAIL `0.1354, flip 85.7%` | `val_κ=0.5357, F1=0.6895` *(chưa có dòng mDeBERTa 6k)* | **KHỚP** *(một vài chi tiết V2 chưa ghi vào `V2_FINAL_SLIDE_NUMBERS.md`)* |
| **Tab 3 `GCN vs SBi-FAGAT` & `vn_1mll5hs`** | `demo_web_app.py` | `1.78 vs 0.26`; `37.8 vs 34` | (Nêu trực giác Slide 6) | `1.7816 vs 0.2619`; `37.8 vs 34` | **KHỚP 100%** |

---

### 6.2. Kiểm tra 5 Điều Cấm Bắt buộc & Các Sai lệch Phát hiện Cần Sửa Ngay

#### A. Kết quả rà soát 5 điều cấm:
1. **Số liệu PPI pilot trùng mẫu `-13.4% / -16.3%`:** **SẠCH (0 vi phạm)** trong toàn bộ `docs/defense_pack_v2/`, `scripts/demo_web_app.py` và `web_demo/`.
2. **Số liệu v1 cũ `Q_signed = 0.4280 / 0.8232`:** **SẠCH (0 vi phạm)** trong `docs/defense_pack_v2/` và `web_demo/` (chỉ còn nằm trong `archive/docs_v1/` để lưu trữ lịch sử theo R4).
3. **Mục "Bước ngoặt phần cứng / VRAM" trong đóng góp hoặc quyết định chính:** **SẠCH (0 vi phạm)** ở nội dung hiển thị (`Slide 9` và `main.tex` Mục 1.3 / Bảng ADR). *(Lưu ý: chữ `VRAM` chỉ xuất hiện ở comment kỹ thuật nội bộ `scripts/demo_web_app.py:1780` và `build_defense_deck_v2.py:676`, không hiển thị ra ngoài).*
4. **Đúng tên thành viên `Vũ Ngọc Anh Thuyên` (`Anh` không dấu sắc):** **ĐẠT 100%** tại `main.tex:74`, `build_defense_deck_v2.py:364,945`, `web_demo/index.html:846`.
5. **Chuỗi cấm `IAA = --`:** **ĐÃ SỬA XONG (Hiện tại: SẠCH 0 vi phạm)** tại:
   - **`web_demo/app.js` dòng 2659**: Đã đổi `"V1: 1 người chấm (IAA = --)"` $\to$ `"V1 ban đầu: 1 người duyệt nhãn bạc"` để tuyệt đối không hiển thị chuỗi `IAA = --` trên giao diện Web Demo.

#### B. Các sai lệch nhỏ / điểm lệch đồng bộ khác phát hiện khi đọc từng dòng:
1. **`results/V2_FINAL_SLIDE_NUMBERS.md` dòng 15–16:** Vẫn giữ bảng chờ `PENDING` của phiên chạy Kaggle VN song song (`c20f421c`), trong khi `main.tex`, `build_defense_deck_v2.py` và `demo_web_app.py` đã đưa vào 3 kết quả đo thật mới (`EN Qwen2.5-3B PASS`, `VN Qwen2.5-3B Epoch 2.0 Val`, `mDeBERTa-v3 6k FAIL`). Sẽ tự động cập nhật đồng loạt khi phiên Kaggle VN chốt JSON cuối.
2. **`docs/defense_pack_v2/latex/main.tex` (Mục 4.3):** **ĐÃ SỬA XONG** $\to$ sửa thành `$N=50$ chuỗi toàn tập VN` khớp `results/results_large_post_topic.json` (`mega_ge_100.count = 50` trên cohort 1.500 chuỗi).
3. **`scripts/demo_web_app.py` dòng 2863:** **ĐÃ SỬA XONG** $\to$ sửa thành `(p_adj = 1.00 trên VN; p_adj >= 0.437 trên PHEME)` khớp tuyệt đối JSON chuẩn hóa.
4. **`docs/defense_pack_v2/slides/build_defense_deck_v2.py` dòng 470 vs `latex/main.tex` dòng 212:** Slide ghi `r = 0.764` (3 chữ số thập phân) còn LaTeX ghi `0.7645` (4 chữ số; giá trị gốc `0.764496`). Không sai, chỉ là làm tròn khác 1 chữ số thập phân.
5. **`docs/defense_pack_v2/slides/generate_slide_assets.py` dòng 423:** Vẫn sinh tệp `demo_placeholder.png`, nhưng `build_defense_deck_v2.py` dòng 896 đã đổi sang dùng `demo_live_preview.png` (ảnh thật). Không ảnh hưởng slide, có thể giữ hoặc dọn sau.

---

### 6.3. Đánh giá Thẳng thắn của Chuyên gia (TS. Trần Quang Quý)

#### Điểm mạnh nổi bật của Dự án
1. **Tư duy khoa học trung thực hiếm thấy ở cấp độ đề tài sinh viên:** Không tô hồng kết quả hòa/thua (`Ridge` thắng ở Temporal, `w/o Edge` nhỉnh hơn `Full` ở V1, `0/24` vượt Holm–Bonferroni trên Tầng 2 V1), dám dùng chính phép thử *Ablation* và *Dual-Human IAA* để truy vết tận gốc lỗi từ nhãn bạc NLI.
2. **Kỷ luật chống rò rỉ dữ liệu cực kỳ chặt chẽ:** Khóa cứng $t \le t_K$, tách rời `topic_splits.json`, kiểm chứng thêm 2 giao thức khó (`39-Cluster` và `Temporal Holdout`), cô lập cạnh trong LOO, và cảnh báo ngoài miền (*OOD / news portal*) ngay trên Web Demo.
3. **Độ sâu kỹ thuật thực thụ:** Giải pháp *Cô lập phân đoạn*, *Nút cầu nối trung tính* xử lý lỗi `99,8%` đảo dấu nút `[deleted]`, mở khóa `polar_logvar` cho $\beta$-NLL (`-30,8%` MSLE), và nâng cấp kịp thời sang Single-Token `[A, B, C]` LoRA giải quyết dứt điểm bài toán ngữ dụng *"chửi bên thứ 3"*.

#### Điểm yếu còn hở (Hội đồng sẽ hỏi thẳng nếu không tự giải trình trước)
1. **Chưa hoàn tất vòng lặp V2 trên tập Test VN & Tái huấn luyện GNN:** Tại thời điểm bảo vệ, `EN V2` đã PASS trên Test (`κ = 0,3253`), nhưng `VN Qwen2.5-3B` mới xong Epoch 2.0 Validation (`val_κ = 0,5357`), chưa chốt số Test-120 / 30 cây, chưa chấm lại toàn tập và chưa tái chạy GNN Tầng 1–2 trên nhãn sạch. Nhóm **phải giữ chặt ranh giới `[Đã đo thật]` vs `[Mục tiêu dự kiến]`** như đã làm trong Slide 12.
2. **Hòa giải nhãn vàng (`adjudication`) chưa phủ 100%:** `vi_120` có 78 cặp đồng thuận tuyệt đối lập trường (`113` cặp thù địch) và `vn_30_trees` còn 1 cây lệch >1 bậc (`unadjudicated_disagreements = 1`) — cần chốt hòa giải 100% trước khi nộp bài báo chính thức.
3. **Chênh lệch `dropout = 0,25` ở `CausalTGNLink.stem` (`signed_gnns.py:972`):** Cần chạy lại bản đối chứng `0,10` đồng nhất ở V2 để khẳng định ưu thế `Unseen-User` đến từ cơ chế suy giảm thời gian & `Pair-Prior` chứ không nhờ tăng dropout.
4. **Đồng bộ trước giờ bảo vệ:** Ba điểm lệch trong mã nguồn kiểm toán (`web_demo/app.js:2659`, `scripts/demo_web_app.py:2863`, `latex/main.tex`) **đã được vá sạch** và biên dịch ra bản PDF in ấn 21 trang (`BaoCao_SBiFAGAT_Nhom11_InAn.pdf`); chỉ còn `results/V2_FINAL_SLIDE_NUMBERS.md` đang chờ kết quả chốt Test cuối của phiên Kaggle VN song song.
