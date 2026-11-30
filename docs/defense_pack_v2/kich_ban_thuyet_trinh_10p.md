# Kịch bản Thuyết trình 10 Phút (14 Slide) & Demo Trực tiếp 2 Phút

**Đề tài:** Mạng Nơ-ron Đồ thị & Xử lý Ngôn ngữ Tự nhiên trong Mô hình hóa Sự Phân cực Quan điểm và Lan truyền Thông tin trên Mạng Xã hội  
**Nhóm 11 (`SIC-AI-N05`):** **Vũ Hiếu Kiên** (`DTC245200244`) & **Vũ Ngọc Anh Thuyên** (`DTC245200428`)  
**Giảng viên hướng dẫn / Hội đồng:** **TS. Trần Quang Quý**  
**Tổng thời lượng Slide:** **10 phút 00 giây** (14 slide, trung bình 40–45 giây/slide) + **2 phút Demo trực tiếp** (khi Hội đồng trải nghiệm Web Demo)

> [!TIP]
> **Nguyên tắc nói trước Hội đồng:**
> - **Tuyệt đối không đọc công thức toán học** (như đọc $\tanh$, $\sum$, $D^{-1/2}AD^{-1/2}$). Hãy dùng ngôn ngữ trực giác: *"van đổi dấu"*, *"cô lập phân đoạn"*, *"cầu nối trung tính"*, *"độ tự tin của AI"*.
> - **Tách bạch sòng phẳng** hai nhóm số liệu: **`[Đã đo thật]`** (thực nghiệm V1 5 seeds, Dual-Human IAA, lỗi gốc NLI V1, EN V2 PASS, VN Qwen2.5-3B Epoch 2.0 Val, mDeBERTa-v3 6k FAIL) và **`[Mục tiêu dự kiến V2 + căn cứ]`** (chấm lại toàn tập + `PPI++` + tái chạy GNN).
> - **Ghi chú phân vai linh hoạt:** Kịch bản chia đều cho **Hiếu Kiên** (Kiến trúc GNN, Thực nghiệm, Demo Tầng 1–2) và **Anh Thuyên** (Động lực, Dữ liệu & Kiểm toán IAA, Chẩn đoán lỗi NLP & Bước nhảy V2). Nếu chỉ **1 người trình bày**, đọc liền mạch bỏ qua các thẻ đổi lượt — mạch câu đã được viết nối tiếp tự nhiên.

---

## Phần A: Kịch bản Thuyết trình 14 Slide (10:00)

### Slide 1 — Trang bìa Obsidian (`0:00 – 0:30` · 30 giây) · *Hiếu Kiên*
* **[Trên màn hình]:** Nền tối Obsidian, đồ thị 2 phe đối đầu bên phải, câu hook màu hổ phách: *"Từ 20 bình luận đầu tiên, có đoán trước được bài viết sắp bùng nổ tranh cãi?"*
* **[Lời thoại]:**  
  "Em xin kính chào Thầy Trần Quang Quý và Hội đồng. Em là **Vũ Hiếu Kiên**, cùng đồng tác giả **Vũ Ngọc Anh Thuyên**, đại diện **Nhóm 11** trình bày đề tài: *Mạng Nơ-ron Đồ thị và Xử lý Ngôn ngữ Tự nhiên trong mô hình hóa sự phân cực quan điểm và lan truyền thông tin trên mạng xã hội*.  
  Câu hỏi mở đầu của chúng em rất thực tế: *Chỉ từ 20 bình luận đầu tiên của một bài viết vừa đăng, liệu hệ thống có thể đoán trước bài đó sắp lan rộng tới đâu và cộng đồng sẽ chia rẽ gay gắt đến mức nào hay không?* Để trả lời câu hỏi đó, nhóm đề xuất khung mô hình hai tầng kết hợp **SBi-FAGAT** ở cấp độ từng bài viết và **Đồ thị Xã hội Có dấu Vĩ mô** ở cấp độ cộng đồng."
* **[Ghi chú 1 người nói]:** Chuyển luôn sang Slide 2 bằng câu nối: *"Đi vào bài toán thực tế, có ba rào cản khiến các mô hình AI truyền thống dễ thất bại."*

---

### Slide 2 — Bài toán thực tế & 3 Rào cản cốt lõi (`0:30 – 1:15` · 45 giây) · *Anh Thuyên*
* **[Trên màn hình]:** Con số lớn `K ≤ 20` bên trái; 3 hàng ngang bên phải (01 Cây cực thưa, 02 Phản biện làm nhòe ranh giới, 03 Cạm bẫy chửi bên thứ 3).
* **[Lời thoại]:**  
  "Thưa Thầy, ở bài toán dự báo sớm, mô hình chỉ được phép đọc bài gốc và tối đa **20 bình luận đầu tiên** trên diễn đàn Việt Nam (hoặc **10 bình luận đầu** với tin đồn Twitter) — tức là một cây thảo luận cực nhỏ chỉ tối đa 21 nút, trước khi cuộc tranh cãi thực sự bùng nổ. Khi làm trên dữ liệu thật, chúng em gặp ba rào cản lớn:  
  Thứ nhất, cây ở mốc 10–20 bình luận **quá thưa và chưa có chu trình khép kín**, nên các thước đo phân cực truyền thống như `RWC` hay `Q_signed` gần như bất lực.  
  Thứ hai, các mạng GNN thông thường chỉ biết cộng trung bình hàng xóm xung quanh; khi người dùng tranh cãi phản bác nhau, việc cộng gộp mù quáng vô tình **trộn hai phe thành một khối xám mờ**, xóa mất ranh giới đối lập.  
  Thứ ba — đây là cạm bẫy ngữ dụng rất đặc trưng của mạng xã hội Việt Nam — nhiều người bình luận **đồng tình với tác giả nhưng lại văng tục chửi một bên thứ ba**. Bộ đọc ngôn ngữ thông thường thấy từ nặng liền đoán nhầm thành *phản đối* bài gốc."

---

### Slide 3 — Dữ liệu thật & Kiểm định Dual-Human IAA (`1:15 – 2:00` · 45 giây) · *Anh Thuyên*
* **[Trên màn hình]:** 3 cột dữ liệu (`VN Reddit 1,500 chuỗi`, `PHEME 2,664 chuỗi`, `Mở rộng V2`) và dải băng kiểm định `Dual-Human IAA` bên dưới.
* **[Lời thoại]:**  
  "Để kiểm chứng sòng phẳng, nhóm xây dựng thực nghiệm trên hai bộ dữ liệu thật trái ngược nhau **`[Đã đo thật]`**:  
  - Một là **1.500 chuỗi Reddit Việt Nam** (chủ yếu từ `r/vozforums`, gần 88 nghìn nút), giàu tiếng lóng, châm biếm và tranh cãi kéo dài trung vị tới **95 giờ** — gần 4 ngày.  
  - Hai là **2.664 chuỗi tin đồn Twitter PHEME** qua 9 sự kiện nóng quốc tế (hơn 101 nghìn nút), bùng phát rất nhanh với chu kỳ sống trung vị chỉ **5 giờ**.  
  - Bên cạnh đó, cho nhánh V2, nhóm mở rộng thêm `vn_v2`, `en_debate` (cây sâu trung bình hơn 11 tầng) và kết nối trực tiếp báo chí sống như VnExpress, Dân Trí, Tuổi Trẻ.  
  Đặc biệt, vì nhãn phân cực của máy chỉ là *nhãn bạc*, nhóm đã thực hiện **chấm mù độc lập 2 người (`Dual-Human IAA`)**: trên 30 cây thảo luận VN, độ đồng thuận giữa hai người đạt **QWK = 0,7283** (tương quan tuyến tính `r = 0,7645`, lệch tối đa 1 bậc tới **96,7%**); trên 120 cặp Test, độ đồng thuận thái độ thù địch đạt **`κ = 0,7103`** và lập trường đạt **`κ = 0,4621`**. Toàn bộ danh tính người dùng đều được băm SHA-256 kèm muối bí mật và che PII trước khi huấn luyện."

---

### Slide 4 — Sơ đồ hoạt động tổng thể: Input → 4 Trạm → Output (`2:00 – 2:45` · 45 giây) · *Hiếu Kiên*
* **[Trên màn hình]:** Sơ đồ ngang từ Đầu vào sớm → 4 Trạm xử lý → 5 Đầu ra.
* **[Lời thoại]:**  
  "Đây là bức tranh tổng thể luồng dữ liệu đi qua 4 trạm xử lý của hệ thống.  
  Đầu vào là bài gốc và tối đa 20 bình luận đầu tiên — **cắt cứng theo mốc thời gian** để mô hình hoàn toàn mù với tương lai.  
  - **Trạm 1** dọn bình luận rác, che PII và nối lại mạch cây bị đứt khi có bình luận bị xóa.  
  - **Trạm 2** dùng bộ mã hóa NLP trích xuất đặc trưng ngữ nghĩa 768 chiều cho từng nút và **2 tín hiệu cho mỗi cạnh trả lời**: bình luận đó ủng hộ hay phản đối, và mức độ gay gắt đến đâu — đồng thời lưu sẵn ra ổ cứng để tách rời khâu đọc chữ với khâu huấn luyện đồ thị.  
  - **Trạm 3 (Tầng 1)** là mạng `SBi-FAGAT` đọc cấu trúc cây sớm để dự báo ngay 4 đầu ra: quy mô bùng nổ, độ chia rẽ tương lai, xác suất tin đồn và độ tự tin của chính mô hình.  
  - **Trạm 4 (Tầng 2)** tổng hợp toàn bộ lịch sử người dùng xuyên chủ đề để vẽ bản đồ cộng đồng và dự báo cặp người dùng mới có đối đầu nhau không."

---

### Slide 5 — Trạm 1 & 2: Nối mạch cây an toàn & Cô lập phân đoạn (`2:45 – 3:30` · 45 giây) · *Hiếu Kiên*
* **[Trên màn hình]:** Chia đôi màn hình: trái là *Path Contraction vs Neutral Bridge*, phải là *Cô lập phân đoạn*.
* **[Lời thoại]:**  
  "Đi sâu vào Trạm 1 và Trạm 2, nhóm giải quyết hai lỗi kỹ thuật tinh vi mà nếu bỏ qua sẽ làm sai lệch toàn bộ đồ thị.  
  Bên trái là bài toán nút bình luận bị xóa (`[deleted]`). Nếu xóa bỏ luôn, cây mất liên thông; nếu dùng *Path Contraction* nối thẳng bình luận cháu lên ông nội, phương pháp này giúp cứu được **6 chuỗi và 160 nhánh mồ côi** trên tập `en_debate`. Nhưng chúng em phát hiện một rủi ro chí mạng: tới **99,8%** các cạnh nối tắt đi qua nút đã xóa không còn văn bản, dễ biến một câu chửi nút cha thành *chửi nhầm bài gốc*! Vì vậy ở V2, chúng em giữ nút bị xóa làm **Cầu nối trung tính (`Neutral Bridge`)** để nối mạch cây mà không làm đảo dấu.  
  Bên phải là cơ chế **Cô lập phân đoạn** ở Trạm 2: khi bình luận cha rất thô lỗ nhưng bình luận con lại trả lời rất lịch sự, nếu ghép chung cặp Cha–Con vào cùng một đầu đọc, sự độc hại của cha sẽ lây sang con. Nhóm tách hai đầu riêng: đầu **Lập trường** đọc cặp `[Cha → Con]` để biết con đang phản hồi ai, còn đầu **Thù địch** chỉ được phép nhìn riêng văn bản của nút Con."

---

### Slide 6 — Trực giác Tầng 1 `SBi-FAGAT`: Tại sao không làm nhòe 2 phe? (`3:30 – 4:15` · 45 giây) · *Hiếu Kiên*
* **[Trên màn hình]:** Đối sánh trực quan bên trái (GCN thường chập thành 1 cục xám) và bên phải (`SBi-FAGAT` tách Cực + và Cực − với `Camp Dipole`).
* **[Lời thoại]:**  
  "Tại sao `SBi-FAGAT` giữ được ranh giới hai phe trên cây nhỏ mà GCN thường lại thất bại? Nhìn vào sơ đồ trực giác này Thầy sẽ thấy ngay:  
  Ở bên trái, GCN thông thường cộng trung bình mọi hàng xóm với dấu dương, nên người ủng hộ (+1) và người phản đối (-1) bị kéo vào nhau, **chập thành một cục xám gần bằng 0**, làm mất sạch tín hiệu tranh cãi.  
  Ở bên phải, `SBi-FAGAT` đặt một **'van đổi dấu' hai kênh** trên mỗi cạnh. Khi đồng tình, van mở dương để kéo hai nút lại gần; khi phản đối, van **đảo dấu** để đẩy hai nút ra hai cực đối lập. Đồng thời, mô hình tách riêng một kênh kích thích để đo độ 'nóng' bất kể dấu âm hay dương — vì cả khen nhiệt tình lẫn chửi gay gắt đều kéo thêm bình luận mới.  
  Thông tin chạy **hai chiều Trên–Xuống và Dưới–Lên**, cuối cùng qua đầu đọc **Camp Dipole** đo khoảng cách giữa hai cực để dự báo mức chia rẽ tương lai."

---

### Slide 7 — Trạm 4 (Tầng 2): Bản đồ Cộng đồng Vĩ mô 13.718 Users (`4:15 – 5:00` · 45 giây) · *Anh Thuyên*
* **[Trên màn hình]:** Hình thực nghiệm gốc `fig5_macro_signed_network.png` bên trái; con số lớn `94.05%` Davis Weak Balance bên phải.
* **[Lời thoại]:**  
  "Khi một cây đơn 20 bình luận chưa đủ chứng minh cộng đồng có đóng kén 'phòng vang' hay không, Trạm 4 chiếu toàn bộ **85.398 tương tác của 13.718 người dùng** VN xuyên suốt 1.500 chủ đề lên một đồ thị xã hội vĩ mô **`[Đã đo thật]`**.  
  Kết quả mang lại một phát hiện xã hội học rất thú vị: diễn đàn `r/vozforums` **không phải là 'phòng vang 2 phe' khép kín** như Twitter chính trị Mỹ. Bằng chứng là chỉ số tương tác khép kín `RWC` mang giá trị âm (**-0,0925**) và `Q_signed` (**0,1988**) không vượt phân phối ngẫu nhiên (`p = 0,333`), tức người dùng giao thoa và tranh cãi chéo cực kỳ nhiều. Nhưng tỷ lệ **Cân bằng yếu Davis đạt 94,05%** (`p = 0,0099`), cùng với việc **68,7%** số tam giác tương tác là tam giác 3 bên cùng đối đầu `(-,-,-)`, cho thấy cộng đồng VN phân rã thành **nhiều phe nhỏ tranh cãi dây chuyền** (`k ≥ 3`).  
  Trên mạng vĩ mô này, nhóm bổ sung mô hình **`CausalTGN-Link`** học suy giảm xung đột theo thời gian để dự báo cả cặp người dùng hoàn toàn mới."

---

### Slide 8 — Quy trình Huấn luyện 5 Seeds, 5 Lớp Chống Rò rỉ & Lý do chọn Mô hình (`5:00 – 5:40` · 40 giây) · *Hiếu Kiên*
* **[Trên màn hình]:** Sơ đồ 4 khối ngang phía trên + bảng 5 dòng lý giải vì sao chọn từng mô hình phía dưới.
* **[Lời thoại]:**  
  "Về kỷ luật thực nghiệm, nhóm áp dụng **5 lớp chống rò rỉ**: khóa cứng $t \le t_K$, dùng duy nhất một phân hoạch chuẩn theo chủ đề/sự kiện (`topic_splits.json`), cô lập cạnh khi kiểm tra chéo, chạy đủ **5 hạt giống ngẫu nhiên** với dừng sớm theo `task_loss`, và kiểm định thống kê *Holm–Bonferroni*.  
  Mỗi thành phần trong hệ thống đều được chọn dựa trên bản chất dữ liệu chứ không chọn cảm tính: **`ViSoBERT`** nắm tiếng lóng Việt (đạt Val F1 `0,7297` trên `UIT-ViHSD`); **`SBi-FAGAT`** tách hai phe trên cây thưa; **`Qwen2.5-3B LoRA`** ở V2 giải quyết ngữ dụng đối tượng bằng một lượt suy luận đơn; **`CausalTGN-Link`** giữ trí nhớ theo thời gian cho người dùng mới; và **`PPI++`** hiệu chuẩn sai lệch nhãn AI bằng tập vàng của con người."

---

### Slide 9 — 5 Quyết định Kỹ thuật Đắt giá (Hành trình V1 → V2) (`5:40 – 6:25` · 45 giây) · *Hiếu Kiên*
* **[Trên màn hình]:** Số `05` lớn bên trái, 5 quyết định thiết kế phương pháp luận & kiến trúc súc tích bên phải.
* **[Lời thoại]:**  
  "Nhìn lại cả quá trình, có **5 quyết định thiết kế đắt giá** định hình nên phiên bản hiện tại — mọi quyết định đều xuất phát từ bằng chứng đo đạc thất bại hoặc giới hạn trên dữ liệu thật:  
  1. **Nâng kiến trúc lên 2 tầng:** Vì nhận ra cây $K=20$ quá thưa để kết luận về cấu trúc cộng đồng nên phải ghép thêm mạng vĩ mô xuyên chủ đề.  
  2. **Cô lập phân đoạn + Neutral Bridge:** Để chặn lây chửi bậy từ cha sang con và chặn lỗi đảo dấu 99,8% qua nút bị xóa.  
  3. **Tự thêm 2 phép thử chống rò rỉ khắc nghiệt:** Ngoài bản chia chuẩn, nhóm chủ động thêm *39-Cluster* và *Temporal Holdout* để tự bóc trần điểm yếu khi từ vựng trôi theo thời gian.  
  4. **Mở khóa cận dưới $\beta$-NLL (`polar_logvar` xuống `-11`):** Phá vỡ nút thắt trước đây khiến mô hình không phân biệt được độ bất định của biến phân cực.  
  5. **Tự kiểm toán và vạch trần lỗi 'chửi bên thứ 3':** Không dừng ở điểm số thô V1, nhóm đi tìm nguyên nhân gốc khiến NLI nhỏ bất lực và quyết định nâng cấp sang Single-Token LoRA ở V2."

---

### Slide 10 — Kết quả Thực nghiệm V1: 3 Điểm thắng & Thừa nhận Sòng phẳng (`6:25 – 7:10` · 45 giây) · *Hiếu Kiên*
* **[Trên màn hình]:** 3 KPI lớn bên trên (`63.41%`, `3/3 PR-AUC`, `-30.8%`), dải hổ phách thừa nhận sòng phẳng bên dưới.
* **[Lời thoại]:**  
  "Đây là toàn bộ kết quả **`[Đã đo thật]`** trên nhánh V1 chuẩn hóa 5 hạt giống:  
  - **Ba điểm thắng rõ rệt:**  
    (1) Đạt **hạng #1** độ chính xác phân loại tin đồn PHEME với **63,41%** (vượt `+17` điểm phần trăm trên mức đoán đa số và vượt cả `Ridge` lẫn `LightGBM`);  
    (2) Dẫn đầu cả **3/3 bài toán cảnh báo sớm tại $K=20$** về `PR-AUC` (dự báo chia rẽ cao, bài lớn $\ge 50$ và bùng nổ $\ge 100$ bình luận);  
    (3) Khi bật bất định $\beta$-NLL cho phép hệ thống **từ chối 30% ca mơ hồ nhất**, sai số quy mô giảm mạnh **-30,8%** trên VN và **-26,6%** trên PHEME, đồng thời can thiệp phản chứng làm dự báo giảm đơn điệu tới **-15,8% SD**, chứng minh van đổi dấu hoạt động đúng cơ chế.  
  - **Và hai điểm chúng em thừa nhận sòng phẳng:** Trên cây quá nông hoặc khi thời gian trôi (`VN Temporal`), `Ridge` và `LightGBM` vẫn rất mạnh (`R²_size 0,3051`); đặc biệt trong phép thử cắt bỏ V1, việc **tắt tín hiệu cạnh (`w/o Edge`, `0,0763`) lại nhỉnh hơn bản đầy đủ (`0,0721`)**. Phát hiện nghịch lý này dẫn thẳng tới màn chẩn đoán ở Slide tiếp theo."

---

### Slide 11 — Cao trào Chẩn đoán (Obsidian): Vì sao buộc nâng cấp V2? (`7:10 – 7:55` · 45 giây) · *Anh Thuyên*
* **[Trên màn hình]:** Nền tối Obsidian, biểu đồ chẩn đoán gốc bên trái + 4 bằng chứng bên phải (tính cả `mDeBERTa-v3 6k FAIL`).
* **[Lời thoại]:**  
  "Tại sao tắt cạnh đi mô hình lại nhỉnh hơn? Kết quả kiểm toán **`[Đã đo thật]`** đã bắt đúng thủ phạm ở khâu gán nhãn cạnh NLI V1:  
  - Thứ nhất, **57,1%** câu bình luận ủng hộ nhưng chửi bên thứ ba bị NLI V1 lật ngược thành phản đối; tính trên toàn tập dữ liệu, tới **62,97%** cạnh có tính công kích ($h \ge 0,5$) bị đẩy sai cực!  
  - Thứ hai, khi nhóm thử vá bằng bộ định tuyến luật *HostilityRouter*, nó chỉ cứu được đúng **1/53 ca** và làm `κ` tụt từ `0,1000` xuống `0,0975`.  
  - Thứ ba, mọi nỗ lực dùng mô hình nhỏ đều thất bại: chuyển giao `ViANLI` bị âm (`κ = -0,036`), chưng cất 3k sụp trên Test (`κ = 0,124`), và **ngay cả khi train lại toàn phần `mDeBERTa-v3` (279M tham số) trên đủ 6.000 cặp sạch V2**, mô hình vẫn **FAIL cứng** trên Test-120 (`κ = 0,1354`, tương quan 30 cây âm `-0,0325`, lỗi đảo cực vọt lên **85,7%**).  
  - Hình ảnh thực tế trên bài báo VnExpress *VinFast Kinet vs Dat Bike Quantum S1* chứng minh rõ nhất: tranh luận hai phe xe điện rõ rệt (`0,677`), nhưng NLI V1 quy toàn bộ về trung tính nên chỉ chấm ra **`0,090`**!"

---

### Slide 12 — Bước nhảy V2: Kết quả Đã đạt vs Mục tiêu Dự kiến (`7:55 – 8:40` · 45 giây) · *Anh Thuyên*
* **[Trên màn hình]:** Chia 2 cột rạch ròi: Trái màu Teal `[ĐÃ ĐẠT THẬT V2]` vs Phải màu Hổ phách `[MỤC TIÊU DỰ KIẾN V2 + CĂN CỨ]`.
* **[Lời thoại]:**  
  "Để giải quyết tận gốc vấn đề ngữ dụng, ở nhánh V2 chúng em chuyển sang **tinh chỉnh đơn token `[A, B, C]` bằng LoRA trên `Qwen2.5-3B-Instruct`**. Nhìn lên hai cột rạch ròi trên màn hình:  
  - Bên trái là những gì nhóm **`[Đã đo thật]`**:  
    (1) **EN V2 `Qwen2.5-3B` LoRA đã chính thức PASS cổng Go/No-Go** trên 1.675 cặp Test RumourEval (`κ = 0,3253`, `Macro-F1 = 0,5313`, độ chính xác `86,45%`), vượt xa V1 (`κ = -0,0149`);  
    (2) **VN `Qwen2.5-3B` LoRA vừa hoàn tất Epoch 2.0 (337/337 bước, 0 lỗi)** với kết quả Validation rất sáng: **`val_κ = 0,5357` và `val_F1 = 0,6895`** — bỏ xa mức FAIL `0,1354` của `mDeBERTa` 6k;  
    (3) Pilot Target-Aware trên 140 cặp cũng chứng minh lỗi đảo cực giảm từ **57,1% về 0%**, đồng thời Tầng 2 `CausalTGN-Link` dẫn đầu 3/3 chỉ số người dùng mới trên VN (`PR-AUC 0,8333`).  
  - Bên phải là **`[Mục tiêu dự kiến V2 + căn cứ]`**: Chúng em đặt ngưỡng cứng Test VN `κ ≥ 0,40, r ≥ 0,25` (kỳ vọng `κ ≥ 0,55, ρ ≥ 0,45` dựa trên mốc `val_κ = 0,5357`). Chỉ sau khi vượt cổng mới chấm lại toàn tập, áp dụng **`PPI++` trên tập độc lập 11.974 cặp** để sửa lệch nhãn máy, và tái chứng minh bản `SBi-FAGAT Full` vượt `w/o Edge`."

---

### Slide 13 — Hệ thống Demo Web 3 Tab (`8:40 – 9:20` · 40 giây) · *Hiếu Kiên*
* **[Trên màn hình]:** Ảnh chụp Web Demo thực tế bên phải (`demo_live_preview.png`), 3 Tab bên trái.
* **[Lời thoại]:**  
  "Toàn bộ khung mô hình hai tầng đã được nhóm đóng gói thành ứng dụng **Demo Web cục bộ 3 Tab** tại `127.0.0.1:8765`, với nguyên tắc minh bạch tuyệt đối giữa **AI chạy thật** và **Mô phỏng V2**:  
  - **Tab 1** nạp song song hai trọng số thật là `best_sbifagat_vn.pt` và `best_sbifagat_vn_unc.pt` ($\beta$-NLL) trên 10 bài Test VN thật, hoặc kéo trực tiếp bình luận báo chí sống từ VnExpress, Dân Trí, Tuổi Trẻ, Guardian, Hacker News cùng bộ quét Mega-Thread 10.000 bình luận.  
  - **Tab 2** hiển thị bản đồ cộng đồng 13.718 người dùng, cầu nối tác giả từ Tab 1 sang mạng vĩ mô và bảng đối sánh đầy đủ 11 mô hình Tầng 2.  
  - **Tab 3** minh họa trực quan van đổi dấu `SBi-FAGAT` giữ tách hai phe (`1,78` so với `0,26` của GCN thường), đối chứng 3 ca lỗi V1–V2, và phòng thí nghiệm tương tác `PPI++`."

---

### Slide 14 — Tổng kết 4 Đóng góp & Mời trải nghiệm Demo (`9:20 – 10:00` · 40 giây) · *Hiếu Kiên*
* **[Trên màn hình]:** Nền tối Obsidian, 4 đóng góp cốt lõi bên trái, lời mời Demo trực tiếp bên phải.
* **[Lời thoại]:**  
  "Tổng kết lại, Nhóm 11 xin đóng góp 4 giá trị chính:  
  1. **Khung hai tầng `SBi-FAGAT` & `CausalTGN-Link`** liên kết dự báo sớm $K=20$ với mạng người dùng vĩ mô xuyên chủ đề.  
  2. **Kỷ luật chống rò rỉ 5 giao thức & bất định $\beta$-NLL**, cho phép từ chối ca mơ hồ để giảm **-30,8%** rủi ro sai số quy mô.  
  3. **Phát hiện xã hội học trên diễn đàn VN:** Chứng minh cộng đồng tranh cãi đa phe dây chuyền (`Davis 94,05%`) chứ không đóng kén 2 cực (`RWC -0,0925`).  
  4. **Chẩn đoán gốc & Bước nhảy V2 đã kiểm chứng:** Dual-Human IAA (`QWK 0,7283`), EN V2 PASS (`κ 0,3253`), và VN `Qwen2.5-3B` Epoch 2.0 (`val_κ 0,5357`).  
  Phần trình bày của Nhóm 11 xin tạm dừng tại đây. Chúng em kính mời Thầy và Hội đồng xem **Demo Web trực tiếp trong 2 phút** và đặt câu hỏi phản biện cho nhóm ạ!"

---

## Phần B: Kịch bản Demo Trực tiếp 2 Phút (`Tab 1 → Tab 2 → Tab 3`)

> [!IMPORTANT]
> **Chuẩn bị trước khi bấm Alt+Tab sang trình duyệt (`http://127.0.0.1:8765/`):**
> 1. Khởi động server trước buổi bảo vệ ít nhất 1 phút để dòng trạng thái góc phải trên chuyển xanh: **`AI chạy thật · Sẵn sàng`** (và kiểm tra `β-NLL: Tin cậy cao` hiển thị bình thường).
> 2. Mở sẵn tab trình duyệt ở mức zoom 100%, chuẩn bị sẵn mạng (nếu mất mạng vẫn chạy mượt 100% ở phần **10 bài kiểm chứng thật**, **Preset 42 BL**, **Tab 2** và **Tab 3**).

### Bước 1 — Tab 1: Phân tích Bài viết & Dự báo sớm (`0:00 – 0:50`) · *Hiếu Kiên*
1. **Mặc định vừa mở (`vn_1mll5hs`):** Chỉ ngay vào 3 điểm:
   - Huy hiệu xanh **`AI chạy thật V1 + β-NLL`** (`cross_encoder_loaded = true`, đọc từ `data/processed/vn/nlp_features.pt` + checkpoint `best_sbifagat_vn.pt` & `best_sbifagat_vn_unc.pt`).
   - Thẻ giữa (*Dự báo quy mô che từ BL #21*): *"Mô hình chỉ nhìn 20 bình luận đầu và dự báo `~37,8` bình luận, trong khi thực tế sau cùng là `34` bình luận — khớp sát, độ tự tin $\beta$-NLL đạt mức **Tin cậy cao**."*
   - Đổi nhanh sang một bài *"Bùng nổ quy mô lớn (Ca khó)"* trong dropdown (ví dụ `vn_1nkddei`: dự báo `62,7` vs thực tế `307`): chỉ ra $\beta$-NLL lập tức cảnh báo **`Ca khó — nên xem tay`** thay vì đoán liều.
2. **Bấm chế độ `Dán link / Văn bản` → Bấm nút `Thử nhanh: VnExpress VinFast vs Dat Bike` (hoặc `Mẫu 42 BL (AI)` nếu phòng mất mạng):**
   - Nếu có mạng, máy kéo trực tiếp 143 bình luận thật từ VnExpress, hiển thị huy hiệu **`Ngoài miền học (Báo chí · Mô hình học trên Reddit VN)`**, tóm tắt 2 luồng *VinFast Kinet (46)* vs *Dat Bike Quantum S1 (38)*, và chỉ ra trên cây: bình luận màu xanh lá (tán thành), đỏ (phản đối), mở nhanh mục *"Soi sâu Hội đồng"* cho thấy thống kê *Path Contraction* bảo toàn câu ngắn `"Đồng ý"`, `"Phản đối"`.

### Bước 2 — Tab 2: Bản đồ Cộng đồng & Cầu nối Vĩ mô (`0:50 – 1:25`) · *Hiếu Kiên*
1. Quay lại một bài mẫu thật VN ở Tab 1 → bấm nút **`Xem tác giả trên Tầng 2 →`** (hoặc bấm thẳng sang **`2. Bản đồ Cộng đồng`**).
2. Chỉ vào **Cầu nối tác giả** và **4 thẻ KPI**: *"Những người bình luận trong bài viết đơn lẻ này được nối trực tiếp vào mạng lưới **13.718 users** xuyên suốt 1.500 bài VN. Nhìn chỉ số `RWC = -0,0925` (âm = giao thoa mở, không phòng vang) và `Davis = 94,05%` (đa phe dây chuyền)."*
3. Lướt xuống **Bảng đối chiếu 11 mô hình** (đã có `CausalTGN-Link` nổi bật) và bấm mở nhanh 1 giây dòng *"Xem diễn giải kiểm định thống kê & giới hạn dữ liệu"* để thể hiện sự minh bạch (`0/24` chưa đạt Holm–Bonferroni trên nhãn V1 nhiễu).

### Bước 3 — Tab 3: Cơ chế & Nâng cấp V2 (`1:25 – 2:00`) · *Anh Thuyên*
1. Bấm sang **`3. Cơ chế & Nâng cấp V2`**: chỉ vào huy hiệu **`Trực quan cơ chế & Mô phỏng V2 trên Pilot thật`** (minh bạch tách biệt khỏi chữ *AI chạy thật* ở Tab 1).
2. **Bấm 3 nút ở Mục 2** (`Trước truyền tin` → `Sau GCN thường` → `Sau SBi-FAGAT`):  
   *"Thầy nhìn trên không gian vector thật của cây 5 nút: ban đầu khoảng cách 2 phe là **`1,792`**. Qua GCN thường, hai phe sập tụt `-85,4%` xuống chỉ còn **`0,262`**. Còn qua van đổi dấu của `SBi-FAGAT`, khoảng cách giữ nguyên **`1,782` (bảo toàn 99,4%)**."*
3. Kéo nhanh xuống **Mục 3** (chỉ 3 ca thực tế: *chửi bên thứ 3*, *mỉa mai VOZ*, *VnExpress xe điện*, và bảng tổng kết có **`EN Qwen2.5-3B LoRA PASS`** + **`VN Qwen2.5-3B ep2.0 val_κ = 0,5357`**) rồi kéo thanh trượt **Tương quan Teacher–Người ($r$)** ở **Mục 4 (`Phòng thí nghiệm PPI++`)** từ `0,65` xuống `0,05`:  
   *"Đây là mô phỏng gọi hàm `ppi_mean_ci` thật trên 2 tập mẫu RNG độc lập: khi Teacher tốt (`r=0,65`), PPI++ thu hẹp khoảng tin cậy mà không lệch khỏi giá trị thật; còn nếu Teacher tệ (`r→0`), hệ số tin cậy $\lambda^* \to 0$ tự động khóa lại để bảo vệ ước lượng!"*
