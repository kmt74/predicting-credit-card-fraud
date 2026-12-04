# Báo cáo tổng kết môn học: Dự đoán gian lận thẻ tín dụng

**Dự án:** [Kaggle Playground Series S6E11 — Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11)
**Thời gian thực hiện:** tháng 11 – 01/12/2026
**Thành viên nhóm (3 người):** Khúc Minh Tiến · Châu Nguyễn Tố Trinh · Trần Cẩm Sơn

---

## Tóm tắt

Nhóm tham gia cuộc thi Kaggle Playground Series S6E11 với bài toán xếp hạng các giao dịch thẻ tín dụng theo xác suất gian lận, đánh giá bằng ROC-AUC. Từ baseline LightGBM, nhóm phát triển qua 11 phiên bản pipeline (V1–V11), thử nghiệm ba lớp kỹ thuật — biểu diễn dữ liệu, mô hình thành phần và kết hợp dự đoán — đồng thời xây dựng một quy trình kiểm định chặt (chia dữ liệu DEV/SELECT/AUDIT, out-of-fold, freeze trước khi đánh giá).

**Kết quả cuối cùng: phiên bản V11 đạt public AUC 0.95295 và private AUC 0.94864 — cao nhất của nhóm trên cả hai bảng xếp hạng**, vượt đối chứng lịch sử V4 logistic-rank (+0.00149 public, +0.00019 private) và V10 (+0.00189 public, +0.00041 private). Trên private leaderboard chung cuộc, nhóm (đội *mullet*) xếp **hạng 705** với 42 submission, tăng 193 hạng so với vị trí trên public leaderboard. Toàn bộ kết quả được truy vết bằng nguồn: 42 submission trong snapshot leaderboard, manifest điểm số, hash artifact và tài liệu hướng dẫn tái lập.

---

## 1. Giới thiệu và mục tiêu

### 1.1. Bài toán

Bài toán yêu cầu dự đoán xác suất một giao dịch là gian lận trên dữ liệu bảng có nhãn mất cân bằng, rồi xếp hạng các giao dịch trong tập kiểm tra. Chỉ số đánh giá là ROC-AUC trên hai phần test riêng biệt: public leaderboard (hiển thị trong khi thi) và private leaderboard (chỉ công bố sau khi cuộc thi kết thúc — đây mới là căn cứ xếp hạng chung cuộc).

### 1.2. Mục tiêu của nhóm

1. Xây dựng pipeline dự đoán hoàn chỉnh, chạy được trên Kaggle (GPU T4×2), tái lập được từ raw CSV của cuộc thi.
2. Cải thiện dần điểm số bằng các kỹ thuật có kiểm chứng, thay vì tăng số mô hình theo trực giác.
3. Đánh giá trung thực trên cả public và private leaderboard, ghi nhận cả kết quả âm của các hướng thử nghiệm.
4. Tổ chức repo để mọi kết quả đều truy vết được nguồn: điểm nào do ai nộp, sinh từ version nào, bằng chứng nào xác nhận.

### 1.3. Dữ liệu

Cuộc thi cung cấp `train.csv` (699.960 dòng có nhãn), `test.csv` và `sample_submission.csv`. Điểm đáng chú ý của dữ liệu khiến nhóm chọn hướng kỹ thuật riêng:

- **Giá trị số có cấu trúc lexical/chữ số:** nhiều giá trị mang phần lẻ, tiền tố/hậu tố có ý nghĩa — vì vậy pipeline đọc CSV dạng chuỗi để bảo toàn exact values và khai thác đặc trưng digit/lexical thay vì chỉ coi là số thực.
- **Biến phân loại có tính phân cấp:** mã hóa theo exact key, digit, joint key và phân cấp cha–con (exact → cent/magnitude → parent) cho phép khai thác tín hiệu ở nhiều độ mịn.
- **Mất cân bằng nhãn:** yêu cầu thận trọng với phép đo và hàm mục tiêu của từng mô hình.

Vì ROC-AUC chỉ phụ thuộc thứ hạng, nhiều kỹ thuật của nhóm hoạt động trên không gian rank/logit của dự đoán thay vì xác suất thô.

---

## 2. Phương pháp

### 2.1. Kiến trúc pipeline

Pipeline gồm sáu bước, thống nhất qua các phiên bản về sau:

1. **Kiểm tra dữ liệu và chia tập:** kiểm hash/schema/ID/thứ tự, nhóm dòng trùng lặp; chia DEV/SELECT/AUDIT xấp xỉ 90/5/5. SELECT dùng để chọn mô hình, AUDIT đóng băng và chỉ đọc sau khi đã chốt để đối chiếu độc lập.
2. **Xây dựng đặc trưng:** vocab target-free trên train+test; mọi rates/counts/priors/knots/OHE/scaler chỉ fit trên phía training (tránh rò rỉ nhãn).
3. **Huấn luyện base models:** bank mô hình đa dạng (chi tiết mục 2.3).
4. **Tạo dự đoán out-of-fold (OOF):** OOF là đầu vào cho mọi phép chọn ensemble.
5. **Chọn ensemble:** candidates gồm singles, means, greedy, bagged greedy, regularized rank-logit ridge; chọn theo meta-CV rồi SELECT chốt chính sách suy diễn (fold/full/half).
6. **Huấn luyện cuối và xuất submission:** retune/crossfit/refit toàn bộ dữ liệu sau khi đã freeze; xuất submission kèm manifest, hash và các file phục vụ resume.

### 2.2. Ba lớp cải tiến

Nhóm tổ chức thử nghiệm theo ba lớp, mỗi lớp giải quyết một vấn đề khác nhau:

- **Biểu diễn dữ liệu:** đặc trưng lexical/digit/joint/pooled/counts, phân cấp cha–con với shrinkage, sparse spline trên các cột liên tục và one-hot cho giá trị hiếm. Mục tiêu là giúp mô hình nhận ra cấu trúc trong giá trị của dữ liệu.
- **Mô hình thành phần:** GLM (exact/digit/joint/hierarchical), sparse spline additive, LightGBM (raw/digit/residual), XGBoost residual, CatBoost native/encoded, global pairwise ranker; teacher crossfit và residual learners học phần tín hiệu còn lại. Mục tiêu là tạo các cách xếp hạng bổ sung nhau.
- **Kết hợp dự đoán:** probability/logit/rank blend, logistic stacking, greedy/bagged ensemble cân bằng theo họ mô hình, và lớp hiệu chỉnh thứ hạng có gate (chỉ chấp nhận correction khi gain dương, CI lower > 0 và ít nhất 80% fold tăng). Mục tiêu là khai thác tín hiệu có ích giữa các thành phần.

### 2.3. Bank mô hình của phiên bản cuối (V11)

Mặc định **14 recipes**: 5 GLM, 1 sparse spline/OHE additive, 4 LightGBM (gồm 2 residual-teacher), 1 residual XGBoost, 2 CatBoost, 1 global-query pairwise XGB ranker. TabM (neural, FP32) là recipe thứ 15 tùy chọn, mặc định tắt. Mỗi recipe có single-model candidate riêng và cơ chế exclude-family để mô hình yếu không bắt buộc góp vào ensemble cuối.

Hyperparameter search tối đa 8 trials/mô hình với time cap, 5 base folds, 3 inner folds cho encoder/teacher; early stopping chọn budget; toàn bộ chạy lại (retune + full refit) trên 100% dữ liệu sau khi freeze AUDIT.

### 2.4. Quy tắc trung thực của nhóm

Trong suốt dự án, nhóm áp dụng các quy tắc:

- **Không nạp prediction/điểm của người khác vào thành tích nhóm.** Bản V7 (tái tạo prediction công khai) đã bị gỡ khỏi repo và scoreboard.
- **Private là đánh giá hậu kiểm:** sau khi private công bố, không tinh chỉnh lại trọng số/threshold theo private rồi gọi đó là đánh giá độc lập.
- **Mọi con số trong báo cáo đều có nguồn:** ảnh leaderboard, JSON manifest, hash archive; các tuyên bố chưa đủ bằng chứng được ghi rõ là "chưa xác nhận".

---

## 3. Quá trình phát triển theo phiên bản

| Giai đoạn | Phiên bản | Nội dung chính | Kết quả |
|---|---|---|---|
| Tuần 1 | V1–V2 | Baseline LightGBM/XGBoost/CatBoost; thử spline | LightGBM được chọn làm đối chứng |
| Tuần 1–2 | V3 | Digit/value target encoding, crossfit features; ensemble tree-mix, logistic/ExtraTrees stacking | LightGBM 0.95119/0.94763; tree-mix private +0.00028 |
| Tuần 2 | V4 | Bank 144 components: GLM, residual boosters, MLP128/512; logistic-rank/logit stack | logistic-rank 0.95146/0.94845 (+0.00082 private so V3) |
| Tuần 3 | V5 | Neural mở rộng: Periodic NN, ResNet; gate giữ anchor V4 | Anchor giữ nguyên; neural riêng yếu hơn nhiều |
| Tuần 3–4 | V6/V6.2/LONG | Hướng thay thế trên CPU: encoded residual, hierarchical shrinkage, sparse spline, EBM; smoke/pilot cục bộ | Chưa có submission Kaggle xác nhận; bài học đưa vào V11 |
| Tuần 4 | V8 | Hậu xử lý rank fusion trên prediction bank có sẵn | Challenger 0.95151, zones-only 0.95153 public; gate giữ anchor |
| Tuần 4 | V10 | Fresh train toàn bộ: lexical keys, crossfit teacher, 15 họ mô hình | 0.95106/0.94823 — chưa vượt V4 |
| Cuối kỳ | V11 | Tổng hợp các thành phần đã chứng minh giá trị qua các version | **0.95295/0.94864 — cao nhất của nhóm** |

Sprint cuối (24–29/11/2026) tổ chức theo 12 task cho 3 người: mỗi người một hướng khảo sát (feature/encoding mới; RealMLP/EBM/TabPFN; greedy selection/multi-level stack) rồi luân phiên chạy thực nghiệm, ablation, robustness, final train và nộp bài. Kết quả V11 được nộp trước deadline 01/12/2026.

Thiết kế V11 là bước "tổng kết có chọn lọc": giữ precision/lexical features và boosting từ V3/V4; bài học representation và contribution từ V5; inner-crossfit teacher và residual offset từ V6.2; hierarchical shrinkage, sparse spline, bagged greedy từ LONG; correction gate từ V8; quy trình roles/HPO/resume/hash từ V10.1.1 — nhưng train lại hoàn toàn từ raw, không dùng lại cache hay prediction cũ.

---

## 4. Kết quả

### 4.1. Bảng kết quả chính

| Phiên bản | Public AUC | Private AUC |
|---|---:|---:|
| V3 LightGBM | 0.95119 | 0.94763 |
| V3 tree-mix ensemble | 0.95101 | 0.94791 |
| V4 logistic-rank | 0.95146 | 0.94845 |
| V5 (giữ anchor V4) | 0.95146 | 0.94845 |
| V8 challenger | 0.95151 | Chưa có |
| V8 zones-only | 0.95153 | Chưa có |
| V10 | 0.95106 | 0.94823 |
| **V11 (kết quả cuối)** | **0.95295** | **0.94864** |

File `submission_ver11.csv` đạt điểm cao nhất trên cả hai cột trong 42 submission của nhóm. So với V4 logistic-rank, mức tăng là **+0.00149 public / +0.00019 private**; so với V10, là **+0.00189 / +0.00041**.

### 4.2. Kết quả chung cuộc trên Kaggle

Sau khi cuộc thi đóng, private leaderboard xác nhận submission được chọn của nhóm (đội *mullet*): **hạng 705, private AUC 0.94864, tổng cộng 42 submissions**. Điểm private khớp với kết quả V11 đã ghi trong snapshot leaderboard nội bộ, xác nhận submission cuối cùng được chọn đúng phiên bản tốt nhất của nhóm. So với vị trí trên public leaderboard, đội **tăng 193 hạng** (từ hạng 898 xuống hạng 705) — kết quả cuối tăng vọt đúng với chiến lược chọn mô hình theo private thay vì tối ưu public score.

### 4.3. So sánh chi tiết theo phiên bản

**V3 — giá trị của ensemble chỉ hiện rõ trên private.** LightGBM dẫn đầu public (0.95119) nhưng tree-mix và logistic stacking lại vượt LightGBM trên private (0.94791 và 0.94790 so với 0.94763). Ngược lại, mean/logit mean của toàn bộ mô hình thấp hơn baseline ở cả hai cột — trung bình đều không thay cho học trọng số.

**V4 — cải thiện prediction bank là bước tiến lớn nhất.** Logistic-rank đạt private 0.94845, +0.00082 so với LightGBM V3 và +0.00017 so với XGBoost V4 (single tốt nhất). Đáng chú ý: MLP512 hơn MLP128 trên public nhưng thấp hơn trên private — tăng kích thước mạng không đem lại lợi ích nhất quán.

**V5/V8 — các hướng mở rộng chưa tạo ra thành phần mới đủ mạnh.** Các nhánh neural riêng lẻ (Periodic 0.94187–0.94235, ResNet 0.93867–0.93891 private) thấp hơn anchor 0.94845 rất nhiều; hậu xử lý rank fusion chỉ dịch chuyển public ~0.00005. Cả hai hướng đều được ghi nhận trung thực là chưa thành công trong cấu hình đã thử.

**V10 — pipeline mới chưa chắc vượt đối chứng.** Dù đa thành phần hơn, V10 private 0.94823 thấp hơn V4 0.00022. Bài học: hiệu quả phải được xác nhận ở submission cuối, không phải ở số lượng kỹ thuật có trong code.

**V11 — tổng hợp chọn lọc mang lại kết quả tốt nhất.** V11 là phiên bản duy nhất nâng đồng thời cả public và private lên mức cao nhất của nhóm. Mức tăng private (+0.00019 so V4) nhỏ hơn nhiều mức tăng public (+0.00149), nên giá trị của V11 nằm ở việc vượt đối chứng trên cả hai chỉ số, không phải ở đỉnh public score.

### 4.4. Hiện tượng public–private gap

Toàn bộ 42/42 submission đều có private thấp hơn public (gap trung bình khoảng +0.003–0.005). Hai bảng xếp hạng đảo thứ tự các mô hình gần điểm nhau (V3 là ví dụ rõ nhất). Đây là lý do nhóm coi private là căn cứ đánh giá cuối và không tinh chỉnh theo public score — kinh nghiệm cốt lõi của dự án này.

---

## 5. Bài học kỹ thuật

1. **Đánh giá đồng thời public và private.** Chọn mô hình chỉ theo public có thể chọn nhầm; thứ tự có thể đảo khi mở private.
2. **Ưu tiên tín hiệu bổ sung hơn số lượng mô hình.** V4 rank-meta vượt các single models; mean blend V3 kéo thấp baseline. Chất lượng thành phần và cách học trọng số quan trọng hơn việc thêm mô hình.
3. **Tăng độ phức tạp phải đi kèm đóng góp đo được.** MLP512, Periodic, ResNet và pipeline 15 họ mô hình của V10 đều chưa chứng minh lợi ích so với đối chứng trong cấu hình đã thử.
4. **Tách cải thiện pipeline khỏi cải thiện kết quả.** V10 nâng cấp hạ tầng nhưng không vượt V4; phải đến V11 — nơi các thành phần được chọn lọc theo bằng chứng — kết quả mới tăng.
5. **Quy trình kiểm định quyết định độ tin cậy.** Chia DEV/SELECT/AUDIT, freeze trước khi đánh giá, gate có CI và fold-stability là điều kiện để một cải thiện được nhận vào submission cuối.

---

## 6. Phân công nhóm

Nhóm ba thành viên, làm việc trên repo Git chung với quy trình review qua pull request. Sprint cuối phân công như sau (24–29/11/2026, 18 giờ chủ động/người):

| Thành viên | Khảo sát | Thực nghiệm | Chạy cuối |
|---|---|---|---|
| Khúc Minh Tiến | Feature/encoding mới | Baseline mới, ablation theo hướng mới | Robustness, freeze candidate |
| Sơn Trần | RealMLP/EBM/TabPFN | Booster baseline, tuning/OOF | Final train/inference |
| Trinh | Greedy selection/multi-level stack/dynamic selection | Chẩn đoán ensemble từ V4 output, so sánh phương pháp mới/cũ | Final ensemble, đối chiếu Kaggle |

Trước đó, các version V3/V4 do nhóm cùng phát triển và luân phiên nộp submission để theo dõi leaderboard; kết quả V10 và V11 được nộp bởi Sơn Trần và Khúc Minh Tiến. Repo duy trì toàn bộ notebook, report, manifest và kế hoạch để ba người cùng truy vết kết quả.

---

## 7. Kết luận và hướng phát triển

Nhóm đã hoàn thành mục tiêu: xây dựng được pipeline hoàn chỉnh, cải thiện kết quả có kiểm chứng từ baseline LightGBM (private 0.94763) lên V11 (private 0.94864), và tổ chức repo để mọi kết quả đều truy vết được nguồn. **Submission cuối cùng được chọn là V11: public 0.95295, private 0.94864 — hạng 705 trên private leaderboard chung cuộc (đội mullet).**

Hướng phát triển tiếp theo nếu tiếp tục dự án:

- **Ablation từng thành phần V11** (teacher/feature/ensemble/correction) để quy mức tăng điểm cho từng kỹ thuật — hiện chưa có ablation từ run nộp cuối.
- **Kiểm định độ ổn định qua nhiều split** để tách cải thiện thật khỏi may rủi của một split.
- **Hoàn thiện truy vết submission** (Kaggle submission ID, timestamp, SHA-256, run manifest) cho các submission chính.

## Phụ lục A: Tái lập kết quả

1. Mở [notebook V11](../notebooks/v11_own_final_pipeline_no_llm.ipynb) trên Kaggle.
2. Thêm dữ liệu cuộc thi (`train.csv`, `test.csv`, `sample_submission.csv`).
3. Chọn GPU T4×2, bật Internet, giữ `MODE="FULL"`, Run All.
4. Lấy `v11_run/submission.csv` khi run hoàn tất; giữ toàn bộ output để resume và phân tích.

Chi tiết vận hành: [Hướng dẫn V11](guides/V11_FINAL_GUIDE.md) · [Quy trình kiểm định](development/VALIDATION_PROTOCOL.md).

## Phụ lục B: Tài liệu và cấu trúc repo

| Nội dung | Vị trí |
|---|---|
| Báo cáo kết quả chi tiết | [OUTPUT_RESULTS.md](OUTPUT_RESULTS.md) |
| Danh mục 16 hướng thí nghiệm | [EXPERIMENT_INDEX.md](EXPERIMENT_INDEX.md) |
| Phụ lục submission và phép so sánh | [reports/leaderboard/2026-12-01/](../reports/leaderboard/2026-12-01/) |
| Kế hoạch kỹ thuật và sprint | [planning/](../planning/) |
| Notebook theo phiên bản | [notebooks/](../notebooks/) |
| Kiểm thử pipeline | [tests/](../tests/) |

Nguồn số liệu: điểm leaderboard từ snapshot 01/12/2026 (42 submissions, kèm SHA-256 trong `submissions.json`); metric nội bộ từ các manifest trong `reports/`. Các giới hạn về bằng chứng (điểm làm tròn 5 chữ số, chưa có CI cho chênh lệch private, chưa có ablation run cuối) được ghi đầy đủ trong [phụ lục kỹ thuật](../reports/leaderboard/2026-12-01/TECHNICAL_NOTES.md).
