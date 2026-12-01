# Báo cáo đánh giá cuối kỳ: public và private leaderboard

Ngày cập nhật: **01/12/2026**. Phạm vi: các submission hiển thị trong [PDF nguồn](../reports/leaderboard/2026-12-01/All_sub_ml.pdf), đối chiếu với các report SELECT/AUDIT đã lưu. Metric là ROC-AUC; số cao hơn tốt hơn.

## 1. Kết quả chính và cách đọc bằng chứng

| Phiên bản | Public | Private |
|---|---:|---:|
| V3 LightGBM | 0.95119 | 0.94763 |
| V3 ensemble | 0.95101 | 0.94791 |
| V4 logistic-rank | 0.95146 | 0.94845 |
| V5 | 0.95146 | 0.94845 |
| V8 challenger | 0.95151 | Chưa có |
| V8 zones-only | 0.95153 | Chưa có |
| V10 | 0.95106 | 0.94823 |
| V11 | **0.95295** | **0.94864** |

`submission_ver11.csv` có **public 0.95295, private 0.94864**, cao nhất trên cả hai cột trong 42 dòng hiển thị. So với V4 logistic-rank lịch sử (0.95146 / 0.94845), mức tăng là **+0.00149 public nhưng chỉ +0.00019 private**. So với submission được chọn còn lại (0.95157 / 0.94846), tăng **+0.00138 public / +0.00018 private**. Đây là mức tăng điểm quan sát được; chưa có nhãn private để kiểm định chênh lệch.

Nguồn mới được giữ nguyên, SHA-256 và toàn bộ 42 dòng có trong [submissions.json](../reports/leaderboard/2026-12-01/submissions.json); phép trừ được lưu ở [comparisons.json](../reports/leaderboard/2026-12-01/comparisons.json). PDF đặt **Private Score bên trái, Public Score bên phải**; các bảng báo cáo chủ động đảo thành public rồi private và ghi nhãn rõ.

Các mã S01-S42 là thứ tự dòng do báo cáo đặt, không phải submission ID của Kaggle. Mốc `5d ago`, `21d ago` là chữ hiển thị trong PDF, không tự quy đổi thành timestamp chính xác. Không có vị trí xếp hạng, kích thước public/private split hoặc private labels trong nguồn, nên không suy ra thứ hạng chung cuộc hay CI.

**Hai cấp bằng chứng:** điểm của file nộp đã quan sát được; nhưng việc file đó sinh từ source/config/checkpoint nào vẫn cần run manifest và hash prediction để xác nhận. Riêng tên `submission_ver11.csv` hỗ trợ nhận diện V11 ở mức tên file, chưa chứng minh bản `v11-final-1.0` đã chạy đủ 14 recipe/full refit. Trạng thái vận hành FULL của release vẫn chờ artifact. Không gán điểm này cho V10.

## 2. V3: single model và ensemble đổi thứ tự khi xem private

Đối chứng trong bảng là S37 LightGBM V3. Tên tree-mix được liên hệ với S40 bằng public 0.95101 và [frozen choice V3](../reports/results/V3/frozen_choice.json); chưa có hash submission để chứng minh exact lineage.

| Dòng / submission | Public AUC | Private AUC | Public - private | Δ private so đối chứng |
|---|---:|---:|---:|---:|
| S37 `submission_lightgbm.csv` | 0.95119 | 0.94763 | +0.00356 | +0.00000 |
| S40 `Mullet Ver1 - Version 3` | 0.95101 | 0.94791 | +0.00310 | +0.00028 |
| S34 `submission_logistic_C1.0.csv` | 0.95098 | 0.94790 | +0.00308 | +0.00027 |
| S35 `submission_logistic_C0.1.csv` | 0.95098 | 0.94790 | +0.00308 | +0.00027 |
| S36 `submission_logistic_C0.01.csv` | 0.95097 | 0.94789 | +0.00308 | +0.00026 |
| S38 `submission_extra_trees_stack.csv` | 0.95096 | 0.94783 | +0.00313 | +0.00020 |
| S32 `submission_mean.csv` | 0.95034 | 0.94715 | +0.00319 | -0.00048 |
| S33 `submission_logit_mean.csv` | 0.95055 | 0.94728 | +0.00327 | -0.00035 |
| S39 `submission_catboost.csv` | 0.95026 | 0.94733 | +0.00293 | -0.00030 |
| S31 `submission_spline.csv` | 0.94475 | 0.94066 | +0.00409 | -0.00697 |

**Kết luận V3:** LightGBM đứng trên các ensemble này ở public, nhưng tree-mix và logistic stack lại đứng trên LightGBM ở private. Tree-mix chênh **-0.00018 public / +0.00028 private**; logistic C1.0 chênh **-0.00021 / +0.00027**. Vì vậy kết luận lịch sử “ensemble V3 thua LightGBM trên public” vẫn đúng cho public, nhưng không thể dùng nó để kết luận ensemble V3 kém trên private hoặc không có giá trị.

Equal mean và logit mean vẫn dưới LightGBM ở cả hai cột; thêm spline yếu với trọng số đều không giúp bank này. Điều này ủng hộ việc học trọng số/stack có kiểm soát hơn là trung bình mọi model. Điểm private cũng không xóa selection bias của grid tối ưu trên SELECT. Chênh lệch nhỏ, không có kiểm định private; giữ cả kết quả âm và đảo thứ tự thay vì diễn giải nguyên nhân chắc chắn từ một split.

[T03 V3 lịch sử](../reports/results/V3/T03_ENSEMBLE_ANALYSIS.md) có addendum cập nhật private; số SELECT/AUDIT cũ được giữ nguyên.

## 3. V4: ensemble có cải thiện, mạng lớn hơn chưa tốt hơn

Bảng dùng S03 XGBoost của Sơn và các singles lịch sử S21-S25; đây là so sánh các submission được hiển thị, không phải một rerun có contract chung đã được xác minh. Đối chứng delta là S03 XGBoost.

| Dòng / submission | Public AUC | Private AUC | Public - private | Δ private so đối chứng |
|---|---:|---:|---:|---:|
| S03 `submission_v4_xgboost.csv` | 0.95121 | 0.94828 | +0.00293 | +0.00000 |
| S23 `submission_v4_lightgbm.csv` | 0.95119 | 0.94823 | +0.00296 | -0.00005 |
| S25 `submission_v4_catboost.csv` | 0.95071 | 0.94816 | +0.00255 | -0.00012 |
| S24 `submission_v4_glm.csv` | 0.95056 | 0.94794 | +0.00262 | -0.00034 |
| S21 `submission_v4_mlp512.csv` | 0.95089 | 0.94800 | +0.00289 | -0.00028 |
| S22 `submission_v4_mlp128.csv` | 0.95078 | 0.94808 | +0.00270 | -0.00020 |
| S26 `submission_logistic_rank.csv` | 0.95146 | 0.94845 | +0.00301 | +0.00017 |
| S27 `submission_extra_trees.csv` | 0.95105 | 0.94830 | +0.00275 | +0.00002 |

**Kết luận V4:** logistic-rank lịch sử đạt private **0.94845**, hơn XGBoost **0.00017** và LightGBM V4 **0.00022**. So với LightGBM V3, mức tăng private là **0.00082**, lớn hơn mức tăng public **0.00027**. Các biến thể đều gần nhau, nhưng bank V4 và meta có giá trị quan sát được trên private.

MLP512 public hơn MLP128 **0.00011**, trong khi private thấp hơn **0.00008**. Do đó tăng kích thước mạng không tạo cải thiện đồng nhất trong thí nghiệm này. Không suy rộng thành “neural network luôn không phù hợp”; V4 MLP vẫn tốt hơn nhiều các neural submission V5 bên dưới.

Candidate nội bộ `a1.0|logistic_logit` có SELECT **0.95333258**, AUDIT **0.95120451**; counterpart `a0.5|logistic_rank` là **0.95326188 / 0.95118556**. Không gán public/private của S26 cho logistic-logit. S28/S30 có điểm **0.95157 / 0.94846**, nhưng tên challenger/main không xác nhận chúng chính là logistic-logit; chỉ báo theo submission. CI95 paired nội bộ cho đúng cặp logistic-logit/rank chứa 0 ở cả SELECT/AUDIT, xem [T03 V4](../reports/results/V4/T03_ENSEMBLE_ANALYSIS.md).

## 4. V5: các neural thử nghiệm yếu trên cả public và private

Đối chứng là S14 V4 logistic-rank được nộp lại trong nhóm dòng V5.

| Dòng / submission | Public AUC | Private AUC | Public - private | Δ private so đối chứng |
|---|---:|---:|---:|---:|
| S14 `submission_v4_logistic_rank_a0p5.csv` | 0.95146 | 0.94845 | +0.00301 | +0.00000 |
| S19 `submission.csv` | 0.95146 | 0.94845 | +0.00301 | +0.00000 |
| S13 `submission_lightgbm.csv` | 0.95054 | 0.94666 | +0.00388 | -0.00179 |
| S12 `submission_periodic_a0p0.csv` | 0.94659 | 0.94235 | +0.00424 | -0.00610 |
| S18 `submission_periodic_a1p0.csv` | 0.94591 | 0.94187 | +0.00404 | -0.00658 |
| S17 `submission_resnet_a0p0.csv` | 0.94370 | 0.93891 | +0.00479 | -0.00954 |
| S16 `submission_resnet_a0p5.csv` | 0.94372 | 0.93887 | +0.00485 | -0.00958 |
| S15 `submission_resnet_a1p0.csv` | 0.94358 | 0.93867 | +0.00491 | -0.00978 |

**Kết luận V5:** main S19 bằng điểm anchor ở cả hai cột; kết hợp thông tin [V5 debug](../reports/v6/V5_DEBUG_REPORT.json), chưa có cải thiện của main qua neural. Periodic private **0.94187-0.94235**, ResNet **0.93867-0.93891**, đều thấp hơn anchor **0.94845**. S13 LightGBM của nhóm dòng này cũng thấp hơn LightGBM V3 ở cả public/private. Chạy lâu hoặc model lớn hơn tự thân không giải quyết vấn đề.

Trong ngân sách của bài này, nên ưu tiên feature/teacher/offset đúng, chất lượng base bank và marginal contribution của model trước khi mở rộng neural. So sánh này không chứng minh do “dữ liệu ít”: V3 có 699,960 train rows; chất lượng tín hiệu, mất cân bằng, preprocess và objective đều cần được kiểm bằng ablation. Không đổ toàn bộ suy giảm cho một nguyên nhân chưa đo.

## 5. Hậu xử lý, V8 và các dòng chưa xác định được version

| Dòng / submission | Public AUC | Private AUC | Public - private |
|---|---:|---:|---:|
| S26 `submission_logistic_rank.csv` | 0.95146 | 0.94845 | +0.00301 |
| S28 `submission_challenger.csv` | 0.95157 | 0.94846 | +0.00311 |
| S30 `submission.csv` | 0.95157 | 0.94846 | +0.00311 |
| S29 `submission_anchor.csv` | 0.95119 | 0.94763 | +0.00356 |

S28 challenger và S30 main được chọn có cùng điểm hiển thị; chúng hơn V4 logistic-rank **+0.00011 public / +0.00001 private**. Mức tăng private rất nhỏ và điểm đã làm tròn 5 chữ số. Không gọi đây là cải thiện bền vững hoặc đồng nhất byte prediction.

**Kết luận hậu xử lý:** không gán S28/S30 thành V8. V8 từng có public challenger **0.95151**, zones-only **0.95153** theo nguồn ảnh trước; hai điểm đó **không xuất hiện trong PDF mới**, nên private V8 vẫn chưa được xác nhận. [Diagnosis V8](../reports/v10/downloads_diagnosis.json) cho thấy gate từng giữ anchor; PDF không cung cấp bằng chứng để viết lại hành vi gate hay khẳng định zero-fraud zones tổng quát hóa tốt.

Tương tự, `Mullet Ver7 - Version 9` (S10/S11) chỉ là tên notebook Kaggle, không phải bằng chứng của repo V7/V9. V7 external reproduction vẫn bị loại khỏi thành tích nhóm; không đưa các điểm 0.957xx của người khác vào scoreboard own-training. Các dòng reblend/phiên đầu S41/S42 có điểm đầy đủ trong phụ lục nhưng chưa đủ artifact để gán source release.

## 6. V11 và đánh giá tổng thể

| Dòng / submission | Public AUC | Private AUC | Public - private | Δ private so đối chứng |
|---|---:|---:|---:|---:|
| S01 `submission_ver11.csv` | 0.95295 | 0.94864 | +0.00431 | +0.00019 |
| S30 `submission.csv` | 0.95157 | 0.94846 | +0.00311 | +0.00001 |
| S26 `submission_logistic_rank.csv` | 0.95146 | 0.94845 | +0.00301 | +0.00000 |
| S03 `submission_v4_xgboost.csv` | 0.95121 | 0.94828 | +0.00293 | -0.00017 |
| S37 `submission_lightgbm.csv` | 0.95119 | 0.94763 | +0.00356 | -0.00082 |

Hai checkbox được chọn trong PDF thuộc **S01** và **S30**. S01 cao nhất private trong nhóm hiển thị. Đây là lựa chọn theo dữ liệu đã thấy, không phải xác nhận vị trí final leaderboard hay submission ID.

**Kết luận V11:** kết quả file V11 cải thiện cả hai cột so với các đối chứng trên. Tuy nhiên, gain private chỉ giữ khoảng **12.8%** gain public so với V4 rank (+0.00019 / +0.00149). Đây là tỷ lệ hai point deltas của split khác nhau, không phải tỷ lệ “tổng quát hóa” có ý nghĩa thống kê. Public-private gap của S01 là **0.00431**, lớn hơn gap **0.00301** của V4 rank. Không gọi mức tăng public là mức tăng private dự kiến.

Toàn bộ **42/42** dòng có private thấp hơn public. Mẫu này cho thấy mức điểm hai phần test khác nhau trong các submission đã quan sát; chỉ riêng chênh lệch không đủ phân biệt sampling variability, distribution shift hay adaptive leaderboard selection. Không lấy public-private gap làm train-test overfitting gap.

Các kỹ thuật có trong source V11 gồm hierarchical/sparse features, crossfit teacher/residual learners, family-balanced/greedy/bagged ensembles, SELECT inference policy và correction gate. **Chưa có ablation từ run nộp S01 để quy gain cho bất kỳ kỹ thuật nào.** Không khẳng định greedy, zero zones, model lớn hay full-data finetune là nguyên nhân tăng private chỉ vì chúng có trong code.

**Kết quả V10 đã được xác nhận:** `submission.csv` của Sơn Trần đạt **public 0.95106 / private 0.94823**. [Ảnh bổ sung](../reports/leaderboard/2026-12-01/v10_submission.png) và [xác nhận version](../reports/leaderboard/2026-12-01/v10_confirmation.json) xác định dòng trước đây chưa rõ version là V10. V10 thấp hơn V4 logistic-rank **0.00040 public / 0.00022 private**; V11 hơn V10 **0.00189 public / 0.00041 private**. Như vậy V10 chưa vượt V4 trong lần nộp này. Nhãn V10 đã rõ; exact minor revision và log/manifest FULL vẫn chờ bổ sung. V6.2, LONG và Tabular Lab chưa có submission được xác định trong PDF này; không kế thừa điểm V10/V11/anchor. Historical smoke/HPO không được dùng thay kết quả thi.

## 7. Kết luận và hướng triển khai tiếp

1. **Kết quả cuối quan sát được:** S01 file V11 public **0.95295**, private **0.94864**; cao nhất trong PDF. V4 logistic-rank là đối chứng lịch sử vững về nhận diện (**0.95146 / 0.94845**); mức tăng private mới là **0.00019**, chưa có CI.
2. **Ensemble có ích nhưng phụ thuộc bank và split:** V3 mean không cải thiện; V3 logistic/tree-mix hơn single trên private dù thua public; V4 rank-meta hơn các singles hiển thị. Đánh giá gain trên matched OOF, không chỉ chọn mô hình theo public.
3. **Neural cần bằng chứng đóng góp:** MLP512 không hơn MLP128 trên private; Periodic/ResNet V5 yếu trên cả hai phần test. Chỉ đưa lại neural khi contribution/drop-family trên OOF có lợi, không tăng model/epochs theo trực giác.
4. **Đóng sổ đúng thời điểm:** private giờ là kết quả hậu kiểm. Không tune weights/threshold/zone theo các private scores vừa mở rồi gọi đó là đánh giá độc lập của lần thi này. Nghiên cứu tiếp phải khóa một protocol mới và ghi rõ đã nhìn private leaderboard.
5. **Hoàn thiện truy vết:** bổ sung Kaggle submission ID/timestamp, SHA-256 CSV, `run_contract.json`, source commit, frozen recipe/weights, refit manifest và ablations của S01/S28/S30. Sau khi khớp mới chuyển từ “điểm của file nộp” thành “điểm của exact release/recipe”. Không retrain hoặc tạo submission mới trong đợt sửa báo cáo này.

## 8. Phụ lục: toàn bộ submission hiển thị

Giữ riêng các lần nộp trùng tên. Ví dụ logistic-rank Sơn (S02: **0.95108 / 0.94823**) khác logistic-rank lịch sử (S26: **0.95146 / 0.94845**); CatBoost V4 Sơn (S08: **0.95067 / 0.94814**) cũng khác S25 (**0.95071 / 0.94816**). Điểm bằng nhau không chứng minh hash bằng nhau.

| Dòng | Tên hiển thị | Người nộp | Tuổi hiển thị | Public AUC | Private AUC | Public - private | Đã chọn |
|---|---|---|---|---:|---:|---:|---|
| S01 | `submission_ver11.csv` | Khúc Minh Tiến | 13h ago | 0.95295 | 0.94864 | +0.00431 | Có |
| S02 | `submission_logistic_rank.csv` | Sơn Trần | 5d ago | 0.95108 | 0.94823 | +0.00285 |  |
| S03 | `submission_v4_xgboost.csv` | Sơn Trần | 5d ago | 0.95121 | 0.94828 | +0.00293 |  |
| S04 | `submission_v4_mlp512.csv` | Sơn Trần | 5d ago | 0.95089 | 0.94800 | +0.00289 |  |
| S05 | `submission_v4_mlp128.csv` | Sơn Trần | 5d ago | 0.95078 | 0.94808 | +0.00270 |  |
| S06 | `submission_v4_lightgbm.csv` | Sơn Trần | 5d ago | 0.95119 | 0.94823 | +0.00296 |  |
| S07 | `submission_v4_glm.csv` | Sơn Trần | 5d ago | 0.95056 | 0.94794 | +0.00262 |  |
| S08 | `submission_v4_catboost.csv` | Sơn Trần | 5d ago | 0.95067 | 0.94814 | +0.00253 |  |
| S09 | `submission.csv` | Sơn Trần | 5d ago | 0.95106 | 0.94823 | +0.00283 |  |
| S10 | `Mullet Ver7 - Version 9` | Khúc Minh Tiến | 5d ago | 0.94778 | 0.94313 | +0.00465 |  |
| S11 | `Mullet Ver7 - Version 9` | Khúc Minh Tiến | 5d ago | 0.94483 | 0.94036 | +0.00447 |  |
| S12 | `submission_periodic_a0p0.csv` | Khúc Minh Tiến | 6d ago | 0.94659 | 0.94235 | +0.00424 |  |
| S13 | `submission_lightgbm.csv` | Khúc Minh Tiến | 6d ago | 0.95054 | 0.94666 | +0.00388 |  |
| S14 | `submission_v4_logistic_rank_a0p5.csv` | Khúc Minh Tiến | 6d ago | 0.95146 | 0.94845 | +0.00301 |  |
| S15 | `submission_resnet_a1p0.csv` | Khúc Minh Tiến | 6d ago | 0.94358 | 0.93867 | +0.00491 |  |
| S16 | `submission_resnet_a0p5.csv` | Khúc Minh Tiến | 6d ago | 0.94372 | 0.93887 | +0.00485 |  |
| S17 | `submission_resnet_a0p0.csv` | Khúc Minh Tiến | 6d ago | 0.94370 | 0.93891 | +0.00479 |  |
| S18 | `submission_periodic_a1p0.csv` | Khúc Minh Tiến | 6d ago | 0.94591 | 0.94187 | +0.00404 |  |
| S19 | `submission.csv` | Khúc Minh Tiến | 6d ago | 0.95146 | 0.94845 | +0.00301 |  |
| S20 | `submission_extra_trees.csv` | Khúc Minh Tiến | 7d ago | 0.95105 | 0.94830 | +0.00275 |  |
| S21 | `submission_v4_mlp512.csv` | Khúc Minh Tiến | 21d ago | 0.95089 | 0.94800 | +0.00289 |  |
| S22 | `submission_v4_mlp128.csv` | Khúc Minh Tiến | 21d ago | 0.95078 | 0.94808 | +0.00270 |  |
| S23 | `submission_v4_lightgbm.csv` | Khúc Minh Tiến | 21d ago | 0.95119 | 0.94823 | +0.00296 |  |
| S24 | `submission_v4_glm.csv` | Khúc Minh Tiến | 21d ago | 0.95056 | 0.94794 | +0.00262 |  |
| S25 | `submission_v4_catboost.csv` | Khúc Minh Tiến | 21d ago | 0.95071 | 0.94816 | +0.00255 |  |
| S26 | `submission_logistic_rank.csv` | Khúc Minh Tiến | 21d ago | 0.95146 | 0.94845 | +0.00301 |  |
| S27 | `submission_extra_trees.csv` | Khúc Minh Tiến | 21d ago | 0.95105 | 0.94830 | +0.00275 |  |
| S28 | `submission_challenger.csv` | Khúc Minh Tiến | 21d ago | 0.95157 | 0.94846 | +0.00311 |  |
| S29 | `submission_anchor.csv` | Khúc Minh Tiến | 21d ago | 0.95119 | 0.94763 | +0.00356 |  |
| S30 | `submission.csv` | Khúc Minh Tiến | 21d ago | 0.95157 | 0.94846 | +0.00311 | Có |
| S31 | `submission_spline.csv` | Khúc Minh Tiến | 22d ago | 0.94475 | 0.94066 | +0.00409 |  |
| S32 | `submission_mean.csv` | Khúc Minh Tiến | 22d ago | 0.95034 | 0.94715 | +0.00319 |  |
| S33 | `submission_logit_mean.csv` | Khúc Minh Tiến | 22d ago | 0.95055 | 0.94728 | +0.00327 |  |
| S34 | `submission_logistic_C1.0.csv` | Khúc Minh Tiến | 22d ago | 0.95098 | 0.94790 | +0.00308 |  |
| S35 | `submission_logistic_C0.1.csv` | Khúc Minh Tiến | 22d ago | 0.95098 | 0.94790 | +0.00308 |  |
| S36 | `submission_logistic_C0.01.csv` | Khúc Minh Tiến | 22d ago | 0.95097 | 0.94789 | +0.00308 |  |
| S37 | `submission_lightgbm.csv` | Khúc Minh Tiến | 22d ago | 0.95119 | 0.94763 | +0.00356 |  |
| S38 | `submission_extra_trees_stack.csv` | Khúc Minh Tiến | 22d ago | 0.95096 | 0.94783 | +0.00313 |  |
| S39 | `submission_catboost.csv` | Khúc Minh Tiến | 22d ago | 0.95026 | 0.94733 | +0.00293 |  |
| S40 | `Mullet Ver1 - Version 3` | Khúc Minh Tiến | 22d ago | 0.95101 | 0.94791 | +0.00310 |  |
| S41 | `submission_reblend_candidate.csv` | Khúc Minh Tiến | 23d ago | 0.94620 | 0.94217 | +0.00403 |  |
| S42 | `Mullet Ver1 - Version 1` | Khúc Minh Tiến | 23d ago | 0.94624 | 0.94172 | +0.00452 |  |

## 9. Bằng chứng nội bộ và archive được giữ nguyên

- V4 selected `a1.0|logistic_logit`: SELECT 0.95333258 / AUDIT 0.95120451; 144 components COMPLETE, khoảng 1.263 giờ GPU có reuse V3. [Manifest archive](../reports/results/RESULTS_MANIFEST.json).
- V8 challenger SELECT 0.95341264 so anchor 0.95326188; AUDIT 0.95117472 so anchor 0.95118556. Nested delta CI90 qua 0; gate giữ anchor. [Diagnosis](../reports/v10/downloads_diagnosis.json).
- V10.0 HPO `glm_joint_s50` khoảng 0.95170950 là inner validation; 4 TabM trials NaN, chưa có final COMPLETE CSV từ run đó. [Recovery](../reports/v10_1/archive_recovery.json).

| Snapshot | Nhận diện | Phạm vi |
|---|---|---|
| 24/11 | `results.zip`, `(1)`, `(2)/(3)` | V1/V3/V4; hai ZIP V4 trùng member. [Hashes](../reports/results/ARCHIVE_FILE_HASHES.json) |
| 25/11 | V5 COMPLETE khoảng 3.07 giờ, 80 neural trials | [V5 debug](../reports/v6/V5_DEBUG_REPORT.json) |
| 27/11 | V8 `results (4).zip`, SHA bắt đầu `83ee7e84` | [Diagnosis](../reports/v10/downloads_diagnosis.json) |
| 27/11 | V10.0 `results (5).zip`, SHA bắt đầu `b0df8d00` | 13 HPO/111 cache files giữ được; [recovery](../reports/v10_1/archive_recovery.json) |
| 01/12 | `All_sub_ml.pdf` | Snapshot public/private mới; nguồn và full SHA ở [JSON](../reports/leaderboard/2026-12-01/submissions.json) |

Tên ZIP được dùng lại nên luôn đối chiếu snapshot/run ID/full SHA. Source PDF hiện tại không ghi đè metric/manifest lịch sử. [Catalog](EXPERIMENT_INDEX.md), [validation protocol](VALIDATION_PROTOCOL.md), [tổng hợp 24/11](history/OUTPUT_RESULTS_20261124.md) giữ bối cảnh tương ứng.
