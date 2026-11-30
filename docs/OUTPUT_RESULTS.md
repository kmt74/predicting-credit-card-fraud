# Kết quả, trạng thái run và nguồn bằng chứng

Nguồn đối chiếu hiện tại là [registry](../reports/experiments/registry.json) và [catalog14 version](EXPERIMENT_INDEX.md), không phải một file tên `results.zip` bất kỳ. Bảng này tổng hợp các kết quả đã quan sát; không tạo điểm Kaggle mới.

V7 external reproduction đã gỡ; chỉ team predictions nằm trong scoreboard hiện tại. [Provenance loại bỏ](../reports/history/RETIRED_EXTERNAL_V7.json).

## Public từ ảnh người dùng

| Bản/phương án | Public AUC | Lineage |
|---|---:|---|
| V3 LightGBM / main tree_mix0.25 | 0.95119 /0.95101 | Team predictions, hai biến thể khác nhau |
| V4 logistic_rank | 0.95146 | Team prediction; không gán cho a1.0 logistic_logit |
| V5 main / periodic_fold / resnet_refit | 0.95146 /0.94659 /0.94358 | Main giữ V4; hai neural scores riêng thấp hơn |
| V8 main / challenger / fit_zones_only | 0.95146 /0.95151 /0.95153 | Correction trên11 historical V3/V4 streams |
| V10.1.1 sau fix | Chờ kết quả người dùng | Chưa nhận output FULL/public mới; giữ riêng V11 |
| V6.2, LONG, Tabular Lab | Chưa xác nhận | Không dùng smoke/HPO hoặc kế thừa score của anchor |

Public là provenance từ ảnh/chat đã ghi trong report, chưa truy vấn lại submissions của tài khoản. [V3 baseline](../reports/baseline.json), [V5 debug](../reports/v6/V5_DEBUG_REPORT.json), [V7/V8 ảnh và archive](../reports/v10/downloads_diagnosis.json).

## Metric nội bộ không phải public

- V4 selected **a1.0 logistic_logit**: SELECT0.95333258, AUDIT0.95120451. Public0.95146 của logistic_rank là biến thể khác.144 components COMPLETE,~1.263h GPU có reuse V3. [Snapshot](../reports/results/RESULTS_MANIFEST.json).
- V8 challenger: SELECT0.95341264 so anchor0.95326188; AUDIT0.95117472 so anchor0.95118556. Nested delta CI90 qua0 nên gate giữ anchor. Zone FIT/SELECT zero fraud nhưng AUDIT có1fraud. [Diagnosis](../reports/v10/downloads_diagnosis.json).
- V10.0: HPO `glm_joint_s50` AUC~0.95170950 trên inner validation; **không phải** AUDIT/public hay full ensemble. Cả4 TabM trials NaN; không có final COMPLETE CSV từ run đó. [Recovery](../reports/v10_1/archive_recovery.json).

Không trừ hai AUC của hai split khác nhau rồi kết luận model tốt hơn. AUDIT lịch sử đã dùng trong phát triển; current DEV OOF conditional on HPO. [Validation protocol](VALIDATION_PROTOCOL.md).

## Archive theo snapshot và SHA256

Tên Downloads được dùng lại. `results (3).zip` snapshot24/11 là V4, nhưng tên đó ở snapshot27/11 thuộc run external đã loại. Khi chia sẻ ghi **snapshot + run ID + SHA256**.

| Snapshot | Nhận diện | Nội dung | Report gốc |
|---|---|---|---|
|24/11 | `results.zip`, `(1)`, `(2)/(3)` | V1, V3, V4; hai ZIP V4 trùng mọi member | [Manifest](../reports/results/RESULTS_MANIFEST.json), [file hashes](../reports/results/ARCHIVE_FILE_HASHES.json) |
|25/11 | V5 COMPLETE~3.07 h,80 neural trials | V5 giữ anchor | [V5_DEBUG_REPORT](../reports/v6/V5_DEBUG_REPORT.json) |
|27/11 | `results (4).zip`, SHA `83ee7e84…` | V8 own rank COMPLETE | [downloads_diagnosis](../reports/v10/downloads_diagnosis.json) |
|27/11 | `results (5).zip`, SHA `b0df8d00…` | V10.0 failed TabM;13 HPO/111 cache files giữ được | [archive_recovery](../reports/v10_1/archive_recovery.json) |

SHA rút gọn chỉ để đọc; dùng full hash trong JSON. [Bài tổng hợp24/11](history/OUTPUT_RESULTS_20261124.md) là lịch sử, gồm việc chưa có public V4 lúc đó; public về sau nằm ở bảng hiện tại.

## Current V11

V11 mới tổng hợp own training, rich teacher/hierarchy/sparse và gated ensemble. Chưa có public score; [scope triển khai](../reports/v11/IMPLEMENTATION_SCOPE.json). V10 dưới đây là lịch sử hotfix trước V11.

## V10.1.1 — đang chờ kết quả

V10.1.1 đã sửa TabM FP16/PLE và auto-discovery nhầm debug snapshot; source engine vẫn revision1.1, ZIP resume cũ còn dùng.23 tests/CI và notebook resume không chứng minh full T4 xong hay score tăng. Khi người dùng gửi output FULL COMPLETE, `audit_report.json`, `full_refit_manifest.json`, frozen ensemble/weights và public nộp thực tế, cập nhật vào V10.1.1 riêng. Chưa có dữ liệu thì giữ trạng thái chờ, không điền score thay. [Cách chạy V10](V10_FRESH_TRAIN_GUIDE.md).
