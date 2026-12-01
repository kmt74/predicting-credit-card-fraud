# Research plan → V6.2

Ngày 25/11/2026 UTC+7. Áp dụng [plan](../../planning/research_next/PLAN.md) và [prompt](../../planning/research_next/MASTER_PROMPT.txt) vào V6. Main chỉ nhúng engine CPU; source neural/EBM cũ giữ để tái lập lịch sử, không import bởi main.

| Nhóm | Đã triển khai | Chưa thực hiện |
|---|---|---|
| E00 | Hash/schema/ID/labels, tái tính anchor, test margin, prediction lineage | Không tự truy vấn public Kaggle |
| E01 | Raw LGB, encoded LGB, native/encoded CatBoost | Chưa drop từng nhóm key để đo contribution |
| E02 | Fixed/scaled smoothing × 5/50/200, own-label exclusion | Repeated encoding seeds/rare pooling riêng |
| E03 | Native categorical/cents vs encoded CatBoost cùng prior/defaults | Không full HPO mọi view; screen quyết định |
| E04 | Positive weight 1/2/5 cùng LGB view | Không ép ratio ~59 hoặc 50:50 |
| E05 | Keep negative .5/.25, giữ positive, 3 bags/seed full | Same-row-budget all-class control |
| E06 | .25 có/không IPW, ghi objective/prior convention | Chưa chứng minh full probabilities calibrated |
| E07 | OOF teacher, giữ top 10% negatives + random .2 coverage, IPW | Equal-compute paired mining ablation |
| E08 | OOF/in-sample margin, residual/standalone LGB, residual XGB | EBM không trong main |
| E09–E14 | Deferred rõ trong report | OHE/spline, EBM view mới, balanced ensemble, focal/SMOTE, neural/source transfer |
| E15 | Means probability/logit/rank, convex AUC, best single, nested meta | Evidence conditional trên historical bank |
| E16 | Greedy 12 steps, logistic/residual stack, exact-prediction dedup | Bagged greedy/full LOMO; fixed-weight probes không phải LOMO |
| E17 | Residual-stack tail threshold fit trong meta-train | Chưa regime gating mới |

## Các lỗi thiết kế đã sửa

**Teacher:** crossfit TE không làm GLM prediction in-sample thành OOF. `lineage.crossfit_margin` giữ validation group ngoài cả encoder và GLM. Test lật nhãn toàn held-out fold và kiểm prediction fold đó không đổi.

**Early stopping:** LightGBM khai báo rõ `metric='auc'` ở estimator để default binary_logloss không cùng điều khiển stopping. Test kiểm validation history chỉ có AUC và best iteration trùng argmax AUC. XGB/CatBoost cũng dùng AUC. Các pilot trước sửa này được gắn nhãn riêng, không gọi là score của release cuối.

**Confirmation:** chạy trên toàn train rồi dùng eligibility đó trong SELECT meta CV sẽ khiến SELECT labels ảnh hưởng lựa chọn base trước meta validation. V6.2 chỉ confirmation trong FIT, chọn lại smoothing/HPO trong từng outer-train. Cached V4 chỉ dùng Track A, không gọi là OOF mới. All-train Track B deferred.

**Nested meta:** `choose_recipe` chỉ thấy outer-train; scaler/CDF/weights/C/tail/calibration đều fit bên training. Calibration dùng inner crossfit scores. Gate từ outer predictions; policy cuối refit toàn SELECT, freeze trước báo AUDIT. CI vẫn không loại lịch sử thích nghi dataset.

**Compute:** screen → ≤2 họ/view → nested confirmation → eligible-only FIT/full refit. HPO có fixed default trial. Nếu không nhánh nào qua gate, vẫn có GLM/historical bank và main có thể là anchor. Không chọn weights bằng public screenshot.

**Diversity:** solo score và marginal GLM blend quyết định screening, correlation chỉ là mô tả. Loại predictions trùng chính xác. Chưa triển khai full LOMO hoặc sampled wrong-pair analysis; không gọi fixed-weight probes là các phân tích đó.

## Bằng chứng và giới hạn

FULL: screen 60 phút, tối đa 16 trial/30 phút mỗi họ, 3 confirmation folds × 4 trial/họ, 2 full seeds; negative recipes 3 bags/seed. Session 10.5 giờ/tổng 26 giờ là cap, chưa benchmark full Kaggle.

Evidence gồm unit tests, thực thi notebook SMOKE raw sample và resume/hash checks; CPU pilot canonical full-INNER không xác nhận raw bytes, không mở SELECT/AUDIT. Xem `reports/v6/revision_6_2/` và `LOCAL_TEST_REPORT.json`.

Public V6.2 chưa đo; mục tiêu 0.9555 chưa được bảo đảm. Reused AUDIT và bootstrap sau research vẫn là conditional evidence. Giữ anchor khi gain chưa rõ không đồng nghĩa đã cải thiện điểm.
