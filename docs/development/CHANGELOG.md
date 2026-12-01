# Changelog theo hướng thử nghiệm

## 01/12/2026 - Chuẩn hóa báo cáo và tổ chức repo

Viết lại README và báo cáo theo kết quả, phân tích và kết luận. Gom requirements; chia tài liệu thành guides/research/development/history; gom sprint vào planning/sprint_6_days; đưa công cụ POC vào scripts/analysis. Xóa trang chuyển hướng hai tuần và tài liệu/báo cáo V7 đã ngừng. Cập nhật liên kết và CI; giữ nguyên source huấn luyện và notebook.

## 01/12/2026 - Xác nhận V10 và rút gọn bảng kết quả

V10 được người dùng xác nhận đạt public 0.95106/private 0.94823. Bảng chính chỉ còn Phiên bản, Public và Private; bỏ cột Phạm vi, mã dòng và dòng challenger chưa rõ version. Lưu ảnh/xác nhận riêng và cập nhật kết luận V10 so với V4/V11.

## 01/12/2026 - Báo cáo public/private và kết luận cuối kỳ

Đọc trực quan 42 dòng trong PDF submission, lưu nguồn/hash và observation riêng. File `submission_ver11.csv` đạt public 0.95295/private 0.94864; hơn V4 logistic-rank +0.00149/+0.00019. Cập nhật kết luận V3: tree-mix và logistic stack thua LightGBM trên public nhưng hơn trên private. So sánh thêm V4 singles/meta, neural V5, challenger và V11; không gán dòng trùng tên hoặc điểm external thành own release. Chưa có manifest/hash để chứng nhận exact V11 FULL run, private V8/V10 vẫn chưa xác nhận. [Báo cáo](../OUTPUT_RESULTS.md).

Sửa lỗi kiểm tra đã có trên main: chuẩn hóa bốn metric T03 theo schema và kiểm chứng trực tiếp từng dòng CSV, bổ sung notebook phân tích V3 lịch sử vào catalog, cho phép trạng thái task hợp lệ ngoài Todo, đồng bộ hai description T03/T06 với CSV hiện hành. Giữ nguyên trạng thái task, số đo và source notebook/model.

## 27/11/2026 — T06 preliminary trên V4 historical bank

Thêm đối chiếu V4-only cho best single, constrained blends, Caruana, logistic controls và ExtraTrees. Greedy rank-logit chỉ tăng điểm AUC nhỏ; kết quả không thay cho T06 trên T05, do đó task vẫn chưa hoàn tất. T09 chưa chạy vì thiếu policy T07 và final outputs T08. [T06 preliminary](../../reports/results/V3/T06_ENSEMBLE_PRELIMINARY.md).

## 26/11/2026 — R03 POC greedy ensemble selection trên V4

Khảo sát ba hướng ensemble và chạy Caruana greedy rank-logit trên sáu V4 OOF streams, với inner FIT holdout và SELECT/AUDIT giữ riêng. Greedy 5 bước đạt AUC/AP 0.95316459/0.55056843 SELECT và 0.95093859/0.53566184 AUDIT; POC historical này chưa thay thế so sánh T06 trên bank T05. [R03 report](../../reports/results/V3/R03_ENSEMBLE_SURVEY.md), [script](../../scripts/analysis/t06_v4_ensemble_poc.py).

## 26/11/2026 — T03 chuyển sang phân tích V4 output

T03 dùng V4 COMPLETE output. Candidate `a1.0|logistic_logit` đạt AUC SELECT 0.95333258/AUDIT 0.95120451; counterpart `a0.5|logistic_rank` đạt 0.95326188/0.95118556. Notebook đã chạy trên raw predictions trong archive local với 2.000 bootstrap: CI95 của delta AUC chứa 0 trên cả SELECT và AUDIT. Raw archive không được lưu trong repo; public score logistic-rank không gán cho logistic-logit. Báo cáo V3 giữ nguyên như lịch sử. [Phân tích T03 V4](../../reports/results/V4/T03_ENSEMBLE_ANALYSIS.md).

##30/11/2026 — V11 own final và gỡ V7

V7 runner/source/notebook/workflow bị gỡ; shared own math/logging chuyển sang s6e11_common. Không dùng score của bên khác. V11 kết hợp hierarchical/spline, crossfit rich teacher + exact control, bagged greedy/family-drop và correction gate;14recipes không neural mặc định, TabM tùy chọn. Có smoke/unit checks; full T4/public chưa đo. [Plan](../../planning/V11_FINAL_PLAN.md).

## Dọn repo, tổng hợp bằng chứng ngày 27/11/2026

README/current guide/index thay các đoạn khuyến nghị chồng nhau. Catalog14 mốc/21 metric có nguồn JSON pointer; kiểm đầy đủ notebook coverage, links và scope score. Baseline/archived reports là snapshot, giữ nguyên. Workflow Codex: `kmt` → push → merge `main`. Không thay notebook/engine/checkpoint hoặc train model trong đợt này.

## V10.1.1 — resume discovery

Source commit `3265f23`: bỏ contract snapshot trong extracted debug_bundle, ưu tiên working OUT và giữ lỗi mơ hồ khi có hai run đầy đủ độc lập.23 tests, notebook resume hai lần,19 CSV byte equality. Engine vẫn `v10-fresh-1.1`; dataset resume cũ giữ nguyên.

## V10.1 — numerics/recovery

Source commit `9810d6c`: TabM FP32, bounded PLE, stable bins/finite checks. Archive V10.0 thật giữ13 HPO/111 cache files/seed 74, không nạp TabM FP16 weights lỗi.17 tests/smoke/resume; chưa full GPU sau fix. [Chi tiết](../guides/V10_1_NUMERICAL_FIX.md).

## V10.0 — fresh bank từ raw

Source commit `8406906`:14 recipes mới, inner-crossfit encoders/teacher, DEV/SELECT/AUDIT mới, supervised meta/inference/correction selection và full-data retune/refit. Run T4 dừng ở TabM validation NaN sau~64.5phút;13non-neural HPO xong. Không có final score.

## V7/V8 — rank recipes và own adaptation

V7 source `0a20d7e`: exact public replay; ảnh người dùng có Dennis0.95726. V8 source `71ef853` và các correction commits: apply vào team bank; run chỉ nạp11 streams cũ, public zones0.95153, main giữ0.95146. Hai hướng có lineage khác nhau, không gộp kết quả.

## Tabular Lab / V6 LONG / V6.2

Local foundation/NN branch, all-in-one non-neural branch và CPU encoded-residual/imbalance controls. Có code/smoke/pilots theo từng report; chưa có full/public riêng xác nhận. LONG workers3 người chưa triển khai. [Catalog](../EXPERIMENT_INDEX.md).

## V1–V5

V1–V4 original notebooks giữ nguyên hash. V3 LightGBM0.95119; V4 logistic_rank0.95146 theo ảnh. V5 FULL~3.07 h/80 neural trials vẫn giữ V4 anchor; source/feature/checkpoint issues thúc đẩy V6. [Output history](../OUTPUT_RESULTS.md).
