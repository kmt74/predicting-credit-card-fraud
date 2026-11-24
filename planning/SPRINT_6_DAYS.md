# Kế hoạch 6 ngày — 24–29/11/2026

Mục tiêu: nhóm 3 người hoàn thành pipeline **từ raw data đến submission, báo cáo và bàn giao** trong 6 ngày.
Những notebook V1–V4 là baseline/tham chiếu để triển khai; công việc mới có chạy lại theo cấu hình và đo kết quả, không chỉ đổi tên hoặc gom output cũ.
**18 task, mỗi người 1 task/ngày × 4 giờ = 24 giờ/người**, tổng 72 giờ-người. Công sức gồm review ngắn; runtime máy ghi riêng và có thể chạy nền.
Tất cả task hiện **Todo**. Kế hoạch không có nghĩa huấn luyện/nộp bài mới đã hoàn thành.

Baseline đối chiếu: **LightGBM V3 public lịch sử 0.95119**; file submission_lightgbm.csv. Ensemble V3 mặc định public 0.95101. V4 FULL là nhánh tùy chọn, chưa xác nhận kết quả full/public.
Deadline nhóm: **29/11/2026 20:00 UTC+7** cho submission, cuối ngày cho report/release.
Ngày 30/11 là buffer ngoài sprint, không có công việc bắt buộc kéo sang đó.
Hạn Kaggle **01/12/2026 06:59 UTC+7**. [Timeline](https://www.kaggle.com/competitions/playground-series-s6e11/overview/abstract).

## Lịch 6 ngày

| Ngày | Khúc Minh Tiến: dữ liệu/feature/quyết định | Sơn Trần: huấn luyện/inference | Châu Nguyễn Tố Trinh: validation/ensemble/report |
|---|---|---|---|
| 1 — 24/11 | T01 dữ liệu, team, contract | T02 môi trường, artifact, smoke | T03 split và metric/protocol |
| 2 — 25/11 | T04 EDA, cleaning, feature pipeline | T05 trainer 3 booster, raw baseline | T06 OOF contract, leakage/evaluation tools |
| 3 — 26/11 | T07 ablation raw/domain/digit TE | T08 Optuna 3 booster | T09 GLM/spline, TE audit; MLP tùy chọn |
| 4 — 27/11 | T10 error/segment analysis | T11 OOF và SELECT/AUDIT predictions | T12 stack/blend, so sánh, freeze |
| 5 — 28/11 | T13 xem AUDIT, quyết định final | T14 final OOF/refit/inference từ raw | T15 report và demo draft |
| 6 — 29/11 | T16 check CSV, nộp trước 20:00 | T17 clean reproduction và bàn giao | T18 report/demo cuối, nghiệm thu |

## Luồng pipeline

Raw CSV → schema/hash → EDA/cleaning → FIT/SELECT/AUDIT + folds cố định → fit/transform feature trong fold → 3 boosters + Optuna → OOF_FIT → meta/ensemble → SELECT chọn/freeze → AUDIT kiểm tra → final OOF/refit toàn train → test inference → check CSV → Kaggle → report/reproduction/release.

EDA có thể thực hiện song song với thiết lập split, nhưng phân tích nhãn/fit mọi transform dùng FIT/training fold. SELECT/AUDIT/test không được tham gia học TE/prior/scaler.
Chi tiết từng ranh giới train/validation, artifact đầu vào/đầu ra và cấu trúc code dự kiến ở [PIPELINE_END_TO_END.md](../docs/PIPELINE_END_TO_END.md).

## Quy tắc phạm vi và compute

- B là người điều phối training. A/C dùng cùng split/config/artifact, không mở ba full run trùng nhau.
- Bắt buộc: 3 boosters, tuning có giới hạn, ablation FE, OOF, so single/ensemble, final inference, nộp hợp lệ, report và tái hiện.
- GLM hoặc spline là candidate bổ sung; MLP/V4 FULL chỉ thử nếu còn quota và không ảnh hưởng phần bắt buộc. Không thêm GPT-2 model training.
- Runtime dự kiến: smoke <=0.5 giờ; raw baseline <=2 giờ; FE pilot <=2 giờ; tuning <=2.5 giờ; OOF <=6 giờ; final <=8 giờ; reduced reproduction <=1 giờ. Đây là cap lập kế hoạch, không phải benchmark/quota bảo đảm và không phải tất cả đều là GPU giờ.
- Ngày 1 đo runtime thật và quota; giảm trials/candidate trước khi giảm chất lượng validation. Muốn đổi folds/recipe phải tạo config mới và so lại đối chứng.
- Đến cuối ngày 4 phải freeze lựa chọn và fallback policy. Nếu candidate thiếu coverage/leakage/gain yếu thì loại; giữ LightGBM làm phương án dự phòng. Không thay weights theo AUDIT/public.
- Để kiểm đường chạy từ đầu, T14 có full-run manifest; T17 có reduced run trên clean checkout. Không gọi reduced run là bằng chứng score full.
- T03 phụ thuộc T01 cùng ngày; T12 chốt sau khi T10/T11 bàn giao; T18 sau T16/T17. Owner có thể chuẩn bị code/report trước, nhưng chỉ hoàn tất task khi đã nhận đủ đầu vào.

## Task và hướng dẫn

Mô tả ngắn dùng trên Coreach. Cách làm, đầu vào/đầu ra và tiêu chí hoàn thành ở [TASK_GUIDE.md](../docs/TASK_GUIDE.md).

| ID | Ngày | Owner | Task | Hướng dẫn |
|---|---:|---|---|---|
| T01 | 1 | Khúc Minh Tiến | Dữ liệu đầu vào, repo và team | [Chi tiết](../docs/TASK_GUIDE.md#t01) |
| T02 | 1 | Sơn Trần | Môi trường, artifact cũ và chạy thử nhỏ | [Chi tiết](../docs/TASK_GUIDE.md#t02) |
| T03 | 1 | 24021647 Châu Nguyễn Tố Trinh | Split chung và giao thức đánh giá | [Chi tiết](../docs/TASK_GUIDE.md#t03) |
| T04 | 2 | Khúc Minh Tiến | EDA, cleaning và feature pipeline | [Chi tiết](../docs/TASK_GUIDE.md#t04) |
| T05 | 2 | Sơn Trần | Trainer chung và baseline ba booster | [Chi tiết](../docs/TASK_GUIDE.md#t05) |
| T06 | 2 | 24021647 Châu Nguyễn Tố Trinh | Hợp đồng prediction và kiểm tra leakage | [Chi tiết](../docs/TASK_GUIDE.md#t06) |
| T07 | 3 | Khúc Minh Tiến | Ablation feature và chọn recipe | [Chi tiết](../docs/TASK_GUIDE.md#t07) |
| T08 | 3 | Sơn Trần | Optuna cho CatBoost, XGBoost, LightGBM | [Chi tiết](../docs/TASK_GUIDE.md#t08) |
| T09 | 3 | 24021647 Châu Nguyễn Tố Trinh | GLM/spline, diversity và kiểm toán TE | [Chi tiết](../docs/TASK_GUIDE.md#t09) |
| T10 | 4 | Khúc Minh Tiến | Phân tích lỗi, phân đoạn và ablation report | [Chi tiết](../docs/TASK_GUIDE.md#t10) |
| T11 | 4 | Sơn Trần | Train OOF và dự đoán SELECT/AUDIT | [Chi tiết](../docs/TASK_GUIDE.md#t11) |
| T12 | 4 | 24021647 Châu Nguyễn Tố Trinh | Ensemble, so sánh và freeze lựa chọn | [Chi tiết](../docs/TASK_GUIDE.md#t12) |
| T13 | 5 | Khúc Minh Tiến | AUDIT và quyết định final | [Chi tiết](../docs/TASK_GUIDE.md#t13) |
| T14 | 5 | Sơn Trần | Refit toàn train, inference test và notebook cuối | [Chi tiết](../docs/TASK_GUIDE.md#t14) |
| T15 | 5 | 24021647 Châu Nguyễn Tố Trinh | Báo cáo và demo bản nháp | [Chi tiết](../docs/TASK_GUIDE.md#t15) |
| T16 | 6 | Khúc Minh Tiến | Kiểm CSV và nộp Kaggle | [Chi tiết](../docs/TASK_GUIDE.md#t16) |
| T17 | 6 | Sơn Trần | Tái hiện từ đầu và bàn giao repo | [Chi tiết](../docs/TASK_GUIDE.md#t17) |
| T18 | 6 | 24021647 Châu Nguyễn Tố Trinh | Hoàn thiện báo cáo, demo và nghiệm thu | [Chi tiết](../docs/TASK_GUIDE.md#t18) |

[CSV 18 task mô tả ngắn](COREACH_TASKS_6_DAYS.csv). Title/Description/Deadline/Lead assignee tương ứng các trường tạo task đã thấy trên Coreach; Reviewer/Hours/Dependencies để tham chiếu khi copy. File không phải schema import Coreach đã xác minh.
