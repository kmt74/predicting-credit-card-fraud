# Chạy S6E11 V4 FULL GPU

> Hướng dẫn tái lập V4 lịch sử, không phải current. V4 có tokenizer; current V10 không dùng dependency này. [Catalog repo:](../EXPERIMENT_INDEX.md)

## Lần chạy đầu

1. Import `S6E11_V4_FULL_GPU.ipynb` vào Kaggle.
2. Add Input competition **playground-series-s6e11**.
3. Add Input **output notebook Mullet Ver1 đã chạy V3**. Cần thư mục chứa `run_manifest.json`,
   `oof_fit.csv`, `oof_full.csv`, `select_predictions.csv`, `audit_predictions.csv`, `split_manifest.csv`
   và bốn submission CatBoost/XGBoost/LightGBM/spline. Dùng output notebook có sẵn trên Kaggle là thuận tiện nhất.
   Chỉ attach `debug_bundle.zip` sẽ thiếu các submission phụ; không đủ để reuse V3.
4. Chọn **GPU P100 hoặc T4**, bật Internet để cài package thiếu và tải tokenizer một lần.
5. Giữ `MODE='full'`, `V3_INPUT='auto'`, `RESUME_INPUT='auto'`, `GPU_REQUIRED=True`.
6. Chọn **Save Version → Save & Run All**.

Notebook không cần predictions của người khác. Nếu không attach V3, vẫn train các model mới,
nhưng mất anchor 0.95119 và không tái sử dụng bốn model cũ. Nếu có nhiều V3 output cùng khớp dữ liệu,
đặt `V3_INPUT` thành đường dẫn chính xác dưới `/kaggle/input/...`.

## Xem trạng thái

Output: `/kaggle/working/s6e11_v4_full_<run_id>/`.

| `status.json` | Ý nghĩa |
|---|---|
| `COMPLETE` | Đã có submission V4 cuối cùng |
| `PAUSED` | Dừng theo ngân sách để giữ checkpoint; cần thêm một phiên |
| `FAILED` | Đọc `failure.json`, `logs/run.log` và Kaggle logs |

**Kaggle báo Complete chưa chắc V4 đã COMPLETE**: trường hợp dừng có kế hoạch vẫn kết thúc phiên bình thường.
Khi PAUSED, không có `submission.csv` mới để nộp. OOM/kill ngoài Python có thể không cập nhật được status;
khi đó cần đối chiếu trạng thái Kaggle và log cuối.

## Tiếp tục nếu PAUSED

1. Giữ output phiên vừa chạy bằng Save Version.
2. Mở phiên mới của cùng notebook, Add Input **output V4 vừa rồi**, đồng thời giữ competition và cùng V3 input.
3. Không đổi model config, versions, tokenizer hoặc dữ liệu. Có thể thay `SESSION_HOURS` vì nó chỉ là ngân sách phiên.
4. Giữ `RESUME_INPUT='auto'`, rồi Save & Run All.
5. Tìm dòng `resumed` và `fold_cached` trong log. Những component đã hoàn tất được dùng lại.

Nếu auto tìm nhiều V4 phù hợp, chọn run có nhiều component hoàn tất nhất. Có thể đặt `RESUME_INPUT` thành
thư mục cụ thể. Nếu contract không khớp, code từ chối reuse thay vì trộn nhầm dự đoán.
Resume cần toàn bộ output có `checkpoints/`; `debug_bundle.zip` dành cho phân tích, không chứa checkpoint.

## Các file để nộp

- `submission.csv`: lựa chọn chính sau kiểm tra mức tăng và độ ổn định trên SELECT.
- `submission_challenger.csv`: ứng viên SELECT cao nhất trước quy tắc giữ anchor. Có thể trùng file chính.
- `submission_anchor.csv`: LightGBM V3 khi đã attach đúng output; không attach thì là residual LightGBM V4.
- `submission_v4_*.csv`: các model V4 riêng theo kiểu 50/50 fold average và full refit.
- `submission_extra_trees.csv`, `submission_logistic_rank.csv`: hai stack cụ thể để đối chiếu.

File chính có thể vẫn là anchor nếu mức tăng chưa đủ bằng chứng theo quy tắc đã đặt. Khi đó đọc
`frozen_selection.json` để biết lý do; không nhầm đây là model mới đã đạt điểm cũ.
Notebook chỉ xuất CSV, không tự submit Kaggle.

## Kết quả debug

Đọc `RUN_SUMMARY.md` trước, sau đó:

- `chosen_parameters.json`, `optuna_*.csv`: tuning thực tế, không chỉ số trial đặt tối đa.
- `feature_manifest.json`: keys, constant keys bị bỏ, tokenizer hash, phạm vi count features.
- `component_metrics.csv`: từng stage/bag/fold/model, số cây/epoch, runtime, AUC/AP/logloss/Brier.
- `curves/`: learning curves/MLP epochs; `logs/`: schema, importance và sự kiện.
- `selection_metrics.csv`, `frozen_selection.json`, `audit_metrics.csv`, `audit_uncertainty.json`: lựa chọn và kiểm tra.
- `development_correlations.csv`, `final_correlations.csv`: diversity của các base models.
- `calibration_bins.csv`, `select_false_*.csv`: xác suất và ví dụ lỗi.
- `history/`: logs/curves các phiên đã resume.
- `debug_bundle.zip`: gửi lại cùng ảnh public score và thông tin GPU để phân tích tiếp.

Run s6e11_v4_full_20261110T110126214001Z đã được xác nhận COMPLETE từ archive: 144 component, ~1.263 giờ GPU, có reuse V3. Runtime này chỉ là một lần đo; full vẫn có thể cần lâu hơn hoặc hơn một phiên khi cấu hình/máy khác;
không tăng lên 14–20 giờ trong một session, vì Kaggle giới hạn 12 giờ.
[Kaggle Notebook documentation](https://www.kaggle.com/docs/notebooks).
