# T02 — Review kết quả benchmark hiện có

**Ngày review:** 2026-11-30  
**Phạm vi:** Đối chiếu evidence V3 đang lưu trong repo với yêu cầu T02. Đây là review kết quả lịch sử, không phải một lần benchmark mới và không xác nhận T02 hoàn tất.

## Yêu cầu của task

T02 yêu cầu chạy CatBoost và XGBoost trên cùng dataset/folds với LightGBM đã thống nhất với T01; xuất predictions theo ID; so AUC, AP, số cây, runtime, correlation và nhóm lỗi. Early stopping phải dùng inner validation, không dùng nhãn outer validation. Chi tiết: [TASK_GUIDE.md — T02](../../docs/TASK_GUIDE.md#t02).

## Evidence V3 hiện có

`reports/results/V3/final_fold_metrics.csv` có kết quả của CatBoost, XGBoost và LightGBM trên 5 folds. Bảng dưới là **trung bình số học các metric theo fold**; `tổng runtime` là tổng thời gian fit ghi cho 5 folds, không phải benchmark mới trên môi trường đã cố định.

| Model | Folds | Mean fold AUC | SD AUC giữa folds | Mean fold AP | Tổng runtime (giây) | Mean rounds |
|---|---:|---:|---:|---:|---:|---:|
| CatBoost | 5 | 0.949587 | 0.002592 | 0.529599 | 8575.2 | 3653.4 |
| XGBoost | 5 | 0.950149 | 0.002618 | 0.528126 | 3053.6 | 3237.4 |
| LightGBM | 5 | 0.950489 | 0.002664 | 0.529192 | 2361.0 | 2613.4 |

Theo [correlation Pearson V3](../results/V3/final_correlation_pearson.csv), correlation với LightGBM là 0.98783 cho CatBoost và 0.98988 cho XGBoost. Đây là correlation của predictions được tổng hợp trong run V3; correlation cao không tự chứng minh model không có giá trị bổ sung.

Params V3 đã lưu tại [best_parameters.json](../v3_measured/best_parameters.json), cấu hình và package versions tại [config_at_start.json](../v3_measured/config_at_start.json). Các số trên là evidence lịch sử để tham khảo, không gán cho split T01 mới hoặc cho public score.

## Khoảng trống so với acceptance criteria

- Task yêu cầu dùng split chung đã chốt với T01. Các file báo cáo V3 được kiểm tra không cung cấp fold assignments, nên từ snapshot này chưa xác nhận được split trùng với lần T01 hiện tại.
- Snapshot báo cáo không có predictions theo ID để tái tính metric/correlation hoặc phân tích các nhóm lỗi trên cùng các dòng.
- Vì vậy chưa thể kết luận từ evidence này model nào thực sự khác LightGBM trên split mới, hoặc đưa ra một nguyên nhân tune có căn cứ cho lần chạy đó.

## Bước tiếp theo để hoàn tất T02

1. Nhận split/fold manifest, dataset fingerprint và LightGBM predictions/metrics từ T01.
2. Chạy CatBoost và XGBoost với recipe V3 làm điểm xuất phát trên cùng folds. Bắt đầu một fold để đo runtime; dùng inner validation cho early stopping và lưu thiết bị/package versions.
3. Xuất predictions theo ID cho ba model; tính AUC/AP trên cùng validation rows, rounds, runtime, correlation và phân tích lỗi theo nhóm.
4. Lưu config, split/data hashes, bảng metrics và liên kết tới artifacts predictions. Không commit full labels, OOF/test banks, models hoặc ZIP; xem [reports README](../README.md) và [artifact contract](../../docs/ARTIFACTS.md).

**Trạng thái:** Review-only; T02 chưa được xác nhận hoàn tất. Không có model nào được train lại trong lần review này.

## Công cụ đối chiếu predictions

Thêm [compare_t02_predictions.py](../../scripts/compare_t02_predictions.py) để căn predictions theo ID, xác thực ID/label/probability, tính ROC-AUC, average precision và correlation Pearson; có thể truyền thêm các segment đã chia nhóm để tính metrics theo nhóm. Công cụ xuất SHA256 của từng input trong JSON report. Runtime, số rounds, thiết bị và params có thể được đính kèm trong metadata model.

Ví dụ sau khi có artifacts từ run chung:

```powershell
python scripts\compare_t02_predictions.py `
  --labels path\to\validation_labels.csv `
  --prediction lightgbm=path\to\lightgbm_predictions.csv `
  --prediction catboost=path\to\catboost_predictions.csv `
  --prediction xgboost=path\to\xgboost_predictions.csv `
  --segments path\to\validation_segments.csv `
  --run-metadata path\to\run_metadata.json `
  --output reports\t02\comparison.json
```

Mỗi predictions CSV có schema `id,is_fraud`; thứ tự dòng có thể khác nhưng tập ID phải khớp tuyệt đối với labels. Run metadata nên có `split_manifest_sha256` và `models` object, ví dụ model entry gồm `runtime_seconds`, `rounds`, `device` và `params`. Tool không train model, không xác minh split manifest độc lập và không thay thế artifacts predictions; T02 chỉ được xác nhận sau khi chạy trên split T01 đã thống nhất.
