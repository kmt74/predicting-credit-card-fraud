# Việc cụ thể của bạn — 6 ngày, 24–29/11/2026

Bạn là **A: dữ liệu → EDA/cleaning → feature/ablation → phân tích lỗi → quyết định → submit**.
Mỗi ngày dự trù 4 giờ làm chủ động, gồm review/điều phối. B phụ trách training/inference, C giữ validation/ensemble/report.

| Ngày | Task của bạn | Các bước cần làm | Sản phẩm bàn giao |
|---|---|---|---|
| 24/11 | T01 | Thêm 2 collaborator, lập/kiểm team Kaggle; lấy 3 CSV; kiểm ID/schema/shape và hash; thống nhất đường dẫn chung | Data contract, hashes, link team/artifact |
| 25/11 | T04 | EDA missing/invalid/duplicate/imbalance/drift; cleaning có kiểm soát; tách fit/transform raw/domain/digit TE từ V3 | EDA figures, quality report, feature pipeline/schema |
| 26/11 | T07 | So raw/domain/digit TE cùng folds bằng LGB pilot; tối đa 2–3 mức smoothing; ghi cả ý tưởng không tăng | Ablation table, recipe/config/hash |
| 27/11 | T10 | Đọc lỗi SELECT theo segment, feature importance/calibration; so AUC/AP/runtime; chốt shortlist trước freeze | Error report, figures, shortlist |
| 28/11 | T13 | Sau C freeze, xem AUDIT; so với anchor và CI; quyết định giữ anchor/challenger, không tune lại theo AUDIT | Decision record, audit table, danh sách file/model final |
| 29/11 | T16 | Check CSV với sample thật, ID/order/299984 dòng/xác suất; nộp và chọn final trước 20:00; lưu score thật/commit | Submission ledger và bằng chứng nộp |

Mỗi ngày phối hợp B về feature interface/data hashes và C về split/metric/freeze. Cuối ngày 6 cùng nghiệm thu report/demo/repo.
Không dùng nhầm submission.csv V3 ensemble 0.95101 làm file anchor LightGBM 0.95119. Điểm 0.95119 là lịch sử; run mới phải đo lại.

[Toàn bộ 18 task và tiêu chí](SPRINT_6_DAYS.md) · [Luồng pipeline từ đầu đến cuối](../docs/PIPELINE_END_TO_END.md).
