# Sprint kỹ thuật 6 ngày — 24–29/11/2026

**9 task nghiên cứu/thực nghiệm**, chia thành ba chặng. Mỗi người giữ một hướng kỹ thuật xuyên suốt; một task thường kéo dài 1–2 ngày, không ép chia thành việc vụn theo ngày.

| Chặng | Khúc Minh Tiến (A) | Sơn Trần (B) | Châu Nguyễn Tố Trinh (C) |
|---|---|---|---|
| 24–25/11: hiểu và chạy baseline | T01 tái chạy LGB, EDA, tìm giả thuyết | T02 benchmark CatBoost/XGBoost | T03 phân tích vì sao ensemble V3 thua LGB |
| 26–27/11: thí nghiệm cải tiến | T04 FE ablation | T05 Optuna và OOF bank | T06 weighted blend / logistic / ExtraTrees stacking |
| 28–29/11: xác nhận và chạy cuối | T07 kiểm độ ổn định, chốt config ngày 28 | T08 train final, test predictions ngày 29 | T09 ghép ensemble, đối chiếu Kaggle ngày 29 |

Mỗi task dự kiến 6 giờ chủ động: **18 giờ/người, tổng 54 giờ-người**. Runtime máy tính riêng và đo từ lần chạy đầu; training có thể chạy nền.
Baseline đối chiếu là **LightGBM V3**, public lịch sử **0.95119**. Ensemble V3 mặc định public **0.95101** là câu hỏi nghiên cứu cho C, không phải phương án bắt buộc phải giữ.

## Sản phẩm của sprint

- Biết 3 booster mạnh/yếu ở đâu trên cùng split.
- Có ablation chỉ ra feature nào tăng/giảm điểm.
- Có benchmark single, blending và stacking, giải thích marginal gain của từng model.
- Có shortlist được kiểm qua fold/seed/CI, một cấu hình train/inference cuối và CSV đã kiểm tra.
- Ghi kết quả trong notebook/bảng experiment; không dành task riêng cho quản lý repo, họp, slide hoặc nghiệm thu.

## Mốc bàn giao kỹ thuật

1. Ngày 24: dùng chung split/folds V3 hoặc split chung mới do A cung cấp; A/B/C đọc baseline song song.
2. Cuối 27/11: B giao prediction bank OOF/SELECT mới; C hoàn tất so ensemble sau khi nhận bank. Trước đó C dùng artifact V3 để nghiên cứu code/phương pháp.
3. Trước 16:00 ngày 28/11: A freeze model/feature/ensemble policy sau kiểm chứng; B bắt đầu final training.
4. Trước 14:00 ngày 29/11: B giao final OOF/test predictions; trước 19:00 C giao CSV; A nộp trước **20:00**.

Ngày 30/11 chỉ là buffer sự cố. Deadline Kaggle 01/12/2026 06:59 UTC+7 theo [timeline](https://www.kaggle.com/competitions/playground-series-s6e11/overview/abstract).
Tất cả task hiện Todo; đây là kế hoạch thực nghiệm, chưa có training/submission mới từ việc cập nhật tài liệu.

[Hướng dẫn thí nghiệm từng task](../docs/TASK_GUIDE.md) · [CSV mô tả ngắn](COREACH_TASKS_6_DAYS.csv) · [Pipeline và cách so sánh](../docs/PIPELINE_END_TO_END.md).
