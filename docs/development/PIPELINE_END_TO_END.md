# Pipeline hiện tại và cách mở thí nghiệm

Current runnable: [V10.1.1](../RUN_CURRENT.md). [Catalog](../EXPERIMENT_INDEX.md) phân biệt code đã triển khai, run đã quan sát, smoke và kế hoạch chưa thực hiện.

```mermaid
flowchart TD
    A[Competition CSV gốc hoặc full resume output] --> B[Schema / IDs / precision / fresh role contract]
    B --> C[Exact / digits / joint / pooled features]
    C --> D[Training-side HPO + crossfit encoder / teacher]
    D --> E[DEV bank mới: 14 recipes + crossfit / refit]
    E --> F[Meta CV + SELECT: recipe / fold-full / rank correction]
    F --> G[Freeze rồi báo AUDIT]
    G --> H[All-train retune + crossfit + full refit]
    H --> I[Refit frozen meta recipe + replay capped continuation / zones]
    I --> J[Model manifests + ID/rank CSV checks]
    J --> K[COMPLETE smoke=false: submissions + prediction bank]
```

PAUSED giữ cache để resume; ERROR giữ root traceback và debug bundle. Không xuất main từ bank thiếu members rồi báo COMPLETE. No LLM/public prediction source trong current; V7 là nhánh reproduction riêng.

Global HPO nằm trong supplied training partition; internal base OOF conditional on lựa chọn đó. SELECT/AUDIT không cung cấp labels cho DEV base fits. Sau AUDIT, final học mọi training row nên AUDIT không còn là test hợp lệ của final model. [Chi tiết validation](VALIDATION_PROTOCOL.md).

## Từ giả thuyết đến recipe mới

1. Đọc output hiện có và chọn một điểm chưa rõ: teacher, feature block, negative sampling, family contribution hoặc postprocess.
2. Tạo experiment ID/config/source revision mới nếu thay engine. Đối chứng cùng data/split/budget; không sửa source của run đang resume.
3. Chạy pilot có cả kết quả âm và failure. Chỉ mở rộng HPO khi có lý do từ feature/representation hoặc contribution.
4. Dùng DEV/SELECT đúng scope để shortlist, freeze; AUDIT chỉ report. Một split đã xem không trở lại độc lập sau khi đổi tên.
5. Final refit và CSV check; score public chỉ cập nhật khi nộp thật. Ghi source screenshot/API rõ ràng.
6. Thêm small report và registry entry, regenerate catalog, validate; giữ bank/models ngoài Git.

[Backlog](../../planning/EXPERIMENT_BACKLOG.md) ưu tiên đọc bank mới, ablation ensemble, teacher exact-vs-rich, feature/smoothing rồi mới mở thêm tabular/imbalance research.

## Các luồng khác vẫn còn trong repo

- Cached V4/V8: nghiên cứu correction trên role-compatible predictions; không gọi là train base mới.
- V6.2/LONG: controls/confirmation/nested procedures có scope riêng, chưa có full/public xác nhận.
- Tabular Lab: local tabular foundation/scratch branch, xuất role banks để nghiên cứu contribution.
- V7: public replay có exact hash/rank checks; không thay thế fresh training hoặc cung cấp OOF.
- Chia LONG cho3 người: mới là blueprint, chưa có worker/merger runnable. Chạy ba bản FULL giống nhau không phải chia workload.

[Sprint 6 ngày](../../planning/sprint_6_days/SPRINT_6_DAYS.md) và [12 task](../../planning/sprint_6_days/TASK_GUIDE.md) là snapshot phân công ban đầu. Không lấy trạng thái Todo ở đó làm evidence current đã/chưa hoàn thành run.
