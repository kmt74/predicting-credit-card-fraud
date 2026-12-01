# Notebook

Current: [V11 own final](v11_own_final_pipeline_no_llm.ipynb), [input/resume guide](../docs/RUN_CURRENT.md).

| File | Vai trò |
|---|---|
| [v1_initial](v1_initial.ipynb) | Original V1; lịch sử |
| [v2_debug_spline](v2_debug_spline.ipynb) | Original V2; chưa xác nhận output riêng |
| [v3_baseline](v3_baseline.ipynb) | Original V3; measured baseline |
| [v4_experimental_gpu](v4_experimental_gpu.ipynb) | Original V4; complete historical bank |
| [v5_full_t4x2_no_llm](v5_full_t4x2_no_llm.ipynb) | Neural HPO lịch sử, không vượt retained anchor |
| [archive/v6_initial](archive/v6_initial_20261125.ipynb) | Snapshot trước V6.2 |
| [v6_encoded_residual](v6_encoded_residual_no_llm.ipynb) | V6.2 CPU controls/confirmation |
| [v6_long_all_in_one](v6_long_all_in_one_no_llm.ipynb) | LONG một người; worker phân tán chưa có |
| [tabular_local](tabular_local_t4x2_no_llm.ipynb) | Nhánh tabular/foundation local độc lập |
| [v8_own_rank_fusion](v8_own_rank_fusion_logged.ipynb) | Hậu xử lý own prediction bank |
| [v10_fresh_train](v10_fresh_train_full_ensemble_no_llm.ipynb) | V10.1.1 riêng, engine revision1.1; V10 đã có public/private, chờ log/manifest xác nhận exact release |
| [t03_v3_ensemble_diagnosis](t03_v3_ensemble_diagnosis.ipynb) | Phân tích V3 lịch sử; không còn là T03 hiện hành |
| [t03_v4_ensemble_diagnosis](t03_v4_ensemble_diagnosis.ipynb) | T03 hiện hành: report ghi rerun V4 COMPLETE archive local; raw prediction CSVs không commit trong repo |

V10.0/10.1 trước hotfix xem git ref trong [catalog](../docs/EXPERIMENT_INDEX.md); không tạo file giả “V9”. Nhãn version của notebook Kaggle không tự ánh xạ thành số version trong repo.

V1–V4 giữ nguyên bytes theo [provenance](../reports/provenance.json). Notebook được build từ engine phải cập nhật bằng builder tương ứng và kiểm source manifest; thay formatting cũng có thể đổi notebook hash. Đợt dọn tài liệu không thay notebook/engine nào.

Notebook T03 V3 ở trên chỉ là bản lịch sử; T03 hiện hành dùng V4 theo [báo cáo](../reports/results/V4/T03_ENSEMBLE_ANALYSIS.md).

[Báo cáo public/private 01/12](../docs/OUTPUT_RESULTS.md) cập nhật đánh giá các submission. Điểm file V11 đã quan sát không thay cho xác nhận source/config/FULL run artifacts.

[V11 notebook](v11_own_final_pipeline_no_llm.ipynb) và [guide](../docs/guides/V11_FINAL_GUIDE.md) là bản mới. V7 đã gỡ; V8 chỉ giữ own logic với helpers chung. V10 vẫn được giữ để tiếp tục run cũ.
