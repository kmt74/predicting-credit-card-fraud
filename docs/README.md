# Tài liệu

## Dùng hiện tại

[V11 guide](V11_FINAL_GUIDE.md) và [implementation plan](../planning/V11_FINAL_PLAN.md) là mặc định mới. V10 giữ cho run cũ; V7 đã gỡ.

| Trang | Nội dung |
|---|---|
| [RUN_CURRENT](RUN_CURRENT.md) | V10.1.1: input, chạy mới/resume, outputs và debug |
| [EXPERIMENT_INDEX](EXPERIMENT_INDEX.md) | Catalog phiên bản và phân tích T03, kỹ thuật, model/ensemble, kết quả và giới hạn |
| [OUTPUT_RESULTS](OUTPUT_RESULTS.md) | Báo cáo cuối kỳ public/private, so sánh V3/V4/V5/V11 và kết luận; 42 dòng nguồn PDF |
| [PIPELINE_END_TO_END](PIPELINE_END_TO_END.md) | Luồng current và cách triển khai một thí nghiệm mới |
| [VALIDATION_PROTOCOL](VALIDATION_PROTOCOL.md) | Scope đánh giá, lineage và điều kiện ghép prediction |
| [ARTIFACTS](ARTIFACTS.md) | Cách định danh, lưu, resume và chia sẻ cache |
| [V10_FRESH_TRAIN_GUIDE](V10_FRESH_TRAIN_GUIDE.md) | Giải thích engine hiện tại và nghiên cứu upstream |
| [V10_1_NUMERICAL_FIX](V10_1_NUMERICAL_FIX.md) | NaN FP16/PLE, recovery 13 HPO, discovery debug_bundle |

## Các hướng được giữ để đối chiếu

| Trang | Phạm vi |
|---|---|
| [V4](V4_RUN_GUIDE.md), [V5](V5_RUN_GUIDE.md) | Chạy lại code lịch sử; không phải mặc định mới |
| [V5 research](V5_RESEARCH.md), [V6 debug](V6_DEBUG_FINDINGS.md) | Vì sao neural/HPO không cải thiện run đã quan sát |
| [V6.2](V6_RUN_GUIDE.md), [mapping](V6_PLAN_EXECUTION.md) | CPU encoded residual/imbalance controls; deferred được ghi rõ |
| [LONG](LONG_RUN_GUIDE.md) | All-in-one hướng non-neural; chưa chứng thực full/public |
| [Tabular Lab](TABULAR_LOCAL_GUIDE.md) | TabICL/TabM/FT-style, optional TabH2O; nhánh nghiên cứu riêng |
| [V8](OWN_RANK_FUSION_RUN.md) | Rank correction từ own cached bank; không train base mới |
| [Source review](SOURCE_REVIEW.md), [history](history/README.md) | Nguồn notebook ban đầu và snapshot cũ |
| [Task guide](TASK_GUIDE.md), [planning](../planning/README.md) | Phân công/sprint ban đầu và backlog hiện tại |

Giữ nguyên đường dẫn notebook/module để không phá source hashes và resume contract. Version cũ có thể được giữ vì mục đích tái lập, không có nghĩa nên tiếp tục chạy nó như current.

## Kiểm tra từng nhánh

Standard library: `validate_repo.py`, `build_experiment_index.py --check` và các `validate_v5.py`, `validate_v6.py`, `validate_long.py`, `validate_tabular.py`, `validate_own_rank.py`, `validate_v10.py`, `validate_v11.py` trong `scripts/`.

Regression ML: các `tests/test_*.py` tương ứng cần môi trường đúng nhánh; Tabular Lab có test pretrained checkpoint riêng. CI hiện tại của mỗi release nằm trong các report kiểm chứng, không coi CI của một source commit cũ là kiểm thử code mới chưa chạy.
