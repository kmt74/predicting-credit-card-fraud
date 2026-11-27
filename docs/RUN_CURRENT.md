# Chạy V10.1.1 hiện tại

[Notebook](../notebooks/v10_fresh_train_full_ensemble_no_llm.ipynb) · [Pipeline chi tiết](V10_FRESH_TRAIN_GUIDE.md) · [Hai hotfix](V10_1_NUMERICAL_FIX.md).

## Chạy mới

1. Import notebook lên Kaggle, chọn **GPU T4×2**, Internet On để cài package.
2. Add Input competition S6E11 với `train.csv`, `test.csv`, `sample_submission.csv`. Run mới không cần V4/V5 hay prediction công cộng.
3. Giữ `MODE="FULL"`, `MODEL_SEEDS=None` (run mới dùng[20]), `INCLUDE_TABM=True`, `INCLUDE_GLOBAL_RANKER=True`; Run All.
4. Chỉ dùng submission khi `status.json` là COMPLETE và `smoke=false`. SMOKE là kiểm vận hành, không phải model để thi.

Raw strings → exact/digit/joint/pooled features →14 recipes và training-side HPO/crossfit → meta-CV/SELECT chọn policy → freeze/AUDIT → all-train retune/crossfit/full refit → replay ensemble/capped rank continuation/zones → CSV. Không có anchor V4 trong main; không gọi LLM, không lấy pretrained language weights hoặc public prediction CSV.

XGB/ranker/TabM dùng GPU0, Cat dùng GPU1 khi probe đạt; GLM/LGB dùng CPU. TabM chạy FP32 và bounded PLE. AUTO ghi backend thực ở `hardware.json`; hai T4 có VRAM riêng.5 folds/4 HPOtrials/max6000 trees/max40 epochs là cấu hình tối đa, không phải chứng nhận runtime.10 h/session và26 h/tổng là soft caps, có thể cần resume.

## Chạy tiếp output đang có

Thêm cùng competition và **một** dataset có toàn thư mục `v10_run` (contract, roles, HPO, teachers, sessions, checkpoints/predictions đã hoàn tất). Có thể dùng output run lỗi V10.0 đã biết hoặc gói resume V10.1 đã bàn giao. Tên dataset tùy ý; ZIP gốc cùng tên tải lại không chứng minh cùng run.

Giữ `MODEL_SEEDS=None` để kế thừa config/seed cũ, gồm **[74]** của run đã sửa. V10.1.1 bỏ qua contract snapshot trong `debug_bundle`, ưu tiên run hiện có trong OUT, chỉ báo mơ hồ nếu có nhiều run đầy đủ độc lập. Nếu cần chỉ định tay theo dataset đang dùng:

```python
RESUME_FROM=Path('/kaggle/input/datasets/khcminhtin/s6e11-v10-1-resume-input/v10_run')
```

Không trỏ vào `debug_bundle`; debug ZIP không đủ cache để resume. Với failed V10.0 đúng source/data/packages/config, migration giữ13 HPO/111 cache files, cách ly TabM FP16 lỗi và retry nhánh đó. Dataset resume đã tạo vẫn dùng với notebook10.1.1 vì engine revision vẫn `v10-fresh-1.1`.

Giữ code/config/data/packages của release trong suốt resume; session/total time caps được thay theo quota thực. Không tự sửa seed/model bank/feature/teacher giữa resume. Nếu đổi kỹ thuật, dùng OUT mới và lưu experiment ID mới. Các worker A/B/C để chia một run cho3 người chưa được triển khai.

## Đọc kết quả và gửi lỗi

| File trong v10_run | Ý nghĩa |
|---|---|
| `status.json`, `last_error.txt` | Trạng thái và exception gốc; wrapper assertion/papermill không phải nguyên nhân ban đầu |
| `logs/runtime.log`, `logs/events.jsonl` | Phase/model/backend/trial, heartbeat, free disk |
| `*/neural_numerics.json` | Precision, phạm vi input, số giá trị apply ngoài bin train |
| `audit_report.json` | AUDIT sau freeze; có số dòng và positives |
| `ensemble/selection_frozen.json`, `selected_meta_weights.json` | Recipe/policy/correction/weights đã chọn trước AUDIT |
| `final_meta_weights.json`, `full_refit_manifest.json` | Meta cuối và bằng chứng refit mọi training row |
| `prediction_bank.npz` | ID thật, conditional OOF, fold/full test margins để tái ensemble |
| `submission.csv` | Main sau ensemble và postprocess |
| `submission_before_rank_fusion.csv`, `submission_additive_control.csv` | Đối chứng correction và GLM mới |
| `submission_fold_ensemble.csv`, `submission_full_refit_ensemble.csv` | Đối chứng inference policy |
| `debug_bundle.zip` | Bundle log/JSON nhỏ để chẩn đoán, không thay full resume output |

Nếu PAUSED: giữ toàn bộ output và resume. Nếu ERROR: gửi debug bundle mới, không chỉ các dòng warning đầu log. Không xóa cache HPO đã thành công hoặc thay NaN bằng0 để ép xuất main.

Chưa có full COMPLETE/public score được xác nhận sau hotfix.23 tests, smoke và resume xác nhận vận hành; không chứng minh0.9555/0.956/0.95726. [Version/điểm có nguồn](EXPERIMENT_INDEX.md) và [hướng thí nghiệm tiếp theo](../planning/EXPERIMENT_BACKLOG.md) ghi rõ việc còn lại.
