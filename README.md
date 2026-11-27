# Predicting Credit Card Fraud

Repo chung của nhóm 3 người cho [Kaggle Playground S6E11](https://www.kaggle.com/competitions/playground-series-s6e11). Target `is_fraud`, metric ROC-AUC, submission `id,is_fraud`.

## Bản đang dùng: V10.1.1

[Notebook hiện tại](notebooks/v10_fresh_train_full_ensemble_no_llm.ipynb) · [Chạy mới/resume/debug](docs/RUN_CURRENT.md) · [Hotfix TabM và auto-discovery](docs/V10_1_NUMERICAL_FIX.md).

Train từ competition CSV: exact/digit/joint/pooled features →14 recipes GLM/NB/boosters/ranker/TabM → HPO/crossfit → chọn ensemble và freeze/AUDIT → all-train retune/full refit → capped rank continuation/zones. Main không lấy V4 làm anchor, không gọi LLM hay đọc public prediction CSV.

**Trạng thái:**23 tests và CI Python 3.12/3.13 đã qua; smoke/resume giữ seed 74 và19 CSV không đổi byte. Chưa có full COMPLETE/public score sau hotfix. [Bằng chứng](reports/v10_1/discovery_fix_verification.json).

- Run mới: chỉ Add Input competition, T4×2, Internet On, FULL, Run All.
- Run tiếp: thêm output V10 đầy đủ hoặc dataset resume đã bàn giao. Giữ `MODEL_SEEDS=None` để kế thừa seed/config; ZIP/dataset V10.1 tiếp tục dùng được với10.1.1.
- Lỗi nhận cả `v10_run` và `v10_run/debug_bundle` đã sửa; đọc [cách chỉ định RESUME_FROM](docs/RUN_CURRENT.md) nếu có nhiều run thực.
- Khi ERROR gửi `debug_bundle.zip`; khi PAUSED giữ toàn bộ output để resume. Debug ZIP riêng không đủ training cache.

## Kết quả đã có bằng chứng

| Hướng | Public ROC-AUC | Cách hiểu |
|---|---:|---|
| V3 LightGBM | 0.95119 | Đối chứng lịch sử; khác main tree_mix0.95101 |
| V4 logistic_rank | 0.95146 | Prediction riêng của nhóm |
| V8 own zones-only | 0.95153 | Hậu xử lý bank cũ; challenger0.95151, main giữ0.95146 |
| V7 Dennis reproduction | 0.95726 | Tái tạo prediction cộng đồng; không phải model riêng train đạt điểm này |
| V10.1.1 fresh training | Chưa đo | Bản đang chạy thử sau fix, không suy ra score từ smoke/HPO |

Các số public trên được ghi từ ảnh người dùng, chưa truy vấn lại tài khoản Kaggle. HPO, SELECT, AUDIT và public là các phạm vi khác nhau. [Kết quả/nguồn/archive](docs/OUTPUT_RESULTS.md).

## Các version và hướng thử nghiệm

[Catalog đầy đủ14 mốc](docs/EXPERIMENT_INDEX.md) ghi cho từng bản: inputs, features, model, tuning/ensemble, kết quả, giới hạn và nguồn. [Registry JSON](reports/experiments/registry.json) là dữ liệu gốc cho catalog.

| Nhóm | Mục đích | Đọc/chạy |
|---|---|---|
| V1–V4 | Baseline, spline/digit/value/token TE, residual/MLP, stack | [Catalog](docs/EXPERIMENT_INDEX.md); notebook gốc giữ nguyên |
| V5 | Neural HPO/periodic thử rộng; run hoàn tất nhưng không vượt anchor | [Chẩn đoán V5](docs/V6_DEBUG_FINDINGS.md) |
| V6 initial / V6.2 | Encoded residual + imbalance controls, FIT confirmation/nested meta | [V6.2](docs/V6_RUN_GUIDE.md), [mapping/deferred](docs/V6_PLAN_EXECUTION.md) |
| V6 LONG | All-in-one GLM/hierarchy/sparse/boosters/EBM, validation sâu | [LONG](docs/LONG_RUN_GUIDE.md); worker3 người chưa triển khai |
| Tabular Lab | Local TabICLv2, TabM PLE/periodic, FT-style; optional TabH2O | [Tabular Lab](docs/TABULAR_LOCAL_GUIDE.md); chưa có public riêng xác nhận |
| V7 / V8 | Tái tạo public rank recipes / adapt vào prediction riêng | [V7](docs/V7_RANK_ANALYSIS_AND_RUN.md), [V8](docs/OWN_RANK_FUSION_RUN.md) |
| V10.0 →10.1 →10.1.1 | Fresh bank → sửa NaN FP16/PLE → sửa resume discovery | [Current guide](docs/RUN_CURRENT.md), [hotfix history](docs/V10_1_NUMERICAL_FIX.md) |

V10.0/10.1 cũ có git ref trong catalog; đường dẫn notebook V10 hiện tại luôn chứa bản10.1.1. Không suy diễn version repo từ nhãn “Mullet Ver…” hoặc `results (n).zip` được tải lại.

## Hướng làm tiếp

[Backlog thí nghiệm](planning/EXPERIMENT_BACKLOG.md): hoàn tất FULL và đọc bank mới trước; sau đó ablate teacher/view/NN, xác nhận ensemble contribution và rank correction trên đúng roles. Không nhân thêm model/HPO mà chưa có đối chứng.

[Sprint 6 ngày và CSV Coreach](planning/README.md) là snapshot phân công ban đầu, không phải live task status. Các kế hoạch nghiên cứu/prompt cũ được giữ để biết ý tưởng nào đã triển khai, deferred hoặc chưa chạy.

## Làm việc và kiểm tra

Thay đổi làm trên **`kmt`**, push nhánh đó rồi merge vào **`main`** sau checks. [Quy trình](CONTRIBUTING.md).

```text
git clone --branch kmt https://github.com/kmt74/predicting-credit-card-fraud.git
cd predicting-credit-card-fraud
python scripts/validate_repo.py
python scripts/build_experiment_index.py --check
python scripts/validate_v10.py
```

Ba lệnh kiểm cấu trúc/cú pháp/catalog dùng standard library, không train model. Môi trường ML phù hợp mới chạy `python tests/test_v10.py`. Bộ kiểm của các hướng cũ được ghi trong [docs index](docs/README.md).

| Thư mục | Nội dung |
|---|---|
| [notebooks/](notebooks/README.md) | Notebook Kaggle; đường dẫn ổn định để không hỏng resume/hashes |
| [src/](src) | Engine theo từng hướng |
| [docs/](docs/README.md) | Hướng dẫn hiện tại, catalog, validation và lịch sử |
| [reports/](reports/README.md) | Metric/checks/provenance; không có full prediction/model bank |
| [planning/](planning/README.md) | Backlog hiện tại và kế hoạch lịch sử |
| [scripts/](scripts) / [tests/](tests) | Builders, validation, regression tests |

Raw CSV, OOF kèm nhãn, checkpoint, ZIP output và submissions lớn ở Kaggle/private storage, được ignore trong Git. [Artifact contract](docs/ARTIFACTS.md) · [Validation](docs/VALIDATION_PROTOCOL.md) · [Changelog](CHANGELOG.md).
