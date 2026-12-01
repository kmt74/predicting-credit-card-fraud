# Predicting Credit Card Fraud

Repo nhóm3người cho [Kaggle S6E11](https://www.kaggle.com/competitions/playground-series-s6e11). Metric ROC-AUC, target `is_fraud`, submission `id,is_fraud`.

## Bản cuối hiện tại: V11 own-only

[Notebook V11](notebooks/v11_own_final_pipeline_no_llm.ipynb) · [Cách chạy](docs/V11_FINAL_GUIDE.md) · [Plan và mapping các version](planning/V11_FINAL_PLAN.md).

V11 tổng hợp **feature/additive từ V3/V4, crossfit teacher/offset từ V6, hierarchy/sparse spline/bagged greedy từ LONG, own correction gate từ V8 và debug/resume từ V10**. Train mới từ CSV, không lấy V4 làm main mặc định, không nhập prediction của người khác, không LLM.

- Default14recipes:5GLM, sparse spline additive,4LGB (có exact-vs-rich teacher control), residual XGB rich,2CatBoost, global pairwise ranker.
- Neural OFF mặc định; TabM FP32 là recipe15 tùy chọn trước run mới.
- Supervised means/ridge/greedy/bagged greedy và family-drop candidates; chọn fold/full/half inference trên SELECT.
- Capped rank continuation/tail/soft-zone chỉ dùng khi qua conditional cross-SELECT gate. Không hard-zero theo vùng train rồi mặc định coi test sạch.
- Freeze trước AUDIT; sau đó all-train retune/crossfit/full refit, manifests, weights và CSV đối chứng.

**Đã kiểm:**10unit tests, CPU smoke đủ14nhánh và full-workflow refits trên sample gốc; xem [scope](reports/v11/IMPLEMENTATION_SCOPE.json), [verification](reports/v11/LOCAL_VERIFICATION.json). PDF ngày 01/12 có file `submission_ver11.csv` đạt **public 0.95295 / private 0.94864**. Chưa có hash/config/run manifest để xác nhận exact release và FULL T4; không suy ra đóng góp từng kỹ thuật từ điểm này.

## V10 đã có kết quả

[Notebook V10.1.1](notebooks/v10_fresh_train_full_ensemble_no_llm.ipynb) · [Hướng dẫn V10](docs/V10_FRESH_TRAIN_GUIDE.md) · [Hotfix/resume V10](docs/V10_1_NUMERICAL_FIX.md).

V10 đạt **public 0.95106 / private 0.94823**, theo submission được người dùng xác nhận. V11 được đánh giá riêng; log và manifest FULL của V10 sẽ bổ sung khi có.

## Chạy và resume

Run mới: Add Input **competition CSV gốc**, T4×2, Internet On, FULL, Run All. Không cần V4/V5/V7/V10 outputs. Default seed74; caps5folds,8HPOtrials/model,6000rounds và full-data retune là cấu hình tối đa, chưa benchmark thời gian FULL.

V11 là revision mới `v11-final-1.0`, OUT `v11_run`: **không resume V10 HPO/checkpoints thành V11** vì teacher/features/models đã đổi. Run V10 đang tiến triển có thể tiếp tục bằng notebook V10 cũ; không sửa source giữa chừng. V11 resume chỉ nhận full V11 output cùng release/config/data/packages, bỏ qua debug snapshots.

[Quick guide](docs/RUN_CURRENT.md), [chi tiết V11](docs/V11_FINAL_GUIDE.md), [V10 legacy guide](docs/V10_FRESH_TRAIN_GUIDE.md).

## Kết quả public và private

**[Báo cáo so sánh và kết luận](docs/OUTPUT_RESULTS.md)** · [PDF nguồn](reports/leaderboard/2026-12-01/All_sub_ml.pdf) · [42 dòng điểm có truy vết](reports/leaderboard/2026-12-01/submissions.json).

| Phiên bản | Public | Private |
|---|---:|---:|
| V3 LightGBM | 0.95119 | 0.94763 |
| V3 ensemble | 0.95101 | 0.94791 |
| V4 logistic-rank | 0.95146 | 0.94845 |
| V5 | 0.95146 | 0.94845 |
| V8 challenger | 0.95151 | Chưa có |
| V8 zones-only | 0.95153 | Chưa có |
| V10 | 0.95106 | 0.94823 |
| V11 | **0.95295** | **0.94864** |

File V11 hơn V4 rank **+0.00149 public / +0.00019 private**. Đây là chênh điểm quan sát, chưa có kiểm định private hay ablation để quy gain cho một kỹ thuật. Điểm từ PDF người dùng, không phải API export. **V7 đã gỡ** khỏi notebook/source runner/workflow và catalog kết quả nhóm. Provenance cũ chỉ ở [history](reports/history/RETIRED_EXTERNAL_V7.json), không thuộc achievement hoặc input của V11.

## Các hướng và tài liệu

- [Catalog phiên bản và phân tích](docs/EXPERIMENT_INDEX.md), [registry JSON](reports/experiments/registry.json): inputs/features/models/ensemble/score/giới hạn từng bản của nhóm.
- [Plan V11](planning/V11_FINAL_PLAN.md): phần đã kết hợp, gate và các hướng deferred; không gom mọi thuật toán vào default.
- [Backlog](planning/EXPERIMENT_BACKLOG.md): hoàn tất FULL, so contribution và ablate có đối chứng trước mở thêm model.
- [Notebook index](notebooks/README.md), [docs index](docs/README.md), [reports index](reports/README.md), [planning snapshot](planning/README.md), [changelog](CHANGELOG.md).

## Workflow

Thay đổi làm trên **kmt**, push rồi merge vào **main** sau checks. [CONTRIBUTING](CONTRIBUTING.md).

```text
python scripts/validate_repo.py
python scripts/build_experiment_index.py --check
python scripts/validate_v11.py
python tests/test_v11.py
```

Ba lệnh đầu chỉ kiểm cấu trúc/source/catalog; test ML cần môi trường phù hợp. Raw CSV/OOF/models/ZIP không commit Git. [Validation](docs/VALIDATION_PROTOCOL.md) · [Artifacts](docs/ARTIFACTS.md).
