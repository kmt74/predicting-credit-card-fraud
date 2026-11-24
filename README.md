# Predicting Credit Card Fraud

Kho làm việc chung cho nhóm 3 người — [Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11).
Metric chính: ROC-AUC; target is_fraud; CSV nộp có hai cột id,is_fraud.

**Baseline đã đo: LightGBM V3, public AUC 0.95119.** Điểm lấy từ ảnh kết quả người dùng được phân tích trong chat cũ ngày 10/11/2026, chưa truy vấn lại tài khoản Kaggle.
File submission.csv mặc định của V3 là tree mix đạt **0.95101**. Anchor cần giữ là **submission_lightgbm.csv**.

**Deadline:** 30/11/2026 23:59 UTC = **01/12/2026 06:59 UTC+7**.
Sprint kỹ thuật **6 ngày, 24–29/11/2026**: 3 hướng song song — LightGBM/FE/robustness (Tiến), base models/tuning/final train (Sơn), ensemble/diversity/final predictions (Trinh). Có **12 task: 3 task khảo sát + POC ngoài baseline và 9 task thực nghiệm/tích hợp**, giữ khoảng 18 giờ chủ động/người.
Hạn nội bộ **29/11 lúc 20:00 UTC+7**. [Nguồn timeline và evaluation](https://www.kaggle.com/competitions/playground-series-s6e11/overview/abstract).

| Bản | Nội dung | Tình trạng |
|---|---|---|
| [V1](notebooks/v1_initial.ipynb) | EDA, 5 recipe, 3 booster + Optuna, ExtraTrees | Lịch sử; người dùng báo public khoảng 0.946 |
| [V2](notebooks/v2_debug_spline.ipynb) | Inner early stopping, spline, correction, stack/blend | Lịch sử; chưa có public riêng được xác nhận |
| [V3](notebooks/v3_baseline.ipynb) | Digit/value TE, nested cross-fitting, diagnostics | **Baseline đã chạy; LightGBM 0.95119**; whole pipeline ~8h44 CPU |
| [V4](notebooks/v4_experimental_gpu.ipynb) | Token/pooled TE, GLM + residual trees/MLP, full refit, resume | Đã xác nhận COMPLETE, 144 component, ~1.263 giờ GPU; public chưa xác nhận |

V3 code-only và V3 có giải thích chứa cùng 22 code cells; dùng một V3 chuẩn. Xem [provenance và hash](reports/provenance.json).
Các notebook được giữ nguyên byte từ bản bàn giao. Chưa có V5 được tuyên bố hoàn thành.

[Pipeline thí nghiệm](docs/PIPELINE_END_TO_END.md): chạy baseline → FE/model ablation → Optuna/OOF → nghiên cứu blend/stack → kiểm độ ổn định → final train/inference → đối chiếu Kaggle.

## Output đã chạy và đối chiếu archive

Đã kiểm bốn ZIP trong Downloads: results.zip = V1; results (1).zip = V3; results (2)/(3).zip là cùng một run V4, trùng SHA256 mọi file bên trong. Chưa thấy output V2 trong bốn ZIP.
V4 đã **COMPLETE, 144/144 component**, SELECT AUC **0.95333258**, AUDIT AUC **0.95120451**, ~**1.263 giờ GPU** có reuse V3. Đây là điểm nội bộ, chưa có public V4.
[Báo cáo tổng hợp và file cần dùng](docs/OUTPUT_RESULTS.md) · [Manifest/metrics V1–V4](reports/results/).
Gói FULL giữ ba ZIP gốc trong thư mục phiên bản; gói REVIEW là bản nhẹ. Các ZIP/OOF/checkpoint đầy đủ không đưa vào Git.

## Bắt đầu

1. Đọc [kế hoạch 6 ngày](planning/SPRINT_6_DAYS.md) và [việc của bạn](planning/YOUR_TASKS.md).
2. Lấy toàn bộ output V3 của notebook Kaggle **Mullet Ver1** đúng version đã chạy; đối chiếu input/split/anchor với [baseline.json](reports/baseline.json). Baseline cũ là đối chứng; sprint có task triển khai/chạy pipeline từ raw, không chỉ tái dùng file prediction.
3. Muốn chạy từ đầu: import V3 lên Kaggle, Add Input competition, chọn preset theo ngân sách rồi Save Version → Save & Run All. V3 mặc định full, ba booster chạy **CPU**.
4. V4 cần competition và output V3, GPU/Internet; đọc [V4 run guide](docs/V4_RUN_GUIDE.md). Kiểm status.json=COMPLETE; PAUSED cần resume toàn bộ output có checkpoints.

~~~powershell
git clone https://github.com/kmt74/predicting-credit-card-fraud.git
cd predicting-credit-card-fraud
python scripts/validate_repo.py
python scripts/check_submission.py --sample data/raw/sample_submission.csv --submission artifacts/v3/submission_lightgbm.csv
~~~

Kiểm repo dùng Python standard library, không cần cài ML. Notebook dùng môi trường Kaggle.
[requirements-v3-observed.txt](requirements-v3-observed.txt) ghi core versions của run cũ, chưa phải môi trường được tái dựng hôm nay.

## Cộng tác

Dùng một repo; main cho mốc đã review, nhánh codex/task-id-noi-dung cho từng thay đổi.
Mỗi PR gắn task, giả thuyết, cùng split/input hash/seed, AUC/AP/runtime, artifact link; một người khác review.
[Workflow và version](CONTRIBUTING.md) · [Validation](docs/VALIDATION_PROTOCOL.md) · [Artifact](docs/ARTIFACTS.md).

Raw data, OOF kèm nhãn, checkpoint và submission CSV ở Kaggle/private storage; Git giữ code và metric tổng hợp.
Repo ban đầu private cho nhóm. Chỉ định một người submit; kiểm rules hiện hành và lập cùng team Kaggle trước chia sẻ output riêng.

## Coreach

[Kế hoạch](planning/SPRINT_6_DAYS.md) có 12 task kỹ thuật, owner/reviewer, ngày, công sức, phụ thuộc và tiêu chí xong.
[CSV 12 task khảo sát/thực nghiệm](planning/COREACH_TASKS_6_DAYS.csv) để copy nhanh, đã có tên thật và deadline UTC+7. [Hướng dẫn R01–R03 và T01–T09](docs/TASK_GUIDE.md) có đầu vào/đầu ra, các bước và điều kiện hoàn thành.
[COREACH_COPY_PASTE.txt](planning/COREACH_COPY_PASTE.txt) là bản text rút gọn.
[tasks.json](planning/tasks.json) là dữ liệu trung lập, **không khẳng định là schema import Coreach**.
Task chưa được lưu trên Coreach. CSV dùng tên thành viên của Reach mullet: Khúc Minh Tiến, Sơn Trần và 24021647 Châu Nguyễn Tố Trinh.

[Nguồn chat và phiên bản](docs/SOURCE_REVIEW.md) · [Bằng chứng V3](reports/v3_measured/) · [Kiểm thử bàn giao cũ](reports/history/).
Lần gom repo này kiểm hash/cú pháp/cấu trúc và submission cũ; không train full hay tạo điểm Kaggle mới.
