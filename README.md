# Predicting Credit Card Fraud

Kho làm việc chung cho nhóm 3 người — [Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11).
Metric chính: ROC-AUC; target is_fraud; CSV nộp có hai cột id,is_fraud.

**V10.1.1:** [notebook hiện tại](notebooks/v10_fresh_train_full_ensemble_no_llm.ipynb) đã sửa auto-resume nhận nhầm `debug_bundle` thành run thứ hai. Dataset/ZIP resume V10.1 giữ nguyên;23tests và hai lần notebook resume đã qua. [Chi tiết và dòng sửa nhanh](docs/V10_1_NUMERICAL_FIX.md).

**V10.1 HOTFIX results (5).zip:** [notebook V10 đã vá](notebooks/v10_fresh_train_full_ensemble_no_llm.ipynb), [lỗi TabM NaN và cách giữ13HPO/seed74](docs/V10_1_NUMERICAL_FIX.md). FP32, bounded PLE, finite checks; không đổi nhánh cây/GLM. Add Input competition + output run lỗi để chạy tiếp. [Verification V10.1](reports/v10_1/verification.json); chưa full T4 sau hotfix.

**V10 Fresh Train + Full Ensemble:** [notebook train mới từ CSV gốc](notebooks/v10_fresh_train_full_ensemble_no_llm.ipynb), [chẩn đoán output và hướng dẫn](docs/V10_FRESH_TRAIN_GUIDE.md). Không cần V4/public prediction/LLM.14recipes: exact/digit/joint/pooled TE, GLM/NB, residual LGB/XGB, CatBoost, pairwise ranker, official TabM random init; HPO → crossfit → chọn/freeze ensemble → AUDIT → full-data retune/refit → capped rank continuation/zones. Đã qua CPU smoke, chưa đo full T4/public score; xem [verification](reports/v10/local_verification.json).

**V8 Own Rank Fusion:** [notebook chỉ dùng prediction của nhóm](notebooks/v8_own_rank_fusion_logged.ipynb), [input/cách chạy/log](docs/OWN_RANK_FUSION_RUN.md). Học zones trên FIT, nested SELECT chọn rank correction/cap/tails từ V4 và own LONG/Tabular tương thích, freeze rồi báo AUDIT. Không cần CSV public/pinned inputs, không gọi LLM. V7 và V8 đều có runtime.log/events.jsonl/last_error/status/debug_bundle.zip.

**V7 tái lập rank fusion:** [notebook CPU](notebooks/v7_rank_reproduction_and_refinements.ipynb), [phân tích công thức/version/nguồn và cách chạy](docs/V7_RANK_ANALYSIS_AND_RUN.md), [kiểm thử](reports/rank_v7/LOCAL_TEST_REPORT.json). Reproduce Monya V8, Dennis V52 dùng Monya V6 và clipped AG–AC continuation bằng pinned CSV; main tách khỏi unscored variants/own-heldout tuning. Không gọi/train LLM khi chạy, nhưng public inputs có upstream LM và leaderboard-fit lineage. Chưa có public AUC mới.

**Tabular Lab mới, độc lập với LONG:** [notebook T4×2](notebooks/tabular_local_t4x2_no_llm.ipynb), [phân tích và cách chạy/ghép cây](docs/TABULAR_LOCAL_GUIDE.md), [kiểm thử](reports/tabular/LOCAL_TEST_REPORT.json). TabICLv2 local + official TabM PLE/periodic + FT-style train từ đầu; TabH2O local tùy chọn khi có weights. Xuất FIT OOF, SELECT/AUDIT và test predictions theo ID. Không gọi LLM hay prediction API; chưa có public AUC mới.

**V6.2 áp dụng research plan vào code:** [hướng dẫn](docs/V6_RUN_GUIDE.md), [mapping triển khai/deferred](docs/V6_PLAN_EXECUTION.md), [khảo sát](planning/research_next/SURVEY.md), [plan](planning/research_next/PLAN.md), [master prompt](planning/research_next/MASTER_PROMPT.txt). Public V6.2 chưa đo.

**V6 LONG đã có notebook tổng hợp cho một người:** [chạy FULL end-to-end](notebooks/v6_long_all_in_one_no_llm.ipynb), [hướng dẫn/resume](docs/LONG_RUN_GUIDE.md), [scope triển khai](reports/long/IMPLEMENTATION_SCOPE.json). Raw →8họmodel/controls/HPO → whole-pipeline confirmation → nested wrapper → full-data crossfit/refit → ensemble/CSV. Không LLM/neural; public LONG chưa đo. V6.2 giữ nguyên.

[Đặc tả ban đầu và budget26h](planning/v6_long_run/SPEC.md), [config thiết kế lịch sử](planning/v6_long_run/DESIGN.json), [nguồn](planning/v6_long_run/SOURCES.md), [prompt](planning/v6_long_run/IMPLEMENTATION_PROMPT.txt) là blueprint; scope thực tế xem report LONG.

[Chia chạy LONG cho 3 người](planning/v6_long_run/RUN_3_PEOPLE.md): Tiến data/GLM/spline/LGB, Sơn Cat/XGB, Trinh ranking/EBM/ensemble; inputs và prediction contract chung. Worker/merger LONG chưa được triển khai; V6.2 chưa có worker mode.

**Đối chứng public mới nhất: V4 `submission_logistic_rank.csv`, AUC 0.95146** theo ảnh người dùng ngày 25/11/2026; chưa truy vấn lại tài khoản Kaggle. Anchor V3 lịch sử là LightGBM **0.95119**.
File submission.csv mặc định của V3 là tree mix đạt **0.95101**. Anchor cần giữ là **submission_lightgbm.csv**.

**Deadline:** 30/11/2026 23:59 UTC = **01/12/2026 06:59 UTC+7**.
Sprint kỹ thuật **6 ngày, 24–29/11/2026**: 3 hướng song song — LightGBM/FE/robustness (Tiến), base models/tuning/final train (Sơn), ensemble/diversity/final predictions (Trinh). Có **12 task: 3 task khảo sát + POC ngoài baseline và 9 task thực nghiệm/tích hợp**, giữ khoảng 18 giờ chủ động/người.
Hạn nội bộ **29/11 lúc 20:00 UTC+7**. [Nguồn timeline và evaluation](https://www.kaggle.com/competitions/playground-series-s6e11/overview/abstract).

| Bản | Nội dung | Tình trạng |
|---|---|---|
| [V1](notebooks/v1_initial.ipynb) | EDA, 5 recipe, 3 booster + Optuna, ExtraTrees | Lịch sử; người dùng báo public khoảng 0.946 |
| [V2](notebooks/v2_debug_spline.ipynb) | Inner early stopping, spline, correction, stack/blend | Lịch sử; chưa có public riêng được xác nhận |
| [V3](notebooks/v3_baseline.ipynb) | Digit/value TE, nested cross-fitting, diagnostics | **Baseline đã chạy; LightGBM 0.95119**; whole pipeline ~8h44 CPU |
| [V4](notebooks/v4_experimental_gpu.ipynb) | Token/pooled TE, GLM + residual trees/MLP, full refit, resume | COMPLETE, 144 component, ~1.263 giờ GPU; logistic rank public **0.95146** theo ảnh mới |
| [V5](notebooks/v5_full_t4x2_no_llm.ipynb) | **Không LLM**; digit/value/count/TE boosters + full neural HPO, periodic embeddings, fast ensemble, full refit | Full COMPLETE ~3.07h, 80 neural trials; main vẫn **0.95146 anchor**, neural riêng chỉ ~0.9436–0.9466 |
| [V6.2](notebooks/v6_encoded_residual_no_llm.ipynb) | **Không neural/LLM**; genuine OOF GLM, 13 native/encoded/imbalance controls, shortlist HPO, FIT-only confirmation, nested meta + calibration | [Hướng dẫn](docs/V6_RUN_GUIDE.md); [mapping plan](docs/V6_PLAN_EXECUTION.md); public chưa đo; [V6 initial](notebooks/archive/v6_initial_20261125.ipynb) được giữ |
| [V6 LONG](notebooks/v6_long_all_in_one_no_llm.ipynb) | **Một người chạy toàn pipeline**; precision/hierarchy/sparse views,8họmodels, whole-pipeline nested validation, bagged/pairwise meta, full refit | [Hướng dẫn](docs/LONG_RUN_GUIDE.md); scope và test ở reports/long; chưa fullKaggle/public |

V3 code-only và V3 có giải thích chứa cùng 22 code cells; dùng một V3 chuẩn. Xem [provenance và hash](reports/provenance.json).
Các notebook V1–V4 được giữ nguyên byte từ bản bàn giao. V5 là source mới, có [hướng dẫn chạy/resume](docs/V5_RUN_GUIDE.md), [nghiên cứu](docs/V5_RESEARCH.md) và [manifest](reports/v5/source_manifest.json). Mục tiêu public 0.9555–0.956 chưa được kiểm chứng.

**Update sau V5:** output `results (4).zip` đã COMPLETE full trong ~3.07 giờ, đủ 80 neural trials; main giữ nguyên anchor public **0.95146**, neural riêng kém hơn. V6 sửa việc mất encoded inputs/GLM offset và checkpoint sớm, đồng thời chuyển mặc định sang CPU/tabular; xem [phân tích có số đo](docs/V6_DEBUG_FINDINGS.md). V5 vẫn được giữ để tái lập run lỗi thiết kế.

[Pipeline thí nghiệm](docs/PIPELINE_END_TO_END.md): chạy baseline → FE/model ablation → Optuna/OOF → nghiên cứu blend/stack → kiểm độ ổn định → final train/inference → đối chiếu Kaggle.

## Output đã chạy và đối chiếu archive

Đã kiểm bốn ZIP trong Downloads: results.zip = V1; results (1).zip = V3; results (2)/(3).zip là cùng một run V4, trùng SHA256 mọi file bên trong. Chưa thấy output V2 trong bốn ZIP.
V4 đã **COMPLETE, 144/144 component**, SELECT AUC **0.95333258**, AUDIT AUC **0.95120451**, ~**1.263 giờ GPU** có reuse V3. Đây là điểm nội bộ; public logistic rank trong ảnh mới là **0.95146**, tương ứng development `a0.5|logistic_rank`.
[Báo cáo tổng hợp và file cần dùng](docs/OUTPUT_RESULTS.md) · [Manifest/metrics V1–V4](reports/results/).
Gói FULL giữ ba ZIP gốc trong thư mục phiên bản; gói REVIEW là bản nhẹ. Các ZIP/OOF/checkpoint đầy đủ không đưa vào Git.

## Bắt đầu

1. Đọc [kế hoạch 6 ngày](planning/SPRINT_6_DAYS.md) và [việc của bạn](planning/YOUR_TASKS.md).
2. Lấy toàn bộ output V3 của notebook Kaggle **Mullet Ver1** đúng version đã chạy; đối chiếu input/split/anchor với [baseline.json](reports/baseline.json). Baseline cũ là đối chứng; sprint có task triển khai/chạy pipeline từ raw, không chỉ tái dùng file prediction.
3. Muốn chạy từ đầu: import V3 lên Kaggle, Add Input competition, chọn preset theo ngân sách rồi Save Version → Save & Run All. V3 mặc định full, ba booster chạy **CPU**.
4. V4 cần competition và output V3, GPU/Internet; đọc [V4 run guide](docs/V4_RUN_GUIDE.md). Kiểm status.json=COMPLETE; PAUSED cần resume toàn bộ output có checkpoints.
5. **V5:** import notebook V5, Add Input competition + output V4 COMPLETE của nhóm, chọn **T4 ×2**, giữ FULL. NN 40 trials/họ, cap 100 epoch, 5 folds × 2 seeds và full refit; mỗi booster tối đa 32 trial/40 phút. Session 10.5h, trần tổng 28h qua resume; chưa benchmark thời gian full trên T4. Đọc [V5 run guide](docs/V5_RUN_GUIDE.md).
6. **V6.2 khuyến nghị:** import notebook V6, Add Input competition + output V4 COMPLETE, giữ **FULL**, chọn CPU. Encoding controls → OOF GLM → screen native/imbalance/residual → shortlist HPO → FIT-only confirmation → eligible full refit → nested meta → freeze/AUDIT/submissions. Resume chỉ nhận output revision 6.2. [Chi tiết](docs/V6_RUN_GUIDE.md).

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

V5 không gọi LLM/API, không tải pretrained language weights hoặc prediction cộng đồng. Chỉ dùng competition data và prediction V4 của nhóm. Kiểm mới: `python scripts/validate_v5.py`; môi trường có PyTorch chạy `python tests/test_v5.py`. [Báo cáo kiểm tra local](reports/v5/LOCAL_TEST_REPORT.json).
