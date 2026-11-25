# Các version và hướng thí nghiệm

> Sinh từ [registry.json](../reports/experiments/registry.json); cập nhật registry rồi chạy `python scripts/build_experiment_index.py --write`.

Bản hiện hành: **v11**. Ngày tổng hợp bằng chứng: **2026-11-30**. Đây là ngày rà tài liệu, không phải khẳng định mọi run đã được chạy lại hôm đó.

Tên version trong repo độc lập với Kaggle “Mullet Ver…” và tên ZIP tải về. Không tự gán một bản V9 chưa có source riêng. Public từ ảnh người dùng được ghi rõ; HPO/SELECT/AUDIT không phải public. V7 đã gỡ vì là kết quả của bên khác, chỉ giữ provenance lịch sử.

[Chạy bản hiện tại](RUN_CURRENT.md) · [Kết quả và archive](OUTPUT_RESULTS.md) · [Thí nghiệm tiếp theo](../planning/EXPERIMENT_BACKLOG.md)

| Bản | Nhánh | Bằng chứng vận hành | Notebook/source |
|---|---|---|---|
| [V1 initial](#v1) | Lịch sử | Có output lịch sử | [notebook](../notebooks/v1_initial.ipynb) |
| [V2 debug spline](#v2) | Lịch sử | Chưa xác nhận output | [notebook](../notebooks/v2_debug_spline.ipynb) |
| [V3 measured baseline](#v3) | Lịch sử | COMPLETE đã quan sát | [notebook](../notebooks/v3_baseline.ipynb) |
| [V4 experimental GPU](#v4) | Lịch sử | COMPLETE đã quan sát | [notebook](../notebooks/v4_experimental_gpu.ipynb) |
| [V5 full T4x2 no LLM](#v5) | Lịch sử | COMPLETE đã quan sát | [notebook](../notebooks/v5_full_t4x2_no_llm.ipynb) |
| [V6 initial archived](#v6-initial) | Lịch sử | Code đã archive | [notebook](../notebooks/archive/v6_initial_20261125.ipynb) |
| [V6.2 encoded residual](#v6-2) | Hướng thay thế | Smoke/pilot | [notebook](../notebooks/v6_encoded_residual_no_llm.ipynb) |
| [V6 LONG all-in-one](#v6-long) | Hướng thay thế | Smoke/resume | [notebook](../notebooks/v6_long_all_in_one_no_llm.ipynb) |
| [Local Tabular Lab](#tabular-lab) | Tabular lab | Smoke/resume | [notebook](../notebooks/tabular_local_t4x2_no_llm.ipynb) |
| [V8 own rank fusion](#v8) | Own postprocess | COMPLETE đã quan sát | [notebook](../notebooks/v8_own_rank_fusion_logged.ipynb) |
| [V10.0 fresh train initial](#v10-0) | Lịch sử | Run bị lỗi | [git 8406906](https://github.com/kmt74/predicting-credit-card-fraud/blob/84069065eb69cb55f9c630655acefc1e44fb03ce/notebooks/v10_fresh_train_full_ensemble_no_llm.ipynb) |
| [V10.1 FP32 and cache recovery](#v10-1) | Lịch sử | Smoke/resume | [git 9810d6c](https://github.com/kmt74/predicting-credit-card-fraud/blob/9810d6c01066a745a2856152d65b31b1bf426d36/notebooks/v10_fresh_train_full_ensemble_no_llm.ipynb) |
| [V10.1.1 — đang chờ kết quả](#v10-1-1) | Train mới | Chờ kết quả FULL/public | [notebook](../notebooks/v10_fresh_train_full_ensemble_no_llm.ipynb) |
| [V11 own final](#v11) | Train mới | Đã kiểm vận hành; chờ FULL | [notebook](../notebooks/v11_own_final_pipeline_no_llm.ipynb) |
| [T03 V4 ensemble diagnosis](#t03) | Own postprocess | Analysis from checked-in V4 metrics; raw rerun pending | [notebook](../notebooks/t03_v4_ensemble_diagnosis.ipynb) |

`observed_complete` là có output cho đúng phạm vi run; V8 COMPLETE không có nghĩa đã train base models mới. `smoke_and_resume`/`smoke_and_pilots` chỉ là bằng chứng local; bản current vẫn đang chờ full output/public sau fix.

<a id="v1"></a>

## V1 initial

**Dữ liệu:** Competition CSV.

**Feature/xử lý:** Raw/domain recipes; Native numeric/categorical preprocessing.

**Model:** LightGBM; XGBoost; CatBoost; ExtraTrees stack.

**Ensemble/validation:** Mean; Stack/blend.

**Kết quả:** Có archive V1 và submissions; LightGBM được chọn.

**Giới hạn:** Không cùng split với mọi bản sau; public khoảng0.946 chỉ là lời báo cũ, không đưa vào bảng điểm có bằng chứng.

| Phạm vi | Phương án | ROC-AUC | Nguồn |
|---|---|---:|---|
| select | lightgbm | 0.94485271 | [evidence](../reports/results/RESULTS_MANIFEST.json) |
| audit | lightgbm | 0.94324304 | [evidence](../reports/results/RESULTS_MANIFEST.json) |

**Đọc tiếp:** [reports/results/RESULTS_MANIFEST.json](../reports/results/RESULTS_MANIFEST.json) · [reports/results/V1/audit_metrics.csv](../reports/results/V1/audit_metrics.csv)

<a id="v2"></a>

## V2 debug spline

**Dữ liệu:** Competition CSV.

**Feature/xử lý:** Spline/numeric views; Inner early stopping.

**Model:** Boosters; Spline/additive controls.

**Ensemble/validation:** Correction; Stack/blend.

**Kết quả:** Giữ notebook gốc; chưa xác nhận output V2 trong bộ archive đã kiểm.

**Giới hạn:** Không gán nhầm output V3 thành V2; chưa có public score xác thực.

**Metric:** chưa có số public/AUDIT của đúng release được xác nhận trong catalog; không lấy smoke AUC làm kết quả thi.

**Đọc tiếp:** [reports/provenance.json](../reports/provenance.json) · [reports/results/RESULTS_MANIFEST.json](../reports/results/RESULTS_MANIFEST.json)

<a id="v3"></a>

## V3 measured baseline

**Dữ liệu:** Competition CSV.

**Feature/xử lý:** Digit/value target encoding; Training-side crossfit features.

**Model:** LightGBM; XGBoost; CatBoost; Spline.

**Ensemble/validation:** Tree mixture; Best single control.

**Kết quả:** LightGBM public0.95119; main tree_mix_0.25 public0.95101. Hai file là hai phương án khác nhau.

**Giới hạn:** AUDIT lịch sử đã dùng trong phát triển; môi trường observed không phải lock đã tái dựng.

| Phạm vi | Phương án | ROC-AUC | Nguồn |
|---|---|---:|---|
| select | lightgbm | 0.95211479 | [evidence](../reports/baseline.json) |
| audit | lightgbm | 0.95038321 | [evidence](../reports/baseline.json) |
| public (ảnh) | submission_lightgbm.csv | 0.95119 | [evidence](../reports/baseline.json) |
| public (ảnh) | tree_mix_0.25 main | 0.95101 | [evidence](../reports/baseline.json) |

**Đọc tiếp:** [reports/baseline.json](../reports/baseline.json) · [reports/v3_measured/RUN_SUMMARY.md](../reports/v3_measured/RUN_SUMMARY.md)

<a id="v4"></a>

## V4 experimental GPU

**Dữ liệu:** Competition CSV; Team V3 complete output.

**Feature/xử lý:** Exact/digit/token keys; Pooled target rates/counts.

**Model:** GLM; Residual LightGBM/XGBoost/CatBoost; MLP128/512.

**Ensemble/validation:** Logistic rank/logit stack; Anchor/challenger controls.

**Kết quả:** 144 components hoàn tất; public logistic_rank0.95146 theo ảnh. Main nội bộ a1.0 logistic_logit có metric riêng.

**Giới hạn:** Có language tokenizer trong code lịch sử; không phải default pipeline hiện tại. Không gán public0.95146 cho biến thể a1.0 logistic_logit. Runtime~1.263h có reuse V3.

**Lịch sử:** có language tokenizer; current V10 không dùng tokenizer/LLM này.

| Phạm vi | Phương án | ROC-AUC | Nguồn |
|---|---|---:|---|
| select | a1.0\|logistic_logit | 0.95333258 | [evidence](../reports/results/RESULTS_MANIFEST.json) |
| audit | a1.0\|logistic_logit | 0.95120451 | [evidence](../reports/results/RESULTS_MANIFEST.json) |
| public (ảnh) | submission_logistic_rank.csv | 0.95146 | [evidence](../reports/v10/downloads_diagnosis.json) |

**Đọc tiếp:** [reports/results/RESULTS_MANIFEST.json](../reports/results/RESULTS_MANIFEST.json) · [reports/results/V4/status.json](../reports/results/V4/status.json) · [docs/V6_DEBUG_FINDINGS.md](../docs/V6_DEBUG_FINDINGS.md)

<a id="v5"></a>

## V5 full T4x2 no LLM

**Dữ liệu:** Competition CSV; Team V4 complete output.

**Feature/xử lý:** Digit/value/count/TE booster views; Neural representations khác V4.

**Model:** GLM/boosters; ResNet; Periodic NN.

**Ensemble/validation:** Historical bank blend; Gate giữ V4 anchor khi gain không ổn định.

**Kết quả:** FULL~3.07 h,40trials mỗi neural family; main vẫn là anchor0.95146, neural riêng thấp hơn.

**Giới hạn:** Không coi trial count lớn là cải thiện chất lượng; lỗi representation/offset được phân tích ở V6. Điểm main là cached V4, không chứng minh V5 train mới đạt điểm đó.

| Phạm vi | Phương án | ROC-AUC | Nguồn |
|---|---|---:|---|
| public (ảnh) | V4 anchor retained as main | 0.95146 | [evidence](../reports/v6/V5_DEBUG_REPORT.json) |
| public (ảnh) | periodic_fold | 0.94659 | [evidence](../reports/v6/V5_DEBUG_REPORT.json) |
| public (ảnh) | resnet_refit | 0.94358 | [evidence](../reports/v6/V5_DEBUG_REPORT.json) |

**Đọc tiếp:** [reports/v6/V5_DEBUG_REPORT.json](../reports/v6/V5_DEBUG_REPORT.json) · [docs/V6_DEBUG_FINDINGS.md](../docs/V6_DEBUG_FINDINGS.md)

<a id="v6-initial"></a>

## V6 initial archived

**Dữ liệu:** Competition CSV; Team V4 output.

**Feature/xử lý:** Encoded features; Additive teacher/residual views.

**Model:** GLM; Boosters and original experimental controls.

**Ensemble/validation:** Historical bank + correction.

**Kết quả:** Bản trước V6.2 được giữ trong archive; code V6.2 là release thay thế.

**Giới hạn:** Không chạy bản này như current release; chưa có public score được xác nhận.

**Metric:** chưa có số public/AUDIT của đúng release được xác nhận trong catalog; không lấy smoke AUC làm kết quả thi.

**Đọc tiếp:** [reports/v6/revision_20261125_initial/source_manifest.json](../reports/v6/revision_20261125_initial/source_manifest.json) · [docs/V6_PLAN_EXECUTION.md](../docs/V6_PLAN_EXECUTION.md)

<a id="v6-2"></a>

## V6.2 encoded residual

**Dữ liệu:** Competition CSV; Team V4 complete output.

**Feature/xử lý:** Encoded smoothing5/50/200; Genuine crossfit GLM teacher; Native/encoded controls.

**Model:** GLM; LightGBM/XGBoost/CatBoost; Class-weight/negative-bag/IPW/mining controls.

**Ensemble/validation:** Means/convex/greedy/logistic-residual meta; FIT-only confirmation + nested meta gate.

**Kết quả:** CPU pipeline, local smoke/pilots; chưa có FULL Kaggle/public được xác nhận cho release này.

**Giới hạn:** Internal estimates conditional theo scope từng pilot; reconstruction không thay CSV gốc. Một số hướng trong research plan deferred, xem mapping; không có worker mode.

**Metric:** chưa có số public/AUDIT của đúng release được xác nhận trong catalog; không lấy smoke AUC làm kết quả thi.

**Đọc tiếp:** [docs/V6_PLAN_EXECUTION.md](../docs/V6_PLAN_EXECUTION.md) · [reports/v6/revision_6_2/RELEASE_CHECKS.json](../reports/v6/revision_6_2/RELEASE_CHECKS.json)

<a id="v6-long"></a>

## V6 LONG all-in-one

**Dữ liệu:** Competition CSV; Team V4 complete output cho roles/đối chứng.

**Feature/xử lý:** Decimal/hierarchical keys; Sparse spline/OHE; Training-side priors/count controls.

**Model:** GLM/hierarchical GLM; Spline; LightGBM; CatBoost; XGBoost BCE/pairwise; EBM.

**Ensemble/validation:** Whole-pipeline FIT confirmation; Nested wrapper; Bagged greedy/pairwise meta; Fold/full inference.

**Kết quả:** Có all-in-one cho một người, smoke/resume và disk rescue; full training/public chưa được chứng thực.

**Giới hạn:** 8 families là phạm vi triển khai, không phải8 model đã thắng trên Kaggle. Worker A/B/C và merger phân tán vẫn là blueprint chưa triển khai.

**Metric:** chưa có số public/AUDIT của đúng release được xác nhận trong catalog; không lấy smoke AUC làm kết quả thi.

**Đọc tiếp:** [reports/long/IMPLEMENTATION_SCOPE.json](../reports/long/IMPLEMENTATION_SCOPE.json) · [reports/long/RELEASE_CHECKS.json](../reports/long/RELEASE_CHECKS.json) · [planning/v6_long_run/RUN_3_PEOPLE.md](../planning/v6_long_run/RUN_3_PEOPLE.md)

<a id="tabular-lab"></a>

## Local Tabular Lab

**Dữ liệu:** Competition CSV; V4 output tùy chọn để đồng nhất roles; Pinned TabICLv2 weights; TabH2O weights optional.

**Feature/xử lý:** Raw/precision numeric views; Training-only vocab/scaler/embeddings.

**Model:** TabICLv2 local ICL; Official TabM PLE/periodic; FT-style scratch; Optional local TabH2O adapter.

**Ensemble/validation:** Single/pair/all probability/logit means; Export role/OOF/test bank để ghép cây.

**Kết quả:** CPU smoke1,200/120 với pretrained TabICLv2 thật và scratch full refits trên sample; chưa có public riêng được xác nhận.

**Giới hạn:** ICL không phải gradient fine-tuning. TabH2O optional/gated, không thuộc mặc định. Không đồng nhất foundation tabular inference với LLM API; không đưa weights vào V10 hiện hành.

**Weights:** pretrained tabular branch riêng; current V10 train từ đầu, không cần các weights này.

**Metric:** chưa có số public/AUDIT của đúng release được xác nhận trong catalog; không lấy smoke AUC làm kết quả thi.

**Đọc tiếp:** [docs/TABULAR_LOCAL_GUIDE.md](../docs/TABULAR_LOCAL_GUIDE.md) · [reports/tabular/RELEASE_CHECKS.json](../reports/tabular/RELEASE_CHECKS.json)

<a id="v8"></a>

## V8 own rank fusion

**Dữ liệu:** Competition CSV; Team V4 complete output; Compatible team LONG/Tabular outputs optional.

**Feature/xử lý:** FIT-only zones; Own rank residuals/cap/tail controls.

**Model:** Không train base model mới.

**Ensemble/validation:** Nested SELECT correction search; Freeze and AUDIT; Gate có thể giữ anchor.

**Kết quả:** Run mới chỉ có11 historical V3/V4 streams; gate giữ anchor. Challenger public0.95151, zones-only0.95153 theo ảnh.

**Giới hạn:** Optional LONG/Tabular không được nạp trong run đã xem; không gọi đây là fresh model bank. CI90 correction qua0; một fraud trong AUDIT zone dù FIT/SELECT zero.

| Phạm vi | Phương án | ROC-AUC | Nguồn |
|---|---|---:|---|
| select | challenger | 0.95341264 | [evidence](../reports/v10/downloads_diagnosis.json) |
| audit | challenger | 0.95117472 | [evidence](../reports/v10/downloads_diagnosis.json) |
| public (ảnh) | main anchor | 0.95146 | [evidence](../reports/v10/downloads_diagnosis.json) |
| public (ảnh) | challenger | 0.95151 | [evidence](../reports/v10/downloads_diagnosis.json) |
| public (ảnh) | fit_zones_only | 0.95153 | [evidence](../reports/v10/downloads_diagnosis.json) |

**Đọc tiếp:** [reports/v10/downloads_diagnosis.json](../reports/v10/downloads_diagnosis.json) · [reports/own_rank/LOCAL_TEST_REPORT.json](../reports/own_rank/LOCAL_TEST_REPORT.json)

<a id="v10-0"></a>

## V10.0 fresh train initial

**Dữ liệu:** Competition CSV only.

**Feature/xử lý:** Raw lexical exact/prefix/suffix/fraction keys; Fixed joint keys + pooled rates/counts; Inner crossfit encoders/teacher.

**Model:** GLM x4; Class-conditional NB; Raw/encoded/residual LightGBM; Residual XGBoost; CatBoost native/encoded; Global pairwise XGB; Official TabM encoded PLE.

**Ensemble/validation:** Single/probability/rank/family-balanced blends; Greedy/ridge rank-logit meta; SELECT fold/full/half policy; Capped continuation/tail shrinkage/zones; Full-data retune/crossfit/refit.

**Kết quả:** GPU run dừng~3870.9s:4 TabM trials NaN khi tính validation AUC;13non-neural HPO choices hoàn tất.

**Giới hạn:** Không có final bank/CSV COMPLETE của run này. HPO AUC không phải AUDIT/public. Bản lỗi chỉ tái lập từ git ref; notebook current đã vá.

| Phạm vi | Phương án | ROC-AUC | Nguồn |
|---|---|---:|---|
| hpo_validation | glm_joint_s50 | 0.95170950 | [evidence](../reports/v10_1/archive_recovery.json) |

**Đọc tiếp:** [reports/v10_1/archive_recovery.json](../reports/v10_1/archive_recovery.json) · [docs/V10_1_NUMERICAL_FIX.md](../docs/V10_1_NUMERICAL_FIX.md)

<a id="v10-1"></a>

## V10.1 FP32 and cache recovery

**Dữ liệu:** Competition CSV; Failed V10.0 output optional để giữ13 HPO.

**Feature/xử lý:** Raw lexical exact/prefix/suffix/fraction keys; Fixed joint keys + pooled rates/counts; Inner crossfit encoders/teacher; FP32 bounded PLE + robust bins/finite checks.

**Model:** GLM x4; Class-conditional NB; Raw/encoded/residual LightGBM; Residual XGBoost; CatBoost native/encoded; Global pairwise XGB; Official TabM encoded PLE.

**Ensemble/validation:** Single/probability/rank/family-balanced blends; Greedy/ridge rank-logit meta; SELECT fold/full/half policy; Capped continuation/tail shrinkage/zones; Full-data retune/crossfit/refit.

**Kết quả:** 17 tests/smoke/resume qua; migration archive thật giữ111 cache files vàseed 74. Auto-discovery sau đó vướng debug_bundle copy.

**Giới hạn:** GPU FULL sau hotfix chưa hoàn tất được xác nhận. Lỗi discovery thuộc bootstrap; V10.1.1 sửa mà không đổi engine source/cache contract.

**Metric:** chưa có số public/AUDIT của đúng release được xác nhận trong catalog; không lấy smoke AUC làm kết quả thi.

**Đọc tiếp:** [reports/v10_1/archive_recovery.json](../reports/v10_1/archive_recovery.json) · [reports/v10_1/verification.json](../reports/v10_1/verification.json) · [docs/V10_1_NUMERICAL_FIX.md](../docs/V10_1_NUMERICAL_FIX.md)

<a id="v10-1-1"></a>

## V10.1.1 — đang chờ kết quả

**Dữ liệu:** Competition CSV only cho run mới; Existing V10.1 output hoặc known failed V10.0 output cho resume.

**Feature/xử lý:** Raw lexical exact/prefix/suffix/fraction keys; Fixed joint keys + pooled rates/counts; Inner crossfit encoders/teacher; FP32 bounded PLE; Complete-run discovery; ignore debug snapshots.

**Model:** GLM x4; Class-conditional NB; Raw/encoded/residual LightGBM; Residual XGBoost; CatBoost native/encoded; Global pairwise XGB; Official TabM encoded PLE.

**Ensemble/validation:** Single/probability/rank/family-balanced blends; Greedy/ridge rank-logit meta; SELECT fold/full/half policy; Capped continuation/tail shrinkage/zones; Full-data retune/crossfit/refit.

**Kết quả:** V10 vẫn là hướng own-training riêng. Có23tests/CI và smoke/resume; đang chờ người dùng gửi output FULL/public sau fix để cập nhật. Không gán HPO V10.0 hoặc kết quả V11 thay cho V10.1.1.

**Giới hạn:** Current là bản triển khai đã kiểm vận hành, không phải tuyên bố cải thiện AUC. OOF conditional on global HPO; AUDIT frozen trước final retune nhưng dataset có development history. 10 h/session và26 h/tổng là soft cap, chưa benchmark FULL T4.

**Metric:** chưa có số public/AUDIT của đúng release được xác nhận trong catalog; không lấy smoke AUC làm kết quả thi.

**Đọc tiếp:** [reports/v10_1/discovery_fix_verification.json](../reports/v10_1/discovery_fix_verification.json) · [reports/v10_1/discovery_fix_ci.json](../reports/v10_1/discovery_fix_ci.json) · [reports/v10/source_manifest.json](../reports/v10/source_manifest.json)

<a id="v11"></a>

## V11 own final

**Dữ liệu:** Competition CSV only; own V11 output for resume.

**Feature/xử lý:** Precision lexical/digit/joint/pooled/counts; Hierarchical shrinkage; Sparse spline/rare OHE.

**Model:** GLM exact/digit/joint/hierarchical; Sparse spline additive; Raw/digit/residual LGB exact-vs-rich; Residual XGB rich; CatBoost native/encoded; Global pairwise XGB; Optional FP32 TabM OFF by default.

**Ensemble/validation:** Supervised singles/means/ridge/greedy; Bagged greedy and family-drop candidates; SELECT fold/full/half policy; Conditional cross-SELECT gate for capped own rank correction; All-train retune/crossfit/full refit.

**Kết quả:** 10 unit tests, original-sample CPU notebook FULL-workflow SMOKE complete; no full T4/public result yet.

**Giới hạn:** No copied public scores/predictions; V7 removed. Base OOF conditional on global HPO; correction confirmation conditional on base SELECT selection. V11 is a new source/config contract; V10 HPO cache is not imported. Optional distributed workers/EBM/mining are not implemented as V11 default.

**Metric:** chưa có số public/AUDIT của đúng release được xác nhận trong catalog; không lấy smoke AUC làm kết quả thi.

**Đọc tiếp:** [reports/v11/IMPLEMENTATION_SCOPE.json](../reports/v11/IMPLEMENTATION_SCOPE.json) · [reports/v11/LOCAL_VERIFICATION.json](../reports/v11/LOCAL_VERIFICATION.json) · [reports/v11/source_manifest.json](../reports/v11/source_manifest.json)

<a id="t03"></a>

## T03 V4 ensemble diagnosis

**Dữ liệu:** V4 COMPLETE checked-in `selection_metrics.csv`, `audit_metrics.csv`, `frozen_selection.json`, `audit_uncertainty.json` và correlation tables; raw prediction CSVs vẫn cần output V4 để chạy notebook.

**Feature/xử lý:** Không tạo feature mới; V4 output là nguồn chính.

**Model:** Không train base model mới. Notebook có V4-only logistic controls fit trên FIT OOF; đây không tái tạo full V4 meta vì V4 meta bank còn upstream V3 OOF.

**Ensemble/validation:** So candidate đóng băng `a1.0|logistic_logit` với V4 `a0.5|logistic_rank` counterpart, V4 single best, equal/logit/rank controls, correlations, drop-one và paired bootstrap.

**Kết quả:** Chọn trên SELECT: AUC 0.95333258 (`a1.0|logistic_logit`) so với 0.95326188 (`a0.5|logistic_rank`), Δ +0.00007070. AUDIT: 0.95120451 so với 0.95118556, Δ +0.00001895. Frozen rule's separate anchor là `a0.0|single::v3_lightgbm`, không phải public-counterpart; không chuyển public score logistic-rank sang logistic-logit. V4 development base-prediction correlations 0.99770–0.99963.

**Giới hạn:** Raw `oof_fit_v4.csv`, `select_predictions.csv` và `audit_predictions.csv` không có trong repo; notebook chưa chạy trên prediction matrices thật. `audit_uncertainty.json` so frozen candidate với V3 LightGBM anchor và AUDIT được xem trong historical development; CI là conditional, không multiplicity-corrected. V4-only meta controls không phải full-bank refit.

**Metric:** Các AUC/AP nêu trên là metrics nội bộ V4 đã lưu trong repo; không phải kết quả Kaggle mới. Public score chỉ được ghi cho đúng submission artifact.

**Đọc tiếp:** [T03 V4 report](../reports/results/V4/T03_ENSEMBLE_ANALYSIS.md) · [V4 notebook](../notebooks/t03_v4_ensemble_diagnosis.ipynb) · [V4 run summary](../reports/results/V4/RUN_SUMMARY.md) · [historical V3 analysis](../reports/results/V3/T03_ENSEMBLE_ANALYSIS.md)
