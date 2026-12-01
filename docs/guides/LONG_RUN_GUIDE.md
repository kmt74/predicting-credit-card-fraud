# V6 LONG 1.0 — một người chạy toàn bộ

> LONG là hướng thay thế; all-in-one có code nhưng full/public chưa chứng thực, worker 3 người chưa triển khai. [Catalog repo:](../EXPERIMENT_INDEX.md)

**Bản sửa input ngày 26/11/2026:** xử lý dataset V4 có bản sao CSV trong `debug_bundle`. Notebook chọn thư mục chính khi thư mục đó chứa đủ bốn file baseline và đọc file trực tiếp tại đó. Giữ nguyên competition và dataset V4 hiện đã thêm; import notebook đã sửa rồi Run All. Nếu có nhiều version V4 độc lập, đặt `BASELINE_ROOT` trỏ đến đúng version muốn dùng. Lỗi Version 7 trong log xảy ra trước khi train; bản sửa này không phải một kết quả AUC mới.

Import [notebook LONG](../../notebooks/v6_long_all_in_one_no_llm.ipynb) lên Kaggle. Đây là notebook train hoàn chỉnh, không phải file plan/prompt và không cần ba workers.

## Chuẩn bị và bấm chạy

1. **Add Input competition S6E11 gốc**, có train.csv/test.csv/sample_submission.csv.
2. **Add Input output V4 COMPLETE của nhóm**, cùng version đã tạo anchor public .95146. Cần oof_fit_v4.csv, select_predictions.csv, audit_predictions.csv, submission_logistic_rank.csv. Giữ toàn folder output; không chỉ upload submission.
3. Chọn **GPU T4 ×2**, Internet bật nếu cần cài package. Giữ **MODE="FULL", HARDWARE="AUTO"**, session10h/total26h và Save & Run All.

Không cần output V5/V6.2, clone repo, API key hoặc chạy notebook phụ. Không LLM/neural/pretrained/foundation/community predictions. Notebook tự phát hiện input; có nhiều bản thì đặt COMPETITION_ROOT/BASELINE_ROOT cụ thể.

AUTO probe XGB GPU0/Cat GPU1 bằng fit nhỏ; backend thực in ở stdout và hardware.json. Một GPU không hỗ trợ thì AUTO dùng CPU cho họ đó và ghi lỗi probe. Muốn bắt buộc cả hai backend GPU, chọn HARDWARE="GPU" từ đầu run mới; probe fail thì dừng rõ. Không đổi hardware mode giữa resume. Hai T4 không phải một GPU32GB. Quota còn lại phải kiểm trên tài khoản thực; budget26h không phải xác nhận còn26hGPU.

## Notebook tự làm những gì?

1. Kiểm full699,960/299,984rows, ID/labels/V4roles/hashes, missing/precision/duplicates/drift. Giữ raw strings; canonical keys dùng Decimal, không round2 toàn bộ view mới.
2. Tạo legacy GLM control; flat/hierarchical TE, fixed/scaled shrinkage, fixed-C/normalized-lambda và train-only/transductive-count controls; raw/cyclic/ratio features; **sparse OHE + numeric B-splines**.
3. Screen **M0–M7**: GLM, hierarchy, sparse additive, LGB, CatBoost native/encoded, XGB BCE/residual, global-query pairwise ranker, EBM mới. Thêm weight/negative sampling/IPW/hard-mining controls; giữ toàn positive.
4. Broad HPO có baseline trial, max trials/time caps và hai task slots. GLM/sparse/LGB/EBM CPU; XGB/Cat trên GPU nếu probe pass. Ranking dùng custom sklearn ROC-AUC với maximize callback vì built-in grouped ranking AUC không khớp global AUC trong test.
5. Khóa M0 + tối đa3recipes mới/2seeds. Nếu forecast không đủ ngân sách thì khóa scope2recipes/1seed **trước confirmation**, ghi RESOURCE_FALLBACK. Không đổi library giữa outer folds.
6. **Confirmation cả pipeline** trong3outerFITfolds: localHPO, teacher, base crossfit, meta fitting đều ở outer-train. CachedV4 không vào CV mới. Có leave-one-model-out và sampled pair repair/break diagnostics; diagnostics có thể DEFERRED_FINAL_RESERVE.
7. Fit FIT pipeline, chọn meta từ FIT crossfit; tạo predictions SELECT/AUDIT. Nested wrapper5outer/3inner SELECT chọn family/weights/inference variants, anchor floor có thể0. Freeze trước báo AUDIT.
8. Replay full-data training trên toàn train, crossfit bank cho final meta và **full refit mọi base được giữ**; export main/challenger/anchor/fold/full/half và từng base.

Default caps: LGB48, Cat32, XGB BCE32+ranking12, hierarchy12, sparse18, EBM4 broad trials; tối đa12,000boostingrounds với AUC early stopping, patience300. Local HPO trong từng confirmation/FIT/full partition là4trials, best rounds median qua inner checks. Broad winners dùng chọn recipe/view library, không đưa params đã nhìn outer-valid vào outer confirmation. Mọi cap là maximum, không đảm bảo chạy đủ từng số trial.

GLM normalized-lambda giữ regularization của mean loss qua thay đổi training size; legacy fixed-C là control. Sparse ridge dùng L-BFGS CSR, elastic-net dùng SAGA và báo trial lỗi nếu không hội tụ. EBM nội bộ stopping theo logloss, chấm HPO theo AUC bên ngoài; không gọi nó là AUC-only stopping.

Teacher LONG giữ encoder legacy và C=.3 nhưng dùng convergence guard của LONG: Newton đạt cap thì thử L-BFGS cùng objective/C, vẫn lỗi nếu chưa hội tụ. Teacher crossfit fit lại cả encoder và GLM ở từng training partition; không phụ thuộc solver200iterations của bản cũ.

## Ensemble

So best single, probability/logit/rank mean, simplex AUC, bagged greedy20subsamples/25steps, ridge logistic, residual correction và pairwise convex meta200k/2Mpairs. Calibration/rank CDF/scalers fit training-side; pairwise objective có gradient test. Correlation không tự là tiêu chí giữ model.

Wrapper chỉ đổi main khi outer delta≥.00015, CI90lower>0 và≥4/5fold tăng; cóCI95. Không đủ evidence thì main giữ originalV4probabilities. Challenger vẫn xuất. Main bằng anchor nghĩa là **chưa thắng V4**.

## Thời gian, disk và resume

**Nếu gặp `Errno 28`:** dừng tiến trình train trước. Chạy `scripts/long_disk_rescue.py` để đọc lỗi gốc từ `long_run/status.json` và ước lượng cache có thể dọn; thêm `--apply` để chỉ xóa `designs/*/train.joblib`, `apply.joblib`, `train.npz`, `apply.npz`. Ma trận được dựng lại khi cần; model, prediction, transformer, study và contract giữ nguyên. Không sửa source/config nếu muốn resume run cũ. Lỗi `nbconvert` ghi HTML ở cuối log có thể là lỗi thứ hai, chưa xác định nguyên nhân train dừng; xem trường `error` trong `status.json`. Nếu không còn thư mục run trong phiên hiện tại, chỉ resume được từ output đã lưu đầy đủ.

Budget danh nghĩa26h, session10h, reserve8h trước broad search để còn full/refit/dự phòng. Thực tế phụ thuộc hardware, recipe và early stopping; chưa benchmark full Kaggle. Các CPU/GPU fits là atomic work units; fit đang chạy có thể vượt soft deadline. Không hứa hoàn tất trong một phiên.

**PAUSED:** Save output, Add Input **toàn bộ long_run** cùng competition+V4, giữ đúng notebook/config/hardware/package versions và Run All lại. Notebook tự tìm contract revisionlong-1.0; nếu nhiều phiên thì đặt RESUME_FROM. V6.2/V5 output không phải LONG checkpoint. Completed trials/bags/folds/predictions được reuse; trial đang dở có thể phải chạy lại. Không hứa bitwise GPU retrain; cached prediction hashes phải giữ nguyên.

Dense/sparse design arrays đã dùng xong được evict để không đầy disk; transformers, raw bank, teacher, models và predictions vẫn giữ. Khi cần, arrays được dựng lại theo training IDs/params cũ. Model artifact phụ thuộc toàn run + original input, không phải một file deployment độc lập. Chỉ resume joblib do nhóm tin cậy tạo.

TOTAL_HOURS có thể tăng khi còn tài nguyên thực, nhưng không đổi feature/model/seed config giữa run. Nếu hết tổng budget, giữ PAUSED; không coi partial bank là full COMPLETE.

## Kết quả cần lấy

Tất cả ở **long_run/**:

| File | Dùng để làm gì |
|---|---|
| status.json | Phải COMPLETE và smoke=false trước khi nộp |
| submission.csv | Main theo gate |
| submission_challenger.csv | Challenger đã full train, chưa tự được coi là tốt hơn |
| submission_anchor.csv | Original anchor probabilities |
| submission_long_fold/full/half.csv | Các inference branches |
| submission_M*.csv | Selected base full-refit predictions |
| research/screen.json, broad_summary.json, broad/*/trials.json | Thử nghiệm/tham số/failures |
| research/library.json | Scope/recipes/seeds được khóa, forecast và nhánh không chạy |
| research/learning_curves.json | FIT development size/rounds diagnostic nếu budget cho phép |
| confirmation/report.json | Outer pipeline, LOMO/pair diagnostics; không phải fresh external test |
| wrapper/frozen.json, audit_report.json | Nested selection và reused AUDIT |
| full_model_manifest.json, submission_manifest.json | Full-training lineage/hashes và CSV rank roundtrip |
| runtime_contract.json, contract.json, sessions/, phase_time.json | Resume và ngân sách |

CSV dùng17significantdigits. Nếu sigmoid tạo thêm ties vì floating-point saturation, exporter dùng monotone rank probabilities để bảo toàn AUC ordering và ghi probability_encoding; nhánh đó không được diễn giải như calibrated risk. Anchor giữ nguyên probabilities. Notebook không auto-submit.

## Đọc bằng chứng đúng

Đã có source parity/no-LLM tests và local smoke notebook/resume; xem [test report](../../reports/long/LOCAL_TEST_REPORT.json). Không có GPU tại local nên **chưa xác nhận CUDA/T4 training thực**, chưa full699kKaggle và chưa có public LONG score. Không bảo đảm ≥.9555.

V4/V5/AUDIT đã được dùng nhiều vòng. Frozen library vẫn được phát triển trên FIT; outer pipeline là conditional evidence. Internal crossfit sau HPO không phải independent test, và internal meta CV trên một bank chung không tự validate toàn stack. Full-data crossfit score chỉ để train final meta, không báo là fresh evaluation.

So blueprint: dùng cyclic sin/cos thay periodic B-spline riêng cho hour/day; CTR complexity giữ1; không triển khai mid-tree resume, external-source transfer, focal/SMOTE, neural hoặc regime MoE. Full selected library vẫn được train để có challenger khi wrapper gate trượt. [Implementation scope](../../reports/long/IMPLEMENTATION_SCOPE.json) ghi rõ.
