# Kế hoạch 6 ngày — 24–29/11/2026

Mục tiêu: nhóm 3 người hoàn thành pipeline **từ raw data đến submission, báo cáo và bàn giao** trong 6 ngày.
Những notebook V1–V4 là baseline/tham chiếu để triển khai; công việc mới có chạy lại theo cấu hình và đo kết quả, không chỉ đổi tên hoặc gom output cũ.
**18 task, mỗi người 1 task/ngày × 4 giờ = 24 giờ/người**, tổng 72 giờ-người. Công sức gồm review ngắn; runtime máy ghi riêng và có thể chạy nền.
Tất cả task hiện **Todo**. Kế hoạch không có nghĩa huấn luyện/nộp bài mới đã hoàn thành.

Baseline đối chiếu: **LightGBM V3 public lịch sử 0.95119**; file submission_lightgbm.csv. Ensemble V3 mặc định public 0.95101. V4 FULL là nhánh tùy chọn, chưa xác nhận kết quả full/public.
Deadline nhóm: **29/11/2026 20:00 UTC+7** cho submission, cuối ngày cho report/release.
Ngày 30/11 là buffer ngoài sprint, không có công việc bắt buộc kéo sang đó.
Hạn Kaggle **01/12/2026 06:59 UTC+7**. [Timeline](https://www.kaggle.com/competitions/playground-series-s6e11/overview/abstract).

## Lịch 6 ngày

| Ngày | Bạn (A): dữ liệu/feature/quyết định | Thành viên 2 (B): huấn luyện/inference | Thành viên 3 (C): validation/ensemble/report |
|---|---|---|---|
| 1 — 24/11 | T01 dữ liệu, team, contract | T02 môi trường, artifact, smoke | T03 split và metric/protocol |
| 2 — 25/11 | T04 EDA, cleaning, feature pipeline | T05 trainer 3 booster, raw baseline | T06 OOF contract, leakage/evaluation tools |
| 3 — 26/11 | T07 ablation raw/domain/digit TE | T08 Optuna 3 booster | T09 GLM/spline, TE audit; MLP tùy chọn |
| 4 — 27/11 | T10 error/segment analysis | T11 OOF và SELECT/AUDIT predictions | T12 stack/blend, so sánh, freeze |
| 5 — 28/11 | T13 xem AUDIT, quyết định final | T14 final OOF/refit/inference từ raw | T15 report và demo draft |
| 6 — 29/11 | T16 check CSV, nộp trước 20:00 | T17 clean reproduction và bàn giao | T18 report/demo cuối, nghiệm thu |

## Luồng pipeline

Raw CSV → schema/hash → EDA/cleaning → FIT/SELECT/AUDIT + folds cố định → fit/transform feature trong fold → 3 boosters + Optuna → OOF_FIT → meta/ensemble → SELECT chọn/freeze → AUDIT kiểm tra → final OOF/refit toàn train → test inference → check CSV → Kaggle → report/reproduction/release.

EDA có thể thực hiện song song với thiết lập split, nhưng phân tích nhãn/fit mọi transform dùng FIT/training fold. SELECT/AUDIT/test không được tham gia học TE/prior/scaler.
Chi tiết từng ranh giới train/validation, artifact đầu vào/đầu ra và cấu trúc code dự kiến ở [PIPELINE_END_TO_END.md](../docs/PIPELINE_END_TO_END.md).

## Quy tắc phạm vi và compute

- B là người điều phối training. A/C dùng cùng split/config/artifact, không mở ba full run trùng nhau.
- Bắt buộc: 3 boosters, tuning có giới hạn, ablation FE, OOF, so single/ensemble, final inference, nộp hợp lệ, report và tái hiện.
- GLM hoặc spline là candidate bổ sung; MLP/V4 FULL chỉ thử nếu còn quota và không ảnh hưởng phần bắt buộc. Không thêm GPT-2 model training.
- Runtime dự kiến: smoke <=0.5 giờ; raw baseline <=2 giờ; FE pilot <=2 giờ; tuning <=2.5 giờ; OOF <=6 giờ; final <=8 giờ; reduced reproduction <=1 giờ. Đây là cap lập kế hoạch, không phải benchmark/quota bảo đảm và không phải tất cả đều là GPU giờ.
- Ngày 1 đo runtime thật và quota; giảm trials/candidate trước khi giảm chất lượng validation. Muốn đổi folds/recipe phải tạo config mới và so lại đối chứng.
- Đến cuối ngày 4 phải freeze lựa chọn và fallback policy. Nếu candidate thiếu coverage/leakage/gain yếu thì loại; giữ LightGBM làm phương án dự phòng. Không thay weights theo AUDIT/public.
- Để kiểm đường chạy từ đầu, T14 có full-run manifest; T17 có reduced run trên clean checkout. Không gọi reduced run là bằng chứng score full.
- T03 phụ thuộc T01 cùng ngày; T12 chốt sau khi T10/T11 bàn giao; T18 sau T16/T17. Owner có thể chuẩn bị code/report trước, nhưng chỉ hoàn tất task khi đã nhận đủ đầu vào.

## Task cụ thể

Các file src/module, final notebook và report nêu dưới là **đầu ra cần làm trong task**, chưa phải code mới đã được triển khai sẵn. V1–V4 trong repo vẫn là notebook gốc chạy được theo hướng dẫn riêng.

| Task | Ngày | Owner | Reviewer | Giai đoạn | Giờ | Phụ thuộc |
|---|---:|---|---|---|---:|---|
| T01 — Dữ liệu đầu vào, repo và team | 1 | Bạn | Thành viên 2 | ingestion | 4 | — |
| T02 — Môi trường, artifact cũ và chạy thử nhỏ | 1 | Thành viên 2 | Thành viên 3 | environment | 4 | — |
| T03 — Split chung và giao thức đánh giá | 1 | Thành viên 3 | Bạn | validation | 4 | T01 |
| T04 — EDA, cleaning và feature pipeline | 2 | Bạn | Thành viên 3 | features | 4 | T01, T03 |
| T05 — Trainer chung và baseline ba booster | 2 | Thành viên 2 | Bạn | baseline_training | 4 | T02, T03 |
| T06 — Hợp đồng prediction và kiểm tra leakage | 2 | Thành viên 3 | Thành viên 2 | evaluation_tools | 4 | T02, T03 |
| T07 — Ablation feature và chọn recipe | 3 | Bạn | Thành viên 2 | feature_ablation | 4 | T04, T05, T06 |
| T08 — Optuna cho CatBoost, XGBoost, LightGBM | 3 | Thành viên 2 | Thành viên 3 | tuning | 4 | T04, T05, T06 |
| T09 — GLM/spline, diversity và kiểm toán TE | 3 | Thành viên 3 | Bạn | diversity | 4 | T04, T05, T06 |
| T10 — Phân tích lỗi, phân đoạn và ablation report | 4 | Bạn | Thành viên 2 | diagnostics | 4 | T07, T08, T09 |
| T11 — Train OOF và dự đoán SELECT/AUDIT | 4 | Thành viên 2 | Thành viên 3 | oof_training | 4 | T07, T08, T09 |
| T12 — Ensemble, so sánh và freeze lựa chọn | 4 | Thành viên 3 | Bạn | ensemble | 4 | T10, T11 |
| T13 — AUDIT và quyết định final | 5 | Bạn | Thành viên 3 | audit | 4 | T12 |
| T14 — Refit toàn train, inference test và notebook cuối | 5 | Thành viên 2 | Bạn | final_training_inference | 4 | T12 |
| T15 — Báo cáo và demo bản nháp | 5 | Thành viên 3 | Thành viên 2 | report | 4 | T10, T12 |
| T16 — Kiểm CSV và nộp Kaggle | 6 | Bạn | Thành viên 3 | submission | 4 | T13, T14 |
| T17 — Tái hiện từ đầu và bàn giao repo | 6 | Thành viên 2 | Bạn | reproducibility | 4 | T13, T14 |
| T18 — Hoàn thiện báo cáo, demo và nghiệm thu | 6 | Thành viên 3 | Thành viên 2 | handover | 4 | T15, T16, T17 |

## T01 — Dữ liệu đầu vào, repo và team

Ngày 1 (2026-11-24) · Owner **Bạn** · Reviewer Thành viên 2 · 4 giờ chủ động · P0.

**Đầu vào:** Competition train.csv, test.csv, sample_submission.csv; hồ sơ V3 trong repo.

1. Tự thêm 2 collaborator, kiểm/lập cùng team Kaggle và đọc rules; giao mỗi người một vai trò.
2. Lấy 3 CSV chính thức, kiểm schema/ID/target/shape và tính SHA256.
3. Lập data contract, đường dẫn artifact chung; ghi LightGBM V3 0.95119 là mốc lịch sử và đúng file submission_lightgbm.csv.

**Bàn giao:** Data contract + input_fingerprints.json + artifact link + thành viên/team.

**Xong khi:** Cùng dataset/hash cho cả nhóm; sample có id,is_fraud; test không có target; phân biệt anchor và ensemble V3.

**Máy:** CPU kiểm dữ liệu, không train. Nếu dữ liệu chưa có, B có thể chuẩn bị môi trường song song.

## T02 — Môi trường, artifact cũ và chạy thử nhỏ

Ngày 1 (2026-11-24) · Owner **Thành viên 2** · Reviewer Thành viên 3 · 4 giờ chủ động · P0.

**Đầu vào:** V1–V4, requirements quan sát, output Mullet Ver1/V3/V4 nếu còn.

1. Kiểm phiên bản thư viện, CPU/GPU, dung lượng và quota hiện tại.
2. Kiểm artifact V3 đủ và V4 COMPLETE/PAUSED/FAILED; không suy đoán từ log khởi động.
3. Chạy một fit nhỏ để xác nhận 3 booster hoạt động, đo giây/fit và ước lượng compute.

**Bàn giao:** Environment manifest + artifact inventory + smoke log/runtime estimate.

**Xong khi:** Import/fit/predict được; biết phiên nào thật sự hoàn tất, file nào thiếu, ngân sách nào còn.

**Máy:** Trần smoke dự kiến 30 phút máy; không chạy full V4 hoặc tải model LM lớn.

## T03 — Split chung và giao thức đánh giá

Ngày 1 (2026-11-24) · Owner **Thành viên 3** · Reviewer Bạn · 4 giờ chủ động · P0.

**Đầu vào:** Dataset đúng hash + split_manifest/fold assignments V3.

1. Ưu tiên giữ FIT/SELECT/AUDIT và seed/folds V3 để so sánh; nếu không khôi phục được thì tạo split mới và ghi không so trực tiếp score nội bộ cũ.
2. Giữ duplicate groups cùng partition/fold; xác nhận không overlap.
3. Chốt ROC-AUC chính, AP/logloss/Brier phụ; chọn bằng SELECT, freeze trước AUDIT; định nghĩa OOF theo ID.

**Bàn giao:** Split/fold manifest + hashes + evaluation protocol.

**Xong khi:** Split cố định cho 3 người; không target leakage; ghi audit cũ đã tái sử dụng.

**Máy:** CPU chia split/kiểm group; A bàn giao dữ liệu trước để C hoàn tất trong ngày.

## T04 — EDA, cleaning và feature pipeline

Ngày 2 (2026-11-25) · Owner **Bạn** · Reviewer Thành viên 3 · 4 giờ chủ động · P0.

**Đầu vào:** Raw CSV + split/fold manifest đã chốt; cleaning/TE code trong V3.

1. EDA missing/invalid/duplicate, imbalance, numeric distributions, category cardinality và train-test drift; phân tích nhãn trên FIT.
2. Tách cleaning có kiểm soát và fit/transform trong fold; không mặc định xóa outlier, oversample hoặc median-fill mọi cột.
3. Đưa raw/domain/value-digit TE có smoothing/cross-fitting từ baseline thành pipeline dùng chung; ID không làm feature.

**Bàn giao:** EDA figures + quality report + feature schema + src/features.py hoặc cell/module tương đương.

**Xong khi:** Transform SELECT/test không học nhãn của chúng; prior/TE/scaler fit trong training fold; xử lý missing/unseen nhất quán.

**Máy:** Tái dùng code baseline để kịp 4 giờ công sức; CPU EDA/transform, chưa mở search feature rộng.

## T05 — Trainer chung và baseline ba booster

Ngày 2 (2026-11-25) · Owner **Thành viên 2** · Reviewer Bạn · 4 giờ chủ động · P0.

**Đầu vào:** Raw features/split; params V3 đã lưu; trainer code trong notebook.

1. Tách trainer CatBoost/XGBoost/LightGBM với fit/predict/save/config; ghi rõ thiết bị thực sự dùng.
2. Train đối chứng nhỏ cùng split bằng raw/minimal features; ghi AUC/AP/runtime.
3. Đối chiếu historical V3 LightGBM artifact/hash riêng; chuẩn bị trainer để nhận feature pipeline T04 cho ngày 3.

**Bàn giao:** src/trainers.py hoặc module tương đương + bảng raw baseline + historical anchor sign-off.

**Xong khi:** Ba model có predictions/params/runtime thật; raw baseline mới không bị gắn nhầm điểm public 0.95119 của digit-TE V3.

**Máy:** Cap đối chứng dự kiến 2 CPU/GPU giờ; giới hạn rounds/rows/folds và ghi rõ. Whole V3 cũ ~8h44 CPU, không mặc định lặp toàn run.

## T06 — Hợp đồng prediction và kiểm tra leakage

Ngày 2 (2026-11-25) · Owner **Thành viên 3** · Reviewer Thành viên 2 · 4 giờ chủ động · P0.

**Đầu vào:** Split/ID/target; prediction schema dự kiến; code TE/inner stopping từ V3.

1. Định nghĩa OOF/SELECT/AUDIT/test schema: ID, model, fold, prediction, provenance và mask completed.
2. Chuẩn bị đánh giá AUC/AP/CI, one-to-one merge theo ID và check_submission.
3. Kiểm group overlap; thiết kế kiểm tra thay validation labels không đổi training transform và early stopping chỉ dùng inner split.

**Bàn giao:** src/validation.py hoặc công cụ tương đương + leakage checks + metric/OOF contract.

**Xong khi:** Phát hiện lệch ID/fold/thiếu coverage; không dùng OOF fit-meta score làm external validation.

**Máy:** CPU ngắn; phối hợp A chốt interface feature và B chốt trainer.

## T07 — Ablation feature và chọn recipe

Ngày 3 (2026-11-26) · Owner **Bạn** · Reviewer Thành viên 2 · 4 giờ chủ động · P0.

**Đầu vào:** Feature pipeline + trainers + split/protocol cố định.

1. So raw, domain và digit TE trên cùng tuning folds với LightGBM; thay một yếu tố mỗi lần.
2. Thử tối đa 2–3 mức smoothing hoặc một nhóm key; ghi AUC/AP/runtime/kết quả âm.
3. Đề xuất recipe cuối từ bằng chứng, giữ đối chứng. Không sửa feature dựa trên AUDIT.

**Bàn giao:** Ablation table + recipe/config/hash + quyết định giữ/loại.

**Xong khi:** Kết quả cùng ID/split/budget, có đối chứng; recipe mới không tự được coi là thắng baseline lịch sử.

**Máy:** Cap dự kiến 2 CPU giờ cho pilot; dừng ý tưởng gain yếu để dành compute cho OOF/refit.

## T08 — Optuna cho CatBoost, XGBoost, LightGBM

Ngày 3 (2026-11-26) · Owner **Thành viên 2** · Reviewer Thành viên 3 · 4 giờ chủ động · P0.

**Đầu vào:** Recipe digit TE baseline đã đăng ký từ T04; split/inner folds và trainer.

1. Tune riêng 3 booster trên FIT/tuning folds; inner early stopping rồi outer refit.
2. Search hẹp quanh params baseline; ghi COMPLETE trials, best params, trees/rounds và thời gian.
3. Chốt params/config cho ngày 4. Nếu A đổi recipe sau ablation, đo lại candidate tương ứng, không gán score tuning cũ sang recipe mới.

**Bàn giao:** Ba Optuna studies/params + tuning summary + candidate configs.

**Xong khi:** Có số trial thực tế và cùng protocol; không dùng SELECT/AUDIT để tune hyperparameters.

**Máy:** Dự trù 30–45 phút/study, tổng cap khoảng 2.5 giờ máy; không coi trần trials là số trial đã chạy.

## T09 — GLM/spline, diversity và kiểm toán TE

Ngày 3 (2026-11-26) · Owner **Thành viên 3** · Reviewer Bạn · 4 giờ chủ động · P1.

**Đầu vào:** Feature pipeline baseline; output raw/tuning; GLM/spline/MLP code tham chiếu.

1. Chạy một additive candidate GLM hoặc spline để tạo tín hiệu khác cây.
2. Kiểm TE/prior/scaler/offset/ID contracts bằng dữ liệu thật trong split.
3. Chỉ thêm một residual MLP nếu runtime/quota đủ; không bắt buộc chạy nguyên V4 FULL.

**Bàn giao:** Một additive candidate + diagnostics/leakage audit; MLP là tùy chọn.

**Xong khi:** Prediction có provenance/coverage; ghi marginal gain/correlation, loại candidate lỗi hoặc chưa đủ.

**Máy:** Cap 1 CPU giờ và tối đa 1 GPU giờ tùy chọn; ưu tiên deadline pipeline.

## T10 — Phân tích lỗi, phân đoạn và ablation report

Ngày 4 (2026-11-27) · Owner **Bạn** · Reviewer Thành viên 2 · 4 giờ chủ động · P0.

**Đầu vào:** Tuning/ablation results + predictions FIT/SELECT từ các candidate.

1. Phân tích false positive/negative trên SELECT, segment prevalence và lỗi theo nhóm có đủ positive/negative.
2. Tổng hợp feature importance, calibration và trade-off AUC/AP/runtime.
3. Ghi kết luận và limitation, khóa danh sách feature/candidate cho vòng ensemble; chưa mở AUDIT.

**Bàn giao:** Error/segment report + ablation figures + candidate shortlist.

**Xong khi:** Không lấy nhóm nhỏ làm kết luận chắc chắn; mọi số có source/run/split; không đổi pipeline sau khi freeze.

**Máy:** CPU phân tích; không thêm grid search hoặc model family mới.

## T11 — Train OOF và dự đoán SELECT/AUDIT

Ngày 4 (2026-11-27) · Owner **Thành viên 2** · Reviewer Thành viên 3 · 4 giờ chủ động · P0.

**Đầu vào:** Candidate configs đã chốt + FIT inner/outer folds + feature pipeline.

1. Train các base models trên outer FIT folds; inner split chọn rounds rồi refit outer train.
2. Xuất OOF_FIT và SELECT predictions cho meta/selection; lưu AUDIT predictions nhưng chưa dùng để chọn.
3. Kiểm đủ fold/coverage/ID/hash, lưu checkpoint/params/learning curves; chỉ đưa candidate đủ vào ensemble.

**Bàn giao:** OOF_FIT + SELECT/AUDIT predictions + fold metrics/manifests + artifacts.

**Xong khi:** Mỗi OOF row không được model thấy nhãn của chính row; không early-stop bằng outer validation; không dùng checkpoint một phần.

**Máy:** Trần dự kiến 6 giờ máy, có thể chạy nền từ tối ngày 3 khi config đã freeze; giảm candidate trước, giữ cùng số folds cho so sánh.

## T12 — Ensemble, so sánh và freeze lựa chọn

Ngày 4 (2026-11-27) · Owner **Thành viên 3** · Reviewer Bạn · 4 giờ chủ động · P0.

**Đầu vào:** OOF_FIT + SELECT predictions đầy đủ + candidate shortlist.

1. Fit logistic/ExtraTrees meta bằng OOF_FIT; thêm single best, mean/logit/convex blend làm đối chứng.
2. Đánh giá SELECT, paired delta/CI và AP/runtime; không fit meta bằng SELECT targets rồi báo chính score đó.
3. Freeze config/weights/training policy trước AUDIT; giữ LightGBM anchor nếu ensemble chưa đủ bằng chứng.

**Bàn giao:** Ensemble table + frozen_selection.json + anchor/challenger.

**Xong khi:** Có timestamp/hash; OOF merge theo ID/fold; không tune weights theo public; gain nhỏ/CI chứa 0 được ghi rõ.

**Máy:** Meta fit CPU dự kiến <=1 giờ. B bàn giao T11 trước, C chốt cuối ngày 27/11; pipeline cốt lõi kết thúc vòng chọn ở đây.

## T13 — AUDIT và quyết định final

Ngày 5 (2026-11-28) · Owner **Bạn** · Reviewer Thành viên 3 · 4 giờ chủ động · P0.

**Đầu vào:** Frozen config/weights + AUDIT predictions, không sửa config.

1. Đo AUDIT AUC/AP/logloss/Brier và paired delta với anchor.
2. Quyết định dùng anchor/challenger theo policy đã chốt; nếu fail thì quay anchor, không tune lại bằng AUDIT.
3. Ghi giới hạn reused audit và chuẩn bị submission ledger/rules checklist thật.

**Bàn giao:** Decision record + audit table + file/model được chọn.

**Xong khi:** Giữ freeze trước audit; nêu nguồn historical public; không cam kết rank/score chưa đo.

**Máy:** CPU đánh giá, không mở vòng search mới.

## T14 — Refit toàn train, inference test và notebook cuối

Ngày 5 (2026-11-28) · Owner **Thành viên 2** · Reviewer Bạn · 4 giờ chủ động · P0.

**Đầu vào:** Selected training policy + toàn train.csv + test.csv; feature/meta config đã freeze.

1. Tạo final OOF trên toàn train để fit meta đúng pipeline; fit base models/policy CV average hoặc full refit đã chọn trước.
2. Refit TE/preprocessing đúng phạm vi toàn train cho inference; áp weights/meta đã freeze, không fit theo test labels.
3. Chạy notebook/team pipeline từ raw input đến submission.csv; xuất anchor/challenger, manifest và model artifacts nếu cần.

**Bàn giao:** Final notebook hoặc entrypoint + final OOF/models + test predictions + submission CSV + manifest.

**Xong khi:** Train lại từ raw theo cấu hình frozen; source/seed/hash/model/prediction truy vết; không gọi cache V3 là kết quả retrain mới.

**Máy:** Trần dự kiến 8 giờ máy cho final. Bắt đầu sớm ngày 28/11; nếu quá budget, dùng model family đã đủ và policy fallback đăng ký trước, không trộn partial outputs.

## T15 — Báo cáo và demo bản nháp

Ngày 5 (2026-11-28) · Owner **Thành viên 3** · Reviewer Thành viên 2 · 4 giờ chủ động · P0.

**Đầu vào:** EDA/ablation/OOF/ensemble tables và source references; AUDIT từ A khi hoàn tất.

1. Viết toàn bộ data → EDA → cleaning → FE → 3 boosters/Optuna → ensemble → validation.
2. Thêm AUC/AP/runtime, kết quả âm, limitation và bảng đóng góp.
3. Soạn demo 5–7 phút, cập nhật AUDIT khi A bàn giao; không điền public/private score mới khi chưa có.

**Bàn giao:** Report draft + figures + demo outline.

**Xong khi:** Mọi con số có run/source; phân biệt historical baseline, run mới, public và private.

**Máy:** Không train thêm; dùng hình/bảng đã xuất.

## T16 — Kiểm CSV và nộp Kaggle

Ngày 6 (2026-11-29) · Owner **Bạn** · Reviewer Thành viên 3 · 4 giờ chủ động · P0.

**Đầu vào:** Final CSV + sample_submission chính thức + quyết định AUDIT.

1. Chạy check_submission với sample thật: schema/ID/order/299984 rows/finite probabilities [0,1], đối chiếu SHA256.
2. Nộp và chọn final đúng rules trước 20:00 ngày 29/11 UTC+7; giữ anchor dự phòng.
3. Lưu submission ID/time/score thật/commit/ảnh; tag submission-final sau reviewer xác nhận.

**Bàn giao:** Submission ledger + bằng chứng nộp/chọn final.

**Xong khi:** Kaggle báo hợp lệ, đúng team, file/hash đúng; không tự đánh dấu score/rank giả.

**Máy:** Không train. Ngày 30/11 chỉ là buffer sự cố, không có task bắt buộc nằm ngoài 6 ngày.

## T17 — Tái hiện từ đầu và bàn giao repo

Ngày 6 (2026-11-29) · Owner **Thành viên 2** · Reviewer Bạn · 4 giờ chủ động · P0.

**Đầu vào:** Clean checkout + raw input đúng hash + frozen config + output manifests.

1. Đi từ README đến final notebook/entrypoint; thực hiện một reduced-budget run từ raw qua đủ bước để kiểm wiring.
2. Đối chiếu full-run log T14, artifact links, env/config/ID hashes; sửa lỗi chặn tái hiện.
3. Kiểm CI, không commit data/OOF/model lớn; hướng dẫn chạy lại và chọn đúng CSV.

**Bàn giao:** Reproduction log + README/run guide + release checklist.

**Xong khi:** Có kiểm tra nối pipeline từ đầu đến cuối; tách reduced software check với full training kết quả; mọi path/artifact truy cập được.

**Máy:** Cap reduced run 30–60 phút; không lặp full training vào ngày cuối.

## T18 — Hoàn thiện báo cáo, demo và nghiệm thu

Ngày 6 (2026-11-29) · Owner **Thành viên 3** · Reviewer Thành viên 2 · 4 giờ chủ động · P0.

**Đầu vào:** Report draft + score ledger + reproduction log + final artifacts.

1. Cập nhật score thật, kết luận và đóng góp thực tế; thống nhất bảng số với manifests.
2. Demo pipeline raw input → features → models → ensemble → inference → submission.
3. Nghiệm thu repo/report/artifact với cả nhóm; tag report-v1, task Done khi có bằng chứng.

**Bàn giao:** Report cuối + demo + contribution table + release report-v1.

**Xong khi:** Bàn giao đủ trong ngày 29/11, không còn blocker; phần chưa đạt ghi rõ. A/B bàn giao đầu ngày, C hoàn thiện cuối ngày.

**Máy:** Không thêm training hoặc nghiên cứu bắt buộc.
