# Plan nghiên cứu và thực nghiệm sau V6

> Blueprint nghiên cứu V6 lịch sử; phần implemented/deferred nằm ở V6_PLAN_EXECUTION. Hướng hiện tại xem backlog. [Catalog repo:](../../docs/EXPERIMENT_INDEX.md)

Đích: phát triển phiên bản kế tiếp của S6E11 từ bằng chứng V4–V6 và khảo sát tabular hiếm nhãn. Tên tạm **V7 research**, không phải bản đã train. Tài liệu này là kế hoạch; chưa tạo kết quả thực nghiệm mới. Ngày lập: 25/11/2026, UTC+7.

## 1. Mục tiêu và điều kiện xuất phát

- Official metric: ROC-AUC; target `is_fraud`; output `id,is_fraud`.
- Đối chứng public: V4 `submission_logistic_rank.csv`, **0.95146** theo ảnh người dùng. Mục tiêu thử nghiệm **≥0.9555**, tốt hơn nữa **0.956**, chưa được bảo đảm.
- 699,960 train / 299,984 test; 11,689 positive, **1.66995%**. Không kết luận “ít dữ liệu nên mọi neural đều không hoạt động”.
- V5 full ~3.07 giờ, đủ 80 neural trials, main giữ anchor; raw-only neural yếu và bỏ qua checkpoint sớm. V6 đã sửa nhưng mới có pilot/kiểm chạy, chưa có full Kaggle/public V6.
- V6 partial-bank SELECT CV gain ~0.00005005, CI90 chứa 0, tăng 3/5 folds: chưa đạt gate. Không dùng kết quả này để khẳng định pipeline đã mạnh hơn V4.
- **Không LLM/API, không pretrained language weights, không language tokenizer hay foundation-model predictions; không public blend không rõ lineage.** Mặc định tabular CPU; neural supervised từ đầu chỉ là pilot tùy chọn có trần riêng.

Đọc [khảo sát](SURVEY.md) trước khi chốt kỹ thuật. Đọc `docs/research/V6_DEBUG_FINDINGS.md`, `reports/v6/` và source hiện hành trước khi thiết kế lại.

## 2. Những câu hỏi cần trả lời theo thứ tự

```mermaid
flowchart TD
    A[Raw CSV và artifacts V4–V6] --> B[Kiểm ID, nhãn, hash, training lineage]
    B --> C[Khóa hypotheses, splits và compute]
    C --> D[Screen views, imbalance và model controls]
    D --> E[Shortlist tối đa 3 recipes]
    E --> F[Confirmation theo procedure đã khóa]
    F --> G[Nested meta CV: mean → weights → greedy → stack]
    G --> H{Gain đủ ổn định?}
    H -->|Có| I[Freeze → full refit → inference → kiểm CSV]
    H -->|Chưa| J[Giữ anchor, lưu failures và giới hạn]
    I --> K[Public submission được đo thật]
```

1. Có lỗi alignment, label leakage, train/apply shift hoặc base-margin convention không?
2. Tín hiệu chính nằm ở raw numeric/categorical, exact values, decimal/digit patterns, frequency hay interactions nào?
3. Imbalance đang làm model tối ưu ranking kém, hay chỉ làm threshold/probabilities nhìn có vẻ xấu?
4. View nào bổ sung lỗi khác anchor, thay vì chỉ là một seed khác của cùng estimator?
5. Cách ensemble đơn giản nào giữ được gain qua folds/seeds? Cách phức tạp hơn có thắng đối chứng đơn giản không?
6. Kết quả nào chỉ do chọn quá nhiều trên cùng validation? Còn bao nhiêu compute để xác nhận và refit?

Không mở HPO rộng trước khi trả lời 1–3 bằng các kiểm tra ngắn.

## 3. P0 — Kiểm kê artifact và tái lập đối chứng

**Đầu vào:** raw CSV Kaggle gốc; output V4 và V5; output V6 nếu người dùng đã chạy; ảnh public submissions; code hiện hành. Tự tìm file trong Downloads/workspace trước khi hỏi người dùng. Kaggle auth không có thì chuẩn bị artifact runnable, không giả đã chạy cloud.

**Làm:** lập hash/schema/row count/ID set/order; đối chiếu nhãn theo ID; xác định từng prediction là OOF, held-out, fold average, full refit hay in-sample. Với V4, `a0.5|logistic_rank` mới đại diện file public 0.95146. Không thay bằng a1.0.

Đọc curves/chosen params/trial count, không chỉ xem max_epochs. Tính lại AUC/AP, so anchor. Kiểm duplicate groups, tần suất positive theo các slice, missing/sentinel, số precision thực sự trong chuỗi CSV. Giữ raw strings, không làm mất cents khi ép float32 sớm.

**Bàn giao:** `artifact_registry.json`, `baseline_reproduction.json`, `data_profile.json`, `prediction_lineage.json`, danh sách lỗi đã chứng minh/giả thuyết. Ghi raw thật hay reconstructed; reconstructed chỉ cho diagnostic, không thay file gốc trong final.

**Gate G0:** ID/label/target/split không khớp thì sửa trước training. Smoke pass chỉ xác nhận vận hành. Nếu chỉ có old predictions thì dùng chúng cho phân tích hữu hạn, không gọi là training mới.

## 4. P1 — Khóa validation trước search

### Track A: so với anchor lịch sử, ít compute

Giữ FIT/SELECT/AUDIT cũ để so apple-to-apple với bank V4. HPO/encoding/early stopping ở INNER FIT. Base models train FIT, xuất prediction SELECT/AUDIT. Meta fit/tune bằng nested meta CV trên SELECT, outer meta-valid không vào scaler, rank CDF, clipping, tail threshold, weight search hoặc C selection của fold đó.

AUDIT đã từng được xem ở V3–V6/debug, nên ghi **reused audit**, không gọi fresh/sealed test. Phép bootstrap trên đó chỉ là bằng chứng có điều kiện. Public cũng không là validation để tìm hàng chục weights.

### Track B: xác nhận recipe mới

Sau khi khóa ≤3 recipe và transformations, dùng **3 outer folds** có group protection trên raw train. Trong mỗi outer-train: chọn hyperparameters bằng inner validation; fit encoder trong inner-train; tạo inner OOF cho meta; refit base ở outer-train; predict outer-valid đúng một lần. Mỗi outer-valid nằm ngoài toàn bộ học feature/TE/sampler/offset/meta của fold đó.

Re-split không xóa lịch sử khám phá dataset. Gọi đây là validation theo procedure đã đóng băng, không giả dữ liệu chưa từng được phân tích.

**Cực kỳ quan trọng:** không ghép cached V4 prediction vào outer-CV mới chỉ vì cùng ID. Kiểm training rows và meta-training lineage. Nếu đã thấy nhãn outer-valid thì retrain recipe tương thích ràng buộc, hoặc giữ cached anchor riêng trong Track A; nếu không tái lập được exact V4 dưới ràng buộc hiện hành, ghi reference recipe khác, không gọi là exact V4 replay.

**Metric:** ROC-AUC chính; AP đúng sklearn; logloss/Brier/calibration phụ; recall@top 0.5/1/5% và recall@FPR cố định để hiểu lỗi. Validation giữ prevalence tự nhiên. Theo dõi số positive và sai số theo fold, không chỉ trung bình score.

**Gate G1:** registry split/fold hash và quy tắc chọn model đã ghi trước khi search. Mọi learned transform và sampled data phải có train-row lineage. Không dùng labels SELECT/AUDIT để chọn key, hard negative hoặc early stopping của base models.

## 5. P2 — Kiểm tra giả thuyết về dữ liệu và encoding

Tạo các view có thể so độc lập; ưu tiên **bổ sung**, không xóa view V4 đã mạnh:

- **R:** raw numeric + missing/sentinel + categorical native/rare-pooled one-hot.
- **D:** canonical integer/cent/tenths/length/leading/suffix; exact-value/frequency. So raw string với canonical numeric khi precision khác nhau có ý nghĩa; không tự canonicalize tất cả trước ablation.
- **T:** crossfit TE/WOE trên value/digit keys; pooled empirical Bayes và categorical interactions cố định.
- **S:** sparse rare-pooled OHE + numeric spline + ridge logistic; tạo additive view khác TE.
- **N:** optional supervised tabular neural dùng R hoặc T, có đối chứng offset/no-offset nếu còn bằng chứng và compute.

Đo cardinality, unseen key rate, số positive theo key, calibration/count/TE distribution train vs apply. Chỉ giữ interaction với support đủ; ngưỡng support fit ở train, không chọn bằng fraud của holdout. Với pairs quá hiếm, shrink về parent/global prior.

**TE controls bắt buộc:** (a) prior cũng phải loại held-out row/group; (b) assignment có thể đóng băng độc lập nhãn để test own-label exclusion; (c) unknown value về prior; (d) không có validation labels trong pooled rates; (e) không lẫn in-sample `fit().transform(train)` với crossfit training transform.

**Train/apply shift:** inner-crossfit TE dùng ít rows hơn transform apply. Thử repeated encoding/bagging, smoothing theo sample size, rare pooling và label-free counts cố định. So gain trên cùng folds trước khi thêm nhiều seed.

**Offset controls:** row-OOF TE không đồng nghĩa GLM train margin là OOF của cả GLM. So margin hiện tại với margin crossfit thật trong train, kiểm calibration/variance; apply margin lấy từ GLM train trên toàn training partition. Kiểm LGB/Cat/XGB/EBM chỉ cộng offset một lần.

**Gate G2:** 1–2 pilot seeds trên 100–200k training rows giữ tỷ lệ tự nhiên + validation đủ positive; pilot dùng loại regressions lớn, không kết luận gain 0.0001. Chọn tối đa hai view mới để lên full FIT.

## 6. P3 — Ma trận thực nghiệm có đối chứng

Mỗi dòng là một nhóm A/B; không chạy tích Descartes tất cả tham số. Các trần là kế hoạch khởi điểm, phải cập nhật sau benchmark 1 trial thật.

| ID | Ưu tiên | Giả thuyết / đối chứng | Phạm vi pilot và quyết định |
|---|---|---|---|
| E00 | P0 | Tái tính anchor, ID/order, margin convention | Không training nặng; phải pass trước mọi nhóm khác |
| E01 | P0 | Raw-only đã mất signal; thêm T/pooling có giúp? | Cùng GLM/LGB và cùng folds; so từng nhóm key, không đổi sampler |
| E02 | P0 | TE shift/rare pooling đang làm refit kém fold average | 2 smoothing policies × 2 encoding seeds; ghi unseen/support/count shifts |
| E03 | P0 | CatBoost native categorical thêm signal khác encoded-only | 1 native recipe vs 1 encoded recipe; backend params phải hợp lệ với version thực |
| E04 | P0 | Weight dương vừa phải giúp AUC | Cùng booster/view: w=1,2,5; chỉ mở 10 hoặc ratio~59 nếu có lý do; sampling giữ nguyên |
| E05 | P1 | Negative bagging giảm redundancy và tạo diversity | q=0.5/0.2, 3 bags, positive giữ hết; so all-data và cùng row-budget random baseline |
| E06 | P1 | Cần giữ loss population hay prior-shift ranking? | E05 có/không inverse-probability weights; correction probability tách khỏi ranking |
| E07 | P1 | Hard negatives có ích hơn random negatives | OOF train-only mining + random coverage; cùng số rows/compute với E05; không loại toàn easy negatives |
| E08 | P0 | Residual boosting tốt hơn standalone ở cùng view | GLM+shallow LGB/XGB/Cat vs standalone; offset in-sample/OOF ablation trong train |
| E09 | P1 | Sparse OHE/spline logistic bổ sung numeric geometry | Giới hạn cardinality theo train support, regularization grid nhỏ; so delta với anchor |
| E10 | P1 | EBM/additive pairs đáng giá ở view khác | Một pilot có view khác V6 cũ; nếu không có inner gain/marginal gain thì dừng, không lặp 4 config cũ |
| E11 | P2 | BalancedRF/EasyEnsemble là sampler baseline hữu ích | 1 cấu hình budget thấp; tên thư viện đúng thuật toán; chỉ lên full nếu blend gain có bằng chứng |
| E12 | P2 | SMOTENC hoặc focal thực sự có lợi? | Chọn tối đa một hướng khi có lý do; fold-local, gradient tests; không mặc định 50/50 |
| E13 | P2 | Neural official có signal bổ sung sau khi sửa preprocessing? | Một TabM/RealMLP recipe, một view mới, ≤10% budget; best từ epoch 1; dừng nếu không có marginal gain |
| E14 | P2 | Original-source supervised teacher giúp transfer? | Chỉ nếu rules/data license hiện hành cho phép và không LLM; kiểm overlap/group, shift; score source không đại diện competition |
| E15 | P0 | Blend đơn giản có đủ? | Mean/prob/logit/rank/convex trên bank hợp lệ, nested meta CV |
| E16 | P1 | Greedy selection/regularized stack có tăng ổn định? | Model library gọn ≤12 streams khác signal; bagged selection; LOMO ablation |
| E17 | P2 | Tail/regime gating hơn global blend? | Chỉ nếu E15–E16 ổn định; train threshold/group rules trong meta-train; slice support đủ |

**Không ưu tiên lúc đầu:** pseudo-label, GAN/AE anomaly làm model chính, arbitrary feature search hàng nghìn pairs, model foundation, nhiều tầng stack, ép tất cả nhóm P2 chạy full. Labeled fraud ≠ toàn bộ anomaly; model anomaly chỉ có thể là một feature thử nghiệm, không thay supervised objective.

**HPO sau screening:** shortlist ≤3 họ/view; khoảng 15–25 trials/họ hoặc time cap theo benchmark. Có fixed recipes để HPO không bỏ mất baseline. Giữ parameter search space nhất quán, pruning chỉ dùng inner metrics; lưu best model từ đầu, patience chỉ quyết định dừng. Hyperparameter tuning nhiều lần trên một holdout vẫn có bias.

## 7. P4 — Chọn stream theo marginal value

Mỗi candidate cần: solo AUC/AP, best simple anchor blend, gain theo fold/seed, confidence interval, rank/logit correlation, tail disagreement, runtime/RAM. Correlation là mô tả, không phải tiêu chí duy nhất.

Phân tích các cặp positive–negative bị anchor xếp sai: candidate sửa bao nhiêu, phá bao nhiêu; sample/chunk để không materialize hàng tỷ pairs. Mẫu pair phải khóa seed, cân nhắc uniform sampling để ước lượng global AUC; hard-pair objective phải được ghi là objective khác.

Loại model trùng predictions, nonfinite, training lineage không hợp lệ. Với model solo kém, vẫn thử một số weight nhỏ vào anchor; chỉ loại sau khi không có marginal gain. Không giữ model chỉ vì được giải cao ở cuộc thi khác.

**Gate G3:** bank gọn với từng stream thật sự khác tín hiệu hoặc có vai trò control. Tách 3 nguồn diversity: feature view, objective/sampling, estimator; seed diversity chỉ mở rộng sau khi có view/model hữu ích.

## 8. P5 — Blend/stack nghiên cứu theo độ phức tạp tăng dần

1. Single anchor; equal probability mean; equal logit mean; empirical-CDF rank mean/rank-logit. Khóa epsilon/logit conventions và cách xử lý ties.
2. Convex weights: w≥0, sum(w)=1; global anchor share nhỏ nhất có thể thử {0.5,0.75} trong inner meta only. Không lấy limit này là định luật tối ưu.
3. Greedy ensemble selection: thêm stream khi cải thiện metric; lặp cho phép replacement để có weight; giới hạn 20–50 steps, seed/bagging để giảm phụ thuộc một holdout. So cùng bank với convex baseline.
4. Logistic stacking trên logits/ranks, standardized bằng meta-train, C grid nhỏ. So constrained và regularized unconstrained weights; inspect large negative coefficients do collinearity. Không học stack từ in-sample base predictions.
5. Anchor-residual meta: học correction trên candidate−anchor, optional bounded tail correction; thresholds/scaler/rank CDF train-fold only. Không mặc định tốt hơn mean.

Chọn probability/logit averaging bằng validation, không gọi hai phép đó là như nhau. Prior correction dưới random sampling chỉ là monotone shift cho một stream; calibrating stream có thể đổi kết quả khi blend nhưng không tự tăng solo AUC. Platt/temperature calibration cũng phải crossfit; isotonic có tie risk và cần đủ positive.

**Quy trình nested meta:** outer meta-fold đánh giá; bên trong outer meta-train chọn family/C/weights/gating bằng inner meta folds. Fit lại policy trên toàn outer meta-train rồi predict outer meta-valid. Kết quả chọn trên outer OOF vẫn chịu selection giữa nhiều recipe; shortlist/freeze trước vòng xác nhận, không search thêm đến khi CI dương.

**Gate G4:** predeclare minimum meaningful delta **0.00015** cho Track A, positive gain ít nhất 4/5 meta folds, CI90 lower >0; báo cả CI95, AP và calibration. Bootstrap paired theo group nếu có dependency; row bootstrap chỉ khi phù hợp. Với Track B 3 folds, yêu cầu direction nhất quán, không coi SD/SE của các folds overlap là CI độc lập. Nếu không đủ evidence, giữ anchor và ghi lý do; không hạ gate sau khi thấy score.

## 9. P6 — Xác nhận, full refit, inference và submission

Freeze recipe/view/weights/epoch-rounds/refit policy trước đọc confirmation metrics. So fold average vs full refit như một A/B có tên; không lấy hyperparameters/epochs chọn ở 240k rows rồi coi mặc nhiên tối ưu 700k. Dùng fixed iteration policy từ inner folds, kiểm learning curve theo sample size; chỉ dùng final train labels để fit model theo policy đã đóng băng.

Có thể final meta dùng held-out SELECT policy hoặc nested-OOF meta policy, nhưng phải ghi cái nào. Không đổi từ policy validation này sang policy test khác mà không có ablation/contract. Logit offset/base_margin khi serialize/inference phải giống training.

Xuất main, challenger, anchor; tên file có version/run/candidate, SHA và manifest riêng. Nếu main=anchor về predictions, báo **không có cải thiện mới**. Check schema/ID order/unique/finite/[0,1], fingerprint prediction và rank để phát hiện file đổi tên nhưng cùng kết quả. Smoke outputs ở thư mục riêng, không lẫn submissions full.

Public submission là một noisy check sau validation, không là hàm mục tiêu cho search weights. Ghi số lần submit/choice; nếu public trái CV thì điều tra shift/bug/variance, không extrapolate public logits tùy ý. Không auto-submit trong nhiệm vụ plan này.

**Gate G5:** COMPLETE đúng nghĩa, toàn bộ component cần thiết hiện diện, config/feature/package/data hashes đã ghi, reports đúng lineage. Không gọi PAUSED/partial bank là full run. Mốc 0.9555 chỉ được ghi “đạt” sau public score thật.

## 10. Ngân sách và điều kiện dừng

Quota T4 ×2 **phải đọc lại trước thực thi**; con số 30 giờ là người dùng báo trước V5, không mặc định còn nguyên. Ghi wall time, GPU count và quota UI; không coi hai T4 là một GPU 32 GB, cũng không tự khẳng định cách Kaggle tính quota.

| Pha | Timebox CPU máy dự kiến | GPU mặc định | Quy tắc |
|---|---:|---:|---|
| P0–P1 | 1–2h | 0 | Inventory, lineage, split, baseline |
| P2–P3 screening | 3–4h | 0 | Tối đa 2 view mới, không mở full mọi E |
| P4 confirmation | 4–6h | 0 | ≤3 recipes; đo cost/fold rồi mới chốt nested scope |
| P5 meta | 1–2h | 0 | Cached valid bank, shortlist nhỏ |
| P6 refit/inference | 3–5h | 0 | Phải dự trữ compute trước HPO |
| Dự phòng | 2h | Theo quota thực | Resume/bug/inference, không để HPO dùng hết |

Đây là ước tính kế hoạch, không benchmark bảo đảm. GPU chỉ mở khi Cat/XGB tăng tốc được với version thực, hoặc optional neural qua gate. Neural tối đa 10% compute khám phá; final/inference giữ ít nhất 30% ngân sách. Session budget khoảng 10.5h với checkpoint; tuyệt đối kiểm limit Kaggle hiện hành trước run.

Nếu một trial đo thực tốn quá lâu, giảm **số recipe/nhánh ưu tiên thấp**, không cắt validation thành ít positive đến mức số tăng 0.0001 mất ý nghĩa. Nếu 3 nhóm ý tưởng liên tiếp chỉ cho gains dưới noise, dừng mở search cùng loại, chuyển sang data/validation diagnosis. Nếu không có signal mới, báo giới hạn; không thêm tên model để gọi version mới mạnh hơn.

Timeline làm việc gợi ý: 25–26/11 khảo sát + P0–P2; 26–27/11 screening; 27–28/11 confirmation/meta; 29/11 freeze/refit/bàn giao. Cập nhật theo thời điểm bắt đầu thực tế, giữ hạn nội bộ 29/11; Kaggle hiện ghi deadline 30/11/2026 23:59 UTC = 01/12/2026 06:59 UTC+7. [Timeline nguồn](https://www.kaggle.com/competitions/playground-series-s6e11/overview/abstract).

## 11. Chia nghiên cứu cho nhóm 3 người

| Người | Trọng tâm | Bàn giao bắt buộc | Người review |
|---|---|---|---|
| Tiến | P0–P2, encoding/validation/lineage | Dataset/anchor registry, TE-shift ablation, locked split, gate report | Trinh |
| Sơn | E03–E14 có ưu tiên, model/sampling/HPO | 2–3 model recipes có đối chứng, pilot cost, valid predictions, refit policy | Tiến |
| Trinh | P4–P6, diversity/blend/ensemble | Marginal-gain matrix, nested-meta benchmark, freeze + export manifest | Sơn |

Mỗi người đọc ít nhất 3 nguồn/kỹ thuật, chọn ít nhất 1 POC mới có control; học hỏi kỹ thuật ngoài task debug của mình. Chuẩn prediction contract/ID/fold hash dùng chung. Đây là đề xuất phân công mới trong plan; không tự sửa task Coreach đang tồn tại.

## 12. Đầu ra của giai đoạn nghiên cứu và giai đoạn triển khai

**Hiện tại:** khảo sát có nguồn, plan này và master prompt copyable. Không có V7 trained score.

**Khi thực thi:** `research_sources.json`, `hypothesis_registry.json`, `experiment_log.jsonl`, bảng ablation gồm cả failures; prediction registry lưu id/fold/training rows/config; `diversity_report`, `ensemble_benchmark`, `frozen_selection.json`, run status/resource logs; notebook tự chứa source; run guide; source manifest; candidate submissions theo contract.

Các test có giá trị: own-label/group exclusion của TE; holdout labels không đổi features; sampling train-only; offsets đúng một lần; best epoch sớm; raw decimal fidelity; meta-fold isolation; interrupted resume; exact ID alignment. Không tạo tests chỉ để khẳng định một hyperparameter là “tốt”.

Kết luận cần trả lời bằng số: **ý tưởng nào mới so V6, đã chạy gì, thắng gì trên cùng split, còn bias gì, tổng compute bao nhiêu, và có đủ chứng cứ để thay anchor không?**
