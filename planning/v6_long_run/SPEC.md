# V6 LONG — thiết kế đã chốt để triển khai

> Đặc tả LONG ban đầu; implementation thực và phần chưa triển khai xem reports/long/IMPLEMENTATION_SCOPE.json. [Catalog repo:](../../docs/EXPERIMENT_INDEX.md)

Ngày 25/11/2026, UTC+7. **Trạng thái: DESIGN ONLY. Chưa là notebook mới, chưa train hoặc đo public score.** V6.2 hiện hành vẫn giữ nguyên. Tài liệu này thay quyết định mở nhánh của plan nghiên cứu cũ cho bản LONG; không thay lịch sử kết quả.

Mục tiêu: tìm cải thiện thật so với V4 public **0.95146**, hướng tới ≥0.9555–0.956. Không có nguồn hoặc thí nghiệm đã kiểm chứng bảo đảm đạt mốc đó dưới ràng buộc của nhóm. Không LLM/API, language tokenizer, pretrained/foundation weights hoặc prediction cộng đồng; main không neural. Chỉ competition data gốc và artifacts V4 của nhóm. Đây là ràng buộc người dùng; trang Rules hiện không render đủ để tự chứng nhận toàn bộ rules cuộc thi.

## 1. Kết luận từ dữ liệu, log và khảo sát

- 699,960 train, 11,689 positive (**1.66995%**), 299,984 test; không phải ít dòng. Dễ thiếu positive ở slice hiếm hoặc validation nhỏ.
- V5 đã full 80 neural trials nhưng không thắng V4. V6.2 đã sửa vận hành/validation, chưa có full Kaggle/public mới. Không dùng smoke score làm bằng chứng tăng chất lượng.
- Pilot canonical V6.2: GLM INNER .94964465; scaled smoothing .94961905; native Cat 120 rounds .93913694, encoded Cat .94138387. Các blend nhỏ chưa chứng minh gain lớn; raw/view/encoding có khả năng quan trọng hơn thêm seed. Pilot canonical không xác nhận raw-byte hash; không xếp hạng model bằng các budget khác nhau.
- Notebook public [Scale-Aware Digit GLM](https://www.kaggle.com/code/denpugovkin/s6e11-scale-aware-digit-glm) cho thấy một hướng additive liên quan, nhưng chỉ đọc được metadata/index, không chứng nhận toàn source. [Shallow-Tree Stack](https://www.kaggle.com/code/alexchilton/credit-card-fraud-lb-0-9524-shallow-tree-stack) có LM/TabPFN trong input metadata; score tổng không phải bằng chứng cho pipeline không LLM của nhóm.
- Các case IEEE-CIS/Porto/Santander/BAF/AMEX đã khảo sát ở [SURVEY](../research_next/SURVEY.md). Bài học giữ lại: validation theo cấu trúc thật, feature views khác nhau, đo marginal ensemble gain; không sao chép UID/time tricks hay weight của cuộc thi khác.

**Quyết định:** chi thêm compute cho sparse additive view, hierarchical shrinkage, sample-size normalization, ranking objective, nested pipeline validation và full refit. Không mở lại neural, tăng sâu mặc định hoặc train hàng trăm model gần trùng.

## 2. Hợp đồng dữ liệu và validation

Đọc CSV Kaggle gốc bằng raw strings trước khi cast. Lưu hash, schema, ID/order, target mapping, precision theo cột, missing/sentinel, categorical levels, duplicate groups và dependency registry. Exact duplicate phải cùng fold; kiểm lại hàng gốc khi nhóm bằng hash. ID chỉ để join, không làm feature. Không có customer/card ID hoặc timestamp đầy đủ thì không tạo UID/time split giả.

Giữ roles V4: **FIT 419,976 / SELECT 139,992 / AUDIT 139,992**. Base screening, chọn key, smoothing, sampler, HPO, stack family của pipeline mới chỉ dùng FIT. SELECT dành cho đối chiếu V4 và chọn final wrapper bằng nested meta CV. AUDIT đã dùng nhiều lần: chỉ là reused audit; không chỉnh thiết kế sau khi nhìn nó.

### Validation toàn pipeline — điểm khác với chỉ CV stacker

1. Screen trong INNER FIT; freeze library tối đa M0 + 3 recipes mới, search policy, seed count, inference policy candidates và ngân sách.
2. **3 outer folds trong FIT.** Với mỗi outer-train: HPO cục bộ (4 trial/recipe), preprocessing/TE/teacher train-only, tạo 3-fold base crossfit bank, chọn và fit meta trong outer-train; refit base trên outer-train rồi predict outer-valid. Không dùng cached V4 ở vòng này.
3. Outer-valid phải nằm ngoài mọi encoder, teacher, mining, HPO, calibration, base và meta training. Báo AUC/AP/delta theo fold và pooled outer predictions, không coi folds overlap là độc lập để tính CI.
4. Internal base crossfit có thể dùng hyperparameters chọn trong chính outer-train. Ghi **conditional crossfit at fixed selected parameters**; inner scores phục vụ selection, không được gọi là unbiased evaluation. Internal meta CV dùng một bank crossfit chung cũng không tự là validation độc lập của toàn stack; bằng chứng nằm ở outer pipeline predictions.
5. Sau confirmation, freeze pipeline; fit lại toàn FIT, tạo prediction SELECT/AUDIT/test. Những prediction SELECT này không được train/tune bằng SELECT labels, kể cả thông qua model trung gian.

Shortlist ban đầu và lịch sử nghiên cứu đã thích nghi với FIT; outer CV không xóa điều này. Không công bố như fresh external test. Không tạo all-train OOF rồi ghép với cached V4 để chọn weight trên SELECT: một số new-model fits khi đó đã thấy SELECT labels.

## 3. Bốn feature views đã chốt

### R — raw và biến đổi có đơn vị rõ

Giữ numeric float64 khi đọc; categorical giữ chuỗi có sentinel tách biệt. Tree view không bắt buộc standardize. Linear/spline view impute/scale bằng training partition. Giữ missing flags; thử clipping ở train quantiles như một ablation, không xóa outliers mặc định.

Các biến đổi: signed-log1p; hour sin/cos chu kỳ 24, weekday chu kỳ 7; amount/(abs(balance)+1), log-amount minus log-balance; interaction hour×channel, foreign×IP-mismatch, auth×device. Các ratio là proxy thử nghiệm, không gán ý nghĩa nhân quả. Không gọi distance-from-home/hours-since-last-transaction là vận tốc di chuyển thật.

### D — digits/value/frequency

Sáu cột amount, hours_since_last_txn, distance_from_home_km, account_balance, velocity_score, merchant_risk_score: sign, integer magnitude, decimal digits, length-aware leading digits, suffix, exact value. Kiểm precision thật trước; không round mọi giá trị về hai chữ số chỉ vì canonical pilot có hai số lẻ. Raw exact-string key và numeric canonical key là hai ablation khác nhau.

Frequency/count: training-only là control; train+test label-free là ablation có tên, không âm thầm đổi convention. Rare pooling threshold fit theo training counts, grid 20/100/500; unknown về parent/prior. Ngưỡng support không lấy từ fraud labels holdout.

### H — target statistics với shrinkage phân cấp

Parent chain định trước: exact value → (column, cents, magnitude) → (column, cents) → compatible numeric-family cents → training prior. Không trộn units của mọi numeric cột thành một family tùy ý. Child estimate = `(positive_sum + alpha * parent_rate)/(count + alpha)`; thêm support/reliability, posterior-logit và parent–child difference.

Tất cả parent và global prior đều fit trong training side, loại held-out row/group ở mọi cột pooled. Pooled counts chứa đóng góp lặp cùng row không được gọi là independent sample size; ghi row/group support riêng. Không quảng cáo một analytic posterior variance nếu giả định độc lập không đúng.

Controls bắt buộc: V6.2 fixed/global shrinkage; hierarchical; fixed vs sample-size-scaled alpha; 2 encoding seeds. Alpha 5/50/200 ở main keys; parent strength 200/2000, mở theo từng nhóm, không Cartesian product tất cả. Features/interactions mới phải thắng nhóm control trước khi tăng số seeds.

### S — sparse additive geometry, độc lập với TE

Rare-pooled OneHotEncoder cho categoricals và digit categories; cubic B-splines cho raw/signed-log numeric, quantile knots 8/16/32, knots fit training-only, sparse CSR. Hour/weekday có periodic basis với endpoints khóa rõ. Logistic ridge và elastic-net nhẹ; **không bắt view này phải dùng TE**. Mục đích là tín hiệu smooth/global khác threshold splits, không thêm tên một estimator trên cùng encoded matrix.

## 4. Library models và fine-tuning

Fine-tuning ở đây là tìm feature view, regularization, depth/leaves, learning rate, rounds và sampling policy, sau đó xác nhận và full refit. Không có pretrained weights.

| ID | Recipe / vai trò | Search đã chốt | Backend / cap |
|---|---|---|---|
| M0 | GLM R+D+V6.2 TE, scratch reference | alpha 5/50/200, fixed/scaled; C-reference .03/.3/3; 2 encoding seeds | CPU; tối đa 18 cấu hình trước seed confirmation |
| M1 | Hierarchical additive GLM | H vs control; parent strength 200/2000; fixed C vs normalized lambda | CPU; 12 trials/45 phút, cache encoder |
| M2 | Sparse spline + OHE logistic | knots 8/16/32, C-ref .03/.3/3, l1_ratio 0/.1; mỗi trial chỉ đổi nhóm hữu ích | CPU; 18 trials/45 phút; không Hessian dense |
| M3 | LGB residual + standalone | leaves 4/8/16/32; lr .01–.06; min-child 100–1500; L2 1–100; path_smooth 0/10/50; extra_trees control | CPU; 48 trials/2 giờ, max 12,000 rounds, patience 300, AUC-only |
| M4 | CatBoost raw/native + digits vs encoded | depth 4–7; lr .02–.08; L2 10–100; CTR complexity 1, chỉ mở 2 nếu measured memory/time hợp lý | GPU 1 nếu probe pass; 32 trials/2 giờ, max 12,000, patience 300, AUC |
| M5 | XGB BCE, raw/encoded residual | depth 2–5; lr .015–.07; min_child_weight 20–300; L2 3–100; cols .6–1; subsample .7–1 | GPU 0 nếu probe pass; 32 trials; max 12,000, patience 300, AUC |
| M6 | XGB pairwise ranking — mandatory bounded pilot | rank:pairwise, mean pair sampling, pairs/sample 1/4/8; depth 2–4, matched view M5 | Cùng GPU 0, 12 trials; M5+M6 chung cap 2 giờ |
| M7 | EBM raw/digit additive + selected pairs | mains, rồi top 8/16 supported pairs tìm trong train; max_leaves 2/3; bags 4 pilot/8 final; init-score control | CPU; 4 trials/45 phút; chỉ full nếu marginal gain |

Các cap là maximum, không cam kết mọi trial hoàn tất. CPU jobs chia sẻ global CPU cap; không chạy mọi n_jobs=-1 đồng thời. M0 là reference bắt buộc; tối đa **3 recipes mới** đi confirmation/full stack. Model solo yếu vẫn được xét nếu tăng blend trên INNER; model correlation thấp không tự được giữ.

### Kỹ thuật mới 1 — regularization nhất quán theo sample size

Giữ nguyên C=.3 là legacy control. Với nhánh mới, tune lambda của **mean weighted loss**. Trong sklearn Newton/LBFGS source đã kiểm, lambda = `1/(C * sum(sample_weight))`; giữ lambda thì `C_new = C_ref * SW_ref / SW_new`. Ví dụ không weights: .3 ở FIT → .18 khi full 699,960 rows. Đây là chuyển đổi objective chính xác trong điều kiện đó, **chưa chứng minh tăng AUC**. Test duplicate-row invariance và convergence; không suy rộng công thức này sang mọi booster/solver/version mà chưa kiểm.

### Kỹ thuật mới 2 — pairwise ranking

XGBoost có RankNet pairwise logistic objective và mean pair sampling [nguồn LTR](https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html). Áp dụng fraud là **giả thuyết của nhóm**: một global query trong mỗi training partition, valid là một global query riêng. Không tạo customer/query groups giả hoặc tối ưu NDCG@k rồi gọi là global AUC. Metric AUC kiểm lại bằng sklearn trên toàn held-out rows. Không dùng row-class sample_weight như query weight; thử ranking all-data không reweight trước.

Probe query size/memory trên 100k, rồi đầy đủ INNER; nếu unsupported/OOM thì ghi failure và dừng recipe, không đổi grouping lén. Raw rank scores không phải probabilities; calibration từ crossfit training scores trước probability averaging. Không bảo đảm pairwise tốt hơn BCE.

### Imbalance controls, không tích chéo mọi model

LGB cố định một view/params: weight=1/2/5; giữ negatives q=1/.5/.25, 3 bags, toàn positive; q=.25 có/không IPW. Hard negatives dùng teacher OOF train-only, top 10% + random coverage, IPW theo xác suất biết trước. Validation prevalence tự nhiên. So same-row-budget random control trước khi gọi hard mining thắng. Không mining từ lỗi SELECT/AUDIT.

Residual teacher: encoder và GLM đều crossfit, chỉ gọi OOF **conditional on frozen recipe**. In-sample margin là control hợp lệ có tên, không gọi nhầm OOF. LGB/Cat/XGB cộng margin đúng API; test perturb +1. Không 50:50 mặc định; SMOTE/focal/pseudo-label/anomaly pretraining không vào LONG main.

## 5. HPO, confirmation và inference policy

HPO rộng ở FIT dùng INNER, fixed default trial, log AUC/AP/logloss/Brier, 2-seed confirmation cho top configs. Không prune cấu hình chỉ vì 50–100 trees đầu yếu: learning rate thấp được warmup tối thiểu 300 rounds trước pruning; early stopping vẫn giữ best từ đầu. Native Cat 120-round pilot chưa chứng minh giới hạn cuối của họ đó.

Screen score gồm solo và best fixed GLM blend; HPO vẫn báo riêng solo objective và blend probes để không ngụy tạo independent gain. Sau khi freeze library, outer confirmation không warm-start bằng params đã chọn nhờ outer-valid; dùng fixed defaults + search cục bộ trong outer-train.

Refit rounds lấy policy median best inner iterations, có learning-curve control 50%/80%/100% FIT; không nhân rounds tùy ý theo tỉ lệ rows. So **fold-model average**, **full refit**, và fixed 50:50 combination trên prediction SELECT được tạo từ FIT-only training. Mỗi view phải giữ preprocessing/margin convention tương ứng. Chọn inference policy bên trong SELECT wrapper CV, freeze rồi mới final full-train. Không đổi từ fold-average validation sang full-refit test mà không ghi ablation.

GPU allocation: XGB GPU0, Cat GPU1, mỗi process dùng một card; không coi 2×T4 là một card 32 GB. CPU xử lý GLM/sparse/TE/shallow LGB theo RAM/thread cap. Check actual driver, package version và one-fit probe; không pip upgrade latest trong run. [Cat FAQ](https://catboost.ai/docs/en/concepts/faq) ghi GPU training không bitwise deterministic: cached artifact phải giữ hash, fresh retrain không cam kết bitwise bằng nhau.

## 6. Ensemble đã chốt

### Tầng 1: train stack từ FIT crossfit

Library gọn M0 + tối đa 3 recipes, mỗi stream có lineage/seed/view/rounds. Không đưa 144 streams V4 vào làm hàng trăm chiều. Meta family chọn trong FIT-only pipeline; test chính là 3 outer pipeline folds, không phải chỉ chia lại bank có base models đã thấy outer-valid labels.

Menu: equal probability/logit/rank mean; convex AUC weights; **bagged greedy selection** (20 group-aware subsamples × tối đa 25 steps, replacement); ridge logistic (C .001/.01/.1/1); anchor-residual correction (ridge .001/.01/.1). Crossfit Platt calibration là lựa chọn cho scale/blend, không được gọi là tăng solo AUC. Rank CDF, scaler, tail thresholds fit training side.

**Nhánh đặc biệt có trần: pairwise convex meta.** Tối ưu logistic loss trên sampled positive–negative score differences, simplex weights và L2 shrinkage; 200k pairs pilot/2M confirmation, uniform pairs, chunked gradient; không tạo toàn bộ hàng tỷ pairs. Temperature .5/1/2 và ridge .001/.01/.1 chọn trong meta-train. Đây là đề xuất của nhóm từ pairwise surrogate, không phải giải pháp đã thắng S6E11. Có finite-difference gradient check và control simplex AUC/BCE trên cùng bank. Hard-pair weighting chỉ là diagnostic; không đổi objective âm thầm.

### Tầng 2: wrapper giữa pipeline mới và historical V4

V4 `a0.5|logistic_rank` giữ riêng, đúng SELECT/AUDIT roles. Pipeline mới fit hoàn toàn FIT, tạo các stream SELECT hợp lệ. 5 outer meta folds SELECT, 3 inner chọn family/weight/calibration/inference policy. **Anchor floor {0,.25,.5,.75}**, chọn inner-only; không mặc định khóa V4 ≥50% như V6.2. Candidate mạnh có thể được 100% weight.

Gate giữ nguyên: outer meta delta ≥.00015, CI90 lower >0, ≥4/5 fold tăng; báo CI95, group bootstrap, AP/slices và historical reuse caveat. Gate không đủ thì main vẫn anchor. Không dùng AUDIT hoặc public để tìm weight. Không sweep hàng nghìn weight rồi báo best in-sample AUC.

Đo marginal value bằng paired deltas, leave-one-model-out trong outer wrapper training/evaluation, wrong positive–negative pair repair/break trên fixed uniform pair sample, seed stability và runtime. Correlation chỉ là mô tả. Giữ cả failures; bỏ redundant exact predictions.

## 7. Full training từ raw đến submission

Sau freeze: replay training procedure trên toàn 699,960 rows, cùng library/HPO budget policy/inference policy; tạo base crossfit bank để train final stack, rồi refit **mỗi base được giữ trên toàn train**. Hai model seeds là đích LONG; số seeds/recipes phải khóa trước confirmation theo benchmark, không giảm âm thầm ở fold cuối. Encode/count/scale/teacher/calibration tương ứng stage; không tái sử dụng FIT-only transformer như thể đã full refit.

Full-data training crossfit bank phục vụ fit meta; không báo score đó như fresh nested validation. HPO trong full train theo policy đã khóa, không dùng test labels hoặc LB. Nếu chọn fold-average, vẫn xuất full-refit branch theo hợp đồng và giữ branch inference đã được xác nhận. Historical-anchor wrapper giữ policy từ SELECT, áp lên candidate final và V4 test đúng ID order.

Xuất main/challenger/best-single/fold-average/full-refit/anchor, manifest hash và rank fingerprint. Check CSV id/order/unique/finite/[0,1], round-trip precision và thêm ties do export; main=anchor phải báo rõ. Không auto-submit. COMPLETE chỉ khi toàn dependency của main đã hoàn tất; không lấy partial bank làm final.

## 8. Ngân sách LONG và điều kiện giảm scope

**26 giờ wall time là kế hoạch danh nghĩa**, không benchmark hoặc khẳng định quota GPU còn đủ. 30 giờ người dùng báo trước V5 phải đọc lại khi chạy. Giờ máy, số GPU và quota tiêu hao là ba số khác nhau; không tự suy ra cách Kaggle tính quota.

| Pha | Trần danh nghĩa | Backend / bàn giao |
|---|---:|---|
| Data/lineage/preflight/cache | 1.5h | CPU; schema/anchor/resource probe |
| Feature/sampler pilot, cost model | 2h | CPU + GPU probe ngắn; freeze scope khả thi |
| Broad HPO | 4h | Hai GPU độc lập + CPU queue; không cộng cap các họ thành wall time |
| Outer pipeline confirmation | 7h | 3 folds; library/seed policy đã khóa |
| FIT pipeline + SELECT wrapper | 2h | Eligible library; nested wrapper |
| Full-data crossfit, refit, inference | 5.5h | Dự trữ cứng trước broad HPO |
| Meta diagnostics/export | 1.5h | CPU, freeze/manifests |
| Dự phòng/resume | 2.5h | Không dùng cho HPO khi chưa xong final |
| **Tổng** | **26h** | Có thể nhiều phiên, session budget 10h |

Ít nhất 8 giờ (full + dự phòng) không được broad search sử dụng. Cost model phải gồm HPO, inner/outer crossfit, genuine teacher folds, seed/bags và final refits — không chỉ thời gian một model. Với M0+3 recipes, 3 outer × (3 inner +1 outer-refit) ×4 streams ×2 seeds có thể tới **96 base fits**, chưa kể teacher/HPO. Đếm training tasks thật trước khi launch.

Nếu dự đoán không đủ: khóa **M0+2 recipes, 1 seed** trước confirmation, giảm optional M7/M6 hoặc số broad trials; giữ 3 outer folds và final reserve. Preset này phải ghi tên/config riêng; không thay scope sau khi thấy outer scores. Không kéo train đến đủ 26h khi đã hết tín hiệu; có thể hoàn tất sớm với reason log.

Checkpoint giữa completed fits/trials/folds; serialize source/config/data/library hashes, train IDs, RNG/sampler state nếu có. Cat snapshot có API nhưng phải integration-test thực tế trước khi hứa resume giữa fit; CPU trial dở có thể cần chạy lại. PAUSED khi thiếu thời gian; giữ toàn output và resume cùng contract. Không gán COMPLETE cho hết timebox.

## 9. Triển khai và tiêu chí nghiệm thu

Các module mới dự kiến: precision/schema registry; feature-view registry; hierarchical encoder; sparse additive model; ranking adapter; nested pipeline runner; bagged/pairwise meta; resource scheduler. Tái dùng V6.2 loader/contract/offset tests sau khi kiểm tương thích; không làm mất bản chạy được.

Test có giá trị: precision/negative/unknown/missing; held-out label/group exclusion của mọi parent; teacher exclusion conditional recipe; normalized-lambda duplicate invariance; ranking group/AUC semantics và calibrated output; train-only mining/IPW; sparse memory/convergence; outer-valid không vào cả HPO/meta; inference policy stage parity; resume + checkpoint corruption; no-LLM static check và CSV rank roundtrip.

Bàn giao khi triển khai: notebook self-contained FULL-default, config scope/cost model, source manifest, ablation/HPO/failures, pipeline outer evidence, wrapper evidence, full-refit model manifest, run guide/ZIP, main/challenger. **Bản thiết kế hiện tại không tuyên bố các module này đã được code hoặc benchmark.** Xem [nguồn](SOURCES.md), [config thiết kế](DESIGN.json) và [prompt triển khai](IMPLEMENTATION_PROMPT.txt).
