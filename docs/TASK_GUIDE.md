# Hướng dẫn nghiên cứu và thực nghiệm

Kế hoạch kỹ thuật cho 3 người, 24–29/11/2026. Mỗi task phải có **câu hỏi → thí nghiệm → kết quả → kết luận**.
Mô tả CSV chỉ tóm tắt việc cần làm; chi tiết ở từng mục dưới.

| Hướng | Phụ trách | Task |
|---|---|---|
| Dữ liệu, feature, độ ổn định | Khúc Minh Tiến (@kmt74) | T01, T04, T07 |
| Base models, tuning, training/inference | Sơn Trần (@sontranros) | T02, T05, T08 |
| Ensemble, diversity, kết quả cuối | 24021647 Châu Nguyễn Tố Trinh (@24021647) | T03, T06, T09 |

## Đối chứng và cách ghi kết quả

V3 LightGBM public lịch sử 0.95119; tree mix V3 0.95101. Không gán các số này cho run mới.
Mọi so sánh nội bộ dùng cùng split, ID và ngân sách phù hợp. Giữ SELECT để chọn phương án, freeze trước khi xem AUDIT; AUDIT cũ đã tái sử dụng nên không phải test độc lập mới.
Một dòng experiment nên có: giả thuyết, thay đổi, recipe/model/seed/folds, AUC, AP, delta với đối chứng, runtime, quyết định giữ/loại. Ghi cả thử nghiệm không tăng.
Không đòi ensemble phải thắng; kết quả single tốt hơn cũng trả lời câu hỏi nghiên cứu.

[Lịch và mốc bàn giao](../planning/SPRINT_6_DAYS.md) · [CSV 9 task](../planning/COREACH_TASKS_6_DAYS.csv).

<a id="t01"></a>

## T01 — Tái chạy LightGBM baseline và tìm hướng cải thiện

**Phụ trách:** Khúc Minh Tiến (@kmt74). **Review kỹ thuật:** 24021647 Châu Nguyễn Tố Trinh (@24021647).

**Thời gian:** 2026-11-24 đến 2026-11-25, khoảng 6 giờ chủ động.

**Câu hỏi:** LightGBM V3 đang học tín hiệu nào, yếu ở đâu và điểm cũ có tái hiện được không?

**Đầu vào:** V3 notebook; best_parameters.json, split/fold manifests; CSV cuộc thi. Nếu mất split cũ, tạo một split chung mới và so mọi run mới trên split đó.

**Thí nghiệm:**

1. Đọc các cell cleaning, digit/value TE và LightGBM của V3; chạy riêng LightGBM với params đã lưu trên split V3. Chia sẻ split/folds trước khi B/C chạy so sánh.
2. Phân tích amount_usd, account_balance_usd, hours_since_last_txn, distance_from_home_km và các cờ fraud; kiểm imbalance, missing, duplicate và các nhóm model dự đoán sai trên SELECT. Hồ sơ cũ không có missing, nên chỉ xử lý missing nếu lần đọc hiện tại thực sự có.
3. So raw features với digit/value TE bằng cùng ngân sách. Viết 3 giả thuyết cụ thể cho vòng feature experiment, kèm lý do và cách kiểm.

**Sản phẩm kỹ thuật:** Notebook chạy LightGBM + predictions/OOF theo split + bảng raw vs digit TE + 3 giả thuyết FE.

**Kết luận cần có:** Có kết quả chạy mới và AUC/AP/runtime. Điểm 0.95119 chỉ ghi ở cột public lịch sử, không gán cho run mới. Không chạy lại full V3 gồm mọi model chỉ để lấy một baseline LGB.

**Ngân sách/thực thi:** Khoảng 6 giờ chủ động trong 2 ngày; đo 1 fold rồi ước lượng phần còn lại, ưu tiên chạy riêng LGB.

<a id="t02"></a>

## T02 — Benchmark CatBoost và XGBoost trên cùng baseline

**Phụ trách:** Sơn Trần (@sontranros). **Review kỹ thuật:** Khúc Minh Tiến (@kmt74).

**Thời gian:** 2026-11-24 đến 2026-11-25, khoảng 6 giờ chủ động.

**Câu hỏi:** Hai booster còn lại yếu vì tham số, feature representation hay không bổ sung tín hiệu cho LightGBM?

**Đầu vào:** V3 params/trainer; dataset và split chung với A; kết quả LightGBM khi A bàn giao.

**Thí nghiệm:**

1. Đọc trainer CatBoost/XGBoost V3; chạy với params/recipe baseline trên cùng folds đã chốt với A. Dùng GPU khi code thực sự hỗ trợ và ghi thiết bị.
2. Thử một đối chứng representation cho mỗi model: CatBoost categorical native + numeric raw so với recipe digit TE; XGBoost raw/encoded so với digit TE. Giữ budget và split tương đương.
3. Xuất predictions từng model; so AUC/AP, số cây, thời gian, correlation và các nhóm lỗi với LightGBM. Xác định một nguyên nhân cần tune, không kết luận từ train score.

**Sản phẩm kỹ thuật:** Bảng so 3 booster + predictions theo ID + kết luận model/recipe đáng tune.

**Kết luận cần có:** Mỗi số có config và split; biết model nào thật sự khác LightGBM, không chỉ thêm model cho đủ tên. Inner stopping không dùng outer validation labels.

**Ngân sách/thực thi:** 6 giờ chủ động trong 2 ngày. Khởi đầu 1 fold có early stopping; chỉ nâng budget sau khi đo runtime.

<a id="t03"></a>

## T03 — Phân tích vì sao ensemble V3 thua LightGBM

**Phụ trách:** 24021647 Châu Nguyễn Tố Trinh (@24021647). **Review kỹ thuật:** Khúc Minh Tiến (@kmt74).

**Thời gian:** 2026-11-24 đến 2026-11-25, khoảng 6 giờ chủ động.

**Câu hỏi:** Vì sao tree mix đạt public 0.95101 trong khi LightGBM đạt 0.95119, dù SELECT của ensemble cao hơn?

**Đầu vào:** Output V3 Mullet Ver1: OOF_FIT, SELECT/AUDIT predictions; bảng public cũ. T01/T02 bổ sung dự đoán mới khi có.

**Thí nghiệm:**

1. Đọc code ensemble và các bảng SELECT/AUDIT/correlation V3; nghiên cứu mean, logit blend, rank blend, logistic stacking và ExtraTrees stacking. Với mỗi cách, mô tả input, cách học và rủi ro overfit.
2. Dùng OOF/predictions V3 đã lưu để tái tính single best, equal mean, logit mean, logistic và ExtraTrees trên cùng SELECT; meta fit trên OOF_FIT, không fit bằng nhãn SELECT.
3. Đo correlation và residual correlation, thử bỏ từng model, xem thang xác suất/class weights và marginal gain của spline. Kết luận 2–3 giả thuyết ensemble nên kiểm tiếp.

**Sản phẩm kỹ thuật:** Notebook phân tích ensemble + bảng single/blend/stack + ablation bỏ từng model + 2–3 giả thuyết.

**Kết luận cần có:** Chỉ ra được kết quả thực nghiệm nào giải thích việc ensemble yếu. Không gọi score meta trên tập dùng fit meta là validation; CI nhỏ/chứa 0 không được coi là thắng chắc.

**Ngân sách/thực thi:** Chủ yếu phân tích predictions đã có, không cần train lại cả ba booster. Nếu artifact thiếu, hoàn thành code nghiên cứu và nhận predictions T01/T02.

<a id="t04"></a>

## T04 — Thí nghiệm feature engineering cho LightGBM

**Phụ trách:** Khúc Minh Tiến (@kmt74). **Review kỹ thuật:** Sơn Trần (@sontranros).

**Thời gian:** 2026-11-26 đến 2026-11-27, khoảng 6 giờ chủ động.

**Câu hỏi:** Nhóm feature nào thêm tín hiệu ngoài digit/value TE đã có?

**Đầu vào:** Baseline LGB T01; raw/digit TE code V3; 3 giả thuyết từ EDA.

**Thí nghiệm:**

1. So raw, domain features, digit/value TE và kết hợp từng nhóm, trên cùng folds và params LGB. Không thay feature và params đồng thời trong ablation đầu.
2. Thử lần lượt: log1p cho amount/distance/hours không âm; sin/cos time_of_day_hour và day_of_week; amount_usd / (abs(account_balance_usd) + epsilon) kèm cờ số dư âm; interaction nhỏ có lý do giữa amount, merchant_risk_score và transaction flags. Đây là giả thuyết, không mặc định feature nào sẽ tăng điểm.
3. Với digit/value TE, thử smoothing 20/50/100 hoặc bỏ key nhiễu; TE/prior phải cross-fit trong training fold. Giữ tối đa 1–2 recipe có cải thiện và ghi cả thử nghiệm không tăng.

**Sản phẩm kỹ thuật:** Ablation table: recipe, số feature, AUC/AP, delta và runtime; code feature recipe tốt nhất.

**Kết luận cần có:** Có đối chứng cùng split/budget và kết luận giữ/loại từng nhóm. Không xóa outlier hoặc SMOTE theo thói quen; không chọn recipe bằng AUDIT.

**Ngân sách/thực thi:** 6 giờ chủ động trong ngày 3–4; pilot cố định ngân sách, không quét mọi pair feature.

<a id="t05"></a>

## T05 — Tune ba booster và tạo bộ dự đoán OOF

**Phụ trách:** Sơn Trần (@sontranros). **Review kỹ thuật:** 24021647 Châu Nguyễn Tố Trinh (@24021647).

**Thời gian:** 2026-11-26 đến 2026-11-27, khoảng 6 giờ chủ động.

**Câu hỏi:** Có thể tăng chất lượng từng base model mà không làm dự đoán của chúng giống hệt nhau hơn không?

**Đầu vào:** Trainer/recipe đáng thử từ T01/T02; output FE T04 được bổ sung sau khi đo tương thích.

**Thí nghiệm:**

1. Search riêng ba booster quanh recipe/params baseline: depth/leaves, learning rate, regularization, sampling và class weight. Giữ cùng tuning folds; thử một đối chứng positive_weight=1 với cấu hình đang dùng.
2. Đặt khoảng 8–12 trials/booster hoặc timeout đo được; dùng early stopping/pruning khi tích hợp đúng. Ghi số COMPLETE trials, không báo trần trial là số đã chạy.
3. Khóa recipe/config tốt nhất rồi tạo OOF_FIT và SELECT predictions theo ID. Inner stopping chọn rounds, outer validation tạo OOF. Nếu chuyển sang recipe FE mới từ T04, đo lại cặp recipe+params trước khi nhận candidate.

**Sản phẩm kỹ thuật:** Best params/studies + OOF_FIT/SELECT predictions của 3 booster + AUC/AP/runtime và correlation.

**Kết luận cần có:** OOF đầy đủ, mỗi row do model không học nhãn row đó dự đoán; cùng ID/folds với bộ ensemble. Có ít nhất một so sánh tuned vs baseline.

**Ngân sách/thực thi:** 6 giờ chủ động, chạy máy nền. Đo quota/runtime trước; search hẹp để còn thời gian OOF và final training.

<a id="t06"></a>

## T06 — Thử weighted blending và OOF stacking

**Phụ trách:** 24021647 Châu Nguyễn Tố Trinh (@24021647). **Review kỹ thuật:** Khúc Minh Tiến (@kmt74).

**Thời gian:** 2026-11-26 đến 2026-11-27, khoảng 6 giờ chủ động.

**Câu hỏi:** Lợi ích ensemble đến từ weights, meta model hay từ một model có tín hiệu khác?

**Đầu vào:** Phân tích T03 và predictions V3 để nghiên cứu trước; prediction bank mới T05 để chốt cuối ngày 4. T05 phải hoàn tất trước bước shortlist cuối của T06.

**Thí nghiệm:**

1. Triển khai equal mean, logit mean và constrained blend với weights không âm, tổng 1; đăng ký tối đa khoảng 20 bộ weights. Với rank blend, định nghĩa mapping từ OOF và áp nhất quán cho SELECT/test.
2. Thử logistic stack với C=0.01/0.1/1 và 2 cấu hình ExtraTrees nông, leaf lớn. Fit trên OOF_FIT, so trên SELECT chưa dùng để fit meta. Không mặc định cây meta phức tạp sẽ thắng.
3. Đánh giá marginal gain khi thêm/bỏ từng base model. Thử predictions GLM/spline đã có từ V3/V4; chỉ train thêm một GLM hoặc residual MLP nhỏ nếu T03 cho thấy cần diversity và quota cho phép. Dùng OOF mới T05 để xác nhận lại các kết luận trước khi shortlist.

**Sản phẩm kỹ thuật:** Bảng phương pháp ensemble + weights/meta params + ablation từng thành phần + top 1–2 challenger.

**Kết luận cần có:** Bảng gồm best single cùng split. Candidate thiếu OOF/leakage bị loại; không học và chấm meta trên cùng target rows. MLP/V4 FULL không là điều kiện hoàn thành.

**Ngân sách/thực thi:** 6 giờ chủ động; chủ yếu CPU trên prediction bank. Code có thể thử trước bằng V3, sau đó áp predictions T05 bàn giao cuối ngày 4.

<a id="t07"></a>

## T07 — Kiểm chứng cải thiện và độ ổn định

**Phụ trách:** Khúc Minh Tiến (@kmt74). **Review kỹ thuật:** 24021647 Châu Nguyễn Tố Trinh (@24021647).

**Thời gian:** 2026-11-28 đến 2026-11-28, khoảng 6 giờ chủ động.

**Câu hỏi:** Gain quan sát được có đủ ổn định để thay LightGBM baseline hay chỉ là nhiễu chọn mô hình?

**Đầu vào:** FE/T05 model results/T06 ensemble shortlist; same-ID predictions và split chung.

**Thí nghiệm:**

1. Trước AUDIT, so top 1–2 candidate với best single trên SELECT: delta AUC, AP, fold variation và paired bootstrap theo cùng rows/groups.
2. Thử thêm một seed hoặc một lần lặp validation cho shortlist nếu budget cho phép; đổi split thì chạy cả đối chứng và challenger, không so với score trên split cũ.
3. Freeze feature/model/ensemble training policy rồi mở AUDIT để kiểm tra. Không tune lại weights bằng AUDIT. Giao B/C cấu hình cuối và phương án anchor dự phòng trước 16:00 ngày 28/11.

**Sản phẩm kỹ thuật:** Bảng robustness + paired delta/CI + quyết định giữ single hay ensemble + cấu hình final.

**Kết luận cần có:** Nêu rõ gain ổn định hay chưa đủ bằng chứng; reused AUDIT vẫn là kiểm tra nội bộ. Không ép ensemble thắng để có cải tiến.

**Ngân sách/thực thi:** 6 giờ chủ động ngày 5, ưu tiên kiểm shortlist; không lặp lại full search. Giao config trước 16:00.

<a id="t08"></a>

## T08 — Train model cuối và so CV average với full refit

**Phụ trách:** Sơn Trần (@sontranros). **Review kỹ thuật:** Khúc Minh Tiến (@kmt74).

**Thời gian:** 2026-11-28 đến 2026-11-29, khoảng 6 giờ chủ động.

**Câu hỏi:** Cấu hình cuối có tái chạy được từ raw input và tạo dự đoán test hoàn chỉnh không?

**Đầu vào:** Config final T07; toàn train/test; feature/trainer của T04/T05. T07 bàn giao chiều 28/11, B chạy nền để có output ngày 6.

**Thí nghiệm:**

1. Từ raw CSV và config T07, chạy feature + train các base model được giữ, tạo final OOF trên toàn train và test predictions. Lưu learning curves/model khi cần inference lại.
2. Dùng policy CV average/full refit đã được so trên development và freeze ở T07; nếu chưa có so sánh thì giữ CV average làm chính, full refit chỉ là candidate đăng ký trước, không tự chọn bằng test/public.
3. So sanity distributions/coverage giữa final predictions và development; đo tổng runtime. Bàn giao final OOF và test predictions cho C trước 14:00 ngày 29/11.

**Sản phẩm kỹ thuật:** Final OOF + test predictions từng model + config/params + notebook hoặc script train/inference.

**Kết luận cần có:** Đủ model/fold/ID, không partial outputs. Biết mỗi file được tạo từ model/policy nào; không gọi file V3 cũ là kết quả retrain mới.

**Ngân sách/thực thi:** 6 giờ chủ động trải 28–29/11; có thể train nền/qua đêm. Cấu hình T07 được nhận chiều ngày 5; dự trù runtime từ các run trước.

<a id="t09"></a>

## T09 — Ghép ensemble cuối và đối chiếu kết quả Kaggle

**Phụ trách:** 24021647 Châu Nguyễn Tố Trinh (@24021647). **Review kỹ thuật:** Sơn Trần (@sontranros).

**Thời gian:** 2026-11-29 đến 2026-11-29, khoảng 6 giờ chủ động.

**Câu hỏi:** Phương án đã chọn có tạo đúng submission và cải thiện thực tế so với anchor không?

**Đầu vào:** Final OOF/test predictions T08, policy T07, sample_submission. A thao tác submit; C chịu trách nhiệm file ensemble và phân tích kết quả.

**Thí nghiệm:**

1. Áp policy T07: blend giữ fixed weights; stacking refit meta trên final OOF với loại model/hyperparameters đã freeze. Không train meta bằng in-sample base predictions.
2. Xuất anchor và challenger; so range/quantile/correlation, kiểm ID/order theo sample, số dòng và probabilities finite [0,1]. Giao A nộp trước 20:00 ngày 29/11; ghi public score thật của file đã nộp.
3. Đối chiếu SELECT/AUDIT/public và giải thích nếu không đồng pha; tóm tắt experiment nào có ích/không có ích trong một trang kết quả và notebook cuối.

**Sản phẩm kỹ thuật:** Submission anchor/challenger + notebook ensemble/inference + bảng kết quả thực nghiệm/public thật.

**Kết luận cần có:** CSV từ policy đã chốt, truy vết tới final OOF/models. Public không tăng vẫn là kết quả hợp lệ; không xoay weights theo public. Không yêu cầu slide/demo hay họp nghiệm thu riêng.

**Ngân sách/thực thi:** 6 giờ chủ động ngày 6. Chuẩn bị code từ T06; nhận model output trước 14:00, giao CSV trước 19:00 cho A.

## Tài liệu cần đọc khi làm thí nghiệm

- **T01/T04:** [TargetEncoder và cross-fitting](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html). Training encoding phải loại nhãn của chính row/group đang được mã hóa; API mới trong docs có thể khác sklearn 1.6.1 của run baseline, nên kiểm version khi áp dụng.
- **T02/T05:** [CatBoost parameters](https://catboost.ai/docs/en/references/training-parameters/), [XGBoost parameters](https://xgboost.readthedocs.io/en/stable/parameter.html), [LightGBM parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html).
- **T05:** [Optuna sampling/pruning](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/003_efficient_optimization_algorithms.html). Pruning chỉ có tác dụng nếu loop/callback thực sự báo intermediate result.
- **T03/T06:** [StackingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html). Tài liệu cảnh báo overfit nếu meta học từ predictions của base model đã fit chính các row đó. Pipeline này dùng OOF_FIT để fit meta, SELECT để so sánh.
- **Nguồn competition để khảo sát:** các notebook công khai đã ghi trong reports/history/NGUON_NGHIEN_CUU_V3.json và NGUON_NGHIEN_CUU_V4.json. Đọc code/validation/cost, không coi title/LB claim là bằng chứng tự tái lập được.

Một ghi chú thí nghiệm một trang cùng notebook/bảng metric là đủ cho từng task. Không cần viết báo cáo quản trị hoặc lặp lại toàn bộ pipeline trong mô tả Coreach.
