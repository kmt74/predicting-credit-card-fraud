# Khảo sát kỹ thuật mới và thực nghiệm

> Snapshot phân công sprint ban đầu; không phải live run/Coreach status. Không tự đổi Todo thành Done trong đợt dọn tài liệu. [Catalog repo:](EXPERIMENT_INDEX.md)

Sprint 24–29/11/2026 có 3 hướng khám phá ngoài V3/V4 và 9 task thực nghiệm/tích hợp.
Mỗi người có **4 giờ khảo sát + POC**, **14 giờ thực nghiệm**, tổng 18 giờ chủ động. T04/T05/T06 mỗi task 6 giờ; các task còn lại 4 giờ.

## Khảo sát phải dẫn tới một thử nghiệm mới

Mỗi R task khảo sát ít nhất 3 kỹ thuật, chọn ít nhất một cách chưa có trong baseline/V4, viết POC và so với đối chứng. Không chỉ debug phần mình đang làm.
Nếu hướng mới không tăng điểm hoặc không phù hợp compute, ghi bằng chứng để loại; không bắt buộc nhét model mới vào final.
Reviewer khác owner phải đọc nguồn và đánh giá khả năng áp dụng; kiến thức mới được chia sẻ cho cả nhóm.

| Nhánh khảo sát | Owner | Kết quả đi vào |
|---|---|---|
| R01: feature/encoding/selection mới | Khúc Minh Tiến (@kmt74) | T04 ablation |
| R02: model ngoài ba booster | Sơn Trần (@sontranros) | T05 OOF bank, T06 diversity |
| R03: thuật toán ensemble khác | 24021647 Châu Nguyễn Tố Trinh (@24021647) | T06 so phương pháp |

Baseline public lịch sử: LightGBM V3 0.95119, ensemble V3 0.95101. Dùng cùng split/ID để so run mới; freeze trước AUDIT. Các kỹ thuật mới dưới đây là ứng viên nghiên cứu, chưa được triển khai/đo trong lần sửa kế hoạch này.

[Lịch 6 ngày](../planning/SPRINT_6_DAYS.md) · [CSV mô tả ngắn](../planning/COREACH_TASKS_6_DAYS.csv).

<a id="r01"></a>

## R01 — Khảo sát kỹ thuật feature/encoding ngoài baseline

**Owner:** Khúc Minh Tiến (@kmt74). **Review:** Sơn Trần (@sontranros).

**Ngày:** 2026-11-24 → 2026-11-25. **Công sức:** 4 giờ chủ động.

**Câu hỏi:** Có cách biểu diễn hoặc chọn feature nào khác recipe V3/V4 có thể tạo thêm tín hiệu?

**Đầu vào:** Dataset/split chung, danh sách feature/encoding V3/V4 để phân biệt phần đã có. Nguồn gợi ý chỉ là điểm bắt đầu; tự tìm thêm ít nhất một nguồn phù hợp.

**Thực hiện:**

1. Tìm paper/tài liệu chính thức và notebook công khai; khảo sát ít nhất 3 hướng: quantile binning/bin encoding, encoding tương tác hoặc phân cấp có ý nghĩa, và feature selection theo permutation/nhóm tương tác. Có thể thay bằng kỹ thuật khác có nguồn đáng tin.
2. Lập bảng: cơ chế, baseline/V4 đã có chưa, khi nào phù hợp, leakage risk, chi phí và cách kiểm. Count encoding hay một phép transform đã có trong V3/V4 phải ghi là đã có, không tính làm kỹ thuật mới.
3. Chọn ít nhất một kỹ thuật chưa triển khai, viết POC nhỏ và so với LGB đối chứng trên cùng subset/folds/budget. Quantile transform cho model tuyến tính/MLP cần so đúng họ model; không mặc định biến đổi đơn điệu sẽ giúp cây.
4. Giao A/T04 một đề xuất có code/nguồn/metric và lý do nên mở rộng hoặc loại. Người review B phải đọc nguồn và nhận xét khả năng dùng cùng các model khác.

**Sản phẩm:** Bảng ít nhất 3 kỹ thuật + link nguồn + 1 POC có đối chứng + đề xuất đưa vào T04.

**Xong khi:** Có ít nhất một kỹ thuật khác code baseline/V4, nguồn đọc được và kết quả chạy thử thật. Chỉ đọc lại notebook cũ hoặc liệt kê tên phương pháp không đủ hoàn thành.

**Ngân sách:** 4 giờ: khoảng 2 giờ đọc/chọn và 2 giờ code/đo; POC máy dự kiến <=1 giờ. Nếu kỹ thuật đầu không chạy được, ghi lỗi và thử một candidate nhẹ khác.

**Nguồn để bắt đầu đọc:**

- [Count encoding: tài liệu tham chiếu để kiểm phần đã có](https://contrib.scikit-learn.org/category_encoders/_modules/category_encoders/count.html)
- [Target encoding có hierarchy](https://contrib.scikit-learn.org/category_encoders/targetencoder.html)
- [QuantileTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.QuantileTransformer.html)
- [Discretization/bins](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_discretization.html)

<a id="r02"></a>

## R02 — Khảo sát và thử model ngoài CatBoost/XGBoost/LightGBM

**Owner:** Sơn Trần (@sontranros). **Review:** 24021647 Châu Nguyễn Tố Trinh (@24021647).

**Ngày:** 2026-11-24 → 2026-11-26. **Công sức:** 4 giờ chủ động.

**Câu hỏi:** Họ model nào có inductive bias khác ba booster và có thể bổ sung tín hiệu cho ensemble?

**Đầu vào:** Dataset/split chung và booster baseline để làm đối chứng. Có thể đọc/code từ ngày 1; bàn giao kết quả POC trước 18:00 ngày 26/11.

**Thực hiện:**

1. Đọc ít nhất 3 hướng ngoài GBDT: RealMLP qua pytabkit, Explainable Boosting Machine, và TabPFN/tabular foundation model. So cơ chế/preprocessing, khả năng xử lý imbalance, runtime/RAM/GPU, phụ thuộc và cách suy luận.
2. Phân biệt RealMLP với residual MLP tự viết của V4. Kiểm giới hạn sample/features/weights và version thực tế của TabPFN trước khi chọn POC; không mặc định fit ngay toàn bộ gần 700k dòng.
3. Chọn ít nhất một họ chưa triển khai trong V3/V4, chạy POC trên một subset FIT 50–100k hoặc cỡ phù hợp quota; booster đối chứng phải train cùng subset và đánh giá cùng validation. Ghi AUC/AP/runtime, prediction correlation và marginal blend thử.
4. Chốt model đáng đưa vào OOF bank T05 hoặc loại bằng bằng chứng. Reviewer C kiểm giá trị bổ sung cho ensemble thay vì chỉ nhìn AUC đơn.

**Sản phẩm:** Bảng 3 họ model có nguồn + notebook POC một model mới + benchmark/marginal gain + quyết định đưa T05.

**Xong khi:** Có run thật ngoài ba booster, không chỉ đổi params một booster hoặc gọi residual MLP V4 là RealMLP. POC subset không được so trực tiếp với full-data baseline; chưa đủ OOF không trộn vào final.

**Ngân sách:** 4 giờ chủ động; POC tối đa khoảng 1 giờ máy trước khi quyết định nâng budget. Chỉ cần một model được thử, không buộc train cả ba họ.

**Nguồn để bắt đầu đọc:**

- [RealMLP: paper](https://arxiv.org/abs/2407.04491)
- [pytabkit: code của tác giả](https://github.com/dholzmueller/pytabkit)
- [EBM: tài liệu chính thức](https://interpret.ml/docs/python/api/ExplainableBoostingClassifier.html)
- [TabPFN: repository chính thức](https://github.com/PriorLabs/TabPFN)

<a id="r03"></a>

## R03 — Khảo sát thuật toán ensemble ngoài blend/stack hiện có

**Owner:** 24021647 Châu Nguyễn Tố Trinh (@24021647). **Review:** Khúc Minh Tiến (@kmt74).

**Ngày:** 2026-11-24 → 2026-11-26. **Công sức:** 4 giờ chủ động.

**Câu hỏi:** Có thuật toán chọn/kết hợp model nào khác bộ weights và logistic/ExtraTrees hiện tại?

**Đầu vào:** V4 output/prediction bank khi có và kết luận T03; V3 là đối chiếu lịch sử. Đọc phương pháp/code có thể bắt đầu trước khi raw V4 artifacts sẵn sàng.

**Thực hiện:**

1. Đọc ít nhất 3 hướng: greedy ensemble selection có replacement (Caruana), multi-level/cross-fitted stacking, dynamic ensemble selection. Nêu khác biệt với mean/logit/rank blend và one-level stack hiện có.
2. So yêu cầu prediction bank, cách chia dữ liệu, nguy cơ leakage/overfit và chi phí. Với dynamic selection, xem cần DSEL riêng và liệu lớp fraud hiếm có đủ mẫu để ước lượng competence theo vùng không.
3. Chọn một phương pháp chưa có trong V3/V4 (ưu tiên greedy selection nếu phù hợp), triển khai POC trên OOF/predictions đã có. Tối ưu số vòng/weights trong OOF_FIT bằng chia nội bộ, rồi dùng SELECT xác nhận; không chọn và báo thắng trên chính tập tối ưu.
4. Giao code và bảng so best single, ensemble cũ, phương pháp mới cho T06. Reviewer A kiểm protocol và cho biết khi nào phương pháp không đáng dùng.

**Sản phẩm:** Bảng 3 hướng có nguồn + POC 1 thuật toán ensemble mới + so sánh có đối chứng + đề xuất T06.

**Xong khi:** Có đọc paper/docs ngoài baseline và code thử thật. Chỉ đổi weights mean blend, sửa bug stack cũ hoặc tăng cây ExtraTrees không tính là phương pháp mới.

**Ngân sách:** 4 giờ chủ động, tận dụng prediction bank V3; không bắt buộc train base model mới. POC không thắng vẫn hoàn thành nếu protocol đúng và có kết luận.

**Nguồn để bắt đầu đọc:**

- [Caruana: Ensemble Selection from Libraries of Models](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf)
- [AMLTK: triển khai weighted ensemble Caruana](https://automl.github.io/amltk/1.6.0/api/amltk/ensembling/weighted_ensemble_caruana/)
- [AutoGluon: tabular stacking/bagging](https://auto.gluon.ai/stable/tutorials/tabular/tabular-essentials.html)
- [DESlib: dynamic ensemble selection](https://deslib.readthedocs.io/en/latest/api.html)

<a id="t01"></a>

## T01 — Tái chạy LightGBM baseline và phân tích dữ liệu

**Owner:** Khúc Minh Tiến (@kmt74). **Review:** 24021647 Châu Nguyễn Tố Trinh (@24021647).

**Ngày:** 2026-11-24 → 2026-11-25. **Công sức:** 4 giờ chủ động.

**Câu hỏi:** LightGBM V3 đang học tín hiệu nào, yếu ở đâu và điểm cũ có tái hiện được không?

**Đầu vào:** V3 notebook; best_parameters.json, split/fold manifests; CSV cuộc thi. Nếu mất split cũ, tạo một split chung mới và so mọi run mới trên split đó.

**Thực hiện:**

1. Đọc cleaning, digit/value TE và LightGBM V3; chạy riêng LightGBM với params cũ trên split chung. Chia sẻ split/folds trước khi nhóm chạy so sánh.
2. Kiểm nhanh imbalance/missing/duplicate và lỗi SELECT theo amount, balance, distance, transaction flags; lưu predictions, AUC/AP/runtime.
3. Xác định đối chứng và điểm yếu cần giải quyết. Việc tìm kỹ thuật ngoài baseline thuộc R01, không tính việc đọc code V3 là kết quả khảo sát mới.

**Sản phẩm:** Run baseline LightGBM + predictions/metrics + nhận xét dữ liệu/lỗi chính.

**Xong khi:** Có kết quả chạy mới và AUC/AP/runtime. Điểm 0.95119 chỉ ghi ở cột public lịch sử, không gán cho run mới. Không chạy lại full V3 gồm mọi model chỉ để lấy một baseline LGB.

**Ngân sách:** Khoảng 4 giờ chủ động trong 2 ngày; đo 1 fold rồi ước lượng phần còn lại, ưu tiên chạy riêng LGB.

<a id="t02"></a>

## T02 — Benchmark CatBoost và XGBoost trên cùng baseline

**Owner:** Sơn Trần (@sontranros). **Review:** Khúc Minh Tiến (@kmt74).

**Ngày:** 2026-11-24 → 2026-11-25. **Công sức:** 4 giờ chủ động.

**Câu hỏi:** Hai booster còn lại yếu vì tham số, feature representation hay không bổ sung tín hiệu cho LightGBM?

**Đầu vào:** V3 params/trainer; dataset và split chung với A; kết quả LightGBM khi A bàn giao.

**Thực hiện:**

1. Đọc trainer CatBoost/XGBoost V3; chạy với params/recipe baseline trên cùng folds đã chốt với A. Dùng GPU khi code thực sự hỗ trợ và ghi thiết bị.
2. Ưu tiên tái chạy params/recipe baseline của hai model trên cùng split; đối chứng representation nhỏ chỉ thực hiện khi còn thời gian. Nghiên cứu model ngoài booster thuộc R02.
3. Xuất predictions từng model; so AUC/AP, số cây, thời gian, correlation và các nhóm lỗi với LightGBM. Xác định một nguyên nhân cần tune, không kết luận từ train score.

**Sản phẩm:** Bảng so 3 booster + predictions theo ID + kết luận model/recipe đáng tune.

**Xong khi:** Mỗi số có config và split; biết model nào thật sự khác LightGBM, không chỉ thêm model cho đủ tên. Inner stopping không dùng outer validation labels.

**Ngân sách:** 4 giờ chủ động trong 2 ngày. Khởi đầu 1 fold có early stopping; chỉ nâng budget sau khi đo runtime.

<a id="t03"></a>

## T03 — Phân tích ensemble từ V4 output

**Owner:** 24021647 Châu Nguyễn Tố Trinh (@24021647). **Review:** Khúc Minh Tiến (@kmt74).

**Ngày:** 2026-11-24 → 2026-11-25. **Công sức:** 4 giờ chủ động.

**Câu hỏi:** Ensemble V4 được chọn trên SELECT cải thiện bao nhiêu so với single V4 và recipe logistic-rank dùng làm public counterpart; mức tăng có ổn định trên AUDIT không?

**Đầu vào:** V4 run COMPLETE: `oof_fit_v4.csv`, `select_predictions.csv`, `audit_predictions.csv`, `frozen_selection.json`, metrics/correlation tables. Public score chỉ được gắn với đúng file submission đã submit; không gán điểm `submission_logistic_rank.csv` cho `a1.0|logistic_logit`.

**Thực hiện:**

1. Đọc frozen selection và so candidate V4 đã chọn với V4 singles, `a0.5|logistic_rank` và anchor ghi trong V4 run; nêu rõ mỗi so sánh dùng anchor nào.
2. So sánh SELECT/AUDIT AUC/AP từ cùng V4 output. Phân biệt lựa chọn candidate trên SELECT, AUDIT nội bộ đã dùng trong development và public score; không xem chênh lệch nhỏ là bằng chứng thắng chắc.
3. Phân tích tương quan V4, equal/logit/rank controls và drop-one trên prediction output nếu artifact đầy đủ. Meta control mới chỉ được fit bằng FIT OOF; không dùng SELECT/AUDIT labels để fit.

**Sản phẩm:** Báo cáo T03 V4 + notebook nhận V4 COMPLETE output + bảng single/blend/stack, correlation/drop-one và 2–3 giả thuyết có giới hạn rõ.

**Xong khi:** Trả lời được mức gain nội bộ V4 so với single và public-counterpart recipe mà không trộn lẫn candidate/submission. Ghi rõ bootstrap có điều kiện và reused AUDIT; không gọi score meta trên tập fit meta là validation.

**Ngân sách:** Chủ yếu phân tích V4 predictions đã có, không train lại base models. Nếu raw output chưa có trong repo, dùng metrics/correlation V4 đã lưu cho kết luận có nguồn và để notebook sẵn sàng chạy khi gắn V4 output; không tuyên bố đã tái chạy raw predictions.

<a id="t04"></a>

## T04 — Thí nghiệm feature engineering cho LightGBM

**Owner:** Khúc Minh Tiến (@kmt74). **Review:** Sơn Trần (@sontranros).

**Ngày:** 2026-11-26 → 2026-11-27. **Công sức:** 6 giờ chủ động.

**Câu hỏi:** Nhóm feature nào thêm tín hiệu ngoài digit/value TE đã có?

**Đầu vào:** Baseline LGB T01; raw/digit TE code V3; 3 giả thuyết từ EDA. Bảng khảo sát và POC feature mới từ R01.

**Thực hiện:**

1. So raw, domain features, digit/value TE và kết hợp từng nhóm, trên cùng folds và params LGB. Không thay feature và params đồng thời trong ablation đầu.
2. Thử lần lượt: log1p cho amount/distance/hours không âm; sin/cos time_of_day_hour và day_of_week; amount_usd / (abs(account_balance_usd) + epsilon) kèm cờ số dư âm; interaction nhỏ có lý do giữa amount, merchant_risk_score và transaction flags. Đây là giả thuyết, không mặc định feature nào sẽ tăng điểm. Bổ sung ít nhất một candidate mới do R01 đề xuất nếu POC đủ điều kiện; không chỉ thử lại danh sách feature đã có trong baseline.
3. Với digit/value TE, thử smoothing 20/50/100 hoặc bỏ key nhiễu; TE/prior phải cross-fit trong training fold. Giữ tối đa 1–2 recipe có cải thiện và ghi cả thử nghiệm không tăng.

**Sản phẩm:** Ablation table: recipe, số feature, AUC/AP, delta và runtime; code feature recipe tốt nhất.

**Xong khi:** Có đối chứng cùng split/budget và kết luận giữ/loại từng nhóm. Không xóa outlier hoặc SMOTE theo thói quen; không chọn recipe bằng AUDIT.

**Ngân sách:** 6 giờ chủ động trong ngày 3–4; pilot cố định ngân sách, không quét mọi pair feature.

<a id="t05"></a>

## T05 — Tune ba booster và tạo bộ dự đoán OOF

**Owner:** Sơn Trần (@sontranros). **Review:** 24021647 Châu Nguyễn Tố Trinh (@24021647).

**Ngày:** 2026-11-26 → 2026-11-27. **Công sức:** 6 giờ chủ động.

**Câu hỏi:** Có thể tăng chất lượng từng base model mà không làm dự đoán của chúng giống hệt nhau hơn không?

**Đầu vào:** Trainer/recipe đáng thử từ T01/T02; output FE T04 được bổ sung sau khi đo tương thích. Kết quả model ngoài GBDT của R02; khảo sát/POC được bàn giao ngày 26/11.

**Thực hiện:**

1. Search riêng ba booster quanh recipe/params baseline: depth/leaves, learning rate, regularization, sampling và class weight. Giữ cùng tuning folds; thử một đối chứng positive_weight=1 với cấu hình đang dùng.
2. Đặt khoảng 8–12 trials/booster hoặc timeout đo được; dùng early stopping/pruning khi tích hợp đúng. Ghi số COMPLETE trials, không báo trần trial là số đã chạy.
3. Khóa recipe/config tốt nhất rồi tạo OOF_FIT và SELECT predictions theo ID. Inner stopping chọn rounds, outer validation tạo OOF. Nếu chuyển sang recipe FE mới từ T04, đo lại cặp recipe+params trước khi nhận candidate.
4. Nếu model mới R02 có chất lượng/diversity và chi phí phù hợp, tạo OOF cùng protocol để C đánh giá marginal gain. Nếu loại, ghi bằng chứng POC và lý do, không âm thầm bỏ hướng khảo sát.

**Sản phẩm:** Best params/studies + OOF_FIT/SELECT predictions của 3 booster + AUC/AP/runtime và correlation.

**Xong khi:** OOF đầy đủ, mỗi row do model không học nhãn row đó dự đoán; cùng ID/folds với bộ ensemble. Có ít nhất một so sánh tuned vs baseline.

**Ngân sách:** 6 giờ chủ động, chạy máy nền. Đo quota/runtime trước; search hẹp để còn thời gian OOF và final training.

<a id="t06"></a>

## T06 — Thử weighted blending và OOF stacking

**Owner:** 24021647 Châu Nguyễn Tố Trinh (@24021647). **Review:** Khúc Minh Tiến (@kmt74).

**Ngày:** 2026-11-26 → 2026-11-27. **Công sức:** 6 giờ chủ động.

**Câu hỏi:** Lợi ích ensemble đến từ weights, meta model hay từ một model có tín hiệu khác?

**Đầu vào:** Phân tích T03 từ V4 output để nghiên cứu trước; prediction bank mới T05 để chốt cuối ngày 4. T05 phải hoàn tất trước bước shortlist cuối của T06. POC/shortlist thuật toán ensemble mới từ R03.

**Thực hiện:**

1. Triển khai equal mean, logit mean và constrained blend với weights không âm, tổng 1; đăng ký tối đa khoảng 20 bộ weights. Với rank blend, định nghĩa mapping từ OOF và áp nhất quán cho SELECT/test.
2. Thử logistic stack với C=0.01/0.1/1 và 2 cấu hình ExtraTrees nông, leaf lớn. Fit trên OOF_FIT, so trên SELECT chưa dùng để fit meta. Không mặc định cây meta phức tạp sẽ thắng.
3. Đánh giá marginal gain khi thêm/bỏ từng base model. Thử predictions GLM/spline đã có từ V4; chỉ train thêm một GLM hoặc residual MLP nhỏ nếu T03 cho thấy cần diversity và quota cho phép. Dùng OOF mới T05 để xác nhận lại các kết luận trước khi shortlist.
4. Đưa thuật toán R03 chọn (ví dụ greedy ensemble selection) vào bảng so sánh trên cùng prediction bank. Đọc phương pháp ngoài baseline là bắt buộc trong R03; phương pháp mới không bắt buộc phải thắng.

**Sản phẩm:** Bảng phương pháp ensemble + weights/meta params + ablation từng thành phần + top 1–2 challenger.

**Xong khi:** Bảng gồm best single cùng split. Candidate thiếu OOF/leakage bị loại; không học và chấm meta trên cùng target rows. MLP/V4 FULL không là điều kiện hoàn thành.

**Ngân sách:** 6 giờ chủ động; chủ yếu CPU trên prediction bank. Code có thể thử trước bằng V3, sau đó áp predictions T05 bàn giao cuối ngày 4.

<a id="t07"></a>

## T07 — Kiểm chứng cải thiện và độ ổn định

**Owner:** Khúc Minh Tiến (@kmt74). **Review:** 24021647 Châu Nguyễn Tố Trinh (@24021647).

**Ngày:** 2026-11-28 → 2026-11-28. **Công sức:** 4 giờ chủ động.

**Câu hỏi:** Gain quan sát được có đủ ổn định để thay LightGBM baseline hay chỉ là nhiễu chọn mô hình?

**Đầu vào:** FE/T05 model results/T06 ensemble shortlist; same-ID predictions và split chung.

**Thực hiện:**

1. Trước AUDIT, so top 1–2 candidate với best single trên SELECT: delta AUC, AP, fold variation và paired bootstrap theo cùng rows/groups. Shortlist gồm cả kỹ thuật mới đã qua POC; nếu không có hướng mới được giữ, nêu rõ từng hướng bị loại vì sao.
2. Thử thêm một seed hoặc một lần lặp validation cho shortlist nếu budget cho phép; đổi split thì chạy cả đối chứng và challenger, không so với score trên split cũ.
3. Freeze feature/model/ensemble training policy rồi mở AUDIT để kiểm tra. Không tune lại weights bằng AUDIT. Giao B/C cấu hình cuối và phương án anchor dự phòng trước 16:00 ngày 28/11.

**Sản phẩm:** Bảng robustness + paired delta/CI + quyết định giữ single hay ensemble + cấu hình final.

**Xong khi:** Nêu rõ gain ổn định hay chưa đủ bằng chứng; reused AUDIT vẫn là kiểm tra nội bộ. Không ép ensemble thắng để có cải tiến.

**Ngân sách:** 4 giờ chủ động ngày 5, ưu tiên kiểm shortlist; không lặp lại full search. Giao config trước 16:00.

<a id="t08"></a>

## T08 — Train model cuối và so CV average với full refit

**Owner:** Sơn Trần (@sontranros). **Review:** Khúc Minh Tiến (@kmt74).

**Ngày:** 2026-11-28 → 2026-11-29. **Công sức:** 4 giờ chủ động.

**Câu hỏi:** Cấu hình cuối có tái chạy được từ raw input và tạo dự đoán test hoàn chỉnh không?

**Đầu vào:** Config final T07; toàn train/test; feature/trainer của T04/T05. T07 bàn giao chiều 28/11, B chạy nền để có output ngày 6.

**Thực hiện:**

1. Từ raw CSV và config T07, chạy feature + train các base model được giữ, tạo final OOF trên toàn train và test predictions. Lưu learning curves/model khi cần inference lại.
2. Dùng policy CV average/full refit đã được so trên development và freeze ở T07; nếu chưa có so sánh thì giữ CV average làm chính, full refit chỉ là candidate đăng ký trước, không tự chọn bằng test/public.
3. So sanity distributions/coverage giữa final predictions và development; đo tổng runtime. Bàn giao final OOF và test predictions cho C trước 14:00 ngày 29/11.

**Sản phẩm:** Final OOF + test predictions từng model + config/params + notebook hoặc script train/inference.

**Xong khi:** Đủ model/fold/ID, không partial outputs. Biết mỗi file được tạo từ model/policy nào; không gọi file V3 cũ là kết quả retrain mới.

**Ngân sách:** 4 giờ chủ động trải 28–29/11; có thể train nền/qua đêm. Cấu hình T07 được nhận chiều ngày 5; dự trù runtime từ các run trước.

<a id="t09"></a>

## T09 — Ghép ensemble cuối và đối chiếu kết quả Kaggle

**Owner:** 24021647 Châu Nguyễn Tố Trinh (@24021647). **Review:** Sơn Trần (@sontranros).

**Ngày:** 2026-11-29 → 2026-11-29. **Công sức:** 4 giờ chủ động.

**Câu hỏi:** Phương án đã chọn có tạo đúng submission và cải thiện thực tế so với anchor không?

**Đầu vào:** Final OOF/test predictions T08, policy T07, sample_submission. A thao tác submit; C chịu trách nhiệm file ensemble và phân tích kết quả.

**Thực hiện:**

1. Áp policy T07: blend giữ fixed weights; stacking refit meta trên final OOF với loại model/hyperparameters đã freeze. Không train meta bằng in-sample base predictions.
2. Xuất anchor và challenger; so range/quantile/correlation, kiểm ID/order theo sample, số dòng và probabilities finite [0,1]. Giao A nộp trước 20:00 ngày 29/11; ghi public score thật của file đã nộp.
3. Đối chiếu SELECT/AUDIT/public và giải thích nếu không đồng pha; tóm tắt experiment nào có ích/không có ích trong một trang kết quả và notebook cuối.

**Sản phẩm:** Submission anchor/challenger + notebook ensemble/inference + bảng kết quả thực nghiệm/public thật.

**Xong khi:** CSV từ policy đã chốt, truy vết tới final OOF/models. Public không tăng vẫn là kết quả hợp lệ; không xoay weights theo public. Không yêu cầu slide/demo hay họp nghiệm thu riêng.

**Ngân sách:** 4 giờ chủ động ngày 6. Chuẩn bị code từ T06; nhận model output trước 14:00, giao CSV trước 19:00 cho A.

## Ghi kết quả và tránh so sánh sai

- Bảng khảo sát: kỹ thuật, link paper/docs/code, cơ chế, baseline đã có chưa, chi phí, leakage risk, quyết định chọn/loại.
- Bảng POC: kỹ thuật mới và đối chứng, cùng subset/split, AUC/AP/runtime, correlation/marginal gain nếu ghép model.
- Bảng thí nghiệm mở rộng: recipe/model/seed/folds, delta/CI, runtime, kết luận. POC subset không được mô tả như full-data score.
- Meta/ensemble fit từ OOF hợp lệ; không fit và báo thắng trên cùng target rows. Các internal splits dùng để chọn phương pháp không được gọi là test độc lập.
- Tài liệu online có thể dùng version mới hơn environment V3; ghi version thực chạy. Không tự đổi toàn môi trường baseline chỉ để khớp API trên trang mới.
