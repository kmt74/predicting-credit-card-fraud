# Khảo sát tabular có nhãn dương hiếm: điều gì chuyển được sang S6E11?

Ngày khảo sát: 25/11/2026, UTC+7. Mục đích: chọn giả thuyết cho bản sau V6, không tuyên bố đã train V7 hoặc đã đạt 0.9555. Các đề xuất chuyển giao bên dưới là suy luận của nhóm từ nguồn, phải kiểm bằng thí nghiệm S6E11.

## 1. Hiểu đúng dữ liệu và metric hiện tại

Đã đếm lại từ role/label artifacts của nhóm: **699,960 train, 11,689 fraud, tỷ lệ 1.66995%**, 299,984 test. FIT 419,976/6,946 positive; SELECT 139,992/2,389; AUDIT 139,992/2,354. Như vậy dữ liệu không ít dòng, nhưng positive hữu ích trong mỗi fold/slice có thể ít và nhiễu.

Kaggle xác nhận metric là **ROC-AUC**, và dữ liệu Playground được tạo tổng hợp từ dữ liệu thực. Không có căn cứ kết luận tất cả cấu trúc transaction/entity/time của một cuộc thi fraud khác đều tồn tại ở đây. [Overview chính thức](https://www.kaggle.com/competitions/playground-series-s6e11/overview/abstract).

Anchor public của nhóm là V4 logistic rank **0.95146**, từ ảnh người dùng, chưa truy vấn Kaggle API. V6 partial-bank pilot chỉ tăng SELECT meta CV khoảng **0.00005005**, CI90 chứa 0 và tăng 3/5 folds; chưa đủ bằng chứng vượt V4. Không dùng kỳ vọng 0.9555–0.956 làm kết quả đã đo.

## 2. Các bài toán tham khảo và giới hạn chuyển giao

| Case / nguồn gốc | Bài học đã quan sát từ nguồn | Chuyển sang S6E11 | Điều không được sao chép máy móc |
|---|---|---|---|
| **IEEE-CIS Fraud Detection**, bản write-up hạng nhất được Kaggle đưa làm ví dụ | Nhiều họ booster, feature độc lập; tác giả phát hiện cấu trúc khách hàng và đánh giá theo cấu trúc đó; neural không được giữ trong final | Ưu tiên điều tra đơn vị quan sát, duplicate/group và sự bổ sung giữa các feature views | Không tạo customer ID giả từ `id`, không áp time split hoặc UID aggregation nếu không có căn cứ |
| **Porto Seguro Safe Driver**, write-up hạng nhất của Michael Jahrer | Denoising representation và neural bổ sung cho LGB; trong bài đó averaging đơn giản tốt hơn nonlinear stacking | Model yếu hơn khi đứng riêng vẫn có thể làm blend tốt hơn; neural là giả thuyết kiểm chứng, không phải mặc định tốt/xấu | Không suy ra S6E11 phải train autoencoder, hay một tỷ lệ positive thấp làm neural bất khả thi |
| **Santander Customer Transaction Prediction**, write-up hạng nhất | Count/value structure là tín hiệu đặc thù dữ liệu; neural và LGB được kết hợp | Khảo sát độ lặp giá trị, precision số và frequency encoding trước HPO lớn | Không tái dùng thủ thuật fake-test hoặc pseudo-label của cuộc thi khác; đây không phải case cùng mức độ hiếm nhãn với S6E11 |
| **Bank Account Fraud — NeurIPS 2022**, paper + repo Feedzai | Benchmark được thiết kế với imbalance, temporal dynamics và các loại bias khác nhau | Validation phải theo quá trình sinh dữ liệu; đo drift và performance theo slice | Không đổi S6E11 sang temporal split chỉ vì tên bài có fraud; không dùng fairness metric thay official AUC |
| **AMEX Default Prediction**, code tác giả hạng nhất | Feature views và series models được tổng hợp; code final dùng weighted combination của nhiều nhánh | Đa dạng biểu diễn có thể quan trọng hơn thêm seed của cùng model | AMEX có chuỗi statement và metric riêng; S6E11 không tự có customer history; không chép weight của AMEX |

Nguồn chính cho các case: [IEEE-CIS/Kaggle](https://www.kaggle.com/solution-write-up-documentation), [Porto Seguro/tác giả](https://www.kaggle.com/competitions/porto-seguro-safe-driver-prediction/writeups/michael-jahrer-1st-place-with-representation-learn), [Santander/tác giả](https://www.kaggle.com/competitions/santander-customer-transaction-prediction/writeups/wizardry-1-solution), [BAF paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/d9696563856bd350e4e7ac5e5812f23c-Paper-Datasets_and_Benchmarks.pdf) và [repo tác giả](https://github.com/feedzai/bank-account-fraud), [AMEX code ensemble](https://github.com/jxzly/Kaggle-American-Express-Default-Prediction-1st-solution/blob/master/S7_ensemble.py).

Các write-up Kaggle có trang động: một số open không có body, nhưng search index đọc được đoạn tác giả; ghi đúng mức truy cập trong evidence ledger. Không gán cho nguồn những thí nghiệm/score không đọc được. AMEX được dùng như case đối chiếu ensemble khác cấu trúc, không giả là dataset cùng tỷ lệ fraud.

## 3. Imbalance: thử cái gì trước?

**Baseline không resampling là bắt buộc.** Imbalance không tự chứng minh phải cân bằng 50/50. Các quyết định sau là nhánh A/B, không là quy tắc chắc thắng:

- Class weight nhỏ/vừa trên cùng model và cùng view, so với weight=1. Có thể thay đổi thứ hạng và xác suất; không đặt ngay weight bằng n_negative/n_positive (~59) cho mọi họ.
- Negative bagging: giữ toàn bộ positive, dùng nhiều tập negative khác nhau. So chất lượng, coverage và thời gian với all-data baseline; validation luôn giữ prevalence tự nhiên.
- So hai mục tiêu sau undersampling: nhánh tối ưu ranking có prior bị đổi; nhánh dùng inverse-probability weighting để giữ loss kỳ vọng gần population. Không trộn hai cơ chế thành một “mẹo cân bằng” không rõ mục tiêu.
- Hard-negative mining chỉ từ prediction **OOF trong phần train**, cộng random negatives để không bỏ mất vùng khác. So cùng số dòng/compute với random sampling; tránh đọc nhãn validation để chọn negative.
- Balanced Random Forest / EasyEnsemble là baseline kiểm tra ý tưởng sampling ensemble. Không giả rằng tên EasyEnsemble có nghĩa thư viện đó chính là custom bagged LightGBM.
- SMOTENC chỉ là pilot hạng thấp nếu có lý do về geometry. Chỉ fit trong training fold. Nội suy số có thể phá numeric artifacts/categorical combinations; tuyệt đối không resample toàn bộ dữ liệu rồi mới chia fold.
- Focal loss hạng thấp. Paper gốc nghiên cứu dense object detection, không chứng minh hiệu quả trên S6E11. Custom objective phải có gradient/Hessian tests và gamma=0 khớp BCE trước pilot; không thêm để làm pipeline có vẻ phức tạp.

[XGBoost hướng dẫn AUC/imbalance](https://xgboost.readthedocs.io/en/stable/tutorials/param_tuning.html) phân biệt tối ưu ranking với xác suất. [LightGBM](https://lightgbm.readthedocs.io/en/stable/Parameters.html#scale_pos_weight) cảnh báo class-weight options ảnh hưởng probability estimates. [imbalanced-learn](https://imbalanced-learn.org/stable/common_pitfalls.html) minh họa leakage do resampling sai chỗ; [EasyEnsemble API](https://imbalanced-learn.org/stable/references/generated/imblearn.ensemble.EasyEnsembleClassifier.html) mô tả sampler ensembles.

## 4. Ranking, calibration và threshold là ba việc khác nhau

ROC-AUC đo thứ tự positive–negative. Một strictly increasing transform áp lên **một score vector cố định** không đổi AUC; thay threshold không chữa được AUC. Isotonic có thể tạo ties, nên không đồng nhất với strictly monotone transform. Với ensemble, biến đổi từng stream trước khi cộng có thể làm thứ tự cuối thay đổi.

Theo Dal Pozzolo et al., với random negative sampling có xác suất giữ negative q, giữ positive=1, và giả định selection chỉ phụ thuộc class:

`logit(p_population) = logit(p_sample) + log(q)`.

Đây là prior correction dưới giả định cụ thể, không tự sửa hard-negative sampling phụ thuộc X hoặc SMOTE. Nó không tạo thêm thông tin ranking cho một model cố định. Nếu muốn dùng probability averaging/stack BCE, so calibration bằng crossfit Platt/temperature và chấm AUC/AP/logloss/Brier trên dữ liệu prevalence tự nhiên. [Paper tác giả](https://www3.nd.edu/~dial/publications/dalpozzolo2015calibrating.pdf), [calibration scikit-learn](https://scikit-learn.org/stable/modules/calibration.html).

**AP là metric phụ**, không thay official ROC-AUC. Tính đúng `average_precision_score`; không gọi AP bằng trapezoidal PR-AUC vì hai phép tổng hợp khác nhau. Thêm recall@top 0.5/1/5% và recall ở FPR cố định để tìm vùng lỗi, không dùng riêng các metric này để chọn final. AP phụ thuộc prevalence; không so AP của validation đã cân bằng với AP của tập gốc. [AP API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html), [Saito–Rehmsmeier](https://pmc.ncbi.nlm.nih.gov/articles/PMC4349800/).

## 5. Model: dữ liệu phù hợp quan trọng hơn tên kiến trúc

TabZilla so nhiều thuật toán trên nhiều dataset, nhấn mạnh rằng tuning và tính chất dữ liệu thường quan trọng hơn cuộc tranh luận NN vs GBDT. Điều này hỗ trợ cách tiếp cận thực nghiệm; nó không chứng minh neural luôn thua. [Paper NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/f06d5ebd4ff40b40dd97e30cee632123-Abstract-Datasets_and_Benchmarks.html).

Ưu tiên đề xuất: native categorical CatBoost; raw+digit shallow LGB/XGB; fold-local target/WOE GLM; residual boosters trên GLM; additive/spline/EBM nếu có view mới. CatBoost đáng thử như một view độc lập với manual TE, dựa trên cơ chế categorical/ordered learning của nó, không chỉ đưa cùng matrix đã encode cho mọi model. [Paper CatBoost](https://arxiv.org/abs/1706.09516).

Với S6E11, ưu tiên lấy lại tín hiệu V4 đã đo trước khi thêm NN. TabM/RealMLP không pretrained có thể được thử có giới hạn nếu code chính thức, preprocessing đúng và số positive mỗi fold đủ; không mặc định phải dành phần lớn quota. Không có LLM, language tokenizer hoặc foundation-model predictions trong plan.

## 6. Ensemble: phải đo “thêm gì vào anchor?”

Caruana et al. mô tả forward selection theo metric từ một model library. Bài học áp dụng là chọn mô hình theo **mức tăng của cả ensemble**, không giữ mọi model tốt hay mọi model ít tương quan. Không cần train hàng nghìn model mới để dùng ý tưởng đó. [Paper tác giả](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf).

Thứ tự thử đề xuất: probability mean → logit mean → rank mean/rank-logit → convex weights → greedy ensemble selection có bagging → logistic stack regularized → anchor-residual stack. Tail/regime gating chỉ thêm sau khi các cách đơn giản đã ổn định, và phải học hoàn toàn ở meta-train.

Prediction correlation cao không loại trừ một stream hữu ích; correlation thấp cũng không chứng minh có ích. Đo pairwise delta với anchor, leave-one-model-out, thay đổi các cặp positive–negative bị xếp sai, stability theo folds/seeds/slices. Đếm các cặp AUC theo chunk/sample; không tạo ma trận 11,689 × 688,271 trong RAM.

Stacker phải học từ OOF/held-out base predictions hợp lệ. `prefit` với base models đã thấy chính nhãn train meta có thể overfit. [StackingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html). Nhiều trial/weights chọn trên cùng validation cũng có selection bias; bootstrap sau chọn không làm bias biến mất. [Cawley–Talbot](https://www.jmlr.org/papers/v11/cawley10a.html).

## 7. Những khoảng trống quan trọng trong V4–V6 cần nghiên cứu tiếp

1. **Tính nhất quán TE train/apply:** train dùng inner-crossfit chỉ khoảng 80% count, apply dùng toàn fit. Giá trị hiếm có distribution shift về count/shrinkage. Thử repeated crossfit, smoothing theo effective sample size, rare pooling và fixed label-free counts; không gọi self-label leakage khi đó chỉ là shift.
2. **Offset residual:** row-level target exclusion trong encoder không làm GLM train margin trở thành OOF prediction của toàn model. So GLM-margin in-sample hiện tại với margin crossfit thực sự, chỉ trong training partition; fit apply từ toàn training rows.
3. **Native categorical view còn thiếu:** V5/V6 chủ yếu feed numeric encoded matrix vào CatBoost. Thử raw categoricals đúng kiểu + numeric/digit view, kiểm backend/version tương thích.
4. **Handling imbalance chưa là ablation tách bạch:** thêm class-weight và negative-bagging controls, không đồng thời đổi feature, loss, depth và sampler.
5. **Validation đã được xem quá nhiều:** không gọi AUDIT cũ là sealed holdout. Re-split không xóa lịch sử. Thử nghiệm xác nhận dùng frozen hypotheses và nested procedure; vẫn công khai hạn chế thích nghi với dataset.
6. **OOF bank khác provenance:** cached V4 prediction không tự hợp lệ trong một CV split mới. Nếu base/meta đã nhìn nhãn outer-valid, phải retrain recipe hoặc chỉ dùng bank ở đúng held-out role lịch sử; không ghép theo ID rồi gọi là nested OOF.

## 8. Quyết định từ khảo sát

Không chốt trước model thắng. Ba câu hỏi ưu tiên cao nhất là: **feature/encoding nào giữ được tín hiệu V4 mà giảm train/apply shift; xử lý imbalance nào giúp ranking thật; và stream nào tăng AUC của anchor trên evaluation hợp lệ?** Plan triển khai chi tiết ở [PLAN.md](PLAN.md), prompt copy ở [MASTER_PROMPT.txt](MASTER_PROMPT.txt).
