# Nguồn và mức độ bằng chứng cho V6 LONG

Kiểm ngày 25/11/2026 UTC+7. Chỉ lấy technical claims từ tài liệu chính thức, source tác giả và papers. Nội dung thiết kế chuyển giao sang S6E11 là giả thuyết của nhóm, chưa là benchmark thắng cuộc thi.

| ID | Nguồn đã kiểm | Quyết định rút ra / giới hạn |
|---|---|---|
| L01 | [Kaggle S6E11 overview](https://www.kaggle.com/competitions/playground-series-s6e11/overview/abstract) | ROC-AUC, target is_fraud, synthetic Playground. Không thay metric bằng F1/AP. |
| L02 | [Den Pugovkin, Scale-Aware Digit GLM](https://www.kaggle.com/code/denpugovkin/s6e11-scale-aware-digit-glm) | Index metadata thấy notebook liên quan và best score .95123; body động không đọc được. Không kết luận đã audit source hoặc có giải pháp .956. |
| L03 | [Alex Chilton, Shallow-Tree Stack](https://www.kaggle.com/code/alexchilton/credit-card-fraud-lb-0-9524-shallow-tree-stack) | Index metadata có LM/TabPFN inputs. Không chuyển score tổng thành lời hứa no-LLM; không dùng weights/predictions của notebook. |
| L04 | [Source sklearn 1.6.1 logistic](https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.6.1/sklearn/linear_model/_logistic.py) | Newton/LBFGS khai báo L2 strength 1/(C·sum_weight). Đề xuất fixed-lambda refit control; phải kiểm solver/version thực, không coi như bằng chứng tăng AUC. |
| L05 | [SplineTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.SplineTransformer.html) | B-spline, quantile knots, periodic extrapolation và sparse output; dùng làm additive view khác TE. API mới như missing handling không được giả có trong env cũ. |
| L06 | [OneHotEncoder](https://scikit-learn.org/1.6/modules/generated/sklearn.preprocessing.OneHotEncoder.html) | Rare pooling min_frequency, sparse output, unknown handling. Fit categorical support trong training side. |
| L07 | [TargetEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html) | Training crossfit khác fit.transform(training); custom hierarchical encoder phải kiểm own-label/group exclusion riêng. |
| L08 | [XGBoost LTR](https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html) | rank:pairwise là pairwise logistic surrogate; mean pair sampling và pair count có API. Global-query fraud/ranking là đề xuất của nhóm, không phải ứng dụng được docs chứng minh thắng. |
| L09 | [XGBoost parameters](https://xgboost.readthedocs.io/en/stable/parameter.html) | AUC hỗ trợ binary/LTR; grouped/distributed aggregation có giới hạn. Global-query pilot phải so với sklearn held-out AUC và kiểm resource. |
| L10 | [XGBoost GPU](https://xgboost.readthedocs.io/en/stable/gpu/index.html) | device/cuda và memory requirements phụ thuộc version. Stable hiện đọc được yêu cầu CUDA khác nhánh cũ; không upgrade latest rồi giả Kaggle driver tương thích. |
| L11 | [CatBoost FAQ](https://catboost.ai/docs/en/concepts/faq) | Categorical representation phải thống nhất; CPU/GPU defaults khác nhau, GPU không bitwise deterministic; CTR complexity cần kiểm memory. |
| L12 | [CatBoost training parameters](https://catboost.ai/docs/en/references/training-parameters/common?lang=en) | eval_metric dùng cho best-model/overfit detection. Chọn AUC rõ ràng, không chỉ log AUC bên cạnh stopping metric khác. |
| L13 | [CatBoost snapshot API](https://catboost.ai/docs/en/concepts/python-reference_train) | Có save_snapshot/snapshot_file; vẫn cần test phiên bản/backend/output trước khi hứa resume giữa fit. |
| L14 | [InterpretML EBM API](https://interpret.ml/docs/python/api/ExplainableBoostingClassifier.html) và [custom interactions](https://interpret.ml/docs/python/examples/custom-interactions.html) | init_score, selected pairs và bags hỗ trợ new-view EBM. M7 khác việc lặp EBM cùng view cũ; interaction selection trong train. |
| L15 | [LightGBM parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html) | path_smooth/extra_trees/weight là ablations, không guarantee. Không coi install wheel mặc định là đã có GPU build. |
| L16 | [imbalanced-learn pitfalls](https://imbalanced-learn.org/stable/common_pitfalls.html) | Resampling chỉ ở training side, validation giữ prevalence tự nhiên. |
| L17 | [Calibration guide](https://scikit-learn.org/stable/modules/calibration.html) | Calibrator fit từ held-out/crossfit scores. Monotone calibration của score cố định không tạo ranking signal mới. |
| L18 | [Caruana et al., Ensemble Selection](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf) | Forward selection tối ưu metric của ensemble. Bagging/config của LONG là đề xuất cần validation, không được lấy rank cuộc thi khác để chứng nhận. |
| L19 | [Cawley–Talbot 2010](https://www.jmlr.org/papers/v11/cawley10a.html) | Selection criterion có thể overfit; nested procedure và disclosure của adaptive history bắt buộc. |

## Bằng chứng nội bộ

- [V6.2 pilot](../../reports/v6/revision_6_2/PILOT_RESULTS.md): canonical CPU controls, không có large verified gain; không xác nhận raw bytes.
- [V6.2 local report](../../reports/v6/LOCAL_TEST_REPORT.json): 19 tests + sample notebook/resume kiểm vận hành; không phải full training/public.
- [V5 debug](../../docs/research/V6_DEBUG_FINDINGS.md): neural full run không thắng V4; lỗi preprocessing/checkpoint đã phân tích. Không suy ra mọi neural đều bất khả thi.
- [Khảo sát 23 nguồn cũ](../research_next/SURVEY.md): IEEE/Porto/Santander/BAF/AMEX, imbalance/calibration/ensemble/validation. LONG kế thừa, không giả các case cùng data generation/metric.
- `MECHANICS_CHECK.json`: kiểm duplicate-row invariance của normalized regularization trên fixture tổng hợp; không phải S6E11 AUC experiment.

## Nguồn bị loại khỏi quyết định mạnh

- Write-up có slug S6E10 nhưng body tự nhận S6E11 và nhắc Account ID không có trong schema hiện tại: metadata/nội dung không nhất quán; không dùng số gain/score của bài đó làm căn cứ.
- Code listing chỉ hiện title/depth/score, không đọc source: không kết luận đã kiểm leakage, compliance hoặc kỹ thuật bên trong.
- Competition Rules/Data động không render: không gán quy định toàn cuộc thi về LLM từ suy đoán. No-LLM vẫn là constraint rõ của người dùng.
- Không tìm thấy bằng chứng primary đã audit cho no-LLM S6E11 ≥.9555 trong lượt này. Đó không phải chứng minh không ai đạt; chỉ là không có cơ sở để hứa.
