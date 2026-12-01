# R03 — Khảo sát thuật toán ensemble ngoài blend/stack cơ bản

Owner: Châu Nguyễn Tố Trinh (@24021647). Trạng thái: **đã khảo sát và chạy POC Caruana trên raw V4 historical bank; chờ reviewer xác nhận. Không phải benchmark T06 cuối trên bank T05**.

## Khảo sát phương pháp

| Phương pháp | Cơ chế và khác biệt với blend/stack hiện tại | Dữ liệu, leakage và chi phí | Đánh giá cho bài toán này |
|---|---|---|---|
| Greedy ensemble selection có replacement (Caruana) | Bắt đầu từ ensemble rỗng, mỗi bước thêm model làm tăng metric của cả ensemble; cho phép chọn lại một model để tạo trọng số rời rạc. Khác mean/logit/rank blend vì selection phụ thuộc marginal gain; khác logistic/ExtraTrees stack vì không học một meta-model liên tục. | Chọn model và số bước chỉ trên OOF_FIT; dùng fold nội bộ để chọn cấu hình, sau đó đóng băng và chấm SELECT. Chi phí tăng theo số model × số bước × số hàng. | **Ưu tiên POC**: bank đã có sẵn; có thể giới hạn library và số bước. Cần bagging/inner validation để giảm phụ thuộc vào một mẫu OOF_FIT. |
| Multi-level / cross-fitted stacking | Tạo dự đoán OOF ở base level, rồi tiếp tục cross-fit meta-level để mỗi metric meta được tính trên hàng không dùng để fit meta. Khác one-level stack được fit một lần trên OOF rồi chỉ báo metric training-side; thêm một tầng validation nhưng không tự sửa leakage nếu base prediction không thực sự OOF. | Cần OOF đúng ID/fold cho từng base model và chia fold nhất quán ở meta-level. Chi phí chủ yếu là fit lại meta-model theo fold; phức tạp hơn blend cố định. | Phù hợp làm protocol xác nhận stack; giữ meta-model nhỏ và kiểm tra trên SELECT độc lập sau khi khóa lựa chọn. |
| Dynamic ensemble selection (DES) | Chọn model hoặc tổ hợp model riêng cho từng hàng dựa trên competence tại vùng lân cận; khác global weights vì quyết định thay đổi theo query. | Cần DSEL riêng, tách khỏi dữ liệu train base model và dữ liệu dùng đánh giá. Fraud hiếm làm ước lượng competence theo vùng không ổn định; nearest-neighbor/query cost và lựa chọn kích thước vùng tạo thêm rủi ro overfit. | **Chưa ưu tiên**: chưa có DSEL protocol riêng trong bank V3; không nên học vùng bằng SELECT/AUDIT. Chỉ xem lại nếu có đủ positive theo vùng và validation nested. |

### Nguồn tham khảo

- Caruana et al., [Ensemble Selection from Libraries of Models](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf).
- AMLTK, [Weighted Ensemble Caruana](https://automl.github.io/amltk/1.6.0/api/amltk/ensembling/weighted_ensemble_caruana/).
- Wolpert, [Stacked Generalization](https://doi.org/10.1016/S0893-6080(05)80023-1); scikit-learn, [StackingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html).
- DESlib, [Dynamic Ensemble Selection API](https://deslib.readthedocs.io/en/latest/api.html).

## POC trên V4 historical bank

V3 prediction bank không có trong workspace, nhưng `ver4_output.zip` local có V4 COMPLETE raw prediction matrices. Dùng [`t06_v4_ensemble_poc.py`](../../../scripts/analysis/t06_v4_ensemble_poc.py) chạy stratified 80/20 split trên FIT OOF (seed `20261126`), chọn phương pháp trong FIT holdout, rồi đánh giá đã khóa trên SELECT và AUDIT. Script cũng đo các controls và ablation:

| Phương pháp (V4-only six-stream bank) | SELECT AUC / AP | AUDIT AUC / AP |
|---|---:|---:|
| Inner-frozen best single: MLP512 | 0.95295730 / 0.54962034 | 0.95087733 / 0.53516822 |
| Equal probability mean | 0.95306850 / 0.55009841 | 0.95090118 / 0.53532316 |
| Constrained probability grid | 0.95295730 / 0.54962034 | 0.95087733 / 0.53516822 |
| Caruana greedy rank-logit, 5 steps | 0.95316459 / 0.55056843 | 0.95093859 / 0.53566184 |
| Logistic logit, C=0.01 | 0.95311655 / 0.55031233 | 0.95093252 / 0.53556052 |
| Logistic rank-logit, C=0.01 | 0.95310069 / 0.55025113 | 0.95092054 / 0.53549108 |
| ExtraTrees, depth 5 / leaf 64 | 0.95309678 / 0.55043283 | 0.95088172 / 0.53527923 |
| ExtraTrees, depth 8 / leaf 256 | 0.95310008 / 0.54982222 | 0.95088884 / 0.53521302 |

Greedy chọn weights cuối **LightGBM 0.2, XGBoost 0.6, MLP512 0.2**; best single trên inner validation là MLP512 (AUC 0.95137949). Constrained simplex grid chọn chính MLP512 một mình, nên không cho thấy blend có lợi trong inner validation. Greedy hơn inner-frozen MLP512 +0.00020729 AUC trên SELECT và +0.00006126 trên AUDIT; đây là chênh lệch điểm, chưa có kiểm định suy luận cho POC. XGBoost là best single nếu chọn hậu nghiệm trên SELECT (AUC 0.95319426), không được dùng như baseline đã freeze.

AUDIT là historical development data đã được xem, không phải test độc lập. Stored full-bank V4 controls có thêm upstream V3 streams nên không so trực tiếp với sáu-stream methods; kết quả riêng được ghi trong [T06 preliminary](T06_ENSEMBLE_PRELIMINARY.md). V4 archive không được commit, vì vậy tái lập cần có cùng archive/output.

Các phương pháp tham khảo đã có implementation/tests trong V11, nhưng chúng không thay cho benchmark raw V4 này:

- [ensemble.py](../../../src/s6e11_v11/ensemble.py): `greedy_weights`, `meta_fit`, `crossfit_meta`, `candidates`.
- [test_v11.py](../../../tests/test_v11.py): kiểm tra tổng weights, non-negative weights, family-drop isolation và bất biến khi thay AUDIT labels.
- [V11 local verification](../../v11/LOCAL_VERIFICATION.json): notebook smoke trên 1.200 hàng; không phải benchmark ensemble.

## Bàn giao cho T06 và trạng thái task liên quan

- Dùng greedy/bagged-greedy như challenger trên **cùng** prediction bank với best single, equal/logit/rank mean và stack; fit/search chỉ trên OOF_FIT, freeze trước khi chấm SELECT. Ghi rõ số lần chọn từng model và sensitivity theo bag/seed.
- T03 hiện hành có [phân tích metrics V4](../V4/T03_ENSEMBLE_ANALYSIS.md); notebook đã chạy trên archive V4 local, nhưng raw prediction artifacts không được lưu trong repo. Báo cáo V3 cũ được giữ như lịch sử, không còn là T03 active.
- POC này đáp ứng R03 trên V4 historical bank nhưng chưa có đối chiếu trên bank T05 cùng ID/folds. Không xem bank V4 hoặc smoke test là hoàn thành benchmark T06.
- T09 có đường export và kiểm tra CSV trong [own-rank run](../../../src/s6e11_own_rank/run.py), nhưng output T08 cuối cùng và public score mới không có trong repo; không thể tạo kết quả T09 cuối từ dữ liệu hiện có.

Kiểm thử liên quan đã chạy:

```text
PYTHONPATH=tests python3 -m unittest test_v11.Tests.test_family_drop_and_bagged_weights test_v11.Tests.test_audit_labels_do_not_change_frozen_selection test_own_rank
Ran 14 tests — OK
```

Full run của `test_v11` không hoàn tất trong môi trường hiện tại vì thiếu `lightgbm` và `torch`; các test cần hai package đó chưa được tính là pass.
