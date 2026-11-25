# R03 — Khảo sát thuật toán ensemble ngoài blend/stack cơ bản

Owner: Châu Nguyễn Tố Trinh (@24021647). Trạng thái: **triển khai POC trong codebase; benchmark R03 trên prediction bank V3 chưa chạy được**.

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

## POC có trong codebase và giới hạn bằng chứng

V11 đã có greedy weights trên rank-logit prediction matrix, bagged greedy, và meta cross-validation:

- [ensemble.py](../../../src/s6e11_v11/ensemble.py): `greedy_weights`, `meta_fit`, `crossfit_meta`, `candidates`.
- [test_v11.py](../../../tests/test_v11.py): kiểm tra tổng weights, non-negative weights, family-drop isolation và bất biến khi thay AUDIT labels.
- [V11 local verification](../../v11/LOCAL_VERIFICATION.json): notebook smoke trên 1.200 hàng; đây là kiểm tra pipeline, **không phải benchmark ensemble trên prediction bank V3**.

Các kiểm tra code không thay cho POC định lượng mà task yêu cầu. Trong workspace hiện không có `oof_fit.csv`, `select_predictions.csv` hay prediction bank tương đương; do đó không báo AUC/AP, marginal gain hoặc runtime của greedy trên dữ liệu thật. Không dùng số tổng hợp từ smoke test để kết luận phương pháp thắng.

## Bàn giao cho T06 và trạng thái task liên quan

- Dùng greedy/bagged-greedy như challenger trên **cùng** prediction bank với best single, equal/logit/rank mean và stack; fit/search chỉ trên OOF_FIT, freeze trước khi chấm SELECT. Ghi rõ số lần chọn từng model và sensitivity theo bag/seed.
- T03 hiện hành có [phân tích metrics V4](../V4/T03_ENSEMBLE_ANALYSIS.md); notebook V4 cần raw prediction artifacts để chạy lại controls/ablation. Báo cáo V3 cũ được giữ như lịch sử, không còn là T03 active.
- T06 có code/meta recipes mới hơn trong V11, nhưng chưa có đối chiếu R03 trên bank T05 cùng ID/folds. Không xem smoke test hoặc bank khác là hoàn thành benchmark T06.
- T09 có đường export và kiểm tra CSV trong [own-rank run](../../../src/s6e11_own_rank/run.py), nhưng output T08 cuối cùng và public score mới không có trong repo; không thể tạo kết quả T09 cuối từ dữ liệu hiện có.

Kiểm thử liên quan đã chạy:

```text
PYTHONPATH=tests python3 -m unittest test_v11.Tests.test_family_drop_and_bagged_weights test_v11.Tests.test_audit_labels_do_not_change_frozen_selection test_own_rank
Ran 14 tests — OK
```

Full run của `test_v11` không hoàn tất trong môi trường hiện tại vì thiếu `lightgbm` và `torch`; các test cần hai package đó chưa được tính là pass.
