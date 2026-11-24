# Pipeline thí nghiệm

Notebook V1–V4 và output V3 là điểm xuất phát. Các task mới ở trạng thái Todo; không coi việc đổi kế hoạch là đã chạy model.

~~~mermaid
flowchart TD
    V["V3 notebooks + CSV + split chung"] --> A["T01 LightGBM + EDA"]
    V --> B["T02 CatBoost / XGBoost benchmark"]
    V --> C["T03 Phân tích ensemble V3"]
    RF["R01 Khảo sát feature mới + POC"] --> F["T04 Feature ablation"]
    A --> F
    A --> H["T05 Optuna + OOF bank"]
    B --> H
    RM["R02 Khảo sát họ model mới + POC"] --> H
    C --> E["T06 So ensemble cũ + mới"]
    RE["R03 Khảo sát thuật toán ensemble + POC"] --> E
    H --> E
    F --> S["T07 Robustness + freeze trước AUDIT"]
    H --> S
    E --> S
    S --> R["T08 Final OOF + train / test inference"]
    R --> Z["T09 Final ensemble + CSV + đối chiếu Kaggle"]
    S --> Z
~~~

## Nhánh khám phá ngoài baseline

R01/R02/R03 bắt đầu từ paper/docs/code bên ngoài V3/V4. Mỗi nhánh khảo sát 3 kỹ thuật và chạy 1 POC mới có đối chứng.
Kết quả đi vào T04/T05/T06, sau đó T07 kiểm chứng trước khi mở rộng final. POC không đạt được loại bằng bằng chứng.
Nhánh nghiên cứu không dừng ở đọc tài liệu, và cũng không buộc đưa mọi thuật toán mới vào pipeline cuối.

## Cách chạy để kết quả so được với nhau

1. **Baseline:** tái hiện từng base model riêng, dùng cùng split/folds; nếu mất split cũ, mọi candidate mới dùng một split mới chung, không so chênh AUC giữa hai split.
2. **Feature:** TE/prior/scaler học bên trong training fold. Outer validation không tham gia TE hoặc chọn số cây/epoch; dùng inner split cho early stopping.
3. **Model search:** tune trên FIT. Giữ thử nghiệm raw/domain/digit và thử nghiệm hyperparameters tách được ảnh hưởng; đổi recipe thì đo lại cặp recipe+params.
4. **Ensemble search:** fit logistic/ExtraTrees bằng OOF_FIT, đánh giá SELECT. So với best single và ablation từng thành phần. Constrained blend giữ weights không âm/tổng 1; không xem nhiều model tương quan cao là mặc nhiên tốt hơn.
5. **Kiểm chứng:** shortlist nhỏ, paired delta/CI và thêm seed khi có budget. Freeze cấu hình/training policy trước AUDIT, không sửa weights theo AUDIT/public.
6. **Final:** sau freeze, tạo final OOF trên toàn train để refit meta với hyperparameters đã chọn; base CV/full-refit theo policy đã đo trước. Blend giữ fixed weights. Test không có nhãn và không dùng chọn phương án.
7. **CSV:** ghép theo sample ID/order, kiểm đủ dòng và probabilities [0,1], xuất anchor/challenger; A bấm submit, C đối chiếu public thật với internal metrics.

## Ai làm gì trong code

| Hướng | Người giữ chính | Đầu ra |
|---|---|---|
| FE và kiểm chứng | A | notebook ablation, feature code, validation results |
| Model/tuning/train/inference | B | trainer/notebook, params, OOF/test prediction bank |
| Ensemble/diversity | C | notebook so phương pháp, weights/meta, final CSV |

Có thể dùng module hoặc notebook Kaggle; chọn cách giúp chạy và so thí nghiệm nhanh. Không dành task riêng chỉ để tách module, đặt tên file, tạo repo hoặc làm slide.
Notebook V1–V4 lịch sử giữ nguyên. Notebook thử nghiệm mới đặt trong notebooks/experiments/; predictions/models lớn ở artifact storage, Git giữ code/config/metric.

[Chi tiết 12 task](TASK_GUIDE.md) · [Lịch 6 ngày](../planning/SPRINT_6_DAYS.md).
