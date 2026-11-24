# Pipeline từ raw data đến submission và bàn giao

Tài liệu này định nghĩa pipeline nhóm cần hoàn thành trong [6 ngày](../planning/SPRINT_6_DAYS.md).
Notebook V3 là baseline executable hiện có; V4 là thử nghiệm. Các module/entrypoint mới bên dưới là đầu ra của task, chưa được coi là đã triển khai/chạy xong.

## Luồng chính

~~~mermaid
flowchart TD
    D["train.csv / test.csv / sample_submission.csv"] --> Q["Schema, ID, hashes, quality checks"]
    Q --> S["Chỉ train: FIT / SELECT / AUDIT + grouped folds"]
    Q --> X["Test features + sample IDs, không nhãn"]
    Q --> E["EDA và cleaning rules"]
    S --> F["Feature fit/transform trong training fold"]
    E --> F
    F --> T["CatBoost / XGBoost / LightGBM + Optuna trên FIT"]
    F --> G["GLM hoặc spline; MLP tùy ngân sách"]
    T --> O["OOF_FIT + SELECT predictions"]
    G --> O
    O --> M["Meta fit từ OOF_FIT; single/blend/logistic/ExtraTrees"]
    M --> C["SELECT so sánh và freeze config/weights/policy"]
    C --> A["AUDIT kiểm tra; quyết định theo policy frozen"]
    C --> R["Final OOF + refit/CV trên toàn train"]
    R --> I["Test inference + frozen meta/weights"]
    X --> I
    A --> V["Chọn file anchor/challenger theo quyết định"]
    I --> V
    V --> K["Check schema/ID/order/probability/SHA256"]
    K --> U["Kaggle submission và final selection"]
    U --> H["Score ledger + report/demo + reproduction/release"]
~~~

## Ranh giới học và đánh giá

1. **Ingestion/EDA — T01/T04:** raw input giữ nguyên; làm sạch thành feature bằng quy tắc có bằng chứng. Missing/outlier không mặc định bị xóa. ID phục vụ join, không làm feature.
2. **Split — T03:** giữ split/folds V3 khi khôi phục được để đối chiếu. Duplicate groups không chia sang hai fold. Nếu tạo split mới, ghi rõ chỉ so các run trên cùng split mới.
3. **Feature — T04/T07:** TE của training rows dùng inner cross-fitting; nhãn chính hàng/group đó không tham gia prior/map. Median/scaler/vocab học trong training fold theo protocol. Count/vocab train+test không nhãn chỉ dùng nếu khai báo transductive rõ trong config; không tự bật ngầm.
4. **Tuning — T08:** Optuna chỉ dùng FIT/tuning folds; inner early stopping chọn số cây. Refit outer train rồi dự đoán outer validation. SELECT/AUDIT không dùng tune params.
5. **Development OOF — T11:** mỗi row OOF_FIT có prediction từ model không học nhãn row đó. Base models tạo SELECT predictions. AUDIT predictions có thể được lưu nhưng chưa mở để chọn.
6. **Meta/selection — T12:** meta fit trên OOF_FIT; so trên SELECT. Không fit meta bằng SELECT targets rồi báo score chính tập đó là validation. Freeze candidate/features/weights/training policy và fallback trước AUDIT.
7. **Audit — T13:** dùng config frozen; nếu không đạt policy thì giữ anchor. Không điều chỉnh lại weights từ AUDIT. Audit cũ đã tham gia phát triển nên vẫn ghi là kiểm tra nội bộ.
8. **Final training — T14:** sau freeze, mọi train row có thể tham gia final training. Tạo final OOF để fit meta, CV average/full refit theo policy đã chọn; toàn train không gồm test labels. Nếu dùng full-refit policy, fit preprocessing/maps trên toàn train cho model tương ứng. Giữ đúng cách cộng GLM offset một lần nếu dùng residual V4.
9. **Inference/submission — T14/T16:** áp model/meta/weights frozen cho test, join theo ID của sample, kiểm 299984 dòng khi đúng dataset cũ, header id,is_fraud và finite [0,1]. Ghi hash/commit/submission ID/time/score thật.
10. **Tái hiện — T17/T18:** full-run evidence ở T14; clean reduced run kiểm đường nối từ raw đến CSV, không dùng score reduced để thay score full. Báo cáo/demo/release xong trong ngày 6.

Blend weights được freeze ở T12. Với logistic/ExtraTrees, loại meta model, hyperparameters và cách refit được freeze; hệ số/model final được học lại từ final OOF theo đúng policy ấy, không chọn lại bằng AUDIT hoặc public.

## Artifact từng chặng

| Chặng | Đầu vào | Đầu ra cần lưu | Owner |
|---|---|---|---|
| Data | 3 CSV chính thức | hashes, schema, contract, quality report | A |
| Split | train/duplicate groups | split/fold manifests, seed/hash | C |
| Features | training partition + raw data | transformer/config/schema, feature manifest | A |
| Base training | features + folds/config | params/studies/curves, OOF/SELECT/AUDIT, runtime | B |
| Additive/diversity | cùng features/folds | GLM/spline output và audit; MLP tùy chọn | C |
| Selection | OOF_FIT + SELECT | metrics/CI/correlation, frozen_selection.json | C |
| Audit | frozen config + AUDIT | audit metrics/decision record | A |
| Final/inference | full train + test + policy | final OOF/models, test predictions, submissions, run manifest | B |
| Submit | final CSV + sample | validation log, ledger, score/time/commit thật | A |
| Handover | toàn bộ log/metric/source | report, demo, reproduction log, release | C + B |

## Cấu trúc code đích để nhóm triển khai

~~~text
src/
  features.py          # A: cleaning, raw/domain/digit TE, fit/transform
  trainers.py          # B: 3 booster, Optuna, inner stopping, OOF/refit
  validation.py        # C: grouped split, OOF contracts, metrics/CI, leakage checks
  ensemble.py          # C: blend/meta fit/predict, frozen policy
notebooks/experiments/
  s6e11_team_final.ipynb  # B tích hợp: raw -> final CSV, hiển thị diagnostics
reports/experiments/
  <run_id>.json        # commit/config/input/split/hash/seed/versions/runtime
artifacts/<run_id>/    # ignored: transformers/models/OOF/predictions/checkpoints
~~~

Có thể giữ module dưới dạng các cell rõ ràng trong notebook nếu nhóm cần chạy Kaggle độc lập; phải có một entrypoint/notebook chạy từ đầu và artifact contract nhất quán.
Không sửa đè notebook V1–V4 lịch sử. Repo hiện có scripts/validate_repo.py và scripts/check_submission.py để kiểm cấu trúc/CSV; chúng không huấn luyện mô hình.

## Khi thiếu compute hoặc candidate thất bại

Giảm search/candidate trước khi phá validation. Giữ raw + digit-TE LGB đối chứng, 3 booster trials giới hạn và so ensemble rõ ràng.
V4 FULL/MLP không phải điều kiện chốt sprint. Candidate chưa đủ OOF hoặc leakage bị loại.
Fallback anchor lịch sử chỉ dùng khi artifact đúng hash và schema hợp lệ; ghi rõ nếu dùng lại file cũ thay vì retrain mới.
