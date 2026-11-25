# V6.2 — bằng chứng pilot local

Canonical reconstruction, INNER train 335,980 / valid 83,996, không xác nhận raw-byte hash. Không dùng SELECT/AUDIT; không có public score.

GLM fixed smoothing=50: **0.94964465**; scaled: **0.94961905**. Kỹ thuật mới không mặc định thắng.

| Control | Trần rounds | Solo INNER AUC | Best fixed GLM blend AUC |
|---|---:|---:|---:|
| lgb_oof | 120 | 0.94964461 | 0.94964465 |
| lgb_in_sample | 120 | 0.94974983 | 0.94974983 |
| lgb_raw | 120 | 0.93830823 | 0.94971060 |
| lgb_weight2 | 120 | 0.94964282 | 0.94964465 |
| lgb_neg25_ipw | 120 | 0.94968983 | 0.94968983 |
| cat_native | 120 | 0.93913694 | 0.94967388 |
| cat_encoded | 120 | 0.94138387 | 0.94968774 |

Các budget khác nhau không tạo đối chứng công bằng để xếp hạng thuật toán. Blend weight chọn trong INNER, chưa là out-of-sample gain. Không nhánh nào ở đây chứng minh bứt từ public 0.95146 lên 0.9555.

Native CatBoost cũ không giới hạn CTR bị dừng trước khi có score; bản cuối giới hạn max_ctr_complexity=1 và cùng prior với encoded Cat. Full pipeline tự screening/HPO/confirmation lại trên raw Kaggle gốc.

Release kiểm 19 tests, notebook 20 cells SMOKE trên raw sample 5,000/2,000, chuyển thư mục resume có SHA256 bằng nhau. Test kiểm đường lui khi toàn candidate bị loại. Test riêng kiểm full refit/native/encoded/raw/negative-bagging, giữ lineage khi cache resume và early stopping chỉ theo AUC. Historical 450-round scores trước sửa stopping được giữ riêng trong JSON, không coi là score release.
