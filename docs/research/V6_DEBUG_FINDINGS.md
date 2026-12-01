# Debug từ output thật của V5

Đầu vào: `Downloads/results (4).zip`, 291 file, khoảng 1.68 GB uncompressed. V5 `COMPLETE`, full mode, ~3.0705 giờ, đủ **40 trial ResNet + 40 trial periodic**. Không phải notebook chưa train xong.

## Lỗi thiết kế và sửa trong V6

1. **Neural mất feature mạnh của V4.** V5 đưa raw/digit/one-hot qua quantile transform vào neural, không có target encodings hoặc GLM offset. Tuning sâu hơn không bù được việc bỏ tín hiệu. V6 mặc định bỏ neural; optional dùng encoded inputs và GLM offset.
2. **Không lưu checkpoint sớm.** V5 chỉ cập nhật best khi epoch ≥10. Periodic trial 26 có AUC INNER **0.9426974 ở epoch 6**, nhưng checkpoint được phép chọn chỉ **0.9421280 ở epoch 11**. Sửa: lưu best từ epoch 1; minimum epochs chỉ kiểm điều kiện dừng. Tăng số epoch không phải cải tiến nếu validation đang giảm.
3. **Features mới thay vì bổ sung.** V5 bỏ pooled decimal encoding và residual structure, chỉ giữ một prediction tổng V4. V6 khôi phục pooled statistics và giữ các stream V4 có file submission tương ứng.
4. **HPO số lượng lớn trên một view yếu.** V5 chọn ResNet epoch 11, periodic epoch 12; tăng width/depth/trial không tạo thêm thông tin. V6 dành ngân sách cho encoding smoothing/seeds, shallow residual trees và additive/pair-interaction EBM. Neural optional bị skip nếu không vượt GLM INNER.
5. **Điều kiện chọn blend V5 quá lỏng.** Dù main thực tế vẫn giữ anchor, ngưỡng 0.00001 là không đủ bằng chứng. V6 yêu cầu delta/fold consistency/CI, có challenger riêng, không thay lựa chọn sau khi xem AUDIT.

## V5 metric tái tính từ prediction bank

| Stream | SELECT AUC | AUDIT AUC | Public trong ảnh |
|---|---:|---:|---:|
| V4 logistic rank anchor | 0.9532619 | 0.9511856 | 0.95146 |
| V5 LightGBM | 0.9510780 | 0.9492218 | 0.95054 |
| V5 GLM | 0.9517455 | 0.9499513 | Chưa có trong ảnh |
| V5 ResNet fold average | 0.9445822 | 0.9434910 | 0.94370 |
| V5 ResNet full refit | 0.9442943 | 0.9429670 | 0.94358 |
| V5 periodic fold average | 0.9471353 | 0.9450052 | 0.94659 |
| V5 periodic full refit | 0.9468908 | 0.9442684 | 0.94591 |

`submission.csv` bằng anchor theo prediction policy; giữ 0.95146 không phải cải tiến. Chưa có bằng chứng lỗi đảo ID: sample alignment đã kiểm, anchor giữ đúng điểm, và thứ tự chất lượng các model local/public nhất quán.

## Thử nghiệm mới thực hiện trong debug

**Kiểm soát trên INNER V5 cũ:** 335,981 train / 83,995 valid, 280 encoded features, CPU, 16 epochs. GLM AUC **0.9470320**. MLP không offset tốt nhất **0.9441581 ở epoch 4**; cùng mạng thêm GLM offset đạt **0.9471154 ở epoch 4**, sau đó giảm mạnh. Thử nghiệm này xác nhận hướng sửa, không chứng minh một bước nhảy public. [Chi tiết](../../reports/v6/ENCODED_PILOT.json).

**Toàn bộ dữ liệu canonical để thử feature V6:** khôi phục 699,960 train + 299,984 test từ raw numeric/one-hot arrays và IDs/labels V5. Phần numeric giữ canonical 2 decimals; đối chiếu đúng 5,000 dòng raw từng có sẵn, categorical one-hot/codes nhất quán. Đây **không phải file CSV gốc đã được xác thực hash**, không chứng nhận original formatting hoặc extra precision ở mọi dòng. Notebook giao người dùng vẫn đọc CSV Kaggle gốc, không dùng reconstruction này.

V6 canonical feature test chọn smoothing 50 trong INNER. GLM được tính trên đúng FIT lịch sử cho SELECT **0.9524684**, AUDIT **0.9506441**; vẫn thấp hơn anchor ensemble V4. Không lấy điểm INNER V6 so trực tiếp với INNER V5: cách chia INNER đã thay đổi để tránh thuật toán group quá chậm; outer roles vẫn giữ nguyên.

Pilot residual LightGBM trên cùng V6 INNER đạt **0.9500757**, so với GLM **0.9496446**. Hai-seed refit FIT cho SELECT **0.9526440**, AUDIT **0.9506654**; vẫn chưa thắng single anchor V4 ensemble. Pilot dùng cap 8 trials/600 giây, khác default 24 trials/1800 giây của notebook. Thử EBM 150 rounds không tăng INNER so với GLM; vì vậy V6 có gate bỏ final EBM nếu không tìm được cải thiện, thay vì mặc định tin model mới sẽ tốt hơn.

**Blend pilot trên bank một phần:** anchor + 10 V4 streams + V6 GLM, bagged GLM smoothing 5, residual LGB. Meta CV delta **+0.00005005**, CI90 **[-0.00002915, +0.00011538]**, tăng 3/5 folds, AUDIT challenger **0.9512346** so với anchor **0.9511856**. Gate V6 đã **từ chối thăng hạng** đúng thiết kế. Bank này chưa có XGB/Cat/EBM V6; không được gọi là full V6. Kết quả này chưa chứng minh V6 thắng V4 hoặc đạt mục tiêu 0.9555. [Report](../../reports/v6/PARTIAL_BANK_META_REPORT.json).

Các lần debug đã xem AUDIT; không còn được gọi là sealed holdout. Chỉ báo cáo chúng như bằng chứng nội bộ. Full V6 Kaggle/public chưa đo; nếu challenger không thắng, main tiếp tục giữ anchor và ghi accepted=false.
