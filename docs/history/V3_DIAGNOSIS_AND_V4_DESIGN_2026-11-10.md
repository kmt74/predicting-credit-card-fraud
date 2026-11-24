# Phân tích V3 và thiết kế V4

Ngày kiểm tra: **10/11/2026**. Mục tiêu: cải thiện từ public **0.95119** và thử vượt **0.953**.
Không có bảo đảm đạt mốc này trước khi V4 chạy và được nộp thật.

## 1. Kết luận từ kết quả của bạn

Đã đọc `results (1).zip`, notebook `mullet-ver1.ipynb` và ảnh submissions.
Code trong notebook đã chạy **trùng bản V3 bàn giao**, không phát hiện cell exception.
Thời gian trong manifest là **31.432,66 giây, khoảng 8 giờ 44 phút**, thay vì 7 giờ ước lượng.

| Model/phương án | SELECT AUC | AUDIT AUC | Public trong ảnh |
|---|---:|---:|---:|
| LightGBM | 0.952115 | 0.950383 | **0.95119** |
| Tree mix 0.25 — submission chính V3 | **0.952242** | 0.950404 | 0.95101 |
| Logistic stack C=1 | 0.952114 | 0.950324 | 0.95098 |
| ExtraTrees depth 8, leaf 64 | 0.952213 | 0.950254 | 0.95096 |
| CatBoost | 0.951398 | 0.949434 | 0.95026 |
| Spline | 0.946456 | 0.944554 | 0.94475 |

Nguồn public là ảnh bạn gửi, không phải tôi tự truy cập tài khoản Kaggle. Xem số đầy đủ trong
`V3_SCORE_COMPARISON_FOR_V4.csv` và `V3_DIAGNOSIS_FOR_V4.json`.

**Không có bằng chứng một lỗi crash hoặc sai thứ tự ID làm mất điểm. Vấn đề chính là lựa chọn model,
độ đa dạng của tín hiệu và cách phân bổ thời gian.**

### Những gì thực sự có tác dụng

- Ablation digit TE đạt **0.947912**, raw đạt **0.945847** trên cùng tuning folds: tăng khoảng **0.002065**.
- Cả ba booster đều chọn digit TE. Không có lý do quay về raw-only làm hướng chính.
- LightGBM là baseline mạnh và hiệu quả nhất hiện có theo ảnh public của bạn.

### Những giới hạn đã thấy

1. **Lợi thế ensemble rất nhỏ.** Tree mix hơn LightGBM trên SELECT khoảng 0.000127, nhưng AUDIT chỉ hơn
   **0.0000205**. Bootstrap 95% CI của delta là **[-0.000328, +0.000345]**, bao gồm 0.
   Public của ensemble thấp hơn LightGBM 0.00018 là phù hợp với việc mức tăng nội bộ chưa chắc chắn.
   Không coi một public score đơn lẻ là bằng chứng mọi ensemble đều kém.
2. **Ba booster quá giống nhau.** Pearson correlation OOF final: CatBoost–XGBoost 0.988414,
   CatBoost–LightGBM 0.987828, XGBoost–LightGBM 0.989884. Thêm các cây tương tự khó tạo bước nhảy lớn.
3. **Spline bổ sung diversity nhưng quá yếu.** Public 0.94475; equal mean kéo cả model này vào nên yếu hơn LightGBM.
4. **35 trials chỉ là trần.** Thực tế CatBoost hoàn tất 3 trial, còn 2 trial chờ; XGBoost và LightGBM mỗi loại 7.
   CatBoost chưa ra khỏi phần warm start/startup. Tăng con số trials mà giữ timeout không khiến nó chạy đủ.
5. **CatBoost chiếm nhiều thời gian.** Development + final CatBoost mất **3 giờ 35 phút**, chưa tính tuning.
   V3 chạy CPU; bật accelerator trong UI không làm đoạn code đó dùng GPU.
6. **Final V3 là fold average.** Từng model cuối học 80% train rồi lấy trung bình dự đoán; chưa có một lần fit
   bổ sung trên đúng 100% train để so sánh với fold average.
7. **Encoder cũ tạo TE cho cả một số cờ làm sạch hằng.** Điều này có thể thêm nhiễu theo inner-fold prior.
   V4 bỏ constant keys và không đưa mọi cờ invalid vào key bank. Đây là sửa nhỏ, không khẳng định nó giải thích toàn bộ khoảng cách điểm.

Khoảng cách từ 0.95119 tới 0.953 là **0.00181**. Cần thêm tín hiệu hữu ích, không chỉ một điều chỉnh trọng số nhỏ.

## 2. Các nguồn công khai đã đọc và học được gì

Đọc source public qua Kaggle kernel pull; không chạy code tải về và không sao chép submission của người khác.
Không truy cập được toàn bộ leaderboard; các điểm dưới đây là tác giả/title báo cáo, chưa xác minh độc lập.

| Nguồn | Thông tin dùng để thiết kế |
|---|---|
| [Megayak — Per-Value + Digit TE, V15](https://www.kaggle.com/code/megayak/s6e11-per-value-digit-te-shallow-tree-stack) | Báo cáo public tới khoảng 0.95226 ở một version. Token keys, pooled token rates, GLM và boosting từ GLM; refit toàn dữ liệu. Nhánh LM cần artifact riêng |
| [Goodpjw — Part 12, V16, title 0.95298](https://www.kaggle.com/code/goodpjw2008/s6e11-part-12-wide-stack-2nd-lm-lb-0-95298) | Wide stack gồm rất nhiều thành phần. Residual MLP 128/512 bổ sung cho GLM/tree. Không thể đồng nhất pipeline này với vài model train trong 20 giờ |
| [Lazyyeou — Digit-Trie TE, Joint GLM & Nested Stack, V5](https://www.kaggle.com/code/lazyyeou/s6e11-digit-trie-te-joint-glm-nested-stack) | Token keys, bagging seed của encoding, GLM, full refit; có cả phần dùng public OOF banks |
| [Nilanjan — 96-Key Digit-Trie + GPT-2, V8](https://www.kaggle.com/code/nilanjansaha123/96-key-digit-trie-gpt-2-full-refit-hybrid) | Tách các cách biểu diễn số, giữ khác biệt dạng văn bản, phối hợp full refit và fold predictions |
| [Ektarr — RealMLP Stacking, V4](https://www.kaggle.com/code/ektarr/lb-0-95121-realmlp-stacking) | Đối chiếu nhánh cây/encoding/MLP đã dùng tham khảo ở V3 |
| [Yekenot — RealMLP PyTorch, V28](https://www.kaggle.com/code/yekenot/ps-s6-e11-realmlp-pytorch) | Đối chiếu cách triển khai neural tabular bằng PyTorch; V4 dùng residual MLP riêng, không gọi đó là RealMLP |
| [Masaya — GPT-2 target-first, V2](https://www.kaggle.com/code/masayakawamata/s6e11-gpt-2-target-first-classifier-cv-0-9500) | Source báo cáo khoảng **60,3 giờ training + 61,6 giờ scoring**. Notebook chủ yếu nạp artifacts. Không phù hợp để tái train đầy đủ trong quota 20 giờ |

Một số link cũ trả 403/404; không dùng phần không đọc được làm bằng chứng. Không tìm được bằng chứng có thể xác minh
để hứa rằng recipe tự train của V4 chắc chắn vượt 0.953. Những lời giải cao hơn thường có thêm nhiều model/LM và artifacts.

## 3. Thiết kế đã triển khai trong V4

### Dữ liệu và feature

- Giữ cleaning có kiểm soát; không tự xóa outlier hoặc oversample. Số dư âm được giữ nếu hợp lệ.
- Đọc thêm các cột số liên tục dưới dạng text để giữ cách CSV biểu diễn phần thập phân.
- Value/digit/token keys, một số pair keys được định trước; không quét target trên SELECT/AUDIT để chọn cặp.
- GPT-2 **tokenizer** chỉ chuyển chuỗi số thành token. Không tải/train mô hình GPT-2 124M tham số.
- Pooled decimal encoding chia sẻ thống kê giữa các trường phù hợp, có smoothing.
- Inner cross-fitting theo split không phụ thuộc nhãn, giữ các hàng duplicate trong cùng nhóm; prior cũng loại hàng/group đang mã hóa.
- Median/scaler fit trong training fold. Vocab và count mặc định dùng train+test **không nhãn**, được khai báo trong manifest.
  Đây là feature transductive cho competition; có thể tắt `TRANSDUCTIVE_COUNTS` trước một thí nghiệm mới.

### Model

1. GLM/logistic trên TE logits, pooled features, counts và raw features đã scale.
2. LightGBM, XGBoost và CatBoost bắt đầu từ logit của GLM, học phần sai còn lại.
3. Hai residual MLP: 128–128 và 512–512, dropout tương ứng 0.3/0.4. Output ban đầu bằng GLM.
4. Hai bag dùng smoothing 20/100 cùng seed khác nhau; đây là hai view/seed, không phải 2 lần fit giống hệt nhau.
5. Optuna riêng cho ba booster, search tập trung quanh cây nông, tối đa 12 trials và 30 phút mỗi study.
6. XGBoost, CatBoost và MLP dùng GPU; LightGBM và GLM dùng CPU.

Các phép offset đã được kiểm tra: LightGBM/CatBoost cộng margin của GLM một lần; XGBoost dùng `base_margin` một lần.
Tham khảo [LightGBM API](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html),
[XGBoost prediction](https://xgboost.readthedocs.io/en/stable/prediction.html),
[CatBoost Pool/baseline](https://catboost.ai/docs/en/concepts/python-reference_pool).

### Validation và chọn submission

- Giữ split FIT/SELECT/AUDIT của V3 để đối chiếu. AUDIT đã được xem ở các lần trước nên là kiểm tra nội bộ,
  không phải holdout external hoàn toàn mới.
- Mỗi outer fold có inner split riêng để chọn số cây/epoch, rồi refit outer training; không early-stop bằng outer validation.
- Trên development, fit thêm 100% FIT. So sánh fold average, 50/50 và full refit trên SELECT.
- Tạo logistic stack, rank-logit stack, ExtraTrees và các blend kéo về anchor.
- Chỉ thay anchor trong `submission.csv` khi challenger tăng ít nhất 0.00015 và cận dưới bootstrap 90% trên SELECT >0.
  Đây là **quy tắc thận trọng**, không phải kiểm định đã hiệu chỉnh mọi selection bias.
- Đóng băng lựa chọn trước AUDIT. Luôn xuất cả challenger và anchor để bạn thấy sự khác biệt.
- Cuối cùng tạo full-train OOF, fit thêm model trên 100% train, áp đúng kiểu phối hợp đã chọn.

OOF sau tuning và điểm meta được tính trên dữ liệu đã dùng phát triển không được gọi là điểm external độc lập.
Không dùng nhãn test hoặc public score để tự chỉnh trọng số trong notebook.

## 4. Ngân sách và khả năng tiếp tục

Theo [tài liệu Kaggle](https://www.kaggle.com/docs/notebooks), một phiên CPU/GPU tối đa 12 giờ.
20 giờ quota còn lại không làm tăng giới hạn này.

V4 đặt `SESSION_HOURS=10.5`, kiểm tra ngân sách trước các bước dài và lưu prediction sau từng component.
Nếu thời gian còn lại không đủ theo ước lượng, notebook dừng có kế hoạch với `status.json = PAUSED`.
Phiên sau chỉ train các component chưa xong. Kiểm tra ngân sách là mềm; một fit bất thường quá lâu hoặc OOM vẫn có thể làm phiên lỗi.

Default full: 5 folds, 2 bags, 6 families, development/final CV và refit: **144 prediction components**.
Chưa có phép đo full CUDA để hứa thời gian hoàn thành. Không cần cố tiêu hết 20 giờ; dùng log thực tế để biết phần còn lại.
Output V3 được tái sử dụng, tránh lặp lại gần 9 giờ CPU cũ.

Checkpoint gắn fingerprint của dữ liệu, code, config, tokenizer, versions và V3 predictions.
Sai ID/hash sẽ bị từ chối. Log/curve phiên trước được giữ trong `history/`.
Resume ở mức model/component hoàn tất; chưa resume từ giữa một epoch hoặc giữa một cây đang train.

## 5. Kế hoạch đánh giá sau khi chạy

1. Xác nhận status COMPLETE, GPU đúng loại, V3 được load, số component đủ.
2. Xem GLM và residual boosters có hơn anchor trên SELECT/AUDIT không; xem cả AUC/AP và độ lệch giữa các fold.
3. Kiểm tra MLP có cải thiện blend hoặc chỉ thêm tương quan cao; không giữ trọng số cao vì tên model mới.
4. So sánh fold/refit/hybrid đã chọn; không mặc định 100% refit luôn thắng.
5. Đọc lựa chọn được freeze, CI và challenger; chênh nhỏ vẫn có thể đảo trên public/private.
6. Nộp file đã chọn, ghi rõ public score và giữ `debug_bundle.zip`. Mốc >0.953 chỉ được xác nhận bằng kết quả thật.

## 6. Phạm vi kiểm thử bàn giao

Xem `KIEM_THU_V4.json`: chạy toàn pipeline với ngân sách nhỏ trên dữ liệu giả và mẫu debug thật 5.000 dòng của bạn;
kiểm tra reuse V3, pause/resume, 2 bags, chống target leakage và offset của 3 booster.
Không dùng điểm của mẫu 5.000 dòng để dự đoán leaderboard. Chưa có đầy đủ CSV competition ở máy này và chưa chạy CUDA local.
Notebook bàn giao chỉ có code/tiêu đề, không chứa output mô phỏng.
