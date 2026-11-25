# V6 — ưu tiên encoding, GLM và boosting; không LLM

**Bản chạy mặc định tắt neural.** Import [notebook V6](../notebooks/v6_encoded_residual_no_llm.ipynb), Add Input competition S6E11 và output V4 COMPLETE của nhóm, giữ FULL + `NEURAL=False`, Save & Run All. Chọn **CPU** để giữ quota GPU. Internet chỉ dùng cài package còn thiếu.

Mục tiêu 0.9555–0.956 chưa được xác nhận. V6 đã sửa lỗi thiết kế tìm thấy trong V5; không gọi smoke test hoặc một cải thiện validation nhỏ là đã đạt public score đó.

## Pipeline chính

1. Đọc raw CSV; kiểm sample IDs, giữ đúng split FIT/SELECT/AUDIT từ V4. Không đưa ID vào feature.
2. Numeric keys theo số chuẩn: value, cents, integer, tens, tenths, leading digits có độ dài, suffix và interactions cố định. Không biến toàn bộ chuỗi `123.45` thành prefix tùy ý như V5.
3. Crossfit target statistics theo group với các fold độc lập nhãn; pooled empirical Bayes chia sẻ thống kê phần thập phân giữa các cột phù hợp. Count lấy từ train/test không nhãn. Unknown key về prior.
4. Chọn smoothing 5/50/200 trên INNER FIT; GLM dùng Newton–Cholesky, kiểm hội tụ. Train thêm ba additive views với hai seed encoding để giảm nhiễu target encoding.
5. **Residual LightGBM, XGBoost, CatBoost** bắt đầu ở GLM margin. Tối đa 24 trial hoặc 30 phút/họ; refit hai seeds trên FIT rồi toàn train. Có kiểm tra tự động offset chỉ cộng một lần.
6. **Explainable Boosting Machine** thử additive và 12/24 pair interactions, 4 cấu hình; bắt đầu ở GLM. Nếu không tăng INNER AUC ít nhất 0.00002 thì bỏ final refit của họ này. Đọc `ebm/status.json`, không hiểu SKIPPED là lỗi. EBM là thử nghiệm thêm tín hiệu, chưa có chứng cứ chắc thắng GLM.
7. Giữ **từng stream V4** nếu output có submission tương ứng, không chỉ giữ một blend tổng. Thêm các stream V6 đã hoàn tất.
8. Meta CV 5 folds trên SELECT: thử single models, convex AUC blend và anchor-residual stack; chọn/freeze rồi mới tính AUDIT. Final predictions và mọi learned transform đều refit theo stage.

Các booster có init_score/base_margin/baseline khác nhau. V6 xử lý: LGB/Cat cộng offset vào raw prediction; XGB truyền base_margin và **không** cộng lần nữa. EBM truyền init_score qua API của chính model. Tests kiểm sự thay đổi score đúng +1 khi tăng offset +1.

## Blend mới hoạt động thế nào

**Convex AUC blend:** tối ưu trực tiếp ROC-AUC trên meta-training folds bằng tìm kiếm tuần tự. Trọng số không âm, tổng bằng 1, anchor ít nhất 50%; thử logit và rank-logit. Mỗi meta-validation fold hoàn toàn không tham gia tìm weight của fold đó. Tối ưu AUC rời rạc có thể overfit, nên không dùng toàn SELECT để tìm weight rồi báo chính score đó như CV.

**Anchor-residual stack:** bắt đầu ở logit anchor, chỉ học phần chênh lệch giữa từng stream và anchor. Thêm correction cho vùng nằm trên phân vị 95% score anchor; ngưỡng này fit trên meta-training fold. Có regularization, clipping feature và giới hạn hệ số. Cấu hình được chọn bằng meta CV, rồi refit trên toàn SELECT. Rank transform dùng CDF của meta-training, không xếp rank bằng nhãn test.

**Điều kiện thăng hạng:** SELECT CV delta ≥0.00015, CI90 bootstrap delta >0 và ít nhất 80% meta folds tăng AUC. Nếu trượt, `submission.csv` là anchor, `accepted=false`. `submission_challenger.csv` vẫn xuất để xem thử nghiệm nhưng không được gọi là đã thắng. Bootstrap sau search không sửa hết thiên lệch chọn model.

So với V5, điều kiện này chặt hơn và stream bank giữ model tốt của V4. Không chọn bằng public LB. AUDIT đã được xem trong V3–V5/debug; chỉ là kiểm tra nội bộ tái sử dụng, không phải holdout mới.

## Neural chỉ là tùy chọn

Giữ `NEURAL=False` cho lần chạy chính. Không cần PyTorch/TabM/GPU để chạy engine chính. Nếu muốn ablation thêm:

- Đổi `NEURAL=True` **từ đầu run mới**, chọn T4 ×2.
- GPU 0: **TabM chính thức 0.0.3**, 32 members; GPU 1: CNN học chuỗi **số** của sáu cột numeric, alphabet cố định 14 ký hiệu.
- Cả hai dùng encoded features + GLM offset, output correction khởi tạo bằng 0; không lặp lại thiết kế neural raw-only của V5.
- 24 trial/họ, tối đa 80 epochs; record best từ epoch 1. Minimum 8 epochs chỉ trì hoãn việc dừng, không loại checkpoint sớm.
- EMA và model thường được đánh giá trong INNER. Chỉ refit hai seeds nếu có INNER improvement so với GLM epoch 0; không cải thiện thì SKIPPED.
- Không gọi GPT, API LLM, tokenizer hoặc pretrained model. TabM/CNN đều supervised từ đầu. Không có prediction cộng đồng.

## Thời gian, memory và resume

Trần mỗi phiên 10.5 giờ, tổng 26 giờ qua các phiên; chưa benchmark full Kaggle nên đây là ngân sách, không phải cam kết hoàn thành. EBM và encoding có thể tốn CPU dù không train neural. Một trial CPU không thể dừng chính xác giữa cây; phần đang chạy có thể vượt soft deadline, nên có dự phòng trước session end.

`PAUSED`: Save output, Add Input **toàn bộ v6_run** phiên trước, giữ competition và V4, chạy cùng notebook. Nếu có nhiều V6 output, đặt `RESUME_FROM` tới thư mục chứa `contract.json` mới nhất. Giữ source/config/package versions và input hashes. Completed transforms/trials/predictions được reuse; trial CPU bị kill giữa chừng phải chạy lại. Neural lưu optimizer/scaler/RNG/batch/epoch và EMA. TPE sampler khởi tạo seed lại khi resume, nên chuỗi trial có thể khác một phiên liên tục.

Không đổi NEURAL, smoothing, trial count hoặc seed giữa run. Muốn cấu hình khác, dùng output directory mới. `keybank.joblib` và các transformer là artifact do pipeline tự tạo; chỉ resume output của nhóm tin cậy.

## File cần lấy

- **Main:** `v6_run/submission.csv`, chỉ khi `status.json` là COMPLETE và smoke=false.
- **Thử nghiệm:** `submission_challenger.csv`, `submission_v6_*.csv`; đối chứng `submission_anchor.csv`.
- **Phân tích:** `chosen_encoding.json`, `design/tuning.json`, từng họ `chosen.json`, `trials.json`/Optuna DB; `component_select_metrics.csv`, `frozen_selection.json`, `audit_report.json`, `prediction_bank.npz`.
- **Lỗi/resume:** `status.json`, `logs/`, `sessions/`, `runtime_contract.json`, toàn bộ output.

Nếu main vẫn bằng anchor, pipeline **chưa thắng V4**. Không submit lại anchor rồi coi đó là kết quả mới. Gửi output đầy đủ để tìm nhánh nào tăng/giảm và tránh đoán từ một ảnh leaderboard.

## Cơ sở lựa chọn và kiểm tra

Đã đọc source cộng đồng [Den Pugovkin — Train, Verify, Submit](https://www.kaggle.com/code/denpugovkin/s6e11-train-verify-submit): digit/value target encoding và shallow trees; [megayak](https://www.kaggle.com/code/megayak/s6e11-per-value-digit-te-shallow-tree-stack): pooled statistics và nhiều views. Chỉ lấy ý tưởng tabular, không dùng các LM members hoặc predictions ngoài nhóm.

[InterpretML](https://interpret.ml/docs/ebm.html) mô tả EBM là additive boosting có pair interactions; [API chính thức](https://interpret.ml/docs/python/api/ExplainableBoostingClassifier.html) có init_score cho fit và predict. [TabM chính thức](https://github.com/yandex-research/tabm) dùng cho tùy chọn neural; V6 không gọi biến thể tự viết V5 là TabM.

Xem [debug V5](V6_DEBUG_FINDINGS.md) và [báo cáo kiểm tra](../reports/v6/LOCAL_TEST_REPORT.json). Không có nguồn đã kiểm chứng bảo đảm pipeline không LLM này đạt 0.9555.
