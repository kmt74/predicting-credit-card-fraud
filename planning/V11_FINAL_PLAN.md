# V11 — Tổng hợp pipeline riêng của nhóm

Chốt ngày30/11/2026. [Notebook](../notebooks/v11_own_final_pipeline_no_llm.ipynb), [cách chạy](../docs/guides/V11_FINAL_GUIDE.md). V7 đã gỡ vì là prediction reproduction của người khác; số đó không thuộc kết quả nhóm. Học kỹ thuật có nguồn không đồng nghĩa nhập prediction của nguồn đó.

## Thành phần giữ và lý do

| Nguồn nội bộ | Giữ trong V11 | Điều chỉnh |
|---|---|---|
| V3/V4 | Precision/lexical/digit/pooled features, GLM, boosting và full refit | Train lại từ raw; không nhập tokenizer, cached prediction hoặc giữ V4 làm main mặc định |
| V5 | Bài học representation/early stopping và contribution ngoài solo score | Neural OFF mặc định; TabM FP32 có thể bật trước một run mới |
| V6.2 | Inner-crossfit encoder/teacher, residual offset chính xác | Teacher rich và exact control tách cache; không dùng in-sample margin giả OOF |
| LONG | Hierarchical shrinkage, sparse spline/OHE, bagged greedy và family ablation | Chỉ đưa các phần đã triển khai/test; không tuyên bố worker phân tán hoặc EBM/negative-mining đã nằm trong V11 |
| V8 own | Capped rank continuation, tail shrinkage, xác nhận correction | Chỉ từ prediction riêng; không ép zero-zone xuống đáy; postprocess có gate và fallback alpha0/zone-none |
| V10.1.1 | Fresh roles/bank, HPO/CV/full refit, hashes/resume/log và discovery đúng root | OUT/revision V11 mới; không tái sử dụng V10 HPO như kết quả của teacher/features mới |

## 1. Data và feature

Giữ CSV dạng string để bảo toàn exact values và phần lẻ. Hash/schema/ID/order, duplicate groups và roles được kiểm. DEV/SELECT/AUDIT khoảng90/5/5, vocab target-free trên train+test; rates/counts/priors/knots/OHE/scaler fit trên training side.

Views: raw; exact/digit; joint/pooled/counts; hierarchical exact→cent/magnitude→parent; sparse additive spline trên6continuous columns + rare-OHE/cyclic/domain controls. Smoothing/parent strengths là recipe/config, không fit theo test label.

## 2. Model bank mặc định14recipes

5GLM: exact, digit_s5, joint_s50, joint_s200, hierarchical_s50. Một sparse spline/OHE logistic additive.4LGB: raw, digit, residual-exact-teacher, residual-rich-teacher. Một residual XGB rich.2CatBoost native/encoded. Một global-query pairwise XGB ranker.

TabM encoded PLE FP32 là recipe15 tùy chọn, OFF mặc định. Không mặc định nhiều model/epochs hơn sẽ tốt. Có single-model candidate và exclude-family để các model yếu không bắt buộc góp vào final.

**Ưu tiên teacher:** run V10 cũ có GLM joint HPO~0.95171 so exact~0.94524 trên cùng inner split. Điều này gợi ý teacher rich đáng thử, chưa chứng minh residual sẽ tăng. V11 có cả LGB exact-vs-rich với cùng feature view; teacher và encoder đều crossfit. Cache key chứa teacher view, predict reapply offset đúng. [Evidence cũ](../reports/v10_1/archive_recovery.json).

## 3. HPO, confirmation và budget

FULL tối đa8trials/model,15phút search/model,5base folds,3inner encoding/teacher folds, tối đa6000boosting rounds. Epoch cap40 nếu bật TabM. Early stopping chọn budget; sparse logistic kiểm convergence. Cả DEV và final full-data có tuning/refit. Time caps là soft, không phải benchmark T4 hoặc cam kết kịp deadline.

Không thêm broad SMOTE/focal/mining/EBM hay foundation models vào default chỉ để có nhiều tên. Những ablation đó là phần sau nếu bank đã đủ bằng chứng và còn compute. Nếu thời gian còn ít, giảm cấu hình trước run mới hoặc tiếp tục run V10 đang tiến triển; không đổi release giữa resume.

## 4. Ensemble và correction

DEV conditional OOF: singles, probability/rank/family-balanced means, greedy, stratified bagged greedy, regularized rank-logit ridge; thêm rank candidates bỏ từng family. Meta-CV chọn shortlist theo loại recipe, SELECT chọn fold/full/half inference.

Sau base recipe/policy: cross-SELECT correction layer chọn alpha/mode trên training folds, đánh giá held-out folds, ghi delta/stability/CI90 từ fold bootstrap. Gate cần mean gain dương, CI lower>0 và ít nhất80%fold tăng; không qua thì giữ base ensemble mới, không về V4. Default modes none/soft, không hard-zero rule.

Gate này **conditional** trên base recipe đã chọn bằng SELECT, các fold estimates tương quan; không gọi fully independent nested CV. AUDIT chỉ report sau freeze, kể cả số fraud trong zone. Public không chọn weights; test không có nhãn.

## 5. Final, output và debug

Sau AUDIT: all-train retune, crossfit và full refit mọi member đã cấu hình; refit weights của frozen meta recipe, cap/zone boundaries trên full train rồi replay. Không báo AUDIT bằng final models đã học nhãn AUDIT.

Xuất main, before-correction, additive, fold/full ensemble và từng member; bank theo ID; HPO/fold/model hashes; weights/bag weights, family-drop/meta-CV, correction gate, feature/backend và refit manifests. Dense matrices ở RAM, cache bounded; best/last checkpoint và completed-fit resume; debug bundle nhỏ, không ghi lặp dense design để làm đầy disk.

## Đã triển khai và chưa chứng minh

Các thành phần trên đã có code và test; smoke trên raw original sample không phải full competition training. Chưa có V11 public/private score. Chưa triển khai fully nested base-HPO toàn pipeline, distributed workers, learned MoE hay optional source-transfer. Không gán kết quả0.9555/0.956 từ mục tiêu hoặc score của người khác.
