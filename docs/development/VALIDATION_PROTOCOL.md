# Validation và cách đọc score

Current là [V11](../guides/V11_FINAL_GUIDE.md); V10.1.1 giữ riêng cho run cũ. Không ép mọi version vào split V3 hoặc luôn gate về V4; chọn protocol theo lineage của từng nhánh.

## Private leaderboard đã mở: đánh giá hậu kiểm

Snapshot [01/12/2026](../OUTPUT_RESULTS.md) có cả public/private từ PDF người dùng. Ghi đúng submission/dòng, không gộp file trùng tên hoặc đồng nhất tên notebook Kaggle với repo version. Private chỉ dùng báo cáo kết quả hậu kiểm của lần thi; không chọn lại weights, zones, model hay threshold bằng private scores rồi gọi đó là holdout độc lập. So sánh candidate-baseline riêng trong từng cột; public-private gap không phải train-test gap và không đủ xác định nguyên nhân overfit. Không có nhãn private thì không tạo paired CI hay AP private. Điểm file V11 không tự chứng nhận exact release/FULL artifacts.

## Ba phạm vi khác nhau

| Hướng | Prediction hợp lệ để học/chọn | Giới hạn |
|---|---|---|
| V3/V4/V5/V6/V8 cached team bank | Role IDs/labels/folds phải khớp contract producer | Historical AUDIT đã dùng trong phát triển; cached test policy có thể khác training size |
| V10 fresh bank | DEV base crossfit, meta-CV; SELECT chọn recipe/policy; freeze rồi mới báo AUDIT | Base OOF conditional on global training-side HPO, không phải fully nested base-HPO estimate |
| V7 public reproduction | Test predictions + exact ID/hash/rank/byte replay | Test-only file không có genuine OOF; không suy ra score own training hoặc tune meta bằng fabricated OOF |

LONG có protocol whole-pipeline/nested riêng, xem [scope](../../reports/long/IMPLEMENTATION_SCOPE.json). Tabular Lab có FIT/reference/full inference khác nhau, xem [guide](../guides/TABULAR_LOCAL_GUIDE.md). Không trộn các role regimes chỉ vì số dòng giống nhau.

## Trước model/ensemble

1. Xác minh raw CSV gốc, schema, target, IDs/order, hashes và duplicate groups. Reconstructed canonical chỉ cho diagnostic ghi rõ, không thay final raw input.
2. Vocab/target-free transforms có thể có scope riêng được ghi trong manifest; target rates/prior/teacher/scaler chỉ học training side của fit hiện tại. Row/fold đang đánh giá không góp nhãn của nó vào encoder hay teacher.
3. Inner validation chọn params/rounds/epochs; ghi mọi trial fail và ngân sách thật. Nói rõ khi outer base OOF conditional on HPO. Crossfit encoding không tự làm teacher fitted in-sample thành OOF.
4. Residual learners nhận đúng training offset và prediction offset: LGB predict cộng teacher raw margin, XGB nhận base_margin. Kiểm test exclusion nhãn và parity trước HPO lớn.
5. Merge predictions one-to-one theo ID, đối chiếu y/role/fold/coverage/source/data hashes. Đủ rows không tự chứng minh OOF đúng.

## Chọn và báo kết quả

So best single với probability/rank/family means trước greedy/ridge/stack. Đo contribution/drop-family trên cùng split; correlation thấp không đủ để giữ model. Freeze recipe, inference policy, postprocess và selection rule trước AUDIT. Không sửa lại theo AUDIT rồi gọi lần đo đó độc lập.

ROC-AUC là metric thi; AP, logloss/Brier, positive counts, fold variance và paired delta/CI bổ sung cách đọc. Nếu có class sampling/weights, ghi prior/IPW convention; threshold/F1 không thay AUC. Zero fraud trên FIT không chứng minh zero trên validation/test.

Historical gates giữ anchor là hành vi của V4/V5/V8. Current V10 chọn từ bank mới, có single candidate và alpha0/zone-none để bỏ correction không hữu ích; main không cần V4. Không dùng “anchor phải được giữ” làm quy tắc áp vào mọi nhánh.

Final V10 sau frozen AUDIT: all-train retune/crossfit/full refit, refit weights của recipe đã khóa và replay policy. Không báo lại AUDIT bằng final models đã học nhãn AUDIT. Kiểm model manifests đủ members/training rows và CSV ID/rank roundtrip.

## Bằng chứng cần lưu

Mỗi số có version/variant + scope (`hpo_validation`, `select`, `audit`, `public`) + mode + source. Public từ ảnh ghi `user_screenshot`, không mô tả là API queried. Unknown giữ null/absent.0.95726 reproduction không điền vào own training. Smoke pass không thay FULL COMPLETE.

Không lấy chênh AUC của hai split khác nhau làm paired gain, không tune lặp theo public, không hứa private score từ public. Record dataset/role reuse và adaptive development history, kể cả với split mới trong current. [Template](../../reports/experiments/TEMPLATE.json) · [Registry](../../reports/experiments/registry.json).
