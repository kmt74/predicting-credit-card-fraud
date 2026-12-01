# Historical T03 — Vì sao ensemble V3 thua LightGBM trên public

> Đây là phân tích lịch sử dựa trên V3, không còn là deliverable T03 hiện hành. T03 đã được chuyển sang V4 output; xem [báo cáo T03 V4](../V4/T03_ENSEMBLE_ANALYSIS.md).

> **Bổ sung private ngày 01/12/2026:** kết luận dưới đây chỉ phản ánh dữ liệu có ở lần viết trước. PDF mới cho LightGBM public/private **0.95119/0.94763**, tree-mix **0.95101/0.94791**, logistic C1.0 **0.95098/0.94790**. Tree-mix và logistic thua public nhưng hơn private lần lượt **0.00028/0.00027**. Vì vậy không còn dùng hướng suy giảm SELECT/AUDIT/public để kết luận ensemble không có giá trị trên private hoặc chứng minh gain thật bằng 0. Các CI nội bộ và rủi ro selection cũ vẫn giữ nguyên; chưa có private CI. Xem [báo cáo cập nhật](../../../docs/OUTPUT_RESULTS.md) và các dòng S34/S37/S40 của [nguồn](../../leaderboard/2026-12-01/submissions.json). Đây là cập nhật hậu kiểm, không sửa metric gốc.

Ngày phân tích: **30/11/2026**. Owner T03: Châu Nguyễn Tố Trinh; review: Khúc Minh Tiến.
Câu hỏi của task: vì sao tree mix đạt public **0.95101** trong khi LightGBM đạt **0.95119**, dù SELECT của ensemble cao hơn.

Nguồn: bảng SELECT/AUDIT/correlation/frozen choice trong thư mục này, bảng public từ ảnh người dùng
([V3_SCORE_COMPARISON_FOR_V4.csv](../../history/V3_SCORE_COMPARISON_FOR_V4.csv)), và code ensemble trong
[notebook V3](../../../notebooks/v3_baseline.ipynb) cell "pipeline_12". Public từ ảnh, không query lại tài khoản Kaggle.

## TL;DR

Ensemble V3 không có bằng chứng gain thật so với LightGBM. Lợi thế SELECT **+0.000127** của tree_mix_0.25
suy giảm dần khi tập chấm càng độc lập — AUDIT **+0.000021**, public **−0.000180** — và CI95 của delta trên
AUDIT là **[−0.000328, +0.000345]**, chứa 0. Điểm SELECT cao hơn là kết quả của việc chọn candidate/weights
trên chính SELECT trong một tập ~19 candidate khác nhau vài chục µAUC (những cặp mà SELECT không phân biệt
được), không phải tín hiệu ensemble tốt hơn. Không có biến thể ensemble nào của V3 vượt LightGBM trên public.

## 1. Số đối chiếu SELECT → AUDIT → public

Delta AUC so với LightGBM trên từng tập (dấu dương = hơn LightGBM):

| Candidate | Δ SELECT | Δ AUDIT | Δ public | Public |
|---|---:|---:|---:|---:|
| tree_mix_0.25 (submission V3) | **+0.000127** | +0.000021 | **−0.000180** | 0.95101 |
| tree_d8_l64 (ExtraTrees stack) | +0.000098 | −0.000130 | −0.000230 | 0.95096 |
| logistic_C1.0 | −0.000001 | −0.000059 | −0.000210 | 0.95098 |
| logit_mean | −0.000355 | −0.000373 | −0.000640 | 0.95055 |
| mean | −0.000537 | −0.000504 | −0.000850 | 0.95034 |
| catboost | −0.000716 | −0.000949 | −0.000930 | 0.95026 |
| spline | −0.005659 | −0.005829 | −0.006440 | 0.94475 |

Hai candidate duy nhất vượt LightGBM trên SELECT (tree_mix, tree_d8_l64) đều âm trên AUDIT/public.
Rank consistency với public trên 10 candidate có điểm ảnh: Kendall **SELECT→public 0.764** so với
**AUDIT→public 0.944** — bảng SELECT đảo thứ tự các cặp gần nhau, AUDIT giữ đúng.

## 2. Ba nguyên nhân có bằng chứng

### H1 — Chọn ensemble bằng argmax trên SELECT, với delta nhỏ hơn noise của SELECT

Cơ chế chọn của V3 (cell `pipeline_12`):

- weights của `weighted_blend` là **grid search trực tiếp trên SELECT AUC** (bước 0.25, tổng 1);
- `best_tree` (ExtraTrees) chọn bằng SELECT AUC;
- `tree_mix_{0.25,0.5}` và `SELECTED = argmax` toàn bảng cũng trên SELECT.

Meta model đúng nghĩa (logistic/ExtraTrees) được fit trên OOF_FIT — phần đó không sai. Sai lệch nằm ở
việc dùng SELECT vừa để tìm weights vừa để chấm winner: argmax của ~19 candidate có noise tương quan
lệch dương ngay cả khi không có gain thật (winner's curse). Bằng chứng định lượng:

- CI95 delta tree_mix−lightgbm trên AUDIT: **[−0.000328, +0.000345]** — độ rộng gấp ~2.7 lần lợi thế SELECT;
- decay monotone SELECT +127µ → AUDIT +21µ → public −180µ đúng như kỳ vọng khi gain thật ≈ 0;
- mọi candidate vượt LightGBM trên SELECT đều thua trên AUDIT/public.

V4 sau này đã thêm rule thận trọng (chỉ thay anchor nếu delta ≥ 0.00015 và cận dưới CI90 trên SELECT > 0);
V3 chưa có bước này nên đã thay LightGBM bằng tree_mix với gain không phân biệt được khỏi noise.

### H2 — Ba booster quá tương quan, và 2/4 thành phần blend yếu hơn LightGBM

- Pearson OOF final: CatBoost–XGBoost **0.9884**, CatBoost–LightGBM **0.9878**, XGBoost–LightGBM **0.9899**;
- SELECT: catboost thấp hơn lightgbm **0.000716**, xgboost thấp hơn **0.000432**;
- `weighted_blend` = 0.25·CatBoost + 0.25·XGBoost + 0.5·LightGBM + 0·spline (grid tự đặt spline weight 0):
  một nửa trọng số nằm ở hai model yếu hơn và tương quan ~0.99 với LightGBM. Với correlation mức đó,
  blend trung bình quay về LightGBM trừ thành phần noise, không tạo tín hiệu mới.

Logistic stack (tuyến tính, fit đúng OOF_FIT) cũng chỉ public 0.95098: vấn đề nằm ở chất lượng/diversity
của base models, không phải thuật toán kết hợp.

### H3 — Spline kéo thấp các blend có nó; tree_mix không dùng spline nên không phải nguyên nhân trực tiếp

Spline public 0.94475, tương quan ~0.956 với ba booster, chiếm 1/4 trọng số đều trong `mean`/`logit_mean`
(public 0.95034/0.95055). Grid weights đã tự loại spline (weight 0) khỏi `weighted_blend`, nên khoảng cách
tree_mix−LightGBM không do spline. Spline vẫn là minh chứng cho giới hạn chung: thêm model yếu chỉ làm
blend tệ hơn khi các model còn lại đã tương quan cao.

## 3. Câu hỏi mở cần OOF/predictions để chốt (notebook T03)

File raw `oof_fit.csv`, `select_predictions.csv`, `audit_predictions.csv` nằm trong output Kaggle V3
(debug_bundle/`results (1).zip`), không commit trong repo. Notebook
[t03_v3_ensemble_diagnosis](../../../notebooks/t03_v3_ensemble_diagnosis.ipynb) tái chạy phân tích khi có
artifact (hoặc khi T01/T02 bàn giao predictions cùng split), đo thêm:

1. Tương quan ExtraTrees stack vs weighted_blend và drop-one từng base model — kiểm tra tree_mix có thêm
   gì ngoài linear blend hay chỉ là shrinkage 0.25;
2. Weight grid tìm bằng inner-CV trên OOF_FIT thay vì SELECT — tách phần bias chọn selection khỏi phần
   chất lượng blend;
3. Residual correlation và AUC của phần dư từng model so với LightGBM — định lượng tín hiệu còn lại ngoài
   LightGBM; kiểm tra thang xác suất sau hiệu chỉnh class weight;
4. Paired bootstrap từng candidate so LightGBM trên SELECT/AUDIT cùng rows.

Kết luận T03 giao cho R03/T06: hướng đáng thử là phương pháp chọn/kết hợp không dùng SELECT để tối ưu
(greedy Caruana trên OOF_FIT, cross-fitted stack), và thêm base model khác họ thay vì booster thứ tư.

## 4. Ghi chú protocol

- Điểm meta/ensemble chỉ hợp lệ khi fit trên OOF_FIT và chấm trên SELECT; AUDIT là kiểm tra nội bộ đã
  được xem từ lần phát triển trước, public là ảnh người dùng.
- Không dùng số này để khẳng định "ensemble luôn kém single"; kết luận giới hạn ở prediction bank V3 với
  3 booster tương quan cao + 1 spline yếu.
- Không có base model nào được train lại trong task này; không có public score mới.
