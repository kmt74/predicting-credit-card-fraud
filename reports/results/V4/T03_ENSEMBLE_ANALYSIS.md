# T03 — Chẩn đoán ensemble từ V4 output

Owner: Châu Nguyễn Tố Trinh (@24021647). Report dùng metrics V4 đã lưu trong repo và đã chạy notebook trên raw predictions trong archive V4 local. Archive bị gitignore và không được commit; muốn tái lập cần có V4 COMPLETE output tương ứng.

## Bổ sung leaderboard ngày 01/12/2026

PDF mới xác nhận logistic-rank lịch sử S26 đạt **public 0.95146/private 0.94845**; XGBoost S03 đạt **0.95121/0.94828**, LightGBM V4 S23 đạt **0.95119/0.94823**. Rank-meta hơn các singles hiển thị trên cả hai cột. Tuy nhiên, không gán điểm S26 cho frozen `a1.0|logistic_logit`. S28/S30 challenger/main có **0.95157/0.94846**, nhưng tên file và điểm chưa chứng minh recipe; vẫn cần CSV hash và run contract. Mức tăng private của S28 so rank chỉ **0.00001**, không đủ để kết luận về ý nghĩa thống kê. [Báo cáo và kết luận chung](../../../docs/OUTPUT_RESULTS.md), [42 observation](../../leaderboard/2026-12-01/submissions.json). Số SELECT/AUDIT và bootstrap dưới đây được giữ nguyên.

## Kết luận ngắn

V4 đóng băng `a1.0|logistic_logit` theo SELECT. Candidate này chỉ hơn V4 `a0.5|logistic_rank` khoảng **0.000071 AUC trên SELECT** và **0.000019 trên AUDIT**. Mức chênh nhỏ, AUDIT là dữ liệu development đã được xem, và không có public score cho `a1.0|logistic_logit` trong V4 run summary. Không thể dùng public score của submission logistic-rank để kết luận về logistic-logit.

Các V4 base streams tương quan rất cao: pairwise Pearson khoảng **0.99770–0.99963** trên development OOF; final predictions khoảng **0.99782–0.99968**. Đây là bằng chứng diversity thấp giữa các stream V4, không phải bằng chứng rằng ensemble không thể có gain nhỏ.

## So sánh trên cùng V4 output

| Candidate | SELECT AUC | SELECT AP | AUDIT AUC | AUDIT AP |
|---|---:|---:|---:|---:|
| `a1.0|logistic_logit` — frozen selection | **0.95333258** | **0.55132496** | **0.95120451** | **0.53732621** |
| `a0.5|logistic_rank` — logistic-rank counterpart | 0.95326188 | 0.55094855 | 0.95118556 | 0.53694391 |
| `a0.5|single::v4_xgboost` — best V4 single on SELECT | 0.95320572 | 0.55089462 | 0.95092623 | 0.53604043 |
| `a0.5|single::v4_lightgbm` | 0.95318878 | 0.55086582 | 0.95097153 | 0.53601051 |
| `a0.0|single::v3_lightgbm` — frozen rule anchor | 0.95211479 | 0.54229637 | 0.95038321 | 0.52966542 |

`a1.0|logistic_logit` so với `a0.5|logistic_rank`: ΔAUC **+0.00007070 SELECT**, **+0.00001895 AUDIT**. So với best V4 single trên SELECT (`v4_xgboost`), delta là **+0.00012687 SELECT** và **+0.00027829 AUDIT**.

Hai baseline không được nhập làm một:

- `frozen_selection.json` chọn `a1.0|logistic_logit` so với anchor `a0.0|single::v3_lightgbm`. Stored SELECT bootstrap: ΔAUC +0.00121780, CI95 [+0.00060816, +0.00173683], positive fraction 1.0.
- `a0.5|logistic_rank` là recipe counterpart của `submission_logistic_rank.csv`; đây không phải anchor được dùng trong frozen selection.

`audit_uncertainty.json` cũng so selected candidate với frozen V3 LightGBM anchor: ΔAUDIT +0.00082130, CI95 [+0.00024870, +0.00148993], positive fraction 0.995. Các interval này conditional sau selection, không multiplicity-corrected; AUDIT là reused historical development data, không phải test set mới.

## Tái chạy trên raw V4 predictions

Notebook được chạy hoàn chỉnh trên V4 COMPLETE trong `ver4_output.zip` (SHA-256 `37dfd657460ce282a680e9dc80c8264365693b9db3f1439aefce8560fc3586d8`, run key `951bc26c8c118240cb5e33a4c466a89f2b889fb2c5078a3eda2ce9d8df0a48d7`). Input có 419,976 FIT OOF, 139,992 SELECT và 139,992 AUDIT rows cùng sáu V4 base streams. Với 2,000 stratified paired row-bootstrap resamples, so sánh trực tiếp frozen `a1.0|logistic_logit` với `a0.5|logistic_rank` cho:

| Split | ΔAUC | CI95 | Bootstrap samples có Δ > 0 |
|---|---:|---:|---:|
| SELECT | +0.00007070 | [-0.00001184, +0.00015483] | 0.9535 |
| AUDIT | +0.00001895 | [-0.00007544, +0.00011130] | 0.6560 |

Cả hai khoảng đều chứa 0; đây không phải bằng chứng chắc chắn về gain. Resampling theo hàng không gom cụm duplicate IDs, CI không hiệu chỉnh cho selection, và AUDIT vẫn là dữ liệu development đã xem. Kết quả không đổi frozen candidate hay tạo public-score estimate mới.

## Diễn giải

1. Có gain điểm nội bộ nhỏ so với V4 logistic-rank recipe và V4 singles trên bảng metrics cùng run; paired bootstrap trực tiếp cho thấy CI của đúng cặp logistic-logit/logistic-rank vẫn chứa 0.
2. Không thể gọi `a1.0|logistic_logit` là public winner. V4 [run summary](./RUN_SUMMARY.md) ghi public score chưa đo; điểm của một submission logistic-rank, nếu có ở nguồn ngoài, chỉ thuộc đúng submission đó.
3. V4 component streams rất tương quan. Vì thế việc thêm component không tự đảm bảo thêm tín hiệu độc lập; cần xem marginal/drop-one trên cùng prediction bank và xác nhận lại với OOF T05 trước khi chọn final.

## Notebook và giới hạn tái lập

[Notebook T03 V4](../../../notebooks/t03_v4_ensemble_diagnosis.ipynb) nhận `oof_fit_v4.csv`, `select_predictions.csv`, `audit_predictions.csv` và `frozen_selection.json` từ V4 COMPLETE output. Notebook tạo metrics/correlation/drop-one/bootstrap tables; V4-only logistic controls được fit trên FIT OOF và không dùng nhãn SELECT/AUDIT để fit.

Notebook đã chạy trên prediction matrices thật lấy từ archive local; các CSV raw vẫn không được lưu trong repository. `oof_fit_v4.csv` chứa OOF của các base V4; full-bank V4 meta còn dùng upstream V3 OOF. Vì vậy V4-only meta controls trong notebook là controls mới, không phải tái tạo exact full-bank V4 meta. Không có base model train lại và không có public score mới trong task này.

Nguồn số: [V4 selection metrics](./selection_metrics.csv), [V4 audit metrics](./audit_metrics.csv), [frozen selection](./frozen_selection.json), [audit uncertainty](./audit_uncertainty.json), [development correlations](./development_correlations.csv), [final correlations](./final_correlations.csv).
