# V6.2 — hoàn thiện theo research plan

> V6.2 là hướng CPU thay thế đã smoke/pilot, chưa có full/public xác nhận; current mặc định đã chuyển sang V10.1.1. [Catalog repo:](../EXPERIMENT_INDEX.md)

Import [notebook V6.2](../../notebooks/v6_encoded_residual_no_llm.ipynb) lên Kaggle; Add Input **competition S6E11 + output V4 COMPLETE của nhóm**, chọn **CPU**, giữ `MODE="FULL"`, Save & Run All. Không cần repo/API key. Internet chỉ cần khi môi trường thiếu package.

**Không neural, không LLM/API, pretrained language weights, language tokenizer hoặc prediction cộng đồng.** Main không cài PyTorch/TabM/InterpretML. Hai T4 không tăng tốc các nhánh CPU này; có thể giữ quota GPU cho thử nghiệm khác.

Mục tiêu ≥0.9555–0.956 chưa được xác nhận. Public đối chứng là V4 `submission_logistic_rank.csv` **0.95146** theo ảnh người dùng; development column đúng **`a0.5|logistic_rank`**. V6.2 chưa có public score. Main bằng anchor nghĩa là chưa thắng V4.

## Những thay đổi thực chất

1. **Dữ liệu/lineage:** ID/label/order/hash; giữ FIT/SELECT/AUDIT V4. Báo duplicate groups, missing, precision, unseen keys, train/test drift; domain classifier dùng nhãn train-vs-test, không dùng fraud labels test.
2. **Encoding có đối chứng:** pooled digit/value target statistics; smoothing 5/50/200 × fixed/scaled theo kích thước training fold. Chọn trong INNER. Giữ raw numeric và native categorical view để so với encoded view.
3. **GLM teacher crossfit thật:** mỗi fold fit lại cả encoder và GLM, loại held-out row/group; so với in-sample margin cũ. Apply margin từ GLM fit trên toàn training partition tương ứng.
4. **13 recipes:** residual LGB OOF/in-sample; native/encoded CatBoost; raw-only LGB; positive weight 2/5; keep negatives 50%/25%; 25% có IPW; hard-negative IPW + random coverage; standalone encoded LGB; residual XGB. Sampling giữ toàn positive, validation giữ prevalence tự nhiên. Native/encoded Cat cùng prior baseline và `max_ctr_complexity=1`.
5. **Shortlist trước full train:** tối đa 2 họ/view theo solo AUC và simple GLM blend trong INNER. HPO có fixed default trial để không bỏ baseline.
6. **Confirmation trong FIT:** 3 outer folds; mỗi outer-train chọn lại encoding/HPO và teacher. Không đưa cached V4 vào CV mới. Candidate qua gate mới refit FIT/full với 2 seeds; negative sampling có 3 bags/seed.
7. **Blend nested:** 5 outer meta folds SELECT; 3 inner folds chọn family/C/weights trong mỗi outer-train. So anchor/best single, probability/logit/rank means, convex AUC, greedy ensemble, ridge-logistic và anchor-residual stack. CDF/scaler/tail threshold fit ở meta-train; monotone calibration từ inner crossfit scores.
8. **Freeze rồi AUDIT:** main chỉ đổi khi outer meta delta ≥0.00015, CI90 lower >0 và ít nhất 4/5 folds tăng. Ghi cả CI95, group bootstrap khi có duplicates. Challenger vẫn xuất khi main giữ anchor.

LGB/Cat cộng margin vào raw prediction đúng một lần; XGB nhận base_margin, không cộng lại. Class-only sampling/weights có đổi logit về population-prior convention dưới giả định lý tưởng; không chứng minh probabilities calibrated. Hard mining theo X dùng IPW, không dùng công thức class-only sai.

Early stopping các booster dùng **AUC**; LightGBM tắt metric logloss mặc định khỏi stopping bằng `metric='auc'`. Test kiểm best iteration theo đúng AUC.

## Ngân sách và resume

FULL: 6 encoding controls, GLM-margin 3 folds; screening tối đa 60 phút; mỗi họ shortlist tối đa 16 HPO trials/30 phút, tối đa 5000 rounds với early stopping; confirmation 4 trials/họ/fold. Đây là trần tìm kiếm; không bảo đảm mọi recipe đều chạy hoặc full Kaggle xong trong một phiên. Shortlist report ghi nhánh chưa chạy do cap.

Phiên **10.5 giờ**, tổng **26 giờ** qua resume; kiểm deadline giữa fits. Một CPU fit có thể vượt soft cap. `progress.json` và stdout mỗi phút ghi phase hiện tại.

**PAUSED:** Save output; Add Input toàn bộ **`v6r2_run`**, cùng competition và V4, chạy lại cùng notebook. RESUME_FROM tự tìm revision 6.2; nhiều phiên cũ thì đặt đường dẫn cụ thể. Giữ source/config/packages/input hashes. Cache reuse completed transforms/trials/predictions; trial CPU dở phải chạy lại. TPE khởi tạo seed lại, sequence có thể khác một phiên liên tục.

**Không resume V6 initial bằng V6.2.** Bản cũ ở [archive](../../notebooks/archive/v6_initial_20261125.ipynb). Chỉ dùng joblib do nhóm tin cậy tạo. Đổi config phải dùng run directory mới.

## File cần lấy trong v6r2_run

| File | Ý nghĩa |
|---|---|
| `status.json` | Chỉ COMPLETE + smoke=false mới là full run |
| `submission.csv` | Main theo gate; có thể giữ anchor |
| `submission_challenger.csv` | Thử nghiệm, chưa tự động là model tốt hơn |
| `submission_anchor.csv`, `submission_v6_*.csv` | Đối chứng và component đã refit |
| `data_profile.json`, `baseline_reproduction.json` | Dữ liệu và tái tính anchor |
| `design/encoding_trials.json`, `chosen_encoding.json` | Encoding controls và lựa chọn INNER |
| `research/screen.json`, `research/shortlist.json` | AUC/AP/logloss/Brier, chọn/bỏ/chưa chạy |
| `candidates/*/study.db`, `chosen.json` | Trials/HPO và cấu hình |
| `confirmation/report.json`, `final_candidates.json` | FIT-only confirmation; nhánh được full refit |
| `frozen_selection.json`, `audit_report.json` | Nested meta evidence/policy và reused audit |
| `prediction_lineage.json`, `prediction_bank.npz` | Training/apply lineage và bank |
| `marginal_gain_diagnostics.csv`, `select_correlations.csv` | Fixed-weight probes và correlation |
| `runtime_contract.json`, `contract.json`, `sessions/` | Resume contract và thời gian đã dùng |

ERROR: giữ toàn output/log để debug. Không chỉ gửi submission CSV. Notebook không tự submit Kaggle.

## Giới hạn

SELECT/AUDIT đã được xem nhiều vòng V3–V6; nested CV không xóa lịch sử này. Confirmation trong FIT bảo vệ SELECT/AUDIT khỏi base eligibility selection, không tạo fresh external test. Gate confirmation so với GLM mới fit, chưa chứng minh thắng V4.

All-train Track B, sparse OHE/spline, EBM view mới, EasyEnsemble, focal/SMOTENC, neural/source transfer, regime gating và full LOMO được ghi **deferred**, không giả đã chạy. Xem [mapping plan → code](../research/V6_PLAN_EXECUTION.md), [plan](../../planning/research_next/PLAN.md), [khảo sát](../../planning/research_next/SURVEY.md), [kiểm thử local](../../reports/v6/LOCAL_TEST_REPORT.json).

Local kiểm notebook trên raw sample 5,000 train/2,000 test; pilot CPU trên canonical reconstruction không xác nhận raw-byte hash. Final đọc raw Kaggle gốc. Smoke AUC không chứng minh chất lượng full; chưa train full Kaggle/đo public V6.2.
