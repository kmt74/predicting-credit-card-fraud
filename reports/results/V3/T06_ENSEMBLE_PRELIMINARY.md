# T06 — Bằng chứng ensemble lịch sử và phần còn chờ

Owner: Châu Nguyễn Tố Trinh (@24021647). Trạng thái: **đã có POC sơ bộ trên V4 historical bank; chưa hoàn tất vì chưa có prediction bank T05**.

## Bổ sung private ngày 01/12/2026

[Báo cáo mới](../../../docs/OUTPUT_RESULTS.md) thêm public/private của các submission lịch sử. V3 tree-mix private **0.94791** hơn LightGBM **0.94763**, trong khi public đảo chiều; V4 logistic-rank private **0.94845** hơn XGBoost hiển thị **0.94828**. Đây là đánh giá hậu kiểm, không phải kết quả nộp của greedy POC/T05. Không gán private của các file này cho phương pháp Caruana hay đổi trạng thái hoàn tất T06/T09. Tên `submission_ver11.csv` có private **0.94864**, nhưng không có ablation để quy mức tăng cho greedy hoặc bagged-greedy. Các bảng POC nội bộ bên dưới giữ nguyên.

## V3 — so sánh cùng prediction bank

Các số AUC/AP SELECT và AUDIT dưới đây được chép từ cùng run V3 đã lưu. Delta là so với LightGBM trên cùng split. Public là số lịch sử từ ảnh người dùng, không phải lần submit mới.

| Candidate | SELECT AUC | SELECT AP | AUDIT AUC | AUDIT AP | Δ AUC SELECT | Δ AUC AUDIT | Public AUC lịch sử |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM (best single) | 0.95211479 | 0.54229637 | 0.95038321 | 0.52966542 | — | — | 0.95119 |
| Equal probability mean | 0.95157828 | 0.54222275 | 0.94987895 | 0.53077891 | -0.00053650 | -0.00050426 | 0.95034 |
| Logit mean | 0.95176007 | 0.54229536 | 0.95000973 | 0.53083710 | -0.00035472 | -0.00037348 | 0.95055 |
| Logistic stack, C=1 | 0.95211409 | 0.54415352 | 0.95032411 | 0.53228048 | -0.00000070 | -0.00005910 | 0.95098 |
| ExtraTrees stack, depth 8 / leaf 64 | 0.95221281 | 0.54423005 | 0.95025358 | 0.53207668 | +0.00009802 | -0.00012963 | 0.95096 |
| Weighted blend | 0.95223704 | 0.54479523 | 0.95043132 | 0.53225891 | +0.00012226 | +0.00004811 | — |
| `tree_mix_0.25` (V3 submission) | 0.95224204 | 0.54476879 | 0.95040374 | 0.53237157 | +0.00012725 | +0.00002053 | 0.95101 |

`weighted_blend` dùng weights **[CatBoost 0.25, XGBoost 0.25, LightGBM 0.50, spline 0.00]**. `tree_mix_0.25` ghép 25% `tree_d8_l64` với 75% weighted blend. Các metrics có thể đối chiếu trong [V3 SELECT](selection_metrics.csv), [V3 AUDIT](audit_metrics.csv) và [frozen choice](frozen_choice.json).

### Diễn giải protocol

- Phân tích T03 hiện hành dùng [V4 output](../V4/T03_ENSEMBLE_ANALYSIS.md). Bảng V3 dưới đây là bằng chứng lịch sử riêng: logistic/ExtraTrees meta được fit trên OOF_FIT; V3 tìm grid weights và chọn tree/mix trực tiếp trên SELECT nên SELECT AUC có selection bias.
- LightGBM là đối chứng single mạnh nhất trong bảng. Mean/logit mean không cải thiện; logistic gần hòa; ExtraTrees và tree mix có delta AUDIT âm so với LightGBM. Weighted blend tăng AUDIT khoảng 0.000048 nhưng AUDIT đã được xem trong quá trình phát triển.
- Chênh lệch SELECT/AUDIT/public và CI95 của tree mix trong [T03 analysis](T03_ENSEMBLE_ANALYSIS.md) không chứng minh gain bền vững. Public scores là historical screenshots; không có score mới.
- Không có raw `oof_fit.csv`/prediction matrices trong repository, nên không thể tái-fit meta, tái-tune weights trong inner OOF_FIT, tính drop-one từng base model hoặc paired bootstrap mới.

## V4 bank — reblend lịch sử, không thay thế T05

`V4_BANK_REBLEND_REPORT.json` ghi 12 meta variants trên bank có 419,976 FIT, 139,992 SELECT và 139,992 AUDIT rows.

| Candidate | SELECT AUC | SELECT AP | AUDIT AUC | AUDIT AP | Δ AUC vs V4 anchor on AUDIT |
|---|---:|---:|---:|---:|---:|
| V4 `a0.5|logistic_rank` anchor | 0.95326188 | — | 0.95118556 | — | — |
| `all_C1.0` logistic meta (selected) | 0.95334864 | 0.55139159 | 0.95124613 | 0.53756578 | +0.00006056 |
| `all_C0.1` logistic meta | 0.95331323 | 0.55122805 | 0.95121612 | 0.53726420 | +0.00003056 |
| `no_mlp_C1.0` logistic meta | 0.95332786 | 0.55099729 | 0.95119649 | 0.53739196 | +0.00001093 |

The C candidate was selected on SELECT; AUDIT is reused historical development data. These are unconstrained logistic coefficients (including negative coefficients), not the nonnegative sum-to-one blend required as a separate T06 control. Exact serialized coefficient vectors and remaining variants are in [V4 bank reblend report](../../v5/V4_BANK_REBLEND_REPORT.json). This V4 bank is not the newer T05 bank and its result is conditional after candidate selection.

## Greedy / bagged greedy

Greedy and bagged-greedy rank-meta recipes are implemented in [V11 ensemble](../../../src/s6e11_v11/ensemble.py); focused tests cover weight constraints and audit-label invariance. The V11 smoke report is a pipeline check, not a measured T06 comparison. The R03 report records the measured Caruana POC on V4; no V3 prediction matrix was available.

### V4 historical-bank POC (not the T05 comparison)

The local V4 COMPLETE archive enabled a real six-stream POC. A stratified 80/20 split of FIT OOF (seed `20261126`) was used for method selection; SELECT and AUDIT were held out. The inner-validation best single was `v4_mlp512` (AUC 0.95137949). The constrained probability and rank-logit grids each chose that single model, not a blend. Caruana's five-step rank-logit selection chose weights LightGBM 0.2, XGBoost 0.6, MLP512 0.2.

| Same V4-only six-stream method | SELECT AUC / AP | AUDIT AUC / AP |
|---|---:|---:|
| Inner-frozen MLP512 single | 0.95295730 / 0.54962034 | 0.95087733 / 0.53516822 |
| Equal probability mean | 0.95306850 / 0.55009841 | 0.95090118 / 0.53532316 |
| Constrained probability grid (one-hot MLP512) | 0.95295730 / 0.54962034 | 0.95087733 / 0.53516822 |
| Caruana greedy rank-logit | 0.95316459 / 0.55056843 | 0.95093859 / 0.53566184 |
| Logistic logit, C=0.01 | 0.95311655 / 0.55031233 | 0.95093252 / 0.53556052 |
| Logistic rank-logit, C=0.01 | 0.95310069 / 0.55025113 | 0.95092054 / 0.53549108 |
| ExtraTrees depth 5 / leaf 64 | 0.95309678 / 0.55043283 | 0.95088172 / 0.53527923 |
| ExtraTrees depth 8 / leaf 256 | 0.95310008 / 0.54982222 | 0.95088884 / 0.53521302 |

Greedy's point delta over the inner-frozen MLP512 is +0.00020729 AUC on SELECT and +0.00006126 on AUDIT. XGBoost is the highest single on SELECT (0.95319426), but this is a post-hoc SELECT result, not a frozen baseline. The AUDIT rows are reused historical development data; all differences are point estimates and do not establish a robust winner.

The stored V4 full-bank controls are reported separately because they include upstream V3 streams: `a1.0|logistic_logit` scores 0.95333258/0.55132496 SELECT and 0.95120451/0.53732621 AUDIT; `a0.5|logistic_rank` scores 0.95326188/0.55094855 SELECT and 0.95118556/0.53694391 AUDIT. Do not compare these as same-bank algorithm results against the six-stream methods.

Reproduction code and generated tables/configuration: [POC script](../../../scripts/analysis/t06_v4_ensemble_poc.py), [method metrics](../V4/T06_POC/T06_V4_METHOD_METRICS.csv), [drop-one table](../V4/T06_POC/T06_V4_DROP_ONE.csv), and [run config](../V4/T06_POC/T06_V4_POC_CONFIG.json). The input archive is local/ignored and not committed.

## T06 status and handoff

The V4 POC adds a measured new-method challenger and same-bank controls, but it does **not** satisfy T06's final comparison on T05. Missing items:

1. T05 OOF_FIT/SELECT predictions with matching IDs and folds, including any R02 model that passes its matched-split gate.
2. A constrained nonnegative sum-to-one blend and rank blend fit/mapped without using SELECT labels.
3. Inner-OOF_FIT tuned greedy selection and marginal/drop-one ablations for the same bank.
4. Frozen top challenger, then SELECT confirmation under the locked policy; AUDIT only as a reused internal check.

Do not promote the V3/V4 candidates to final based on these historical results. Re-run the comparison when T05 delivers its bank; this report is preliminary handoff, **not a claim that T06 is done**. T09 also remains blocked until the T07 policy, T08 final OOF/test predictions and matching `sample_submission` are available.
