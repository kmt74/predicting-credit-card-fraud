# T06 — Bằng chứng ensemble lịch sử và phần còn chờ

Owner: Châu Nguyễn Tố Trinh (@24021647). Trạng thái: **chưa hoàn tất; đây là bàn giao bằng chứng V3/V4 có sẵn, không phải benchmark trên prediction bank T05**.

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

`weighted_blend` dùng weights **[CatBoost 0.25, XGBoost 0.25, LightGBM 0.50, spline 0.00]**. `tree_mix_0.25` ghép 25% `tree_d8_l64` với 75% weighted blend. Các metrics có thể đối chiếu trong [V3 SELECT](./selection_metrics.csv), [V3 AUDIT](./audit_metrics.csv) và [frozen choice](./frozen_choice.json).

### Diễn giải protocol

- T03 xác nhận logistic và ExtraTrees meta được fit trên OOF_FIT; SELECT dùng để đánh giá candidate. Tuy nhiên, V3 tìm grid weights trực tiếp trên SELECT, rồi cũng chọn tree/mix bằng SELECT. Vì vậy, weighted blend và tree mix SELECT AUC có selection bias; không coi SELECT là đánh giá độc lập của recipe đã tối ưu.
- LightGBM là đối chứng single mạnh nhất trong bảng. Mean/logit mean không cải thiện; logistic gần hòa; ExtraTrees và tree mix có delta AUDIT âm so với LightGBM. Weighted blend tăng AUDIT khoảng 0.000048 nhưng AUDIT đã được xem trong quá trình phát triển.
- Chênh lệch SELECT/AUDIT/public và CI95 của tree mix trong [T03 analysis](./T03_ENSEMBLE_ANALYSIS.md) không chứng minh gain bền vững. Public scores là historical screenshots; không có score mới.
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

Greedy and bagged-greedy rank-meta recipes are implemented in [V11 ensemble](../../../src/s6e11_v11/ensemble.py); focused tests cover weight constraints and audit-label invariance. The V11 smoke report is a pipeline check, not a measured T06 comparison. The R03 report likewise records that there is no V3 prediction matrix available to run Caruana selection with an inner OOF_FIT split and SELECT confirmation.

## T06 status and handoff

The historical evidence covers single, equal mean, logit mean, weighted blend and fitted stacks, but it does **not** satisfy T06's final comparison on T05. Missing items:

1. T05 OOF_FIT/SELECT predictions with matching IDs and folds, including any R02 model that passes its matched-split gate.
2. A constrained nonnegative sum-to-one blend and rank blend fit/mapped without using SELECT labels.
3. Inner-OOF_FIT tuned greedy selection and marginal/drop-one ablations for the same bank.
4. Frozen top challenger, then SELECT confirmation under the locked policy; AUDIT only as a reused internal check.

Do not promote the V3/V4 candidates to final based on these old results. Re-run the comparison when T05 delivers its bank; this report is preliminary handoff, **not a claim that T06 is done**.
