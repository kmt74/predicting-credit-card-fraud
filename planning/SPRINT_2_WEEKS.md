# Sprint 2 tuần — 24/11–07/12/2026

Toàn bộ ngày/giờ UTC+7. **Hạn Kaggle 01/12 lúc 06:59**, hạn nhóm **30/11 lúc 20:00**. [Timeline chính thức](https://www.kaggle.com/competitions/playground-series-s6e11/overview/abstract).
Tuần 1 (24–30/11): baseline/cải tiến/submission. Tuần 2 (01–07/12): tái hiện/báo cáo/demo.

Baseline LightGBM V3 public lịch sử **0.95119**; V4 chưa xác nhận full/public. Không bắt buộc V4 thắng để hoàn thành sprint.
Tối thiểu cần baseline truy vết, một ablation có đối chứng, so 3 booster/ensemble bằng output hợp lệ, nộp đúng hạn, repo/báo cáo tái hiện được.

| Người | Phụ trách | Giờ chủ động |
|---|---|---:|
| Bạn (A) | Lead, data/validation, LightGBM, quyết định/submit | 24 |
| Thành viên 2 (B) | Trees, runtime, V4 execution, tái hiện | 24 |
| Thành viên 3 (C) | Evaluation, GLM/MLP, ensemble, report/demo | 24 |

Tổng **72 giờ-người**, khoảng 12 giờ/người/tuần; không cộng runtime máy vào công sức.
GPU cap kế hoạch T07+T09 tối đa 12 giờ tổng (10+2), tùy quota thật. V4 chưa xong trong cap/đến 28/11 thì ghi incomplete và dùng candidate đã hoàn tất/anchor.
CPU cap LightGBM dự kiến 4 giờ, đo một fold trước. Không dùng quota cũ làm hiện trạng.

## Lịch theo ngày

| Ngày | Bạn (A) | Thành viên 2 (B) | Thành viên 3 (C) |
|---|---|---|---|
| 24/11 | T01 repo/team/thành viên | T03 inventory/quota | T05 evaluation |
| 25/11 | T02 data/split | T07 runtime/V4 | T05/T08 TE/OOF |
| 26/11 | T04 baseline sign-off | T07 V4/resume | T08 kết luận leakage |
| 27/11 | T06 LGB ablation | T07 bàn giao component | T10 GLM/MLP |
| 28/11 | T06 chốt candidate | T09 trees | T10 diversity |
| 29/11 | Review T11, T13 quyết định | T12 artifact QA | T11 freeze ensemble |
| 30/11 | T13/T14 nộp trước 20:00 | T12 final artifact | Review nộp/freeze |
| 01/12 | T17 fact-check | T15 tái hiện | T16 báo cáo |
| 02/12 | T17 đối chiếu metrics | T15 clean checkout | T16 bảng/figures |
| 03/12 | T17 review | T18 packaging | T16 report draft |
| 04/12 | Review T18 | T18 onboarding | T19 demo |
| 05/12 | Review report | T20 review chéo | T19 report cuối |
| 06/12 | Sửa blocker | T20 xác nhận | Review T20 |
| 07/12 | T21 nghiệm thu | Review T21 | Demo/bàn giao |

## Danh sách task

Tất cả ban đầu **Todo**, chờ nhóm duyệt. Artifact đã gom không đồng nghĩa task nghiên cứu đã xong.
P0 là mốc chốt bài, P1 là cải tiến/bàn giao. Dependency cùng ngày cần bàn giao trước khi việc sau bắt đầu; T02/T07 và T11/T12 có thể xếp bàn giao giữa ngày.
Giờ ghi dưới đây bao gồm review ngắn/điều phối trong công sức dự kiến.

| ID | Task | Owner | Reviewer | Bắt đầu → Hạn | Giờ | Phụ thuộc |
|---|---|---|---|---|---:|---|
| T01 | Chốt thành viên, repo và team Kaggle | Bạn | Thành viên 3 | 11-24 → 11-24 | 2 | — |
| T02 | Đóng băng dữ liệu và split chung | Bạn | Thành viên 2 | 11-25 → 11-25 | 4 | T01 |
| T03 | Kiểm kê output V3/V4 và ngân sách máy | Thành viên 2 | Bạn | 11-24 → 11-24 | 2 | — |
| T04 | Xác nhận baseline LightGBM V3 | Bạn | Thành viên 3 | 11-26 → 11-26 | 3 | T02, T03 |
| T05 | Chốt bảng metric và giao thức ensemble | Thành viên 3 | Bạn | 11-24 → 11-25 | 4 | — |
| T06 | Ablation feature cho LightGBM | Bạn | Thành viên 2 | 11-27 → 11-28 | 4 | T04, T05 |
| T07 | Kiểm runtime và chạy hoặc resume V4 | Thành viên 2 | Thành viên 3 | 11-25 → 11-27 | 5 | T02, T03 |
| T08 | Kiểm toán TE, GLM và merge OOF | Thành viên 3 | Bạn | 11-25 → 11-26 | 4 | T02, T03 |
| T09 | Thử CatBoost/XGBoost có giới hạn | Thành viên 2 | Bạn | 11-28 → 11-28 | 4 | T04, T07, T08 |
| T10 | Đánh giá GLM/MLP và diversity | Thành viên 3 | Thành viên 2 | 11-27 → 11-28 | 4 | T05, T07, T08 |
| T11 | Chọn ensemble và freeze candidate | Thành viên 3 | Bạn | 11-29 → 11-29 | 4 | T06, T09, T10 |
| T12 | Đóng gói final artifacts và kiểm chứng chéo | Thành viên 2 | Thành viên 3 | 11-29 → 11-30 | 3 | T11 |
| T13 | Xem AUDIT và quyết định final | Bạn | Thành viên 2 | 11-29 → 11-30 | 3 | T11 |
| T14 | Nộp Kaggle và ghi bằng chứng trước hạn | Bạn | Thành viên 3 | 11-30 → 11-30 | 2 | T12, T13 |
| T15 | Tái hiện và CI trên checkout sạch | Thành viên 2 | Bạn | 12-01 → 12-02 | 4 | T14 |
| T16 | Viết báo cáo và phân tích kết quả | Thành viên 3 | Thành viên 2 | 12-01 → 12-03 | 4 | T14 |
| T17 | Rà soát dữ liệu, nguồn và kết luận | Bạn | Thành viên 3 | 12-01 → 12-03 | 3 | T14 |
| T18 | Đóng gói repo và hướng dẫn bàn giao | Thành viên 2 | Bạn | 12-03 → 12-04 | 3 | T15 |
| T19 | Hoàn thiện báo cáo và demo | Thành viên 3 | Thành viên 2 | 12-04 → 12-05 | 4 | T16, T17 |
| T20 | Review chéo toàn bộ bàn giao | Thành viên 2 | Thành viên 3 | 12-05 → 12-06 | 3 | T18, T19 |
| T21 | Nghiệm thu và chốt đóng góp | Bạn | Thành viên 2 | 12-07 → 12-07 | 3 | T20 |

## T01 — Chốt thành viên, repo và team Kaggle

Owner: **Bạn** · Reviewer: Thành viên 3 · P0 · 2026-11-24 → 2026-11-24 · **2 giờ chủ động**.

1. Bạn tự thêm 2 collaborator GitHub; đổi A/B/C thành tên thật.
2. Kiểm rules/entry/team merger deadline và lập cùng team Kaggle.
3. Duyệt task, đưa lên Coreach; chốt bạn là người submit.

**Bàn giao:** Danh sách thành viên, link team Kaggle và bảng task đã duyệt.

**Xong khi:** Cả 3 truy cập repo, có cùng team hợp lệ; owner/reviewer rõ; chia private artifact trong team.

**Máy:** Không chạy training dài.

## T02 — Đóng băng dữ liệu và split chung

Owner: **Bạn** · Reviewer: Thành viên 2 · P0 · 2026-11-25 → 2026-11-25 · **4 giờ chủ động**.

1. Lấy train/test/sample chính thức, so SHA256 với V3.
2. Kiểm schema, prevalence, ID/duplicate groups; lấy split_manifest và fold assignments V3.
3. Ghi data contract và cấp cùng artifact/split cho B/C.

**Bàn giao:** Data contract + input/split/fold hashes + đường dẫn artifact.

**Xong khi:** 699960 train/299984 test nếu đúng dataset cũ; ID duy nhất, partitions không overlap, duplicate groups cùng fold.

**Máy:** Không chạy training dài.

## T03 — Kiểm kê output V3/V4 và ngân sách máy

Owner: **Thành viên 2** · Reviewer: Bạn · P0 · 2026-11-24 → 2026-11-24 · **2 giờ chủ động**.

1. Tìm saved version Mullet Ver1 đã chạy; giữ toàn bộ output V3.
2. Kiểm V4 là COMPLETE/PAUSED/FAILED hay chỉ có log khởi động.
3. Kiểm quota GPU/dung lượng/versions hiện tại, không dùng quota cũ trong chat.

**Bàn giao:** Artifact inventory + V4 status + runtime/quota hiện tại.

**Xong khi:** Có version/path/link thật; nêu file thiếu; quyết định reuse/resume/retrain từ bằng chứng.

**Máy:** Không chạy training dài.

## T04 — Xác nhận baseline LightGBM V3

Owner: **Bạn** · Reviewer: Thành viên 3 · P0 · 2026-11-26 → 2026-11-26 · **3 giờ chủ động**.

1. Đối chiếu manifest/input/split/hash submission_lightgbm.csv.
2. Chạy check_submission với sample chính thức, kiểm 299984 dòng.
3. Ghi 0.95119 là historical public theo ảnh; phân biệt submission.csv tree mix 0.95101; tag baseline-v3 sau review.

**Bàn giao:** Baseline sign-off + artifact link + SHA256.

**Xong khi:** Anchor hợp lệ, truy vết đủ; không gọi điểm lịch sử là điểm mới.

**Máy:** Ưu tiên reuse. Nếu mất output, cân nhắc 1 run V3 full ~8h44 CPU (whole pipeline đã đo), cập nhật lịch trước chạy.

## T05 — Chốt bảng metric và giao thức ensemble

Owner: **Thành viên 3** · Reviewer: Bạn · P0 · 2026-11-24 → 2026-11-25 · **4 giờ chủ động**.

1. Đọc bảng V3; lập bảng SELECT/AUDIT/public/runtime.
2. Chốt merge OOF theo ID và paired bootstrap delta.
3. Đăng ký candidate set nhỏ, rule freeze trước AUDIT; không tune theo public.

**Bàn giao:** Evaluation protocol + metric table + candidate set.

**Xong khi:** Phân biệt SELECT/AUDIT/OOF/public; ghi reused audit và CI cũ chứa 0.

**Máy:** Không chạy training dài.

## T06 — Ablation feature cho LightGBM

Owner: **Bạn** · Reviewer: Thành viên 2 · P1 · 2026-11-27 → 2026-11-28 · **4 giờ chủ động**.

1. Dùng cùng split, so raw/domain/digit TE ở ngân sách nhỏ.
2. Chỉ thay một nhóm feature/smoothing/key bank mỗi lần.
3. Ghi AUC/AP/runtime và kết quả âm; chọn tối đa một candidate nâng budget.

**Bàn giao:** Bảng ablation + config/hash + OOF candidate.

**Xong khi:** Không TE bằng validation label; có đối chứng cùng protocol; thay đổi được giữ có bằng chứng.

**Máy:** Trần dự kiến 4 CPU giờ; đo 1 fold trước; không full 3 booster.

## T07 — Kiểm runtime và chạy hoặc resume V4

Owner: **Thành viên 2** · Reviewer: Thành viên 3 · P1 · 2026-11-25 → 2026-11-27 · **5 giờ chủ động**.

1. Dựa output thật chọn reuse/resume/run mới.
2. Thử budget nhỏ kiểm GPU/offset/encoding, rồi chạy candidate đã định.
3. Giữ fingerprint/contract khi resume; ghi status, component cost, phần còn lại; không chạy trùng với C.

**Bàn giao:** V4 status + component_metrics + checkpoint/output link + ETA.

**Xong khi:** Chỉ dùng predictions đủ coverage; PAUSED không gọi hoàn tất; không trộn contract khác.

**Máy:** Trần kế hoạch 10 GPU giờ, check quota thật. Full V4 có thể vượt trần: dừng/chuyển tuần 2 nếu chưa xong, không chặn submission.

## T08 — Kiểm toán TE, GLM và merge OOF

Owner: **Thành viên 3** · Reviewer: Bạn · P0 · 2026-11-25 → 2026-11-26 · **4 giờ chủ động**.

1. Đọc inner/outer TE, prior và duplicate grouping.
2. Merge OOF V3/V4 theo ID/target/split; phát hiện incomplete components.
3. Kiểm residual offset cộng đúng một lần; preprocessing fit trong fold.

**Bàn giao:** Leakage/OOF audit + lỗi cần sửa và bằng chứng.

**Xong khi:** Loại/sửa candidate sai nhãn/ID/fold/coverage; score cao không được dùng để chứng minh hết leakage.

**Máy:** Không chạy training dài.

## T09 — Thử CatBoost/XGBoost có giới hạn

Owner: **Thành viên 2** · Reviewer: Bạn · P1 · 2026-11-28 → 2026-11-28 · **4 giờ chủ động**.

1. Ưu tiên reuse V4 đủ; nếu cần tune nhỏ quanh shallow tree/regularization.
2. Đếm COMPLETE trials thật, không báo trần trials là số đã chạy.
3. So AUC/AP, correlation/residual correlation, runtime với LightGBM.

**Bàn giao:** Tree comparison + params + predictions có provenance.

**Xong khi:** Tối đa 1 tree challenger; candidate chưa đủ fold bị loại khỏi final.

**Máy:** Tối đa 2 GPU giờ bổ sung nếu quota cho phép; correlation cao/gain yếu thì dừng.

## T10 — Đánh giá GLM/MLP và diversity

Owner: **Thành viên 3** · Reviewer: Thành viên 2 · P1 · 2026-11-27 → 2026-11-28 · **4 giờ chủ động**.

1. Phân tích GLM/MLP output V4 do B chạy.
2. Đọc curves/early stopping, so AUC/AP/residual correlation.
3. Ablation có/không MLP trên cùng SELECT; không bắt buộc giữ neural.

**Bàn giao:** Diversity report + candidate đủ coverage hoặc quyết định loại.

**Xong khi:** Có marginal gain khi blend hoặc ghi lý do loại; không mở full V4 riêng.

**Máy:** Dùng output T07; phân tích CPU ngắn, không cấp thêm full training.

## T11 — Chọn ensemble và freeze candidate

Owner: **Thành viên 3** · Reviewer: Bạn · P0 · 2026-11-29 → 2026-11-29 · **4 giờ chủ động**.

1. So single best, constrained/logit blend, logistic và ExtraTrees đã đăng ký.
2. Fit meta từ OOF phù hợp; đo SELECT, paired delta CI, AP.
3. Freeze config/weights trước AUDIT; giữ anchor khi gain chưa đủ.

**Bàn giao:** Frozen selection JSON + comparison table + anchor/challenger.

**Xong khi:** Không fit meta bằng target hàng đang đánh giá; không sửa weights theo public; có timestamp/config hash.

**Máy:** Meta/analysis CPU dự kiến <=1 giờ; không thêm model family.

## T12 — Đóng gói final artifacts và kiểm chứng chéo

Owner: **Thành viên 2** · Reviewer: Thành viên 3 · P0 · 2026-11-29 → 2026-11-30 · **3 giờ chủ động**.

1. Chỉ lấy output hoàn tất; thiếu thì dùng anchor hợp lệ.
2. Kiểm hashes/coverage/probability/ID theo sample thật.
3. Bàn giao manifest commit/config/artifact link/đúng tên CSV cho A.

**Bàn giao:** Final artifact manifest + validation log + anchor/challenger.

**Xong khi:** 299984 dòng, đúng thứ tự ID, finite [0,1]; reviewer xác nhận; không nộp partial checkpoint.

**Máy:** Không chạy training dài.

## T13 — Xem AUDIT và quyết định final

Owner: **Bạn** · Reviewer: Thành viên 2 · P0 · 2026-11-29 → 2026-11-30 · **3 giờ chủ động**.

1. Đánh giá config đã freeze trên AUDIT, ghi hạn chế reused audit.
2. Chọn anchor/challenger; chưa đủ bằng chứng thì giữ anchor.
3. Kiểm rules/submission quota/final selection hiện hành.

**Bàn giao:** Decision record + danh sách CSV/lý do.

**Xong khi:** Không sửa weights sau AUDIT; không cam kết score/rank chưa đo; có anchor dự phòng.

**Máy:** Không chạy training dài.

## T14 — Nộp Kaggle và ghi bằng chứng trước hạn

Owner: **Bạn** · Reviewer: Thành viên 3 · P0 · 2026-11-30 → 2026-11-30 · **2 giờ chủ động**.

1. Nộp và chọn final submissions theo rules thật.
2. Chốt trước 20:00 UTC+7 ngày 30/11, không chờ hạn 06:59 sáng hôm sau.
3. Lưu submission ID/time/public score/commit/ảnh; tag submission-final sau review.

**Bàn giao:** Submission ledger + bằng chứng đã nộp/chọn final.

**Xong khi:** Kaggle báo hợp lệ, đúng team, final selection xác nhận; không điền score giả.

**Máy:** Không chạy training dài.

## T15 — Tái hiện và CI trên checkout sạch

Owner: **Thành viên 2** · Reviewer: Bạn · P1 · 2026-12-01 → 2026-12-02 · **4 giờ chủ động**.

1. Clone sạch, validate_repo và check_submission bằng artifact thật.
2. Kiểm requirements thực tế/Kaggle guide/provenance.
3. Ablation sau deadline phải ghi post-deadline và ngân sách riêng.

**Bàn giao:** Reproduction checklist + log + PR sửa hướng dẫn.

**Xong khi:** Người khác tìm đúng artifact, tái hiện luồng; phân biệt software check và full retraining.

**Máy:** Không chạy training dài.

## T16 — Viết báo cáo và phân tích kết quả

Owner: **Thành viên 3** · Reviewer: Thành viên 2 · P1 · 2026-12-01 → 2026-12-03 · **4 giờ chủ động**.

1. Viết bài toán/EDA/validation/V1–V4 và lý do chọn final.
2. Lập bảng/figures AUC/AP/runtime/ablation/correlation và kết quả âm.
3. Tách historical public, score mới và private nếu có; không tự điền rank.

**Bàn giao:** Report draft + figures + references.

**Xong khi:** Mọi số có source/run; không gọi V4 tốt hơn nếu chưa đo; không suy diễn fraud thực tế từ synthetic.

**Máy:** Không chạy training dài.

## T17 — Rà soát dữ liệu, nguồn và kết luận

Owner: **Bạn** · Reviewer: Thành viên 3 · P1 · 2026-12-01 → 2026-12-03 · **3 giờ chủ động**.

1. Kiểm attribution và tiến trình V1–V4.
2. Đối chiếu bảng với manifests/score ledger.
3. Ghi limitation selection bias/imbalance/compute và ý tưởng không hiệu quả.

**Bàn giao:** Fact-check notes + data/validation section đã duyệt.

**Xong khi:** Không số liệu thiếu nguồn; không claim SOTA/top nếu chưa có bằng chứng.

**Máy:** Không chạy training dài.

## T18 — Đóng gói repo và hướng dẫn bàn giao

Owner: **Thành viên 2** · Reviewer: Bạn · P1 · 2026-12-03 → 2026-12-04 · **3 giờ chủ động**.

1. Dọn file tạm, giữ notebook/hash và artifact links.
2. Hoàn thiện README/version mapping/environment notes.
3. Kiểm CI/link, thử onboarding.

**Bàn giao:** PR bàn giao + release checklist.

**Xong khi:** Không raw data/credential/full outputs trong Git; đúng baseline; CI đạt.

**Máy:** Không chạy training dài.

## T19 — Hoàn thiện báo cáo và demo

Owner: **Thành viên 3** · Reviewer: Thành viên 2 · P1 · 2026-12-04 → 2026-12-05 · **4 giờ chủ động**.

1. Sửa report theo fact-check, thêm private score chỉ khi có.
2. Chuẩn bị demo 5–7 phút: data → baseline → cải tiến → đánh giá.
3. Ghi đóng góp từng người và cách tái hiện.

**Bàn giao:** Report cuối + demo outline + contribution table.

**Xong khi:** Số liệu thống nhất Git; demo không cần train live.

**Máy:** Không chạy training dài.

## T20 — Review chéo toàn bộ bàn giao

Owner: **Thành viên 2** · Reviewer: Thành viên 3 · P1 · 2026-12-05 → 2026-12-06 · **3 giờ chủ động**.

1. Đi theo README từ checkout sạch.
2. Kiểm source/task/manifest/report/final artifacts và quyền nhóm.
3. Ghi và sửa blocker trước 07/12.

**Bàn giao:** Review log + blocker list đã xử lý.

**Xong khi:** Không blocker tái hiện/demo; hai người xác nhận đủ sản phẩm/link.

**Máy:** Không chạy training dài.

## T21 — Nghiệm thu và chốt đóng góp

Owner: **Bạn** · Reviewer: Thành viên 2 · P0 · 2026-12-07 → 2026-12-07 · **3 giờ chủ động**.

1. Nghiệm thu repo/report/artifact với cả nhóm.
2. Done khi có evidence, ghi rõ phần chưa đạt/hoãn.
3. Tag report-v1, đóng sprint, chuẩn bị nộp học phần nếu có.

**Bàn giao:** Release report-v1 + nghiệm thu + đóng góp thực tế.

**Xong khi:** Cả 3 hiểu baseline/phần mình; task thiếu evidence vẫn ghi chưa xong.

**Máy:** Không chạy training dài.
