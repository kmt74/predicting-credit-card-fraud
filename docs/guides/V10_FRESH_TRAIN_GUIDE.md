# V10: train bank mới rồi ensemble, không dùng V4 làm anchor

**Bản hiện tại là V10.1:** xem [hotfix TabM NaN và cứu13HPO đã chạy](V10_1_NUMERICAL_FIX.md). Báo cáo12tests/CI của V10.0 dưới đây là lịch sử; verification V10.1 ghi riêng trong `reports/v10_1`. TabM hiện chạy FP32 và PLE bounded, không còn FP16 autocast.

**Kết quả cập nhật 01/12/2026:** V10 đạt **public 0.95106 / private 0.94823**, người dùng xác nhận đúng submission của Sơn Trần. [Báo cáo so sánh](../OUTPUT_RESULTS.md), [ảnh kết quả](../../reports/leaderboard/2026-12-01/v10_submission.png). Log/manifest để xác nhận exact minor revision và full-run configuration sẽ bổ sung khi có.

## Kết luận từ output ngày 27/11/2026

Hai file mới trong Downloads là `results (4).zip` (own rank V8) và `results (3).zip` (reproduction V7), không phải các ZIP cùng tên của những ngày trước. Cả hai đều **COMPLETE**. V8 không crash và CSV không sai thứ tự. Vấn đề chính là nguồn tín hiệu:

| Bằng chứng trong output | Ý nghĩa |
|---|---|
| V8 chỉ nạp 11 stream lịch sử V3/V4; không có bank LONG/Tabular mới | Rank fusion chỉ dịch chuyển lại một bank cũ |
| Nested correction delta +0.00005530; CI90 [-0.00000644, +0.00011705] | Gate không chấp nhận correction, main quay lại anchor theo thiết kế |
| SELECT: anchor 0.95326188, challenger 0.95341264 | Có cải thiện nhỏ trên tập chọn |
| AUDIT: anchor 0.95118556, challenger 0.95117472 | Cải thiện SELECT không lặp lại ở AUDIT |
| Zero zones: FIT 24,965/0 fraud, SELECT 8,224/0, AUDIT 8,089/1 | Zero fraud trên FIT không chứng minh test không có fraud |
| V7 reproduction: byte equality và rank equality với file upstream đều true | 0.95726 trong ảnh là tái tạo prediction upstream, chưa phải model tự train đạt điểm đó |

Ảnh người dùng: own anchor 0.95146, own challenger 0.95151, zones only 0.95153; public reproduction MZ 0.95720, Monya 0.95725, Dennis 0.95726. Đây là số đọc từ ảnh, không phải truy vấn lại tài khoản Kaggle. [Manifest audit](../../reports/v10/downloads_diagnosis.json) có hash archive và các chỉ số được trích trực tiếp.

Việc trước đây mở rộng blend nhưng vẫn chỉ nạp prediction cũ không giải quyết yêu cầu train tín hiệu mới. V10 sửa ở cấp pipeline: **CSV gốc → model mới → ensemble mới → full refit → correction cuối**, main không có nhánh fallback V4.

## Đã học gì từ các version cộng đồng

Đã đọc source công khai, kể cả lịch sử source V7/V18 của [megayak](https://www.kaggle.com/code/megayak/s6e11-per-value-digit-te-shallow-tree-stack). Bảng dưới là lịch sử/điểm do tác giả ghi trong source, không phải benchmark của V10:

| Mốc upstream | Thay đổi | Điểm tác giả ghi | V10 áp dụng |
|---|---|---|---|
| v1 | Per-value/digit TE, shallow trees | 0.95086 | Giữ raw lexical strings, exact values và chữ số |
| v4 | Joint keys, full-data refit | 0.95145 | 8 joint keys, cả fold models và full refit |
| v5 | GLM teacher + residual boosting | 0.95162 | Teacher crossfit, init_score/base_margin đúng ở cả train và predict |
| v6–7 | Raw/joint residual views, counts | 0.95173–0.95178 | Raw controls, digit/rich views, support counts, smoothing khác nhau |
| v9 trở đi; v15/v18 | GPT2, RealMLP, GPT2 medium | v18 ghi 0.95303 | Không dùng LM/tokenizer/weights. TabM là một nhánh train từ random init |

[Yekenot RealMLP](https://www.kaggle.com/code/yekenot/ps-s6-e11-realmlp-pytabkit) và [TabM chính thức](https://github.com/yandex-research/tabm) cho thấy cần tách tabular NN khỏi cách đưa chuỗi bảng vào LM. V10 chọn official TabM PLE trên feature/encoding mới, có đối chứng độc lập và cho phép ensemble loại tác động của NN nếu không hữu ích; không mặc định NN phải thắng cây.

[Goodpjw board model](https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95687), Step AG, có hướng hiệu chỉnh theo từng test row được fit offline từ **244 public-scored files**, bên cạnh các thành viên LM ở upstream. [Monya](https://www.kaggle.com/code/monya1/s6e11-zero-fraud-zones-and-rank-extrapolation) và [Dennis](https://www.kaggle.com/code/dennis6886/s6e11-fraud-signal-rank-fusion-four-refinements) tiếp tục rank extrapolation/refinements trên các prediction đó. Vì vậy không có căn cứ để nói chỉ copy công thức rank là bank riêng sẽ nhảy từ 0.9515 lên 0.9572.

V10 tự triển khai phần có thể học từ train: rank/probability/family blends, rank-logit ridge, greedy weights, fold/full inference, capped rank continuation và zones. **Không lấy public CSV, không fit per-test-row direction từ public scores, không chế OOF cho file test-only.** Nó không phải bản tái lập tương đương toàn bộ thông tin của public frontier.

## Pipeline thực thi

1. Đọc CSV dưới dạng string để giữ phần thập phân và các giá trị trùng chính xác. Align test theo `sample_submission.id`; xác minh ID, schema và số dòng FULL.
2. Chia DEV/SELECT/AUDIT mới khoảng 90/5/5, seed2026; giữ duplicate feature rows trong cùng role/fold. Không nhập role IDs cũ của V4. Mẫu SMOKE dùng 80/10/10.
3. Tạo exact keys; sign/độ dài/prefix1–3/suffix1–2/phần lẻ1–2/floor; fixed joint keys; pooled fractional rates; raw log/missing/cyclic/ratio features. Vocab factorize target-free trên train+test; counts/target sums chỉ học từ training side. Không dùng ID làm feature.
4. Crossfit target rates trong từng training partition. Row đang được dự đoán không góp label vào encoder của nó. Unseen key dùng prior, support count0.
5. HPO bank mới trên training side; crossfit base predictions và full refit. Với residual learners, teacher GLM và encoders đều crossfit trong training partition; apply labels không tham gia teacher. LightGBM predict cộng lại teacher offset; XGB predict nhận `base_margin`. Tham chiếu [LightGBM init_score](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.Dataset.html) và [XGBoost prediction](https://xgboost.readthedocs.io/en/stable/prediction.html).
6. Meta-CV trên DEV OOF chọn shortlist 4 loại ensemble; SELECT chọn recipe, inference fold/full/half, alpha continuation và zone policy. Freeze toàn bộ lựa chọn trước khi đọc nhãn AUDIT để báo điểm.
7. Sau khi đã báo AUDIT, **retune toàn train**, chạy lại crossfit và full refit của tất cả thành viên. Fit lại weights của meta recipe đã freeze trên full OOF; học lại cap/zones từ full train. Không dùng final model đã học AUDIT để báo điểm AUDIT.
8. Replay ensemble đã chọn, correction trên chênh lệch rank giữa ensemble mới và GLM mới; xuất main, before-postprocess và các nhánh đối chứng. Main dùng rank chính xác, xuất17 chữ số và kiểm roundtrip/order.

Internal OOF là **conditional on HPO choices** vì HPO được chọn một lần trong DEV/full training side, không phải outer-nested HPO cho từng fold. SELECT và AUDIT không cung cấp label cho DEV base models. AUDIT mới của run này cũng không được quảng cáo là dữ liệu chưa từng được nghiên cứu trong toàn bộ lịch sử cuộc thi.

## 14 recipe được train trong FULL

| Thành viên | Vai trò |
|---|---|
| GLM exact | Per-value additive control |
| GLM digit s5 | Fine-grained digit signal |
| GLM joint s50 | Additive comparator mới cho continuation |
| GLM joint s200 | Smoothing mạnh để giảm nhiễu key hiếm |
| Class-conditional NB | Empirical per-value likelihood ratio, không cần optimizer |
| LightGBM raw | Đối chứng không TE |
| LightGBM digit | Tương tác giữa digit/TE/count features |
| LightGBM residual s5/s50 | Hai mức smoothing, học phần còn lại của teacher |
| XGBoost residual | Khác regularization/splitting với LGB |
| CatBoost native | Ordered categorical processing của CatBoost trên raw + lexical categories |
| CatBoost encoded | Các encodings training-side chung để tạo góc nhìn khác |
| XGB global pairwise | Một query toàn training fold, early stop theo global ROC-AUC |
| TabM encoded PLE | Official TabM, random initialization, multihead BCE, checkpoint, AUC early stopping |

Không SMOTE mặc định, không chọn threshold để tối ưu ROC-AUC, không ép class weights làm mặc định. Ensemble học từ OOF thay vì coi mọi model phải có trọng số như nhau. Bộ chọn có cả single model nên có thể không blend khi blend không tốt.

## Chạy trên Kaggle

Import [notebook V10](../../notebooks/v10_fresh_train_full_ensemble_no_llm.ipynb), chọn **GPU T4×2**, Internet On cho cài package, **chỉ Add Input competition S6E11** có `train.csv`, `test.csv`, `sample_submission.csv`. Không cần đặt tên dataset V4/V5, không cần original external dataset, public prediction dataset hoặc pretrained weights. Nhấn Run All với mặc định:

```python
MODE="FULL"
HARDWARE="AUTO"
INCLUDE_TABM=True
INCLUDE_GLOBAL_RANKER=True
SESSION_HOURS=10.0
TOTAL_HOURS=26.0
MODEL_SEEDS=None  # run mới dùng[20]; resume kế thừa đúng seeds của run cũ
```

FULL dùng5 base folds,3 inner-encoding folds,3 teacher folds,4 HPO trials/model, mỗi họ HPO time cap1200s, tối đa6000boosting rounds và40TabM epochs. Cả DEV và final đều có tuning. Early stopping chọn số round/epoch; refits dùng số đã chọn. Đây là maximum và cấu hình compute, **chưa phải thời gian benchmark**. HPO một trial đang fit có thể vượt time cap.

GPU0 dành XGB/ranker/TabM, GPU1 dành Cat, có locks; LGB/GLM chạy CPU. `hardware.json` ghi probe/backend thực. AUTO fallback CPU khi probe không đạt; muốn bắt buộc GPU thì đặt `HARDWARE="GPU"` trước run mới. Hai T4 có VRAM riêng; không gộp thành32GB. Không bật thêm seeds giữa chừng khi resume.

Nếu muốn tắt TabM: `INCLUDE_TABM=False` trước **run mới**. Đây là lựa chọn giảm compute, không phải bằng chứng NN vô ích. Giữ mặc định để kiểm chứng đầy đủ các nhánh.

## Resume, disk và debug

Session/total cap10/26h là soft cap: pause ở ranh giới an toàn, booster đang fit có thể chạy vượt cap. Không hứa toàn bộ14recipe sẽ xong trong một session. Quota thực và tốc độ T4 cần đo ở tài khoản bạn. `PAUSED` không được xuất main giả từ một bank thiếu thành viên.

Để resume: giữ **toàn bộ thư mục `v10_run`**, tạo Kaggle Dataset từ output, Add Input cùng competition, dùng **đúng notebook release/config/packages** rồi Run All. Notebook tự tìm `run_contract.json` revisionV10; nếu nhiều run thì đặt `RESUME_FROM=Path("/kaggle/input/.../v10_run")`. Nó kiểm source/data/config/package hashes, tái dùng completed trials/folds/models. Đường dẫn input/output có thể đổi. `SESSION_HOURS` và `TOTAL_HOURS` được phép điều chỉnh theo quota còn lại. Không resume từ debug ZIP nhỏ.

Dense encodings chỉ ở RAM, cache giới hạn một design; không ghi hàng chục dense array ra disk. Teacher margins nhỏ được nén; completed models có checksum. Không nhân checkpoint mỗi epoch. TabM giữ best/last, có batch/epoch resume; tree fit dở sẽ chạy lại. Reserve1GiB được kiểm ở safe boundaries, không phải bảo đảm tuyệt đối chống đầy disk khi một model/save đang chạy.

Các file cần xem/gửi:

- `status.json`: RUNNING/PAUSED/ERROR/COMPLETE và phase gốc.
- `logs/runtime.log`, `logs/events.jsonl`: stage/model/fold/HPO/backend/heartbeat30s/free disk.
- `last_error.txt`, `development/hpo/.../trial_*.json`: exception gốc và traceback; không chỉ wrapper assertion của papermill.
- `debug_bundle.zip`: JSON/log/text gọn, không chứa model/CSV; gửi file này để chẩn đoán.
- `audit_report.json`, `ensemble/meta_cv.json`, `ensemble/selection_candidates.json`, `ensemble/selection_frozen.json`: lý do lựa chọn và đối chiếu AUDIT.
- `ensemble/selected_meta_weights.json`, `final_meta_weights.json`, `ensemble/base_rank_correlations.json`: weights/hệ số thực, tên thành viên, độ trùng lặp rank. AUDIT có số dòng/số fraud để tránh diễn giải quá mức AUC từ ít positive.
- `full_refit_manifest.json`: đủ14 thành viên, mỗi refit đã học mọi training row.
- `prediction_bank.npz`: ID thật, base OOF, fold/full test margins, tên/họ model để ensemble tiếp. OOF conditional on HPO.

## Nộp gì và đánh giá ra sao

Chỉ nộp khi `status=COMPLETE` và `smoke=false`. File chính: `/kaggle/working/v10_run/submission.csv`. So sánh thêm `submission_before_rank_fusion.csv`, `submission_additive_control.csv`, fold/full ensemble và các single CSV. Không chọn lại bằng AUDIT rồi gọi đó là đánh giá độc lập. Nếu public main kém before-fusion thì phải kiểm lại correction, không coi công thức Dennis là mặc nhiên tốt với bank khác.

Đã kiểm local:12 tests thực thi estimator/offset/leakage/ID/checkpoint/debug; notebook16cells chạy hết14recipe, DEV+final crossfit/HPO/refit trên1,200 raw original sample rows,120test rows cố ý đảo ID. **Đây là SMOKE CPU, chưa full T4/699,960 rows và chưa có public/private score V10.** Không đảm bảo0.9555/0.956/0.95726. Báo cáo [verification](../../reports/v10/local_verification.json) phân biệt rõ từng phạm vi.
