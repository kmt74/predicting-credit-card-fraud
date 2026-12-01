# Chạy V6 LONG với 3 người: đầu vào, job và cách ghép

**Update: đã có [LONG all-in-one cho một người](../../notebooks/v6_long_all_in_one_no_llm.ipynb), xem [hướng dẫn](../../docs/guides/LONG_RUN_GUIDE.md).** Các worker A/B/C dưới đây vẫn là phương án thiết kế chưa triển khai. V6.2 và LONG all-in-one chưa có worker mode; không nhân ba toàn notebook rồi gọi là chia workload.

## 1. Chia theo model, không chia mỗi người một phần dataset

| Người / job | Model và công việc | Máy cho vòng pilot/HPO | Output |
|---|---|---|---|
| **Tiến — A: data/additive/LGB** | Khóa data/splits/release; M0 GLM control; M1 hierarchical GLM; M2 sparse spline/OHE; M3 LGB; tạo teacher đúng training partition cho residual branches | CPU; không cần bật GPU | Shared raw/split contract; stage-specific transforms/OOF teacher; predictions + trials + models A |
| **Sơn — B: native/boosters** | M4 CatBoost native/encoded; M5 XGB BCE standalone/residual | T4 ×2 nếu quota cho phép: Cat một card, XGB card còn lại | Predictions theo cùng stage/folds, tuning/failures và model manifests B |
| **Trinh — C: ranking/additive/ensemble** | M6 bounded XGB pairwise pilot; M7 EBM new view; viết/kiểm merger; ghép pipeline/meta/wrapper, diagnostics và final CSV | CPU cho EBM/meta; GPU cho ranking nếu có quota | Predictions C; nested pipeline/wrapper reports; frozen selection; main/challenger/anchor |

M0 bắt buộc, tối đa 3 recipes mới được giữ cho confirmation/full. Sau shortlist, người nào không còn model được giữ hỗ trợ kiểm artifacts hoặc nhận training tasks còn lại từ **job manifest đã khóa**. Không tự đổi fold, seed hoặc params để tạo thêm bank.

Mỗi người có quota riêng phải kiểm trên tài khoản thực; không giả cả ba còn 30 giờ hay có thể cộng quota thành một session. Thời gian chạy song song không bằng tổng giờ máy. Các cap LONG là ngân sách kế hoạch, chưa benchmark thời gian end-to-end.

## 2. Cả ba cần chuẩn bị gì?

**Bắt buộc chung:**

1. Competition input S6E11 gốc có `train.csv`, `test.csv`, `sample_submission.csv`. Không dùng canonical reconstruction làm final input.
2. Output **V4 COMPLETE của nhóm**, cùng một version. Tối thiểu cần `oof_fit_v4.csv`, `select_predictions.csv`, `audit_predictions.csv`, `submission_logistic_rank.csv`; nên giữ toàn output để có đối chứng/component metadata. Có thể lấy từ archive `results (3).zip` đã kiểm trước đó; upload thư mục output sau giải nén, không chỉ một submission.
3. Một code release/config chung và bundle splits do A tạo **sau khi có worker implementation**. Bundle ghi source/data/V4/config hashes, role IDs và grouped fold IDs. B/C không tự random split lại.
4. Quyền đọc private inputs/output của nhóm trên môi trường chạy. Không đưa raw labels, OOF, checkpoints vào Git; Git giữ source/config/metrics. Không cần GPT/LLM API key hoặc Kaggle API key để chạy notebook tương tác bằng Add Input.
5. Disk/RAM/driver/package/quota thực được preflight; Internet khi cần cài dependency. Hai T4 là hai card riêng, không gom thành một model có 32 GB VRAM.

**Không bắt buộc:** output V1/V2/V3/V5/V6.2. Các file này hữu ích để debug lịch sử, không là điều kiện train LONG mới từ raw. V4 được dùng cho role/anchor comparison; không đưa cached V4 predictions vào confirmation folds mới.

## 3. Những notebook/entry point cần có trước khi giao chạy

Tên dưới đây là **dự kiến, chưa tồn tại như artifacts runnable**:

| Artifact dự kiến | Người chạy | Phạm vi |
|---|---|---|
| `00_prepare_shared.ipynb` | A, chạy một lần | Schema/hash/split/resource checks; deterministic raw/digit cache; job manifest |
| `01_worker_A.ipynb` | A | Recipes A, chỉ các stage/fold/task được manifest chỉ định |
| `02_worker_B.ipynb` | B | Recipes B, cùng contract; nhận teacher theo stage nếu residual |
| `03_worker_C.ipynb` | C | Recipes C, cùng contract |
| `04_merge_validate_refit.ipynb` | C | Validate contracts, chọn shortlist/freeze, meta/wrapper, final export; sinh các wave jobs tiếp theo |

Worker notebook cần cấu hình task/stage từ manifest, resume completed tasks và xuất package có version. Không sửa source giữa các worker hoặc giữa session resume. Merger phải từ chối artifact khác release/fold/config/training lineage.

Shared cache chỉ gồm raw features hoặc deterministic transforms không dùng labels, cùng role/fold registry. **Không** dùng một TE/scaler/spline-knot/GLM teacher fit trên toàn FIT cho outer fold loại một phần FIT. Learned transforms và teacher phải cache theo chính training IDs của từng task.

## 4. Thứ tự chạy — ba wave, có điểm đồng bộ

### Wave 1 — pilot và broad tuning

1. A chạy prepare một lần; đưa shared contract vào input chung.
2. A/B/C chạy các recipe được phân công trên cùng INNER FIT. B có thể chạy native Cat/raw standalone XGB trong lúc đợi encoded view/teacher; C làm raw ranking probe, EBM và kiểm merger.
3. Encoded/residual recipe chỉ chạy sau khi có đúng stage-specific encoding/teacher, hoặc tự tạo bằng source chung và training IDs tương ứng. Teacher của INNER không thay teacher outer/full.
4. Gửi **toàn output** gồm trial metrics/failures/config/predictions/resource logs, không chỉ best AUC hoặc `submission.csv`.
5. C đối chiếu cost/marginal value, khóa library **M0 + tối đa 3 recipes mới**, seed policy và inference candidates trước confirmation. Freeze bằng manifest để cả ba cùng dùng.

Dự trù pilot/HPO mỗi người khoảng 2–4 giờ hoạt động máy tùy họ và overlap; đây không phải benchmark. Broad HPO không được dùng hết phần dành cho confirmation/full refit.

### Wave 2 — xác nhận và freeze

1. Với mỗi outer FIT fold k, worker train inner-fold models trên outer-train và trả crossfit scores cho outer-train, rồi refit outer-train để predict outer-valid. HPO cục bộ chỉ trong outer-train; params global đã học qua outer-valid không được dùng làm warm start.
2. C fit meta từ outer-train bank và chấm outer-valid. Mọi worker cùng outer registry; không thay bằng cached V4 score.
3. Sau confirmation, freeze pipeline; workers tạo FIT-crossfit bank và FIT-refit predictions cho SELECT/AUDIT. C fit FIT meta, rồi chạy nested SELECT wrapper để chọn blend V4/new pipeline và inference policy. Freeze trước báo reused AUDIT.
4. Chỉ sau freeze mới phát full-train jobs. Không chạy full models từ đầu rồi chấm new full-trained predictions trên SELECT như holdout.

Internal crossfit sau HPO là conditional on chosen parameters; internal meta CV trên một bank chung không tự là independent validation của toàn pipeline. Outer pipeline predictions mới dùng đánh giá procedure; adaptive history vẫn phải công khai.

### Wave 3 — full train và nộp

1. A/B/C chỉ chạy recipe đã được giữ: full-data crossfit bank cho final meta, full refit trên **toàn bộ 699,960 rows**, hai seeds nếu manifest LONG đã khóa như vậy, teacher/transforms đúng stage.
2. C nhận full outputs, fit final meta theo frozen procedure, áp inference/wrapper policy; xuất main/challenger/anchor và các branch diagnostics.
3. A kiểm IDs/schema/finite/probabilities/hash/rank roundtrip và status COMPLETE. Chỉ một người được nhóm chỉ định submit, tránh submit trùng. Notebook không tự submit.

Không lấy ba submission CSV rồi average là hoàn thành thiết kế LONG. Thiếu crossfit/held-out predictions và training lineage thì không thể chọn ensemble weight có kiểm chứng.

## 5. Hợp đồng output mỗi người phải trả

Lưu dưới package riêng `worker_A/`, `worker_B/`, `worker_C/`; không cùng ghi một database/output directory. Tối thiểu:

- `status.json`: COMPLETE/PAUSED/ERROR **của stage/task**, không gán COMPLETE cho cả pipeline chỉ vì worker xong pilot.
- `run_manifest.json`: release/config/data/V4 hashes, worker, recipes, versions/backend, training/task/fold hashes, RNG/seed, score convention (raw margin/probability), inference variant.
- `metrics.json` và `trials/`: AUC/AP/calibration phụ, runtime/RAM/VRAM, best rounds, failures; không chỉ lưu winner.
- Prediction files có `id`, `recipe`, `stage`, `outer_fold`, `inner_fold`, `seed`, `score`. Keys không áp dụng ghi rõ; đánh dấu score raw/probability. Có thể NPZ/Parquet kèm schema; không ép mọi thứ thành CSV hàng trăm MB.
- `models/`, `transforms/`, `teacher_lineage/` đúng task nếu cần resume/refit/inference. Ghi training ID set/hash và prediction ID set/hash; inner bank không trộn in-sample predictions.

Các prediction roles phải đủ theo wave:

| Stage | Prediction cần có |
|---|---|
| pilot | INNER valid, matched reference |
| confirmation outer k | Outer-train base crossfit bank + outer-valid base scores |
| FIT pipeline | FIT base crossfit bank + SELECT/AUDIT base scores + test variants cần đánh giá |
| full final | Full-train base crossfit bank + test fold-average/full-refit theo manifest |

Merger kiểm exact ID alignment, finite scores, training scope, partition hashes, uniqueness và đủ recipes/seeds trước khi học meta. Không điền prediction thiếu bằng in-sample score hoặc mean tùy ý. PAUSED thì giữ toàn output và resume cùng release/config.

## 6. Nếu muốn bấm chạy ngay hôm nay

Chỉ **một người** chạy [V6.2 notebook đã có](../../notebooks/v6_encoded_residual_no_llm.ipynb): Add Input competition + V4 COMPLETE, chọn CPU, MODE=FULL, Save & Run All; đọc [run guide](../../docs/guides/V6_RUN_GUIDE.md). Không cần V5/V6 cũ và không cần GPU cho main V6.2.

Việc này tạo đối chứng full V6.2, **không triển khai thay V6 LONG**. Ba worker LONG và merger phải được code/test/package trước khi cả ba nhận notebook để chạy. File thiết kế/prompt không phải notebook huấn luyện.
