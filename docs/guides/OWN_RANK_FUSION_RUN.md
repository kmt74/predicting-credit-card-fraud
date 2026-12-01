# V8 Own Rank Fusion — dùng prediction của nhóm

> V8 chỉ hậu xử lý cached team predictions. Run đã quan sát nạp 11 streams V3/V4, không có fresh LONG/Tabular bank. [Catalog repo:](../EXPERIMENT_INDEX.md)

[Notebook chạy độc lập](../../notebooks/v8_own_rank_fusion_logged.ipynb) áp dụng kỹ thuật zero-zone/rank fusion/clipped residual/tail damping lên **kết quả V4 và các bank tương thích của bạn**. Không tải prediction cộng đồng, không cần pinned inputs V7, không gọi LLM hoặc tải model weights. Base models đã train trước được tái sử dụng; notebook chỉ học vùng rủi ro thấp và lớp correction/ensemble mới.

## Input và chạy

Add Input **Predicting Credit Card Fraud competition** và dataset **Ver4 output** hiện có. Dataset có thể mang tên bất kỳ; notebook tìm thư mục chính chứa `oof_fit_v4.csv`, `select_predictions.csv`, `audit_predictions.csv`, `submission_logistic_rank.csv`. Các bản sao `debug_bundle` bên trong không bị coi là version khác. Nếu có nhiều V4 độc lập, đặt `V4_ROOT` tới version đúng. Giữ các `submission_v3_*.csv`/`submission_v4_*.csv` trong cùng thư mục để thêm từng model.

Dùng CPU rồi Run All. Không cần quota T4. Internet tắt được nếu NumPy/Pandas/SciPy/sklearn đã đủ version; package thiếu thì bật Internet để pip cài. Pip không lưu download cache. Không có prediction API hoặc client mạng trong engine own-only.

Output FULL COMPLETE của LONG hoặc Tabular Lab là tùy chọn. Notebook chỉ thêm nếu IDs/roles/labels khớp V4 và status không phải smoke. Bank không khớp được bỏ qua có lý do trong `input_manifest.json` và events log. Nếu có nhiều thư mục, có thể chỉ định `EXTRA_BANK_ROOTS`. Không gán các dòng thiếu prediction thành0, không ghép OOF theo vị trí, không dùng submission test-only để giả lập SELECT.

V4 component development dùng `a0.5|single::<model>` và đúng `submission_<model>.csv`; anchor là `a0.5|logistic_rank` cùng `submission_logistic_rank.csv`. Đây là cùng alpha0.5 đã được V4 xuất ở hai phía. LONG dùng heldout_bank/final_bank và kiểm thêm labels/roles.npz; Tabular dùng select/audit/test prediction banks. Test phía các pipeline cũ có thể là full-data refit trong khi held-out là FIT-only: sự thay đổi training-size vẫn là giới hạn cần theo dõi.

## Phần được adapt

1. Giữ nguyên các models đã train. Tạo các view từng model, rank consensus theo family và consensus cân bằng family để nhiều model cây không tự áp đảo một nhánh tabular.
2. Tìm các vùng ít rủi ro **chỉ từ FIT**: merchant risk/velocity và nhóm CLEAN (zero CVV retries/disputes, các warning flags đều False). Candidate boundary nằm dưới positive đầu tiên trong từng slice, có minimum sample size và upper-bound filter. Greedy chọn tối đa4region có coverage mới. Không dùng cố định bốn ngưỡng từ notebook người khác.
3. Freeze vùng trước tuning. Ghi riêng số fraud ở SELECT/AUDIT; zero FIT fraud không bảo đảm zero ở những tập khác hay test. Bound là conditional sau discovery thích nghi.
4. Nested5fold trong SELECT chọn alternative, mức rank mixing/ngoại suy, correction dấu ±, cap90/95/99%, có/không tail damping và none/soft/hard zone treatment. Tối đa2bước correction để thử phần innovation sau bước trước. Mỗi outer-validation label không đi vào search của fold đó.
5. Search giữ **mọi positive** của training partition rồi lấy mẫu negatives ngẫu nhiên. Budget25K là mềm nếu số positive quá lớn. Rank/CDF được tính từ toàn training partition, không từ sample đã đổi class ratio. Sau screening, top20recipe được kiểm lại bằng AUC trên **mọi training row** trước khi commit từng bước; không giữ bước chỉ có vẻ tốt trên sample nhưng làm giảm AUC training đầy đủ.
6. Gate cần mean outer delta≥0.0001, ít nhất4/5fold dương và lower fold-t90%>0. Đây là consistency heuristic của correction mới trên lịch sử development, không phải CI độc lập của toàn bộ base-model history. Nếu không đạt, `submission.csv` giữ nguyên xác suất anchor V4; challenger vẫn có file riêng để đánh giá.
7. Fit final correction trên SELECT, ghi `selection_frozen.json`, sau đó mới báo AUDIT. Không đổi recipe sau khi xem AUDIT trong cùng run. Áp recipe và cap đã khóa vào prediction test của nhóm. Không chọn weight bằng public leaderboard.

Nếu một bộ prediction hiện có không cung cấp tín hiệu mới đủ tốt, postprocessing không tự tạo ra phần thông tin mà public upstream đã có. Việc source public đạt score cao không chứng minh cùng alpha hoặc ngưỡng sẽ làm V4 tăng tương ứng. Bản này có thể giữ anchor; đó là kết quả gate, không phải một score cải thiện đã đo.

## Log của cả hai bản

V7 tái lập và V8 own-only đều có:

| File | Nội dung |
|---|---|
| logs/runtime.log | stdout/stderr, phase và thời gian chạy |
| logs/events.jsonl | Sự kiện có run_id, timestamp UTC, free disk, input identities, kết quả search/fold |
| effective_config.json, runtime.json | Config thực và Python/package versions |
| input_manifest.json | Input hashes, bank đã thêm/bỏ và lý do |
| status.json | RUNNING/COMPLETE/ERROR cùng failing phase, lỗi gốc và traceback khi có |
| last_error.txt | Traceback gốc khi lỗi, thay vì chỉ AssertionError wrapper |
| debug_bundle.zip | Logs/config/JSON nhỏ gọn, không đóng gói hàng loạt model/prediction |
| logs/setup.log | Output pip khi cần cài package; setup failures còn ghi last_error.txt |

Gửi `debug_bundle.zip` khi cần debug. Nếu setup lỗi trước engine, gửi `last_error.txt` và `logs/setup.log`. V7 logs vẫn ghi rõ public artifact lineage; V8 không đọc hoặc download những artifact đó. URL query/Bearer trong text log được che; không dump environment variables/secrets.

## Output và chạy tiếp

`submission.csv` là selected hoặc fallback anchor; `submission_challenger.csv` là correction candidate; `submission_anchor.csv` làm đối chứng; `submission_fit_zones_only.csv` tách riêng giả thuyết vùng rủi ro thấp. Các CSV này chỉ từ prediction của nhóm.

`nested_select_report.json` lưu delta từng fold; `selection_frozen.json` lưu recipe/gate; `evaluation.json` chứa SELECT và reused AUDIT. Source/data/config hashes trong `run_contract.json` ngăn reuse sai run. Các outer folds hoàn thành có checkpoint và prediction hash; chạy lại sẽ reuse. Nếu phiên đã mất, Add Input toàn bộ own_rank_v8 output và đặt `RESUME_FROM`, giữ đúng config/source/input.

Không đổi `OUT` rồi coi search khác là cùng run, không dùng V7/public output làm own checkpoint. Nếu thay source hoặc input, dùng OUT mới. Chỉ reuse local artifact đáng tin của nhóm. Notebook không cần giữ dense design matrices hoặc neural weights nên disk nhỏ hơn các pipeline train trước; debug bundle giới hạn dung lượng.

## Bằng chứng kiểm thử

Xem `reports/own_rank/LOCAL_TEST_REPORT.json`. Tests kiểm ID alignment, role/label mismatch, loại SMOKE bank, thêm LONG/Tabular đúng contract, giữ positive, AUC có ties, training-row confirmation, audit-label perturbation invariance, outer-checkpoint reuse, CSV equality khi resume và traceback/debug bundle khi cố tình gây lỗi. Full notebook được chạy trên bank V4 thực có sẵn và full-size local reconstructed raw fixture. Raw fixture không khẳng định byte CSV gốc; không có public AUC mới được xác nhận.
