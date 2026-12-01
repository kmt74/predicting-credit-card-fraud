# V5 FULL — T4 ×2, không LLM

> V5 lịch sử đã chạy nhưng không vượt retained V4 anchor; xem V6_DEBUG_FINDINGS cho nguyên nhân và score riêng. [Catalog repo:](../EXPERIMENT_INDEX.md)

V5 là thí nghiệm mới để vượt file V4 `submission_logistic_rank.csv` public **0.95146** trong ảnh người dùng cung cấp ngày 25/11/2026. Mục tiêu 0.9555–0.956 chưa được đo hoặc bảo đảm. V1–V4 được giữ nguyên để đối chiếu.

## Chạy ngay trên Kaggle

1. Import [notebook V5](../../notebooks/v5_full_t4x2_no_llm.ipynb).
2. Add Input competition `playground-series-s6e11`.
3. Add Input **output V4 COMPLETE của nhóm**: cần `oof_fit_v4.csv`, `select_predictions.csv`, `audit_predictions.csv`, `submission_logistic_rank.csv`. Có thể chọn output notebook V4 đã chạy; không cần upload lại ZIP nếu output đã ở Kaggle. Nếu dùng ZIP local, giải nén trước khi tạo private dataset. Không attach cả V3 lẫn V4 nếu làm tự phát hiện input bị trùng tên.
4. Settings → **GPU T4 ×2**; Internet On nếu cần cài thư viện. Không cần API key. Giữ `MODE="FULL"`, session 10.5 giờ, tổng 28 giờ. Save Version → Save & Run All.
5. Đọc `v5_run/status.json`. **COMPLETE và smoke=false** mới là full run hoàn tất. `PAUSED` cần tiếp tục; `ERROR` đọc `status.json`, `logs/resnet.log`, `logs/periodic.log`.

Notebook chứa toàn bộ source, không cần clone GitHub. Engine chạy hai tiến trình độc lập: GPU 0 cho residual net/fast ensemble, GPU 1 cho periodic net. Không phải data parallel; không cộng VRAM của hai T4 thành một GPU lớn. Boosters chạy CPU đồng thời để tránh tranh GPU.

## Các thí nghiệm mặc định

| Nhánh | Tuning thực tế | Final training |
|---|---|---|
| Residual tabular / fast ensemble | 40 trial: width 192–512, 2–5 blocks, 1/4/8 members, dropout, lr, weight decay, BCE + pairwise ranking | 5 folds × 2 seeds và 2 full refit, cho cả FIT và toàn train |
| Periodic numeric embedding | 40 trial: width/depth, số tần số 4/8/16, scale tần số, dropout/lr/WD/ranking loss | Cùng crossfit/refit; mọi trọng số và tần số đều học |
| LightGBM | Tối đa 32 trial hoặc 40 phút; gồm cây rất nông 3–4 leaves tới cây sâu hơn | 2 seeds, fit FIT rồi toàn train; số cây chọn từ INNER FIT |
| XGBoost / CatBoost | Mỗi họ tối đa 32 trial hoặc 40 phút | 2 seeds, FIT/full train |
| GLM | 5 giá trị C trên cùng raw/digit/TE view | FIT/full train |
| Ensemble | 8 cấu hình logistic stack logit/rank, crossfit trên SELECT; thêm fixed anchor blends và single models | Fit meta trên toàn SELECT, đóng băng trước khi tính AUDIT |

NN tối đa **100 epoch/trial**, chỉ xét early stopping từ epoch 10, patience 12. Không ép chạy thêm khi validation đã giảm. HPO chỉ dùng INNER FIT; epoch được chọn dùng lại cho crossfit và full refit, với cùng lịch learning rate theo epoch. Đây là train từ đầu và tuning toàn bộ trọng số, không phải finetune pretrained model.

Các lớp fast ensemble và periodic là triển khai tùy chỉnh; **không gọi chúng là RealMLP/TabM chính thức**. Ý tưởng và nguồn nghiên cứu nằm trong [V5_RESEARCH.md](../research/V5_RESEARCH.md).

## Feature và validation

Giữ nguyên chuỗi CSV khi xây key. Raw numeric + signed log, chữ số hàng đơn vị/hàng chục/phần thập phân, exact value, rounded values, prefix 2/3/4 và suffix 2 chữ số, sáu categorical interactions cố định. Target log-odds và count của key dùng **5-fold GroupKFold** trên phần train của stage; duplicate features nằm cùng group. Prior cũng chỉ tính từ phần train của fold. Key chưa thấy về prior/count 0.

NN học raw/digit/one-hot view, không bị buộc đi theo GLM offset như V4. Quantile transform fit lại trong **từng training fold**, không fit trên validation. Danh mục raw được lấy từ dữ liệu không nhãn train/test; đây là bước vocabulary transductive, không dùng target test.

FIT/SELECT/AUDIT lấy đúng ID từ output V4; kiểm nhãn, ID, group và hash. Anchor development **`a0.5|logistic_rank`** khớp cách V4 xuất `submission_logistic_rank.csv`; không thay bằng `a1.0|logistic_rank`.

Sau tuning, neural OOF giúp kiểm crossfit/bagging; do HPO đã nhìn một phần FIT, OOF này không phải nested CV hoàn toàn độc lập. Ensemble được crossfit trên SELECT rồi refit meta trên toàn SELECT. Chỉ sau khi ghi `frozen_selection.json` mới tính AUDIT. AUDIT từng được xem ở V3/V4, nên chỉ là bằng chứng nội bộ có điều kiện; public/private vẫn cần submission thật.

## Budget và resume

Tổng 28 giờ là **trần ngân sách qua các phiên**, không phải dự báo pipeline chắc chắn hoàn tất trong 28 giờ. Chưa benchmark full trên T4 ×2. HPO NN chạy đủ số trial mặc định nếu còn ngân sách; tree HPO có cả trần thời gian. Không tự giảm số trial/epoch hoặc coi run dở là hoàn tất.

Trước deadline của phiên, neural lưu model, optimizer, AMP scaler, batch/epoch và RNG; trial đang chạy được tiếp tục. Completed trials/predictions được giữ. CPU booster không có resume giữa cây: nếu bị Kaggle kill cứng giữa trial, trial đó được chạy lại; completed trials vẫn được tái sử dụng. HPO TPE sampler được khởi tạo lại seed khi resume nên toàn bộ chuỗi trial có thể khác một phiên liên tục; từng trial và prediction đều được ghi lại.

Khi PAUSED: lưu output, mở phiên mới cùng notebook, **Add Input toàn bộ output V5 vừa chạy**, kèm competition và V4 ban đầu. `RESUME_FROM` tự phát hiện nếu có đúng một output V5; nếu có nhiều, điền Path của thư mục có `contract.json` mới nhất. Không chỉ lấy ZIP log. Code/config/library versions, raw input và baseline hashes phải khớp; thay đổi cần run directory mới. Không sửa cấu hình giữa chừng để lách contract.

Budget đo theo thời gian thực của pipeline, không phải cách Kaggle tính quota; tự đối chiếu quota hiển thị của tài khoản. Checkpoint có thể dùng nhiều phiên. Nếu hết tổng ngân sách mà chưa COMPLETE, cần thêm ngân sách hoặc khởi chạy một cấu hình nhỏ hơn từ đầu.

## File cuối

- `submission.csv`: lựa chọn từ SELECT CV; nếu cải thiện dưới 0.00001 so với đối chứng thì giữ anchor.
- `submission_challenger.csv`: stack thử nghiệm được chọn bằng SELECT CV; có thể kém anchor.
- `submission_anchor.csv`: đối chứng của nhóm, không phải điểm mới.
- `submission_<component>.csv`: single-model/alpha ablation.
- `selection_metrics.csv`, `frozen_selection.json`, `audit_report.json`, `select_correlations.csv`, `prediction_bank.npz`.
- Từng họ: `chosen.json`, Optuna DB/trial metrics, curve NN, component predictions; full refit NN giữ weight + quantile transform.
- `contract.json`, `runtime_contract.json`, `sessions/`, `status.json`: tái lập và resume.

Không có auto-submit hoặc tối ưu theo điểm public. Chọn tối đa số file được Kaggle cho phép và ghi lại public score thực đo. Muốn phân tích tiếp, gửi output hoàn chỉnh của V5; không dùng metric smoke để kết luận chất lượng.

## Ràng buộc không LLM

Theo yêu cầu của người dùng: không API LLM, không inference/finetune LLM local, không pretrained language weights, không tokenizer ngôn ngữ, không public ensemble có nguồn gốc LLM. Không dùng TabPFN/foundation-model dependency. V5 chỉ cần raw competition và prediction V4 do nhóm tự train; V4 cũ chỉ dùng tokenizer tạo key chứ không train/inference language model. Source V1–V4 vẫn giữ nguyên để bảo toàn lịch sử.

Đã mở [trang rules](https://www.kaggle.com/competitions/playground-series-s6e11/rules) nhưng công cụ web không đọc được nội dung. Không tự khẳng định đây là điều khoản chính thức của Kaggle; đây là ràng buộc bắt buộc của pipeline theo lời người dùng.
