# Local Tabular Lab — S6E11

> Tabular Lab là nhánh nghiên cứu riêng với pretrained tabular/scratch models; không phải bộ model/weights mặc định của V10. [Catalog repo:](../EXPERIMENT_INDEX.md)

Import [notebook](../../notebooks/tabular_local_t4x2_no_llm.ipynb) lên Kaggle. Đây là experiment riêng để tạo thêm nguồn prediction cho ensemble với cây, không sửa notebook LONG đang có checkpoint.

## Chạy ngay

1. Add Input competition S6E11 gốc. Thêm dataset V4 output đang dùng nếu muốn giữ đúng FIT/SELECT/AUDIT của nhóm. Không cần LONG/V5 output.
2. Chọn GPU T4 ×2, Internet On. Để `MODE="FULL"`, bốn families mặc định, `RUN_TABH2O=False` rồi Run All. TabICLv2 checkpoint công khai được tải một lần và suy luận local; không cần API key.
3. Mỗi GPU chạy một family process. TabM PLE, TabM periodic và FT-style đều train từ đầu. TabICLv2 dùng pretrained tabular checkpoint bằng in-context learning (ICL), không phải language model, không gradient fine-tune trong release này.
4. Nếu cần offline hoàn toàn, tải checkpoint `tabicl-classifier-v2-20260212.ckpt` đúng revision trong notebook, đưa vào Kaggle Dataset, Add Input và tắt `ALLOW_WEIGHT_DOWNLOAD`. Internet chỉ phục vụ cài package/tải weights; predictions không đi qua API bên ngoài.

Default FULL: 3 FIT folds, 2 seeds; mỗi scratch family có3recipe trials, maximum80epochs, AUC early stopping patience12. Có thể đổi `cfg` trước run mới; không đổi giữa resume. Với quota ít, giữ một seed và2families bằng config từ đầu. Các số là caps, chưa benchmark full699,960rows trên T4.

## Vì sao chọn các nhánh này?

| Nhánh | Vai trò trong thử nghiệm | Giới hạn cần hiểu |
|---|---|---|
| TabICLv2 local | Học cấu trúc bảng từ pretrained prior, suy luận trên nhiều context; khác nguồn sai số với cây và NN train từ đầu | Context subset, không dùng đồng thời699krows; ICL không phải gradient fine-tuning |
| TabH2O local tùy chọn | Bám sát notebook tham khảo, thêm một tabular foundation prior độc lập | Weights gated, cần quyền truy cập và môi trường Torch≥2.10; adapter không dùng H2O API |
| Official TabM + PLE | Efficient MLP ensemble với piecewise embeddings cho numeric | Cần tuning và kiểm chứng; không tự suy ra thắng V4 |
| Official TabM + periodic | Numerical representation khác PLE; kiểm tra tín hiệu liên tục/chữ số | Có thể thua PLE hoặc cây; xuất riêng để đánh giá contribution |
| FT-style nhỏ | Attention giữa các cột để học tương tác khác MLP | Implementation gọn lấy cảm hứng FT-Transformer, không tuyên bố tái lập nguyên bản |

[TabM](https://github.com/yandex-research/tabm) mô tả efficient ensembling và khuyến nghị numerical embeddings; [numeric embeddings](https://github.com/yandex-research/rtdl-num-embeddings) cung cấp PLE/periodic. [RTDL](https://github.com/yandex-research/rtdl-revisiting-models) cung cấp nền tảng FT-Transformer. [RealMLP/PyTabKit](https://github.com/dholzmueller/pytabkit) được khảo sát nhưng không thêm vào default: nhóm đã thử MLP/periodic ở V5; ưu tiên thử foundation prior và official TabM trước khi nhân thêm số fits. TabNet/SAINT/TabPFN không được tích hợp vào release này; không gọi adapter khác tên là những model đó.

## Điều chỉnh so với notebook TabH2O tham khảo

Đã đọc source [notebook của jesucristo](https://www.kaggle.com/code/jesucristo/tabh2o-for-predicting-credit-card-fraud) qua public Kaggle kernel pull endpoint ngày26/11/2026. Notebook đó dùng H2O prediction API; có holdout8,000rows, context20K ở holdout và150K khi dự đoán test, giữ tất cả fraud rồi lấy mẫu negatives. Bản mới không gửi dữ liệu tới prediction API. Context sizes và feature view được chọn trong inner FIT và replay theo cùng recipe trên held-out/test; không đánh đồng một holdout nhỏ với full-data quality.

Source tham khảo xác định cột xác suất bằng các nhãn *đã dự đoán*, dễ sai khi model không dự đoán ra class1. Adapter mới lấy positive column từ `classes_`/`result.classes` do model cung cấp, có test cho tình huống mọi nhãn dự đoán đều class0.

## Dữ liệu và imbalance

- Đọc raw CSV dạng string trước để giữ precision. Bỏ `id` khỏi features. Không có target encoding trong các nhánh này.
- Raw view cho foundation: numerics và categorical gốc. Precision view bổ sung cent, độ dài phần thập phân, chữ số nguyên cuối, chu kỳ giờ/ngày và amount/balance log ratio. Không round toàn bộ numeric về2decimal.
- Neural encoders chỉ fit medians/quantiles/vocab trên training partition hiện tại. Unknown/rare categories về bucket0; missing indicators được giữ. PLE bins chỉ dùng training numeric.
- Foundation search:32K và65K all-positive contexts ở raw; thêm32K precision và32K natural-prior control. Mỗi context lấy negatives ngẫu nhiên từ training partition; hai bags đổi negative sample. Nếu positive không vừa context, báo lỗi rõ, không lặng lẽ bỏ fraud.
- Prior intercept correction từ tỷ lệ class trong context về tỷ lệ training pool trước khi average bags. Đây là correction theo giả định case-control, chỉ là xấp xỉ cho ICL; không tuyên bố đã calibration chính xác.
- Scratch models giữ mọi row, BCE không weighting là baseline; một weight2control có intercept correction. Không SMOTE, không bắt minibatch50/50. TabM tính loss từng member rồi average, khi inference mean probabilities các member.

## Các bước thật sự được chạy

Trong mỗi family: inner FIT search → khóa params/epoch budget → FIT crossfit → fit lại trên toàn FIT để dự đoán SELECT/AUDIT/test reference → fit lại trên toàn train để dự đoán test chính. Foundation không có optimizer: full refit nghĩa là toàn train trở thành *eligible context pool*, mỗi context vẫn có số rows giới hạn. OOF trong FIT là conditional on selected inner-FIT params/epochs, không phải nested HPO estimate độc lập.

Neural full refit dùng epoch count đã chọn; medians/quantiles/embeddings fit lại từ training partition tương ứng. Chọn single/pair/all mean hoặc logit mean trên SELECT, ghi frozen recipe rồi mới báo AUDIT. AUDIT của dự án đã được dùng trước đây nên là reused development, không mô tả là test độc lập mới. Không chọn recipe theo public LB.

## TabH2O local

[Model card TabH2O v1.1](https://huggingface.co/h2oai/tabh2o-v1.1) yêu cầu chấp nhận điều kiện truy cập, weights dạng `config.json` và `model.safetensors`. Sau khi bạn đã có quyền tải, đưa hai file vào một Kaggle Dataset rồi Add Input. Đặt `RUN_TABH2O=True` và `TABH2O_DIR=Path("/kaggle/input/.../folder")`. Local `h2ofm==0.43.1` cần Python≥3.12, Torch≥2.10 theo [PyPI](https://pypi.org/project/h2ofm/). Notebook kiểm ngay từ setup; không tự thay CUDA Torch bằng bản tải nhiều GB. Không cần H2O API key. Việc không gọi LLM không đồng nghĩa tự khẳng định mọi pretrained checkpoint đều phù hợp mọi rule; dùng weights được phép cho submission của nhóm.

Release có adapter inference; không thực hiện gradient fine-tuning TabH2O/TabICL. [TabICL official](https://github.com/soda-inria/tabicl) có API fine-tuning riêng, là hướng tiếp theo nếu ICL đóng góp tốt. Không cài thêm dependency training/LLM framework của nhánh đó vào notebook hiện tại.

## Disk, checkpoint và resume

Feature arrays chỉ ở RAM, không ghi hàng loạt dense designs theo từng trial. KV cache chỉ ở memory, TabICL dùng CPU offload thay vì disk offload. Giữ checkpoint current last/best cho neural; khi fit xong xóa optimizer last, khi search đã khóa recipe xóa search weights dư thừa. Giữ weights/encoder của final/CV models và compressed query predictions; không pickle toàn bộ KV cache hay copy CSV train/test vào output. Pip dùng `--no-cache-dir`.

`min_free_gb=1` chủ động PAUSED trước khi disk hết. Đây là reserve mềm, không phải bảo đảm kernel không bao giờ chạm giới hạn; model fit hiện tại vẫn cần đủ RAM/VRAM. OOM lúc query foundation tự giảm query batch, không âm thầm giảm context. Context quá lớn có thể fail recipe và được ghi trong search results.

PAUSED: giữ toàn `tabular_run`, Add Input output đó cùng CSV gốc/V4/weights rồi chạy lại đúng release/config/packages. Auto-detect bằng `RUN_CONTRACT.json`; đặt `RESUME_FROM` nếu có nhiều run. Checkpoint tại batch/epoch cho neural và từng query batch/context cho foundation; đang fit KV context phải build lại. Source/config/data/weight/package hashes được đối chiếu. Không resume LONG bằng notebook này.

Nếu ERROR, xem `status.json`, `logs/<family>.log`, `<family>/search/results.json`. Không chỉ gửi AssertionError ở cell wrapper; nó không phải lỗi gốc. Family đã hoàn thành vẫn có bank và checkpoint riêng. Không tự tuyên bố COMPLETE khi một family fail.

## Ghép với cây sau

Lấy `select_predictions_tabular.csv`, `audit_predictions_tabular.csv`, `test_predictions_tabular.csv`, `oof_fit_tabular.csv`, `role_map.csv` và `BLEND_CONTRACT.json`. Thêm các `submission_<family>.csv` nếu muốn thử từng nhánh trực tiếp.

Nếu dùng V4 roles, prediction SELECT/AUDIT mới được tạo từ models chỉ học FIT. Join cây và tabular **theo id**, kiểm labels/role source trùng rồi chọn weight trên SELECT, khóa trước khi xem AUDIT. Nếu không thêm V4 roles, tree cần train theo `role_map.csv` mới; không ghép hai OOF có cùng số row rồi coi là đúng fold.

`submission_<family>.csv` là final full-data refit/full-pool context. `..._fit_reference.csv` dùng đúng FIT-only training regime như held-out bank, hữu ích để kiểm ảnh hưởng train-size khi chuyển blend sang test. `..._fold_reference.csv` giữ model trung bình các FIT folds. Main `submission_tabular.csv` chỉ là blend giữa các tabular models; bạn sẽ ghép với cây sau.

Để stack trên toàn train, cần OOF của tree và tabular từ cùng training exclusion/folds; bank FIT conditional hiện tại không được quảng cáo là full-train nested stacking matrix. Chỉ có submission test CSV thì có thể average thủ công, chưa có dữ liệu để đo weight tối ưu đáng tin.

## Kiểm thử và giới hạn kết luận

Xem `reports/tabular/LOCAL_TEST_REPORT.json` và `source_manifest.json`. CPU smoke kiểm pipeline, schema/ID/label exclusion/resume; không thay thế full T4 training hoặc public leaderboard. Không có điểm0.9555/0.956 đã xác nhận cho release này.
