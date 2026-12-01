# V10.1: sửa TabM NaN và cứu tiến trình results (5).zip

## V10.1.1: bỏ qua contract snapshot trong debug_bundle

Log mới dừng ở cell1 với hai đường dẫn: `.../v10_run` và `.../v10_run/debug_bundle`. Bộ auto-discovery V10.1 quét mọi `run_contract.json`; khi `debug_bundle.zip` được giải nén trong dataset, bản sao contract trong đó bị tính thành một run thứ hai. Đây là lỗi bootstrap, không phải TabM/disk hay mất cache. Warning debugger/frozen modules ở đầu log không phải exception gây dừng.

V10.1.1 chỉ nhận output có `roles.npz` cùng contract hợp lệ, bỏ qua snapshot con của một run đầy đủ, ưu tiên output hiện có trong OUT và vẫn yêu cầu chọn rõ nếu có hai run đầy đủ độc lập. Debug-only input sẽ báo thiếu full output, không tự mở một run mới. Engine/source hashes và training revision `v10-fresh-1.1` giữ nguyên: **ZIP/dataset resume đã tạo vẫn dùng được**, không phải train lại13HPO.

Nếu dùng notebook cũ, sửa cell1 thành đường dẫn từ log:

```python
RESUME_FROM=Path('/kaggle/input/datasets/khcminhtin/s6e11-v10-1-resume-input/v10_run')
```

Hoặc import notebook V10.1.1 mới và giữ `RESUME_FROM=None` để tự nhận đúng root. Giữ FULL/T4×2 và dataset input hiện có.

Đã qua23tests; chạy notebook hai lần với input mô phỏng đúng root + debug_bundle được giải nén, tự giữ seed74, chọn working OUT ở lần hai, cache được reuse và19CSV không đổi byte. [Báo cáo bootstrap](../../reports/v10_1/discovery_fix_verification.json). Không lặp lại FULL GPU vì phần training không đổi.

## Lỗi được xác nhận

Archive `results (5).zip` (88,622,631 bytes), run V10.0 FULL trên T4×2, dừng sau khoảng3,870.9s ở DEV HPO:

```
RuntimeError: No successful HPO trial for tabm_encoded
  neural.py: validation predict -> roc_auc_score(yv, score)
ValueError: Input contains NaN.
```

Cả4TabM trials đều cùng lỗi;13recipe khác đã có `chosen.json`. Không phải lỗi disk hoặc thiếu competition. `hardware.json` xác nhận XGB/TabM trên cuda:0, CatBoost trên cuda:1. Seed thực của người dùng là **[74]**, khác default[20] trong bản cũ.

Checkpoint TabM lưu ở batch400/epoch0 trong cả4trial vẫn có mọi tensor hữu hạn, history chưa có epoch thành công. Cảnh báo nhiều feature chỉ có2bin edges không phải exception. Các dấu hiệu này khoanh vùng lỗi ở prediction validation, cần kiểm cả phạm vi input/PLE và precision; không đủ để khẳng định chính xác validation row nào gây lỗi vì archive không lưu design matrix.

V10.0 bật FP16 autocast cho train/predict, PLE có thể ngoại suy ngoài khoảng bin của training. Đã tái hiện trường hợp input hữu hạn nhưng lớn ở held-out khiến đường forward FP16 trả NaN/Inf trên CPU; forward đã sửa cho kết quả hữu hạn. Đây là regression test cơ chế, không phải tái hiện toàn bộ CUDA run. [PyTorch AMP](https://docs.pytorch.org/docs/2.15/amp.html) ghi rõ FP16 có thể overflow và không phù hợp mọi model; GradScaler không sửa overflow của forward prediction.

## Những gì đã sửa

- TabM dùng **FP32** ở cả train/inference; vô hiệu autocast trong forward kể cả có context bên ngoài. Không thay CUDA Torch bằng CPU wheel.
- Clip input PLE theo min/max bin **học từ training side**; không dùng nhãn hoặc statistics của validation để chọn bounds. Các nhánh cây/GLM giữ nguyên.
- Unique bin edges sau khi cast float32, gộp edge quá sát, xử lý constant/near-constant features. Thống kê số feature2edges thay vì in hàng trăm warning giống nhau.
- Kiểm input/logits/gradient hữu hạn ngay tại nguồn. Không dùng `nan_to_num` để chế prediction hoặc bỏ nhánh lỗi rồi báo COMPLETE.
- `neural_numerics.json` ghi precision, shapes, maxabs, số giá trị apply nằm ngoài train bins; `NEURAL_NUMERICS` xuất vào events log.
- Checkpoint FP32 có signature mới; **không nạp lại checkpoint TabM lỗi FP16**.

## Chạy tiếp mà không mất13HPO

Import notebook **V10.1**, T4×2, Internet On, FULL. Add Input:

1. Competition S6E11 gốc.
2. **Output của chính run lỗi results (5)**, hoặc giải nén gói `S6E11_V10_1_RESUME_INPUT.zip` thành một Kaggle Dataset rồi Add Input dataset đó. Hai cách là lựa chọn thay thế; chỉ thêm một để auto-discovery không gặp nhiều run.

Dataset input không cần tên cố định. Cần giữ nguyên cây thư mục có `v10_run/run_contract.json`, `development/hpo`, `teachers`, `sessions` và các file liên quan; chỉ upload `debug_bundle.zip` là không đủ.

Giữ `MODEL_SEEDS=None`: notebook tự kế thừa **[74]** và toàn bộ training config trước đó. Run All. Không chuyển SMOKE hoặc tắt TabM giữa resume. Nếu có nhiều output V10 thì đặt `RESUME_FROM=Path('/kaggle/input/.../v10_run')` đúng dataset này.

Migration chỉ cho phép source V10.0 đã nhận diện bằng hash, cùng data/packages/Python/config/seed, đúng failure4TabM trials trước crossfit, đủ13non-neural choices. Nó giữ nguyên HPO/teacher caches; chuyển trial/checkpoint TabM lỗi vào `recovery/v10_1/failed_tabm_trials`, lưu legacy contract và nhật ký migration, sau đó chỉ retry DEV TabM HPO. Nếu không khớp, dừng với lý do cụ thể thay vì bỏ qua contract.

Gói resume đã chuẩn bị được kiểm trên archive thật: giữ nguyên byte của các cache được giữ lại; loại checkpoint TabM hỏng khỏi ZIP bàn giao, không sửa file ZIP gốc. Không đưa dữ liệu/prediction riêng vào GitHub.

Sau TabM HPO, notebook còn phải chạy DEV crossfit/refit, ensemble/AUDIT và final retune/crossfit/full refit theo pipeline đầy đủ. **Giữ13HPO không có nghĩa đã xong training toàn bộ.** Session ledger vẫn tính khoảng64.5phút đã dùng; soft cap10h/session và26h/tổng. Muốn run mới hoàn toàn thì bỏ input output cũ và dùng OUT trống.

## Kiểm thử và giới hạn

- 17tests: có reproducer FP16 overflow, FP32 bounded inference, near-constant bins, input NaN rejection, mid-batch checkpoint/resume; migration giữ13choices/seed74 và từ chối source/seed/data thay đổi; các regression offset/ID/encoder/ensemble tiếp tục qua.
- Notebook tự chứa17cells/11modules chạy CPU SMOKE đủ14recipe, HPO/crossfit/refit/export; thử lại notebook resume để kiểm config auto-inherit và CSV equality.
- Migration được chạy trên nội dung archive thật; [verification](../../reports/v10_1/verification.json) ghi phạm vi từng kiểm tra và CI source commit.
- Chưa chạy FULL T4 sau hotfix, chưa có public score V10.1. FP32 có thể chậm hơn FP16. Cần xem log thực khi chạy Kaggle; không hứa một phiên sẽ hoàn tất toàn pipeline.

File chính sau COMPLETE: `/kaggle/working/v10_run/submission.csv`. Khi còn lỗi, gửi `debug_bundle.zip` mới cùng `status.json`; `neural_numerics.json` trong bundle sẽ giúp phân biệt input phạm vi rộng, gradient lỗi hay backend.
