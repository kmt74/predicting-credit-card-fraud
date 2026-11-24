# Artifact và tái hiện

Git giữ code, params/hashes và metric tổng hợp. data/raw/, artifacts/, submissions/ được ignore.
Lấy dataset Kaggle sau tham gia/đồng ý rules; lần tạo repo này không tự nhận rules hoặc submit.

Path output V3 đã thấy trong log:
/kaggle/input/notebooks/khcminhtin/mullet-ver1/s6e11_v3_full_20261108T175550005184Z

Path khi Add Input có thể khác; chọn đúng saved version đã hoàn tất.
Giữ toàn bộ run_manifest/input_fingerprints/split_manifest, OOF fit/full, SELECT/AUDIT predictions, fold assignments và bốn submission CatBoost/XGBoost/LightGBM/spline.
V4 reuse cần predictions thật; debug ZIP riêng không đủ. Resume V4 cần toàn bộ output có checkpoints và cùng contract/config.

Data V3: 699960 train / 299984 test. Input hashes ở reports/v3_measured/input_fingerprints.json.
Hash anchor ở reports/baseline.json. scripts/check_submission.py kiểm schema/ID/xác suất và in hash.
Mỗi run lưu commit/notebook/config/input/split/fold hashes, seed, versions, hardware, mode, trials thực tế, runtime, Kaggle output link/version.

V3 cũ SAVE_MODELS=False: có OOF/submission không có nghĩa có model serialized để inference lại.
requirements-v3-observed.txt ghi core versions cũ, không phải environment lock đã được dựng lại.
GPU/CUDA theo runtime Kaggle; V4 cần torch/tokenizers tương thích.
Kiểm quota thật trước chạy dài, thử quick/reduced trước. Không suy ra quota hiện tại từ chat cũ.
