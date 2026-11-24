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

## Output đã khôi phục từ Downloads

Xem [OUTPUT_RESULTS.md](OUTPUT_RESULTS.md) và reports/results/RESULTS_MANIFEST.json.
V1, V3 và V4 có archive đầy đủ; hai archive V4 trùng nội dung. Chưa thấy output V2.
V4 có oof_fit_v4.csv, oof_full.csv, select_predictions.csv, audit_predictions.csv và 144 checkpoints. Nhóm có thể dùng prediction bank để nghiên cứu ensemble ngay sau khi đối chiếu ID/split/config.
Run V4 đã quan sát mất ~1.263 giờ GPU và reuse V3; đây là runtime một run, không bảo đảm cho máy/config khác.
Gói S6E11_OUTPUTS_FULL.zip giữ nguyên ZIP gốc theo phiên bản; giải nén gói, rồi original_output.zip của phiên bản muốn dùng. Gói S6E11_OUTPUTS_REVIEW.zip chỉ có báo cáo/params/metrics/hashes.
