# S6E11 V3 — kết quả của lần chạy này

    - Chế độ: full; seed: 314159; thời gian tới bước báo cáo: 8.73 giờ.
    - Train/test: 699,960/299,984; lựa chọn đóng băng bằng SELECT: **tree_mix_0.25**.
    - SELECT AUC: 0.95224204; AUDIT AUC: 0.95040374; AUDIT AP: 0.53237157.
    - Submission: `submission.csv`. Không phải điểm Kaggle; audit nội bộ đã có lịch sử phát triển.
    - Tuning: `tuning_summary.csv`, `optuna_*.csv`, `trial_status.json`, `optuna.db`.
    - Từng fold: `development_fold_metrics.csv`, `final_fold_metrics.csv`, `*_fold_assignment.csv`.
    - Số cây/overfit: `logs/fit_*.json`, `learning_curves/*.csv`; train score là resubstitution.
    - Dữ liệu/feature: `input_schema.csv`, `input_fingerprints.json`, `schemas/`, `ablation.csv`.
    - Ensemble: `frozen_choice.json`, `selection_metrics.csv`, `audit_metrics.csv`, `audit_uncertainty.json`.
    - Xác suất: `prediction_diagnostics.csv`, `calibration_bins.csv`, `*_correlation_*.csv`.
    - Phân đoạn/lỗi: `select_segment_metrics.csv`, `select_false_*_examples.csv`.
    - Log: `logs/run.log`, `logs/events.jsonl`. Nếu lỗi được Python bắt: `failure.json`.
    - Gửi lại `debug_bundle.zip` cùng điểm public và cấu hình Kaggle để phân tích lần tiếp theo.
    - Checkpoint không tự resume; không có file failure.json không bảo đảm không bị Kaggle kill/OOM.
    