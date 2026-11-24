# S6E11 V4 — COMPLETE

    Selected: a1.0|logistic_logit; internal AUDIT AUC 0.95120451. Public score chưa đo.

    Session: 1.26 giờ; device cuda:0; reused V3: True.

    - `submission.csv`: lựa chọn được đóng băng bằng SELECT, chỉ có khi COMPLETE.
    - `submission_challenger.csv`: ứng viên SELECT cao nhất, có thể khác lựa chọn sau kiểm tra độ ổn định.
    - `submission_anchor.csv`: LightGBM V3 nếu đã attach output, nếu không là residual LightGBM V4.
    - `component_metrics.csv`, `curves/`, `logs/`: từng model/bag/fold, số cây/epoch, AUC/AP/logloss/Brier và thời gian.
    - `feature_manifest.json`: keys, dropped constants, tokenizer hash và phạm vi count features.
    - `selection_metrics.csv`, `frozen_selection.json`, `audit_metrics.csv`, `audit_uncertainty.json`: lựa chọn và kiểm tra nội bộ.
    - `checkpoints/*.npz`: dự đoán từng component; chỉ dùng từ V4 có contract khớp.
    - `status.json`: trạng thái chính xác. Kaggle Complete có thể là V4 PAUSED theo kế hoạch.
    - Nếu PAUSED: Add Input output V4 này vào phiên mới, kèm cùng V3 input, giữ cấu hình và chạy lại.
    - Không cần tắt điều kiện GPU; CPU full sẽ chậm hơn và không dùng chung checkpoint CUDA.
    - `debug_bundle.zip` phục vụ phân tích; resume cần output chứa `checkpoints/`, không chỉ ZIP debug.
    - Không có cam kết AUC >0.953; public/private score chỉ biết sau submission thật.
    