# Quy tắc đánh giá chung

Mốc public lịch sử: V3 LightGBM 0.95119. So model nội bộ trên **cùng ID/split/seed/input hashes**.

1. A đóng băng data contract, split_manifest và fold assignments V3; duplicate groups ở cùng fold.
2. TE/prior/imputation/scaler chỉ học từ training của fold; không dùng nhãn validation của chính hàng đang mã hóa.
3. Chọn số cây/epoch bằng inner split; outer OOF dành đánh giá/meta input.
4. Mỗi thí nghiệm đổi một yếu tố; ghi giả thuyết, trials hoàn tất và runtime, kể cả kết quả âm.
5. Chọn candidate/weights trên SELECT; freeze trước AUDIT. AUDIT đã tái sử dụng nên chỉ là kiểm tra nội bộ.
6. ROC-AUC chính; thêm AP, logloss/Brier, fold variance và paired-bootstrap CI delta.
7. Giữ anchor nếu gain chưa đủ. Rule tham chiếu V4: delta SELECT >=0.00015 và lower bootstrap 90% >0; không xem là bảo đảm private LB.
8. Không tune weights lặp theo public. Ghi cả submission không tăng điểm.

Merge OOF theo id, one-to-one, kiểm target/fold/coverage/không missing. Đủ số dòng không tự chứng minh OOF đúng.
Không so raw chênh AUC từ hai split khác nhau như bằng chứng feature tốt hơn.
Sau deadline có thể thêm ablation cho báo cáo, ghi rõ post-deadline, không mô tả ngược là đã dùng để chọn submission.
