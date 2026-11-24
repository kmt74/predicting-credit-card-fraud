# Cộng tác kỹ thuật

| Người | Hướng xuyên suốt | Task |
|---|---|---|
| Khúc Minh Tiến | LightGBM, EDA, feature engineering, kiểm độ ổn định | T01/T04/T07 |
| Sơn Trần | CatBoost/XGBoost, tuning, OOF, train/inference cuối | T02/T05/T08 |
| Châu Nguyễn Tố Trinh | Giải thích baseline ensemble, blend/stack, final ensemble | T03/T06/T09 |

Một task 1–2 ngày, khoảng 6 giờ chủ động. Mỗi người có 3 task, tổng 18 giờ trong 6 ngày; không chia việc vụn chỉ để đủ một task mỗi ngày.
Mỗi thí nghiệm phải có đối chứng, cùng split và kết luận. Kết quả âm được giữ lại để nhóm không lặp ý tưởng đã thử.

1. Pull main, mở nhánh codex/task-id-noi-dung.
2. Giữ V1–V4 nguyên bản; code thử mới trong notebooks/experiments/ hoặc module nếu tiện tái sử dụng.
3. A chia sẻ split/feature recipe; B giữ trainer/params và prediction bank; C giữ ensemble experiments. Không chạy full baseline trùng nhau.
4. PR ghi giả thuyết, thay đổi, AUC/AP/delta/runtime, config và link artifact; reviewer theo task kiểm so sánh/leakage.
5. Git giữ code/config/metric, không raw data/model/OOF lớn. Theo dõi experiments bằng reports/experiments/TEMPLATE.json.

Mốc chính: prediction bank mới cuối 27/11; cấu hình cuối trước 16:00 ngày 28/11; final predictions trước 14:00 ngày 29/11; CSV trước 19:00, A nộp trước 20:00.
Không yêu cầu task quản lý repo, họp, slide hoặc nghiệm thu riêng. Một trang kết luận kỹ thuật và notebook/bảng kết quả là đủ.
Nhóm tự thống nhất license nếu muốn công khai; giữ nguồn tham khảo trong code/tài liệu.
