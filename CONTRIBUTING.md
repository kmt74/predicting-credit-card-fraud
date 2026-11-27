# Cộng tác kỹ thuật

## Workflow hiện tại

Theo yêu cầu của chủ repo, thay đổi do Codex thực hiện trên **kmt**, push nhánh đó rồi merge vào **main** sau checks. Không force-push hoặc viết lại lịch sử để di chuyển các commit đã lên main. Nếu branch có thay đổi từ người khác, fetch/đọc diff và hợp nhất trước.

```text
git fetch origin
git switch kmt
git pull --ff-only origin kmt
python scripts/validate_repo.py
python scripts/build_experiment_index.py --check
python scripts/validate_v10.py
git push origin kmt
```

Khi changes/checks đã sẵn sàng theo phạm vi được giao, merge kmt vào main, push main và trở về kmt. Không tự đánh dấu task Coreach Done hoặc gửi thông báo cho thành viên từ thao tác Git.

Model/code mới cần source manifest/notebook parity và tests đúng nhánh; docs-only không retrain model. Report có version/variant/scope/source; cập nhật `reports/experiments/registry.json`, chạy builder `--write` rồi `--check`. Không sửa raw report/score cũ; thêm observation mới. Xem [validation](docs/VALIDATION_PROTOCOL.md) và [artifact contract](docs/ARTIFACTS.md).

## Phân công sprint ban đầu — snapshot24–29/11/2026

Bảng và các mốc dưới là kế hoạch ban đầu, không phải trạng thái chạy live. Backlog hiện tại ở [EXPERIMENT_BACKLOG](planning/EXPERIMENT_BACKLOG.md).

| Người | Hướng xuyên suốt | Task |
|---|---|---|
| Khúc Minh Tiến | LightGBM, EDA, feature engineering, kiểm độ ổn định | R01 + T01/T04/T07 |
| Sơn Trần | CatBoost/XGBoost, tuning, OOF, train/inference cuối | R02 + T02/T05/T08 |
| Châu Nguyễn Tố Trinh | Giải thích baseline ensemble, blend/stack, final ensemble | R03 + T03/T06/T09 |

Mỗi người có 1 task khảo sát + POC (4 giờ) và 3 task thực nghiệm (4 + 6 + 4 giờ), tổng 18 giờ trong 6 ngày. Khảo sát phải có paper/docs bên ngoài, phân biệt phần baseline đã có và chạy thử ít nhất một kỹ thuật mới.
Mỗi thí nghiệm phải có đối chứng, cùng split và kết luận. Kết quả âm được giữ lại để nhóm không lặp ý tưởng đã thử.

1. Đồng bộ code chung; Codex làm trên kmt theo workflow ở trên. Các thành viên có thể thống nhất nhánh review riêng, không ghi đè code của nhau.
2. Giữ V1–V4 nguyên bản; code thử mới trong notebooks/experiments/ hoặc module nếu tiện tái sử dụng.
3. A chia sẻ split/feature recipe; B giữ trainer/params và prediction bank; C giữ ensemble experiments. Không chạy full baseline trùng nhau.
4. PR ghi giả thuyết, thay đổi, AUC/AP/delta/runtime, config và link artifact; reviewer theo task kiểm so sánh/leakage.
5. Git giữ code/config/metric, không raw data/model/OOF lớn. Theo dõi experiments bằng reports/experiments/TEMPLATE.json.

Mốc chính: prediction bank mới cuối 27/11; cấu hình cuối trước 16:00 ngày 28/11; final predictions trước 14:00 ngày 29/11; CSV trước 19:00, A nộp trước 20:00.
Không yêu cầu task quản lý repo, họp, slide hoặc nghiệm thu riêng. Một trang kết luận kỹ thuật và notebook/bảng kết quả là đủ.
Nhóm tự thống nhất license nếu muốn công khai; giữ nguồn tham khảo trong code/tài liệu.

Reviewer của R task phải đọc nguồn và nhận xét tính khả thi, giúp cả nhóm tiếp cận hướng ngoài phần mình đang triển khai.
