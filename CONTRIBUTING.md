# Cách làm chung

| Người | Phụ trách | Reviewer thường xuyên |
|---|---|---|
| Bạn (A) | Lead, data/split, baseline LightGBM, quyết định/submit | C |
| Thành viên 2 (B) | CatBoost/XGBoost, V4 execution/checkpoint, môi trường | A |
| Thành viên 3 (C) | GLM/MLP, ensemble, phân tích lỗi, report/demo | B |

Một task có một owner chịu trách nhiệm bàn giao. Đổi tên tạm khi thêm thành viên.
Ngày/giờ UTC+7; 24 giờ chủ động/người trong 6 ngày (4 giờ/ngày), runtime máy ghi riêng.

1. Pull main, mở nhánh codex/t02-data-split (ví dụ).
2. Không ghi đè V1–V4 đã lưu; thử nghiệm mới ở notebooks/experiments/task_model.ipynb hoặc module qua PR.
3. A giữ data contract/split; B giữ tree params/runtime; C giữ ensemble protocol/report.
4. B tích hợp pipeline cuối từ raw đến CSV. V4 FULL/MLP là thử nghiệm tùy quota; C đánh giá additive/diversity, không mở full run trùng.
5. Ghi mọi thử nghiệm, kể cả kết quả âm, theo reports/experiments/TEMPLATE.json; liên kết Kaggle output/version.
6. Mỗi PR có reviewer khác owner, kiểm provenance/validation và artifact; merge khi đã review.

V1–V4 cùng tồn tại trong main; không tạo 4 repo hoặc 4 nhánh lâu dài. Commit phản ánh lịch sử gom repo thật.
Tag baseline-v3 sau T05/T06 đối chiếu baseline/protocol, submission-final sau T16, report-v1 sau T18.
Không tạo tag để ám chỉ nghiên cứu/chạy mới đã hoàn thành trong lần gom repo.

Cập nhật Coreach mỗi ngày: đã làm / bằng chứng / vướng / bước tiếp theo.
Đề xuất họp 15 phút lúc 21:00 nếu nhóm thống nhất; chưa tạo lịch tự động.
Nhóm tự chọn license nếu muốn công khai. Giữ attribution; kiểm quyền dùng lại nguồn trước đổi public.
