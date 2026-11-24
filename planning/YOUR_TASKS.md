# Việc cụ thể của bạn (A)

Bạn phụ trách **data/validation + LightGBM + điều phối/submit**, 24 giờ chủ động. Hai bạn còn lại chịu trách nhiệm trees/V4 và GLM/MLP/ensemble/report.

**Hôm nay 24/11 — T01, 2 giờ:**

- Tự thêm 2 collaborator GitHub; đổi A/B/C thành tên thật trên Coreach.
- Kiểm/lập cùng team Kaggle, đọc rules và hạn chia sẻ/merge team.
- Duyệt baseline LightGBM V3 0.95119; chỉ định bạn là người submit.
- Nhờ B kiểm V4 status/quota thật, nhờ C chốt metric/protocol.

**25/11 — T02, 4 giờ:** lấy 3 CSV chính thức; so SHA256; kiểm ID/duplicate/target; đóng băng split/folds V3; bàn giao đường dẫn artifact cho B/C.

**26/11 — T04, 3 giờ:** so manifest/input/split/anchor hash, check submission_lightgbm.csv với sample thật. C review rồi tag baseline-v3. Không lấy nhầm submission.csv ensemble 0.95101.

**27–28/11 — T06, 4 giờ:** ablation LightGBM có đối chứng trên cùng split, chỉ đổi một nhóm feature/smoothing mỗi lần; ghi AUC/AP/runtime và kết quả âm, B review.

**29–30/11 — T13, 3 giờ:** review frozen selection của C rồi xem AUDIT, đánh giá delta/CI/AP/runtime; giữ anchor nếu gain chưa đủ; B kiểm quyết định.

**30/11 — T14, 2 giờ:** kiểm CSV, nộp và chọn final trước **20:00 UTC+7**, lưu submission ID/time/score thật/commit; C xác nhận. Hạn chính thức 06:59 sáng 01/12.

**01–03/12 — T17, 3 giờ:** fact-check nguồn/attribution và từng con số trong report của C, nêu reused audit và hạn chế dữ liệu synthetic.

**07/12 — T21, 3 giờ:** nghiệm thu repo/artifact/report/demo, ghi đóng góp thật, tag report-v1; task thiếu evidence vẫn chưa Done.

Review/họp ngắn được tính trong công sức dự kiến. Xem tiêu chí/dependency đầy đủ ở [SPRINT_2_WEEKS.md](SPRINT_2_WEEKS.md).
