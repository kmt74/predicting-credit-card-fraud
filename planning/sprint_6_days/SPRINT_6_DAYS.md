# Sprint 6 ngày: khảo sát kỹ thuật mới và thực nghiệm

**12 task: 3 task khảo sát + POC ngoài baseline, 9 task chạy/so sánh/tích hợp.**
Giữ 24–29/11/2026 và **18 giờ chủ động/người**. R01/R02/R03 được ưu tiên làm từ đầu sprint; giảm phần tái kiểm tra baseline để dành khoảng 4 giờ/người cho khám phá hướng mới.

| Người | Khảo sát ngoài pipeline | Thực nghiệm/áp dụng | Chạy cuối |
|---|---|---|---|
| Tiến (A) | R01 feature/encoding mới, 24–25/11 | T01 baseline 24–25/11; T04 ablation gồm hướng mới 26–27/11 | T07 robustness/freeze 28/11 |
| Sơn (B) | R02 RealMLP/EBM/TabPFN, 24–26/11 | T02 booster baseline 24–25/11; T05 tuning/OOF + model mới nếu đạt, 26–27/11 | T08 final train/inference 28–29/11 |
| Trinh (C) | R03 greedy selection/multi-level stack/dynamic selection, 24–26/11 | T03 chẩn đoán ensemble từ V4 output 24–25/11; T06 so phương pháp mới/cũ 26–27/11 | T09 final ensemble và đối chiếu Kaggle 29/11 |

## Điều kiện hoàn thành task khảo sát

1. Đọc ít nhất **3 kỹ thuật** từ paper, tài liệu chính thức hoặc code công khai có thể kiểm tra.
2. Ghi kỹ thuật nào V3/V4 đã có, kỹ thuật nào mới; so lợi ích kỳ vọng, leakage risk và compute.
3. Chọn **ít nhất 1 kỹ thuật chưa triển khai** để viết POC và chạy với đối chứng cùng subset/split.
4. Giao bảng kết quả/code và quyết định mở rộng hoặc loại. Chỉ đọc, liệt kê tên hoặc sửa code cũ chưa đủ.

Các hướng được ghi là gợi ý khảo sát, không phải kết luận đã phù hợp hay đã tốt hơn baseline. Không buộc chạy full mọi kỹ thuật; model/ensemble mới chỉ vào final khi có predictions/OOF hợp lệ và đủ bằng chứng.

## Mốc kỹ thuật

- R01 bàn giao trước 18:00 ngày 25/11; R02/R03 trước 18:00 ngày 26/11 để đưa vào vòng thí nghiệm ngày 3–4.
- T05 có OOF bank mới trước 18:00 ngày 27/11; T06 chốt so sánh sau khi nhận bank, trước 23:00.
- A freeze candidate/policy trước 16:00 ngày 28/11; B final predictions trước 14:00 ngày 29/11; C giao CSV trước 19:00; A nộp trước 20:00.
- Phần đọc/code/chuẩn bị có thể chạy song song; task chỉ hoàn tất khi đã nhận đủ đầu vào cần đo. Không mở vòng search bắt buộc mới sau ngày 4.

Baseline: LightGBM V3 public lịch sử 0.95119. Toàn bộ task vẫn Todo; cập nhật kế hoạch không tạo training/submission mới.
Deadline Kaggle 01/12/2026 06:59 UTC+7 theo [timeline](https://www.kaggle.com/competitions/playground-series-s6e11/overview/abstract).

[Chi tiết và nguồn khởi đầu của từng task](TASK_GUIDE.md) · [CSV 12 task](COREACH_TASKS_6_DAYS.csv) · [Pipeline](../../docs/development/PIPELINE_END_TO_END.md).
