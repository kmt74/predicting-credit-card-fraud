# Predicting Credit Card Fraud

Dự án của nhóm ba thành viên trong [Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11). Bài toán dự đoán xác suất gian lận thẻ tín dụng; đánh giá bằng ROC-AUC.

**V11 đạt kết quả tốt nhất của nhóm: public 0.95295, private 0.94864.**

## Kết quả

| Phiên bản | Public | Private |
|---|---:|---:|
| V3 LightGBM | 0.95119 | 0.94763 |
| V3 ensemble | 0.95101 | 0.94791 |
| V4 logistic-rank | 0.95146 | 0.94845 |
| V5 | 0.95146 | 0.94845 |
| V8 challenger | 0.95151 | Chưa có |
| V8 zones-only | 0.95153 | Chưa có |
| V10 | 0.95106 | 0.94823 |
| V11 | **0.95295** | **0.94864** |

V11 cải thiện **0.00019 private AUC so với V4** và **0.00041 so với V10**. [Báo cáo phân tích](docs/OUTPUT_RESULTS.md) trình bày quá trình thử nghiệm, so sánh mô hình và kết luận.

## Chạy notebook

1. Mở [notebook V11](notebooks/v11_own_final_pipeline_no_llm.ipynb) trên Kaggle.
2. Thêm dữ liệu cuộc thi gồm `train.csv`, `test.csv`, `sample_submission.csv`.
3. Chọn GPU T4 ×2, bật Internet, giữ `MODE="FULL"`, rồi Run All.
4. Lấy `v11_run/submission.csv` khi run hoàn tất; giữ toàn bộ output để resume và phân tích.

[Hướng dẫn V11](docs/guides/V11_FINAL_GUIDE.md) · [Hướng dẫn V10](docs/guides/V10_FRESH_TRAIN_GUIDE.md) · [Danh sách notebook](notebooks/README.md).

## Cấu trúc repo

| Thư mục | Nội dung |
|---|---|
| `notebooks/` | Notebook chạy trên Kaggle và các phiên bản thử nghiệm |
| `src/` | Xử lý dữ liệu, huấn luyện, ensemble và xuất dự đoán |
| `requirements/` | Bộ thư viện cho từng hướng thử nghiệm |
| `docs/` | Báo cáo kết quả, hướng dẫn chạy, nghiên cứu và tài liệu phát triển |
| `reports/` | Bảng số liệu, cấu hình, kết quả kiểm tra và phụ lục kỹ thuật |
| `planning/` | Kế hoạch kỹ thuật và phân công sprint |
| `scripts/` | Build notebook, kiểm tra repo và công cụ phân tích |
| `tests/` | Kiểm thử pipeline và tính nhất quán dữ liệu |

[Mục lục tài liệu](docs/README.md) · [Các hướng thử nghiệm](docs/EXPERIMENT_INDEX.md) · [Quy trình cộng tác](docs/development/CONTRIBUTING.md).
