# Báo cáo kết quả: dự đoán gian lận thẻ tín dụng

## 1. Mục tiêu và kết quả

Bài toán yêu cầu xếp hạng các giao dịch theo xác suất gian lận trên dữ liệu bảng có nhãn mất cân bằng. Nhóm phát triển từ baseline LightGBM đến mô hình đa thành phần, sử dụng ROC-AUC để so sánh kết quả public và private.

**V11 là phiên bản đạt điểm cao nhất của nhóm trên cả hai leaderboard: public 0.95295 và private 0.94864.** So với V4 logistic-rank, V11 tăng 0.00149 public AUC và 0.00019 private AUC. So với V10, mức tăng tương ứng là 0.00189 và 0.00041.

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

## 2. Pipeline và các hướng cải tiến

Pipeline gồm sáu bước: kiểm tra dữ liệu và chia tập; xây dựng đặc trưng; huấn luyện base models; tạo dự đoán out-of-fold; chọn ensemble; huấn luyện cuối và xuất submission.

Các hướng thử nghiệm tập trung vào ba lớp cải tiến:

- **Biểu diễn dữ liệu:** đặc trưng lexical/chữ số, tương tác giữa biến, encoding phân cấp và spline để khai thác tín hiệu trên các giá trị có cấu trúc.
- **Mô hình:** LightGBM, XGBoost, CatBoost, GLM và các neural controls; teacher và residual learners bổ sung cách học phần tín hiệu còn lại.
- **Kết hợp dự đoán:** probability/logit/rank blend, logistic stacking, ExtraTrees stacking, greedy/bagged ensemble và hiệu chỉnh thứ hạng có điều kiện.

Mỗi lớp giải quyết một vấn đề khác nhau. Đặc trưng giúp mô hình nhận ra cấu trúc dữ liệu; mô hình tạo các cách xếp hạng bổ sung; ensemble khai thác phần tín hiệu có ích giữa các thành phần. Kết quả cuối được đánh giá bằng private leaderboard thay vì chỉ dựa vào mức tăng public.

## 3. V3: baseline mạnh và giá trị của ensemble

LightGBM đạt public 0.95119, private 0.94763 và là đối chứng đầu tiên. Ensemble tree-mix đạt public 0.95101 nhưng private tăng lên 0.94791, cao hơn LightGBM **0.00028**. Logistic stacking cũng đạt private 0.94790, tăng **0.00027**.

| Phương án V3 | Public | Private |
|---|---:|---:|
| LightGBM | 0.95119 | 0.94763 |
| Tree-mix ensemble | 0.95101 | 0.94791 |
| Logistic stacking C=1 | 0.95098 | 0.94790 |
| ExtraTrees stacking | 0.95096 | 0.94783 |
| Logit mean | 0.95055 | 0.94728 |
| Probability mean | 0.95034 | 0.94715 |

**Kết luận:** thứ tự trên public không phản ánh đầy đủ kết quả private. Stacking và tree-mix khai thác được tín hiệu bổ sung, trong khi trung bình đều làm giảm chất lượng của baseline. Vì vậy, chất lượng thành phần và cách học trọng số quan trọng hơn việc tăng số model trong ensemble.

## 4. V4: cải thiện bank và kết hợp thứ hạng

V4 logistic-rank đạt private **0.94845**, tăng **0.00082** so với LightGBM V3. So với các single models V4, rank ensemble tăng **0.00017** so với XGBoost và **0.00022** so với LightGBM.

| Phương án V4 | Public | Private |
|---|---:|---:|
| Logistic-rank | 0.95146 | 0.94845 |
| XGBoost | 0.95121 | 0.94828 |
| LightGBM | 0.95119 | 0.94823 |
| CatBoost | 0.95071 | 0.94816 |
| MLP128 | 0.95078 | 0.94808 |
| MLP512 | 0.95089 | 0.94800 |
| GLM | 0.95056 | 0.94794 |

**Kết luận:** cải thiện prediction bank kết hợp rank-meta tạo ra bước tiến rõ hơn so với trung bình đều của V3. MLP512 hơn MLP128 trên public nhưng thấp hơn trên private; tăng kích thước mạng không đem lại lợi ích nhất quán trong thí nghiệm này.

## 5. V5 và V8: kết quả của các hướng mở rộng

### Neural models trong V5

V5 giữ được mức điểm của V4 ở submission chính: public 0.95146, private 0.94845. Các nhánh Periodic và ResNet riêng lẻ thấp hơn đáng kể:

| Phương án V5 | Public | Private |
|---|---:|---:|
| Submission chính | 0.95146 | 0.94845 |
| Periodic a0.0 | 0.94659 | 0.94235 |
| Periodic a1.0 | 0.94591 | 0.94187 |
| ResNet a0.0 | 0.94370 | 0.93891 |
| ResNet a0.5 | 0.94372 | 0.93887 |
| ResNet a1.0 | 0.94358 | 0.93867 |

**Kết luận:** mở rộng neural và thời gian tuning chưa tạo ra một thành phần đủ mạnh để vượt baseline. Với cấu hình đã thử, ưu tiên hợp lý là cải thiện representation, teacher và đóng góp của từng model trước khi tăng thêm kích thước mạng.

### Rank correction trong V8

V8 thử điều chỉnh thứ hạng trên prediction bank sẵn có. Challenger đạt public 0.95151; zones-only đạt 0.95153. Private của hai biến thể này chưa có trong bảng kết quả.

**Kết luận:** hậu xử lý tạo ra mức dịch chuyển public nhỏ, trong khi trọng tâm nâng chất lượng vẫn là xây dựng thêm tín hiệu từ dữ liệu và base models. Đây là lý do hướng tiếp theo chuyển sang train bank mới rồi mới ensemble.

## 6. V10 và V11: so sánh hai hướng tổng hợp

| Phiên bản | Public | Private |
|---|---:|---:|
| V4 logistic-rank | 0.95146 | 0.94845 |
| V10 | 0.95106 | 0.94823 |
| V11 | **0.95295** | **0.94864** |

V10 đạt private 0.94823, thấp hơn V4 **0.00022**. Kết quả này cho thấy một pipeline mới và nhiều thành phần hơn chưa đủ để vượt đối chứng: hiệu quả phải được xác nhận ở submission cuối.

V11 đạt private **0.94864**, cao hơn V10 **0.00041** và V4 **0.00019**. Thiết kế V11 tổng hợp đặc trưng phân cấp/spline, crossfit teacher, residual learners, lựa chọn ensemble theo nhóm mô hình và correction có gate. Đóng góp riêng của từng khối là nội dung cần đo bằng ablation.

**Kết luận:** V11 là phương án tốt nhất trong các phiên bản đã có kết quả của nhóm. Mức tăng private nhỏ hơn mức tăng public, nên giá trị của V11 nằm ở việc nâng cả hai chỉ số và vượt đối chứng cuối cùng, thay vì chỉ tạo một đỉnh public score.

## 7. Bài học kỹ thuật và kết luận

1. **Đánh giá đồng thời public và private.** V3 cho thấy hai leaderboard có thể đảo thứ tự các mô hình gần điểm nhau. Private là căn cứ đánh giá kết quả cuối.
2. **Ưu tiên tín hiệu bổ sung hơn số lượng model.** V4 rank-meta vượt các single models, trong khi mean blend V3 thấp hơn LightGBM.
3. **Tăng độ phức tạp phải đi kèm đóng góp đo được.** MLP512, Periodic và ResNet chưa chứng minh lợi ích so với các đối chứng trong cấu hình đã thử.
4. **Tách cải thiện pipeline và cải thiện kết quả.** V10 bổ sung hướng train mới nhưng chưa vượt V4; V11 mới là bản nâng private lên 0.94864.

Nhóm chọn **V11** làm kết quả tổng hợp cuối cùng. Hướng phát triển tiếp tập trung vào ablation teacher/feature/ensemble và kiểm độ ổn định qua nhiều split, từ đó giữ lại những thành phần đem lại lợi ích thực tế.

## Tài liệu kèm theo

[Các phiên bản và kỹ thuật](EXPERIMENT_INDEX.md) · [Phụ lục submission và phương pháp đánh giá](../reports/leaderboard/2026-12-01/TECHNICAL_NOTES.md) · [Hướng dẫn chạy V11](guides/V11_FINAL_GUIDE.md).
