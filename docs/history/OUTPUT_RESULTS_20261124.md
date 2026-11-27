# Tổng hợp output Kaggle S6E11

Đã kiểm tra bốn file results*.zip trong Downloads. Nội dung thực tế là **V1, V3 và một run V4 được tải hai lần**. Chưa tìm thấy output V2 trong bốn ZIP này; không gắn nhãn V2 cho kết quả V3.

| ZIP gốc | Phiên bản/run | Trạng thái | Cách lưu trong gói đầy đủ |
|---|---|---|---|
| results.zip | s6e11_balanced_20261108T100102116071Z — V1 | Có metrics và 9 submissions | S6E11_OUTPUTS_FULL.zip → V1/original_output.zip |
| results (1).zip | s6e11_v3_full_20261108T175550005184Z — V3 | Có metrics và 14 submissions | S6E11_OUTPUTS_FULL.zip → V3/original_output.zip |
| results (2).zip | s6e11_v4_full_20261110T110126214001Z — V4 | COMPLETE, nội dung trùng (3) | Không nhân đôi; ghi trong manifest |
| results (3).zip | s6e11_v4_full_20261110T110126214001Z — V4 | COMPLETE, 144 components | S6E11_OUTPUTS_FULL.zip → V4/original_output.zip |

Hai ZIP V4 khác bytes ZIP ngoài nhưng **mọi file bên trong trùng path/size/CRC32/SHA256**. Gói tổng hợp chỉ giữ results (3).zip. ZIP gốc trong Downloads không bị thay đổi hoặc xóa.

## Điểm thực sự có trong output

| Run/phương án | SELECT AUC | AUDIT AUC | Public |
|---|---:|---:|---|
| V1 — LightGBM được chọn | 0.94485271 | 0.94324304 | Chưa có bằng chứng từ ZIP; chat cũ báo khoảng 0.946 |
| V3 — tree_mix_0.25 mặc định | 0.95224204 | 0.95040374 | 0.95101 theo ảnh cũ |
| V3 — LightGBM anchor | 0.95211479 | 0.95038321 | 0.95119 theo ảnh cũ |
| V4 — a1.0 logistic_logit được chọn | 0.95333258 | 0.95120451 | Chưa xác nhận |

Không so trực tiếp V1 với V3/V4 như một thí nghiệm cùng split. V3/V4 dùng audit đã tham gia phát triển; đây là đánh giá nội bộ.

## V4 đã hoàn tất

- status.json = COMPLETE; component_metrics có 144 dòng và đủ 144 checkpoint NPZ.
- GPU cuda:0; thời gian session khoảng 1.263 giờ; dùng lại output V3.
- So với anchor V3 LightGBM trên cùng AUDIT, delta AUC = **0.00082130**, CI 95% **[0.00024870, 0.00148993]** theo file đã lưu. CI là conditional after selection, chưa hiệu chỉnh việc thử nhiều phương án; không thay public/private score.
- Vì vậy thông tin trước đây “chưa xác nhận V4 COMPLETE” đã được thay bằng bằng chứng từ archive. **Chưa có bằng chứng điểm Kaggle V4.**

## Mở file nào để dùng

- Dùng V3 làm anchor: S6E11_OUTPUTS_FULL.zip → V3/original_output.zip → s6e11_v3_full_20261108T175550005184Z/submission_lightgbm.csv.
- Dùng V4 đã hoàn tất: S6E11_OUTPUTS_FULL.zip → V4/original_output.zip → s6e11_v4_full_20261110T110126214001Z/submission.csv. Giữ submission_anchor.csv và submission_challenger.csv để đối chiếu.
- Ensemble research: dùng OOF/SELECT/AUDIT predictions theo ID của từng run, các bảng selection/audit/correlation; đọc config và provenance trước khi trộn.
- Resume/reuse V4: giữ toàn bộ output có checkpoints/, không chỉ debug_bundle.zip.

Gói FULL giữ nguyên bytes của ba ZIP gốc, mỗi ZIP nằm đúng thư mục phiên bản. Giải nén gói FULL, rồi giải nén original_output.zip của phiên bản cần dùng.
Gói REVIEW chỉ chứa báo cáo, params, metrics, correlation và manifest nhỏ, thuận tiện đọc/chia sẻ trong nhóm; không chứa full OOF/checkpoints/submission.

## Kiểm tra đã thực hiện

- Đọc toàn bộ file trong cả 4 archive: kiểm CRC và tính SHA256 từng file.
- So SHA256 tất cả member để xác nhận ZIP V4 trùng nội dung.
- Kiểm 38 submission của 3 run: header id,is_fraud; 299984 ID duy nhất; thứ tự ID khớp submission chính cùng run; probabilities finite [0,1].
- Chưa có sample_submission.csv raw chính thức tại bước kiểm này; ID được đối chiếu với file submission chính đã xuất của từng run.
- Không retrain model hoặc tự nộp Kaggle trong lần tổng hợp.
