# Sau V11 — đo kết quả trước mở thêm model

[V11 plan](V11_FINAL_PLAN.md) đã triển khai teacher rich-vs-exact, hierarchy/sparse, bagged/family-drop và conditional correction gate. Các mục P2/P3/P4 cũ dưới đây trở thành ablation/đo chất lượng, không còn toàn bộ là tính năng chưa có. V11 dùng OUT mới; V10 đang chạy giữ release riêng.

# Hướng thử nghiệm sau V10.1.1

Nguồn: [catalog](../docs/EXPERIMENT_INDEX.md), [run/output đã quan sát](../docs/OUTPUT_RESULTS.md). Mọi mục dưới là **chưa xác nhận kết quả**, không được gọi là đã cải thiện leaderboard. Giữ nguyên release/cache đang resume; thay feature/model/teacher phải dùng OUT/experiment ID mới.

## P0 — Hoàn tất và đọc run mới trước khi mở thêm training

Chạy FULL V11 từ competition hoặc resume13 HPO đã giữ. Xác nhận TabM logits/gradients hữu hạn,14members xong, full_refit manifest ghi đủ training rows. Lưu AUDIT trước final training, frozen recipe/weights, rank correlations, fold/full controls và main/before-fusion/additive CSV. Ghi public từ submission thực; không lấy0.95170950 HPO làm public mới.

**Bàn giao:** small JSON metric/status/config + link full private output, notebook/source/data/roles hashes, seed, failures và runtime. Nếu PAUSED thì resume, không bỏ model để đổi thành COMPLETE. Nếu ERROR thì xử lý root cause từ log trước. Chỉ sau bước này mới kết luận fresh bank khác11stream cũ ra sao.

## P1 — Ablation ensemble và postprocess trên bank mới

**Giả thuyết:** gain có thể đến từ một họ model hoặc correction cụ thể; nhiều model không tự tạo diversity hữu ích.

Trên đúng DEV OOF/SELECT của run mới, so best single, probability/rank/family mean, greedy và ridge. Drop từng family/TabM, so marginal contribution với cùng policy và row IDs; correlation chỉ mô tả. So fold/full/half và main với before-fusion/additive. Freeze recipe trước khi dùng AUDIT để báo kết quả; nếu AUDIT đã xem thì kết luận sau đó phải mang nhãn adaptive/exploratory.

**Bàn giao:** bảng same-split AUC/AP/delta, weights, selection stability; cap/alpha/zone ablation. Không tune trực tiếp theo public, không gán OOF cho test-only public file. Ưu tiên tái dùng bank đã hợp lệ để giảm compute, không retrain chỉ để đổi weights.

## P2 — Teacher exact so với teacher rich

**Giả thuyết:** HPO GLM joint tốt hơn GLM exact trong run quan sát; residual teacher exact có thể chưa là điểm xuất phát tốt nhất. Đây là giả thuyết, chưa phải bug được chứng minh.

Chạy một LGB residual view cố định với teacher exact và rich/joint; cùng split/round cap và budget. Cả encoder lẫn teacher phải crossfit trong training partition, giữ apply labels ngoài; cộng offset đúng khi predict. Có standalone booster làm đối chứng. Đo contribution vào ensemble, không chỉ solo AUC.

**Bàn giao:** teacher AUC, residual gain, train/apply offset diagnostics, seed và wall time. Đây là đổi engine/lineage: không giả reuse13 HPO cũ vẫn là kết quả của teacher mới.

## P3 — Feature và shrinkage có đối chứng

**Giả thuyết:** exact, prefix/suffix/fraction, joint, pooled rates hoặc counts có thể đóng góp khác nhau; rare keys có noise.

Drop từng block một, so smoothing5/50/200 trên cùng model/split. Giữ raw lexical precision, encoder training-side và unseen prior/count0. Kiểm train/apply count/encoding shift; target-free vocab trên train+test không cho phép dùng test labels. Chỉ shortlist block có gain ổn định trước khi full HPO.

**Bàn giao:** contribution table + precision/cardinality/rare-key diagnostics. Không round CSV sớm, không trộn raw gốc với reconstructed canonical input rồi gọi là cùng data.

## P4 — Tabular model ngoài cây nếu contribution đáng đo

Current có encoded TabM PLE; V5 ResNet/periodic thấp hơn anchor không chứng minh mọi NN vô ích. Nếu TabM còn yếu, thử raw-vs-encoded hoặc PLE-vs-periodic với cùng folds/budget; so single và blend contribution. RealMLP là research candidate, chưa được triển khai vào current. TabICLv2/TabH2O nằm ở [Tabular Lab](../docs/guides/TABULAR_LOCAL_GUIDE.md), không phải thành viên V10 mặc định.

**Bàn giao:** một POC có đối chứng, metric/scope/runtime/weights provenance, quyết định keep/drop. Không đổi tên adapter để gọi là model khác, không thêm LLM hoặc public prediction source vào current. ICL không được ghi là gradient fine-tuning.

## P5 — Imbalance và chia workload nếu còn budget

Class weights/negative bags/IPW/mining đã có hướng V6.2/LONG. Nếu đưa sang V10, chọn một thay đổi, giữ mọi positive, đủ negative coverage và prior/weight convention; so equal-compute control. Threshold/F1 không thay ROC-AUC. Không mặc định SMOTE hay50:50 sẽ tốt hơn.

Nếu chia3 người, cần implement job manifest/fold/teacher/prediction contract và merger trước; dùng [blueprint LONG](v6_long_run/RUN_3_PEOPLE.md) làm đặc tả. Hiện không có worker mode để mỗi người chạy một flag rồi ghép tự động. Đừng chạy ba bản FULL giống nhau để gọi là chia workload.

**Bàn giao:** một method ablation hoặc worker/merger được test trên ID/roles/hash; không hứa distributed training đã có khi mới có tài liệu.

Ưu tiên P0 → P1; P2/P3/P4 là các lựa chọn có đối chứng, không phải yêu cầu chạy hết. [Template](../reports/experiments/TEMPLATE.json) lưu cả kết quả âm. Không dùng AUDIT/public đã xem để tuyên bố một kiểm chứng độc lập mới.
