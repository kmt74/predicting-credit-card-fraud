# R02 — Review giá trị bổ sung của model ngoài GBDT

Reviewer: Châu Nguyễn Tố Trinh (@24021647). Review ngày 30/11/2026.

## Kết luận

**Chưa đủ bằng chứng để thêm một model ngoài GBDT vào OOF bank T05 hoặc kết luận model đó tăng diversity.** Các artifact hiện có cho thấy EBM đã được pilot, còn Tabular Lab đã chạy workflow smoke với TabICLv2 và các model scratch; nhưng không có benchmark cùng subset, cùng validation và cùng budget với booster đối chứng như R02 yêu cầu. Không có prediction bank T05 mới/OOF theo ID để đo marginal blend. Đây là kết luận về bằng chứng hiện có, không phải kết luận các họ model này không có ích.

## Bằng chứng theo họ model

| Họ | Bằng chứng hiện có | Giá trị/diversity | Quyết định review |
|---|---|---|---|
| RealMLP / PyTabKit | V5 khảo sát RealMLP như một kiến trúc MLP tabular riêng. Các MLP V4/V5 hiện có là residual/periodic tùy chỉnh, không phải RealMLP. Không tìm thấy run PyTabKit trên cùng subset/folds với booster trong workspace. | Public score của MLP V4 thấp hơn anchor trong lịch sử, nhưng khác protocol và không chứng minh RealMLP kém; chưa có OOF mới để kiểm correlation hoặc marginal blend. | Chưa nhận vào T05. Nếu làm tiếp, cần POC PyTabKit thật và booster đối chứng train cùng subset. |
| Explainable Boosting Machine (EBM) | [Pilot EBM](../../v6/EBM_PILOT.json) ghi 335,980 train rows, 83,996 holdout rows, 150 rounds, 249.125 giây và inner AUC 0.94964464. [Implementation](../../../src/s6e11_v6/ebm.py) dùng GLM offset, screening theo inner AUC và chỉ export predictions khi vượt GLM ít nhất 0.00002. | Đây là run thật và chi phí pilot có vẻ đo được, nhưng artifact summary không có AUC/runtime của LightGBM train cùng sample/split, AP, correlation hay marginal blend. Không thể diễn giải AUC đơn lẻ là đóng góp bổ sung. EBM không nằm trong V6.2 main. | Chưa nhận vào T05 từ bằng chứng hiện tại. Là ứng viên hợp lý nhất cho một so sánh paired ngắn nếu còn quota; phải xuất OOF cùng protocol mới xét diversity. |
| TabPFN / tabular foundation | Không thấy run TabPFN trong repo. [Tabular Lab report](../../tabular/LOCAL_TEST_REPORT.json) ghi CPU smoke 1,200/120 với pretrained **TabICLv2**, không phải TabPFN; không có full Kaggle run hoặc public AUC. | Smoke xác nhận adapter/runtime và alignment, không đo chất lượng hay marginal gain. TabICLv2 cũng không được đổi tên thành TabPFN. | Không nhận TabPFN vào T05 khi chưa có run thật phù hợp quota/version và booster control. TabICLv2 chỉ nên được xem là một candidate riêng nếu có full matched OOF. |

## Protocol review và bước tiếp theo

1. R02 yêu cầu so model mới và booster trên cùng subset FIT, validation IDs, class prevalence và compute budget. So các số ở những split khác nhau hoặc so smoke với full baseline là không hợp lệ.
2. Với model được giữ, cần prediction OOF/SELECT theo đúng ID và fold protocol của T05. Đánh giá solo AUC/AP, runtime/RAM, correlation với từng booster và marginal blend trên OOF/meta-train; freeze trước SELECT. Không đưa prediction chưa có OOF vào final ensemble.
3. Với EBM, dùng cùng raw subset và validation indices như LightGBM; báo cáo thêm GLM-offset baseline và thời gian tính cả preprocessing. Với RealMLP/TabPFN, kiểm tra giới hạn version, rows/features, RAM/GPU và class weighting trước khi tăng budget.
4. Chỉ đưa model vào shortlist nếu có OOF hợp lệ và cải thiện/đa dạng hóa trên cùng bank; nếu không, ghi rõ lý do loại. Các pilot hiện có **không hoàn tất yêu cầu R02**.

## Nguồn nội bộ đã review

- [Hướng dẫn task R02](../../../docs/TASK_GUIDE.md#r02).
- [EBM pilot metrics](../../v6/EBM_PILOT.json) và [EBM training/selection code](../../../src/s6e11_v6/ebm.py).
- [Tabular Lab local verification](../../tabular/LOCAL_TEST_REPORT.json) và [run guide](../../../docs/TABULAR_LOCAL_GUIDE.md).
- [V5 research notes](../../../docs/V5_RESEARCH.md), phân biệt RealMLP với MLP tùy chỉnh.
- [V6.2 plan-to-implementation review](../../../docs/V6_PLAN_EXECUTION.md), ghi EBM không nằm trong main và giới hạn bằng chứng.

Public score chưa xác nhận; AUDIT lịch sử đã được dùng trong phát triển. Review này không tạo hoặc suy diễn metric mới.
