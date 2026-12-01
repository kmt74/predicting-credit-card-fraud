# V5: bằng chứng và giả thuyết không LLM

Nghiên cứu ngày 25/11/2026 UTC+7. Điểm public dưới đây là ảnh người dùng hoặc số tác giả ghi, không phải score V5.

## Vì sao đổi hướng

Ảnh submissions: logistic rank V4 **0.95146**, LightGBM **0.95119**, ExtraTrees **0.95105**, MLP512 **0.95089**, MLP128 **0.95078**, CatBoost **0.95071**, GLM **0.95056**. Tăng khoảng **0.00404** để tới 0.9555 không thể được suy ra từ một thay đổi nhỏ trong meta weights.

V4 COMPLETE 144 components nhưng HPO thực tế nhỏ: 6 LGB, 4 XGB, 6 Cat trial; MLP chọn khoảng 2–10 epochs dù cap 60. Các stream tương quan với GLM khoảng 0.9984–0.9994. Nhiều model đều học residual trên cùng GLM offset; tăng số model có thể chỉ thêm biến thể của cùng tín hiệu.

Đã thực nghiệm thật **12 cách reblend** trên 419,976 OOF FIT / 139,992 SELECT / 139,992 AUDIT từ file đã chạy. Dùng đúng alpha 0.5, chọn C bằng SELECT rồi mới tính AUDIT: all-stream C=1 có SELECT **0.95334864**, AUDIT **0.95124613**; anchor rank có SELECT **0.95326188**, AUDIT **0.95118556**. Delta AUDIT chỉ **+0.00006056**. Đây là fit meta trên prediction có sẵn, không phải train base mới, không có public score mới. [Report](../../reports/v5/V4_BANK_REBLEND_REPORT.json).

## Nguồn cộng đồng đã đọc

| Nguồn gốc | Điều lấy được | Áp dụng V5 |
|---|---|---|
| [megayak: Per-Value + Digit TE + Shallow-Tree Stack](https://www.kaggle.com/code/megayak/s6e11-per-value-digit-te-shallow-tree-stack), source V19 | Value/digit keys, GLM, shallow trees; LM/RealMLP là các member riêng | Raw/digit/count/TE và thử cây rất nông; loại toàn bộ LM/prediction bên ngoài |
| [lazyyeou: Digit Trie TE + Joint GLM + Nested Stack](https://www.kaggle.com/code/lazyyeou/s6e11-digit-trie-te-joint-glm-nested-stack), source V5 | Hierarchical digit-prefix statistics và categorical joints | Prefix/suffix + interactions cố định, crossfit thống kê nhãn |
| [yekenot: RealMLP PyTorch](https://www.kaggle.com/code/yekenot/ps-s6-e11-realmlp-pytorch), source V28 | Numeric embeddings, learnable scaling, nhiều seed; khác MLP residual offset V4 | Mạng tabular học độc lập từ đầu, periodic frequencies học được, tuning thật; không giả danh reproduction RealMLP |
| [areebbb: Split, Then Push](https://www.kaggle.com/code/areebbb/s6e11-split-then-push-lb-0-95431), source V25 | Bản đã đọc chủ yếu trộn public submissions, có leaderboard steering | Không dùng public files hay LB weights làm bằng chứng train được model mới |
| [goodpjw2008: Board Model + RealMLP](https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95569) | Trang hiện ghi public 0.95569; điểm thuộc cả ensemble của tác giả | Không chuyển điểm đó thành kỳ vọng cho pipeline không LLM của nhóm |

Đọc source công khai bằng Kaggle kernels/pull để nghiên cứu; không thực thi notebook tải về, không lấy prediction của tác giả làm input V5. Một số notebook/source không truy cập được đã bị bỏ, không điền nội dung bằng suy đoán.

## Cơ sở kỹ thuật

[Gorishniy et al., On Embeddings for Numerical Features in Tabular Deep Learning](https://arxiv.org/abs/2203.05556) và [source tác giả](https://github.com/yandex-research/rtdl-num-embeddings): periodic/piecewise numeric embeddings có thể giúp MLP trên dữ liệu tabular. V5 thử periodic embedding với tần số học được. Đây là giả thuyết cần đo trên S6E11, không phải bảo đảm thắng cây.

[Wen et al., BatchEnsemble](https://arxiv.org/abs/2002.06715): chia sẻ weight matrix, dùng input/output factors riêng cho từng member. V5 thử 1/4/8 members trong residual network. [TabM chính thức](https://github.com/yandex-research/tabm) cũng nghiên cứu efficient ensembling cho tabular; code V5 là biến thể tùy chỉnh nhỏ, không phải triển khai TabM chính thức.

Các thành phần mới được giữ hoặc bỏ bằng SELECT CV và đối chiếu AUDIT đã đóng băng. Kết quả local 5.000 dòng chỉ kiểm vận hành. Full T4 run và public submission chưa thực hiện; không có bằng chứng đã đạt 0.9555.
