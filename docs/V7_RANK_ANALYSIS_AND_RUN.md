# V7 — tái lập Zero-Zones, rank extrapolation và clipped residual

> V7 là public prediction reproduction; điểm tái tạo không phải own base training. Giữ để phân tích công thức/lineage. [Catalog repo:](EXPERIMENT_INDEX.md)

**Bản có log debug:** `logs/runtime.log`, `logs/events.jsonl`, `runtime.json`, `effective_config.json`, `status.json`, `last_error.txt` và `debug_bundle.zip` đã được thêm. Setup lỗi còn ghi `logs/setup.log`. Khi cần debug, gửi bundle hoặc lỗi setup gốc. Nếu muốn chỉ dùng prediction của nhóm, chạy [V8 Own Rank Fusion](OWN_RANK_FUSION_RUN.md); bản đó không cần public/pinned inputs và không tải CSV của tác giả khác.

Import [notebook V7](../notebooks/v7_rank_reproduction_and_refinements.ipynb). Hai notebook được yêu cầu là **postprocessing trên prediction công khai**, không phải hai thuật toán train model mới. Bản V7 triển khai lại các công thức, kiểm input/output bằng SHA-256 và giữ các thử nghiệm cải tiến riêng. Không thay code/checkpoint của LONG hoặc Tabular Lab.

## Chạy ngay

1. Add Input **competition S6E11 gốc** với train.csv/test.csv/sample_submission.csv.
2. Dùng **CPU**, Internet On. Không cần T4, API key, V4/V5/LONG hoặc Tabular Lab output. Giữ `DOWNLOAD_PUBLIC_INPUTS=True`, `MAIN_RECIPE="dennis_v52"` và Run All.
3. Notebook tải bảy CSV công khai đúng version và hash, không chạy code upstream. Nếu dùng ZIP pinned inputs đã cung cấp: tạo Kaggle Dataset từ ZIP, Add Input rồi đặt `DOWNLOAD_PUBLIC_INPUTS=False`. Dataset có thể đổi tên/thư mục; content hash quyết định file nào được dùng.
4. Nộp `rank_v7/submission.csv`. Mặc định đây là Dennis V52 tái lập. Các CSV Monya V8 và continuation được xuất riêng. Không tự submit bằng API.

Đây là tác vụ CPU đọc CSV/sort ranks. Train10–20giờ hoặc tăng model size không làm công thức nguồn tốt hơn. Internet dùng để cài package hoặc đọc artifact Kaggle công khai; không gọi dịch vụ dự đoán, không train/gọi LLM trong runtime.

## Đã khảo sát đúng version nào?

Ngày27/11/2026, source được đọc qua public Kaggle kernel-pull API:

| Nguồn | Snapshot | Vai trò |
|---|---|---|
| [monya1](https://www.kaggle.com/code/monya1/s6e11-zero-fraud-zones-and-rank-extrapolation) | V8 | Logit-rank extrapolation AG–A4, mix70/30 với MZ, hard zones |
| [monya1 lịch sử](https://www.kaggle.com/code/monya1/s6e11-zero-fraud-zones-and-rank-extrapolation?scriptVersionId=374227443) | V6 | Recipe khác V8; output là parent được Dennis V52 yêu cầu |
| [dennis6886](https://www.kaggle.com/code/dennis6886/s6e11-fraud-signal-rank-fusion-four-refinements) | V52 | Residual10%, clip95%, giảm correction ở tails |
| [goodpjw2008](https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95687) | V50 snapshot | Step AG và Step AC |
| [asteriospanoras](https://www.kaggle.com/code/asteriospanoras/s6e11-lb-0-95552-will-the-top-survive-private) | V51 snapshot | A4 reference |
| [mzishran](https://www.kaggle.com/code/mzishran/credit-card-fraud-a-clipped-rank-walkthrough) | V8 | Clipped AG–AC continuation; source mặc định tái lập daoviet |
| [daoviet](https://www.kaggle.com/code/daoviet/s6e11-on-the-journey-to-your-first-top-100) | V18 source khảo sát | Zone audit và công thức continuation |

Tên notebook, số public trong title và version mới nhất không đủ xác định prediction. Đặc biệt: **Dennis V52 dùng Monya V6**, không dùng Monya V8. Source hiện tại có phụ thuộc qua lại về tên notebook; pin bằng nội dung/version giải quyết việc nhầm artifact. Không tự tải latest rồi hy vọng công thức tương đương.

## Bốn vùng rủi ro thấp

`CLEAN` yêu cầu cvv_retry_count=0, prior_disputes=0 và sáu cờ is_new_merchant/is_foreign_transaction/used_vpn/ip_country_mismatch/billing_shipping_mismatch/is_ai_generated_scam_attempt đều False.

| Vùng | Điều kiện |
|---|---|
| Z1 | merchant_risk_score <13.1 |
| Z2 | velocity_score ≤4.1 và merchant_risk_score ≤20 |
| Z3 | CLEAN, velocity_score ≤4.1 và merchant_risk_score ≤33.8 |
| Z4 | CLEAN, velocity_score ≤6 và merchant_risk_score ≤25 |

Lấy union để tránh đếm trùng. Trên local full-size fixture của dự án: union có39,149/699,960train rows, zero fraud quan sát, và16,730/299,984test rows. Fixture local được khôi phục từ artifact trước đây, không chứng minh byte của raw CSV gốc; notebook chạy lại audit trên competition gốc bạn Add Input. Đầu ra cuối khớp hash công khai trên toàn299,984test rows.

Zero quan sát không đồng nghĩa xác suất fraud thật bằng0. Với39,149rows và0positive, upper bound binomial một phía95% khoảng0.0000765 (0.00765%), **conditional on a fixed region**. Các threshold đã được khám phá thích nghi nên con số này không tạo một đánh giá độc lập mới. V7 in số fraud từng zone và dừng nếu điều kiện zero-zone không còn đúng với train được cấp.

Hard-zone operator đưa rank của mọi zone row thấp hơn mọi non-zone row, đồng thời giữ thứ tự bên trong vùng. Không set toàn bộ zone score về0 vì làm vậy tạo ties và có thể thay AUC. Encoding boolean được chuẩn hóa rõ: False/True,0/1 hoặc chuỗi tương ứng, không dùng `bool("False")`.

## Monya V8 dùng gì?

Định nghĩa `U(x)=(average_rank(x)-0.5)/N`. Đây là percentile rank, không phải calibrated probability. `L(x)=logit(clip(U(x),1e-6,1-1e-6))`.

1. AG là ranking mạnh hiện tại, A4 là ranking tham chiếu cũ. Tính hướng cải thiện `L(AG)-L(A4)`.
2. Ngoại suy: `L(AG)+0.70*(L(AG)-L(A4))`. Đây là đi tiếp qua AG theo cùng hướng, không phải convex blend AG/A4; hệ số hiệu dụng của A4 là âm.
3. Expit rồi rank lại. Source giữ bước này; bỏ expit hoặc thay clipping có thể làm khác ties ở vùng cực trị, nên không bỏ khi tái lập.
4. Mix `0.70*U(extrapolated)+0.30*U(MZ)`.
5. Trừ2ở zone rows rồi rank lại để đưa zones xuống cuối bảng.

Source V8 còn đọc Dennis CSV nhưng **không dùng nó trong final formula**. V7 không coi một input được đọc nhưng không dùng là tín hiệu ensemble bổ sung.

## Monya V6 khác gì?

V6 rank AG, A4 và một historical Dennis prediction. Nó tạo core `clip(U(AG)+0.65*(U(AG)-U(A4)),0,1)`, mix50/50 core với historical Dennis, rồi ngoại suy thêm6% so với A4 và hard-zone rank. Đây không phải công thức V8.

Để tái lập **Dennis V52**, V7 dùng chính output Monya V6 có hash4c0ac0… như source Dennis yêu cầu. V7 không tuyên bố đã train lại mọi thành phần tạo Monya V6; output V6 là artifact đầu vào công khai. Hàm toán học V6 cũng được kiểm thử trên fixture, nhưng không thay artifact V6 bằng V8 hoặc một CSV tự chọn.

## Dennis V52 dùng gì?

Gọi P=Monya V6 và Q=MZ. Không clip percentile ở1e-6 trong công thức Dennis:

1. `left=logit(U(P))`, `right=logit(U(Q))`.
2. `gap=right-left`.
3. `cap=quantile(abs(gap),0.95)` trên mọi test rows.
4. `corrected=left + [0.10/(1+abs(left)/3)]*clip(gap,-cap,cap)`.
5. Rank corrected và xuất percentile.

Ba cơ chế khác nhau: step0.10giữ move nhỏ; clip95% không cho vài residual bất thường chi phối; tail denominator giảm move ở các hàng đã ở rất cao/thấp trong ranking gốc. Đây là rank fusion có damping, không phải neural network, foundation model hay model to hơn.

Source Dennis không áp lại hard zones sau bước cuối. V7 giữ đúng hành vi đó ở bản tái lập. Biến thể áp lại zones được kiểm tra riêng; nếu rank không đổi thì không xuất CSV “mới” trùng kết quả cũ.

## MZ continuation và clipping khác Dennis

MZ dùng AG làm base và đi theo hướng **AG trừ AC**, với alpha0.45. Cap99% được tính **chỉ ngoài zones**; sau correction rank rồi hard-zone rank lại. Dennis dùng hướng **alternative trừ parent** và cap95% trên mọi rows. Đổi dấu residual hay đổi tập rows tính cap sẽ thay recipe, không còn tái lập.

## Vì sao điểm upstream cao: cần hiểu cả chuỗi

Goodpjw source mô tả Step AG dùng curve rank→fraud-rate từ OOF và một per-test-row shift fit offline từ **244scored public files**. Các arrays board_rate_curve/board_direction được pin rồi áp dụng vào ranking. Source cũng ghi Step AG không có training-side OOF reading; phần CV-supported trước đó là Step I. Vì vậy không thể lấy public0.95687rồi mô tả là một model độc lập đạt CV tương ứng.

Trong các upstream member weights và dataset metadata có GPT-2/target-first LM, cùng GLM, shallow tree, RealMLP, TabM, TabPFN, EBM và các member khác. Những prediction đã trộn không thể “gỡ phần LLM” chỉ bằng bỏ thư viện transformers khỏi notebook cuối. V7 bảo đảm **không gọi/train LLM khi chạy**; **không bảo đảm lineage không có LLM**, vì thực tế có. Điểm public nhắc trong notebook nguồn là lời báo cáo của tác giả, không phải score mới được truy vấn từ tài khoản của bạn.

V7 không triển khai lại bước suy per-test-row effects từ public scores, không tự gửi hàng loạt submissions để search và không bịa OOF cho những public file chỉ có test predictions. Nó tái lập đúng phần postprocessing được người dùng yêu cầu với inputs có nguồn rõ ràng. Việc dùng lại source prediction cần tuân theo điều kiện competition và nguồn dữ liệu của nhóm; không gọi một sự phụ thuộc LM đã trộn là “no-LLM lineage”.

## Cải tiến thật sự được thêm

Mặc định giữ bản tái lập làm main. Thư mục experiments có những giả thuyết tách riêng: alpha0.05, clip90%, tail scale1.5, Monya alpha0.35, mix50/50hai recipe rồi zone enforcement. Đây là các ranking khác để thử, không phải AUC tăng đã đo. Variant có cùng ranking với Dennis gốc được ghi diagnostics và bỏ qua export.

Nhánh `RUN_OWN_HELDOUT_TUNING=True` dùng đúng tư tưởng residual/clipping/tails với **prediction của nhóm**. Cấp ba bank CSV:

| File | Schema |
|---|---|
| OWN_SELECT_FILE | id,is_fraud,tree,tabular |
| OWN_AUDIT_FILE | id,is_fraud,tree,tabular |
| OWN_TEST_FILE | id,tree,tabular |

Có thể đổi tên hai cột qua config. Join phải theoid; nhãn phải khớp train; SELECT/AUDIT không trùng ID hoặc duplicate feature groups. Models tạo các bank phải đã loại trừ held-out roles từ training/model selection; validator không thể chứng minh điều này chỉ từ một CSV. Không đổi test rows thành fake OOF.

Deep grid thay alpha∈{-0.2,-0.1,0,0.05,0.1,0.2,0.35,0.5}, cap quantile∈{0.90,0.95,0.99}, tail scale∈{1.5,3,6}, có/không zones. Nested5fold trong SELECT chọn candidate trên outer-train; cap được fit ở outer-train, không dùng nhãn validation. Chỉ accept nếu mean delta≥0.0001và ít nhất4/5fold tăng; nếu không giữ base. Candidate cuối freeze trước báo AUDIT. Đây là consistency gate, không tự tạo bằng chứng CI độc lập hay bảo đảm private score.

Grid có cả alpha âm để kiểm hướng correction có thực sự hữu ích hay cần đi ngược; không ép source setting phải thắng trên model khác. Không chọn variant bằng public score và không đánh đồng OOF của hai training histories. Output own_tuning nằm riêng; không ghi đè main tái lập.

Các threshold zones và model history của dự án đã thích nghi theo dữ liệu; nested wrapper chỉ giới hạn tuning mới ở SELECT, không xóa những phụ thuộc lịch sử đó. Nếu own models dùng final full-data refit cho test, so thêm FIT-reference để kiểm train-size shift trước khi suy weight held-out sang test.

## Exactness và file identity

| Artifact | SHA-256 |
|---|---|
| AG | 5a2c6e7bacb74249d4c1ffce8f17195e2ba7f767cc898eeb54776863b6969f6a |
| AC | f3acc736909177529f34d3d314d0077d1eb0f31d392cdf2a0132fb4c377bd484 |
| A4 | d9aaa3ad8cde64fc147d58a65b0cf8c649e2624f956fb3ad70b747b33d3e232a |
| MZ | 672aad3025cf08ca379bca8790d1211c5adb7eaaa3462e4896072c0b93a26271 |
| Monya V6 parent | 4c0ac048ac30dbec8eda0b067c029e5561c028ab60e87e18c40acd8dbd51e871 |
| Monya V8 output | 52f45e033231b8a02c90c4eaaa1b5393cab587415b7e1abd4eee02de8e7c7bd1 |
| Dennis V52 output | 5778007f7a64fa8510c2d782ae5d2b4302f8ff06ee202874541c654da3802619 |

Kiểm rows/IDs/finite score/probability bounds, duplicate IDs, rank ties, LF CSV và đọc lại round-trip. Parser đọc source intentionally dùng pandas default như nguồn, vì đổi parsing có thể làm khác ties. Output được kiểm exact rank và exact bytes; nếu rank sai thì strict mode dừng, không âm thầm thay version. Nếu bytes khác do environment formatting nhưng rank giống, report phân biệt rõ hai loại exactness.

## Kiểm thử

`reports/rank_v7/LOCAL_TEST_REPORT.json` ghi evidence. Unit tests bao phủ công thức V6/V8/Dennis/MZ, ties/tails, boolean/threshold boundaries, ID reorder/coverage, content pinning, CSV rank round-trip, binomial audit và invariance khi chỉ thay AUDIT labels. Full notebook replay dùng auto-download public artifacts và full-size local reconstructed zone fixture. So sánh exact bytes trên toàn299,984test predictions; chưa submit hoặc xác nhận public/private AUC mới.

Notebook source là triển khai lại thuật toán có ghi tác giả và nguồn. Không phát hành nguyên văn toàn bộ notebook/biểu đồ upstream như sản phẩm của nhóm. Phiên bản source/metadata hash được lưu trong research report; artifact prediction giữ nguyên bytes để kiểm tái lập.
