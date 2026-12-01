# Bằng chứng và phạm vi report

## Index hiện tại

[Báo cáo public/private 01/12](../docs/OUTPUT_RESULTS.md) bổ sung so sánh và kết luận theo từng hướng. [PDF nguồn](leaderboard/2026-12-01/All_sub_ml.pdf), [42 dòng quan sát](leaderboard/2026-12-01/submissions.json) và [delta có row IDs](leaderboard/2026-12-01/comparisons.json) được lưu riêng, không ghi đè metric lịch sử. File `submission_ver11.csv` đã có điểm, nhưng exact source/config/FULL run vẫn cần artifact xác nhận.

[V11 scope](v11/IMPLEMENTATION_SCOPE.json), [local checks](v11/LOCAL_VERIFICATION.json), [manifest](v11/source_manifest.json) là release mới. V7 chỉ còn [retirement record](history/RETIRED_EXTERNAL_V7.json), không ở scoreboard.

- [experiments/registry.json](experiments/registry.json): catalog version/metric có đường dẫn và JSON pointer đến bằng chứng. [Bản đọc](../docs/EXPERIMENT_INDEX.md).
- [REPO_REFRESH_CHECKS](experiments/REPO_REFRESH_CHECKS.json): kiểm dọn tài liệu, giữ nguyên notebook/engine và toàn bộ nguồn metric cũ.
- [v10_1/](v10_1): archive recovery, 17-test hotfix, 23-test discovery fix, CI theo source commit. V10 đã có public 0.95106/private 0.94823 do người dùng xác nhận; exact release/FULL artifacts vẫn chờ bổ sung.
- [v10/source_manifest.json](v10/source_manifest.json): notebook/engine hiện hành. Các report local/CI khác trong `v10/` thuộc release đầu, không tự trở thành evidence của release mới khi manifest cập nhật.
- [v10/downloads_diagnosis.json](v10/downloads_diagnosis.json): snapshot V7/V8, điểm từ ảnh và JSON trích từ archives mới.

## Lịch sử được giữ nguyên

| Thư mục/file | Phạm vi |
|---|---|
| [provenance.json](provenance.json) | SHA256 bốn notebook gốc V1–V4 |
| [baseline.json](baseline.json) | V3 LightGBM baseline lúc gom repo; `best_observed_public_anchor`/public V4 null là bối cảnh lúc đó |
| [v3_measured/](v3_measured) | Config/metrics/run manifest V3 đã quan sát |
| [results/](results/README.md) | Snapshot archives V1/V3/V4 ngày 24/11; file name được tái sử dụng về sau |
| [v5/](v5), [v6/](v6) | Local checks, V5 debugging, canonical pilots; V6.2 có release subfolder |
| [long/](long) | Implemented scope/local tests/resume; không chứng nhận FULL GPU |
| [tabular/](tabular) | Pretrained TabICL và scratch models trên CPU smoke sample |
| [own_rank/](own_rank) | Own correction tests/replay; full output mới hơn ở `v10/downloads_diagnosis.json` |
| [history/](history) | Diagnostics và nghiên cứu trước lúc lập repo hiện tại |

Không sửa metric/report cũ để làm nó giống trạng thái mới. Thêm observation mới, ghi scope và nguồn rồi cập nhật registry. Public từ ảnh trong metric cũ ghi `user_screenshot`; snapshot PDF mới ghi `user_screenshot_pdf`. Null có nghĩa chưa biết, không phải0. HPO/SELECT/AUDIT/public/private không được gộp thành một cột “score”.

Không commit full labels/OOF/test banks/models/ZIP. Report nhỏ, config, hashes và links private artifact đủ cho Git. [Template thí nghiệm](experiments/TEMPLATE.json), [artifact contract](../docs/ARTIFACTS.md).
