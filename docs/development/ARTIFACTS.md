# Artifact, hashes và resume

Git giữ source/config/metric/provenance nhỏ. Raw data, OOF kèm nhãn, full test banks, model weights, optimizer checkpoints, ZIP output và submissions lớn ở Kaggle/private storage, được ignore.

## Định danh đúng run

Lưu experiment/version, git source commit, notebook/engine SHA256, input file hashes, roles/folds hashes, seed, package/Python versions, mode, hardware backend, params/trials hoàn tất, elapsed/failed stage và private output URL/version. `results (n).zip` chỉ là tên Downloads; file cùng tên đã xuất hiện cho các run khác nhau. [Snapshot/hash map](../OUTPUT_RESULTS.md).

[registry.json](../../reports/experiments/registry.json) là index hiện tại; report gốc không bị ghi đè để hợp với kết luận mới. `reports/baseline.json` là baseline V3 lịch sử, không phải current best scoreboard. Khi raw/public evidence mới đến, thêm observation có scope rồi cập nhật registry/catalog.

## Current V10.1.1

Run mới chỉ cần competition CSV gốc. Resume cần **toàn output `v10_run`**, gồm `run_contract.json`, `roles.npz`, HPO choices/predictions, teachers, sessions và models/checkpoints đã xong. `debug_bundle.zip` chỉ chứa log/JSON; khi bị giải nén có thể có bản sao contract nhưng thiếu full cache. Discovery hiện tại bỏ qua snapshot đó.

Nguồn engine/config/data/packages phải khớp contract; không đổi features/teacher/seeds/model bank giữa resume. Seed74 của run đã sửa được auto-inherit. Migration1.0→1.1 chỉ cho known failed-TabM run; giữ13 HPO và111 cache files, cách ly FP16 checkpoints lỗi. [Hướng dẫn hiện tại](../RUN_CURRENT.md), [recovery evidence](../../reports/v10_1/archive_recovery.json).

Giữ `prediction_bank.npz` theo IDs: conditional OOF + test fold/full margins + names/families. Lưu audit/frozen selection/weights/inference/cap/zone policy, full_refit_manifest và submission manifest cùng release. Không lấy test-only public CSV làm OOF hoặc mất fold IDs rồi ghép theo vị trí hàng.

`status=COMPLETE, smoke=false` mới là full run kết thúc. PAUSED không phải ERROR, cần resume; wrapper assertion không phải traceback gốc. Dense arrays ở RAM theo engine; không đổi persistence policy bằng cách chép thêm hàng chục matrix vào output. Tree fit dở có thể phải chạy lại; không có lời hứa mid-tree resume. Quota/disk hiện tại phải đo trên runtime thực.

## Các bank lịch sử

- V3 source run: `/kaggle/input/notebooks/khcminhtin/mullet-ver1/s6e11_v3_full_20261108T175550005184Z`; mount path có thể đổi. Fingerprints ở [v3_measured](../../reports/v3_measured/input_fingerprints.json). SAVE_MODELS=False nên có prediction không đồng nghĩa có serialized model.
- V4 reuse cần OOF/SELECT/AUDIT/test outputs đúng contract, không chỉ debug ZIP;144 checkpoints trong archive đã kiểm. Tokenizer thuộc code lịch sử, không phải dependency V10.
- LONG/Tabular ghép vào V8 phải đúng roles/IDs/labels/source scope và FULL COMPLETE; synthetic adapter tests không chứng minh đã có full compatible bank thật.
- V7 dùng pinned public files; provenance ghi upstream LM/public-board directions. File đạt public không đồng nghĩa nhóm có code/train/OOF tương đương.

Mỗi hướng có requirements riêng; `requirements/requirements-v3-observed.txt` ghi môi trường cũ, không phải current lock. Không thay Kaggle CUDA Torch bằng CPU wheel để khớp local test. `scripts/check_submission.py` kiểm submission với sample chính thức; read guide của đúng nhánh trước reuse.
