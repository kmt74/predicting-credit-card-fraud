# Chạy V11 own-only final

[Notebook](../../notebooks/v11_own_final_pipeline_no_llm.ipynb) · [Thiết kế và mapping các version](../../planning/V11_FINAL_PLAN.md) · [Scope](../../reports/v11/IMPLEMENTATION_SCOPE.json).

V11 tự train từ competition CSV; không cần output V4/V5/V7/V10, không gọi LLM, không tải pretrained/foundation weights hoặc prediction cộng đồng. Default không dùng neural. Source V10 được giữ để bạn tiếp tục run cũ, nhưng V11 đổi teacher/features/model bank nên **không resume V10 cache sang V11**.

## Input và Run All

Import notebook, Add Input competition S6E11 (`train.csv`, `test.csv`, `sample_submission.csv`), GPU T4×2, Internet On để cài package. Giữ:

```python
MODE="FULL"
HARDWARE="AUTO"
INCLUDE_TABM=False
INCLUDE_GLOBAL_RANKER=True
MODEL_SEEDS=None  # run mới [74], resume kế thừa đúng seed V11 cũ
```

Run All. `OUT=/kaggle/working/v11_run`; default14recipes,5folds,8HPOtrials/model với search time cap900s,6000round cap; full-data retune/refit sau frozen AUDIT.10h/session/26h/tổng là soft caps, không có nghĩa sẽ xong trong thời gian đó. Chưa benchmark full T4, quota và thời gian còn lại phải xét trên run thật. Không nên đổi configs giữa resume để cố ép xong.

Muốn thêm TabM: `INCLUDE_TABM=True` trước **run mới**, thành15recipes; FP32 và training-bin clipping như fix V10.1. Bật thêm model không bảo đảm blend tốt hơn. Muốn ít compute: giảm HPO/folds/seeds trước run mới, ghi config mới; không gọi reduced run là mặc định đã đo tương đương FULL.

LGB/GLM/spline trên CPU; Cat GPU1, XGB/ranker/TabM GPU0 nếu probes đạt. Hai task slots và GPU locks; không cộng VRAM hai T4. AUTO có thể fallback CPU, xem `hardware.json`; GPU mode bắt buộc probe đạt. Không thay CUDA Torch bằng CPU wheel trong Kaggle.

## Resume

Giữ toàn bộ `v11_run`, tạo dataset từ output rồi Add Input cùng competition. Notebook chỉ nhận `v11-final-1.0` cùng source/config/data/packages; bỏ qua contract snapshots trong debug_bundle, ưu tiên OUT đang có. Nếu có nhiều run V11 độc lập, đặt `RESUME_FROM=Path('/kaggle/input/.../v11_run')`.

Completed trials/folds/models được reuse và kiểm hash; TabM tùy chọn có batch checkpoint, tree fit dở có thể chạy lại. Debug ZIP riêng không đủ resume. Không nhập V10 HPO vào V11 vì richer teacher/hierarchy/sparse và meta procedures khác.

## Đọc kết quả

- `ensemble/meta_cv.json`: singles/means/ridge/greedy/bagged/family-drop trên DEV conditional OOF.
- `ensemble/correction_gate.json`: correction có qua gate không, fold deltas/CI và giới hạn conditional.
- `ensemble/selection_frozen.json`, `selected_meta_weights.json`, `final_meta_weights.json`: base recipe/inference/postprocess và weights thật.
- `audit_report.json`: AUDIT sau freeze, positive counts và zone frauds; không dùng nó tune lại.
- `full_refit_manifest.json`: đủ14/15members và full training rows.
- `prediction_bank.npz`: ID, conditional OOF, fold/full test margins để nghiên cứu tiếp.
- `submission.csv`: main; `submission_before_rank_fusion.csv`: trước correction; additive/fold/full/member CSV là đối chứng.
- `status.json`, `logs/runtime.log`, `logs/events.jsonl`, `last_error.txt`, `debug_bundle.zip`: trạng thái/error gốc. PAUSED cần full output để tiếp tục; ERROR cần inspect traceback, không chỉ wrapper assertion.

Chỉ nộp khi COMPLETE, smoke=false. Gate không đạt thì main là base ensemble mới, không copy V4. Default không hard-zero zones; nếu dùng config nghiên cứu khác phải báo rõ ablation.

## Bằng chứng và giới hạn

**Cập nhật 01/12:** PDF có `submission_ver11.csv` public **0.95295**, private **0.94864**; [so sánh cuối kỳ](../OUTPUT_RESULTS.md). Chưa có CSV hash/source commit/config và full-run manifests để xác nhận đây là exact release mặc định hoặc quy gain cho từng kỹ thuật. Các report local dưới đây giữ scope cũ, không được biến thành FULL verification từ tên file nộp.

[Local verification](../../reports/v11/LOCAL_VERIFICATION.json) và [notebook resume](../../reports/v11/NOTEBOOK_RESUME.json) tách rõ CPU smoke với full T4. Spline dùng [SplineTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.SplineTransformer.html); residual LGB tuân theo [init_score](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html). Feature/teacher improvements vẫn cần ablation từ run thật; chưa xác định kỹ thuật nào gây ra mức tăng của file nộp. Các kết quả nhóm nằm ở [scoreboard](../OUTPUT_RESULTS.md); kết quả reproduction V7 đã loại.
