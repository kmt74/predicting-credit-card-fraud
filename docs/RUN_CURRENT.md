# Chạy bản hiện tại — V11

[Notebook V11](../notebooks/v11_own_final_pipeline_no_llm.ipynb) · [Hướng dẫn input/train/resume/debug](guides/V11_FINAL_GUIDE.md) · [Plan kết hợp các version](../planning/V11_FINAL_PLAN.md).

Chỉ cần competition CSV, T4×2, FULL. Default neural OFF,14own model recipes. Không V7/public prediction/LLM và không anchor V4. Teacher rich + exact control, hierarchy, sparse spline, bagged greedy/family-drop và gated own correction đã có code.

V11 đổi source/config nên dùng OUT mới; không coi V10 HPO/checkpoint là kết quả V11. Nếu đang chạy V10 thì tiếp tục bằng [V10 guide](guides/V10_FRESH_TRAIN_GUIDE.md) và [hotfix](guides/V10_1_NUMERICAL_FIX.md) cũ. V11 chỉ resume output V11 cùng release.

Chỉ submit COMPLETE với smoke=false. Smoke/CI không chứng minh public improvement. [Scope kết quả](OUTPUT_RESULTS.md), [verification V11](../reports/v11/LOCAL_VERIFICATION.json).
