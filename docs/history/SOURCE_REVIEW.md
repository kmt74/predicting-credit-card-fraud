# Nguồn đã khôi phục

> Đây là snapshot nguồn lúc lập repo. Trạng thái/score/khuyến nghị hiện tại xem catalog; nguồn ban đầu vẫn được giữ nguyên. [Catalog repo:](../EXPERIMENT_INDEX.md)

Đã đọc các lượt trong chat **“Tạo notebook baseline Kaggle ML”**, ID 01a1ba76-13af-7ec0-9509-0c8322650f40, workspace ngày 08/11.
Báo cáo V3/V4 trong chat ghi ngày 10/11/2026. Kiểm danh sách chat Codex/ChatGPT gần đây và lưu trữ thấy một chat phù hợp chứa V1–V4.
Không khẳng định đã quét mọi lịch sử trên mọi tài khoản. Không sao chép toàn bộ chat vào repo.

| Bản | File gốc | File trong repo |
|---|---|---|
| V1 | S6E11_EDA_Optuna_Tree_Ensemble_VI.ipynb | notebooks/v1_initial.ipynb |
| V2 | S6E11_V2_Debug_Optuna_Spline_Stacking_VI.ipynb | notebooks/v2_debug_spline.ipynb |
| V3 | S6E11_V3_FULL_Code_Only.ipynb | notebooks/v3_baseline.ipynb |
| V4 | S6E11_V4_FULL_GPU.ipynb | notebooks/v4_experimental_gpu.ipynb |

V3 bản Diagnostics_DigitTE_VI và Code_Only có code giống nhau; chỉ canonical Code_Only được giữ.
Run thật: s6e11_v3_full_20261108T175550005184Z. Git chỉ lưu metric/params nhỏ.

- V1: người dùng báo khoảng 0.946; reblend audit 0.943243 → 0.943305 chưa có bằng chứng tăng chắc chắn.
- V2: kiểm thử pipeline đã có; chưa xác nhận public riêng.
- V3 LightGBM: SELECT 0.9521148, AUDIT 0.9503832, public 0.95119 theo ảnh. Ensemble mặc định public 0.95101.
- Whole pipeline V3 31,432.66 giây (~8h44), không phải runtime riêng LightGBM. Completed trials CatBoost/XGBoost/LightGBM 3/7/7 dù trần 35.
- Tree mix hơn audit LightGBM khoảng 0.0000205; CI 95% delta chứa 0. Không mặc định ensemble thắng.
- V4: bổ sung từ results (2)/(3).zip ngày 24/11/2026: COMPLETE, đủ 144 component, GPU cuda:0; SELECT 0.95333258 và AUDIT 0.95120451, session ~1.263 giờ có reuse V3. Public chưa xác nhận.

reports/history/KIEM_THU*.json là kiểm thử cũ, ngân sách nhỏ/mẫu dữ liệu, không phải full V4 hôm nay.
docs/history giữ phân tích ngày 10/11; tên notebook nguyên bản trong đó tra theo bảng trên.
Lần gom giữ nguyên thuật toán; baseline metric/hash ở reports/baseline.json.

Nguồn mới: [đối chiếu bốn ZIP output](../OUTPUT_RESULTS.md). results (2)/(3) là cùng nội dung V4; chưa thấy output V2 trong các ZIP. Nhận định chưa có COMPLETE trước đây đã được thay bằng bằng chứng archive.
