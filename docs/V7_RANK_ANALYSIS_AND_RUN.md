# V7 đã ngừng và gỡ khỏi release nhóm

Ngày30/11/2026: gỡ notebook, public artifact loader, published-recipe runners, builders/tests/requirements và workflow V7 vì đây là prediction reproduction của bên khác. Không đưa điểm hoặc file của họ vào bảng kết quả nhóm hay input V11.

[Provenance lịch sử](../reports/history/RETIRED_EXTERNAL_V7.json) lưu lý do, git ref và evidence cũ để không nhầm ownership. Không có hướng dẫn chạy V7 hiện hành. Các helper toán/logging/boolean mà own V8 cần đã chuyển sang `s6e11_common`, không chứa downloader hay ngưỡng public-zone.

[Current V11](V11_FINAL_GUIDE.md) dùng data/predictions riêng; các ý tưởng chung về ranking/boosting vẫn có nguồn trong nghiên cứu, không nhập prediction công cộng.
