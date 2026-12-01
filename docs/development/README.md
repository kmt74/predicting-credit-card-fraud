# Phát triển và cộng tác

- [Quy trình đóng góp](CONTRIBUTING.md).
- [Pipeline từ dữ liệu đến submission](PIPELINE_END_TO_END.md).
- [Validation và cách đọc metric](VALIDATION_PROTOCOL.md).
- [Lưu trữ và resume artifact](ARTIFACTS.md).
- [Changelog](CHANGELOG.md).

Chạy từ thư mục gốc:

```sh
python scripts/validate_repo.py
python scripts/build_experiment_index.py --check
python tests/test_catalog.py
```

Thư viện theo hướng thử nghiệm được gom tại [requirements](../../requirements/README.md). Source huấn luyện ở `src/`, notebook ở `notebooks/`; các lệnh build và kiểm tra nằm trong `scripts/`.
