# Model & Plugin Integration Guide (V4 Checkpoint & Future V6)

## 1. Nhập gói triển khai Kaggle (.zip) — Khuyến nghị

Ứng dụng hỗ trợ nhập trực tiếp gói ZIP xuất từ Kaggle gồm: `V4_best_z.pth`, `model_utils.py`, `same_enhancement.py`, `same_v21.py`, `competition_metrics.py`, `final_candidates.json`, cấu hình mô hình, CSV benchmark, manifest SHA256 (`asset_manifest.json`), ảnh demo theo cặp và đầu ra suy luận tham chiếu (`reference_outputs/`).

### Nhập qua giao diện (GUI)
Nhấn nút **Nhập gói Kaggle (.zip)...** ở thanh điều hướng bên trái. Hệ thống tự động kiểm tra chống Zip-Slip/symlink, xác minh SHA256, kiểm tra thư viện Python qua AST, phân phối tệp vào đúng thư mục và làm mới trạng thái V4/SAME D04.

### Nhập qua dòng lệnh (CLI) + Chạy kiểm thử hồi quy số học
```bash
# Kiểm thử khô (chỉ xác minh bảo mật, SHA256 và phụ thuộc, chưa ghi tệp)
PYTHONPATH=. .venv/bin/python scripts/import_kaggle_bundle.py path/to/kaggle_bundle.zip --dry-run

# Nhập chính thức và chạy kiểm thử hồi quy với reference_outputs & competition_metrics.py
PYTHONPATH=. .venv/bin/python scripts/import_kaggle_bundle.py path/to/kaggle_bundle.zip --run-regression
```

---

## 2. Kích hoạt thủ công Checkpoint V4 & SAME D04 chính thức

1. Đặt `V4_best_z.pth` (SHA256 `fdd3c73bca95bd092cb1c9798eae9addf30e26cc6c7bc4774a829fd6224b29fe`) vào `models/checkpoints/V4_best_z.pth`.
2. Đặt `same_enhancement.py` và `same_v21.py` vào `algorithms/authoritative/`.
3. `AuthoritativeSameD04` (`same_d04`) hoàn toàn tách biệt với `SameReferencePrototype` (`same_reference_prototype`) và sẽ tự động chuyển sang trạng thái `[READY]` khi có tệp nguồn chính thức.

---

## 3. Tích hợp mô hình / thuật toán V6 (Input-Guided Detail Recovery)

Kiến trúc registry đã thiết kế sẵn hai điểm mở rộng cho V6:

### A. Tích hợp Backbone V6 (Model Plugin)
1. Tạo mô-đun kiến trúc mới, ví dụ `models/v6_adapter.py` triển khai phương thức `verify_checkpoint()` và `infer(...) -> ModelInferenceResult`.
2. Đăng ký family mới vào `ModelRegistry`:
   ```python
   registry.register_family("v6_plugin", lambda spec, root: V6Adapter(spec, root))
   ```
3. Cập nhật `configs/models.json` với `checkpoint_path`, `expected_sha256` và `"status": "ready"`.

### B. Tích hợp Thuật toán hậu xử lý V6 (Algorithm Plugin)
1. Tạo lớp con kế thừa `algorithms.base.EnhancementAlgorithm` (thay thế `algorithms/plugins/v6_placeholder.py`).
2. Triển khai `default_params()` và `enhance(image_rgb, params, original_input_rgb) -> EnhancementResult`.
   - Lưu ý: `original_input_rgb` đã được truyền sẵn vào `enhance(...)` từ `core/pipeline.py` để hỗ trợ đúng bản chất **Input-Guided Detail Recovery** của V6!
3. Đăng ký lớp mới trong `algorithms/registry.py`.
4. Bổ sung unit test xác minh số học và kích thước tensor trong `tests/`.
