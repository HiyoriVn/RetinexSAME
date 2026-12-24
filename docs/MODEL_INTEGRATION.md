# Model & Plugin Integration Guide (V4 Checkpoint & Future V6)

## 1. Kích hoạt Checkpoint Retinexformer V4 (`V4_best_z.pth`)

1. Sao chép tệp `V4_best_z.pth` vào:
   ```text
   LowLightEnhancement/models/checkpoints/V4_best_z.pth
   ```
2. Kiểm tra tính toàn vẹn SHA256:
   ```bash
   python scripts/verify_environment.py
   ```
   - **SHA256 kỳ vọng:** `fdd3c73bca95bd092cb1c9798eae9addf30e26cc6c7bc4774a829fd6224b29fe`
   - Nếu khớp, `retinexformer_v4` tự động chuyển sang trạng thái `[READY]` và trở thành mô hình mặc định trong cả GUI lẫn Chế độ Demo.

---

## 2. Gắn mã nguồn SAME gốc (Authoritative SAME Source)

Khi có tệp Python chứa hàm SAME V2.1 D04 gốc từ notebook nghiên cứu:

1. Đặt tệp (ví dụ `algorithms/plugins/same_authoritative.py`) xuất ra hàm:
   ```python
   def apply_same(image_rgb: np.ndarray, **params) -> np.ndarray:
       # image_rgb: float32 (H, W, 3) in [0, 1]
       # returns enhanced float32 (H, W, 3) in [0, 1] (or EnhancementResult)
       ...
   ```
2. Cập nhật `configs/algorithms.json`:
   ```json
   "authoritative_source_path": "algorithms/plugins/same_authoritative.py"
   ```
3. `SameAdapter` sẽ tự động nạp và ủy quyền toàn bộ tính toán cho mã nguồn gốc mà không cần sửa đổi bất kỳ dòng code GUI nào.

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
