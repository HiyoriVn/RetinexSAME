# Low-Light Image Enhancement Studio

Ứng dụng desktop khoa học xử lý ảnh thiếu sáng xây dựng cho đồ án **Xử lý ảnh số (Digital Image Processing)**, xoay quanh kiến trúc **Retinexformer** (ICCV 2023) và pipeline hậu xử lý **SAME V2.1 D04**.

---

## 1. Tính năng chính (6 không gian làm việc)

1. **Tăng cường ảnh (Image Enhancement):** Mở ảnh / kéo-thả ảnh, tùy chọn Ground Truth, chọn mô hình Backbone và thuật toán tăng cường (SAME D04 với tham số tinh chỉnh trực tiếp hoặc các thuật toán cổ điển), chạy bất đồng bộ trên `QThread` (có tiến trình & hủy tác vụ), xem song song 4 khung zoom/pan đồng bộ, thanh trượt Trước/Sau, kiểm tra giá trị điểm ảnh `(x, y, RGB, Lab L)`, xuất ảnh kết quả và ảnh so sánh.
2. **Phân tích thuật toán (Algorithm Analysis):** Trực quan hóa các bản đồ trung gian thực sự sinh ra từ pipeline (RGB, Lab L, Illumination Map, Gradient Magnitude, Structure Confidence, Noise Estimate, CLAHE, Fine/Medium/Coarse Detail, Detail Fusion, Soft Limiting, Final Output). Các bản đồ không khả dụng được đánh dấu rõ ràng.
3. **Khám phá kiến trúc (Architecture Explorer):** Sơ đồ tương tác Retinexformer + SAME xác minh trực tiếp từ `models/retinexformer_arch.py`, hỗ trợ chạy **PyTorch Forward Hooks** để đo kích thước Tensor thực tế tại thời điểm chạy.
4. **Phòng thí nghiệm toán học (Mathematical Calculation Lab):** 18 bài minh họa số tương tác trên ma trận nhỏ có thể chỉnh sửa trực tiếp (RGB→Lab L, Retinex, ORF, Convolution, Gaussian, Sobel, AG, MLI, CI, Entropy, PSNR, SSIM, HistEq, CLAHE, Multiscale Detail, Parallel Fusion, Soft Limiting, Z-Score).
5. **Đánh giá định lượng (Evaluation):** Tính thực tế MLI, CI, Entropy, AG, Z-Reference (có nhãn cố định rõ ràng) và chỉ tính PSNR, SSIM, MAE, MSE, Bản đồ sai số khi có Ground Truth.
6. **So sánh Benchmark (Benchmark):** Nhập CSV lịch sử, tách biệt tuyệt đối tập Validation (69 ảnh) và Test (100 ảnh), vẽ biểu đồ cột, biểu đồ phân tán Z vs PSNR / Z vs SSIM kèm biên Pareto, và hỗ trợ đánh giá hàng loạt thư mục ảnh trực tiếp.

---

## 2. Khởi chạy nhanh trên Windows 10/11

### Cách 1: Nhấn đúp chuột
Nhấn đúp tệp **`run_windows.bat`** ở thư mục gốc (tự động tạo `.venv`, cài thư viện lần đầu và mở ứng dụng ở Chế độ Demo).

### Cách 2: PowerShell
```powershell
# Cài đặt môi trường ảo và kiểm tra hệ thống
.\scripts\setup_windows.ps1

# Chạy ứng dụng ở chế độ Demo
.\scripts\run_demo.ps1

# Hoặc chạy chế độ chuẩn
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe -m app.main
```

### Khởi chạy trên Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. python -m app.main --demo
```

---

## 3. Tích hợp trọng số V4 (`V4_best_z.pth`)

Đặt tệp trọng số đã huấn luyện vào đúng đường dẫn:
```text
models/checkpoints/V4_best_z.pth
```
- **SHA256 kỳ vọng:** `fdd3c73bca95bd092cb1c9798eae9addf30e26cc6c7bc4774a829fd6224b29fe`
- Ứng dụng tự động xác minh SHA256 khi nạp checkpoint.
- Nếu chưa đặt tệp `V4_best_z.pth`, ứng dụng xử lý an toàn (không sập) và cho phép chạy `Identity + SAME D04` hoặc chế độ kiểm chứng kiến trúc (`Retinexformer Architecture Verification — UNTRAINED`, có cảnh báo rõ ràng).

---

## 4. Kiểm thử tự động

```bash
PYTHONPATH=. .venv/bin/pytest -v tests/
PYTHONPATH=. .venv/bin/python scripts/verify_environment.py
PYTHONPATH=. .venv/bin/python scripts/smoke_test.py
```

---

## 5. Tài liệu dự án & Bảo vệ đồ án

- [docs/USER_GUIDE.md](docs/USER_GUIDE.md) — Hướng dẫn sử dụng ứng dụng
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Kiến trúc hệ thống & Retinexformer (Tiếng Việt)
- [docs/MATHEMATICAL_FOUNDATIONS.md](docs/MATHEMATICAL_FOUNDATIONS.md) — Nền tảng toán học & ví dụ số (Tiếng Việt)
- [docs/SCIENTIFIC_VERIFICATION.md](docs/SCIENTIFIC_VERIFICATION.md) — Xác minh khoa học & quy ước thực thi
- [docs/MODEL_INTEGRATION.md](docs/MODEL_INTEGRATION.md) — Hướng dẫn nạp V4 & tích hợp plugin V6
- [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) — Kịch bản trình diễn trực tiếp
- [docs/DEFENSE_QUESTIONS.md](docs/DEFENSE_QUESTIONS.md) — Câu hỏi phản biện & câu trả lời chuẩn khoa học
- [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) — Trạng thái hoàn thiện & bảng tiêu chí nghiệm thu
- [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) — Giới hạn đã biết & trường hợp thất bại
- [docs/RESEARCH_REPRODUCIBILITY.md](docs/RESEARCH_REPRODUCIBILITY.md) — Tổ chức tài sản nghiên cứu & tái lập thí nghiệm
