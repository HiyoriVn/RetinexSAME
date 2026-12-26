# RetinexSAME — Retinexformer V6 Research Software

Ứng dụng desktop khoa học xử lý ảnh thiếu sáng tích hợp toàn bộ kết quả **Final Benchmark V6** (10 phương pháp đóng băng `M01`–`M10`), kiến trúc **Retinexformer V4** (ICCV 2023, MIT License), hậu xử lý **SAME V2.1 D04**, **V6 Analytical**, và **V6 Learnable / Capacity Fusion**.

> **Lưu ý về tên repository:** Thư mục cục bộ và ứng dụng đã được chuẩn hóa sang tên **`RetinexSAME`**. Nếu GitHub remote vẫn đang dùng tên cũ `LowLightEnhancement`, bạn có thể đổi tên trên GitHub Settings → Repository name → `RetinexSAME` (GitHub tự động redirect URL cũ).

---

## 1. Kiến trúc tổng thể & 10 phương pháp V6 đóng băng (`M01`–`M10`)

```mermaid
flowchart LR
    LOW["Ảnh đầu vào tối (Low RGB uint8)"] --> V4["Retinexformer V4 (Frozen, 1,605,701 params)"]
    V4 --> M01["M01: V4"]
    V4 --> M02["M02: V4 → SAME D04"]
    LOW --> ANA["V6 Analytical (v6_analytical.py)"]
    V4 --> ANA
    ANA --> M03["M03: Tone_pilot"]
    ANA --> M04["M04: SAME_F (Balanced Mode)"]
    ANA --> M05["M05: SAME_D (Competition Mode)"]
    LOW --> FUS["V6 Learnable / Capacity Fusion (Frozen, 26,642 params)"]
    V4 --> FUS
    FUS --> M06["M06: B/500"]
    FUS --> M07["M07: C/500 → SAME D04"]
    FUS --> M08["M08: D/500 (tb=0.04) → SAME D04"]
    FUS --> M09["M09: E/250 (tb=0.08) (Restoration Mode)"]
    FUS --> M10["M10: E/250 → SAME D04"]
```

### Ba chế độ Preset chính
1. **Competition Mode (`M05 SAME D`)**: Phương pháp chọn từ validation có Z-Reference cao nhất trên Kaggle test (`Z = 3.921185`, `PSNR = 12.0563 dB`, `SSIM = 0.3452`).
2. **Balanced Mode (`M04 SAME F`)**: Cân bằng tương đối trong nhóm thiên về Z (`Z = 3.685309`, `PSNR = 12.6014 dB`, `SSIM = 0.3955`).
3. **Restoration Mode (`M09 Fusion E/250`)**: Phục hồi trung thực cao nhất (`PSNR = 18.0605 dB`, `SSIM = 0.7974`, `Z = 2.048726`).

---

## 2. Bộ đánh giá khoa học (`competition_metrics.py`)

Đầu vào evaluator là ảnh **RGB `uint8` HWC** (`rgb = image / 255.0`), trích xuất độ sáng CIELAB `L = clip(rgb2lab(rgb)[:, :, 0] / 100.0, 0, 1)`:
- **MLI** = `mean(L)`
- **CI** = `std(L, ddof=0)`
- **Entropy** = Shannon entropy cơ số 2 trên histogram 256 bins của `rint(L * 255).astype(uint8)`
- **AG** = `mean(sqrt(dx² + dy²))` trên miền sai phân tiến chung (**không** chia `sqrt(2)`)
- **Z-Reference** = trung bình 4 chỉ số chuẩn hóa `[MLI, CI, Entropy, AG]` theo ma trận tham chiếu cố định 5×4 (`MU`, `SIGMA` với `ddof=0`, không bao giờ tính lại theo ảnh người dùng hay tập test).
- **PSNR, SSIM, MAE, MSE**: chỉ tính khi có Ground Truth cùng kích thước; nếu không có Ground Truth → hiển thị **`N/A`**.

---

## 3. Không gian làm việc (7 Workspaces)

1. **Tăng cường ảnh (V6):** 3 nút Preset (`Competition`, `Balanced`, `Restoration`) + Advanced Mode đầy đủ `M01`–`M10`, zoom/pan đồng bộ 4 khung, thanh trượt Before/After, soi pixel, xuất PNG & CSV/JSON.
2. **Phân tích thuật toán:** Trực quan hóa bản đồ trung gian thực sự sinh ra từ pipeline.
3. **Khám phá kiến trúc:** Sơ đồ Retinexformer + SAME kèm **PyTorch Forward Hooks** đo kích thước Tensor thực tế.
4. **Phòng thí nghiệm toán học:** 18 bài minh họa số tương tác trực tiếp trên ma trận nhỏ.
5. **Đánh giá định lượng:** Bảng chỉ số không tham chiếu & có tham chiếu (`N/A` khi không có GT), biểu đồ phân bố `Lab L`, bản đồ sai số.
6. **Research Benchmark:** Tải động toàn bộ CSV & biểu đồ từ `research/final_benchmark/` (`FINAL_RESULTS.csv`, `candidate_registry.csv`, `validation_regression_summary.csv`, `paired_bootstrap.csv`, `pareto.csv`, `runtime_summary.csv`, `test_metrics_per_image.csv`, `figures/`), gắn nhãn rõ **Kết quả Benchmark Kaggle đã lưu**.
7. **So sánh V6 & Hàng loạt:** So sánh nhiều phương pháp trên cùng ảnh (**tái sử dụng V4 backbone 1 lần**), biểu đồ Z/PSNR/SSIM, so sánh trực quan đồng bộ 3 khung, và xử lý hàng loạt thư mục ảnh (ghép GT theo ID, progress bar thật, báo lỗi từng ảnh, xuất `per_image.csv`, `aggregate.csv`, và PNG).

---

## 4. Cài đặt & Khởi chạy trên Windows

```powershell
# Tạo môi trường ảo Python 3.13 và cài PyTorch CUDA + thư viện
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Khởi chạy phần mềm ở chế độ Demo
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe -m app.main --demo

# Chạy toàn bộ kiểm thử tự động
$env:PYTHONPATH = "."
.\.venv\Scripts\pytest.exe -v tests/
```

---

## 5. Giới hạn đã biết & Tuyên bố khoa học

- Z-Reference sử dụng ma trận tham chiếu cố định 5×4 và chưa được xác nhận là leaderboard chính thức.
- M05 (`SAME D`) được lựa chọn trên validation trước final benchmark; tăng Z không đồng nghĩa cải thiện tuyệt đối chất lượng ảnh (PSNR giảm ~0.5024 dB, SSIM giảm ~0.06525 so với D04).
- Tập test LOL-v2 Real (100 ảnh) từng được sử dụng trong nghiên cứu V4 trước đó; final benchmark trên Kaggle sử dụng historical V4 cache.
- Hai gói ZIP triển khai không bao gồm bộ ảnh gốc LOL-v2 Low/GT và V4 cache PNG nên kiểm thử hồi quy pixel-level đối chiếu từng ảnh Kaggle được ghi nhận trạng thái **BLOCKED** cho tới khi bổ sung fixture.

---

## 6. Tài liệu bảo vệ

- [docs/FINAL_ASSET_AUDIT.md](docs/FINAL_ASSET_AUDIT.md) — Kiểm toán tài sản & SHA256
- [docs/FINAL_VERIFICATION_REPORT.md](docs/FINAL_VERIFICATION_REPORT.md) — Báo cáo kiểm thử thực tế & thời gian suy luận
- [docs/FINAL_DEMO_GUIDE.md](docs/FINAL_DEMO_GUIDE.md) — Hướng dẫn demo 3–5 phút
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Kiến trúc hệ thống & Retinexformer
- [docs/MATHEMATICAL_FOUNDATIONS.md](docs/MATHEMATICAL_FOUNDATIONS.md) — Nền tảng toán học & công thức
- [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) — Giới hạn đã biết
