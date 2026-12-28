# FINAL DEMO GUIDE — RetinexSAME (Retinexformer V6 Research Software)

> **Mục đích:** Kịch bản trình diễn trực tiếp 3–5 phút cho buổi bảo vệ đồ án / nghiên cứu **Retinexformer V4 + SAME V2.1 + Final Benchmark V6**.

---

## 1. Khởi chạy phần mềm trên Windows

### Cách 1: Khởi chạy nhanh bằng 1 lệnh PowerShell
```powershell
cd C:\Users\Admin\.gemini\antigravity\scratch\RetinexSAME
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe -m app.main --demo
```

### Cách 2: Nhấn đúp chuột
Nhấn đúp `run_windows.bat` ở thư mục gốc của repository.

---

## 2. Kịch bản Demo 3–5 phút (5 bước)

### Bước 1 — Giới thiệu tổng quan & Tài sản đóng băng (30 giây)
- Mở ứng dụng ở **Workspace 1 (Tăng cường ảnh V6)**.
- Chỉ thanh trạng thái góc dưới trái: xác nhận thiết bị (**CUDA GPU** hoặc **CPU**), **`V4_best_z.pth: Sẵn sàng`** (SHA256 `fdd3c73b...`, 1.605.701 tham số đóng băng), **`SAME D04: Chính thức`**, và **`V6 (M01–M10): Sẵn sàng`**.

### Bước 2 — Chạy trực tiếp 3 Preset V6 trên cùng ảnh đầu vào (1 phút)
1. Nhấn **Mở ảnh...** (hoặc dùng ảnh mẫu Demo đã nạp sẵn kèm Ground Truth tùy chọn).
2. Nhấn lần lượt 3 nút Preset:
   - **Competition Mode (`M05 SAME D`)**: nhấn mạnh đây là phương pháp được chọn từ validation trước final benchmark, đạt `Z-Reference` cao nhất (`3.9212` trên Kaggle test), nhưng có đánh đổi giảm PSNR/SSIM.
   - **Balanced Mode (`M04 SAME F`)**: cân bằng tương đối trong nhóm thiên về Z (`Z = 3.6853`, `PSNR = 12.60 dB`).
   - **Restoration Mode (`M09 E/250`)**: phục hồi trung thực cao nhất (`PSNR = 18.06 dB`, `SSIM = 0.7974`).
3. Chuyển sang tab **Thanh trượt Trước / Sau (Before/After)** và zoom 1:1 vào vùng chi tiết để minh họa trực quan.
4. Nhấn **Xuất PNG...** và **Xuất Metric...** (CSV/JSON) để chứng minh phần mềm xuất kết quả thật.

### Bước 3 — So sánh nhiều phương pháp & Tái sử dụng V4 Backbone (1 phút)
- Chuyển sang **Workspace 7 (So sánh V6 & Hàng loạt)** → Tab **So sánh nhiều phương pháp**.
- Nhấn **3 Presets (M05, M04, M09)** (hoặc **Tất cả 10 phương pháp**) → nhấn **Chạy so sánh (Tái sử dụng V4)**.
- Chỉ rõ: Retinexformer V4 chỉ chạy **1 lần duy nhất** rồi tái sử dụng cho mọi phương pháp → bảng metric thật, biểu đồ cột `Z-Ref / PSNR / SSIM`, và 3 khung so sánh zoom/pan đồng bộ để soi nhiễu, texture và vùng phẳng.

### Bước 4 — Kiểm chứng Toán học, Kiến trúc & Metric chính xác (1 phút)
- Chuyển nhanh qua **Workspace 5 (Đánh giá định lượng)**:
  - Giải thích `competition_metrics.py` trên `skimage.color.rgb2lab` (`L*/100`), `AG = mean(sqrt(dx² + dy²))` không chia `sqrt(2)`, `Z-Reference` là trung bình 4 chỉ số chuẩn hóa theo ma trận tham chiếu cố định 5×4.
  - Khi không cung cấp Ground Truth, PSNR/SSIM/MAE/MSE hiển thị **`N/A`** (không giả lập).
- (Nếu hội đồng hỏi công thức/tensor) mở **Workspace 3 (Khám phá kiến trúc)** hoặc **Workspace 4 (Phòng thí nghiệm toán học)**.

### Bước 5 — Trình bày Kết quả Final Benchmark V6 đã lưu từ Kaggle (1 phút)
- Chuyển sang **Workspace 6 (Research Benchmark)**.
- Nhấn mạnh nhãn **`[KAGGLE BENCHMARK ĐÃ LƯU]`** (không phải chạy local):
  - LOL-v2 Real: Train = 620, Validation = 69 (690 lượt đánh giá, **10/10 PASS**), Test = 100 (1.000 lượt đánh giá).
  - Tách riêng hoàn toàn `kaggle_v6_test_100` và `kaggle_v6_val_69`.
  - Mở Sub-tab 2 (`paired_bootstrap.csv`): M05 vượt M02 D04 trên **100/100 ảnh test**, mean paired ΔZ = **+0.251881** (95% CI `[0.240312, 0.264415]`), đồng thời minh bạch đánh đổi PSNR giảm ~0.5024 dB và SSIM giảm ~0.06525.
  - Mở Sub-tab 3 (`figures/`): xem biểu đồ Pareto và Trade-off trực tiếp.

---

## 3. Lưu ý học thuật quan trọng khi trả lời hội đồng

1. **Z-Reference** là điểm chuẩn hóa theo ma trận tham chiếu cố định 5×4 dùng trong nghiên cứu, **chưa xác nhận là leaderboard chính thức**.
2. **M05 (SAME D)** được chọn từ tập validation trước khi chạy final benchmark trên test.
3. **Tập test (100 ảnh)** từng được quan sát trong nghiên cứu V4 trước đó → không tuyên bố là holdout hoàn toàn chưa từng quan sát.
4. **Final benchmark trên Kaggle** sử dụng historical V4 cache (chưa fresh forward regression trên đủ 100 ảnh).
5. **Tăng Z-Reference không đồng nghĩa cải thiện tuyệt đối chất lượng ảnh** — cần nhìn đồng thời cặp chỉ số (Z vs PSNR/SSIM) trên biên Pareto.
