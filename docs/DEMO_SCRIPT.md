# Kịch bản Trình diễn Bảo vệ Đồ án (Demo Script — Thứ Hai 28/12/2026)

Thời lượng khuyến nghị: **6–8 phút** (đã tối ưu cho trình chiếu trực tiếp và trả lời hỏi đáp).

---

## Chuẩn bị trước giờ bảo vệ (5 phút trước khi lên trình bày)

1. Đặt tệp trọng số `V4_best_z.pth` vào `models/checkpoints/V4_best_z.pth` (nếu có).
2. Chạy kiểm tra nhanh bằng PowerShell:
   ```powershell
   .\.venv\Scripts\python.exe scripts\verify_environment.py
   ```
   Xác nhận `V4_best_z.pth` hiện `[READY]` với SHA256 khớp (nếu thiếu, lưu ý trình bày minh bạch rằng đang chạy `Identity + SAME D04` hoặc chọn tệp `.pth` từ USB).
3. Nhấn đúp `run_windows.bat` hoặc chạy `.\scripts\run_demo.ps1` để mở sẵn ứng dụng.

---

## Trình tự trình diễn 6 bước

1. **Workspace 1 — Tăng cường ảnh (1.5 phút):**
   - Nhấn **Chạy Chế độ Demo** (hoặc mở 1 ảnh LOL-v2 Real thực tế).
   - Chỉ vào thanh tiến trình chạy nền (GUI vẫn mượt, không treo), thời gian xử lý thực tế, thiết bị (CUDA/CPU).
   - Phóng to đồng bộ 4 khung ảnh, rê chuột cho giảng viên thấy giá trị `(x, y, RGB, Lab L)` tăng lên rõ rệt ở vùng tối.
   - Chuyển sang tab **Thanh trượt Trước / Sau** kéo qua lại trực quan.
2. **Workspace 2 — Phân tích thuật toán (1 phút):**
   - Mở lần lượt: `Độ sáng Lab L`, `Bản đồ chiếu sáng`, `Độ tin cậy cấu trúc (Structure Confidence)`, `Ước lượng nhiễu`, `CLAHE`, `Chi tiết tầng mịn/trung/thô`, và `Giới hạn sáng mềm`.
   - Nhấn mạnh tính minh bạch khoa học: ứng dụng chỉ hiển thị bản đồ thực tính và ghi rõ `[Không khả dụng]` nếu thuật toán hiện tại không sinh ra bản đồ đó.
3. **Workspace 3 — Khám phá kiến trúc (1.5 phút):**
   - Nhấn vào khối `Illumination_Estimator` (nhấn mạnh chi tiết xác minh từ mã nguồn gốc `groups=4`), khối `ORF` (`I * illu_map + I`), và khối `IG_MSA` (Channel Attention $O(HW \cdot d^2)$).
   - Nhấn **Đo Tensor thực tế (Forward Hooks)** để chứng minh kích thước tensor được đo trực tiếp từ PyTorch chứ không vẽ minh họa tĩnh.
4. **Workspace 4 — Phòng thí nghiệm toán học (1.5 phút):**
   - Mở bài **7. Average Gradient (AG)** hoặc **9. Contrast Index (CI)** và sửa trực tiếp 1 con số trong ma trận để giảng viên thấy hệ thống tính lại từng bước ngay lập tức.
   - Mở bài **14. CLAHE** và **17. Soft Limiting** để giải thích trực quan cơ chế SAME D04.
5. **Workspace 5 — Đánh giá định lượng (1 phút):**
   - Trình bày bảng so sánh `Ảnh gốc vs Backbone vs Tăng cường cuối` (MLI, CI, Entropy, AG, Z-Reference).
   - Cho thấy khi có Ground Truth thì mới xuất hiện PSNR, SSIM, MAE, MSE và Bản đồ sai số; khi bấm `Xóa Ground Truth`, toàn bộ chỉ số full-reference ẩn đi ngay lập tức.
6. **Workspace 6 — So sánh Benchmark (1 phút):**
   - Cho thấy sự tách biệt nghiêm ngặt giữa tập `validation` (69 ảnh) và `test` (100 ảnh), nhãn `[LỊCH SỬ / HISTORICAL]` vs `[TÍNH TRỰC TIẾP / LIVE]`, và biểu đồ phân tán `Z-Reference vs PSNR` kèm đường biên Pareto.
