# Hướng dẫn sử dụng — Low-Light Image Enhancement Studio

## 1. Yêu cầu hệ thống
- **Hệ điều hành:** Windows 10/11 (64-bit) hoặc Linux/macOS.
- **Python:** 3.11 hoặc 3.12.
- **Phần cứng:** Chạy tốt trên CPU; tự động tăng tốc bằng NVIDIA CUDA GPU nếu cài đặt PyTorch bản CUDA.
- **Hoạt động ngoại tuyến (Offline):** Sau khi cài đặt thư viện và đặt checkpoint vào `models/checkpoints/`, ứng dụng hoạt động hoàn toàn ngoại tuyến.

---

## 2. Hướng dẫn từng Không gian làm việc (6 Workspaces)

### 1. Tăng cường ảnh (Image Enhancement)
1. Nhấn **Mở ảnh...** hoặc kéo-thả trực tiếp ảnh thiếu sáng vào khung hiển thị.
2. *(Tùy chọn)* Nhấn **Mở Ground Truth...** nếu bạn có ảnh chuẩn để tính PSNR/SSIM/MAE/MSE.
3. Chọn **Mô hình Backbone** (mặc định `Retinexformer V4` khi có `V4_best_z.pth`, hoặc `Identity Passthrough` / `Retinexformer Architecture Verification`). Nếu tệp `.pth` nằm ở thư mục khác, nhấn **Chọn tệp Checkpoint (.pth)...**.
4. Chọn **Thuật toán tăng cường** (mặc định `SAME V2.1 D04`). Bạn có thể điều chỉnh trực tiếp `CLAHE Clip Limit`, `Gain Fine/Medium/Coarse`, `Detail Mix`, `Gamma`, `Fusion Mode (parallel/sequential)` và `Alpha Blend`.
5. Nhấn **Chạy tăng cường**. Có thể nhấn **Hủy** nếu đang xử lý ảnh kích thước lớn.
6. Cuộn chuột để phóng to/thu nhỏ và kéo chuột để dịch chuyển đồng bộ trên cả 4 khung ảnh; rê chuột lên ảnh để xem tọa độ `(x, y)`, giá trị `RGB` và độ sáng `Lab L`.
7. Chuyển sang tab **Thanh trượt Trước / Sau** để kéo rèm so sánh trực quan.
8. Nhấn **Xuất ảnh kết quả...** hoặc **Xuất ảnh so sánh...** để lưu tệp PNG.

### 2. Phân tích thuật toán (Algorithm Analysis)
- Chọn từng bản đồ trung gian ở danh sách bên trái (Kênh R/G/B, Lab L, Illumination Map, Gradient Magnitude, Structure Confidence, Noise Estimate, CLAHE, Fine/Medium/Coarse Detail, Detail Fusion, Soft Limiting, Final Output).
- Các bản đồ không sinh ra từ pipeline hiện tại được đánh dấu `[Không khả dụng]`.
- Xuất riêng từng bản đồ hoặc xuất toàn bộ bảng lưới 4 cột bằng nút **Xuất toàn bộ bảng phân tích...**.

### 3. Khám phá kiến trúc (Architecture Explorer)
- Nhấn vào từng khối trong sơ đồ để đọc đầy đủ 7 mục: Mục đích, Đầu vào, Đầu ra, Kích thước Tensor, Phép toán, Vị trí mã nguồn và Lý do cần thiết.
- Nhập kích thước `H, W` bất kỳ và nhấn **Đo Tensor thực tế (Forward Hooks)** để chạy PyTorch forward hooks và cập nhật kích thước Tensor thực đo.

### 4. Phòng thí nghiệm toán học (Mathematical Calculation Lab)
- Chọn 1 trong 18 phép toán ở cột trái.
- Chỉnh sửa trực tiếp các số trong ma trận **Đầu vào A** / **Đầu vào B**, nhấn **Tính toán từng bước** để xem đầy đủ các giá trị trung gian và kết quả cuối.
- Nhấn **Đặt lại ví dụ mặc định** để khôi phục nhanh trong buổi bảo vệ.

### 5. Đánh giá định lượng (Evaluation)
- Tự động cập nhật bảng so sánh **Ảnh gốc / Backbone / Tăng cường cuối** cho MLI, CI, Entropy, AG, Z-Reference và biểu đồ phân bố độ sáng Lab L.
- Khi có Ground Truth, bảng **PSNR / SSIM / MAE / MSE** và **Bản đồ sai số tuyệt đối** tự động hiển thị.

### 6. So sánh Benchmark (Benchmark)
- Mặc định nạp số liệu tham chiếu lịch sử `V4 + SAME D04` tách riêng 2 tập `validation` (69 ảnh) và `test` (100 ảnh).
- Nhấn **Nhập CSV Benchmark...** để thêm kết quả thí nghiệm khác, hoặc nhấn **Đánh giá hàng loạt thư mục ảnh...** để chạy thực tế trên thư mục ảnh cục bộ.
- Chuyển đổi chế độ biểu đồ giữa **Bar Chart**, **Z vs PSNR (Pareto)** và **Z vs SSIM (Pareto)**, sau đó xuất CSV + file metadata JSON.
