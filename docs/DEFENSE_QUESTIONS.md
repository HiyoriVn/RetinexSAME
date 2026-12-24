# Câu hỏi Phản biện & Trả lời Chuẩn Khoa học (Defense Q&A)

Tài liệu tổng hợp các câu hỏi khó thường gặp từ giảng viên môn **Xử lý ảnh số** và câu trả lời dựa trên bằng chứng mã nguồn & toán học.

---

### Câu 1: Tại sao không dùng thẳng Retinex cổ điển ($R = I / L$) mà phải dùng Retinexformer?
**Trả lời:** Trong ảnh thiếu sáng thực tế, cảm biến tồn tại nhiễu cộng/nhiễu Poisson $I = R \odot L + n$. Khi chia trực tiếp cho $L \ll 1$, nhiễu bị khuếch đại lên $n / L$ lần (nếu $L = 0.05$, nhiễu tăng 20 lần). Retinexformer sử dụng khung 1 giai đoạn **ORF** ($I_{lu} = I \odot \bar{L} + I$) rồi đưa qua mạng **Illumination-Guided Transformer** để khử nhiễu và cân bằng màu có dẫn hướng từ đặc trưng chiếu sáng `illu_fea`.

### Câu 2: Tại sao Transformer trong Retinexformer chạy được trên ảnh lớn mà không tràn VRAM?
**Trả lời:** Vì `IG_MSA` (`models/retinexformer_arch.py:125-179`) thực hiện **Channel-wise Self-Attention** thay vì Spatial Self-Attention. Sau khi chiếu Q, K, V, tensor được chuyển vị sang `[B, heads, d, HW]` và tính ma trận attention $A = \hat{K}\hat{Q}^\top \in \mathbb{R}^{d \times d}$ ($40 \times 40$). Độ phức tạp tính toán là $O(HW \cdot d^2)$ — **tuyến tính theo số điểm ảnh**, thay vì bậc hai $O((HW)^2)$.

### Câu 3: Vì sao lại cần bước hậu xử lý SAME V2.1 D04 sau Retinexformer?
**Trả lời:** Mạng học sâu tối ưu theo hàm mất mát pixel (L1/L2) thường có xu hướng tạo ảnh hơi mịn (over-smoothed) để giảm sai số trung bình, làm giảm độ tương phản cục bộ (CI), Entropy và Average Gradient (AG). SAME D04 kết hợp song song CLAHE (`clip=6`) với tăng cường chi tiết đa tỷ lệ có cổng độ tin cậy cấu trúc (`Structure Confidence`) nhằm tăng độ sắc nét ở biên thật mà hạn chế khuếch đại nhiễu ở vùng phẳng, sau đó nén mượt vùng quá sáng bằng Soft Limiting.

### Câu 4: Tại sao PSNR giảm trên một số cấu hình có Z-Reference cao (ví dụ Test: PSNR 12.56 dB, Z-Ref 3.67)?
**Trả lời:** Đây là sự đánh đổi kinh điển **Perception–Distortion Trade-off** (và **Competition Metric vs Pixel Fidelity Trade-off**). Các chỉ số không tham chiếu (CI, Entropy, AG) thưởng cho độ tương phản và độ sắc nét cao, trong khi PSNR/MSE phạt rất nặng mọi sai lệch cường độ pixel so với ảnh Ground Truth (ngay cả khi mắt người thấy sắc nét hơn). Đó là lý do Workspace 6 hiển thị biểu đồ **Z-Reference vs PSNR / SSIM kèm biên Pareto** thay vì chỉ nhìn một con số đơn lẻ.

### Câu 5: Nếu ảnh đầu vào có kích thước lẻ (ví dụ 601×403), mạng U-Net có bị lỗi kích thước không?
**Trả lời:** Không. Vì `Denoiser` có `level=2` (2 tầng `Conv2d` stride=2 và 2 tầng `ConvTranspose2d` stride=2), kích thước không gian phải chia hết cho $2^2 = 4$. Mô-đun `core/image_io.py` (`pad_to_multiple`) tự động đệm biên `reflect` ở cạnh phải và cạnh dưới lên bội số gần nhất của 4 (604×404), chạy suy luận, rồi cắt chính xác về `(601, 403)` bằng `crop_to_shape`. Điều này đã được kiểm thử tự động trong `tests/test_image_io.py` và `tests/test_inference.py`.

### Câu 6: Bộ chỉ số MLI, CI, Entropy, AG tính trên không gian màu nào? Nếu đổi sang ảnh xám (Grayscale) hoặc OpenCV Lab thì sao?
**Trả lời:** Bộ đánh giá Kaggle gốc sử dụng kênh độ sáng **CIE Lab $L^*$ từ `skimage.color.rgb2lab`** trên ảnh RGB chuẩn hóa `[0, 1]` ($L^*/100$), `CI` dùng độ lệch chuẩn tổng thể `ddof=0`, và `AG` dùng sai phân góc trên-trái. Không thay thế bằng OpenCV Lab hay grayscale tuyến tính (`0.299R + 0.587G + 0.114B`) vì công thức chuyển đổi và làm tròn 8-bit khác nhau sẽ làm sai lệch số đo (đối chiếu tương đương số học với `competition_metrics.py` được thực hiện tự động qua `core/bundle_regression.py` khi nạp gói Kaggle).

### Câu 7: Z-Reference có phải là điểm chấm chính thức của cuộc thi không?
**Trả lời:** Không tự động khẳng định. `Z-Reference` được gắn nhãn minh bạch là **Fixed-Reference Research Score** (tính theo bộ trung bình/độ lệch chuẩn tham chiếu cố định cấu hình trong `configs/metrics_reference.json`), chỉ coi là điểm chuẩn hóa chính thức khi bộ thống kê chính thức của ban tổ chức được xác nhận.

### Câu 8: V6 hiện đang ở đâu trong ứng dụng? Tại sao không chạy thử V6?
**Trả lời:** V6 (*Input-Guided Detail Recovery & Adaptive Enhancement*) đang trong giai đoạn nghiên cứu và chưa có mã nguồn/checkpoint được kiểm chứng. Theo nguyên tắc trung thực khoa học, ứng dụng chỉ cung cấp sẵn giao diện plugin mở rộng (`models/registry.py`, `algorithms/plugins/v6_placeholder.py`, và truyền sẵn `original_input_rgb` trong `EnhancementAlgorithm.enhance`) chứ **tuyệt đối không giả lập hay đánh lừa người dùng rằng V6 đã hoàn thiện**.
