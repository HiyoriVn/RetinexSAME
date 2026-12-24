# Nền tảng Toán học — Low-Light Image Enhancement Studio

Tài liệu này trình bày đầy đủ công thức toán học, quy ước tính toán, ví dụ số cụ thể và các hiểu lầm thường gặp — tất cả đều có thể chạy kiểm chứng trực tiếp trong **Workspace 4 (Phòng thí nghiệm toán học)**.

---

## 1. Mô hình tạo ảnh Retinex & Công thức ORF

### Retinex cổ điển
Một ảnh quan sát $I(x, y)$ được mô hình hóa bằng tích từng phần tử (Hadamard product) giữa thành phần **phản xạ nội tại** $R(x, y)$ và **bản đồ chiếu sáng** $L(x, y)$:
$$I(x, y) = R(x, y) \odot L(x, y)$$

**Ví dụ số (1 điểm ảnh):** Nếu vật thể có phản xạ $R = 0.80$ và ánh sáng yếu $L = 0.20$, ảnh chụp thu được $I = 0.80 \times 0.20 = 0.16$. Nếu chỉ chia ngược $\hat{R} = I / L$ khi ảnh có nhiễu cảm biến $n = 0.02$:
$$\hat{R} = \frac{0.16 + 0.02}{0.20} = 0.90 \quad (\text{nhiễu bị khuếch đại } 1/L = 5\text{ lần!})$$

### One-stage Retinex-based Framework (ORF) trong Retinexformer
Thay vì chia trực tiếp cho $L$ (dễ bất ổn khi $L \to 0$), `RetinexFormer_Single_Stage` ước lượng bản đồ điều chỉnh $\bar{L}$ rồi thực hiện **nhân chiếu sáng dư**:
$$I_{lu} = I \odot \bar{L} + I$$
Sau đó đưa $(I_{lu}, F_{lu})$ qua bộ phục hồi Transformer (`Denoiser`) để khử nhiễu và chỉnh màu:
$$\hat{I} = \text{Denoiser}(I_{lu}, F_{lu}) + I_{lu}$$

---

## 2. Illumination-Guided Multi-head Self-Attention (IG_MSA)

Cho đặc trưng đầu vào $X \in \mathbb{R}^{HW \times C}$ và đặc trưng chiếu sáng $F_{lu} \in \mathbb{R}^{HW \times C}$:
1. Chiếu tuyến tính thành $Q, K, V \in \mathbb{R}^{h \times HW \times d}$ (với $h$ là số head, $d = 40$).
2. **Điều biến theo ánh sáng:** $V_{mod} = V \odot F_{lu}$.
3. Chuyển vị sang $\mathbb{R}^{h \times d \times HW}$ và chuẩn hóa L2 theo trục không gian $HW$:
   $$\hat{Q} = \frac{Q}{\|Q\|_2}, \quad \hat{K} = \frac{K}{\|K\|_2}$$
4. Ma trận Attention theo chiều kênh kích thước $d \times d$:
   $$A = \text{softmax}\!\left(\alpha_{\text{rescale}} \cdot (\hat{K} \hat{Q}^\top)\right) \in \mathbb{R}^{h \times d \times d}$$
5. Đầu ra kết hợp nhánh định vị không gian:
   $$\text{Out} = \text{Proj}(A \cdot V_{mod}) + \text{PosEmb}(V)$$

**Tại sao quan trọng:** Với ảnh $512 \times 512$ ($HW = 262{,}144$), self-attention không gian tốn $(HW)^2 \approx 6.8 \times 10^{10}$ phần tử (tràn RAM ngay lập tức), trong khi `IG_MSA` chỉ tính ma trận $40 \times 40 = 1{,}600$ phần tử cho mỗi head!

---

## 3. Bộ chỉ số đánh giá khoa học (Verified in `core/metrics.py`)

### Quy ước kênh độ sáng
Ảnh RGB chuẩn hóa về `float64` trong `[0, 1]` được chuyển sang không gian CIE Lab bằng **`skimage.color.rgb2lab`** (không thay thế bằng OpenCV Lab). Kênh $L^* \in [0, 100]$ được chuẩn hóa:
$$L(y, x) = \frac{L^*(y, x)}{100.0} \in [0, 1]$$
> **Lưu ý xác minh:** Không khẳng định tương đương số học tuyệt đối với bộ đánh giá Kaggle cho đến khi `competition_metrics.py` được nạp từ gói triển khai và kiểm thử hồi quy.

### 3.1. Mean Luminance Index (MLI)
$$\text{MLI} = \frac{1}{HW} \sum_{y=0}^{H-1} \sum_{x=0}^{W-1} L(y, x)$$

### 3.2. Contrast Index (CI — Độ lệch chuẩn tổng thể `ddof=0`)
$$\text{CI} = \sqrt{\frac{1}{HW} \sum_{y=0}^{H-1} \sum_{x=0}^{W-1} \left(L(y, x) - \text{MLI}\right)^2}$$
> **Hiểu lầm thường gặp:** Dùng `ddof=1` (sample std) thay vì `ddof=0` (population std) sẽ làm lệch kết quả trên ma trận nhỏ.

### 3.3. Entropy Shannon (bits)
Với lược đồ tần suất 256 mức $h_k$ của $L_{\text{u8}}$ và xác suất $p_k = h_k / (HW)$:
$$H = -\sum_{k:\, p_k > 0} p_k \log_2(p_k) \in [0, 8]\text{ bits}$$
- Ảnh phẳng đồng nhất: $H = 0$ bits.
- Ảnh có 2 mức xám đồng xác suất: $H = 1.0$ bit.
- Ảnh phân bố đều 256 mức xám: $H = 8.0$ bits.

### 3.4. Average Gradient (AG — Sai phân góc trên-trái)
Trên miền chung $(H-1) \times (W-1)$:
$$\Delta_x(y, x) = L(y, x+1) - L(y, x), \qquad \Delta_y(y, x) = L(y+1, x) - L(y, x)$$
$$\text{AG} = \frac{1}{(H-1)(W-1)} \sum_{y=0}^{H-2} \sum_{x=0}^{W-2} \sqrt{\frac{\Delta_x(y, x)^2 + \Delta_y(y, x)^2}{2}}$$

**Ví dụ số kiểm chứng:** Với $L = \begin{bmatrix} 0.0 & 0.2 & 0.4 \\ 0.3 & 0.5 & 0.7 \end{bmatrix}$:
- $\Delta_x = [0.2, 0.2]$, $\Delta_y = [0.3, 0.3]$.
- $\text{AG} = \sqrt{(0.2^2 + 0.3^2)/2} = \sqrt{0.065} \approx 0.254951$.

### 3.5. Chỉ số có tham chiếu (Chỉ tính khi có Ground Truth)
- $\text{MSE} = \frac{1}{3HW}\sum \|\hat{I} - I_{\text{GT}}\|_2^2$, $\quad \text{MAE} = \frac{1}{3HW}\sum |\hat{I} - I_{\text{GT}}|$.
- $\text{PSNR} = 10 \log_{10}\!\left(\frac{1.0}{\text{MSE}}\right)$ (dB), với $\text{PSNR} = \infty$ khi $\text{MSE} = 0$.
- $\text{SSIM}(x, y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}$.

### 3.6. Z-Reference (Fixed-Reference Research Score)
$$z_m = \frac{v_m - \mu_m^{\text{ref}}}{\sigma_m^{\text{ref}}}, \qquad Z_{\text{ref}} = \sum_{m \in \{\text{MLI, CI, H, AG}\}} w_m z_m$$
Luôn gắn nhãn rõ là **Fixed-Reference Research Score** cho đến khi bộ thống kê chuẩn hóa chính thức của cuộc thi được xác nhận.
