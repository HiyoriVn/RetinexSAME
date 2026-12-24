# Scientific Verification — Low-Light Image Enhancement Studio

Tài liệu xác minh tính đúng đắn khoa học cho từng thuật toán, chỉ số và mô-đun trong ứng dụng.

---

## 1. Retinexformer Backbone (`models/retinexformer_arch.py`, `models/retinexformer_adapter.py`)

- **Original Source & Paper:** Yuanhao Cai et al., *"Retinexformer: One-stage Retinex-based Transformer for Low-light Image Enhancement"*, ICCV 2023. Official repository: `caiyuanhao1998/Retinexformer` (`basicsr/models/archs/RetinexFormer_arch.py`), MIT License.
- **Configuration Verified Against Source:** `in_channels=3`, `out_channels=3`, `n_feat=40`, `stage=1`, `level=2`, `num_blocks=[1, 2, 2]`, tổng `1,605,923` tham số.
- **Input / Output Conventions:**
  - Input: RGB `float32` tensor `(1, 3, H_pad, W_pad)` trong `[0, 1]`, đệm biên `reflect` cho `H, W` chia hết cho `4`.
  - Output: RGB `float32` array `(orig_H, orig_W, 3)` trong `[0, 1]` sau khi cắt bỏ padding và kẹp miền.
- **Verified Tensor Dimensions (Measured via PyTorch Forward Hooks on 128×128):**
  - `Illumination_Estimator`: `[1, 3, 128, 128] → ([1, 40, 128, 128], [1, 3, 128, 128])`
  - `Denoiser.embedding`: `[1, 3, 128, 128] → [1, 40, 128, 128]`
  - `Denoiser.encoder[0].IGAB`: `[1, 40, 128, 128] → [1, 40, 128, 128]` → Down → `[1, 80, 64, 64]`
  - `Denoiser.encoder[1].IGAB`: `[1, 80, 64, 64] → [1, 80, 64, 64]` → Down → `[1, 160, 32, 32]`
  - `Denoiser.bottleneck (IGAB)`: `[1, 160, 32, 32] → [1, 160, 32, 32]`
  - `Denoiser.decoder[0]` → `[1, 80, 64, 64]`; `Denoiser.decoder[1]` → `[1, 40, 128, 128]`
  - `Denoiser.mapping`: `[1, 40, 128, 128] → [1, 3, 128, 128]` + residual `I_lu`.
- **Verification Procedure:** `tests/test_inference.py` kiểm thử suy luận CPU trên ảnh kích thước lẻ `(37, 53, 3)`, kiểm thử 15 forward hooks, nạp checkpoint & xác minh SHA256.
- **Known Limitations:** Trọng số huấn luyện `V4_best_z.pth` (SHA256 `fdd3c73bca95bd092cb1c9798eae9addf30e26cc6c7bc4774a829fd6224b29fe`) chưa có trong workspace; do đó **V4 trained inference status = BLOCKED (awaiting checkpoint file)**.

---

## 2. SAME V2.1 D04 (`algorithms/same_adapter.py`)

- **Mathematical Formulation (Reference Prototype D04):**
  - Chuyển sang không gian CIE Lab, tách kênh độ sáng $L \in [0, 1]$.
  - Ước lượng gradient Sobel $|G|$ và nhiễu cục bộ $\hat{\sigma}$ để tạo bản đồ độ tin cậy cấu trúc $C_{\text{struct}} \in [0, 1]$.
  - Nhánh CLAHE: `clipLimit=6.0`, `tileGridSize=(8, 8)`.
  - Nhánh chi tiết đa tỷ lệ Gaussian ($\sigma = 1, 3, 9$): $D_{\text{raw}} = (12 D_{\text{fine}} + 6 D_{\text{med}} + 0.5 D_{\text{coarse}}) / 18.5$, nhân cổng $C_{\text{struct}} \odot D_{\text{raw}}$.
  - Trộn song song (`parallel`): $L_{\text{fused}} = (1 - 0.25) L_{\text{clahe}} + 0.25 (L + C_{\text{struct}} \odot D_{\text{raw}})$.
  - Chỉnh Gamma (`0.95`), giới hạn sáng mềm (`knee=0.85`), hòa trộn `alpha=1.0`.
- **Verification Procedure:** `tests/test_algorithms.py` kiểm tra toàn bộ tham số D04, chế độ `parallel` vs `sequential`, `alpha=0.0` trả về ảnh gốc, và sự tồn tại thực của 11 bản đồ trung gian.
- **Known Limitations:** Chưa có tệp mã nguồn SAME gốc của nghiên cứu trong workspace để đối chiếu bit-for-bit. `SameAdapter` đánh dấu rõ `is_authoritative_verified=False` và hỗ trợ nạp trực tiếp mã nguồn gốc qua `authoritative_source_path`.

---

## 3. Competition Metric Evaluator (`core/metrics.py`)

- **Conventions:**
  - OpenCV `COLOR_RGB2LAB`, `L = lab[:, :, 0].astype(float64) / 255.0`.
  - `MLI = mean(L)`, `CI = std(L, ddof=0)`.
  - `Entropy`: Shannon entropy trên histogram 256 mức của `L_u8`.
  - `AG`: sai phân góc trên-trái `dx = L[:-1, 1:] - L[:-1, :-1]`, `dy = L[1:, :-1] - L[:-1, :-1]`, `mean(sqrt((dx^2 + dy^2)/2))`.
  - `PSNR, SSIM, MAE, MSE, Error Map`: chỉ tính khi cung cấp Ground Truth.
  - `Z-Reference`: gắn nhãn rõ là Fixed-Reference Research Score.
- **Numerical Examples Verified in `tests/test_metrics.py`:**
  - Ảnh đồng nhất: `CI = 0.0`, `Entropy = 0.0`, `AG = 0.0`.
  - Hai ảnh giống hệt nhau: `PSNR = inf`, `SSIM = 1.0`, `MSE = 0.0`, `MAE = 0.0`.
  - Phân bố 2 mức đồng xác suất → `Entropy = 1.0 bit`; 256 mức đều → `Entropy = 8.0 bits`.
  - Ma trận chuẩn `[[0, 0.2, 0.4], [0.3, 0.5, 0.7]]` → `AG = sqrt(0.065) = 0.25495097567963926`.
  - Ma trận `[0, 1, 0, 1]` → `MLI = 0.5`, `CI (ddof=0) = 0.5`.
- **Known Limitations:** Đối chiếu trực tiếp với tệp evaluator gốc của cuộc thi đang ở trạng thái **PENDING** do tệp evaluator bên ngoài chưa có trong workspace.
