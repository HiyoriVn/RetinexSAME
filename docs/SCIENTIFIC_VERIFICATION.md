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

## 2. SAME V2.1 D04 vs. SAME Reference Prototype (`algorithms/same_adapter.py`)

- **Strict Architectural Separation:**
  - `AuthoritativeSameD04` (`algorithm_id="same_d04"`): Binds **exclusively** to the authoritative research files (`same_enhancement.py` / `same_v21.py`) imported from the Kaggle deployment bundle into `algorithms/authoritative/`. Never silently falls back to the prototype; raises `FileNotFoundError` when absent.
  - `SameReferencePrototype` (`algorithm_id="same_reference_prototype"`): Standalone non-authoritative prototype simulating D04 parameters (`clip=6, gains=(12,6,0.5), detail_mix=0.25, gamma=0.95, parallel, alpha=1.0`), explicitly tagged `is_authoritative_verified=False`.
- **Verification Procedure:** `tests/test_algorithms.py` verifies both strict failure of `AuthoritativeSameD04` without supplied source, dynamic binding when `same_v21.py` is supplied, and parameter handling of `SameReferencePrototype`.
- **Known Limitations:** Authoritative SAME D04 numerical verification is **BLOCKED** until `same_enhancement.py`, `same_v21.py`, and reference inference outputs are imported from the Kaggle ZIP bundle.

---

## 3. Competition Metric Evaluator (`core/metrics.py`)

- **Conventions (Aligned with Kaggle Evaluator Specification; Parity NOT Yet Claimed):**
  - Uses `skimage.color.rgb2lab` on RGB float64 images normalized to `[0.0, 1.0]` (NOT OpenCV Lab):
    - `L_norm = np.clip(rgb2lab(rgb_f64)[:, :, 0] / 100.0, 0.0, 1.0)`
    - `L_u8 = np.rint(L_norm * 255.0).astype(np.uint8)` for 256-bin histogram entropy.
  - `MLI = mean(L_norm)`, `CI = std(L_norm, ddof=0)`.
  - `Entropy`: Shannon entropy (bits) on 256-bin histogram of `L_u8`.
  - `AG`: shared upper-left finite differences `dx = L[:-1, 1:] - L[:-1, :-1]`, `dy = L[1:, :-1] - L[:-1, :-1]`, `mean(sqrt((dx^2 + dy^2)/2))`.
  - `PSNR, SSIM, MAE, MSE, Error Map`: computed ONLY when Ground Truth is supplied.
  - `Z-Reference`: explicitly labelled as Fixed-Reference Research Score; `MetricReport.evaluator_parity_verified = False`.
- **Numerical Examples Verified in `tests/test_metrics.py`:**
  - Constant image: `CI = 0.0`, `Entropy = 0.0`, `AG = 0.0`.
  - Identical images: `PSNR = inf`, `SSIM = 1.0`, `MSE = 0.0`, `MAE = 0.0`.
  - Known entropy: 2 equiprobable levels → `1.0 bit`; 256 uniform levels → `8.0 bits`.
  - Known AG matrix `[[0, 0.2, 0.4], [0.3, 0.5, 0.7]]` → `sqrt(0.065) = 0.25495097567963926`.
  - Direct verification against `skimage.color.rgb2lab(rgb_f64)[:, :, 0] / 100.0`.
- **Known Limitations:** Numerical equivalence with the authoritative Kaggle evaluator is **NOT claimed** until `competition_metrics.py` is imported via the Kaggle deployment bundle and verified by `core/bundle_regression.py`.
