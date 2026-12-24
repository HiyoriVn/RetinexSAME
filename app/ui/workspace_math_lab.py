"""Workspace 4 — Mathematical Calculation Lab (Phòng thí nghiệm toán học cho buổi bảo vệ).

Provides 18 interactive, editable small-matrix numerical demonstrations that compute
exact intermediate steps and final results mathematically consistent with the application's
actual implementation (`core/metrics.py`, `models/retinexformer_arch.py`, `algorithms/same_adapter.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from core.metrics import compute_ag, compute_ci, compute_entropy_from_u8, compute_mli


def _parse_matrix(text: str) -> np.ndarray:
    rows = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        vals = [float(x) for x in line.replace(",", " ").split()]
        rows.append(vals)
    if not rows:
        raise ValueError("Ma trận rỗng.")
    lengths = {len(r) for r in rows}
    if len(lengths) != 1:
        raise ValueError("Các hàng trong ma trận phải có cùng số cột.")
    return np.array(rows, dtype=np.float64)


def _fmt_mat(mat: np.ndarray, decimals: int = 4) -> str:
    return np.array2string(mat, precision=decimals, suppress_small=True, separator=", ")


@dataclass(frozen=True)
class MathDemoSpec:
    demo_id: str
    title: str
    formula: str
    assumptions: str
    default_input_a: str
    default_input_b: str
    label_a: str
    label_b: str
    compute_fn: Callable[[str, str], str]


def _demo_rgb_to_lum(a: str, b: str) -> str:
    from skimage.color import rgb2lab as skimage_rgb2lab

    rgb = _parse_matrix(a)
    if rgb.shape[1] != 3:
        raise ValueError("Mỗi hàng phải gồm 3 giá trị [R, G, B] trong [0, 255].")
    rgb_f64 = np.clip(rgb / 255.0, 0.0, 1.0).reshape(1, -1, 3)
    lab_sk = skimage_rgb2lab(rgb_f64)
    l_star = lab_sk[0, :, 0]
    l_norm = np.clip(l_star / 100.0, 0.0, 1.0)
    rec709 = (0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]) / 255.0
    lines = ["Bước 1: Chuẩn hóa RGB uint8 về [0, 1]:", _fmt_mat(rgb_f64[0], 4)]
    lines.append("\nBước 2: Chuyển đổi bằng skimage.color.rgb2lab (CIE L* ∈ [0, 100]):")
    lines.append(f"L* (skimage) = {_fmt_mat(l_star, 4)}")
    lines.append(f"L_norm = L* / 100.0 = {_fmt_mat(l_norm, 6)}")
    lines.append("\nĐối chiếu với độ sáng tuyến tính Rec.709 (0.2126R + 0.7152G + 0.0722B)/255:")
    lines.append(f"Y_709  = {_fmt_mat(rec709, 6)}")
    lines.append(
        "\nKết luận: Bộ đánh giá Kaggle gốc dùng skimage.color.rgb2lab trên RGB [0,1], "
        "KHÔNG thay thế bằng OpenCV Lab hay grayscale tuyến tính (đối chiếu tương đương số học với competition_metrics.py chờ nạp gói tài sản)."
    )
    return "\n".join(lines)


def _demo_retinex_formation(a: str, b: str) -> str:
    r = _parse_matrix(a)
    l = _parse_matrix(b)
    if r.shape != l.shape:
        raise ValueError("Ma trận phản xạ R và chiếu sáng L phải cùng kích thước.")
    i_obs = r * l
    r_rec = i_obs / np.maximum(l, 1e-6)
    return (
        f"Bước 1: Phản xạ R (Reflectance):\n{_fmt_mat(r)}\n\n"
        f"Bước 2: Chiếu sáng L (Illumination):\n{_fmt_mat(l)}\n\n"
        f"Bước 3: Tạo ảnh quan sát I = R ⊙ L (nhân từng phần tử):\n{_fmt_mat(i_obs)}\n\n"
        f"Bước 4: Khôi phục lý tưởng R̂ = I / L (với ε=1e-6):\n{_fmt_mat(r_rec)}"
    )


def _demo_orf_illu_mult(a: str, b: str) -> str:
    img = _parse_matrix(a)
    l_bar = _parse_matrix(b)
    if img.shape != l_bar.shape:
        raise ValueError("I và L̄ phải cùng kích thước.")
    prod = img * l_bar
    i_lu = prod + img
    return (
        f"Bước 1: Ảnh thiếu sáng I ∈ [0,1]:\n{_fmt_mat(img)}\n\n"
        f"Bước 2: Bản đồ điều chỉnh L̄ từ Illumination_Estimator:\n{_fmt_mat(l_bar)}\n\n"
        f"Bước 3: I ⊙ L̄:\n{_fmt_mat(prod)}\n\n"
        f"Bước 4: Cộng dư I_lu = I ⊙ L̄ + I (RetinexFormer_Single_Stage line 337):\n{_fmt_mat(i_lu)}"
    )


def _demo_convolution(a: str, b: str) -> str:
    img = _parse_matrix(a)
    ker = _parse_matrix(b)
    kh, kw = ker.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode="reflect")
    out = np.zeros_like(img)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            patch = padded[y : y + kh, x : x + kw]
            out[y, x] = np.sum(patch * ker)
    return (
        f"Bước 1: Ma trận đầu vào (đệm reflect pad=({ph},{pw})):\n{_fmt_mat(padded, 3)}\n\n"
        f"Bước 2: Nhân tích chập K:\n{_fmt_mat(ker, 4)}\n\n"
        f"Bước 3: Kết quả tương quan/tích chập tại từng vị trí (y, x):\n{_fmt_mat(out, 4)}"
    )


def _demo_gaussian(a: str, b: str) -> str:
    img = _parse_matrix(a)
    sigma = float(_parse_matrix(b).ravel()[0])
    coords = np.array([-1.0, 0.0, 1.0])
    xx, yy = np.meshgrid(coords, coords)
    k = np.exp(-(xx**2 + yy**2) / (2.0 * max(sigma, 1e-4) ** 2))
    k /= k.sum()
    padded = np.pad(img, ((1, 1), (1, 1)), mode="reflect")
    out = np.zeros_like(img)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            out[y, x] = np.sum(padded[y : y + 3, x : x + 3] * k)
    return (
        f"Bước 1: Tạo hạt nhân Gaussian 3×3 với σ = {sigma:.3f} (chuẩn hóa tổng = 1):\n{_fmt_mat(k, 5)}\n\n"
        f"Bước 2: Lọc ảnh (biên reflect):\n{_fmt_mat(out, 5)}\n\n"
        f"Bước 3: Phần dư chi tiết (Input - Gaussian):\n{_fmt_mat(img - out, 5)}"
    )


def _demo_sobel(a: str, b: str) -> str:
    img = _parse_matrix(a)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    padded = np.pad(img, ((1, 1), (1, 1)), mode="reflect")
    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            patch = padded[y : y + 3, x : x + 3]
            gx[y, x] = np.sum(patch * kx)
            gy[y, x] = np.sum(patch * ky)
    mag = np.sqrt(gx**2 + gy**2)
    return (
        f"Bước 1: Đạo hàm theo X (Sobel Gx, biên reflect):\n{_fmt_mat(gx, 4)}\n\n"
        f"Bước 2: Đạo hàm theo Y (Sobel Gy, biên reflect):\n{_fmt_mat(gy, 4)}\n\n"
        f"Bước 3: Độ lớn Gradient |G| = sqrt(Gx² + Gy²):\n{_fmt_mat(mag, 4)}"
    )


def _demo_ag(a: str, b: str) -> str:
    l = _parse_matrix(a)
    dx = l[:-1, 1:] - l[:-1, :-1]
    dy = l[1:, :-1] - l[:-1, :-1]
    g = np.sqrt(0.5 * (dx**2 + dy**2))
    ag = compute_ag(l)
    return (
        f"Bước 1: Sai phân ngang góc trên-trái dx = L[:-1, 1:] - L[:-1, :-1]:\n{_fmt_mat(dx, 5)}\n\n"
        f"Bước 2: Sai phân dọc góc trên-trái dy = L[1:, :-1] - L[:-1, :-1]:\n{_fmt_mat(dy, 5)}\n\n"
        f"Bước 3: Độ lớn tại từng điểm sqrt((dx² + dy²) / 2):\n{_fmt_mat(g, 5)}\n\n"
        f"Kết quả cuối: AG = mean(g) = {ag:.6f}"
    )


def _demo_mli(a: str, b: str) -> str:
    l = _parse_matrix(a)
    s = float(np.sum(l))
    n = l.size
    mli = compute_mli(l)
    return (
        f"Bước 1: Số phần tử N = {n}, Tổng ∑ L(i,j) = {s:.6f}\n"
        f"Bước 2: MLI = (1/N) ∑ L(i,j) = {s:.6f} / {n} = {mli:.6f}"
    )


def _demo_ci(a: str, b: str) -> str:
    l = _parse_matrix(a)
    mu = float(np.mean(l))
    sq = (l - mu) ** 2
    var_pop = float(np.mean(sq))
    ci = compute_ci(l)
    return (
        f"Bước 1: Trung bình μ = {mu:.6f}\n"
        f"Bước 2: Bình phương độ lệch (L - μ)²:\n{_fmt_mat(sq, 6)}\n\n"
        f"Bước 3: Phương sai tổng thể (chia N, ddof=0): σ² = {var_pop:.6f}\n"
        f"Kết quả cuối: CI = √σ² = {ci:.6f}"
    )


def _demo_entropy(a: str, b: str) -> str:
    mat = _parse_matrix(a)
    u8 = np.clip(np.rint(mat), 0, 255).astype(np.uint8)
    vals, counts = np.unique(u8, return_counts=True)
    total = u8.size
    probs = counts / total
    terms = -probs * np.log2(probs)
    h = compute_entropy_from_u8(u8)
    rows = [
        f"  Mức xám {int(v):3d}: count={int(c):2d}, p={p:.5f}, -p·log2(p)={t:.6f}"
        for v, c, p, t in zip(vals, counts, probs, terms)
    ]
    return (
        f"Tổng số điểm ảnh N = {total}\n"
        + "\n".join(rows)
        + f"\n\nKết quả cuối: Entropy H = ∑ -p_k log2(p_k) = {h:.6f} bits"
    )


def _demo_psnr(a: str, b: str) -> str:
    p = _parse_matrix(a)
    g = _parse_matrix(b)
    if p.shape != g.shape:
        raise ValueError("Ảnh dự đoán và Ground Truth phải cùng kích thước.")
    diff = p - g
    mse = float(np.mean(diff**2))
    psnr = float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)
    return (
        f"Bước 1: Sai số (Pred - GT):\n{_fmt_mat(diff, 5)}\n\n"
        f"Bước 2: MSE = mean((Pred - GT)²) = {mse:.8f}\n"
        f"Bước 3: PSNR = 10·log10(MAX² / MSE) với MAX=1.0 -> {psnr:.4f} dB"
    )


def _demo_ssim(a: str, b: str) -> str:
    x = _parse_matrix(a)
    y = _parse_matrix(b)
    if x.shape != y.shape:
        raise ValueError("X và Y phải cùng kích thước.")
    c1, c2 = (0.01 * 1.0) ** 2, (0.03 * 1.0) ** 2
    mx, my = float(np.mean(x)), float(np.mean(y))
    vx, vy = float(np.var(x, ddof=0)), float(np.var(y, ddof=0))
    cov = float(np.mean((x - mx) * (y - my)))
    num = (2 * mx * my + c1) * (2 * cov + c2)
    den = (mx**2 + my**2 + c1) * (vx + vy + c2)
    ssim = num / den
    return (
        f"Hằng số chuẩn (L=1.0): C1 = {c1:.6f}, C2 = {c2:.6f}\n"
        f"μx = {mx:.6f}, μy = {my:.6f}\n"
        f"σx² = {vx:.6f}, σy² = {vy:.6f}, σxy = {cov:.6f}\n"
        f"Tử số = (2μxμy + C1)(2σxy + C2) = {num:.8f}\n"
        f"Mẫu số = (μx² + μy² + C1)(σx² + σy² + C2) = {den:.8f}\n"
        f"Kết quả cuối (cửa sổ toàn khối): SSIM = {ssim:.6f}"
    )


def _demo_hist_eq(a: str, b: str) -> str:
    mat = np.clip(np.rint(_parse_matrix(a)), 0, 7).astype(np.int32)
    levels = 8
    hist = np.bincount(mat.ravel(), minlength=levels)
    cdf = np.cumsum(hist)
    cdf_min = cdf[cdf > 0][0]
    n = mat.size
    lut = np.rint(((cdf - cdf_min) / max(1, n - cdf_min)) * (levels - 1)).astype(np.int32)
    lut = np.clip(lut, 0, levels - 1)
    out = lut[mat]
    return (
        f"Ảnh lượng tử hóa 3-bit (L=8, mức 0..7):\n{mat}\n\n"
        f"Histogram h(k): {hist.tolist()}\n"
        f"CDF tích lũy:   {cdf.tolist()} (cdf_min={cdf_min}, N={n})\n"
        f"Bảng ánh xạ LUT: {lut.tolist()}\n\n"
        f"Ảnh sau cân bằng Histogram:\n{out}"
    )


def _demo_clahe(a: str, b: str) -> str:
    hist = _parse_matrix(a).ravel()
    clip = float(_parse_matrix(b).ravel()[0])
    excess = np.maximum(hist - clip, 0.0)
    total_excess = float(np.sum(excess))
    clipped = np.minimum(hist, clip)
    redist = clipped + total_excess / len(hist)
    cdf = np.cumsum(redist) / max(1e-9, np.sum(redist))
    return (
        f"Histogram ô cục bộ ban đầu: {hist.tolist()}\n"
        f"Ngưỡng cắt Clip Limit = {clip:.2f}\n"
        f"Phần vượt ngưỡng mỗi bin:   {excess.tolist()} (Tổng excess = {total_excess:.2f})\n"
        f"Sau cắt & phân phối đều (+{total_excess / len(hist):.3f}/bin):\n{_fmt_mat(redist, 3)}\n\n"
        f"CDF chuẩn hóa sau CLAHE:\n{_fmt_mat(cdf, 4)}"
    )


def _demo_multiscale_detail(a: str, b: str) -> str:
    l = _parse_matrix(a).astype(np.float32)
    gains = _parse_matrix(b).ravel()
    if len(gains) != 3:
        raise ValueError("Nhập đúng 3 hệ số [gain_fine, gain_medium, gain_coarse].")
    g1 = cv2.GaussianBlur(l, (3, 3), sigmaX=0.8, borderType=cv2.BORDER_REFLECT)
    g2 = cv2.GaussianBlur(l, (3, 3), sigmaX=1.6, borderType=cv2.BORDER_REFLECT)
    g3 = cv2.GaussianBlur(l, (3, 3), sigmaX=3.2, borderType=cv2.BORDER_REFLECT)
    d_fine, d_med, d_coarse = l - g1, g1 - g2, g2 - g3
    norm = max(1.0, float(np.sum(np.abs(gains))))
    raw = (gains[0] * d_fine + gains[1] * d_med + gains[2] * d_coarse) / norm
    return (
        f"D_fine   = L - G(σ=0.8):\n{_fmt_mat(d_fine, 4)}\n\n"
        f"D_medium = G(σ=0.8) - G(σ=1.6):\n{_fmt_mat(d_med, 4)}\n\n"
        f"D_coarse = G(σ=1.6) - G(σ=3.2):\n{_fmt_mat(d_coarse, 4)}\n\n"
        f"Tổng hợp chuẩn hóa với gains={gains.tolist()} (norm={norm:.2f}):\n{_fmt_mat(raw, 4)}"
    )


def _demo_adaptive_fusion(a: str, b: str) -> str:
    l_clahe = _parse_matrix(a)
    l_detail = _parse_matrix(b)
    if l_clahe.shape != l_detail.shape:
        raise ValueError("L_clahe và L_detail phải cùng kích thước.")
    detail_mix = 0.25
    l_par = (1.0 - detail_mix) * l_clahe + detail_mix * l_detail
    return (
        f"Tham số SAME D04: detail_mix = {detail_mix} (Parallel Fusion)\n\n"
        f"Nhánh L_clahe:\n{_fmt_mat(l_clahe, 4)}\n\n"
        f"Nhánh L_detail:\n{_fmt_mat(l_detail, 4)}\n\n"
        f"Kết quả trộn song song L_fused = 0.75·L_clahe + 0.25·L_detail:\n{_fmt_mat(l_par, 4)}"
    )


def _demo_soft_limit(a: str, b: str) -> str:
    l = _parse_matrix(a)
    knee = float(_parse_matrix(b).ravel()[0])
    out = np.maximum(l, 0.0)
    mask = out > knee
    span = 1.0 - knee
    out[mask] = knee + span * np.tanh((out[mask] - knee) / (span + 1e-6))
    hard_clip = np.clip(l, 0.0, 1.0)
    return (
        f"Đầu vào L (có điểm vượt ngưỡng knee={knee:.2f}):\n{_fmt_mat(l, 4)}\n\n"
        f"Cắt cứng Hard Clip [0, 1] (mất chi tiết vùng sáng):\n{_fmt_mat(hard_clip, 4)}\n\n"
        f"Giới hạn mềm Soft Limit (knee + (1-knee)·tanh((L-knee)/(1-knee))):\n{_fmt_mat(out, 4)}"
    )


def _demo_z_score(a: str, b: str) -> str:
    vals = _parse_matrix(a).ravel()
    stats = _parse_matrix(b)
    if len(vals) != 4 or stats.shape != (4, 2):
        raise ValueError("Đầu vào A: 4 giá trị [MLI, CI, Entropy, AG]; Đầu vào B: 4 hàng [mean, std].")
    names = ["MLI", "CI", "Entropy", "AG"]
    zs = []
    lines = ["Tính từng thành phần z_i = (x_i - μ_i) / σ_i:"]
    for name, x, (mu, sd) in zip(names, vals, stats):
        z = (x - mu) / sd
        zs.append(z)
        lines.append(f"  z_{name:<7s} = ({x:.6f} - {mu:.6f}) / {sd:.6f} = {z:+.6f}")
    lines.append(f"\nTổng Z-Reference (trọng số 1.0) = {sum(zs):+.6f}")
    lines.append(f"Trung bình Z-Reference (trọng số 0.25) = {sum(zs)/4.0:+.6f}")
    return "\n".join(lines)


MATH_DEMOS: List[MathDemoSpec] = [
    MathDemoSpec("rgb_lum", "1. Chuyển đổi RGB → Lab Luminance (skimage)", "L_norm = skimage.color.rgb2lab(RGB_norm)[:, :, 0] / 100.0", "Bộ chấm Kaggle gốc dùng skimage.color.rgb2lab trên RGB chuẩn hóa [0,1] (CIE L*∈[0,100]); không thay bằng OpenCV Lab.", "20 30 40\n128 128 128\n220 180 60", "0", "Ma trận điểm ảnh RGB (mỗi hàng: R G B ∈ [0..255]):", "(Không dùng)", _demo_rgb_to_lum),
    MathDemoSpec("retinex", "2. Mô hình tạo ảnh Retinex (I = R ⊙ L)", "I(x, y) = R(x, y) ⊙ L(x, y)", "Giả sử nguồn sáng L biến thiên chậm và phản xạ R ∈ [0,1] là thuộc tính nội tại của vật thể.", "0.80 0.60 0.40\n0.50 0.90 0.70\n0.30 0.60 0.85", "0.20 0.22 0.25\n0.18 0.20 0.24\n0.15 0.19 0.22", "Phản xạ R (3×3):", "Chiếu sáng L (3×3):", _demo_retinex_formation),
    MathDemoSpec("orf_mult", "3. Nhân chiếu sáng dư ORF (Retinexformer)", "I_lu = I ⊙ L̄ + I", "Khớp dòng 337 models/retinexformer_arch.py (RetinexFormer_Single_Stage).", "0.10 0.15 0.20\n0.12 0.18 0.25\n0.08 0.14 0.22", "1.50 1.40 1.20\n1.60 1.30 1.10\n1.80 1.50 1.20", "Ảnh thiếu sáng I (3×3):", "Bản đồ L̄ từ Estimator (3×3):", _demo_orf_illu_mult),
    MathDemoSpec("conv", "4. Tích chập 2D (Convolution 3×3)", "(I * K)(y,x) = ∑∑ I_pad(y+u, x+v) · K(u, v)", "Xử lý biên bằng reflect padding để giữ nguyên kích thước không gian.", "0.10 0.20 0.30\n0.20 0.80 0.30\n0.10 0.20 0.30", "0 -1 0\n-1 5 -1\n0 -1 0", "Ảnh đầu vào (3×3):", "Hạt nhân K (3×3, ví dụ lọc sắc nét):", _demo_convolution),
    MathDemoSpec("gauss", "5. Lọc Gaussian 3×3", "G(u,v) = (1/Z) exp(-(u²+v²)/(2σ²))", "Hạt nhân đối xứng 3×3 chuẩn hóa tổng = 1, biên reflect.", "0.10 0.12 0.10\n0.12 0.90 0.12\n0.10 0.12 0.10", "1.0", "Ảnh đầu vào (3×3):", "Độ lệch chuẩn σ:", _demo_gaussian),
    MathDemoSpec("sobel", "6. Gradient Sobel (Gx, Gy, |G|)", "|G| = √(Gx² + Gy²)", "Sử dụng mặt nạ Sobel chuẩn 3×3, đệm biên reflect.", "0.10 0.10 0.80\n0.10 0.10 0.80\n0.10 0.10 0.80", "0", "Ảnh độ sáng L (3×3):", "(Không dùng)", _demo_sobel),
    MathDemoSpec("ag", "7. Average Gradient (AG)", "dx = L[:-1,1:]-L[:-1,:-1], dy = L[1:,:-1]-L[:-1,:-1], AG = mean(√((dx²+dy²)/2))", "Sai phân góc trên-trái (H-1)×(W-1), khớp chính xác core/metrics.py.", "0.00 0.20 0.40\n0.30 0.50 0.70\n0.60 0.80 1.00", "0", "Ma trận độ sáng L ∈ [0,1]:", "(Không dùng)", _demo_ag),
    MathDemoSpec("mli", "8. Mean Luminance Index (MLI)", "MLI = (1 / HW) ∑ L(y, x)", "L là kênh Lab L chuẩn hóa [0,1].", "0.40 0.50 0.60\n0.45 0.55 0.65\n0.50 0.60 0.70", "0", "Ma trận độ sáng L ∈ [0,1]:", "(Không dùng)", _demo_mli),
    MathDemoSpec("ci", "9. Contrast Index (CI)", "CI = √( (1/HW) ∑ (L(y,x) - μ)² )   [ddof = 0]", "Dùng độ lệch chuẩn tổng thể (chia N, ddof=0) theo bộ đánh giá cuộc thi.", "0.00 1.00 0.00\n1.00 0.00 1.00", "0", "Ma trận độ sáng L ∈ [0,1]:", "(Không dùng)", _demo_ci),
    MathDemoSpec("entropy", "10. Entropy Shannon (bits)", "H = - ∑_{p_k > 0} p_k · log2(p_k)", "Tính trên lược đồ xám 256 mức của kênh L_u8 ∈ [0..255].", "10 10 200 200\n10 10 200 200", "0", "Ma trận mức xám uint8 [0..255]:", "(Không dùng)", _demo_entropy),
    MathDemoSpec("psnr", "11. PSNR (dB)", "PSNR = 10 · log10(1.0 / MSE)", "Chỉ tính khi có Ground Truth; ảnh đồng nhất cho PSNR = ∞.", "0.50 0.60 0.70\n0.40 0.50 0.60", "0.52 0.58 0.71\n0.39 0.50 0.62", "Ảnh dự đoán Pred ∈ [0,1]:", "Ảnh Ground Truth GT ∈ [0,1]:", _demo_psnr),
    MathDemoSpec("ssim", "12. SSIM (Structural Similarity)", "SSIM(x,y) = (2μxμy+C1)(2σxy+C2) / ((μx²+μy²+C1)(σx²+σy²+C2))", "Ví dụ giáo dục trên 1 cửa sổ phẳng (C1=0.01², C2=0.03²).", "0.20 0.40 0.60\n0.30 0.50 0.70\n0.40 0.60 0.80", "0.22 0.41 0.59\n0.31 0.49 0.71\n0.40 0.62 0.79", "Cửa sổ X ∈ [0,1]:", "Cửa sổ Y ∈ [0,1]:", _demo_ssim),
    MathDemoSpec("hist_eq", "13. Cân bằng lược đồ xám (HistEq)", "s_k = round(((CDF(k) - CDF_min) / (N - CDF_min)) · (L - 1))", "Minh họa 3-bit (L=8 mức từ 0..7) để dễ kiểm chứng bằng tay khi bảo vệ.", "1 1 2 2\n1 2 2 3\n2 2 3 3\n2 3 3 4", "0", "Ma trận ảnh 3-bit (giá trị 0..7):", "(Không dùng)", _demo_hist_eq),
    MathDemoSpec("clahe", "14. CLAHE (Cắt đỉnh & phân phối lại)", "h'_k = min(h_k, clip) + (∑ max(h_j - clip, 0)) / K", "Cắt đỉnh histogram cục bộ tại ngưỡng clip và chia đều phần dư cho tất cả các bin.", "2 18 4 3 1 2 1 1", "6", "Histogram 8 bin của 1 tile cục bộ:", "Ngưỡng Clip Limit:", _demo_clahe),
    MathDemoSpec("ms_detail", "15. Tách chi tiết đa tỷ lệ (SAME)", "D_fine=L-G1, D_med=G1-G2, D_coarse=G2-G3", "Khớp SAME D04 với gains=(12, 6, 0.5) và chuẩn hóa tổng trọng số.", "0.20 0.25 0.20\n0.25 0.85 0.25\n0.20 0.25 0.20", "12.0 6.0 0.5", "Độ sáng L (3×3):", "Hệ số [gain_fine, gain_medium, gain_coarse]:", _demo_multiscale_detail),
    MathDemoSpec("fusion", "16. Trộn chi tiết thích nghi (Parallel)", "L_fused = (1 - detail_mix)·L_clahe + detail_mix·L_detail", "Chế độ trộn song song của SAME V2.1 D04 (detail_mix = 0.25).", "0.55 0.60 0.58\n0.62 0.78 0.64\n0.50 0.56 0.54", "0.52 0.65 0.55\n0.60 0.92 0.68\n0.48 0.58 0.52", "Nhánh L_clahe (3×3):", "Nhánh L_detail (3×3):", _demo_adaptive_fusion),
    MathDemoSpec("soft_limit", "17. Giới hạn sáng mềm (Soft Limiting)", "L_out = knee + (1 - knee)·tanh((L - knee) / (1 - knee))  khi L > knee", "Nén mượt vùng quá sáng trên ngưỡng knee=0.85 thay vì cắt cứng gây bệt sáng.", "0.40 0.70 0.85\n0.90 1.05 1.25", "0.85", "Độ sáng sau tăng cường (có giá trị > 0.85):", "Ngưỡng knee:", _demo_soft_limit),
    MathDemoSpec("zscore", "18. Tính điểm Z-Score / Z-Reference", "z_m = (v_m - μ_m) / σ_m;  Z = ∑ w_m · z_m", "Ví dụ sử dụng bộ số liệu tham chiếu lịch sử V4 + SAME D04 (val=69).", "0.546478 0.266815 7.678695 0.085866", "0.45 0.12\n0.20 0.06\n7.00 0.50\n0.05 0.02", "4 chỉ số [MLI, CI, Entropy, AG]:", "4 hàng [mean, std] tham chiếu:", _demo_z_score),
]


class MathLabWorkspace(QWidget):
    """Interactive numerical calculation lab for oral defense verification."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._current: MathDemoSpec = MATH_DEMOS[0]
        self._build_ui()
        self.demo_list.setCurrentRow(0)

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter)

        self.demo_list = QListWidget()
        self.demo_list.setMinimumWidth(280)
        self.demo_list.setMaximumWidth(340)
        for d in MATH_DEMOS:
            self.demo_list.addItem(d.title)
        self.demo_list.currentRowChanged.connect(self._on_demo_selected)
        splitter.addWidget(self.demo_list)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(4, 0, 0, 0)
        rl.setSpacing(6)

        self.lbl_title = QLabel("")
        self.lbl_title.setStyleSheet("font-size: 15px; font-weight: 700; color: #93c5fd;")
        rl.addWidget(self.lbl_title)

        self.lbl_formula = QLabel("")
        self.lbl_formula.setObjectName("InfoBanner")
        self.lbl_formula.setWordWrap(True)
        rl.addWidget(self.lbl_formula)

        self.lbl_assumptions = QLabel("")
        self.lbl_assumptions.setStyleSheet("color: #94a3b8; font-size: 12px;")
        self.lbl_assumptions.setWordWrap(True)
        rl.addWidget(self.lbl_assumptions)

        inputs_row = QHBoxLayout()
        col_a = QVBoxLayout()
        self.lbl_a = QLabel("Đầu vào A:")
        self.edit_a = QPlainTextEdit()
        self.edit_a.setMaximumHeight(110)
        self.edit_a.setStyleSheet("font-family: Consolas, monospace;")
        col_a.addWidget(self.lbl_a)
        col_a.addWidget(self.edit_a)

        col_b = QVBoxLayout()
        self.lbl_b = QLabel("Đầu vào B:")
        self.edit_b = QPlainTextEdit()
        self.edit_b.setMaximumHeight(110)
        self.edit_b.setStyleSheet("font-family: Consolas, monospace;")
        col_b.addWidget(self.lbl_b)
        col_b.addWidget(self.edit_b)

        inputs_row.addLayout(col_a, 1)
        inputs_row.addLayout(col_b, 1)
        rl.addLayout(inputs_row)

        btn_row = QHBoxLayout()
        self.btn_calc = QPushButton("Tính toán từng bước")
        self.btn_calc.setObjectName("PrimaryButton")
        self.btn_calc.clicked.connect(self._recalculate)
        self.btn_reset = QPushButton("Đặt lại ví dụ mặc định")
        self.btn_reset.clicked.connect(self._reset_example)
        btn_row.addWidget(self.btn_calc)
        btn_row.addWidget(self.btn_reset)
        btn_row.addStretch(1)
        rl.addLayout(btn_row)

        self.output_view = QTextBrowser()
        self.output_view.setStyleSheet("font-family: Consolas, 'DejaVu Sans Mono', monospace; font-size: 12px;")
        rl.addWidget(self.output_view, 1)

        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

    def _on_demo_selected(self, row: int) -> None:
        if row < 0 or row >= len(MATH_DEMOS):
            return
        self._current = MATH_DEMOS[row]
        self.lbl_title.setText(self._current.title)
        self.lbl_formula.setText(f"Công thức:  {self._current.formula}")
        self.lbl_assumptions.setText(f"Giả định & xử lý biên: {self._current.assumptions}")
        self.lbl_a.setText(self._current.label_a)
        self.lbl_b.setText(self._current.label_b)
        self.edit_a.setPlainText(self._current.default_input_a)
        self.edit_b.setPlainText(self._current.default_input_b)
        self._recalculate()

    def _reset_example(self) -> None:
        self.edit_a.setPlainText(self._current.default_input_a)
        self.edit_b.setPlainText(self._current.default_input_b)
        self._recalculate()

    def _recalculate(self) -> None:
        try:
            text = self._current.compute_fn(self.edit_a.toPlainText(), self.edit_b.toPlainText())
            self.output_view.setPlainText(text)
        except Exception as exc:
            self.output_view.setPlainText(f"Lỗi dữ liệu đầu vào: {exc}")
