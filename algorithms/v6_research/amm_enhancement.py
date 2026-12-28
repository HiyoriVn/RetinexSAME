import numpy as np
import cv2
from skimage.color import rgb2lab, lab2rgb

XYZ_TO_RGB = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.969266, 1.8760108, 0.041556], [0.0556434, -0.2040259, 1.0572252]])
WHITE_D65 = np.array([0.95047, 1.0, 1.08883])

def local_std(image, sigma=3.0):
    """
    Tính độ lệch chuẩn cục bộ bằng Gaussian.
    """

    mean = cv2.GaussianBlur(
        image, (0, 0), sigma
    )

    mean_square = cv2.GaussianBlur(
        image ** 2, (0, 0), sigma
    )

    variance = np.maximum(
        mean_square - mean ** 2, 0
    )

    return np.sqrt(variance)


def extract_multiscale_details(
    L,
    sigmas=(0.8, 2.0, 5.0)
):

    G1 = cv2.GaussianBlur(
        L, (0, 0), sigmas[0]
    )

    G2 = cv2.GaussianBlur(
        L, (0, 0), sigmas[1]
    )

    G3 = cv2.GaussianBlur(
        L, (0, 0), sigmas[2]
    )

    D1 = L - G1
    D2 = G1 - G2
    D3 = G2 - G3

    return D1, D2, D3


def multiscale_detail_enhancement(
    image,
    weights=(0.5, 1.0, 0.5),
    sigmas=(0.8, 2.0, 5.0),
    return_maps=False
):

    # RGB -> CIELAB

    rgb = image.astype(np.float64) / 255.0
    lab = rgb2lab(rgb)

    L = lab[:, :, 0] / 100.0

    # Phân tách chi tiết đa tỷ lệ

    D1, D2, D3 = extract_multiscale_details(
        L, sigmas
    )

    w1, w2, w3 = weights

    # Tổng hợp chi tiết

    detail = (
        w1 * D1 +
        w2 * D2 +
        w3 * D3
    )

    # Bảo vệ vùng gần bão hòa sáng/tối

    exposure_mask = np.clip(
        np.minimum(L, 1.0 - L) / 0.15,
        0, 1
    )

    L_out = np.clip(
        L + exposure_mask * detail,
        0, 1
    )

    # Khôi phục ảnh màu

    lab_out = lab.copy()
    lab_out[:, :, 0] = L_out * 100.0

    output = lab2rgb(lab_out)

    output = np.rint(
        np.clip(output, 0, 1) * 255
    ).astype(np.uint8)

    if return_maps:

        return output, {
            "L": L,
            "D1": D1,
            "D2": D2,
            "D3": D3,
            "Detail": detail,
            "Exposure": exposure_mask,
            "L_output": L_out
        }

    return output


def soft_threshold(detail, threshold):

    return np.sign(detail) * np.maximum(
        np.abs(detail) - threshold,
        0
    )


def estimate_structure_and_noise(L, D1):

    # 1. Làm mượt nhẹ trước khi tính gradient

    smooth = cv2.GaussianBlur(
        L, (0, 0), 1.2
    )

    gx = cv2.Sobel(
        smooth, cv2.CV_64F,
        1, 0, ksize=3, scale=1/8
    )

    gy = cv2.Sobel(
        smooth, cv2.CV_64F,
        0, 1, ksize=3, scale=1/8
    )

    gradient = np.sqrt(gx**2 + gy**2)

    # 2. Xác định các vùng tương đối phẳng

    flat_threshold = np.percentile(
        gradient, 30
    )

    flat_mask = gradient <= flat_threshold

    flat_details = D1[flat_mask]

    # 3. Ước lượng mức nhiễu cao tần bằng MAD

    center = np.median(flat_details)

    noise_sigma = 1.4826 * np.median(
        np.abs(flat_details - center)
    )

    noise_sigma = max(
        float(noise_sigma), 1e-6
    )

    return gradient, noise_sigma, flat_mask


def noise_aware_multiscale(
    image,
    weights=(1.0, 1.5, 1.0),
    sigmas=(0.8, 2.0, 5.0),
    noise_strength=1.0,
    edge_tau=0.015,
    min_gain=0.25,
    return_maps=False
):

    # RGB -> CIELAB

    rgb = image.astype(np.float64) / 255.0

    lab = rgb2lab(rgb)

    L = lab[:, :, 0] / 100.0

    # Phân tách chi tiết đa tỷ lệ

    D1, D2, D3 = extract_multiscale_details(
        L, sigmas
    )

    # Ước lượng cấu trúc và nhiễu

    gradient, noise_sigma, flat_mask = (
        estimate_structure_and_noise(L, D1)
    )

    # Bản đồ độ tin cậy của cấu trúc

    confidence = gradient / (
        gradient + edge_tau + 1e-8
    )

    confidence = cv2.GaussianBlur(
        confidence, (0, 0), 1.0
    )

    # Ngưỡng thích ứng:
    # Vùng ít cấu trúc có ngưỡng cao hơn

    threshold = (
        noise_strength *
        noise_sigma *
        (1.0 - 0.8 * confidence)
    )

    # Giảm tác động của ngưỡng ở tỷ lệ lớn

    D1_clean = soft_threshold(
        D1, threshold
    )

    D2_clean = soft_threshold(
        D2, 0.4 * threshold
    )

    D3_clean = soft_threshold(
        D3, 0.15 * threshold
    )

    # Trọng số theo độ tin cậy

    W_fine = (
        min_gain +
        (1 - min_gain) * confidence
    )

    W_medium = 0.5 + 0.5 * confidence

    W_coarse = 0.8 + 0.2 * confidence

    w1, w2, w3 = weights

    detail = (
        w1 * W_fine * D1_clean +
        w2 * W_medium * D2_clean +
        w3 * W_coarse * D3_clean
    )

    # Bảo vệ vùng gần bão hòa

    exposure_mask = np.clip(
        np.minimum(L, 1.0 - L) / 0.15,
        0, 1
    )

    L_out = np.clip(
        L + exposure_mask * detail,
        0, 1
    )

    # Khôi phục ảnh RGB

    lab_out = lab.copy()

    lab_out[:, :, 0] = L_out * 100.0

    output = lab2rgb(lab_out)

    output = np.rint(
        np.clip(output, 0, 1) * 255
    ).astype(np.uint8)

    if return_maps:

        return output, {
            "Gradient": gradient,
            "Confidence": confidence,
            "Flat_mask": flat_mask,
            "Noise_sigma": noise_sigma,
            "Threshold": threshold,
            "D1_original": D1,
            "D1_clean": D1_clean,
            "Detail": detail,
            "L_output": L_out
        }

    return output


def lab_to_linear_rgb(lab):

    L, a, b = np.moveaxis(lab, -1, 0)

    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0

    f = np.stack([fx, fy, fz], axis=-1)

    delta = 6.0 / 29.0

    xyz = np.where(
        f > delta,
        f ** 3,
        3 * delta ** 2 * (f - 4.0 / 29.0)
    )

    xyz = xyz * WHITE_D65

    return xyz @ XYZ_TO_RGB.T


def in_rgb_gamut(rgb, tolerance=1e-5):

    return np.all(
        (rgb >= -tolerance) &
        (rgb <= 1.0 + tolerance),
        axis=-1
    )


def gamut_safe_lab2rgb(
    lab,
    iterations=12,
    return_info=False
):

    lab = lab.copy()

    lab[..., 0] = np.clip(
        lab[..., 0], 0, 100
    )

    linear = lab_to_linear_rgb(lab)

    invalid = ~in_rgb_gamut(linear)

    k_map = np.ones(lab.shape[:2])

    if invalid.any():

        pixels = lab[invalid].copy()

        low = np.zeros(len(pixels))
        high = np.ones(len(pixels))

        for _ in range(iterations):

            mid = (low + high) / 2

            candidate = pixels.copy()

            candidate[:, 1:] *= mid[:, None]

            valid = in_rgb_gamut(
                lab_to_linear_rgb(candidate)
            )

            low = np.where(valid, mid, low)
            high = np.where(valid, high, mid)

        pixels[:, 1:] *= low[:, None]

        lab[invalid] = pixels

        k_map[invalid] = low

    linear = lab_to_linear_rgb(lab)

    linear = np.clip(linear, 0, 1)

    rgb = np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * linear ** (1 / 2.4) - 0.055
    )

    output = np.rint(
        np.clip(rgb, 0, 1) * 255
    ).astype(np.uint8)

    if return_info:

        return output, {
            "Out_of_gamut_percent":
                float(invalid.mean() * 100),

            "Mean_chroma_scale":
                float(k_map.mean()),

            "Chroma_scale_map": k_map
        }

    return output


def amm_enhancement(
    image,
    alpha=0.5,
    clip_limit=3.0,
    weights=(1.0, 1.5, 1.0),
    noise_strength=1.0,
    min_gain=0.25,
    edge_tau=0.015,
    gamma=1.0,
    global_contrast=1.0,
    noise_aware=True,
    return_maps=False
):

    lab = rgb2lab(
        image.astype(np.float64) / 255.0
    )

    L = lab[..., 0] / 100.0

    # 1. Exposure protection

    exposure = np.clip(
        np.minimum(L, 1.0 - L) / 0.15,
        0, 1
    )

    # 2. Adaptive Local Contrast

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(8, 8)
    )

    C = clahe.apply(
        np.rint(L * 255).astype(np.uint8)
    ) / 255.0

    smooth = cv2.GaussianBlur(
        L, (0, 0), 1.0
    )

    std_local = local_std(smooth, sigma=3.0)

    structure = std_local / (
        std_local + 0.025 + 1e-8
    )

    W_alc = 0.2 + 0.8 * structure

    delta_contrast = (
        alpha * W_alc * (C - L)
    )

    # 3. Multi-scale Detail

    D1, D2, D3 = extract_multiscale_details(
        L, (0.8, 2.0, 5.0)
    )

    w1, w2, w3 = weights

    # 4. Noise-aware modulation

    gradient, noise_sigma, flat_mask = (
        estimate_structure_and_noise(L, D1)
    )

    confidence = gradient / (
        gradient + edge_tau + 1e-8
    )

    confidence = cv2.GaussianBlur(
        confidence, (0, 0), 1.0
    )

    if noise_aware:

        threshold = (
            noise_strength *
            noise_sigma *
            (1.0 - 0.8 * confidence)
        )

        D1 = soft_threshold(D1, threshold)
        D2 = soft_threshold(D2, threshold * 0.4)
        D3 = soft_threshold(D3, threshold * 0.15)

        W1 = min_gain + (
            1 - min_gain
        ) * confidence

        W2 = 0.5 + 0.5 * confidence
        W3 = 0.8 + 0.2 * confidence

    else:

        W1 = W2 = W3 = 1.0

    delta_detail = (
        w1 * W1 * D1 +
        w2 * W2 * D2 +
        w3 * W3 * D3
    )

    # 5. Parallel fusion

    L_out = L + exposure * (
        delta_contrast + delta_detail
    )

    # 6. Global contrast and brightness

    center = np.median(L)

    L_out = center + global_contrast * (
        L_out - center
    )

    L_out = np.power(
        np.clip(L_out, 0, 1),
        gamma
    )

    # 7. Gamut-safe reconstruction

    lab[..., 0] = L_out * 100.0

    output, gamut_info = gamut_safe_lab2rgb(
        lab,
        return_info=True
    )

    if return_maps:

        return output, {
            "Contrast": delta_contrast,
            "Detail": delta_detail,
            "Confidence": confidence,
            "Noise_sigma": noise_sigma,
            "L_output": L_out,
            **gamut_info
        }

    return output

