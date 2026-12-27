# CELL 10A - Structure and Noise Estimation
# Xây dựng module ước lượng cấu trúc và nhiễu
# AMM V2 / SAME Development

import cv2
import numpy as np

from skimage.color import rgb2lab
from amm_enhancement import gamut_safe_lab2rgb

EPS = 1e-8


def gaussian(image, sigma):

    return cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma
    )


def local_std(image, sigma=2.0):

    mean = gaussian(image, sigma)

    mean_square = gaussian(
        image ** 2,
        sigma
    )

    variance = np.maximum(
        mean_square - mean ** 2,
        0
    )

    return np.sqrt(variance)


def gradient_magnitude(image):

    gx = cv2.Sobel(
        image, cv2.CV_64F,
        1, 0, ksize=3,
        scale=1 / 8
    )

    gy = cv2.Sobel(
        image, cv2.CV_64F,
        0, 1, ksize=3,
        scale=1 / 8
    )

    magnitude = np.sqrt(
        gx ** 2 + gy ** 2
    )

    return gx, gy, magnitude


def structure_tensor(
    image,
    derivative_sigma=0.8,
    integration_sigma=2.0
):

    smoothed = gaussian(
        image,
        derivative_sigma
    )

    gx, gy, magnitude = (
        gradient_magnitude(smoothed)
    )

    jxx = gaussian(
        gx ** 2,
        integration_sigma
    )

    jyy = gaussian(
        gy ** 2,
        integration_sigma
    )

    jxy = gaussian(
        gx * gy,
        integration_sigma
    )

    difference = np.sqrt(
        (jxx - jyy) ** 2 +
        4 * jxy ** 2
    )

    coherence = difference / (
        jxx + jyy + EPS
    )

    coherence = np.clip(
        coherence, 0, 1
    )

    return magnitude, coherence


def estimate_noise(L, gradient):

    residual = L - gaussian(L, 0.7)

    threshold = np.quantile(
        gradient, 0.30
    )

    flat_mask = gradient <= threshold

    values = residual[flat_mask]

    median = np.median(values)

    noise_sigma = 1.4826 * np.median(
        np.abs(values - median)
    )

    return max(float(noise_sigma), EPS)


def estimate_structure(
    L,
    edge_tau=0.015,
    texture_tau=0.025
):

    gradient, coherence = (
        structure_tensor(L)
    )

    std = local_std(L)

    noise_sigma = estimate_noise(
        L, gradient
    )

    edge_confidence = gradient / (
        gradient + edge_tau +
        2 * noise_sigma + EPS
    )

    texture_confidence = std / (
        std + texture_tau +
        2 * noise_sigma + EPS
    )

    directional_confidence = (
        edge_confidence *
        (0.4 + 0.6 * coherence)
    )

    structure = (
        0.7 * directional_confidence +
        0.3 * texture_confidence
    )

    structure = np.clip(
        gaussian(structure, 0.8),
        0, 1
    )

    return {
        "Gradient": gradient,
        "Coherence": coherence,
        "Local_std": std,
        "Structure": structure,
        "Noise_sigma": noise_sigma
    }

# CELL 10C - Structure-aware Adaptive CLAHE
# Điều chỉnh tương phản dựa trên cấu trúc cục bộ


def exposure_weight(L, margin=0.12):

    return np.clip(
        np.minimum(L, 1.0 - L) / margin,
        0.0,
        1.0
    )


def adaptive_clahe(
    L,
    structure,
    clip_limit=3.0,
    alpha=0.85,
    min_weight=0.30,
    structure_gamma=0.8,
    tile_size=8
):

    L_uint8 = np.rint(
        np.clip(L, 0, 1) * 255
    ).astype(np.uint8)

    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(tile_size, tile_size)
    )

    C = clahe.apply(L_uint8).astype(
        np.float64
    ) / 255.0

    S = np.clip(structure, 0, 1)

    weight = (
        min_weight +
        (1.0 - min_weight) *
        S ** structure_gamma
    )

    exposure = exposure_weight(L)

    delta = (
        alpha *
        weight *
        exposure *
        (C - L)
    )

    L_contrast = np.clip(
        L + delta,
        0,
        1
    )

    return L_contrast, {
        "CLAHE": C,
        "Contrast_weight": weight,
        "Contrast_delta": delta
    }

# CELL 10D - Sequential Multi-scale Enhancement
# Phân rã đa tỷ lệ và khuếch đại chi tiết thích ứng


def multiscale_decomposition(
    L,
    sigmas=(0.7, 1.5, 3.0)
):

    G1 = gaussian(L, sigmas[0])
    G2 = gaussian(L, sigmas[1])
    G3 = gaussian(L, sigmas[2])

    D1 = L - G1
    D2 = G1 - G2
    D3 = G2 - G3

    return D1, D2, D3


def soft_threshold(detail, threshold):

    return (
        np.sign(detail) *
        np.maximum(
            np.abs(detail) - threshold,
            0.0
        )
    )


def adaptive_multiscale(
    L,
    structure,
    noise_sigma,
    gains=(1.5, 2.5, 1.5),
    noise_strength=1.0,
    structure_gamma=0.8,
    min_gain=0.10,
    sigmas=(0.7, 1.5, 3.0)
):

    D1, D2, D3 = (
        multiscale_decomposition(
            L, sigmas
        )
    )

    S = np.clip(structure, 0, 1)

    confidence = S ** structure_gamma

    # Ngưỡng cao hơn ở vùng ít cấu trúc

    threshold = (
        noise_strength *
        noise_sigma *
        (1.0 - 0.8 * S)
    )

    D1_filtered = soft_threshold(
        D1, threshold
    )

    D2_filtered = soft_threshold(
        D2, 0.4 * threshold
    )

    D3_filtered = soft_threshold(
        D3, 0.15 * threshold
    )

    # Fine detail được kiểm soát chặt hơn

    W1 = (
        min_gain +
        (1.0 - min_gain) * confidence
    )

    W2 = 0.25 + 0.75 * confidence

    W3 = 0.50 + 0.50 * confidence

    fine = gains[0] * W1 * D1_filtered

    medium = gains[1] * W2 * D2_filtered

    coarse = gains[2] * W3 * D3_filtered

    delta = fine + medium + coarse

    return delta, {
        "Fine": fine,
        "Medium": medium,
        "Coarse": coarse,
        "Fine_weight": W1,
        "Medium_weight": W2,
        "Coarse_weight": W3,
        "Detail_delta": delta
    }

# CELL 10E - Soft Limiting and SAME Pipeline
# Hoàn thiện thuật toán AMM V2


def soft_luminance_limit(L, delta):

    headroom = np.where(
        delta >= 0,
        1.0 - L,
        L
    )

    safe_delta = (
        headroom *
        np.tanh(
            delta / (headroom + EPS)
        )
    )

    return np.clip(
        L + safe_delta,
        0,
        1
    )


def same_enhancement(
    image,
    clip_limit=3.0,
    alpha=0.85,
    contrast_min_weight=0.30,
    gains=(1.5, 2.5, 1.5),
    noise_strength=1.0,
    min_gain=0.10,
    structure_gamma=0.8,
    gamma=1.0,
    sigmas=(0.7, 1.5, 3.0),
    use_adaptive_contrast=True,
    use_adaptive_detail=True,
    use_soft_limit=True,
    return_maps=False
):

    lab = rgb2lab(
        image.astype(np.float64) / 255.0
    )

    L = np.clip(
        lab[:, :, 0] / 100.0,
        0,
        1
    )

    # 1. Ước lượng cấu trúc từ V4

    structure_maps = estimate_structure(L)

    S = structure_maps["Structure"]

    noise_sigma = structure_maps["Noise_sigma"]

    # 2. Adaptive local contrast

    Lc, contrast_maps = adaptive_clahe(
        L,
        S,
        clip_limit=clip_limit,
        alpha=alpha,
        min_weight=(
            contrast_min_weight
            if use_adaptive_contrast
            else 1.0
        ),
        structure_gamma=structure_gamma
    )

    # 3. Sequential multi-scale detail

    detail_structure = (
        S if use_adaptive_detail
        else np.ones_like(S)
    )

    delta, detail_maps = adaptive_multiscale(
        Lc,
        detail_structure,
        noise_sigma,
        gains=gains,
        noise_strength=noise_strength,
        structure_gamma=structure_gamma,
        min_gain=min_gain,
        sigmas=sigmas
    )

    # 4. Bảo vệ vùng sáng và tối

    delta = delta * exposure_weight(Lc)

    if use_soft_limit:

        Lout = soft_luminance_limit(
            Lc, delta
        )

    else:

        Lout = np.clip(
            Lc + delta,
            0,
            1
        )

    Lout = np.clip(
        Lout ** gamma,
        0,
        1
    )

    # 5. Gamut-safe color reconstruction

    output_lab = lab.copy()

    output_lab[:, :, 0] = Lout * 100.0

    reconstructed = gamut_safe_lab2rgb(
        output_lab
    )

    # Tương thích trường hợp hàm cũ
    # trả về ảnh hoặc tuple (ảnh, thông tin)

    if isinstance(reconstructed, tuple):

        output = reconstructed[0]

    else:

        output = reconstructed

    output = np.asarray(output)

    if output.dtype != np.uint8:

        if output.max() <= 1.00001:

            output = output * 255.0

        output = np.rint(
            np.clip(output, 0, 255)
        ).astype(np.uint8)

    if return_maps:

        return output, {
            **structure_maps,
            **contrast_maps,
            **detail_maps,
            "L_input": L,
            "L_contrast": Lc,
            "L_output": Lout
        }

    return output
