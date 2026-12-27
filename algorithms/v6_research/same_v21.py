# CELL 10H.1 - SAME V2.1 Implementation
# Decoupled Contrast and Detail Enhancement
# Tái sử dụng các module đã kiểm chứng của SAME V2.0

import numpy as np

from skimage.color import rgb2lab

from same_enhancement import (
    estimate_structure,
    adaptive_clahe,
    adaptive_multiscale,
    exposure_weight,
    soft_luminance_limit,
    gamut_safe_lab2rgb
)


def same_v21(
    image,
    clip_limit=4.0,
    alpha=1.0,
    contrast_min_weight=0.30,
    gains=(5.0, 5.0, 3.0),
    noise_strength=1.0,
    min_gain=0.10,
    structure_gamma=0.8,
    detail_mix=0.0,
    fusion_mode="parallel",
    gamma=1.0,
    sigmas=(0.7, 1.5, 3.0),
    return_maps=False
):

    if not 0.0 <= detail_mix <= 1.0:
        raise ValueError("detail_mix must be in [0, 1]")

    if fusion_mode not in {"parallel", "sequential"}:
        raise ValueError("Invalid fusion_mode")

    # 1. RGB -> LAB

    lab = rgb2lab(
        image.astype(np.float64) / 255.0
    )

    L = np.clip(
        lab[:, :, 0] / 100.0,
        0, 1
    )

    # 2. Structure and noise estimation

    structure_maps = estimate_structure(L)

    S = structure_maps["Structure"]

    noise_sigma = structure_maps["Noise_sigma"]

    # 3. Contrast branch

    Lc, contrast_maps = adaptive_clahe(
        L,
        S,
        clip_limit=clip_limit,
        alpha=alpha,
        min_weight=contrast_min_weight,
        structure_gamma=structure_gamma
    )

    contrast_delta = Lc - L

    # 4. Independent detail branch

    detail_source = (
        (1.0 - detail_mix) * L
        + detail_mix * Lc
    )

    detail_delta, detail_maps = adaptive_multiscale(
        detail_source,
        S,
        noise_sigma,
        gains=gains,
        noise_strength=noise_strength,
        structure_gamma=structure_gamma,
        min_gain=min_gain,
        sigmas=sigmas
    )

    detail_delta = (
        detail_delta
        * exposure_weight(detail_source)
    )

    # 5. Residual fusion

    total_delta = contrast_delta + detail_delta

    if fusion_mode == "parallel":

        Lout = soft_luminance_limit(
            L,
            total_delta
        )

    else:

        Lout = soft_luminance_limit(
            Lc,
            detail_delta
        )

    # 6. Luminance adjustment

    Lout = np.clip(
        Lout ** gamma,
        0, 1
    )

    # 7. Gamut-safe reconstruction

    output_lab = lab.copy()

    output_lab[:, :, 0] = Lout * 100.0

    output = gamut_safe_lab2rgb(
        output_lab
    )

    if isinstance(output, tuple):
        output = output[0]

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
            "Detail_source": detail_source,
            "Contrast_delta": contrast_delta,
            "Detail_delta": detail_delta,
            "Total_delta": total_delta,
            "L_output": Lout
        }

    return output
