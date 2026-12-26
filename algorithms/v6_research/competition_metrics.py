
import numpy as np

from skimage.color import rgb2lab
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity


def calculate_metrics(image, gt=None):

    rgb = image.astype(np.float64) / 255.0

    # CIELAB lightness
    L = rgb2lab(rgb)[:, :, 0] / 100.0
    L = np.clip(L, 0, 1)

    # Mean Light Intensity
    mli = L.mean()

    # Contrast Index
    ci = L.std(ddof=0)

    # Shannon Entropy
    u8 = np.rint(L * 255).astype(np.uint8)

    hist = np.bincount(
        u8.ravel(), minlength=256
    )

    p = hist[hist > 0] / hist.sum()

    entropy = -(p * np.log2(p)).sum()

    # Average Gradient
    dx = L[:-1, 1:] - L[:-1, :-1]
    dy = L[1:, :-1] - L[:-1, :-1]

    ag = np.sqrt(dx**2 + dy**2).mean()

    result = {
        "MLI": float(mli),
        "CI": float(ci),
        "Entropy": float(entropy),
        "AG": float(ag)
    }

    if gt is not None:

        gt_float = gt.astype(np.float64) / 255.0

        result.update({
            "PSNR": float(
                peak_signal_noise_ratio(
                    gt, image, data_range=255
                )
            ),

            "SSIM": float(
                structural_similarity(
                    gt, image,
                    channel_axis=-1,
                    data_range=255
                )
            ),

            "MAE": float(
                np.abs(rgb - gt_float).mean()
            ),

            "MSE": float(
                ((rgb - gt_float)**2).mean()
            )
        })

    return result
