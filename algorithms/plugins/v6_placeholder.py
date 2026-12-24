"""Extensible plugin placeholder for future V6 Input-Guided Detail Recovery."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from algorithms.base import EnhancementAlgorithm, EnhancementResult


class V6AdaptivePlaceholder(EnhancementAlgorithm):
    """Non-functional placeholder ensuring V6 can be plugged in without redesigning the app.

    NEVER misrepresents V6 as an implemented or validated algorithm.
    """

    algorithm_id = "v6_adaptive_placeholder"
    display_name = "V6 Adaptive Enhancement (Chưa triển khai / Plugin Slot)"
    description = (
        "Giao diện plugin giữ chỗ cho V6 (Input-Guided Detail Recovery & Adaptive Enhancement). "
        "Chưa được triển khai và chưa được kiểm chứng."
    )

    def default_params(self) -> Dict[str, Any]:
        return {}

    def enhance(
        self,
        image_rgb: np.ndarray,
        params: Optional[Dict[str, Any]] = None,
        original_input_rgb: Optional[np.ndarray] = None,
    ) -> EnhancementResult:
        raise NotImplementedError(
            "Thuật toán V6 hiện đang trong giai đoạn phát triển (chưa có mã nguồn và checkpoint thực tế). "
            "Xem docs/MODEL_INTEGRATION.md để biết hướng dẫn tích hợp plugin V6."
        )
