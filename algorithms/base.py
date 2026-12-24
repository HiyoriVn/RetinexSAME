"""Base classes and data structures for image enhancement algorithms and plugins."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class EnhancementResult:
    """Output of an enhancement algorithm with genuinely computed intermediate maps."""

    output_rgb: np.ndarray  # (H, W, 3) float32 [0, 1]
    algorithm_id: str
    elapsed_ms: float
    params_used: Dict[str, Any] = field(default_factory=dict)
    intermediates: Dict[str, Optional[np.ndarray]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    is_authoritative_verified: bool = True


class EnhancementAlgorithm(ABC):
    """Abstract base class for all enhancement algorithms (SAME, classical, and V6 plugins)."""

    algorithm_id: str = "base"
    display_name: str = "Base Algorithm"
    description: str = ""

    @abstractmethod
    def default_params(self) -> Dict[str, Any]:
        """Return default hyperparameter dictionary."""

    @abstractmethod
    def enhance(
        self,
        image_rgb: np.ndarray,
        params: Optional[Dict[str, Any]] = None,
        original_input_rgb: Optional[np.ndarray] = None,
    ) -> EnhancementResult:
        """Apply enhancement to float32 [0, 1] RGB image and return EnhancementResult."""
