"""Extensible algorithm registry supporting authoritative SAME D04, separate Reference Prototype, classical baselines, and V6 plugins."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from algorithms.base import EnhancementAlgorithm
from algorithms.classical.baselines import (
    ClaheLabEnhancement,
    GammaCorrectionEnhancement,
    HistogramEqualizationEnhancement,
    MultiScaleRetinexEnhancement,
    NoOpEnhancement,
)
from algorithms.plugins.v6_placeholder import V6AdaptivePlaceholder
from algorithms.same_adapter import AuthoritativeSameD04, SameReferencePrototype


class AlgorithmRegistry:
    """Central registry for enhancement algorithms."""

    def __init__(self, project_root: Optional[Path] = None) -> None:
        self.project_root = project_root or Path(__file__).resolve().parent.parent
        self._algorithms: Dict[str, EnhancementAlgorithm] = {}
        self._metadata: Dict[str, Dict[str, Any]] = {}
        self.default_algorithm_id: str = "same_d04"

    def register(
        self,
        algorithm: EnhancementAlgorithm,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._algorithms[algorithm.algorithm_id] = algorithm
        self._metadata[algorithm.algorithm_id] = metadata or {}

    def load_defaults(self, config_path: Optional[str | Path] = None) -> None:
        cfg_file = (
            Path(config_path)
            if config_path
            else self.project_root / "configs" / "algorithms.json"
        )
        cfg_map: Dict[str, Dict[str, Any]] = {}
        if cfg_file.exists():
            data = json.loads(cfg_file.read_text(encoding="utf-8"))
            self.default_algorithm_id = data.get("default_algorithm", self.default_algorithm_id)
            for item in data.get("algorithms", []):
                cfg_map[item["id"]] = item

        same_meta = cfg_map.get("same_d04", {})
        auth_dir = same_meta.get("authoritative_dir")
        auth_path = same_meta.get("authoritative_source_path")
        builtins: List[EnhancementAlgorithm] = [
            AuthoritativeSameD04(
                authoritative_dir=(self.project_root / auth_dir) if auth_dir else None,
                authoritative_source_path=auth_path,
                project_root=self.project_root,
            ),
            SameReferencePrototype(),
            NoOpEnhancement(),
            ClaheLabEnhancement(),
            GammaCorrectionEnhancement(),
            HistogramEqualizationEnhancement(),
            MultiScaleRetinexEnhancement(),
            V6AdaptivePlaceholder(),
        ]
        for algo in builtins:
            self.register(algo, metadata=cfg_map.get(algo.algorithm_id, {}))

    def list_algorithms(self) -> List[EnhancementAlgorithm]:
        return list(self._algorithms.values())

    def get(self, algorithm_id: str) -> EnhancementAlgorithm:
        if algorithm_id not in self._algorithms:
            raise KeyError(f"Unknown algorithm_id: {algorithm_id}")
        return self._algorithms[algorithm_id]

    def get_metadata(self, algorithm_id: str) -> Dict[str, Any]:
        return dict(self._metadata.get(algorithm_id, {}))

    def check_availability(self, algorithm_id: str) -> Tuple[bool, str]:
        algo = self.get(algorithm_id)
        if hasattr(algo, "check_availability"):
            return algo.check_availability()
        if algorithm_id == "v6_adaptive_placeholder":
            return False, "Chưa triển khai (Plugin Slot cho V6)"
        return True, "Sẵn sàng"
