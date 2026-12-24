"""Automatic CPU/CUDA device detection and hardware reporting."""

from __future__ import annotations

from dataclasses import dataclass
import platform
from typing import List, Optional

import torch


@dataclass(frozen=True)
class DeviceInfo:
    """Describes a compute device available for PyTorch inference."""

    device_str: str
    name: str
    is_cuda: bool
    total_memory_mb: Optional[float] = None

    @property
    def label(self) -> str:
        if self.is_cuda and self.total_memory_mb is not None:
            return f"CUDA ({self.name}, {self.total_memory_mb / 1024.0:.1f} GB)"
        if self.is_cuda:
            return f"CUDA ({self.name})"
        return f"CPU ({self.name})"


class DeviceManager:
    """Manages device selection with automatic CUDA fallback to CPU."""

    @staticmethod
    def list_available_devices() -> List[DeviceInfo]:
        devices: List[DeviceInfo] = []
        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                devices.append(
                    DeviceInfo(
                        device_str=f"cuda:{idx}",
                        name=props.name,
                        is_cuda=True,
                        total_memory_mb=props.total_memory / (1024.0 * 1024.0),
                    )
                )
        cpu_name = platform.processor() or platform.machine() or "Generic CPU"
        devices.append(
            DeviceInfo(
                device_str="cpu",
                name=cpu_name,
                is_cuda=False,
                total_memory_mb=None,
            )
        )
        return devices

    @staticmethod
    def resolve_device(preference: str = "auto") -> torch.device:
        """Resolve 'auto', 'cpu', 'cuda', or 'cuda:<idx>' safely."""
        pref = (preference or "auto").strip().lower()
        if pref == "auto":
            return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if pref.startswith("cuda"):
            if not torch.cuda.is_available():
                return torch.device("cpu")
            try:
                dev = torch.device(pref)
                if dev.index is not None and dev.index >= torch.cuda.device_count():
                    return torch.device("cuda:0")
                return dev
            except RuntimeError:
                return torch.device("cuda:0")
        return torch.device("cpu")

    @staticmethod
    def describe_device(device: torch.device) -> str:
        if device.type == "cuda" and torch.cuda.is_available():
            idx = device.index if device.index is not None else 0
            props = torch.cuda.get_device_properties(idx)
            return f"CUDA:{idx} — {props.name} ({props.total_memory / (1024**3):.1f} GB)"
        cpu_name = platform.processor() or platform.machine() or "CPU"
        return f"CPU — {cpu_name} ({torch.get_num_threads()} threads)"
