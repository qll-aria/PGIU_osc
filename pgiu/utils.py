"""Shared helper utilities: seeding, JSON serialization, progress bars, and device selection."""

from __future__ import annotations

import contextlib
import json
import random
from pathlib import Path
from typing import Any
import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_progress(current: int, total: int, width: int = 24) -> str:
    """Format an ASCII progress bar."""
    ratio = current / max(total, 1)
    filled = int(width * ratio)
    bar = "=" * filled + "-" * (width - filled)
    return f"[{bar}] {ratio * 100:5.1f}%"


def json_convert(obj: Any) -> Any:
    """Recursively convert NumPy and PyTorch objects for JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, dict):
        return {str(k): json_convert(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_convert(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(path: str | Path, data: Any) -> None:
    """Write JSON data with UTF-8 encoding."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, default=json_convert)


def select_device(device_spec: str = "auto") -> torch.device:
    """Select PyTorch execution device ('auto', 'cpu', or 'cuda[:idx]')."""
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def autocast_context(enabled: bool):
    """Return a CUDA AMP autocast context or a null context."""
    return torch.amp.autocast(device_type="cuda", enabled=True) if enabled else contextlib.nullcontext()
