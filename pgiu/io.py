"""Input/output helpers for checkpoints, hyperspectral MAT cubes, RGB images, and K/S files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import h5py
import numpy as np
import scipy.io as sio
import torch
from PIL import Image

from pgiu.config import ModelConfig, SWTConfig
from pgiu.model import SpectralUnmixingNet


def resolve_ks_files(data_dir: str | Path) -> tuple[Path, Path, Path]:
    """Resolve K, S, and wavelengths .npy paths, preferring synthesis-aligned snapshots if present."""
    db_dir = Path(data_dir)
    synth_k = db_dir / "synthetic_database" / "K_for_synthesis.npy"
    synth_s = db_dir / "synthetic_database" / "S_for_synthesis.npy"
    raw_k = db_dir / "pigment_library" / "K.npy"
    raw_s = db_dir / "pigment_library" / "S.npy"
    wavelength_file = db_dir / "metadata" / "wavelengths.npy"

    if synth_k.exists() and synth_s.exists():
        k_file, s_file = synth_k, synth_s
    elif raw_k.exists() and raw_s.exists():
        k_file, s_file = raw_k, raw_s
    else:
        raise FileNotFoundError(f"Could not find K.npy/S.npy under {db_dir}")

    if not wavelength_file.exists():
        synth_wl = db_dir / "synthetic_database" / "wavelengths.npy"
        if synth_wl.exists():
            wavelength_file = synth_wl
        else:
            raise FileNotFoundError(f"Could not find wavelengths.npy under {db_dir}")

    return k_file, s_file, wavelength_file


def resolve_painting_files(paintings_dir: str | Path, painting_id: str) -> tuple[Path, Path]:
    """Locate the hyperspectral .mat cube and registered sRGB image for a painting."""
    root = Path(paintings_dir)
    painting_dir = root / painting_id
    if not painting_dir.exists():
        raise FileNotFoundError(f"Painting directory not found: {painting_dir}")

    mat_candidates = [
        painting_dir / f"{painting_id}_for_program.mat",
        painting_dir / f"{painting_id}.mat",
    ]
    mat_file = next((p for p in mat_candidates if p.exists()), None)
    if mat_file is None:
        raise FileNotFoundError(f"Hyperspectral MAT file not found in {painting_dir}")

    rgb_candidates = [
        painting_dir / f"{painting_id}_for_program_sRGB.png",
        painting_dir / f"{painting_id}_sRGB.tif",
        painting_dir / f"{painting_id}_sRGB.png",
        painting_dir / f"{painting_id}.png",
    ]
    rgb_file = next((p for p in rgb_candidates if p.exists()), None)
    if rgb_file is None:
        raise FileNotFoundError(f"Registered sRGB file not found in {painting_dir}")

    return mat_file, rgb_file


def load_prior_checkpoint(
    checkpoint_dir: str | Path,
    device: torch.device,
    model_config: ModelConfig | None = None,
    swt_config: SWTConfig | None = None,
) -> tuple[SpectralUnmixingNet, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load trained prior network weights and training-set normalization statistics."""
    ckpt_dir = Path(checkpoint_dir)
    best_model_file = ckpt_dir / "best_model.pt"
    if not best_model_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {best_model_file}")

    checkpoint = torch.load(best_model_file, map_location=device, weights_only=False)
    state = checkpoint["model_state_dict"]
    if "rgb_residual.0.weight" in state or "rgb_projection.weight" in state:
        raise ValueError("Unsupported legacy checkpoint layout.")

    m_cfg = model_config or ModelConfig()
    s_cfg = swt_config or SWTConfig()
    training_cfg_file = ckpt_dir / "training_config.json"
    if training_cfg_file.exists():
        cfg_data = json.loads(training_cfg_file.read_text(encoding="utf-8"))
        for key, value in cfg_data.get("model", {}).items():
            if hasattr(m_cfg, key):
                setattr(m_cfg, key, value)
        for key, value in cfg_data.get("swt", {}).items():
            if hasattr(s_cfg, key):
                setattr(s_cfg, key, value)

    model = SpectralUnmixingNet(m_cfg, s_cfg).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()

    mean = np.load(ckpt_dir / "input_mean.npy").astype(np.float32)
    std = np.load(ckpt_dir / "input_std.npy").astype(np.float32)
    rgb_mean = np.load(ckpt_dir / "input_rgb_mean.npy").astype(np.float32)
    rgb_std = np.load(ckpt_dir / "input_rgb_std.npy").astype(np.float32)
    return model, mean, std, rgb_mean, rgb_std, checkpoint


class HyperSpectralCube:
    """Reader for HDF5 (v7.3) or standard MATLAB hyperspectral cubes returning [H, W, B]."""

    def __init__(self, mat_file: str | Path, hsi_bands: int = 28) -> None:
        self.mat_file = Path(mat_file)
        self.hsi_bands = int(hsi_bands)
        self.source_type: str | None = None
        self.source: Any = None
        self.variable_name: str | None = None
        self.dataset: Any = None
        self.h_axis: int = 0
        self.w_axis: int = 1
        self.b_axis: int = 2
        self.height: int = 0
        self.width: int = 0

    @staticmethod
    def _get_axes(shape: tuple[int, ...], bands: int) -> tuple[int, int, int]:
        if shape[2] == bands:
            return 0, 1, 2
        if shape[0] == bands:
            return 1, 2, 0
        if shape[1] == bands:
            return 0, 2, 1
        raise ValueError(f"Cube shape={shape} has no dimension matching {bands} bands.")

    def open(self) -> "HyperSpectralCube":
        """Open the MATLAB file and locate the 3D reflectance cube."""
        try:
            h5 = h5py.File(self.mat_file, "r")
            candidates: list[tuple[str, Any]] = []
            h5.visititems(
                lambda name, obj: candidates.append((name, obj))
                if isinstance(obj, h5py.Dataset)
                and len(obj.shape) == 3
                and np.issubdtype(obj.dtype, np.number)
                else None
            )
            match = [c for c in candidates if self.hsi_bands in c[1].shape]
            self.variable_name, self.dataset = max(match or candidates, key=lambda c: c[1].size)
            self.source_type, self.source = "hdf5", h5
        except (OSError, ValueError):
            data = sio.loadmat(self.mat_file)
            candidates = [
                (k, v)
                for k, v in data.items()
                if not k.startswith("__")
                and isinstance(v, np.ndarray)
                and v.ndim == 3
                and np.issubdtype(v.dtype, np.number)
            ]
            match = [c for c in candidates if self.hsi_bands in c[1].shape]
            self.variable_name, self.dataset = max(match or candidates, key=lambda c: c[1].size)
            self.source_type, self.source = "numpy", None

        self.h_axis, self.w_axis, self.b_axis = self._get_axes(self.dataset.shape, self.hsi_bands)
        self.height = int(self.dataset.shape[self.h_axis])
        self.width = int(self.dataset.shape[self.w_axis])
        return self

    def read_block(self, y1: int, y2: int, x1: int, x2: int) -> np.ndarray:
        """Read spatial slice [y1:y2, x1:x2] normalized to shape (h, w, B)."""
        idx: list[slice] = [slice(None), slice(None), slice(None)]
        idx[self.h_axis] = slice(y1, y2)
        idx[self.w_axis] = slice(x1, x2)
        block = np.transpose(self.dataset[tuple(idx)], (self.h_axis, self.w_axis, self.b_axis))
        return np.asarray(block, dtype=np.float32)

    def close(self) -> None:
        if self.source_type == "hdf5" and self.source is not None:
            self.source.close()
            self.source = None

    def __enter__(self) -> "HyperSpectralCube":
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def load_rgb_image(rgb_file: str | Path, height: int, width: int) -> np.ndarray:
    """Load an sRGB image normalized to [0, 1] and resize bilinearly if dimensions differ."""
    path = Path(rgb_file)
    if not path.exists():
        raise FileNotFoundError(f"RGB file not found: {path}")
    img = Image.open(path).convert("RGB")
    if img.width != width or img.height != height:
        img = img.resize((width, height), Image.Resampling.BILINEAR)
    rgb = np.asarray(img, dtype=np.float32)
    if rgb.max() > 1.0:
        rgb /= 255.0
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def save_rgb_image(rgb: np.ndarray, output_file: str | Path) -> None:
    """Save an sRGB float image in [0, 1] as 8-bit PNG."""
    target = Path(output_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8)).save(target)
