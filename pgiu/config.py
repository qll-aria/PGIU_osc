"""Configuration dataclasses, physical constants, and path resolution for PGIU."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

HSI_BANDS = 28

PIGMENT_NAMES = (
    "Titanium White",
    "Carbon Black",
    "Cobalt Blue",
    "Chromium Oxide Green",
    "Quinacridone Magenta",
    "Diarylide Yellow",
    "Phthalo Blue (Green Shade)",
    "Hansa Yellow Opaque",
    "Red Oxide",
    "Phthalo Green (Blue Shade)",
    "Pyrrole Red",
    "Yellow Ochre",
    "Ultramarine Blue",
    "Dioxazine Purple",
    "Green Gold",
    "Cerulean Blue",
    "Titan Buff",
    "Quinacridone Crimson",
    "Raw Umber",
    "Burnt Sienna",
    "Burnt Umber",
    "Jenkins Green",
    "Anthraquinone Blue",
    "Permanent Green Light",
    "Naphthol Red Medium",
    "Raw Sienna",
    "Payne's Gray",
)
NUM_PIGMENTS = len(PIGMENT_NAMES)

# Saunderson surface interface coefficients calibrated for acrylic paint layers
SAUNDERSON_K1 = 0.0307805
SAUNDERSON_K2 = 0.60602703

WHITE_FAMILY = ("Titanium White", "Titan Buff", "Zinc White")

DEFAULT_PAINTINGS = (
    "C_1_1_1",
    "C_1_1_3",
    "C_1_2_1",
    "C_1_3_1",
    "C_1_6_1",
    "C_2_1_1",
    "C_2_8_1",
)

DEFAULT_XYZ_TO_RGB = (
    (3.2404542, -1.5371385, -0.4985314),
    (-0.9692660, 1.8760108, 0.0415560),
    (0.0556434, -0.2040259, 1.0572252),
)


@dataclass
class PhysicsConfig:
    """Kubelka-Munk, Saunderson, and CIE colorimetry parameters."""

    saunderson_k1: float = SAUNDERSON_K1
    saunderson_k2: float = SAUNDERSON_K2
    apply_saunderson: bool = True
    epsilon: float = 1e-8
    xyz_to_rgb: tuple[tuple[float, float, float], ...] = DEFAULT_XYZ_TO_RGB
    apply_gamma: bool = True
    gamma: float = 2.4
    gamma_threshold: float = 0.0031308
    gamma_a: float = 0.055


@dataclass
class DatasetConfig:
    """Dataset dimensions, combination-exclusive split ratios, and DataLoader settings."""

    seed: int = 20261020
    hsi_bands: int = HSI_BANDS
    rgb_channels: int = 3
    num_pigments: int = NUM_PIGMENTS
    batch_size: int = 128
    num_workers: int = 0
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    group_threshold: float = 1e-6
    statistics_chunk_size: int = 2048
    group_chunk_size: int = 4096


@dataclass
class AugmentationConfig:
    """Training-time spectral perturbation parameters."""

    enabled: bool = True
    probability: float = 0.25
    gain_min: float = 0.975
    gain_max: float = 1.025
    offset_min: float = -0.005
    offset_max: float = 0.005
    tilt_min: float = 0.0
    tilt_max: float = 0.0
    noise_min: float = 0.0005
    noise_max: float = 0.0025
    response_probability: float = 0.25
    response_min: float = 0.98
    response_max: float = 1.02
    response_knots: int = 8


@dataclass
class SWTConfig:
    """Stationary wavelet transform (SWT) branch parameters."""

    enabled: bool = True
    levels: int = 3
    wavelet: str = "db4"
    conv1_channels: int = 64
    conv1_kernel_size: int = 5
    conv2_channels: int = 64
    conv2_kernel_size: int = 3


@dataclass
class ModelConfig:
    """Prior encoding network architecture hyperparameters."""

    num_pigments: int = NUM_PIGMENTS
    conv1_channels: int = 32
    conv1_kernel_size: int = 7
    conv2_channels: int = 64
    conv2_kernel_size: int = 5
    fusion_dim: int = 64
    rgb_attention_hidden_dim: int = 32
    rgb_attention_bound: float = 0.1
    rgb_attention_dropout_probability: float = 0.25
    transformer_dim: int = 64
    transformer_heads: int = 4
    transformer_ff_dim: int = 256
    transformer_layers: int = 2
    transformer_dropout: float = 0.1
    head_hidden_dim: int = 64
    head_dropout: float = 0.1


@dataclass
class LossConfig:
    """Composite training loss weights."""

    lambda_mae: float = 0.3
    lambda_spectral: float = 0.3
    lambda_shape: float = 0.2
    lambda_rgb: float = 0.1
    epsilon: float = 1e-8
    shape_norm_floor: float = 0.05


@dataclass
class TrainingConfig:
    """Optimizer, scheduler, and early stopping hyperparameters."""

    num_epochs: int = 50
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 15
    scheduler_factor: float = 0.5
    scheduler_patience: int = 3
    use_amp: bool = True
    grad_clip_norm: float = 1.0


@dataclass
class InferenceConfig:
    """Hyperparameters for deterministic inference stages (projection, inversion, spatial regularization)."""

    pixel_batch_size: int = 256
    spatial_chunk_size: int = 128
    use_amp: bool = True

    # Stage 2: physical feasibility projection
    projection_enabled: bool = True
    projection_abs_threshold: float = 0.05
    projection_rel_threshold: float = 0.15
    projection_spectral_impact_threshold: float = 0.01
    projection_renormalize: bool = True

    # Stage 3: physics-guided iterative inversion
    inversion_enabled: bool = True
    inversion_top_k: int = 4
    inversion_iterations: int = 25
    inversion_lr: float = 0.08
    inversion_lambda_hsi: float = 0.2
    inversion_lambda_reg: float = 0.05
    inversion_lambda_alpha: float = 0.15

    # Stage 4: edge-preserving spatial regularization
    spatial_enabled: bool = True
    spatial_iterations: int = 5
    spatial_strength: float = 0.20
    spatial_rgb_sigma: float = 0.08

    # Painting-scale pigment inventory set prior
    set_prior_enabled: bool = True
    set_prior_min_mass: float = 0.02
    set_prior_white_merge: bool = True
    set_prior_degenerate_merge: bool = False
    set_prior_degenerate_tol: float = 0.006
    set_prior_lambda: float = 0.0
    set_prior_hard_mask: bool = False

    # Outputs
    save_arrays: bool = True
    output_abundance_maps: bool = True
    output_reconstructed_rgb: bool = True
    output_comparison: bool = True
    abundance_dpi: int = 200
    all_pigments_dpi: int = 220


@dataclass
class SyntheticGenerationConfig:
    """Synthetic dataset composition and repair settings."""

    random_seed: int = 20261020
    n_single_per_pigment: int = 50
    n_pair_per_combo: int = 100
    n_triple_per_combo: int = 15
    n_quad_per_combo: int = 3
    repair_invalid_ks_by_interpolation: bool = True


@dataclass
class ProjectPaths:
    """Resolved local workspace directories (no hardcoded absolute paths)."""

    repo_root: Path
    data_dir: Path
    paintings_dir: Path
    checkpoint_dir: Path
    output_dir: Path


@dataclass
class PGIUConfig:
    """Top-level configuration container for the PGIU pipeline."""

    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    swt: SWTConfig = field(default_factory=SWTConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    synthetic_generation: SyntheticGenerationConfig = field(default_factory=SyntheticGenerationConfig)
    paintings: tuple[str, ...] = DEFAULT_PAINTINGS

    @classmethod
    def from_json(cls, path: str | Path) -> "PGIUConfig":
        """Load configuration from a JSON file, merging with defaults."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PGIUConfig":
        """Construct configuration from a nested dictionary."""
        cfg = cls()
        section_map = {
            "dataset": cfg.dataset,
            "physics": cfg.physics,
            "augmentation": cfg.augmentation,
            "swt": cfg.swt,
            "model": cfg.model,
            "loss": cfg.loss,
            "training": cfg.training,
            "inference": cfg.inference,
            "synthetic_generation": cfg.synthetic_generation,
        }
        for section_name, target in section_map.items():
            for key, value in raw.get(section_name, {}).items():
                if hasattr(target, key):
                    if section_name == "physics" and key == "xyz_to_rgb":
                        value = tuple(tuple(float(c) for c in row) for row in value)
                    setattr(target, key, value)
        if "paintings" in raw:
            cfg.paintings = tuple(str(p) for p in raw["paintings"])
        return cfg

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        data = asdict(self)
        data["paintings"] = list(self.paintings)
        return data


def get_repo_root() -> Path:
    """Return the root directory of the PGIU repository."""
    return Path(__file__).resolve().parents[1]


def resolve_project_paths(
    data_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    paintings_dir: str | Path | None = None,
) -> ProjectPaths:
    """Resolve workspace paths from CLI flags, environment variables, or repository defaults."""
    repo_root = get_repo_root()
    resolved_data = Path(data_dir or os.environ.get("PGIU_DATA_DIR") or (repo_root / "data"))
    resolved_ckpt = Path(checkpoint_dir or os.environ.get("PGIU_CHECKPOINT_DIR") or (repo_root / "checkpoints"))
    resolved_out = Path(output_dir or os.environ.get("PGIU_OUTPUT_DIR") or (repo_root / "outputs"))
    resolved_paintings = Path(
        paintings_dir or os.environ.get("PGIU_PAINTINGS_DIR") or (resolved_data / "paintings")
    )
    return ProjectPaths(
        repo_root=repo_root,
        data_dir=resolved_data,
        paintings_dir=resolved_paintings,
        checkpoint_dir=resolved_ckpt,
        output_dir=resolved_out,
    )
