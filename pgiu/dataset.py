"""Synthetic dataset loading, combination-exclusive splitting, and spectral augmentation."""

from __future__ import annotations

import warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from pgiu.config import AugmentationConfig, DatasetConfig
from pgiu.utils import make_progress


class SpectralDataset(Dataset):
    """Memory-mapped dataset returning (noisy_spectrum, clean_spectrum, linear_rgb, abundance)."""

    def __init__(
        self,
        spectra_file: str | Path,
        clean_spectra_file: str | Path,
        rgb_file: str | Path,
        abundance_file: str | Path,
        indices: np.ndarray,
        hsi_bands: int = 28,
        rgb_channels: int = 3,
        num_pigments: int = 27,
    ) -> None:
        self.spectra = np.load(spectra_file, mmap_mode="r")
        self.clean_spectra = np.load(clean_spectra_file, mmap_mode="r")
        self.rgb = np.load(rgb_file, mmap_mode="r")
        self.abundance = np.load(abundance_file, mmap_mode="r")
        self.indices = np.asarray(indices, dtype=np.int64)

        self.hsi_bands = int(hsi_bands)
        self.rgb_channels = int(rgb_channels)
        self.num_pigments = int(num_pigments)
        self._validate_shapes()

    def _validate_shapes(self) -> None:
        n_samples = self.spectra.shape[0]
        if self.clean_spectra.shape[0] != n_samples:
            raise ValueError("Sample count mismatch between spectra and clean_spectra.")
        if self.rgb.shape[0] != n_samples:
            raise ValueError("Sample count mismatch between spectra and rgb.")
        if self.abundance.shape[0] != n_samples:
            raise ValueError("Sample count mismatch between spectra and abundance.")
        if self.spectra.shape[1] != self.hsi_bands or self.clean_spectra.shape[1] != self.hsi_bands:
            raise ValueError(f"Expected {self.hsi_bands} spectral bands.")
        if self.rgb.shape[1] != self.rgb_channels:
            raise ValueError(f"Expected {self.rgb_channels} RGB channels.")
        if self.abundance.shape[1] != self.num_pigments:
            raise ValueError(f"Expected {self.num_pigments} pigment abundance channels.")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        real_idx = int(self.indices[idx])
        spectrum = np.asarray(self.spectra[real_idx], dtype=np.float32).copy()
        clean_spectrum = np.asarray(self.clean_spectra[real_idx], dtype=np.float32).copy()
        rgb = np.asarray(self.rgb[real_idx], dtype=np.float32).copy()
        abundance = np.asarray(self.abundance[real_idx], dtype=np.float32).copy()
        return (
            torch.from_numpy(spectrum),
            torch.from_numpy(clean_spectrum),
            torch.from_numpy(rgb),
            torch.from_numpy(abundance),
        )


class DatasetManager:
    """Handle dataset validation, combination-exclusive splitting, standardization stats, and loaders."""

    def __init__(
        self,
        synthetic_dir: str | Path,
        dataset_config: DatasetConfig,
        device: torch.device,
        k_file: str | Path | None = None,
        s_file: str | Path | None = None,
    ) -> None:
        self.synthetic_dir = Path(synthetic_dir)
        self.spectra_file = self.synthetic_dir / "spectra.npy"
        self.clean_spectra_file = self.synthetic_dir / "clean_spectra.npy"
        self.rgb_file = self.synthetic_dir / "rgb.npy"
        self.abundance_file = self.synthetic_dir / "abundance.npy"
        self.k_file = Path(k_file) if k_file is not None else None
        self.s_file = Path(s_file) if s_file is not None else None
        self.config = dataset_config
        self.device = device
        self.pin_memory = device.type == "cuda"

    def check_files(self) -> None:
        """Verify all required dataset files exist."""
        required = [self.spectra_file, self.clean_spectra_file, self.rgb_file, self.abundance_file]
        if self.k_file is not None:
            required.append(self.k_file)
        if self.s_file is not None:
            required.append(self.s_file)
        for path in required:
            if not path.exists():
                raise FileNotFoundError(f"Missing required file: {path}")

    def load_memmaps(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Open synthetic arrays as read-only memory maps."""
        return (
            np.load(self.spectra_file, mmap_mode="r"),
            np.load(self.clean_spectra_file, mmap_mode="r"),
            np.load(self.rgb_file, mmap_mode="r"),
            np.load(self.abundance_file, mmap_mode="r"),
        )

    def validate_data(
        self,
        spectra: np.ndarray,
        clean_spectra: np.ndarray,
        rgb: np.ndarray,
        abundance: np.ndarray,
    ) -> None:
        """Check consistency across dataset array shapes."""
        n = spectra.shape[0]
        if spectra.shape != (n, self.config.hsi_bands):
            raise ValueError(f"spectra shape={spectra.shape}, expected {(n, self.config.hsi_bands)}")
        if clean_spectra.shape != (n, self.config.hsi_bands):
            raise ValueError(f"clean_spectra shape={clean_spectra.shape}, expected {(n, self.config.hsi_bands)}")
        if rgb.shape != (n, self.config.rgb_channels):
            raise ValueError(f"rgb shape={rgb.shape}, expected {(n, self.config.rgb_channels)}")
        if abundance.shape != (n, self.config.num_pigments):
            raise ValueError(f"abundance shape={abundance.shape}, expected {(n, self.config.num_pigments)}")

    def get_combination_groups(self, abundance_memmap: np.ndarray) -> dict[tuple[int, ...], list[int]]:
        """Group sample indices by their set of active pigment channels."""
        groups: dict[tuple[int, ...], list[int]] = {}
        n_samples = abundance_memmap.shape[0]
        threshold = self.config.group_threshold
        chunk_size = self.config.group_chunk_size

        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            batch = np.asarray(abundance_memmap[start:end])
            active = batch > threshold
            for local_idx in range(batch.shape[0]):
                global_idx = start + local_idx
                combination = tuple(np.flatnonzero(active[local_idx]).tolist())
                if not combination:
                    raise ValueError(f"Sample {global_idx} has no active pigment above {threshold}.")
                groups.setdefault(combination, []).append(global_idx)

        return groups

    def split_combination_groups(
        self,
        abundance_memmap: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, list[list[int]]]]:
        """Split single-pigment samples stratified and multi-pigment combinations exclusively."""
        total_ratio = self.config.train_ratio + self.config.val_ratio + self.config.test_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

        groups = self.get_combination_groups(abundance_memmap)
        rng = np.random.default_rng(self.config.seed)

        grouped_by_size: dict[int, list[tuple[int, ...]]] = {}
        for combination in groups:
            grouped_by_size.setdefault(len(combination), []).append(combination)

        train_indices: list[int] = []
        val_indices: list[int] = []
        test_indices: list[int] = []
        split_group_info: dict[str, list[list[int]]] = {"train": [], "val": [], "test": []}

        for n_pigments in sorted(grouped_by_size):
            combination_list = grouped_by_size[n_pigments]
            if n_pigments == 1:
                for combination in combination_list:
                    sample_indices = list(groups[combination])
                    rng.shuffle(sample_indices)
                    n_s = len(sample_indices)
                    if n_s < 3:
                        train_indices.extend(sample_indices)
                        split_group_info["train"].append(list(combination))
                        if n_s == 2:
                            warnings.warn(
                                f"Pure pigment {combination} has only {n_s} samples; assigned to train.",
                                RuntimeWarning,
                            )
                        continue

                    n_train_s = max(1, int(n_s * self.config.train_ratio))
                    n_val_s = max(1, int(n_s * self.config.val_ratio))
                    while n_s - n_train_s - n_val_s < 1 and n_train_s > 1:
                        n_train_s -= 1
                    if n_s - n_train_s - n_val_s < 1:
                        n_val_s = max(0, n_s - n_train_s - 1)

                    train_indices.extend(sample_indices[:n_train_s])
                    val_indices.extend(sample_indices[n_train_s : n_train_s + n_val_s])
                    test_indices.extend(sample_indices[n_train_s + n_val_s :])
                    split_group_info["train"].append(list(combination))
                    split_group_info["val"].append(list(combination))
                    split_group_info["test"].append(list(combination))
            else:
                rng.shuffle(combination_list)
                n_groups = len(combination_list)
                if n_groups < 3:
                    for combination in combination_list:
                        train_indices.extend(groups[combination])
                        split_group_info["train"].append(list(combination))
                    warnings.warn(
                        f"{n_pigments}-pigment combinations have only {n_groups} groups; assigned to train.",
                        RuntimeWarning,
                    )
                    continue

                n_train = max(1, int(n_groups * self.config.train_ratio))
                n_val = max(1, int(n_groups * self.config.val_ratio))
                while n_groups - n_train - n_val < 1 and n_train > 1:
                    n_train -= 1
                if n_groups - n_train - n_val < 1:
                    n_val = max(0, n_groups - n_train - 1)

                for combination in combination_list[:n_train]:
                    train_indices.extend(groups[combination])
                    split_group_info["train"].append(list(combination))
                for combination in combination_list[n_train : n_train + n_val]:
                    val_indices.extend(groups[combination])
                    split_group_info["val"].append(list(combination))
                for combination in combination_list[n_train + n_val :]:
                    test_indices.extend(groups[combination])
                    split_group_info["test"].append(list(combination))

        set_train, set_val, set_test = set(train_indices), set(val_indices), set(test_indices)
        if (set_train & set_val) or (set_train & set_test) or (set_val & set_test):
            raise RuntimeError("Sample overlap detected across train/val/test splits.")
        if len(train_indices) + len(val_indices) + len(test_indices) != abundance_memmap.shape[0]:
            raise RuntimeError("Split index total does not match dataset sample count.")

        rng.shuffle(train_indices)
        rng.shuffle(val_indices)
        rng.shuffle(test_indices)

        self._check_split_leakage(split_group_info)
        return (
            np.asarray(train_indices, dtype=np.int64),
            np.asarray(val_indices, dtype=np.int64),
            np.asarray(test_indices, dtype=np.int64),
            split_group_info,
        )

    @staticmethod
    def _check_split_leakage(split_group_info: dict[str, list[list[int]]]) -> None:
        """Ensure multi-pigment combinations are strictly disjoint across splits."""
        def to_mixture_set(items: list[list[int]]) -> set[tuple[int, ...]]:
            return {tuple(item) for item in items if len(item) >= 2}

        train_g = to_mixture_set(split_group_info["train"])
        val_g = to_mixture_set(split_group_info["val"])
        test_g = to_mixture_set(split_group_info["test"])
        if train_g & val_g or train_g & test_g or val_g & test_g:
            raise RuntimeError("Multi-pigment combination leakage detected between splits.")

    def calculate_statistics(
        self,
        data_file: str | Path,
        indices: np.ndarray,
        channels: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute per-channel mean and standard deviation using training indices only."""
        data = np.load(data_file, mmap_mode="r")
        sum_x = np.zeros(channels, dtype=np.float64)
        sum_x2 = np.zeros(channels, dtype=np.float64)
        count = 0
        total = len(indices)
        chunk_size = self.config.statistics_chunk_size

        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            batch = np.asarray(data[indices[start:end]], dtype=np.float64)
            sum_x += batch.sum(axis=0)
            sum_x2 += (batch ** 2).sum(axis=0)
            count += batch.shape[0]
            print(f"\r  Computing statistics {make_progress(end, total)}", end="")
        print()

        mean = sum_x / count
        variance = np.maximum(sum_x2 / count - mean ** 2, 1e-12)
        std = np.sqrt(variance)
        return mean.astype(np.float32), std.astype(np.float32)

    def create_loaders(
        self,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        test_idx: np.ndarray,
    ) -> tuple[DataLoader, DataLoader, DataLoader]:
        """Create PyTorch DataLoaders for training, validation, and testing."""
        common = dict(
            spectra_file=self.spectra_file,
            clean_spectra_file=self.clean_spectra_file,
            rgb_file=self.rgb_file,
            abundance_file=self.abundance_file,
            hsi_bands=self.config.hsi_bands,
            rgb_channels=self.config.rgb_channels,
            num_pigments=self.config.num_pigments,
        )
        train_dataset = SpectralDataset(indices=train_idx, **common)
        val_dataset = SpectralDataset(indices=val_idx, **common)
        test_dataset = SpectralDataset(indices=test_idx, **common)

        generator = torch.Generator()
        generator.manual_seed(self.config.seed)

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=self.pin_memory,
            generator=generator,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=self.pin_memory,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=self.pin_memory,
        )
        return train_loader, val_loader, test_loader


class SpectralAugmentor:
    """Apply gain, offset, Gaussian noise, and smooth response variations during training."""

    def __init__(self, config: AugmentationConfig) -> None:
        self.config = config

    def __call__(self, spectra: torch.Tensor) -> torch.Tensor:
        if not self.config.enabled or self.config.probability <= 0.0:
            return spectra

        batch_size, n_bands = spectra.shape
        device = spectra.device
        apply_mask = torch.rand(batch_size, device=device) < self.config.probability
        if not torch.any(apply_mask):
            return spectra

        augmented = spectra.clone()
        indices = torch.nonzero(apply_mask, as_tuple=False).squeeze(1)
        x = augmented[indices]
        n_aug = x.shape[0]

        gain = torch.empty(n_aug, 1, device=device).uniform_(self.config.gain_min, self.config.gain_max)
        offset = torch.empty(n_aug, 1, device=device).uniform_(self.config.offset_min, self.config.offset_max)
        x = x * gain + offset

        t = torch.linspace(-1.0, 1.0, n_bands, device=device, dtype=x.dtype)
        tilt = torch.empty(n_aug, 1, device=device).uniform_(self.config.tilt_min, self.config.tilt_max)
        x = x + tilt * t.unsqueeze(0)

        noise_sigma = torch.empty(n_aug, 1, device=device).uniform_(self.config.noise_min, self.config.noise_max)
        x = x + torch.randn_like(x) * noise_sigma

        self._apply_response_variation(x, n_bands)
        augmented[indices] = torch.clamp(x, 0.0, 1.0)
        return augmented

    def _apply_response_variation(self, spectra: torch.Tensor, n_bands: int) -> None:
        device = spectra.device
        response_mask = torch.rand(spectra.shape[0], device=device) < self.config.response_probability
        if not torch.any(response_mask):
            return

        indices = torch.nonzero(response_mask, as_tuple=False).squeeze(1)
        knots = torch.empty(len(indices), self.config.response_knots, device=device).uniform_(
            self.config.response_min,
            self.config.response_max,
        )
        response_curve = F.interpolate(
            knots.unsqueeze(1),
            size=n_bands,
            mode="linear",
            align_corners=True,
        ).squeeze(1)
        spectra[indices] *= response_curve
