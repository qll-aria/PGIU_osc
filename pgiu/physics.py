"""Differentiable two-constant Kubelka-Munk forward model with Saunderson interface correction."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from pgiu.color import build_spectral_to_xyz_matrix
from pgiu.config import PhysicsConfig, SAUNDERSON_K1, SAUNDERSON_K2


def km_reflectance(
    K_mix: torch.Tensor | np.ndarray,
    S_mix: torch.Tensor | np.ndarray,
    k1: float | torch.Tensor = SAUNDERSON_K1,
    k2: float | torch.Tensor = SAUNDERSON_K2,
    epsilon: float = 1e-8,
    apply_saunderson: bool = True,
) -> torch.Tensor | np.ndarray:
    """Compute opaque KM reflectance using conjugate rationalization to prevent float32 cancellation."""
    if isinstance(K_mix, torch.Tensor):
        ratio = K_mix / (S_mix + epsilon)
        a = 1.0 + ratio
        radicand = torch.clamp(ratio * (2.0 + ratio), min=epsilon)
        r_internal = 1.0 / (a + torch.sqrt(radicand))
        if apply_saunderson:
            denom = torch.clamp(1.0 - k2 * r_internal, min=1e-6)
            return k1 + ((1.0 - k1) * (1.0 - k2) * r_internal) / denom
        return r_internal

    k_arr = np.asarray(K_mix, dtype=np.float32)
    s_arr = np.asarray(S_mix, dtype=np.float32)
    ratio = k_arr / np.maximum(s_arr, epsilon)
    a = 1.0 + ratio
    radicand = np.maximum(ratio * (2.0 + ratio), epsilon)
    r_internal = 1.0 / (a + np.sqrt(radicand))
    if apply_saunderson:
        denom = np.maximum(1.0 - k2 * r_internal, 1e-6)
        r_measured = k1 + ((1.0 - k1) * (1.0 - k2) * r_internal) / denom
        return np.clip(r_measured, 0.0, 1.0).astype(np.float32)
    return np.clip(r_internal, 0.0, 1.0).astype(np.float32)


def repair_invalid_ks(
    K: np.ndarray,
    S: np.ndarray,
    wavelengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate non-positive K/S entries across valid wavelengths for each pigment."""
    k_fixed = np.asarray(K, dtype=np.float32).copy()
    s_fixed = np.asarray(S, dtype=np.float32).copy()
    wl = np.asarray(wavelengths, dtype=np.float64)

    for index in range(k_fixed.shape[0]):
        valid_k = k_fixed[index] > 0
        if np.any(valid_k) and not np.all(valid_k):
            k_fixed[index, ~valid_k] = np.interp(wl[~valid_k], wl[valid_k], k_fixed[index, valid_k])
        valid_s = s_fixed[index] > 0
        if np.any(valid_s) and not np.all(valid_s):
            s_fixed[index, ~valid_s] = np.interp(wl[~valid_s], wl[valid_s], s_fixed[index, valid_s])

    return k_fixed.astype(np.float32), s_fixed.astype(np.float32)


class KMForwardModel(nn.Module):
    """Parameter-free differentiable two-constant KM + Saunderson + CIE linear RGB forward model."""

    def __init__(
        self,
        K: np.ndarray,
        S: np.ndarray,
        wavelengths: np.ndarray,
        physics_config: PhysicsConfig | None = None,
    ) -> None:
        super().__init__()
        cfg = physics_config or PhysicsConfig()
        k_arr = np.asarray(K, dtype=np.float32)
        s_arr = np.asarray(S, dtype=np.float32)
        wl_arr = np.asarray(wavelengths, dtype=np.float64)

        if k_arr.shape != s_arr.shape or k_arr.ndim != 2:
            raise ValueError(f"Mismatched K/S shapes: K={k_arr.shape}, S={s_arr.shape}")
        if wl_arr.shape[0] != k_arr.shape[1]:
            raise ValueError(f"wavelengths length {wl_arr.shape[0]} != bands {k_arr.shape[1]}")

        self.register_buffer("K", torch.tensor(k_arr, dtype=torch.float32))
        self.register_buffer("S", torch.tensor(s_arr, dtype=torch.float32))
        self.register_buffer("saunderson_k1", torch.tensor(cfg.saunderson_k1, dtype=torch.float32))
        self.register_buffer("saunderson_k2", torch.tensor(cfg.saunderson_k2, dtype=torch.float32))
        self.apply_saunderson = bool(cfg.apply_saunderson)
        self.epsilon = float(cfg.epsilon)

        spectral_to_xyz = build_spectral_to_xyz_matrix(wl_arr)
        self.register_buffer("spectral_to_xyz", torch.tensor(spectral_to_xyz, dtype=torch.float32))
        xyz_to_rgb = torch.tensor(cfg.xyz_to_rgb, dtype=torch.float32)
        self.register_buffer("xyz_to_rgb_matrix", xyz_to_rgb)

    @classmethod
    def from_files(
        cls,
        k_file: str | Path,
        s_file: str | Path,
        wavelength_file: str | Path,
        physics_config: PhysicsConfig | None = None,
        repair_invalid: bool = False,
    ) -> "KMForwardModel":
        """Load optical constants and wavelengths from .npy files."""
        K = np.load(k_file).astype(np.float32)
        S = np.load(s_file).astype(np.float32)
        wl = np.load(wavelength_file).astype(np.float64)
        if repair_invalid:
            K, S = repair_invalid_ks(K, S, wl)
        return cls(K, S, wl, physics_config=physics_config)

    def forward(self, abundance: torch.Tensor) -> torch.Tensor:
        """Compute FP32 reflectance spectra from simplex abundances."""
        abundance_fp32 = abundance.float()
        k_mix = abundance_fp32 @ self.K
        s_mix = abundance_fp32 @ self.S
        return km_reflectance(
            k_mix,
            s_mix,
            k1=self.saunderson_k1,
            k2=self.saunderson_k2,
            epsilon=self.epsilon,
            apply_saunderson=self.apply_saunderson,
        )

    def spectrum_to_rgb(self, spectrum: torch.Tensor, return_unclamped: bool = False) -> torch.Tensor:
        """Project reflectance spectra into linear RGB via precomputed CIE 1931 / D65 weights."""
        spec_fp32 = spectrum.float()
        xyz = spec_fp32 @ self.spectral_to_xyz
        rgb_linear = xyz @ self.xyz_to_rgb_matrix.T
        if return_unclamped:
            return rgb_linear
        return torch.clamp(rgb_linear, min=0.0, max=1.0)


class KMSpectralReconstructor:
    """NumPy-based two-constant KM + Saunderson reconstructor for full-frame spatial cubes."""

    def __init__(
        self,
        k_file: str | Path,
        s_file: str | Path,
        epsilon: float = 1e-8,
        apply_saunderson: bool = True,
        k1: float = SAUNDERSON_K1,
        k2: float = SAUNDERSON_K2,
    ) -> None:
        self.K = np.load(k_file).astype(np.float32)
        self.S = np.load(s_file).astype(np.float32)
        self.epsilon = float(epsilon)
        self.apply_saunderson = bool(apply_saunderson)
        self.k1 = float(k1)
        self.k2 = float(k2)

    def repair_invalid_values(self, wavelengths: np.ndarray) -> None:
        """Interpolate any non-positive K/S entries along the wavelength axis."""
        self.K, self.S = repair_invalid_ks(self.K, self.S, wavelengths)

    def reconstruct(self, abundance: np.ndarray) -> np.ndarray:
        """Reconstruct a (H, W, B) reflectance cube from a (H, W, K) abundance array."""
        k_mix = np.einsum("hwk,kb->hwb", abundance, self.K, optimize=True)
        s_mix = np.einsum("hwk,kb->hwb", abundance, self.S, optimize=True)
        return km_reflectance(
            k_mix,
            s_mix,
            k1=self.k1,
            k2=self.k2,
            epsilon=self.epsilon,
            apply_saunderson=self.apply_saunderson,
        )
