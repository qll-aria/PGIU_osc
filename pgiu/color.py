"""Colorimetry utilities: sRGB gamma transforms and CIE 1931 / D65 spectral integration."""

from __future__ import annotations

import numpy as np
import torch
from scipy.interpolate import interp1d

from pgiu.color_standards import CIE1931_2DEG, ILLUMINANT_D65
from pgiu.config import PhysicsConfig


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Convert normalized sRGB values in [0, 1] to linear RGB."""
    rgb_arr = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    return np.where(
        rgb_arr <= 0.04045,
        rgb_arr / 12.92,
        np.power((rgb_arr + 0.055) / 1.055, 2.4),
    ).astype(np.float32)


def linear_to_srgb_np(
    rgb_linear: np.ndarray,
    gamma_threshold: float = 0.0031308,
    gamma_a: float = 0.055,
    gamma: float = 2.4,
) -> np.ndarray:
    """Encode linear RGB values to sRGB in NumPy."""
    rgb_arr = np.asarray(rgb_linear, dtype=np.float32)
    return np.where(
        rgb_arr > gamma_threshold,
        (1.0 + gamma_a) * np.power(np.maximum(rgb_arr, 1e-8), 1.0 / gamma) - gamma_a,
        12.92 * rgb_arr,
    ).astype(np.float32)


def linear_to_srgb_torch(
    rgb_linear: torch.Tensor,
    gamma_threshold: float = 0.0031308,
    gamma_a: float = 0.055,
    gamma: float = 2.4,
) -> torch.Tensor:
    """Differentiable sRGB transfer function in PyTorch with gradient-safe floor."""
    safe_lin = torch.clamp(rgb_linear, min=1e-7, max=1.0)
    return torch.where(
        rgb_linear > gamma_threshold,
        (1.0 + gamma_a) * torch.pow(safe_lin, 1.0 / gamma) - gamma_a,
        12.92 * rgb_linear,
    )


def linear_interpolation_matrix(
    source_wavelengths: np.ndarray,
    target_wavelengths: np.ndarray,
) -> np.ndarray:
    """Construct the matrix equivalent of 1D linear interpolation across wavelengths."""
    src = np.asarray(source_wavelengths, dtype=np.float64)
    tgt = np.asarray(target_wavelengths, dtype=np.float64)
    matrix = np.zeros((src.shape[0], tgt.shape[0]), dtype=np.float64)

    for index, target in enumerate(tgt):
        if target <= src[0]:
            matrix[0, index] = 1.0
            continue
        if target >= src[-1]:
            matrix[-1, index] = 1.0
            continue
        right = int(np.searchsorted(src, target))
        left = right - 1
        x0 = src[left]
        x1 = src[right]
        weight_right = (target - x0) / (x1 - x0)
        matrix[left, index] = 1.0 - weight_right
        matrix[right, index] = weight_right

    return matrix


def build_spectral_to_xyz_matrix(
    wavelengths: np.ndarray,
    cie_raw: np.ndarray = CIE1931_2DEG,
    illuminant_raw: np.ndarray = ILLUMINANT_D65,
) -> np.ndarray:
    """Precompute the (B, 3) projection matrix from reflectance bands to CIE XYZ."""
    wl = np.asarray(wavelengths, dtype=np.float64)
    cie_arr = np.asarray(cie_raw, dtype=np.float64)
    illum_arr = np.asarray(illuminant_raw, dtype=np.float64)

    cie_wl = cie_arr[:, 0]
    illum_wl = illum_arr[:, 0]
    illum_vals = illum_arr[:, 1:]

    overlap_min = max(wl[0], cie_wl[0], illum_wl[0])
    overlap_max = min(wl[-1], cie_wl[-1], illum_wl[-1])
    cie_mask = (cie_wl >= overlap_min) & (cie_wl <= overlap_max)
    target_wl = cie_wl[cie_mask]
    if target_wl.size < 2:
        raise ValueError("Insufficient wavelength overlap between spectrum and CIE/illuminant tables.")

    cie_response = cie_arr[cie_mask, 1:4]
    illum_resampled = np.column_stack(
        [np.interp(target_wl, illum_wl, illum_vals[:, col]) for col in range(illum_vals.shape[1])]
    )
    norm_factor = float(np.mean(illum_resampled.T @ cie_response))
    if norm_factor <= 0.0:
        raise ValueError(f"Invalid CIE normalization factor: {norm_factor}")

    interp_matrix = linear_interpolation_matrix(wl, target_wl)
    weighted_response = illum_resampled[:, 0, None] * cie_response / norm_factor
    return (interp_matrix @ weighted_response).astype(np.float32)


class SpectralColorConverter:
    """Convert reflectance spectra to linear RGB or sRGB using embedded CIE 1931 and D65 curves."""

    def __init__(self, physics_config: PhysicsConfig | None = None) -> None:
        self.config = physics_config or PhysicsConfig()
        self.cie1931raw = CIE1931_2DEG.astype(np.float32)
        self.illuminantraw = ILLUMINANT_D65.astype(np.float32)
        self.xyz_to_rgb_matrix = np.asarray(self.config.xyz_to_rgb, dtype=np.float32)

    def resample_wavelengths(
        self,
        spectral_reflection: np.ndarray,
        wavelengths: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Linearly resample reflectance spectra onto the overlapping 5 nm CIE grid."""
        cie_wl = self.cie1931raw[:, 0]
        overlap_min = max(wavelengths[0], cie_wl[0], self.illuminantraw[0, 0])
        overlap_max = min(wavelengths[-1], cie_wl[-1], self.illuminantraw[-1, 0])
        target_wl = cie_wl[(cie_wl >= overlap_min) & (cie_wl <= overlap_max)]
        if target_wl.size < 2:
            raise ValueError("Insufficient wavelength overlap between spectrum and CIE/illuminant tables.")
        interpolator = interp1d(wavelengths, spectral_reflection, kind="linear", axis=-1)
        return interpolator(target_wl).astype(np.float32), target_wl.astype(np.float32)

    def xyz_to_rgb(self, xyz: np.ndarray) -> np.ndarray:
        """Transform CIE XYZ coordinates to linear RGB."""
        original_shape = xyz.shape
        rgb_2d = (self.xyz_to_rgb_matrix @ xyz.reshape(-1, 3).T).T
        return rgb_2d.reshape(original_shape)

    def convert(
        self,
        spectral_reflection: np.ndarray,
        wavelengths: np.ndarray,
        apply_gamma: bool | None = None,
    ) -> np.ndarray:
        """Integrate reflectance spectra with D65 and CIE 1931 CMFs to sRGB (or linear RGB)."""
        resampled, wl = self.resample_wavelengths(
            np.asarray(spectral_reflection, dtype=np.float32),
            np.asarray(wavelengths, dtype=np.float32),
        )
        cie_mask = (self.cie1931raw[:, 0] >= wl[0]) & (self.cie1931raw[:, 0] <= wl[-1])
        cie_resp = self.cie1931raw[cie_mask, 1:4]
        ill_vals = np.column_stack(
            [
                np.interp(wl, self.illuminantraw[:, 0], self.illuminantraw[:, col])
                for col in range(1, self.illuminantraw.shape[1])
            ]
        )
        norm_factor = np.mean(ill_vals.T @ cie_resp)
        spec_norm = resampled * ill_vals[:, 0] / norm_factor
        xyz = spec_norm @ cie_resp
        rgb_linear = np.clip(self.xyz_to_rgb(xyz), 0.0, 1.0)
        use_gamma = self.config.apply_gamma if apply_gamma is None else apply_gamma
        if use_gamma:
            return linear_to_srgb_np(
                rgb_linear,
                gamma_threshold=self.config.gamma_threshold,
                gamma_a=self.config.gamma_a,
                gamma=self.config.gamma,
            )
        return rgb_linear.astype(np.float32)
