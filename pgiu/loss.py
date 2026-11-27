"""Composite physics-guided training loss for the prior encoding network."""

from __future__ import annotations

import torch

from pgiu.config import LossConfig


class UnmixingLoss:
    """Compute abundance, KM spectral reconstruction, cosine shape, and linear RGB losses."""

    def __init__(self, config: LossConfig | None = None) -> None:
        self.config = config or LossConfig()

    def abundance_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute abundance MSE + lambda_mae * MAE."""
        mse = torch.mean((pred - target) ** 2)
        mae = torch.mean(torch.abs(pred - target))
        return mse + self.config.lambda_mae * mae

    def spectral_reconstruction_loss(
        self,
        pred_spectrum: torch.Tensor,
        true_spectrum: torch.Tensor,
    ) -> torch.Tensor:
        """Compute MSE between KM-reconstructed and ground-truth reflectance spectra."""
        return torch.mean((pred_spectrum - true_spectrum) ** 2)

    def spectral_shape_loss(
        self,
        pred_spectrum: torch.Tensor,
        true_spectrum: torch.Tensor,
    ) -> torch.Tensor:
        """Compute cosine shape loss with norm floor protection for dark spectra."""
        floor = float(getattr(self.config, "shape_norm_floor", 0.05))
        pred_norm = torch.clamp(
            torch.sqrt(torch.sum(pred_spectrum ** 2, dim=1, keepdim=True) + self.config.epsilon),
            min=floor,
        )
        true_norm = torch.clamp(
            torch.sqrt(torch.sum(true_spectrum ** 2, dim=1, keepdim=True) + self.config.epsilon),
            min=floor,
        )
        cosine = torch.sum((pred_spectrum / pred_norm) * (true_spectrum / true_norm), dim=1)
        return torch.mean(1.0 - torch.clamp(cosine, -1.0, 1.0))

    def rgb_reconstruction_loss(
        self,
        pred_rgb: torch.Tensor,
        true_rgb: torch.Tensor,
    ) -> torch.Tensor:
        """Compute MSE in linear RGB space."""
        return torch.mean((pred_rgb - true_rgb) ** 2)

    def total_loss(
        self,
        pred_abundance: torch.Tensor,
        target_abundance: torch.Tensor,
        pred_spectrum: torch.Tensor,
        target_spectrum: torch.Tensor,
        pred_rgb: torch.Tensor,
        target_rgb: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Combine abundance and differentiable physical observation losses."""
        loss_abundance = self.abundance_loss(pred_abundance, target_abundance)
        loss_spectral = self.spectral_reconstruction_loss(pred_spectrum, target_spectrum)
        loss_shape = self.spectral_shape_loss(pred_spectrum, target_spectrum)
        loss_rgb = self.rgb_reconstruction_loss(pred_rgb, target_rgb)

        total = (
            loss_abundance
            + self.config.lambda_spectral * loss_spectral
            + self.config.lambda_shape * loss_shape
            + self.config.lambda_rgb * loss_rgb
        )
        return {
            "loss": total,
            "abundance_loss": loss_abundance,
            "spectral_loss": loss_spectral,
            "shape_loss": loss_shape,
            "rgb_loss": loss_rgb,
        }
