"""Stage 3: Physics-guided iterative inversion through differentiable KM and CIE color operators."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from pgiu.color import linear_to_srgb_torch
from pgiu.physics import KMForwardModel, km_reflectance


class PhysicsGuidedInverter:
    """Solve pixel abundances within pruned Top-K support and a per-pixel brightness factor alpha."""

    def __init__(
        self,
        km_forward_model: KMForwardModel,
        device: torch.device,
        top_k: int = 4,
        num_iterations: int = 25,
        lr: float = 0.08,
        lambda_hsi: float = 0.2,
        lambda_reg: float = 0.05,
        lambda_alpha: float = 0.15,
    ) -> None:
        self.km = km_forward_model
        self.device = device
        self.top_k = int(top_k)
        self.num_iterations = int(num_iterations)
        self.lr = float(lr)
        self.lambda_hsi = float(lambda_hsi)
        self.lambda_reg = float(lambda_reg)
        self.lambda_alpha = float(lambda_alpha)

    def _safe_km_forward(self, abundance: torch.Tensor) -> torch.Tensor:
        return km_reflectance(
            abundance @ self.km.K,
            abundance @ self.km.S,
            k1=self.km.saunderson_k1,
            k2=self.km.saunderson_k2,
            epsilon=1e-7,
            apply_saunderson=self.km.apply_saunderson,
        )

    def invert_block(
        self,
        block_prior: np.ndarray,
        block_rgb_target: np.ndarray,
        block_hsi_target: np.ndarray,
        target_space: str = "srgb",
        allowed_mask: np.ndarray | None = None,
        lambda_set: float = 0.0,
        hard_mask: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Optimize abundances and per-pixel brightness alpha over a spatial tile."""
        if target_space not in ("srgb", "linear"):
            raise ValueError(f"target_space must be 'srgb' or 'linear', got {target_space!r}")

        h, w, num_p = block_prior.shape
        n_pixels = h * w
        a_prior = torch.from_numpy(block_prior.reshape(n_pixels, num_p)).to(self.device)
        rgb_tgt = torch.from_numpy(block_rgb_target.reshape(n_pixels, 3)).to(self.device)
        if target_space == "linear":
            rgb_tgt = linear_to_srgb_torch(torch.clamp(rgb_tgt, 0.0, 1.0))
        hsi_tgt = torch.from_numpy(block_hsi_target.reshape(n_pixels, -1)).to(self.device)

        # Restrict optimization to the intersection of active projected channels and Top-K
        active_mask = (a_prior > 1e-5).float()
        _, topk_inds = torch.topk(a_prior, min(self.top_k, num_p), dim=-1)
        k_mask = torch.zeros_like(a_prior).scatter_(-1, topk_inds, 1.0)
        combined_mask = active_mask * k_mask
        empty_rows = combined_mask.sum(dim=-1, keepdim=True) == 0
        combined_mask = torch.where(empty_rows, k_mask, combined_mask)

        if allowed_mask is None:
            set_out_mask = None
        else:
            am = torch.as_tensor(allowed_mask, dtype=torch.float32, device=self.device).reshape(1, -1)
            if am.shape[1] != num_p:
                raise ValueError(f"allowed_mask length {am.shape[1]} != num_pigments {num_p}")
            set_out_mask = 1.0 - am
            if hard_mask:
                combined_mask = combined_mask * am
                empty_rows = combined_mask.sum(dim=-1, keepdim=True) == 0
                combined_mask = torch.where(empty_rows, am.expand_as(combined_mask), combined_mask)

        spec_to_xyz = self.km.spectral_to_xyz
        xyz_to_rgb = self.km.xyz_to_rgb_matrix

        with torch.no_grad():
            r_prior = self._safe_km_forward(a_prior)
            alpha_0 = torch.clamp(
                torch.sum(r_prior * hsi_tgt, dim=-1, keepdim=True)
                / (torch.sum(r_prior ** 2, dim=-1, keepdim=True) + 1e-6),
                0.2,
                1.5,
            )

        logits = torch.nn.Parameter(torch.log(torch.clamp(a_prior, min=1e-4)))
        log_alpha = torch.nn.Parameter(torch.log(alpha_0))
        optimizer = torch.optim.Adam([logits, log_alpha], lr=self.lr)

        for _ in range(self.num_iterations):
            optimizer.zero_grad()
            a_curr = torch.softmax(logits + (1.0 - combined_mask) * (-100.0), dim=-1)
            alpha_curr = torch.exp(log_alpha).clamp(0.1, 2.0)

            r_pure = self._safe_km_forward(a_curr)
            r_scaled = r_pure * alpha_curr
            rgb_pred = linear_to_srgb_torch(torch.clamp(r_scaled @ spec_to_xyz @ xyz_to_rgb.T, 0.0, 1.0))

            loss = (
                F.mse_loss(rgb_pred, rgb_tgt)
                + self.lambda_hsi * F.mse_loss(r_scaled, hsi_tgt)
                + self.lambda_reg * F.mse_loss(a_curr, a_prior)
                + self.lambda_alpha * torch.mean((alpha_curr - 1.0) ** 2)
            )
            if set_out_mask is not None and lambda_set > 0.0:
                loss = loss + lambda_set * torch.mean((a_curr * set_out_mask).sum(dim=-1))

            loss.backward()
            optimizer.step()

        with torch.no_grad():
            a_final = torch.softmax(logits + (1.0 - combined_mask) * (-100.0), dim=-1)
            alpha_final = torch.exp(log_alpha).clamp(0.1, 2.0)

        return (
            a_final.reshape(h, w, num_p).cpu().numpy().astype(np.float32),
            alpha_final.reshape(h, w).cpu().numpy().astype(np.float32),
        )

    def fit_alpha_block(
        self,
        block_abundance: np.ndarray,
        block_alpha_seed: np.ndarray,
        block_rgb_target: np.ndarray,
        block_hsi_target: np.ndarray,
    ) -> np.ndarray:
        """Fit the auxiliary per-pixel brightness factor alpha with fixed final abundances."""
        h, w, num_p = block_abundance.shape
        n_pixels = h * w
        abundance = torch.from_numpy(block_abundance.reshape(n_pixels, num_p)).to(self.device)
        rgb_tgt = torch.from_numpy(block_rgb_target.reshape(n_pixels, 3)).to(self.device)
        hsi_tgt = torch.from_numpy(block_hsi_target.reshape(n_pixels, -1)).to(self.device)
        alpha_seed = torch.from_numpy(block_alpha_seed.reshape(n_pixels, 1)).to(self.device)

        spec_to_xyz = self.km.spectral_to_xyz
        xyz_to_rgb = self.km.xyz_to_rgb_matrix
        r_pure = self._safe_km_forward(abundance)

        log_alpha = torch.nn.Parameter(torch.log(alpha_seed.clamp(0.1, 2.0)))
        optimizer = torch.optim.Adam([log_alpha], lr=self.lr)

        for _ in range(self.num_iterations):
            optimizer.zero_grad()
            alpha = torch.exp(log_alpha).clamp(0.1, 2.0)
            r_scaled = r_pure * alpha
            rgb_pred = linear_to_srgb_torch(torch.clamp(r_scaled @ spec_to_xyz @ xyz_to_rgb.T, 0.0, 1.0))
            loss = (
                F.mse_loss(rgb_pred, rgb_tgt)
                + self.lambda_hsi * F.mse_loss(r_scaled, hsi_tgt)
                + self.lambda_alpha * torch.mean((alpha - 1.0) ** 2)
            )
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            alpha_final = torch.exp(log_alpha).clamp(0.1, 2.0)
        return alpha_final.reshape(h, w).cpu().numpy().astype(np.float32)
