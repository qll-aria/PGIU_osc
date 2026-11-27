"""Stage 4: Edge-preserving spatial regularization guided by registered sRGB."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class EdgePreservingRegularizer:
    """Eight-neighbor RGB-guided iterative spatial regularizer preserving simplex constraints."""

    def __init__(
        self,
        iterations: int = 5,
        strength: float = 0.20,
        rgb_sigma: float = 0.08,
        device: torch.device | None = None,
    ) -> None:
        self.iterations = int(iterations)
        self.strength = float(strength)
        self.rgb_sigma = float(rgb_sigma)
        self.device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def regularize(self, abundance_map: np.ndarray, rgb_guide: np.ndarray) -> np.ndarray:
        """Apply damped 8-neighbor sRGB-guided diffusion and simplex renormalization."""
        h, w, _ = abundance_map.shape
        if self.iterations <= 0 or self.strength <= 0.0:
            return np.asarray(abundance_map, dtype=np.float32)

        a_t = torch.from_numpy(abundance_map).float().to(self.device).permute(2, 0, 1).unsqueeze(0)
        g_t = torch.from_numpy(rgb_guide).float().to(self.device).permute(2, 0, 1).unsqueeze(0)

        offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        diag_w = 1.0 / 1.41421356
        dist_weights = [1.0, 1.0, 1.0, 1.0, diag_w, diag_w, diag_w, diag_w]
        sigma_sq_2 = max(2.0 * (self.rgb_sigma ** 2), 1e-6)

        g_pad = F.pad(g_t, (1, 1, 1, 1), mode="replicate")
        shifts_weights = []
        for (dy, dx), dw in zip(offsets, dist_weights):
            g_shift = g_pad[:, :, 1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx]
            color_dist_sq = torch.sum((g_t - g_shift) ** 2, dim=1, keepdim=True)
            shifts_weights.append(torch.exp(-color_dist_sq / sigma_sq_2) * dw)

        weight_sum = sum(shifts_weights) + 1e-8

        for _ in range(self.iterations):
            a_pad = F.pad(a_t, (1, 1, 1, 1), mode="replicate")
            delta = torch.zeros_like(a_t)
            for (dy, dx), weight in zip(offsets, shifts_weights):
                a_shift = a_pad[:, :, 1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx]
                delta += weight * (a_shift - a_t)

            a_t = a_t + self.strength * (delta / weight_sum)
            a_t = torch.clamp(a_t, min=0.0)
            a_t = a_t / (torch.sum(a_t, dim=1, keepdim=True) + 1e-8)

        return a_t.squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.float32)
