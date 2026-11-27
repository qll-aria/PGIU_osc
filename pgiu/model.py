"""Stage 1: Prior encoding network (1D-CNN + 3-level db4 SWT + bounded RGB gate + Pre-LN Transformer)."""

from __future__ import annotations

import numpy as np
import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F

from pgiu.config import ModelConfig, SWTConfig


class SWTBranch(nn.Module):
    """Multi-level stationary wavelet decomposition (SWT) branch with replicate padding."""

    def __init__(self, config: SWTConfig) -> None:
        super().__init__()
        self.config = config
        self.levels = int(config.levels)

        wavelet = pywt.Wavelet(config.wavelet)
        low = torch.tensor(wavelet.dec_lo, dtype=torch.float32).view(1, 1, -1)
        high = torch.tensor(wavelet.dec_hi, dtype=torch.float32).view(1, 1, -1)
        self.register_buffer("low_filter", low)
        self.register_buffer("high_filter", high)

        self.feature = nn.Sequential(
            nn.Conv1d(
                self.levels * 2,
                config.conv1_channels,
                kernel_size=config.conv1_kernel_size,
                padding=config.conv1_kernel_size // 2,
            ),
            nn.BatchNorm1d(config.conv1_channels),
            nn.GELU(),
            nn.Conv1d(
                config.conv1_channels,
                config.conv2_channels,
                kernel_size=config.conv2_kernel_size,
                padding=config.conv2_kernel_size // 2,
            ),
            nn.BatchNorm1d(config.conv2_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        approximation = x.unsqueeze(1)
        coefficients = []

        for level in range(self.levels):
            dilation = 2 ** level
            kernel_size = self.low_filter.shape[-1]
            effective_kernel = dilation * (kernel_size - 1) + 1
            total_pad = effective_kernel - 1
            pad_left = total_pad // 2
            pad_right = total_pad - pad_left

            # Replicate padding avoids artificial step discontinuities across spectrum endpoints
            padded = F.pad(approximation, (pad_left, pad_right), mode="replicate")
            low = F.conv1d(padded, self.low_filter, dilation=dilation)
            high = F.conv1d(padded, self.high_filter, dilation=dilation)

            coefficients.extend([low, high])
            approximation = low

        wavelet = torch.cat(coefficients, dim=1)
        wavelet = self.feature(wavelet)
        return wavelet.transpose(1, 2)


class SpectralUnmixingNet(nn.Module):
    """Prior encoding network mapping pixel spectra and linear RGB to simplex abundances."""

    def __init__(self, model_config: ModelConfig, swt_config: SWTConfig) -> None:
        super().__init__()
        self.config = model_config
        self.use_swt = bool(swt_config.enabled)

        self.conv = nn.Sequential(
            nn.Conv1d(
                1,
                model_config.conv1_channels,
                kernel_size=model_config.conv1_kernel_size,
                padding=model_config.conv1_kernel_size // 2,
            ),
            nn.BatchNorm1d(model_config.conv1_channels),
            nn.GELU(),
            nn.Conv1d(
                model_config.conv1_channels,
                model_config.conv2_channels,
                kernel_size=model_config.conv2_kernel_size,
                padding=model_config.conv2_kernel_size // 2,
            ),
            nn.BatchNorm1d(model_config.conv2_channels),
            nn.GELU(),
        )

        if self.use_swt:
            self.swt_branch = SWTBranch(swt_config)
            swt_dim = swt_config.conv2_channels
        else:
            swt_dim = 0

        self.fusion = nn.Linear(
            model_config.conv2_channels + swt_dim,
            model_config.fusion_dim,
        )
        if model_config.fusion_dim != model_config.transformer_dim:
            raise ValueError("fusion_dim must equal transformer_dim.")

        self.rgb_channel_attention = nn.Sequential(
            nn.Linear(3, model_config.rgb_attention_hidden_dim),
            nn.GELU(),
            nn.Linear(model_config.rgb_attention_hidden_dim, model_config.transformer_dim),
        )
        nn.init.zeros_(self.rgb_channel_attention[-1].weight)
        nn.init.zeros_(self.rgb_channel_attention[-1].bias)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_config.transformer_dim,
            nhead=model_config.transformer_heads,
            dim_feedforward=model_config.transformer_ff_dim,
            dropout=model_config.transformer_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=model_config.transformer_layers,
            enable_nested_tensor=False,
        )

        self.head = nn.Sequential(
            nn.Linear(model_config.transformer_dim, model_config.head_hidden_dim),
            nn.GELU(),
            nn.Dropout(model_config.head_dropout),
            nn.Linear(model_config.head_hidden_dim, model_config.num_pigments),
        )

    @staticmethod
    def sinusoidal_position_encoding(
        seq_len: int,
        d_model: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Generate parameter-free sinusoidal position encodings over spectral bands."""
        position = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, device=device, dtype=torch.float32)
            * (-np.log(10000.0) / d_model)
        )
        pe = torch.zeros(seq_len, d_model, device=device, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        return pe.to(dtype=dtype).unsqueeze(0)

    def forward(self, x_hsi: torch.Tensor, x_rgb: torch.Tensor) -> torch.Tensor:
        """Predict pigment prior abundance vector on the probability simplex."""
        x = self.conv(x_hsi.unsqueeze(1)).transpose(1, 2)

        if self.use_swt:
            wavelet = self.swt_branch(x_hsi)
            x = torch.cat([x, wavelet], dim=2)

        x = self.fusion(x)

        channel_gate = torch.tanh(self.rgb_channel_attention(x_rgb))
        channel_gate = channel_gate * float(self.config.rgb_attention_bound)
        dropout_probability = float(self.config.rgb_attention_dropout_probability)
        if self.training and dropout_probability > 0.0:
            keep_rgb = torch.rand(
                channel_gate.size(0), 1, device=channel_gate.device
            ) >= dropout_probability
            channel_gate = channel_gate * keep_rgb.to(dtype=channel_gate.dtype)
        x = x * (1.0 + channel_gate.unsqueeze(1))

        x = x + self.sinusoidal_position_encoding(x.size(1), x.size(2), x.device, x.dtype)
        tokens = self.transformer(x)
        logits = self.head(tokens[:, -1, :])
        return torch.softmax(logits, dim=1)

    def count_parameters(self) -> dict[str, int]:
        """Return total and per-module learnable parameter counts."""
        breakdown = {
            name: sum(p.numel() for p in module.parameters() if p.requires_grad)
            for name, module in self.named_children()
        }
        breakdown["total"] = sum(breakdown.values())
        return breakdown
