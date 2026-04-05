"""
Compression Head
================
Small CNN + MLP that compresses the 32x32x4 VAE latent
into a compact vector for policy input.

32x32x4 → CNN → 4x4x128 → MLP → latent_dim
"""

import torch
import torch.nn as nn


class CompressionHead(nn.Module):
    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.latent_dim = latent_dim

        self.conv = nn.Sequential(
            # 32x32x4 → 16x16x32
            nn.Conv2d(4, 32, kernel_size=3, stride=2, padding=1),
            nn.LayerNorm([32, 16, 16]),
            nn.GELU(),

            # 16x16x32 → 8x8x64
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.LayerNorm([64, 8, 8]),
            nn.GELU(),

            # 8x8x64 → 4x4x128
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.LayerNorm([128, 4, 4]),
            nn.GELU(),
        )

        self.mlp = nn.Sequential(
            nn.Flatten(),                   # 128 * 4 * 4 = 2048
            nn.Linear(128 * 4 * 4, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, latent_dim),
        )

        param_count = sum(p.numel() for p in self.parameters())
        print(f"[Compression] {param_count:,} trainable params → {latent_dim}-d output")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 4, 32, 32) VAE latent
        Returns:
            (B, latent_dim) compact vector
        """
        return self.mlp(self.conv(x))
