"""
Frozen VAE Encoder
==================
Wraps the pretrained Stable Diffusion VAE encoder.
All weights are frozen — no gradients flow through here.
"""

import torch
import torch.nn as nn
from diffusers import AutoencoderKL


class FrozenVAEEncoder(nn.Module):
    def __init__(self, model_id: str = "stabilityai/sd-vae-ft-mse"):
        super().__init__()
        print(f"[VAE] Loading pretrained encoder from '{model_id}'...")
        vae = AutoencoderKL.from_pretrained(model_id, torch_dtype=torch.float32)

        self.encoder = vae.encoder
        self.quant_conv = vae.quant_conv
        self.scaling_factor = vae.config.scaling_factor

        # Freeze everything
        for param in self.parameters():
            param.requires_grad = False

        param_count = sum(p.numel() for p in self.parameters())
        print(f"[VAE] Loaded — {param_count:,} params (all frozen)")

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, 256, 256) normalized to [-1, 1]
        Returns:
            (B, 4, 32, 32) latent — deterministic (uses mean, not sampled)
        """
        h = self.encoder(x)
        moments = self.quant_conv(h)
        mean, _ = moments.chunk(2, dim=1)
        return mean * self.scaling_factor
