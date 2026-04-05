"""
Full Orchard Navigation Model
===============================
Combines: FrozenVAEEncoder → CompressionHead → NavigationPolicy

Use this as the single entry point for training and inference.
"""

import torch
import torch.nn as nn

from .vae_encoder import FrozenVAEEncoder
from .compression_head import CompressionHead
from .policy import NavigationPolicy


class OrchardNavModel(nn.Module):
    def __init__(
        self,
        vae_model_id: str = "stabilityai/sd-vae-ft-mse",
        latent_dim: int = 128,
        action_dim: int = 2,
        extra_dim: int = 0,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.vae_encoder = FrozenVAEEncoder(vae_model_id)
        self.compression_head = CompressionHead(latent_dim)
        self.policy = NavigationPolicy(
            visual_dim=latent_dim,
            extra_dim=extra_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
        )

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        print(f"\n[Model] Total trainable: {trainable:,} | Frozen: {frozen:,}")

    def forward(
        self,
        images: torch.Tensor,
        extras: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            images: (B, 3, 256, 256) in [-1, 1]
            extras: (B, extra_dim) optional
        Returns:
            actions: (B, action_dim) in [-1, 1]
        """
        with torch.no_grad():
            vae_latent = self.vae_encoder(images)
        z = self.compression_head(vae_latent)
        actions = self.policy(z, extras)
        return actions

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Get just the compact latent (useful for debugging/visualization)."""
        with torch.no_grad():
            vae_latent = self.vae_encoder(images)
        return self.compression_head(vae_latent)

    def get_trainable_params(self):
        """Returns only the parameters that should be optimized."""
        return (
            list(self.compression_head.parameters()) +
            list(self.policy.parameters())
        )

    def save_trainable(self, path: str):
        """Save only the trainable parts (compression head + policy)."""
        torch.save({
            "compression_head": self.compression_head.state_dict(),
            "policy": self.policy.state_dict(),
        }, path)
        print(f"[Model] Saved trainable weights → {path}")

    def load_trainable(self, path: str):
        """Load trainable parts from checkpoint."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.compression_head.load_state_dict(ckpt["compression_head"])
        self.policy.load_state_dict(ckpt["policy"])
        print(f"[Model] Loaded trainable weights ← {path}")
