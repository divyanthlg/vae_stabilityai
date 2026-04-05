"""
Navigation Policy Network
==========================
MLP that maps compact visual latent (+ optional sensor data)
to Warthog velocity commands.

Output: [linear_vel, angular_vel] in [-1, 1] (scaled to real units at deploy time)
"""

import torch
import torch.nn as nn


class NavigationPolicy(nn.Module):
    def __init__(
        self,
        visual_dim: int = 128,
        extra_dim: int = 0,
        action_dim: int = 2,
        hidden_dim: int = 256,
    ):
        super().__init__()
        input_dim = visual_dim + extra_dim
        self.extra_dim = extra_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),
        )

        param_count = sum(p.numel() for p in self.parameters())
        print(f"[Policy] {param_count:,} trainable params — "
              f"input={input_dim}, action={action_dim}")

    def forward(
        self,
        visual_z: torch.Tensor,
        extras: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            visual_z: (B, visual_dim) from compression head
            extras:   (B, extra_dim)  optional IMU/heading/goal
        Returns:
            (B, action_dim) in [-1, 1]
        """
        if extras is not None:
            x = torch.cat([visual_z, extras], dim=-1)
        else:
            x = visual_z
        return self.net(x)
