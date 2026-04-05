"""
Step 3: Evaluate
=================
Loads a trained checkpoint and evaluates on the validation set.
Produces loss metrics and a visualization of predicted vs actual actions.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --checkpoint checkpoints/best.pt
"""

import argparse
import os
import sys
import yaml
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import OrchardNavModel
from data import OrchardDataset


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def evaluate(config: dict, checkpoint: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Data ────────────────────────────────────────────────────────────
    deploy_cfg = config["deploy"]
    val_dataset = OrchardDataset(
        data_dir=config["data"]["processed_dir"],
        max_linear_vel=deploy_cfg["max_linear_vel"],
        max_angular_vel=deploy_cfg["max_angular_vel"],
        image_size=config["vae"]["image_size"],
        split="val",
        val_split=config["data"]["val_split"],
    )
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # ── Model ───────────────────────────────────────────────────────────
    model = OrchardNavModel(
        vae_model_id=config["vae"]["model_id"],
        latent_dim=config["compression"]["latent_dim"],
        action_dim=config["policy"]["action_dim"],
        extra_dim=config["policy"]["extra_dim"],
        hidden_dim=config["policy"]["hidden_dim"],
    ).to(device)
    model.load_trainable(checkpoint)
    model.eval()

    # ── Run inference ───────────────────────────────────────────────────
    all_preds = []
    all_targets = []
    total_loss = 0.0

    with torch.no_grad():
        for images, target_actions in val_loader:
            images = images.to(device)
            target_actions = target_actions.to(device)

            preds = model(images)
            loss = F.mse_loss(preds, target_actions)
            total_loss += loss.item() * images.size(0)

            all_preds.append(preds.cpu())
            all_targets.append(target_actions.cpu())

    all_preds = torch.cat(all_preds).numpy()
    all_targets = torch.cat(all_targets).numpy()
    avg_loss = total_loss / len(val_dataset)

    # ── Metrics ─────────────────────────────────────────────────────────
    # Denormalize to real units
    max_lin = deploy_cfg["max_linear_vel"]
    max_ang = deploy_cfg["max_angular_vel"]

    lin_mae = np.mean(np.abs(all_preds[:, 0] - all_targets[:, 0])) * max_lin
    ang_mae = np.mean(np.abs(all_preds[:, 1] - all_targets[:, 1])) * max_ang

    print(f"\n── Evaluation Results ──")
    print(f"  Samples:         {len(val_dataset)}")
    print(f"  MSE Loss:        {avg_loss:.6f}")
    print(f"  Linear MAE:      {lin_mae:.4f} m/s")
    print(f"  Angular MAE:     {ang_mae:.4f} rad/s")

    # ── Visualization ───────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Linear velocity
    axes[0].scatter(all_targets[:, 0] * max_lin, all_preds[:, 0] * max_lin,
                    alpha=0.3, s=8)
    lims = [all_targets[:, 0].min() * max_lin, all_targets[:, 0].max() * max_lin]
    axes[0].plot(lims, lims, "r--", linewidth=1)
    axes[0].set_xlabel("Target linear vel (m/s)")
    axes[0].set_ylabel("Predicted linear vel (m/s)")
    axes[0].set_title(f"Linear Velocity (MAE: {lin_mae:.4f} m/s)")
    axes[0].set_aspect("equal")
    axes[0].grid(True, alpha=0.3)

    # Angular velocity
    axes[1].scatter(all_targets[:, 1] * max_ang, all_preds[:, 1] * max_ang,
                    alpha=0.3, s=8)
    lims = [all_targets[:, 1].min() * max_ang, all_targets[:, 1].max() * max_ang]
    axes[1].plot(lims, lims, "r--", linewidth=1)
    axes[1].set_xlabel("Target angular vel (rad/s)")
    axes[1].set_ylabel("Predicted angular vel (rad/s)")
    axes[1].set_title(f"Angular Velocity (MAE: {ang_mae:.4f} rad/s)")
    axes[1].set_aspect("equal")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs("logs", exist_ok=True)
    plt.savefig("logs/eval_scatter.png", dpi=150)
    print(f"  Plot saved:      logs/eval_scatter.png")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    ckpt = args.checkpoint or config["deploy"]["checkpoint"]
    evaluate(config, ckpt)
