"""
Step 2: Train
==============
Trains the compression head + policy network. VAE encoder stays frozen.

Usage:
    python scripts/train.py
    python scripts/train.py --config configs/default.yaml --epochs 200
"""

import argparse
import os
import sys
import time
import yaml
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import OrchardNavModel
from data import OrchardDataset


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def train(config: dict):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Data ────────────────────────────────────────────────────────────
    data_cfg = config["data"]
    deploy_cfg = config["deploy"]

    train_dataset = OrchardDataset(
        data_dir=data_cfg["processed_dir"],
        max_linear_vel=deploy_cfg["max_linear_vel"],
        max_angular_vel=deploy_cfg["max_angular_vel"],
        image_size=config["vae"]["image_size"],
        split="train",
        val_split=data_cfg["val_split"],
    )
    val_dataset = OrchardDataset(
        data_dir=data_cfg["processed_dir"],
        max_linear_vel=deploy_cfg["max_linear_vel"],
        max_angular_vel=deploy_cfg["max_angular_vel"],
        image_size=config["vae"]["image_size"],
        split="val",
        val_split=data_cfg["val_split"],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=data_cfg["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=data_cfg["num_workers"],
        pin_memory=True,
    )

    # ── Model ───────────────────────────────────────────────────────────
    model = OrchardNavModel(
        vae_model_id=config["vae"]["model_id"],
        latent_dim=config["compression"]["latent_dim"],
        action_dim=config["policy"]["action_dim"],
        extra_dim=config["policy"]["extra_dim"],
        hidden_dim=config["policy"]["hidden_dim"],
    ).to(device)

    # ── Optimizer (only trainable params) ───────────────────────────────
    train_cfg = config["training"]
    optimizer = torch.optim.AdamW(
        model.get_trainable_params(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=train_cfg["epochs"], eta_min=1e-6
    )

    # ── Checkpointing ──────────────────────────────────────────────────
    ckpt_dir = train_cfg["checkpoint_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    best_val_loss = float("inf")

    # ── Training loop ──────────────────────────────────────────────────
    print(f"\nStarting training for {train_cfg['epochs']} epochs...")
    print(f"  Train: {len(train_dataset)} samples | Val: {len(val_dataset)} samples")
    print(f"  Batch: {train_cfg['batch_size']} | LR: {train_cfg['lr']}\n")

    for epoch in range(1, train_cfg["epochs"] + 1):
        # ── Train ───────────────────────────────────────────────────
        model.train()
        # Keep VAE in eval mode (frozen batchnorm etc.)
        model.vae_encoder.eval()

        train_loss = 0.0
        t0 = time.time()

        for images, target_actions in tqdm(
            train_loader, desc=f"Epoch {epoch}/{train_cfg['epochs']} [train]",
            leave=False
        ):
            images = images.to(device)
            target_actions = target_actions.to(device)

            predicted_actions = model(images)
            loss = F.mse_loss(predicted_actions, target_actions)

            optimizer.zero_grad()
            loss.backward()
            if train_cfg["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.get_trainable_params(), train_cfg["grad_clip"]
                )
            optimizer.step()

            train_loss += loss.item() * images.size(0)

        train_loss /= len(train_dataset)
        scheduler.step()

        # ── Validate ────────────────────────────────────────────────
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for images, target_actions in val_loader:
                images = images.to(device)
                target_actions = target_actions.to(device)
                predicted_actions = model(images)
                loss = F.mse_loss(predicted_actions, target_actions)
                val_loss += loss.item() * images.size(0)

        val_loss /= len(val_dataset)
        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]

        print(f"Epoch {epoch:3d} | "
              f"train_loss: {train_loss:.6f} | "
              f"val_loss: {val_loss:.6f} | "
              f"lr: {lr:.2e} | "
              f"time: {elapsed:.1f}s")

        # ── Save ────────────────────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_trainable(os.path.join(ckpt_dir, "best.pt"))

        if epoch % train_cfg["save_every"] == 0:
            model.save_trainable(
                os.path.join(ckpt_dir, f"epoch_{epoch:04d}.pt")
            )

    print(f"\nTraining complete. Best val loss: {best_val_loss:.6f}")
    print(f"Best checkpoint: {ckpt_dir}/best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.epochs:
        config["training"]["epochs"] = args.epochs

    train(config)
