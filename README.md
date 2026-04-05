# Orchard Navigation — VAE + Policy Training Pipeline

BC and DAgger training pipeline for the Clearpath Warthog orchard navigation
project. Uses a frozen Stable Diffusion VAE encoder + trainable compression
head + policy MLP.

## Workflow

1. Collect data on the Warthog (see `orchard_navigation_rl_ws` repo)
2. Rsync data to this machine: `data/raw/` or `data/dagger_iterN/`
3. Prepare: `python scripts/prepare_dataset.py`
4. Train: `python scripts/train.py`
5. Evaluate: `python scripts/evaluate.py`
6. For DAgger: `python scripts/aggregate_dagger.py --iteration N` then retrain
7. Rsync `checkpoints/best.pt` back to the Warthog for deployment
