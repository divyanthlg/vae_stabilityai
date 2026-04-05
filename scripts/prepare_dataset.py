"""
Step 1: Prepare Dataset
========================
Organizes raw data into the expected format.

Adapt this to your data collection pipeline. This script handles:
1. Resizing images to 256x256
2. Creating/validating the labels CSV
3. Basic sanity checks

Usage:
    python scripts/prepare_dataset.py --raw_dir data/raw --out_dir data/processed

Expected raw format (adapt as needed):
    data/raw/
    ├── images/
    │   ├── frame_000001.png
    │   └── ...
    └── labels.csv     (filename, linear_vel, angular_vel)

If you're collecting from ROS bags, you'll want to write a separate
bag_to_frames.py script that extracts images + cmd_vel messages and
saves them in this format.
"""

import argparse
import os
import sys
import pandas as pd
from PIL import Image
from tqdm import tqdm


def prepare(raw_dir: str, out_dir: str, image_size: int = 256):
    raw_images = os.path.join(raw_dir, "images")
    raw_labels = os.path.join(raw_dir, "labels.csv")

    # Validate inputs
    if not os.path.isdir(raw_images):
        print(f"ERROR: Image directory not found: {raw_images}")
        print("Expected structure:")
        print("  data/raw/images/frame_000001.png")
        print("  data/raw/labels.csv")
        sys.exit(1)

    if not os.path.isfile(raw_labels):
        print(f"ERROR: Labels file not found: {raw_labels}")
        sys.exit(1)

    # Load labels
    df = pd.read_csv(raw_labels)
    required_cols = {"filename", "linear_vel", "angular_vel"}
    if not required_cols.issubset(df.columns):
        print(f"ERROR: labels.csv must have columns: {required_cols}")
        print(f"Found: {set(df.columns)}")
        sys.exit(1)

    # Create output dirs
    out_images = os.path.join(out_dir, "images")
    os.makedirs(out_images, exist_ok=True)

    # Resize images and copy
    valid_rows = []
    print(f"Processing {len(df)} samples...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        src = os.path.join(raw_images, row["filename"])
        if not os.path.isfile(src):
            print(f"  WARN: Missing image, skipping: {row['filename']}")
            continue

        img = Image.open(src).convert("RGB")
        img = img.resize((image_size, image_size), Image.LANCZOS)
        img.save(os.path.join(out_images, row["filename"]))
        valid_rows.append(row)

    # Save cleaned labels
    clean_df = pd.DataFrame(valid_rows)
    clean_df.to_csv(os.path.join(out_dir, "labels.csv"), index=False)

    # Stats
    print(f"\nDone! {len(clean_df)} valid samples saved to '{out_dir}'")
    print(f"  linear_vel  — min: {clean_df['linear_vel'].min():.3f}, "
          f"max: {clean_df['linear_vel'].max():.3f}, "
          f"mean: {clean_df['linear_vel'].mean():.3f}")
    print(f"  angular_vel — min: {clean_df['angular_vel'].min():.3f}, "
          f"max: {clean_df['angular_vel'].max():.3f}, "
          f"mean: {clean_df['angular_vel'].mean():.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", default="data/raw")
    parser.add_argument("--out_dir", default="data/processed")
    parser.add_argument("--image_size", type=int, default=256)
    args = parser.parse_args()
    prepare(args.raw_dir, args.out_dir, args.image_size)
