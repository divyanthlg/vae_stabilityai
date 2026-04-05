"""
DAgger Data Aggregation
========================
Merges original BC data + DAgger correction data into a single
versioned dataset for retraining.

Creates:
    data/aggregated/iter1/   ← BC + DAgger iter 1
    data/aggregated/iter2/   ← BC + DAgger iter 1 + iter 2
    etc.

Each aggregated version is a complete, ready-to-train dataset
with its own images/ folder and labels.csv.

Usage:
    # After DAgger iteration 1:
    python scripts/aggregate_dagger.py --iteration 1

    # After DAgger iteration 2:
    python scripts/aggregate_dagger.py --iteration 2

    # Custom paths:
    python scripts/aggregate_dagger.py --iteration 1 \
        --base_dir /path/to/data

    # Verify only (don't copy):
    python scripts/aggregate_dagger.py --iteration 1 --dry_run
"""

import argparse
import os
import shutil
import pandas as pd
from tqdm import tqdm


def aggregate(base_dir: str, iteration: int, dry_run: bool = False):
    """
    Aggregation strategy:
        iter 1 = raw (BC) + dagger_iter1
        iter 2 = aggregated/iter1 + dagger_iter2
        iter N = aggregated/iter(N-1) + dagger_iterN
    """

    # ── Locate source datasets ──────────────────────────────────────────
    dagger_dir = os.path.join(base_dir, f'dagger_iter{iteration}')
    dagger_labels = os.path.join(dagger_dir, 'labels.csv')
    dagger_images = os.path.join(dagger_dir, 'images')

    if not os.path.isfile(dagger_labels):
        print(f'ERROR: DAgger data not found: {dagger_labels}')
        print(f'Did you run a DAgger collection with iteration={iteration}?')
        return

    if iteration == 1:
        # First DAgger: merge with original BC data
        prev_dir = os.path.join(base_dir, 'raw')
        prev_name = 'BC (raw)'
    else:
        # Subsequent: merge with previous aggregated version
        prev_dir = os.path.join(base_dir, 'aggregated', f'iter{iteration - 1}')
        prev_name = f'aggregated/iter{iteration - 1}'

    prev_labels = os.path.join(prev_dir, 'labels.csv')
    prev_images = os.path.join(prev_dir, 'images')

    if not os.path.isfile(prev_labels):
        print(f'ERROR: Previous dataset not found: {prev_labels}')
        if iteration > 1:
            print(f'Run aggregation for iteration {iteration - 1} first.')
        return

    # ── Load both datasets ──────────────────────────────────────────────
    df_prev = pd.read_csv(prev_labels)
    df_dagger = pd.read_csv(dagger_labels)

    # Ensure consistent columns (DAgger has an extra 'source' column)
    if 'source' not in df_prev.columns:
        df_prev['source'] = 'bc'
    if 'source' not in df_dagger.columns:
        df_dagger['source'] = 'human'

    print(f'\n── DAgger Aggregation: Iteration {iteration} ──')
    print(f'  Previous:  {prev_name} — {len(df_prev)} samples')
    print(f'  New:       dagger_iter{iteration} — {len(df_dagger)} samples')
    print(f'  Combined:  {len(df_prev) + len(df_dagger)} samples')

    if dry_run:
        print('\n  [DRY RUN — no files copied]')
        _print_stats(df_prev, df_dagger)
        return

    # ── Create output directory ─────────────────────────────────────────
    out_dir = os.path.join(base_dir, 'aggregated', f'iter{iteration}')
    out_images = os.path.join(out_dir, 'images')
    os.makedirs(out_images, exist_ok=True)

    # ── Copy previous images (with prefix to avoid name collisions) ─────
    print(f'\nCopying previous images...')
    new_prev_rows = []
    for _, row in tqdm(df_prev.iterrows(), total=len(df_prev), desc='Previous'):
        old_name = row['filename']
        # Add prefix if it doesn't already have one
        if not old_name.startswith('prev_') and not old_name.startswith('dag_'):
            new_name = f'prev_{old_name}'
        else:
            new_name = old_name

        src = os.path.join(prev_images, old_name)
        dst = os.path.join(out_images, new_name)

        if os.path.isfile(src):
            shutil.copy2(src, dst)
        else:
            print(f'  WARN: Missing {src}, skipping')
            continue

        new_prev_rows.append({
            'filename': new_name,
            'linear_vel': row['linear_vel'],
            'angular_vel': row['angular_vel'],
            'source': row.get('source', 'bc'),
        })

    # ── Copy DAgger images ──────────────────────────────────────────────
    print(f'Copying DAgger correction images...')
    new_dagger_rows = []
    for _, row in tqdm(df_dagger.iterrows(), total=len(df_dagger), desc='DAgger'):
        old_name = row['filename']
        new_name = f'dag{iteration}_{old_name}'

        src = os.path.join(dagger_images, old_name)
        dst = os.path.join(out_images, new_name)

        if os.path.isfile(src):
            shutil.copy2(src, dst)
        else:
            print(f'  WARN: Missing {src}, skipping')
            continue

        new_dagger_rows.append({
            'filename': new_name,
            'linear_vel': row['linear_vel'],
            'angular_vel': row['angular_vel'],
            'source': row.get('source', 'human'),
        })

    # ── Merge and save labels ───────────────────────────────────────────
    df_merged = pd.DataFrame(new_prev_rows + new_dagger_rows)
    df_merged.to_csv(os.path.join(out_dir, 'labels.csv'), index=False)

    print(f'\n── Aggregation Complete ──')
    print(f'  Output:    {out_dir}')
    print(f'  Total:     {len(df_merged)} samples')
    _print_stats(
        pd.DataFrame(new_prev_rows),
        pd.DataFrame(new_dagger_rows),
    )

    # ── Print next steps ────────────────────────────────────────────────
    print(f'\n── Next Steps ──')
    print(f'  1. Update configs/default.yaml:')
    print(f'       data.processed_dir: "{out_dir}"')
    print(f'  2. Retrain:')
    print(f'       cd ~/projects/orchard_navigation/vae_stabilityai')
    print(f'       python scripts/train.py')
    print(f'  3. Deploy new policy:')
    print(f'       ros2 launch orchard_nav_deploy dagger_collect.launch.py \\')
    print(f'           dagger_iteration:={iteration + 1} \\')
    print(f'           checkpoint_path:=checkpoints/best.pt')


def _print_stats(df_prev, df_new):
    """Print dataset statistics."""
    print(f'\n  ── Dataset Stats ──')
    if len(df_prev) > 0:
        print(f'  Previous:')
        print(f'    linear_vel:  [{df_prev["linear_vel"].min():.3f}, {df_prev["linear_vel"].max():.3f}] '
              f'mean={df_prev["linear_vel"].mean():.3f}')
        print(f'    angular_vel: [{df_prev["angular_vel"].min():.3f}, {df_prev["angular_vel"].max():.3f}] '
              f'mean={df_prev["angular_vel"].mean():.3f}')
    if len(df_new) > 0:
        print(f'  New corrections:')
        print(f'    linear_vel:  [{df_new["linear_vel"].min():.3f}, {df_new["linear_vel"].max():.3f}] '
              f'mean={df_new["linear_vel"].mean():.3f}')
        print(f'    angular_vel: [{df_new["angular_vel"].min():.3f}, {df_new["angular_vel"].max():.3f}] '
              f'mean={df_new["angular_vel"].mean():.3f}')
    if 'source' in df_prev.columns or 'source' in df_new.columns:
        combined = pd.concat([df_prev, df_new])
        if 'source' in combined.columns:
            print(f'  Source breakdown:')
            for source, count in combined['source'].value_counts().items():
                print(f'    {source}: {count}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Aggregate DAgger data')
    parser.add_argument('--iteration', type=int, required=True,
                        help='DAgger iteration number (1, 2, 3, ...)')
    parser.add_argument('--base_dir', type=str,
                        default='/home/divyanthlg/projects/orchard_navigation/vae_stabilityai/data',
                        help='Base data directory')
    parser.add_argument('--dry_run', action='store_true',
                        help='Just show stats, don\'t copy files')
    args = parser.parse_args()

    aggregate(args.base_dir, args.iteration, args.dry_run)
