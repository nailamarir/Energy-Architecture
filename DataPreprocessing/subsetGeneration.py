#!/usr/bin/env python3
"""
Subset HEAPO merged dataset by selecting N households.

Usage:
  python scripts/subset_heapo.py \
    --in_csv data/heapo_15min.csv \
    --out_csv data/heapo_15min_subset.csv \
    --n 50
"""

import argparse
import pandas as pd
import numpy as np

def subset_heapo(in_csv: str, out_csv: str, n: int = 50, seed: int = 42):
    print(f"[Info] Loading household IDs from {in_csv} ...")
    # Only read home_id column first to avoid loading all rows
    ids = pd.read_csv(in_csv, usecols=["home_id"])["home_id"].unique()
    print(f"[Info] Found {len(ids)} households in full dataset")

    # Pick n households
    rng = np.random.default_rng(seed)
    selected = rng.choice(ids, size=min(n, len(ids)), replace=False)
    print(f"[Info] Selected {len(selected)} households")

    # Filter in chunks to avoid memory blowup
    chunksize = 5_000_000
    written_header = False
    rows_written = 0

    for chunk in pd.read_csv(in_csv, chunksize=chunksize, parse_dates=["timestamp"]):
        chunk = chunk[chunk["home_id"].isin(selected)]
        if not chunk.empty:
            chunk.to_csv(out_csv, index=False, header=not written_header, mode="a")
            written_header = True
            rows_written += len(chunk)
            print(f"[Info] Written {rows_written:,} rows so far...")

    print(f"[Done] Final subset written: {rows_written:,} rows to {out_csv}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", type=str, required=True, help="Path to full merged HEAPO CSV")
    ap.add_argument("--out_csv", type=str, default="data/heapo_15min_subset.csv", help="Output subset CSV path")
    ap.add_argument("--n", type=int, default=50, help="Number of households to include")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = ap.parse_args()

    subset_heapo(args.in_csv, args.out_csv, args.n, args.seed)
