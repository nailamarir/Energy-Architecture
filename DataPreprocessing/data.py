#!/usr/bin/env python3
"""
Merge HEAPO 15-minute smart meter CSVs (one file per household) into a single file.

Inputs:
  - Folder of CSVs with columns (semicolon-separated):
      Household_ID;AffectsTimePoint;Group;Timestamp;kWh_received_Total;...

Outputs:
  - A single CSV with columns:
      home_id, timestamp, power_kw
    where: power_kw = kWh_received_Total * 4  (because 15 minutes = 0.25 h)

Usage:
  python build_heapo_merged.py \
      --input_root /path/to/heapo_data/smart_meter_data/15min \
      --out_csv data/heapo_15min.csv \
      --batch 500
"""

import os
import argparse
import pandas as pd

def process_folder(input_root: str, out_csv: str, batch: int = 500):
    # Collect CSV file names
    files = sorted(
        f for f in os.listdir(input_root)
        if f.lower().endswith(".csv")
    )
    if not files:
        raise FileNotFoundError(
            f"No .csv files found in {input_root}. "
            "Make sure you pointed to smart_meter_data/15min"
        )

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)

    written_header = False
    rows_total = 0
    buf = []

    for i, fname in enumerate(files, start=1):
        fpath = os.path.join(input_root, fname)
        try:
            # Read only the columns we need; HEAPO uses ';' as separator
            df = pd.read_csv(
                fpath,
                sep=";",
                usecols=["Household_ID", "Timestamp", "kWh_received_Total"],
                parse_dates=["Timestamp"],
            )

            # Convert energy per 15-min to average power (kW)
            # 15 minutes = 0.25 hours => kW = kWh / 0.25 = kWh * 4
            df["power_kw"] = df["kWh_received_Total"] * 4.0

            # Standardize schema expected by the modeling pipeline
            df = df.rename(columns={
                "Household_ID": "home_id",
                "Timestamp": "timestamp",
            })[["home_id", "timestamp", "power_kw"]].dropna()

            # Normalize types & order
            df["home_id"] = df["home_id"].astype(str)

            buf.append(df)

            # Write in batches to limit memory usage
            if len(buf) >= batch:
                chunk = pd.concat(buf, ignore_index=True).sort_values(
                    ["home_id", "timestamp"]
                )
                chunk.to_csv(out_csv, index=False, header=not written_header, mode="a")
                written_header = True
                rows_total += len(chunk)
                buf.clear()
                print(f"[Info] Processed {i}/{len(files)} files | rows written: {rows_total}")

        except Exception as e:
            print(f"[Warn] Skipping {fname}: {e}")

    # Flush remaining rows
    if buf:
        chunk = pd.concat(buf, ignore_index=True).sort_values(["home_id", "timestamp"])
        chunk.to_csv(out_csv, index=False, header=not written_header, mode="a")
        rows_total += len(chunk)

    print(f"[Done] Files processed: {len(files)} | total rows written: {rows_total}")
    print(f"[Done] Output saved to: {out_csv}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input_root", type=str, required=True,
        help="Path to HEAPO smart_meter_data/15min folder"
    )
    ap.add_argument(
        "--out_csv", type=str, default="data/heapo_15min.csv",
        help="Output CSV path (will be created if missing)"
    )
    ap.add_argument(
        "--batch", type=int, default=500,
        help="Number of household files to buffer before each write"
    )
    args = ap.parse_args()
    process_folder(args.input_root, args.out_csv, args.batch)
