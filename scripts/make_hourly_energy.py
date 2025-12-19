#!/usr/bin/env python3
"""
Convert 15-minute power (kW) readings to hourly energy (kWh), optionally
convert timezone, and write a preprocessing-friendly CSV.

Default input schema (your HEAPO file):
  home_id,timestamp,power_kw

Default output schema (what our pipeline expects):
  household_id,timestamp,consumption_kwh
"""
import argparse
import pandas as pd
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True, help="Input CSV (15-min kW)")
    ap.add_argument("--out", dest="dst", required=True, help="Output CSV (hourly kWh)")
    ap.add_argument("--tz", default="Asia/Riyadh", help="Target timezone (or '' to keep UTC)")
    ap.add_argument("--id-col", default="home_id", help="ID column name in input")
    ap.add_argument("--ts-col", default="timestamp", help="Timestamp column name in input")
    ap.add_argument("--power-col", default="power_kw", help="Power (kW) column name in input")
    ap.add_argument("--interval-min", type=int, default=15, help="Input sampling interval in minutes")
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Load
    df = pd.read_csv(src, parse_dates=[args.ts_col])
    need = {args.id_col, args.ts_col, args.power_col}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    # Ensure tz-aware UTC → convert to target tz (recommended for behavior features)
    ts = pd.to_datetime(df[args.ts_col], utc=True, errors="coerce")
    if ts.isna().any():
        bad = df.loc[ts.isna(), [args.ts_col]].head()
        raise ValueError(f"Found unparsable timestamps. First few bad rows:\n{bad}")
    if args.tz:
        ts = ts.dt.tz_convert(args.tz)
    df[args.ts_col] = ts

    # Convert kW over interval to kWh
    hours = args.interval_min / 60.0
    df["energy_kwh"] = df[args.power_col].astype(float) * hours

    # Resample to hourly per household_id (sum of sub-hour energy)
    hourly = (
        df.sort_values([args.id_col, args.ts_col])
          .set_index(args.ts_col)
          .groupby(args.id_col)["energy_kwh"]
          .resample("H")
          .sum(min_count=1)   # keep NaN if an entire hour is missing
          .rename("consumption_kwh")
          .reset_index()
    )

    # Rename to match downstream scripts
    hourly = hourly.rename(columns={
        args.id_col: "household_id",
        args.ts_col: "timestamp"
    })

    # Optional: enforce column order
    hourly = hourly[["household_id", "timestamp", "consumption_kwh"]]

    # Write
    hourly.to_csv(dst, index=False)
    print(f"Wrote {dst} with shape {hourly.shape}")
    print(hourly.head(3).to_string(index=False))

if __name__ == "__main__":
    main()
