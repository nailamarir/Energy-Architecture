#!/usr/bin/env python3
"""
Prepare HEAPO dataset for the energy forecasting pipeline.
Combines multiple household CSVs and converts to hourly consumption format.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm

def load_heapo_files(data_dir: Path, max_households: int = None) -> pd.DataFrame:
    """Load and combine HEAPO 15-minute smart meter data files."""
    files = sorted(data_dir.glob("*.csv"))
    if max_households:
        files = files[:max_households]

    all_data = []
    print(f"Loading {len(files)} household files...")

    for f in tqdm(files, desc="Loading households"):
        try:
            df = pd.read_csv(f, sep=';', parse_dates=['Timestamp'])
            # Select relevant columns
            df = df[['Household_ID', 'Timestamp', 'kWh_received_Total']].copy()
            df.columns = ['household_id', 'timestamp', 'energy_kwh']
            # Convert to numeric, coerce errors to NaN
            df['energy_kwh'] = pd.to_numeric(df['energy_kwh'], errors='coerce')
            all_data.append(df)
        except Exception as e:
            print(f"Warning: Could not load {f.name}: {e}")
            continue

    if not all_data:
        raise ValueError("No data files could be loaded!")

    combined = pd.concat(all_data, ignore_index=True)
    print(f"Combined data shape: {combined.shape}")
    return combined


def convert_to_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Convert 15-minute data to hourly consumption."""
    print("Converting to hourly consumption...")

    # Ensure timestamp is datetime with timezone
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)

    # Group by household and resample to hourly (sum the 15-min intervals)
    hourly = (
        df.sort_values(['household_id', 'timestamp'])
        .set_index('timestamp')
        .groupby('household_id')['energy_kwh']
        .resample('h')
        .sum(min_count=1)  # NaN if entire hour is missing
        .rename('consumption_kwh')
        .reset_index()
    )

    print(f"Hourly data shape: {hourly.shape}")
    return hourly


def filter_quality_data(df: pd.DataFrame, min_hours: int = 2000) -> pd.DataFrame:
    """Filter households with sufficient data quality."""
    print(f"Filtering households with at least {min_hours} hours of data...")

    # Count non-null hours per household
    counts = df.groupby('household_id')['consumption_kwh'].apply(lambda x: x.notna().sum())
    valid_households = counts[counts >= min_hours].index

    filtered = df[df['household_id'].isin(valid_households)].copy()
    print(f"Kept {len(valid_households)} households with sufficient data")
    print(f"Filtered data shape: {filtered.shape}")

    return filtered


def main():
    parser = argparse.ArgumentParser(description="Prepare HEAPO data for pipeline")
    parser.add_argument("--data_dir", default="heapo_data/smart_meter_data/15min",
                        help="Directory with 15-min CSV files")
    parser.add_argument("--out", default="data/raw/consumption_hourly_small.csv",
                        help="Output CSV path")
    parser.add_argument("--max_households", type=int, default=50,
                        help="Maximum number of households to include (for faster processing)")
    parser.add_argument("--min_hours", type=int, default=2000,
                        help="Minimum hours of data per household")
    args = parser.parse_args()

    # Resolve paths relative to script location
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / args.data_dir
    out_path = base_dir / args.out

    # Load data
    df = load_heapo_files(data_dir, max_households=args.max_households)

    # Convert to hourly
    hourly = convert_to_hourly(df)

    # Filter quality
    filtered = filter_quality_data(hourly, min_hours=args.min_hours)

    # Ensure output directory exists
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Save
    filtered.to_csv(out_path, index=False)
    print(f"\nSaved to: {out_path}")

    # Print summary statistics
    print("\n=== Data Summary ===")
    print(f"Total rows: {len(filtered):,}")
    print(f"Unique households: {filtered['household_id'].nunique()}")
    print(f"Date range: {filtered['timestamp'].min()} to {filtered['timestamp'].max()}")
    print(f"Consumption stats (kWh/hour):")
    print(filtered['consumption_kwh'].describe())


if __name__ == "__main__":
    main()
