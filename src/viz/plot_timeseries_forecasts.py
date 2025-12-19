#!/usr/bin/env python3
# src/viz/plot_timeseries_forecasts.py

import argparse
import os
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def parse_args():
    ap = argparse.ArgumentParser(
        description="Plot time series: Actual vs Forecast(s) for one household & horizon."
    )
    ap.add_argument("--infile", required=True, help="CSV with columns: timestamp, household_id, horizon, method, actual, pred")
    ap.add_argument("--outdir", required=True, help="Directory to write figure & metrics CSV")
    ap.add_argument("--household_id", required=True, type=int, help="Household ID to plot")
    ap.add_argument("--horizon", required=True, type=int, help="Forecast horizon (e.g., 24, 72, 168)")
    ap.add_argument("--methods", default="", help="Comma-separated list of methods to include; blank = all available")
    ap.add_argument("--resample", default="1h", help="Resample rule (e.g., 1h, 6h, 1d). Use lowercase.")
    ap.add_argument("--title", default="", help="Plot title (optional)")
    ap.add_argument("--start", default=None, help="Optional ISO start time (inclusive), e.g., 2023-01-01")
    ap.add_argument("--end", default=None, help="Optional ISO end time (exclusive), e.g., 2023-03-01")
    return ap.parse_args()


def coerce_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce dtypes and sanitize the dataframe."""
    need_cols = ["timestamp", "household_id", "horizon", "method", "actual", "pred"]
    missing = [c for c in need_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Input file missing columns: {missing}")

    # timestamp → datetime (naive)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=False)
    df = df.dropna(subset=["timestamp"])

    # household_id / horizon as ints
    df["household_id"] = pd.to_numeric(df["household_id"], errors="coerce").astype("Int64")
    df["horizon"] = pd.to_numeric(df["horizon"], errors="coerce").astype("Int64")

    # actual / pred as floats
    df["actual"] = pd.to_numeric(df["actual"], errors="coerce")
    df["pred"] = pd.to_numeric(df["pred"], errors="coerce")

    # drop rows with missing key values
    df = df.dropna(subset=["household_id", "horizon", "actual", "pred"])
    # convert Int64 to int
    df["household_id"] = df["household_id"].astype(int)
    df["horizon"] = df["horizon"].astype(int)
    # ensure method is string
    df["method"] = df["method"].astype(str)
    return df


def filter_df(df: pd.DataFrame, hid: int, hz: int, methods: list[str], start: str | None, end: str | None) -> pd.DataFrame:
    """Apply filters robustly."""
    sub = df[(df["household_id"] == hid) & (df["horizon"] == hz)].copy()
    if methods:
        sub = sub[sub["method"].isin(methods)]
    if start:
        sub = sub[sub["timestamp"] >= pd.to_datetime(start, errors="coerce")]
    if end:
        sub = sub[sub["timestamp"] < pd.to_datetime(end, errors="coerce")]
    return sub


def resample_block(sub: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Sort, index by time, resample, and average numeric columns."""
    if not rule:
        rule = "1h"
    rule = rule.lower()
    sub = (sub.sort_values("timestamp")
              .set_index("timestamp")
              .resample(rule)[["actual", "pred", "method"]]
              .agg({"actual": "mean", "pred": "mean", "method": "first"}))
    # method column may be nonsense after resample; we'll re-merge from groups anyway
    return sub.reset_index()


def compute_metrics(df_plot: pd.DataFrame) -> dict[str, dict[str, float]]:
    """
    Compute MAE and RMSE per method after resampling.
    df_plot must have columns: timestamp, method, actual, pred
    """
    metrics = {}
    for m, g in df_plot.groupby("method"):
        a = g["actual"].to_numpy(dtype=float)
        p = g["pred"].to_numpy(dtype=float)
        # drop NaN pairs
        mask = ~(np.isnan(a) | np.isnan(p))
        a, p = a[mask], p[mask]
        if a.size == 0:
            continue
        mae = np.mean(np.abs(p - a))
        rmse = math.sqrt(np.mean((p - a) ** 2))
        metrics[m] = {"MAE": mae, "RMSE": rmse, "N": int(a.size)}
    return metrics


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # Read & coerce
    df = pd.read_csv(args.infile)
    df = coerce_frame(df)

    # Methods to include
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if not methods:
        # default to all methods for this HH + horizon
        methods = sorted(df.loc[
            (df["household_id"] == int(args.household_id)) &
            (df["horizon"] == int(args.horizon)), "method"
        ].unique().tolist())

    # Filter
    hid, hz = int(args.household_id), int(args.horizon)
    sub = filter_df(df, hid, hz, methods, args.start, args.end)
    if sub.empty:
        raise ValueError(
            f"No data left after filters. "
            f"household_id={hid}, horizon={hz}, methods={methods}. "
            f"Check that these exist in {args.infile}."
        )

    # Build a per-method plot dataframe after resample
    frames = []
    for m in methods:
        gm = sub[sub["method"] == m][["timestamp", "actual", "pred"]].copy()
        if gm.empty:
            continue
        gm["method"] = m
        gm = (gm.sort_values("timestamp")
                 .set_index("timestamp")
                 .resample(args.resample.lower())[
                     ["actual", "pred"]
                 ].mean(numeric_only=True).reset_index())
        gm["method"] = m
        frames.append(gm)

    if not frames:
        raise ValueError("No rows after resampling—try a coarser --resample (e.g., 6h or 1d).")

    plot_df = pd.concat(frames, ignore_index=True)

    # Metrics by method
    metrics = compute_metrics(plot_df)

    # Write metrics CSV
    met_path = os.path.join(args.outdir, "timeseries_metrics.csv")
    if metrics:
        mdf = (pd.DataFrame.from_dict(metrics, orient="index")
                 .reset_index().rename(columns={"index": "method"}))
        mdf.insert(0, "household_id", hid)
        mdf.insert(1, "horizon", hz)
        mdf.to_csv(met_path, index=False)

    # Plot
    plt.figure(figsize=(11, 4))
    # Actual series (single; identical across methods)
    # Take from any method block (merge would be identical on timestamp)
    # We'll compute a global "actual" by averaging across methods (same values)
    actual_any = (plot_df[["timestamp", "actual"]]
                  .dropna()
                  .drop_duplicates(subset=["timestamp"])
                  .sort_values("timestamp"))
    plt.plot(actual_any["timestamp"], actual_any["actual"], label="Actual")

    # Forecast(s)
    for m in methods:
        gm = plot_df[plot_df["method"] == m].dropna(subset=["timestamp", "pred"])
        if gm.empty:
            continue
        gm = gm.sort_values("timestamp")
        plt.plot(gm["timestamp"], gm["pred"], label=m)

    ttl = args.title.strip() if args.title else f"HH={hid}, H={hz}"
    plt.title(ttl)
    plt.xlabel("Time")
    plt.ylabel("Consumption (kWh)")
    plt.legend()
    plt.tight_layout()

    fig_name = f"timeseries_{hid}_H{hz}.png"
    out_path = os.path.join(args.outdir, fig_name)
    plt.savefig(out_path, dpi=200)
    plt.close()

    print("[OK] Saved figure and metrics to:", args.outdir)
    if metrics:
        print("-", met_path)
    print("-", out_path)
    print("Tip: try --resample 6h or 1d for smoother long windows.")


if __name__ == "__main__":
    main()
