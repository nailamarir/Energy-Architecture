#!/usr/bin/env python3
"""
Preprocess smart meter time series to NPZ splits with sliding windows.

Outputs (in --out_dir):
  - train.npz, val.npz, test.npz
    each containing:
      X_in:       (N, window_in, F)   float32
      y_out:      (N, window_out, 1)  float32
      feature_cols: list[str]         python objects array
      home_ids:   (N,)                python objects array (str household_id)

Typical usage (hourly, 1-week horizon):
  PYTHONPATH=. python -m data.preprocessing \
    --consumption data/raw/consumption_hourly.csv \
    --out_dir data/processed_small \
    --freq h --fill_method linear --normalize zscore \
    --bdm_features weekday_weekend,lag168 \
    --window_in 168 --window_out 168 \
    --val_split 0.10 --test_split 0.10 --seed 42
"""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np
import pandas as pd
import json


# Optional: use your project-side behavior/features if present
def _maybe_import_behavior():
    try:
        from src.data.behavior import occupancy_proxy as _occ, maybe_add_bdm as _maybe_bdm
        return _occ, _maybe_bdm
    except Exception:
        return None, None

OCC_PROXY, MAYBE_ADD_BDM = _maybe_import_behavior()


# ----------------------------
# IO / cleaning
# ----------------------------
def read_consumption_csv(path: str) -> pd.DataFrame:
    """
    Accepts CSV with at least:
      - 'timestamp'
      - one of {'household_id','home_id'}
      - one of {'consumption_kwh','energy_kwh','power_kw'}

    If only 15-min power (kW) is provided, you should first aggregate to hourly kWh
    outside this script (e.g., scripts/make_hourly_energy.py). This script expects
    hourly (or desired freq) energy in 'consumption_kwh'.
    """
    df = pd.read_csv(path)
    # id column
    if "household_id" in df.columns:
        df = df.rename(columns={"household_id": "household_id"})
    elif "home_id" in df.columns:
        df = df.rename(columns={"home_id": "household_id"})
    else:
        raise ValueError("CSV must have column 'household_id' or 'home_id'.")

    # timestamp
    if "timestamp" not in df.columns:
        raise ValueError("CSV must have column 'timestamp'.")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")

    # target column normalization
    if "consumption_kwh" in df.columns:
        pass
    elif "energy_kwh" in df.columns:
        df = df.rename(columns={"energy_kwh": "consumption_kwh"})
    elif "power_kw" in df.columns:
        # If you *really* pass power (kW), we treat it as energy proxy here.
        # For 1h frequency, energy ≈ average power * 1h => kWh ≈ kW (already 1h avg).
        # Prefer converting externally for 15-min data (sum of 4 quarters).
        df = df.rename(columns={"power_kw": "consumption_kwh"})
    else:
        raise ValueError("CSV must contain 'consumption_kwh' or ('energy_kwh' | 'power_kw').")

    # ensure dtypes
    df["household_id"] = df["household_id"].astype(str)
    df = df[["household_id", "timestamp", "consumption_kwh"]].dropna()
    return df


def resample_per_home(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """
    Resample each household to target freq using sum for downsampling (energy additive)
    and asfreq for upsampling (then fill later).
    """
    freq = freq.lower()  # avoid FutureWarning on 'H'
    parts = []
    for hid, d in df.groupby("household_id"):
        d = d.sort_values("timestamp").set_index("timestamp")
        d = d[["consumption_kwh"]]
        # If input resolution finer than target, sum; else asfreq
        # We don't try to infer original freq reliably here; 'sum' is safe for energy.
        # Use 'sum' for any resample to align to target grid.
        d_rs = d.resample(freq).sum()
        d_rs["household_id"] = hid
        parts.append(d_rs.reset_index())
    out = pd.concat(parts, ignore_index=True)
    return out[["household_id", "timestamp", "consumption_kwh"]].sort_values(["household_id", "timestamp"])


def fill_missing(df: pd.DataFrame, method: str) -> pd.DataFrame:
    """
    Fill per household. method in {'linear','ffill','bfill','zero','none'}.
    """
    method = (method or "none").lower()
    filled = []
    for hid, d in df.groupby("household_id"):
        d = d.sort_values("timestamp").set_index("timestamp")
        s = d["consumption_kwh"].copy()
        if method == "linear":
            s = s.interpolate(limit_direction="both")
        elif method == "ffill":
            s = s.ffill().bfill()
        elif method == "bfill":
            s = s.bfill().ffill()
        elif method == "zero":
            s = s.fillna(0.0)
        elif method == "none":
            pass
        else:
            raise ValueError(f"Unknown fill_method={method}")
        d["consumption_kwh"] = s
        filled.append(d.reset_index())
    return pd.concat(filled, ignore_index=True)


# ----------------------------
# Feature engineering
# ----------------------------
def add_calendar_features(df: pd.DataFrame, tz: str = "UTC") -> pd.DataFrame:
    """
    Adds hour-of-day and day-of-week cyclical encodings + simple calendar flags.
    """
    df = df.copy()
    ts = df["timestamp"].dt.tz_convert(tz) if df["timestamp"].dt.tz is not None else df["timestamp"]
    hour = ts.dt.hour.astype(int)
    dow = ts.dt.dayofweek.astype(int)  # Monday=0
    # Cyclic encodings
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    # Simple flags
    df["is_weekend"] = (dow >= 5).astype(np.float32)
    return df


def add_bdm_features(df: pd.DataFrame, feature_names: List[str]) -> pd.DataFrame:
    """
    Add Behavior/Device/Mode features if requested.
    If project-provided behavior utils exist, delegate; else implement a minimal subset.
    Valid items in feature_names: {'weekday_weekend','lag168','occupancy','appliance_cycles'}
    """
    feats = set([f.strip().lower() for f in feature_names if f.strip()])
    if not feats:
        return df

    if MAYBE_ADD_BDM is not None:
        # Your project helper can do richer features; we pass a hint via column flags.
        # (If your maybe_add_bdm signature differs, just modify accordingly.)
        try:
            return MAYBE_ADD_BDM(df.copy(), use_bdm=True)
        except Exception:
            # Fall back to minimal features
            pass

    df = df.copy().sort_values(["household_id", "timestamp"])
    if "weekday_weekend" in feats and "is_weekend" not in df.columns:
        df = add_calendar_features(df)

    if "lag168" in feats:
        lagged = []
        for hid, d in df.groupby("household_id", sort=False):
            d = d.sort_values("timestamp")
            d["consumption_lag168"] = d["consumption_kwh"].shift(168)
            lagged.append(d)
        df = pd.concat(lagged, ignore_index=True)

    if "occupancy" in feats and OCC_PROXY is not None:
        try:
            df["occ_prob"] = OCC_PROXY(df)
        except Exception:
            # simple heuristic occupancy proxy if your function is not compatible
            h = df["timestamp"].dt.hour
            df["occ_prob"] = ((h.between(7, 9)) | (h.between(18, 23))).astype(float)

    # Placeholder for appliance_cycles; here we keep a minimal version
    if "appliance_cycles" in feats and "cycle_flag" not in df.columns:
        # crude detection: spikes above 95th percentile per home
        cyc = []
        for hid, d in df.groupby("household_id", sort=False):
            thr = d["consumption_kwh"].quantile(0.95)
            d = d.copy()
            d["cycle_flag"] = (d["consumption_kwh"] > thr).astype(float)
            cyc.append(d)
        df = pd.concat(cyc, ignore_index=True)

    return df


def normalize_per_home(df: pd.DataFrame, method: str, cols: List[str]) -> Tuple[pd.DataFrame, dict]:
    """
    Normalize specified columns per household. Returns (df, stats) where stats
    holds per-home parameters (useful if you want to invert later).
    method in {'zscore','minmax','none'}.
    """
    method = (method or "none").lower()
    if method == "none":
        return df, {}

    stats = {}
    out_parts = []
    for hid, d in df.groupby("household_id"):
        d = d.sort_values("timestamp").copy()
        if method == "zscore":
            mu = d[cols].mean()
            sd = d[cols].std(ddof=0).replace(0.0, 1.0)
            d[cols] = (d[cols] - mu) / sd
            stats[str(hid)] = {"method": "zscore", "mu": mu.to_dict(), "sd": sd.to_dict()}
        elif method == "minmax":
            lo = d[cols].min()
            hi = d[cols].max()
            rng = (hi - lo).replace(0.0, 1.0)
            d[cols] = (d[cols] - lo) / rng
            stats[str(hid)] = {"method": "minmax", "lo": lo.to_dict(), "hi": hi.to_dict()}
        else:
            raise ValueError(f"Unknown normalize method: {method}")
        out_parts.append(d)
    return pd.concat(out_parts, ignore_index=True), stats


# ----------------------------
# Windowing / splitting
# ----------------------------
def _windowize(
    df: pd.DataFrame,
    window_in: int,
    window_out: int,
    feature_cols: List[str],
    target_col: str = "consumption_kwh",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build sliding windows per household; returns:
      X:   (N, window_in, F)
      Y:   (N, window_out, 1)
      ids: (N,)   household_id (str) per window
      t0s: (N,)   timestamp at forecast start (first target step)
    """
    X, Y, ids, t0s = [], [], [], []
    for hid, d in df.groupby("household_id"):
        d = d.sort_values("timestamp").reset_index(drop=True)
        Xv = d[feature_cols].values
        yv = d[[target_col]].values
        T = len(d)
        L = window_in + window_out
        for start in range(0, T - L + 1):
            end_in = start + window_in
            end_all = start + L
            Xi = Xv[start:end_in, :]
            Yi = yv[end_in:end_all, :]
            if np.isnan(Xi).any() or np.isnan(Yi).any():
                continue
            X.append(Xi)
            Y.append(Yi)
            ids.append(str(hid))
            t0s.append(d.loc[end_in, "timestamp"])
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    if Y.ndim == 2:
        Y = Y[..., None]
    ids = np.asarray(ids, dtype=object)
    t0s = np.asarray(t0s)
    return X, Y, ids, t0s


def chronological_split(t0s: np.ndarray, val_frac: float, test_frac: float, seed: int = 42):
    """
    Split indices by time (chronological): earliest -> latest goes to train/val/test.
    """
    assert 0.0 < val_frac < 0.5 and 0.0 < test_frac < 0.5, "reasonable val/test fractions"
    N = len(t0s)
    order = np.argsort(t0s.astype("datetime64[ns]"))
    n_test = int(round(test_frac * N))
    n_val = int(round(val_frac * (N - n_test)))
    test_idx = order[-n_test:] if n_test > 0 else np.array([], dtype=int)
    remain = order[: N - n_test]
    val_idx = remain[-n_val:] if n_val > 0 else np.array([], dtype=int)
    train_idx = remain[: len(remain) - len(val_idx)]
    return train_idx, val_idx, test_idx


# ----------------------------
# Main pipeline
# ----------------------------
def run_pipeline(
    consumption_csv: str,
    out_dir: str,
    freq: str = "h",
    fill_method: str = "linear",
    normalize: str = "zscore",
    bdm_features: Optional[List[str]] = None,
    window_in: int = 168,
    window_out: int = 168,
    val_split: float = 0.10,
    test_split: float = 0.10,
    seed: int = 42,
):
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # 1) Load
    df = read_consumption_csv(consumption_csv)

    # 2) Resample
    df = resample_per_home(df, freq=freq)

    # 3) Fill
    df = fill_missing(df, method=fill_method)

    # 4) Calendar + BDM features
    df = add_calendar_features(df)
    if bdm_features:
        df = add_bdm_features(df, bdm_features)

    # 5) Assemble feature columns (target must be present and first element name recorded!)
    #    You can change this list, but keep 'consumption_kwh' included so trainer finds tgt_idx.
    base_feats = ["consumption_kwh", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend"]
    extra_feats = []
    if "consumption_lag168" in df.columns:
        extra_feats.append("consumption_lag168")
    if "occ_prob" in df.columns:
        extra_feats.append("occ_prob")
    if "cycle_flag" in df.columns:
        extra_feats.append("cycle_flag")

    feature_cols = base_feats + extra_feats
    df = df[["household_id", "timestamp"] + feature_cols].copy()

    # 6) Normalize (per-home) desired columns (including target!)
    df, stats = normalize_per_home(df, normalize, cols=feature_cols)

    # 7) Windowize
    X_in, y_out, ids, t0s = _windowize(
        df, window_in=window_in, window_out=window_out, feature_cols=feature_cols, target_col="consumption_kwh"
    )

    # 8) Split (chronological)
    train_idx, val_idx, test_idx = chronological_split(t0s, val_frac=val_split, test_frac=test_split, seed=seed)

    # 9) Save NPZs (with home_ids!)
    def _save(split_name: str, idx: np.ndarray):
        np.savez_compressed(
            Path(out_dir) / f"{split_name}.npz",
            X_in=X_in[idx].astype(np.float32),
            y_out=y_out[idx].astype(np.float32),
            feature_cols=np.array(feature_cols, dtype=object),
            home_ids=ids[idx],
        )

    _save("train", train_idx)
    _save("val", val_idx)
    _save("test", test_idx)

    # 10) Optional: write a small manifest for inspection
    manifest = {
        "consumption_csv": str(consumption_csv),
        "out_dir": str(out_dir),
        "freq": freq.lower(),
        "fill_method": fill_method,
        "normalize": normalize,
        "bdm_features": bdm_features or [],
        "window_in": window_in,
        "window_out": window_out,
        "val_split": val_split,
        "test_split": test_split,
        "feature_cols": feature_cols,
        "counts": {
            "N_total": int(len(X_in)),
            "N_train": int(len(train_idx)),
            "N_val": int(len(val_idx)),
            "N_test": int(len(test_idx)),
        },
    }
    (Path(out_dir) / "preprocess_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Wrote:", Path(out_dir) / "train.npz")
    print("Wrote:", Path(out_dir) / "val.npz")
    print("Wrote:", Path(out_dir) / "test.npz")
    print("Feature columns:", feature_cols)
    print("Counts:", manifest["counts"])

# ----------------------------
# CLI
# ----------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--consumption", required=True, help="CSV with columns: household_id/home_id, timestamp, consumption_kwh/energy_kwh/power_kw")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--freq", default="h", help="Target frequency (e.g., 'h' for hourly). Lowercase recommended.")
    p.add_argument("--fill_method", default="linear", choices=["linear", "ffill", "bfill", "zero", "none"])
    p.add_argument("--normalize", default="zscore", choices=["zscore", "minmax", "none"])
    p.add_argument("--bdm_features", default="", help="Comma list from {weekday_weekend,lag168,occupancy,appliance_cycles}")
    p.add_argument("--window_in", type=int, default=168)
    p.add_argument("--window_out", type=int, default=168)
    p.add_argument("--val_split", type=float, default=0.10)
    p.add_argument("--test_split", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    bdm = [s.strip() for s in args.bdm_features.split(",") if s.strip()]
    run_pipeline(
        consumption_csv=args.consumption,
        out_dir=args.out_dir,
        freq=args.freq,
        fill_method=args.fill_method,
        normalize=args.normalize,
        bdm_features=bdm,
        window_in=args.window_in,
        window_out=args.window_out,
        val_split=args.val_split,
        test_split=args.test_split,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
