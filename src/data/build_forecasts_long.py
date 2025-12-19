# src/data/build_forecasts_long.py
import argparse, os, glob
import numpy as np
import pandas as pd

def load_consumption(csv_path, ts_col="timestamp", hh_col="household_id", y_col="consumption_kwh"):
    df = pd.read_csv(csv_path)
    # rename if your columns differ
    df = df.rename(columns={ts_col: "timestamp", hh_col: "household_id", y_col: "actual"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp", "household_id", "actual"])
    return df.sort_values(["household_id","timestamp"])

def persistence_baseline(cons, horizon_steps):
    # forecast = value at t - horizon_steps (classic persistence with lag=horizon)
    return cons.shift(horizon_steps)

def seasonal_naive(cons, season_steps=96):  # 96=24h if data is 15-min; adjust to your freq
    # forecast = value from previous season at same phase
    return cons.shift(season_steps)

def attach_baseline(df, horizon_hours, freq_minutes, methods=("Persistence","SeasonalNaive")):
    # infer steps per hour
    steps_per_hour = max(1, int(60 // freq_minutes))
    H = int(horizon_hours) * steps_per_hour

    out = []
    for hh, sub in df.groupby("household_id"):
        s = sub.copy()
        if "Persistence" in methods:
            s["pred"] = persistence_baseline(s["actual"], H)
            s["method"] = "Persistence"
            s["horizon"] = horizon_hours
            out.append(s[["timestamp","household_id","horizon","method","actual","pred"]])
        if "SeasonalNaive" in methods:
            # one full day back at same phase:
            season_steps = 24 * steps_per_hour
            s2 = s.copy()
            s2["pred"] = seasonal_naive(s2["actual"], season_steps)
            s2["method"] = "SeasonalNaive"
            s2["horizon"] = horizon_hours
            out.append(s2[["timestamp","household_id","horizon","method","actual","pred"]])
    return pd.concat(out, axis=0, ignore_index=True)

def npz_to_long(npz_path, method_name, horizon_hours):
    d = np.load(npz_path, allow_pickle=True)
    # Expected arrays (adjust names as needed)
    # y_true, y_pred, timestamps, household_ids (1D, equal length)
    y_true = d["y_true"]
    y_pred = d["y_pred"]
    ts = pd.to_datetime(d["timestamps"])
    hh = d["household_ids"]
    df = pd.DataFrame({
        "timestamp": ts,
        "household_id": hh,
        "horizon": int(horizon_hours),
        "method": method_name,
        "actual": y_true,
        "pred": y_pred
    })
    return df.dropna(subset=["timestamp","household_id","actual","pred"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--consumption_csv", required=True, help="Raw or cleaned time series with timestamp, household_id, consumption_kwh")
    ap.add_argument("--out", required=True, help="Output CSV (long format)")
    ap.add_argument("--freq", default="15min", help="Sampling freq of data: '15min','h'…")
    ap.add_argument("--horizons", nargs="+", default=["24","72","168"], help="Horizons in hours")
    ap.add_argument("--npz_glob", default="", help="Glob for npz files with predictions (optional)")
    ap.add_argument("--npz_map", default="", help="Mapping method names to files, e.g. 'OurFramework_BDM:bdm.npz,OurFramework_NoBDM:nobdm.npz,MLP:mlp.npz'")
    args = ap.parse_args()

    # load actuals
    df = load_consumption(args.consumption_csv)

    # deduce minutes per sample (affects persistence horizon)
    if args.freq.lower().startswith("15"):
        minutes = 15
    elif args.freq.lower().startswith("h"):
        minutes = 60
    else:
        # best-effort infer
        minutes = 60

    frames = []

    # Baselines for each requested horizon
    for hz in args.horizons:
        frames.append(attach_baseline(df, int(hz), minutes, methods=("Persistence","SeasonalNaive")))

    # NPZ predictions (if provided)
    mapping = {}
    if args.npz_map:
        # parse "Method:file,Method:file"
        for pair in args.npz_map.split(","):
            name, path = pair.split(":", 1)
            mapping[name] = path.strip()

    for method, path in mapping.items():
        # try to infer horizon from filename, else default to each hz? Prefer explicit
        # here we assume one horizon per file; if different, run multiple times
        # Replace '168' with the correct horizon for each file
        hz = 168 if "168" in os.path.basename(path) else (72 if "72" in os.path.basename(path) else 24)
        frames.append(npz_to_long(path, method, hz))

    # Or use a glob if you have many files and consistent naming
    if args.npz_glob:
        for p in glob.glob(args.npz_glob):
            base = os.path.basename(p)
            # crude method name from file stem
            name = base.split(".")[0]
            hz = 168 if "168" in base else (72 if "72" in base else 24)
            frames.append(npz_to_long(p, name, hz))

    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["household_id","timestamp","method","horizon"])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"[OK] wrote {args.out} with {len(out):,} rows.")

if __name__ == "__main__":
    main()
