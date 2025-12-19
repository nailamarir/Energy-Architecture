import argparse, numpy as np, pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    base = pd.read_csv(args.in_csv)
    d = np.load(args.npz, allow_pickle=True)
    y_true = d["y_true"]
    y_pred = d["y_pred"]
    ts     = pd.to_datetime(d["timestamps"]).astype("datetime64[ns]")
    hh     = d["household_ids"]

    add = pd.DataFrame({
        "timestamp": ts,
        "household_id": hh.astype(int),
        "horizon": args.horizon,
        "method": args.method,
        "actual": y_true,
        "pred": y_pred
    })

    out = pd.concat([base, add], ignore_index=True)
    out.to_csv(args.out_csv, index=False)
    print(f"[OK] appended {len(add):,} rows for {args.method} (H={args.horizon})")
if __name__ == "__main__":
    main()
