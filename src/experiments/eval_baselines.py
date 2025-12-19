import argparse, numpy as np
from pathlib import Path

def load_npz(p):
    d = np.load(p, allow_pickle=True)
    X = d["X_in"].astype(np.float32)
    Y = d["y_out"].astype(np.float32)
    if Y.ndim == 2:
        Y = Y[..., None]
    feat = list(d.get("feature_cols", []))
    return X, Y, feat

def persistence(y0, H):
    return np.repeat(y0[:, None, None], H, axis=1)

def seasonal_naive(last_week, H):
    pat = last_week[:, -168:, 0]  # (N,168)
    out = []
    for h in range(H):
        out.append(pat[:, h % 168][:, None])  # (N,1)
    # Was: return np.stack(out, axis=1)[..., None]   # (N,H,1,1)  <-- BAD
    return np.stack(out, axis=1)                   # (N,H,1)


def mlp_baseline(Xin, tgt_idx, H):
    # trivial “MLP-like” baseline: repeat last context target across horizon
    return np.repeat(Xin[:, -1, [tgt_idx]][:, None, :], H, axis=1)

def metrics(y_true, y_pred):
    diff = y_pred - y_true
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    return {"MAE": mae, "RMSE": rmse}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--horizons", type=str, default="24,72,168")
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    Hs = [int(x) for x in args.horizons.split(",")]
    Xin, Yout, feat = load_npz(args.test)
    tgt_idx = feat.index("consumption_kwh") if "consumption_kwh" in feat else 0
    y0 = Xin[:, -1, [tgt_idx]][:, 0]   # (N,)
    last_week = Xin[:, :, [tgt_idx]]   # (N,T,1)

    rows = []
    for H in Hs:
        rows.append(["Persistence", H, *metrics(Yout[:, :H, :], persistence(y0, H)).values()])
        rows.append(["SeasonalNaive", H, *metrics(Yout[:, :H, :], seasonal_naive(last_week, H)).values()])
        rows.append(["MLP", H, *metrics(Yout[:, :H, :], mlp_baseline(Xin, tgt_idx, H)).values()])

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w") as f:
        f.write("Method,Horizon,MAE,RMSE\n")
        for m, H, mae, rmse in rows:
            f.write(f"{m},{H},{mae:.6f},{rmse:.6f}\n")

if __name__ == "__main__":
    main()
