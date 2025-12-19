import argparse, numpy as np, pandas as pd, torch
from pathlib import Path

def load_npz(p):
    d = np.load(p, allow_pickle=True)
    X = d["X_in"].astype(np.float32)          # (N,Tin,F)
    Y = d["y_out"].astype(np.float32)         # (N,Tout[,1])
    if Y.ndim == 2: Y = Y[..., None]
    feat = list(d.get("feature_cols", []))
    home = d["home_ids"].astype(str)
    return X, Y, feat, home

def pick_device(choice):
    if choice=="cpu": return "cpu"
    if choice=="cuda": return "cuda" if torch.cuda.is_available() else "cpu"
    if choice=="mps":  return "mps"  if torch.backends.mps.is_available() else "cpu"
    if torch.cuda.is_available(): return "cuda"
    if torch.backends.mps.is_available(): return "mps"
    return "cpu"

def load_model(ckpt, F, device):
    from src.models.seq2seq_lstm import Seq2SeqLSTM
    m = Seq2SeqLSTM(input_size=F).to(device)
    sd = torch.load(ckpt, map_location=device)
    state = sd["model"] if "model" in sd else sd
    m.load_state_dict(state, strict=False)
    m.eval()
    return m

def predict_batched(model, device, X, tgt_idx, H, batch_size=512):
    N = X.shape[0]
    out = np.empty((N, H, 1), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, N, batch_size):
            e = min(N, s+batch_size)
            xb = torch.from_numpy(X[s:e]).to(device)    # (B,Tin,F)
            y0 = xb[:, -1, tgt_idx]                     # (B,)
            pred = model(xb, y0, horizon=H)             # ?, normalize shape:
            if pred.dim()==2: pred = pred.unsqueeze(-1)
            if pred.dim()==3 and pred.shape[0]==H and pred.shape[1]==(e-s):
                pred = pred.transpose(0,1)              # (B,H,1)
            if pred.dim()==3 and pred.shape[1]==1 and pred.shape[2]==H:
                pred = pred.transpose(1,2)              # (B,H,1)
            if pred.shape[-1] != 1: pred = pred[..., :1]
            out[s:e] = pred.detach().cpu().numpy()
    return out

def metrics(y, yp):
    d = yp - y
    mae = float(np.mean(np.abs(d)))
    rmse = float(np.sqrt(np.mean(d**2)))
    return {"MAE": mae, "RMSE": rmse}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--horizons", type=str, default="24,72,168")
    ap.add_argument("--clusters_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--device", type=str, default="auto", choices=["auto","cpu","cuda","mps"])
    args = ap.parse_args()

    Hs = [int(x) for x in args.horizons.split(",") if x.strip()]
    X, Y, feat, home = load_npz(args.npz)
    F = X.shape[2]
    tgt = feat.index("consumption_kwh") if "consumption_kwh" in feat else 0

    labs = pd.read_csv(args.clusters_csv)
    labs["household_id"] = labs["household_id"].astype(str)
    df_idx = pd.DataFrame({"household_id": home})
    df_idx = df_idx.merge(labs, on="household_id", how="left")

    device = pick_device(args.device)
    model = load_model(args.ckpt, F, device)

    rows = []
    for H in Hs:
        Yp = predict_batched(model, device, X, tgt, H, batch_size=args.batch_size)
        for c, g in df_idx.groupby("cluster", dropna=False):
            idx = g.index.values
            if len(idx)==0: continue
            m = metrics(Y[idx, :H, :], Yp[idx, :H, :])
            c_int = int(c) if pd.notna(c) else -1
            rows.append({"Cluster": c_int, "Horizon": H, "MAE": m["MAE"], "RMSE": m["RMSE"]})

    out = pd.DataFrame(rows).sort_values(["Cluster","Horizon"])
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(out)
    print(f"→ wrote {args.out_csv}")

if __name__ == "__main__":
    main()
