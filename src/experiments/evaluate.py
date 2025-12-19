#!/usr/bin/env python3
"""
Memory-safe evaluation for Seq2SeqLSTM on NPZ test split.
Normalizes model outputs to (B, H, 1) to match y_out for subtraction.

Usage:
  PYTHONPATH=. python -m src.experiments.evaluate \
    --model runs/bdm_lstm_H24_72_168_small/checkpoints/best.pt \
    --test  data/processed_small/test.npz \
    --horizons 24,72,168 \
    --out    runs/bdm_lstm_H24_72_168_small/metrics.json \
    --batch_size 512 --device auto
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch

def pick_device(choice: str):
    if choice == "cpu":  return "cpu"
    if choice == "cuda": return "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "mps":  return "mps"  if torch.backends.mps.is_available() else "cpu"
    if torch.cuda.is_available():      return "cuda"
    if torch.backends.mps.is_available(): return "mps"
    return "cpu"

def load_npz(path):
    d = np.load(path, allow_pickle=True)
    X = d["X_in"].astype(np.float32)   # (N,Tin,F)
    Y = d["y_out"].astype(np.float32)  # (N,Tout,1) or (N,Tout)
    if Y.ndim == 2:
        Y = Y[..., None]
    feat_cols = list(d.get("feature_cols", []))
    return X, Y, feat_cols

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--test",  required=True)
    ap.add_argument("--horizons", type=str, default="24,72,168")
    ap.add_argument("--out",   required=True)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--device", type=str, default="auto", choices=["auto","cpu","cuda","mps"])
    args = ap.parse_args()

    Hs = [int(x) for x in args.horizons.split(",") if x.strip()]
    maxH = max(Hs)
    device = pick_device(args.device)

    # -- data --
    X, Y, feat = load_npz(args.test)
    N, Tin, F = X.shape
    tgt_idx = feat.index("consumption_kwh") if "consumption_kwh" in feat else 0

    # -- model --
    from src.models.seq2seq_lstm import Seq2SeqLSTM
    model = Seq2SeqLSTM(input_size=F).to(device)
    ckpt = torch.load(args.model, map_location=device)
    state_dict = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    # -- online aggregation --
    mae_sum = {h: 0.0 for h in Hs}
    mse_sum = {h: 0.0 for h in Hs}
    denom   = {h: 0   for h in Hs}   # number of scalar elements

    bs = max(1, args.batch_size)
    with torch.no_grad():
        for start in range(0, N, bs):
            end = min(N, start + bs)
            xb = torch.from_numpy(X[start:end]).to(device)            # (B,Tin,F)
            yb = torch.from_numpy(Y[start:end, :maxH, :]).to(device)  # (B,maxH,1)

            B = xb.size(0)
            y_last = xb[:, -1, tgt_idx]                               # (B,)

            pred = model(xb, y_last, horizon=maxH)

            # ---- normalize pred to (B, maxH, 1) ----
            if pred.dim() == 2:                 # (B, H) -> (B, H, 1)
                pred = pred.unsqueeze(-1)
            if pred.dim() == 3:
                # If model returned (H, B, 1) time-first, transpose to (B, H, 1)
                if pred.shape[0] == maxH and pred.shape[1] == B:
                    pred = pred.transpose(0, 1)
                # If model returned (B, 1, H), swap to (B, H, 1)
                if pred.shape[1] == 1 and pred.shape[2] == maxH:
                    pred = pred.transpose(1, 2)
                # If last dim != 1, just keep the first channel
                if pred.shape[-1] != 1:
                    pred = pred[..., :1]

            # Sanity assert
            assert pred.shape[:2] == (B, maxH) and pred.shape[2] == 1, f"Unexpected pred shape {pred.shape}"

            diff = pred - yb                                          # (B,maxH,1)
            for h in Hs:
                d = diff[:, :h, :]
                mae_sum[h] += torch.abs(d).sum().item()
                mse_sum[h] += torch.square(d).sum().item()
                denom[h]   += d.numel()

    metrics = {str(h): {
        "MAE": mae_sum[h] / max(1, denom[h]),
        "RMSE": (mse_sum[h] / max(1, denom[h])) ** 0.5
    } for h in Hs}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"→ wrote {args.out} | device={device} | batch_size={bs}")

if __name__ == "__main__":
    main()
