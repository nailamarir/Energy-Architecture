#!/usr/bin/env python3
"""
Train Seq2SeqLSTM on NPZ splits with multi-horizon validation.
Works with preprocessing outputs (train.npz/val.npz) and infers the target
channel from feature_cols ('consumption_kwh') when available.

Usage:
  PYTHONPATH=. python -m src.experiments.train \
    --train data/processed/train.npz \
    --val   data/processed/val.npz \
    --out   runs/bdm_lstm_H24_72_168 \
    --epochs 30 --batch_size 64 --lr 1e-3 \
    --horizons 24,72,168 --device auto --seed 42
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ----------------------------
# Args / utils
# ----------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True, help="Path to train.npz")
    p.add_argument("--val", required=True, help="Path to val.npz")
    p.add_argument("--out", required=True, help="Run output dir (will be created)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--horizons", type=str, default="24,72,168")
    p.add_argument("--device", type=str, default="auto", choices=["auto","cpu","cuda","mps"])
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()

def pick_device(choice: str) -> str:
    if choice == "cpu": return "cpu"
    if choice == "cuda": return "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "mps":  return "mps"  if torch.backends.mps.is_available() else "cpu"
    if torch.cuda.is_available(): return "cuda"
    if torch.backends.mps.is_available(): return "mps"
    return "cpu"

def load_npz(path):
    d = np.load(path, allow_pickle=True)
    X = d["X_in"].astype(np.float32)      # (N, Tin, F)
    Y = d["y_out"].astype(np.float32)     # (N, Tout, 1) or (N, Tout) depending on preproc
    feat_cols = list(d.get("feature_cols", []))
    # normalize Y to (N, Tout, 1) if needed
    if Y.ndim == 2:
        Y = Y[..., None]
    return X, Y, feat_cols

class NPZSet(Dataset):
    def __init__(self, X, Y):
        self.X = torch.from_numpy(X).float()
        self.Y = torch.from_numpy(Y).float()
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, i): return self.X[i], self.Y[i]

# ----------------------------
# Main
# ----------------------------
def main():
    args = parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = pick_device(args.device)
    horizons = [int(h) for h in args.horizons.split(",") if h.strip()]

    OUT = Path(args.out)
    (OUT / "checkpoints").mkdir(parents=True, exist_ok=True)

    # ---- Data
    Xtr, Ytr, feat_tr = load_npz(args.train)
    Xva, Yva, feat_va = load_npz(args.val)
    feat_cols = feat_tr or feat_va or []
    if "consumption_kwh" in feat_cols:
        tgt_idx = feat_cols.index("consumption_kwh")
    else:
        tgt_idx = 0  # fallback

    Tin, Tout, F = Xtr.shape[1], Ytr.shape[1], Xtr.shape[2]
    tr_loader = DataLoader(NPZSet(Xtr, Ytr), batch_size=args.batch_size, shuffle=True, drop_last=True)
    va_loader = DataLoader(NPZSet(Xva, Yva), batch_size=args.batch_size, shuffle=False)

    # ---- Model (prefer your implementation)
    try:
        from src.models.seq2seq_lstm import Seq2SeqLSTM
        model = Seq2SeqLSTM(input_size=F).to(device)

        def forward_step(xb, yb):
            """
            Ensure prediction shape is (B, T, 1) to match yb.
            Handles variants that return (B,T), (T,B,1), or (B,1,T).
            """
            B, T = xb.shape[0], yb.shape[1]
            y_last = xb[:, -1, tgt_idx]
            out = model(xb.to(device), y_last.to(device), horizon=T)

            if out.dim() == 2 and out.shape == (B, T):
                out = out.unsqueeze(-1)               # (B,T) -> (B,T,1)
            elif out.dim() == 3 and out.shape[0] == T and out.shape[1] == B:
                out = out.permute(1, 0, 2)            # (T,B,1) -> (B,T,1)
            elif out.dim() == 3 and out.shape[0] == B and out.shape[1] == 1 and out.shape[2] == T:
                out = out.permute(0, 2, 1)            # (B,1,T) -> (B,T,1)
            if out.dim() == 2 and out.numel() == B * T:
                out = out.view(B, T, 1)
            return out

    except Exception as e:
        print("[Warn] Could not import/use src.models.seq2seq_lstm.Seq2SeqLSTM:", e)
        # Minimal autoregressive fallback (avoid shadowing global nn)
        from torch import nn as tnn

        class Encoder(tnn.Module):
            def __init__(self, input_dim, hidden=128):
                super().__init__()
                self.lstm = tnn.LSTM(input_dim, hidden, batch_first=True)
            def forward(self, x):
                _, (h, c) = self.lstm(x)
                return h, c

        class Decoder(tnn.Module):
            def __init__(self, hidden=128):
                super().__init__()
                self.lstm = tnn.LSTM(1, hidden, batch_first=True)
                self.fc   = tnn.Linear(hidden, 1)
            def forward(self, y_prev, h, c):
                out, (h, c) = self.lstm(y_prev, (h, c))
                y = self.fc(out)
                return y, h, c

        class Seq2Seq(tnn.Module):
            def __init__(self, input_dim, hidden=128):
                super().__init__()
                self.enc = Encoder(input_dim, hidden)
                self.dec = Decoder(hidden)
            def rollout(self, src, y0, horizon):
                h, c = self.enc(src)
                y_prev = y0.unsqueeze(1)
                outs = []
                for _ in range(horizon):
                    y, h, c = self.dec(y_prev, h, c)
                    outs.append(y)
                    y_prev = y
                return torch.cat(outs, dim=1)  # (B,T,1)

        model = Seq2Seq(F).to(device)

        def forward_step(xb, yb):
            B, T = xb.shape[0], yb.shape[1]
            y_last = xb[:, -1, tgt_idx]
            out = model.rollout(xb.to(device), y_last.to(device), horizon=T)
            # ensure (B,T,1)
            if out.dim() == 2 and out.shape == (B, T):
                out = out.unsqueeze(-1)
            return out

    # ---- Optim/tracking
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    mse = nn.MSELoss()

    def eval_horizons():
        model.eval()
        agg = {h: 0.0 for h in horizons}
        n = 0
        with torch.no_grad():
            for xb, yb in va_loader:
                preds = forward_step(xb, yb)
                yb_d = yb.to(device)
                for h in horizons:
                    agg[h] += mse(preds[:, :h, :], yb_d[:, :h, :]).item()
                n += 1
        return {h: v / max(n, 1) for h, v in agg.items()}

    # ---- Train
    best = float("inf")
    best_path = OUT / "checkpoints" / "best.pt"

    for ep in range(1, args.epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            preds = forward_step(xb, yb)
            loss = mse(preds, yb.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()

        vl = eval_horizons()
        print(f"Epoch {ep:02d} | " + " ".join([f"MSE@{h}={vl[h]:.5f}" for h in horizons]))

        key = horizons[-1]
        if vl[key] < best:
            best = vl[key]
            torch.save(
                {"model": model.state_dict(),
                 "cfg": {"F": F, "Tin": Tin, "Tout": Tout, "tgt_idx": tgt_idx}},
                best_path,
            )
            (OUT / "best_metrics.json").write_text(json.dumps(vl, indent=2))
            print(f"  ↳ saved new best to {best_path}")

    print(f"Done. Best ckpt: {best_path} | device={device}")

if __name__ == "__main__":
    main()
