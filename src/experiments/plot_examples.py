#!/usr/bin/env python3
import argparse, numpy as np, torch
from pathlib import Path
import matplotlib.pyplot as plt

def pick_device(choice):
    if choice=="cpu": return "cpu"
    if choice=="cuda": return "cuda" if torch.cuda.is_available() else "cpu"
    if choice=="mps":  return "mps"  if torch.backends.mps.is_available() else "cpu"
    if torch.cuda.is_available(): return "cuda"
    if torch.backends.mps.is_available(): return "mps"
    return "cpu"

def load_npz(p):
    d = np.load(p, allow_pickle=True)
    X = d["X_in"].astype(np.float32)          # (N,Tin,F)
    Y = d["y_out"].astype(np.float32)         # (N,Tout[,1])
    if Y.ndim==2: Y = Y[..., None]
    feat = list(d.get("feature_cols", []))
    t0s  = d["t0s"] if "t0s" in d else None   # datetime64 if you added it
    return X, Y, feat, t0s

def load_scaler(path):
    try:
        d = np.load(path)
        return float(d["target_mean"]), float(d["target_std"])
    except Exception:
        return None, None

def load_model(ckpt_path, F, device):
    from src.models.seq2seq_lstm import Seq2SeqLSTM
    m = Seq2SeqLSTM(input_size=F).to(device)
    sd = torch.load(ckpt_path, map_location=device)
    state = sd.get("model", sd)
    m.load_state_dict(state, strict=False)
    m.eval()
    return m

def predict(model, device, X1, tgt_idx, H):
    xb = torch.from_numpy(X1[None]).to(device)     # (1,Tin,F)
    y0 = xb[:, -1, tgt_idx]                        # (1,)
    with torch.no_grad():
        pred = model(xb, y0, horizon=H)
        if pred.dim()==2: pred = pred.unsqueeze(-1)
        if pred.dim()==3 and pred.shape[0]==H and pred.shape[1]==1:
            pred = pred.transpose(0,1)
        if pred.dim()==3 and pred.shape[1]==1 and pred.shape[2]==H:
            pred = pred.transpose(1,2)
        if pred.shape[-1]!=1: pred = pred[..., :1]
        return pred.squeeze(0).cpu().numpy()[:,0]  # (H,)

def hrange(t0, Tin, H):
    """Return arrays of datetimes for history and future given t0 (numpy datetime64[h])."""
    # use hour resolution to be cheap; matplotlib handles datetime64
    t0 = np.datetime64(t0, 'h')
    hist = t0 - np.arange(Tin, 0, -1).astype('timedelta64[h]')
    fut  = t0 + np.arange(0, H, 1).astype('timedelta64[h]')
    return hist, fut

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="BDM NPZ (with behavior features)")
    ap.add_argument("--ckpt_bdm", required=True, help="OurFramework_BDM checkpoint")
    ap.add_argument("--npz_nobdm", default="", help="Optional NPZ for NoBDM")
    ap.add_argument("--ckpt_nobdm", default="", help="Optional NoBDM checkpoint")
    ap.add_argument("--idx", type=int, default=0, help="which test window")
    ap.add_argument("--horizons", type=str, default="168", help="comma list, e.g. 24,72,168")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", type=str, default="auto", choices=["auto","cpu","cuda","mps"])
    ap.add_argument("--denorm_scaler", default="", help="optional path to scaler.npz (with target_std)")
    ap.add_argument("--use_dates", action="store_true", help="label x-axis with datetimes using NPZ t0s")
    ap.add_argument("--ylim", default="", help="manual y-limits, e.g. '0,3' (applied to all panels)")
    ap.add_argument("--robust_ylim", type=float, default=0.0, help="if >0, clamp to [p, 100-p] percentiles (e.g., 1.0)")
    args = ap.parse_args()

    device = pick_device(args.device)
    Hs = [int(h) for h in args.horizons.split(",") if h.strip()]

    # Load BDM data (always used for context + ground truth)
    X_bdm, Y_bdm, feat_bdm, t0s_bdm = load_npz(args.npz)
    tgt_bdm = feat_bdm.index("consumption_kwh") if "consumption_kwh" in feat_bdm else 0
    Tin = X_bdm.shape[1]

    # Optional NoBDM data (used only if provided)
    X_nbdm = Y_nbdm = feat_nbdm = t0s_nbdm = None
    tgt_nbdm = None
    if args.ckpt_nobdm and args.npz_nobdm:
        X_nbdm, Y_nbdm, feat_nbdm, t0s_nbdm = load_npz(args.npz_nobdm)
        tgt_nbdm = feat_nbdm.index("consumption_kwh") if "consumption_kwh" in feat_nbdm else 0

    mean,std = (None,None)
    if args.denorm_scaler:
        mean,std = load_scaler(args.denorm_scaler)

    # models
    m_bdm = load_model(args.ckpt_bdm, X_bdm.shape[2], device)
    m_nbdm = None
    if args.ckpt_nobdm and X_nbdm is not None:
        m_nbdm = load_model(args.ckpt_nobdm, X_nbdm.shape[2], device)

    # select one sample
    X1_bdm = X_bdm[args.idx]          # (Tin,F_bdm)
    Y1     = Y_bdm[args.idx,:,0]      # (Tout,)
    X1_nbdm = X_nbdm[args.idx] if X_nbdm is not None else None
    t0 = (t0s_bdm[args.idx] if (args.use_dates and t0s_bdm is not None) else None)

    # figure
    import math
    cols = min(3, len(Hs))
    rows = int(math.ceil(len(Hs)/cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 3.5*rows), squeeze=False)

    # for robust y-limits gather values
    gather_vals = []

    for k,H in enumerate(Hs):
        r, c = divmod(k, cols)
        ax = axes[r][c]

        # predictions
        yhat_bdm = predict(m_bdm, device, X1_bdm, tgt_bdm, H)              # (H,)
        yhat_nbdm = predict(m_nbdm, device, X1_nbdm, tgt_nbdm, H) if m_nbdm else None

        # actual future from BDM NPZ
        y_true = Y1[:H]

        # optional de-normalize to kW
        if std is not None:
            y_true = y_true*std + (mean or 0.0)
            yhat_bdm = yhat_bdm*std + (mean or 0.0)
            if yhat_nbdm is not None:
                yhat_nbdm = yhat_nbdm*std + (mean or 0.0)
            ctx = X1_bdm[:, tgt_bdm]*std + (mean or 0.0)
            ylabel = "kW"
        else:
            ctx = X1_bdm[:, tgt_bdm]
            ylabel = "standardized load"

        # x-axes
        if t0 is not None:
            hx, fx = hrange(t0, Tin, H)     # datetime64
            ax.plot(hx, ctx, color="gray", alpha=0.7, lw=1.2, label="History" if k==0 else None)
            ax.plot(fx, y_true, lw=2.0, label="Actual")
            ax.plot(fx, yhat_bdm, lw=2.0, alpha=0.9, label="OurFramework_BDM")
            if yhat_nbdm is not None:
                ax.plot(fx, yhat_nbdm, lw=1.8, alpha=0.9, label="OurFramework_NoBDM")
            ax.axvline(t0, color="k", lw=0.8)
            ax.set_xlabel("Time")
        else:
            t_hist = np.arange(-Tin, 0)
            ax.plot(t_hist, ctx, color="gray", alpha=0.7, lw=1.2, label="history" if k==0 else None)
            ax.plot(np.arange(H), y_true, lw=2.0, label="Actual")
            ax.plot(np.arange(H), yhat_bdm, lw=2.0, alpha=0.9, label="OurFramework_BDM")
            if yhat_nbdm is not None:
                ax.plot(np.arange(H), yhat_nbdm, lw=1.8, alpha=0.9, label="OurFramework_NoBDM")
            ax.axvline(0, color="k", lw=0.8)
            ax.set_xlabel("Steps ahead (hourly)")

        ax.grid(True, alpha=0.3)
        ax.set_title(f"Horizon = {H} steps")
        ax.set_ylabel(ylabel)

        if args.robust_ylim > 0:
            gather_vals += [ctx, y_true, yhat_bdm] + ([yhat_nbdm] if yhat_nbdm is not None else [])

    # y-limits
    if args.ylim:
        y0,y1 = [float(v) for v in args.ylim.split(",")]
        for ax in axes.ravel(): ax.set_ylim(y0, y1)
    elif args.robust_ylim > 0 and gather_vals:
        v = np.concatenate([g.ravel() for g in gather_vals])
        p = args.robust_ylim
        lo, hi = np.nanpercentile(v, [p, 100-p])
        for ax in axes.ravel(): ax.set_ylim(lo, hi)

    # legend once
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)))
    fig.suptitle("Forecast vs Actual (with context)")
    fig.tight_layout(rect=[0,0,1,0.95])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"→ wrote {args.out}")

if __name__ == "__main__":
    main()
