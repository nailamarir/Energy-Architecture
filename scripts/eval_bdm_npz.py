# scripts/eval_bdm_npz.py
import argparse
import numpy as np
import pandas as pd
import torch
from pandas import to_datetime
from src.models.seq2seq_lstm import Seq2SeqLSTM  # your model class

def iter_windows_for_household(sub: pd.DataFrame, ts_col: str, y_col: str,
                               window_in: int, horizon: int):
    """
    Stream (X_window, y_true, t_out) for a single household to avoid large RAM spikes.
    X_window is univariate history of length `window_in`.
    """
    sub = sub.sort_values(ts_col).reset_index(drop=True)
    y = sub[y_col].astype(float).values
    t = to_datetime(sub[ts_col], utc=False, errors="coerce")
    n = len(sub)
    for start in range(0, n - window_in - horizon + 1):
        in_lo = start
        in_hi = start + window_in
        out_ix = start + window_in + horizon - 1
        Xw = y[in_lo:in_hi]            # (T,)
        y_true = y[out_ix]             # scalar
        t_out = t.iloc[out_ix]
        yield Xw, y_true, t_out

def chunked(iterator, batch_size: int):
    """Yield lists of length <= batch_size from any iterator."""
    buf = []
    for item in iterator:
        buf.append(item)
        if len(buf) >= batch_size:
            yield buf
            buf = []
    if buf:
        yield buf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Hourly CSV with columns: timestamp, household_id, consumption_kwh")
    ap.add_argument("--ckpt", required=True, help="Path to best.pt (state_dict)")
    ap.add_argument("--out",  required=True, help="Output .npz (e.g., results/bdm_h24.npz)")
    ap.add_argument("--window_in", type=int, default=168, help="input window length (hours)")
    ap.add_argument("--horizon",   type=int, required=True, help="forecast horizon (hours): 24, 72, 168")
    ap.add_argument("--id_col", default="household_id")
    ap.add_argument("--ts_col", default="timestamp")
    ap.add_argument("--y_col",  default="consumption_kwh")
    # model hparams (change if you trained with different values)
    ap.add_argument("--hidden_size", type=int, default=128)
    ap.add_argument("--num_layers",  type=int, default=2)
    ap.add_argument("--dropout",     type=float, default=0.1)
    # normalization
    ap.add_argument("--denorm_mean", type=float, default=None)
    ap.add_argument("--denorm_std",  type=float, default=None)
    # memory & filtering
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--limit_households", type=int, default=None,
                    help="process only first N households (for quick sanity)")
    ap.add_argument("--start", type=str, default=None, help="ISO start (inclusive), e.g. 2023-01-01")
    ap.add_argument("--end",   type=str, default=None, help="ISO end (exclusive), e.g. 2023-03-01")
    args = ap.parse_args()

    # 1) Load & filter data
    df = pd.read_csv(args.csv)
    for c in (args.id_col, args.ts_col, args.y_col):
        if c not in df.columns:
            raise SystemExit(f"Missing required column '{c}' in {args.csv}")
    df[args.ts_col] = to_datetime(df[args.ts_col], utc=False, errors="coerce")
    df = df.dropna(subset=[args.ts_col, args.y_col, args.id_col])

    if args.start:
        df = df[df[args.ts_col] >= to_datetime(args.start)]
    if args.end:
        df = df[df[args.ts_col] <  to_datetime(args.end)]
    if df.empty:
        raise SystemExit("No rows after filters; check --start/--end or input data.")

    # 2) Rebuild model exactly as trained (univariate input_size=1)
    model = Seq2SeqLSTM(
        input_size=1,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout
    )
    state = torch.load(args.ckpt, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=False)
    model.eval()

    # 3) Stream per household, predict in batches
    all_true, all_pred, all_ts, all_hh = [], [], [], []
    hh_ids = df[args.id_col].drop_duplicates().tolist()
    if args.limit_households is not None:
        hh_ids = hh_ids[:args.limit_households]

    total_hh = len(hh_ids)
    for i, hh in enumerate(hh_ids, 1):
        sub = df[df[args.id_col] == hh]
        win_iter = iter_windows_for_household(sub, args.ts_col, args.y_col,
                                              args.window_in, args.horizon)

        for batch in chunked(win_iter, args.batch_size):
            X_list, y_list, t_list = zip(*batch)        # tuples
            X_np = np.stack(X_list, axis=0)            # (B, T)

            # encoder input (B, T, 1)
            X_tensor = torch.tensor(X_np, dtype=torch.float32).unsqueeze(-1)
            # decoder seed: last observed consumption as 1-D (B,)
            y_seed = X_tensor[:, -1, 0]                # (B,)

            with torch.no_grad():
                # Prefer signature (x, y_seed, steps=horizon)
                yhat = None
                tried = []
                try:
                    yhat = model(X_tensor, y_seed, steps=args.horizon)
                except TypeError as e:
                    tried.append("(x, y_seed, steps)")
                    try:
                        # Some implementations want (B,1) seed
                        yhat = model(X_tensor, y_seed.unsqueeze(-1), steps=args.horizon)
                    except TypeError:
                        tried.append("(x, y_seed[:,None], steps)")
                        try:
                            # Some don’t take steps; they infer 1-step
                            yhat = model(X_tensor, y_seed)
                        except TypeError:
                            tried.append("(x, y_seed)")
                            # Last fallback
                            yhat = model(X_tensor, y_seed.unsqueeze(-1))

                if isinstance(yhat, (tuple, list)):
                    yhat = yhat[0]
                yhat = torch.as_tensor(yhat)

                # Normalize to (B,) final predictions:
                if yhat.ndim == 3:      # (B, steps, 1)
                    yhat = yhat[:, -1, 0]
                elif yhat.ndim == 2:    # (B, steps) or (B,1)
                    yhat = yhat[:, -1]
                else:                    # (B,)
                    yhat = yhat

                y_pred = yhat.cpu().numpy()

            all_true.append(np.asarray(y_list))
            all_pred.append(y_pred)
            all_ts.append(np.asarray(t_list, dtype="datetime64[ns]"))
            all_hh.append(np.full(len(y_list), hh))

        if i % 25 == 0 or i == total_hh:
            print(f"[info] processed {i}/{total_hh} households")

    if not all_true:
        raise SystemExit("No samples produced—check window/horizon or filters.")

    y_true = np.concatenate(all_true, axis=0)
    y_pred = np.concatenate(all_pred, axis=0)
    t_out  = np.concatenate(all_ts,   axis=0)
    h_out  = np.concatenate(all_hh,   axis=0)

    # 4) Optional de-normalization (if you trained on z-scores)
    if args.denorm_mean is not None and args.denorm_std is not None:
        y_true = y_true * args.denorm_std + args.denorm_mean
        y_pred = y_pred * args.denorm_std + args.denorm_mean

    # 5) Save
    np.savez(args.out,
             y_true=y_true,
             y_pred=y_pred,
             timestamps=t_out,
             household_ids=h_out)
    print(f"[OK] wrote {args.out} | N={len(y_true):,} | households={len(h_out):,}")

if __name__ == "__main__":
    main()
