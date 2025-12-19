#!/usr/bin/env python3
"""
Evaluate:
- Baselines: MLP, persistence, seasonal-naive (D-7), optional ARIMA (slow)
- Our framework: Clustering + (BDM or No-BDM) + Seq2Seq LSTM
- Multi-horizon: 1-step (15m), 4-step (1h), 96-step (1d)
- Per-cluster metrics
Outputs:
- outputs/metrics_overview.csv (methods x metrics)
- outputs/metrics_per_cluster.csv
- outputs/metrics_ablation.csv (BDM vs No-BDM)
- outputs/horizon_curve.csv (per horizon and method)
"""

import os, argparse, json, warnings
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.data.features import add_calendar_features, daily_loadshape_matrix
from src.data.behavior import maybe_add_bdm
from src.data.dataset import SlidingWindowDataset
from src.data.clustering import lifestyle_features_from_loadshape, cluster_homes
from src.models.seq2seq_lstm import Seq2SeqLSTM
from src.models.baselines import MLPBaseline, persistence_baseline, seasonal_naive
from src.utils.metrics import metrics_dict

warnings.filterwarnings("ignore")

def _prep_df(df, use_bdm: bool, tz='UTC'):
    df = add_calendar_features(df, tz=tz)
    df = maybe_add_bdm(df, use_bdm=use_bdm)
    return df

def _make_loaders(df_home, context, horizon, batch=256):
    ds = SlidingWindowDataset(df_home, context=context, horizon=horizon)
    n = len(ds); idx = np.arange(n)
    # chronological split
    tr, va = train_test_split(idx, test_size=0.2, shuffle=False)
    tr_loader = DataLoader(torch.utils.data.Subset(ds, tr), batch_size=batch, shuffle=True)
    va_loader = DataLoader(torch.utils.data.Subset(ds, va), batch_size=batch, shuffle=False)
    return tr_loader, va_loader

def _train_seq2seq(loaders, input_size, horizon, epochs=2, device='cpu'):
    model = Seq2SeqLSTM(input_size=input_size).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.L1Loss()
    for ep in range(epochs):
        model.train()
        for tr, _ in loaders:
            for xb, yb in tr:
                xb, yb = xb.to(device), yb.to(device)
                y_last = xb[:, -1, 0]
                pred = model(xb, y_last, horizon=horizon)
                loss = loss_fn(pred, yb)
                opt.zero_grad(); loss.backward(); opt.step()
    return model

def _eval_loader(model, loader, horizon, device='cpu'):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            y_last = xb[:, -1, 0]
            pred = model(xb, y_last, horizon=horizon)
            ys.append(yb); ps.append(pred)
    y = torch.cat(ys, 0); p = torch.cat(ps, 0)
    return metrics_dict(y, p)

def _eval_baseline(baseline_fn, loader, horizon, device='cpu'):
    ys, ps = [], []
    with torch.no_grad():
        for xb, yb in loader:
            pred = baseline_fn(xb.to(device), horizon=horizon)
            ys.append(yb); ps.append(pred.cpu())
    y = torch.cat(ys, 0); p = torch.cat(ps, 0)
    return metrics_dict(y, p)

def _eval_mlp(loader, context, nfeat, horizon, device='cpu', epochs=5):
    model = MLPBaseline(input_size=context*nfeat, hidden=256, horizon=horizon).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.L1Loss()
    # Build merged loaders for training
    Xs, Ys = [], []
    for xb, yb in loader:
        Xs.append(xb); Ys.append(yb)
    X = torch.cat(Xs, 0).to(device)
    Y = torch.cat(Ys, 0).to(device)
    for _ in range(epochs):
        pred = model(X)
        loss = loss_fn(pred, Y)
        opt.zero_grad(); loss.backward(); opt.step()
    # Eval on same validation loader (quick baseline)
    with torch.no_grad():
        pred = model(X).detach().cpu()
        met = metrics_dict(Y.detach().cpu(), pred)
    return met

def cluster_and_train(df_all, use_bdm, context, horizon, epochs, device, n_clusters):
    # Build features for clustering
    feature_by_home = {}
    for hid in df_all['home_id'].unique():
        mat = daily_loadshape_matrix(df_all, hid)
        feature_by_home[hid] = lifestyle_features_from_loadshape(mat)
    labels, centers = cluster_homes(feature_by_home, n_clusters=n_clusters)
    clusters = {}
    for h, c in labels.items(): clusters.setdefault(c, []).append(h)
    # Per-cluster training & eval
    results = {}
    for c, hids in clusters.items():
        loaders = []
        for hid in hids:
            d = df_all[df_all['home_id']==hid]
            d = _prep_df(d, use_bdm=use_bdm)
            tr, va = _make_loaders(d, context=context, horizon=horizon, batch=256)
            loaders.append((tr, va))
        # train seq2seq per-cluster
        input_size = 7
        model = _train_seq2seq(loaders, input_size, horizon, epochs=epochs, device=device)
        # eval
        mets_list = []
        for _, va in loaders:
            mets_list.append(_eval_loader(model, va, horizon, device=device))
        # average cluster metrics
        results[c] = {k: float(np.mean([m[k] for m in mets_list])) for k in mets_list[0].keys()}
    return labels, results

def main(args):
    # Load data
    parse_dates = ['timestamp'] if args.data_path.lower().endswith('.csv') else None
    df = pd.read_parquet(args.data_path) if args.data_path.endswith('.parquet') else pd.read_csv(args.data_path, parse_dates=parse_dates)
    # Optionally subset for a faster dry-run
    if args.max_homes > 0:
        homes = df['home_id'].astype(str).unique()[:args.max_homes]
        df = df[df['home_id'].astype(str).isin(homes)].copy()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    horizons = [1, 4, 96]  # 15m, 1h, 1d
    methods = ['Persistence', 'SeasonalNaive', 'MLP', 'OurFramework_BDM', 'OurFramework_NoBDM']

    # 1) Global split by home for a fair baseline evaluation
    homes = df['home_id'].astype(str).unique()
    mets_overview = []
    mets_horizon = []

    for H in horizons:
        # Build a pooled validation loader (for baselines & quick MLP)
        # Use the first K homes to create one pooled loader
        pooled = []
        for hid in homes[:min(len(homes), args.baseline_homes)]:
            d = df[df['home_id'].astype(str)==hid].copy()
            d = _prep_df(d, use_bdm=True)
            _, va = _make_loaders(d, context=args.context, horizon=H, batch=512)
            pooled.append(va)

        # Evaluate baselines
        # Persistence
        per_mets = []
        for va in pooled:
            per_mets.append(_eval_baseline(lambda x, horizon=H: persistence_baseline(x, horizon=horizon), va, horizon=H, device=device))
        per_avg = {k: float(np.mean([m[k] for m in per_mets])) for k in per_mets[0].keys()}

        # Seasonal Naive (D-7)
        sea_mets = []
        for va in pooled:
            sea_mets.append(_eval_baseline(lambda x, horizon=H: seasonal_naive(x, horizon=horizon, season=96), va, horizon=H, device=device))
        sea_avg = {k: float(np.mean([m[k] for m in sea_mets])) for k in sea_mets[0].keys()}

        # MLP (quick baseline): train on pooled VA (approximate, fast)
        # concatenate batches from pooled VA
        Xs, Ys = [], []
        for va in pooled:
            for xb, yb in va:
                Xs.append(xb); Ys.append(yb)
        Xva = torch.cat(Xs, 0); Yva = torch.cat(Ys, 0)
        nfeat = Xva.shape[-1]
        mlp = MLPBaseline(input_size=args.context*nfeat, hidden=256, horizon=H).to(device)
        opt = torch.optim.Adam(mlp.parameters(), lr=1e-3)
        loss_fn = torch.nn.L1Loss()
        for _ in range(args.mlp_epochs):
            pred = mlp(Xva.to(device)); loss = loss_fn(pred, Yva.to(device))
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            pred = mlp(Xva.to(device)).cpu()
            mlp_avg = metrics_dict(Yva.cpu(), pred)

        # Framework (BDM vs NoBDM) with clustering
        labels_bdm, cl_m_bdm = cluster_and_train(df, use_bdm=True,  context=args.context, horizon=H, epochs=args.epochs, device=device, n_clusters=args.clusters)
        labels_nbdm, cl_m_nbdm = cluster_and_train(df, use_bdm=False, context=args.context, horizon=H, epochs=args.epochs, device=device, n_clusters=args.clusters)

        # average per-cluster to single-line overview
        avg_bdm  = {k: float(np.mean([m[k] for m in cl_m_bdm.values()])) for k in next(iter(cl_m_bdm.values())).keys()}
        avg_nbdm = {k: float(np.mean([m[k] for m in cl_m_nbdm.values()])) for k in next(iter(cl_m_nbdm.values())).keys()}

        mets_overview.append(['Persistence', H, per_avg['MAE'], per_avg['RMSE'], per_avg['MAPE']])
        mets_overview.append(['SeasonalNaive', H, sea_avg['MAE'], sea_avg['RMSE'], sea_avg['MAPE']])
        mets_overview.append(['MLP', H, mlp_avg['MAE'], mlp_avg['RMSE'], mlp_avg['MAPE']])
        mets_overview.append(['OurFramework_BDM', H, avg_bdm['MAE'], avg_bdm['RMSE'], avg_bdm['MAPE']])
        mets_overview.append(['OurFramework_NoBDM', H, avg_nbdm['MAE'], avg_nbdm['RMSE'], avg_nbdm['MAPE']])

        # save horizon curves
        for mname, m in [('Persistence', per_avg), ('SeasonalNaive', sea_avg), ('MLP', mlp_avg), ('OurFramework_BDM', avg_bdm), ('OurFramework_NoBDM', avg_nbdm)]:
            mets_horizon.append([mname, H, m['MAE'], m['RMSE'], m['MAPE']])

        # write per-cluster tables for the long horizon (e.g., H=96) only
        if H == 96:
            df_pc_bdm  = pd.DataFrame(cl_m_bdm).T;  df_pc_bdm.index.name = 'cluster'
            df_pc_nbdm = pd.DataFrame(cl_m_nbdm).T; df_pc_nbdm.index.name = 'cluster'
            os.makedirs('outputs', exist_ok=True)
            df_pc_bdm.to_csv('outputs/metrics_per_cluster_BDM.csv')
            df_pc_nbdm.to_csv('outputs/metrics_per_cluster_NoBDM.csv')

    overview = pd.DataFrame(mets_overview, columns=['Method','Horizon','MAE','RMSE','MAPE'])
    horizon_curve = pd.DataFrame(mets_horizon, columns=['Method','Horizon','MAE','RMSE','MAPE'])
    os.makedirs('outputs', exist_ok=True)
    overview.to_csv('outputs/metrics_overview.csv', index=False)
    horizon_curve.to_csv('outputs/horizon_curve.csv', index=False)

    # Clean ablation summary at H=96
    ab_bdm  = overview[(overview.Method=='OurFramework_BDM')  & (overview.Horizon==96)][['MAE','RMSE','MAPE']].mean().to_dict()
    ab_nbdm = overview[(overview.Method=='OurFramework_NoBDM') & (overview.Horizon==96)][['MAE','RMSE','MAPE']].mean().to_dict()
    pd.DataFrame([{'Variant':'BDM', **ab_bdm},{'Variant':'NoBDM', **ab_nbdm}]).to_csv('outputs/metrics_ablation.csv', index=False)

    print("Saved: outputs/metrics_overview.csv, outputs/horizon_curve.csv, outputs/metrics_per_cluster_*.csv, outputs/metrics_ablation.csv")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_path', type=str, required=True)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--clusters', type=int, default=4)
    ap.add_argument('--context', type=int, default=96)
    ap.add_argument('--baseline_homes', type=int, default=20, help='How many homes to pool for fast baselines')
    ap.add_argument('--mlp_epochs', type=int, default=3)
    ap.add_argument('--max_homes', type=int, default=50, help='Cap homes for quick experiment; set 0 for all')
    args = ap.parse_args()
    main(args)
