import os, argparse
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from src.data.features import add_calendar_features, daily_loadshape_matrix
from src.data.behavior import occupancy_proxy, maybe_add_bdm
from src.data.dataset import SlidingWindowDataset
from src.data.clustering import lifestyle_features_from_loadshape, cluster_homes
from src.models.seq2seq_lstm import Seq2SeqLSTM
from src.models.baselines import MLPBaseline, persistence_baseline, seasonal_naive
from src.utils.metrics import metrics_dict

def prepare_home(df_home, context, horizon, batch_size=64, shuffle=True):
    df_home = add_calendar_features(df_home, tz='UTC')
    #df_home['occ_prob'] = occupancy_proxy(df_home)
    df_home = maybe_add_bdm(df_home, use_bdm=True)
    ds = SlidingWindowDataset(df_home, context=context, horizon=horizon)
    n = len(ds)
    idx = np.arange(n)
    train_idx, val_idx = train_test_split(idx, test_size=0.2, random_state=42, shuffle=False)
    train_loader = DataLoader(torch.utils.data.Subset(ds, train_idx), batch_size=batch_size, shuffle=shuffle)
    val_loader = DataLoader(torch.utils.data.Subset(ds, val_idx), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader

def train_one_cluster(df, home_ids, epochs, context, horizon, device):
    # concatenate loaders from all homes in cluster
    loaders = []
    for hid in home_ids:
        df_h = df[df['home_id']==hid].copy()
        tr, va = prepare_home(df_h, context, horizon)
        loaders.append((tr, va))
    # model
    input_size = 7  # features in dataset.SlidingWindowDataset default
    model = Seq2SeqLSTM(input_size=input_size).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.L1Loss()
    # training
    for ep in range(epochs):
        model.train()
        total = 0.0; count = 0
        for tr, _ in loaders:
            for xb, yb in tr:
                xb, yb = xb.to(device), yb.to(device)
                y_last = xb[:, -1, 0]  # last observed power
                pred = model(xb, y_last, horizon=yb.shape[1])
                loss = loss_fn(pred, yb)
                optim.zero_grad(); loss.backward(); optim.step()
                total += loss.item() * xb.size(0); count += xb.size(0)
        print(f"Epoch {ep+1}: train L1={total/max(count,1):.4f}")
    # validation metrics
    model.eval()
    with torch.no_grad():
        all_true=[]; all_pred=[]
        for _, va in loaders:
            for xb, yb in va:
                xb, yb = xb.to(device), yb.to(device)
                y_last = xb[:, -1, 0]
                pred = model(xb, y_last, horizon=yb.shape[1])
                all_true.append(yb); all_pred.append(pred)
        y_true = torch.cat(all_true, dim=0); y_pred = torch.cat(all_pred, dim=0)
        mets = metrics_dict(y_true, y_pred)
    return model, mets

def main(args):
    df = pd.read_parquet(args.data_path) if args.data_path.endswith('.parquet') else pd.read_csv(args.data_path, parse_dates=['timestamp'])
    # cluster by lifestyle
    feature_by_home = {}
    for hid in df['home_id'].unique():
        mat = daily_loadshape_matrix(df, hid)
        feature_by_home[hid] = lifestyle_features_from_loadshape(mat)
    labels, centers = cluster_homes(feature_by_home, n_clusters=args.clusters)
    clusters = {}
    for h, c in labels.items():
        clusters.setdefault(c, []).append(h)
    print("Cluster sizes:", {k: len(v) for k,v in clusters.items()})
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    results = {}
    models = {}
    for c, hids in clusters.items():
        model, mets = train_one_cluster(df, hids, args.epochs, args.context, args.horizon, device)
        results[c] = mets; models[c] = model
        print(f"Cluster {c} metrics:", mets)
    os.makedirs('outputs', exist_ok=True)
    pd.DataFrame(results).to_csv('outputs/cluster_metrics.csv')
    torch.save({ 'state_dicts': {int(k): v.state_dict() for k,v in models.items()}, 'labels': labels }, 'outputs/models.pt')
    print("Saved metrics to outputs/cluster_metrics.csv and models to outputs/models.pt")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_path', type=str, default='data/synthetic_15min.csv')
    ap.add_argument('--clusters', type=int, default=4)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--context', type=int, default=96)
    ap.add_argument('--horizon', type=int, default=96)
    args = ap.parse_args()
    main(args)
