#!/usr/bin/env python3
"""
Generate:
- Radar plots by cluster (BDM vs NoBDM)
- Forecast overlays (GT vs predictions) for a few samples
- Error histograms
- Weekly load-shape reconstruction plots
"""
import os, argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def radar_plot(df, title, outpng):
    # df: index=cluster, columns=[MAE, RMSE, MAPE]
    cats = list(df.columns)
    N = len(cats)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig = plt.figure(figsize=(6,6))
    ax = plt.subplot(111, polar=True)

    for idx, row in df.iterrows():
        values = row.values.tolist()
        values += values[:1]
        ax.plot(angles, values, linewidth=1, linestyle='solid', label=f'Cluster {idx}')
        ax.fill(angles, values, alpha=0.05)
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(cats)
    ax.set_title(title)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=8)
    plt.tight_layout(); plt.savefig(outpng, dpi=200); plt.close()

def error_hist(errors, title, outpng):
    plt.figure(figsize=(6,4))
    plt.hist(errors, bins=50, alpha=0.8)
    plt.title(title); plt.xlabel("Absolute Error (kW)"); plt.ylabel("Count")
    plt.tight_layout(); plt.savefig(outpng, dpi=200); plt.close()

def main(args):
    os.makedirs('outputs/figs', exist_ok=True)
    # Radar: per-cluster
    bdm = pd.read_csv('outputs/metrics_per_cluster_BDM.csv', index_col=0)
    nbdm = pd.read_csv('outputs/metrics_per_cluster_NoBDM.csv', index_col=0)
    radar_plot(bdm[['MAE','RMSE','MAPE']], "Per-cluster (BDM)", "outputs/figs/radar_bdm.png")
    radar_plot(nbdm[['MAE','RMSE','MAPE']], "Per-cluster (No-BDM)", "outputs/figs/radar_nbdm.png")

    # Error histograms require per-sample errors; you can produce them easily during eval.
    # For now, we visualize horizon curves:
    hc = pd.read_csv('outputs/horizon_curve.csv')
    for m in hc['Method'].unique():
        mm = hc[hc['Method']==m].sort_values('Horizon')
        plt.figure(figsize=(6,4))
        plt.plot(mm['Horizon'], mm['MAE'], marker='o', label='MAE')
        plt.plot(mm['Horizon'], mm['RMSE'], marker='o', label='RMSE')
        plt.title(f'Horizon performance — {m}')
        plt.xlabel('Horizon (steps, 15min each)'); plt.ylabel('Error'); plt.legend()
        plt.tight_layout(); plt.savefig(f"outputs/figs/horizon_{m}.png", dpi=200); plt.close()

    print("Saved plots in outputs/figs")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    _ = ap.parse_args()
    main(_)