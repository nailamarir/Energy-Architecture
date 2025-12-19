import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def load_overall(baselines_csv, bdm_json, nobdm_json, metric="RMSE"):
    dfb = pd.read_csv(baselines_csv)  # Method,Horizon,MAE,RMSE
    mbdm = json.load(open(bdm_json))
    mnob = json.load(open(nobdm_json))
    def rows(m, name):
        return [{"Method": name, "Horizon": int(h), metric: m[str(h)][metric]} for h in (24,72,168)]
    dff = pd.DataFrame(rows(mbdm, "OurFramework_BDM") + rows(mnob, "OurFramework_NoBDM"))
    all_df = pd.concat([dfb[["Method","Horizon",metric]], dff], ignore_index=True)
    # order horizons
    all_df = all_df[all_df["Horizon"].isin([24,72,168])]
    return all_df

def radar(ax, values_by_label, labels, title="", rpad=0.05):
    # values_by_label: dict{name -> [v1..vn]}
    N = len(labels)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # close loop
    # radial limit
    vmax = 0.0
    for vs in values_by_label.values():
        vmax = max(vmax, max(vs))
    rmax = vmax * (1 + rpad) if vmax > 0 else 1.0
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.degrees(angles[:-1]), labels)
    ax.set_ylim(0, rmax)
    for name, vs in values_by_label.items():
        vals = vs + vs[:1]
        ax.plot(angles, vals, marker="o", label=name)
        ax.fill(angles, vals, alpha=0.08)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

def plot_overall(baselines_csv, bdm_json, nobdm_json, out_png, metric="RMSE"):
    df = load_overall(baselines_csv, bdm_json, nobdm_json, metric=metric)
    methods = ["Persistence","SeasonalNaive","MLP","OurFramework_BDM","OurFramework_NoBDM"]
    Hs = [24,72,168]
    values_by_label = {}
    for m in methods:
        g = df[df["Method"]==m].sort_values("Horizon")
        if g.empty: continue
        vals = [float(g[g["Horizon"]==h][metric].values[0]) for h in Hs]
        values_by_label[m] = vals
    fig = plt.figure(figsize=(7,7))
    ax = plt.subplot(111, polar=True)
    radar(ax, values_by_label, [str(h) for h in Hs], title=f"{metric} across horizons")
    ax.legend(loc="upper right", bbox_to_anchor=(1.25,1.05))
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    print(f"→ wrote {out_png}")

def load_per_cluster(table_csv):
    # expects columns: Cluster,Horizon,MAE,RMSE
    df = pd.read_csv(table_csv)
    df = df[df["Horizon"].isin([24,72,168])]
    return df

def plot_per_cluster(table_bdm_csv, table_nobdm_csv, out_png, metric="RMSE"):
    dfb = load_per_cluster(table_bdm_csv)
    dfn = load_per_cluster(table_nobdm_csv)
    clusters = sorted(set(dfb["Cluster"]).union(set(dfn["Cluster"])))
    Hs = [24,72,168]
    # grid size
    n = len(clusters)
    cols = min(4, max(1, int(math.ceil(math.sqrt(n)))))
    rows = int(math.ceil(n / cols))
    fig = plt.figure(figsize=(4*cols, 4*rows))
    for i,c in enumerate(clusters, start=1):
        ax = plt.subplot(rows, cols, i, polar=True)
        v_bdm, v_nbdm = [], []
        for h in Hs:
            vb = dfb[(dfb["Cluster"]==c)&(dfb["Horizon"]==h)]
            vn = dfn[(dfn["Cluster"]==c)&(dfn["Horizon"]==h)]
            v_bdm.append(float(vb[metric].values[0]) if not vb.empty else np.nan)
            v_nbdm.append(float(vn[metric].values[0]) if not vn.empty else np.nan)
        values_by_label = {}
        if not all(np.isnan(v_bdm)): values_by_label["BDM"]   = [float(x) for x in v_bdm]
        if not all(np.isnan(v_nbdm)): values_by_label["NoBDM"] = [float(x) for x in v_nbdm]
        radar(ax, values_by_label, [str(h) for h in Hs], title=f"Cluster {c} ({metric})")
        if i==1: ax.legend(loc="upper right", bbox_to_anchor=(1.35,1.05))
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    print(f"→ wrote {out_png}")

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("overall")
    p0.add_argument("--baselines_csv", required=True)
    p0.add_argument("--bdm_json", required=True)
    p0.add_argument("--nobdm_json", required=True)
    p0.add_argument("--metric", choices=["MAE","RMSE"], default="RMSE")
    p0.add_argument("--out", required=True)

    p1 = sub.add_parser("per_cluster")
    p1.add_argument("--table_bdm_csv", required=True)
    p1.add_argument("--table_nobdm_csv", required=True)
    p1.add_argument("--metric", choices=["MAE","RMSE"], default="RMSE")
    p1.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "overall":
        plot_overall(args.baselines_csv, args.bdm_json, args.nobdm_json, args.out, metric=args.metric)
    else:
        plot_per_cluster(args.table_bdm_csv, args.table_nobdm_csv, args.out, metric=args.metric)

if __name__ == "__main__":
    main()
