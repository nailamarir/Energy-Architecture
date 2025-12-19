# src/viz/plot_clusters.py
import argparse, os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)   # parquet with features (+ household_id column)
    p.add_argument("--labels", required=True)     # csv with [household_id, cluster]
    p.add_argument("--outdir", required=True)
    p.add_argument("--id_col", default="household_id")
    args = p.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # --- load
    X = pd.read_parquet(args.features)  # requires pyarrow or fastparquet (you installed fastparquet)
    if args.id_col not in X.columns:
        # if id is the index, pull it out
        X = X.reset_index().rename(columns={X.columns[0]: args.id_col})
    y = pd.read_csv(args.labels)

    # --- align
    df = pd.merge(y, X, on=args.id_col, how="inner")
    if df.empty:
        raise ValueError("No overlap between features and labels on '%s'." % args.id_col)

    # keep only numeric feature columns
    non_feat = {args.id_col, "cluster"}
    feat_all = [c for c in df.columns if c not in non_feat]
    num_df = df[feat_all].apply(pd.to_numeric, errors="coerce")   # coerce bad strings to NaN
    # drop fully-NaN columns
    feat_cols = [c for c in num_df.columns if not num_df[c].isna().all()]
    if not feat_cols:
        raise ValueError("No numeric feature columns after coercion. Check your features.parquet.")

    clean = pd.concat([df[["cluster"]], num_df[feat_cols]], axis=1)

    # 1) Cluster sizes
    counts = clean["cluster"].value_counts().sort_index()
    perc = (counts / counts.sum() * 100).round(2)
    sizes = pd.DataFrame({"cluster": counts.index, "count": counts.values, "percent": perc.values})
    sizes.to_csv(os.path.join(args.outdir, "cluster_sizes.csv"), index=False)

    plt.figure()
    plt.bar(sizes["cluster"].astype(str), sizes["count"].values)
    plt.title("Number of Households per Cluster")
    plt.xlabel("Cluster"); plt.ylabel("Count"); plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "cluster_sizes.png"), dpi=200)
    plt.close()

    # 2) Per-cluster feature means (z-scored for comparability)
    prof = clean.groupby("cluster")[feat_cols].mean()
    prof_std = (prof - prof.mean(axis=0)) / (prof.std(axis=0).replace(0, 1))

    prof.to_csv(os.path.join(args.outdir, "cluster_feature_means.csv"))
    prof_std.to_csv(os.path.join(args.outdir, "cluster_feature_means_standardized.csv"))

    plt.figure()
    im = plt.imshow(prof_std.values.astype(float), aspect="auto")
    plt.colorbar(im)
    plt.yticks(range(len(prof_std.index)), prof_std.index.astype(str))
    plt.xticks(range(len(feat_cols)), feat_cols, rotation=90)
    plt.title("Per-Cluster Mean Feature Values (z-scored)")
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "cluster_feature_means.png"), dpi=300)
    plt.close()

    # 3) PCA projection (optional; requires scikit-learn)
    try:
        from sklearn.decomposition import PCA
        Z = clean[feat_cols].fillna(0.0).values   # simple imputation
        pca = PCA(n_components=2, random_state=0)
        comp = pca.fit_transform(Z)
        clusters = clean["cluster"].values
        plt.figure()
        plt.scatter(comp[:,0], comp[:,1], s=8, c=clusters)  # let matplotlib pick colors
        plt.title("PCA of Features (colored by cluster)")
        plt.xlabel("PC1"); plt.ylabel("PC2"); plt.tight_layout()
        plt.savefig(os.path.join(args.outdir, "pca_clusters.png"), dpi=200)
        plt.close()
    except Exception as e:
        with open(os.path.join(args.outdir, "pca_warning.txt"), "w") as f:
            f.write(f"PCA skipped: {e}\nTry: pip install scikit-learn\n")

if __name__ == "__main__":
    main()
