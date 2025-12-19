import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

def lifestyle_features_from_loadshape(loadshape_df):
    """Compute cluster features from [days x 96] daily loadshape matrix."""
    X = loadshape_df.ffill(axis=1).fillna(0)
    # mean profile and normalized shape
    mean_shape = X.mean(axis=0).values  # [96]
    mean_shape_norm = mean_shape / (np.max(mean_shape) + 1e-6)
    # simple summary stats
    morning = mean_shape[24:48].mean()   # 6:00-12:00
    afternoon = mean_shape[48:72].mean() # 12:00-18:00
    evening = mean_shape[72:92].mean()   # 18:00-23:00 (approx)
    night = np.r_[mean_shape[0:24], mean_shape[92:96]].mean()
    ratios = np.array([morning, afternoon, evening, night])
    ratios = ratios / (ratios.sum() + 1e-6)
    # stitch features
    feats = np.r_[mean_shape_norm, ratios]
    return feats  # length 96 + 4 = 100

def cluster_homes(feature_dict, n_clusters=4, random_state=42):
    home_ids = list(feature_dict.keys())
    X = np.vstack([feature_dict[h] for h in home_ids])
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)
    labels = km.fit_predict(X)
    centers = km.cluster_centers_
    return {h: int(lbl) for h, lbl in zip(home_ids, labels)}, centers
