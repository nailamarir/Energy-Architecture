import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

class SlidingWindowDataset(Dataset):
    def __init__(self, df, context=96, horizon=96, feature_cols=None, target_col='power_kw'):
        self.df = df.copy()
        self.context = context
        self.horizon = horizon
        self.feature_cols = feature_cols or ['power_kw','hour_sin','hour_cos','dow_sin','dow_cos','is_weekend','occ_prob']
        # assume df sorted by time and single home per dataset instance
        self.values = self.df[self.feature_cols + [target_col]].values.astype(np.float32)
        self.X, self.y = self._make_windows(self.values, context, horizon, len(self.feature_cols))

    def _make_windows(self, values, context, horizon, nfeat):
        Xs, ys = [], []
        T = len(values)
        for t in range(context, T - horizon):
            Xs.append(values[t-context:t, :nfeat])
            ys.append(values[t:t+horizon, -1])
        return np.stack(Xs), np.stack(ys)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx])
        y = torch.from_numpy(self.y[idx])
        return x, y
