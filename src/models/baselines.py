import torch
import torch.nn as nn

class MLPBaseline(nn.Module):
    def __init__(self, input_size, hidden=128, horizon=96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, horizon),
        )

    def forward(self, x):
        # x: [B, C, F] -> flatten
        b, c, f = x.shape
        x = x.reshape(b, c * f)
        return self.net(x)

def persistence_baseline(x, horizon=96):
    # x: [B, C, F] -> last target proxy is feature 0 if power_kw at index 0
    last_power = x[:, -1, 0]  # assume first feature is power_kw
    return last_power.unsqueeze(1).repeat(1, horizon)

def seasonal_naive(x, horizon=96, season=96):
    # repeat the last 'season' points
    seq = x[:, -season:, 0]
    reps = (horizon + season - 1) // season
    pred = seq.repeat(1, reps)[:, :horizon]
    return pred
