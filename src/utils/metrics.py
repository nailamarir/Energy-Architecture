import torch
import numpy as np

def mae(y_true, y_pred):
    return float(torch.mean(torch.abs(y_pred - y_true)).item())

def rmse(y_true, y_pred):
    return float(torch.sqrt(torch.mean((y_pred - y_true) ** 2)).item())

def mape(y_true, y_pred, eps=1e-6):
    y_true = torch.clamp(y_true, min=eps)
    return float(torch.mean(torch.abs((y_pred - y_true) / y_true)).item() * 100.0)

def metrics_dict(y_true, y_pred):
    return {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
    }
