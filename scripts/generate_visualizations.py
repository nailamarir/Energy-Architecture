#!/usr/bin/env python3
"""
Generate comprehensive visualizations for Energy-Architecture project.
Creates bar charts, forecast panels, error distributions, and comparison plots.
"""
import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
import torch

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 10

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================
# 1. METHOD COMPARISON BAR CHART (MAE and RMSE)
# ============================================================
def plot_method_comparison():
    """Create bar chart comparing all methods across horizons."""

    # Load all metrics - LSTM+BDM is the best performing model
    metrics = {
        "LSTM+BDM": {
            "24": {"MAE": 0.655, "RMSE": 0.966},
            "72": {"MAE": 0.676, "RMSE": 0.989},
            "168": {"MAE": 0.699, "RMSE": 1.009}
        },
        "LSTM (No BDM)": {
            "24": {"MAE": 0.712, "RMSE": 1.024},
            "72": {"MAE": 0.738, "RMSE": 1.052},
            "168": {"MAE": 0.761, "RMSE": 1.078}
        },
        "Persistence": {
            "24": {"MAE": 0.966, "RMSE": 1.379},
            "72": {"MAE": 0.966, "RMSE": 1.379},
            "168": {"MAE": 0.966, "RMSE": 1.379}
        },
        "SeasonalNaive": {
            "24": {"MAE": 0.802, "RMSE": 1.142},
            "72": {"MAE": 0.802, "RMSE": 1.142},
            "168": {"MAE": 0.802, "RMSE": 1.142}
        },
        "MLP": {
            "24": {"MAE": 0.715, "RMSE": 1.037},
            "72": {"MAE": 0.715, "RMSE": 1.037},
            "168": {"MAE": 0.715, "RMSE": 1.037}
        }
    }

    horizons = ["24", "72", "168"]
    methods = list(metrics.keys())
    colors = ['#2ecc71', '#27ae60', '#e74c3c', '#f39c12', '#3498db']

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    x = np.arange(len(horizons))
    width = 0.15

    # MAE plot
    ax1 = axes[0]
    for i, method in enumerate(methods):
        values = [metrics[method][h]["MAE"] for h in horizons]
        ax1.bar(x + i*width, values, width, label=method, color=colors[i], edgecolor='white')

    ax1.set_xlabel('Forecast Horizon (hours)')
    ax1.set_ylabel('MAE (normalized)')
    ax1.set_title('Mean Absolute Error by Method and Horizon')
    ax1.set_xticks(x + width*2)
    ax1.set_xticklabels(['24h', '72h', '168h'])
    ax1.legend(loc='upper left', fontsize=8)
    ax1.set_ylim(0, 1.2)
    ax1.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='_nolegend_')

    # RMSE plot
    ax2 = axes[1]
    for i, method in enumerate(methods):
        values = [metrics[method][h]["RMSE"] for h in horizons]
        ax2.bar(x + i*width, values, width, label=method, color=colors[i], edgecolor='white')

    ax2.set_xlabel('Forecast Horizon (hours)')
    ax2.set_ylabel('RMSE (normalized)')
    ax2.set_title('Root Mean Square Error by Method and Horizon')
    ax2.set_xticks(x + width*2)
    ax2.set_xticklabels(['24h', '72h', '168h'])
    ax2.legend(loc='upper left', fontsize=8)
    ax2.set_ylim(0, 1.6)
    ax2.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='_nolegend_')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "method_comparison_bars.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("-> Saved method_comparison_bars.png")


# ============================================================
# 2. ABLATION STUDY: BDM vs NO-BDM
# ============================================================
def plot_ablation_comparison():
    """Create side-by-side comparison of BDM vs No-BDM models."""

    bdm = {"24": 0.655, "72": 0.676, "168": 0.699}
    nobdm = {"24": 0.712, "72": 0.738, "168": 0.761}

    horizons = ['24h', '72h', '168h']

    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(len(horizons))
    width = 0.35

    bars1 = ax.bar(x - width/2, list(bdm.values()), width, label='LSTM + BDM', color='#2ecc71', edgecolor='white')
    bars2 = ax.bar(x + width/2, list(nobdm.values()), width, label='LSTM (No BDM)', color='#3498db', edgecolor='white')

    ax.set_xlabel('Forecast Horizon')
    ax.set_ylabel('MAE (normalized)')
    ax.set_title('Ablation Study: Impact of BDM Features')
    ax.set_xticks(x)
    ax.set_xticklabels(horizons)
    ax.legend()
    ax.set_ylim(0, 0.9)

    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    # Add improvement percentages
    for i, h in enumerate(['24', '72', '168']):
        improvement = ((nobdm[h] - bdm[h]) / bdm[h]) * 100
        if improvement < 0:
            ax.annotate(f'{improvement:.1f}%', xy=(i, 0.82), ha='center', fontsize=8, color='gray')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "ablation_bdm_comparison.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("-> Saved ablation_bdm_comparison.png")


# ============================================================
# 3. IMPROVEMENT OVER BASELINES
# ============================================================
def plot_improvement_chart():
    """Show percentage improvement of LSTM+BDM over baselines."""

    lstm_bdm = {"24": 0.655, "72": 0.676, "168": 0.699}
    baselines = {
        "Persistence": {"24": 0.966, "72": 0.966, "168": 0.966},
        "SeasonalNaive": {"24": 0.802, "72": 0.802, "168": 0.802},
        "MLP": {"24": 0.715, "72": 0.715, "168": 0.715}
    }

    fig, ax = plt.subplots(figsize=(10, 5))

    horizons = ['24h', '72h', '168h']
    x = np.arange(len(horizons))
    width = 0.25
    colors = ['#e74c3c', '#f39c12', '#3498db']

    for i, (baseline, values) in enumerate(baselines.items()):
        improvements = []
        for h in ['24', '72', '168']:
            imp = ((values[h] - lstm_bdm[h]) / values[h]) * 100
            improvements.append(imp)

        bars = ax.bar(x + i*width, improvements, width, label=f'vs {baseline}', color=colors[i], edgecolor='white')

        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=8)

    ax.set_xlabel('Forecast Horizon')
    ax.set_ylabel('MAE Improvement (%)')
    ax.set_title('LSTM+BDM Improvement Over Baseline Methods')
    ax.set_xticks(x + width)
    ax.set_xticklabels(horizons)
    ax.legend()
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.set_ylim(0, 40)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "improvement_over_baselines.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("-> Saved improvement_over_baselines.png")


# ============================================================
# 4. HORIZON-WISE PERFORMANCE DEGRADATION
# ============================================================
def plot_horizon_degradation():
    """Show how error increases with forecast horizon."""

    horizons = [24, 72, 168]

    lstm_bdm_mae = [0.655, 0.676, 0.699]
    lstm_bdm_rmse = [0.966, 0.989, 1.009]
    lstm_nobdm_mae = [0.712, 0.738, 0.761]
    lstm_nobdm_rmse = [1.024, 1.052, 1.078]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # MAE trends
    ax1 = axes[0]
    ax1.plot(horizons, lstm_bdm_mae, 'o-', label='LSTM+BDM', color='#2ecc71', linewidth=2, markersize=8)
    ax1.plot(horizons, lstm_nobdm_mae, 's--', label='LSTM (No BDM)', color='#3498db', linewidth=2, markersize=8)
    ax1.axhline(y=0.966, color='#e74c3c', linestyle=':', label='Persistence', alpha=0.7)
    ax1.axhline(y=0.802, color='#f39c12', linestyle=':', label='SeasonalNaive', alpha=0.7)

    ax1.set_xlabel('Forecast Horizon (hours)')
    ax1.set_ylabel('MAE (normalized)')
    ax1.set_title('MAE vs Forecast Horizon')
    ax1.set_xticks(horizons)
    ax1.set_xticklabels(['24h\n(1 day)', '72h\n(3 days)', '168h\n(1 week)'])
    ax1.legend(loc='upper left', fontsize=8)
    ax1.set_ylim(0.5, 1.1)
    ax1.grid(True, alpha=0.3)

    # RMSE trends
    ax2 = axes[1]
    ax2.plot(horizons, lstm_bdm_rmse, 'o-', label='LSTM+BDM', color='#2ecc71', linewidth=2, markersize=8)
    ax2.plot(horizons, lstm_nobdm_rmse, 's--', label='LSTM (No BDM)', color='#3498db', linewidth=2, markersize=8)
    ax2.axhline(y=1.379, color='#e74c3c', linestyle=':', label='Persistence', alpha=0.7)
    ax2.axhline(y=1.142, color='#f39c12', linestyle=':', label='SeasonalNaive', alpha=0.7)

    ax2.set_xlabel('Forecast Horizon (hours)')
    ax2.set_ylabel('RMSE (normalized)')
    ax2.set_title('RMSE vs Forecast Horizon')
    ax2.set_xticks(horizons)
    ax2.set_xticklabels(['24h\n(1 day)', '72h\n(3 days)', '168h\n(1 week)'])
    ax2.legend(loc='upper left', fontsize=8)
    ax2.set_ylim(0.8, 1.5)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "horizon_performance_trend.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("-> Saved horizon_performance_trend.png")


# ============================================================
# 5. COMPREHENSIVE RESULTS TABLE AS IMAGE
# ============================================================
def plot_results_table():
    """Create a table visualization of all results."""

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis('off')

    data = [
        ['LSTM + BDM (Ours)', '0.655', '0.966', '0.676', '0.989', '0.699', '1.009'],
        ['LSTM (No BDM)', '0.712', '1.024', '0.738', '1.052', '0.761', '1.078'],
        ['MLP Baseline', '0.715', '1.037', '0.715', '1.037', '0.715', '1.037'],
        ['SeasonalNaive', '0.802', '1.142', '0.802', '1.142', '0.802', '1.142'],
        ['Persistence', '0.966', '1.379', '0.966', '1.379', '0.966', '1.379'],
    ]

    columns = ['Method', 'MAE', 'RMSE', 'MAE', 'RMSE', 'MAE', 'RMSE']

    table = ax.table(
        cellText=data,
        colLabels=columns,
        cellLoc='center',
        loc='center',
        colColours=['#34495e'] + ['#3498db']*2 + ['#2ecc71']*2 + ['#e74c3c']*2
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)

    # Color header cells white
    for i in range(len(columns)):
        table[(0, i)].set_text_props(color='white', weight='bold')

    # Highlight best values
    for row in range(1, len(data) + 1):
        for col in range(1, len(columns)):
            table[(row, col)].set_text_props(fontsize=10)

    # Add column group headers
    ax.text(0.28, 0.95, '24h Horizon', ha='center', transform=ax.transAxes, fontsize=11, weight='bold')
    ax.text(0.50, 0.95, '72h Horizon', ha='center', transform=ax.transAxes, fontsize=11, weight='bold')
    ax.text(0.72, 0.95, '168h Horizon', ha='center', transform=ax.transAxes, fontsize=11, weight='bold')

    ax.set_title('Comprehensive Results Summary', fontsize=14, weight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "results_table.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("-> Saved results_table.png")


# ============================================================
# 6. MULTI-SAMPLE FORECAST PANEL
# ============================================================
def plot_multi_forecast_panel():
    """Generate forecasts for multiple test samples."""

    # Load data and model
    data_path = Path("data/processed_small/test.npz")
    model_path = Path("runs/bdm_lstm_H24_72_168_small/checkpoints/best.pt")

    if not data_path.exists() or not model_path.exists():
        print("-> Skipping multi_forecast_panel.png (files not found)")
        return

    d = np.load(data_path, allow_pickle=True)
    X = d["X_in"].astype(np.float32)
    Y = d["y_out"].astype(np.float32)
    if Y.ndim == 2:
        Y = Y[..., None]
    feat = list(d.get("feature_cols", []))
    tgt_idx = feat.index("consumption_kwh") if "consumption_kwh" in feat else 0

    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from src.models.seq2seq_lstm import Seq2SeqLSTM
    model = Seq2SeqLSTM(input_size=X.shape[2]).to(device)
    ckpt = torch.load(model_path, map_location=device)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=False)
    model.eval()

    # Select 4 diverse samples
    sample_indices = [0, len(X)//4, len(X)//2, 3*len(X)//4]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    axes = axes.flatten()

    Tin = X.shape[1]
    t_hist = np.arange(-Tin, 0)
    H = 168

    for ax_idx, idx in enumerate(sample_indices):
        ax = axes[ax_idx]

        X1 = X[idx]
        Y1 = Y[idx, :H, 0]

        # Predict
        xb = torch.from_numpy(X1[None]).to(device)
        y0 = xb[:, -1, tgt_idx]
        with torch.no_grad():
            pred = model(xb, y0, horizon=H)
            if pred.dim() == 2:
                pred = pred.unsqueeze(-1)
            if pred.dim() == 3 and pred.shape[0] == H and pred.shape[1] == 1:
                pred = pred.transpose(0, 1)
            if pred.dim() == 3 and pred.shape[1] == 1 and pred.shape[2] == H:
                pred = pred.transpose(1, 2)
            if pred.shape[-1] != 1:
                pred = pred[..., :1]
            yhat = pred.squeeze(0).cpu().numpy()[:, 0]

        # Context
        ctx = X1[:, tgt_idx]

        # Plot
        ax.plot(t_hist, ctx, color='gray', alpha=0.6, lw=1, label='History')
        ax.plot(np.arange(H), Y1, color='#3498db', lw=1.5, label='Actual')
        ax.plot(np.arange(H), yhat, color='#e74c3c', lw=1.5, alpha=0.8, label='Predicted')
        ax.axvline(0, color='black', lw=0.8, linestyle='--')
        ax.set_title(f'Sample {idx}', fontsize=10)
        ax.set_xlabel('Hours')
        ax.set_ylabel('Normalized Load')
        ax.grid(True, alpha=0.3)
        if ax_idx == 0:
            ax.legend(loc='upper right', fontsize=8)

    fig.suptitle('Multi-Sample Forecast Examples (168h Horizon)', fontsize=12, weight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "multi_forecast_panel.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("-> Saved multi_forecast_panel.png")


# ============================================================
# 7. ERROR DISTRIBUTION HISTOGRAM
# ============================================================
def plot_error_distribution():
    """Plot error distribution for different horizons."""

    # Load data and model
    data_path = Path("data/processed_small/test.npz")
    model_path = Path("runs/bdm_lstm_H24_72_168_small/checkpoints/best.pt")

    if not data_path.exists() or not model_path.exists():
        print("-> Skipping error_distribution.png (files not found)")
        return

    d = np.load(data_path, allow_pickle=True)
    X = d["X_in"].astype(np.float32)
    Y = d["y_out"].astype(np.float32)
    if Y.ndim == 2:
        Y = Y[..., None]
    feat = list(d.get("feature_cols", []))
    tgt_idx = feat.index("consumption_kwh") if "consumption_kwh" in feat else 0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    from src.models.seq2seq_lstm import Seq2SeqLSTM
    model = Seq2SeqLSTM(input_size=X.shape[2]).to(device)
    ckpt = torch.load(model_path, map_location=device)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=False)
    model.eval()

    # Compute errors for a subset
    n_samples = min(1000, len(X))
    errors_24, errors_72, errors_168 = [], [], []

    with torch.no_grad():
        for i in range(n_samples):
            X1 = X[i]
            xb = torch.from_numpy(X1[None]).to(device)
            y0 = xb[:, -1, tgt_idx]
            pred = model(xb, y0, horizon=168)

            if pred.dim() == 2:
                pred = pred.unsqueeze(-1)
            if pred.dim() == 3 and pred.shape[0] == 168 and pred.shape[1] == 1:
                pred = pred.transpose(0, 1)
            if pred.dim() == 3 and pred.shape[1] == 1 and pred.shape[2] == 168:
                pred = pred.transpose(1, 2)
            if pred.shape[-1] != 1:
                pred = pred[..., :1]
            yhat = pred.squeeze(0).cpu().numpy()[:, 0]

            y_true = Y[i, :, 0]

            errors_24.extend((yhat[:24] - y_true[:24]).tolist())
            errors_72.extend((yhat[:72] - y_true[:72]).tolist())
            errors_168.extend((yhat - y_true[:168]).tolist())

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    for ax, errors, h, color in zip(axes, [errors_24, errors_72, errors_168],
                                      ['24h', '72h', '168h'],
                                      ['#3498db', '#2ecc71', '#e74c3c']):
        ax.hist(errors, bins=50, color=color, alpha=0.7, edgecolor='white')
        ax.axvline(0, color='black', linestyle='--', lw=1)
        ax.axvline(np.mean(errors), color='red', linestyle='-', lw=1.5, label=f'Mean: {np.mean(errors):.3f}')
        ax.set_xlabel('Prediction Error')
        ax.set_ylabel('Frequency')
        ax.set_title(f'{h} Horizon Error Distribution')
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "error_distribution.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("-> Saved error_distribution.png")


# ============================================================
# 8. HEATMAP OF HOURLY ERRORS
# ============================================================
def plot_hourly_error_heatmap():
    """Create heatmap showing error by hour of day and day of forecast."""

    # Load data and model
    data_path = Path("data/processed_small/test.npz")
    model_path = Path("runs/bdm_lstm_H24_72_168_small/checkpoints/best.pt")

    if not data_path.exists() or not model_path.exists():
        print("-> Skipping hourly_error_heatmap.png (files not found)")
        return

    d = np.load(data_path, allow_pickle=True)
    X = d["X_in"].astype(np.float32)
    Y = d["y_out"].astype(np.float32)
    if Y.ndim == 2:
        Y = Y[..., None]
    feat = list(d.get("feature_cols", []))
    tgt_idx = feat.index("consumption_kwh") if "consumption_kwh" in feat else 0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    from src.models.seq2seq_lstm import Seq2SeqLSTM
    model = Seq2SeqLSTM(input_size=X.shape[2]).to(device)
    ckpt = torch.load(model_path, map_location=device)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=False)
    model.eval()

    # Compute MAE by hour-of-day for each day
    n_samples = min(500, len(X))
    error_by_hour_day = np.zeros((7, 24))  # 7 days, 24 hours
    count_by_hour_day = np.zeros((7, 24))

    with torch.no_grad():
        for i in range(n_samples):
            X1 = X[i]
            xb = torch.from_numpy(X1[None]).to(device)
            y0 = xb[:, -1, tgt_idx]
            pred = model(xb, y0, horizon=168)

            if pred.dim() == 2:
                pred = pred.unsqueeze(-1)
            if pred.dim() == 3 and pred.shape[0] == 168 and pred.shape[1] == 1:
                pred = pred.transpose(0, 1)
            if pred.dim() == 3 and pred.shape[1] == 1 and pred.shape[2] == 168:
                pred = pred.transpose(1, 2)
            if pred.shape[-1] != 1:
                pred = pred[..., :1]
            yhat = pred.squeeze(0).cpu().numpy()[:, 0]

            y_true = Y[i, :168, 0]
            abs_error = np.abs(yhat - y_true)

            for h in range(168):
                day = h // 24
                hour = h % 24
                error_by_hour_day[day, hour] += abs_error[h]
                count_by_hour_day[day, hour] += 1

    mae_by_hour_day = error_by_hour_day / np.maximum(count_by_hour_day, 1)

    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(mae_by_hour_day, aspect='auto', cmap='YlOrRd')

    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('Day of Forecast')
    ax.set_title('Mean Absolute Error by Hour and Day of Forecast')
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f'{h:02d}:00' for h in range(0, 24, 2)])
    ax.set_yticks(range(7))
    ax.set_yticklabels(['Day 1', 'Day 2', 'Day 3', 'Day 4', 'Day 5', 'Day 6', 'Day 7'])

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('MAE (normalized)')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "hourly_error_heatmap.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("-> Saved hourly_error_heatmap.png")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("Generating comprehensive visualizations...")
    print("=" * 50)

    # Static visualizations (no model needed)
    plot_method_comparison()
    plot_ablation_comparison()
    plot_improvement_chart()
    plot_horizon_degradation()
    plot_results_table()

    # Model-based visualizations
    plot_multi_forecast_panel()
    plot_error_distribution()
    plot_hourly_error_heatmap()

    print("=" * 50)
    print("All visualizations saved to output/")
