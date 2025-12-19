.PHONY: env prep prep_nbdm train train_nbdm eval eval_nbdm baselines table1 figs panel

env:
\tpython3 -m venv .venv && . .venv/bin/activate && pip install -U pip && pip install -r requirements.txt

prep:
\tPYTHONPATH=. python -m data.preprocessing --consumption data/raw/consumption_hourly_small.csv --out_dir data/processed_small --freq h --fill_method linear --normalize zscore --bdm_features weekday_weekend,lag168 --window_in 168 --window_out 168 --val_split 0.10 --test_split 0.10 --seed 42
\tpython - <<'PY'\nimport numpy as np, pandas as pd, os\nraw=\"data/raw/consumption_hourly_small.csv\"; df=pd.read_csv(raw, parse_dates=[\"timestamp\"])\ntcol=\"consumption_kwh\" if \"consumption_kwh\" in df.columns else \"power_kw\"\ny=pd.to_numeric(df[tcol], errors=\"coerce\").dropna().values.astype(\"float32\")\nmu,sd=float(y.mean()),float(y.std()); os.makedirs(\"data/processed_small\",exist_ok=True)\nnp.savez(\"data/processed_small/scaler_kW.npz\", target_mean=mu, target_std=sd)\nprint(\"scaler ready\")\nPY

prep_nbdm:
\tPYTHONPATH=. python -m data.preprocessing --consumption data/raw/consumption_hourly_small.csv --out_dir data/processed_small_nobdm --freq h --fill_method linear --normalize zscore --bdm_features none --window_in 168 --window_out 168 --val_split 0.10 --test_split 0.10 --seed 42

train:
\tPYTHONPATH=. python -m src.experiments.train --train data/processed_small/train.npz --val data/processed_small/val.npz --out runs/bdm_lstm_H24_72_168_small --epochs 30 --batch_size 64 --lr 1e-3 --horizons 24,72,168 --device auto --seed 42

train_nbdm:
\tPYTHONPATH=. python -m src.experiments.train --train data/processed_small_nobdm/train.npz --val data/processed_small_nobdm/val.npz --out runs/lstm_NoBDM_small --epochs 30 --batch_size 64 --lr 1e-3 --horizons 24,72,168 --device auto --seed 42

eval:
\tPYTHONPATH=. python -m src.experiments.evaluate --model runs/bdm_lstm_H24_72_168_small/checkpoints/best.pt --test data/processed_small/test.npz --horizons 24,72,168 --batch_size_eval 512 --out runs/bdm_lstm_H24_72_168_small/metrics.json

eval_nbdm:
\tPYTHONPATH=. python -m src.experiments.evaluate --model runs/lstm_NoBDM_small/checkpoints/best.pt --test data/processed_small_nobdm/test.npz --horizons 24,72,168 --batch_size_eval 512 --out runs/lstm_NoBDM_small/metrics.json

baselines:
\tPYTHONPATH=. python -m src.experiments.eval_baselines --test data/processed_small/test.npz --horizons 24,72,168 --out_csv runs/baselines_small.csv

table1:
\tpython - <<'PY'\nimport json, pandas as pd\nb=pd.read_csv(\"runs/baselines_small.csv\")\nmb=json.load(open(\"runs/bdm_lstm_H24_72_168_small/metrics.json\"))\nmn=json.load(open(\"runs/lstm_NoBDM_small/metrics.json\"))\nrows=lambda m,n:[{\"Method\":n,\"Horizon\":int(h),\"MAE\":m[str(h)][\"MAE\"],\"RMSE\":m[str(h)][\"RMSE\"]} for h in (24,72,168)]\nout=pd.concat([b,pd.DataFrame(rows(mb,\"OurFramework_BDM\")+rows(mn,\"OurFramework_NoBDM\"))]).sort_values([\"Horizon\",\"Method\"]) \nout.to_csv(\"outputs/Table1_overall.csv\", index=False)\nprint(\"Table1 ready\")\nPY

figs:
\tpython - <<'PY'\nimport json,pandas as pd,matplotlib.pyplot as plt,os\nos.makedirs(\"outputs/figs\",exist_ok=True)\ndfb=pd.read_csv(\"runs/baselines_small.csv\")\nmb=json.load(open(\"runs/bdm_lstm_H24_72_168_small/metrics.json\"))\nmn=json.load(open(\"runs/lstm_NoBDM_small/metrics.json\"))\nrows=lambda m,n:[{\"Method\":n,\"Horizon\":int(h),\"RMSE\":m[str(h)][\"RMSE\"]} for h in (24,72,168)]\ndf=pd.concat([dfb[[\"Method\",\"Horizon\",\"RMSE\"]],pd.DataFrame(rows(mb,\"OurFramework_BDM\")+rows(mn,\"OurFramework_NoBDM\"))])\nfor m,g in df.groupby(\"Method\"):\n g=g.sort_values(\"Horizon\"); plt.plot(g[\"Horizon\"],g[\"RMSE\"],marker=\"o\",label=m)\nplt.xlabel(\"Forecast horizon (steps)\"); plt.ylabel(\"RMSE (kW)\"); plt.title(\"RMSE across horizons\"); plt.grid(True,alpha=.3); plt.legend()\nplt.savefig(\"outputs/figs/horizon_curve.png\",dpi=200,bbox_inches=\"tight\")\nprint(\"fig ready\")\nPY

panel:
\tPYTHONPATH=. python -m src.experiments.plot_timeseries_panel --npz data/processed_small/test.npz --npz_nobdm data/processed_small_nobdm/test.npz --ckpt_bdm runs/bdm_lstm_H24_72_168_small/checkpoints/best.pt --ckpt_nobdm runs/lstm_NoBDM_small/checkpoints/best.pt --denorm_scaler data/processed_small/scaler_kW.npz --idx 0 --horizons 24,72,168 --out outputs/figs/ts_forecast_bdm_vs_nobdm_kw.png
