import os, argparse
import numpy as np
import pandas as pd

def gen_home_series(start, periods, freq='15min', seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start=start, periods=periods, freq=freq, tz='UTC')
    # base daily pattern: morning and evening peaks
    minutes = ts.hour*60 + ts.minute
    slot = (minutes // 15).to_numpy()
    phase = 2*np.pi*slot/96.0
    base = 0.3 + 0.15*np.sin(phase-1.0) + 0.25*np.sin(2*phase+0.8)
    # weekday/weekend scaling
    dow = ts.dayofweek
    scale = np.where(dow>=5, 1.1, 1.0)
    # temperature-like seasonal term (slow drift)
    days = np.arange(len(ts))/96.0
    seasonal = 0.1*np.sin(2*np.pi*days/90.0)
    noise = rng.normal(0, 0.05, size=len(ts))
    power = np.clip(base*scale + seasonal + noise, 0, None)
    return ts, power

def main(args):
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = []
    periods = args.days * (24*60//15)
    for hid in range(args.homes):
        ts, p = gen_home_series(start='2024-01-01', periods=periods, seed=hid+13)
        rows.append(pd.DataFrame({'home_id': hid, 'timestamp': ts, 'power_kw': p}))
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {args.out} with shape {df.shape}")

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--homes', type=int, default=20)
    ap.add_argument('--days', type=int, default=60)
    ap.add_argument('--out', type=str, default='data/synthetic_15min.csv')
    args = ap.parse_args()
    main(args)
