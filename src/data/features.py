import numpy as np
import pandas as pd

def add_calendar_features(df, tz='UTC'):
    df = df.copy()
    # Robust tz handling: if aware, tz_convert; if naive, tz_localize
    ts = pd.to_datetime(df['timestamp'], errors='coerce')
    if getattr(ts.dt, 'tz', None) is None:
        ts = ts.dt.tz_localize('UTC')
    # convert to target tz (keeps UTC if tz='UTC')
    ts = ts.dt.tz_convert(tz)

    df['timestamp'] = ts
    df['minute'] = df['timestamp'].dt.minute
    df['hour'] = df['timestamp'].dt.hour
    df['dow'] = df['timestamp'].dt.dayofweek
    df['is_weekend'] = (df['dow'] >= 5).astype(int)
    df['month'] = df['timestamp'].dt.month
    df['qtr'] = df['timestamp'].dt.quarter

    # cyclical encodings
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['dow_sin']  = np.sin(2 * np.pi * df['dow'] / 7)
    df['dow_cos']  = np.cos(2 * np.pi * df['dow'] / 7)
    return df

def daily_loadshape_matrix(df, home_id):
    sub = df[df['home_id'] == home_id].copy()
    sub['date'] = sub['timestamp'].dt.date
    # assume 15-min data -> 96 bins/day
    sub['slot'] = (sub['timestamp'].dt.hour * 60 + sub['timestamp'].dt.minute) // 15
    pivot = sub.pivot_table(index='date', columns='slot', values='power_kw')
    return pivot  # shape ~ [days, 96]
