import numpy as np
import pandas as pd

def occupancy_proxy(df, power_threshold_kw=0.2, evening_hours=(17, 23)):
    """Simple BDM proxy: probability of occupancy from power & time.
    Returns a Series aligned with df indexed rows.
    """
    df = df.copy()
    h = df['timestamp'].dt.hour
    base = (df['power_kw'] > power_threshold_kw).astype(float)
    # weight evenings and mornings a bit higher as likely presence
    evening = ((h >= evening_hours[0]) & (h <= evening_hours[1])).astype(float)
    morning = ((h >= 6) & (h <= 9)).astype(float)
    occ = 0.6 * base + 0.25 * evening + 0.15 * morning
    return occ.clip(0.0, 1.0)
def maybe_add_bdm(df, use_bdm: bool = True):
    """Attach BDM occupancy proxy if requested; otherwise set constant 0."""
    if use_bdm:
        df['occ_prob'] = occupancy_proxy(df)
    else:
        df['occ_prob'] = 0.0
    return df
