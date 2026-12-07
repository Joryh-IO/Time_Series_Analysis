"""Synthetic minute-level data in the UCI format, for tests and smoke runs only."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_minute_data(
    n_days: int = 170, end: str = "2010-11-26 21:41", seed: int = 0
) -> pd.DataFrame:
    """Generate data with daily + weekly seasonality, noise and ~1.25 % missing rows."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(end=end, periods=n_days * 1440, freq="min")
    hour = idx.hour.to_numpy() + idx.minute.to_numpy() / 60
    dow = idx.dayofweek.to_numpy()

    daily = 0.6 + 0.9 * np.exp(-((hour - 19.5) ** 2) / 8) + 0.4 * np.exp(-((hour - 7.5) ** 2) / 4)
    weekly = np.where(dow >= 5, 1.25, 1.0)
    power = daily * weekly + rng.gamma(2.0, 0.12, len(idx))
    power = np.clip(power, 0.08, None)

    voltage = 241 - 1.2 * power + rng.normal(0, 1.0, len(idx))
    intensity = power * 1000 / voltage * 1.03 + rng.normal(0, 0.1, len(idx))
    reactive = 0.08 * power + np.abs(rng.normal(0, 0.05, len(idx)))
    sub1 = np.where(rng.random(len(idx)) < 0.02, rng.uniform(5, 30, len(idx)), 0.0)
    sub2 = np.where(rng.random(len(idx)) < 0.03, rng.uniform(1, 40, len(idx)), 0.0)
    sub3 = np.where(hour > 6, rng.uniform(0, 18, len(idx)) * (power > 1), 0.0)

    df = pd.DataFrame(
        {
            "Global_active_power": power,
            "Global_reactive_power": reactive,
            "Voltage": voltage,
            "Global_intensity": intensity,
            "Sub_metering_1": sub1,
            "Sub_metering_2": sub2,
            "Sub_metering_3": sub3,
        },
        index=idx,
    )
    df.index.name = "datetime"
    # ~1.25 % of rows missing, including one multi-hour gap
    drop = rng.random(len(df)) < 0.0125
    df.loc[drop, :] = np.nan
    df.iloc[40_000:40_300, :] = np.nan
    return df
