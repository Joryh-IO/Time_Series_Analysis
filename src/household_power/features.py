"""Feature engineering for the feature-based (direct 24-hour) forecasting model.

Leakage rule
------------
A forecast for hour ``t`` is issued at midnight, up to 24 hours earlier. So every
feature for row ``t`` that depends on measured data uses only values at or before
``t - horizon``.  Calendar features (hour, day of week, ...) are known in advance and
are the only features taken at time ``t`` itself - apart from the explicitly
*conditional* group ``measured_current``, which uses the realised same-hour
electrical variables and is therefore NOT a true forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .data import REMAINDER_COL


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Time-based features known in advance."""
    out = pd.DataFrame(index=index)
    out["hour"] = index.hour
    out["dayofweek"] = index.dayofweek
    out["month"] = index.month
    out["is_weekend"] = (index.dayofweek >= 5).astype(int)
    out["is_night"] = ((index.hour >= 23) | (index.hour < 6)).astype(int)
    out["is_evening_peak"] = ((index.hour >= 18) & (index.hour <= 22)).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * index.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * index.hour / 24)
    out["dow_sin"] = np.sin(2 * np.pi * index.dayofweek / 7)
    out["dow_cos"] = np.cos(2 * np.pi * index.dayofweek / 7)
    out["month_sin"] = np.sin(2 * np.pi * index.month / 12)
    out["month_cos"] = np.cos(2 * np.pi * index.month / 12)
    return out


def build_feature_table(hourly: pd.DataFrame, cfg: Config, include_current: bool = False):
    """Build the supervised table.

    Returns
    -------
    X : DataFrame, y : Series, groups : dict[str, list[str]]
        ``groups`` maps feature-group name -> column names (used for ablation and
        grouped permutation importance).
    """
    h = cfg.horizon
    if min(cfg.lags) < h:
        raise ValueError("All lags must be >= the forecast horizon to avoid leakage.")
    y = hourly[cfg.target]
    parts, groups = [], {}

    cal = calendar_features(hourly.index)
    parts.append(cal)
    groups["calendar"] = list(cal.columns)

    lag = pd.DataFrame(index=hourly.index)
    for L in cfg.lags:
        lag[f"lag_{L}"] = y.shift(L)
    # mean of the same hour over the previous four weeks (needs 672 h of history)
    lag["same_hour_mean_4w"] = pd.concat([y.shift(168 * k) for k in (1, 2, 3, 4)], axis=1).mean(axis=1, skipna=False)
    parts.append(lag)
    groups["target_lags"] = list(lag.columns)

    base = y.shift(h)  # information available at the forecast origin
    roll = pd.DataFrame(index=hourly.index)
    for w in cfg.roll_windows:
        roll[f"roll_mean_{w}"] = base.rolling(w).mean()
        roll[f"roll_std_{w}"] = base.rolling(w).std()
    roll["roll_max_24"] = base.rolling(24).max()
    roll["roll_min_24"] = base.rolling(24).min()
    parts.append(roll)
    groups["target_rolling"] = list(roll.columns)

    measured = list(cfg.exog_cols) + list(cfg.sub_cols) + [REMAINDER_COL]
    meas = pd.DataFrame(index=hourly.index)
    for c in measured:
        meas[f"{c}_lag{h}"] = hourly[c].shift(h)
    for c in cfg.exog_cols:
        meas[f"{c}_roll24"] = hourly[c].shift(h).rolling(24).mean()
    parts.append(meas)
    groups["measured_lagged"] = list(meas.columns)

    if include_current:
        cur = hourly[list(cfg.exog_cols)].add_suffix("_now")
        parts.append(cur)
        groups["measured_current"] = list(cur.columns)

    X = pd.concat(parts, axis=1)
    mask = X.notna().all(axis=1) & y.notna()
    return X.loc[mask], y.loc[mask], groups
