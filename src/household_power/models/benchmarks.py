"""Benchmark forecasters (Hyndman & Athanasopoulos, 2021, ch. 5).

Each forecaster takes the history observed *before* the forecast origin and
returns an array of length ``horizon``.  ``rolling_benchmark`` applies it to
consecutive 24-hour origins across the test period, always using only data
that would have been available at that origin.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def mean_forecast(history: pd.Series, horizon: int) -> np.ndarray:
    """Average of all history so far."""
    return np.full(horizon, history.mean())


def naive_forecast(history: pd.Series, horizon: int) -> np.ndarray:
    """Last observed value repeated."""
    return np.full(horizon, history.iloc[-1])


def seasonal_naive_forecast(history: pd.Series, horizon: int, seasonality: int) -> np.ndarray:
    """Repeat the last full seasonal cycle (recursive if horizon > seasonality)."""
    values = list(history.to_numpy()[-seasonality:])
    out = []
    for i in range(horizon):
        nxt = values[i]            # same position in the previous cycle
        out.append(nxt)
        values.append(nxt)
    return np.asarray(out)


def drift_forecast(history: pd.Series, horizon: int) -> np.ndarray:
    """Straight line through first and last observation, extrapolated."""
    slope = (history.iloc[-1] - history.iloc[0]) / (len(history) - 1)
    return history.iloc[-1] + slope * np.arange(1, horizon + 1)


def rolling_benchmark(y: pd.Series, n_test: int, horizon: int, method, **kwargs) -> pd.Series:
    """Issue a ``horizon``-step forecast every ``horizon`` hours across the test period."""
    if n_test % horizon:
        raise ValueError("n_test must be a multiple of the horizon")
    start = len(y) - n_test
    blocks = []
    for pos in range(start, len(y), horizon):
        blocks.append(method(y.iloc[:pos], horizon, **kwargs))
    return pd.Series(np.concatenate(blocks), index=y.index[start:])


def all_benchmarks(y: pd.Series, n_test: int, horizon: int,
                   daily: int = 24, weekly: int = 168) -> dict:
    """Run all five benchmarks used in the assignment."""
    return {
        "mean": rolling_benchmark(y, n_test, horizon, mean_forecast),
        "naive": rolling_benchmark(y, n_test, horizon, naive_forecast),
        "seasonal_naive_daily": rolling_benchmark(
            y, n_test, horizon, seasonal_naive_forecast, seasonality=daily),
        "seasonal_naive_weekly": rolling_benchmark(
            y, n_test, horizon, seasonal_naive_forecast, seasonality=weekly),
        "drift": rolling_benchmark(y, n_test, horizon, drift_forecast),
    }
