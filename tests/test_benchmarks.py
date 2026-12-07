import numpy as np
import pandas as pd

from household_power.models.benchmarks import (all_benchmarks, drift_forecast, mean_forecast,
                                               naive_forecast, rolling_benchmark,
                                               seasonal_naive_forecast)


def _series(n=24 * 30):
    idx = pd.date_range("2010-01-01", periods=n, freq="h")
    return pd.Series(np.sin(2 * np.pi * np.arange(n) / 24) + 2, index=idx)


def test_forecast_lengths_match_test_period():
    y = _series()
    out = all_benchmarks(y, n_test=24 * 7, horizon=24)
    for name, s in out.items():
        assert len(s) == 24 * 7, name
        assert s.index.equals(y.index[-24 * 7:]), name


def test_seasonal_naive_repeats_previous_day():
    y = _series()
    f = seasonal_naive_forecast(y.iloc[:-24], 24, 24)
    np.testing.assert_allclose(f, y.iloc[-48:-24].to_numpy())


def test_seasonal_naive_perfect_on_periodic_series():
    y = _series()
    s = rolling_benchmark(y, 24 * 5, 24, seasonal_naive_forecast, seasonality=24)
    np.testing.assert_allclose(s.to_numpy(), y.iloc[-24 * 5:].to_numpy(), atol=1e-12)


def test_naive_mean_and_drift():
    y = pd.Series([1.0, 2.0, 3.0, 4.0])
    assert naive_forecast(y, 3).tolist() == [4.0] * 3
    assert mean_forecast(y, 2).tolist() == [2.5] * 2
    np.testing.assert_allclose(drift_forecast(y, 2), [5.0, 6.0])


def test_rolling_uses_only_past_data():
    y = _series()
    y_future_changed = y.copy()
    y_future_changed.iloc[-24:] += 100            # perturb the last day only
    a = rolling_benchmark(y, 48, 24, naive_forecast)
    b = rolling_benchmark(y_future_changed, 48, 24, naive_forecast)
    # first forecast block (second-to-last day) cannot depend on the last day
    np.testing.assert_allclose(a.iloc[:24], b.iloc[:24])
