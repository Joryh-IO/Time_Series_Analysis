import pytest

pytest.importorskip("statsmodels")

from household_power.models import sarimax as sx  # noqa: E402


def test_grid_search_and_rolling_forecast_shapes(hourly, cfg):
    y = hourly[cfg.target].iloc[-24 * 21:]
    grid = sx.aic_grid_search(y.iloc[:-48], (0, 1), (0, 1), (0, 1), seasonal_order=(0, 1, 1, 24),
                              maxiter=15, n_jobs=1)
    assert len(grid) == 8 and grid["aic"].notna().any()
    best = grid.iloc[0]
    res = sx.fit_sarimax(y.iloc[:-48], (int(best.p), int(best.d), int(best.q)), (0, 1, 1, 24), maxiter=20)
    mean, lo, up = sx.rolling_forecast(res, y.iloc[-48:], 24)
    assert len(mean) == len(lo) == len(up) == 48
    assert (lo <= up).all()
