import numpy as np
import pytest

from household_power.evaluation import (acf_values, bias, diebold_mariano, interval_coverage,
                                        mae, mase, rmse)


def test_perfect_forecast_has_zero_error():
    y = np.random.default_rng(0).random(100)
    assert mae(y, y) == 0 and rmse(y, y) == 0 and bias(y, y) == 0
    assert mase(y, y, y_train=np.random.default_rng(1).random(500)) == 0


def test_rmse_ge_mae():
    y, p = np.arange(10.0), np.arange(10.0) + np.array([1, -2] * 5)
    assert rmse(y, p) >= mae(y, p)


def test_bias_sign():
    assert bias([1, 1], [2, 2]) == 1.0   # over-forecast => positive


def test_mase_of_in_sample_seasonal_naive_is_one():
    train = np.tile([1.0, 2.0, 4.0], 20) + np.arange(60) * 0.01
    pred = train[:-3]
    assert mase(train[3:], pred, train, seasonality=3) == pytest.approx(1.0)


def test_interval_coverage():
    assert interval_coverage([1, 2, 3, 4], [0, 0, 0, 5], [2, 2, 2, 6]) == 0.5


def test_dm_detects_better_model():
    rng = np.random.default_rng(0)
    e_good, e_bad = rng.normal(0, 0.1, 336), rng.normal(0, 1.0, 336)
    stat, p = diebold_mariano(e_good, e_bad, h=24)
    assert stat < 0 and p < 0.01


def test_acf_lag0_is_one():
    assert acf_values(np.random.default_rng(0).random(200), 5)[0] == 1.0
