import numpy as np
import pytest

from household_power.features import build_feature_table


def test_features_do_not_use_future_target(hourly, cfg):
    """Features at time t must only depend on target values at or before t - horizon."""
    X, y, groups = build_feature_table(hourly, cfg)
    t = X.index[len(X) // 2]
    perturbed = hourly.copy()
    cut = t - np.timedelta64(cfg.horizon - 1, "h")      # first hour that must NOT matter
    perturbed.loc[perturbed.index >= cut, cfg.target] += 1000.0
    X2, _, _ = build_feature_table(perturbed, cfg)
    non_calendar = [c for g, cols in groups.items() if g != "calendar" for c in cols
                    if not c.startswith(tuple(cfg.sub_cols))]
    target_cols = [c for c in groups["target_lags"] + groups["target_rolling"]]
    np.testing.assert_allclose(X.loc[t, target_cols].to_numpy(float), X2.loc[t, target_cols].to_numpy(float))
    assert set(target_cols) <= set(non_calendar)


def test_lags_below_horizon_rejected(hourly, cfg):
    from dataclasses import replace
    with pytest.raises(ValueError):
        build_feature_table(hourly, replace(cfg, lags=(1, 24)))


def test_current_group_only_when_requested(hourly, cfg):
    _, _, g1 = build_feature_table(hourly, cfg, include_current=False)
    _, _, g2 = build_feature_table(hourly, cfg, include_current=True)
    assert "measured_current" not in g1 and "measured_current" in g2


def test_no_missing_values_in_table(hourly, cfg):
    X, y, _ = build_feature_table(hourly, cfg)
    assert not X.isna().any().any() and not y.isna().any()
