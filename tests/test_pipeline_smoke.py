from dataclasses import replace

from household_power.pipeline import run_pipeline


def test_smoke_run_without_statsmodels_stages(tmp_path, cfg):
    """End-to-end run on synthetic data; SARIMA/stationarity/Chronos are tested separately."""
    c = replace(cfg, project_root=tmp_path)
    metrics, forecasts, _ = run_pipeline(c, synthetic=True, fast=True, skip_sarima=True,
                                         skip_foundation=True, skip_stationarity=True)
    assert (tmp_path / "outputs" / "forecasts" / "all_forecasts.csv").exists()
    assert (tmp_path / "outputs" / "metrics" / "model_comparison.csv").exists()
    assert {"mean", "naive", "seasonal_naive_daily", "seasonal_naive_weekly", "drift",
            "feature_model"} <= set(forecasts)
    for s in forecasts.values():
        assert len(s) == c.n_test
