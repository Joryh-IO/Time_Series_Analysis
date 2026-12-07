"""Accuracy metrics, interval metrics, forecast comparison and the Diebold-Mariano test."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------
# Point-forecast metrics
# --------------------------------------------------------------------------
def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def bias(y, p) -> float:
    """Mean error (forecast - actual); positive = over-forecasting."""
    return float(np.mean(np.asarray(p, float) - np.asarray(y, float)))


def smape(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    denom = (np.abs(y) + np.abs(p)) / 2
    return float(100 * np.mean(np.abs(y - p) / np.where(denom == 0, np.nan, denom)))


def mase(y, p, y_train, seasonality: int = 24) -> float:
    """Mean absolute scaled error (Hyndman & Koehler, 2006).

    Scaled by the in-sample MAE of the seasonal naive forecast on the training data,
    so MASE < 1 means 'better than in-sample seasonal naive'.
    """
    y_train = np.asarray(y_train, float)
    # nanmean: the training series can still contain NaN where gaps were longer than the
    # interpolation limit; those differences are simply ignored.
    scale = np.nanmean(np.abs(y_train[seasonality:] - y_train[:-seasonality]))
    if scale == 0 or np.isnan(scale):
        return float("nan")
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))) / scale)


# --------------------------------------------------------------------------
# Interval metrics
# --------------------------------------------------------------------------
def interval_coverage(y, lower, upper) -> float:
    y, lower, upper = (np.asarray(a, float) for a in (y, lower, upper))
    return float(np.mean((y >= lower) & (y <= upper)))


def interval_width(lower, upper) -> float:
    return float(np.mean(np.asarray(upper, float) - np.asarray(lower, float)))


# --------------------------------------------------------------------------
# Comparison table
# --------------------------------------------------------------------------
def evaluate_forecast(name, y_true, y_pred, y_train, seasonality=24,
                      lower=None, upper=None) -> dict:
    row = {
        "model": name,
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MASE": mase(y_true, y_pred, y_train, seasonality),
        "sMAPE_%": smape(y_true, y_pred),
        "Bias": bias(y_true, y_pred),
        "PI95_coverage": np.nan,
        "PI95_width": np.nan,
    }
    if lower is not None and upper is not None:
        row["PI95_coverage"] = interval_coverage(y_true, lower, upper)
        row["PI95_width"] = interval_width(lower, upper)
    return row


def compare_models(actual: pd.Series, forecasts: dict, y_train, intervals: dict | None = None,
                   benchmark_names=None, seasonality: int = 24) -> pd.DataFrame:
    """Evaluate every forecast on the same test period and add skill vs best benchmark."""
    intervals = intervals or {}
    rows = []
    for name, pred in forecasts.items():
        pred = pred.reindex(actual.index)
        valid = pred.notna() & actual.notna()
        lo = up = None
        if name in intervals:
            lo = intervals[name][0].reindex(actual.index).loc[valid]
            up = intervals[name][1].reindex(actual.index).loc[valid]
        rows.append(evaluate_forecast(name, actual[valid], pred[valid], y_train,
                                      seasonality, lo, up))
    table = pd.DataFrame(rows).sort_values("MASE").reset_index(drop=True)

    if benchmark_names:
        bench = table[table["model"].isin(benchmark_names)]
        best = bench.sort_values("MASE").iloc[0]
        table["strongest_benchmark"] = best["model"]
        table["RMSE_skill_vs_best_bench_%"] = 100 * (1 - table["RMSE"] / best["RMSE"])
        table["MAE_skill_vs_best_bench_%"] = 100 * (1 - table["MAE"] / best["MAE"])
    return table


# --------------------------------------------------------------------------
# Diebold-Mariano test
# --------------------------------------------------------------------------
def diebold_mariano(e1, e2, h: int = 24, power: int = 2):
    """Two-sided DM test of equal predictive accuracy (Harvey et al. 1997 correction).

    H0: both forecasts are equally accurate. Negative statistic => model 1 is better.
    ``h`` sets how many autocovariances enter the long-run variance, because
    errors from a multi-step forecast are serially correlated.
    """
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    d = np.abs(e1) ** power - np.abs(e2) ** power
    n = len(d)
    d_bar = d.mean()
    gamma0 = np.var(d, ddof=0)
    lr_var = gamma0
    for k in range(1, h):
        cov = np.mean((d[k:] - d_bar) * (d[:-k] - d_bar))
        lr_var += 2 * cov
    lr_var = max(lr_var, 1e-12)
    dm = d_bar / np.sqrt(lr_var / n)
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_adj = dm * correction
    p_value = 2 * (1 - stats.t.cdf(abs(dm_adj), df=n - 1))
    return float(dm_adj), float(p_value)


def dm_table(actual: pd.Series, forecasts: dict, reference: str, h: int = 24) -> pd.DataFrame:
    """DM test of every model against a reference model (e.g. the strongest benchmark)."""
    ref_err = (forecasts[reference].reindex(actual.index) - actual).dropna()
    rows = []
    for name, pred in forecasts.items():
        if name == reference:
            continue
        err = (pred.reindex(actual.index) - actual)
        common = err.dropna().index.intersection(ref_err.index)
        stat, p = diebold_mariano(err.loc[common], ref_err.loc[common], h=h)
        rows.append({"model": name, "reference": reference, "DM_stat": stat, "p_value": p,
                     "better_than_reference": stat < 0 and p < 0.05})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Diagnostics helpers
# --------------------------------------------------------------------------
def acf_values(x, nlags: int = 72) -> np.ndarray:
    """Sample autocorrelation function (numpy only)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)] - np.nanmean(x)
    denom = np.sum(x ** 2)
    return np.array([1.0] + [np.sum(x[k:] * x[:-k]) / denom for k in range(1, nlags + 1)])


def error_by_hour(actual: pd.Series, pred: pd.Series) -> pd.Series:
    """Mean absolute error by hour of day."""
    err = (pred.reindex(actual.index) - actual).abs()
    return err.groupby(err.index.hour).mean()