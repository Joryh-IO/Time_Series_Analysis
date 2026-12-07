"""SARIMA / SARIMAX: AIC grid search, fitting, residual checks and rolling 24-h forecasts.

Design notes
------------
* The (p, d, q) grid (p in 0-6, d in 0-2, q in 0-6 = 147 models) is searched on a
  recent training window, with the seasonal part fixed at (P, D, Q, 24) = (1, 1, 1, 24)
  during stage 1. Stage 2 then searches P and Q around the best (p, d, q).
* AIC is only strictly comparable between models with the same differencing order, because
  differencing changes the effective sample. We therefore also report the best model per d.
* Exogenous variables are standardised using training-window statistics only.
* Forecasts are rolling: parameters stay fixed, but the Kalman filter state is advanced
  with each newly observed 24 h block (``results.append(..., refit=False)``).
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed


def _build(endog, exog, order, seasonal_order):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    d_total = order[1] + seasonal_order[1]
    return SARIMAX(endog, exog=exog, order=order, seasonal_order=seasonal_order,
                   trend="c" if d_total == 0 else "n",
                   enforce_stationarity=False, enforce_invertibility=False)


def _fit_one(endog, exog, order, seasonal_order, maxiter):
    """Fit one candidate; never raises (failures return NaN AIC)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = _build(endog, exog, order, seasonal_order).fit(disp=False, maxiter=maxiter)
        return {"order": order, "seasonal_order": seasonal_order, "aic": float(res.aic),
                "bic": float(res.bic), "converged": bool(res.mle_retvals.get("converged", False))}
    except Exception:  # noqa: BLE001 - a failing candidate must not stop the search
        return {"order": order, "seasonal_order": seasonal_order, "aic": np.nan,
                "bic": np.nan, "converged": False}


def aic_grid_search(y: pd.Series, p_range, d_range, q_range, seasonal_order=(1, 1, 1, 24),
                    exog: pd.DataFrame | None = None, maxiter: int = 50, n_jobs: int = -1) -> pd.DataFrame:
    """Loop over every (p, d, q) combination and rank by AIC (ranges are inclusive)."""
    endog = y.to_numpy(float)
    ex = None if exog is None else exog.to_numpy(float)
    combos = [(p, d, q) for p, d, q in itertools.product(
        range(p_range[0], p_range[1] + 1),
        range(d_range[0], d_range[1] + 1),
        range(q_range[0], q_range[1] + 1))]
    results = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(_fit_one)(endog, ex, c, seasonal_order, maxiter) for c in combos)
    grid = pd.DataFrame(results)
    grid[["p", "d", "q"]] = pd.DataFrame(grid["order"].tolist(), index=grid.index)
    return grid.drop(columns=["order", "seasonal_order"]).sort_values("aic").reset_index(drop=True)


def seasonal_stage_search(y: pd.Series, order, D: int, m: int, P_range, Q_range,
                          maxiter: int = 50, n_jobs: int = -1) -> pd.DataFrame:
    """Stage 2: with (p, d, q) fixed, search the seasonal AR / MA orders."""
    endog = y.to_numpy(float)
    combos = [(P, D, Q) for P, Q in itertools.product(
        range(P_range[0], P_range[1] + 1), range(Q_range[0], Q_range[1] + 1))]
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_one)(endog, None, order, (P, D, Q, m), maxiter) for P, D, Q in combos)
    out = pd.DataFrame(results)
    out[["P", "D", "Q", "m"]] = pd.DataFrame(out["seasonal_order"].tolist(), index=out.index)
    return out.drop(columns=["order", "seasonal_order"]).sort_values("aic").reset_index(drop=True)


def best_per_d(grid: pd.DataFrame) -> pd.DataFrame:
    """Best-AIC model for each differencing order d (AIC is comparable within d)."""
    return grid.dropna(subset=["aic"]).sort_values("aic").groupby("d", as_index=False).first()


def standardise(train: pd.DataFrame, *others: pd.DataFrame):
    """Z-score using training statistics only (prevents leakage)."""
    mu, sd = train.mean(), train.std().replace(0, 1.0)
    return [(df - mu) / sd for df in (train, *others)]


def fit_sarimax(y: pd.Series, order, seasonal_order, exog: pd.DataFrame | None = None, maxiter: int = 100):
    """Fit the selected model on a pandas series with a regular hourly index."""
    y = y.asfreq("h")
    ex = None if exog is None else exog.asfreq("h")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _build(y, ex, tuple(order), tuple(seasonal_order)).fit(disp=False, maxiter=maxiter)


def residual_diagnostics(result, lags=(24, 48, 168), n_params: int = 0) -> tuple[pd.Series, pd.DataFrame]:
    """In-sample residuals (skipping the diffuse burn-in) and Ljung-Box test."""
    from statsmodels.stats.diagnostic import acorr_ljungbox
    burn = int(getattr(result, "loglikelihood_burn", 0))
    resid = pd.Series(np.asarray(result.resid), index=result.resid.index
                      if hasattr(result.resid, "index") else None).iloc[burn + 24:]
    lb = acorr_ljungbox(resid, lags=list(lags), model_df=n_params, return_df=True)
    return resid, lb


def rolling_forecast(result, y_test: pd.Series, horizon: int, exog_test: pd.DataFrame | None = None,
                     alpha: float = 0.05):
    """Rolling-origin forecasts: forecast a block, then append the realised block (no refit)."""
    y_test = y_test.asfreq("h")
    means, lows, ups = [], [], []
    res = result
    for i in range(0, len(y_test), horizon):
        y_blk = y_test.iloc[i: i + horizon]
        ex_blk = None if exog_test is None else exog_test.iloc[i: i + horizon]
        fc = res.get_forecast(steps=len(y_blk), exog=ex_blk)
        ci = fc.conf_int(alpha=alpha)
        means.append(pd.Series(np.asarray(fc.predicted_mean), index=y_blk.index))
        lows.append(pd.Series(np.asarray(ci)[:, 0], index=y_blk.index))
        ups.append(pd.Series(np.asarray(ci)[:, 1], index=y_blk.index))
        res = res.append(y_blk, exog=ex_blk, refit=False)
    return pd.concat(means), pd.concat(lows), pd.concat(ups)
