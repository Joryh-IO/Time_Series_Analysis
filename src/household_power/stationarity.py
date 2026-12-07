"""Stationarity tests, ACF/PACF plots and STL decomposition (Part 1)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def adf_test(x: pd.Series, maxlag: int = 48) -> dict:
    """Augmented Dickey-Fuller. H0: unit root (non-stationary)."""
    from statsmodels.tsa.stattools import adfuller
    stat, p, used, nobs, crit, _ = adfuller(x.dropna(), maxlag=maxlag, autolag="AIC")
    return {"ADF_stat": stat, "ADF_p": p, "ADF_lags": used, "ADF_crit_5%": crit["5%"]}


def kpss_test(x: pd.Series) -> dict:
    """KPSS. H0: (level) stationary - the opposite null to ADF."""
    from statsmodels.tsa.stattools import kpss
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, p, lags, crit = kpss(x.dropna(), regression="c", nlags="auto")
    return {"KPSS_stat": stat, "KPSS_p": p, "KPSS_crit_5%": crit["5%"]}


def verdict(adf_p: float, kpss_p: float, alpha: float = 0.05) -> str:
    adf_stat_ok = adf_p < alpha          # reject unit root
    kpss_stat_ok = kpss_p >= alpha       # fail to reject stationarity
    if adf_stat_ok and kpss_stat_ok:
        return "stationary"
    if not adf_stat_ok and not kpss_stat_ok:
        return "non-stationary"
    return "conflicting (inspect plots)"


def stationarity_table(y: pd.Series, daily: int = 24, weekly: int = 168) -> pd.DataFrame:
    """ADF and KPSS on the level series and on differenced versions."""
    transforms = {
        "level": y,
        f"first difference (d=1)": y.diff(),
        f"seasonal difference (D=1, m={daily})": y.diff(daily),
        f"d=1 and D=1 (m={daily})": y.diff().diff(daily),
        f"seasonal difference (D=1, m={weekly})": y.diff(weekly),
    }
    rows = []
    for name, s in transforms.items():
        s = s.dropna()
        row = {"transformation": name, "n": len(s)}
        row.update(adf_test(s))
        row.update(kpss_test(s))
        row["verdict"] = verdict(row["ADF_p"], row["KPSS_p"])
        rows.append(row)
    return pd.DataFrame(rows)


def stl_strengths(y: pd.Series, period: int) -> dict:
    """STL decomposition and the trend/seasonal strengths of Wang et al. (2006)."""
    from statsmodels.tsa.seasonal import STL
    res = STL(y.dropna(), period=period, robust=True).fit()
    resid, seas, trend = res.resid, res.seasonal, res.trend
    f_seasonal = max(0.0, 1 - np.var(resid) / np.var(seas + resid))
    f_trend = max(0.0, 1 - np.var(resid) / np.var(trend + resid))
    return {"period": period, "seasonal_strength": float(f_seasonal),
            "trend_strength": float(f_trend), "result": res}


def plot_acf_pacf(series: pd.Series, lags: int, title: str):
    import matplotlib.pyplot as plt
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    plot_acf(series.dropna(), lags=lags, ax=axes[0], zero=False)
    plot_pacf(series.dropna(), lags=lags, ax=axes[1], zero=False, method="ywm")
    axes[0].set_title(f"ACF - {title}")
    axes[1].set_title(f"PACF - {title}")
    for ax in axes:
        ax.set_xlabel("Lag (hours)")
        ax.set_ylabel("Correlation")
    fig.tight_layout()
    return fig
