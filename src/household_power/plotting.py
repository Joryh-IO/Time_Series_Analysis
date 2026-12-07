"""All figures used in the report. Every function returns a matplotlib Figure."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .evaluation import acf_values, error_by_hour

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 100,
})
UNIT = "Global active power (kW)"
BENCH = ["mean", "naive", "seasonal_naive_daily", "seasonal_naive_weekly", "drift"]


def save(fig, path, dpi: int = 200):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ EDA
def plot_overview(hourly: pd.DataFrame, target: str, was_missing: pd.Series | None = None):
    fig, axes = plt.subplots(3, 1, figsize=(13, 10))
    hourly[target].plot(ax=axes[0], lw=0.4)
    axes[0].set_title("Hourly mean global active power (Dec 2006 - Nov 2010)")
    axes[0].set_ylabel(UNIT)
    hourly[target].resample("D").mean().plot(ax=axes[1], lw=0.8)
    axes[1].set_title("Daily mean")
    axes[1].set_ylabel(UNIT)
    monthly = hourly[target].resample("MS").mean()
    monthly.plot(ax=axes[2], marker="o", ms=3)
    axes[2].set_title("Monthly mean (annual seasonality; August dip = holiday absence)")
    axes[2].set_ylabel(UNIT)
    for ax in axes:
        ax.set_xlabel("Date")
    fig.tight_layout()
    return fig


def plot_missingness(was_missing: pd.Series):
    fig, ax = plt.subplots(figsize=(13, 3.5))
    was_missing.astype(int).resample("MS").sum().plot(kind="bar", ax=ax, width=0.9)
    ax.set_title("Hours with no observations, per month (before interpolation)")
    ax.set_ylabel("Missing hours")
    ax.set_xlabel("Month")
    labels = [t.get_text()[:7] for t in ax.get_xticklabels()]
    ax.set_xticklabels([l if i % 3 == 0 else "" for i, l in enumerate(labels)], rotation=60)
    fig.tight_layout()
    return fig


def plot_seasonal_profiles(hourly: pd.DataFrame, target: str):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    y = hourly[target]
    g = y.groupby(y.index.hour)
    axes[0].plot(g.mean().index, g.mean().values, marker="o")
    axes[0].fill_between(g.mean().index, g.quantile(0.25), g.quantile(0.75), alpha=0.25, label="IQR")
    axes[0].set(title="Daily profile", xlabel="Hour of day", ylabel=UNIT)
    axes[0].legend()
    wk = y.groupby(y.index.dayofweek).mean()
    axes[1].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], wk.values)
    axes[1].set(title="Weekly profile", xlabel="Day of week", ylabel=UNIT)
    mo = y.groupby(y.index.month).mean()
    axes[2].bar(mo.index, mo.values)
    axes[2].set(title="Annual profile", xlabel="Month", ylabel=UNIT)
    fig.tight_layout()
    return fig


def plot_distribution_and_corr(hourly: pd.DataFrame, target: str, cols):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    hourly[target].hist(bins=60, ax=axes[0])
    axes[0].set(title="Distribution of hourly power (right-skewed)", xlabel=UNIT, ylabel="Hours")
    corr = hourly[list(cols)].corr()
    im = axes[1].imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    axes[1].set_xticks(range(len(cols)), [c.replace("_", "\n") for c in cols], fontsize=8)
    axes[1].set_yticks(range(len(cols)), [c.replace("_", " ") for c in cols], fontsize=8)
    axes[1].grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            axes[1].text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    axes[1].set_title("Correlation matrix (hourly means)")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    return fig


def plot_stl(res, title: str):
    fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
    for ax, series, name in zip(axes, [res.observed, res.trend, res.seasonal, res.resid],
                                ["Observed", "Trend", "Seasonal", "Residual"]):
        series.plot(ax=ax, lw=0.6)
        ax.set_ylabel(name)
    axes[0].set_title(title)
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ SARIMA
def plot_aic_heatmap(grid: pd.DataFrame):
    d_values = sorted(grid["d"].unique())
    fig, axes = plt.subplots(1, len(d_values), figsize=(5 * len(d_values), 4.5), squeeze=False)
    vmin, vmax = grid["aic"].min(), grid["aic"].quantile(0.9)
    for ax, d in zip(axes[0], d_values):
        sub = grid[grid["d"] == d].pivot(index="p", columns="q", values="aic")
        im = ax.imshow(sub.values, origin="lower", cmap="viridis_r", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(sub.columns)), sub.columns)
        ax.set_yticks(range(len(sub.index)), sub.index)
        ax.set(title=f"AIC, d = {d}", xlabel="q", ylabel="p")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig


def plot_residual_diagnostics(resid: pd.Series, title: str = "SARIMA residuals"):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    resid.plot(ax=axes[0, 0], lw=0.6)
    axes[0, 0].set(title=f"{title}: in-sample residuals over time", ylabel="Residual (kW)", xlabel="Time")
    axes[0, 1].hist(resid, bins=50, density=True, alpha=0.7)
    xs = np.linspace(resid.min(), resid.max(), 200)
    axes[0, 1].plot(xs, stats.norm.pdf(xs, resid.mean(), resid.std()), "r-", label="Normal fit")
    axes[0, 1].set(title="Residual distribution", xlabel="Residual (kW)", ylabel="Density")
    axes[0, 1].legend()
    stats.probplot(resid, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title("Normal Q-Q plot")
    nl = 72
    ac = acf_values(resid, nl)
    axes[1, 1].bar(range(1, nl + 1), ac[1:], width=0.6)
    band = 1.96 / np.sqrt(len(resid))
    axes[1, 1].axhline(band, color="r", ls="--")
    axes[1, 1].axhline(-band, color="r", ls="--")
    axes[1, 1].set(title="Residual ACF", xlabel="Lag (hours)", ylabel="Autocorrelation")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ forecasts
def plot_forecast_comparison(train: pd.Series, test: pd.Series, forecasts: dict, context_days: int = 7,
                             title: str = "All model forecasts over the 14-day test period"):
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [1.3, 1]})
    for ax, models, sub in zip(axes, [list(forecasts), [m for m in forecasts if m not in BENCH[:2] + ["drift"]]],
                               ["All models", "Excluding weak benchmarks (mean, naive, drift)"]):
        train.tail(context_days * 24).plot(ax=ax, color="grey", lw=1, label="Training data (last 7 days)")
        test.plot(ax=ax, color="black", lw=2, label="Actual (test)")
        for name in models:
            forecasts[name].plot(ax=ax, lw=1.1, alpha=0.85, label=name)
        ax.set_title(f"{title} - {sub}")
        ax.set_ylabel(UNIT)
        ax.set_xlabel("Date")
        ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.30))
    fig.tight_layout()
    return fig


def plot_small_multiples(test: pd.Series, forecasts: dict, intervals: dict | None = None, ncols: int = 3):
    intervals = intervals or {}
    names = list(forecasts)
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 3.4 * nrows), sharex=True, sharey=True,
                             squeeze=False)
    for ax, name in zip(axes.ravel(), names):
        ax.plot(test.index, test.values, color="black", lw=1, label="Actual")
        ax.plot(forecasts[name].index, forecasts[name].values, lw=1, label=name, color="tab:blue")
        if name in intervals:
            ax.fill_between(test.index, intervals[name][0], intervals[name][1], alpha=0.2, color="tab:blue")
        ax.set_title(name)
        ax.tick_params(axis="x", rotation=30)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("kW")
    fig.suptitle("Individual model forecasts vs actual (shaded = 95 % prediction interval)", y=1.0)
    fig.tight_layout()
    return fig


def plot_day_with_intervals(actual: pd.Series, forecasts: dict, intervals: dict, day: int = -1,
                            horizon: int = 24):
    """Zoom on one 24-hour forecast (default: the last test day) with 95 % intervals."""
    start = len(actual) + day * horizon if day < 0 else day * horizon
    sl = slice(start, start + horizon)
    names = [n for n in intervals if n in forecasts]
    fig, axes = plt.subplots(1, len(names), figsize=(5.5 * len(names), 4), sharey=True, squeeze=False)
    for ax, name in zip(axes[0], names):
        a = actual.iloc[sl]
        ax.plot(a.index, a.values, "k-", lw=2, label="Actual")
        ax.plot(a.index, forecasts[name].iloc[sl].values, label="Forecast")
        ax.fill_between(a.index, intervals[name][0].iloc[sl], intervals[name][1].iloc[sl], alpha=0.25,
                        label="95% PI")
        ax.set(title=name, xlabel="Time", ylabel=UNIT)
        ax.tick_params(axis="x", rotation=30)
        ax.legend()
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ evaluation
def plot_metric_bars(metrics: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    m = metrics.sort_values("MASE")
    for ax, col in zip(axes, ["MAE", "RMSE", "MASE"]):
        ax.barh(m["model"], m[col])
        ax.invert_yaxis()
        ax.set(title=col, xlabel=col)
    fig.tight_layout()
    return fig


def plot_error_diagnostics(actual: pd.Series, forecasts: dict, models: list):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for m in models:
        e = error_by_hour(actual, forecasts[m])
        axes[0, 0].plot(e.index, e.values, marker="o", ms=3, label=m)
    axes[0, 0].set(title="MAE by hour of day", xlabel="Hour of day", ylabel="MAE (kW)")
    axes[0, 0].legend()
    for m in models:
        axes[0, 1].hist((forecasts[m] - actual).dropna(), bins=40, alpha=0.4, label=m, density=True)
    axes[0, 1].set(title="Forecast error distribution", xlabel="Error, forecast - actual (kW)", ylabel="Density")
    axes[0, 1].legend()
    for m in models:
        axes[1, 0].plot(range(0, 73), acf_values((forecasts[m] - actual).dropna(), 72), label=m)
    axes[1, 0].set(title="ACF of forecast errors", xlabel="Lag (hours)", ylabel="Autocorrelation")
    axes[1, 0].legend()
    for m in models:
        axes[1, 1].scatter(actual, forecasts[m], s=8, alpha=0.5, label=m)
    lim = [0, float(actual.max()) * 1.05]
    axes[1, 1].plot(lim, lim, "k--", lw=1)
    axes[1, 1].set(title="Forecast vs actual", xlabel="Actual (kW)", ylabel="Forecast (kW)")
    axes[1, 1].legend()
    fig.tight_layout()
    return fig


def plot_feature_importance(group_imp: pd.DataFrame, feat_imp: pd.DataFrame, top: int = 15):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    axes[0].barh(group_imp["group"], group_imp["delta_RMSE_mean"], xerr=group_imp["delta_RMSE_std"])
    axes[0].invert_yaxis()
    axes[0].set(title="Feature-group permutation importance (validation)", xlabel="Increase in RMSE (kW)")
    f = feat_imp.head(top)
    axes[1].barh(f["feature"], f["importance"], xerr=f["std"])
    axes[1].invert_yaxis()
    axes[1].set(title=f"Top {top} individual features", xlabel="Increase in RMSE (kW)")
    fig.tight_layout()
    return fig