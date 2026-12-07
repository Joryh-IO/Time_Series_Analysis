"""End-to-end pipeline. Each stage is a function so notebooks can call them one at a time."""
from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import plotting as P
from .config import Config
from .data import REMAINDER_COL, load_hourly
from .evaluation import compare_models, dm_table
from .features import build_feature_table
from .models import benchmarks as bm
from .models import feature_models as fm

BENCH_NAMES = ["mean", "naive", "seasonal_naive_daily", "seasonal_naive_weekly", "drift"]


# ------------------------------------------------------------------ helpers
def split_series(y: pd.Series, cfg: Config):
    """Final ``test_days`` days = test set; everything earlier = training data."""
    return y.iloc[:-cfg.n_test], y.iloc[-cfg.n_test:]


def df_to_md(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    """Tiny markdown-table writer (avoids the optional 'tabulate' dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------------ Part 1
def run_eda(hourly: pd.DataFrame, was_missing: pd.Series, cfg: Config) -> pd.DataFrame:
    cols = [cfg.target, *cfg.exog_cols, *cfg.sub_cols, REMAINDER_COL]
    summary = hourly[cols].describe().T
    summary["skew"] = hourly[cols].skew()
    summary.to_csv(cfg.metrics_dir / "summary_statistics.csv")
    P.save(P.plot_overview(hourly, cfg.target), cfg.figure_dir / "01_overview.png")
    P.save(P.plot_missingness(was_missing), cfg.figure_dir / "02_missingness.png")
    P.save(P.plot_seasonal_profiles(hourly, cfg.target), cfg.figure_dir / "03_seasonal_profiles.png")
    P.save(P.plot_distribution_and_corr(hourly, cfg.target, cols), cfg.figure_dir / "04_distribution_correlation.png")
    return summary


def run_stationarity(train: pd.Series, cfg: Config) -> pd.DataFrame:
    """ADF + KPSS on several transformations, ACF/PACF plots, STL strengths."""
    from . import stationarity as S
    table = S.stationarity_table(train, cfg.daily_period, cfg.weekly_period)
    table.to_csv(cfg.metrics_dir / "stationarity_tests.csv", index=False)

    recent = train.iloc[-24 * 120:]   # ACF shape is the same; keeps plotting quick
    P.save(S.plot_acf_pacf(recent, 24 * 8, "level (hourly)"), cfg.figure_dir / "05_acf_pacf_level.png")
    P.save(S.plot_acf_pacf(recent.diff().diff(cfg.daily_period), 24 * 8, "d=1 and D=1 (m=24)"),
           cfg.figure_dir / "06_acf_pacf_differenced.png")

    strengths = []
    for period in (cfg.daily_period, cfg.weekly_period):
        out = S.stl_strengths(train.iloc[-24 * 365:], period)
        strengths.append({k: v for k, v in out.items() if k != "result"})
        if period == cfg.daily_period:
            sub = out["result"]
            P.save(P.plot_stl(sub, "STL decomposition (period 24 h, last 365 days)"),
                   cfg.figure_dir / "07_stl_daily.png")
    pd.DataFrame(strengths).to_csv(cfg.metrics_dir / "stl_strengths.csv", index=False)
    return table


# ------------------------------------------------------------------ Part 3
def run_benchmarks(y: pd.Series, cfg: Config) -> dict:
    return bm.all_benchmarks(y, cfg.n_test, cfg.horizon, cfg.daily_period, cfg.weekly_period)


# ------------------------------------------------------------------ Parts 4-5
def run_sarima_models(hourly: pd.DataFrame, cfg: Config, verbose: bool = True,
                      reuse_grid: bool = False):
    """AIC search -> fit -> residual checks -> rolling 24 h forecasts with 95 % PIs."""
    from .models import sarimax as sx

    y = hourly[cfg.target]
    n_pre = len(y) - cfg.n_test
    win = cfg.sarima_window_days * 24
    y_win = y.iloc[n_pre - win: n_pre].interpolate(limit_direction="both")
    y_test = y.iloc[n_pre:]
    m = cfg.daily_period

    g_path = cfg.metrics_dir / "sarima_aic_grid.csv"
    s_path = cfg.metrics_dir / "sarima_seasonal_grid.csv"
    if reuse_grid and g_path.exists() and s_path.exists():
        # Re-use the saved search results (identical data => identical grid): saves ~30 min.
        grid, stage2 = pd.read_csv(g_path), pd.read_csv(s_path)
        best = grid.iloc[0]
        order = (int(best["p"]), int(best["d"]), int(best["q"]))
        s_best = stage2.iloc[0]
        seasonal = (int(s_best["P"]), int(s_best["D"]), int(s_best["Q"]), m)
        if verbose:
            print(f"Re-using saved AIC grid. Selected SARIMA{order}x{seasonal}")
    else:
        if verbose:
            n_combo = ((cfg.p_range[1] - cfg.p_range[0] + 1) * (cfg.d_range[1] - cfg.d_range[0] + 1)
                       * (cfg.q_range[1] - cfg.q_range[0] + 1))
            print(f"SARIMA stage 1: {n_combo} (p,d,q) candidates on {win} hourly points ...")
        grid = sx.aic_grid_search(y_win, cfg.p_range, cfg.d_range, cfg.q_range,
                                  seasonal_order=(1, cfg.seasonal_D, 1, m),
                                  maxiter=cfg.sarima_maxiter, n_jobs=cfg.n_jobs)
        grid.to_csv(g_path, index=False)
        sx.best_per_d(grid).to_csv(cfg.metrics_dir / "sarima_best_per_d.csv", index=False)
        best = grid.iloc[0]
        order = (int(best["p"]), int(best["d"]), int(best["q"]))
        stage2 = sx.seasonal_stage_search(y_win, order, cfg.seasonal_D, m, cfg.seasonal_P_range,
                                          cfg.seasonal_Q_range, cfg.sarima_maxiter, cfg.n_jobs)
        stage2.to_csv(s_path, index=False)
        s_best = stage2.iloc[0]
        seasonal = (int(s_best["P"]), int(s_best["D"]), int(s_best["Q"]), m)
        if verbose:
            print(f"Selected SARIMA{order}x{seasonal} (AIC={s_best['aic']:.1f})")

    P.save(P.plot_aic_heatmap(grid), cfg.figure_dir / "08_sarima_aic_grid.png")

    forecasts, intervals = {}, {}
    # ---- target-only SARIMA ------------------------------------------------
    res = sx.fit_sarimax(y_win, order, seasonal)
    (cfg.metrics_dir / "sarima_summary.txt").write_text(str(res.summary()))
    resid, lb = sx.residual_diagnostics(res, n_params=order[0] + order[2] + seasonal[0] + seasonal[2])
    lb.to_csv(cfg.metrics_dir / "sarima_ljung_box.csv")
    P.save(P.plot_residual_diagnostics(resid, f"SARIMA{order}x{seasonal}"),
           cfg.figure_dir / "09_sarima_residuals.png")
    mean, lo, up = sx.rolling_forecast(res, y_test, cfg.horizon, None, cfg.alpha)
    forecasts["sarima"], intervals["sarima"] = mean, (lo, up)

    # ---- SARIMAX variants --------------------------------------------------
    X = hourly[list(cfg.exog_cols)]
    variants = {
        # realised same-hour values from the test set -> CONDITIONAL forecast
        "sarimax_conditional": X,
        # values observed 24 h earlier -> available at the origin -> TRUE forecast
        "sarimax_lag24": X.shift(cfg.horizon),
    }
    for name, Xv in variants.items():
        X_win = Xv.iloc[n_pre - win: n_pre].interpolate(limit_direction="both")
        X_te = Xv.iloc[n_pre:]
        X_win_s, X_te_s = sx.standardise(X_win, X_te)
        res_x = sx.fit_sarimax(y_win, order, seasonal, X_win_s)
        (cfg.metrics_dir / f"{name}_summary.txt").write_text(str(res_x.summary()))
        mean, lo, up = sx.rolling_forecast(res_x, y_test, cfg.horizon, X_te_s, cfg.alpha)
        forecasts[name], intervals[name] = mean, (lo, up)

    info = {"order": order, "seasonal_order": seasonal, "window_hours": win,
            "aic_stage1_best": float(best["aic"]), "aic_selected": float(s_best["aic"])}
    return forecasts, intervals, grid, info


# ------------------------------------------------------------------ Part 6
def run_feature_models(hourly: pd.DataFrame, cfg: Config):
    """Direct 24 h gradient-boosting model + ablation/importance on a validation block."""
    test_idx = hourly.index[-cfg.n_test:]
    out_forecasts = {}

    X, y, groups = build_feature_table(hourly, cfg, include_current=False)
    X_pre, y_pre = X.loc[X.index < test_idx[0]], y.loc[y.index < test_idx[0]]
    X_te = X.reindex(test_idx)
    if X_te.isna().any().any():
        raise ValueError("Test-period features contain NaNs - check for long gaps in the data.")

    # model choice / diagnostics use a validation block, never the test set
    ablation = fm.feature_group_ablation(X_pre, y_pre, groups, cfg.n_val, cfg.feature_model, cfg.random_state)
    ablation.to_csv(cfg.metrics_dir / "feature_ablation.csv", index=False)

    val_model = fm.fit_model(X_pre.iloc[:-cfg.n_val], y_pre.iloc[:-cfg.n_val], cfg.feature_model, cfg.random_state)
    X_va, y_va = X_pre.iloc[-cfg.n_val:], y_pre.iloc[-cfg.n_val:]
    group_imp = fm.group_permutation_importance(val_model, X_va, y_va, groups, seed=cfg.random_state)
    feat_imp = fm.feature_permutation_importance(val_model, X_va, y_va, seed=cfg.random_state)
    group_imp.to_csv(cfg.metrics_dir / "feature_group_importance.csv", index=False)
    feat_imp.to_csv(cfg.metrics_dir / "feature_importance.csv", index=False)
    P.save(P.plot_feature_importance(group_imp, feat_imp), cfg.figure_dir / "10_feature_importance.png")

    final = fm.fit_model(X_pre, y_pre, cfg.feature_model, cfg.random_state)
    out_forecasts["feature_model"] = pd.Series(final.predict(X_te), index=test_idx)

    # conditional variant: realised same-hour electrical variables (NOT a true forecast)
    Xc, yc, _ = build_feature_table(hourly, cfg, include_current=True)
    Xc_pre, yc_pre = Xc.loc[Xc.index < test_idx[0]], yc.loc[yc.index < test_idx[0]]
    cond = fm.fit_model(Xc_pre, yc_pre, cfg.feature_model, cfg.random_state)
    out_forecasts["feature_model_conditional"] = pd.Series(cond.predict(Xc.reindex(test_idx)), index=test_idx)
    return out_forecasts, ablation, group_imp, feat_imp


# ------------------------------------------------------------------ Part 7
def run_foundation(y: pd.Series, cfg: Config):
    from .models.foundation import chronos_forecast
    mean, lo, up = chronos_forecast(y, cfg.n_test, cfg.horizon, cfg.chronos_model,
                                    cfg.chronos_context, cfg.alpha)
    return {"foundation_model": mean}, {"foundation_model": (lo, up)}


# ------------------------------------------------------------------ Part 8
def evaluate_all(train: pd.Series, test: pd.Series, forecasts: dict, intervals: dict, cfg: Config):
    metrics = compare_models(test, forecasts, train, intervals, BENCH_NAMES, cfg.daily_period)
    metrics.to_csv(cfg.metrics_dir / "model_comparison.csv", index=False)
    best_bench = metrics["strongest_benchmark"].iloc[0]
    dm = dm_table(test, forecasts, best_bench, h=cfg.horizon)
    dm.to_csv(cfg.metrics_dir / "diebold_mariano.csv", index=False)

    fc_df = pd.DataFrame({"actual": test, **{k: v.reindex(test.index) for k, v in forecasts.items()}})
    fc_df.to_csv(cfg.forecast_dir / "all_forecasts.csv")
    iv = {}
    for k, (lo, up) in intervals.items():
        iv[f"{k}_lower"], iv[f"{k}_upper"] = lo.reindex(test.index), up.reindex(test.index)
    pd.DataFrame(iv, index=test.index).to_csv(cfg.forecast_dir / "forecast_intervals.csv")

    # diagnostics focus on TRUE forecasts: conditional models use information unavailable at the origin
    top = [m for m in metrics["model"]
           if m not in BENCH_NAMES and not m.endswith("_conditional")][:3] + [best_bench]
    P.save(P.plot_forecast_comparison(train, test, forecasts), cfg.figure_dir / "11_forecast_comparison.png")
    P.save(P.plot_small_multiples(test, forecasts, intervals), cfg.figure_dir / "12_forecasts_by_model.png")
    if intervals:
        P.save(P.plot_day_with_intervals(test, forecasts, intervals), cfg.figure_dir / "13_last_day_intervals.png")
    P.save(P.plot_metric_bars(metrics), cfg.figure_dir / "14_metric_comparison.png")
    P.save(P.plot_error_diagnostics(test, forecasts, list(dict.fromkeys(top))), cfg.figure_dir / "15_error_diagnostics.png")
    return metrics, dm


# ------------------------------------------------------------------ driver
def run_pipeline(cfg: Config | None = None, synthetic: bool = False, fast: bool = False,
                 skip_sarima: bool = False, skip_foundation: bool = False,
                 skip_stationarity: bool = False, force_download: bool = False):
    cfg = cfg or Config()
    if fast:
        cfg = cfg.fast()
    cfg.make_dirs()
    np.random.seed(cfg.random_state)
    t0, timings, info = time.time(), {}, {}

    def tick(name):
        timings[name] = round(time.time() - t0, 1)
        print(f"[{timings[name]:>7.1f}s] {name}")

    hourly, quality, was_missing = load_hourly(cfg, synthetic=synthetic, force=force_download)
    y = hourly[cfg.target]
    train, test = split_series(y, cfg)
    print(f"Hourly series: {y.index[0]} -> {y.index[-1]} ({len(y)} h)")
    print(f"Train: {train.index[0]} -> {train.index[-1]} | Test: {test.index[0]} -> {test.index[-1]}")
    tick("data loaded")

    run_eda(hourly, was_missing, cfg)
    tick("EDA")
    if not skip_stationarity:
        run_stationarity(train, cfg)
        tick("stationarity tests")

    forecasts = run_benchmarks(y, cfg)
    intervals = {}
    tick("benchmarks")

    if not skip_sarima:
        f, iv, _, sinfo = run_sarima_models(hourly, cfg)
        forecasts.update(f)
        intervals.update(iv)
        info["sarima"] = sinfo
        tick("SARIMA / SARIMAX")

    f, *_ = run_feature_models(hourly, cfg)
    forecasts.update(f)
    tick("feature-based models")

    if not skip_foundation:
        try:
            f, iv = run_foundation(y, cfg)
            forecasts.update(f)
            intervals.update(iv)
            tick("foundation model")
        except Exception as exc:  # noqa: BLE001
            print(f"!! Foundation model skipped: {exc}")
            info["foundation_error"] = str(exc)

    metrics, dm = evaluate_all(train, test, forecasts, intervals, cfg)
    tick("evaluation")

    md = ["# Results summary (auto-generated)\n", "## Model comparison (sorted by MASE)\n",
          df_to_md(metrics), "\n\n## Diebold-Mariano vs strongest benchmark\n", df_to_md(dm), "\n"]
    (cfg.output_dir / "results_summary.md").write_text("\n".join(md))

    cfg_dict = {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()}
    summary = {"config": cfg_dict, "timings_s": timings, "info": info, "python": platform.python_version(),
               "synthetic_data": synthetic}
    (cfg.metrics_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("\n" + metrics.round(3).to_string())
    return metrics, forecasts, intervals