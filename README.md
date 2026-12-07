# Household Power Consumption Forecasting

Reproducible 24-hour-ahead forecasting of household electricity demand using the
[UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)
dataset (2,075,259 one-minute measurements, Dec 2006 - Nov 2010, Sceaux, France).

Models compared on the same 14-day test period (rolling 24-hour forecasts):

| Family | Models |
|---|---|
| Benchmarks | mean, naive, daily seasonal naive (lag 24), weekly seasonal naive (lag 168), drift |
| SARIMA / SARIMAX | target-only SARIMA; SARIMAX with realised exogenous variables (*conditional*); SARIMAX with 24 h-lagged exogenous variables (*true forecast*) |
| Feature-based | Histogram gradient boosting (swap for LightGBM / XGBoost / RF) with calendar, lag, rolling and lagged measured-variable features; plus a *conditional* variant |
| Foundation model | Amazon Chronos-Bolt, zero-shot, target-only |

## Quick start

```bash
git clone <your-repo-url> && cd household-power-forecasting
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install torch chronos-forecasting                  # only for the foundation model
python scripts/run_pipeline.py                         # full run (downloads ~20 MB)
```

Useful flags (see `python scripts/run_pipeline.py --help`):

| Flag | Purpose |
|---|---|
| `--fast` | Reduced SARIMA grid and window. **For debugging only - use the full run for the report.** |
| `--skip-foundation` | Skip Chronos (no torch needed) |
| `--synthetic` | Use generated data (smoke test, no download) |
| `--feature-model {hgb,rf,lightgbm,xgboost}` | Choose the regressor |
| `--chronos-model amazon/chronos-t5-small` | Choose the Chronos variant |

**Runtime.** The full AIC search fits 147 SARIMA models (p 0-6, d 0-2, q 0-6) on a 42-day
hourly window, parallelised with joblib. Expect roughly 15-45 minutes on a laptop or a
free Colab runtime; Chronos-Bolt-small runs in seconds on CPU.

## Google Colab

Open `notebooks/household_power_forecasting_colab.ipynb`. The first cell installs the
package (clone your GitHub repo, or upload the repo zip) and the notebook then runs each
stage with explanations and displays every figure and table used in the report.

## Forecasting problem

| Item | Definition |
|---|---|
| Target | `Global_active_power` (kW), hourly mean of one-minute data |
| Horizon | 24 hours, issued every midnight (14 forecast origins) |
| Test set | Final 14 days (336 hours) of whole days |
| Validation | The 28 days before the test set (feature ablation / importance only) |
| Training | Everything before the test set (SARIMA uses the last 42 days for the AIC search) |
| Metrics | MAE, RMSE, MASE (daily seasonal-naive scale), sMAPE, Bias, 95 % PI coverage and width; Diebold-Mariano test and skill score against the strongest benchmark |

## Data leakage controls

* Lag, rolling and lagged-measurement features use only data at or before `t - 24 h`
  (a unit test perturbs the future and checks the features do not change).
* Exogenous variables are standardised using training-window statistics only.
* Model choice (AIC grid, feature ablation) never uses the test set.
* Same-hour realised `Global_reactive_power`, `Voltage` and `Global_intensity` are
  **not known at the forecast origin**. Models using them are labelled `*_conditional`
  and are reported separately from true forecasts. `Global_intensity` is physically almost
  a deterministic function of the target (P ~ V x I), so conditional models look
  unrealistically good.
* Sub-metering variables are components of the target and appear only as 24 h-lagged features.

## Repository structure

```text
household-power-forecasting/
├── README.md  requirements.txt  environment.yml  pyproject.toml  .gitignore
├── data/{raw,interim,processed}/          # not committed (downloaded / regenerated)
├── notebooks/household_power_forecasting_colab.ipynb
├── docs/report_outline.md                 # section-by-section report plan and answers guide
├── src/household_power/
│   ├── config.py        # every modelling choice in one place
│   ├── data.py          # download, parse, resample, interpolate, quality report
│   ├── synthetic.py     # synthetic data for tests / smoke runs
│   ├── features.py      # calendar, lag, rolling and measured-variable features
│   ├── stationarity.py  # ADF, KPSS, ACF/PACF, STL strengths
│   ├── evaluation.py    # MAE/RMSE/MASE/sMAPE/Bias, PI metrics, Diebold-Mariano
│   ├── plotting.py      # all report figures
│   ├── pipeline.py      # stage functions + run_pipeline()
│   └── models/{benchmarks,sarimax,feature_models,foundation}.py
├── scripts/{run_pipeline,download_data}.py
├── tests/                                 # pytest suite
└── outputs/{figures,forecasts,metrics,model_objects}/
```

## Outputs

| File | Content |
|---|---|
| `outputs/forecasts/all_forecasts.csv` | actual + every model's forecast |
| `outputs/forecasts/forecast_intervals.csv` | 95 % prediction intervals (SARIMA/SARIMAX, Chronos) |
| `outputs/metrics/model_comparison.csv` | MAE, RMSE, MASE, sMAPE, Bias, PI coverage, skill vs strongest benchmark |
| `outputs/metrics/diebold_mariano.csv` | significance of differences vs strongest benchmark |
| `outputs/metrics/stationarity_tests.csv`, `stl_strengths.csv` | ADF/KPSS on level and differenced series; seasonal strength |
| `outputs/metrics/sarima_aic_grid.csv`, `sarima_best_per_d.csv`, `sarima_seasonal_grid.csv` | full AIC search |
| `outputs/metrics/sarima_ljung_box.csv`, `*_summary.txt` | residual test; fitted-model summaries |
| `outputs/metrics/feature_ablation.csv`, `feature_group_importance.csv`, `feature_importance.csv` | which feature groups matter (validation-based) |
| `outputs/results_summary.md` | auto-generated tables to paste into the report |
| `outputs/figures/01..15_*.png` | EDA, ACF/PACF, STL, AIC heatmap, residuals, forecasts, diagnostics |

## Tests

```bash
pip install -e .
pytest
```

Covers forecast lengths, seasonal-naive correctness, MASE of a perfect forecast, absence of
lookahead in features, data cleaning, an end-to-end synthetic smoke run, and (if
`statsmodels` is installed) the SARIMA search and rolling forecast.

## Known limitations

* One household, one 14-day test window: results are noisy; see the Diebold-Mariano table.
* SARIMA parameters are selected on a 42-day window and not refitted during the test period.
* AIC is not strictly comparable across different differencing orders `d`; the best model per `d` is also reported.
* Chronos is used zero-shot without covariates.

## References

* Hyndman, R.J. & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice*, 3rd ed. OTexts.
* Hyndman, R.J. & Koehler, A.B. (2006). Another look at measures of forecast accuracy. *Int. J. Forecasting* 22(4).
* Diebold, F.X. & Mariano, R.S. (1995). Comparing predictive accuracy. *J. Business & Economic Statistics* 13(3).
* Harvey, D., Leybourne, S. & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *Int. J. Forecasting* 13(2).
* Ansari, A.F. et al. (2024). Chronos: Learning the language of time series. *TMLR*.
* Ke, G. et al. (2017). LightGBM. *NeurIPS*. / Chen, T. & Guestrin, C. (2016). XGBoost. *KDD*.
* Wang, X., Smith, K. & Hyndman, R. (2006). Characteristic-based clustering for time series data. *Data Mining and Knowledge Discovery* 13.
* Seabold, S. & Perktold, J. (2010). Statsmodels. *SciPy 2010*.
* Dua, D. & Graff, C. UCI Machine Learning Repository: Individual Household Electric Power Consumption.
