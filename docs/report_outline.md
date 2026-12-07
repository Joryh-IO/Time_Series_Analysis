# Report plan (6-8 pages, references <= 0.5 page)

Run the pipeline first; every number and figure below comes from `outputs/`.

| # | Section | Pages | Figures / tables | Critical-analysis prompts |
|---|---|---|---|---|
| 1 | Introduction and problem definition | 0.5 | - | Target, horizon (24 h at midnight), test = last 14 days, why rolling origin, metrics and why MASE |
| 2 | Data and EDA | 1.25 | 01_overview, 03_seasonal_profiles, 02_missingness; `summary_statistics.csv` | 1.25 % missing rows, longest gap, why hourly, interpolation limit (48 h), skewness, evening peak, annual dip (August) |
| 3 | Stationarity and components | 1 | 05/06 ACF-PACF, 07 STL; `stationarity_tests.csv`, `stl_strengths.csv` | ADF vs KPSS disagreement (large n makes ADF reject); strong daily and weekly seasonality; justify D=1 (m=24), d chosen by AIC |
| 4 | Methods | 1 | - | One short paragraph per family: *why* it is used, not textbook definitions. Describe features and leakage controls, conditional vs true forecast |
| 5 | Results | 2.5 | 11 forecast comparison, 12 by-model, 13 intervals, 14 metrics, 15 diagnostics, 08 AIC grid, 09 residuals, 10 importance; `model_comparison.csv`, `diebold_mariano.csv` | Compare against strongest benchmark with skill score and DM test; coverage of 95 % PIs; residual ACF and Ljung-Box; errors by hour (evening peak); how forecasts compare with the real data |
| 6 | Answers to the six questions | 1 | tables as needed | See guide below |
| 7 | Limitations and future work | 0.5 | - | 14-day window, single household, fixed parameters, no holidays, fine-tuning Chronos, covariate-aware foundation models (e.g. TimesFM with covariates), probabilistic / conformal intervals for the boosting model, weather features |
| 8 | References | <= 0.5 | - | Use the list in the README plus any additional papers you cite |

## Guide to the six questions

1. **Strongest benchmark** - from `model_comparison.csv` (benchmarks only). Explain with the STL strengths and the weekday/weekend profile: weekly seasonal naive usually wins when weekday/weekend behaviour differs; naive / mean / drift ignore the daily cycle.
2. **SARIMAX vs strongest seasonal benchmark** - compare `sarima`, `sarimax_lag24` and `sarimax_conditional` with the benchmark (skill %, DM test). Use `09_sarima_residuals` and `sarima_ljung_box.csv` for whether autocorrelation and the daily cycle are captured; a single seasonal period of 24 h cannot express the weekend effect.
3. **Feature-based model** - `feature_ablation.csv` (cumulative and drop-one on validation) and `feature_group_importance.csv`. Say which group helps most (usually target lags / same-hour-last-week features) and whether lagged electrical variables add anything.
4. **Foundation model** - compare `foundation_model` with the others and with PI coverage; judge whether the gain justifies torch/GPU dependencies, model download and zero-shot opacity.
5. **Known at the origin** - calendar features, and any measurement up to the origin (lagged >= 24 h). Same-hour reactive power, voltage and intensity are *not* known: using them gives a **conditional** forecast. Quote the gap between `*_conditional` and the true-forecast versions as evidence, and note that intensity is nearly P/V.
6. **Recommendation** - weigh accuracy (table), interpretability (coefficients vs importance vs black box), uncertainty (PIs), compute (`run_summary.json` timings) and deployment (dependencies). State the recommendation even if it is a simple model.

## Checklist before submission

- [ ] Full (non-`--fast`) run completed; figures regenerated
- [ ] Every number in the report appears in `outputs/`
- [ ] Axis labels readable; each figure referenced and discussed in the text
- [ ] Colab/GitHub link opens without login and runs top-to-bottom
- [ ] Report is PDF or Word, 6-8 pages, references <= 0.5 page
