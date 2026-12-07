"""Central configuration for the forecasting pipeline.

Every modelling choice that affects results lives here so that it is easy to
document in the report and to change for sensitivity analyses.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)
RAW_FILENAME = "household_power_consumption.txt"


@dataclass(frozen=True)
class Config:
    # ---- paths ---------------------------------------------------------
    project_root: Path = PROJECT_ROOT

    # ---- problem definition -------------------------------------------
    target: str = "Global_active_power"          # kW, hourly mean
    exog_cols: tuple = ("Global_reactive_power", "Voltage", "Global_intensity")
    sub_cols: tuple = ("Sub_metering_1", "Sub_metering_2", "Sub_metering_3")
    horizon: int = 24                            # forecast horizon (hours)
    test_days: int = 14                          # final 14 days = test set
    val_days: int = 28                           # 28 days before test = validation
    daily_period: int = 24
    weekly_period: int = 168
    random_state: int = 0
    max_interp_gap: int = 48                     # interpolate gaps up to 48 h

    # ---- SARIMA / SARIMAX ----------------------------------------------
    sarima_window_days: int = 42                 # training window for the AIC search
    p_range: tuple = (0, 6)                      # inclusive
    d_range: tuple = (0, 2)
    q_range: tuple = (0, 6)
    seasonal_D: int = 1                          # from stationarity analysis
    seasonal_P_range: tuple = (0, 2)             # 2nd-stage search
    seasonal_Q_range: tuple = (0, 2)
    sarima_maxiter: int = 50
    n_jobs: int = -1
    alpha: float = 0.05                          # 95 % intervals

    # ---- feature-based model -------------------------------------------
    feature_model: str = "hgb"                   # hgb | rf | lightgbm | xgboost
    lags: tuple = (24, 48, 72, 168, 336)
    roll_windows: tuple = (24, 168)

    # ---- foundation model ----------------------------------------------
    chronos_model: str = "amazon/chronos-bolt-small"
    chronos_context: int = 1024                  # hours of history given to Chronos

    # ---- derived paths ---------------------------------------------------
    @property
    def raw_dir(self) -> Path:
        return self.project_root / "data" / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.project_root / "data" / "processed"

    @property
    def output_dir(self) -> Path:
        return self.project_root / "outputs"

    @property
    def forecast_dir(self) -> Path:
        return self.output_dir / "forecasts"

    @property
    def metrics_dir(self) -> Path:
        return self.output_dir / "metrics"

    @property
    def figure_dir(self) -> Path:
        return self.output_dir / "figures"

    @property
    def n_test(self) -> int:
        return self.test_days * 24

    @property
    def n_val(self) -> int:
        return self.val_days * 24

    def make_dirs(self) -> None:
        for p in (self.raw_dir, self.processed_dir, self.forecast_dir,
                  self.metrics_dir, self.figure_dir):
            p.mkdir(parents=True, exist_ok=True)

    def fast(self) -> "Config":
        """Reduced settings for quick debugging (NOT for the final report)."""
        return replace(
            self,
            sarima_window_days=28,
            p_range=(0, 2), d_range=(0, 1), q_range=(0, 2),
            seasonal_P_range=(0, 1), seasonal_Q_range=(0, 1),
            sarima_maxiter=25,
        )
