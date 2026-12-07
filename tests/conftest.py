import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power.config import Config  # noqa: E402
from household_power.data import add_derived_columns, resample_hourly, trim_to_full_days  # noqa: E402
from household_power.synthetic import make_synthetic_minute_data  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return Config()


@pytest.fixture(scope="session")
def minute_df():
    return make_synthetic_minute_data(n_days=150)


@pytest.fixture(scope="session")
def hourly(minute_df, cfg):
    h, _ = resample_hourly(minute_df, cfg.max_interp_gap)
    return trim_to_full_days(add_derived_columns(h, cfg.target, cfg.sub_cols))
