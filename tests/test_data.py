import pandas as pd

from household_power.data import REMAINDER_COL, trim_to_full_days


def test_hourly_target_has_no_missing_values(hourly, cfg):
    assert hourly[cfg.target].notna().all()


def test_hourly_index_is_regular_and_ends_at_2300(hourly):
    assert (hourly.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    assert hourly.index[-1].hour == 23


def test_remainder_column_added(hourly):
    assert REMAINDER_COL in hourly.columns


def test_trim_to_full_days():
    idx = pd.date_range("2010-01-01", periods=30, freq="h")
    out = trim_to_full_days(pd.DataFrame({"a": range(30)}, index=idx))
    assert out.index[-1] == pd.Timestamp("2010-01-01 23:00")
