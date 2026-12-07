"""Data download, loading, cleaning and hourly resampling.

The raw UCI file has one row per minute (Dec 2006 - Nov 2010). Missing values are
coded as '?' / empty fields. We:

1. parse Date + Time into a DatetimeIndex,
2. report missingness at minute level,
3. resample to hourly means (NaNs are ignored inside each hour),
4. linearly interpolate short gaps only (<= ``max_interp_gap`` hours),
5. add a derived 'unmetered' energy column (UCI note 1),
6. trim the series to whole days so every forecast origin is midnight.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .config import DATA_URL, RAW_FILENAME, Config

REMAINDER_COL = "Sub_metering_remainder"


# --------------------------------------------------------------------------
# Download / load
# --------------------------------------------------------------------------
def download_data(raw_dir: Path) -> Path:
    """Download and extract the UCI zip if the text file is not present."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    txt_path = raw_dir / RAW_FILENAME
    if txt_path.exists():
        return txt_path
    zip_path = raw_dir / "household_power_consumption.zip"
    print(f"Downloading dataset from {DATA_URL} ...")
    urllib.request.urlretrieve(DATA_URL, zip_path)
    with ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)
    if not txt_path.exists():  # defensive: find the extracted .txt wherever it is
        found = list(raw_dir.rglob("*.txt"))
        if not found:
            raise FileNotFoundError("No .txt file found after extracting the archive.")
        found[0].rename(txt_path)
    return txt_path


def load_minute_data(txt_path: Path) -> pd.DataFrame:
    """Read the semicolon-separated raw file into a minute-level DataFrame."""
    df = pd.read_csv(txt_path, sep=";", na_values=["?", ""], low_memory=False)
    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S", errors="coerce"
    )
    df = df.drop(columns=["Date", "Time"]).dropna(subset=["datetime"])
    df = df.set_index("datetime").sort_index()
    return df.apply(pd.to_numeric, errors="coerce")


# --------------------------------------------------------------------------
# Quality report
# --------------------------------------------------------------------------
def _longest_run(mask: np.ndarray) -> int:
    """Length of the longest run of True values in a boolean array."""
    if not mask.any():
        return 0
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return int((edges[1::2] - edges[::2]).max())


def minute_quality_report(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Summarise missingness of the minute-level data."""
    miss = df[target].isna().to_numpy()
    report = {
        "n_rows": len(df),
        "start": str(df.index.min()),
        "end": str(df.index.max()),
        "rows_with_any_missing": int(df.isna().any(axis=1).sum()),
        "pct_rows_with_any_missing": float(100 * df.isna().any(axis=1).mean()),
        "missing_target_minutes": int(miss.sum()),
        "longest_missing_run_minutes": _longest_run(miss),
    }
    return pd.Series(report, name="value").to_frame()


# --------------------------------------------------------------------------
# Resampling
# --------------------------------------------------------------------------
def resample_hourly(df: pd.DataFrame, max_gap_hours: int = 48):
    """Resample minute data to hourly means and interpolate short gaps.

    Returns
    -------
    hourly : DataFrame
        Hourly means with short gaps filled.
    was_missing : Series[bool]
        True for hours that had no observations at all before interpolation.
    """
    hourly = df.resample("h").mean()
    was_missing = hourly.iloc[:, 0].isna()
    hourly = hourly.interpolate(method="time", limit=max_gap_hours, limit_area="inside")
    return hourly, was_missing


def add_derived_columns(hourly: pd.DataFrame, target: str, sub_cols) -> pd.DataFrame:
    """Energy (Wh/min) used by equipment not covered by sub-meters 1-3 (UCI note 1)."""
    out = hourly.copy()
    out[REMAINDER_COL] = out[target] * 1000 / 60 - out[list(sub_cols)].sum(axis=1)
    return out


def trim_to_full_days(hourly: pd.DataFrame) -> pd.DataFrame:
    """Drop the trailing partial day so the series ends at 23:00."""
    last = hourly.index[-1]
    if last.hour != 23:
        hourly = hourly.loc[: last.floor("D") - pd.Timedelta(hours=1)]
    return hourly


# --------------------------------------------------------------------------
# One-call loader
# --------------------------------------------------------------------------
def load_hourly(cfg: Config, synthetic: bool = False, force: bool = False):
    """Return (hourly_df, quality_df, hourly_missing_mask).

    Results are cached to ``data/processed/household_power_hourly.csv``.
    """
    cfg.make_dirs()
    cache = cfg.processed_dir / "household_power_hourly.csv"

    if synthetic:
        from .synthetic import make_synthetic_minute_data

        minute = make_synthetic_minute_data()
    elif cache.exists() and not force:
        hourly = pd.read_csv(cache, index_col=0, parse_dates=True)
        hourly.index.freq = pd.infer_freq(hourly.index) or "h"
        quality = pd.read_csv(cfg.metrics_dir / "data_quality.csv", index_col=0) \
            if (cfg.metrics_dir / "data_quality.csv").exists() else pd.DataFrame()
        was_missing = hourly[cfg.target].isna()
        return hourly, quality, was_missing
    else:
        minute = load_minute_data(download_data(cfg.raw_dir))

    quality = minute_quality_report(minute, cfg.target)
    hourly, was_missing = resample_hourly(minute, cfg.max_interp_gap)
    hourly = add_derived_columns(hourly, cfg.target, cfg.sub_cols)
    hourly = trim_to_full_days(hourly)
    was_missing = was_missing.loc[hourly.index]
    if not synthetic:
        hourly.to_csv(cache)
    quality.to_csv(cfg.metrics_dir / "data_quality.csv")
    return hourly, quality, was_missing
