#!/usr/bin/env python
"""Download and extract the UCI dataset into data/raw/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from household_power.config import Config  # noqa: E402
from household_power.data import download_data  # noqa: E402

if __name__ == "__main__":
    print(download_data(Config().raw_dir))
