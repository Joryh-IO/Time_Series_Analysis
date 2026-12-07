#!/usr/bin/env python
"""Run the full household power forecasting pipeline.

Examples
--------
python scripts/run_pipeline.py                 # full run, real UCI data (downloads ~20 MB)
python scripts/run_pipeline.py --fast          # reduced SARIMA grid for debugging
python scripts/run_pipeline.py --synthetic --fast --skip-foundation   # smoke test, no download
"""
import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1] / "src")
sys.path.insert(0, SRC)
# joblib worker processes (SARIMA grid search) must also be able to import the package
os.environ["PYTHONPATH"] = SRC + os.pathsep + os.environ.get("PYTHONPATH", "")

from household_power.config import Config  # noqa: E402
from household_power.pipeline import run_pipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="use synthetic data (smoke test only)")
    ap.add_argument("--fast", action="store_true", help="reduced SARIMA grid (debugging only)")
    ap.add_argument("--skip-sarima", action="store_true")
    ap.add_argument("--skip-foundation", action="store_true")
    ap.add_argument("--skip-stationarity", action="store_true")
    ap.add_argument("--force-download", action="store_true", help="rebuild the processed hourly cache")
    ap.add_argument("--project-root", type=Path, default=None, help="where data/ and outputs/ live")
    ap.add_argument("--feature-model", default=None, choices=["hgb", "rf", "lightgbm", "xgboost"])
    ap.add_argument("--chronos-model", default=None, help="e.g. amazon/chronos-t5-small")
    args = ap.parse_args()

    cfg = Config()
    if args.project_root:
        cfg = replace(cfg, project_root=args.project_root)
    if args.feature_model:
        cfg = replace(cfg, feature_model=args.feature_model)
    if args.chronos_model:
        cfg = replace(cfg, chronos_model=args.chronos_model)

    run_pipeline(cfg, synthetic=args.synthetic, fast=args.fast, skip_sarima=args.skip_sarima,
                 skip_foundation=args.skip_foundation, skip_stationarity=args.skip_stationarity,
                 force_download=args.force_download)


if __name__ == "__main__":
    main()
