"""Zero-shot time-series foundation model: Amazon Chronos / Chronos-Bolt.

Chronos (Ansari et al., 2024) tokenises a univariate series and predicts quantiles
with a pretrained transformer.  Here it is used:

* as a **target-only** model (no covariates),
* **zero-shot** (no fine-tuning),
* with the last ``context`` hours of observed data at every 24-hour origin.

Install with:  pip install torch chronos-forecasting
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class FoundationModelUnavailable(RuntimeError):
    """Raised when torch / chronos are not installed."""


def chronos_forecast(y: pd.Series, n_test: int, horizon: int,
                     model_name: str = "amazon/chronos-bolt-small", context: int = 1024,
                     alpha: float = 0.05, device: str | None = None):
    """Rolling 24-hour Chronos forecasts over the test period.

    Returns (median forecast Series, lower Series, upper Series).
    """
    try:
        import torch
        from chronos import BaseChronosPipeline
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise FoundationModelUnavailable(
            "Install the foundation model dependencies with: "
            "pip install torch chronos-forecasting") from exc

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:                                   # newer transformers: 'dtype'
        pipeline = BaseChronosPipeline.from_pretrained(model_name, device_map=device,
                                                       dtype=torch.float32)
    except TypeError:                      # older versions: 'torch_dtype'
        pipeline = BaseChronosPipeline.from_pretrained(model_name, device_map=device,
                                                       torch_dtype=torch.float32)
    start = len(y) - n_test
    contexts, positions = [], list(range(start, len(y), horizon))
    for pos in positions:
        hist = y.iloc[max(0, pos - context): pos].to_numpy(dtype="float32")
        contexts.append(torch.tensor(hist))

    is_bolt = "bolt" in model_name.lower()
    # Chronos-Bolt was trained on quantiles 0.1 ... 0.9 only, so 0.025 / 0.975 are not available.
    # For Bolt we request the 10 % / 90 % quantiles and widen them around the median to the
    # requested coverage assuming approximately normal errors (an approximation - say so in the
    # report). Chronos-T5 models support arbitrary quantiles and are used directly.
    q_levels = [0.1, 0.5, 0.9] if is_bolt else [alpha / 2, 0.5, 1 - alpha / 2]
    # The first argument was renamed from `context` to `inputs` in newer chronos-forecasting
    # releases, so it is passed positionally to work with both.
    quantiles, _ = pipeline.predict_quantiles(
        contexts, prediction_length=horizon, quantile_levels=q_levels)
    q = quantiles.cpu().numpy()                  # (n_origins, horizon, 3)
    if is_bolt:
        from scipy.stats import norm
        scale = norm.ppf(1 - alpha / 2) / norm.ppf(0.9)
        med = q[:, :, 1]
        q = np.stack([np.clip(med - scale * (med - q[:, :, 0]), 0, None),
                      med,
                      med + scale * (q[:, :, 2] - med)], axis=-1)
    idx = y.index[start:]
    lower = pd.Series(q[:, :, 0].reshape(-1), index=idx)
    median = pd.Series(q[:, :, 1].reshape(-1), index=idx)
    upper = pd.Series(q[:, :, 2].reshape(-1), index=idx)
    return median, lower, upper