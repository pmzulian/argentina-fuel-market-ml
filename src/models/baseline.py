"""Baseline forecasting models module.

Provides simple naive and seasonal benchmark models.
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from src.models.evaluate import compute_all_metrics
from src.utils.helpers import setup_logger

logger = setup_logger("baselines")


class NaivePersistence:
    """Predicts using the observation `lag` periods before the forecast origin row."""

    def __init__(self, lag: int = 1):
        self.lag = lag

    def predict(self, series: pd.Series) -> pd.Series:
        return series.shift(self.lag)


class RollingMeanBaseline:
    """Predicts using the rolling average of the window ending at the last known period."""

    def __init__(self, window: int = 3):
        self.window = window

    def predict(self, series: pd.Series) -> pd.Series:
        return series.shift(1).rolling(window=self.window, min_periods=1).mean()


def evaluate_baselines(
    df: pd.DataFrame,
    targets: List[str],
    horizon: int = 1,
    test_start: str = "2024-01-01",
    test_end: Optional[str] = None,
) -> pd.DataFrame:
    """Evaluate naive baselines on targets whose dates fall within the test period.

    Baselines share the information set of the ML models: at origin row `t` only values
    up to `t-1` are known (lag >= 1). Hence persistence forecasts y_{t+h} with y_{t-1},
    and the seasonal baseline uses the latest same-calendar-month value known at `t-1`.
    `test_start` and `test_end` bound target dates, not forecast-origin dates.
    """
    records = []

    seasonal_lag = 12 * int(np.ceil((horizon + 1) / 12)) - horizon
    models = {
        "Persistence": NaivePersistence(lag=1),
        "Seasonal": NaivePersistence(lag=seasonal_lag),
        "Rolling_3M": RollingMeanBaseline(window=3),
        "Rolling_12M": RollingMeanBaseline(window=12),
    }

    for target in targets:
        if target not in df.columns:
            continue

        target_series = df[target].copy()
        coverage_flag = f"{target}_below_coverage_threshold"
        if coverage_flag in df:
            low_coverage = df[coverage_flag].fillna(True).astype(bool)
            target_series = target_series.mask(low_coverage)

        y_future = target_series.shift(-horizon)
        target_dates = y_future.index + pd.DateOffset(months=horizon)
        test_mask = target_dates >= pd.Timestamp(test_start)
        if test_end is not None:
            test_mask &= target_dates <= pd.Timestamp(test_end)
        y_test = y_future.loc[test_mask]
        if coverage_flag in df:
            valid_coverage = ~df[coverage_flag].shift(-horizon).loc[y_test.index].fillna(True).astype(bool)
            y_test = y_test.loc[valid_coverage]

        for name, model in models.items():
            y_pred_series = model.predict(target_series).loc[y_test.index]
            y_pred = y_pred_series.reindex(y_test.index).values

            metrics = compute_all_metrics(y_test.values, y_pred)
            records.append({
                "target": target,
                "horizon": horizon,
                "model": name,
                **metrics,
            })

    results_df = pd.DataFrame(records)
    logger.info("Baseline evaluation completed.")
    return results_df
