"""Evaluation metrics for time-series forecasting models.
"""

from typing import Dict
import numpy as np
import pandas as pd


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Absolute Error (MAE)."""
    return float(np.mean(np.abs(y_true - y_pred)))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Squared Error (RMSE)."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    """Compute Mean Absolute Percentage Error (MAPE)."""
    mask = np.abs(y_true) > eps
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def symmetric_mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    """Compute Symmetric Mean Absolute Percentage Error (SMAPE)."""
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    mask = denom > eps
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs(y_pred[mask] - y_true[mask]) / denom[mask]) * 100)


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute comprehensive dictionary of forecasting metrics."""
    y_t = np.asarray(y_true).ravel()
    y_p = np.asarray(y_pred).ravel()

    # Drop NaNs
    valid = (~np.isnan(y_t)) & (~np.isnan(y_p))
    if not np.any(valid):
        return {"mae": np.nan, "rmse": np.nan, "mape": np.nan, "smape": np.nan}

    y_t = y_t[valid]
    y_p = y_p[valid]

    return {
        "MAE": mean_absolute_error(y_t, y_p),
        "RMSE": root_mean_squared_error(y_t, y_p),
        "MAPE": mean_absolute_percentage_error(y_t, y_p),
        "SMAPE": symmetric_mean_absolute_percentage_error(y_t, y_p),
    }


def format_metrics_table(results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Convert nested metrics dictionary into a styled DataFrame table."""
    return pd.DataFrame.from_dict(results, orient="index")
