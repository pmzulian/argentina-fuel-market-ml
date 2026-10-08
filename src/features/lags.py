"""Time-series lag features and rolling statistics generator.

Corresponds to Section 7 of agents.md.
"""

from typing import List, Optional
import pandas as pd


def add_lag_features(
    df: pd.DataFrame,
    columns: List[str],
    lags: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Generate lagged observations for specified columns.

    Args:
        df: Time series DataFrame (assumed sorted chronologically).
        columns: List of column names to generate lags for.
        lags: List of lag periods (default: [1, 3, 6, 12]).

    Returns:
        DataFrame containing original and lag features.
    """
    df = df.copy()
    lag_list = lags or [1, 3, 6, 12]

    for col in columns:
        if col not in df.columns:
            continue
        for lag in lag_list:
            df[f"{col}_lag_{lag}"] = df[col].shift(lag)

    return df


def add_rolling_features(
    df: pd.DataFrame,
    columns: List[str],
    windows: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Compute rolling mean and standard deviation for specified columns.

    Args:
        df: Time series DataFrame.
        columns: List of columns to aggregate.
        windows: Window sizes in months (default: [3, 6, 12]).

    Returns:
        DataFrame enriched with rolling statistics.
    """
    df = df.copy()
    window_list = windows or [3, 6, 12]

    for col in columns:
        if col not in df.columns:
            continue
        for w in window_list:
            # Shift by 1 period to prevent data leakage in forecasting
            df[f"{col}_ma_{w}"] = df[col].shift(1).rolling(window=w, min_periods=1).mean()
            df[f"{col}_std_{w}"] = df[col].shift(1).rolling(window=w, min_periods=2).std()

    return df


def add_growth_rates(
    df: pd.DataFrame,
    columns: List[str],
) -> pd.DataFrame:
    """Compute month-over-month and year-over-year percentage variations.

    Args:
        df: Time series DataFrame.
        columns: Target columns.

    Returns:
        DataFrame with growth rate indicators.
    """
    df = df.copy()

    for col in columns:
        if col not in df.columns:
            continue
        # MoM variation (lag 1)
        df[f"{col}_var_mom"] = df[col].pct_change(1)
        # YoY variation (lag 12)
        df[f"{col}_var_yoy"] = df[col].pct_change(12)

    return df
