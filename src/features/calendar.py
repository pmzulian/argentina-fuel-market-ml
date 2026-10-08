"""Calendar and seasonal feature generation module."""

import numpy as np
import pandas as pd


def add_calendar_features(df: pd.DataFrame, date_column: str = None) -> pd.DataFrame:
    """Add calendar attributes and cyclical trigonometric representations.

    Args:
        df: DataFrame with a DatetimeIndex or a designated date column.
        date_column: Optional name of the date column. If None, uses df.index.

    Returns:
        DataFrame enriched with mes, trimestre, anio, and cyclical sine/cosine terms.
    """
    df = df.copy()

    if date_column and date_column in df.columns:
        dates = pd.to_datetime(df[date_column])
    elif isinstance(df.index, pd.DatetimeIndex):
        dates = df.index
    else:
        raise ValueError("DataFrame must either have a DatetimeIndex or a valid date_column.")

    df["mes"] = dates.month
    df["trimestre"] = dates.quarter
    df["anio"] = dates.year

    # Cyclical encoding for month of year (1-12)
    df["mes_sin"] = np.sin(2 * np.pi * df["mes"] / 12)
    df["mes_cos"] = np.cos(2 * np.pi * df["mes"] / 12)

    # Cyclical encoding for quarter (1-4)
    df["trimestre_sin"] = np.sin(2 * np.pi * df["trimestre"] / 4)
    df["trimestre_cos"] = np.cos(2 * np.pi * df["trimestre"] / 4)

    return df
