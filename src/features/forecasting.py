"""Forecast feature preparation with time-aware leakage prevention."""

from typing import List, Tuple

import numpy as np
import pandas as pd

from src.config import PRICE_TARGETS, TARGETS
from src.features.calendar import add_calendar_features
from src.features.lags import add_lag_features, add_rolling_features


def prepare_features_and_targets(
    df: pd.DataFrame,
    target_col: str,
    horizon: int = 1,
    feature_lags: List[int] = [1, 3, 6, 12],
    rolling_windows: List[int] = [3, 6, 12],
) -> Tuple[pd.DataFrame, pd.Series]:
    """Engineer calendar and lag features for a target at a future horizon.

    Contemporaneous target and exogenous values are excluded from the model
    features; only lagged observations and known-in-advance calendar fields stay.
    """
    df_feat = add_calendar_features(df.copy())
    calendar_cols = {
        "mes",
        "trimestre",
        "anio",
        "mes_sin",
        "mes_cos",
        "trimestre_sin",
        "trimestre_cos",
    }

    core_cols = [column for column in (TARGETS + PRICE_TARGETS) if column in df_feat]
    numeric_cols = [
        column
        for column in df_feat.columns
        if column not in core_cols
        and pd.api.types.is_numeric_dtype(df_feat[column])
    ]
    priority_terms = (
        "petroleo_brent",
        "petroleo_wti",
        "ipc_nivel_general",
        "inflacion_mensual_pct",
        "tipo_cambio_mayorista",
    )
    priority_cols = [
        column
        for column in numeric_cols
        if any(term in column for term in priority_terms)
    ]
    other_cols = [column for column in numeric_cols if column not in priority_cols]
    numeric_cols = priority_cols + other_cols

    df_feat = add_lag_features(
        df_feat,
        columns=core_cols + numeric_cols[:15],
        lags=feature_lags,
    )
    df_feat = add_rolling_features(
        df_feat,
        columns=[target_col],
        windows=rolling_windows,
    )
    df_feat["__y__"] = df_feat[target_col].shift(-horizon)
    df_feat = df_feat.dropna(subset=["__y__", f"{target_col}_lag_1"])

    y = df_feat["__y__"]
    drop_cols = core_cols + [
        column for column in numeric_cols if column not in calendar_cols
    ] + ["__y__"]
    X = df_feat.drop(columns=drop_cols).select_dtypes(include=[np.number])
    return X, y
