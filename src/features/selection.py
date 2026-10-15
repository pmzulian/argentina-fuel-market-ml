"""Quantitative feature selection and cross-correlation ranking module.
"""

from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from src.config import VARIABLE_RANKING_PATH
from src.utils.helpers import setup_logger

logger = setup_logger("feature_selection")

DEFAULT_TARGETS = [
    "venta_gasoil",
    "venta_nafta",
    "produccion_petroleo",
    "produccion_gas",
]


def evaluate_lagged_correlations(
    df: pd.DataFrame,
    feature_col: str,
    target_col: str,
    lags: Optional[List[int]] = None,
    min_obs: int = 60,
) -> Dict[int, float]:
    """Calculate Pearson correlation between a feature and a target across multiple lags."""
    lag_list = lags or [0, 1, 3, 6, 12]
    results = {}

    for lag in lag_list:
        shifted_feature = df[feature_col].shift(lag)
        # Valid pairwise observations
        valid = df[[target_col]].join(shifted_feature.rename("feat")).dropna()
        if len(valid) >= min_obs:
            corr = valid[target_col].corr(valid["feat"])
            results[lag] = float(corr) if not np.isnan(corr) else 0.0
        else:
            results[lag] = 0.0

    return results


def rank_macroeconomic_features(
    df: pd.DataFrame,
    feature_cols: List[str],
    targets: Optional[List[str]] = None,
    lags: Optional[List[int]] = None,
    min_obs: int = 60,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Compute composite correlation ranking across all targets and lags.

    Score = (abs(corr_gasoil) + abs(corr_nafta) + abs(corr_petroleo) + abs(corr_gas)) / 4
    """
    target_list = targets or DEFAULT_TARGETS
    available_targets = [t for t in target_list if t in df.columns]
    lag_list = lags or [0, 1, 3, 6, 12]

    if not available_targets:
        raise ValueError(f"None of the target columns {target_list} found in dataframe.")

    logger.info(f"Ranking {len(feature_cols)} features against targets: {available_targets}")

    records = []
    for feat in feature_cols:
        if feat not in df.columns:
            continue

        feat_record = {"feature": feat}
        abs_corrs = []

        for target in available_targets:
            lag_corrs = evaluate_lagged_correlations(df, feat, target, lag_list, min_obs=min_obs)
            # Find best lag for this target
            best_lag = max(lag_corrs.keys(), key=lambda l: abs(lag_corrs[l]))
            best_val = lag_corrs[best_lag]

            feat_record[f"corr_{target}_max"] = best_val
            feat_record[f"best_lag_{target}"] = best_lag
            abs_corrs.append(abs(best_val))

        feat_record["composite_score"] = float(np.mean(abs_corrs)) if abs_corrs else 0.0
        records.append(feat_record)

    ranking_df = pd.DataFrame(records).sort_values("composite_score", ascending=False).reset_index(drop=True)

    out = output_path or VARIABLE_RANKING_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    ranking_df.to_csv(out, index=False)
    logger.info(f"Feature ranking saved to: {out}")

    return ranking_df
