"""Machine Learning model training and serialization pipeline.

Implements temporal split, XGBoost / LightGBM training, and model export.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# Optional imports for gradient boosting
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

from src.config import (
    MASTER_DATASET_PATH,
    MODELS_DIR,
    METRICS_DIR,
    TARGETS,
    PRICE_TARGETS,
    FORECAST_HORIZONS,
    SPLITS,
    RANDOM_SEED,
)
from src.features.forecasting import prepare_features_and_targets
from src.models.evaluate import compute_all_metrics
from src.utils.helpers import setup_logger

logger = setup_logger("train_models")


def temporal_split(
    X: pd.DataFrame,
    y: pd.Series,
    train_end: str = "2020-12-31",
    val_end: str = "2023-12-31",
    horizon: int = 0,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Split chronologically by target date, accounting for the forecast horizon."""
    target_dates = X.index + pd.DateOffset(months=horizon)
    train_mask = target_dates <= pd.Timestamp(train_end)
    val_mask = (target_dates > pd.Timestamp(train_end)) & (
        target_dates <= pd.Timestamp(val_end)
    )
    test_mask = target_dates > pd.Timestamp(val_end)

    X_train = X.loc[train_mask]
    y_train = y.loc[X_train.index]
    X_val = X.loc[val_mask]
    y_val = y.loc[X_val.index]
    X_test = X.loc[test_mask]
    y_test = y.loc[X_test.index]

    logger.info(f"Split sizes - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    return X_train, y_train, X_val, y_val, X_test, y_test


def build_regressor(model_type: str = "xgboost", **kwargs):
    """Instantiate chosen regression model with default or provided hyperparameters."""
    if model_type == "xgboost" and HAS_XGBOOST:
        params = {
            "n_estimators": kwargs.get("n_estimators", 300),
            "max_depth": kwargs.get("max_depth", 4),
            "learning_rate": kwargs.get("learning_rate", 0.05),
            "subsample": kwargs.get("subsample", 0.8),
            "colsample_bytree": kwargs.get("colsample_bytree", 0.8),
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
        }
        return xgb.XGBRegressor(**params)

    if model_type == "lightgbm" and HAS_LIGHTGBM:
        params = {
            "n_estimators": kwargs.get("n_estimators", 300),
            "max_depth": kwargs.get("max_depth", 4),
            "learning_rate": kwargs.get("learning_rate", 0.05),
            "subsample": kwargs.get("subsample", 0.8),
            "min_child_samples": kwargs.get("min_child_samples", 10),
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
            "verbose": -1,
        }
        return lgb.LGBMRegressor(**params)

    if model_type not in ("random_forest",):
        logger.info(f"Model '{model_type}' unavailable; using RandomForestRegressor.")
    return RandomForestRegressor(
        n_estimators=150,
        max_depth=6,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )


def train_single_target(
    df: pd.DataFrame,
    target: str,
    horizon: int = 1,
    model_type: str = "xgboost",
) -> Dict[str, any]:
    """Train and evaluate a forecasting model for a single target variable and horizon."""
    logger.info(f"--- Training model for target: {target} | horizon: {horizon}m [{model_type}] ---")
    X, y = prepare_features_and_targets(df, target, horizon=horizon)

    X_train, y_train, X_val, y_val, X_test, y_test = temporal_split(
        X, y,
        train_end=SPLITS["train_end"],
        val_end=SPLITS["val_end"],
        horizon=horizon,
    )

    # Train model on Train set
    model = build_regressor(model_type)
    model.fit(X_train, y_train)

    # Validation evaluation
    val_pred = model.predict(X_val)
    val_metrics = compute_all_metrics(y_val.values, val_pred)

    # Re-train or evaluate on Test set
    test_pred = model.predict(X_test)
    test_metrics = compute_all_metrics(y_test.values, test_pred)

    logger.info(
        f"Target '{target}' h={horizon} Test SMAPE: {test_metrics['SMAPE']:.2f}% | MAE: {test_metrics['MAE']:.2f}"
    )

    # Save model
    model_path = MODELS_DIR / f"modelo_{target}_h{horizon}.joblib"
    joblib.dump(
        {"model": model, "feature_names": list(X.columns), "target": target, "horizon": horizon},
        model_path,
    )
    logger.info(f"Saved model artifact to: {model_path}")

    return {
        "target": target,
        "horizon": horizon,
        "model_type": model_type,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "model_path": str(model_path),
        "test_predictions": pd.DataFrame({
            "actual": y_test,
            "predicted": test_pred,
        }, index=y_test.index),
    }


def train_all_targets(
    dataset_path: Optional[Path] = None,
    model_type: str = "xgboost",
    targets: Optional[List[str]] = None,
    horizons: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Train models for the price (primary) and demand (secondary) targets across horizons."""
    path = dataset_path or MASTER_DATASET_PATH
    if not path.exists():
        raise FileNotFoundError(f"Master dataset not found at {path}. Build it first.")

    df = pd.read_csv(path, index_col=0, parse_dates=True)
    target_list = targets if targets is not None else PRICE_TARGETS + TARGETS
    horizon_list = horizons if horizons is not None else FORECAST_HORIZONS
    results = []

    for target in target_list:
        if target not in df.columns:
            continue
        target_type = "price" if target in PRICE_TARGETS else "demand"
        for horizon in horizon_list:
            res = train_single_target(df, target, horizon=horizon, model_type=model_type)
            results.append({
                "target": target,
                "target_type": target_type,
                "horizon": horizon,
                "model": model_type,
                "val_MAE": res["val_metrics"]["MAE"],
                "val_SMAPE": res["val_metrics"]["SMAPE"],
                "test_MAE": res["test_metrics"]["MAE"],
                "test_RMSE": res["test_metrics"]["RMSE"],
                "test_MAPE": res["test_metrics"]["MAPE"],
                "test_SMAPE": res["test_metrics"]["SMAPE"],
            })

    summary_df = pd.DataFrame(results)
    summary_path = METRICS_DIR / "model_performance_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info(f"Performance summary saved to: {summary_path}")
    return summary_df


class DeltaRegressor:
    """Wraps a regressor so it learns the change versus the last known value.

    Trees cannot extrapolate trending levels, so the base model fits
    ``y_{t+h} - anchor`` and predictions are rebuilt as ``anchor + delta``. The anchor
    is the target's own lag-1 feature, available at the forecast origin.
    """

    def __init__(self, estimator, anchor_col: str):
        self.estimator_ = estimator
        self.anchor_col = anchor_col

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.estimator_.fit(X, y - X[self.anchor_col])
        return self

    def predict(self, X: pd.DataFrame):
        return self.estimator_.predict(X) + X[self.anchor_col].to_numpy()


def build_candidate(name: str, target: str):
    """Build a candidate by name; a ``_delta`` suffix wraps it in :class:`DeltaRegressor`."""
    if name.endswith("_delta"):
        return DeltaRegressor(build_regressor(name[: -len("_delta")]), f"{target}_lag_1")
    return build_regressor(name)


def select_and_train(
    df: pd.DataFrame,
    target: str,
    horizon: int = 1,
    model_types: Optional[List[str]] = None,
    save: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, any]]:
    """Choose the best model on validation, refit on Train+Val and score once on Test.

    The Test split is never used to pick the model: candidates are fitted on Train and
    ranked by validation SMAPE; only the winner is refitted on Train+Val and evaluated
    on Test. Returns (candidate comparison table, winner result dictionary).
    """
    candidates = model_types or [
        "xgboost", "lightgbm", "random_forest",
        "xgboost_delta", "lightgbm_delta", "random_forest_delta",
    ]
    X, y = prepare_features_and_targets(df, target, horizon=horizon)
    X_train, y_train, X_val, y_val, X_test, y_test = temporal_split(
        X,
        y,
        train_end=SPLITS["train_end"],
        val_end=SPLITS["val_end"],
        horizon=horizon,
    )

    rows = []
    for name in candidates:
        model = build_candidate(name, target)
        model.fit(X_train, y_train)
        metrics = compute_all_metrics(y_val.values, model.predict(X_val))
        rows.append({"target": target, "horizon": horizon, "model": name,
                     **{f"val_{k}": v for k, v in metrics.items()}})
    comparison = pd.DataFrame(rows).sort_values("val_SMAPE").reset_index(drop=True)
    comparison["selected"] = comparison.index == 0
    best = comparison.loc[0, "model"]

    X_fit = pd.concat([X_train, X_val])
    y_fit = pd.concat([y_train, y_val])
    final_model = build_candidate(best, target)
    final_model.fit(X_fit, y_fit)
    test_pred = final_model.predict(X_test)
    test_metrics = compute_all_metrics(y_test.values, test_pred)

    model_path = MODELS_DIR / f"modelo_{target}_h{horizon}.joblib"
    if save:
        joblib.dump(
            {"model": final_model, "feature_names": list(X.columns), "target": target,
            "horizon": horizon, "model_type": best},
            model_path,
        )
    result = {
        "target": target,
        "horizon": horizon,
        "model_type": best,
        "test_metrics": test_metrics,
        "train_observations": len(X_train),
        "validation_observations": len(X_val),
        "test_observations": len(X_test),
        "model_path": str(model_path),
        "X_test": X_test,
        "test_predictions": pd.DataFrame(
            {"actual": y_test, "predicted": test_pred}, index=y_test.index
        ),
    }
    return comparison, result


if __name__ == "__main__":
    try:
        train_all_targets()
    except FileNotFoundError as err:
        logger.warning(f"Training paused: {err}")
