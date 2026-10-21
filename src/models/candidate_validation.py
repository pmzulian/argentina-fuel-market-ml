"""Validation-only comparison of candidate regressors over the temporal protocol folds.

Fixed, conservative hyperparameters (no search; tuning belongs to the next stage).
Every model and Persistence are scored on the same (origin, horizon) pairs and fold
blocks defined in `temporal_protocol`. The Test period is never read. Each model is
fitted on pairs whose target date precedes the validated year, with imputation and
scaling fitted inside the training window only.

Two formulations share the protocol: `nivel` predicts y(t+h); `delta` predicts
y(t+h) - y(t-1) and adds the last known price back.
"""

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MASTER_DATASET_PATH, METRICS_DIR, RANDOM_SEED
from src.features.forecasting import prepare_features_and_targets
from src.models.evaluate import compute_all_metrics
from src.models.temporal_protocol import (
    HORIZONS,
    TARGETS,
    VALIDATION_YEARS,
    _valid_series_by_rule,
    build_protocol_tables,
)
from src.utils.helpers import setup_logger

logger = setup_logger("candidate_validation")

RULES = ("flag_legacy", "sin_filtro")
FORMULATIONS = ("nivel", "delta")


def build_candidate_models() -> Dict[str, object]:
    from xgboost import XGBRegressor

    def linear(estimator):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)

    return {
        "Ridge": linear(Ridge(alpha=10.0)),
        "ElasticNet": linear(ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=20000)),
        "RandomForest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(
                n_estimators=200, max_depth=4, min_samples_leaf=3,
                random_state=RANDOM_SEED, n_jobs=1,
            ),
        ),
        "XGBoost": XGBRegressor(
            n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, random_state=RANDOM_SEED, n_jobs=1,
        ),
    }


def build_candidate_validation(
    master: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per-fold metrics, pooled summary vs Persistence)."""
    master = master.sort_index()
    folds, protocol = build_protocol_tables(master)
    fold_ok = folds.set_index(["target", "horizon", "coverage_rule", "fold"])["fold_ok"]

    records = []
    for target in TARGETS:
        for rule in RULES:
            for horizon in HORIZONS:
                frame = master.copy()
                for price in TARGETS:
                    frame[f"{price}_below_coverage_threshold"] = ~_valid_series_by_rule(
                        master, price
                    )[rule]
                X, y = prepare_features_and_targets(frame, target, horizon=horizon)
                last_price = X[f"{target}_lag_1"]
                target_dates = X.index + pd.DateOffset(months=horizon)
                for formulation in FORMULATIONS:
                    y_fit = y - last_price if formulation == "delta" else y
                    for year in VALIDATION_YEARS:
                        train = target_dates < pd.Timestamp(year, 1, 1)
                        evaluate = target_dates.year == year
                        n_train, n_eval = int(train.sum()), int(evaluate.sum())
                        ok = bool(fold_ok[(target, horizon, rule, str(year))])
                        if n_eval == 0 or n_train < 2:
                            continue
                        persistence = compute_all_metrics(
                            y[evaluate].to_numpy(), last_price[evaluate].to_numpy()
                        )
                        for name, model in build_candidate_models().items():
                            model.fit(X[train], y_fit[train])
                            offset_eval = last_price[evaluate] if formulation == "delta" else 0.0
                            offset_train = last_price[train] if formulation == "delta" else 0.0
                            pred = model.predict(X[evaluate]) + offset_eval
                            train_pred = model.predict(X[train]) + offset_train
                            metrics = compute_all_metrics(y[evaluate].to_numpy(), pred)
                            train_mae = compute_all_metrics(y[train].to_numpy(), train_pred)["MAE"]
                            records.append(
                                {
                                    "target": target,
                                    "horizon": horizon,
                                    "coverage_rule": rule,
                                    "formulation": formulation,
                                    "model": name,
                                    "fold": str(year),
                                    "fold_ok": ok,
                                    "n_train_pairs": n_train,
                                    "n_eval_pairs": n_eval,
                                    "train_MAE": train_mae,
                                    "persistence_MAE": persistence["MAE"],
                                    **metrics,
                                }
                            )
    per_fold = pd.DataFrame(records)

    usable = per_fold[per_fold.fold_ok].copy()
    usable["abs_err_sum"] = usable["MAE"] * usable["n_eval_pairs"]
    usable["persistence_abs_sum"] = usable["persistence_MAE"] * usable["n_eval_pairs"]
    keys = ["target", "horizon", "coverage_rule", "formulation", "model"]
    pooled = usable.groupby(keys).agg(
        valid_folds=("fold", "nunique"),
        n_eval_pairs=("n_eval_pairs", "sum"),
        abs_err_sum=("abs_err_sum", "sum"),
        persistence_abs_sum=("persistence_abs_sum", "sum"),
        mean_fold_RMSE=("RMSE", "mean"),
        mean_fold_SMAPE=("SMAPE", "mean"),
        mean_train_MAE=("train_MAE", "mean"),
    ).reset_index()
    pooled["pooled_MAE"] = pooled["abs_err_sum"] / pooled["n_eval_pairs"]
    pooled["persistence_MAE"] = pooled["persistence_abs_sum"] / pooled["n_eval_pairs"]
    pooled["mae_vs_persistence"] = pooled["pooled_MAE"] / pooled["persistence_MAE"]
    pooled["validation_train_gap"] = pooled["pooled_MAE"] - pooled["mean_train_MAE"]
    pooled = pooled.drop(columns=["abs_err_sum", "persistence_abs_sum"]).merge(
        protocol[["target", "horizon", "coverage_rule", "status"]],
        on=["target", "horizon", "coverage_rule"],
    )
    return per_fold, pooled


def run_candidate_validation(
    master_path: Optional[Path] = None, output_dir: Optional[Path] = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    master = pd.read_csv(master_path or MASTER_DATASET_PATH, index_col=0, parse_dates=True)
    per_fold, pooled = build_candidate_validation(master)
    out = output_dir or METRICS_DIR
    out.mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(out / "candidate_validation_folds.csv", index=False)
    pooled.to_csv(out / "candidate_validation_summary.csv", index=False)
    logger.info(f"Candidate validation tables written to {out}.")
    return per_fold, pooled


if __name__ == "__main__":
    run_candidate_validation()
