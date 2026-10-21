"""Incremental comparison of nested feature sets, evaluated on Validation folds only.

Sample, folds and Persistence reference come from `temporal_protocol` /
`candidate_validation`. The target is the relative change y(t+h)/y(t-1) - 1, rescaled
inside each training window, and the forecast is last_price * (1 + predicted change).
Block order is fixed in `regression_features.NESTED_SETS` before any result is seen.

Pre-registered selection rule: for each target/horizon/coverage rule/model, choose the
simplest nested set whose pooled validation MAE is within 2% of the best set. The
Test period is never read.
"""

from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler

from src.config import MASTER_DATASET_PATH, METRICS_DIR
from src.features.forecasting import prepare_features_and_targets
from src.features.regression_features import (
    NESTED_SETS,
    build_block_features,
    columns_for_set,
)
from src.models.candidate_validation import RULES, build_candidate_models
from src.models.evaluate import compute_all_metrics
from src.models.temporal_protocol import (
    HORIZONS,
    TARGETS,
    VALIDATION_YEARS,
    _valid_series_by_rule,
    build_protocol_tables,
)
from src.utils.helpers import setup_logger

logger = setup_logger("feature_set_comparison")

SELECTION_TOLERANCE = 1.02


def _set_name(blocks) -> str:
    return "+".join(blocks)


def build_feature_set_comparison(
    master: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (per-fold metrics, pooled summary, selected set per model)."""
    master = master.sort_index()
    folds, protocol = build_protocol_tables(master)
    fold_ok = folds.set_index(["target", "horizon", "coverage_rule", "fold"])["fold_ok"]

    records = []
    for target in TARGETS:
        for rule in RULES:
            frame = master.copy()
            masked = {}
            for price in TARGETS:
                valid = _valid_series_by_rule(master, price)[rule]
                frame[f"{price}_below_coverage_threshold"] = ~valid
                masked[price] = master[price].where(valid)
            for horizon in HORIZONS:
                X, y = prepare_features_and_targets(frame, target, horizon=horizon)
                last_price = X[f"{target}_lag_1"]
                y_change = y / last_price - 1.0
                blocks = {
                    name: block.reindex(X.index)
                    for name, block in build_block_features(masked, master, target, horizon).items()
                }
                target_dates = X.index + pd.DateOffset(months=horizon)
                for block_set in NESTED_SETS:
                    columns = columns_for_set(blocks, block_set)
                    features = pd.concat([blocks[name] for name in block_set], axis=1)[columns]
                    for year in VALIDATION_YEARS:
                        train = target_dates < pd.Timestamp(year, 1, 1)
                        evaluate = target_dates.year == year
                        n_train, n_eval = int(train.sum()), int(evaluate.sum())
                        if n_eval == 0 or n_train < 2:
                            continue
                        persistence = compute_all_metrics(
                            y[evaluate].to_numpy(), last_price[evaluate].to_numpy()
                        )
                        for name, model in build_candidate_models().items():
                            wrapped = TransformedTargetRegressor(
                                regressor=model, transformer=StandardScaler()
                            )
                            wrapped.fit(features[train], y_change[train])
                            pred = last_price[evaluate] * (1.0 + wrapped.predict(features[evaluate]))
                            train_pred = last_price[train] * (1.0 + wrapped.predict(features[train]))
                            metrics = compute_all_metrics(y[evaluate].to_numpy(), pred.to_numpy())
                            train_mae = compute_all_metrics(
                                y[train].to_numpy(), train_pred.to_numpy()
                            )["MAE"]
                            records.append(
                                {
                                    "target": target,
                                    "horizon": horizon,
                                    "coverage_rule": rule,
                                    "feature_set": _set_name(block_set),
                                    "n_blocks": len(block_set),
                                    "n_features": len(columns),
                                    "model": name,
                                    "fold": str(year),
                                    "fold_ok": bool(fold_ok[(target, horizon, rule, str(year))]),
                                    "n_train_pairs": n_train,
                                    "n_eval_pairs": n_eval,
                                    "train_MAE": train_mae,
                                    "persistence_MAE": persistence["MAE"],
                                    "beats_persistence": metrics["MAE"] < persistence["MAE"],
                                    **metrics,
                                }
                            )
    per_fold = pd.DataFrame(records)

    usable = per_fold[per_fold.fold_ok].copy()
    usable["abs_err_sum"] = usable["MAE"] * usable["n_eval_pairs"]
    usable["persistence_abs_sum"] = usable["persistence_MAE"] * usable["n_eval_pairs"]
    keys = ["target", "horizon", "coverage_rule", "feature_set", "n_blocks", "n_features", "model"]
    pooled = usable.groupby(keys).agg(
        valid_folds=("fold", "nunique"),
        folds_beating_persistence=("beats_persistence", "sum"),
        n_eval_pairs=("n_eval_pairs", "sum"),
        abs_err_sum=("abs_err_sum", "sum"),
        persistence_abs_sum=("persistence_abs_sum", "sum"),
        mean_fold_SMAPE=("SMAPE", "mean"),
        mean_train_MAE=("train_MAE", "mean"),
    ).reset_index()
    pooled["pooled_MAE"] = pooled["abs_err_sum"] / pooled["n_eval_pairs"]
    pooled["persistence_MAE"] = pooled["persistence_abs_sum"] / pooled["n_eval_pairs"]
    pooled["mae_vs_persistence"] = pooled["pooled_MAE"] / pooled["persistence_MAE"]
    pooled = pooled.drop(columns=["abs_err_sum", "persistence_abs_sum"]).merge(
        protocol[["target", "horizon", "coverage_rule", "status"]],
        on=["target", "horizon", "coverage_rule"],
    )

    group = ["target", "horizon", "coverage_rule", "model"]
    best = pooled.groupby(group)["pooled_MAE"].transform("min")
    within = pooled[(pooled.pooled_MAE <= best * SELECTION_TOLERANCE) & (pooled.status == "apto")]
    selected = (
        within.sort_values(group + ["n_blocks"]).groupby(group).head(1).reset_index(drop=True)
    )
    return per_fold, pooled, selected


def run_feature_set_comparison(
    master_path: Optional[Path] = None, output_dir: Optional[Path] = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    master = pd.read_csv(master_path or MASTER_DATASET_PATH, index_col=0, parse_dates=True)
    per_fold, pooled, selected = build_feature_set_comparison(master)
    out = output_dir or METRICS_DIR
    out.mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(out / "feature_set_comparison_folds.csv", index=False)
    pooled.to_csv(out / "feature_set_comparison_summary.csv", index=False)
    selected.to_csv(out / "feature_set_comparison_selected.csv", index=False)
    logger.info(f"Incremental feature-set comparison tables written to {out}.")
    return per_fold, pooled, selected


if __name__ == "__main__":
    run_feature_set_comparison()
