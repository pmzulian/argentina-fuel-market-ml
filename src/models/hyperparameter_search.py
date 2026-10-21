"""Hyperparameter search with temporal validation (Validation folds only).

Pre-registered design, fixed before any result was seen:
- Scope: `flag_legacy`, horizons 1 and 3 (the cells marked `apto`), both price targets.
- Small, complexity-limited grids per model; two target formulations (relative change
  and absolute change versus the last known price); two feature sets (`propio` and
  `propio+otro_combustible+calendario`).
- Valid folds are the expanding-window folds flagged `fold_ok` by `temporal_protocol`.
- Pooled validation MAE across valid folds ranks configurations. Because the same folds
  rank and report, the pooled figure is optimistic; a walk-forward check selects with
  the first valid fold and scores the next one.
- Complexity rule: a tree model replaces the best linear model only if its pooled MAE is
  below 90% of the linear one and it beats it in every valid fold.
The Test period is never read.
"""

from itertools import product
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MASTER_DATASET_PATH, METRICS_DIR, RANDOM_SEED
from src.features.forecasting import prepare_features_and_targets
from src.features.regression_features import build_block_features, columns_for_set
from src.models.evaluate import compute_all_metrics
from src.models.temporal_protocol import (
    TARGETS,
    VALIDATION_YEARS,
    _valid_series_by_rule,
    build_protocol_tables,
)
from src.utils.helpers import setup_logger

logger = setup_logger("hyperparameter_search")

RULE = "flag_legacy"
SEARCH_HORIZONS = (1, 3)
FORMULATIONS = ("cambio_relativo", "cambio_absoluto")
FEATURE_SETS = {
    "propio": ("propio",),
    "propio+otro+calendario": ("propio", "otro_combustible", "calendario"),
}
COMPLEXITY_IMPROVEMENT = 0.9
LINEAR_MODELS = ("Ridge", "ElasticNet")


def _grids() -> Dict[str, List[dict]]:
    def expand(**space):
        keys = list(space)
        return [dict(zip(keys, values)) for values in product(*space.values())]

    return {
        "Ridge": expand(alpha=[0.1, 1.0, 10.0, 100.0, 1000.0]),
        "ElasticNet": expand(alpha=[0.05, 0.2, 0.5, 1.0], l1_ratio=[0.2, 0.5, 0.8]),
        "RandomForest": expand(max_depth=[2, 3, 4], min_samples_leaf=[3, 5, 8]),
        "XGBoost": expand(max_depth=[1, 2, 3], learning_rate=[0.03, 0.08], n_estimators=[100, 250]),
    }


def _make_model(name: str, params: dict):
    imputer = SimpleImputer(strategy="median")
    if name == "Ridge":
        return make_pipeline(imputer, StandardScaler(), Ridge(**params))
    if name == "ElasticNet":
        return make_pipeline(imputer, StandardScaler(), ElasticNet(max_iter=20000, **params))
    if name == "RandomForest":
        return make_pipeline(
            imputer,
            RandomForestRegressor(
                n_estimators=150, random_state=RANDOM_SEED, n_jobs=1, **params
            ),
        )
    from xgboost import XGBRegressor

    return XGBRegressor(
        subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_SEED, n_jobs=1, **params
    )


def _prepare(master: pd.DataFrame, target: str, horizon: int):
    frame = master.copy()
    masked = {}
    for price in TARGETS:
        valid = _valid_series_by_rule(master, price)[RULE]
        frame[f"{price}_below_coverage_threshold"] = ~valid
        masked[price] = master[price].where(valid)
    X, y = prepare_features_and_targets(frame, target, horizon=horizon)
    last_price = X[f"{target}_lag_1"]
    blocks = {
        name: block.reindex(X.index)
        for name, block in build_block_features(masked, master, target, horizon).items()
    }
    return blocks, y, last_price, X.index + pd.DateOffset(months=horizon)


def build_hyperparameter_search(master: pd.DataFrame):
    """Return (per-fold results, pooled ranking, walk-forward check, final selection)."""
    master = master.sort_index()
    folds, protocol = build_protocol_tables(master)
    fold_ok = folds.set_index(["target", "horizon", "coverage_rule", "fold"])["fold_ok"]
    grids = _grids()

    records = []
    for target in TARGETS:
        for horizon in SEARCH_HORIZONS:
            blocks, y, last_price, target_dates = _prepare(master, target, horizon)
            valid_years = [
                year for year in VALIDATION_YEARS
                if fold_ok[(target, horizon, RULE, str(year))]
            ]
            for set_name, block_names in FEATURE_SETS.items():
                features = pd.concat([blocks[name] for name in block_names], axis=1)
                for formulation in FORMULATIONS:
                    y_fit = (y / last_price - 1.0) if formulation == "cambio_relativo" else (y - last_price)
                    for year in valid_years:
                        train = target_dates < pd.Timestamp(year, 1, 1)
                        evaluate = target_dates.year == year
                        persistence = compute_all_metrics(
                            y[evaluate].to_numpy(), last_price[evaluate].to_numpy()
                        )["MAE"]
                        for name, grid in grids.items():
                            for config_id, params in enumerate(grid):
                                model = TransformedTargetRegressor(
                                    regressor=_make_model(name, params),
                                    transformer=StandardScaler(),
                                )
                                model.fit(features[train], y_fit[train])

                                def to_price(raw, mask):
                                    if formulation == "cambio_relativo":
                                        return last_price[mask] * (1.0 + raw)
                                    return last_price[mask] + raw

                                pred = to_price(model.predict(features[evaluate]), evaluate)
                                fit_pred = to_price(model.predict(features[train]), train)
                                records.append(
                                    {
                                        "target": target,
                                        "horizon": horizon,
                                        "formulation": formulation,
                                        "feature_set": set_name,
                                        "model": name,
                                        "config_id": config_id,
                                        "params": str(params),
                                        "fold": str(year),
                                        "n_train_pairs": int(train.sum()),
                                        "n_eval_pairs": int(evaluate.sum()),
                                        "train_MAE": compute_all_metrics(
                                            y[train].to_numpy(), fit_pred.to_numpy()
                                        )["MAE"],
                                        "persistence_MAE": persistence,
                                        **compute_all_metrics(
                                            y[evaluate].to_numpy(), pred.to_numpy()
                                        ),
                                    }
                                )
    per_fold = pd.DataFrame(records)

    keys = ["target", "horizon", "formulation", "feature_set", "model", "config_id", "params"]
    per_fold["abs_sum"] = per_fold["MAE"] * per_fold["n_eval_pairs"]
    per_fold["persistence_sum"] = per_fold["persistence_MAE"] * per_fold["n_eval_pairs"]
    per_fold["beats_persistence"] = per_fold["MAE"] < per_fold["persistence_MAE"]
    pooled = per_fold.groupby(keys).agg(
        valid_folds=("fold", "nunique"),
        folds_beating_persistence=("beats_persistence", "sum"),
        n_eval_pairs=("n_eval_pairs", "sum"),
        abs_sum=("abs_sum", "sum"),
        persistence_sum=("persistence_sum", "sum"),
        fold_MAE_std=("MAE", "std"),
        mean_train_MAE=("train_MAE", "mean"),
    ).reset_index()
    pooled["pooled_MAE"] = pooled["abs_sum"] / pooled["n_eval_pairs"]
    pooled["persistence_MAE"] = pooled["persistence_sum"] / pooled["n_eval_pairs"]
    pooled["mae_vs_persistence"] = pooled["pooled_MAE"] / pooled["persistence_MAE"]
    pooled = pooled.drop(columns=["abs_sum", "persistence_sum"])
    pooled["n_configs_tried"] = pooled.groupby(
        ["target", "horizon", "formulation", "feature_set", "model"]
    )["config_id"].transform("count")

    group = ["target", "horizon", "formulation", "feature_set", "model"]
    best_per_model = pooled.sort_values("pooled_MAE").groupby(group).head(1)

    # Walk-forward check: select on the first valid fold, score on the next ones.
    walk_rows = []
    for key, sub in per_fold.groupby(group):
        years = sorted(sub.fold.unique())
        if len(years) < 2:
            continue
        first = sub[sub.fold == years[0]].sort_values("MAE").iloc[0]
        later = sub[(sub.config_id == first.config_id) & (sub.fold != years[0])]
        walk_rows.append(
            {
                **dict(zip(group, key)),
                "selected_config": first.params,
                "selection_fold": years[0],
                "score_folds": ",".join(later.fold),
                "walk_forward_MAE": float(later.MAE.mean()),
                "persistence_MAE_scored": float(later.persistence_MAE.mean()),
            }
        )
    walk = pd.DataFrame(walk_rows)
    walk["walk_forward_vs_persistence"] = walk["walk_forward_MAE"] / walk["persistence_MAE_scored"]
    walk = walk.merge(
        best_per_model[group + ["pooled_MAE", "persistence_MAE"]],
        on=group,
    )

    selection = _select_per_cell(best_per_model, per_fold)
    return per_fold.drop(columns=["abs_sum", "persistence_sum", "beats_persistence"]), pooled, walk, selection


def _select_per_cell(best_per_model: pd.DataFrame, per_fold: pd.DataFrame) -> pd.DataFrame:
    """Best linear candidate per cell; a tree replaces it only under the complexity rule."""
    rows = []
    for (target, horizon), cell in best_per_model.groupby(["target", "horizon"]):
        linear = cell[cell.model.isin(LINEAR_MODELS)].sort_values("pooled_MAE").iloc[0]
        chosen, reason = linear, "mejor lineal"
        for _, tree in cell[~cell.model.isin(LINEAR_MODELS)].sort_values("pooled_MAE").iterrows():
            if tree.pooled_MAE >= COMPLEXITY_IMPROVEMENT * linear.pooled_MAE:
                continue

            def fold_mae(row):
                mask = (
                    (per_fold.target == target) & (per_fold.horizon == horizon)
                    & (per_fold.formulation == row.formulation)
                    & (per_fold.feature_set == row.feature_set)
                    & (per_fold.model == row.model) & (per_fold.config_id == row.config_id)
                )
                return per_fold[mask].set_index("fold")["MAE"]

            if (fold_mae(tree) < fold_mae(linear)).all():
                chosen, reason = tree, "arbol justificado (>=10 % mejor y gana en todos los folds)"
                break
        rows.append({**chosen.to_dict(), "selection_reason": reason})
    return pd.DataFrame(rows)


def run_hyperparameter_search(
    master_path: Optional[Path] = None, output_dir: Optional[Path] = None
):
    master = pd.read_csv(master_path or MASTER_DATASET_PATH, index_col=0, parse_dates=True)
    per_fold, pooled, walk, selection = build_hyperparameter_search(master)
    out = output_dir or METRICS_DIR
    out.mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(out / "hyperparameter_search_folds.csv", index=False)
    pooled.to_csv(out / "hyperparameter_search_summary.csv", index=False)
    walk.to_csv(out / "hyperparameter_search_walk_forward.csv", index=False)
    selection.to_csv(out / "hyperparameter_search_selected.csv", index=False)
    logger.info(f"Hyperparameter search tables written to {out}.")
    return per_fold, pooled, walk, selection


if __name__ == "__main__":
    run_hyperparameter_search()
