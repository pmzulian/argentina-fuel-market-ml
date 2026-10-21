"""Validation-only baseline benchmark over the temporal protocol folds.

Baselines are evaluated on the same (origin, horizon) pairs and fold blocks defined in
`temporal_protocol`; the common-sample rule keeps only pairs where every baseline has a
forecast. The Test period is never read. The reference baseline per
target/horizon/coverage rule is chosen by pooled validation MAE over valid folds.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config import MASTER_DATASET_PATH, METRICS_DIR
from src.models.baseline import NaivePersistence, RollingMeanBaseline
from src.models.evaluate import compute_all_metrics
from src.models.temporal_protocol import (
    HORIZONS,
    TARGETS,
    VALIDATION_YEARS,
    _eligible_pairs,
    _valid_series_by_rule,
    build_protocol_tables,
)
from src.utils.helpers import setup_logger

logger = setup_logger("baseline_validation")

RULES = ("flag_legacy", "sin_filtro")
COMMON_BASELINES = ("Persistence", "Rolling_3M", "Rolling_12M")


def _baseline_forecasts(series: pd.Series, horizon: int) -> pd.DataFrame:
    seasonal_lag = 12 * int(np.ceil((horizon + 1) / 12)) - horizon
    return pd.DataFrame(
        {
            "Persistence": NaivePersistence(1).predict(series),
            "Seasonal": NaivePersistence(seasonal_lag).predict(series),
            "Rolling_3M": RollingMeanBaseline(3).predict(series),
            "Rolling_12M": RollingMeanBaseline(12).predict(series),
        }
    )


def build_baseline_validation(master: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per-fold metrics, pooled summary with the reference baseline)."""
    master = master.sort_index()
    folds, protocol = build_protocol_tables(master)
    fold_ok = folds.set_index(["target", "horizon", "coverage_rule", "fold"])["fold_ok"]

    records = []
    for target in TARGETS:
        rules = _valid_series_by_rule(master, target)
        for rule in RULES:
            valid = rules[rule]
            series = master[target].where(valid)
            for horizon in HORIZONS:
                target_dates = _eligible_pairs(valid, horizon)
                forecasts = _baseline_forecasts(series, horizon).loc[target_dates.index]
                # Seasonal needs a valid value 11-12 months back, so it is scored on its
                # own sample and excluded from the common-sample reference comparison.
                common = forecasts[list(COMMON_BASELINES)].notna().all(axis=1)
                y_true = series.shift(-horizon).loc[target_dates.index]
                for year in VALIDATION_YEARS:
                    in_year = target_dates.dt.year == year
                    for name in forecasts:
                        in_fold = in_year & (
                            common if name in COMMON_BASELINES else forecasts[name].notna()
                        )
                        metrics = compute_all_metrics(
                            y_true[in_fold].to_numpy(), forecasts.loc[in_fold, name].to_numpy()
                        )
                        records.append(
                            {
                                "target": target,
                                "horizon": horizon,
                                "coverage_rule": rule,
                                "fold": str(year),
                                "baseline": name,
                                "sample": "comun" if name in COMMON_BASELINES else "propia",
                                "n_common_pairs": int(in_fold.sum()),
                                "fold_ok": bool(fold_ok[(target, horizon, rule, str(year))]),
                                **metrics,
                            }
                        )
    per_fold = pd.DataFrame(records)

    keys = ["target", "horizon", "coverage_rule", "baseline", "sample"]
    usable = per_fold[per_fold.fold_ok & (per_fold.n_common_pairs > 0)].copy()
    usable["abs_err_sum"] = usable["MAE"] * usable["n_common_pairs"]
    pooled = usable.groupby(keys).agg(
        valid_folds=("fold", "nunique"),
        n_common_pairs=("n_common_pairs", "sum"),
        abs_err_sum=("abs_err_sum", "sum"),
        mean_fold_RMSE=("RMSE", "mean"),
        mean_fold_SMAPE=("SMAPE", "mean"),
    ).reset_index()
    pooled["pooled_MAE"] = pooled["abs_err_sum"] / pooled["n_common_pairs"]
    pooled = pooled.drop(columns="abs_err_sum").merge(
        protocol[["target", "horizon", "coverage_rule", "status"]],
        on=["target", "horizon", "coverage_rule"],
    )
    group = ["target", "horizon", "coverage_rule"]
    common_pooled = pooled["sample"] == "comun"
    best = pooled.loc[common_pooled].groupby(group)["pooled_MAE"].transform("min")
    pooled["reference_candidate"] = (
        common_pooled & (pooled["pooled_MAE"] == best.reindex(pooled.index))
        & (pooled["status"] == "apto")
    )
    return per_fold, pooled


def run_baseline_validation(
    master_path: Optional[Path] = None, output_dir: Optional[Path] = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    master = pd.read_csv(master_path or MASTER_DATASET_PATH, index_col=0, parse_dates=True)
    per_fold, pooled = build_baseline_validation(master)
    out = output_dir or METRICS_DIR
    out.mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(out / "baseline_validation_folds.csv", index=False)
    pooled.to_csv(out / "baseline_validation_summary.csv", index=False)
    logger.info(f"Baseline validation tables written to {out}.")
    return per_fold, pooled


if __name__ == "__main__":
    run_baseline_validation()
