"""Temporal evaluation protocol: sample eligibility by target, horizon, coverage rule and fold.

Counts only; no model is fitted and no Test metric is computed. Each (origin t,
horizon h) pair is assigned to a split by its target date t+h. A pair is usable
when the target y(t+h) and the first lag y(t-1) are valid under the coverage rule.
"""

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src.config import MASTER_DATASET_PATH, METRICS_DIR
from src.utils.helpers import setup_logger

logger = setup_logger("temporal_protocol")

TARGETS = ("precio_gasoil", "precio_nafta")
HORIZONS = (1, 3, 6, 12)
DEVELOPMENT_END = pd.Timestamp("2023-12-01")
TEST_START = pd.Timestamp("2024-01-01")
VALIDATION_YEARS = (2021, 2022, 2023)
COVERAGE_FRACTIONS = (0.5, 0.8)
MIN_TRAIN_PAIRS = 12
MIN_VALIDATION_PAIRS = 6
MIN_VALID_FOLDS = 2


def _valid_series_by_rule(master: pd.DataFrame, target: str) -> Dict[str, pd.Series]:
    """Boolean validity of each month under every coverage rule."""
    has_price = master[target].notna()
    stations = master[f"{target}_stations_observed"]
    rules = {"sin_filtro": has_price}

    legacy = master[f"{target}_below_coverage_threshold"].fillna(True).astype(bool)
    rules["flag_legacy"] = has_price & ~legacy

    # The threshold uses only months up to the end of development data.
    reference = stations[has_price & (master.index <= DEVELOPMENT_END)]
    median = float(reference.median())
    for fraction in COVERAGE_FRACTIONS:
        rules[f"mediana_{int(fraction * 100)}pct"] = has_price & (
            stations >= fraction * median
        )
    return rules


def _eligible_pairs(valid: pd.Series, horizon: int) -> pd.Series:
    """Target dates of usable (origin, horizon) pairs, indexed by origin."""
    target_valid = valid.shift(-horizon, fill_value=False)
    lag_valid = valid.shift(1, fill_value=False)
    origins = valid.index[target_valid & lag_valid]
    return pd.Series(origins + pd.DateOffset(months=horizon), index=origins)


def _row(target, horizon, rule, fold, train_dates, eval_dates, role) -> dict:
    return {
        "target": target,
        "horizon": horizon,
        "coverage_rule": rule,
        "fold": fold,
        "eval_role": role,
        "n_train_pairs": len(train_dates),
        "n_eval_pairs": len(eval_dates),
        "train_first_target_date": train_dates.min() if len(train_dates) else pd.NaT,
        "train_last_target_date": train_dates.max() if len(train_dates) else pd.NaT,
        "eval_first_target_date": eval_dates.min() if len(eval_dates) else pd.NaT,
        "eval_last_target_date": eval_dates.max() if len(eval_dates) else pd.NaT,
    }


def build_protocol_tables(master: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per-fold eligibility, per target/horizon/rule summary)."""
    master = master.sort_index()
    rows: List[dict] = []
    for target in TARGETS:
        for rule, valid in _valid_series_by_rule(master, target).items():
            for horizon in HORIZONS:
                dates = _eligible_pairs(valid, horizon)
                for year in VALIDATION_YEARS:
                    start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year, 12, 1)
                    rows.append(
                        _row(
                            target, horizon, rule, str(year),
                            dates[dates < start], dates[(dates >= start) & (dates <= end)],
                            "validacion",
                        )
                    )
                development = dates[dates <= DEVELOPMENT_END]
                rows.append(
                    _row(
                        target, horizon, rule, "test",
                        development, dates[dates >= TEST_START], "test_solo_conteo",
                    )
                )
    folds = pd.DataFrame(rows)
    folds["fold_ok"] = (folds["eval_role"] == "validacion") & (
        folds["n_train_pairs"] >= MIN_TRAIN_PAIRS
    ) & (folds["n_eval_pairs"] >= MIN_VALIDATION_PAIRS)

    keys = ["target", "horizon", "coverage_rule"]
    validation = folds[folds["eval_role"] == "validacion"]
    summary = validation.groupby(keys).agg(
        valid_folds=("fold_ok", "sum"),
        total_validation_pairs=("n_eval_pairs", "sum"),
    ).reset_index()
    test = folds[folds["eval_role"] == "test_solo_conteo"][
        keys + ["n_train_pairs", "n_eval_pairs"]
    ].rename(columns={"n_train_pairs": "n_development_pairs", "n_eval_pairs": "n_test_pairs"})
    summary = summary.merge(test, on=keys)
    summary["status"] = summary["valid_folds"].map(
        lambda n: "apto" if n >= MIN_VALID_FOLDS else "insuficiente"
    )
    return folds, summary


def run_temporal_protocol(
    master_path: Optional[Path] = None, output_dir: Optional[Path] = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    master = pd.read_csv(master_path or MASTER_DATASET_PATH, index_col=0, parse_dates=True)
    folds, summary = build_protocol_tables(master)
    out = output_dir or METRICS_DIR
    out.mkdir(parents=True, exist_ok=True)
    folds.to_csv(out / "temporal_protocol_folds.csv", index=False)
    summary.to_csv(out / "temporal_protocol_summary.csv", index=False)
    logger.info(f"Protocol tables written to {out} (master through {master.index.max():%Y-%m}).")
    return folds, summary


if __name__ == "__main__":
    run_temporal_protocol()
