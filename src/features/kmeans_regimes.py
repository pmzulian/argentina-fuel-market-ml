"""Prepare leakage-safe monthly feature matrices for exploratory K-Means work."""

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.config import MASTER_DATASET_PATH, PROCESSED_DATA_DIR, SPLITS

FEATURE_COLUMNS = (
    "venta_gasoil_yoy",
    "venta_nafta_yoy",
    "petroleo_brent_internacional_mom",
)
SOURCE_COLUMNS = (
    "venta_gasoil",
    "venta_nafta",
    "petroleo_brent_internacional",
)
TRAIN_END = pd.Timestamp(SPLITS["train_end"])
VALIDATION_START = pd.Timestamp(SPLITS["val_start"])
VALIDATION_END = pd.Timestamp(SPLITS["val_end"])
DEVELOPMENT_END = VALIDATION_END
MIN_TRAIN_COVERAGE = 0.80
MIN_COMPLETE_TRAIN_MONTHS = 60


def build_regime_feature_matrix(master: pd.DataFrame) -> pd.DataFrame:
    """Build monthly changes through the end of validation, preserving gaps."""
    if not isinstance(master.index, pd.DatetimeIndex):
        raise TypeError("master must have a DatetimeIndex.")
    if master.index.has_duplicates:
        raise ValueError("master contains duplicate monthly dates.")
    if not master.index.equals(master.index.to_period("M").to_timestamp()):
        raise ValueError("master dates must be at the start of each month.")

    missing_columns = set(SOURCE_COLUMNS).difference(master.columns)
    if missing_columns:
        raise ValueError(f"master is missing required columns: {sorted(missing_columns)}")

    development = master.loc[master.index <= DEVELOPMENT_END, SOURCE_COLUMNS].sort_index()
    if development.empty:
        raise ValueError("master has no observations within the development period.")

    monthly_index = pd.date_range(development.index.min(), development.index.max(), freq="MS")
    development = development.reindex(monthly_index).apply(pd.to_numeric, errors="raise")
    matrix = pd.DataFrame(index=monthly_index)

    for source, feature, lag in (
        ("venta_gasoil", "venta_gasoil_yoy", 12),
        ("venta_nafta", "venta_nafta_yoy", 12),
        ("petroleo_brent_internacional", "petroleo_brent_internacional_mom", 1),
    ):
        current = development[source]
        previous = current.shift(lag)
        valid = (
            np.isfinite(current)
            & np.isfinite(previous)
            & (current > 0)
            & (previous > 0)
        )
        matrix[feature] = (current / previous - 1.0).where(valid)

    return matrix


def _max_missing_run(values: pd.Series) -> int:
    missing = values.isna().to_numpy()
    if not missing.any():
        return 0
    groups = (~missing).cumsum()
    return int(pd.Series(missing).groupby(groups).sum().max())


def _coverage_table(matrix: pd.DataFrame) -> pd.DataFrame:
    rows = []
    periods = {
        "train": matrix.loc[matrix.index <= TRAIN_END],
        "validacion": matrix.loc[
            (matrix.index >= VALIDATION_START) & (matrix.index <= VALIDATION_END)
        ],
    }
    for split, period in periods.items():
        for feature in FEATURE_COLUMNS:
            values = period[feature]
            observed = values.dropna()
            rows.append(
                {
                    "split": split,
                    "feature": feature,
                    "n_periods": len(values),
                    "n_observed": len(observed),
                    "coverage": len(observed) / len(values) if len(values) else np.nan,
                    "n_missing": int(values.isna().sum()),
                    "max_missing_run": _max_missing_run(values),
                    "first_observed": observed.index.min() if len(observed) else pd.NaT,
                    "last_observed": observed.index.max() if len(observed) else pd.NaT,
                }
            )
    return pd.DataFrame(rows)


def _annual_coverage(matrix: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, period in matrix.groupby(matrix.index.year):
        complete = period.loc[:, list(FEATURE_COLUMNS)].notna().all(axis=1)
        row = {
            "year": int(year),
            "split": "train" if year <= TRAIN_END.year else "validacion",
            "n_calendar_months": len(period),
            "n_complete_months": int(complete.sum()),
            "complete_coverage": float(complete.mean()),
        }
        for feature in FEATURE_COLUMNS:
            row[f"n_{feature}"] = int(period[feature].notna().sum())
        rows.append(row)
    return pd.DataFrame(rows)


def _scaler_outputs(
    train: pd.DataFrame, validation: pd.DataFrame
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    scaled = {}
    parameter_rows = []
    for name, scaler in (
        ("standard", StandardScaler()),
        ("robust", RobustScaler()),
    ):
        scaler.fit(train.loc[:, list(FEATURE_COLUMNS)])
        for split, data in (("train", train), ("validacion", validation)):
            values = scaler.transform(data.loc[:, list(FEATURE_COLUMNS)])
            scaled[name, split] = pd.DataFrame(
                values, index=data.index, columns=FEATURE_COLUMNS
            )

        centers = scaler.mean_ if name == "standard" else scaler.center_
        scales = scaler.scale_
        for feature, center, scale in zip(FEATURE_COLUMNS, centers, scales):
            parameter_rows.append(
                {
                    "scaler": name,
                    "feature": feature,
                    "center_train": float(center),
                    "scale_train": float(scale),
                }
            )
    return scaled, pd.DataFrame(parameter_rows)


def _extreme_summary(train: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in FEATURE_COLUMNS:
        train_values = train[feature]
        lower = float(train_values.quantile(0.01))
        upper = float(train_values.quantile(0.99))
        for split, values in (("train", train_values), ("validacion", validation[feature])):
            rows.append(
                {
                    "split": split,
                    "feature": feature,
                    "n_observed": int(values.notna().sum()),
                    "minimum": float(values.min()),
                    "q01_train": lower,
                    "median": float(values.median()),
                    "q99_train": upper,
                    "maximum": float(values.max()),
                    "n_outside_train_q01_q99": int(((values < lower) | (values > upper)).sum()),
                    "minimum_date": values.idxmin(),
                    "maximum_date": values.idxmax(),
                }
            )
    return pd.DataFrame(rows)


def prepare_regime_matrices(
    master: pd.DataFrame,
) -> Dict[str, pd.DataFrame]:
    """Create complete-case matrices and train-fitted scaling diagnostics."""
    matrix = build_regime_feature_matrix(master)
    coverage = _coverage_table(matrix)
    train_coverage = coverage[coverage["split"] == "train"].set_index("feature")
    low_coverage = train_coverage[
        train_coverage["coverage"] < MIN_TRAIN_COVERAGE
    ].index.tolist()
    if low_coverage:
        raise ValueError(f"features below minimum Train coverage: {low_coverage}")

    complete = matrix.dropna(subset=FEATURE_COLUMNS)
    train = complete.loc[complete.index <= TRAIN_END]
    validation = complete.loc[
        (complete.index >= VALIDATION_START) & (complete.index <= VALIDATION_END)
    ]
    if len(train) < MIN_COMPLETE_TRAIN_MONTHS:
        raise ValueError(
            f"only {len(train)} complete Train months; "
            f"{MIN_COMPLETE_TRAIN_MONTHS} are required."
        )
    if validation.empty:
        raise ValueError("no complete Validation months are available.")
    if (train.loc[:, list(FEATURE_COLUMNS)].std(ddof=0) == 0).any():
        raise ValueError("at least one feature has zero variance in Train.")

    scaled, parameters = _scaler_outputs(train, validation)
    all_complete = pd.concat([train, validation]).sort_index()
    labels = pd.Series(
        np.where(all_complete.index <= TRAIN_END, "train", "validacion"),
        index=all_complete.index,
        name="split",
    )

    extremes = _extreme_summary(train, validation)
    excluded = matrix.loc[~matrix.index.isin(all_complete.index)].copy()
    excluded["split"] = np.where(excluded.index <= TRAIN_END, "train", "validacion")
    excluded["missing_features"] = excluded.apply(
        lambda row: ", ".join(feature for feature in FEATURE_COLUMNS if pd.isna(row[feature])),
        axis=1,
    )
    outputs = {
        "raw_all_months": matrix,
        "raw_complete": all_complete,
        "split_labels": labels.to_frame(),
        "coverage": coverage,
        "annual_coverage": _annual_coverage(matrix),
        "standard_scaled": pd.concat(
            [scaled["standard", "train"], scaled["standard", "validacion"]]
        ).sort_index(),
        "robust_scaled": pd.concat(
            [scaled["robust", "train"], scaled["robust", "validacion"]]
        ).sort_index(),
        "scaling_parameters": parameters,
        "extremes": extremes,
        "excluded_months": excluded,
    }
    brent_feature = "petroleo_brent_internacional_mom"
    for label, sales_feature in (
        ("solo_gasoil", "venta_gasoil_yoy"),
        ("solo_nafta", "venta_nafta_yoy"),
    ):
        selected = [sales_feature, brent_feature]
        for scaler_name in ("standard", "robust"):
            outputs[f"{label}_{scaler_name}_scaled"] = outputs[
                f"{scaler_name}_scaled"
            ].loc[:, selected]
    return outputs


def run_regime_preprocessing(
    master_path: Path = MASTER_DATASET_PATH,
    output_dir: Path = PROCESSED_DATA_DIR,
) -> Dict[str, pd.DataFrame]:
    """Generate local matrix and preprocessing audit artifacts."""
    master = pd.read_csv(master_path, index_col=0, parse_dates=True)
    outputs = prepare_regime_matrices(master)
    output_dir.mkdir(parents=True, exist_ok=True)

    filenames = {
        "raw_all_months": "kmeans_regime_matrix_raw.csv",
        "raw_complete": "kmeans_regime_matrix_complete.csv",
        "split_labels": "kmeans_regime_matrix_splits.csv",
        "coverage": "kmeans_regime_matrix_coverage.csv",
        "annual_coverage": "kmeans_regime_matrix_annual_coverage.csv",
        "standard_scaled": "kmeans_regime_matrix_standard_scaled.csv",
        "robust_scaled": "kmeans_regime_matrix_robust_scaled.csv",
        "scaling_parameters": "kmeans_regime_scaling_parameters.csv",
        "extremes": "kmeans_regime_extremes.csv",
        "excluded_months": "kmeans_regime_excluded_months.csv",
        "solo_gasoil_standard_scaled": "kmeans_regime_matrix_solo_gasoil_standard_scaled.csv",
        "solo_gasoil_robust_scaled": "kmeans_regime_matrix_solo_gasoil_robust_scaled.csv",
        "solo_nafta_standard_scaled": "kmeans_regime_matrix_solo_nafta_standard_scaled.csv",
        "solo_nafta_robust_scaled": "kmeans_regime_matrix_solo_nafta_robust_scaled.csv",
    }
    for key, filename in filenames.items():
        outputs[key].rename_axis("fecha").to_csv(output_dir / filename)

    return outputs


if __name__ == "__main__":
    result = run_regime_preprocessing()
    print(
        "K-Means preprocessing matrices created: "
        f"{len(result['raw_complete'])} complete months "
        f"({(result['split_labels']['split'] == 'train').sum()} Train, "
        f"{(result['split_labels']['split'] == 'validacion').sum()} Validation)."
    )
