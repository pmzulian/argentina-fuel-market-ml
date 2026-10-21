"""Build reproducible grade, aggregation, and coverage audits for retail targets."""

from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import (
    PROCESSED_RETAIL_COVERAGE_AUDIT_PATH,
    PROCESSED_RETAIL_GRADE_AUDIT_PATH,
    PROCESSED_RETAIL_QUALITY_AUDIT_PATH,
    RAW_RETAIL_FUEL_PRICES_PATH,
)
from src.data.clean_retail_fuel_prices import (
    FAMILY_TARGETS,
    PRODUCT_GRADES,
    load_latest_station_month_reports,
)
from src.utils.helpers import setup_logger

logger = setup_logger("audit_retail_fuel_prices")
COVERAGE_FRACTIONS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def _build_grade_and_family_monthly(
    station_month: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize each grade and two defensible family aggregation rules."""
    grade_monthly = station_month.groupby(["month_start", "fuel_grade"]).agg(
        median_price_ars_liter=("price_ars_liter", "median"),
        stations_observed=("idempresa", "nunique"),
        station_product_observations=("price_ars_liter", "size"),
    )
    family_monthly = station_month.groupby(["month_start", "fuel_family"]).agg(
        pooled_product_median_ars_liter=("price_ars_liter", "median"),
        stations_observed=("idempresa", "nunique"),
        station_product_observations=("price_ars_liter", "size"),
    )
    station_balanced = (
        station_month.groupby(["month_start", "fuel_family", "idempresa"])[
            "price_ars_liter"
        ]
        .median()
        .groupby(["month_start", "fuel_family"])
        .median()
        .rename("station_balanced_median_ars_liter")
    )
    first_month = station_month["month_start"].min()
    last_month = station_month["month_start"].max()
    calendar = pd.date_range(first_month, last_month, freq="MS", name="fecha")
    grade_index = pd.MultiIndex.from_product(
        [calendar, PRODUCT_GRADES.values()],
        names=["month_start", "fuel_grade"],
    )
    family_index = pd.MultiIndex.from_product(
        [calendar, FAMILY_TARGETS.keys()],
        names=["month_start", "fuel_family"],
    )
    grade_monthly = grade_monthly.reindex(grade_index)
    family_monthly = family_monthly.reindex(family_index)
    station_balanced = station_balanced.reindex(family_index)
    family_monthly = family_monthly.join(station_balanced)
    result = pd.DataFrame(index=calendar)

    for grade in PRODUCT_GRADES.values():
        grade_values = grade_monthly.xs(grade, level="fuel_grade", drop_level=True)
        grade_values = grade_values.rename(
            columns={
                "median_price_ars_liter": f"precio_{grade}",
                "stations_observed": f"precio_{grade}_stations_observed",
                "station_product_observations": (
                    f"precio_{grade}_station_product_observations"
                ),
            }
        )
        result = result.join(grade_values, how="left")

    for family, target in FAMILY_TARGETS.items():
        family_values = family_monthly.xs(
            family,
            level="fuel_family",
            drop_level=True,
        ).rename(
            columns={
                "pooled_product_median_ars_liter": f"{target}_pooled_product_median",
                "stations_observed": f"{target}_stations_observed",
                "station_product_observations": (
                    f"{target}_station_product_observations"
                ),
                "station_balanced_median_ars_liter": (
                    f"{target}_station_balanced_median"
                ),
            }
        )
        result = result.join(family_values, how="left")

    for column in result.columns:
        if column.endswith(("_stations_observed", "_station_product_observations")):
            result[column] = result[column].fillna(0).astype("int64")
    return result.reset_index()


def _build_coverage_sensitivity(
    monthly_audit: pd.DataFrame,
    last_complete_month: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Compare station-count cutoffs using observed months only as references."""
    if last_complete_month is None:
        last_complete_month = (
            pd.Timestamp.today().to_period("M") - 1
        ).to_timestamp()
    monthly_audit = monthly_audit.loc[
        monthly_audit["fecha"].le(last_complete_month)
    ]
    if monthly_audit.empty:
        raise ValueError(
            "No completed monthly audit rows available for coverage sensitivity."
        )

    rows = []
    for family, target in FAMILY_TARGETS.items():
        price_column = f"{target}_pooled_product_median"
        station_column = f"{target}_stations_observed"
        observed = monthly_audit.loc[
            monthly_audit[price_column].notna(),
            ["fecha", station_column],
        ].copy()
        if observed.empty:
            raise ValueError(f"No observed monthly target values for {target}.")

        active_counts = observed.loc[observed[station_column].gt(0), station_column]
        if active_counts.empty:
            raise ValueError(f"No positive station counts for {target}.")
        references = {
            "mean_observed_months": float(active_counts.mean()),
            "median_observed_months": float(active_counts.median()),
        }
        for reference_name, reference_count in references.items():
            for fraction in COVERAGE_FRACTIONS:
                minimum_stations = reference_count * fraction
                retained = observed.loc[observed[station_column].ge(minimum_stations)]
                rows.append(
                    {
                        "target": target,
                        "reference_statistic": reference_name,
                        "reference_station_count": reference_count,
                        "threshold_fraction": fraction,
                        "minimum_stations": minimum_stations,
                        "observed_months": len(observed),
                        "retained_months": len(retained),
                        "retained_pct_observed": (
                            100 * len(retained) / len(observed)
                        ),
                        "first_retained_month": (
                            retained["fecha"].min() if not retained.empty else pd.NaT
                        ),
                        "last_retained_month": (
                            retained["fecha"].max() if not retained.empty else pd.NaT
                        ),
                    }
                )
    return pd.DataFrame(rows)


def _build_quality_summary(
    station_month: pd.DataFrame,
    quality_counts: dict[str, int],
) -> pd.DataFrame:
    """Summarize source validation and the retained station/month sample."""
    family_months = station_month.groupby("fuel_family")["month_start"].nunique()
    rows = [
        {"metric": key, "value": value}
        for key, value in quality_counts.items()
    ]
    rows.extend(
        [
            {"metric": "station_product_month_latest_report_rows", "value": len(station_month)},
            {"metric": "source_reports_not_selected_after_latest_monthly_report_rule", "value": quality_counts["valid_daytime_price_rows"] - len(station_month)},
            {"metric": "unique_stations", "value": station_month["idempresa"].nunique()},
            {"metric": "first_valid_month", "value": station_month["month_start"].min().strftime("%Y-%m")},
            {"metric": "last_valid_month", "value": station_month["month_start"].max().strftime("%Y-%m")},
        ]
    )
    rows.extend(
        {
            "metric": f"months_with_observations_{family}",
            "value": int(month_count),
        }
        for family, month_count in family_months.items()
    )
    return pd.DataFrame(rows)


def build_retail_price_audit(
    input_path: Optional[Path] = None,
    chunksize: int = 100_000,
    grade_output_path: Optional[Path] = None,
    coverage_output_path: Optional[Path] = None,
    quality_output_path: Optional[Path] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate auditable CSVs for grade prices, coverage sensitivity, and quality."""
    source_path = input_path or RAW_RETAIL_FUEL_PRICES_PATH
    station_month, quality_counts = load_latest_station_month_reports(
        source_path,
        chunksize=chunksize,
    )
    monthly_audit = _build_grade_and_family_monthly(station_month)
    coverage_sensitivity = _build_coverage_sensitivity(monthly_audit)
    quality_summary = _build_quality_summary(station_month, quality_counts)

    outputs = (
        (
            monthly_audit,
            grade_output_path or PROCESSED_RETAIL_GRADE_AUDIT_PATH,
        ),
        (
            coverage_sensitivity,
            coverage_output_path or PROCESSED_RETAIL_COVERAGE_AUDIT_PATH,
        ),
        (
            quality_summary,
            quality_output_path or PROCESSED_RETAIL_QUALITY_AUDIT_PATH,
        ),
    )
    for frame, output_path in outputs:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output_path, index=False)
        logger.info("Saved retail target audit to %s", output_path)

    return monthly_audit, coverage_sensitivity, quality_summary


if __name__ == "__main__":
    build_retail_price_audit()
