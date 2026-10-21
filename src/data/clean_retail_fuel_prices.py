"""Build monthly retail fuel-price targets from station-level price reports."""

from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import PROCESSED_RETAIL_PRICES_PATH, RAW_RETAIL_FUEL_PRICES_PATH
from src.utils.helpers import setup_logger

logger = setup_logger("clean_retail_fuel_prices")

PRODUCT_FAMILIES = {
    "Nafta (súper) entre 92 y 95 Ron": "nafta",
    "Nafta (premium) de más de 95 Ron": "nafta",
    "Gas Oil Grado 2": "gasoil",
    "Gas Oil Grado 3": "gasoil",
}
PRODUCT_GRADES = {
    "Nafta (súper) entre 92 y 95 Ron": "nafta_super",
    "Nafta (premium) de más de 95 Ron": "nafta_premium",
    "Gas Oil Grado 2": "gasoil_grado2",
    "Gas Oil Grado 3": "gasoil_grado3",
}
FAMILY_TARGETS = {
    "nafta": "precio_nafta",
    "gasoil": "precio_gasoil",
}
REQUIRED_COLUMNS = {
    "idempresa",
    "producto",
    "idtipohorario",
    "precio",
    "fecha_vigencia",
}


def _validate_latest_price_ties(reports: pd.DataFrame) -> None:
    """Reject conflicting prices when reports tie for latest within a month."""
    key = ["idempresa", "producto", "month_start"]
    latest_times = reports.groupby(key)["valid_from"].transform("max")
    latest_reports = reports.loc[reports["valid_from"].eq(latest_times)]
    conflicting = (
        latest_reports.groupby(key)["price_ars_liter"].nunique().gt(1)
    )
    if conflicting.any():
        station_id, product, month = conflicting[conflicting].index[0]
        raise ValueError(
            "Conflicting latest reports share the same station, product, and "
            f"month: station={station_id}, product={product}, month={month:%Y-%m}."
        )


def load_latest_station_month_reports(
    source_path: Path,
    chunksize: int = 100_000,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load the latest valid daytime report per station/product/month."""
    if chunksize < 1:
        raise ValueError("chunksize must be a positive integer.")
    if not source_path.exists():
        raise FileNotFoundError(
            f"Retail fuel-price source not found at {source_path}. "
            "Run `python -m src.data.fetch_retail_fuel_prices` first."
        )

    header = pd.read_csv(source_path, nrows=0, encoding="utf-8-sig")
    missing = REQUIRED_COLUMNS.difference(header.columns)
    if missing:
        raise ValueError(f"Retail source is missing required columns: {sorted(missing)}")

    station_month_parts = []
    quality_counts = {
        "source_rows": 0,
        "invalid_date_rows": 0,
        "out_of_range_date_rows": 0,
        "invalid_or_nonpositive_price_rows": 0,
        "valid_daytime_price_rows": 0,
    }
    for chunk in pd.read_csv(
        source_path,
        usecols=sorted(REQUIRED_COLUMNS),
        dtype={"idempresa": "string"},
        chunksize=chunksize,
        encoding="utf-8-sig",
        low_memory=False,
    ):
        quality_counts["source_rows"] += len(chunk)
        chunk["price_ars_liter"] = pd.to_numeric(chunk["precio"], errors="coerce")
        chunk["schedule_id"] = pd.to_numeric(chunk["idtipohorario"], errors="coerce")
        chunk["valid_from"] = pd.to_datetime(
            chunk["fecha_vigencia"],
            format="mixed",
            dayfirst=True,
            errors="coerce",
        )
        chunk["fuel_family"] = chunk["producto"].map(PRODUCT_FAMILIES)
        chunk["fuel_grade"] = chunk["producto"].map(PRODUCT_GRADES)
        in_date_range = chunk["valid_from"].between(
            pd.Timestamp("2000-01-01"),
            pd.Timestamp.today().normalize() + pd.Timedelta(days=1),
        )
        quality_counts["invalid_date_rows"] += int(chunk["valid_from"].isna().sum())
        quality_counts["out_of_range_date_rows"] += int(
            (chunk["valid_from"].notna() & ~in_date_range).sum()
        )
        quality_counts["invalid_or_nonpositive_price_rows"] += int(
            (chunk["price_ars_liter"].isna() | chunk["price_ars_liter"].le(0)).sum()
        )

        reports = chunk.loc[
            chunk["schedule_id"].eq(2)
            & chunk["fuel_family"].notna()
            & chunk["fuel_grade"].notna()
            & chunk["idempresa"].notna()
            & in_date_range
            & chunk["price_ars_liter"].gt(0),
            [
                "idempresa",
                "producto",
                "fuel_family",
                "fuel_grade",
                "valid_from",
                "price_ars_liter",
            ],
        ].copy()
        quality_counts["valid_daytime_price_rows"] += len(reports)
        if reports.empty:
            continue

        reports["month_start"] = reports["valid_from"].dt.to_period("M").dt.to_timestamp()
        _validate_latest_price_ties(reports)
        latest_in_chunk = (
            reports.sort_values("valid_from", kind="stable")
            .drop_duplicates(["idempresa", "producto", "month_start"], keep="last")
        )
        station_month_parts.append(latest_in_chunk)

    if not station_month_parts:
        raise ValueError(f"No valid daytime reports for the target products in {source_path}.")

    station_month_candidates = pd.concat(station_month_parts, ignore_index=True)
    _validate_latest_price_ties(station_month_candidates)
    station_month = (
        station_month_candidates
        .sort_values("valid_from", kind="stable")
        .drop_duplicates(["idempresa", "producto", "month_start"], keep="last")
    )
    return station_month, quality_counts


def build_monthly_retail_prices(
    input_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
    chunksize: int = 100_000,
) -> pd.DataFrame:
    """Build unweighted family medians from the latest daytime station reports.

    Months without reports remain missing; no price values are carried forward
    or imputed.
    """
    source_path = input_path or RAW_RETAIL_FUEL_PRICES_PATH
    destination = output_path or PROCESSED_RETAIL_PRICES_PATH
    station_month, quality_counts = load_latest_station_month_reports(
        source_path,
        chunksize=chunksize,
    )
    family_monthly = station_month.groupby(["month_start", "fuel_family"]).agg(
        median_price_ars_liter=("price_ars_liter", "median"),
        stations_observed=("idempresa", "nunique"),
    )
    observed_families = set(family_monthly.index.get_level_values("fuel_family"))
    missing_families = set(FAMILY_TARGETS).difference(observed_families)
    if missing_families:
        raise ValueError(
            f"Retail source has no valid reports for fuel families: {sorted(missing_families)}."
        )

    family_frames = []
    for family in FAMILY_TARGETS:
        family_data = family_monthly.xs(family, level="fuel_family")
        family_calendar = pd.date_range(
            family_data.index.min(), family_data.index.max(), freq="MS"
        )
        family_data = family_data.reindex(family_calendar)
        family_data["stations_observed"] = family_data["stations_observed"].fillna(0)
        mean_stations = family_data["stations_observed"].mean()
        family_data["below_coverage_threshold"] = (
            family_data["stations_observed"] < mean_stations * 0.80
        )
        family_data = family_data.rename(
            columns={
                "median_price_ars_liter": FAMILY_TARGETS[family],
                "stations_observed": f"{FAMILY_TARGETS[family]}_stations_observed",
                "below_coverage_threshold": (
                    f"{FAMILY_TARGETS[family]}_below_coverage_threshold"
                ),
            }
        )
        family_frames.append(family_data)

    monthly = pd.concat(family_frames, axis=1, sort=False).sort_index()
    monthly.index.name = "fecha"
    monthly = monthly[
        [
            "precio_gasoil",
            "precio_gasoil_stations_observed",
            "precio_gasoil_below_coverage_threshold",
            "precio_nafta",
            "precio_nafta_stations_observed",
            "precio_nafta_below_coverage_threshold",
        ]
    ]

    destination.parent.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(destination)
    logger.info(
        "Built monthly retail targets from %s source rows: %s months, %s",
        quality_counts["source_rows"],
        len(monthly),
        destination,
    )
    return monthly


if __name__ == "__main__":
    build_monthly_retail_prices()
