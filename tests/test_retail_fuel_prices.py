import pandas as pd
import pytest

from src.data.audit_retail_fuel_prices import (
    _build_coverage_sensitivity,
    build_retail_price_audit,
)
from src.data.clean_retail_fuel_prices import build_monthly_retail_prices


def test_build_monthly_retail_prices_uses_latest_daytime_station_reports(tmp_path):
    source_path = tmp_path / "retail.csv"
    output_path = tmp_path / "monthly.csv"
    reports = pd.DataFrame(
        [
            ("1", "Gas Oil Grado 2", 2, "03/01/2024", 100.0),
            ("1", "Gas Oil Grado 2", 2, "25/01/2024", 120.0),
            ("1", "Gas Oil Grado 2", 1, "29/01/2024", 999.0),
            ("2", "Gas Oil Grado 3", 2, "20/01/2024", 140.0),
            ("3", "Nafta (súper) entre 92 y 95 Ron", 2, "03/01/2024", 200.0),
            ("3", "Nafta (súper) entre 92 y 95 Ron", 2, "28/01/2024", 220.0),
            ("4", "Nafta (premium) de más de 95 Ron", 2, "10/01/2024", 300.0),
            ("5", "Gas Oil Grado 2", 2, "10/03/2024", 160.0),
            ("6", "Nafta (súper) entre 92 y 95 Ron", 2, "10/03/2024", 320.0),
            ("7", "GNC", 2, "10/01/2024", 400.0),
            ("8", "Gas Oil Grado 2", 2, "10/01/2024", -1.0),
        ],
        columns=["idempresa", "producto", "idtipohorario", "fecha_vigencia", "precio"],
    )
    reports.to_csv(source_path, index=False, encoding="utf-8-sig")

    monthly = build_monthly_retail_prices(source_path, output_path, chunksize=2)

    assert monthly.loc["2024-01-01", "precio_gasoil"] == pytest.approx(130.0)
    assert monthly.loc["2024-01-01", "precio_nafta"] == pytest.approx(260.0)
    assert monthly.loc["2024-02-01", ["precio_gasoil", "precio_nafta"]].isna().all()
    assert monthly.loc["2024-03-01", "precio_gasoil"] == pytest.approx(160.0)
    assert monthly.loc["2024-03-01", "precio_nafta"] == pytest.approx(320.0)
    assert monthly.loc["2024-01-01", "precio_gasoil_stations_observed"] == 2
    assert monthly.loc["2024-02-01", "precio_gasoil_below_coverage_threshold"]
    assert output_path.exists()


def test_retail_price_audit_keeps_grade_series_and_compares_aggregation_methods(
    tmp_path,
):
    source_path = tmp_path / "retail.csv"
    reports = pd.DataFrame(
        [
            ("1", "Gas Oil Grado 2", 2, "03/01/2024", 60.0),
            ("1", "Gas Oil Grado 3", 2, "03/01/2024", 80.0),
            ("2", "Gas Oil Grado 2", 2, "03/01/2024", 120.0),
            ("3", "Nafta (súper) entre 92 y 95 Ron", 2, "03/01/2024", 100.0),
            ("3", "Nafta (premium) de más de 95 Ron", 2, "03/01/2024", 200.0),
            ("4", "Gas Oil Grado 2", 2, "03/03/2024", 180.0),
            ("5", "Nafta (súper) entre 92 y 95 Ron", 2, "03/03/2024", 300.0),
            ("6", "Nafta (premium) de más de 95 Ron", 2, "03/03/2024", 400.0),
        ],
        columns=["idempresa", "producto", "idtipohorario", "fecha_vigencia", "precio"],
    )
    reports.to_csv(source_path, index=False, encoding="utf-8-sig")

    monthly, sensitivity, quality = build_retail_price_audit(
        input_path=source_path,
        chunksize=3,
        grade_output_path=tmp_path / "grade.csv",
        coverage_output_path=tmp_path / "coverage.csv",
        quality_output_path=tmp_path / "quality.csv",
    )

    january = monthly.set_index("fecha").loc["2024-01-01"]
    february = monthly.set_index("fecha").loc["2024-02-01"]
    assert january["precio_gasoil_grado2"] == pytest.approx(90.0)
    assert january["precio_gasoil_grado3"] == pytest.approx(80.0)
    assert january["precio_gasoil_pooled_product_median"] == pytest.approx(80.0)
    assert january["precio_gasoil_station_balanced_median"] == pytest.approx(95.0)
    assert pd.isna(february["precio_gasoil_pooled_product_median"])
    assert february["precio_gasoil_stations_observed"] == 0

    gasoil_median_reference = sensitivity.loc[
        sensitivity["target"].eq("precio_gasoil")
        & sensitivity["reference_statistic"].eq("median_observed_months")
    ]
    assert gasoil_median_reference["observed_months"].iloc[0] == 2
    assert gasoil_median_reference.loc[
        gasoil_median_reference["threshold_fraction"].eq(1.0),
        "retained_months",
    ].iloc[0] == 1
    assert quality.set_index("metric").loc["invalid_date_rows", "value"] == 0
    assert (tmp_path / "grade.csv").exists()
    assert (tmp_path / "coverage.csv").exists()
    assert (tmp_path / "quality.csv").exists()


def test_coverage_sensitivity_excludes_incomplete_current_month():
    monthly_audit = pd.DataFrame(
        {
            "fecha": pd.to_datetime(
                ["2026-08-01", "2026-09-01", "2026-10-01"]
            ),
            "precio_gasoil_pooled_product_median": [100.0, 100.0, 100.0],
            "precio_gasoil_stations_observed": [100, 1000, 100000],
            "precio_nafta_pooled_product_median": [100.0, 100.0, 100.0],
            "precio_nafta_stations_observed": [100, 1000, 100000],
        }
    )

    sensitivity = _build_coverage_sensitivity(
        monthly_audit,
        last_complete_month=pd.Timestamp("2026-09-01"),
    )
    gasoil = sensitivity.loc[
        sensitivity["target"].eq("precio_gasoil")
        & sensitivity["reference_statistic"].eq("median_observed_months")
        & sensitivity["threshold_fraction"].eq(1.0)
    ].iloc[0]

    assert gasoil["observed_months"] == 2
    assert gasoil["reference_station_count"] == pytest.approx(550.0)
    assert gasoil["retained_months"] == 1


def test_build_monthly_retail_prices_rejects_conflicting_latest_reports(tmp_path):
    source_path = tmp_path / "retail.csv"
    reports = pd.DataFrame(
        [
            ("1", "Gas Oil Grado 2", 2, "20/01/2024 10:00", 100.0),
            ("1", "Gas Oil Grado 2", 2, "20/01/2024 10:00", 120.0),
        ],
        columns=["idempresa", "producto", "idtipohorario", "fecha_vigencia", "precio"],
    )
    reports.to_csv(source_path, index=False, encoding="utf-8-sig")

    with pytest.raises(ValueError, match="Conflicting latest reports"):
        build_monthly_retail_prices(
            input_path=source_path,
            output_path=tmp_path / "monthly.csv",
        )
