import pandas as pd
import pytest
import matplotlib.pyplot as plt

from src.visualization.regression_eda import (
    _last_complete_calendar_month,
    _monthly_changes,
    _monthly_changes_figure,
    _provisional_coverage_threshold,
    build_regression_eda,
)


def test_last_complete_calendar_month_excludes_current_month():
    assert _last_complete_calendar_month(
        pd.Timestamp("2026-10-19")
    ) == pd.Timestamp("2026-09-01")


def test_monthly_changes_only_uses_adjacent_observed_months():
    series = pd.Series(
        [100.0, 110.0, 150.0, 165.0],
        index=pd.to_datetime(
            ["2020-01-01", "2020-02-01", "2020-04-01", "2020-05-01"]
        ),
    )

    changes = _monthly_changes(series).set_index("fecha")

    assert changes.loc["2020-02-01", "variacion_pct"] == pytest.approx(10.0)
    assert pd.isna(changes.loc["2020-04-01", "variacion_pct"])
    assert changes.loc["2020-05-01", "variacion_pct"] == pytest.approx(10.0)


def test_provisional_coverage_threshold_uses_development_period_only():
    monthly = pd.DataFrame(
        {
            "fecha": pd.to_datetime(
                ["2020-01-01", "2023-12-01", "2024-01-01", "2024-02-01"]
            ),
            "target": [10.0, 11.0, 12.0, 13.0],
            "stations": [1000, 2000, 50000, 60000],
        }
    )

    assert _provisional_coverage_threshold(
        monthly,
        target_column="target",
        coverage_column="stations",
    ) == pytest.approx(1200.0)


def test_monthly_changes_figure_preserves_extremes_and_recent_low_coverage():
    changes = pd.DataFrame(
        [
            ("precio_gasoil", "2002-03-01", 1466.0, False),
            ("precio_gasoil", "2023-12-01", 63.0, True),
            ("precio_gasoil", "2025-01-01", -2.0, False),
            ("precio_nafta", "2014-01-01", 1277.0, False),
            ("precio_nafta", "2023-12-01", 62.0, True),
        ],
        columns=["target", "fecha", "variacion_pct", "passes_provisional_coverage"],
    )
    figure = _monthly_changes_figure(changes)
    try:
        gasoil_history, gasoil_recent, nafta_history, nafta_recent = figure.axes
        assert gasoil_history.get_yscale() == "symlog"
        assert gasoil_recent.get_yscale() == "linear"
        assert gasoil_history.collections[1].get_offsets()[:, 1].tolist() == [1466.0, -2.0]
        assert gasoil_recent.collections[0].get_offsets()[:, 1].tolist() == [63.0]
        assert gasoil_recent.collections[1].get_offsets()[:, 1].tolist() == [-2.0]
        assert nafta_history.collections[1].get_offsets()[:, 1].tolist() == [1277.0]
        assert nafta_recent.collections[0].get_offsets()[:, 1].tolist() == [62.0]
    finally:
        plt.close(figure)


def test_build_regression_eda_writes_tables_and_figures(tmp_path):
    dates = pd.date_range("2020-01-01", periods=60, freq="MS")
    frame = pd.DataFrame(
        {
            "fecha": dates,
            "precio_gasoil_grado2": range(100, 160),
            "precio_gasoil_grado3": range(110, 170),
            "precio_nafta_super": range(120, 180),
            "precio_nafta_premium": range(130, 190),
            "precio_gasoil_pooled_product_median": range(105, 165),
            "precio_gasoil_stations_observed": [1000] * 60,
            "precio_nafta_pooled_product_median": range(125, 185),
            "precio_nafta_stations_observed": [1200] * 60,
        }
    )
    frame.loc[
        frame["fecha"].eq(pd.Timestamp("2022-06-01")),
        "precio_gasoil_stations_observed",
    ] = 1
    frame.loc[frame["fecha"].eq(pd.Timestamp("2022-06-01")), "precio_nafta_pooled_product_median"] = pd.NA
    input_path = tmp_path / "retail_audit.csv"
    frame.to_csv(input_path, index=False)

    outputs = build_regression_eda(
        input_path=input_path,
        metrics_dir=tmp_path / "metrics",
        figures_dir=tmp_path / "figures",
    )

    assert set(outputs) == {
        "period_summary",
        "change_summary",
        "seasonality",
        "extreme_changes",
        "monthly_changes",
    }
    assert (
        outputs["period_summary"]
        .query("target == 'precio_nafta' and period == 'Validación candidata'")
        ["target_months_observed"]
        .iloc[0]
        == 35
    )
    gasoil_changes = outputs["monthly_changes"].query(
        "target == 'precio_gasoil'"
    ).set_index("fecha")
    assert not gasoil_changes.loc[
        pd.Timestamp("2022-06-01"), "passes_provisional_coverage"
    ]
    assert not gasoil_changes.loc[
        pd.Timestamp("2022-07-01"), "passes_provisional_coverage"
    ]
    assert (
        outputs["change_summary"]
        .query(
            "target == 'precio_gasoil' "
            "and sample == 'umbral_provisional_80pct'"
        )["adjacent_month_changes"]
        .iloc[0]
        == 57
    )
    assert (tmp_path / "metrics" / "regression_eda_period_summary.csv").exists()
    assert (tmp_path / "figures" / "regression_eda_price_levels.png").exists()
