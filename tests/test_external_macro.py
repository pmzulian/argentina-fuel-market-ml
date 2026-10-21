import pandas as pd
import pytest

from src.data.fetch_external_macro import (
    build_monthly_macro_features,
    parse_bcra_response,
    parse_ipc_response,
)
from src.data.make_dataset import build_master_dataset
from src.features.forecasting import prepare_features_and_targets


def test_parse_official_api_responses():
    ipc = parse_ipc_response(
        {
            "data": [
                ["2024-01-01", 100.0],
                ["2024-02-01", 110.0],
            ]
        }
    )
    fx = parse_bcra_response(
        {
            "results": [
                {
                    "idVariable": 5,
                    "detalle": [
                        {"fecha": "2024-01-02", "valor": 800.0},
                        {"fecha": "2024-01-03", "valor": 820.0},
                    ],
                }
            ]
        }
    )

    assert ipc.index.tolist() == [
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-02-01"),
    ]
    assert fx["tipo_cambio_mayorista_ars_usd"].tolist() == [800.0, 820.0]


def test_monthly_features_derive_inflation_and_average_fx():
    ipc = pd.DataFrame(
        {"ipc_nivel_general": [100.0, 110.0]},
        index=pd.to_datetime(["2024-01-01", "2024-02-01"]),
    )
    fx = pd.DataFrame(
        {"tipo_cambio_mayorista_ars_usd": [800.0, 820.0, 900.0]},
        index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-02-01"]),
    )

    monthly = build_monthly_macro_features(ipc, fx)

    assert pd.isna(monthly.loc["2024-01-01", "inflacion_mensual_pct"])
    assert monthly.loc["2024-02-01", "inflacion_mensual_pct"] == pytest.approx(10.0)
    assert monthly.loc[
        "2024-01-01", "tipo_cambio_mayorista_promedio_ars_usd"
    ] == pytest.approx(810.0)
    assert monthly.loc[
        "2024-02-01", "tipo_cambio_mayorista_promedio_ars_usd"
    ] == pytest.approx(900.0)


def test_master_left_joins_external_macro_without_dropping_months(tmp_path):
    hydro_path = tmp_path / "hydro.csv"
    external_path = tmp_path / "external.csv"
    retail_path = tmp_path / "retail.csv"
    output_path = tmp_path / "master.csv"
    dates = pd.to_datetime(["1993-01-01", "2017-01-01"])
    pd.DataFrame({"venta_gasoil": [1.0, 2.0]}, index=dates).rename_axis(
        "indice_tiempo"
    ).to_csv(hydro_path)
    pd.DataFrame(
        {
            "ipc_nivel_general": [100.0],
            "inflacion_mensual_pct": [1.0],
            "tipo_cambio_mayorista_promedio_ars_usd": [16.0],
        },
        index=pd.to_datetime(["2017-01-01"]),
    ).rename_axis("indice_tiempo").to_csv(external_path)
    pd.DataFrame(
        {
            "precio_gasoil": [200.0],
            "precio_gasoil_stations_observed": [10],
            "precio_gasoil_below_coverage_threshold": [False],
            "precio_nafta": [220.0],
            "precio_nafta_stations_observed": [11],
            "precio_nafta_below_coverage_threshold": [False],
        },
        index=pd.to_datetime(["2017-01-01"]),
    ).rename_axis("fecha").to_csv(retail_path)

    master = build_master_dataset(
        hydro_path=hydro_path,
        macro_path=tmp_path / "missing_macro.csv",
        oil_path=tmp_path / "missing_oil.csv",
        output_path=output_path,
        external_macro_path=external_path,
        retail_path=retail_path,
    )

    assert len(master) == 2
    assert pd.isna(master.loc["1993-01-01", "ipc_nivel_general"])
    assert master.loc[
        "2017-01-01", "tipo_cambio_mayorista_promedio_ars_usd"
    ] == pytest.approx(16.0)
    assert master.loc["2017-01-01", "precio_gasoil"] == pytest.approx(200.0)
    assert master.loc["2017-01-01", "precio_nafta"] == pytest.approx(220.0)
    assert output_path.exists()


def test_model_uses_external_macro_only_as_lagged_features():
    dates = pd.date_range("2020-01-01", periods=36, freq="MS")
    columns = {
        "venta_gasoil": range(1, 37),
        **{f"macro_{number}": range(1, 37) for number in range(18)},
        "petroleo_brent_internacional": range(1, 37),
        "ipc_nivel_general": range(1, 37),
        "inflacion_mensual_pct": range(1, 37),
        "tipo_cambio_mayorista_promedio_ars_usd": range(1, 37),
    }
    frame = pd.DataFrame(columns, index=dates)

    features, _ = prepare_features_and_targets(frame, "venta_gasoil", horizon=1)

    assert "ipc_nivel_general" not in features.columns
    assert "inflacion_mensual_pct" not in features.columns
    assert "tipo_cambio_mayorista_promedio_ars_usd" not in features.columns
    assert "ipc_nivel_general_lag_1" in features.columns
    assert "inflacion_mensual_pct_lag_1" in features.columns
    assert "tipo_cambio_mayorista_promedio_ars_usd_lag_1" in features.columns
    assert "mes" in features.columns
