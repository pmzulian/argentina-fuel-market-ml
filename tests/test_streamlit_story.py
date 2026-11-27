from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "main.py"


def test_story_chapters_render():
    app = AppTest.from_file(str(APP)).run()
    for chapter in [
        "1. El desafío",
        "2. Los datos",
        "3. Cobertura",
        "4. EDA",
        "5. Preparación",
        "6. Supervisado",
        "7. No supervisado",
        "8. Conclusiones",
    ]:
        app.sidebar.radio[0].set_value(chapter).run()
        assert not app.exception, (chapter, list(app.exception))
        assert not app.error, (chapter, list(app.error))


def test_supervised_filters_use_historical_results():
    app = AppTest.from_file(str(APP)).run()
    app.sidebar.radio[0].set_value("6. Supervisado").run()
    metrics = pd.read_csv(ROOT / "app" / "assets" / "final_test_metrics.csv")
    for fuel, target in [("Gasoil", "precio_gasoil"), ("Nafta", "precio_nafta")]:
        for horizon in [1, 3]:
            app.selectbox[0].select(fuel)
            app.selectbox[1].select(horizon)
            app.run()
            assert not app.exception
            assert not app.error
            row = metrics.loc[
                (metrics["target"] == target) & (metrics["horizon"] == horizon)
            ].iloc[0]
            assert any(
                f"{row['mae_ratio_vs_persistence']:.2f}" in item.value
                for item in app.markdown
            )


def test_kmeans_candidates_have_three_annual_rows():
    app = AppTest.from_file(str(APP)).run()
    app.sidebar.radio[0].set_value("7. No supervisado").run()
    for candidate in [
        "Tres variables / Standard",
        "Nafta + Brent / Standard",
        "Nafta + Brent / Robust",
    ]:
        app.selectbox[0].select(candidate).run()
        assert not app.exception
        assert not app.error
        assert app.dataframe[0].value["Año"].tolist() == [2021, 2022, 2023]


def test_kmeans_candidate_profile_uses_original_scale():
    app = AppTest.from_file(str(APP)).run()
    app.sidebar.radio[0].set_value("7. No supervisado").run()
    assert not app.exception
    assert app.dataframe[1].value["Meses"].tolist() == [127, 97, 88]
    assert app.dataframe[1].value["Gasoil YoY"].tolist() == [5.37, -0.08, -5.7]


def test_kmeans_diagnostics_can_switch_metric():
    app = AppTest.from_file(str(APP)).run()
    app.sidebar.radio[0].set_value("7. No supervisado").run()
    app.main.radio[0].set_value("Inercia").run()
    assert not app.exception
    assert not app.error


def test_model_chapters_display_requested_charts():
    app = AppTest.from_file(str(APP)).run()
    app.sidebar.radio[0].set_value("6. Supervisado").run()
    assert not app.exception
    assert {
        "Precios observados y predicciones históricas",
        "Incertidumbre de la comparación",
    }.issubset({item.value for item in app.subheader})
    app.sidebar.radio[0].set_value("7. No supervisado").run()
    assert not app.exception
    assert {
        "Grupos de Train en una proyección PCA",
        "Distancia al centroide en Validación",
        "Estabilidad frente a ventanas de entrenamiento",
    }.issubset({item.value for item in app.subheader})


def test_eda_fuel_and_period_include_all_observed_changes():
    app = AppTest.from_file(str(APP)).run()
    app.sidebar.radio[0].set_value("4. EDA").run()
    changes = pd.read_csv(ROOT / "app" / "assets" / "regression_eda_monthly_changes.csv")
    for fuel, target, threshold in [
        ("Gasoil", "precio_gasoil", "841.6"),
        ("Nafta", "precio_nafta", "1234.4"),
    ]:
        app.selectbox[0].select(fuel)
        for period in ["Desde 2017", "Histórico completo"]:
            app.main.radio[0].set_value(period).run()
            assert not app.exception
            assert not app.error
            selected = changes.loc[
                (changes["target"] == target) & changes["variacion_pct"].notna()
            ]
            if period == "Desde 2017":
                selected = selected.loc[selected["fecha"] >= "2017-01-01"]
            assert any(
                f"Se muestran {len(selected)} cambios para {fuel}" in caption.value
                for caption in app.caption
            )
            assert any(threshold in info.value for info in app.info)
    extreme = changes.loc[
        (changes["target"] == "precio_gasoil") & (changes["fecha"] == "2002-03-01")
    ].iloc[0]
    assert extreme["variacion_pct"] > 1400
    assert not extreme["passes_provisional_coverage"]
