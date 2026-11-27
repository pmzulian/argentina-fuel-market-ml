"""Presentación retrospectiva del estudio de hidrocarburos."""

from math import ceil
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "app" / "assets"
KMEANS = ROOT / "data" / "processed"

st.set_page_config(page_title="Mercado argentino de combustibles", layout="wide")

st.markdown(
    """
    <style>
    .stApp {background: #f7f6f2; color: #242d32;}
    [data-testid="stSidebar"] {background: #edf1ed;}
    [data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #dfe7df;
        border-radius: 14px; padding: 1rem;
    }
    h1, h2, h3 {color: #193a36;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def data_file(path: Path) -> pd.DataFrame:
    if not path.is_file():
        st.error(f"Falta el recurso necesario: {path.relative_to(ROOT)}.")
        st.stop()
    return load_csv(path)


FUEL_LABELS = {"Gasoil": "precio_gasoil", "Nafta": "precio_nafta"}


def audit_data(fuel: str) -> tuple[pd.DataFrame, float]:
    changes = data_file(ASSETS / "regression_eda_monthly_changes.csv")
    summary = data_file(ASSETS / "regression_eda_period_summary.csv")
    target = FUEL_LABELS[fuel]
    changes = changes.loc[changes["target"] == target].copy()
    thresholds = summary.loc[
        summary["target"] == target, "provisional_minimum_stations"
    ].dropna().unique()
    if changes.empty or len(thresholds) != 1:
        st.error("No se encontró una única referencia de cobertura para el combustible.")
        st.stop()
    changes["fecha"] = pd.to_datetime(changes["fecha"])
    return changes, float(thresholds[0])


def coverage_explanation(threshold: float) -> None:
    st.info(
        "**¿Qué es el umbral provisional?** Es una referencia exploratoria de "
        "cantidad de estaciones, no un porcentaje de cambio de precio: equivale "
        "al 80% de la mediana de estaciones reportantes en los meses con precio "
        "observado del período de desarrollo hasta diciembre de 2023. "
        f"Para esta familia es {threshold:.1f} estaciones: al menos "
        f"{ceil(threshold)} estaciones cuando el conteo es entero. Una variación "
        "cumple esta referencia si tanto el mes actual como el anterior "
        "alcanzan ese valor. Aquí también se muestran las que no lo cumplen. "
        "No garantiza representatividad y no es el filtro "
        "**flag_legacy** usado en el modelo, que usa el 80% de la media del "
        "calendario completo."
    )


def chapter_one() -> None:
    st.header("1. El desafío")
    st.subheader("¿Podemos comprender y anticipar el mercado de combustibles?")
    st.write(
        "Investigamos si las series históricas permiten describir el mercado y "
        "mejorar pronósticos de precios frente a una referencia sencilla."
    )
    a, b, c = st.columns(3)
    a.markdown("**¿Qué ocurrió?**\n\nExploración de precios, ventas y producción.")
    b.markdown("**¿Podemos pronosticar?**\n\nRegresión frente a Persistencia.")
    c.markdown("**¿Qué meses se parecen?**\n\nAgrupamiento descriptivo con K-Means.")
    st.info(
        "El objetivo principal son las medianas mensuales de nafta y gasoil; "
        "ventas y producción son una línea secundaria exploratoria."
    )
    a, b, c, d = st.columns(4)
    a.metric("Calendario del maestro", "403 meses", help="Enero de 1993 a julio de 2026.")
    b.metric("Horizontes evaluados", "1 y 3 meses", help="Evaluación final de precios.")
    c.metric("K-Means · Train", "312 meses", help="Casos completos entre 1995 y 2020.")
    d.metric("Decisión", "Exploratoria", help="No hay modelo aprobado para uso operativo.")
    st.caption("Las tarjetas resumen muestras distintas: no son comparables entre sí.")
    with st.expander("Definición técnica del precio"):
        st.write(
            "La mediana nominal en ARS por litro reúne los últimos reportes diurnos "
            "válidos por estación y producto de cada mes. Nafta combina súper y "
            "premium; gasoil combina grados 2 y 3. No se pondera por volumen."
        )


def chapter_two() -> None:
    st.header("2. Los datos")
    st.write(
        "Integramos fuentes con coberturas y fechas de publicación diferentes. "
        "El calendario común no garantiza que todas las variables estén disponibles."
    )
    st.dataframe(
        pd.DataFrame(
            [
                ("Secretaría de Energía", "Ventas, producción y precios en surtidor", "Cobertura y reportes variables"),
                ("datos.gob.ar", "Series económicas y sectoriales", "Cobertura desigual por serie"),
                ("INDEC y BCRA", "IPC y tipo de cambio", "Disponibilidad al origen por verificar"),
                ("FRED / IMF", "Brent y WTI", "Referencias internacionales, no precios de surtidor"),
            ],
            columns=["Fuente", "Aporte", "Precaución"],
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.markdown("**Fuentes → limpieza y agregación → panel mensual → análisis**")
    st.write(
        "El maestro auditado contiene 403 meses y 61 variables, desde enero de 1993 "
        "hasta julio de 2026. La auditoría minorista posterior llega a septiembre "
        "de 2026 como último mes completo: son snapshots distintos."
    )
    st.caption("Fuente: informe de avance del estudio, snapshot de octubre de 2026.")
    with st.expander("Origen, cobertura y construcción del maestro"):
        st.markdown(
            "- Las ventas nacionales se reconstruyen con registros provinciales; "
            "para producción se utiliza la observación nacional.\n"
            "- Los reportes de surtidor registran cambios, no una cotización de "
            "todas las estaciones cada mes. El último reporte diurno válido por "
            "estación, producto y mes alimenta la mediana familiar.\n"
            "- El IPC comienza en diciembre de 2016 y el tipo de cambio mayorista "
            "en marzo de 2002 en el maestro auditado.\n"
            "- No se arrastran precios faltantes y octubre de 2026 se excluyó "
            "de la auditoría como mes incompleto."
        )


def chapter_three() -> None:
    st.header("3. La primera dificultad: cobertura")
    st.write(
        "Una fila mensual no implica un precio observado. En el maestro hasta "
        "julio de 2026 hay 146 meses con gasoil y 140 con nafta; tras el filtro "
        "de cobertura de esa corrida quedan 87 y 88, respectivamente."
    )
    st.warning(
        "La cantidad de estaciones reportantes cae desde mediados de 2025. "
        "El archivo no permite distinguir si se debe a menor participación o "
        "a cobertura incompleta de la descarga."
    )
    left, right = st.columns(2)
    left.metric("Gasoil · meses observados", "146 / 403", help="Maestro hasta julio de 2026.")
    right.metric("Nafta · meses observados", "140 / 403", help="Maestro hasta julio de 2026.")
    fuel = st.selectbox("Combustible", list(FUEL_LABELS), key="coverage_fuel")
    observed, threshold = audit_data(fuel)
    coverage_explanation(threshold)
    points = alt.Chart(observed).mark_circle(size=50, color="#247a70").encode(
        x=alt.X("fecha:T", title="Mes"),
        y=alt.Y("stations_observed:Q", title="Estaciones reportantes", scale=alt.Scale(zero=True)),
        tooltip=[
            alt.Tooltip("fecha:T", title="Mes", format="%Y-%m"),
            alt.Tooltip("stations_observed:Q", title="Estaciones"),
        ],
    )
    line = alt.Chart(pd.DataFrame({"umbral": [threshold]})).mark_rule(
        color="#b45c36", strokeDash=[6, 4], strokeWidth=2
    ).encode(y="umbral:Q")
    st.altair_chart((points + line).properties(height=300), use_container_width=True)
    st.caption(
        "Puntos: meses con precio observado; línea discontinua: referencia "
        "provisional. Los meses sin precio no aparecen. Auditoría minorista "
        "hasta septiembre de 2026; no son ejemplos de entrenamiento."
    )
    with st.expander("Cobertura y faltantes"):
        st.write(
            "La auditoría posterior registra 148 meses observados de gasoil y 142 "
            "de nafta hasta septiembre de 2026. El filtro final flag_legacy usa el "
            "80% de la media de estaciones del calendario completo; es una regla "
            "del experimento, no una garantía de representatividad. No se rellenan "
            "meses faltantes con precios anteriores."
        )


def chapter_four() -> None:
    st.header("4. Exploración de datos")
    st.write(
        "Los precios son nominales y su interpretación depende de la cobertura. "
        "Los extremos históricos de 2002 y 2014 coinciden con registros de una "
        "estación; no se clasificaron automáticamente como errores."
    )
    fuel = st.selectbox("Combustible", list(FUEL_LABELS), key="eda_fuel")
    period = st.radio(
        "Período visible",
        ["Desde 2017", "Histórico completo"],
        horizontal=True,
        help="La vista reciente facilita la lectura; el histórico conserva los valores extremos.",
    )
    observations, threshold = audit_data(fuel)
    visible = observations
    if period == "Desde 2017":
        visible = observations.loc[observations["fecha"] >= pd.Timestamp("2017-01-01")]
    st.subheader("Precios mensuales observados")
    price_chart = alt.Chart(visible).mark_circle(size=45, color="#247a70").encode(
        x=alt.X("fecha:T", title="Mes"),
        y=alt.Y("precio:Q", title="Mediana nominal (ARS/litro)", scale=alt.Scale(zero=True)),
        tooltip=[
            alt.Tooltip("fecha:T", title="Mes", format="%Y-%m"),
            alt.Tooltip("precio:Q", title="Mediana ARS/litro", format=",.2f"),
            alt.Tooltip("stations_observed:Q", title="Estaciones reportantes"),
        ],
    ).properties(height=280)
    st.altair_chart(price_chart, use_container_width=True)
    st.caption(
        "Cada punto representa un mes observado; no se conectan ni rellenan "
        "meses faltantes. Auditoría hasta septiembre de 2026; ARS corrientes por litro."
    )
    st.subheader("¿Cuánto cambió el precio respecto del mes anterior?")
    coverage_explanation(threshold)
    st.write(
        "Cada punto compara dos meses calendario consecutivos con precio "
        "observado. El color y la forma indican si ambos meses alcanzan la "
        "referencia de estaciones; un mes aislado no genera una variación."
    )
    variations = visible.dropna(subset=["variacion_pct"]).copy()
    variations["Cobertura"] = variations["passes_provisional_coverage"].map({
        True: "Ambos meses alcanzan la referencia",
        False: "Al menos un mes no alcanza la referencia",
    })
    if variations.empty:
        st.warning("No hay variaciones entre meses consecutivos para esta selección.")
    else:
        domain = [
            "Ambos meses alcanzan la referencia",
            "Al menos un mes no alcanza la referencia",
        ]
        changes_chart = alt.Chart(variations).mark_point(filled=True, size=75, opacity=0.8).encode(
            x=alt.X("fecha:T", title="Mes del cambio"),
            y=alt.Y("variacion_pct:Q", title="Variación mensual (%)", scale=alt.Scale(zero=True)),
            color=alt.Color("Cobertura:N", scale=alt.Scale(domain=domain, range=["#247a70", "#b45c36"])),
            shape=alt.Shape("Cobertura:N", scale=alt.Scale(domain=domain, range=["circle", "diamond"])),
            tooltip=[
                alt.Tooltip("fecha:T", title="Mes", format="%Y-%m"),
                alt.Tooltip("variacion_pct:Q", title="Cambio mensual (%)", format=".2f"),
                alt.Tooltip("previous_month_stations_observed:Q", title="Estaciones mes anterior"),
                alt.Tooltip("stations_observed:Q", title="Estaciones mes actual"),
                alt.Tooltip("Cobertura:N"),
            ],
        ).properties(height=320)
        st.altair_chart(changes_chart, use_container_width=True)
    st.caption(
        f"Se muestran {len(variations)} cambios para {fuel} en el período elegido. "
        "La vista reciente excluye cambios cuyo mes actual es anterior a 2017, "
        "no elimina valores extremos dentro del período; "
        "seleccioná el histórico completo para verlos. Un extremo no es necesariamente un error."
    )
    with st.expander("Ventas, producción y límites de interpretación"):
        st.write(
            "En el snapshot auditado, las ventas abarcan enero de 1994 a julio de "
            "2026; producción de petróleo y gas comienza en enero de 2002 y llega "
            "a junio de 2026, con 97 meses sin registro. Los faltantes no son ceros. "
            "Las asociaciones descriptivas no prueban causalidad ni valor predictivo."
        )
        st.write(
            "El EDA revisó fechas, tipos, duplicados y faltantes en 26.546 filas "
            "tras excluir observaciones monetarias. La mediana y el rango "
            "intercuartílico describen la dispersión de precios. En diciembre "
            "de 2023 el aumento aparece en las estaciones y productos revisados; "
            "no se identificó evidencia robusta de estacionalidad de precios."
        )


def chapter_five() -> None:
    st.header("5. Preparación y protocolo temporal")
    st.write(
        "Los rezagos, cambios y estadísticas móviles resumen la historia. "
        "El calendario del mes objetivo se conoce por anticipado. La imputación "
        "y el escalado se ajustan dentro de cada ventana de entrenamiento."
    )
    st.markdown(
        "**Train inicial:** hasta 2020 · **Validación expansiva:** 2021–2023 "
        "· **Test:** desde 2024"
    )
    st.info(
        "Para precios a 1 y 3 meses, 2021 no alcanzó el mínimo de muestra; "
        "solo 2022 y 2023 proporcionaron folds utilizables."
    )
    st.warning(
        "El protocolo cuenta 26 pares de Test por celda, pero el constructor "
        "de features retuvo 23. La alineación debe corregirse en una nueva "
        "iteración sin modificar retroactivamente la evaluación."
    )
    with st.expander("Disponibilidad al origen"):
        st.write(
            "Las particiones se asignan por fecha objetivo. Los precios históricos "
            "utilizados corresponden a t−1 o antes; los rezagos por sí solos no "
            "verifican la fecha real de publicación ni las revisiones de las fuentes."
        )
        st.write(
            "Se compararon bloques de historia propia, otro combustible, "
            "calendario, crudo internacional, macroeconomía, precios internos y "
            "actividad. Las variables exógenas no mejoraron de forma consistente "
            "la comparación incremental en Validación. Los horizontes de 6 y 12 "
            "meses quedaron exploratorios."
        )


def chapter_six() -> None:
    st.header("6. Aprendizaje supervisado")
    st.write(
        "ElasticNet fue seleccionado en Validación y comparado en Test con "
        "Persistencia, que usa el último precio conocido."
    )
    metrics = data_file(ASSETS / "final_test_metrics.csv")
    labels = {"Gasoil": "precio_gasoil", "Nafta": "precio_nafta"}
    fuel = st.selectbox("Combustible", list(labels))
    horizon = st.selectbox("Horizonte en meses", [1, 3])
    selected = metrics.loc[
        (metrics["target"] == labels[fuel]) & (metrics["horizon"] == horizon)
    ]
    if len(selected) != 1:
        st.error("Las métricas históricas no contienen una única fila para esta selección.")
        st.stop()
    row = selected.iloc[0]
    left, middle, right = st.columns(3)
    left.metric("MAE · ElasticNet", f"{row['model_MAE']:.1f} ARS/l")
    middle.metric("MAE · Persistencia", f"{row['persistence_MAE']:.1f} ARS/l")
    right.metric("Razón de MAE", f"{row['mae_ratio_vs_persistence']:.2f}")
    st.caption(
        f"Test histórico: {int(row['n_test_pairs'])} pares; fechas objetivo "
        f"{row['test_first_target_date']} a {row['test_last_target_date']}; "
        "precios nominales en ARS/litro."
    )
    st.write(
        f"Razón MAE modelo / Persistencia: **{row['mae_ratio_vs_persistence']:.2f}** "
        f"(IC 95%: {row['mae_ratio_ci95_low']:.2f}–"
        f"{row['mae_ratio_ci95_high']:.2f}). Un valor menor que 1 favorece al modelo."
    )
    st.warning(
        "Los cuatro intervalos incluyen 1. El Test ya fue consumido; estos "
        "resultados son retrospectivos y no son pronósticos actuales."
    )
    st.subheader("Precios observados y predicciones históricas")
    predictions = data_file(ASSETS / "final_test_predictions.csv")
    series = predictions.loc[
        (predictions["target"] == labels[fuel]) & (predictions["horizon"] == horizon),
        ["target_date", "actual", "predicted", "persistence"],
    ].copy()
    if series.empty:
        st.error("No hay predicciones históricas para la selección.")
        st.stop()
    series["target_date"] = pd.to_datetime(series["target_date"])
    series = series.rename(columns={
        "target_date": "Fecha objetivo", "actual": "Observado",
        "predicted": "ElasticNet", "persistence": "Persistencia",
    })
    st.line_chart(series.set_index("Fecha objetivo"), y_label="Precio nominal (ARS/litro)")
    st.caption(
        "Test histórico, enero de 2024–noviembre de 2025. "
        "La selección cambia la vista, no vuelve a entrenar el modelo."
    )
    st.subheader("Incertidumbre de la comparación")
    ratios = metrics.assign(
        Comparación=metrics["target"].map({"precio_gasoil": "Gasoil", "precio_nafta": "Nafta"})
        + " · " + metrics["horizon"].astype(str) + " mes(es)"
    )
    bars = alt.Chart(ratios).mark_rule(strokeWidth=3).encode(
        x=alt.X("mae_ratio_ci95_low:Q", title="Razón MAE frente a Persistencia"),
        x2="mae_ratio_ci95_high:Q",
        y=alt.Y("Comparación:N", sort=None, title=None),
        tooltip=[
            alt.Tooltip("Comparación:N"),
            alt.Tooltip("mae_ratio_vs_persistence:Q", title="Razón", format=".2f"),
            alt.Tooltip("mae_ratio_ci95_low:Q", title="Límite inferior", format=".2f"),
            alt.Tooltip("mae_ratio_ci95_high:Q", title="Límite superior", format=".2f"),
        ],
    )
    points = alt.Chart(ratios).mark_point(filled=True, size=90, color="#b45c36").encode(
        x="mae_ratio_vs_persistence:Q", y=alt.Y("Comparación:N", sort=None)
    )
    reference = alt.Chart(pd.DataFrame({"referencia": [1]})).mark_rule(
        strokeDash=[5, 5], color="#535b55"
    ).encode(x="referencia:Q")
    st.altair_chart(bars + points + reference, use_container_width=True)
    st.caption("IC 95% de la razón de MAE; la línea discontinua indica igualdad con Persistencia.")
    st.write(
        "El punto es la razón observada; la barra muestra su intervalo de confianza. "
        "Si incluye 1, la comparación no permite concluir una mejora clara. "
        "No es un intervalo de precios futuros."
    )
    with st.expander("Métricas y método"):
        st.dataframe(
            metrics[
                [
                    "target", "horizon", "n_train_pairs", "n_test_pairs",
                    "model_MAE", "persistence_MAE", "model_RMSE",
                    "persistence_RMSE", "model_SMAPE", "persistence_SMAPE",
                    "mae_ratio_vs_persistence", "mae_ratio_ci95_low",
                    "mae_ratio_ci95_high",
                ]
            ],
            hide_index=True,
            use_container_width=True,
        )
        st.write(
            "MAE y RMSE se expresan en ARS/litro; SMAPE en porcentaje. Los "
            "intervalos de la razón de MAE usan 2.000 remuestreos por bloques "
            "móviles de tres meses; no son intervalos de predicción futuros. "
            "Ridge, Random Forest y XGBoost también se compararon en desarrollo."
        )
        st.write(
            "ElasticNet predice cambios relativos: gasoil a un mes usa historia "
            "propia; las otras tres celdas incorporan otro combustible y calendario. "
            "Una corrida anterior de ventas y producción mejoró su referencia en "
            "4 de 16 casos y no es una selección final bajo este protocolo."
        )


def show_train_pca() -> None:
    st.subheader("Grupos de Train en una proyección PCA")
    projection = data_file(KMEANS / "kmeans_regime_train_pca.csv").copy()
    train_assignments = data_file(KMEANS / "kmeans_regime_train_assignments.csv")
    main_assignments = train_assignments.loc[
        (train_assignments["feature_set"] == "tres_variables")
        & (train_assignments["scaler"] == "standard")
        & (train_assignments["k"] == 3),
        ["fecha", "cluster"],
    ]
    projection = projection.merge(main_assignments, on="fecha", how="left", validate="one_to_one")
    if projection["cluster"].isna().any():
        st.error("Faltan asignaciones de Train para la proyección PCA.")
        st.stop()
    projection["fecha"] = pd.to_datetime(projection["fecha"])
    projection["Grupo"] = projection["cluster"].astype(int).astype(str)
    pca_chart = alt.Chart(projection).mark_point(filled=True, size=55, opacity=0.75).encode(
        x=alt.X("PC1:Q", title="PC1", scale=alt.Scale(zero=False)),
        y=alt.Y("PC2:Q", title="PC2", scale=alt.Scale(zero=False)),
        color=alt.Color("Grupo:N", scale=alt.Scale(
            domain=["0", "1", "2"], range=["#247a70", "#b45c36", "#7458a6"],
        )),
        shape=alt.Shape("Grupo:N"),
        tooltip=[
            alt.Tooltip("fecha:T", title="Mes", format="%Y-%m"),
            alt.Tooltip("Grupo:N"),
            alt.Tooltip("PC1:Q", format=".2f"),
            alt.Tooltip("PC2:Q", format=".2f"),
        ],
    ).properties(height=350)
    st.altair_chart(pca_chart, use_container_width=True)
    st.caption(
        "Candidato conjunto fijo: tres variables, Standard y k=3; 312 meses de Train "
        "(1995–2020). La selección de Validación no cambia este gráfico. PCA explica "
        "83,14% de la varianza; K-Means se ajustó en el espacio escalado original. "
        "Las etiquetas son arbitrarias."
    )


def chapter_seven() -> None:
    st.header("7. Aprendizaje no supervisado")
    st.write(
        "K-Means agrupa meses históricos según cambios de ventas y Brent. "
        "No pronostica precios ni demuestra regímenes económicos."
    )
    show_train_pca()
    candidates = {
        "Tres variables / Standard": "tres_variables_standard_k3",
        "Nafta + Brent / Standard": "solo_nafta_standard_k3",
        "Nafta + Brent / Robust": "solo_nafta_robust_k3",
    }
    choice = st.selectbox("Candidato congelado, k=3", list(candidates))
    annual = data_file(KMEANS / "kmeans_regime_validation_annual.csv")
    group = annual.loc[annual["candidate"] == candidates[choice]].sort_values("year")
    if group.empty:
        st.error("No hay asignaciones anuales para el candidato seleccionado.")
        st.stop()
    st.bar_chart(group.set_index("year")[["n_cluster_0", "n_cluster_1", "n_cluster_2"]])
    st.caption(
        "Asignaciones congeladas en Validación 2021–2023; 12 meses elegibles por año. "
        "Las etiquetas de cluster son arbitrarias y no comparables entre candidatos."
    )
    display = group[
        ["year", "n_eligible", "silhouette", "n_distance_exceeds_train_q95",
         "distance_exceeds_train_q95_share"]
    ].rename(columns={
        "year": "Año", "n_eligible": "Meses", "silhouette": "Silhouette",
        "n_distance_exceeds_train_q95": "Meses sobre q95 Train",
        "distance_exceeds_train_q95_share": "Proporción sobre q95 Train",
    })
    st.dataframe(display, hide_index=True, use_container_width=True)
    st.warning(
        "En 2021, entre 75% y 83% de asignaciones superaron el percentil 95 "
        "de distancias de Train. Un silhouette alto no demuestra cercanía a Train."
    )
    st.subheader("Distancia al centroide en Validación")
    assignments = data_file(KMEANS / "kmeans_regime_validation_assignments.csv")
    distances = assignments.loc[
        assignments["candidate"] == candidates[choice],
        ["fecha", "distance_to_centroid", "train_distance_q95"],
    ].copy()
    if distances.empty:
        st.error("No hay distancias históricas para el candidato seleccionado.")
        st.stop()
    distances["fecha"] = pd.to_datetime(distances["fecha"])
    distance_chart = alt.Chart(distances).mark_point(filled=True, size=65, color="#247a70").encode(
        x=alt.X("fecha:T", title="Mes de Validación"),
        y=alt.Y("distance_to_centroid:Q", title="Distancia al centroide", scale=alt.Scale(zero=True)),
        tooltip=[
            alt.Tooltip("fecha:T", title="Mes", format="%Y-%m"),
            alt.Tooltip("distance_to_centroid:Q", title="Distancia", format=".2f"),
            alt.Tooltip("train_distance_q95:Q", title="q95 de Train", format=".2f"),
        ],
    )
    q95_chart = alt.Chart(distances).transform_aggregate(
        q95="max(train_distance_q95)"
    ).mark_rule(color="#b45c36", strokeDash=[6, 4], strokeWidth=2).encode(y="q95:Q")
    st.altair_chart((distance_chart + q95_chart).properties(height=300), use_container_width=True)
    st.caption(
        "Candidato seleccionado · 36 meses de Validación (2021–2023). "
        "La línea indica el percentil 95 de distancias de Train; superarla señala "
        "lejanía relativa, no un error ni una prueba de régimen."
    )
    st.subheader("Estabilidad frente a ventanas de entrenamiento")
    stability = data_file(KMEANS / "kmeans_regime_train_expanding_stability.csv").copy()
    stability = stability.loc[stability["candidate"] == "tres_variables_standard_k3"].copy()
    if stability.empty:
        st.error("No hay resultados de estabilidad para el candidato conjunto.")
        st.stop()
    stability["Ventanas"] = (
        stability["train_end_a"].str[:4] + " frente a " + stability["train_end_b"].str[:4]
    )
    stability_chart = alt.Chart(stability).mark_bar(color="#247a70").encode(
        x=alt.X("ari:Q", title="Índice de Rand ajustado (ARI)", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("Ventanas:N", title="Cortes de entrenamiento", sort=None),
        tooltip=[
            alt.Tooltip("Ventanas:N"),
            alt.Tooltip("ari:Q", title="ARI", format=".3f"),
            alt.Tooltip("n_common_historical_months:Q", title="Meses comunes"),
        ],
    ).properties(height=160)
    st.altair_chart(stability_chart, use_container_width=True)
    st.caption(
        "Candidato conjunto fijo: comparación de asignaciones en 264 meses comunes "
        "(1995–2016). Un ARI más cercano a 1 indica mayor acuerdo, no validez económica."
    )
    with st.expander("Diseño y estabilidad"):
        st.write(
            "Se usaron cambios interanuales de ventas y mensuales de Brent; 312 "
            "meses completos de Train hasta 2020 y 36 de Validación hasta 2023. "
            "Sin imputación ni eliminación automática de extremos, se compararon "
            "tres conjuntos de variables, dos escaladores y k=1–5: 30 "
            "configuraciones, semilla 42 y 10 inicializaciones. "
            "El candidato conjunto k=3 tuvo silhouette 0,271. La variante nafta "
            "+ Brent con RobustScaler alcanzó 0,363, pero responde a otra geometría. "
            "Los tres grupos del candidato conjunto contienen 127, 97 y 88 "
            "meses. Su ARI fue 1 entre las semillas probadas; en ventanas "
            "expansivas varió aproximadamente entre 0,759 y 0,967 sobre 264 "
            "meses comunes. El Test desde 2024 no se usó; PCA es solo visualización."
        )
        st.subheader("Comparación exploratoria en Train")
        metric_choice = st.radio(
            "Métrica", ["Silhouette", "Inercia"], horizontal=True, key="kmeans_metric"
        )
        metrics = data_file(KMEANS / "kmeans_regime_train_metrics.csv").copy()
        metrics["Variables"] = metrics["feature_set"].map({
            "tres_variables": "Gasoil + nafta + Brent",
            "solo_gasoil": "Gasoil + Brent",
            "solo_nafta": "Nafta + Brent",
        })
        metrics["Escalador"] = metrics["scaler"].map({
            "standard": "Standard",
            "robust": "Robust",
        })
        metric_column = "silhouette" if metric_choice == "Silhouette" else "inertia"
        metrics = metrics.dropna(subset=[metric_column])
        metric_chart = alt.Chart(metrics).mark_line(point=True, strokeWidth=2.5).encode(
            x=alt.X("k_requested:O", title="Número de grupos (k)"),
            y=alt.Y(
                f"{metric_column}:Q", title=metric_choice,
                scale=alt.Scale(zero=metric_choice == "Inercia"),
            ),
            color=alt.Color("Variables:N", scale=alt.Scale(
                domain=["Gasoil + nafta + Brent", "Gasoil + Brent", "Nafta + Brent"],
                range=["#247a70", "#b45c36", "#7458a6"],
            )),
            strokeDash=alt.StrokeDash("Escalador:N"),
            tooltip=[
                alt.Tooltip("Variables:N"),
                alt.Tooltip("Escalador:N"),
                alt.Tooltip("k_requested:Q", title="k"),
                alt.Tooltip(f"{metric_column}:Q", title=metric_choice, format=".3f"),
                alt.Tooltip("n_train:Q", title="Meses Train"),
            ],
        ).properties(height=320)
        st.altair_chart(metric_chart, use_container_width=True)
        st.caption(
            "Train hasta 2020; silhouette no está definida para k=1. "
            "Las inercias no se comparan directamente entre escaladores ni conjuntos de variables."
        )
        profiles = data_file(KMEANS / "kmeans_regime_train_profiles.csv")
        main_profiles = profiles.loc[
            (profiles["feature_set"] == "tres_variables")
            & (profiles["scaler"] == "standard") & (profiles["k"] == 3),
            ["cluster", "n_months", "venta_gasoil_yoy_median",
             "venta_nafta_yoy_median", "petroleo_brent_internacional_mom_median"],
        ].copy()
        main_profiles = main_profiles.rename(columns={
            "cluster": "Grupo", "n_months": "Meses", "venta_gasoil_yoy_median": "Gasoil YoY",
            "venta_nafta_yoy_median": "Nafta YoY",
            "petroleo_brent_internacional_mom_median": "Brent MoM",
        })
        for column in ["Gasoil YoY", "Nafta YoY", "Brent MoM"]:
            main_profiles[column] = (main_profiles[column] * 100).round(2)
        st.write("Perfiles del candidato conjunto en Train: medianas de variación (%).")
        st.dataframe(main_profiles, hide_index=True, use_container_width=True)
def chapter_eight() -> None:
    st.header("8. Conclusiones y próximos pasos")
    st.write(
        "La evidencia disponible no justifica un modelo de pronóstico operativo. "
        "Persistencia es una referencia fuerte; la mejora observada para nafta "
        "requiere confirmación independiente. K-Means no confirmó estabilidad temporal."
    )
    st.subheader("Pendientes")
    st.markdown(
        "1. Investigar la cobertura y contrastar fuentes independientes.\n"
        "2. Corregir y probar la alineación de features y cobertura.\n"
        "3. Reservar un período nuevo e independiente y definir criterios de utilidad.\n"
        "4. Auditar fechas de publicación y unidades de las fuentes.\n"
        "5. Evaluar por separado una eventual prueba en sombra."
    )
    st.info("Una aplicación visual no convierte un estudio exploratorio en un modelo operativo.")


CHAPTERS = {
    "1. El desafío": chapter_one,
    "2. Los datos": chapter_two,
    "3. Cobertura": chapter_three,
    "4. EDA": chapter_four,
    "5. Preparación": chapter_five,
    "6. Supervisado": chapter_six,
    "7. No supervisado": chapter_seven,
    "8. Conclusiones": chapter_eight,
}

st.title("Mercado argentino de combustibles")
st.caption("DATOS · PRONÓSTICOS · AGRUPAMIENTO | Un recorrido por el estudio de 2026")
st.warning("Análisis exploratorio: no apto para decisiones operativas ni pronósticos actuales.")
chapter = st.sidebar.radio("Recorrido", list(CHAPTERS))
st.sidebar.caption("No se entrenan modelos ni se generan predicciones al abrir la aplicación.")
st.sidebar.markdown("**Fuentes:** Secretaría de Energía, datos.gob.ar, INDEC, BCRA y FRED/IMF.")
CHAPTERS[chapter]()
st.divider()
st.caption(
    "Fuentes: Secretaría de Energía, datos.gob.ar, INDEC, BCRA y FRED/IMF. "
    "Resultados de regresión: evaluación del 20 de octubre de 2026; "
    "K-Means: análisis hasta diciembre de 2023."
)
