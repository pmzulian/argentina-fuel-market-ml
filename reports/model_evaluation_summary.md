# Informe de evaluación de modelos de pronóstico

> **Documento histórico:** corresponde a una iteración anterior, no a la evaluación final del proyecto. Su comparación elige el mejor baseline observado en Test y utiliza un protocolo distinto. Para las conclusiones vigentes, consultar el [informe final](../INFORME_FINAL.md) y la evaluación del [pipeline de regresión](regression_delivery_pipeline.md).

**Fecha de ejecución:** 19 de octubre de 2026

**Fuente de resultados:** notebook `04_model_training_forecasting.ipynb` ejecutado sobre el dataset maestro generado el 19 de octubre de 2026.

## Resumen ejecutivo

El dataset maestro contiene **403 filas mensuales**, desde enero de 1993 hasta julio de 2026. Esto no significa que los 403 meses tengan un valor de precio minorista. En el maestro hay 146 meses con precio observado de gasoil y 140 de nafta. Después de aplicar el filtro de cobertura, quedan utilizables 87 y 88 meses, respectivamente.

La limitación, por tanto, no es principalmente el número de filas totales del maestro: es la **cobertura temporal de los targets de precios**. El archivo de la Secretaría de Energía registra cambios de precio por estación y producto, no una cotización obligatoria de todas las estaciones en cada mes. Las primeras observaciones aparecen en 2001, pero el volumen de reportes mensuales solo se vuelve suficiente y regular alrededor de 2017. Los meses sin reporte no se rellenan ni se arrastra el precio anterior, porque hacerlo inventaría observaciones.

Al exigir que el target del mes pronosticado supere el umbral de cobertura y que exista el rezago 1 necesario para pronosticar, quedan **11–20 ejemplos de entrenamiento** por cada precio y horizonte. Es una muestra demasiado pequeña para afirmar que los modelos ya sean aptos para producción.

### ¿Qué modelos parecen útiles?

En el Test temporal, siete de las ocho combinaciones de precio y horizonte obtienen menor SMAPE que el mejor baseline medido en Test. La excepción es **nafta a 1 mes**, donde la persistencia resulta mejor. Estos son resultados prometedores para continuar la investigación, pero **no prueban todavía utilidad operativa**: el Test tiene solamente 15–23 ejemplos por caso y la validación, 15–26.

Para la línea secundaria de demanda y producción, las victorias son mixtas: el modelo mejora el baseline en 4 de 16 casos, con una mejora apenas marginal para gasoil a 1 mes y producción de petróleo a 1 mes. En la mayoría de esos objetivos resulta preferible conservar el baseline actual.

## 1. Por qué 403 filas no equivalen a 403 precios

| Medida | Gasoil | Nafta |
|---|---:|---:|
| Filas mensuales del maestro | 403 | 403 |
| Meses con precio observado en el maestro | 146 | 140 |
| Meses observados bajo el umbral de cobertura del 80% | 59 | 52 |
| Meses observados que superan el umbral | 87 | 88 |
| Primer mes con precio observado | 2001-01 | 2001-07 |
| Último mes con precio en el maestro | 2026-07 | 2026-07 |

El maestro conserva todo el calendario hidrocarburífero desde 1993, y los campos de precio quedan nulos fuera de los meses disponibles. Los CSV de precios de surtidor son reportes de cambios de precio; que el archivo tenga millones de reportes no implica que haya una observación mensual para cada estación o que exista una serie mensual completa desde 1993.

Además, el filtro de cobertura marca muchos de los reportes históricos aislados como insuficientes. En la muestra actual, los meses de precio elegibles comienzan en 2017. No conviene quitar el filtro solo para aumentar el número de filas: primero habría que validar que la cobertura histórica baja no produce una mediana mensual sesgada.

### Ejemplos de entrenamiento, validación y prueba

El split se realiza según la **fecha objetivo** (`t+h`), no la fecha de origen (`t`). Las filas se cuentan después de:

1. excluir meses objetivo de cobertura insuficiente;
2. requerir el precio de referencia con rezago 1;
3. construir el target futuro al horizonte elegido;
4. descartar filas sin target futuro observado.

| Target | Horizonte | Train | Validación | Test |
|---|---:|---:|---:|---:|
| Gasoil | 1 mes | 18 | 26 | 23 |
| Gasoil | 3 meses | 15 | 24 | 23 |
| Gasoil | 6 meses | 16 | 19 | 21 |
| Gasoil | 12 meses | 11 | 16 | 15 |
| Nafta | 1 mes | 20 | 23 | 23 |
| Nafta | 3 meses | 17 | 22 | 23 |
| Nafta | 6 meses | 15 | 18 | 21 |
| Nafta | 12 meses | 11 | 15 | 15 |

Los horizontes largos no tienen necesariamente menos datos en Train: el filtro de target futuro y la fecha objetivo mueven observaciones entre particiones. Sin embargo, los valores indicados siguen siendo pequeños para entrenar modelos flexibles como boosting o Random Forest.

## 2. Modelos comparados y criterio

Para cada target y horizonte se compararon seis candidatos:

- XGBoost, LightGBM y Random Forest prediciendo directamente el nivel;
- los mismos tres modelos con sufijo `_delta`, que predicen el cambio desde el último precio conocido y luego lo suman a ese precio.

Los modelos candidatos se ajustan con Train y se elige el de menor **SMAPE en Validación**. El ganador se reentrena con Train + Validación y se evalúa en Test. El Test no se usa para escoger el algoritmo.

La columna “baseline” que aparece abajo es el mejor de cuatro baselines ingenuos medidos en Test (persistencia, estacionalidad y dos medias móviles). Es una comparación de referencia; como el mejor baseline se identifica con sus resultados de Test, debe interpretarse como el comparador ingenuo más fuerte observado en ese conjunto, no como una selección independiente hecha antes del Test.

La métrica para decidir si el ML agrega valor es la mejora relativa de SMAPE:

`100 × (1 − SMAPE_ML / SMAPE_baseline)`

Un resultado positivo indica menor error del modelo ML en esa prueba. No implica causalidad ni garantiza que el resultado se repita en nuevos períodos.

## 3. Resultados para el objetivo principal: precios minoristas

Los precios se expresan en ARS por litro para MAE/RMSE; SMAPE y MAPE son porcentajes. “Útil en esta prueba” significa que el modelo superó al baseline en Test, no que esté listo para producción.

| Target | Horizonte | Modelo elegido | n Train / Val / Test | SMAPE ML | SMAPE baseline | Mejora de SMAPE | Lectura |
|---|---:|---|---:|---:|---:|---:|---|
| Gasoil | 1 | LightGBM delta | 18 / 26 / 23 | 6,41% | 9,28% | +30,87% | Prometedor; muestra pequeña |
| Gasoil | 3 | LightGBM delta | 15 / 24 / 23 | 11,63% | 20,71% | +43,85% | Prometedor; muestra pequeña |
| Gasoil | 6 | Random Forest delta | 16 / 19 / 21 | 18,72% | 37,66% | +50,30% | Prometedor; muestra pequeña |
| Gasoil | 12 | LightGBM delta | 11 / 16 / 15 | 51,84% | 71,03% | +27,01% | Supera baseline, pero el error sigue alto |
| Nafta | 1 | XGBoost delta | 20 / 23 / 23 | 16,52% | 9,41% | −75,58% | **No útil frente al baseline** |
| Nafta | 3 | Random Forest delta | 17 / 22 / 23 | 12,75% | 21,82% | +41,56% | Prometedor; muestra pequeña |
| Nafta | 6 | LightGBM delta | 15 / 18 / 21 | 19,51% | 39,91% | +51,12% | Prometedor; muestra pequeña |
| Nafta | 12 | Random Forest delta | 11 / 15 / 15 | 48,72% | 75,56% | +35,52% | Supera baseline, pero el error sigue alto |

### Interpretación

- **No se observa un único algoritmo ganador:** LightGBM delta, Random Forest delta y XGBoost delta ganan en horizontes distintos. No debe elegirse un algoritmo para todo el problema solo por estos resultados.
- **Gasoil:** los cuatro modelos elegidos superan el baseline en Test. A 12 meses, aun así, el SMAPE es 51,84%, demasiado alto para considerar precisas las predicciones.
- **Nafta:** el baseline de persistencia es mejor a 1 mes. El ML supera al baseline a 3, 6 y 12 meses, pero a 12 meses conserva un SMAPE de 48,72%.
- Las aparentes mejoras en horizontes largos deben tratarse con especial cautela: solo hay 15 ejemplos de Test para horizonte 12.

## 4. Resultados secundarios: ventas y producción

| Target | Horizonte | Modelo elegido | SMAPE ML | SMAPE baseline | Mejora | Lectura |
|---|---:|---|---:|---:|---:|---|
| Venta de gasoil | 1 | Random Forest delta | 4,22% | 4,39% | +3,93% | Mejora marginal |
| Venta de gasoil | 3 | Random Forest delta | 6,77% | 4,39% | −54,14% | No supera baseline |
| Venta de gasoil | 6 | LightGBM delta | 4,91% | 4,39% | −11,87% | No supera baseline |
| Venta de gasoil | 12 | Random Forest delta | 5,07% | 4,84% | −4,82% | No supera baseline |
| Venta de nafta | 1 | LightGBM delta | 3,23% | 4,37% | +25,93% | Mejora en esta prueba |
| Venta de nafta | 3 | LightGBM delta | 8,97% | 4,37% | −105,43% | No supera baseline |
| Venta de nafta | 6 | LightGBM delta | 6,41% | 4,37% | −46,69% | No supera baseline |
| Venta de nafta | 12 | Random Forest nivel | 6,62% | 3,72% | −78,15% | No supera baseline |
| Producción de petróleo | 1 | Random Forest delta | 8,00% | 8,11% | +1,44% | Mejora marginal |
| Producción de petróleo | 3 | XGBoost delta | 12,70% | 10,79% | −17,71% | No supera baseline |
| Producción de petróleo | 6 | Random Forest delta | 16,79% | 15,53% | −8,12% | No supera baseline |
| Producción de petróleo | 12 | XGBoost nivel | 24,51% | 20,56% | −19,22% | No supera baseline |
| Producción de gas | 1 | XGBoost delta | 9,12% | 7,39% | −23,45% | No supera baseline |
| Producción de gas | 3 | Random Forest delta | 11,35% | 10,55% | −7,53% | No supera baseline |
| Producción de gas | 6 | XGBoost delta | 15,25% | 15,62% | +2,37% | Mejora marginal |
| Producción de gas | 12 | LightGBM delta | 19,21% | 22,74% | +15,55% | Mejora, requiere confirmación |

En conjunto, no hay evidencia consistente de que los modelos de ML superen los baselines para todos los targets secundarios. La persistencia/estacionalidad sigue siendo difícil de superar.

## 5. Features usadas para predecir los precios

Los artefactos guardados de los modelos de precio contienen **97 columnas de entrada** por fila. La estructura es la misma para `precio_gasoil` y `precio_nafta`, y para los cuatro horizontes:

### A. Calendario del mes objetivo: 7 features contemporáneas conocidas de antemano

- `mes`, `trimestre`, `anio`;
- `mes_sin`, `mes_cos`, `trimestre_sin`, `trimestre_cos`.

Estas features corresponden al mes pronosticado (`t+h`), no al mes de origen. Son válidas porque el calendario futuro se conoce al emitir el pronóstico.

### B. Lags: 84 features

Se generan los lags de **1, 3, 6 y 12 meses** para cada una de estas 21 series:

**Targets principales y series de mercado (6):**

- `precio_gasoil`, `precio_nafta`;
- `venta_gasoil`, `venta_nafta`;
- `produccion_petroleo`, `produccion_gas`.

**Indicadores externos, precios internos e indicadores macroeconómicos seleccionados (15):**

- `petroleo_brent_internacional`, `petroleo_wti_internacional`;
- `ipc_nivel_general`, `inflacion_mensual_pct`;
- `tipo_cambio_mayorista_promedio_ars_usd`;
- `precio_gas_interno`, `precio_crudo_interno`;
- actividad de extracción de petróleo y gas natural;
- cultivos en general y cría de animales;
- extracción de minerales metalíferos no ferrosos;
- producción y procesamiento de alimentos, productos lácteos, productos de molinería y otros productos alimenticios.

Los nombres de las ocho series sectoriales en el dataset tienen prefijos/códigos de series de datos.gob.ar; la descripción anterior identifica su contenido.

**Importante:** los lags de los precios minoristas respetan el filtro de cobertura: un precio en un mes de baja cobertura se trata como ausente y no se utiliza como historia. Los indicadores de cobertura y cantidad de estaciones se guardan en el maestro para auditoría, pero no entran como predictores.

### C. Resumen de historia del precio objetivo: 6 features

Para el precio que se está pronosticando se agregan:

- media móvil de 3, 6 y 12 meses (`*_ma_3`, `*_ma_6`, `*_ma_12`);
- desvío estándar móvil de 3, 6 y 12 meses (`*_std_3`, `*_std_6`, `*_std_12`).

Todas las ventanas se desplazan un período; por tanto, solo resumen historia anterior al origen. Total: **7 calendario + 84 lags + 6 estadísticas móviles = 97 features**.

### Qué no debe interpretarse como “selección de features”

El flujo actual no limita el modelo a una pequeña lista elegida por importancia o por validación. Incluye los lags de las seis series core más 15 series numéricas externas priorizadas por nombre y orden de columnas del maestro. Es una regla de construcción programada en `prepare_features_and_targets`, no una selección estadística definitiva. La lista SHAP de horizonte 1 es una explicación posterior del modelo entrenado; no seleccionó las entradas ni demuestra causalidad.

Entre las features con mayor |SHAP| medio para horizonte 1 en esta ejecución:

- **Gasoil:** `produccion_gas_lag_12`, `precio_gasoil_std_3`, `inflacion_mensual_pct_lag_3`, `precio_gasoil_lag_3`, `precio_crudo_interno_lag_3`.
- **Nafta:** `precio_gasoil_lag_1`, `precio_gasoil_lag_3`, `precio_gasoil_lag_6`, `precio_gasoil_lag_12`, `mes`.

SHAP resume cuánto contribuyeron esas variables a las predicciones de este modelo y muestra asociaciones, no causas. La importancia de nafta en los rezagos del precio de gasoil merece una revisión con más datos, otras ventanas y validación robusta.

## 6. Conclusiones y próximos pasos

1. **El tamaño del maestro no es el tamaño de muestra del precio.** Hay 403 fechas, pero solo 87 meses de gasoil y 88 de nafta que superan el filtro de cobertura; los lags y el horizonte reducen aún más las filas modelables.
2. **No se recomienda un modelo operativo todavía.** Aunque el ML mejora siete de ocho comparaciones de precio, las particiones pequeñas y los errores a 12 meses dejan alta incertidumbre.
3. **La utilidad depende del target y horizonte.** En esta ejecución la persistencia es preferible para nafta a 1 mes y para la mayoría de las predicciones secundarias; los ML seleccionados son candidatos prometedores para los otros horizontes de precio.
4. **Revisar el umbral con conocimiento de la fuente.** Antes de bajarlo, comparar cuántas estaciones/productos reportan por mes y validar que los meses iniciales no estén dominados por unas pocas estaciones. No sustituir faltantes con el último precio conocido.
5. **Mantener separados los productos por grado en análisis futuros.** Los targets actuales combinan gasolina súper/premium y gasoil grados 2/3 en medianas de familia. El informe de cobertura y la EDA por grado permiten evaluar si esta agregación oculta comportamientos distintos.
6. **Usar validación walk-forward y ventanas temporales**, elegir el baseline y el modelo sin consultar el Test final, y volver a evaluar cuando haya más meses de cobertura confiable.

## Archivos de resultados reproducibles

- Maestro: `data/datasets/dataset_ml_hidrocarburos.csv`.
- Resumen de métricas: `reports/metrics/model_performance_summary.csv`.
- Importancias SHAP de horizonte 1: `reports/metrics/feature_importance.csv`.
- Artefactos de modelos: `models/modelo_{target}_h{horizonte}.joblib`.
- Implementación de features: `src/features/forecasting.py`.
- Entrenamiento y partición temporal: `src/models/train.py`.
