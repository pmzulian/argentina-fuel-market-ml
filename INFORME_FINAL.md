# Informe final: análisis del mercado argentino de hidrocarburos y combustibles

**Alcance:** estudio retrospectivo y exploratorio. La evaluación final de precios se realizó el 20 de octubre de 2026; el análisis de K-Means se completó el 16 de noviembre de 2026. Las fuentes y sus fechas de corte no son idénticas.

## Resumen ejecutivo

Este trabajo integra información de hidrocarburos, precios minoristas, indicadores macroeconómicos y petróleo internacional para describir el mercado argentino y evaluar si es posible anticipar precios de combustibles. Se trabajó sobre dos preguntas diferentes: si un modelo supervisado puede mejorar un pronóstico sencillo y si el aprendizaje no supervisado permite describir meses con características similares.

La principal dificultad es la **cobertura desigual**. El panel maestro auditado contiene 403 meses, pero solo una parte tiene precios minoristas observados y suficientes reportes de estaciones. Para el pronóstico de nafta y gasoil se eligieron modelos ElasticNet mediante validación temporal y se compararon con Persistencia en un Test posterior. En ese Test, Persistencia obtuvo menor error para gasoil; ElasticNet obtuvo menor error para nafta, pero la muestra es pequeña y la incertidumbre es amplia. **No hay evidencia suficiente para recomendar un modelo de pronóstico operativo.**

K-Means identificó grupos descriptivos de meses según cambios de ventas y Brent. Sin embargo, las pruebas temporales y de estabilidad no confirman regímenes mensuales estables. La [presentación interactiva](app/) permite recorrer los resultados sin entrenar modelos ni generar pronósticos nuevos.

## 1. Objetivo del estudio

La pregunta central es: **¿permiten los datos históricos disponibles comprender el mercado de combustibles argentino y mejorar pronósticos de precios frente a una referencia sencilla?**

El objetivo principal es pronosticar por separado la mediana mensual del precio minorista de nafta y de gasoil, en pesos argentinos corrientes por litro. La nafta combina reportes de súper y premium; el gasoil, grados 2 y 3. La mediana es no ponderada por volumen de ventas: describe los reportes disponibles, no necesariamente el precio pagado por un consumidor representativo.

Como objetivos complementarios se exploraron las ventas nacionales de ambos combustibles y la producción de petróleo y gas. También se investigó si meses con cambios similares de ventas y del precio internacional del petróleo pueden agruparse. Esta última pregunta es descriptiva, no un pronóstico.

## 2. Datos recopilados e integración

| Fuente | Información utilizada | Precaución principal |
|---|---|---|
| [Secretaría de Energía: hidrocarburos](https://www.economia.gob.ar/catalogo-sspmi/nuevo_dataset/hidrocarburos.csv) | Ventas, producción y otras series sectoriales. | Las series tienen distintas coberturas y unidades; las ventas nacionales se reconstruyen a partir de registros provinciales. |
| [Precios en Surtidor](https://datos.energia.gob.ar/dataset/precios-en-surtidor) | Reportes de precios por estación, producto y fecha. | Son reportes de cambios, no un relevamiento completo y constante de todas las estaciones. |
| [Series de Tiempo de datos.gob.ar](https://apis.datos.gob.ar/series/) | Indicadores económicos y sectoriales mensuales. | La cobertura y la fecha de publicación difieren entre series. |
| INDEC y BCRA | IPC nacional y tipo de cambio mayorista. | La fecha del dato no garantiza que estuviera publicado en el origen del pronóstico. |
| [FRED / IMF](https://fred.stlouisfed.org/) | Referencias internacionales mensuales Brent y WTI. | No son precios minoristas argentinos. |

El maestro auditado tiene **403 filas mensuales y 61 variables**, entre enero de 1993 y julio de 2026. El calendario es continuo, pero las variables no tienen observaciones en todos esos meses. Los faltantes se mantienen como tales, no como ceros.

Para precios se retuvo el último reporte diurno válido de cada estación y producto en cada mes; luego se calcularon medianas por grado y por familia. No se arrastraron precios anteriores para completar meses sin reportes. La auditoría minorista posterior llega a **septiembre de 2026**, último mes completo de esa descarga; el maestro usado en el estudio llega hasta julio. Son snapshots distintos y sus conteos no deben intercambiarse.

## 3. Análisis exploratorio de datos

### Ventas, producción y variables económicas

Se revisaron tipos, fechas, duplicados, faltantes, unidades y granularidad. Se analizaron ventas por producto y territorio y producción nacional, preservando los meses sin registro. La integración mensual permitió estudiar junto a ellas series económicas y precios internacionales, sin asumir que una correlación implique causalidad.

La cobertura de las fuentes macroeconómicas es parcial y heterogénea. Por ejemplo, el IPC nacional integrado comienza en diciembre de 2016, mientras que el panel general comienza en 1993. La coincidencia de fechas en una tabla tampoco asegura disponibilidad en tiempo real.

### Precios y cobertura

En la auditoría hasta septiembre de 2026 se observaron precios en **148 meses de gasoil y 142 de nafta**. La cantidad de estaciones reportantes cae marcadamente desde mediados de 2025; no puede determinarse solo con este archivo si la caída refleja menor participación o una limitación de la descarga. Por ello, los valores recientes deben interpretarse con cautela.

Para el EDA se definió una referencia provisional de cobertura por familia: el **80 % de la mediana** de estaciones reportantes en los meses observados del desarrollo hasta 2023. Esto equivale a mínimos enteros de 842 estaciones para gasoil y 1.235 para nafta. Para una variación mensual, ambos meses deben alcanzar la referencia. No es una prueba de representatividad nacional ni un criterio universal; los gráficos también conservan observaciones de baja cobertura.

Esta referencia descriptiva **no es la regla del modelo final**: la evaluación congeló `flag_legacy`, basada en el 80 % de la media de estaciones del calendario completo. La diferencia y su posible dependencia de información posterior limitan la interpretación del experimento.

![Cobertura de estaciones por familia](app/assets/regression_eda_station_coverage.png)

*Cobertura de la auditoría de precios: la cantidad de reportantes cambia con el tiempo y no mide por sí sola la representatividad nacional.*

### Variaciones y valores extremos

Los cambios mensuales ayudan a distinguir niveles altos de precios de aumentos abruptos y a revisar si un salto coincide con una cobertura reducida. En el histórico aparecen extremos de 2002 y 2014 con una sola estación; se conservan como observaciones de baja cobertura, no como errores demostrados. En diciembre de 2023 se observa un aumento generalizado en los reportes examinados.

![Variaciones mensuales de precios](app/assets/regression_eda_monthly_changes.png)

*Histórico completo con escala simétrica logarítmica y vista lineal desde 2017. Los puntos de baja cobertura se muestran para contextualizar los extremos. Precios nominales; no se aplicó deflactación.*

El análisis no encontró evidencia robusta de estacionalidad por mes calendario: hay pocos cambios elegibles en cada mes. Los gráficos describen lo ocurrido; no prueban qué causó cada variación.

## 4. Ingeniería y selección de variables

Se construyeron variables de calendario, rezagos de 1, 3, 6 y 12 meses, medias y desvíos móviles, cambios mensuales e interanuales y tasas de crecimiento históricas. Las ventanas se desplazaron para evitar utilizar información futura. El calendario del mes objetivo puede conocerse de antemano; las variables de mercado y macroeconómicas se trataron con rezagos. Aun así, las fechas reales de publicación deben auditarse antes de simular un uso operativo.

Una selección exploratoria comparó 57 series exógenas con los objetivos secundarios de ventas y producción, usando correlaciones con distintos rezagos y un mínimo de 60 observaciones pareadas. Ese ranking genera hipótesis; no demuestra causalidad ni representa la selección final para precios de surtidor.

Para los precios se evaluaron bloques de variables: historia del precio propio, precio del otro combustible, calendario y grupos de variables externas. La imputación y el escalado se ajustaron dentro de cada ventana de entrenamiento. La comparación incremental no mostró mejoras consistentes al añadir bloques exógenos a la historia del precio propio. Esto no demuestra que esas variables carezcan de valor económico.

## 5. Aprendizaje supervisado: pronóstico de precios

### Protocolo y elección

Se utilizó regresión porque el objetivo es un **precio numérico continuo**, no una categoría. Los horizontes elegidos para la evaluación final fueron de uno y tres meses; los de seis y doce meses quedaron exploratorios por insuficiencia de validación.

La división se realizó según la **fecha objetivo** del pronóstico. El desarrollo usó entrenamiento hasta 2020 y ventanas de validación expansivas para 2021–2023. Un *fold* es una ventana que ajusta con el pasado y evalúa en un período posterior: en este caso solo 2022 y 2023 alcanzaron el mínimo de observaciones para las configuraciones finales. Se congelaron modelo, variables, cobertura y baseline antes de evaluar el Test desde enero de 2024.

Se compararon Persistencia y medias móviles con Ridge, ElasticNet, Random Forest y XGBoost en búsquedas acotadas. Persistencia repite el último precio conocido y sirve como referencia exigente: un modelo complejo debe aportar valor frente a ella. Los árboles no cumplieron el criterio de mejora y consistencia definido para justificar su complejidad. Se seleccionó **ElasticNet**, regresión lineal regularizada que predice el cambio relativo respecto del último precio conocido; en una configuración se usó solo la historia propia y en las otras tres se añadieron el otro combustible y calendario.

### Test retrospectivo

La evaluación final se realizó una vez sobre fechas objetivo de enero de 2024 a noviembre de 2025. Un par es un pronóstico alineado con el valor observado de su fecha objetivo; hay 23 pares de Test por combinación. El MAE es el error absoluto promedio: cuanto menor, mejor. La razón divide el MAE del modelo por el de Persistencia; una razón menor que 1 favorece al modelo.

| Combustible | Horizonte | Pares Train / Test | MAE ElasticNet | MAE Persistencia | Razón | IC del 95 % de la razón |
|---|---:|---:|---:|---:|---:|---:|
| Gasoil | 1 mes | 44 / 23 | 119,0 | 106,4 | 1,12 | 0,72–2,23 |
| Gasoil | 3 meses | 39 / 23 | 223,8 | 206,4 | 1,08 | 0,72–2,34 |
| Nafta | 1 mes | 43 / 23 | 82,4 | 100,6 | 0,82 | 0,49–1,57 |
| Nafta | 3 meses | 39 / 23 | 163,7 | 207,8 | 0,79 | 0,51–1,31 |

*MAE en ARS corrientes por litro. Datos: [métricas](app/assets/final_test_metrics.csv) y [predicciones alineadas](app/assets/final_test_predictions.csv) de la evaluación histórica.*

El **intervalo de confianza del 95 %** se estimó con 2.000 remuestreos bootstrap por bloques móviles de tres meses. Resume la incertidumbre de la razón de errores bajo ese procedimiento, preservando parcialmente la dependencia temporal. No es una banda de precios futuros ni significa que exista un 95 % de probabilidad de ganar. Todos los intervalos incluyen 1, el valor de igualdad de errores: los datos no permiten afirmar una mejora concluyente frente a Persistencia.

![Razón de MAE e intervalos de confianza](app/assets/final_test_razones_ic.png)

*La línea de referencia 1 representa igualdad de MAE con Persistencia. Los intervalos son amplios por la muestra y el período disponibles.*

En gasoil, ElasticNet tuvo mayor MAE en ambos horizontes y ganó en aproximadamente el 48 % de las fechas. En nafta obtuvo menor MAE, pero ganó en aproximadamente el 57 % y los intervalos incluyen la ausencia de mejora. Los errores fueron mayores que en Validación, en un contexto de precios nominales y variaciones diferentes; esto advierte sobre la dificultad de generalizar, sin atribuir causalidad a un único evento.

El protocolo de conteo identificó **26 pares posibles**, pero el constructor de features conservó 23 por una desalineación de la regla de cobertura después de descartar filas. Se reportan los 23 efectivamente evaluados. No se corrigió retroactivamente la muestra tras abrir Test; debe revisarse con pruebas en una nueva iteración y un período independiente. El Test ya fue consumido y no debe reutilizarse para seleccionar nuevas configuraciones.

El [notebook 04](notebooks/04_model_training_forecasting.ipynb) conserva una corrida exploratoria anterior con otro conjunto de variables y protocolo. Sus resultados no son directamente comparables con esta evaluación final.

## 6. Aprendizaje no supervisado: K-Means

K-Means se usó para agrupar meses por similitud, sin etiquetas conocidas. No predice precios ni valida por sí mismo la existencia de estados económicos. Se trabajó con variaciones interanuales de ventas de gasoil y nafta y variaciones mensuales de Brent; los precios minoristas se excluyeron por su cobertura limitada en Train.

Se compararon configuraciones con distintas variables, escaladores y números de grupos. Para la matriz conjunta se tomó **k=3 como candidato provisional**, por ofrecer grupos relativamente balanceados y una separación comparable con opciones cercanas, sin el aumento de complejidad y los grupos pequeños que aparecieron con otros valores. El silhouette mide separación geométrica, pero un valor mayor no certifica que los grupos sean regímenes reales. PCA se usó solo para visualizar, no para ajustar K-Means.

![Proyección de los grupos de K-Means](app/assets/kmeans_train_pca_grupos.png)

*Proyección descriptiva de los 312 meses completos de Train, 1995–2020. Los nombres numéricos de los grupos son arbitrarios.*

Los centroides y escaladores se ajustaron hasta 2020; luego se asignaron los 36 meses de 2021–2023 sin reajuste. Para el candidato conjunto, **13 de 36** meses superaron el percentil 95 de distancia de Train a su centroide, principalmente en 2021. Las asignaciones fueron estables frente a semillas, pero cambiaron al modificar variables o ampliar ventanas de entrenamiento.

![Estabilidad temporal de K-Means](app/assets/kmeans_validacion_estabilidad.png)

*Distancias de Validación a los centroides congelados y acuerdo entre asignaciones de Train al ampliar la ventana de ajuste; una separación visual no garantiza estabilidad fuera de muestra.*

La conclusión es que los grupos sirven para describir semejanzas retrospectivas, pero **no se confirmaron regímenes mensuales estables**. No se eligió un ganador general ni se incorporaron estas etiquetas al pronóstico supervisado. El análisis K-Means no utilizó el período de Test de precios desde 2024.

## 7. Conclusiones y próximos pasos

El proyecto muestra un recorrido completo desde fuentes heterogéneas hasta una evaluación temporal con referencias simples y límites explícitos. El resultado más importante no es un algoritmo ganador: es que **la evidencia disponible no justifica un pronóstico operativo ni regímenes económicos estables**. La posible mejora de ElasticNet para nafta necesita más observaciones y evaluación independiente; Persistencia continúa siendo una referencia relevante.

Para continuar el trabajo:

1. Investigar la caída de cobertura y contrastar el análisis por grado y familia, sin confundir número de reportantes con representatividad.
2. Corregir y probar la alineación entre cobertura, features y fechas objetivo antes de una nueva evaluación.
3. Auditar fechas de publicación y unidades de las fuentes para determinar qué información estaba disponible en cada origen.
4. Definir un período final nuevo e independiente; no utilizar el Test ya observado para elegir modelos o umbrales.
5. Si se amplían ventas, producción o K-Means, evaluarlos como estudios separados y no interpretar asociaciones como causalidad.

## 8. Material para revisar el trabajo

- [README del proyecto](README.md): instalación, fuentes y recorrido técnico.
- [Presentación retrospectiva en Streamlit](app/README.md): ejecución y procedencia de los snapshots.
- [Índice de informes y resultados](reports/README.md): evidencia de validación, evaluación final y artefactos históricos.
- Notebooks: [EDA de hidrocarburos](notebooks/01_exploratory_data_analysis.ipynb), [integración macroeconómica](notebooks/02_macroeconomic_integration.ipynb), [ingeniería de variables](notebooks/03_feature_engineering_selection.ipynb), [modelado exploratorio](notebooks/04_model_training_forecasting.ipynb), [K-Means](notebooks/05_unsupervised_kmeans_regimes.ipynb) y [EDA de precios](notebooks/retail_fuel_prices_eda.ipynb).
- [Métricas finales](app/assets/final_test_metrics.csv), [predicciones finales](app/assets/final_test_predictions.csv) y [resultados procesados de K-Means](data/processed/).

La presentación lee resultados guardados, no ejecuta el Test. La [especificación congelada](reports/metrics/final_model_spec.json) y los resultados documentan la evaluación, pero no incluyen todas las fuentes originales grandes ni garantizan por sí solos su reproducción exacta desde un clon. No se recomienda volver a abrir el Test para preparar la presentación.
