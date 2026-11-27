# Pipeline para completar la entrega de regresión

> **Registro histórico de trabajo:** este documento conserva el plan inicial, decisiones y resultados sucesivos. Las secciones de planificación y la tabla de estado inicial reflejan lo que se sabía antes de la evaluación final; expresiones como «Test intacto» se refieren a ese momento. El Test ya fue evaluado y no debe reutilizarse para seleccionar modelos. Para el estado y las conclusiones actuales, consultar el [informe final](../INFORME_FINAL.md).

## Propósito y alcance acordado

El problema del proyecto es de **regresión**: estimar el precio minorista futuro, en ARS/litro, de nafta y gasoil. No se construirá un clasificador ni se convertirán los precios en etiquetas de subida/bajada, porque eso cambiaría la pregunta de investigación y no hay un requisito de negocio que lo justifique.

El objetivo inmediato no es declarar ganador a un modelo con la evidencia disponible. Es completar un proceso reproducible que:

1. investigue fuentes que puedan ampliar la serie de precios observados;
2. valide e integre datos sin inventar valores faltantes;
3. compare modelos con referencias simples;
4. ajuste hiperparámetros con validación temporal;
5. mida una sola vez el resultado final en un período no usado para decisiones;
6. documente cuándo la evidencia basta —o no— para recomendar un modelo.

## Situación de partida verificada

- El maestro tiene 403 fechas mensuales entre 1993 y julio de 2026, pero ello no equivale a 403 precios minoristas.
- En el maestro actual hay 146 meses observados de `precio_gasoil` y 140 de `precio_nafta`. Al aplicar el filtro de cobertura del 80%, quedan 87 y 88, respectivamente.
- Tras exigir historial y un target futuro observado, los casos de precios usados en la partición actual tienen solamente 11–20 ejemplos de Train, 15–26 de Validación y 15–23 de Test, según objetivo y horizonte.
- Los modelos utilizan 97 columnas de entrada. Con tan pocos ejemplos, la flexibilidad de boosting/Random Forest y la cantidad de predictores hacen que la varianza y el sobreajuste sean riesgos importantes.
- El informe de referencia y resultados ejecutados está en [`model_evaluation_summary.md`](./model_evaluation_summary.md).
- Ya existe un pipeline de ingestión desde el CSV histórico de Precios en Surtidor y agregación mensual a familias. El reto es que los reportes históricos son esparsos; el tamaño del CSV fuente (millones de filas) no corrige la falta de observaciones mensuales representativas.

Las cifras anteriores son una fotografía del dataset y los artefactos usados en esa ejecución; deberán actualizarse al cambiar los datos o el criterio de cobertura.

## Pipeline de trabajo propuesto

El pipeline debe ejecutarse en este orden. Cada etapa tiene una salida comprobable y un criterio de avance.

### Etapa 1 — Descubrir y auditar fuentes nuevas de precios

**Objetivo:** encontrar, si existe, información adicional que amplíe las series históricas de precios minoristas comparables.

#### Auditoría realizada el 19-10-2026

Se revisaron los metadatos del catálogo de la Secretaría de Energía y los recursos descargables candidatos. Para comprobar cobertura se inspeccionaron los CSV y XLSX públicos en memoria; no se guardaron copias ni se integraron nuevas columnas al maestro.

**Fuente minorista actual.** El catálogo de [Precios en Surtidor — Resolución 314/2016](https://datos.energia.gob.ar/dataset/precios-en-surtidor) declara precios minoristas reportados por estaciones en AR$/litro y CC-BY-4.0. Tiene tres recursos: precios vigentes, un único CSV histórico (actualizado el 17-10-2026 al consultar) y la aplicación de consulta. No se encontró un segundo recurso histórico independiente que amplíe el ya descargado; sumar el archivo vigente o la aplicación sin deduplicación no constituye una serie adicional.

La descarga local refrescada cubre 2001-01 a 2026-10 (310 meses calendario), pero octubre de 2026 es parcial: el último reporte minorista válido encontrado es del 17-10-2026. Hasta el último mes completo (2026-09), hay 309 meses calendario, con precios observados en 148 meses de gasoil y 142 de nafta; los restantes 161 y 167 meses no tienen precio observado. El maestro preexistente, limitado por la serie de hidrocarburos hasta 2026-07, no se reconstruyó en esta actualización; sus conteos 146/140 y 87/88 meses elegibles pertenecen a ese snapshot anterior y no deben mezclarse con las auditorías minoristas nuevas.

| Fuente y ficha | Cobertura comprobada | Unidad / granularidad | Acceso y licencia declarada | Decisión |
|---|---|---|---|---|
| [Precios en planta por reventa a estaciones](https://datos.energia.gob.ar/dataset/precios-en-planta-res-s-e-606-2003) — Secretaría de Energía, Dirección Nacional de Economía de Hidrocarburos | CSV inspeccionado: 18.323 filas, 164 meses consecutivos entre 2013-01 y 2026-08 | Precio en planta por mes, empresa/planta, producto, provincia/localidad; incluye volumen. Precio expresado como $/litro y volumen en m³ | Descarga CSV; el catálogo declara CC-BY-4.0. El dataset describe declaraciones de comercializadores sujetos a la Res. SE 606/2003 y Ley 23.966 | **Aceptar como predictor mayorista candidato para Etapa 2**, no como target minorista. Es la fuente adicional más directamente relevante: producto y mes permiten comparar con los precios minoristas, pero no cubre antes de 2013. Verificar retraso de publicación y agregación por canal/producto antes de usarla en pronósticos |
| [Precios en planta por canales de comercialización](https://datos.energia.gob.ar/dataset/precios-en-planta-res-s-e-606-2003) — mismo organismo | CSV inspeccionado: 6.425 filas, 164 meses consecutivos entre 2013-01 y 2026-08 | Precio y volumen mensual por empresa/planta/producto y canal (venta directa, distribuidores, mayoristas, exportación, otros); $/litro y m³ | Descarga CSV; CC-BY-4.0 declarada en la misma ficha | **Usar como contraste o alternativa mayorista**; menos específico que reventa a EESS para el target minorista. No concatenar con el recurso de reventa: son canales/registros distintos |
| [Precio Internacional (PI) del petróleo crudo](https://datos.energia.gob.ar/dataset/precio-internacional-pi-del-petroleo-crudo) — Secretaría de Energía | XLSX vigente inspeccionado: 77 meses con fecha entre 2020-05 y 2026-09 | Precio regulatorio en U$S/barril, con fecha de publicación y fecha de vigencia; la ficha marca periodicidad mensual | XLSX; CC-BY-4.0 declarada. La ficha ofrece además un recurso histórico bajo Res. MEyFP 1077/2014, separado del vigente bajo Decreto 488/2020 | **Candidato secundario de predictor / contraste**, no precio minorista ni benchmark spot. Tratar el cambio normativo como posible quiebre; no concatenar versiones hasta auditar definiciones, solapamiento y continuidad |
| [Precio de exportación de petróleo crudo](https://datos.energia.gob.ar/dataset/precio-de-exportacion-de-petroleo-crudo) — Secretaría de Energía | XLSX inspeccionado: 30 observaciones mensuales entre 2019-01 y 2021-06 | Encabezados distinguen precio FOB por tipo de crudo y precio de mercado interno; US$/barril | XLSX; CC-BY-4.0 declarada | **Solo contraste exploratorio** por su cobertura corta y antigua; no extiende el target ni es una serie larga de predictor |
| [BCRA Estadísticas Monetarias v4.0, variable 5](https://api.bcra.gob.ar/estadisticas/v4.0/Monetarias/5) | API respondió correctamente el 19-10-2026; la respuesta trae cotizaciones diarias recientes | Tipo de cambio mayorista ARS/USD; API JSON | API REST pública. No se encontró una licencia explícita en el endpoint consultado | **No es una fuente nueva para el proyecto:** el código actual ya consume esa variable del BCRA para construir el tipo de cambio mayorista mensual |
| [BCRA Estadísticas Cambiarias v1.0](https://api.bcra.gob.ar/estadisticascambiarias/v1.0/Maestros/Divisas) | Catálogo de divisas activo; endpoint de cotizaciones USD devolvió datos diarios del 01 al 19-10-2026 | Cotizaciones diarias por moneda | API REST pública, sin clave en las consultas probadas; licencia no especificada en las respuestas consultadas | **No incorporar por ahora:** fuente de cotización distinta que puede solapar el USD/ARS existente; comparar definición, historia y cobertura solo si se detecta una brecha concreta |
| [Precios Claros — SEPA mayoristas](https://datos.produccion.gob.ar/dataset/precios-claros-sepa-mayoristas) | La ficha inspeccionada corresponde a alimentos y bebidas | Precios de bienes de consumo, no combustibles | Portal público; no relevante para el target | **Descartar** por no contener nafta/gasoil |

**Fuentes provinciales y de estaciones.** La búsqueda en el catálogo de Energía no identificó una serie descargable adicional de precios minoristas ni volúmenes mensuales por estación que permita ponderar la mediana. No se completó una búsqueda exhaustiva provincia por provincia; por tanto, no se concluye que esos datos no existan. Quedan como brecha de investigación y no se usarán datos de prensa, capturas de aplicaciones ni tablas comerciales sin procedencia y licencia trazables.

**Compatibilidad y disponibilidad para pronóstico.** Los precios en planta son una observación mayorista y pueden ser un predictor útil, pero `fecha` identifica el mes de la operación, no necesariamente cuándo el dato estuvo disponible para el modelo. Su campo `fecha_carga` debe usarse en la siguiente etapa para medir latencia y construir features solo con información publicable al origen del pronóstico. Las series de crudo tienen unidades y definiciones distintas del target y además posibles cambios de régimen; no convertirlas ni concatenarlas automáticamente.

#### Decisión de Etapa 1

- **No se encontró una fuente que amplíe la serie comparable de precios minoristas nacionales.** Se mantiene Precios en Surtidor como única fuente del target y no se imputan meses faltantes.
- **La fuente de reventa a estaciones es la única candidata nueva prioritaria para una prueba técnica posterior**, como predictor mayorista con disponibilidad desde 2013. Las restantes fuentes de crudo quedan para contraste o análisis secundario.
- **No se integró ni descargó ningún archivo al repositorio.** Antes de avanzar con la candidata prioritaria, la Etapa 2 debe auditar sus filas/canales/productos, el campo de fecha de carga, la evolución por mes y la relación con las estaciones reportantes, y comparar únicamente el tramo temporal común.
- La búsqueda regional queda acotada y explícitamente abierta: si se necesita cerrar esa brecha, debe registrarse por organismo/portal provincial antes de afirmar que no hay fuentes adicionales.

**Referencias de catálogo/API consultadas:** [ficha Precios en Surtidor (CKAN)](https://datos.energia.gob.ar/api/3/action/package_show?id=1c181390-5045-475e-94dc-410429be4b17), [ficha Precios en planta (CKAN)](https://datos.energia.gob.ar/api/3/action/package_show?id=27c857a7-8e88-4bcb-8822-984484df7c95), [ficha PI del crudo (CKAN)](https://datos.energia.gob.ar/api/3/action/package_show?id=2e9935f4-d621-44c2-bd53-ad63e2716ff8), [ficha Precio de exportación de crudo (CKAN)](https://datos.energia.gob.ar/api/3/action/package_show?id=918f4187-1a4c-4b68-a0e2-3ea8077509af), [BCRA cotizaciones USD v1.0](https://api.bcra.gob.ar/estadisticascambiarias/v1.0/Cotizaciones/USD?fechadesde=2026-10-01&fechahasta=2026-10-19).

**Puerta de avance:** incorporar una nueva fuente solo si se conocen procedencia/licencia, unidad, granularidad, disponibilidad temporal y cobertura, y se puede deduplicar y comparar con la fuente actual. Si no se encuentra una fuente minorista compatible, mantener el dataset actual con su limitación; no interpolar para simular más observaciones.

### Etapa 2 — Construir el target y auditar cobertura

**Target de partida:** series mensuales de mediana familiar `precio_nafta` y `precio_gasoil` en ARS/litro, construidas a partir del último reporte diurno por estación/producto/mes. Conservar por separado los productos/grados y la procedencia para análisis de sensibilidad.

La auditoría adopta el **precio nominal declarado en surtidor** (ARS/litro): nafta reúne súper y premium, y gasoil reúne grados 2 y 3. No se deflacta ni se interpreta como una serie de precio real. Los meses sin reportes válidos no tienen valor de target.

1. Mantener los registros originales inmutables y guardar los scripts de descarga/limpieza.
2. Normalizar nombres de productos, moneda/unidad, fechas e identificadores de estación.
3. Eliminar duplicados solo mediante una clave documentada; no eliminar reportes legítimos de cambios de precio.
4. Calcular la serie mensual y sus conteos/flags de cobertura por separado para cada familia y, durante auditoría, cada producto/grado.
5. Comparar varias reglas de agregación justificables (por ejemplo, mediana de estación/producto, mediana por grado y agregación familiar). Si hay datos de volumen compatibles, contrastar una ponderación por volumen en ese período, sin extrapolar esa ponderación a años no cubiertos.
6. No arrastrar precios ni rellenar meses vacíos por defecto. Cualquier imputación futura debe tener una motivación económica, ser una feature disponible al origen y evaluarse como experimento independiente.
7. Analizar cuánto cambian precio y errores al variar el umbral de cobertura. El umbral del 80% es una decisión actual, no una constante universal; debe justificarse con cobertura observada.

**Salidas:** dataset analítico de precios mensual, reporte de cobertura, informe de calidad y ficha de diccionario de datos. Deben poder regenerarse desde los archivos fuente.

#### Auditoría ejecutada el 19-10-2026

Se implementaron y ejecutaron `python -m src.data.clean_retail_fuel_prices` (transformación familiar existente) y `python -m src.data.audit_retail_fuel_prices` (nuevas tablas reproducibles por grado, agregación, umbral y calidad). El procesamiento se hace en bloques desde el CSV sin modificar sus filas originales. Los artefactos derivados en `data/processed/` están excluidos de Git y se regeneran con esos comandos.

**Actualización de la fuente:** se volvió a descargar el CSV histórico oficial el 19-10-2026 a las 22:38 (hora local); el archivo tiene 778.449.830 bytes. El último reporte diurno válido de los cuatro productos líquidos tiene vigencia 17-10-2026 11:57. Octubre contiene 610 estaciones de gasoil y 396 de nafta en el snapshot, pero es un mes en curso y no se usa como mes completo para sensibilidad de cobertura ni EDA. El último mes completo común es 2026-09. Los registros con fechas futuras fuera del rango de auditoría se excluyen; no se trata la vigencia futura como precio observado.

**Calidad del snapshot refrescado:** 3.380.186 filas de origen; 0 fechas no parseables, 160 fechas parseables fuera del rango de auditoría y 223 precios nulos/no positivos. Después de filtrar reportes diurnos válidos de los cuatro grados líquidos, quedan 1.602.837 filas. La regla de último reporte por `idempresa`/producto/mes produce 1.093.362 observaciones mensuales y 5.196 identificadores únicos. Las 509.475 filas restantes son reportes no seleccionados por la regla de último precio mensual, no una pérdida de la fuente original. El proceso rechaza empates conflictivos en el último reporte del mes; la regeneración terminó sin conflictos.

**Target y cobertura observada:**

| Serie | Meses con valor | Primer/último mes observado | Mediana de estaciones observadas |
|---|---:|---|---:|
| `precio_gasoil` (gasoil grado 2 + 3) | 148 | 2001-01 a 2026-09 | 1.475,0 |
| `precio_nafta` (súper + premium) | 142 | 2001-07 a 2026-09 | 2.125,5 |
| Gasoil grado 2 | 137 | 2001-11 a 2026-09 | — |
| Gasoil grado 3 | 137 | 2001-01 a 2026-09 | — |
| Nafta súper | 135 | 2001-07 a 2026-09 | — |
| Nafta premium | 134 | 2001-10 a 2026-09 | — |

Los huecos quedan como `NaN`; no se arrastran precios. La tabla por grado conserva para cada mes precio mediano, identificadores reportantes y número de observaciones estación-producto. El target familiar vigente sigue siendo la mediana no ponderada de las últimas observaciones diurnas estación-producto; la auditoría también calcula como contraste la mediana de las medianas por estación (cada estación pesa una vez). En meses completos, la diferencia absoluta porcentual mediana/máxima es 1,08%/5,45% para gasoil y 2,82%/244,06% para nafta. La diferencia máxima de nafta ocurre en 2013-01 con solo dos estaciones; el snapshot refrescado confirma que esta sensibilidad se concentra en cobertura escasa. No se adopta ponderación por volumen: no hay volumen de venta minorista enlazado a cada estación en esta fuente.

**Sensibilidad del umbral:** la tabla compara 50%-100% de la mediana o media del conteo de estaciones en meses completos con target observado (octubre parcial se excluye). Con el umbral de 80% de la mediana se retendrían 77/148 meses de gasoil (52,0%) y 72/142 de nafta (50,7%); con 50%, 87/148 (58,8%) y 80/142 (56,3%). El flag histórico actual retiene 87 y 88 meses, respectivamente, porque su referencia promedia también los meses vacíos del calendario completo, reduciendo artificialmente el corte. **No se congela todavía un filtro de cobertura para modelar**: el flag actual se considera diagnóstico heredado; la comparación de errores al aplicar las reglas debe hacerse solo en Validación temporal durante la Etapa 3, sin seleccionar el umbral mirando Test.

**Precios en planta por reventa a EESS (candidato mayorista de Etapa 1):** se inspeccionaron 16.293 filas de cinco productos líquidos, 164 meses de 2013-01 a 2026-08, correspondientes a 41 plantas, 15 empresas y 13 provincias. Incluyen una nafta común de hasta 92 RON que no coincide con las dos categorías de nafta del target actual. En el campo de precio de zona no exenta hay 1.498 nulos y 228 valores no positivos. Los campos incluyen precios en $/litro y volúmenes en m³, pero los volúmenes son de planta/canal y no permiten ponderar el precio minorista por ventas de EESS. Para esos productos, la fecha de carga excede la fecha del dato entre 5 y 205 días (mediana 39; percentil 90: 44; percentil 95: 52). Esto impide usar el mes de operación como si el dato estuviera disponible al cierre de ese mes. La fuente queda **sin integrar**; una prueba futura deberá tratar productos y valores faltantes/no positivos, usar `fecha_carga` (o un rezago conservador) y revisar revisiones/vintages, no valores retrospectivos publicados después del origen.

#### Artefactos de auditoría reproducibles

- `data/processed/precios_minoristas_mensuales_por_grado.csv`: precios por grado, familias, conteos y ambas agregaciones familiares.
- `data/processed/sensibilidad_cobertura_precios_minoristas.csv`: meses retenidos según familia, referencia y fracción del umbral.
- `data/processed/calidad_fuente_precios_minoristas.csv`: conteos de validación del origen y resumen de la serie usada.
- `src/data/audit_retail_fuel_prices.py`: comando reproducible para regenerar las tres tablas; `src/data/clean_retail_fuel_prices.py` comparte la lectura/deduplicación mensual y produce el target familiar.

### Etapa 3 — Definir protocolo temporal y muestra elegible

#### Protocolo temporal propuesto (fechas provisionales)

Se usará **backtesting de origen móvil con ventana de entrenamiento expansiva** para seleccionar modelos, y un tramo final retenido para la evaluación única. Las fechas siguientes conservan la estructura temporal ya presente en `config/config.yaml`, pero son **candidatas**, no cortes congelados; tras refrescar Precios en Surtidor se volverán a contar las muestras y se confirmará si los cortes y umbrales son viables.

| Uso | Fecha objetivo candidata | Regla |
|---|---|---|
| Desarrollo / validación temporal | Hasta 2023-12 inclusive | Folds anuales expansivos. En cada fold se entrena solo con etiquetas cuyo mes objetivo precede al bloque anual validado y se evalúan los siguientes 12 meses. |
| Test final intacto | Desde 2024-01 hasta el último mes completo común disponible | No se inspeccionan sus métricas para elegir target, cobertura, features, baseline, modelo ni hiperparámetros. Se abre una sola vez tras cerrar esas decisiones. |
| Extremo de datos actual, solo como referencia | 2026-09 | Último mes completo del CSV refrescado el 19-10-2026; octubre está incompleto. No congela el final definitivo del Test. |

**Construcción de folds:** usar inicialmente bloques de validación de 12 meses con origen expansivo; el conjunto de entrenamiento de cada fold termina antes de la fecha objetivo inicial del bloque. Los meses de validación sucesivos pueden usar observaciones ya publicadas de meses anteriores como rezagos al emitir nuevos pronósticos, pero no se reentrena con etiquetas del propio bloque salvo que el backtest simule explícitamente ese proceso operacional. Se reportan tanto métricas por año/fold como el resultado agregado *out-of-fold* de desarrollo. Se incluirán todos los folds cronológicamente posibles solo si satisfacen los mínimos de muestra descritos abajo; no se inventarán folds consecutivos donde no haya targets observados.

**Horizonte y límites:** para cada `h ∈ {1, 3, 6, 12}`, definir `y(t+h)` por fecha mensual, y asignar cada fila al fold/split por la **fecha objetivo** `t+h`, no por el origen. Cada origen debe usar solo features conocidas en ese origen; los predictores rezagados no pueden incorporar publicaciones aún no disponibles. Como los bloques se asignan por fecha objetivo y las etiquetas de Train deben preceder a las de Validación/Test, no se aplicará automáticamente una purga de `h` meses que reduzca una muestra ya escasa. Si una implementación divide por fecha de origen o permite que las ventanas de etiquetas se solapen entre Train y Validación, se aplicará un embargo suficiente para impedirlo.

**Elegibilidad de cada predicción:** exigir target futuro válido y, para modelos autoregresivos, historial requerido disponible en el origen. Meses sin reporte siguen faltantes; no se rellenan. Los flags/conteos de cobertura describen la calidad del target, no son features. Los posibles umbrales de cobertura definidos en Etapa 2 se tratan como variantes de definición de muestra; su decisión se hace solo con Validación y se documenta junto con la cantidad/fechas retenidas. Todos los modelos y baselines deben compararse en las mismas fechas objetivo evaluables para cada variante.

**Guardas de viabilidad provisionales, a confirmar después del refresco:**

- Folds anuales: al menos 12 targets de entrenamiento antes del fold y 6 targets válidos en el bloque de validación; exigir al menos dos folds válidos para resumir un backtest. Estos mínimos son reglas de cautela operativas para el proyecto, no garantías estadísticas de generalización.
- Test final: informar el número y fechas reales de predicciones; con menos de 12 targets observados, presentarlo solo como evidencia exploratoria, no como una comparación concluyente.
- Si un target/horizonte no cumple los mínimos, mantener sus resultados descriptivos, pero no seleccionar hiperparámetros ni proclamar un ganador. Registrar explícitamente que se necesita más historia/cobertura.

**Métricas y control de decisiones:** registrar para cada target/horizonte/fold los conteos, límites de fecha objetivo, cobertura, faltantes, fechas omitidas y distribución del target. Reportar MAE (ARS/litro) y RMSE además de SMAPE; baseline y modelos deben compartir fechas evaluables. Seleccionar configuración con Validación temporal solamente. Después, reentrenar la decisión seleccionada con todos los datos elegibles anteriores al Test y evaluar ese Test una sola vez.

**Acción al cerrar Etapa 2:** refrescar el histórico minorista; regenerar targets y auditorías por grado/cobertura; establecer el último mes completo común; calcular conteos efectivos por target/horizonte/fold; y confirmar o ajustar las fechas candidatas antes de evaluar modelos. No se modifica todavía el maestro ni se ejecuta ningún entrenamiento en esta definición de protocolo.

#### Recuento de muestra por horizonte y fold (19-10-2026)

Se reconstruyó `data/datasets/dataset_ml_hidrocarburos.csv` con la fuente refrescada (403 filas, 1993-01 a 2026-07; los precios coinciden con el maestro anterior y solo cambian las columnas `*_stations_observed` en 20–21 meses de 2024 por una estación). El maestro termina en 2026-07 por la serie de hidrocarburos, no por los precios (agosto y septiembre de 2026 no están incluidos).

`python -m src.models.temporal_protocol` escribe `reports/metrics/temporal_protocol_folds.csv` y `temporal_protocol_summary.csv`. No ajusta modelos ni calcula métricas. Un par (origen `t`, horizonte `h`) se asigna por fecha objetivo `t+h` y es utilizable si `y(t+h)` e `y(t-1)` son válidos bajo la regla de cobertura (`sin_filtro`, `flag_legacy`, `mediana_50pct`, `mediana_80pct`; las medianas se calculan solo hasta 2023-12). Los folds de validación son 2021, 2022 y 2023 con entrenamiento expansivo previo. El Test (desde 2024-01) solo se cuenta.

Hallazgos (guardas: ≥12 entrenamiento, ≥6 validación, ≥2 folds válidos):

- `sin_filtro`: los 3 folds son válidos para todos los horizontes (36 pares de validación por target y horizonte; 31 pares de Test).
- Con cualquier filtro de cobertura, el fold 2021 falla por validación (1–5 pares frente a 6) y los horizontes 6 y 12 quedan con un solo fold válido: `insuficiente`, y no se sintonizan.
- Con `flag_legacy`, `h=1` y `h=3` son aptos en ambos targets (2 folds). Con `mediana_80pct`, el gasoil es apto en `h=1,3` y la nafta es insuficiente en todos los horizontes.
- El Test candidato tiene 21–31 pares según la regla, por encima del mínimo de 12 pero aún pequeño para conclusiones fuertes.

Implicación: con los filtros actuales solo `h=1` y `h=3` son estimables. Extender a `h=6` y `h=12` exige usar `sin_filtro` (con riesgo de meses de baja cobertura o extremos), reducir el mínimo de validación o cambiar la longitud del fold. Cualquiera de esas decisiones debe tomarse solo con Train/Validación y documentarse. Los cortes (hasta 2023-12 / desde 2024-01) siguen siendo candidatos hasta cerrar esa decisión.

#### Decisión de alcance (19-10-2026)

Con los conteos anteriores, y fijada antes de evaluar cualquier modelo:

- Selección y ajuste solo con `flag_legacy` en `h=1` y `h=3`, para gasoil y nafta.
- `sin_filtro` se evalúa como análisis de sensibilidad, no como regla principal.
- `h=6` y `h=12` son exploratorios: se reportan resultados descriptivos, sin sintonizar ni declarar ganador.
- No se reducen los mínimos por fold después de ver los conteos.
- Los cortes (hasta 2023-12 / desde 2024-01) siguen como candidatos hasta cerrar la Etapa 5 sin usar Test.

### Etapa 4 — EDA y diagnóstico de regresión

Se regeneró la fuente histórica y el EDA el 19-10-2026. Los scripts reproducibles son:

```bash
python -m src.data.audit_retail_fuel_prices
python -m src.visualization.regression_eda
```

`src/visualization/regression_eda.py` genera tablas en `reports/metrics/regression_eda_*.csv` y seis figuras en `reports/figures/regression_eda_*.png`: nivel nominal, cobertura mensual, cambios entre meses consecutivos, cambio mediano por mes calendario, distribución por período candidato y precios por grado. El archivo mensual auditado mantiene octubre de 2026 porque tiene reportes, pero tanto el diagnóstico de sensibilidad de cobertura como el EDA excluyen el mes calendario en curso. Las variaciones se calculan solo cuando ambos valores corresponden a meses calendario adyacentes; un hueco no se interpreta como cambio mensual.

**Resultados descriptivos hasta el último mes completo, 2026-09 (no son evaluación de modelos):**

| Target | Meses observados | Train candidato (observados / cobertura) | Validación candidata (observados / cobertura) | Test candidato (observados / cobertura) |
|---|---:|---:|---:|---:|
| Gasoil | 148 | 79 / 32 | 36 / 28 | 33 / 26 |
| Nafta | 142 | 73 / 33 | 36 / 24 | 33 / 21 |

Los cortes corresponden al protocolo provisional de Etapa 3: Train hasta 2020-12, Validación 2021-01–2023-12 y Test candidato desde 2024-01. El Test descriptivo candidato tiene 33 meses observados por target hasta 2026-09. Para que el umbral exploratorio no use el período Test, se fija en 80% de la mediana de estaciones observadas en Train+Validación: 842 para gasoil (mediana 1.052) y 1.234 para nafta (mediana 1.543). Se aplica a los dos meses de cada cambio; en Test solo se informa el conteo resultante. **No es un umbral final ni congela la muestra elegible.** El código de entrenamiento todavía consume el flag histórico de cobertura generado por el limpiador; la equivalencia o reemplazo de esa regla debe resolverse con Validación, nunca mirando los resultados de Test.

La cobertura es mínima al comienzo, alcanza alrededor de 3.500–3.800 estaciones entre 2017 y junio de 2025 y luego cae bruscamente: gasoil/nafta pasan de 3.424/3.415 estaciones en junio de 2025 a 1.642/1.643 en julio; en junio de 2026 quedan 223/231 y en septiembre 707/700. La descarga llega hasta el 17 de octubre, pero el mes sigue incompleto. No se puede distinguir solo con el CSV si la caída refleja menor reporte/participación o una cobertura incompleta del recurso; por tanto, los meses recientes no deben darse por representativos a escala nacional sin una comprobación adicional. Los meses ausentes permanecen como faltantes, sin arrastre de precios. Los boxplots de los tres períodos usan valores nominales observados y deben interpretarse considerando tanto cambios de nivel como de cobertura.

**Contraste de extremos con los reportes originales:** se filtró el CSV fuente por los productos objetivo, reportes `Diurno`, precio positivo y fecha dentro del rango aceptado por el limpiador; después se aplicó la misma regla de último informe por estación/producto/mes. La revisión confirma que los saltos tempranos coinciden con cobertura de una estación y, además, que no son variaciones seguidas de la misma estación:

| Target y cambio | Origen del mes previo → mes del extremo | Evidencia observada |
|---|---|---|
| Gasoil +1.466,16% (2002-03) | 82,495 (estación 3745, dos grados) → 1.292 (estación 10175, grado 3) | Los reportes originales `Diurno` y `Nocturno` de la estación 10175 registran ambos 1.292; el parseo reproduce el campo fuente. Cambia la estación entre meses y no hay corroboración de mercado. |
| Gasoil −98,44% (2002-07) | 1.434 (estación 5111, grado 3, junio) → 22,42 (estación 5172, grado 3, julio) | Los dos meses tienen una sola estación y son distintas. `Diurno`/`Nocturno` coinciden en cada fuente; composición y escala del valor de junio deben verificarse, pero no se puede decidir solo con el CSV si es error de origen. |
| Nafta +1.277,46% (2014-01) | 10,425 (estación 9601, dos grados, diciembre) → 143,60 (estación 5773, súper, enero) | Enero procede de una única estación y un único producto; `Diurno` y `Nocturno` contienen 143,60 con vigencia 01-01-2014. No hay otra estación que lo confirme. Es un registro sospechoso por magnitud, pero no hay evidencia para corregirlo ni atribuirlo a un error de parseo. |
| Gasoil / nafta +63,68% / +62,84% (2023-12) | 3.744→3.773 / 3.745→3.762 estaciones | A diferencia de los anteriores, son incrementos generalizados: entre noviembre y diciembre subieron los precios en 99,9–100% de las mismas estaciones por grado (3.558–3.650 pares); la mediana del cambio por estación fue 58,6–69,5%. De diciembre a enero de 2024 subieron en 99,8–99,9% de 3.562–3.656 pares, con medianas por grado de 25,0–26,0%. La fuente respalda un cambio transversal, no un valor aislado; su causa económica no se determina aquí. |

Los registros extremos de baja cobertura no se borraron ni winsorizaron. La mediana del cambio entre meses consecutivos que pasa el umbral diagnóstico es 3,92% para gasoil (75 cambios) y 4,32% para nafta (64); las medias son 6,01% y 5,91%. La media sin filtrar sube a 15,75% y 13,85%, respectivamente, distorsionada por los extremos de cobertura mínima. En marzo de 2026 también hay un aumento de gasoil de 19,58% (861→907 estaciones) que sí supera el umbral diagnóstico; nafta sube 17,88% (820→896), pero no lo alcanza. La baja cobertura reciente exige cautela incluso cuando el número supera el umbral.

La mediana por mes calendario no presenta evidencia suficiente para afirmar estacionalidad: hay solo 3–7 cambios filtrados por mes calendario y target. El nivel nominal muestra cambios de régimen y una marcada aceleración reciente; no se estimó aquí una serie real ni se deflactaron los precios.

**Alcance y decisiones:** se refrescó la fuente, se regeneraron targets, auditorías y figuras, y se revisaron los extremos en los registros originales. Octubre de 2026 queda excluido por ser incompleto; septiembre es el último mes completo observado. Los cambios de 2002/2014 se mantienen como datos fuente de baja cobertura y sospechosos, no como errores demostrados; los cambios de diciembre de 2023 se mantienen por su corroboración transversal. Aún falta confirmar muestra y cortes por target/horizonte/fold después del refresco y revisar la abrupta caída de cobertura desde julio de 2025. Test sigue reservado: estos resultados son descriptivos y no se usan para seleccionar features, baseline, modelo o hiperparámetros.

- graficar nivel nominal y variación, cambios de régimen, estacionalidad y períodos faltantes;
- comparar distribuciones entre Train, Validación y Test;
- cuantificar cobertura de estaciones y productos y su evolución;
- revisar valores atípicos contra las fuentes; no borrarlos automáticamente;
- explicar que nominal/real son objetivos diferentes. Si se modela precio real, deflactar con una serie documentada y reportarlo como experimento separado.

El EDA debe alimentar las decisiones de limpieza y features, sin usar el Test para elegir un modelo.

### Etapa 5 — Baselines y modelos candidatos

Establecer baselines antes de la búsqueda de hiperparámetros:

- persistencia con el último precio disponible en el origen;
- persistencia estacional usando el dato conocido más reciente del mismo mes calendario;
- media móvil retrospectiva;
- opcionalmente un baseline de cambio cero (`delta = 0`) para la formulación de cambios.

Todos deben usar la misma fecha objetivo, muestra evaluable e información disponible que el modelo de ML. Seleccionar el baseline de referencia con Validación o fijarlo de antemano; no elegir el “mejor baseline” mirando Test.

Comparar un conjunto pequeño y justificado de regresores:

- regresión lineal regularizada (Ridge/Elastic Net), como modelo de baja varianza;
- Random Forest de profundidad limitada;
- un boosting (XGBoost **o** LightGBM al inicio, no expandir la búsqueda sin necesidad);
- nivel y cambio (`delta`) solo si ambos se definen y evalúan bajo exactamente el mismo protocolo.

No aumentar la complejidad hasta tener una muestra que permita entrenar y evaluar de forma razonable. Dado el estado actual, empezar con regresión regularizada y baselines es más defendible que una búsqueda extensa de árboles.

#### Baselines evaluados solo en Validación (19-10-2026)

`python -m src.models.baseline_validation` escribe `reports/metrics/baseline_validation_folds.csv` y `baseline_validation_summary.csv`. Usa los mismos pares y folds de `temporal_protocol` (2021–2023) y no lee el Test. La muestra común comprende Persistence, Rolling_3M y Rolling_12M (decisión tomada antes de evaluar modelos). Seasonal exige un valor válido 11–12 meses atrás, que reduce la muestra a 10–13 pares con `flag_legacy`; por eso se reporta aparte, sobre su propia muestra (`sample = propia`), y no compite por la referencia. La referencia es el baseline común de menor MAE agrupado en folds válidos, solo en combinaciones `apto`.

| Target | h | Regla | Referencia | MAE agrupado (ARS/l) | Pares comunes | Folds válidos |
|---|---:|---|---|---:|---:|---:|
| Gasoil | 1 | flag_legacy | Persistence | 48,0 | 21 | 2 |
| Gasoil | 3 | flag_legacy | Persistence | 78,0 | 19 | 2 |
| Nafta | 1 | flag_legacy | Persistence | 42,7 | 19 | 2 |
| Nafta | 3 | flag_legacy | Persistence | 69,0 | 18 | 2 |

Con esta muestra común, `h=3` con `flag_legacy` queda confirmado como `apto` (2 folds) y Persistence es la referencia en las 12 combinaciones `apto`. Con `sin_filtro` el MAE de Persistence es menor (26–49 en `h=1,3`) porque la muestra incluye otros meses; los MAE no son comparables entre reglas ni horizontes.

#### Regresores candidatos evaluados solo en Validación (19-10-2026)

`python -m src.models.candidate_validation` escribe `reports/metrics/candidate_validation_folds.csv` y `candidate_validation_summary.csv`. Compara Ridge, ElasticNet, Random Forest (profundidad 4, hojas ≥3) y XGBoost (profundidad 2, 150 árboles) con hiperparámetros **fijos y conservadores**, sin búsqueda (la optimización es de la Etapa 7). Imputación y escalado se ajustan solo con la ventana de entrenamiento de cada fold. Cada modelo se entrena con pares cuya fecha objetivo precede al año validado y se evalúa en las mismas fechas que Persistence. Se prueban dos formulaciones bajo el mismo protocolo: `nivel` (predice `y(t+h)`) y `delta` (predice `y(t+h) − y(t−1)` y suma el último precio conocido). Features: las actuales de `prepare_features_and_targets` (su selección corresponde a la Etapa 6).

Resultados con `flag_legacy` (MAE agrupado en ARS/l; razón = MAE del modelo / MAE de Persistence; menor es mejor):

| Target | h | Persistence | Mejor `delta` | Razón | Mejor `nivel` | Razón | RF/XGBoost `nivel` |
|---|---:|---:|---|---:|---|---:|---|
| Gasoil | 1 | 48,0 | ElasticNet 30,4 | 0,63 | ElasticNet 40,6 | 0,85 | 149–154 (3,1–3,2×) |
| Gasoil | 3 | 78,0 | ElasticNet 36,3 | 0,47 | ElasticNet 51,7 | 0,66 | 154–160 (2,0×) |
| Nafta | 1 | 42,7 | Ridge 24,4 | 0,57 | ElasticNet 28,3 | 0,66 | 133–134 (3,1×) |
| Nafta | 3 | 69,0 | Ridge 33,8 | 0,49 | ElasticNet 41,0 | 0,59 | 136–138 (2,0×) |

Lectura (provisional, solo Validación; 18–21 pares por celda y 2 folds):

- La formulación `delta` supera a `nivel` para todos los modelos, y los lineales regularizados quedan por delante de los árboles. Los árboles en `nivel` no extrapolan precios nominales que suben por encima del rango de entrenamiento y fallan por una magnitud grande (2–3× el error de Persistence).
- Ridge y ElasticNet en `delta` mejoran a Persistence entre 37 % y 53 %. Con 18–21 pares y solo 2 folds, la diferencia entre ellos (≈1–2 ARS/l) no es concluyente; la elección fina queda para la Etapa 7.
- La brecha entre error de validación y error de entrenamiento es casi igual al error de validación (el error en entrenamiento es pequeño). Es señal de sobreajuste o de un régimen distinto entre períodos; debe revisarse en Etapas 6–7 (menos features, mayor regularización).
- Ningún resultado aquí usa Test ni constituye una selección final.

### Etapa 6 — Ingeniería y selección de features

Mantener un catálogo explícito de features que incluya fórmula, fuente, fecha de disponibilidad, lag, tratamiento de faltantes y riesgo de fuga.

Grupos permitidos como candidatos:

- calendario del mes objetivo, conocido de antemano;
- lags del precio objetivo y del otro combustible;
- lags de IPC/inflación, tipo de cambio, Brent/WTI y variables económicas disponibles;
- estadísticas móviles construidas solo con observaciones anteriores al origen.

Reglas:

1. No utilizar el target del mes futuro ni un valor contemporáneo que solo se publique después de la fecha de emisión.
2. Nunca incorporar flags/counts de cobertura futuros como predictores; sí pueden utilizarse para definir qué targets evaluar.
3. No pasar automáticamente 97 columnas a modelos con decenas de observaciones. Reducir las variables con hipótesis previas, redundancia/correlación evaluada dentro de Train, modelos regularizados o selección hecha dentro de cada fold temporal.
4. No seleccionar features usando Test o importancias SHAP calculadas sobre Test.
5. Documentar un conjunto mínimo de autoregresores y añadir bloques exógenos mediante comparación incremental de conjuntos de features en Validación (solo precio propio; + calendario; + petróleo; + macro; etc.).

#### Catálogo y comparación incremental de features, solo en Validación (20-10-2026)

**Diagnóstico previo:** `prepare_features_and_targets` genera 97 columnas para 67 pares de entrenamiento. Incluye `anio` (índice de tendencia), niveles nominales sin escala común y 8 series sectoriales (cultivos, lácteos, molinería, etc.) tomadas por orden de columnas, sin hipótesis económica. No se usan en el catálogo nuevo.

`src/features/regression_features.py` define el catálogo. Todas las features en el origen `t` usan datos de `t-1` o anteriores (una prueba verifica que alterar datos desde `t` no cambia las features de `t`), están expresadas como tasas de crecimiento y los faltantes se imputan dentro de cada ventana de entrenamiento:

| Bloque | Features | Hipótesis |
|---|---|---|
| `propio` (5) | crecimiento 1/3/6/12 meses del precio propio; volatilidad de 6 meses | inercia de precios |
| `otro_combustible` (3) | crecimiento 1 y 3 meses del otro combustible; relación otro/propio | co-movimiento |
| `calendario` (2) | seno/coseno del mes objetivo | estacionalidad (no hay evidencia robusta en el EDA) |
| `petroleo` (4) | crecimiento 1 y 3 meses de Brent y WTI | costo de insumo |
| `macro` (4) | crecimiento 1 y 3 meses de IPC y tipo de cambio (IPC solo desde 2016-12) | inflación y devaluación |
| `precios_internos` (4) | gas y crudo interno | costo local |
| `actividad` (8) | ventas y producción | demanda/oferta |

`python -m src.models.feature_set_comparison` agrega los bloques en un orden fijado antes de ver resultados (7 conjuntos anidados) y entrena Ridge, ElasticNet, Random Forest y XGBoost con los mismos hiperparámetros fijos de la Etapa 5. La variable a predecir es el cambio relativo `y(t+h)/y(t-1) − 1`, reescalado en cada ventana de entrenamiento. **Regla de selección preregistrada:** por target/horizonte/regla/modelo, el conjunto más simple cuyo MAE agrupado de Validación esté a ≤2 % del mejor. Las tablas históricas conservadas tienen nombres `reports/metrics/feature_ablation_{folds,summary,selected}.csv`; el comando actual escribe con el prefijo `feature_set_comparison`. No se lee el Test.

Resultados con `flag_legacy`, `h=1,3` (razón = MAE / MAE de Persistence; 2 folds, 18–21 pares):

| Target | h | Ridge/ElasticNet con solo `propio` | Efecto de añadir bloques |
|---|---:|---|---|
| Gasoil | 1 | 0,63–0,65 | sin mejora (0,63–0,72) |
| Gasoil | 3 | 0,48–0,52 | sin mejora (0,48–0,61) |
| Nafta | 1 | 0,76–0,84 | Ridge mejora a 0,78–0,79 con calendario y siguientes; ElasticNet no cambia |
| Nafta | 3 | 0,64–0,70 | sin mejora (0,64–0,78) |

Selección según la regla: ElasticNet elige `propio` en los cuatro casos; Ridge también, salvo nafta h=1 (`propio+otro_combustible+calendario`). Los árboles muestran más variabilidad: XGBoost elige `propio+otro_combustible` en gasoil y Random Forest/XGBoost eligen el conjunto completo (30 features) en nafta h=1, pero con diferencias pequeñas.

Conclusiones (provisionales, solo Validación):

- El precio propio rezagado, en tasas de crecimiento, concentra casi toda la capacidad predictiva observable; ningún bloque exógeno mejora de forma consistente en ambos targets y horizontes. Con 2 folds no se puede afirmar que Brent, IPC o tipo de cambio carezcan de efecto, solo que no se detecta una mejora con esta muestra.
- Las variables sectoriales arbitrarias de la versión anterior no tienen respaldo y se descartan.
- Con `propio` solo, los modelos mejoran a Persistence entre 16 % y 52 % en MAE de Validación; todos los casos superan a Persistence en ambos folds.
- **Contraste con la Etapa 5:** la formulación en cambio absoluto (ARS/l) con las 97 features anteriores dio mejores MAE en nafta (p. ej. h=1: Ridge 24,4 ARS/l frente a 32,6–35,9 con cambio relativo y estas features); en gasoil los resultados son similares. Por eso la formulación (nivel, delta absoluto o cambio relativo) se mantiene como una decisión de la Etapa 7, con las features como un factor separado.
- **Límites:** hiperparámetros fijos, 2 folds, IPC con historia corta y disponibilidad de publicación no verificada para actividad. La selección de features es provisional y debe confirmarse en la Etapa 7 con los hiperparámetros optimizados.

### Etapa 7 — Validación temporal y optimización de hiperparámetros

Usar validación temporal de origen móvil (expanding window o rolling window), con orden cronológico. Cada fold de validación debe evaluar targets que ocurren después de los targets del fold de entrenamiento; aplicar una purga/embargo de hasta `h` meses cuando los límites de fold puedan compartir períodos de target.

Flujo:

1. Definir con Train/Validación ventanas temporales explícitas y registrar el número efectivo de observaciones por fold.
2. Fijar una grilla pequeña de parámetros con valores que limiten complejidad. Ejemplos: `max_depth`, `min_samples_leaf`/`min_child_samples`, `n_estimators`, `learning_rate`, `l2`/regularización, y número de features.
3. Ajustar cada candidato solo en Train de cada fold y calcular la métrica en el tramo futuro de validación.
4. Seleccionar parámetros por promedio/mediana de la métrica entre folds y revisar su dispersión; no optimizar una métrica sobre una sola ventana diminuta.
5. Mantener un modelo simple regularizado como candidato principal y justificar cada modelo más complejo con una mejora estable frente a él y a los baselines.
6. Si los folds no tienen suficientes observaciones o la métrica es inestable, detener la optimización: reducir el espacio de búsqueda, conseguir más datos o reportar que no puede seleccionarse con confianza.

**Control de overfitting:** registrar la métrica de Train y Validación por fold, diferencia de generalización, parámetros seleccionados, número de configuraciones probadas y dispersión entre ventanas. Tuning no elimina el sobreajuste si la validación es minúscula; un resultado ganador aislado no basta.

#### Búsqueda ejecutada solo en Validación (20-10-2026)

`python -m src.models.hyperparameter_search` escribe `reports/metrics/hyperparameter_search_{folds,summary,walk_forward,selected}.csv`. El diseño se fijó antes de ver resultados: solo `flag_legacy` con `h=1,3` (las celdas `apto`), ambos targets, dos formulaciones (`cambio_relativo` y `cambio_absoluto` respecto del último precio conocido), dos conjuntos de features (`propio`; `propio+otro+calendario`) y grillas pequeñas: Ridge (5 valores de `alpha`), ElasticNet (4×3), Random Forest (profundidad 2–4 × hoja mínima 3/5/8) y XGBoost (profundidad 1–3 × 2 tasas × 2 tamaños). Son **152 configuraciones por celda** (608 en total). Los folds válidos son 2022 y 2023 (el de 2021 no cumple el mínimo). Regla de complejidad preregistrada: un árbol reemplaza al mejor lineal solo si su MAE agrupado es <90 % del lineal y gana en todos los folds.

Selección (MAE agrupado de Validación en ARS/l; Persistence como referencia):

| Target | h | Modelo y formulación | Features | Parámetros | MAE | Persistence | Razón |
|---|---:|---|---|---|---:|---:|---:|
| Gasoil | 1 | ElasticNet, cambio relativo | propio | α=1,0; l1=0,2 | 30,1 | 48,0 | 0,63 |
| Gasoil | 3 | ElasticNet, cambio relativo | propio+otro+calendario | α=0,5; l1=0,8 | 37,0 | 78,0 | 0,47 |
| Nafta | 1 | ElasticNet, cambio relativo | propio+otro+calendario | α=1,0; l1=0,5 | 27,7 | 42,7 | 0,65 |
| Nafta | 3 | ElasticNet, cambio relativo | propio+otro+calendario | α=1,0; l1=0,8 | 40,3 | 69,0 | 0,58 |

Hallazgos:

- **Ningún árbol cumple la regla de complejidad.** Random Forest y XGBoost quedan cerca (p. ej. nafta h=1: Random Forest 25,9 frente a 27,7), pero no superan el 10 % de mejora ni ganan en todos los folds. El modelo principal es ElasticNet en los cuatro casos.
- **`cambio_relativo` supera a `cambio_absoluto`** con estas features en las 16 combinaciones modelo×celda (p. ej. gasoil h=3: 37,0 frente a 51–52). Esto revierte la ventaja del delta absoluto vista en la Etapa 5 con las 97 features de niveles: esa ventaja dependía de usar niveles nominales como features.
- **Las dos ventanas difieren mucho.** Con el modelo elegido el MAE es 14,5 (2022) y 41,8 (2023) en gasoil h=1, y 5,8 y 40,4 en nafta h=1; Persistence también empeora en 2023 (66,6 y 60,6). La dispersión entre folds (desvío de 19–33 ARS/l) es del mismo tamaño que el MAE agrupado. El MAE de 2023 está afectado por el salto transversal de diciembre de 2023 (+63 %).
- **Verificación walk-forward** (elegir con 2022, puntuar en 2023, sin reutilizar el fold de selección): todos los modelos superan a Persistence en 2023, con razones de 0,49–0,94. Para el ElasticNet de `cambio_relativo` van de 0,50 a 0,86. Es la estimación menos optimista, pero se basa en un solo fold de 12 pares.
- **Brecha Train–Validación:** el MAE de entrenamiento es 2–7 ARS/l y el de validación 6–56. La comparación no es limpia porque los precios nominales crecen mucho y el entrenamiento cubre meses con precios bajos; aun así indica que el error de entrenamiento no es una estimación del error futuro.

**Límites y criterio de parada (paso 6 del flujo):** con 2 folds y 18–21 pares por celda, la elección entre configuraciones cercanas (Ridge frente a ElasticNet, `propio` frente a `propio+otro+calendario`) no es estadísticamente fiable, y el MAE agrupado de la tabla es optimista porque se eligió sobre los mismos folds que lo reportan. La conclusión defendible es cualitativa: un modelo lineal regularizado sobre tasas de crecimiento del precio propio mejora de forma consistente a Persistence en Validación; no se puede afirmar una magnitud precisa ni que supere a Persistence en el período final. No se amplió la búsqueda ni se redujo el mínimo de validación.

### Etapa 8 — Selección final y evaluación intacta

1. Elegir un modelo por target/horizonte usando exclusivamente validación temporal, baselines y criterios fijados antes de abrir el Test.
2. Reentrenar el modelo seleccionado con todos los datos anteriores al período final de Test.
3. Evaluar una única vez en Test, con una tabla de predicciones alineada por fecha objetivo.
4. Reportar MAE, RMSE y SMAPE; añadir intervalos de error o bandas de incertidumbre cuando sea posible. Reportar MAPE solo con una definición clara ante valores cercanos a cero.
5. Mostrar el baseline preseleccionado en las mismas fechas de Test; no escoger el baseline ganador con esa prueba.
6. Incluir métricas por horizonte, tamaño de muestra, período, cobertura y gráficos real vs. predicho/residuos.
7. Si hay muy pocas observaciones de Test, describir el resultado como exploratorio y no como evidencia de generalización.

#### Evaluación final única sobre Test (20-10-2026)

**Congelamiento previo.** Antes de puntuar el Test, `src/models/final_evaluation.py` escribió `reports/metrics/final_model_spec.json` con la configuración elegida en Validación (Etapa 7): ElasticNet con `cambio_relativo` en las cuatro celdas (gasoil h=1 `propio`; gasoil h=3, nafta h=1 y nafta h=3 `propio+otro+calendario`), con los parámetros de la tabla de la Etapa 7. Reglas congeladas: `flag_legacy`, entrenamiento con fechas objetivo ≤ 2023-12 y Test con fechas objetivo ≥ 2024-01. Baseline preseleccionado: Persistence (referencia de la Etapa 5). El script crea `reports/metrics/final_test.lock` y rechaza una segunda evaluación salvo `--reopen`.

La ejecución histórica de `python -m src.models.final_evaluation` produjo la figura `reports/figures/final_test_actual_vs_predicted.png` y los archivos `final_test_metrics.csv` y `final_test_predictions.csv`. El Test ya fue evaluado: no es necesario volver a ejecutarlo para consultar estos resultados. Una reproducción exacta exige recuperar los datos y el entorno de la corrida; el bloqueo local impide repetirla salvo que se indique `--reopen`, opción que no debe usarse para seleccionar nuevas configuraciones.

| Target | h | Pares Train / Test | MAE modelo | MAE Persistence | Razón MAE | IC 95 % de la razón* | Fechas donde gana el modelo |
|---|---:|---|---:|---:|---:|---|---:|
| Gasoil | 1 | 44 / 23 | 119,0 | 106,4 | 1,12 | 0,72–2,23 | 48 % |
| Gasoil | 3 | 39 / 23 | 223,9 | 206,4 | 1,08 | 0,72–2,34 | 48 % |
| Nafta | 1 | 43 / 23 | 82,4 | 100,6 | 0,82 | 0,49–1,57 | 57 % |
| Nafta | 3 | 39 / 23 | 163,7 | 207,8 | 0,79 | 0,51–1,31 | 57 % |

\*Bootstrap por bloques móviles de 3 meses (2.000 remuestreos, semilla 42). Fechas objetivo evaluadas: 2024-01 a 2025-11 (ARS/litro nominales). RMSE y SMAPE están en `final_test_metrics.csv`: SMAPE del modelo 9,7 % / 19,0 % (gasoil h=1/3) y 7,8 % / 16,6 % (nafta h=1/3), frente a 9,8 % / 21,1 % y 10,0 % / 22,7 % de Persistence.

**Lectura honesta del resultado:**

- **Gasoil: el modelo no supera a Persistence** (razón 1,08–1,12 en MAE; gana en menos de la mitad de las fechas). El resultado de Validación (razón ≈0,5–0,6) no se sostuvo en Test.
- **Nafta: mejora puntual** (razón 0,79–0,82), pero el intervalo de confianza incluye 1 en todos los casos (0,49–1,57 y 0,51–1,31) y el modelo gana en solo el 57 % de las fechas. No hay evidencia suficiente de que supere a Persistence.
- **Brecha entre períodos:** el MAE de Test (82–224) es 3–6 veces el de Validación (28–40) y el de entrenamiento (12–20). El nivel de precios y las variaciones mensuales del Test son mayores; esta diferencia sugiere dificultades de generalización, pero no permite atribuir los errores a una causa única.
- **Sesgo:** en gasoil h=1 el modelo sobreestima casi todos los meses desde 2024-03 (p. ej. 1.628 frente a 1.365 reales en 2025-05), mientras Persistence subestima porque los precios suben. El error es sistemático, no aleatorio.
- **El primer mes del Test (2024-01) pesa mucho:** el modelo predice 532 y Persistence 468 para un precio real de 962, pues el salto de diciembre de 2023 (+63 %) no era previsible desde los rezagos.
- **Alcance:** 23 pares por celda, un único período y precios nominales. Es evidencia exploratoria, no de generalización.

**Salvedad de muestra (reproducible, no corregida).** `prepare_features_and_targets` aplica el filtro de cobertura con `shift(-h)` sobre un marco que ya perdió filas, por lo que alinea por posición y no por fecha. Frente a los pares del protocolo (`temporal_protocol`) esto elimina 0–1 pares por celda en Validación y **3 pares en Test** (fechas objetivo 2025-12 en adelante; el protocolo cuenta 26). El filtro es redundante porque `y` ya se enmascara con la misma regla. No se corrigió después de abrir el Test para no alterar la muestra evaluada ni los resultados de las Etapas 5–7 (todos usan la misma muestra, así que las comparaciones entre modelos y con Persistence son consistentes); la corrección y la reevaluación deben hacerse en una nueva iteración documentada, tratando el Test como ya consumido.

**Conclusión de la Etapa 8:** la selección se hizo solo con Validación, el Test se abrió una vez y el resultado es mixto: no se demuestra mejora sobre Persistence. Cualquier ajuste posterior (nuevas features, otra formulación) debe validarse con nuevos datos o con un nuevo período final, no con este Test.

### Etapa 9 — Informe reproducible y criterio de entrega

El informe final debe incluir:

- fuente, licencia, transformaciones y disponibilidad temporal;
- objetivo/unidad y definición exacta del target;
- EDA de calidad, faltantes y cobertura;
- protocolo de split por fecha objetivo y conteos por fold;
- baselines, modelos, features y búsqueda de parámetros;
- diferencias Train/Validación, resultados finales de Test y comparación justa con baseline;
- limitaciones, incertidumbre, errores y recomendación concreta por target/horizonte;
- comandos/versión de datos para reproducir notebook, tablas, gráficos y modelos.

**Un modelo solo se recomienda para uso posterior si** su rendimiento supera de manera estable un baseline predefinido en validación temporal, no presenta una brecha Train–Validación incompatible con generalización, y conserva una mejora útil en el Test intacto con cantidad suficiente de observaciones. Si no se cumplen estas condiciones, la conclusión correcta es “sin evidencia suficiente para seleccionar un modelo”, no “el modelo X es ganador”.

## Estado inicial de implementación frente al pipeline

Esta tabla y la secuencia siguiente describen el punto de partida del plan, no el estado posterior a la evaluación de la Etapa 8.

| Componente | Estado actual | Trabajo necesario |
|---|---|---|
| Fuente minorista base | Disponible: Precios en Surtidor | Investigar recursos/organismos adicionales con criterios de Etapa 1 |
| Agregación y maestro | Implementado para medianas familiares y flags de cobertura | Auditar sensibilidad a cobertura, agregación y series por grado |
| EDA de precios | Hay EDA por grado y cobertura | Añadir EDA por el target familiar definitivo, fuentes nuevas y splits |
| Features | 97 columnas generadas por regla fija | Reducir/justificar, catálogo de disponibilidad y ablaciones temporales |
| Modelos de regresión | XGBoost, LightGBM, Random Forest y versión delta | Incorporar Ridge/Elastic Net y limitar complejidad |
| Selección | Ganador entre candidatos por SMAPE de una validación fija | Añadir walk-forward temporal y selección de parámetros dentro de folds |
| Baselines | Hay varios, pero el reporte actual toma el mejor mirando Test | Fijar/seleccionar baseline en Validación y regenerar la comparación |
| Hiperparámetros | Valores por defecto; sin búsqueda sistemática | Búsqueda pequeña temporal, registrar dispersión y brecha Train–Validación |
| Evaluación | Holdout temporal implementado; muestra de precio escasa | Preservar Test intacto y declarar inconcluso si n no alcanza |
| Clasificación | Fuera de alcance por decisión | Ninguna; el problema acordado es regresión |

## Secuencia de ejecución propuesta

1. **Investigación de datos:** completar la ficha y la matriz de fuentes; aceptar o descartar fuentes con evidencia.
2. **Congelar definición de target:** elegir familia o grado, regla de agregación, cobertura mínima y objetivo nominal/real.
3. **Regenerar datos:** ejecutar la descarga/limpieza minorista y reconstruir el maestro; auditar conteos y meses antes de entrenar.
4. **EDA y viabilidad:** crear resumen por target/fuente y determinar si cada horizonte permite Train, Validación temporal y Test suficientes.
5. **Congelar protocolo temporal:** decidir folds, embargo, baseline y período Test antes de comparar modelos.
6. **Reducir features:** preparar variantes pequeñas, sin información futura, y medirlas con los mismos folds.
7. **Ajustar regresores:** empezar con baselines y regularización; después evaluar modelos no lineales y una búsqueda pequeña walk-forward.
8. **Seleccionar por Validación:** guardar tabla de folds, parámetros y motivo de selección.
9. **Evaluar Test una vez:** generar reporte de regresión, predicciones, errores y límites de confianza.
10. **Emitir conclusión:** recomendar por target/horizonte o declarar explícitamente que la muestra no permite seleccionar.

## Criterios para dar por cumplida la entrega

- [x] Se documentó la auditoría inicial de fuentes nacionales oficiales, con decisión y evidencia para cada candidata identificada (Etapa 1).
- [ ] Se completó la búsqueda de fuentes provinciales/reguladores de precios minoristas y se registró su cobertura o la ausencia de recursos utilizables.
- [x] Los targets minoristas tienen definición nominal en ARS/litro, regla de agregación, origen, cobertura por familia/grado y faltantes reproducibles para la instantánea auditada.
- [x] Se refrescó la fuente minorista posterior a la actualización del portal del 17-10-2026 y se regeneraron targets, auditorías y EDA; octubre parcial se excluye de los análisis.
- [x] Se definió un protocolo temporal provisional con folds expansivos anuales y Test separado por fecha objetivo (Etapa 3).
- [x] Se reconstruyó el maestro y se recalcularon los conteos por target/horizonte/fold con la fuente refrescada.
- [ ] Se confirmó la regla de cobertura, los mínimos por fold y las fechas efectivas de los cortes (pendiente de decisión; ver recuento en Etapa 3).
- [x] El EDA de la fuente refrescada muestra cobertura, faltantes, distribución, tendencia y cambios; umbral y cortes siguen provisionales.
- [x] Se contrastaron los extremos principales con reportes originales; se distingue baja representatividad/posible anomalía de aumentos transversales corroborados.
- [x] Se comparan baselines y varios regresores con la misma muestra y protocolo cronológico (Etapas 5–7, solo Validación, `h=1,3` con `flag_legacy`).
- [x] La optimización de hiperparámetros se hace con validación temporal, sin tocar Test (Etapa 7: 152 configuraciones por celda, verificación walk-forward).
- [ ] Se informa el tamaño Train/Validación/Test y la brecha Train–Validación en cada resultado.
- [x] La selección del modelo y baseline ocurre antes de evaluar el Test final (especificación congelada en `final_model_spec.json`; Test evaluado una vez).
- [ ] El informe distingue una mejora observada de evidencia suficiente para uso real.
- [ ] Un tercero puede regenerar datos, experimentos, métricas y artefactos con instrucciones documentadas.
