# Informes y resultados del estudio

Esta carpeta conserva evidencia histórica del análisis para quien quiera revisar las decisiones y resultados. El punto de entrada para entender el proyecto es el [informe final](../INFORME_FINAL.md); la [aplicación](../app/README.md) presenta una selección retrospectiva de esos resultados.

## Documentos

- [Pipeline de regresión](regression_delivery_pipeline.md): registro detallado del plan, auditorías, validación y Test final. Mezcla etapas propuestas y resultados posteriores; su aviso inicial explica la cronología.
- [Evaluación inicial de modelos](model_evaluation_summary.md): iteración del notebook 04 del 19 de octubre de 2026. No debe confundirse con la evaluación final: utiliza otro protocolo y compara con el mejor baseline observado en Test.
- [Flujo del piloto de precios](retail_fuel_prices_pipeline.md): diagrama anterior por grado, no el flujo completo de la evaluación final.

## Métricas y tablas

Los archivos de [metrics/](metrics/) son snapshots de distintas etapas, no una única corrida intercambiable:

| Archivos | Contenido y uso |
|---|---|
| `final_model_spec.json` | Configuración de modelos elegida en Validación antes de la evaluación final. Es una especificación, no un modelo entrenado. |
| `final_test_metrics.csv`, `final_test_predictions.csv` | Métricas y predicciones alineadas de la evaluación final del 20 de octubre de 2026; existen copias idénticas en `app/assets/`. |
| `temporal_protocol_*` | Conteos y fechas del protocolo por fold y regla de cobertura. El protocolo cuenta 26 pares de Test, mientras que la evaluación efectiva conserva 23 por una desalineación documentada en el informe final. |
| `baseline_validation_*`, `candidate_validation_*` | Comparación de referencias y modelos candidatos en Validación, por fold y resumida. No son métricas de Test. |
| `feature_ablation_*`, `hyperparameter_search_*` | Comparaciones de conjuntos de variables, búsqueda acotada, selección y comprobación walk-forward. Son resultados históricos de desarrollo, no evidencia independiente de Test. |
| `regression_eda_*`, `estaciones_cobertura_mensual.csv` | Tablas descriptivas de precios, variaciones y cobertura. Los snapshots y reglas no son necesariamente idénticos entre archivos; consultar fechas y definiciones en el pipeline. |
| `model_performance_summary.csv`, `feature_importance*`, `shap_importance_*` | Resultados e importancias de corridas exploratorias anteriores, no explicaciones del ElasticNet final ni evidencia causal. |
| `retail_fuel_backtest_*` | Métricas y predicciones del piloto anterior por grado; usa una agregación distinta de la mediana familiar final. |

El Test final ya fue consumido: no debe reutilizarse para seleccionar modelos ni umbrales. El archivo local `final_test.lock` permanece ignorado y solo bloquea una repetición en la carpeta donde existe; no protege otros clones. La especificación y las tablas no incluyen todas las fuentes originales ni garantizan por sí solas una reproducción exacta.

## Figuras

[figures/](figures/) conserva los gráficos originales del EDA, del piloto y de la evaluación final. La figura original de variaciones tiene una [versión mejorada](../app/assets/regression_eda_monthly_changes.png) en los recursos de la presentación. La app usa sus propias copias seleccionadas y no depende de esta carpeta.

Los CSV y PNG son archivos generados: ejecutar nuevamente los análisis puede sobrescribir los snapshots locales. Revisar la procedencia, licencias y cambios antes de publicar nuevas versiones; no volver a ejecutar el Test para preparar una presentación.
